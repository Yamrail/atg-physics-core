// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_500DANCE_VIDEO_RENDER_003 - Frame Dumper
// Runs actual atg_avx2_f32_rsqrt (500 avatars = 3,000 nodes) and baseline_naive_springbone_f32 (Avatar #0)
// for 600 steps (10.0 s @ 60 Hz) under PROCEDURAL_IDOL_DANCE_BPM132 and writes ./bench/out/frames_500dance.bin.

#include "../assets/atg_bench/atg_softbody_bench_topology.hpp"

#include <immintrin.h>
#include <malloc.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace {

using namespace atg_bench;

template <typename T>
class AlignedBuffer32 {
 public:
  AlignedBuffer32() = default;
  ~AlignedBuffer32() { reset(); }
  AlignedBuffer32(const AlignedBuffer32&) = delete;
  AlignedBuffer32& operator=(const AlignedBuffer32&) = delete;

  void assign(std::size_t n, T val) {
    reset();
    if (n == 0) return;
    const std::size_t bytes = ((n * sizeof(T) + 31) / 32) * 32;
    ptr_ = static_cast<T*>(_aligned_malloc(bytes, 32));
    size_ = n;
    for (std::size_t i = 0; i < n; ++i) ptr_[i] = val;
  }

  void reset() noexcept {
    if (ptr_) {
      _aligned_free(ptr_);
      ptr_ = nullptr;
      size_ = 0;
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  T& operator[](std::size_t i) noexcept { return ptr_[i]; }
  const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

 private:
  T* ptr_ = nullptr;
  std::size_t size_ = 0;
};

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
  Vec3f& operator+=(const Vec3f& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
};

struct Quatf {
  float w = 1.0f, x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3f to_vec3f(const Vec3Const& c) noexcept {
  return {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
}
inline float dot(const Vec3f& a, const Vec3f& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross(const Vec3f& a, const Vec3f& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length_sq(const Vec3f& v) noexcept { return dot(v, v); }
inline float length(const Vec3f& v) noexcept { return std::sqrt(length_sq(v)); }
inline Vec3f normalize_safe(const Vec3f& v) noexcept {
  float l = length(v);
  return (l > 1e-7f) ? (v * (1.0f / l)) : Vec3f{0.0f, 0.0f, 1.0f};
}
inline Quatf quat_normalize(const Quatf& q) noexcept {
  float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  return (n > 1e-7f) ? Quatf{q.w / n, q.x / n, q.y / n, q.z / n} : Quatf{1.0f, 0.0f, 0.0f, 0.0f};
}
inline Quatf quat_mul(const Quatf& a, const Quatf& b) noexcept {
  return {
      a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
      a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
      a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
      a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  };
}
inline Vec3f quat_rotate(const Quatf& q, const Vec3f& v) noexcept {
  Vec3f u{q.x, q.y, q.z};
  Vec3f t = cross(u, v) * 2.0f;
  return v + t * q.w + cross(u, t);
}
inline Quatf quat_from_to(const Vec3f& from_unit, const Vec3f& to_unit) noexcept {
  float d = dot(from_unit, to_unit);
  if (d >= 0.999999f) return {1.0f, 0.0f, 0.0f, 0.0f};
  if (d <= -0.999999f) {
    Vec3f axis = cross({1.0f, 0.0f, 0.0f}, from_unit);
    if (length_sq(axis) < 1e-6f) axis = cross({0.0f, 1.0f, 0.0f}, from_unit);
    axis = normalize_safe(axis);
    return {0.0f, axis.x, axis.y, axis.z};
  }
  Vec3f c = cross(from_unit, to_unit);
  return quat_normalize(Quatf{1.0f + d, c.x, c.y, c.z});
}
inline Quatf quat_from_euler_xyz(double rx, double ry, double rz) noexcept {
  double cx = std::cos(rx * 0.5), sx = std::sin(rx * 0.5);
  double cy = std::cos(ry * 0.5), sy = std::sin(ry * 0.5);
  double cz = std::cos(rz * 0.5), sz = std::sin(rz * 0.5);
  return quat_normalize(Quatf{
      static_cast<float>(cx * cy * cz + sx * sy * sz),
      static_cast<float>(sx * cy * cz - cx * sy * sz),
      static_cast<float>(cx * sy * cz + sx * cy * sz),
      static_cast<float>(cx * cy * sz - sx * sy * cz),
  });
}

struct ThoraxSample {
  Vec3f pos;
  Vec3f vel;
  Quatf rot;
};

ThoraxSample sample_idol_dance_bpm132(std::size_t step, double dt) noexcept {
  constexpr double kBpm = 132.0;
  constexpr double kBeatHz = kBpm / 60.0;
  constexpr double kTwoPi = 6.28318530717958647692;
  constexpr double kPi = 3.14159265358979323846;

  const double t = static_cast<double>(step) * dt;
  const double w_beat = kTwoPi * kBeatHz;
  const double w_half = kTwoPi * (kBeatHz * 0.5);
  const double w_pop = kTwoPi * (kBeatHz * 2.0);

  const double ay1 = 0.042, ay2 = 0.010;
  double dy = ay1 * std::sin(w_beat * t) + ay2 * std::sin(w_pop * t + 0.35);
  double vy = ay1 * w_beat * std::cos(w_beat * t) + ay2 * w_pop * std::cos(w_pop * t + 0.35);

  const double ax_sway = 0.032, az_sway = 0.018;
  double dx = ax_sway * std::sin(w_half * t);
  double vx = ax_sway * w_half * std::cos(w_half * t);
  double dz = az_sway * std::sin(w_beat * t);
  double vz = az_sway * w_beat * std::cos(w_beat * t);

  const double four_bar_period = 16.0 / kBeatHz;
  const double tau = std::fmod(t, four_bar_period);
  double turn_yaw = 0.0, turn_pitch = 0.0, turn_roll = 0.0;
  if (tau < 0.45) {
    const double u = tau / 0.45;
    const double s = std::sin(kPi * u);
    turn_yaw = 0.95 * s * s;
    turn_roll = 0.16 * std::sin(kTwoPi * u);
    turn_pitch = 0.09 * s;
    dy -= 0.012 * s;
    vy -= 0.012 * (kPi / 0.45) * std::cos(kPi * u);
  }

  const double base_pitch = 0.06 * std::sin(w_beat * t);
  const double base_yaw = 0.18 * std::sin(w_half * t);
  const double base_roll = 0.08 * std::cos(w_half * t);

  ThoraxSample out;
  out.pos = {static_cast<float>(kUpperChestRestPos.x + dx),
             static_cast<float>(kUpperChestRestPos.y + dy),
             static_cast<float>(kUpperChestRestPos.z + dz)};
  out.vel = {static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)};
  out.rot = quat_from_euler_xyz(base_pitch + turn_pitch, base_yaw + turn_yaw, base_roll + turn_roll);
  return out;
}

// Baseline Naive SpringBone f32 (for Avatar #0 comparison)
struct NaiveColliderF32 {
  ColliderShape shape;
  Vec3f local_head, local_tail, world_head, world_tail;
  float radius;
};

struct NaiveBoneF32 {
  NaiveBoneF32* parent = nullptr;
  std::vector<NaiveBoneF32*> children;
  bool is_anchor = false;
  Vec3f local_offset, initial_local_dir;
  float bone_length = 0.0f, mass = 0.1f, stiffness = 1.0f, drag_force = 0.45f, gravity_power = 0.15f, hit_radius = 0.025f;
  Vec3f world_head, current_tail, prev_tail;
  Quatf world_rotation;
};

struct NaiveAvatarF32 {
  std::vector<std::unique_ptr<NaiveBoneF32>> bones;
  std::vector<NaiveColliderF32> colliders;
  Vec3f rest_com_local;
  float total_mass = 0.0f;

  void init() {
    bones.clear();
    for (std::size_t i = 0; i < kAnchorCount + kNodesPerAvatar; ++i) {
      bones.push_back(std::make_unique<NaiveBoneF32>());
    }
    NaiveBoneF32* chest = bones[0].get();
    chest->is_anchor = true;
    chest->world_head = to_vec3f(kChestRestPos);
    NaiveBoneF32* upper = bones[1].get();
    upper->is_anchor = true;
    upper->parent = chest;
    chest->children.push_back(upper);
    upper->local_offset = to_vec3f(kUpperChestRestPos) - to_vec3f(kChestRestPos);
    upper->world_head = to_vec3f(kUpperChestRestPos);

    total_mass = 0.0f;
    Vec3f com_sum{0.0f, 0.0f, 0.0f};
    for (std::size_t k = 0; k < kNodesPerAvatar; ++k) {
      const NodeSpec& sp = kNodeSpecs[k];
      NaiveBoneF32* b = bones[kAnchorCount + k].get();
      b->bone_length = static_cast<float>(sp.rest_length_m);
      b->mass = static_cast<float>(sp.mass_kg);
      b->stiffness = static_cast<float>(sp.stiffness);
      b->drag_force = static_cast<float>(sp.drag_force);
      b->gravity_power = static_cast<float>(sp.gravity_power);
      b->hit_radius = static_cast<float>(sp.hit_radius_m);
      Vec3f ro = to_vec3f(sp.rest_offset);
      b->initial_local_dir = normalize_safe(ro);
      if (sp.parent_node == kParentUpperChest) {
        b->parent = upper;
        upper->children.push_back(b);
        b->local_offset = to_vec3f(sp.anchor_base);
        b->world_head = upper->world_head + b->local_offset;
      } else {
        NaiveBoneF32* p = bones[kAnchorCount + static_cast<std::size_t>(sp.parent_node)].get();
        b->parent = p;
        p->children.push_back(b);
        b->world_head = p->current_tail;
      }
      b->current_tail = b->world_head + ro;
      b->prev_tail = b->current_tail;
      b->world_rotation = {1.0f, 0.0f, 0.0f, 0.0f};
      com_sum += (b->current_tail - upper->world_head) * b->mass;
      total_mass += b->mass;
    }
    rest_com_local = com_sum * (1.0f / total_mass);

    colliders.clear();
    for (const auto& cs : kColliderSpecs) {
      colliders.push_back({cs.shape, to_vec3f(cs.head), to_vec3f(cs.tail),
                           upper->world_head + to_vec3f(cs.head), upper->world_head + to_vec3f(cs.tail),
                           static_cast<float>(cs.radius_m)});
    }
  }

  void resolve_colliders(Vec3f& next_tail, float hit_r) const noexcept {
    for (const auto& col : colliders) {
      if (col.shape == ColliderShape::Sphere) {
        Vec3f d = next_tail - col.world_head;
        float d2 = length_sq(d);
        float mr = col.radius + hit_r;
        if (d2 < mr * mr) {
          float dist = std::sqrt(d2);
          Vec3f n = (dist > 1e-7f) ? (d * (1.0f / dist)) : Vec3f{0.0f, 0.0f, 1.0f};
          next_tail = col.world_head + n * mr;
        }
      } else {
        Vec3f ab = col.world_tail - col.world_head;
        float ab2 = length_sq(ab);
        float t = (ab2 > 1e-7f) ? std::clamp(dot(next_tail - col.world_head, ab) / ab2, 0.0f, 1.0f) : 0.0f;
        Vec3f cl = col.world_head + ab * t;
        Vec3f d = next_tail - cl;
        float d2 = length_sq(d);
        float mr = col.radius + hit_r;
        if (d2 < mr * mr) {
          float dist = std::sqrt(d2);
          Vec3f n = (dist > 1e-7f) ? (d * (1.0f / dist)) : Vec3f{0.0f, 0.0f, 1.0f};
          next_tail = cl + n * mr;
        }
      }
    }
  }

  void traverse(NaiveBoneF32* b, float dt, Vec3f& com_sum) noexcept {
    if (!b->is_anchor) {
      NaiveBoneF32* p = b->parent;
      b->world_head = p->is_anchor ? (p->world_head + quat_rotate(p->world_rotation, b->local_offset)) : p->current_tail;
      Vec3f inertia = (b->current_tail - b->prev_tail) * (1.0f - b->drag_force);
      Vec3f rdw = quat_rotate(p->world_rotation, b->initial_local_dir);
      Vec3f stiff = rdw * (b->stiffness * b->bone_length * 18.0f * dt * dt);
      Vec3f grav = Vec3f{0.0f, -1.0f, 0.0f} * (b->gravity_power * static_cast<float>(kGravityAccel) * dt * dt);
      Vec3f nt = b->current_tail + inertia + stiff + grav;
      Vec3f dir = normalize_safe(nt - b->world_head);
      nt = b->world_head + dir * b->bone_length;
      resolve_colliders(nt, b->hit_radius);
      dir = normalize_safe(nt - b->world_head);
      nt = b->world_head + dir * b->bone_length;
      b->world_rotation = quat_normalize(quat_mul(quat_from_to(rdw, dir), p->world_rotation));
      b->prev_tail = b->current_tail;
      b->current_tail = nt;
      com_sum += (b->current_tail - bones[1]->world_head) * b->mass;
    }
    for (NaiveBoneF32* c : b->children) traverse(c, dt, com_sum);
  }

  void step(const ThoraxSample& f, float dt, Vec3f& out_com_world, float& out_com_disp) noexcept {
    NaiveBoneF32* chest = bones[0].get();
    NaiveBoneF32* upper = bones[1].get();
    chest->world_head = f.pos - upper->local_offset;
    chest->world_rotation = f.rot;
    upper->world_head = f.pos;
    upper->world_rotation = f.rot;
    for (auto& c : colliders) {
      c.world_head = f.pos + quat_rotate(f.rot, c.local_head);
      c.world_tail = f.pos + quat_rotate(f.rot, c.local_tail);
    }
    Vec3f com_sum{0.0f, 0.0f, 0.0f};
    traverse(chest, dt, com_sum);
    Vec3f com_loc = com_sum * (1.0f / total_mass);
    out_com_world = f.pos + com_loc;
    out_com_disp = length(com_loc - quat_rotate(f.rot, rest_com_local));
  }
};

// AVX2 f32 rsqrt ATG Solver (exact same kernel as ATG_SOFTBODY_AVX2_500DANCE_002)
inline __m256 avx2_rsqrt_nr1(__m256 x) noexcept {
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 three_half = _mm256_set1_ps(1.5f);
  __m256 y = _mm256_rsqrt_ps(x);
  __m256 xyy = _mm256_mul_ps(_mm256_mul_ps(x, y), y);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(half, xyy, three_half));
}

inline float avx2_hsum_ps(__m256 v) noexcept {
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  __m128 shuf = _mm_movehdup_ps(sum);
  __m128 sums = _mm_add_ps(sum, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

inline float avx2_hmax_ps(__m256 v) noexcept {
  __m128 mx = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  __m128 shuf = _mm_movehdup_ps(mx);
  mx = _mm_max_ps(mx, shuf);
  shuf = _mm_movehl_ps(shuf, mx);
  return _mm_cvtss_f32(_mm_max_ss(mx, shuf));
}

struct AtgAvx2F32 {
  static constexpr std::size_t kTileSize = 64;
  std::size_t instances = 0;
  std::size_t padded_instances = 0;

  AlignedBuffer32<float> px, py, pz, vx, vy, vz, valid_mask;
  std::array<int, kNodesPerAvatar> parent_slot{};
  std::array<float, kNodesPerAvatar> anchor_bx{}, anchor_by{}, anchor_bz{};
  std::array<float, kNodesPerAvatar> rest_ox{}, rest_oy{}, rest_oz{};
  std::array<float, kNodesPerAvatar> rest_len{}, max_stretch_len{}, max_stretch_len2{}, mass{}, gamma_par{}, gamma_perp{};
  float total_mass = 0.0f, inv_total_mass = 0.0f;
  Vec3f rest_com_local{};

  bool init_with_cfl_gate(std::size_t num_instances, double dt_sec, double nu_stokes) {
    instances = num_instances;
    padded_instances = ((num_instances + 7) / 8) * 8;
    if (!check_cfl_gate(dt_sec, nu_stokes)) return false;

    const std::size_t total = kNodesPerAvatar * padded_instances;
    px.assign(total, 0.0f); py.assign(total, 0.0f); pz.assign(total, 0.0f);
    vx.assign(total, 0.0f); vy.assign(total, 0.0f); vz.assign(total, 0.0f);
    valid_mask.assign(padded_instances, 0.0f);
    for (std::size_t i = 0; i < instances; ++i) valid_mask[i] = 1.0f;

    const double nu_par_si = nu_stokes * 1e-4;
    const double nu_perp_si = 0.65 * nu_stokes * 1e-4;
    total_mass = 0.0f;
    Vec3f com_sum{0.0f, 0.0f, 0.0f};
    std::array<Vec3f, kNodesPerAvatar> rpw{};

    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      const NodeSpec& sp = kNodeSpecs[s];
      parent_slot[s] = sp.parent_node;
      anchor_bx[s] = static_cast<float>(sp.anchor_base.x);
      anchor_by[s] = static_cast<float>(sp.anchor_base.y);
      anchor_bz[s] = static_cast<float>(sp.anchor_base.z);
      rest_ox[s] = static_cast<float>(sp.rest_offset.x);
      rest_oy[s] = static_cast<float>(sp.rest_offset.y);
      rest_oz[s] = static_cast<float>(sp.rest_offset.z);
      rest_len[s] = static_cast<float>(sp.rest_length_m);
      max_stretch_len[s] = static_cast<float>(sp.rest_length_m * 1.12);
      max_stretch_len2[s] = max_stretch_len[s] * max_stretch_len[s];
      mass[s] = static_cast<float>(sp.mass_kg);
      const double inv_l2 = 1.0 / (sp.rest_length_m * sp.rest_length_m);
      gamma_par[s] = static_cast<float>(2.0 * nu_par_si * inv_l2);
      gamma_perp[s] = static_cast<float>(2.0 * nu_perp_si * inv_l2);

      Vec3f pw = (sp.parent_node == kParentUpperChest)
                     ? (to_vec3f(kUpperChestRestPos) + to_vec3f(sp.anchor_base) + to_vec3f(sp.rest_offset))
                     : (rpw[static_cast<std::size_t>(sp.parent_node)] + to_vec3f(sp.rest_offset));
      rpw[s] = pw;
      com_sum += (pw - to_vec3f(kUpperChestRestPos)) * mass[s];
      total_mass += mass[s];
      const std::size_t base = s * padded_instances;
      for (std::size_t i = 0; i < padded_instances; ++i) {
        px[base + i] = pw.x;
        py[base + i] = pw.y;
        pz[base + i] = pw.z;
      }
    }
    inv_total_mass = 1.0f / total_mass;
    rest_com_local = com_sum * inv_total_mass;
    return true;
  }

  void step(const ThoraxSample& f, float dt, float& out_com_disp, float& out_energy,
            Vec3f& out_av0_com_world, Vec3f& out_av0_rest_com_world) noexcept {
    const Vec3f up_pos = f.pos, up_vel = f.vel;
    const Quatf up_rot = f.rot;

    const Vec3f cap_a = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[0].head));
    const Vec3f cap_b = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[0].tail));
    const Vec3f cap_ab = cap_b - cap_a;
    const float cap_inv_len2 = 1.0f / (length_sq(cap_ab) + 1e-12f);
    const float cap_min_r = static_cast<float>(kColliderSpecs[0].radius_m + kHitRadiusM);
    const float cap_min_r2 = cap_min_r * cap_min_r;

    const Vec3f sph_l = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[1].head));
    const float sph_l_r = static_cast<float>(kColliderSpecs[1].radius_m + kHitRadiusM);
    const float sph_l_r2 = sph_l_r * sph_l_r;

    const Vec3f sph_r = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[2].head));
    const float sph_r_r = static_cast<float>(kColliderSpecs[2].radius_m + kHitRadiusM);
    const float sph_r_r2 = sph_r_r * sph_r_r;

    std::array<Vec3f, kNodesPerAvatar> r_rest_slot{}, anchor_slot{};
    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      r_rest_slot[s] = quat_rotate(up_rot, {rest_ox[s], rest_oy[s], rest_oz[s]});
      anchor_slot[s] = up_pos + quat_rotate(up_rot, {anchor_bx[s], anchor_by[s], anchor_bz[s]});
    }
    const Vec3f rest_com_rot = quat_rotate(up_rot, rest_com_local);
    out_av0_rest_com_world = up_pos + rest_com_rot;

    const __m256 v_dt = _mm256_set1_ps(dt);
    const __m256 v_omega2 = _mm256_set1_ps(static_cast<float>(18.0 * kStiffness));
    const __m256 v_stretch_k = _mm256_set1_ps(65.0f);
    const __m256 v_gx = _mm256_set1_ps(0.0f);
    const __m256 v_gy = _mm256_set1_ps(static_cast<float>(-kGravityPower * kGravityAccel));
    const __m256 v_gz = _mm256_set1_ps(0.0f);
    const __m256 v_eps = _mm256_set1_ps(1e-12f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_half = _mm256_set1_ps(0.5f);

    const __m256 v_up_px = _mm256_set1_ps(up_pos.x), v_up_py = _mm256_set1_ps(up_pos.y), v_up_pz = _mm256_set1_ps(up_pos.z);
    const __m256 v_up_vx = _mm256_set1_ps(up_vel.x), v_up_vy = _mm256_set1_ps(up_vel.y), v_up_vz = _mm256_set1_ps(up_vel.z);

    const __m256 v_cap_ax = _mm256_set1_ps(cap_a.x), v_cap_ay = _mm256_set1_ps(cap_a.y), v_cap_az = _mm256_set1_ps(cap_a.z);
    const __m256 v_cap_abx = _mm256_set1_ps(cap_ab.x), v_cap_aby = _mm256_set1_ps(cap_ab.y), v_cap_abz = _mm256_set1_ps(cap_ab.z);
    const __m256 v_cap_inv_l2 = _mm256_set1_ps(cap_inv_len2), v_cap_r = _mm256_set1_ps(cap_min_r), v_cap_r2 = _mm256_set1_ps(cap_min_r2);

    const __m256 v_slx = _mm256_set1_ps(sph_l.x), v_sly = _mm256_set1_ps(sph_l.y), v_slz = _mm256_set1_ps(sph_l.z);
    const __m256 v_sl_r = _mm256_set1_ps(sph_l_r), v_sl_r2 = _mm256_set1_ps(sph_l_r2);
    const __m256 v_srx = _mm256_set1_ps(sph_r.x), v_sry = _mm256_set1_ps(sph_r.y), v_srz = _mm256_set1_ps(sph_r.z);
    const __m256 v_sr_r = _mm256_set1_ps(sph_r_r), v_sr_r2 = _mm256_set1_ps(sph_r_r2);

    const __m256 v_inv_tm = _mm256_set1_ps(inv_total_mass);
    const __m256 v_rcx = _mm256_set1_ps(rest_com_rot.x), v_rcy = _mm256_set1_ps(rest_com_rot.y), v_rcz = _mm256_set1_ps(rest_com_rot.z);

    float* __restrict px_ptr = px.data();
    float* __restrict py_ptr = py.data();
    float* __restrict pz_ptr = pz.data();
    float* __restrict vx_ptr = vx.data();
    float* __restrict vy_ptr = vy.data();
    float* __restrict vz_ptr = vz.data();
    const float* __restrict vm_ptr = valid_mask.data();

    const std::size_t stride = padded_instances;
    __m256 v_energy_sum = _mm256_setzero_ps();
    __m256 v_max_com_disp = _mm256_setzero_ps();

    for (std::size_t tile_start = 0; tile_start < stride; tile_start += kTileSize) {
      const std::size_t tile_end = std::min(tile_start + kTileSize, stride);
      for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
        const int p_slot = parent_slot[s];
        const bool is_root = (p_slot < 0);
        const __m256 v_rxr = _mm256_set1_ps(r_rest_slot[s].x), v_ryr = _mm256_set1_ps(r_rest_slot[s].y), v_rzr = _mm256_set1_ps(r_rest_slot[s].z);
        const __m256 v_Lr = _mm256_set1_ps(rest_len[s]), v_gp = _mm256_set1_ps(gamma_par[s]), v_gq = _mm256_set1_ps(gamma_perp[s]);
        const __m256 v_ms = _mm256_set1_ps(max_stretch_len[s]), v_ms2 = _mm256_set1_ps(max_stretch_len2[s]);
        const __m256 v_ax = _mm256_set1_ps(anchor_slot[s].x), v_ay = _mm256_set1_ps(anchor_slot[s].y), v_az = _mm256_set1_ps(anchor_slot[s].z);

        const float* __restrict p_px = is_root ? nullptr : (px_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_py = is_root ? nullptr : (py_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_pz = is_root ? nullptr : (pz_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_vx = is_root ? nullptr : (vx_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_vy = is_root ? nullptr : (vy_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_vz = is_root ? nullptr : (vz_ptr + static_cast<std::size_t>(p_slot) * stride);

        float* __restrict d_px = px_ptr + s * stride;
        float* __restrict d_py = py_ptr + s * stride;
        float* __restrict d_pz = pz_ptr + s * stride;
        float* __restrict d_vx = vx_ptr + s * stride;
        float* __restrict d_vy = vy_ptr + s * stride;
        float* __restrict d_vz = vz_ptr + s * stride;

        for (std::size_t i = tile_start; i < tile_end; i += 8) {
          const __m256 par_x = is_root ? v_ax : _mm256_load_ps(p_px + i);
          const __m256 par_y = is_root ? v_ay : _mm256_load_ps(p_py + i);
          const __m256 par_z = is_root ? v_az : _mm256_load_ps(p_pz + i);
          const __m256 par_vx = is_root ? v_up_vx : _mm256_load_ps(p_vx + i);
          const __m256 par_vy = is_root ? v_up_vy : _mm256_load_ps(p_vy + i);
          const __m256 par_vz = is_root ? v_up_vz : _mm256_load_ps(p_vz + i);

          __m256 x = _mm256_load_ps(d_px + i), y = _mm256_load_ps(d_py + i), z = _mm256_load_ps(d_pz + i);
          __m256 vx_i = _mm256_load_ps(d_vx + i), vy_i = _mm256_load_ps(d_vy + i), vz_i = _mm256_load_ps(d_vz + i);

          const __m256 rx = _mm256_sub_ps(x, par_x), ry = _mm256_sub_ps(y, par_y), rz = _mm256_sub_ps(z, par_z);
          const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, v_eps)));
          const __m256 inv_d = avx2_rsqrt_nr1(r2);
          const __m256 dist = _mm256_mul_ps(r2, inv_d);
          const __m256 ux = _mm256_mul_ps(rx, inv_d), uy = _mm256_mul_ps(ry, inv_d), uz = _mm256_mul_ps(rz, inv_d);

          const __m256 rvx = _mm256_sub_ps(vx_i, par_vx), rvy = _mm256_sub_ps(vy_i, par_vy), rvz = _mm256_sub_ps(vz_i, par_vz);
          const __m256 vdu = _mm256_fmadd_ps(rvx, ux, _mm256_fmadd_ps(rvy, uy, _mm256_mul_ps(rvz, uz)));
          const __m256 vpx = _mm256_mul_ps(vdu, ux), vpy = _mm256_mul_ps(vdu, uy), vpz = _mm256_mul_ps(vdu, uz);
          const __m256 sf = _mm256_mul_ps(v_stretch_k, _mm256_sub_ps(v_Lr, dist));

          const __m256 dax = _mm256_fmadd_ps(v_gp, vpx, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvx, vpx)));
          const __m256 day = _mm256_fmadd_ps(v_gp, vpy, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvy, vpy)));
          const __m256 daz = _mm256_fmadd_ps(v_gp, vpz, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvz, vpz)));

          const __m256 ax = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_omega2, _mm256_sub_ps(v_rxr, rx), _mm256_mul_ps(sf, ux)), dax), v_gx);
          const __m256 ay = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_omega2, _mm256_sub_ps(v_ryr, ry), _mm256_mul_ps(sf, uy)), day), v_gy);
          const __m256 az = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_omega2, _mm256_sub_ps(v_rzr, rz), _mm256_mul_ps(sf, uz)), daz), v_gz);

          vx_i = _mm256_fmadd_ps(ax, v_dt, vx_i); vy_i = _mm256_fmadd_ps(ay, v_dt, vy_i); vz_i = _mm256_fmadd_ps(az, v_dt, vz_i);
          x = _mm256_fmadd_ps(vx_i, v_dt, x); y = _mm256_fmadd_ps(vy_i, v_dt, y); z = _mm256_fmadd_ps(vz_i, v_dt, z);

          // Capsule
          {
            const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(
                _mm256_fmadd_ps(_mm256_sub_ps(x, v_cap_ax), v_cap_abx,
                                _mm256_fmadd_ps(_mm256_sub_ps(y, v_cap_ay), v_cap_aby,
                                                _mm256_mul_ps(_mm256_sub_ps(z, v_cap_az), v_cap_abz))),
                v_cap_inv_l2)));
            const __m256 dx = _mm256_sub_ps(x, _mm256_fmadd_ps(v_cap_abx, t, v_cap_ax));
            const __m256 dy = _mm256_sub_ps(y, _mm256_fmadd_ps(v_cap_aby, t, v_cap_ay));
            const __m256 dz = _mm256_sub_ps(z, _mm256_fmadd_ps(v_cap_abz, t, v_cap_az));
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 hm = _mm256_cmp_ps(d2, v_cap_r2, _CMP_LT_OQ);
            if (_mm256_movemask_ps(hm) != 0) {
              const __m256 icd = avx2_rsqrt_nr1(d2);
              const __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(v_cap_r, _mm256_mul_ps(d2, icd)));
              const __m256 push = _mm256_mul_ps(pen, icd);
              x = _mm256_fmadd_ps(dx, push, x); y = _mm256_fmadd_ps(dy, push, y); z = _mm256_fmadd_ps(dz, push, z);
              const __m256 vn = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(vx_i, v_up_vx), dx,
                  _mm256_fmadd_ps(_mm256_sub_ps(vy_i, v_up_vy), dy, _mm256_mul_ps(_mm256_sub_ps(vz_i, v_up_vz), dz))), icd);
              const __m256 vc = _mm256_mul_ps(_mm256_and_ps(hm, _mm256_min_ps(v_zero, vn)), icd);
              vx_i = _mm256_fnmadd_ps(dx, vc, vx_i); vy_i = _mm256_fnmadd_ps(dy, vc, vy_i); vz_i = _mm256_fnmadd_ps(dz, vc, vz_i);
            }
          }
          // Sphere L
          {
            const __m256 dx = _mm256_sub_ps(x, v_slx), dy = _mm256_sub_ps(y, v_sly), dz = _mm256_sub_ps(z, v_slz);
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 hm = _mm256_cmp_ps(d2, v_sl_r2, _CMP_LT_OQ);
            if (_mm256_movemask_ps(hm) != 0) {
              const __m256 icd = avx2_rsqrt_nr1(d2);
              const __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(v_sl_r, _mm256_mul_ps(d2, icd)));
              const __m256 push = _mm256_mul_ps(pen, icd);
              x = _mm256_fmadd_ps(dx, push, x); y = _mm256_fmadd_ps(dy, push, y); z = _mm256_fmadd_ps(dz, push, z);
              const __m256 vn = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(vx_i, v_up_vx), dx,
                  _mm256_fmadd_ps(_mm256_sub_ps(vy_i, v_up_vy), dy, _mm256_mul_ps(_mm256_sub_ps(vz_i, v_up_vz), dz))), icd);
              const __m256 vc = _mm256_mul_ps(_mm256_and_ps(hm, _mm256_min_ps(v_zero, vn)), icd);
              vx_i = _mm256_fnmadd_ps(dx, vc, vx_i); vy_i = _mm256_fnmadd_ps(dy, vc, vy_i); vz_i = _mm256_fnmadd_ps(dz, vc, vz_i);
            }
          }
          // Sphere R
          {
            const __m256 dx = _mm256_sub_ps(x, v_srx), dy = _mm256_sub_ps(y, v_sry), dz = _mm256_sub_ps(z, v_srz);
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 hm = _mm256_cmp_ps(d2, v_sr_r2, _CMP_LT_OQ);
            if (_mm256_movemask_ps(hm) != 0) {
              const __m256 icd = avx2_rsqrt_nr1(d2);
              const __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(v_sr_r, _mm256_mul_ps(d2, icd)));
              const __m256 push = _mm256_mul_ps(pen, icd);
              x = _mm256_fmadd_ps(dx, push, x); y = _mm256_fmadd_ps(dy, push, y); z = _mm256_fmadd_ps(dz, push, z);
              const __m256 vn = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(vx_i, v_up_vx), dx,
                  _mm256_fmadd_ps(_mm256_sub_ps(vy_i, v_up_vy), dy, _mm256_mul_ps(_mm256_sub_ps(vz_i, v_up_vz), dz))), icd);
              const __m256 vc = _mm256_mul_ps(_mm256_and_ps(hm, _mm256_min_ps(v_zero, vn)), icd);
              vx_i = _mm256_fnmadd_ps(dx, vc, vx_i); vy_i = _mm256_fnmadd_ps(dy, vc, vy_i); vz_i = _mm256_fnmadd_ps(dz, vc, vz_i);
            }
          }
          // Outer stretch
          {
            const __m256 ex = _mm256_sub_ps(x, par_x), ey = _mm256_sub_ps(y, par_y), ez = _mm256_sub_ps(z, par_z);
            const __m256 e2 = _mm256_fmadd_ps(ex, ex, _mm256_fmadd_ps(ey, ey, _mm256_fmadd_ps(ez, ez, v_eps)));
            const __m256 om = _mm256_cmp_ps(e2, v_ms2, _CMP_GT_OQ);
            if (_mm256_movemask_ps(om) != 0) {
              const __m256 ied = avx2_rsqrt_nr1(e2);
              const __m256 over = _mm256_max_ps(v_zero, _mm256_sub_ps(_mm256_mul_ps(e2, ied), v_ms));
              const __m256 pull = _mm256_mul_ps(over, ied);
              x = _mm256_fnmadd_ps(ex, pull, x); y = _mm256_fnmadd_ps(ey, pull, y); z = _mm256_fnmadd_ps(ez, pull, z);
            }
          }

          _mm256_store_ps(d_px + i, x); _mm256_store_ps(d_py + i, y); _mm256_store_ps(d_pz + i, z);
          _mm256_store_ps(d_vx + i, vx_i); _mm256_store_ps(d_vy + i, vy_i); _mm256_store_ps(d_vz + i, vz_i);
        }
      }

      for (std::size_t i = tile_start; i < tile_end; i += 8) {
        const __m256 vm = _mm256_load_ps(vm_ptr + i);
        __m256 cx = _mm256_setzero_ps(), cy = _mm256_setzero_ps(), cz = _mm256_setzero_ps();
        for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
          const std::size_t idx = s * stride + i;
          const __m256 m = _mm256_set1_ps(mass[s]);
          const __m256 lx = _mm256_sub_ps(_mm256_load_ps(px_ptr + idx), v_up_px);
          const __m256 ly = _mm256_sub_ps(_mm256_load_ps(py_ptr + idx), v_up_py);
          const __m256 lz = _mm256_sub_ps(_mm256_load_ps(pz_ptr + idx), v_up_pz);
          const __m256 vx_i = _mm256_load_ps(vx_ptr + idx), vy_i = _mm256_load_ps(vy_ptr + idx), vz_i = _mm256_load_ps(vz_ptr + idx);
          cx = _mm256_fmadd_ps(lx, m, cx); cy = _mm256_fmadd_ps(ly, m, cy); cz = _mm256_fmadd_ps(lz, m, cz);
          const __m256 v2 = _mm256_fmadd_ps(vx_i, vx_i, _mm256_fmadd_ps(vy_i, vy_i, _mm256_mul_ps(vz_i, vz_i)));
          v_energy_sum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, m), vm), v2, v_energy_sum);
        }
        const __m256 com_x = _mm256_mul_ps(cx, v_inv_tm), com_y = _mm256_mul_ps(cy, v_inv_tm), com_z = _mm256_mul_ps(cz, v_inv_tm);
        if (i == 0) {
          out_av0_com_world = {up_pos.x + _mm_cvtss_f32(_mm256_castps256_ps128(com_x)),
                               up_pos.y + _mm_cvtss_f32(_mm256_castps256_ps128(com_y)),
                               up_pos.z + _mm_cvtss_f32(_mm256_castps256_ps128(com_z))};
        }
        const __m256 dcx = _mm256_sub_ps(com_x, v_rcx), dcy = _mm256_sub_ps(com_y, v_rcy), dcz = _mm256_sub_ps(com_z, v_rcz);
        const __m256 disp = _mm256_mul_ps(_mm256_sqrt_ps(_mm256_fmadd_ps(dcx, dcx, _mm256_fmadd_ps(dcy, dcy, _mm256_mul_ps(dcz, dcz)))), vm);
        v_max_com_disp = _mm256_max_ps(v_max_com_disp, disp);
      }
    }
    out_com_disp = avx2_hmax_ps(v_max_com_disp);
    out_energy = avx2_hsum_ps(v_energy_sum);
  }
};

#pragma pack(push, 1)
struct DumpHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t instances;
  std::uint32_t nodes_per_avatar;
  std::uint32_t frames;
  std::uint32_t fps;
  float dt_sec;
  float nu_stokes;
  float cfl_dt_max;
  float cfl_ratio;
  std::uint32_t cfl_pass;
  float bench_avg_us;
};

struct FrameMeta {
  std::uint32_t step;
  float time_sec;
  float upper_chest_pos[3];
  float upper_chest_rot[4]; // w, x, y, z
  float cap_a[3];
  float cap_b[3];
  float cap_r;
  float sph_l[3];
  float sph_l_r;
  float sph_r[3];
  float sph_r_r;
  float atg_max_com_disp_m;
  float atg_total_energy_j;
  float atg_av0_com_world[3];
  float atg_av0_rest_com_world[3];
  float base_av0_nodes[6][3];
  float base_av0_com_world[3];
  float base_av0_com_disp_m;
};
#pragma pack(pop)

} // namespace

int main() {
  constexpr std::size_t kInstances = 500;
  constexpr std::size_t kFrames = 600; // 10.0 sec @ 60 Hz
  constexpr std::uint32_t kFps = 60;
  constexpr double kDt = 0.0166666667;
  constexpr double kNu = 50.0;

  std::filesystem::create_directories("./bench/out");
  const std::string out_path = "./bench/out/frames_500dance.bin";

  AtgAvx2F32 atg;
  if (!atg.init_with_cfl_gate(kInstances, kDt, kNu)) {
    std::cerr << "CFL gate HOLD: aborting dump.\n";
    return 1;
  }
  NaiveAvatarF32 base0;
  base0.init();

  std::ofstream ofs(out_path, std::ios::binary);
  if (!ofs) {
    std::cerr << "Failed to open " << out_path << "\n";
    return 1;
  }

  DumpHeader hdr{};
  std::memcpy(hdr.magic, "ATGDMP01", 8);
  hdr.version = 1;
  hdr.instances = static_cast<std::uint32_t>(kInstances);
  hdr.nodes_per_avatar = static_cast<std::uint32_t>(kNodesPerAvatar);
  hdr.frames = static_cast<std::uint32_t>(kFrames);
  hdr.fps = kFps;
  hdr.dt_sec = static_cast<float>(kDt);
  hdr.nu_stokes = static_cast<float>(kNu);
  hdr.cfl_dt_max = static_cast<float>(compute_cfl_dt_max(kNu));
  hdr.cfl_ratio = static_cast<float>(kDt / compute_cfl_dt_max(kNu));
  hdr.cfl_pass = 1;
  hdr.bench_avg_us = 20.01f; // measured from ATG_SOFTBODY_AVX2_500DANCE_002
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

  std::vector<float> packed_pos(kInstances * kNodesPerAvatar * 3);
  std::vector<float> packed_spd(kInstances * kNodesPerAvatar);
  std::vector<float> prev_pos(kInstances * kNodesPerAvatar * 3, 0.0f);

  double sum_frame_delta_mm = 0.0;
  double max_frame_delta_mm = 0.0;
  double max_com_mm = 0.0;
  double max_energy_j = 0.0;

  const float dtf = static_cast<float>(kDt);
  for (std::size_t fidx = 0; fidx < kFrames; ++fidx) {
    const ThoraxSample s = sample_idol_dance_bpm132(fidx, kDt);
    float atg_com_disp = 0.0f, atg_energy = 0.0f;
    Vec3f atg_av0_com{}, atg_av0_rest_com{};
    atg.step(s, dtf, atg_com_disp, atg_energy, atg_av0_com, atg_av0_rest_com);

    Vec3f base_com{};
    float base_com_disp = 0.0f;
    base0.step(s, dtf, base_com, base_com_disp);

    const Vec3f cap_a = s.pos + quat_rotate(s.rot, to_vec3f(kColliderSpecs[0].head));
    const Vec3f cap_b = s.pos + quat_rotate(s.rot, to_vec3f(kColliderSpecs[0].tail));
    const Vec3f sph_l = s.pos + quat_rotate(s.rot, to_vec3f(kColliderSpecs[1].head));
    const Vec3f sph_r = s.pos + quat_rotate(s.rot, to_vec3f(kColliderSpecs[2].head));

    FrameMeta meta{};
    meta.step = static_cast<std::uint32_t>(fidx);
    meta.time_sec = static_cast<float>(static_cast<double>(fidx) * kDt);
    meta.upper_chest_pos[0] = s.pos.x; meta.upper_chest_pos[1] = s.pos.y; meta.upper_chest_pos[2] = s.pos.z;
    meta.upper_chest_rot[0] = s.rot.w; meta.upper_chest_rot[1] = s.rot.x; meta.upper_chest_rot[2] = s.rot.y; meta.upper_chest_rot[3] = s.rot.z;
    meta.cap_a[0] = cap_a.x; meta.cap_a[1] = cap_a.y; meta.cap_a[2] = cap_a.z;
    meta.cap_b[0] = cap_b.x; meta.cap_b[1] = cap_b.y; meta.cap_b[2] = cap_b.z;
    meta.cap_r = static_cast<float>(kColliderSpecs[0].radius_m);
    meta.sph_l[0] = sph_l.x; meta.sph_l[1] = sph_l.y; meta.sph_l[2] = sph_l.z;
    meta.sph_l_r = static_cast<float>(kColliderSpecs[1].radius_m);
    meta.sph_r[0] = sph_r.x; meta.sph_r[1] = sph_r.y; meta.sph_r[2] = sph_r.z;
    meta.sph_r_r = static_cast<float>(kColliderSpecs[2].radius_m);
    meta.atg_max_com_disp_m = atg_com_disp;
    meta.atg_total_energy_j = atg_energy;
    meta.atg_av0_com_world[0] = atg_av0_com.x; meta.atg_av0_com_world[1] = atg_av0_com.y; meta.atg_av0_com_world[2] = atg_av0_com.z;
    meta.atg_av0_rest_com_world[0] = atg_av0_rest_com.x; meta.atg_av0_rest_com_world[1] = atg_av0_rest_com.y; meta.atg_av0_rest_com_world[2] = atg_av0_rest_com.z;
    for (std::size_t k = 0; k < kNodesPerAvatar; ++k) {
      const Vec3f& p = base0.bones[kAnchorCount + k]->current_tail;
      meta.base_av0_nodes[k][0] = p.x; meta.base_av0_nodes[k][1] = p.y; meta.base_av0_nodes[k][2] = p.z;
    }
    meta.base_av0_com_world[0] = base_com.x; meta.base_av0_com_world[1] = base_com.y; meta.base_av0_com_world[2] = base_com.z;
    meta.base_av0_com_disp_m = base_com_disp;

    ofs.write(reinterpret_cast<const char*>(&meta), sizeof(meta));

    // Pack all 500 avatars x 6 nodes (from actual AVX2 SoA arrays)
    const std::size_t stride = atg.padded_instances;
    for (std::size_t i = 0; i < kInstances; ++i) {
      for (std::size_t k = 0; k < kNodesPerAvatar; ++k) {
        const std::size_t src = k * stride + i;
        const std::size_t dst_node = i * kNodesPerAvatar + k;
        const float x = atg.px[src], y = atg.py[src], z = atg.pz[src];
        const float vx = atg.vx[src], vy = atg.vy[src], vz = atg.vz[src];
        packed_pos[dst_node * 3 + 0] = x;
        packed_pos[dst_node * 3 + 1] = y;
        packed_pos[dst_node * 3 + 2] = z;
        packed_spd[dst_node] = std::sqrt(vx * vx + vy * vy + vz * vz);
      }
    }

    if (fidx > 0) {
      double frame_max = 0.0;
      for (std::size_t n = 0; n < kInstances * kNodesPerAvatar; ++n) {
        const double dx = packed_pos[n * 3 + 0] - prev_pos[n * 3 + 0];
        const double dy = packed_pos[n * 3 + 1] - prev_pos[n * 3 + 1];
        const double dz = packed_pos[n * 3 + 2] - prev_pos[n * 3 + 2];
        const double d_mm = std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0;
        if (d_mm > frame_max) frame_max = d_mm;
      }
      sum_frame_delta_mm += frame_max;
      if (frame_max > max_frame_delta_mm) max_frame_delta_mm = frame_max;
    }
    prev_pos = packed_pos;
    if (atg_com_disp * 1000.0 > max_com_mm) max_com_mm = atg_com_disp * 1000.0;
    if (atg_energy > max_energy_j) max_energy_j = atg_energy;

    ofs.write(reinterpret_cast<const char*>(packed_pos.data()), static_cast<std::streamsize>(packed_pos.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(packed_spd.data()), static_cast<std::streamsize>(packed_spd.size() * sizeof(float)));
  }

  ofs.close();
  const auto fsize = std::filesystem::file_size(out_path);
  std::cout << "DUMP_OK path=" << out_path << " bytes=" << fsize << " frames=" << kFrames << "\n";
  std::cout << std::fixed << std::setprecision(4)
            << "SANITY mean_frame_max_delta_mm=" << (sum_frame_delta_mm / static_cast<double>(kFrames - 1))
            << " peak_frame_delta_mm=" << max_frame_delta_mm
            << " peak_com_disp_mm=" << max_com_mm
            << " peak_energy_j=" << max_energy_j << "\n";
  return 0;
}
