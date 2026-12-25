// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_AVX2_500DANCE_002
// 500-Avatar Simultaneous Idol Dance (BPM 132, 3,000 Movable Nodes, 6,000 Steps @ 60 Hz)
// Comparison:
//   1) baseline_naive_springbone_f32 : AoS float / Tree / Quat / Branching Colliders
//   2) atg_scalar_f64_prev           : SoA double scalar reference (error & perf baseline)
//   3) atg_avx2_f32_rsqrt            : SoA 32B-aligned float / AVX2 8-lane / rsqrt+NR1 /
//                                      Dist^2 non-contact mask bypass / 64-avatar L1 tiling / CFL gate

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
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {

using namespace atg_bench;

// ============================================================================
// DCE Prevention Sink
// ============================================================================
volatile double g_volatile_sink = 0.0;

inline void consume_step_observables(double com_disp, double total_energy) noexcept {
  g_volatile_sink = g_volatile_sink + (com_disp * 1e-12 + total_energy * 1e-12);
}

// ============================================================================
// CPU Brand Detection
// ============================================================================
std::string get_cpu_brand_string() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  int cpu_info[4] = {0, 0, 0, 0};
  __cpuid(cpu_info, 0x80000000);
  unsigned int max_ext = static_cast<unsigned int>(cpu_info[0]);
  if (max_ext >= 0x80000004) {
    char brand[49];
    std::memset(brand, 0, sizeof(brand));
    __cpuid(cpu_info, 0x80000002);
    std::memcpy(brand + 0, cpu_info, 16);
    __cpuid(cpu_info, 0x80000003);
    std::memcpy(brand + 16, cpu_info, 16);
    __cpuid(cpu_info, 0x80000004);
    std::memcpy(brand + 32, cpu_info, 16);
    std::string s(brand);
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
  }
#endif
  return "Unknown CPU";
}

// ============================================================================
// 32-Byte Aligned Buffer for AVX2 SoA Arrays
// ============================================================================
template <typename T>
class AlignedBuffer32 {
 public:
  AlignedBuffer32() = default;
  ~AlignedBuffer32() { reset(); }
  AlignedBuffer32(const AlignedBuffer32&) = delete;
  AlignedBuffer32& operator=(const AlignedBuffer32&) = delete;
  AlignedBuffer32(AlignedBuffer32&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
  }
  AlignedBuffer32& operator=(AlignedBuffer32&& o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = o.ptr_;
      size_ = o.size_;
      o.ptr_ = nullptr;
      o.size_ = 0;
    }
    return *this;
  }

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
  std::size_t size() const noexcept { return size_; }
  T& operator[](std::size_t i) noexcept { return ptr_[i]; }
  const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

 private:
  T* ptr_ = nullptr;
  std::size_t size_ = 0;
};

// ============================================================================
// Math Helpers (Double & Float)
// ============================================================================
struct Vec3d {
  double x = 0.0, y = 0.0, z = 0.0;
  Vec3d operator+(const Vec3d& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3d operator-(const Vec3d& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3d operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
  Vec3d& operator+=(const Vec3d& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
};

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
  Vec3f& operator+=(const Vec3f& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
};

inline Vec3d to_vec3d(const Vec3Const& c) noexcept { return {c.x, c.y, c.z}; }
inline Vec3f to_vec3f(const Vec3Const& c) noexcept {
  return {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
}
inline Vec3f to_vec3f(const Vec3d& c) noexcept {
  return {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
}

inline double dot(const Vec3d& a, const Vec3d& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot(const Vec3f& a, const Vec3f& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3d cross(const Vec3d& a, const Vec3d& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3f cross(const Vec3f& a, const Vec3f& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline double length_sq(const Vec3d& v) noexcept { return dot(v, v); }
inline double length(const Vec3d& v) noexcept { return std::sqrt(length_sq(v)); }
inline float length_sq(const Vec3f& v) noexcept { return dot(v, v); }
inline float length(const Vec3f& v) noexcept { return std::sqrt(length_sq(v)); }

inline Vec3f normalize_safe(const Vec3f& v) noexcept {
  float len = length(v);
  if (len > 1e-7f) {
    float inv = 1.0f / len;
    return {v.x * inv, v.y * inv, v.z * inv};
  }
  return {0.0f, 0.0f, 1.0f};
}

struct Quatd {
  double w = 1.0, x = 0.0, y = 0.0, z = 0.0;
};

struct Quatf {
  float w = 1.0f, x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Quatf to_quatf(const Quatd& q) noexcept {
  return {static_cast<float>(q.w), static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z)};
}

inline Quatd quat_normalize(const Quatd& q) noexcept {
  double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  if (n > 1e-12) {
    double inv = 1.0 / n;
    return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
  }
  return {1.0, 0.0, 0.0, 0.0};
}

inline Quatf quat_normalize(const Quatf& q) noexcept {
  float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  if (n > 1e-7f) {
    float inv = 1.0f / n;
    return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
  }
  return {1.0f, 0.0f, 0.0f, 0.0f};
}

inline Quatf quat_mul(const Quatf& a, const Quatf& b) noexcept {
  return {
      a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
      a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
      a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
      a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  };
}

inline Vec3d quat_rotate(const Quatd& q, const Vec3d& v) noexcept {
  Vec3d u{q.x, q.y, q.z};
  Vec3d t = cross(u, v) * 2.0;
  return v + t * q.w + cross(u, t);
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

inline Quatd quat_from_euler_xyz(double rx, double ry, double rz) noexcept {
  double cx = std::cos(rx * 0.5), sx = std::sin(rx * 0.5);
  double cy = std::cos(ry * 0.5), sy = std::sin(ry * 0.5);
  double cz = std::cos(rz * 0.5), sz = std::sin(rz * 0.5);
  return quat_normalize(Quatd{
      cx * cy * cz + sx * sy * sz,
      sx * cy * cz - cx * sy * sz,
      cx * sy * cz + sx * cy * sz,
      cx * cy * sz - sx * sy * cz,
  });
}

// ============================================================================
// Motion Track Abstraction (BVH/VMD Swappable Interface)
// ============================================================================
struct ThoraxTrackSample {
  Vec3d upper_chest_pos;
  Vec3d upper_chest_vel;
  Vec3d upper_chest_acc;
  Quatd upper_chest_rot;
};

class IThoraxMotionTrack {
 public:
  virtual ~IThoraxMotionTrack() = default;
  virtual ThoraxTrackSample sample(std::size_t step, double dt) const noexcept = 0;
};

// PROCEDURAL_IDOL_DANCE_BPM132 (Unity-chan Candy Rock Star style)
// - BPM 132 (2.2 Hz beat): 2-beat vertical bounce + crisp pop harmonic
// - Figure-8 lateral/sagittal sway
// - Every 4 bars (16 beats = 7.2727 s): sharp turn angular acceleration & landing accent
class ProceduralIdolDanceBPM132Track final : public IThoraxMotionTrack {
 public:
  static constexpr double kBpm = 132.0;
  static constexpr double kBeatHz = kBpm / 60.0; // 2.2 Hz
  static constexpr double kTwoPi = 6.28318530717958647692;
  static constexpr double kPi = 3.14159265358979323846;

  ThoraxTrackSample sample(std::size_t step, double dt) const noexcept override {
    const double t = static_cast<double>(step) * dt;
    const double w_beat = kTwoPi * kBeatHz;       // 2-beat bounce carrier (2.2 Hz)
    const double w_half = kTwoPi * (kBeatHz * 0.5); // 1.1 Hz figure-8 lateral
    const double w_pop = kTwoPi * (kBeatHz * 2.0);  // 4.4 Hz crisp bounce harmonic

    // 1. 2-beat vertical bounce
    const double ay1 = 0.042;
    const double ay2 = 0.010;
    double dy = ay1 * std::sin(w_beat * t) + ay2 * std::sin(w_pop * t + 0.35);
    double vy = ay1 * w_beat * std::cos(w_beat * t) + ay2 * w_pop * std::cos(w_pop * t + 0.35);
    double ay = -ay1 * w_beat * w_beat * std::sin(w_beat * t) - ay2 * w_pop * w_pop * std::sin(w_pop * t + 0.35);

    // 2. Figure-8 sway: X = A * sin(w_half * t), Z = B * sin(2 * w_half * t)
    const double ax_sway = 0.032;
    const double az_sway = 0.018;
    double dx = ax_sway * std::sin(w_half * t);
    double vx = ax_sway * w_half * std::cos(w_half * t);
    double ax = -ax_sway * w_half * w_half * std::sin(w_half * t);

    double dz = az_sway * std::sin(w_beat * t);
    double vz = az_sway * w_beat * std::cos(w_beat * t);
    double az = -az_sway * w_beat * w_beat * std::sin(w_beat * t);

    // 3. Every 4 bars (16 beats = 7.2727 s): sharp turn angular acceleration + step accent
    const double four_bar_period = 16.0 / kBeatHz;
    const double tau = std::fmod(t, four_bar_period);
    double turn_yaw = 0.0;
    double turn_pitch = 0.0;
    double turn_roll = 0.0;
    if (tau < 0.45) {
      // Smooth 450 ms rapid spin-turn pulse (peak yaw rate ~ 4.2 rad/s, sharp angular accel)
      const double u = tau / 0.45;
      const double s = std::sin(kPi * u);
      const double s2 = s * s;
      turn_yaw = 0.95 * s2;
      turn_roll = 0.16 * std::sin(kTwoPi * u);
      turn_pitch = 0.09 * s;
      // Landing step impulse during turn
      dy -= 0.012 * s;
      vy -= 0.012 * (kPi / 0.45) * std::cos(kPi * u);
      ay += 0.012 * (kPi / 0.45) * (kPi / 0.45) * s;
    }

    const double base_pitch = 0.06 * std::sin(w_beat * t);
    const double base_yaw = 0.18 * std::sin(w_half * t);
    const double base_roll = 0.08 * std::cos(w_half * t);

    ThoraxTrackSample out;
    out.upper_chest_pos = {
        kUpperChestRestPos.x + dx,
        kUpperChestRestPos.y + dy,
        kUpperChestRestPos.z + dz,
    };
    out.upper_chest_vel = {vx, vy, vz};
    out.upper_chest_acc = {ax, ay, az};
    out.upper_chest_rot = quat_from_euler_xyz(base_pitch + turn_pitch, base_yaw + turn_yaw, base_roll + turn_roll);
    return out;
  }
};

// Pre-sampled track buffer (matches how a baked BVH/VMD clip is consumed at runtime)
std::vector<ThoraxTrackSample> bake_motion_track(const IThoraxMotionTrack& track, std::size_t steps, double dt) {
  std::vector<ThoraxTrackSample> frames(steps);
  for (std::size_t s = 0; s < steps; ++s) {
    frames[s] = track.sample(s, dt);
  }
  return frames;
}

// ============================================================================
// Implementation 1: baseline_naive_springbone_f32
// AoS float / Pointer Tree Traversal / Quaternion Update / Branching Colliders
// ============================================================================
struct NaiveColliderF32 {
  ColliderShape shape;
  Vec3f local_head;
  Vec3f local_tail;
  Vec3f world_head;
  Vec3f world_tail;
  float radius;
};

struct NaiveBoneF32 {
  int id = -1;
  NaiveBoneF32* parent = nullptr;
  std::vector<NaiveBoneF32*> children;

  bool is_anchor = false;
  Vec3f local_offset;
  Vec3f initial_local_dir;
  float bone_length = 0.0f;
  float mass = 0.1f;
  float stiffness = static_cast<float>(kStiffness);
  float drag_force = static_cast<float>(kDragForce);
  float gravity_power = static_cast<float>(kGravityPower);
  float hit_radius = static_cast<float>(kHitRadiusM);

  Vec3f world_head;
  Vec3f current_tail;
  Vec3f prev_tail;
  Quatf local_rotation;
  Quatf world_rotation;
};

struct NaiveAvatarF32 {
  std::vector<std::unique_ptr<NaiveBoneF32>> bones;
  std::vector<NaiveColliderF32> colliders;
  Vec3f rest_com_local;
  float total_mass = 0.0f;

  void init() {
    bones.clear();
    bones.reserve(kAnchorCount + kNodesPerAvatar);
    for (std::size_t i = 0; i < kAnchorCount + kNodesPerAvatar; ++i) {
      bones.push_back(std::make_unique<NaiveBoneF32>());
      bones[i]->id = static_cast<int>(i);
    }

    NaiveBoneF32* chest = bones[0].get();
    chest->is_anchor = true;
    chest->world_head = to_vec3f(kChestRestPos);
    chest->current_tail = to_vec3f(kUpperChestRestPos);
    chest->prev_tail = chest->current_tail;

    NaiveBoneF32* upper = bones[1].get();
    upper->is_anchor = true;
    upper->parent = chest;
    chest->children.push_back(upper);
    upper->local_offset = to_vec3f(kUpperChestRestPos) - to_vec3f(kChestRestPos);
    upper->world_head = to_vec3f(kUpperChestRestPos);
    upper->current_tail = upper->world_head;
    upper->prev_tail = upper->world_head;

    total_mass = 0.0f;
    Vec3f com_sum{0.0f, 0.0f, 0.0f};
    for (std::size_t k = 0; k < kNodesPerAvatar; ++k) {
      const NodeSpec& spec = kNodeSpecs[k];
      NaiveBoneF32* b = bones[kAnchorCount + k].get();
      b->is_anchor = false;
      b->bone_length = static_cast<float>(spec.rest_length_m);
      b->mass = static_cast<float>(spec.mass_kg);
      b->stiffness = static_cast<float>(spec.stiffness);
      b->drag_force = static_cast<float>(spec.drag_force);
      b->gravity_power = static_cast<float>(spec.gravity_power);
      b->hit_radius = static_cast<float>(spec.hit_radius_m);

      Vec3f rest_off = to_vec3f(spec.rest_offset);
      b->initial_local_dir = normalize_safe(rest_off);

      if (spec.parent_node == kParentUpperChest) {
        b->parent = upper;
        upper->children.push_back(b);
        b->local_offset = to_vec3f(spec.anchor_base);
        b->world_head = upper->world_head + b->local_offset;
      } else {
        NaiveBoneF32* p = bones[kAnchorCount + static_cast<std::size_t>(spec.parent_node)].get();
        b->parent = p;
        p->children.push_back(b);
        b->local_offset = to_vec3f(kNodeSpecs[static_cast<std::size_t>(spec.parent_node)].rest_offset);
        b->world_head = p->current_tail;
      }
      b->current_tail = b->world_head + rest_off;
      b->prev_tail = b->current_tail;
      b->world_rotation = {1.0f, 0.0f, 0.0f, 0.0f};
      b->local_rotation = {1.0f, 0.0f, 0.0f, 0.0f};

      com_sum += (b->current_tail - upper->world_head) * b->mass;
      total_mass += b->mass;
    }
    rest_com_local = com_sum * (1.0f / total_mass);

    colliders.clear();
    colliders.reserve(kCollidersPerAvatar);
    for (std::size_t c = 0; c < kCollidersPerAvatar; ++c) {
      const ColliderSpec& cs = kColliderSpecs[c];
      NaiveColliderF32 nc;
      nc.shape = cs.shape;
      nc.local_head = to_vec3f(cs.head);
      nc.local_tail = to_vec3f(cs.tail);
      nc.world_head = upper->world_head + nc.local_head;
      nc.world_tail = upper->world_head + nc.local_tail;
      nc.radius = static_cast<float>(cs.radius_m);
      colliders.push_back(nc);
    }
  }

  void resolve_colliders_naive(Vec3f& next_tail, float hit_radius) const noexcept {
    for (const NaiveColliderF32& col : colliders) {
      if (col.shape == ColliderShape::Sphere) {
        Vec3f diff = next_tail - col.world_head;
        float dist_sq = length_sq(diff);
        float min_r = col.radius + hit_radius;
        if (dist_sq < min_r * min_r) {
          float dist = std::sqrt(dist_sq);
          Vec3f normal = (dist > 1e-7f) ? (diff * (1.0f / dist)) : Vec3f{0.0f, 0.0f, 1.0f};
          next_tail = col.world_head + normal * min_r;
        }
      } else if (col.shape == ColliderShape::Capsule) {
        Vec3f ab = col.world_tail - col.world_head;
        float ab_len_sq = length_sq(ab);
        float t = 0.0f;
        if (ab_len_sq > 1e-7f) {
          t = dot(next_tail - col.world_head, ab) / ab_len_sq;
          if (t < 0.0f) t = 0.0f;
          else if (t > 1.0f) t = 1.0f;
        }
        Vec3f closest = col.world_head + ab * t;
        Vec3f diff = next_tail - closest;
        float dist_sq = length_sq(diff);
        float min_r = col.radius + hit_radius;
        if (dist_sq < min_r * min_r) {
          float dist = std::sqrt(dist_sq);
          Vec3f normal = (dist > 1e-7f) ? (diff * (1.0f / dist)) : Vec3f{0.0f, 0.0f, 1.0f};
          next_tail = closest + normal * min_r;
        }
      }
    }
  }

  void traverse_and_step(NaiveBoneF32* bone, float dt, Vec3f& com_accum, float& energy_accum) noexcept {
    if (!bone->is_anchor) {
      NaiveBoneF32* parent = bone->parent;
      if (parent->is_anchor) {
        bone->world_head = parent->world_head + quat_rotate(parent->world_rotation, bone->local_offset);
      } else {
        bone->world_head = parent->current_tail;
      }

      Vec3f inertia = (bone->current_tail - bone->prev_tail) * (1.0f - bone->drag_force);
      Vec3f rest_dir_world = quat_rotate(parent->world_rotation, bone->initial_local_dir);
      Vec3f stiffness_disp = rest_dir_world * (bone->stiffness * bone->bone_length * 18.0f * dt * dt);
      Vec3f gravity_disp = Vec3f{static_cast<float>(kGravityDir[0]), static_cast<float>(kGravityDir[1]),
                                 static_cast<float>(kGravityDir[2])} *
                           (bone->gravity_power * static_cast<float>(kGravityAccel) * dt * dt);

      Vec3f next_tail = bone->current_tail + inertia + stiffness_disp + gravity_disp;

      Vec3f dir = normalize_safe(next_tail - bone->world_head);
      next_tail = bone->world_head + dir * bone->bone_length;

      resolve_colliders_naive(next_tail, bone->hit_radius);

      dir = normalize_safe(next_tail - bone->world_head);
      next_tail = bone->world_head + dir * bone->bone_length;

      Quatf delta_q = quat_from_to(rest_dir_world, dir);
      bone->world_rotation = quat_normalize(quat_mul(delta_q, parent->world_rotation));
      bone->local_rotation = delta_q;

      Vec3f vel = (next_tail - bone->current_tail) * (1.0f / dt);
      energy_accum += 0.5f * bone->mass * length_sq(vel);

      bone->prev_tail = bone->current_tail;
      bone->current_tail = next_tail;

      com_accum += (bone->current_tail - bones[1]->world_head) * bone->mass;
    }

    for (NaiveBoneF32* child : bone->children) {
      traverse_and_step(child, dt, com_accum, energy_accum);
    }
  }

  void step(const ThoraxTrackSample& frame, float dt, double& out_com_disp, double& out_energy,
            bool& out_has_nan_inf) noexcept {
    NaiveBoneF32* chest = bones[0].get();
    NaiveBoneF32* upper = bones[1].get();
    const Vec3f up_pos = to_vec3f(frame.upper_chest_pos);
    const Quatf up_rot = to_quatf(frame.upper_chest_rot);
    chest->world_head = up_pos - upper->local_offset;
    chest->world_rotation = up_rot;
    upper->world_head = up_pos;
    upper->world_rotation = up_rot;

    for (NaiveColliderF32& col : colliders) {
      col.world_head = up_pos + quat_rotate(up_rot, col.local_head);
      col.world_tail = up_pos + quat_rotate(up_rot, col.local_tail);
    }

    Vec3f com_accum{0.0f, 0.0f, 0.0f};
    float energy_accum = 0.0f;
    traverse_and_step(chest, dt, com_accum, energy_accum);

    Vec3f com_local = com_accum * (1.0f / total_mass);
    Vec3f rest_com_rot = quat_rotate(up_rot, rest_com_local);
    float disp = length(com_local - rest_com_rot);
    out_com_disp = static_cast<double>(disp);
    out_energy = static_cast<double>(energy_accum);

    if (!std::isfinite(disp) || !std::isfinite(energy_accum)) {
      out_has_nan_inf = true;
    }
    for (std::size_t k = 0; k < kNodesPerAvatar; ++k) {
      const Vec3f& p = bones[kAnchorCount + k]->current_tail;
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        out_has_nan_inf = true;
      }
    }
  }
};

// ============================================================================
// Implementation 2: atg_scalar_f64_prev (Double Scalar Reference)
// ============================================================================
struct AtgScalarF64 {
  std::size_t instances = 0;
  std::size_t total_nodes = 0;
  double nu_parallel_st = 50.0;
  double nu_perp_st = 32.5;

  std::vector<double> px, py, pz;
  std::vector<double> vx, vy, vz;

  std::array<int, kNodesPerAvatar> parent_slot{};
  std::array<double, kNodesPerAvatar> anchor_bx{}, anchor_by{}, anchor_bz{};
  std::array<double, kNodesPerAvatar> rest_ox{}, rest_oy{}, rest_oz{};
  std::array<double, kNodesPerAvatar> rest_len{};
  std::array<double, kNodesPerAvatar> mass{};
  std::array<double, kNodesPerAvatar> gamma_par{};
  std::array<double, kNodesPerAvatar> gamma_perp{};

  double total_mass = 0.0;
  Vec3d rest_com_local{};

  bool init_with_cfl_gate(std::size_t num_instances, double dt_sec, double nu_stokes) {
    instances = num_instances;
    total_nodes = num_instances * kNodesPerAvatar;
    nu_parallel_st = nu_stokes;
    nu_perp_st = 0.65 * nu_stokes;

    const double nu_max = std::max(nu_parallel_st, nu_perp_st);
    if (!check_cfl_gate(dt_sec, nu_max)) {
      return false;
    }

    px.assign(total_nodes, 0.0);
    py.assign(total_nodes, 0.0);
    pz.assign(total_nodes, 0.0);
    vx.assign(total_nodes, 0.0);
    vy.assign(total_nodes, 0.0);
    vz.assign(total_nodes, 0.0);

    const double nu_par_si = nu_parallel_st * 1e-4;
    const double nu_perp_si = nu_perp_st * 1e-4;

    total_mass = 0.0;
    Vec3d com_sum{0.0, 0.0, 0.0};
    std::array<Vec3d, kNodesPerAvatar> rest_pos_world{};

    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      const NodeSpec& sp = kNodeSpecs[s];
      parent_slot[s] = sp.parent_node;
      anchor_bx[s] = sp.anchor_base.x;
      anchor_by[s] = sp.anchor_base.y;
      anchor_bz[s] = sp.anchor_base.z;
      rest_ox[s] = sp.rest_offset.x;
      rest_oy[s] = sp.rest_offset.y;
      rest_oz[s] = sp.rest_offset.z;
      rest_len[s] = sp.rest_length_m;
      mass[s] = sp.mass_kg;

      const double inv_l2 = 1.0 / (sp.rest_length_m * sp.rest_length_m);
      gamma_par[s] = 2.0 * nu_par_si * inv_l2;
      gamma_perp[s] = 2.0 * nu_perp_si * inv_l2;

      Vec3d p_world = (sp.parent_node == kParentUpperChest)
                          ? (to_vec3d(kUpperChestRestPos) + to_vec3d(sp.anchor_base) + to_vec3d(sp.rest_offset))
                          : (rest_pos_world[static_cast<std::size_t>(sp.parent_node)] + to_vec3d(sp.rest_offset));
      rest_pos_world[s] = p_world;
      com_sum += (p_world - to_vec3d(kUpperChestRestPos)) * sp.mass_kg;
      total_mass += sp.mass_kg;

      const std::size_t base = s * instances;
      for (std::size_t i = 0; i < instances; ++i) {
        px[base + i] = p_world.x;
        py[base + i] = p_world.y;
        pz[base + i] = p_world.z;
      }
    }
    rest_com_local = com_sum * (1.0 / total_mass);
    return true;
  }

  void step(const ThoraxTrackSample& frame, double dt, double& out_com_disp, double& out_total_energy,
            bool& out_has_nan_inf, Vec3d* out_avatar0_com_local = nullptr) noexcept {
    const Vec3d up_pos = frame.upper_chest_pos;
    const Vec3d up_vel = frame.upper_chest_vel;
    const Quatd up_rot = frame.upper_chest_rot;

    const Vec3d cap_a = up_pos + quat_rotate(up_rot, to_vec3d(kColliderSpecs[0].head));
    const Vec3d cap_b = up_pos + quat_rotate(up_rot, to_vec3d(kColliderSpecs[0].tail));
    const Vec3d cap_ab = cap_b - cap_a;
    const double cap_inv_len2 = 1.0 / (length_sq(cap_ab) + 1e-18);
    const double cap_min_r = kColliderSpecs[0].radius_m + kHitRadiusM;

    const Vec3d sph_l = up_pos + quat_rotate(up_rot, to_vec3d(kColliderSpecs[1].head));
    const double sph_l_min_r = kColliderSpecs[1].radius_m + kHitRadiusM;

    const Vec3d sph_r = up_pos + quat_rotate(up_rot, to_vec3d(kColliderSpecs[2].head));
    const double sph_r_min_r = kColliderSpecs[2].radius_m + kHitRadiusM;

    const double gx = kGravityDir[0] * kGravityPower * kGravityAccel;
    const double gy = kGravityDir[1] * kGravityPower * kGravityAccel;
    const double gz = kGravityDir[2] * kGravityPower * kGravityAccel;

    constexpr double kOmega2 = 18.0 * kStiffness;
    constexpr double kStretchK = 65.0;
    constexpr double kEps = 1e-18;

    const std::size_t n = instances;
    double* __restrict px_ptr = px.data();
    double* __restrict py_ptr = py.data();
    double* __restrict pz_ptr = pz.data();
    double* __restrict vx_ptr = vx.data();
    double* __restrict vy_ptr = vy.data();
    double* __restrict vz_ptr = vz.data();

    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      const std::size_t dst_base = s * n;
      const int p_slot = parent_slot[s];
      const Vec3d r_rest = quat_rotate(up_rot, {rest_ox[s], rest_oy[s], rest_oz[s]});
      const double L_rest = rest_len[s];
      const double g_par = gamma_par[s];
      const double g_perp = gamma_perp[s];
      const double max_stretch_len = L_rest * 1.12;
      const Vec3d anchor_world = up_pos + quat_rotate(up_rot, {anchor_bx[s], anchor_by[s], anchor_bz[s]});

      const double* __restrict p_px = (p_slot >= 0) ? (px_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_py = (p_slot >= 0) ? (py_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_pz = (p_slot >= 0) ? (pz_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_vx = (p_slot >= 0) ? (vx_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_vy = (p_slot >= 0) ? (vy_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_vz = (p_slot >= 0) ? (vz_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;

      double* __restrict d_px = px_ptr + dst_base;
      double* __restrict d_py = py_ptr + dst_base;
      double* __restrict d_pz = pz_ptr + dst_base;
      double* __restrict d_vx = vx_ptr + dst_base;
      double* __restrict d_vy = vy_ptr + dst_base;
      double* __restrict d_vz = vz_ptr + dst_base;

      const bool is_root_child = (p_slot < 0);

      for (std::size_t i = 0; i < n; ++i) {
        const double par_x = is_root_child ? anchor_world.x : p_px[i];
        const double par_y = is_root_child ? anchor_world.y : p_py[i];
        const double par_z = is_root_child ? anchor_world.z : p_pz[i];
        const double par_vx = is_root_child ? up_vel.x : p_vx[i];
        const double par_vy = is_root_child ? up_vel.y : p_vy[i];
        const double par_vz = is_root_child ? up_vel.z : p_vz[i];

        double x = d_px[i], y = d_py[i], z = d_pz[i];
        double vx_i = d_vx[i], vy_i = d_vy[i], vz_i = d_vz[i];

        const double rx = x - par_x;
        const double ry = y - par_y;
        const double rz = z - par_z;
        const double dist = std::sqrt(rx * rx + ry * ry + rz * rz + kEps);
        const double inv_dist = 1.0 / dist;
        const double ux = rx * inv_dist;
        const double uy = ry * inv_dist;
        const double uz = rz * inv_dist;

        const double rvx = vx_i - par_vx;
        const double rvy = vy_i - par_vy;
        const double rvz = vz_i - par_vz;
        const double v_dot_u = rvx * ux + rvy * uy + rvz * uz;

        const double vpar_x = v_dot_u * ux;
        const double vpar_y = v_dot_u * uy;
        const double vpar_z = v_dot_u * uz;

        const double stretch_err = L_rest - dist;
        const double ax = kOmega2 * (r_rest.x - rx) + kStretchK * stretch_err * ux -
                          (g_par * vpar_x + g_perp * (rvx - vpar_x)) + gx;
        const double ay = kOmega2 * (r_rest.y - ry) + kStretchK * stretch_err * uy -
                          (g_par * vpar_y + g_perp * (rvy - vpar_y)) + gy;
        const double az = kOmega2 * (r_rest.z - rz) + kStretchK * stretch_err * uz -
                          (g_par * vpar_z + g_perp * (rvz - vpar_z)) + gz;

        vx_i += ax * dt;
        vy_i += ay * dt;
        vz_i += az * dt;
        x += vx_i * dt;
        y += vy_i * dt;
        z += vz_i * dt;

        // Capsule
        {
          const double t_raw = ((x - cap_a.x) * cap_ab.x + (y - cap_a.y) * cap_ab.y + (z - cap_a.z) * cap_ab.z) * cap_inv_len2;
          const double t = std::min(1.0, std::max(0.0, t_raw));
          const double dx = x - (cap_a.x + cap_ab.x * t);
          const double dy = y - (cap_a.y + cap_ab.y * t);
          const double dz = z - (cap_a.z + cap_ab.z * t);
          const double cd = std::sqrt(dx * dx + dy * dy + dz * dz + kEps);
          const double pen = std::max(0.0, cap_min_r - cd);
          const double push = pen / cd;
          x += dx * push;
          y += dy * push;
          z += dz * push;
          const double vn = ((vx_i - up_vel.x) * dx + (vy_i - up_vel.y) * dy + (vz_i - up_vel.z) * dz) / cd;
          const double active = (pen > 0.0) ? 1.0 : 0.0;
          const double v_corr = active * std::min(0.0, vn) / cd;
          vx_i -= dx * v_corr;
          vy_i -= dy * v_corr;
          vz_i -= dz * v_corr;
        }
        // Sphere L
        {
          const double dx = x - sph_l.x;
          const double dy = y - sph_l.y;
          const double dz = z - sph_l.z;
          const double cd = std::sqrt(dx * dx + dy * dy + dz * dz + kEps);
          const double pen = std::max(0.0, sph_l_min_r - cd);
          const double push = pen / cd;
          x += dx * push;
          y += dy * push;
          z += dz * push;
          const double vn = ((vx_i - up_vel.x) * dx + (vy_i - up_vel.y) * dy + (vz_i - up_vel.z) * dz) / cd;
          const double active = (pen > 0.0) ? 1.0 : 0.0;
          const double v_corr = active * std::min(0.0, vn) / cd;
          vx_i -= dx * v_corr;
          vy_i -= dy * v_corr;
          vz_i -= dz * v_corr;
        }
        // Sphere R
        {
          const double dx = x - sph_r.x;
          const double dy = y - sph_r.y;
          const double dz = z - sph_r.z;
          const double cd = std::sqrt(dx * dx + dy * dy + dz * dz + kEps);
          const double pen = std::max(0.0, sph_r_min_r - cd);
          const double push = pen / cd;
          x += dx * push;
          y += dy * push;
          z += dz * push;
          const double vn = ((vx_i - up_vel.x) * dx + (vy_i - up_vel.y) * dy + (vz_i - up_vel.z) * dz) / cd;
          const double active = (pen > 0.0) ? 1.0 : 0.0;
          const double v_corr = active * std::min(0.0, vn) / cd;
          vx_i -= dx * v_corr;
          vy_i -= dy * v_corr;
          vz_i -= dz * v_corr;
        }
        // Clothing outer stretch
        {
          const double ex = x - par_x;
          const double ey = y - par_y;
          const double ez = z - par_z;
          const double ed = std::sqrt(ex * ex + ey * ey + ez * ez + kEps);
          const double over = std::max(0.0, ed - max_stretch_len);
          const double pull = over / ed;
          x -= ex * pull;
          y -= ey * pull;
          z -= ez * pull;
        }

        d_px[i] = x;
        d_py[i] = y;
        d_pz[i] = z;
        d_vx[i] = vx_i;
        d_vy[i] = vy_i;
        d_vz[i] = vz_i;
      }
    }

    const Vec3d rest_com_rot = quat_rotate(up_rot, rest_com_local);
    double total_energy = 0.0;
    double max_com_disp = 0.0;
    bool has_bad = false;
    const double inv_total_mass = 1.0 / total_mass;

    for (std::size_t i = 0; i < n; ++i) {
      double cx = 0.0, cy = 0.0, cz = 0.0;
      for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
        const std::size_t idx = s * n + i;
        const double m = mass[s];
        const double lx = px_ptr[idx] - up_pos.x;
        const double ly = py_ptr[idx] - up_pos.y;
        const double lz = pz_ptr[idx] - up_pos.z;
        const double vx_i = vx_ptr[idx];
        const double vy_i = vy_ptr[idx];
        const double vz_i = vz_ptr[idx];
        cx += lx * m;
        cy += ly * m;
        cz += lz * m;
        total_energy += 0.5 * m * (vx_i * vx_i + vy_i * vy_i + vz_i * vz_i);
        if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz) ||
            !std::isfinite(vx_i) || !std::isfinite(vy_i) || !std::isfinite(vz_i)) {
          has_bad = true;
        }
      }
      const Vec3d com_loc{cx * inv_total_mass, cy * inv_total_mass, cz * inv_total_mass};
      if (i == 0 && out_avatar0_com_local) *out_avatar0_com_local = com_loc;
      const double disp = length(com_loc - rest_com_rot);
      if (disp > max_com_disp) max_com_disp = disp;
    }

    out_com_disp = max_com_disp;
    out_total_energy = total_energy;
    if (has_bad || !std::isfinite(total_energy) || !std::isfinite(max_com_disp)) {
      out_has_nan_inf = true;
    }
  }
};

// ============================================================================
// Implementation 3: atg_avx2_f32_rsqrt
// SoA 32-byte aligned float / AVX2 __m256 8-lane / _mm256_rsqrt_ps + 1 NR /
// Non-contact dist^2 mask bypass / 64-avatar L1 cache blocking / CFL gate
// ============================================================================
inline __m256 avx2_rsqrt_nr1(__m256 x) noexcept {
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 three_half = _mm256_set1_ps(1.5f);
  __m256 y = _mm256_rsqrt_ps(x);
  // y = y * (1.5 - 0.5 * x * y * y) -> ~23-bit IEEE-754 float accuracy
  __m256 xyy = _mm256_mul_ps(_mm256_mul_ps(x, y), y);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(half, xyy, three_half));
}

inline float avx2_hsum_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum);
  __m128 sums = _mm_add_ps(sum, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

inline float avx2_hmax_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 mx = _mm_max_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(mx);
  mx = _mm_max_ps(mx, shuf);
  shuf = _mm_movehl_ps(shuf, mx);
  mx = _mm_max_ss(mx, shuf);
  return _mm_cvtss_f32(mx);
}

struct AtgAvx2F32 {
  static constexpr std::size_t kTileSize = 64; // 64 avatars = 8 AVX2 vectors -> ~9 KB working set in L1d

  std::size_t instances = 0;
  std::size_t padded_instances = 0; // multiple of 8
  double nu_parallel_st = 50.0;
  double nu_perp_st = 32.5;

  // 32-byte aligned SoA arrays indexed by [slot * padded_instances + inst]
  AlignedBuffer32<float> px, py, pz;
  AlignedBuffer32<float> vx, vy, vz;
  AlignedBuffer32<float> valid_mask; // 1.0f for i < instances, 0.0f for padding lanes

  std::array<int, kNodesPerAvatar> parent_slot{};
  std::array<float, kNodesPerAvatar> anchor_bx{}, anchor_by{}, anchor_bz{};
  std::array<float, kNodesPerAvatar> rest_ox{}, rest_oy{}, rest_oz{};
  std::array<float, kNodesPerAvatar> rest_len{};
  std::array<float, kNodesPerAvatar> max_stretch_len{};
  std::array<float, kNodesPerAvatar> max_stretch_len2{};
  std::array<float, kNodesPerAvatar> mass{};
  std::array<float, kNodesPerAvatar> gamma_par{};
  std::array<float, kNodesPerAvatar> gamma_perp{};

  float total_mass = 0.0f;
  float inv_total_mass = 0.0f;
  Vec3f rest_com_local{};

  bool init_with_cfl_gate(std::size_t num_instances, double dt_sec, double nu_stokes) {
    instances = num_instances;
    padded_instances = ((num_instances + 7) / 8) * 8;
    nu_parallel_st = nu_stokes;
    nu_perp_st = 0.65 * nu_stokes;

    // Pre-execution deterministic CFL gate (exact double evaluation)
    const double nu_max = std::max(nu_parallel_st, nu_perp_st);
    if (!check_cfl_gate(dt_sec, nu_max)) {
      return false;
    }

    const std::size_t total = kNodesPerAvatar * padded_instances;
    px.assign(total, 0.0f);
    py.assign(total, 0.0f);
    pz.assign(total, 0.0f);
    vx.assign(total, 0.0f);
    vy.assign(total, 0.0f);
    vz.assign(total, 0.0f);
    valid_mask.assign(padded_instances, 0.0f);
    for (std::size_t i = 0; i < instances; ++i) valid_mask[i] = 1.0f;

    const double nu_par_si = nu_parallel_st * 1e-4;
    const double nu_perp_si = nu_perp_st * 1e-4;

    total_mass = 0.0f;
    Vec3f com_sum{0.0f, 0.0f, 0.0f};
    std::array<Vec3f, kNodesPerAvatar> rest_pos_world{};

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

      Vec3f p_world = (sp.parent_node == kParentUpperChest)
                          ? (to_vec3f(kUpperChestRestPos) + to_vec3f(sp.anchor_base) + to_vec3f(sp.rest_offset))
                          : (rest_pos_world[static_cast<std::size_t>(sp.parent_node)] + to_vec3f(sp.rest_offset));
      rest_pos_world[s] = p_world;
      com_sum += (p_world - to_vec3f(kUpperChestRestPos)) * mass[s];
      total_mass += mass[s];

      const std::size_t base = s * padded_instances;
      for (std::size_t i = 0; i < padded_instances; ++i) {
        px[base + i] = p_world.x;
        py[base + i] = p_world.y;
        pz[base + i] = p_world.z;
      }
    }
    inv_total_mass = 1.0f / total_mass;
    rest_com_local = com_sum * inv_total_mass;
    return true;
  }

  void step(const ThoraxTrackSample& frame, float dt, double& out_com_disp, double& out_total_energy,
            bool& out_has_nan_inf, Vec3f* out_avatar0_com_local = nullptr) noexcept {
    const Vec3f up_pos = to_vec3f(frame.upper_chest_pos);
    const Vec3f up_vel = to_vec3f(frame.upper_chest_vel);
    const Quatf up_rot = to_quatf(frame.upper_chest_rot);

    // Pre-transform 3 colliders once per step
    const Vec3f cap_a = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[0].head));
    const Vec3f cap_b = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[0].tail));
    const Vec3f cap_ab = cap_b - cap_a;
    const float cap_inv_len2 = 1.0f / (length_sq(cap_ab) + 1e-12f);
    const float cap_min_r = static_cast<float>(kColliderSpecs[0].radius_m + kHitRadiusM);
    const float cap_min_r2 = cap_min_r * cap_min_r;

    const Vec3f sph_l = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[1].head));
    const float sph_l_min_r = static_cast<float>(kColliderSpecs[1].radius_m + kHitRadiusM);
    const float sph_l_min_r2 = sph_l_min_r * sph_l_min_r;

    const Vec3f sph_r = up_pos + quat_rotate(up_rot, to_vec3f(kColliderSpecs[2].head));
    const float sph_r_min_r = static_cast<float>(kColliderSpecs[2].radius_m + kHitRadiusM);
    const float sph_r_min_r2 = sph_r_min_r * sph_r_min_r;

    // Pre-rotate per-slot rest offsets & anchor roots once per step
    std::array<Vec3f, kNodesPerAvatar> r_rest_slot{};
    std::array<Vec3f, kNodesPerAvatar> anchor_slot{};
    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      r_rest_slot[s] = quat_rotate(up_rot, {rest_ox[s], rest_oy[s], rest_oz[s]});
      anchor_slot[s] = up_pos + quat_rotate(up_rot, {anchor_bx[s], anchor_by[s], anchor_bz[s]});
    }

    const Vec3f rest_com_rot = quat_rotate(up_rot, rest_com_local);

    const __m256 v_dt = _mm256_set1_ps(dt);
    const __m256 v_omega2 = _mm256_set1_ps(static_cast<float>(18.0 * kStiffness));
    const __m256 v_stretch_k = _mm256_set1_ps(65.0f);
    const __m256 v_gx = _mm256_set1_ps(static_cast<float>(kGravityDir[0] * kGravityPower * kGravityAccel));
    const __m256 v_gy = _mm256_set1_ps(static_cast<float>(kGravityDir[1] * kGravityPower * kGravityAccel));
    const __m256 v_gz = _mm256_set1_ps(static_cast<float>(kGravityDir[2] * kGravityPower * kGravityAccel));
    const __m256 v_eps = _mm256_set1_ps(1e-12f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);

    const __m256 v_up_px = _mm256_set1_ps(up_pos.x);
    const __m256 v_up_py = _mm256_set1_ps(up_pos.y);
    const __m256 v_up_pz = _mm256_set1_ps(up_pos.z);
    const __m256 v_up_vx = _mm256_set1_ps(up_vel.x);
    const __m256 v_up_vy = _mm256_set1_ps(up_vel.y);
    const __m256 v_up_vz = _mm256_set1_ps(up_vel.z);

    const __m256 v_cap_ax = _mm256_set1_ps(cap_a.x);
    const __m256 v_cap_ay = _mm256_set1_ps(cap_a.y);
    const __m256 v_cap_az = _mm256_set1_ps(cap_a.z);
    const __m256 v_cap_abx = _mm256_set1_ps(cap_ab.x);
    const __m256 v_cap_aby = _mm256_set1_ps(cap_ab.y);
    const __m256 v_cap_abz = _mm256_set1_ps(cap_ab.z);
    const __m256 v_cap_inv_l2 = _mm256_set1_ps(cap_inv_len2);
    const __m256 v_cap_min_r = _mm256_set1_ps(cap_min_r);
    const __m256 v_cap_min_r2 = _mm256_set1_ps(cap_min_r2);

    const __m256 v_sph_lx = _mm256_set1_ps(sph_l.x);
    const __m256 v_sph_ly = _mm256_set1_ps(sph_l.y);
    const __m256 v_sph_lz = _mm256_set1_ps(sph_l.z);
    const __m256 v_sph_l_r = _mm256_set1_ps(sph_l_min_r);
    const __m256 v_sph_l_r2 = _mm256_set1_ps(sph_l_min_r2);

    const __m256 v_sph_rx = _mm256_set1_ps(sph_r.x);
    const __m256 v_sph_ry = _mm256_set1_ps(sph_r.y);
    const __m256 v_sph_rz = _mm256_set1_ps(sph_r.z);
    const __m256 v_sph_r_r = _mm256_set1_ps(sph_r_min_r);
    const __m256 v_sph_r_r2 = _mm256_set1_ps(sph_r_min_r2);

    const __m256 v_sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_inv_tm = _mm256_set1_ps(inv_total_mass);
    const __m256 v_rest_com_x = _mm256_set1_ps(rest_com_rot.x);
    const __m256 v_rest_com_y = _mm256_set1_ps(rest_com_rot.y);
    const __m256 v_rest_com_z = _mm256_set1_ps(rest_com_rot.z);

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
    __m256 v_bad_accum = _mm256_setzero_ps();

    // 64-avatar L1 cache blocking loop
    for (std::size_t tile_start = 0; tile_start < stride; tile_start += kTileSize) {
      const std::size_t tile_end = std::min(tile_start + kTileSize, stride);

      // Process slots 0..5 within this 64-avatar L1 tile
      for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
        const std::size_t dst_base = s * stride;
        const int p_slot = parent_slot[s];
        const bool is_root_child = (p_slot < 0);

        const __m256 v_rx_rest = _mm256_set1_ps(r_rest_slot[s].x);
        const __m256 v_ry_rest = _mm256_set1_ps(r_rest_slot[s].y);
        const __m256 v_rz_rest = _mm256_set1_ps(r_rest_slot[s].z);
        const __m256 v_L_rest = _mm256_set1_ps(rest_len[s]);
        const __m256 v_g_par = _mm256_set1_ps(gamma_par[s]);
        const __m256 v_g_perp = _mm256_set1_ps(gamma_perp[s]);
        const __m256 v_max_str = _mm256_set1_ps(max_stretch_len[s]);
        const __m256 v_max_str2 = _mm256_set1_ps(max_stretch_len2[s]);

        const __m256 v_anc_x = _mm256_set1_ps(anchor_slot[s].x);
        const __m256 v_anc_y = _mm256_set1_ps(anchor_slot[s].y);
        const __m256 v_anc_z = _mm256_set1_ps(anchor_slot[s].z);

        const float* __restrict p_px = is_root_child ? nullptr : (px_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_py = is_root_child ? nullptr : (py_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_pz = is_root_child ? nullptr : (pz_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_vx = is_root_child ? nullptr : (vx_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_vy = is_root_child ? nullptr : (vy_ptr + static_cast<std::size_t>(p_slot) * stride);
        const float* __restrict p_vz = is_root_child ? nullptr : (vz_ptr + static_cast<std::size_t>(p_slot) * stride);

        float* __restrict d_px = px_ptr + dst_base;
        float* __restrict d_py = py_ptr + dst_base;
        float* __restrict d_pz = pz_ptr + dst_base;
        float* __restrict d_vx = vx_ptr + dst_base;
        float* __restrict d_vy = vy_ptr + dst_base;
        float* __restrict d_vz = vz_ptr + dst_base;

        for (std::size_t i = tile_start; i < tile_end; i += 8) {
          const __m256 par_x = is_root_child ? v_anc_x : _mm256_load_ps(p_px + i);
          const __m256 par_y = is_root_child ? v_anc_y : _mm256_load_ps(p_py + i);
          const __m256 par_z = is_root_child ? v_anc_z : _mm256_load_ps(p_pz + i);
          const __m256 par_vx = is_root_child ? v_up_vx : _mm256_load_ps(p_vx + i);
          const __m256 par_vy = is_root_child ? v_up_vy : _mm256_load_ps(p_vy + i);
          const __m256 par_vz = is_root_child ? v_up_vz : _mm256_load_ps(p_vz + i);

          __m256 x = _mm256_load_ps(d_px + i);
          __m256 y = _mm256_load_ps(d_py + i);
          __m256 z = _mm256_load_ps(d_pz + i);
          __m256 vx_i = _mm256_load_ps(d_vx + i);
          __m256 vy_i = _mm256_load_ps(d_vy + i);
          __m256 vz_i = _mm256_load_ps(d_vz + i);

          // Relative displacement & norm via rsqrt + 1 NR
          const __m256 rx = _mm256_sub_ps(x, par_x);
          const __m256 ry = _mm256_sub_ps(y, par_y);
          const __m256 rz = _mm256_sub_ps(z, par_z);
          const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, v_eps)));
          const __m256 inv_d = avx2_rsqrt_nr1(r2);
          const __m256 dist = _mm256_mul_ps(r2, inv_d);
          const __m256 ux = _mm256_mul_ps(rx, inv_d);
          const __m256 uy = _mm256_mul_ps(ry, inv_d);
          const __m256 uz = _mm256_mul_ps(rz, inv_d);

          // Relative velocity decomposition: v_par (stretch) + v_perp (shear)
          const __m256 rvx = _mm256_sub_ps(vx_i, par_vx);
          const __m256 rvy = _mm256_sub_ps(vy_i, par_vy);
          const __m256 rvz = _mm256_sub_ps(vz_i, par_vz);
          const __m256 v_dot_u = _mm256_fmadd_ps(rvx, ux, _mm256_fmadd_ps(rvy, uy, _mm256_mul_ps(rvz, uz)));

          const __m256 vpar_x = _mm256_mul_ps(v_dot_u, ux);
          const __m256 vpar_y = _mm256_mul_ps(v_dot_u, uy);
          const __m256 vpar_z = _mm256_mul_ps(v_dot_u, uz);

          const __m256 stretch_f = _mm256_mul_ps(v_stretch_k, _mm256_sub_ps(v_L_rest, dist));

          const __m256 damp_x = _mm256_fmadd_ps(v_g_par, vpar_x, _mm256_mul_ps(v_g_perp, _mm256_sub_ps(rvx, vpar_x)));
          const __m256 damp_y = _mm256_fmadd_ps(v_g_par, vpar_y, _mm256_mul_ps(v_g_perp, _mm256_sub_ps(rvy, vpar_y)));
          const __m256 damp_z = _mm256_fmadd_ps(v_g_par, vpar_z, _mm256_mul_ps(v_g_perp, _mm256_sub_ps(rvz, vpar_z)));

          const __m256 ax = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_omega2, _mm256_sub_ps(v_rx_rest, rx),
                                                                         _mm256_mul_ps(stretch_f, ux)),
                                                        damp_x),
                                          v_gx);
          const __m256 ay = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_omega2, _mm256_sub_ps(v_ry_rest, ry),
                                                                         _mm256_mul_ps(stretch_f, uy)),
                                                        damp_y),
                                          v_gy);
          const __m256 az = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_omega2, _mm256_sub_ps(v_rz_rest, rz),
                                                                         _mm256_mul_ps(stretch_f, uz)),
                                                        damp_z),
                                          v_gz);

          // Semi-implicit Euler
          vx_i = _mm256_fmadd_ps(ax, v_dt, vx_i);
          vy_i = _mm256_fmadd_ps(ay, v_dt, vy_i);
          vz_i = _mm256_fmadd_ps(az, v_dt, vz_i);
          x = _mm256_fmadd_ps(vx_i, v_dt, x);
          y = _mm256_fmadd_ps(vy_i, v_dt, y);
          z = _mm256_fmadd_ps(vz_i, v_dt, z);

          // --- Collider 1: UpperChest_Capsule (dist^2 mask bypass) ---
          {
            const __m256 apx = _mm256_sub_ps(x, v_cap_ax);
            const __m256 apy = _mm256_sub_ps(y, v_cap_ay);
            const __m256 apz = _mm256_sub_ps(z, v_cap_az);
            const __m256 t_raw = _mm256_mul_ps(
                _mm256_fmadd_ps(apx, v_cap_abx, _mm256_fmadd_ps(apy, v_cap_aby, _mm256_mul_ps(apz, v_cap_abz))),
                v_cap_inv_l2);
            const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, t_raw));
            const __m256 dx = _mm256_sub_ps(x, _mm256_fmadd_ps(v_cap_abx, t, v_cap_ax));
            const __m256 dy = _mm256_sub_ps(y, _mm256_fmadd_ps(v_cap_aby, t, v_cap_ay));
            const __m256 dz = _mm256_sub_ps(z, _mm256_fmadd_ps(v_cap_abz, t, v_cap_az));
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 hit_mask = _mm256_cmp_ps(d2, v_cap_min_r2, _CMP_LT_OQ);
            if (_mm256_movemask_ps(hit_mask) != 0) {
              const __m256 inv_cd = avx2_rsqrt_nr1(d2);
              const __m256 cd = _mm256_mul_ps(d2, inv_cd);
              const __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(v_cap_min_r, cd));
              const __m256 push = _mm256_mul_ps(pen, inv_cd);
              x = _mm256_fmadd_ps(dx, push, x);
              y = _mm256_fmadd_ps(dy, push, y);
              z = _mm256_fmadd_ps(dz, push, z);
              const __m256 vn = _mm256_mul_ps(
                  _mm256_fmadd_ps(_mm256_sub_ps(vx_i, v_up_vx), dx,
                                  _mm256_fmadd_ps(_mm256_sub_ps(vy_i, v_up_vy), dy,
                                                  _mm256_mul_ps(_mm256_sub_ps(vz_i, v_up_vz), dz))),
                  inv_cd);
              const __m256 vn_neg = _mm256_and_ps(hit_mask, _mm256_min_ps(v_zero, vn));
              const __m256 v_corr = _mm256_mul_ps(vn_neg, inv_cd);
              vx_i = _mm256_fnmadd_ps(dx, v_corr, vx_i);
              vy_i = _mm256_fnmadd_ps(dy, v_corr, vy_i);
              vz_i = _mm256_fnmadd_ps(dz, v_corr, vz_i);
            }
          }

          // --- Collider 2: UpperChest_Sphere_L (dist^2 mask bypass) ---
          {
            const __m256 dx = _mm256_sub_ps(x, v_sph_lx);
            const __m256 dy = _mm256_sub_ps(y, v_sph_ly);
            const __m256 dz = _mm256_sub_ps(z, v_sph_lz);
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 hit_mask = _mm256_cmp_ps(d2, v_sph_l_r2, _CMP_LT_OQ);
            if (_mm256_movemask_ps(hit_mask) != 0) {
              const __m256 inv_cd = avx2_rsqrt_nr1(d2);
              const __m256 cd = _mm256_mul_ps(d2, inv_cd);
              const __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(v_sph_l_r, cd));
              const __m256 push = _mm256_mul_ps(pen, inv_cd);
              x = _mm256_fmadd_ps(dx, push, x);
              y = _mm256_fmadd_ps(dy, push, y);
              z = _mm256_fmadd_ps(dz, push, z);
              const __m256 vn = _mm256_mul_ps(
                  _mm256_fmadd_ps(_mm256_sub_ps(vx_i, v_up_vx), dx,
                                  _mm256_fmadd_ps(_mm256_sub_ps(vy_i, v_up_vy), dy,
                                                  _mm256_mul_ps(_mm256_sub_ps(vz_i, v_up_vz), dz))),
                  inv_cd);
              const __m256 vn_neg = _mm256_and_ps(hit_mask, _mm256_min_ps(v_zero, vn));
              const __m256 v_corr = _mm256_mul_ps(vn_neg, inv_cd);
              vx_i = _mm256_fnmadd_ps(dx, v_corr, vx_i);
              vy_i = _mm256_fnmadd_ps(dy, v_corr, vy_i);
              vz_i = _mm256_fnmadd_ps(dz, v_corr, vz_i);
            }
          }

          // --- Collider 3: UpperChest_Sphere_R (dist^2 mask bypass) ---
          {
            const __m256 dx = _mm256_sub_ps(x, v_sph_rx);
            const __m256 dy = _mm256_sub_ps(y, v_sph_ry);
            const __m256 dz = _mm256_sub_ps(z, v_sph_rz);
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 hit_mask = _mm256_cmp_ps(d2, v_sph_r_r2, _CMP_LT_OQ);
            if (_mm256_movemask_ps(hit_mask) != 0) {
              const __m256 inv_cd = avx2_rsqrt_nr1(d2);
              const __m256 cd = _mm256_mul_ps(d2, inv_cd);
              const __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(v_sph_r_r, cd));
              const __m256 push = _mm256_mul_ps(pen, inv_cd);
              x = _mm256_fmadd_ps(dx, push, x);
              y = _mm256_fmadd_ps(dy, push, y);
              z = _mm256_fmadd_ps(dz, push, z);
              const __m256 vn = _mm256_mul_ps(
                  _mm256_fmadd_ps(_mm256_sub_ps(vx_i, v_up_vx), dx,
                                  _mm256_fmadd_ps(_mm256_sub_ps(vy_i, v_up_vy), dy,
                                                  _mm256_mul_ps(_mm256_sub_ps(vz_i, v_up_vz), dz))),
                  inv_cd);
              const __m256 vn_neg = _mm256_and_ps(hit_mask, _mm256_min_ps(v_zero, vn));
              const __m256 v_corr = _mm256_mul_ps(vn_neg, inv_cd);
              vx_i = _mm256_fnmadd_ps(dx, v_corr, vx_i);
              vy_i = _mm256_fnmadd_ps(dy, v_corr, vy_i);
              vz_i = _mm256_fnmadd_ps(dz, v_corr, vz_i);
            }
          }

          // --- Clothing Outer-Stretch Unilateral Constraint (dist^2 mask bypass) ---
          {
            const __m256 ex = _mm256_sub_ps(x, par_x);
            const __m256 ey = _mm256_sub_ps(y, par_y);
            const __m256 ez = _mm256_sub_ps(z, par_z);
            const __m256 e2 = _mm256_fmadd_ps(ex, ex, _mm256_fmadd_ps(ey, ey, _mm256_fmadd_ps(ez, ez, v_eps)));
            const __m256 over_mask = _mm256_cmp_ps(e2, v_max_str2, _CMP_GT_OQ);
            if (_mm256_movemask_ps(over_mask) != 0) {
              const __m256 inv_ed = avx2_rsqrt_nr1(e2);
              const __m256 ed = _mm256_mul_ps(e2, inv_ed);
              const __m256 over = _mm256_max_ps(v_zero, _mm256_sub_ps(ed, v_max_str));
              const __m256 pull = _mm256_mul_ps(over, inv_ed);
              x = _mm256_fnmadd_ps(ex, pull, x);
              y = _mm256_fnmadd_ps(ey, pull, y);
              z = _mm256_fnmadd_ps(ez, pull, z);
            }
          }

          _mm256_store_ps(d_px + i, x);
          _mm256_store_ps(d_py + i, y);
          _mm256_store_ps(d_pz + i, z);
          _mm256_store_ps(d_vx + i, vx_i);
          _mm256_store_ps(d_vy + i, vy_i);
          _mm256_store_ps(d_vz + i, vz_i);
        }
      }

      // Fused L1-hot Observables & NaN/Inf check for this 64-avatar tile
      for (std::size_t i = tile_start; i < tile_end; i += 8) {
        const __m256 vm = _mm256_load_ps(vm_ptr + i);
        __m256 cx = _mm256_setzero_ps();
        __m256 cy = _mm256_setzero_ps();
        __m256 cz = _mm256_setzero_ps();

        for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
          const std::size_t idx = s * stride + i;
          const __m256 m = _mm256_set1_ps(mass[s]);
          const __m256 lx = _mm256_sub_ps(_mm256_load_ps(px_ptr + idx), v_up_px);
          const __m256 ly = _mm256_sub_ps(_mm256_load_ps(py_ptr + idx), v_up_py);
          const __m256 lz = _mm256_sub_ps(_mm256_load_ps(pz_ptr + idx), v_up_pz);
          const __m256 vx_i = _mm256_load_ps(vx_ptr + idx);
          const __m256 vy_i = _mm256_load_ps(vy_ptr + idx);
          const __m256 vz_i = _mm256_load_ps(vz_ptr + idx);

          cx = _mm256_fmadd_ps(lx, m, cx);
          cy = _mm256_fmadd_ps(ly, m, cy);
          cz = _mm256_fmadd_ps(lz, m, cz);

          const __m256 v2 = _mm256_fmadd_ps(vx_i, vx_i, _mm256_fmadd_ps(vy_i, vy_i, _mm256_mul_ps(vz_i, vz_i)));
          v_energy_sum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, m), vm), v2, v_energy_sum);

          // Single-op NaN/Inf check: !(abs(v) < +inf)
          const __m256 max_abs_p = _mm256_max_ps(
              _mm256_andnot_ps(v_sign_mask, lx),
              _mm256_max_ps(_mm256_andnot_ps(v_sign_mask, ly), _mm256_andnot_ps(v_sign_mask, lz)));
          const __m256 max_abs_v = _mm256_max_ps(
              _mm256_andnot_ps(v_sign_mask, vx_i),
              _mm256_max_ps(_mm256_andnot_ps(v_sign_mask, vy_i), _mm256_andnot_ps(v_sign_mask, vz_i)));
          const __m256 bad = _mm256_cmp_ps(_mm256_max_ps(max_abs_p, max_abs_v), v_inf, _CMP_NLT_UQ);
          v_bad_accum = _mm256_or_ps(v_bad_accum, bad);
        }

        const __m256 com_x = _mm256_mul_ps(cx, v_inv_tm);
        const __m256 com_y = _mm256_mul_ps(cy, v_inv_tm);
        const __m256 com_z = _mm256_mul_ps(cz, v_inv_tm);

        if (i == 0 && out_avatar0_com_local) {
          out_avatar0_com_local->x = _mm_cvtss_f32(_mm256_castps256_ps128(com_x));
          out_avatar0_com_local->y = _mm_cvtss_f32(_mm256_castps256_ps128(com_y));
          out_avatar0_com_local->z = _mm_cvtss_f32(_mm256_castps256_ps128(com_z));
        }

        const __m256 dcx = _mm256_sub_ps(com_x, v_rest_com_x);
        const __m256 dcy = _mm256_sub_ps(com_y, v_rest_com_y);
        const __m256 dcz = _mm256_sub_ps(com_z, v_rest_com_z);
        const __m256 disp2 = _mm256_fmadd_ps(dcx, dcx, _mm256_fmadd_ps(dcy, dcy, _mm256_mul_ps(dcz, dcz)));
        const __m256 disp = _mm256_mul_ps(_mm256_sqrt_ps(disp2), vm);
        v_max_com_disp = _mm256_max_ps(v_max_com_disp, disp);
      }
    }

    out_com_disp = static_cast<double>(avx2_hmax_ps(v_max_com_disp));
    out_total_energy = static_cast<double>(avx2_hsum_ps(v_energy_sum));
    if (_mm256_movemask_ps(v_bad_accum) != 0 || !std::isfinite(out_com_disp) || !std::isfinite(out_total_energy)) {
      out_has_nan_inf = true;
    }
  }
};

// ============================================================================
// Benchmark & Verification Harness
// ============================================================================
struct BenchResult {
  double avg_ns = 0.0;
  double p95_ns = 0.0;
  double budget_pct = 0.0;
  double throughput_nodes_sec = 0.0;
  double max_com_disp_m = 0.0;
  double max_energy_j = 0.0;
  bool nan_inf = false;
};

double compute_p95(std::vector<double>& samples) {
  if (samples.empty()) return 0.0;
  std::sort(samples.begin(), samples.end());
  const std::size_t idx = static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(samples.size()))) - 1;
  return samples[std::min(idx, samples.size() - 1)];
}

BenchResult bench_baseline_f32(const std::vector<ThoraxTrackSample>& frames, std::size_t instances, double dt) {
  std::vector<NaiveAvatarF32> avatars(instances);
  for (auto& a : avatars) a.init();
  const float dtf = static_cast<float>(dt);

  // Warmup
  for (std::size_t w = 0; w < 100; ++w) {
    double cm = 0.0, es = 0.0;
    bool bad = false;
    for (auto& a : avatars) {
      double cd = 0.0, e = 0.0;
      a.step(frames[w % frames.size()], dtf, cd, e, bad);
      if (cd > cm) cm = cd;
      es += e;
    }
    consume_step_observables(cm, es);
  }

  for (auto& a : avatars) a.init();

  BenchResult r;
  std::vector<double> step_ns;
  step_ns.reserve(frames.size());

  using Clock = std::chrono::steady_clock;
  const auto t_all0 = Clock::now();
  for (std::size_t s = 0; s < frames.size(); ++s) {
    const auto t0 = Clock::now();
    double cm = 0.0, es = 0.0;
    for (auto& a : avatars) {
      double cd = 0.0, e = 0.0;
      a.step(frames[s], dtf, cd, e, r.nan_inf);
      if (cd > cm) cm = cd;
      es += e;
    }
    if (cm > r.max_com_disp_m) r.max_com_disp_m = cm;
    if (es > r.max_energy_j) r.max_energy_j = es;
    consume_step_observables(cm, es);
    const auto t1 = Clock::now();
    step_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  const auto t_all1 = Clock::now();
  const double total_ns = std::chrono::duration<double, std::nano>(t_all1 - t_all0).count();
  r.avg_ns = total_ns / static_cast<double>(frames.size());
  r.p95_ns = compute_p95(step_ns);
  r.budget_pct = (r.avg_ns / (dt * 1e9)) * 100.0;
  r.throughput_nodes_sec = (static_cast<double>(instances * kNodesPerAvatar)) / (r.avg_ns * 1e-9);
  return r;
}

BenchResult bench_atg_f64(const std::vector<ThoraxTrackSample>& frames, std::size_t instances, double dt, double nu) {
  AtgScalarF64 sim;
  sim.init_with_cfl_gate(instances, dt, nu);

  for (std::size_t w = 0; w < 100; ++w) {
    double cd = 0.0, e = 0.0;
    bool bad = false;
    sim.step(frames[w % frames.size()], dt, cd, e, bad);
    consume_step_observables(cd, e);
  }
  sim.init_with_cfl_gate(instances, dt, nu);

  BenchResult r;
  std::vector<double> step_ns;
  step_ns.reserve(frames.size());

  using Clock = std::chrono::steady_clock;
  const auto t_all0 = Clock::now();
  for (std::size_t s = 0; s < frames.size(); ++s) {
    const auto t0 = Clock::now();
    double cd = 0.0, e = 0.0;
    sim.step(frames[s], dt, cd, e, r.nan_inf);
    if (cd > r.max_com_disp_m) r.max_com_disp_m = cd;
    if (e > r.max_energy_j) r.max_energy_j = e;
    consume_step_observables(cd, e);
    const auto t1 = Clock::now();
    step_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  const auto t_all1 = Clock::now();
  const double total_ns = std::chrono::duration<double, std::nano>(t_all1 - t_all0).count();
  r.avg_ns = total_ns / static_cast<double>(frames.size());
  r.p95_ns = compute_p95(step_ns);
  r.budget_pct = (r.avg_ns / (dt * 1e9)) * 100.0;
  r.throughput_nodes_sec = (static_cast<double>(instances * kNodesPerAvatar)) / (r.avg_ns * 1e-9);
  return r;
}

BenchResult bench_atg_avx2_f32(const std::vector<ThoraxTrackSample>& frames, std::size_t instances, double dt, double nu) {
  AtgAvx2F32 sim;
  sim.init_with_cfl_gate(instances, dt, nu);
  const float dtf = static_cast<float>(dt);

  for (std::size_t w = 0; w < 100; ++w) {
    double cd = 0.0, e = 0.0;
    bool bad = false;
    sim.step(frames[w % frames.size()], dtf, cd, e, bad);
    consume_step_observables(cd, e);
  }
  sim.init_with_cfl_gate(instances, dt, nu);

  BenchResult r;
  std::vector<double> step_ns;
  step_ns.reserve(frames.size());

  using Clock = std::chrono::steady_clock;
  const auto t_all0 = Clock::now();
  for (std::size_t s = 0; s < frames.size(); ++s) {
    const auto t0 = Clock::now();
    double cd = 0.0, e = 0.0;
    sim.step(frames[s], dtf, cd, e, r.nan_inf);
    if (cd > r.max_com_disp_m) r.max_com_disp_m = cd;
    if (e > r.max_energy_j) r.max_energy_j = e;
    consume_step_observables(cd, e);
    const auto t1 = Clock::now();
    step_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  const auto t_all1 = Clock::now();
  const double total_ns = std::chrono::duration<double, std::nano>(t_all1 - t_all0).count();
  r.avg_ns = total_ns / static_cast<double>(frames.size());
  r.p95_ns = compute_p95(step_ns);
  r.budget_pct = (r.avg_ns / (dt * 1e9)) * 100.0;
  r.throughput_nodes_sec = (static_cast<double>(instances * kNodesPerAvatar)) / (r.avg_ns * 1e-9);
  return r;
}

struct AccuracyReport {
  double max_node_pos_err_mm_all_steps = 0.0;
  double max_node_pos_err_mm_final_step = 0.0;
  double max_com_vec_err_mm_all_steps = 0.0;
  double final_com_vec_err_mm = 0.0;
  double max_com_disp_diff_mm = 0.0;
  bool nan_inf_f64 = false;
  bool nan_inf_f32 = false;
};

AccuracyReport verify_accuracy_vs_f64(const std::vector<ThoraxTrackSample>& frames, std::size_t instances, double dt,
                                      double nu) {
  AtgScalarF64 ref;
  AtgAvx2F32 opt;
  ref.init_with_cfl_gate(instances, dt, nu);
  opt.init_with_cfl_gate(instances, dt, nu);
  const float dtf = static_cast<float>(dt);

  AccuracyReport rep;
  for (std::size_t step = 0; step < frames.size(); ++step) {
    double cd64 = 0.0, e64 = 0.0;
    double cd32 = 0.0, e32 = 0.0;
    Vec3d com64{};
    Vec3f com32{};
    ref.step(frames[step], dt, cd64, e64, rep.nan_inf_f64, &com64);
    opt.step(frames[step], dtf, cd32, e32, rep.nan_inf_f32, &com32);

    const double com_vec_err_mm =
        length(Vec3d{com64.x - static_cast<double>(com32.x), com64.y - static_cast<double>(com32.y),
                     com64.z - static_cast<double>(com32.z)}) *
        1000.0;
    if (com_vec_err_mm > rep.max_com_vec_err_mm_all_steps) rep.max_com_vec_err_mm_all_steps = com_vec_err_mm;
    const double com_disp_diff_mm = std::abs(cd64 - cd32) * 1000.0;
    if (com_disp_diff_mm > rep.max_com_disp_diff_mm) rep.max_com_disp_diff_mm = com_disp_diff_mm;

    double step_max_node_mm = 0.0;
    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      const std::size_t b64 = s * ref.instances;
      const std::size_t b32 = s * opt.padded_instances;
      for (std::size_t i = 0; i < instances; ++i) {
        const double dx = ref.px[b64 + i] - static_cast<double>(opt.px[b32 + i]);
        const double dy = ref.py[b64 + i] - static_cast<double>(opt.py[b32 + i]);
        const double dz = ref.pz[b64 + i] - static_cast<double>(opt.pz[b32 + i]);
        const double err_mm = std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0;
        if (err_mm > step_max_node_mm) step_max_node_mm = err_mm;
      }
    }
    if (step_max_node_mm > rep.max_node_pos_err_mm_all_steps) {
      rep.max_node_pos_err_mm_all_steps = step_max_node_mm;
    }
    if (step + 1 == frames.size()) {
      rep.max_node_pos_err_mm_final_step = step_max_node_mm;
      rep.final_com_vec_err_mm = com_vec_err_mm;
    }
  }
  return rep;
}

} // namespace

int main() {
  constexpr std::size_t kInstances = 500; // 500 avatars = 3,000 movable nodes
  constexpr std::size_t kSteps = 6000;    // 60 Hz x 100 sec
  constexpr double kDt = 0.0166666667;
  constexpr double kNuBench = 50.0;

  std::cout << "=== BUILD_ENV ===\n";
  std::cout << "CPU: " << get_cpu_brand_string() << "\n";
#if defined(_MSC_VER)
  std::cout << "Compiler: MSVC _MSC_FULL_VER=" << _MSC_FULL_VER << " (x64)\n";
#endif
  std::cout << "MotionProfile: PROCEDURAL_IDOL_DANCE_BPM132 (500 avatars = 3000 nodes, 6000 steps @ 60 Hz, nu=50.0 St)\n\n";

  // 1. CFL Gate Check (nu=50 PASS / nu=5000 HOLD)
  std::cout << "=== CFL_GATE_CHECK ===\n";
  for (double nu : {50.0, 5000.0}) {
    const double dt_max = compute_cfl_dt_max(nu);
    const bool pass = check_cfl_gate(kDt, nu);
    AtgAvx2F32 probe;
    const bool init_ok = probe.init_with_cfl_gate(kInstances, kDt, nu);
    std::cout << "nu=" << std::fixed << std::setprecision(1) << nu
              << " | dt_max=" << std::setprecision(6) << dt_max
              << " | dt=" << kDt
              << " | ratio=" << std::setprecision(4) << (kDt / dt_max)
              << " | gate=" << (pass ? "PASS" : "HOLD")
              << " | avx2_init=" << (init_ok ? "ALLOWED" : "BLOCKED_HOLD") << "\n";
  }
  std::cout << "\n";

  // Bake motion track once (BVH/VMD compatible)
  ProceduralIdolDanceBPM132Track track;
  const std::vector<ThoraxTrackSample> frames = bake_motion_track(track, kSteps, kDt);

  // 2. Accuracy Verification (atg_avx2_f32_rsqrt vs atg_scalar_f64_prev)
  const AccuracyReport acc = verify_accuracy_vs_f64(frames, kInstances, kDt, kNuBench);
  std::cout << "=== ACCURACY_VS_F64 ===\n";
  std::cout << std::fixed << std::setprecision(6)
            << "max_node_pos_err_mm_all_steps=" << acc.max_node_pos_err_mm_all_steps << "\n"
            << "max_node_pos_err_mm_final_step=" << acc.max_node_pos_err_mm_final_step << "\n"
            << "max_com_vec_err_mm_all_steps=" << acc.max_com_vec_err_mm_all_steps << "\n"
            << "final_com_vec_err_mm=" << acc.final_com_vec_err_mm << "\n"
            << "max_com_disp_diff_mm=" << acc.max_com_disp_diff_mm << "\n"
            << "nan_inf_f64=" << (acc.nan_inf_f64 ? "YES" : "NO")
            << " | nan_inf_f32=" << (acc.nan_inf_f32 ? "YES" : "NO") << "\n\n";

  // 3. Timed 500-Avatar Dance Benchmarks
  const BenchResult r_base = bench_baseline_f32(frames, kInstances, kDt);
  const BenchResult r_f64 = bench_atg_f64(frames, kInstances, kDt, kNuBench);
  const BenchResult r_avx2 = bench_atg_avx2_f32(frames, kInstances, kDt, kNuBench);

  std::cout << "=== BENCH_RESULTS_500DANCE ===\n";
  std::cout << "impl | avg_ns | p95_ns | budget_60hz_pct | speedup_vs_base | speedup_vs_f64 | nodes_per_sec | max_com_disp_m | max_energy_j | nan_inf\n";

  auto print_row = [&](const char* name, const BenchResult& r) {
    std::cout << name << " | "
              << std::fixed << std::setprecision(2) << r.avg_ns << " | "
              << r.p95_ns << " | "
              << std::setprecision(3) << r.budget_pct << "% | "
              << std::setprecision(2) << (r_base.avg_ns / r.avg_ns) << "x | "
              << (r_f64.avg_ns / r.avg_ns) << "x | "
              << std::scientific << std::setprecision(3) << r.throughput_nodes_sec << " | "
              << std::fixed << std::setprecision(6) << r.max_com_disp_m << " | "
              << std::setprecision(4) << r.max_energy_j << " | "
              << (r.nan_inf ? "YES" : "NO") << "\n";
  };

  print_row("baseline_naive_springbone_f32", r_base);
  print_row("atg_scalar_f64_prev", r_f64);
  print_row("atg_avx2_f32_rsqrt", r_avx2);

  std::cout << "\nDCE_SINK=" << std::scientific << std::setprecision(6) << g_volatile_sink << "\n";
  return 0;
}
