// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_500DANCE_FRILL_TAIL_STRESS_005
// 500 Avatars x 40 Movable Nodes = 20,000 Movable Nodes:
//   - Slots  0..5  : bust_lr (6 nodes, VRM 1.0 VRMC_springBone read-only topology)
//   - Slots  6..29 : idol_frill_skirt (24 nodes = 8 radial strands x 3 tiers + pelvis/thigh colliders + lateral coupling)
//   - Slots 30..33 : waist_ribbon_lr (4 nodes = L/R x 2)
//   - Slots 34..39 : animal_tail (6 nodes, heterogeneous Cat 180 / Dog 160 / Fox 125 / Raccoon 35 via branchless SoA)
// Benchmarks Baseline AoS f32 vs ATG AVX2 f32 rsqrt (2,000 steps), verifies f64 L2 accuracy & CFL gate,
// and dumps 600 real frames (10.0s @ 60Hz) to ./bench/out/frames_20k_frill_tail.bin.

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
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {

using namespace atg_bench;

constexpr std::size_t kInstances = 500;
constexpr std::size_t kNodesPerAv20k = 40;
constexpr std::size_t kTotalNodes20k = kInstances * kNodesPerAv20k; // 20,000
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

volatile double g_sink = 0.0;
inline void consume_obs(double com, double energy) noexcept {
  g_sink = g_sink + (com * 1e-12 + energy * 1e-12);
}

enum TailSpecies : std::uint8_t {
  SPECIES_CAT = 0,     // 180 (36%)
  SPECIES_DOG = 1,     // 160 (32%)
  SPECIES_FOX = 2,     // 125 (25%)
  SPECIES_RACCOON = 3, //  35 ( 7%)
};

struct SpeciesProfile {
  const char* name;
  double seg_len_m;
  double nu_stokes;
  double omega2;
  double mass_kg;
  double drag_force_base; // for naive baseline
  double curl_y;          // natural upward/curl rest bias
};

inline constexpr std::array<SpeciesProfile, 4> kSpeciesProfiles = {{
    {"Cat",     0.095, 18.0, 16.0, 0.022, 0.30,  0.032}, // lithe, whip-like curl
    {"Dog",     0.075, 35.0, 34.0, 0.035, 0.42,  0.045}, // bouncy, energetic
    {"Fox",     0.115, 75.0, 12.0, 0.055, 0.58, -0.012}, // long fluffy, heavy delayed wave
    {"Raccoon", 0.090, 60.0, 18.0, 0.048, 0.52, -0.005}, // thick ringed, med-high viscosity
}};

// Deterministic shuffle with exact counts (180/160/125/35) and Fox/Raccoon hero placement in front row
std::array<std::uint8_t, kInstances> build_species_distribution() {
  std::array<std::uint8_t, kInstances> sp{};
  std::size_t idx = 0;
  for (int i = 0; i < 180; ++i) sp[idx++] = SPECIES_CAT;
  for (int i = 0; i < 160; ++i) sp[idx++] = SPECIES_DOG;
  for (int i = 0; i < 125; ++i) sp[idx++] = SPECIES_FOX;
  for (int i = 0; i < 35;  ++i) sp[idx++] = SPECIES_RACCOON;

  std::mt19937 rng(20261225u);
  std::shuffle(sp.begin(), sp.end(), rng);

  // Swap deterministic hero avatars into front-center (idx 0 = Fox, idx 1 = Raccoon, idx 12 = Raccoon, idx 13 = Fox)
  auto force_slot = [&](std::size_t target_idx, std::uint8_t want) {
    if (sp[target_idx] == want) return;
    for (std::size_t j = 20; j < kInstances; ++j) {
      if (sp[j] == want) {
        std::swap(sp[target_idx], sp[j]);
        return;
      }
    }
  };
  force_slot(0, SPECIES_FOX);
  force_slot(1, SPECIES_RACCOON);
  force_slot(12, SPECIES_RACCOON);
  force_slot(13, SPECIES_FOX);
  force_slot(11, SPECIES_CAT);
  force_slot(14, SPECIES_DOG);
  return sp;
}

template <typename T>
class AlignedBuf32 {
 public:
  AlignedBuf32() = default;
  ~AlignedBuf32() { reset(); }
  AlignedBuf32(const AlignedBuf32&) = delete;
  AlignedBuf32& operator=(const AlignedBuf32&) = delete;
  void assign(std::size_t n, T v) {
    reset();
    if (!n) return;
    ptr_ = static_cast<T*>(_aligned_malloc(((n * sizeof(T) + 31) / 32) * 32, 32));
    size_ = n;
    for (std::size_t i = 0; i < n; ++i) ptr_[i] = v;
  }
  void reset() noexcept {
    if (ptr_) { _aligned_free(ptr_); ptr_ = nullptr; size_ = 0; }
  }
  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  T& operator[](std::size_t i) noexcept { return ptr_[i]; }
  const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }
 private:
  T* ptr_ = nullptr;
  std::size_t size_ = 0;
};

struct Vec3d {
  double x = 0, y = 0, z = 0;
  Vec3d operator+(const Vec3d& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3d operator-(const Vec3d& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3d operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
};
struct Vec3f {
  float x = 0, y = 0, z = 0;
  Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
struct Quatd { double w = 1, x = 0, y = 0, z = 0; };
struct Quatf { float w = 1, x = 0, y = 0, z = 0; };

inline Vec3f to_f(const Vec3d& v) noexcept { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)}; }
inline Quatf to_f(const Quatd& q) noexcept { return {static_cast<float>(q.w), static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z)}; }
inline double dot(const Vec3d& a, const Vec3d& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot(const Vec3f& a, const Vec3f& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d cross(const Vec3d& a, const Vec3d& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline Vec3f cross(const Vec3f& a, const Vec3f& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline Vec3d quat_rotate(const Quatd& q, const Vec3d& v) noexcept {
  Vec3d u{q.x, q.y, q.z}; Vec3d t = cross(u, v) * 2.0; return v + t * q.w + cross(u, t);
}
inline Vec3f quat_rotate(const Quatf& q, const Vec3f& v) noexcept {
  Vec3f u{q.x, q.y, q.z}; Vec3f t = cross(u, v) * 2.0f; return v + t * q.w + cross(u, t);
}
inline Quatd quat_from_euler(double rx, double ry, double rz) noexcept {
  double cx = std::cos(rx * 0.5), sx = std::sin(rx * 0.5);
  double cy = std::cos(ry * 0.5), sy = std::sin(ry * 0.5);
  double cz = std::cos(rz * 0.5), sz = std::sin(rz * 0.5);
  Quatd q{cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz};
  double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  return {q.w / n, q.x / n, q.y / n, q.z / n};
}
inline Vec3f normalize_f(const Vec3f& v) noexcept {
  float l = std::sqrt(dot(v, v));
  return (l > 1e-7f) ? (v * (1.0f / l)) : Vec3f{0, 0, 1};
}
inline Quatf quat_mul(const Quatf& a, const Quatf& b) noexcept {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
inline Quatf quat_from_to(const Vec3f& a, const Vec3f& b) noexcept {
  float d = dot(a, b);
  if (d >= 0.99999f) return {1, 0, 0, 0};
  if (d <= -0.99999f) return {0, 0, 1, 0};
  Vec3f c = cross(a, b);
  float n = std::sqrt((1.0f + d) * (1.0f + d) + dot(c, c));
  return {(1.0f + d) / n, c.x / n, c.y / n, c.z / n};
}

// ============================================================================
// BPM 132 Idol Dance Motion Track
// ============================================================================
struct DanceFrame {
  Vec3d up_pos;
  Vec3d up_vel;
  Quatd up_rot;
};

DanceFrame sample_dance_bpm132(std::size_t step, double dt) noexcept {
  const double t = static_cast<double>(step) * dt;
  const double wb = kTwoPi * 2.2;
  const double wh = kTwoPi * 1.1;
  const double wp = kTwoPi * 4.4;

  double dy = 0.042 * std::sin(wb * t) + 0.010 * std::sin(wp * t + 0.35);
  double vy = 0.042 * wb * std::cos(wb * t) + 0.010 * wp * std::cos(wp * t + 0.35);
  double dx = 0.032 * std::sin(wh * t);
  double vx = 0.032 * wh * std::cos(wh * t);
  double dz = 0.018 * std::sin(wb * t);
  double vz = 0.018 * wb * std::cos(wb * t);

  const double four_bar = 16.0 / 2.2;
  const double tau = std::fmod(t, four_bar);
  double tyaw = 0.0, tpitch = 0.0, troll = 0.0;
  if (tau < 0.45) {
    const double u = tau / 0.45;
    const double s = std::sin(kPi * u);
    tyaw = 1.05 * s * s; // crisp spin turn flaring skirt & tails
    troll = 0.16 * std::sin(kTwoPi * u);
    tpitch = 0.09 * s;
    dy -= 0.012 * s;
    vy -= 0.012 * (kPi / 0.45) * std::cos(kPi * u);
  }

  DanceFrame f;
  f.up_pos = {kUpperChestRestPos.x + dx, kUpperChestRestPos.y + dy, kUpperChestRestPos.z + dz};
  f.up_vel = {vx, vy, vz};
  f.up_rot = quat_from_euler(0.06 * std::sin(wb * t) + tpitch,
                             0.20 * std::sin(wh * t) + tyaw,
                             0.08 * std::cos(wh * t) + troll);
  return f;
}

// ============================================================================
// 40-Node Extended Topology Template (Slots 0..39)
// ============================================================================
struct SlotTemplate {
  int parent_slot;   // -1 = upperChest anchor
  int chain_type;    // 0=bust, 1=frill, 2=ribbon, 3=tail
  int lateral_peer;  // for frill lateral coupling (-1 if none)
  Vec3d anchor_base; // local to upperChest
  Vec3d rest_offset; // local to parent (for tail, scaled per species)
  double rest_len;
  double mass_kg;
  double nu_stokes;
  double omega2;
};

std::array<SlotTemplate, kNodesPerAv20k> build_40node_template() {
  std::array<SlotTemplate, kNodesPerAv20k> tpl{};

  // 0..5: Bust L/R (exact read-only VRM 1.0 topology)
  for (std::size_t k = 0; k < 6; ++k) {
    const NodeSpec& sp = kNodeSpecs[k];
    tpl[k] = {sp.parent_node, 0, -1,
              {sp.anchor_base.x, sp.anchor_base.y, sp.anchor_base.z},
              {sp.rest_offset.x, sp.rest_offset.y, sp.rest_offset.z},
              sp.rest_length_m, sp.mass_kg, 50.0, 18.0};
  }

  // 6..29: Idol Frill Skirt (8 radial strands x 3 tiers)
  // Ordered by tier so parent is always strictly < child (topologically sorted!)
  // Tier 0: slots 6..13, Tier 1: slots 14..21, Tier 2: slots 22..29
  const double tier_len[3] = {0.085, 0.075, 0.065};
  const double tier_flare[3] = {0.048, 0.052, 0.054};
  const double tier_drop[3] = {-0.070, -0.054, -0.036};
  const double tier_mass[3] = {0.024, 0.019, 0.015};
  for (int tier = 0; tier < 3; ++tier) {
    for (int strand = 0; strand < 8; ++strand) {
      int slot = 6 + tier * 8 + strand;
      int parent = (tier == 0) ? -1 : (6 + (tier - 1) * 8 + strand);
      int peer = 6 + tier * 8 + ((strand + 1) % 8);
      double ang = (static_cast<double>(strand) / 8.0) * kTwoPi;
      double ca = std::cos(ang), sa = std::sin(ang);
      Vec3d anc = (tier == 0) ? Vec3d{0.140 * ca, -0.245, 0.105 * sa} : Vec3d{0, 0, 0};
      Vec3d ro{tier_flare[tier] * ca, tier_drop[tier], tier_flare[tier] * sa};
      double l = std::sqrt(dot(ro, ro));
      ro = ro * (tier_len[tier] / l);
      tpl[slot] = {parent, 1, peer, anc, ro, tier_len[tier], tier_mass[tier], 24.0, 26.0};
    }
  }

  // 30..33: Waist Ribbon L/R (2 nodes per side)
  // 30=L0, 31=L1, 32=R0, 33=R1
  tpl[30] = {-1, 2, -1, { 0.075, -0.250, -0.105}, { 0.042, -0.075, -0.084}, 0.120, 0.020, 20.0, 22.0};
  tpl[31] = {30, 2, -1, { 0.0,    0.0,    0.0  }, { 0.028, -0.088, -0.077}, 0.120, 0.016, 20.0, 20.0};
  tpl[32] = {-1, 2, -1, {-0.075, -0.250, -0.105}, {-0.042, -0.075, -0.084}, 0.120, 0.020, 20.0, 22.0};
  tpl[33] = {32, 2, -1, { 0.0,    0.0,    0.0  }, {-0.028, -0.088, -0.077}, 0.120, 0.016, 20.0, 20.0};

  // 34..39: Animal Tail (6 segments, per-species length/nu/omega2 overridden per instance)
  for (int seg = 0; seg < 6; ++seg) {
    int slot = 34 + seg;
    int parent = (seg == 0) ? -1 : (slot - 1);
    Vec3d anc = (seg == 0) ? Vec3d{0.0, -0.345, -0.105} : Vec3d{0, 0, 0};
    // Unit rest direction template (scaled per species)
    double ydir = (seg < 2) ? -0.25 : (seg < 4 ? 0.10 : 0.35);
    double zdir = -std::sqrt(1.0 - ydir * ydir);
    tpl[slot] = {parent, 3, -1, anc, {0.0, ydir, zdir}, 0.095, 0.035, 35.0, 20.0};
  }
  return tpl;
}

// ============================================================================
// Multi-Chain Deterministic CFL Gate
// ============================================================================
struct CflCheckResult {
  double worst_dt_max;
  double dt_ratio;
  int recommended_substeps;
  const char* status; // "PASS", "AUTO_SUBSTEP", "HOLD"
};

CflCheckResult evaluate_global_cfl(double dt_sec, double l_min_cm, double nu_max_st) noexcept {
  double dt_max = (l_min_cm * l_min_cm) / (6.0 * nu_max_st);
  double ratio = dt_sec / dt_max;
  if (dt_sec < dt_max) {
    return {dt_max, ratio, 1, "PASS"};
  }
  int sub = static_cast<int>(std::ceil(dt_sec / (0.8 * dt_max)));
  if (sub <= 8) {
    return {dt_max, ratio, sub, "AUTO_SUBSTEP"};
  }
  return {dt_max, ratio, 0, "HOLD"};
}

// ============================================================================
// Implementation 1: baseline_naive_springbone_f32_20k (AoS + Branching)
// ============================================================================
struct NaiveBone20k {
  int parent_idx = -1;
  int chain_type = 0;
  Vec3f anchor_base;
  Vec3f rest_dir;
  float len = 0.05f;
  float mass = 0.05f;
  float drag = 0.45f;
  float stiffness = 1.0f;
  Vec3f head, tail, prev_tail;
  Quatf rot;
};

struct NaiveAvatar20k {
  std::uint8_t species = 0;
  std::array<NaiveBone20k, kNodesPerAv20k> bones{};

  void init(const std::array<SlotTemplate, kNodesPerAv20k>& tpl, std::uint8_t sp_id) {
    species = sp_id;
    const auto& prof = kSpeciesProfiles[sp_id];
    const Vec3f up = {static_cast<float>(kUpperChestRestPos.x), static_cast<float>(kUpperChestRestPos.y), static_cast<float>(kUpperChestRestPos.z)};
    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      auto& b = bones[s];
      b.parent_idx = tpl[s].parent_slot;
      b.chain_type = tpl[s].chain_type;
      b.anchor_base = to_f(tpl[s].anchor_base);
      Vec3f ro = to_f(tpl[s].rest_offset);
      if (b.chain_type == 3) {
        ro = normalize_f({0.0f, ro.y + static_cast<float>(prof.curl_y), ro.z}) * static_cast<float>(prof.seg_len_m);
        b.len = static_cast<float>(prof.seg_len_m);
        b.mass = static_cast<float>(prof.mass_kg);
        b.drag = static_cast<float>(prof.drag_force_base);
        b.stiffness = static_cast<float>(prof.omega2 / 18.0);
      } else {
        b.len = static_cast<float>(tpl[s].rest_len);
        b.mass = static_cast<float>(tpl[s].mass_kg);
        b.drag = (b.chain_type == 0) ? 0.45f : 0.35f;
        b.stiffness = static_cast<float>(tpl[s].omega2 / 18.0);
      }
      b.rest_dir = normalize_f(ro);
      b.head = (b.parent_idx < 0) ? (up + b.anchor_base) : bones[b.parent_idx].tail;
      b.tail = b.head + ro;
      b.prev_tail = b.tail;
      b.rot = {1, 0, 0, 0};
    }
  }

  void step(const DanceFrame& f, float dt, double& out_com, double& out_energy, bool& nan_inf) noexcept {
    const Vec3f up = to_f(f.up_pos);
    const Quatf ur = to_f(f.up_rot);

    // 4 key colliders: upperChest capsule, chest spheres L/R, pelvis sphere
    const Vec3f cap_a = up + quat_rotate(ur, {0.0f, -0.055f, 0.005f});
    const Vec3f cap_b = up + quat_rotate(ur, {0.0f,  0.060f, 0.005f});
    const Vec3f pelv  = up + quat_rotate(ur, {0.0f, -0.340f, 0.0f});
    const Vec3f sphl  = up + quat_rotate(ur, { 0.062f, -0.025f, 0.032f});
    const Vec3f sphr  = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});

    double e_sum = 0.0;
    Vec3f c_sum{0, 0, 0};
    float m_sum = 0.0f;

    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      auto& b = bones[s];
      Quatf prot = (b.parent_idx < 0) ? ur : bones[b.parent_idx].rot;
      b.head = (b.parent_idx < 0) ? (up + quat_rotate(ur, b.anchor_base)) : bones[b.parent_idx].tail;

      // Species-dependent branching (typical naive implementation)
      float dyn_drag = b.drag;
      if (b.chain_type == 3) {
        if (species == SPECIES_CAT) dyn_drag = 0.28f;
        else if (species == SPECIES_DOG) dyn_drag = 0.42f;
        else if (species == SPECIES_FOX) dyn_drag = 0.60f;
        else dyn_drag = 0.54f;
      }

      Vec3f rdw = quat_rotate(prot, b.rest_dir);
      Vec3f nt = b.tail + (b.tail - b.prev_tail) * (1.0f - dyn_drag) +
                 rdw * (b.stiffness * b.len * 18.0f * dt * dt) +
                 Vec3f{0, -1, 0} * (0.15f * 9.80665f * dt * dt);

      Vec3f dir = normalize_f(nt - b.head);
      nt = b.head + dir * b.len;

      // Brute-force collider checks
      auto push_sphere = [&](const Vec3f& c, float rad) {
        Vec3f d = nt - c;
        float d2 = dot(d, d);
        if (d2 < rad * rad) {
          float l = std::sqrt(d2 + 1e-12f);
          nt = c + d * (rad / l);
        }
      };
      if (b.chain_type == 0) {
        // Capsule + 2 chest spheres
        Vec3f ab = cap_b - cap_a;
        float t = std::clamp(dot(nt - cap_a, ab) / (dot(ab, ab) + 1e-12f), 0.0f, 1.0f);
        push_sphere(cap_a + ab * t, 0.107f);
        push_sphere(sphl, 0.073f);
        push_sphere(sphr, 0.073f);
      } else {
        // Pelvis sphere for skirt/ribbon/tail
        push_sphere(pelv, 0.158f);
      }

      dir = normalize_f(nt - b.head);
      nt = b.head + dir * b.len;
      b.rot = quat_mul(quat_from_to(rdw, dir), prot);

      Vec3f vel = (nt - b.tail) * (1.0f / dt);
      e_sum += 0.5 * b.mass * dot(vel, vel);
      b.prev_tail = b.tail;
      b.tail = nt;
      c_sum = c_sum + (b.tail - up) * b.mass;
      m_sum += b.mass;
      if (!std::isfinite(nt.x) || !std::isfinite(nt.y) || !std::isfinite(nt.z)) nan_inf = true;
    }
    out_com = std::sqrt(dot(c_sum, c_sum)) / m_sum;
    out_energy = e_sum;
  }
};

// ============================================================================
// Implementation 2: atg_avx2_f32_rsqrt_20k (32B-aligned SoA, Branchless 8-lane AVX2)
// ============================================================================
inline __m256 avx2_rsqrt_nr1(__m256 x) noexcept {
  const __m256 half = _mm256_set1_ps(0.5f), three_half = _mm256_set1_ps(1.5f);
  __m256 y = _mm256_rsqrt_ps(x);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(half, _mm256_mul_ps(_mm256_mul_ps(x, y), y), three_half));
}
inline float hsum_ps(__m256 v) noexcept {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)));
}

struct AtgAvx2_20k {
  static constexpr std::size_t kTile = 64;
  std::size_t instances = kInstances;
  std::size_t stride = ((kInstances + 7) / 8) * 8; // 504

  AlignedBuf32<float> px, py, pz, vx, vy, vz, valid_mask;
  // Heterogeneous per-instance tail parameter SoA arrays (branchless species mixing!)
  AlignedBuf32<float> tail_L, tail_ms, tail_ms2, tail_gp, tail_gq, tail_om2, tail_mass;
  AlignedBuf32<float> tail_ro_x, tail_ro_y, tail_ro_z; // 6 * stride

  std::array<SlotTemplate, kNodesPerAv20k> tpl{};
  std::array<float, kNodesPerAv20k> gp_slot{}, gq_slot{}, ms_slot{}, ms2_slot{};

  void init(const std::array<SlotTemplate, kNodesPerAv20k>& t, const std::array<std::uint8_t, kInstances>& sp) {
    tpl = t;
    const std::size_t tot = kNodesPerAv20k * stride;
    px.assign(tot, 0.0f); py.assign(tot, 0.0f); pz.assign(tot, 0.0f);
    vx.assign(tot, 0.0f); vy.assign(tot, 0.0f); vz.assign(tot, 0.0f);
    valid_mask.assign(stride, 0.0f);
    for (std::size_t i = 0; i < instances; ++i) valid_mask[i] = 1.0f;

    tail_L.assign(stride, 0.095f); tail_ms.assign(stride, 0.11f); tail_ms2.assign(stride, 0.012f);
    tail_gp.assign(stride, 10.0f); tail_gq.assign(stride, 6.5f); tail_om2.assign(stride, 20.0f);
    tail_mass.assign(stride, 0.035f);
    tail_ro_x.assign(6 * stride, 0.0f); tail_ro_y.assign(6 * stride, 0.0f); tail_ro_z.assign(6 * stride, -0.09f);

    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      double inv_l2 = 1.0 / (tpl[s].rest_len * tpl[s].rest_len);
      gp_slot[s] = static_cast<float>(2.0 * (tpl[s].nu_stokes * 1e-4) * inv_l2);
      gq_slot[s] = static_cast<float>(2.0 * (0.65 * tpl[s].nu_stokes * 1e-4) * inv_l2);
      ms_slot[s] = static_cast<float>(tpl[s].rest_len * 1.12);
      ms2_slot[s] = ms_slot[s] * ms_slot[s];
    }

    for (std::size_t i = 0; i < stride; ++i) {
      std::uint8_t sid = (i < instances) ? sp[i] : 0;
      const auto& pr = kSpeciesProfiles[sid];
      double inv_l2 = 1.0 / (pr.seg_len_m * pr.seg_len_m);
      tail_L[i] = static_cast<float>(pr.seg_len_m);
      tail_ms[i] = static_cast<float>(pr.seg_len_m * 1.12);
      tail_ms2[i] = tail_ms[i] * tail_ms[i];
      tail_gp[i] = static_cast<float>(2.0 * (pr.nu_stokes * 1e-4) * inv_l2);
      tail_gq[i] = static_cast<float>(2.0 * (0.65 * pr.nu_stokes * 1e-4) * inv_l2);
      tail_om2[i] = static_cast<float>(pr.omega2);
      tail_mass[i] = static_cast<float>(pr.mass_kg);
      for (int seg = 0; seg < 6; ++seg) {
        Vec3d ro = tpl[34 + seg].rest_offset;
        Vec3f v = normalize_f({0.0f, static_cast<float>(ro.y + pr.curl_y), static_cast<float>(ro.z)}) * tail_L[i];
        tail_ro_x[seg * stride + i] = v.x;
        tail_ro_y[seg * stride + i] = v.y;
        tail_ro_z[seg * stride + i] = v.z;
      }
    }

    // Initialize world rest positions
    const Vec3f up = {static_cast<float>(kUpperChestRestPos.x), static_cast<float>(kUpperChestRestPos.y), static_cast<float>(kUpperChestRestPos.z)};
    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      const int ps = tpl[s].parent_slot;
      for (std::size_t i = 0; i < stride; ++i) {
        Vec3f par = (ps < 0) ? (up + to_f(tpl[s].anchor_base)) : Vec3f{px[ps * stride + i], py[ps * stride + i], pz[ps * stride + i]};
        Vec3f ro = (tpl[s].chain_type == 3)
                       ? Vec3f{tail_ro_x[(s - 34) * stride + i], tail_ro_y[(s - 34) * stride + i], tail_ro_z[(s - 34) * stride + i]}
                       : to_f(tpl[s].rest_offset);
        px[s * stride + i] = par.x + ro.x;
        py[s * stride + i] = par.y + ro.y;
        pz[s * stride + i] = par.z + ro.z;
      }
    }
  }

  void step(const DanceFrame& f, float dt, double& out_com, double& out_energy, bool& nan_inf) noexcept {
    const Vec3f up = to_f(f.up_pos);
    const Vec3f uv = to_f(f.up_vel);
    const Quatf ur = to_f(f.up_rot);

    // Pre-transform colliders once per step
    const Vec3f cap_a = up + quat_rotate(ur, {0.0f, -0.055f, 0.005f});
    const Vec3f cap_b = up + quat_rotate(ur, {0.0f,  0.060f, 0.005f});
    const Vec3f cap_ab = cap_b - cap_a;
    const float cap_il2 = 1.0f / (dot(cap_ab, cap_ab) + 1e-12f);
    const Vec3f sphl = up + quat_rotate(ur, { 0.062f, -0.025f, 0.032f});
    const Vec3f sphr = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});
    const Vec3f pelv = up + quat_rotate(ur, { 0.0f,   -0.340f, 0.0f});

    // Rotation matrix columns for rotating heterogeneous tail rest vectors in AVX2
    const Vec3f rx_axis = quat_rotate(ur, {1, 0, 0});
    const Vec3f ry_axis = quat_rotate(ur, {0, 1, 0});
    const Vec3f rz_axis = quat_rotate(ur, {0, 0, 1});

    const __m256 v_dt = _mm256_set1_ps(dt);
    const __m256 v_sk = _mm256_set1_ps(65.0f);
    const __m256 v_gy = _mm256_set1_ps(static_cast<float>(-0.15 * 9.80665));
    const __m256 v_eps = _mm256_set1_ps(1e-12f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_lat_k = _mm256_set1_ps(12.0f); // adjacent frill lateral coupling
    const __m256 v_sign = _mm256_set1_ps(-0.0f);
    const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());

    const __m256 v_uvx = _mm256_set1_ps(uv.x), v_uvy = _mm256_set1_ps(uv.y), v_uvz = _mm256_set1_ps(uv.z);
    const __m256 v_cax = _mm256_set1_ps(cap_a.x), v_cay = _mm256_set1_ps(cap_a.y), v_caz = _mm256_set1_ps(cap_a.z);
    const __m256 v_cabx = _mm256_set1_ps(cap_ab.x), v_caby = _mm256_set1_ps(cap_ab.y), v_cabz = _mm256_set1_ps(cap_ab.z);
    const __m256 v_cil2 = _mm256_set1_ps(cap_il2), v_cr = _mm256_set1_ps(0.107f), v_cr2 = _mm256_set1_ps(0.107f * 0.107f);
    const __m256 v_slx = _mm256_set1_ps(sphl.x), v_sly = _mm256_set1_ps(sphl.y), v_slz = _mm256_set1_ps(sphl.z);
    const __m256 v_srx = _mm256_set1_ps(sphr.x), v_sry = _mm256_set1_ps(sphr.y), v_srz = _mm256_set1_ps(sphr.z);
    const __m256 v_sr = _mm256_set1_ps(0.073f), v_sr2 = _mm256_set1_ps(0.073f * 0.073f);
    const __m256 v_plx = _mm256_set1_ps(pelv.x), v_ply = _mm256_set1_ps(pelv.y), v_plz = _mm256_set1_ps(pelv.z);
    const __m256 v_pr = _mm256_set1_ps(0.158f), v_pr2 = _mm256_set1_ps(0.158f * 0.158f);

    float* __restrict pxp = px.data(); float* __restrict pyp = py.data(); float* __restrict pzp = pz.data();
    float* __restrict vxp = vx.data(); float* __restrict vyp = vy.data(); float* __restrict vzp = vz.data();
    const float* __restrict vmp = valid_mask.data();

    __m256 v_e_sum = _mm256_setzero_ps();
    __m256 v_bad = _mm256_setzero_ps();

    // Precompute rotated uniform slot rest offsets & anchors
    std::array<Vec3f, kNodesPerAv20k> r_rest_s{}, anc_s{};
    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      r_rest_s[s] = quat_rotate(ur, to_f(tpl[s].rest_offset));
      anc_s[s] = up + quat_rotate(ur, to_f(tpl[s].anchor_base));
    }

    for (std::size_t t0 = 0; t0 < stride; t0 += kTile) {
      const std::size_t t1 = std::min(t0 + kTile, stride);
      for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
        const int ps = tpl[s].parent_slot;
        const int ctype = tpl[s].chain_type;
        const int peer = tpl[s].lateral_peer;
        const bool is_root = (ps < 0);
        const bool is_tail = (ctype == 3);

        const __m256 v_ax = _mm256_set1_ps(anc_s[s].x), v_ay = _mm256_set1_ps(anc_s[s].y), v_az = _mm256_set1_ps(anc_s[s].z);
        const __m256 v_rx_u = _mm256_set1_ps(r_rest_s[s].x), v_ry_u = _mm256_set1_ps(r_rest_s[s].y), v_rz_u = _mm256_set1_ps(r_rest_s[s].z);
        const __m256 v_L_u = _mm256_set1_ps(static_cast<float>(tpl[s].rest_len));
        const __m256 v_gp_u = _mm256_set1_ps(gp_slot[s]), v_gq_u = _mm256_set1_ps(gq_slot[s]);
        const __m256 v_om_u = _mm256_set1_ps(static_cast<float>(tpl[s].omega2));
        const __m256 v_ms_u = _mm256_set1_ps(ms_slot[s]), v_ms2_u = _mm256_set1_ps(ms2_slot[s]);
        const __m256 v_m_u = _mm256_set1_ps(static_cast<float>(tpl[s].mass_kg));

        const float* p_px = is_root ? nullptr : (pxp + ps * stride);
        const float* p_py = is_root ? nullptr : (pyp + ps * stride);
        const float* p_pz = is_root ? nullptr : (pzp + ps * stride);
        const float* p_vx = is_root ? nullptr : (vxp + ps * stride);
        const float* p_vy = is_root ? nullptr : (vyp + ps * stride);
        const float* p_vz = is_root ? nullptr : (vzp + ps * stride);

        const float* l_px = (peer >= 0) ? (pxp + peer * stride) : nullptr;
        const float* l_py = (peer >= 0) ? (pyp + peer * stride) : nullptr;
        const float* l_pz = (peer >= 0) ? (pzp + peer * stride) : nullptr;

        float* d_px = pxp + s * stride; float* d_py = pyp + s * stride; float* d_pz = pzp + s * stride;
        float* d_vx = vxp + s * stride; float* d_vy = vyp + s * stride; float* d_vz = vzp + s * stride;

        const std::size_t tseg = is_tail ? (s - 34) : 0;

        for (std::size_t i = t0; i < t1; i += 8) {
          const __m256 par_x = is_root ? v_ax : _mm256_load_ps(p_px + i);
          const __m256 par_y = is_root ? v_ay : _mm256_load_ps(p_py + i);
          const __m256 par_z = is_root ? v_az : _mm256_load_ps(p_pz + i);
          const __m256 par_vx = is_root ? v_uvx : _mm256_load_ps(p_vx + i);
          const __m256 par_vy = is_root ? v_uvy : _mm256_load_ps(p_vy + i);
          const __m256 par_vz = is_root ? v_uvz : _mm256_load_ps(p_vz + i);

          __m256 v_rxr = v_rx_u, v_ryr = v_ry_u, v_rzr = v_rz_u;
          __m256 v_Lr = v_L_u, v_gp = v_gp_u, v_gq = v_gq_u, v_om = v_om_u, v_ms = v_ms_u, v_ms2 = v_ms2_u, v_m = v_m_u;
          if (is_tail) {
            const __m256 tx = _mm256_load_ps(tail_ro_x.data() + tseg * stride + i);
            const __m256 ty = _mm256_load_ps(tail_ro_y.data() + tseg * stride + i);
            const __m256 tz = _mm256_load_ps(tail_ro_z.data() + tseg * stride + i);
            v_rxr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rx_axis.x), _mm256_fmadd_ps(ty, _mm256_set1_ps(ry_axis.x), _mm256_mul_ps(tz, _mm256_set1_ps(rz_axis.x))));
            v_ryr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rx_axis.y), _mm256_fmadd_ps(ty, _mm256_set1_ps(ry_axis.y), _mm256_mul_ps(tz, _mm256_set1_ps(rz_axis.y))));
            v_rzr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rx_axis.z), _mm256_fmadd_ps(ty, _mm256_set1_ps(ry_axis.z), _mm256_mul_ps(tz, _mm256_set1_ps(rz_axis.z))));
            v_Lr  = _mm256_load_ps(tail_L.data() + i);
            v_gp  = _mm256_load_ps(tail_gp.data() + i);
            v_gq  = _mm256_load_ps(tail_gq.data() + i);
            v_om  = _mm256_load_ps(tail_om2.data() + i);
            v_ms  = _mm256_load_ps(tail_ms.data() + i);
            v_ms2 = _mm256_load_ps(tail_ms2.data() + i);
            v_m   = _mm256_load_ps(tail_mass.data() + i);
          }

          __m256 x = _mm256_load_ps(d_px + i), y = _mm256_load_ps(d_py + i), z = _mm256_load_ps(d_pz + i);
          __m256 vxi = _mm256_load_ps(d_vx + i), vyi = _mm256_load_ps(d_vy + i), vzi = _mm256_load_ps(d_vz + i);

          const __m256 rx = _mm256_sub_ps(x, par_x), ry = _mm256_sub_ps(y, par_y), rz = _mm256_sub_ps(z, par_z);
          const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, v_eps)));
          const __m256 invd = avx2_rsqrt_nr1(r2);
          const __m256 dist = _mm256_mul_ps(r2, invd);
          const __m256 ux = _mm256_mul_ps(rx, invd), uy = _mm256_mul_ps(ry, invd), uz = _mm256_mul_ps(rz, invd);

          const __m256 rvx = _mm256_sub_ps(vxi, par_vx), rvy = _mm256_sub_ps(vyi, par_vy), rvz = _mm256_sub_ps(vzi, par_vz);
          const __m256 vdu = _mm256_fmadd_ps(rvx, ux, _mm256_fmadd_ps(rvy, uy, _mm256_mul_ps(rvz, uz)));
          const __m256 vpx = _mm256_mul_ps(vdu, ux), vpy = _mm256_mul_ps(vdu, uy), vpz = _mm256_mul_ps(vdu, uz);
          const __m256 sf = _mm256_mul_ps(v_sk, _mm256_sub_ps(v_Lr, dist));

          __m256 ax = _mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_rxr, rx), _mm256_mul_ps(sf, ux)),
                                    _mm256_fmadd_ps(v_gp, vpx, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvx, vpx))));
          __m256 ay = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_ryr, ry), _mm256_mul_ps(sf, uy)),
                                                  _mm256_fmadd_ps(v_gp, vpy, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvy, vpy)))),
                                    v_gy);
          __m256 az = _mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_rzr, rz), _mm256_mul_ps(sf, uz)),
                                    _mm256_fmadd_ps(v_gp, vpz, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvz, vpz))));

          // Adjacent frill wave coupling
          if (peer >= 0) {
            ax = _mm256_fmadd_ps(v_lat_k, _mm256_sub_ps(_mm256_load_ps(l_px + i), x), ax);
            ay = _mm256_fmadd_ps(v_lat_k, _mm256_sub_ps(_mm256_load_ps(l_py + i), y), ay);
            az = _mm256_fmadd_ps(v_lat_k, _mm256_sub_ps(_mm256_load_ps(l_pz + i), z), az);
          }

          vxi = _mm256_fmadd_ps(ax, v_dt, vxi); vyi = _mm256_fmadd_ps(ay, v_dt, vyi); vzi = _mm256_fmadd_ps(az, v_dt, vzi);
          x = _mm256_fmadd_ps(vxi, v_dt, x); y = _mm256_fmadd_ps(vyi, v_dt, y); z = _mm256_fmadd_ps(vzi, v_dt, z);

          // Unilateral colliders with dist^2 mask bypass
          auto sphere_col = [&](__m256 cx, __m256 cy, __m256 cz, __m256 cr, __m256 cr2) {
            const __m256 dx = _mm256_sub_ps(x, cx), dy = _mm256_sub_ps(y, cy), dz = _mm256_sub_ps(z, cz);
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 hm = _mm256_cmp_ps(d2, cr2, _CMP_LT_OQ);
            if (_mm256_movemask_ps(hm) != 0) {
              const __m256 ic = avx2_rsqrt_nr1(d2);
              const __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(cr, _mm256_mul_ps(d2, ic)));
              const __m256 push = _mm256_mul_ps(pen, ic);
              x = _mm256_fmadd_ps(dx, push, x); y = _mm256_fmadd_ps(dy, push, y); z = _mm256_fmadd_ps(dz, push, z);
            }
          };
          if (ctype == 0) {
            const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(
                _mm256_fmadd_ps(_mm256_sub_ps(x, v_cax), v_cabx, _mm256_fmadd_ps(_mm256_sub_ps(y, v_cay), v_caby, _mm256_mul_ps(_mm256_sub_ps(z, v_caz), v_cabz))), v_cil2)));
            sphere_col(_mm256_fmadd_ps(v_cabx, t, v_cax), _mm256_fmadd_ps(v_caby, t, v_cay), _mm256_fmadd_ps(v_cabz, t, v_caz), v_cr, v_cr2);
            sphere_col(v_slx, v_sly, v_slz, v_sr, v_sr2);
            sphere_col(v_srx, v_sry, v_srz, v_sr, v_sr2);
          } else {
            sphere_col(v_plx, v_ply, v_plz, v_pr, v_pr2);
          }

          // Outer stretch clamp (dist^2 bypass)
          {
            const __m256 ex = _mm256_sub_ps(x, par_x), ey = _mm256_sub_ps(y, par_y), ez = _mm256_sub_ps(z, par_z);
            const __m256 e2 = _mm256_fmadd_ps(ex, ex, _mm256_fmadd_ps(ey, ey, _mm256_fmadd_ps(ez, ez, v_eps)));
            const __m256 om = _mm256_cmp_ps(e2, v_ms2, _CMP_GT_OQ);
            if (_mm256_movemask_ps(om) != 0) {
              const __m256 ie = avx2_rsqrt_nr1(e2);
              const __m256 pull = _mm256_mul_ps(_mm256_max_ps(v_zero, _mm256_sub_ps(_mm256_mul_ps(e2, ie), v_ms)), ie);
              x = _mm256_fnmadd_ps(ex, pull, x); y = _mm256_fnmadd_ps(ey, pull, y); z = _mm256_fnmadd_ps(ez, pull, z);
            }
          }

          _mm256_store_ps(d_px + i, x); _mm256_store_ps(d_py + i, y); _mm256_store_ps(d_pz + i, z);
          _mm256_store_ps(d_vx + i, vxi); _mm256_store_ps(d_vy + i, vyi); _mm256_store_ps(d_vz + i, vzi);

          // Fused energy & NaN/Inf check
          const __m256 vm = _mm256_load_ps(vmp + i);
          const __m256 v2 = _mm256_fmadd_ps(vxi, vxi, _mm256_fmadd_ps(vyi, vyi, _mm256_mul_ps(vzi, vzi)));
          v_e_sum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, v_m), vm), v2, v_e_sum);
          const __m256 mx = _mm256_max_ps(_mm256_andnot_ps(v_sign, x), _mm256_max_ps(_mm256_andnot_ps(v_sign, y), _mm256_andnot_ps(v_sign, z)));
          v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(mx, v_inf, _CMP_NLT_UQ));
        }
      }
    }

    out_energy = static_cast<double>(hsum_ps(v_e_sum));
    // Avatar 0 bust CoM displacement observable
    Vec3f c{0, 0, 0}; float ms = 0.0f;
    for (std::size_t s = 0; s < 6; ++s) {
      float m = static_cast<float>(tpl[s].mass_kg);
      c = c + (Vec3f{pxp[s * stride], pyp[s * stride], pzp[s * stride]} - up) * m;
      ms += m;
    }
    out_com = std::sqrt(dot(c, c)) / ms;
    if (_mm256_movemask_ps(v_bad) != 0 || !std::isfinite(out_energy)) nan_inf = true;
  }
};

// ============================================================================
// Scalar f64 Reference for 20k-node Accuracy Verification
// ============================================================================
struct AtgScalarF64_20k {
  std::vector<double> px, py, pz, vx, vy, vz;
  std::array<SlotTemplate, kNodesPerAv20k> tpl{};
  std::array<std::uint8_t, kInstances> sp{};

  void init(const std::array<SlotTemplate, kNodesPerAv20k>& t, const std::array<std::uint8_t, kInstances>& s_arr) {
    tpl = t; sp = s_arr;
    px.assign(kTotalNodes20k, 0.0); py.assign(kTotalNodes20k, 0.0); pz.assign(kTotalNodes20k, 0.0);
    vx.assign(kTotalNodes20k, 0.0); vy.assign(kTotalNodes20k, 0.0); vz.assign(kTotalNodes20k, 0.0);
    const Vec3d up{kUpperChestRestPos.x, kUpperChestRestPos.y, kUpperChestRestPos.z};
    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      int ps = tpl[s].parent_slot;
      for (std::size_t i = 0; i < kInstances; ++i) {
        Vec3d par = (ps < 0) ? (up + tpl[s].anchor_base) : Vec3d{px[ps * kInstances + i], py[ps * kInstances + i], pz[ps * kInstances + i]};
        Vec3d ro = tpl[s].rest_offset;
        if (tpl[s].chain_type == 3) {
          const auto& pr = kSpeciesProfiles[sp[i]];
          Vec3d d{0.0, ro.y + pr.curl_y, ro.z};
          ro = d * (pr.seg_len_m / std::sqrt(dot(d, d)));
        }
        px[s * kInstances + i] = par.x + ro.x;
        py[s * kInstances + i] = par.y + ro.y;
        pz[s * kInstances + i] = par.z + ro.z;
      }
    }
  }

  void step(const DanceFrame& f, double dt) noexcept {
    const Vec3d up = f.up_pos, uv = f.up_vel;
    const Quatd ur = f.up_rot;
    const Vec3d cap_a = up + quat_rotate(ur, {0.0, -0.055, 0.005});
    const Vec3d cap_b = up + quat_rotate(ur, {0.0,  0.060, 0.005});
    const Vec3d cap_ab = cap_b - cap_a;
    const double cap_il2 = 1.0 / (dot(cap_ab, cap_ab) + 1e-18);
    const Vec3d sphl = up + quat_rotate(ur, { 0.062, -0.025, 0.032});
    const Vec3d sphr = up + quat_rotate(ur, {-0.062, -0.025, 0.032});
    const Vec3d pelv = up + quat_rotate(ur, { 0.0,   -0.340, 0.0});

    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      const int ps = tpl[s].parent_slot, ctype = tpl[s].chain_type, peer = tpl[s].lateral_peer;
      const Vec3d anc = up + quat_rotate(ur, tpl[s].anchor_base);
      const Vec3d r_u = quat_rotate(ur, tpl[s].rest_offset);
      for (std::size_t i = 0; i < kInstances; ++i) {
        Vec3d par = (ps < 0) ? anc : Vec3d{px[ps * kInstances + i], py[ps * kInstances + i], pz[ps * kInstances + i]};
        Vec3d pv  = (ps < 0) ? uv  : Vec3d{vx[ps * kInstances + i], vy[ps * kInstances + i], vz[ps * kInstances + i]};
        Vec3d r_rest = r_u;
        double L = tpl[s].rest_len, nu = tpl[s].nu_stokes, om2 = tpl[s].omega2;
        if (ctype == 3) {
          const auto& pr = kSpeciesProfiles[sp[i]];
          L = pr.seg_len_m; nu = pr.nu_stokes; om2 = pr.omega2;
          Vec3d d{0.0, tpl[s].rest_offset.y + pr.curl_y, tpl[s].rest_offset.z};
          r_rest = quat_rotate(ur, d * (L / std::sqrt(dot(d, d))));
        }
        double gp = 2.0 * (nu * 1e-4) / (L * L), gq = 0.65 * gp;
        std::size_t idx = s * kInstances + i;
        Vec3d p{px[idx], py[idx], pz[idx]}, v{vx[idx], vy[idx], vz[idx]};
        Vec3d r = p - par;
        double dist = std::sqrt(dot(r, r) + 1e-18);
        Vec3d u = r * (1.0 / dist);
        Vec3d rv = v - pv;
        Vec3d vp = u * dot(rv, u);
        Vec3d a = (r_rest - r) * om2 + u * (65.0 * (L - dist)) - (vp * gp + (rv - vp) * gq) + Vec3d{0, -0.15 * 9.80665, 0};
        if (peer >= 0) {
          std::size_t pidx = peer * kInstances + i;
          a = a + (Vec3d{px[pidx], py[pidx], pz[pidx]} - p) * 12.0;
        }
        v = v + a * dt; p = p + v * dt;

        auto scol = [&](const Vec3d& c, double rad) {
          Vec3d d = p - c; double d2 = dot(d, d);
          if (d2 < rad * rad) { double l = std::sqrt(d2 + 1e-18); p = c + d * (rad / l); }
        };
        if (ctype == 0) {
          double t = std::clamp(dot(p - cap_a, cap_ab) * cap_il2, 0.0, 1.0);
          scol(cap_a + cap_ab * t, 0.107); scol(sphl, 0.073); scol(sphr, 0.073);
        } else {
          scol(pelv, 0.158);
        }
        Vec3d e = p - par; double ed = std::sqrt(dot(e, e) + 1e-18);
        if (ed > L * 1.12) p = par + e * ((L * 1.12) / ed);
        px[idx] = p.x; py[idx] = p.y; pz[idx] = p.z;
        vx[idx] = v.x; vy[idx] = v.y; vz[idx] = v.z;
      }
    }
  }
};

#pragma pack(push, 1)
struct Dump20kHeader {
  char magic[8]; // "ATG20K01"
  std::uint32_t instances;
  std::uint32_t nodes_per_avatar;
  std::uint32_t frames;
  std::uint32_t fps;
  float dt_sec;
  float bench_avx2_us;
  float bench_base_us;
  float speedup;
  float cfl_dt_max;
  float cfl_ratio;
  std::uint8_t species[kInstances];
};

struct Frame20kMeta {
  std::uint32_t step;
  float time_sec;
  float up_pos[3];
  float up_rot[4];
  float energy_j;
  float com_disp_m;
};
#pragma pack(pop)

double p95_of(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<std::size_t>(std::ceil(0.95 * v.size())) - 1)];
}

} // namespace

int main() {
  constexpr double kDt = 0.0166666667;
  constexpr std::size_t kBenchSteps = 2000;
  constexpr std::size_t kVideoSteps = 600;

  const auto tpl = build_40node_template();
  const auto species = build_species_distribution();

  // Verify exact species counts
  std::array<int, 4> counts{0, 0, 0, 0};
  for (auto s : species) counts[s]++;
  std::cout << "=== SPECIES_MIX ===\n"
            << "Cat=" << counts[0] << " Dog=" << counts[1]
            << " Fox=" << counts[2] << " Raccoon=" << counts[3] << " Total=" << kInstances << "\n\n";

  // 1. CFL Gate Check (worst-case normal, auto-substep regime, abnormal nu=5000 HOLD)
  std::cout << "=== CFL_GATE_CHECK_20K ===\n";
  const auto cfl_norm = evaluate_global_cfl(kDt, kLMinCm, 50.0);    // bust_lr worst ratio
  const auto cfl_sub  = evaluate_global_cfl(kDt, 2.0, 75.0);        // hypothetical ultra-short frill -> auto-substep
  const auto cfl_hold = evaluate_global_cfl(kDt, kLMinCm, 5000.0);  // abnormal nu=5000 -> HOLD
  std::cout << std::fixed << std::setprecision(6)
            << "normal(L_min=3.7696cm,nu=50St)   | dt_max=" << cfl_norm.worst_dt_max << " | ratio=" << std::setprecision(4) << cfl_norm.dt_ratio << " | substeps=" << cfl_norm.recommended_substeps << " | " << cfl_norm.status << "\n"
            << "substep(L_min=2.0000cm,nu=75St)  | dt_max=" << std::setprecision(6) << cfl_sub.worst_dt_max  << " | ratio=" << std::setprecision(4) << cfl_sub.dt_ratio  << " | substeps=" << cfl_sub.recommended_substeps  << " | " << cfl_sub.status  << "\n"
            << "abnormal(L_min=3.7696cm,nu=5000) | dt_max=" << std::setprecision(6) << cfl_hold.worst_dt_max << " | ratio=" << std::setprecision(4) << cfl_hold.dt_ratio << " | substeps=" << cfl_hold.recommended_substeps << " | " << cfl_hold.status << "\n\n";

  // Pre-bake 2,000 dance frames
  std::vector<DanceFrame> frames(kBenchSteps);
  for (std::size_t s = 0; s < kBenchSteps; ++s) frames[s] = sample_dance_bpm132(s, kDt);
  const float dtf = static_cast<float>(kDt);

  // 2. Benchmark Baseline AoS f32 (20,000 nodes x 2,000 steps)
  std::vector<NaiveAvatar20k> base_avs(kInstances);
  for (std::size_t i = 0; i < kInstances; ++i) base_avs[i].init(tpl, species[i]);
  for (std::size_t w = 0; w < 50; ++w) {
    double c = 0, e = 0; bool b = false;
    for (auto& a : base_avs) { double ci, ei; a.step(frames[w], dtf, ci, ei, b); c += ci; e += ei; }
    consume_obs(c, e);
  }
  for (std::size_t i = 0; i < kInstances; ++i) base_avs[i].init(tpl, species[i]);

  std::vector<double> base_us; base_us.reserve(kBenchSteps);
  bool base_nan = false;
  using Clock = std::chrono::steady_clock;
  auto tb0 = Clock::now();
  for (std::size_t s = 0; s < kBenchSteps; ++s) {
    auto t0 = Clock::now();
    double c = 0, e = 0;
    for (auto& a : base_avs) { double ci, ei; a.step(frames[s], dtf, ci, ei, base_nan); c = std::max(c, ci); e += ei; }
    consume_obs(c, e);
    auto t1 = Clock::now();
    base_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  auto tb1 = Clock::now();
  double base_avg_us = std::chrono::duration<double, std::micro>(tb1 - tb0).count() / kBenchSteps;
  double base_p95_us = p95_of(base_us);

  // 3. Benchmark ATG AVX2 f32 rsqrt (20,000 nodes x 2,000 steps)
  AtgAvx2_20k atg;
  atg.init(tpl, species);
  for (std::size_t w = 0; w < 50; ++w) { double c, e; bool b = false; atg.step(frames[w], dtf, c, e, b); consume_obs(c, e); }
  atg.init(tpl, species);

  std::vector<double> atg_us; atg_us.reserve(kBenchSteps);
  bool atg_nan = false;
  auto ta0 = Clock::now();
  for (std::size_t s = 0; s < kBenchSteps; ++s) {
    auto t0 = Clock::now();
    double c = 0, e = 0;
    atg.step(frames[s], dtf, c, e, atg_nan);
    consume_obs(c, e);
    auto t1 = Clock::now();
    atg_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  auto ta1 = Clock::now();
  double atg_avg_us = std::chrono::duration<double, std::micro>(ta1 - ta0).count() / kBenchSteps;
  double atg_p95_us = p95_of(atg_us);
  double speedup = base_avg_us / atg_avg_us;

  std::cout << "=== BENCH_RESULTS_20K ===\n";
  std::cout << std::fixed << std::setprecision(2)
            << "baseline_naive_springbone_f32_20k | avg_us=" << base_avg_us << " | p95_us=" << base_p95_us
            << " | budget_pct=" << std::setprecision(3) << (base_avg_us / 16666.6667 * 100.0) << "%"
            << " | speedup=1.00x | nodes_per_sec=" << std::scientific << std::setprecision(3) << (kTotalNodes20k / (base_avg_us * 1e-6))
            << " | nan_inf=" << (base_nan ? "YES" : "NO") << "\n";
  std::cout << std::fixed << std::setprecision(2)
            << "atg_avx2_f32_rsqrt_20k            | avg_us=" << atg_avg_us << " | p95_us=" << atg_p95_us
            << " | budget_pct=" << std::setprecision(3) << (atg_avg_us / 16666.6667 * 100.0) << "%"
            << " | speedup=" << std::setprecision(2) << speedup << "x | nodes_per_sec=" << std::scientific << std::setprecision(3) << (kTotalNodes20k / (atg_avg_us * 1e-6))
            << " | nan_inf=" << (atg_nan ? "YES" : "NO") << "\n\n";

  // 4. Accuracy Check vs f64 + Real 600-Frame Dump
  AtgScalarF64_20k ref64;
  ref64.init(tpl, species);
  atg.init(tpl, species);

  std::filesystem::create_directories("./bench/out");
  const std::string dump_path = "./bench/out/frames_20k_frill_tail.bin";
  std::ofstream ofs(dump_path, std::ios::binary);

  Dump20kHeader hdr{};
  std::memcpy(hdr.magic, "ATG20K01", 8);
  hdr.instances = static_cast<std::uint32_t>(kInstances);
  hdr.nodes_per_avatar = static_cast<std::uint32_t>(kNodesPerAv20k);
  hdr.frames = static_cast<std::uint32_t>(kVideoSteps);
  hdr.fps = 60;
  hdr.dt_sec = dtf;
  hdr.bench_avx2_us = static_cast<float>(atg_avg_us);
  hdr.bench_base_us = static_cast<float>(base_avg_us);
  hdr.speedup = static_cast<float>(speedup);
  hdr.cfl_dt_max = static_cast<float>(cfl_norm.worst_dt_max);
  hdr.cfl_ratio = static_cast<float>(cfl_norm.dt_ratio);
  std::memcpy(hdr.species, species.data(), kInstances);
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

  std::vector<float> packed(kTotalNodes20k * 3);
  double max_err_mm = 0.0;

  for (std::size_t f = 0; f < kVideoSteps; ++f) {
    double c = 0, e = 0; bool bad = false;
    atg.step(frames[f], dtf, c, e, bad);
    ref64.step(frames[f], kDt);

    for (std::size_t s = 0; s < kNodesPerAv20k; ++s) {
      for (std::size_t i = 0; i < kInstances; ++i) {
        const std::size_t aidx = s * atg.stride + i;
        const std::size_t ridx = s * kInstances + i;
        const std::size_t dst = (i * kNodesPerAv20k + s) * 3;
        float x = atg.px[aidx], y = atg.py[aidx], z = atg.pz[aidx];
        packed[dst + 0] = x; packed[dst + 1] = y; packed[dst + 2] = z;
        double dx = ref64.px[ridx] - x, dy = ref64.py[ridx] - y, dz = ref64.pz[ridx] - z;
        double emm = std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0;
        if (emm > max_err_mm) max_err_mm = emm;
      }
    }

    Frame20kMeta fm{};
    fm.step = static_cast<std::uint32_t>(f);
    fm.time_sec = static_cast<float>(f * kDt);
    fm.up_pos[0] = static_cast<float>(frames[f].up_pos.x);
    fm.up_pos[1] = static_cast<float>(frames[f].up_pos.y);
    fm.up_pos[2] = static_cast<float>(frames[f].up_pos.z);
    fm.up_rot[0] = static_cast<float>(frames[f].up_rot.w);
    fm.up_rot[1] = static_cast<float>(frames[f].up_rot.x);
    fm.up_rot[2] = static_cast<float>(frames[f].up_rot.y);
    fm.up_rot[3] = static_cast<float>(frames[f].up_rot.z);
    fm.energy_j = static_cast<float>(e);
    fm.com_disp_m = static_cast<float>(c);
    ofs.write(reinterpret_cast<const char*>(&fm), sizeof(fm));
    ofs.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(packed.size() * sizeof(float)));
  }
  ofs.close();

  std::cout << "=== ACCURACY_AND_DUMP ===\n"
            << std::fixed << std::setprecision(6) << "max_f64_l2_err_mm=" << max_err_mm << "\n"
            << "dump_path=" << dump_path << " bytes=" << std::filesystem::file_size(dump_path)
            << " DCE_SINK=" << std::scientific << g_sink << "\n";
  return 0;
}
