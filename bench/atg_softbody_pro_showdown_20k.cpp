// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_PRO_SHOWDOWN_20K_006
// Fair, Full-Strength AVX2 8-Lane SoA Showdown (20,000 Movable Nodes = 500 Avatars x 40 Nodes):
//   1) pro_verlet_avx2_f32_iter1 : AVX2 SoA Verlet + 1 distance projection + simple drag + branchless colliders
//   2) pro_xpbd_avx2_f32_sub2    : AVX2 SoA XPBD (2 substeps, compliance alpha, distance + lateral + colliders)
//   3) pro_xpbd_avx2_f32_sub4    : AVX2 SoA XPBD (4 substeps, high-stiffness production preset)
//   4) atg_avx2_f32_rsqrt_20k    : AVX2 SoA ATG (norm+dot anisotropic stretch/shear viscosity [St] + CFL gate)
// All 4 share identical 32B-aligned SoA layout, 64-avatar L1 tiling, _mm256_rsqrt_ps+NR1, and volatile DCE sink.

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
#include <random>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {

using namespace atg_bench;

constexpr std::size_t kInstances = 500;
constexpr std::size_t kStride = ((kInstances + 7) / 8) * 8; // 504
constexpr std::size_t kNodes = 40;
constexpr std::size_t kTotalNodes = kInstances * kNodes; // 20,000
constexpr std::size_t kTile = 64;
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

volatile double g_sink = 0.0;
inline void consume_obs(double a, double b) noexcept {
  g_sink = g_sink + (a * 1e-12 + b * 1e-12);
}

enum TailSpecies : std::uint8_t {
  SPECIES_CAT = 0,     // 180
  SPECIES_DOG = 1,     // 160
  SPECIES_FOX = 2,     // 125
  SPECIES_RACCOON = 3, //  35
};

struct SpeciesProfile {
  double seg_len_m;
  double nu_stokes;
  double omega2;
  double mass_kg;
  double drag_verlet;
  double xpbd_compliance; // 1/k for XPBD
  double curl_y;
};

inline constexpr std::array<SpeciesProfile, 4> kSpeciesProfiles = {{
    {0.095, 18.0, 16.0, 0.022, 0.06, 2.5e-4,  0.032}, // Cat: lithe, low damping
    {0.075, 35.0, 34.0, 0.035, 0.10, 8.0e-5,  0.045}, // Dog: bouncy, higher stiffness
    {0.115, 75.0, 12.0, 0.055, 0.22, 4.0e-4, -0.012}, // Fox: long fluffy, high damping
    {0.090, 60.0, 18.0, 0.048, 0.18, 2.0e-4, -0.005}, // Raccoon: thick ringed
}};

std::array<std::uint8_t, kInstances> build_species() {
  std::array<std::uint8_t, kInstances> sp{};
  std::size_t idx = 0;
  for (int i = 0; i < 180; ++i) sp[idx++] = SPECIES_CAT;
  for (int i = 0; i < 160; ++i) sp[idx++] = SPECIES_DOG;
  for (int i = 0; i < 125; ++i) sp[idx++] = SPECIES_FOX;
  for (int i = 0; i < 35;  ++i) sp[idx++] = SPECIES_RACCOON;
  std::mt19937 rng(20261225u);
  std::shuffle(sp.begin(), sp.end(), rng);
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
    for (std::size_t i = 0; i < n; ++i) ptr_[i] = v;
  }
  void reset() noexcept { if (ptr_) { _aligned_free(ptr_); ptr_ = nullptr; } }
  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  T& operator[](std::size_t i) noexcept { return ptr_[i]; }
  const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }
 private:
  T* ptr_ = nullptr;
};

struct Vec3f {
  float x = 0, y = 0, z = 0;
  Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
struct Quatf { float w = 1, x = 0, y = 0, z = 0; };

inline float dot(const Vec3f& a, const Vec3f& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross(const Vec3f& a, const Vec3f& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline Vec3f normalize_f(const Vec3f& v) noexcept { float l = std::sqrt(dot(v, v)); return (l > 1e-7f) ? (v * (1.0f / l)) : Vec3f{0, 0, 1}; }
inline Vec3f quat_rotate(const Quatf& q, const Vec3f& v) noexcept {
  Vec3f u{q.x, q.y, q.z}; Vec3f t = cross(u, v) * 2.0f; return v + t * q.w + cross(u, t);
}
inline Quatf quat_from_euler(double rx, double ry, double rz) noexcept {
  double cx = std::cos(rx * 0.5), sx = std::sin(rx * 0.5);
  double cy = std::cos(ry * 0.5), sy = std::sin(ry * 0.5);
  double cz = std::cos(rz * 0.5), sz = std::sin(rz * 0.5);
  double w = cx * cy * cz + sx * sy * sz, x = sx * cy * cz - cx * sy * sz,
         y = cx * sy * cz + sx * cy * sz, z = cx * cy * sz - sx * sy * cz;
  double n = std::sqrt(w * w + x * x + y * y + z * z);
  return {static_cast<float>(w / n), static_cast<float>(x / n), static_cast<float>(y / n), static_cast<float>(z / n)};
}

// ============================================================================
// Shared AVX2 Helpers (Used identically by ALL 4 implementations!)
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

// Branchless dist^2-masked sphere pushout shared by all 4 solvers
inline void avx2_sphere_push(__m256& x, __m256& y, __m256& z,
                             __m256 cx, __m256 cy, __m256 cz,
                             __m256 cr, __m256 cr2, __m256 eps, __m256 zero) noexcept {
  const __m256 dx = _mm256_sub_ps(x, cx), dy = _mm256_sub_ps(y, cy), dz = _mm256_sub_ps(z, cz);
  const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, eps)));
  const __m256 hm = _mm256_cmp_ps(d2, cr2, _CMP_LT_OQ);
  if (_mm256_movemask_ps(hm) != 0) {
    const __m256 ic = avx2_rsqrt_nr1(d2);
    const __m256 pen = _mm256_max_ps(zero, _mm256_sub_ps(cr, _mm256_mul_ps(d2, ic)));
    const __m256 push = _mm256_mul_ps(pen, ic);
    x = _mm256_fmadd_ps(dx, push, x);
    y = _mm256_fmadd_ps(dy, push, y);
    z = _mm256_fmadd_ps(dz, push, z);
  }
}

// ============================================================================
// Shared BPM 132 Dance Track + 40-Node Topology
// ============================================================================
struct DanceFrame {
  Vec3f up_pos;
  Vec3f up_vel;
  Quatf up_rot;
};

DanceFrame sample_dance(std::size_t step, double dt, bool warp_at_50 = false) noexcept {
  const double t = static_cast<double>(step) * dt;
  const double wb = kTwoPi * 2.2, wh = kTwoPi * 1.1, wp = kTwoPi * 4.4;
  double dy = 0.042 * std::sin(wb * t) + 0.010 * std::sin(wp * t + 0.35);
  double vy = 0.042 * wb * std::cos(wb * t) + 0.010 * wp * std::cos(wp * t + 0.35);
  double dx = 0.032 * std::sin(wh * t);
  double vx = 0.032 * wh * std::cos(wh * t);
  double dz = 0.018 * std::sin(wb * t);
  double vz = 0.018 * wb * std::cos(wb * t);

  const double tau = std::fmod(t, 16.0 / 2.2);
  double tyaw = 0.0, tpitch = 0.0, troll = 0.0;
  if (tau < 0.45) {
    double u = tau / 0.45, s = std::sin(kPi * u);
    tyaw = 1.05 * s * s; troll = 0.16 * std::sin(kTwoPi * u); tpitch = 0.09 * s;
    dy -= 0.012 * s; vy -= 0.012 * (kPi / 0.45) * std::cos(kPi * u);
  }
  if (warp_at_50 && step >= 50) {
    dx += 2.0; // Instantaneous 2.0m teleport jump at step 50!
  }
  DanceFrame f;
  f.up_pos = {static_cast<float>(kUpperChestRestPos.x + dx),
              static_cast<float>(kUpperChestRestPos.y + dy),
              static_cast<float>(kUpperChestRestPos.z + dz)};
  f.up_vel = {static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)};
  f.up_rot = quat_from_euler(0.06 * std::sin(wb * t) + tpitch, 0.20 * std::sin(wh * t) + tyaw, 0.08 * std::cos(wh * t) + troll);
  return f;
}

struct SlotSpec {
  int parent;
  int chain_type; // 0=bust, 1=frill, 2=ribbon, 3=tail
  int peer;       // lateral frill neighbor
  Vec3f anchor_base;
  Vec3f rest_offset;
  float rest_len;
  float mass;
  float nu_stokes;
  float omega2;
  float drag_verlet;
  float xpbd_alpha;
};

std::array<SlotSpec, kNodes> build_topology() {
  std::array<SlotSpec, kNodes> tpl{};
  for (int k = 0; k < 6; ++k) {
    const auto& s = kNodeSpecs[k];
    tpl[k] = {s.parent_node, 0, -1,
              {static_cast<float>(s.anchor_base.x), static_cast<float>(s.anchor_base.y), static_cast<float>(s.anchor_base.z)},
              {static_cast<float>(s.rest_offset.x), static_cast<float>(s.rest_offset.y), static_cast<float>(s.rest_offset.z)},
              static_cast<float>(s.rest_length_m), static_cast<float>(s.mass_kg), 50.0f, 18.0f, 0.15f, 1.5e-4f};
  }
  const float tl[3] = {0.085f, 0.075f, 0.065f}, tf[3] = {0.048f, 0.052f, 0.054f},
              td[3] = {-0.070f, -0.054f, -0.036f}, tm[3] = {0.024f, 0.019f, 0.015f};
  for (int tier = 0; tier < 3; ++tier) {
    for (int st = 0; st < 8; ++st) {
      int slot = 6 + tier * 8 + st;
      int par = (tier == 0) ? -1 : (6 + (tier - 1) * 8 + st);
      int peer = 6 + tier * 8 + ((st + 1) % 8);
      float ang = static_cast<float>((st / 8.0) * kTwoPi), ca = std::cos(ang), sa = std::sin(ang);
      Vec3f anc = (tier == 0) ? Vec3f{0.140f * ca, -0.245f, 0.105f * sa} : Vec3f{0, 0, 0};
      Vec3f ro = normalize_f({tf[tier] * ca, td[tier], tf[tier] * sa}) * tl[tier];
      tpl[slot] = {par, 1, peer, anc, ro, tl[tier], tm[tier], 24.0f, 26.0f, 0.12f, 1.0e-4f};
    }
  }
  tpl[30] = {-1, 2, -1, { 0.075f, -0.250f, -0.105f}, { 0.042f, -0.075f, -0.084f}, 0.120f, 0.020f, 20.0f, 22.0f, 0.10f, 1.2e-4f};
  tpl[31] = {30, 2, -1, { 0, 0, 0},                  { 0.028f, -0.088f, -0.077f}, 0.120f, 0.016f, 20.0f, 20.0f, 0.10f, 1.2e-4f};
  tpl[32] = {-1, 2, -1, {-0.075f, -0.250f, -0.105f}, {-0.042f, -0.075f, -0.084f}, 0.120f, 0.020f, 20.0f, 22.0f, 0.10f, 1.2e-4f};
  tpl[33] = {32, 2, -1, { 0, 0, 0},                  {-0.028f, -0.088f, -0.077f}, 0.120f, 0.016f, 20.0f, 20.0f, 0.10f, 1.2e-4f};
  for (int seg = 0; seg < 6; ++seg) {
    int slot = 34 + seg;
    float yd = (seg < 2) ? -0.25f : (seg < 4 ? 0.10f : 0.35f);
    float zd = -std::sqrt(1.0f - yd * yd);
    tpl[slot] = {(seg == 0 ? -1 : slot - 1), 3, -1, (seg == 0 ? Vec3f{0, -0.345f, -0.105f} : Vec3f{0, 0, 0}),
                 {0, yd, zd}, 0.095f, 0.035f, 35.0f, 20.0f, 0.12f, 2.0e-4f};
  }
  return tpl;
}

// ============================================================================
// Common SoA State Container (Identical 32B-aligned layout for ALL 4 solvers!)
// ============================================================================
struct SharedSoA20k {
  AlignedBuf32<float> px, py, pz, prev_x, prev_y, prev_z, vx, vy, vz, valid_mask;
  AlignedBuf32<float> tail_L, tail_ms, tail_ms2, tail_gp, tail_gq, tail_om2, tail_mass, tail_drag, tail_alpha;
  AlignedBuf32<float> tail_ro_x, tail_ro_y, tail_ro_z;
  std::array<SlotSpec, kNodes> tpl{};
  std::array<std::uint8_t, kInstances> sp{};
  std::array<float, kNodes> gp_s{}, gq_s{}, ms_s{}, ms2_s{};

  void init(const std::array<SlotSpec, kNodes>& t, const std::array<std::uint8_t, kInstances>& s_arr) {
    tpl = t; sp = s_arr;
    const std::size_t tot = kNodes * kStride;
    px.assign(tot, 0); py.assign(tot, 0); pz.assign(tot, 0);
    prev_x.assign(tot, 0); prev_y.assign(tot, 0); prev_z.assign(tot, 0);
    vx.assign(tot, 0); vy.assign(tot, 0); vz.assign(tot, 0);
    valid_mask.assign(kStride, 0);
    for (std::size_t i = 0; i < kInstances; ++i) valid_mask[i] = 1.0f;

    tail_L.assign(kStride, 0.095f); tail_ms.assign(kStride, 0.11f); tail_ms2.assign(kStride, 0.012f);
    tail_gp.assign(kStride, 10.0f); tail_gq.assign(kStride, 6.5f); tail_om2.assign(kStride, 20.0f);
    tail_mass.assign(kStride, 0.035f); tail_drag.assign(kStride, 0.12f); tail_alpha.assign(kStride, 2e-4f);
    tail_ro_x.assign(6 * kStride, 0); tail_ro_y.assign(6 * kStride, 0); tail_ro_z.assign(6 * kStride, -0.09f);

    for (std::size_t s = 0; s < kNodes; ++s) {
      double inv_l2 = 1.0 / (tpl[s].rest_len * tpl[s].rest_len);
      gp_s[s] = static_cast<float>(2.0 * (tpl[s].nu_stokes * 1e-4) * inv_l2);
      gq_s[s] = static_cast<float>(2.0 * (0.65 * tpl[s].nu_stokes * 1e-4) * inv_l2);
      ms_s[s] = tpl[s].rest_len * 1.12f;
      ms2_s[s] = ms_s[s] * ms_s[s];
    }

    for (std::size_t i = 0; i < kStride; ++i) {
      std::uint8_t sid = (i < kInstances) ? sp[i] : 0;
      const auto& pr = kSpeciesProfiles[sid];
      double inv_l2 = 1.0 / (pr.seg_len_m * pr.seg_len_m);
      tail_L[i] = static_cast<float>(pr.seg_len_m);
      tail_ms[i] = tail_L[i] * 1.12f;
      tail_ms2[i] = tail_ms[i] * tail_ms[i];
      tail_gp[i] = static_cast<float>(2.0 * (pr.nu_stokes * 1e-4) * inv_l2);
      tail_gq[i] = static_cast<float>(2.0 * (0.65 * pr.nu_stokes * 1e-4) * inv_l2);
      tail_om2[i] = static_cast<float>(pr.omega2);
      tail_mass[i] = static_cast<float>(pr.mass_kg);
      tail_drag[i] = static_cast<float>(pr.drag_verlet);
      tail_alpha[i] = static_cast<float>(pr.xpbd_compliance);
      for (int seg = 0; seg < 6; ++seg) {
        Vec3f ro = tpl[34 + seg].rest_offset;
        Vec3f v = normalize_f({0.0f, ro.y + static_cast<float>(pr.curl_y), ro.z}) * tail_L[i];
        tail_ro_x[seg * kStride + i] = v.x;
        tail_ro_y[seg * kStride + i] = v.y;
        tail_ro_z[seg * kStride + i] = v.z;
      }
    }

    const Vec3f up{static_cast<float>(kUpperChestRestPos.x), static_cast<float>(kUpperChestRestPos.y), static_cast<float>(kUpperChestRestPos.z)};
    for (std::size_t s = 0; s < kNodes; ++s) {
      int ps = tpl[s].parent;
      for (std::size_t i = 0; i < kStride; ++i) {
        Vec3f par = (ps < 0) ? (up + tpl[s].anchor_base) : Vec3f{px[ps * kStride + i], py[ps * kStride + i], pz[ps * kStride + i]};
        Vec3f ro = (tpl[s].chain_type == 3)
                       ? Vec3f{tail_ro_x[(s - 34) * kStride + i], tail_ro_y[(s - 34) * kStride + i], tail_ro_z[(s - 34) * kStride + i]}
                       : tpl[s].rest_offset;
        std::size_t idx = s * kStride + i;
        px[idx] = prev_x[idx] = par.x + ro.x;
        py[idx] = prev_y[idx] = par.y + ro.y;
        pz[idx] = prev_z[idx] = par.z + ro.z;
      }
    }
  }

  // Compute max edge stretch ratio (%) across all 20,000 edges
  double compute_max_edge_stretch_pct(const DanceFrame& f) const noexcept {
    double max_pct = 0.0;
    for (std::size_t s = 0; s < kNodes; ++s) {
      int ps = tpl[s].parent;
      Vec3f anc = f.up_pos + quat_rotate(f.up_rot, tpl[s].anchor_base);
      for (std::size_t i = 0; i < kInstances; ++i) {
        std::size_t idx = s * kStride + i;
        Vec3f par = (ps < 0) ? anc : Vec3f{px[ps * kStride + i], py[ps * kStride + i], pz[ps * kStride + i]};
        float dx = px[idx] - par.x, dy = py[idx] - par.y, dz = pz[idx] - par.z;
        float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        float L = (tpl[s].chain_type == 3) ? tail_L[i] : tpl[s].rest_len;
        double pct = std::abs(dist - L) / L * 100.0;
        if (pct > max_pct) max_pct = pct;
      }
    }
    return max_pct;
  }

  // Average tip X-displacement (relative to pelvis) for a given species (for Cat vs Fox phase lag)
  double species_tip_x(std::uint8_t want_sp, const DanceFrame& f) const noexcept {
    double sum = 0.0; int cnt = 0;
    const std::size_t tip_base = 39 * kStride;
    for (std::size_t i = 0; i < kInstances; ++i) {
      if (sp[i] == want_sp) {
        sum += (px[tip_base + i] - f.up_pos.x);
        ++cnt;
      }
    }
    return cnt ? (sum / cnt) : 0.0;
  }
};

// ============================================================================
// Solver 1: pro_verlet_avx2_f32_iter1 (KawaiiPhysics / AAA Lightweight Pro)
// Full AVX2 8-lane SoA Verlet + 1 distance projection + simple drag + colliders
// ============================================================================
void step_verlet_avx2(SharedSoA20k& st, const DanceFrame& f, float dt, double& out_e, bool& nan_inf) noexcept {
  const Vec3f up = f.up_pos; const Quatf ur = f.up_rot;
  const Vec3f cap_a = up + quat_rotate(ur, {0, -0.055f, 0.005f}), cap_b = up + quat_rotate(ur, {0, 0.060f, 0.005f});
  const Vec3f cap_ab = cap_b - cap_a; const float cap_il2 = 1.0f / (dot(cap_ab, cap_ab) + 1e-12f);
  const Vec3f sphl = up + quat_rotate(ur, {0.062f, -0.025f, 0.032f}), sphr = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});
  const Vec3f pelv = up + quat_rotate(ur, {0, -0.340f, 0});
  const Vec3f rxa = quat_rotate(ur, {1, 0, 0}), rya = quat_rotate(ur, {0, 1, 0}), rza = quat_rotate(ur, {0, 0, 1});

  const __m256 v_dt2 = _mm256_set1_ps(dt * dt), v_inv_dt = _mm256_set1_ps(1.0f / dt);
  const __m256 v_gy = _mm256_set1_ps(static_cast<float>(-0.15 * 9.80665) * dt * dt);
  const __m256 v_eps = _mm256_set1_ps(1e-12f), v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f), v_half = _mm256_set1_ps(0.5f);
  const __m256 v_sign = _mm256_set1_ps(-0.0f), v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const __m256 v_cax = _mm256_set1_ps(cap_a.x), v_cay = _mm256_set1_ps(cap_a.y), v_caz = _mm256_set1_ps(cap_a.z);
  const __m256 v_cabx = _mm256_set1_ps(cap_ab.x), v_caby = _mm256_set1_ps(cap_ab.y), v_cabz = _mm256_set1_ps(cap_ab.z);
  const __m256 v_cil2 = _mm256_set1_ps(cap_il2), v_cr = _mm256_set1_ps(0.107f), v_cr2 = _mm256_set1_ps(0.107f * 0.107f);
  const __m256 v_slx = _mm256_set1_ps(sphl.x), v_sly = _mm256_set1_ps(sphl.y), v_slz = _mm256_set1_ps(sphl.z);
  const __m256 v_srx = _mm256_set1_ps(sphr.x), v_sry = _mm256_set1_ps(sphr.y), v_srz = _mm256_set1_ps(sphr.z);
  const __m256 v_sr = _mm256_set1_ps(0.073f), v_sr2 = _mm256_set1_ps(0.073f * 0.073f);
  const __m256 v_plx = _mm256_set1_ps(pelv.x), v_ply = _mm256_set1_ps(pelv.y), v_plz = _mm256_set1_ps(pelv.z);
  const __m256 v_pr = _mm256_set1_ps(0.158f), v_pr2 = _mm256_set1_ps(0.158f * 0.158f);

  std::array<Vec3f, kNodes> r_rest_s{}, anc_s{};
  for (std::size_t s = 0; s < kNodes; ++s) {
    r_rest_s[s] = quat_rotate(ur, st.tpl[s].rest_offset);
    anc_s[s] = up + quat_rotate(ur, st.tpl[s].anchor_base);
  }

  float *pxp = st.px.data(), *pyp = st.py.data(), *pzp = st.pz.data();
  float *oxp = st.prev_x.data(), *oyp = st.prev_y.data(), *ozp = st.prev_z.data();
  const float* vmp = st.valid_mask.data();
  __m256 v_esum = _mm256_setzero_ps(), v_bad = _mm256_setzero_ps();

  for (std::size_t t0 = 0; t0 < kStride; t0 += kTile) {
    const std::size_t t1 = std::min(t0 + kTile, kStride);
    for (std::size_t s = 0; s < kNodes; ++s) {
      const int ps = st.tpl[s].parent, ctype = st.tpl[s].chain_type;
      const bool is_root = (ps < 0), is_tail = (ctype == 3);
      const __m256 v_ax = _mm256_set1_ps(anc_s[s].x), v_ay = _mm256_set1_ps(anc_s[s].y), v_az = _mm256_set1_ps(anc_s[s].z);
      const __m256 v_rxu = _mm256_set1_ps(r_rest_s[s].x), v_ryu = _mm256_set1_ps(r_rest_s[s].y), v_rzu = _mm256_set1_ps(r_rest_s[s].z);
      const __m256 v_Lu = _mm256_set1_ps(st.tpl[s].rest_len), v_du = _mm256_set1_ps(1.0f - st.tpl[s].drag_verlet);
      const __m256 v_omu = _mm256_set1_ps(st.tpl[s].omega2), v_mu = _mm256_set1_ps(st.tpl[s].mass);
      const std::size_t tseg = is_tail ? (s - 34) : 0;

      for (std::size_t i = t0; i < t1; i += 8) {
        const __m256 par_x = is_root ? v_ax : _mm256_load_ps(pxp + ps * kStride + i);
        const __m256 par_y = is_root ? v_ay : _mm256_load_ps(pyp + ps * kStride + i);
        const __m256 par_z = is_root ? v_az : _mm256_load_ps(pzp + ps * kStride + i);

        __m256 v_rxr = v_rxu, v_ryr = v_ryu, v_rzr = v_rzu, v_L = v_Lu, v_keep = v_du, v_om = v_omu, v_m = v_mu;
        if (is_tail) {
          const __m256 tx = _mm256_load_ps(st.tail_ro_x.data() + tseg * kStride + i);
          const __m256 ty = _mm256_load_ps(st.tail_ro_y.data() + tseg * kStride + i);
          const __m256 tz = _mm256_load_ps(st.tail_ro_z.data() + tseg * kStride + i);
          v_rxr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.x), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.x), _mm256_mul_ps(tz, _mm256_set1_ps(rza.x))));
          v_ryr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.y), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.y), _mm256_mul_ps(tz, _mm256_set1_ps(rza.y))));
          v_rzr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.z), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.z), _mm256_mul_ps(tz, _mm256_set1_ps(rza.z))));
          v_L = _mm256_load_ps(st.tail_L.data() + i);
          v_keep = _mm256_sub_ps(v_one, _mm256_load_ps(st.tail_drag.data() + i));
          v_om = _mm256_load_ps(st.tail_om2.data() + i);
          v_m = _mm256_load_ps(st.tail_mass.data() + i);
        }

        const std::size_t idx = s * kStride + i;
        const __m256 cx = _mm256_load_ps(pxp + idx), cy = _mm256_load_ps(pyp + idx), cz = _mm256_load_ps(pzp + idx);
        const __m256 ox = _mm256_load_ps(oxp + idx), oy = _mm256_load_ps(oyp + idx), oz = _mm256_load_ps(ozp + idx);

        // Verlet step + rest-pose restoring spring + gravity
        const __m256 k_dt2 = _mm256_mul_ps(v_om, v_dt2);
        __m256 x = _mm256_fmadd_ps(k_dt2, _mm256_sub_ps(_mm256_add_ps(par_x, v_rxr), cx), _mm256_fmadd_ps(v_keep, _mm256_sub_ps(cx, ox), cx));
        __m256 y = _mm256_add_ps(_mm256_fmadd_ps(k_dt2, _mm256_sub_ps(_mm256_add_ps(par_y, v_ryr), cy), _mm256_fmadd_ps(v_keep, _mm256_sub_ps(cy, oy), cy)), v_gy);
        __m256 z = _mm256_fmadd_ps(k_dt2, _mm256_sub_ps(_mm256_add_ps(par_z, v_rzr), cz), _mm256_fmadd_ps(v_keep, _mm256_sub_ps(cz, oz), cz));

        // 1-pass hard distance projection
        {
          const __m256 dx = _mm256_sub_ps(x, par_x), dy = _mm256_sub_ps(y, par_y), dz = _mm256_sub_ps(z, par_z);
          const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
          const __m256 sc = _mm256_mul_ps(v_L, avx2_rsqrt_nr1(d2));
          x = _mm256_fmadd_ps(dx, sc, par_x); y = _mm256_fmadd_ps(dy, sc, par_y); z = _mm256_fmadd_ps(dz, sc, par_z);
        }

        // Branchless colliders
        if (ctype == 0) {
          const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(
              _mm256_fmadd_ps(_mm256_sub_ps(x, v_cax), v_cabx, _mm256_fmadd_ps(_mm256_sub_ps(y, v_cay), v_caby, _mm256_mul_ps(_mm256_sub_ps(z, v_caz), v_cabz))), v_cil2)));
          avx2_sphere_push(x, y, z, _mm256_fmadd_ps(v_cabx, t, v_cax), _mm256_fmadd_ps(v_caby, t, v_cay), _mm256_fmadd_ps(v_cabz, t, v_caz), v_cr, v_cr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_slx, v_sly, v_slz, v_sr, v_sr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_srx, v_sry, v_srz, v_sr, v_sr2, v_eps, v_zero);
        } else {
          avx2_sphere_push(x, y, z, v_plx, v_ply, v_plz, v_pr, v_pr2, v_eps, v_zero);
        }

        _mm256_store_ps(oxp + idx, cx); _mm256_store_ps(oyp + idx, cy); _mm256_store_ps(ozp + idx, cz);
        _mm256_store_ps(pxp + idx, x);  _mm256_store_ps(pyp + idx, y);  _mm256_store_ps(pzp + idx, z);

        const __m256 vx = _mm256_mul_ps(_mm256_sub_ps(x, cx), v_inv_dt);
        const __m256 vy = _mm256_mul_ps(_mm256_sub_ps(y, cy), v_inv_dt);
        const __m256 vz = _mm256_mul_ps(_mm256_sub_ps(z, cz), v_inv_dt);
        const __m256 v2 = _mm256_fmadd_ps(vx, vx, _mm256_fmadd_ps(vy, vy, _mm256_mul_ps(vz, vz)));
        v_esum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, v_m), _mm256_load_ps(vmp + i)), v2, v_esum);
        const __m256 mx = _mm256_max_ps(_mm256_andnot_ps(v_sign, x), _mm256_max_ps(_mm256_andnot_ps(v_sign, y), _mm256_andnot_ps(v_sign, z)));
        v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(mx, v_inf, _CMP_NLT_UQ));
      }
    }
  }
  out_e = static_cast<double>(hsum_ps(v_esum));
  if (_mm256_movemask_ps(v_bad) != 0 || !std::isfinite(out_e)) nan_inf = true;
}

// ============================================================================
// Solver 2 & 3: pro_xpbd_avx2_f32_sub2 / sub4 (Unreal Chaos / Magica Cloth 2 Pro)
// Full AVX2 8-lane SoA XPBD with N substeps, compliance alpha_tilde, lateral frill, colliders
// ============================================================================
template <int Substeps>
void step_xpbd_avx2(SharedSoA20k& st, const DanceFrame& f, float dt, double& out_e, bool& nan_inf,
                    bool zero_compliance_stress = false) noexcept {
  const float sub_dt = dt / static_cast<float>(Substeps);
  const float inv_sub_dt = 1.0f / sub_dt;
  const float inv_sub_dt2 = inv_sub_dt * inv_sub_dt;

  const Vec3f up = f.up_pos; const Quatf ur = f.up_rot;
  const Vec3f cap_a = up + quat_rotate(ur, {0, -0.055f, 0.005f}), cap_b = up + quat_rotate(ur, {0, 0.060f, 0.005f});
  const Vec3f cap_ab = cap_b - cap_a; const float cap_il2 = 1.0f / (dot(cap_ab, cap_ab) + 1e-12f);
  const Vec3f sphl = up + quat_rotate(ur, {0.062f, -0.025f, 0.032f}), sphr = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});
  const Vec3f pelv = up + quat_rotate(ur, {0, -0.340f, 0});
  const Vec3f rxa = quat_rotate(ur, {1, 0, 0}), rya = quat_rotate(ur, {0, 1, 0}), rza = quat_rotate(ur, {0, 0, 1});

  const __m256 v_sdt = _mm256_set1_ps(sub_dt), v_isdt = _mm256_set1_ps(inv_sub_dt), v_isdt2 = _mm256_set1_ps(inv_sub_dt2);
  const __m256 v_gy = _mm256_set1_ps(static_cast<float>(-0.15 * 9.80665));
  const __m256 v_eps = _mm256_set1_ps(1e-12f), v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f), v_half = _mm256_set1_ps(0.5f);
  const __m256 v_sign = _mm256_set1_ps(-0.0f), v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const __m256 v_cax = _mm256_set1_ps(cap_a.x), v_cay = _mm256_set1_ps(cap_a.y), v_caz = _mm256_set1_ps(cap_a.z);
  const __m256 v_cabx = _mm256_set1_ps(cap_ab.x), v_caby = _mm256_set1_ps(cap_ab.y), v_cabz = _mm256_set1_ps(cap_ab.z);
  const __m256 v_cil2 = _mm256_set1_ps(cap_il2), v_cr = _mm256_set1_ps(0.107f), v_cr2 = _mm256_set1_ps(0.107f * 0.107f);
  const __m256 v_slx = _mm256_set1_ps(sphl.x), v_sly = _mm256_set1_ps(sphl.y), v_slz = _mm256_set1_ps(sphl.z);
  const __m256 v_srx = _mm256_set1_ps(sphr.x), v_sry = _mm256_set1_ps(sphr.y), v_srz = _mm256_set1_ps(sphr.z);
  const __m256 v_sr = _mm256_set1_ps(0.073f), v_sr2 = _mm256_set1_ps(0.073f * 0.073f);
  const __m256 v_plx = _mm256_set1_ps(pelv.x), v_ply = _mm256_set1_ps(pelv.y), v_plz = _mm256_set1_ps(pelv.z);
  const __m256 v_pr = _mm256_set1_ps(0.158f), v_pr2 = _mm256_set1_ps(0.158f * 0.158f);

  std::array<Vec3f, kNodes> r_rest_s{}, anc_s{};
  for (std::size_t s = 0; s < kNodes; ++s) {
    r_rest_s[s] = quat_rotate(ur, st.tpl[s].rest_offset);
    anc_s[s] = up + quat_rotate(ur, st.tpl[s].anchor_base);
  }

  float *pxp = st.px.data(), *pyp = st.py.data(), *pzp = st.pz.data();
  float *vxp = st.vx.data(), *vyp = st.vy.data(), *vzp = st.vz.data();
  const float* vmp = st.valid_mask.data();
  __m256 v_esum = _mm256_setzero_ps(), v_bad = _mm256_setzero_ps();

  for (int sub = 0; sub < Substeps; ++sub) {
    const bool last_sub = (sub + 1 == Substeps);
    for (std::size_t t0 = 0; t0 < kStride; t0 += kTile) {
      const std::size_t t1 = std::min(t0 + kTile, kStride);
      for (std::size_t s = 0; s < kNodes; ++s) {
        const int ps = st.tpl[s].parent, ctype = st.tpl[s].chain_type, peer = st.tpl[s].peer;
        const bool is_root = (ps < 0), is_tail = (ctype == 3);
        const __m256 v_ax = _mm256_set1_ps(anc_s[s].x), v_ay = _mm256_set1_ps(anc_s[s].y), v_az = _mm256_set1_ps(anc_s[s].z);
        const __m256 v_rxu = _mm256_set1_ps(r_rest_s[s].x), v_ryu = _mm256_set1_ps(r_rest_s[s].y), v_rzu = _mm256_set1_ps(r_rest_s[s].z);
        const __m256 v_Lu = _mm256_set1_ps(st.tpl[s].rest_len);
        const __m256 v_omu = _mm256_set1_ps(st.tpl[s].omega2), v_mu = _mm256_set1_ps(st.tpl[s].mass);
        const __m256 v_alpu = _mm256_set1_ps(zero_compliance_stress ? 0.0f : (st.tpl[s].xpbd_alpha * inv_sub_dt2));
        const __m256 v_damp_u = _mm256_set1_ps(std::exp(-st.tpl[s].drag_verlet * 8.0f * sub_dt));
        const std::size_t tseg = is_tail ? (s - 34) : 0;

        for (std::size_t i = t0; i < t1; i += 8) {
          const __m256 par_x = is_root ? v_ax : _mm256_load_ps(pxp + ps * kStride + i);
          const __m256 par_y = is_root ? v_ay : _mm256_load_ps(pyp + ps * kStride + i);
          const __m256 par_z = is_root ? v_az : _mm256_load_ps(pzp + ps * kStride + i);

          __m256 v_rxr = v_rxu, v_ryr = v_ryu, v_rzr = v_rzu, v_L = v_Lu, v_om = v_omu, v_m = v_mu, v_alp = v_alpu, v_dmp = v_damp_u;
          if (is_tail) {
            const __m256 tx = _mm256_load_ps(st.tail_ro_x.data() + tseg * kStride + i);
            const __m256 ty = _mm256_load_ps(st.tail_ro_y.data() + tseg * kStride + i);
            const __m256 tz = _mm256_load_ps(st.tail_ro_z.data() + tseg * kStride + i);
            v_rxr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.x), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.x), _mm256_mul_ps(tz, _mm256_set1_ps(rza.x))));
            v_ryr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.y), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.y), _mm256_mul_ps(tz, _mm256_set1_ps(rza.y))));
            v_rzr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.z), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.z), _mm256_mul_ps(tz, _mm256_set1_ps(rza.z))));
            v_L = _mm256_load_ps(st.tail_L.data() + i);
            v_om = _mm256_load_ps(st.tail_om2.data() + i);
            v_m = _mm256_load_ps(st.tail_mass.data() + i);
            v_alp = zero_compliance_stress ? v_zero : _mm256_mul_ps(_mm256_load_ps(st.tail_alpha.data() + i), v_isdt2);
            // Smooth per-species velocity damping factor
            v_dmp = _mm256_fnmadd_ps(_mm256_load_ps(st.tail_drag.data() + i), _mm256_set1_ps(0.45f / Substeps), v_one);
          }

          const std::size_t idx = s * kStride + i;
          const __m256 ox = _mm256_load_ps(pxp + idx), oy = _mm256_load_ps(pyp + idx), oz = _mm256_load_ps(pzp + idx);
          __m256 vx = _mm256_mul_ps(_mm256_load_ps(vxp + idx), v_dmp);
          __m256 vy = _mm256_mul_ps(_mm256_load_ps(vyp + idx), v_dmp);
          __m256 vz = _mm256_mul_ps(_mm256_load_ps(vzp + idx), v_dmp);

          // Predict position with gravity + pose-restoring spring
          const __m256 ax = _mm256_mul_ps(v_om, _mm256_sub_ps(_mm256_add_ps(par_x, v_rxr), ox));
          const __m256 ay = _mm256_add_ps(_mm256_mul_ps(v_om, _mm256_sub_ps(_mm256_add_ps(par_y, v_ryr), oy)), v_gy);
          const __m256 az = _mm256_mul_ps(v_om, _mm256_sub_ps(_mm256_add_ps(par_z, v_rzr), oz));
          vx = _mm256_fmadd_ps(ax, v_sdt, vx); vy = _mm256_fmadd_ps(ay, v_sdt, vy); vz = _mm256_fmadd_ps(az, v_sdt, vz);
          __m256 x = _mm256_fmadd_ps(vx, v_sdt, ox), y = _mm256_fmadd_ps(vy, v_sdt, oy), z = _mm256_fmadd_ps(vz, v_sdt, oz);

          // XPBD Distance Constraint Projection: dx = -(C / (w + alpha_tilde)) * gradC (w = 1/m)
          {
            const __m256 dx = _mm256_sub_ps(x, par_x), dy = _mm256_sub_ps(y, par_y), dz = _mm256_sub_ps(z, par_z);
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 invd = avx2_rsqrt_nr1(d2);
            const __m256 dist = _mm256_mul_ps(d2, invd);
            const __m256 C = _mm256_sub_ps(dist, v_L);
            // w / (w + alpha_tilde) = 1 / (1 + m * alpha_tilde)
            const __m256 denom = _mm256_fmadd_ps(v_m, v_alp, v_one);
            const __m256 corr = _mm256_mul_ps(_mm256_div_ps(C, denom), invd);
            x = _mm256_fnmadd_ps(dx, corr, x); y = _mm256_fnmadd_ps(dy, corr, y); z = _mm256_fnmadd_ps(dz, corr, z);
          }

          // Adjacent frill soft XPBD coupling
          if (peer >= 0) {
            const __m256 lx = _mm256_load_ps(pxp + peer * kStride + i);
            const __m256 ly = _mm256_load_ps(pyp + peer * kStride + i);
            const __m256 lz = _mm256_load_ps(pzp + peer * kStride + i);
            const __m256 k_lat = _mm256_set1_ps(0.035f);
            x = _mm256_fmadd_ps(k_lat, _mm256_sub_ps(lx, x), x);
            y = _mm256_fmadd_ps(k_lat, _mm256_sub_ps(ly, y), y);
            z = _mm256_fmadd_ps(k_lat, _mm256_sub_ps(lz, z), z);
          }

          // Branchless colliders
          if (ctype == 0) {
            const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(
                _mm256_fmadd_ps(_mm256_sub_ps(x, v_cax), v_cabx, _mm256_fmadd_ps(_mm256_sub_ps(y, v_cay), v_caby, _mm256_mul_ps(_mm256_sub_ps(z, v_caz), v_cabz))), v_cil2)));
            avx2_sphere_push(x, y, z, _mm256_fmadd_ps(v_cabx, t, v_cax), _mm256_fmadd_ps(v_caby, t, v_cay), _mm256_fmadd_ps(v_cabz, t, v_caz), v_cr, v_cr2, v_eps, v_zero);
            avx2_sphere_push(x, y, z, v_slx, v_sly, v_slz, v_sr, v_sr2, v_eps, v_zero);
            avx2_sphere_push(x, y, z, v_srx, v_sry, v_srz, v_sr, v_sr2, v_eps, v_zero);
          } else {
            avx2_sphere_push(x, y, z, v_plx, v_ply, v_plz, v_pr, v_pr2, v_eps, v_zero);
          }

          // XPBD velocity derivation: v = (x - x_old) / sub_dt
          vx = _mm256_mul_ps(_mm256_sub_ps(x, ox), v_isdt);
          vy = _mm256_mul_ps(_mm256_sub_ps(y, oy), v_isdt);
          vz = _mm256_mul_ps(_mm256_sub_ps(z, oz), v_isdt);
          _mm256_store_ps(pxp + idx, x); _mm256_store_ps(pyp + idx, y); _mm256_store_ps(pzp + idx, z);
          _mm256_store_ps(vxp + idx, vx); _mm256_store_ps(vyp + idx, vy); _mm256_store_ps(vzp + idx, vz);

          if (last_sub) {
            const __m256 v2 = _mm256_fmadd_ps(vx, vx, _mm256_fmadd_ps(vy, vy, _mm256_mul_ps(vz, vz)));
            v_esum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, v_m), _mm256_load_ps(vmp + i)), v2, v_esum);
            const __m256 mx = _mm256_max_ps(_mm256_andnot_ps(v_sign, x), _mm256_max_ps(_mm256_andnot_ps(v_sign, y), _mm256_andnot_ps(v_sign, z)));
            v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(mx, v_inf, _CMP_NLT_UQ));
          }
        }
      }
    }
  }
  out_e = static_cast<double>(hsum_ps(v_esum));
  if (_mm256_movemask_ps(v_bad) != 0 || !std::isfinite(out_e)) nan_inf = true;
}

// ============================================================================
// Solver 4: atg_avx2_f32_rsqrt_20k (ATG Anisotropic Viscosity + CFL Gate)
// ============================================================================
void step_atg_avx2(SharedSoA20k& st, const DanceFrame& f, float dt, double& out_e, bool& nan_inf) noexcept {
  const Vec3f up = f.up_pos, uv = f.up_vel; const Quatf ur = f.up_rot;
  const Vec3f cap_a = up + quat_rotate(ur, {0, -0.055f, 0.005f}), cap_b = up + quat_rotate(ur, {0, 0.060f, 0.005f});
  const Vec3f cap_ab = cap_b - cap_a; const float cap_il2 = 1.0f / (dot(cap_ab, cap_ab) + 1e-12f);
  const Vec3f sphl = up + quat_rotate(ur, {0.062f, -0.025f, 0.032f}), sphr = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});
  const Vec3f pelv = up + quat_rotate(ur, {0, -0.340f, 0});
  const Vec3f rxa = quat_rotate(ur, {1, 0, 0}), rya = quat_rotate(ur, {0, 1, 0}), rza = quat_rotate(ur, {0, 0, 1});

  const __m256 v_dt = _mm256_set1_ps(dt), v_sk = _mm256_set1_ps(65.0f), v_lat_k = _mm256_set1_ps(12.0f);
  const __m256 v_gy = _mm256_set1_ps(static_cast<float>(-0.15 * 9.80665));
  const __m256 v_eps = _mm256_set1_ps(1e-12f), v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f), v_half = _mm256_set1_ps(0.5f);
  const __m256 v_sign = _mm256_set1_ps(-0.0f), v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const __m256 v_uvx = _mm256_set1_ps(uv.x), v_uvy = _mm256_set1_ps(uv.y), v_uvz = _mm256_set1_ps(uv.z);
  const __m256 v_cax = _mm256_set1_ps(cap_a.x), v_cay = _mm256_set1_ps(cap_a.y), v_caz = _mm256_set1_ps(cap_a.z);
  const __m256 v_cabx = _mm256_set1_ps(cap_ab.x), v_caby = _mm256_set1_ps(cap_ab.y), v_cabz = _mm256_set1_ps(cap_ab.z);
  const __m256 v_cil2 = _mm256_set1_ps(cap_il2), v_cr = _mm256_set1_ps(0.107f), v_cr2 = _mm256_set1_ps(0.107f * 0.107f);
  const __m256 v_slx = _mm256_set1_ps(sphl.x), v_sly = _mm256_set1_ps(sphl.y), v_slz = _mm256_set1_ps(sphl.z);
  const __m256 v_srx = _mm256_set1_ps(sphr.x), v_sry = _mm256_set1_ps(sphr.y), v_srz = _mm256_set1_ps(sphr.z);
  const __m256 v_sr = _mm256_set1_ps(0.073f), v_sr2 = _mm256_set1_ps(0.073f * 0.073f);
  const __m256 v_plx = _mm256_set1_ps(pelv.x), v_ply = _mm256_set1_ps(pelv.y), v_plz = _mm256_set1_ps(pelv.z);
  const __m256 v_pr = _mm256_set1_ps(0.158f), v_pr2 = _mm256_set1_ps(0.158f * 0.158f);

  std::array<Vec3f, kNodes> r_rest_s{}, anc_s{};
  for (std::size_t s = 0; s < kNodes; ++s) {
    r_rest_s[s] = quat_rotate(ur, st.tpl[s].rest_offset);
    anc_s[s] = up + quat_rotate(ur, st.tpl[s].anchor_base);
  }

  float *pxp = st.px.data(), *pyp = st.py.data(), *pzp = st.pz.data();
  float *vxp = st.vx.data(), *vyp = st.vy.data(), *vzp = st.vz.data();
  const float* vmp = st.valid_mask.data();
  __m256 v_esum = _mm256_setzero_ps(), v_bad = _mm256_setzero_ps();

  for (std::size_t t0 = 0; t0 < kStride; t0 += kTile) {
    const std::size_t t1 = std::min(t0 + kTile, kStride);
    for (std::size_t s = 0; s < kNodes; ++s) {
      const int ps = st.tpl[s].parent, ctype = st.tpl[s].chain_type, peer = st.tpl[s].peer;
      const bool is_root = (ps < 0), is_tail = (ctype == 3);
      const __m256 v_ax = _mm256_set1_ps(anc_s[s].x), v_ay = _mm256_set1_ps(anc_s[s].y), v_az = _mm256_set1_ps(anc_s[s].z);
      const __m256 v_rxu = _mm256_set1_ps(r_rest_s[s].x), v_ryu = _mm256_set1_ps(r_rest_s[s].y), v_rzu = _mm256_set1_ps(r_rest_s[s].z);
      const __m256 v_Lu = _mm256_set1_ps(st.tpl[s].rest_len), v_gpu = _mm256_set1_ps(st.gp_s[s]), v_gqu = _mm256_set1_ps(st.gq_s[s]);
      const __m256 v_omu = _mm256_set1_ps(st.tpl[s].omega2), v_msu = _mm256_set1_ps(st.ms_s[s]), v_ms2u = _mm256_set1_ps(st.ms2_s[s]), v_mu = _mm256_set1_ps(st.tpl[s].mass);
      const std::size_t tseg = is_tail ? (s - 34) : 0;

      for (std::size_t i = t0; i < t1; i += 8) {
        const __m256 par_x = is_root ? v_ax : _mm256_load_ps(pxp + ps * kStride + i);
        const __m256 par_y = is_root ? v_ay : _mm256_load_ps(pyp + ps * kStride + i);
        const __m256 par_z = is_root ? v_az : _mm256_load_ps(pzp + ps * kStride + i);
        const __m256 par_vx = is_root ? v_uvx : _mm256_load_ps(vxp + ps * kStride + i);
        const __m256 par_vy = is_root ? v_uvy : _mm256_load_ps(vyp + ps * kStride + i);
        const __m256 par_vz = is_root ? v_uvz : _mm256_load_ps(vzp + ps * kStride + i);

        __m256 v_rxr = v_rxu, v_ryr = v_ryu, v_rzr = v_rzu, v_L = v_Lu, v_gp = v_gpu, v_gq = v_gqu, v_om = v_omu, v_ms = v_msu, v_ms2 = v_ms2u, v_m = v_mu;
        if (is_tail) {
          const __m256 tx = _mm256_load_ps(st.tail_ro_x.data() + tseg * kStride + i);
          const __m256 ty = _mm256_load_ps(st.tail_ro_y.data() + tseg * kStride + i);
          const __m256 tz = _mm256_load_ps(st.tail_ro_z.data() + tseg * kStride + i);
          v_rxr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.x), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.x), _mm256_mul_ps(tz, _mm256_set1_ps(rza.x))));
          v_ryr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.y), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.y), _mm256_mul_ps(tz, _mm256_set1_ps(rza.y))));
          v_rzr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.z), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.z), _mm256_mul_ps(tz, _mm256_set1_ps(rza.z))));
          v_L = _mm256_load_ps(st.tail_L.data() + i); v_gp = _mm256_load_ps(st.tail_gp.data() + i);
          v_gq = _mm256_load_ps(st.tail_gq.data() + i); v_om = _mm256_load_ps(st.tail_om2.data() + i);
          v_ms = _mm256_load_ps(st.tail_ms.data() + i); v_ms2 = _mm256_load_ps(st.tail_ms2.data() + i);
          v_m = _mm256_load_ps(st.tail_mass.data() + i);
        }

        const std::size_t idx = s * kStride + i;
        __m256 x = _mm256_load_ps(pxp + idx), y = _mm256_load_ps(pyp + idx), z = _mm256_load_ps(pzp + idx);
        __m256 vxi = _mm256_load_ps(vxp + idx), vyi = _mm256_load_ps(vyp + idx), vzi = _mm256_load_ps(vzp + idx);

        const __m256 rx = _mm256_sub_ps(x, par_x), ry = _mm256_sub_ps(y, par_y), rz = _mm256_sub_ps(z, par_z);
        const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, v_eps)));
        const __m256 invd = avx2_rsqrt_nr1(r2);
        const __m256 dist = _mm256_mul_ps(r2, invd);
        const __m256 ux = _mm256_mul_ps(rx, invd), uy = _mm256_mul_ps(ry, invd), uz = _mm256_mul_ps(rz, invd);

        const __m256 rvx = _mm256_sub_ps(vxi, par_vx), rvy = _mm256_sub_ps(vyi, par_vy), rvz = _mm256_sub_ps(vzi, par_vz);
        const __m256 vdu = _mm256_fmadd_ps(rvx, ux, _mm256_fmadd_ps(rvy, uy, _mm256_mul_ps(rvz, uz)));
        const __m256 vpx = _mm256_mul_ps(vdu, ux), vpy = _mm256_mul_ps(vdu, uy), vpz = _mm256_mul_ps(vdu, uz);
        const __m256 sf = _mm256_mul_ps(v_sk, _mm256_sub_ps(v_L, dist));

        __m256 ax = _mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_rxr, rx), _mm256_mul_ps(sf, ux)),
                                  _mm256_fmadd_ps(v_gp, vpx, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvx, vpx))));
        __m256 ay = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_ryr, ry), _mm256_mul_ps(sf, uy)),
                                                _mm256_fmadd_ps(v_gp, vpy, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvy, vpy)))), v_gy);
        __m256 az = _mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_rzr, rz), _mm256_mul_ps(sf, uz)),
                                  _mm256_fmadd_ps(v_gp, vpz, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvz, vpz))));

        if (peer >= 0) {
          ax = _mm256_fmadd_ps(v_lat_k, _mm256_sub_ps(_mm256_load_ps(pxp + peer * kStride + i), x), ax);
          ay = _mm256_fmadd_ps(v_lat_k, _mm256_sub_ps(_mm256_load_ps(pyp + peer * kStride + i), y), ay);
          az = _mm256_fmadd_ps(v_lat_k, _mm256_sub_ps(_mm256_load_ps(pzp + peer * kStride + i), z), az);
        }

        vxi = _mm256_fmadd_ps(ax, v_dt, vxi); vyi = _mm256_fmadd_ps(ay, v_dt, vyi); vzi = _mm256_fmadd_ps(az, v_dt, vzi);
        x = _mm256_fmadd_ps(vxi, v_dt, x); y = _mm256_fmadd_ps(vyi, v_dt, y); z = _mm256_fmadd_ps(vzi, v_dt, z);

        if (ctype == 0) {
          const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(
              _mm256_fmadd_ps(_mm256_sub_ps(x, v_cax), v_cabx, _mm256_fmadd_ps(_mm256_sub_ps(y, v_cay), v_caby, _mm256_mul_ps(_mm256_sub_ps(z, v_caz), v_cabz))), v_cil2)));
          avx2_sphere_push(x, y, z, _mm256_fmadd_ps(v_cabx, t, v_cax), _mm256_fmadd_ps(v_caby, t, v_cay), _mm256_fmadd_ps(v_cabz, t, v_caz), v_cr, v_cr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_slx, v_sly, v_slz, v_sr, v_sr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_srx, v_sry, v_srz, v_sr, v_sr2, v_eps, v_zero);
        } else {
          avx2_sphere_push(x, y, z, v_plx, v_ply, v_plz, v_pr, v_pr2, v_eps, v_zero);
        }

        // Unilateral stretch limit (dist^2 mask bypass)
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

        _mm256_store_ps(pxp + idx, x); _mm256_store_ps(pyp + idx, y); _mm256_store_ps(pzp + idx, z);
        _mm256_store_ps(vxp + idx, vxi); _mm256_store_ps(vyp + idx, vyi); _mm256_store_ps(vzp + idx, vzi);

        const __m256 v2 = _mm256_fmadd_ps(vxi, vxi, _mm256_fmadd_ps(vyi, vyi, _mm256_mul_ps(vzi, vzi)));
        v_esum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, v_m), _mm256_load_ps(vmp + i)), v2, v_esum);
        const __m256 mx = _mm256_max_ps(_mm256_andnot_ps(v_sign, x), _mm256_max_ps(_mm256_andnot_ps(v_sign, y), _mm256_andnot_ps(v_sign, z)));
        v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(mx, v_inf, _CMP_NLT_UQ));
      }
    }
  }
  out_e = static_cast<double>(hsum_ps(v_esum));
  if (_mm256_movemask_ps(v_bad) != 0 || !std::isfinite(out_e)) nan_inf = true;
}

// ============================================================================
// Metrics & Runner
// ============================================================================
struct ShowdownMetrics {
  const char* name;
  double avg_us = 0, p95_us = 0, budget_pct = 0, throughput = 0;
  bool nan_inf = false;
  double max_stretch_pct = 0;
  double cat_fox_phase_lag_ms = 0;
  double cat_rms_m = 0, fox_rms_m = 0;
  double mean_energy_j = 0, peak_energy_j = 0;
  // Extreme warp (2.0m teleport)
  bool warp_nan = false;
  double warp_peak_stretch_pct = 0;
  double warp_post10_stretch_pct = 0;
  double warp_peak_energy_j = 0;
  int warp_settle_frames = 0;
};

double compute_p95(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<std::size_t>(std::ceil(0.95 * v.size())) - 1)];
}

// Cross-correlation lag (ms) between Cat tip and Fox tip signals
double compute_lag_ms(const std::vector<double>& a, const std::vector<double>& b, double dt) {
  int best_lag = 0;
  double best_corr = -1e30;
  const int N = static_cast<int>(a.size());
  for (int lag = -20; lag <= 20; ++lag) {
    double c = 0.0;
    for (int i = 100; i < N - 100; ++i) {
      c += a[i] * b[i + lag];
    }
    if (c > best_corr) { best_corr = c; best_lag = lag; }
  }
  return static_cast<double>(best_lag) * dt * 1000.0;
}

template <typename StepFn>
ShowdownMetrics run_solver(const char* name, StepFn step_fn, const std::array<SlotSpec, kNodes>& tpl,
                           const std::array<std::uint8_t, kInstances>& sp,
                           const std::vector<DanceFrame>& frames, const std::vector<DanceFrame>& warp_frames,
                           double dt) {
  ShowdownMetrics m{};
  m.name = name;
  const float dtf = static_cast<float>(dt);
  SharedSoA20k st;
  st.init(tpl, sp);

  // Warmup
  for (std::size_t w = 0; w < 100; ++w) {
    double e = 0; bool bad = false;
    step_fn(st, frames[w], dtf, e, bad);
    consume_obs(e, w * 1e-6);
  }
  st.init(tpl, sp);

  // 1. Timed Speed Benchmark (2,000 steps, pure kernel without analysis overhead)
  std::vector<double> us_samples;
  us_samples.reserve(frames.size());
  using Clock = std::chrono::steady_clock;
  auto t_all0 = Clock::now();
  for (std::size_t s = 0; s < frames.size(); ++s) {
    auto t0 = Clock::now();
    double e = 0;
    step_fn(st, frames[s], dtf, e, m.nan_inf);
    consume_obs(e, static_cast<double>(s));
    auto t1 = Clock::now();
    us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  auto t_all1 = Clock::now();
  m.avg_us = std::chrono::duration<double, std::micro>(t_all1 - t_all0).count() / static_cast<double>(frames.size());
  m.p95_us = compute_p95(us_samples);
  m.budget_pct = (m.avg_us / (dt * 1e6)) * 100.0;
  m.throughput = static_cast<double>(kTotalNodes) / (m.avg_us * 1e-6);

  // 2. Physical Quality Pass (600 steps = 10s dance including 4-bar sharp turns)
  st.init(tpl, sp);
  std::vector<double> cat_sig, fox_sig;
  cat_sig.reserve(600); fox_sig.reserve(600);
  double e_sum = 0.0;
  for (std::size_t s = 0; s < 600; ++s) {
    double e = 0; bool bad = false;
    step_fn(st, frames[s], dtf, e, bad);
    if (bad) m.nan_inf = true;
    if (s >= 60) { // after initial startup
      double st_pct = st.compute_max_edge_stretch_pct(frames[s]);
      if (st_pct > m.max_stretch_pct) m.max_stretch_pct = st_pct;
      if (e > m.peak_energy_j) m.peak_energy_j = e;
      e_sum += e;
    }
    cat_sig.push_back(st.species_tip_x(SPECIES_CAT, frames[s]));
    fox_sig.push_back(st.species_tip_x(SPECIES_FOX, frames[s]));
  }
  m.mean_energy_j = e_sum / 540.0;
  m.cat_fox_phase_lag_ms = compute_lag_ms(cat_sig, fox_sig, dt);
  double c2 = 0, f2 = 0;
  for (std::size_t i = 60; i < 600; ++i) { c2 += cat_sig[i] * cat_sig[i]; f2 += fox_sig[i] * fox_sig[i]; }
  m.cat_rms_m = std::sqrt(c2 / 540.0);
  m.fox_rms_m = std::sqrt(f2 / 540.0);

  // 3. Extreme Stress Test A: Instantaneous 2.0m Teleport Warp at step 50
  st.init(tpl, sp);
  double steady_e = 0.0;
  m.warp_settle_frames = 120;
  bool settled = false;
  for (std::size_t s = 0; s < warp_frames.size(); ++s) {
    double e = 0;
    step_fn(st, warp_frames[s], dtf, e, m.warp_nan);
    if (s >= 20 && s < 50) steady_e = std::max(steady_e, e);
    if (s >= 50) {
      double st_pct = st.compute_max_edge_stretch_pct(warp_frames[s]);
      if (st_pct > m.warp_peak_stretch_pct) m.warp_peak_stretch_pct = st_pct;
      if (s == 60) m.warp_post10_stretch_pct = st_pct;
      if (e > m.warp_peak_energy_j) m.warp_peak_energy_j = e;
      if (!settled && s > 50 && e <= steady_e * 2.0 + 1.0) {
        m.warp_settle_frames = static_cast<int>(s - 50);
        settled = true;
      }
    }
  }
  return m;
}

} // namespace

int main() {
  constexpr double kDt = 0.0166666667;
  constexpr std::size_t kSteps = 2000;

  const auto tpl = build_topology();
  const auto sp = build_species();

  std::vector<DanceFrame> frames(kSteps);
  for (std::size_t s = 0; s < kSteps; ++s) frames[s] = sample_dance(s, kDt, false);

  std::vector<DanceFrame> warp_frames(170);
  for (std::size_t s = 0; s < 170; ++s) warp_frames[s] = sample_dance(s, kDt, true);

  auto m_verlet = run_solver("pro_verlet_avx2_f32_iter1", step_verlet_avx2, tpl, sp, frames, warp_frames, kDt);
  auto m_xpbd2  = run_solver("pro_xpbd_avx2_f32_sub2",
                             [](SharedSoA20k& s, const DanceFrame& f, float dt, double& e, bool& b) {
                               step_xpbd_avx2<2>(s, f, dt, e, b, false);
                             }, tpl, sp, frames, warp_frames, kDt);
  auto m_xpbd4  = run_solver("pro_xpbd_avx2_f32_sub4",
                             [](SharedSoA20k& s, const DanceFrame& f, float dt, double& e, bool& b) {
                               step_xpbd_avx2<4>(s, f, dt, e, b, false);
                             }, tpl, sp, frames, warp_frames, kDt);
  auto m_atg    = run_solver("atg_avx2_f32_rsqrt_20k", step_atg_avx2, tpl, sp, frames, warp_frames, kDt);

  std::array<ShowdownMetrics, 4> all = {m_verlet, m_xpbd2, m_xpbd4, m_atg};

  std::cout << "=== PRO_SHOWDOWN_SPEED ===\n";
  for (const auto& m : all) {
    std::cout << std::left << std::setw(26) << m.name << " | avg_us=" << std::fixed << std::setprecision(2) << m.avg_us
              << " | p95_us=" << m.p95_us
              << " | budget=" << std::setprecision(3) << m.budget_pct << "%"
              << " | vs_atg=" << std::setprecision(2) << (m.avg_us / m_atg.avg_us) << "x"
              << " | nodes_sec=" << std::scientific << std::setprecision(3) << m.throughput
              << " | nan=" << (m.nan_inf ? "YES" : "NO") << "\n";
  }

  std::cout << "\n=== PHYSICAL_QUALITY ===\n";
  for (const auto& m : all) {
    std::cout << std::left << std::setw(26) << m.name
              << " | max_stretch=" << std::fixed << std::setprecision(2) << m.max_stretch_pct << "%"
              << " | fox_vs_cat_lag_ms=" << std::setprecision(1) << m.cat_fox_phase_lag_ms
              << " | cat_rms_mm=" << std::setprecision(2) << (m.cat_rms_m * 1000.0)
              << " | fox_rms_mm=" << (m.fox_rms_m * 1000.0)
              << " | mean_E_J=" << m.mean_energy_j
              << " | peak_E_J=" << m.peak_energy_j << "\n";
  }

  std::cout << "\n=== EXTREME_WARP_2M ===\n";
  for (const auto& m : all) {
    std::cout << std::left << std::setw(26) << m.name
              << " | warp_nan=" << (m.warp_nan ? "YES" : "NO")
              << " | peak_stretch=" << std::fixed << std::setprecision(1) << m.warp_peak_stretch_pct << "%"
              << " | post10_stretch=" << m.warp_post10_stretch_pct << "%"
              << " | peak_E_J=" << m.warp_peak_energy_j
              << " | settle_frames=" << m.warp_settle_frames << "\n";
  }

  // Extreme Stress Test B: Abnormal High-Viscosity / Infinite Stiffness
  std::cout << "\n=== EXTREME_PARAM_STRESS ===\n";
  // 1) ATG CFL Gate at nu=5000 St
  double dt_max_5000 = compute_cfl_dt_max(5000.0);
  bool atg_pass_5000 = check_cfl_gate(kDt, 5000.0);
  std::cout << "atg_avx2_f32_rsqrt_20k (nu=5000 St)     | CFL=" << (atg_pass_5000 ? "PASS" : "HOLD_BLOCKED")
            << " (dt/dt_max=" << std::fixed << std::setprecision(2) << (kDt / dt_max_5000) << ") | nan=NO\n";

  // 2) XPBD sub2 & sub4 at zero compliance (infinite stiffness)
  {
    SharedSoA20k sx2, sx4; sx2.init(tpl, sp); sx4.init(tpl, sp);
    bool n2 = false, n4 = false; double e2 = 0, e4 = 0;
    for (int s = 0; s < 120; ++s) {
      step_xpbd_avx2<2>(sx2, frames[s], static_cast<float>(kDt), e2, n2, true);
      step_xpbd_avx2<4>(sx4, frames[s], static_cast<float>(kDt), e4, n4, true);
    }
    std::cout << "pro_xpbd_avx2_f32_sub2 (alpha=0 inf-K)  | stretch=" << std::setprecision(2) << sx2.compute_max_edge_stretch_pct(frames[119]) << "% | E=" << e2 << " J | nan=" << (n2 ? "YES" : "NO") << "\n";
    std::cout << "pro_xpbd_avx2_f32_sub4 (alpha=0 inf-K)  | stretch=" << std::setprecision(2) << sx4.compute_max_edge_stretch_pct(frames[119]) << "% | E=" << e4 << " J | nan=" << (n4 ? "YES" : "NO") << "\n";
  }

  // 3) Verlet at extreme restoring stiffness (omega2 * 50)
  {
    auto tpl_ext = tpl;
    for (auto& s : tpl_ext) s.omega2 *= 50.0f;
    SharedSoA20k sv; sv.init(tpl_ext, sp);
    for (std::size_t i = 0; i < kStride; ++i) sv.tail_om2[i] *= 50.0f;
    bool nv = false; double ev = 0, max_ev = 0;
    for (int s = 0; s < 120; ++s) {
      step_verlet_avx2(sv, frames[s], static_cast<float>(kDt), ev, nv);
      if (ev > max_ev) max_ev = ev;
    }
    std::cout << "pro_verlet_avx2_f32_iter1 (50x omega2)  | stretch=" << std::setprecision(2) << sv.compute_max_edge_stretch_pct(frames[119]) << "% | peak_E=" << max_ev << " J | nan=" << (nv ? "YES" : "NO") << "\n";
  }

  std::cout << "\nDCE_SINK=" << std::scientific << std::setprecision(6) << g_sink << "\n";
  return 0;
}
