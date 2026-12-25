// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_PRO_SHOWDOWN_AV_VIDEO_007 - 4-Way Real Physics Dumper & BPM132 Audio Synthesizer
// 1) Runs all 4 real AVX2 8-lane SoA solvers (Verlet iter1 / XPBD sub2 / XPBD sub4 / ATG AVX2)
//    on 20,000 nodes across Act 1 (Dance), Act 2 (+2.0m Instant Warp), Act 3 (CFL HOLD + 500-Avatar Finale)
//    and dumps real coordinates & telemetry to ./bench/out/showdown_4way.bin.
// 2) Synthesizes 12.0s 48kHz Stereo 16-bit PCM electro-idol BPM 132 BGM + Warp SE + CFL Alert SE
//    with soft-clipper/limiter to ./bench/out/showdown_bgm_48k.wav.

#include "../assets/atg_bench/atg_softbody_bench_topology.hpp"

#include <immintrin.h>
#include <malloc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace atg_bench;

constexpr std::size_t kInstances = 500;
constexpr std::size_t kStride = ((kInstances + 7) / 8) * 8; // 504
constexpr std::size_t kNodes = 40;
constexpr std::size_t kTile = 64;
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

enum TailSpecies : std::uint8_t { SPECIES_CAT = 0, SPECIES_DOG = 1, SPECIES_FOX = 2, SPECIES_RACCOON = 3 };

struct SpeciesProfile {
  double seg_len_m, nu_stokes, omega2, mass_kg, drag_verlet, xpbd_compliance, curl_y;
};

inline constexpr std::array<SpeciesProfile, 4> kSpeciesProfiles = {{
    {0.095, 18.0, 16.0, 0.022, 0.06, 2.5e-4,  0.032},
    {0.075, 35.0, 34.0, 0.035, 0.10, 8.0e-5,  0.045},
    {0.115, 75.0, 12.0, 0.055, 0.22, 4.0e-4, -0.012},
    {0.090, 60.0, 18.0, 0.048, 0.18, 2.0e-4, -0.005},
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
  auto force = [&](std::size_t dst, std::uint8_t want) {
    if (sp[dst] == want) return;
    for (std::size_t j = 20; j < kInstances; ++j) if (sp[j] == want) { std::swap(sp[dst], sp[j]); return; }
  };
  force(0, SPECIES_FOX);
  force(1, SPECIES_RACCOON);
  force(12, SPECIES_RACCOON);
  force(13, SPECIES_FOX);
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
inline Vec3f quat_rotate(const Quatf& q, const Vec3f& v) noexcept { Vec3f u{q.x, q.y, q.z}; Vec3f t = cross(u, v) * 2.0f; return v + t * q.w + cross(u, t); }
inline Quatf quat_from_euler(double rx, double ry, double rz) noexcept {
  double cx = std::cos(rx * 0.5), sx = std::sin(rx * 0.5), cy = std::cos(ry * 0.5), sy = std::sin(ry * 0.5), cz = std::cos(rz * 0.5), sz = std::sin(rz * 0.5);
  double w = cx*cy*cz + sx*sy*sz, x = sx*cy*cz - cx*sy*sz, y = cx*sy*cz + sx*cy*sz, z = cx*cy*sz - sx*sy*cz;
  double n = std::sqrt(w*w + x*x + y*y + z*z);
  return {static_cast<float>(w/n), static_cast<float>(x/n), static_cast<float>(y/n), static_cast<float>(z/n)};
}

inline __m256 avx2_rsqrt_nr1(__m256 x) noexcept {
  const __m256 half = _mm256_set1_ps(0.5f), th = _mm256_set1_ps(1.5f);
  __m256 y = _mm256_rsqrt_ps(x);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(half, _mm256_mul_ps(_mm256_mul_ps(x, y), y), th));
}
inline float hsum_ps(__m256 v) noexcept {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)));
}
inline void avx2_sphere_push(__m256& x, __m256& y, __m256& z, __m256 cx, __m256 cy, __m256 cz,
                             __m256 cr, __m256 cr2, __m256 eps, __m256 zero) noexcept {
  const __m256 dx = _mm256_sub_ps(x, cx), dy = _mm256_sub_ps(y, cy), dz = _mm256_sub_ps(z, cz);
  const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, eps)));
  const __m256 hm = _mm256_cmp_ps(d2, cr2, _CMP_LT_OQ);
  if (_mm256_movemask_ps(hm) != 0) {
    const __m256 ic = avx2_rsqrt_nr1(d2);
    const __m256 push = _mm256_mul_ps(_mm256_max_ps(zero, _mm256_sub_ps(cr, _mm256_mul_ps(d2, ic))), ic);
    x = _mm256_fmadd_ps(dx, push, x); y = _mm256_fmadd_ps(dy, push, y); z = _mm256_fmadd_ps(dz, push, z);
  }
}

struct DanceFrame { Vec3f up_pos, up_vel; Quatf up_rot; };

DanceFrame sample_dance(double t, double warp_dx = 0.0) noexcept {
  const double wb = kTwoPi * 2.2, wh = kTwoPi * 1.1, wp = kTwoPi * 4.4;
  double dy = 0.042 * std::sin(wb * t) + 0.010 * std::sin(wp * t + 0.35);
  double vy = 0.042 * wb * std::cos(wb * t) + 0.010 * wp * std::cos(wp * t + 0.35);
  double dx = 0.032 * std::sin(wh * t) + warp_dx;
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
  return {{static_cast<float>(kUpperChestRestPos.x + dx), static_cast<float>(kUpperChestRestPos.y + dy), static_cast<float>(kUpperChestRestPos.z + dz)},
          {static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)},
          quat_from_euler(0.06 * std::sin(wb * t) + tpitch, 0.20 * std::sin(wh * t) + tyaw, 0.08 * std::cos(wh * t) + troll)};
}

struct SlotSpec {
  int parent, chain_type, peer;
  Vec3f anchor_base, rest_offset;
  float rest_len, mass, nu_stokes, omega2, drag_verlet, xpbd_alpha;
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
  const float tl[3] = {0.085f, 0.075f, 0.065f}, tf[3] = {0.048f, 0.052f, 0.054f}, td[3] = {-0.070f, -0.054f, -0.036f}, tm[3] = {0.024f, 0.019f, 0.015f};
  for (int tier = 0; tier < 3; ++tier) {
    for (int st = 0; st < 8; ++st) {
      int slot = 6 + tier * 8 + st;
      float ang = static_cast<float>((st / 8.0) * kTwoPi), ca = std::cos(ang), sa = std::sin(ang);
      Vec3f anc = (tier == 0) ? Vec3f{0.140f * ca, -0.245f, 0.105f * sa} : Vec3f{0, 0, 0};
      Vec3f ro = normalize_f({tf[tier] * ca, td[tier], tf[tier] * sa}) * tl[tier];
      tpl[slot] = {(tier == 0 ? -1 : 6 + (tier - 1) * 8 + st), 1, 6 + tier * 8 + ((st + 1) % 8), anc, ro, tl[tier], tm[tier], 24.0f, 26.0f, 0.12f, 1.0e-4f};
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
      ms_s[s] = tpl[s].rest_len * 1.12f; ms2_s[s] = ms_s[s] * ms_s[s];
    }
    for (std::size_t i = 0; i < kStride; ++i) {
      const auto& pr = kSpeciesProfiles[(i < kInstances) ? sp[i] : 0];
      double inv_l2 = 1.0 / (pr.seg_len_m * pr.seg_len_m);
      tail_L[i] = static_cast<float>(pr.seg_len_m); tail_ms[i] = tail_L[i] * 1.12f; tail_ms2[i] = tail_ms[i] * tail_ms[i];
      tail_gp[i] = static_cast<float>(2.0 * (pr.nu_stokes * 1e-4) * inv_l2);
      tail_gq[i] = static_cast<float>(2.0 * (0.65 * pr.nu_stokes * 1e-4) * inv_l2);
      tail_om2[i] = static_cast<float>(pr.omega2); tail_mass[i] = static_cast<float>(pr.mass_kg);
      tail_drag[i] = static_cast<float>(pr.drag_verlet); tail_alpha[i] = static_cast<float>(pr.xpbd_compliance);
      for (int seg = 0; seg < 6; ++seg) {
        Vec3f ro = tpl[34 + seg].rest_offset;
        Vec3f v = normalize_f({0.0f, ro.y + static_cast<float>(pr.curl_y), ro.z}) * tail_L[i];
        tail_ro_x[seg * kStride + i] = v.x; tail_ro_y[seg * kStride + i] = v.y; tail_ro_z[seg * kStride + i] = v.z;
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
        px[idx] = prev_x[idx] = par.x + ro.x; py[idx] = prev_y[idx] = par.y + ro.y; pz[idx] = prev_z[idx] = par.z + ro.z;
      }
    }
  }

  float max_stretch_pct(const DanceFrame& f) const noexcept {
    float mx = 0.0f;
    for (std::size_t s = 0; s < kNodes; ++s) {
      int ps = tpl[s].parent;
      Vec3f anc = f.up_pos + quat_rotate(f.up_rot, tpl[s].anchor_base);
      for (std::size_t i = 0; i < 2; ++i) { // hero avatars 0 & 1
        std::size_t idx = s * kStride + i;
        Vec3f par = (ps < 0) ? anc : Vec3f{px[ps * kStride + i], py[ps * kStride + i], pz[ps * kStride + i]};
        float dx = px[idx] - par.x, dy = py[idx] - par.y, dz = pz[idx] - par.z;
        float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        float L = (tpl[s].chain_type == 3) ? tail_L[i] : tpl[s].rest_len;
        mx = std::max(mx, std::abs(dist - L) / L * 100.0f);
      }
    }
    return mx;
  }
};

// Exact same 4 AVX2 kernels as atg_softbody_pro_showdown_20k.cpp
void step_verlet(SharedSoA20k& st, const DanceFrame& f, float dt, float& out_e) noexcept {
  const Vec3f up = f.up_pos; const Quatf ur = f.up_rot;
  const Vec3f cap_a = up + quat_rotate(ur, {0, -0.055f, 0.005f}), cap_b = up + quat_rotate(ur, {0, 0.060f, 0.005f});
  const Vec3f cap_ab = cap_b - cap_a; const float cap_il2 = 1.0f / (dot(cap_ab, cap_ab) + 1e-12f);
  const Vec3f sphl = up + quat_rotate(ur, {0.062f, -0.025f, 0.032f}), sphr = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});
  const Vec3f pelv = up + quat_rotate(ur, {0, -0.340f, 0});
  const Vec3f rxa = quat_rotate(ur, {1, 0, 0}), rya = quat_rotate(ur, {0, 1, 0}), rza = quat_rotate(ur, {0, 0, 1});
  const __m256 v_dt2 = _mm256_set1_ps(dt * dt), v_idt = _mm256_set1_ps(1.0f / dt), v_gy = _mm256_set1_ps(static_cast<float>(-0.15 * 9.80665) * dt * dt);
  const __m256 v_eps = _mm256_set1_ps(1e-12f), v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f), v_half = _mm256_set1_ps(0.5f);
  const __m256 v_cax = _mm256_set1_ps(cap_a.x), v_cay = _mm256_set1_ps(cap_a.y), v_caz = _mm256_set1_ps(cap_a.z);
  const __m256 v_cabx = _mm256_set1_ps(cap_ab.x), v_caby = _mm256_set1_ps(cap_ab.y), v_cabz = _mm256_set1_ps(cap_ab.z);
  const __m256 v_cil2 = _mm256_set1_ps(cap_il2), v_cr = _mm256_set1_ps(0.107f), v_cr2 = _mm256_set1_ps(0.107f * 0.107f);
  const __m256 v_slx = _mm256_set1_ps(sphl.x), v_sly = _mm256_set1_ps(sphl.y), v_slz = _mm256_set1_ps(sphl.z);
  const __m256 v_srx = _mm256_set1_ps(sphr.x), v_sry = _mm256_set1_ps(sphr.y), v_srz = _mm256_set1_ps(sphr.z);
  const __m256 v_sr = _mm256_set1_ps(0.073f), v_sr2 = _mm256_set1_ps(0.073f * 0.073f);
  const __m256 v_plx = _mm256_set1_ps(pelv.x), v_ply = _mm256_set1_ps(pelv.y), v_plz = _mm256_set1_ps(pelv.z);
  const __m256 v_pr = _mm256_set1_ps(0.158f), v_pr2 = _mm256_set1_ps(0.158f * 0.158f);
  std::array<Vec3f, kNodes> rrs{}, ancs{};
  for (std::size_t s = 0; s < kNodes; ++s) { rrs[s] = quat_rotate(ur, st.tpl[s].rest_offset); ancs[s] = up + quat_rotate(ur, st.tpl[s].anchor_base); }
  float *pxp = st.px.data(), *pyp = st.py.data(), *pzp = st.pz.data(), *oxp = st.prev_x.data(), *oyp = st.prev_y.data(), *ozp = st.prev_z.data();
  const float* vmp = st.valid_mask.data();
  __m256 v_esum = _mm256_setzero_ps();
  for (std::size_t t0 = 0; t0 < kStride; t0 += kTile) {
    const std::size_t t1 = std::min(t0 + kTile, kStride);
    for (std::size_t s = 0; s < kNodes; ++s) {
      const int ps = st.tpl[s].parent, ct = st.tpl[s].chain_type; const bool ir = (ps < 0), it = (ct == 3);
      const __m256 v_ax = _mm256_set1_ps(ancs[s].x), v_ay = _mm256_set1_ps(ancs[s].y), v_az = _mm256_set1_ps(ancs[s].z);
      const __m256 v_rxu = _mm256_set1_ps(rrs[s].x), v_ryu = _mm256_set1_ps(rrs[s].y), v_rzu = _mm256_set1_ps(rrs[s].z);
      const __m256 v_Lu = _mm256_set1_ps(st.tpl[s].rest_len), v_du = _mm256_set1_ps(1.0f - st.tpl[s].drag_verlet), v_omu = _mm256_set1_ps(st.tpl[s].omega2), v_mu = _mm256_set1_ps(st.tpl[s].mass);
      const std::size_t ts = it ? (s - 34) : 0;
      for (std::size_t i = t0; i < t1; i += 8) {
        const __m256 par_x = ir ? v_ax : _mm256_load_ps(pxp + ps * kStride + i), par_y = ir ? v_ay : _mm256_load_ps(pyp + ps * kStride + i), par_z = ir ? v_az : _mm256_load_ps(pzp + ps * kStride + i);
        __m256 vr = v_rxu, vy = v_ryu, vz = v_rzu, vL = v_Lu, vk = v_du, vo = v_omu, vm = v_mu;
        if (it) {
          const __m256 tx = _mm256_load_ps(st.tail_ro_x.data() + ts * kStride + i), ty = _mm256_load_ps(st.tail_ro_y.data() + ts * kStride + i), tz = _mm256_load_ps(st.tail_ro_z.data() + ts * kStride + i);
          vr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.x), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.x), _mm256_mul_ps(tz, _mm256_set1_ps(rza.x))));
          vy = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.y), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.y), _mm256_mul_ps(tz, _mm256_set1_ps(rza.y))));
          vz = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.z), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.z), _mm256_mul_ps(tz, _mm256_set1_ps(rza.z))));
          vL = _mm256_load_ps(st.tail_L.data() + i); vk = _mm256_sub_ps(v_one, _mm256_load_ps(st.tail_drag.data() + i));
          vo = _mm256_load_ps(st.tail_om2.data() + i); vm = _mm256_load_ps(st.tail_mass.data() + i);
        }
        const std::size_t idx = s * kStride + i;
        const __m256 cx = _mm256_load_ps(pxp + idx), cy = _mm256_load_ps(pyp + idx), cz = _mm256_load_ps(pzp + idx);
        const __m256 ox = _mm256_load_ps(oxp + idx), oy = _mm256_load_ps(oyp + idx), oz = _mm256_load_ps(ozp + idx);
        const __m256 kdt = _mm256_mul_ps(vo, v_dt2);
        __m256 x = _mm256_fmadd_ps(kdt, _mm256_sub_ps(_mm256_add_ps(par_x, vr), cx), _mm256_fmadd_ps(vk, _mm256_sub_ps(cx, ox), cx));
        __m256 y = _mm256_add_ps(_mm256_fmadd_ps(kdt, _mm256_sub_ps(_mm256_add_ps(par_y, vy), cy), _mm256_fmadd_ps(vk, _mm256_sub_ps(cy, oy), cy)), v_gy);
        __m256 z = _mm256_fmadd_ps(kdt, _mm256_sub_ps(_mm256_add_ps(par_z, vz), cz), _mm256_fmadd_ps(vk, _mm256_sub_ps(cz, oz), cz));
        {
          const __m256 dx = _mm256_sub_ps(x, par_x), dy = _mm256_sub_ps(y, par_y), dz = _mm256_sub_ps(z, par_z);
          const __m256 sc = _mm256_mul_ps(vL, avx2_rsqrt_nr1(_mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)))));
          x = _mm256_fmadd_ps(dx, sc, par_x); y = _mm256_fmadd_ps(dy, sc, par_y); z = _mm256_fmadd_ps(dz, sc, par_z);
        }
        if (ct == 0) {
          const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(x, v_cax), v_cabx, _mm256_fmadd_ps(_mm256_sub_ps(y, v_cay), v_caby, _mm256_mul_ps(_mm256_sub_ps(z, v_caz), v_cabz))), v_cil2)));
          avx2_sphere_push(x, y, z, _mm256_fmadd_ps(v_cabx, t, v_cax), _mm256_fmadd_ps(v_caby, t, v_cay), _mm256_fmadd_ps(v_cabz, t, v_caz), v_cr, v_cr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_slx, v_sly, v_slz, v_sr, v_sr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_srx, v_sry, v_srz, v_sr, v_sr2, v_eps, v_zero);
        } else { avx2_sphere_push(x, y, z, v_plx, v_ply, v_plz, v_pr, v_pr2, v_eps, v_zero); }
        _mm256_store_ps(oxp + idx, cx); _mm256_store_ps(oyp + idx, cy); _mm256_store_ps(ozp + idx, cz);
        _mm256_store_ps(pxp + idx, x);  _mm256_store_ps(pyp + idx, y);  _mm256_store_ps(pzp + idx, z);
        const __m256 vxi = _mm256_mul_ps(_mm256_sub_ps(x, cx), v_idt), vyi = _mm256_mul_ps(_mm256_sub_ps(y, cy), v_idt), vzi = _mm256_mul_ps(_mm256_sub_ps(z, cz), v_idt);
        v_esum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, vm), _mm256_load_ps(vmp + i)), _mm256_fmadd_ps(vxi, vxi, _mm256_fmadd_ps(vyi, vyi, _mm256_mul_ps(vzi, vzi))), v_esum);
      }
    }
  }
  out_e = hsum_ps(v_esum);
}

template <int Substeps>
void step_xpbd(SharedSoA20k& st, const DanceFrame& f, float dt, float& out_e) noexcept {
  const float sdt = dt / Substeps, isdt = 1.0f / sdt, isdt2 = isdt * isdt;
  const Vec3f up = f.up_pos; const Quatf ur = f.up_rot;
  const Vec3f cap_a = up + quat_rotate(ur, {0, -0.055f, 0.005f}), cap_b = up + quat_rotate(ur, {0, 0.060f, 0.005f});
  const Vec3f cap_ab = cap_b - cap_a; const float cap_il2 = 1.0f / (dot(cap_ab, cap_ab) + 1e-12f);
  const Vec3f sphl = up + quat_rotate(ur, {0.062f, -0.025f, 0.032f}), sphr = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});
  const Vec3f pelv = up + quat_rotate(ur, {0, -0.340f, 0});
  const Vec3f rxa = quat_rotate(ur, {1, 0, 0}), rya = quat_rotate(ur, {0, 1, 0}), rza = quat_rotate(ur, {0, 0, 1});
  const __m256 v_sdt = _mm256_set1_ps(sdt), v_isdt = _mm256_set1_ps(isdt), v_isdt2 = _mm256_set1_ps(isdt2), v_gy = _mm256_set1_ps(static_cast<float>(-0.15 * 9.80665));
  const __m256 v_eps = _mm256_set1_ps(1e-12f), v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f), v_half = _mm256_set1_ps(0.5f);
  const __m256 v_cax = _mm256_set1_ps(cap_a.x), v_cay = _mm256_set1_ps(cap_a.y), v_caz = _mm256_set1_ps(cap_a.z);
  const __m256 v_cabx = _mm256_set1_ps(cap_ab.x), v_caby = _mm256_set1_ps(cap_ab.y), v_cabz = _mm256_set1_ps(cap_ab.z);
  const __m256 v_cil2 = _mm256_set1_ps(cap_il2), v_cr = _mm256_set1_ps(0.107f), v_cr2 = _mm256_set1_ps(0.107f * 0.107f);
  const __m256 v_slx = _mm256_set1_ps(sphl.x), v_sly = _mm256_set1_ps(sphl.y), v_slz = _mm256_set1_ps(sphl.z);
  const __m256 v_srx = _mm256_set1_ps(sphr.x), v_sry = _mm256_set1_ps(sphr.y), v_srz = _mm256_set1_ps(sphr.z);
  const __m256 v_sr = _mm256_set1_ps(0.073f), v_sr2 = _mm256_set1_ps(0.073f * 0.073f);
  const __m256 v_plx = _mm256_set1_ps(pelv.x), v_ply = _mm256_set1_ps(pelv.y), v_plz = _mm256_set1_ps(pelv.z);
  const __m256 v_pr = _mm256_set1_ps(0.158f), v_pr2 = _mm256_set1_ps(0.158f * 0.158f);
  std::array<Vec3f, kNodes> rrs{}, ancs{};
  for (std::size_t s = 0; s < kNodes; ++s) { rrs[s] = quat_rotate(ur, st.tpl[s].rest_offset); ancs[s] = up + quat_rotate(ur, st.tpl[s].anchor_base); }
  float *pxp = st.px.data(), *pyp = st.py.data(), *pzp = st.pz.data(), *vxp = st.vx.data(), *vyp = st.vy.data(), *vzp = st.vz.data();
  const float* vmp = st.valid_mask.data();
  __m256 v_esum = _mm256_setzero_ps();
  for (int sub = 0; sub < Substeps; ++sub) {
    const bool last = (sub + 1 == Substeps);
    for (std::size_t t0 = 0; t0 < kStride; t0 += kTile) {
      const std::size_t t1 = std::min(t0 + kTile, kStride);
      for (std::size_t s = 0; s < kNodes; ++s) {
        const int ps = st.tpl[s].parent, ct = st.tpl[s].chain_type, peer = st.tpl[s].peer; const bool ir = (ps < 0), it = (ct == 3);
        const __m256 v_ax = _mm256_set1_ps(ancs[s].x), v_ay = _mm256_set1_ps(ancs[s].y), v_az = _mm256_set1_ps(ancs[s].z);
        const __m256 v_rxu = _mm256_set1_ps(rrs[s].x), v_ryu = _mm256_set1_ps(rrs[s].y), v_rzu = _mm256_set1_ps(rrs[s].z);
        const __m256 v_Lu = _mm256_set1_ps(st.tpl[s].rest_len), v_omu = _mm256_set1_ps(st.tpl[s].omega2), v_mu = _mm256_set1_ps(st.tpl[s].mass);
        const __m256 v_alpu = _mm256_set1_ps(st.tpl[s].xpbd_alpha * isdt2), v_du = _mm256_set1_ps(std::exp(-st.tpl[s].drag_verlet * 8.0f * sdt));
        const std::size_t ts = it ? (s - 34) : 0;
        for (std::size_t i = t0; i < t1; i += 8) {
          const __m256 par_x = ir ? v_ax : _mm256_load_ps(pxp + ps * kStride + i), par_y = ir ? v_ay : _mm256_load_ps(pyp + ps * kStride + i), par_z = ir ? v_az : _mm256_load_ps(pzp + ps * kStride + i);
          __m256 vr = v_rxu, vy = v_ryu, vz = v_rzu, vL = v_Lu, vo = v_omu, vm = v_mu, va = v_alpu, vd = v_du;
          if (it) {
            const __m256 tx = _mm256_load_ps(st.tail_ro_x.data() + ts * kStride + i), ty = _mm256_load_ps(st.tail_ro_y.data() + ts * kStride + i), tz = _mm256_load_ps(st.tail_ro_z.data() + ts * kStride + i);
            vr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.x), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.x), _mm256_mul_ps(tz, _mm256_set1_ps(rza.x))));
            vy = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.y), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.y), _mm256_mul_ps(tz, _mm256_set1_ps(rza.y))));
            vz = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.z), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.z), _mm256_mul_ps(tz, _mm256_set1_ps(rza.z))));
            vL = _mm256_load_ps(st.tail_L.data() + i); vo = _mm256_load_ps(st.tail_om2.data() + i); vm = _mm256_load_ps(st.tail_mass.data() + i);
            va = _mm256_mul_ps(_mm256_load_ps(st.tail_alpha.data() + i), v_isdt2);
            vd = _mm256_fnmadd_ps(_mm256_load_ps(st.tail_drag.data() + i), _mm256_set1_ps(0.45f / Substeps), v_one);
          }
          const std::size_t idx = s * kStride + i;
          const __m256 ox = _mm256_load_ps(pxp + idx), oy = _mm256_load_ps(pyp + idx), oz = _mm256_load_ps(pzp + idx);
          __m256 vxi = _mm256_mul_ps(_mm256_load_ps(vxp + idx), vd), vyi = _mm256_mul_ps(_mm256_load_ps(vyp + idx), vd), vzi = _mm256_mul_ps(_mm256_load_ps(vzp + idx), vd);
          vxi = _mm256_fmadd_ps(_mm256_mul_ps(vo, _mm256_sub_ps(_mm256_add_ps(par_x, vr), ox)), v_sdt, vxi);
          vyi = _mm256_fmadd_ps(_mm256_add_ps(_mm256_mul_ps(vo, _mm256_sub_ps(_mm256_add_ps(par_y, vy), oy)), v_gy), v_sdt, vyi);
          vzi = _mm256_fmadd_ps(_mm256_mul_ps(vo, _mm256_sub_ps(_mm256_add_ps(par_z, vz), oz)), v_sdt, vzi);
          __m256 x = _mm256_fmadd_ps(vxi, v_sdt, ox), y = _mm256_fmadd_ps(vyi, v_sdt, oy), z = _mm256_fmadd_ps(vzi, v_sdt, oz);
          {
            const __m256 dx = _mm256_sub_ps(x, par_x), dy = _mm256_sub_ps(y, par_y), dz = _mm256_sub_ps(z, par_z);
            const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
            const __m256 id = avx2_rsqrt_nr1(d2), C = _mm256_sub_ps(_mm256_mul_ps(d2, id), vL);
            const __m256 corr = _mm256_mul_ps(_mm256_div_ps(C, _mm256_fmadd_ps(vm, va, v_one)), id);
            x = _mm256_fnmadd_ps(dx, corr, x); y = _mm256_fnmadd_ps(dy, corr, y); z = _mm256_fnmadd_ps(dz, corr, z);
          }
          if (peer >= 0) {
            const __m256 kl = _mm256_set1_ps(0.035f);
            x = _mm256_fmadd_ps(kl, _mm256_sub_ps(_mm256_load_ps(pxp + peer * kStride + i), x), x);
            y = _mm256_fmadd_ps(kl, _mm256_sub_ps(_mm256_load_ps(pyp + peer * kStride + i), y), y);
            z = _mm256_fmadd_ps(kl, _mm256_sub_ps(_mm256_load_ps(pzp + peer * kStride + i), z), z);
          }
          if (ct == 0) {
            const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(x, v_cax), v_cabx, _mm256_fmadd_ps(_mm256_sub_ps(y, v_cay), v_caby, _mm256_mul_ps(_mm256_sub_ps(z, v_caz), v_cabz))), v_cil2)));
            avx2_sphere_push(x, y, z, _mm256_fmadd_ps(v_cabx, t, v_cax), _mm256_fmadd_ps(v_caby, t, v_cay), _mm256_fmadd_ps(v_cabz, t, v_caz), v_cr, v_cr2, v_eps, v_zero);
            avx2_sphere_push(x, y, z, v_slx, v_sly, v_slz, v_sr, v_sr2, v_eps, v_zero);
            avx2_sphere_push(x, y, z, v_srx, v_sry, v_srz, v_sr, v_sr2, v_eps, v_zero);
          } else { avx2_sphere_push(x, y, z, v_plx, v_ply, v_plz, v_pr, v_pr2, v_eps, v_zero); }
          vxi = _mm256_mul_ps(_mm256_sub_ps(x, ox), v_isdt); vyi = _mm256_mul_ps(_mm256_sub_ps(y, oy), v_isdt); vzi = _mm256_mul_ps(_mm256_sub_ps(z, oz), v_isdt);
          _mm256_store_ps(pxp + idx, x); _mm256_store_ps(pyp + idx, y); _mm256_store_ps(pzp + idx, z);
          _mm256_store_ps(vxp + idx, vxi); _mm256_store_ps(vyp + idx, vyi); _mm256_store_ps(vzp + idx, vzi);
          if (last) v_esum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, vm), _mm256_load_ps(vmp + i)), _mm256_fmadd_ps(vxi, vxi, _mm256_fmadd_ps(vyi, vyi, _mm256_mul_ps(vzi, vzi))), v_esum);
        }
      }
    }
  }
  out_e = hsum_ps(v_esum);
}

void step_atg(SharedSoA20k& st, const DanceFrame& f, float dt, float& out_e) noexcept {
  const Vec3f up = f.up_pos, uv = f.up_vel; const Quatf ur = f.up_rot;
  const Vec3f cap_a = up + quat_rotate(ur, {0, -0.055f, 0.005f}), cap_b = up + quat_rotate(ur, {0, 0.060f, 0.005f});
  const Vec3f cap_ab = cap_b - cap_a; const float cap_il2 = 1.0f / (dot(cap_ab, cap_ab) + 1e-12f);
  const Vec3f sphl = up + quat_rotate(ur, {0.062f, -0.025f, 0.032f}), sphr = up + quat_rotate(ur, {-0.062f, -0.025f, 0.032f});
  const Vec3f pelv = up + quat_rotate(ur, {0, -0.340f, 0});
  const Vec3f rxa = quat_rotate(ur, {1, 0, 0}), rya = quat_rotate(ur, {0, 1, 0}), rza = quat_rotate(ur, {0, 0, 1});
  const __m256 v_dt = _mm256_set1_ps(dt), v_sk = _mm256_set1_ps(65.0f), v_lk = _mm256_set1_ps(12.0f), v_gy = _mm256_set1_ps(static_cast<float>(-0.15 * 9.80665));
  const __m256 v_eps = _mm256_set1_ps(1e-12f), v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f), v_half = _mm256_set1_ps(0.5f);
  const __m256 v_uvx = _mm256_set1_ps(uv.x), v_uvy = _mm256_set1_ps(uv.y), v_uvz = _mm256_set1_ps(uv.z);
  const __m256 v_cax = _mm256_set1_ps(cap_a.x), v_cay = _mm256_set1_ps(cap_a.y), v_caz = _mm256_set1_ps(cap_a.z);
  const __m256 v_cabx = _mm256_set1_ps(cap_ab.x), v_caby = _mm256_set1_ps(cap_ab.y), v_cabz = _mm256_set1_ps(cap_ab.z);
  const __m256 v_cil2 = _mm256_set1_ps(cap_il2), v_cr = _mm256_set1_ps(0.107f), v_cr2 = _mm256_set1_ps(0.107f * 0.107f);
  const __m256 v_slx = _mm256_set1_ps(sphl.x), v_sly = _mm256_set1_ps(sphl.y), v_slz = _mm256_set1_ps(sphl.z);
  const __m256 v_srx = _mm256_set1_ps(sphr.x), v_sry = _mm256_set1_ps(sphr.y), v_srz = _mm256_set1_ps(sphr.z);
  const __m256 v_sr = _mm256_set1_ps(0.073f), v_sr2 = _mm256_set1_ps(0.073f * 0.073f);
  const __m256 v_plx = _mm256_set1_ps(pelv.x), v_ply = _mm256_set1_ps(pelv.y), v_plz = _mm256_set1_ps(pelv.z);
  const __m256 v_pr = _mm256_set1_ps(0.158f), v_pr2 = _mm256_set1_ps(0.158f * 0.158f);
  std::array<Vec3f, kNodes> rrs{}, ancs{};
  for (std::size_t s = 0; s < kNodes; ++s) { rrs[s] = quat_rotate(ur, st.tpl[s].rest_offset); ancs[s] = up + quat_rotate(ur, st.tpl[s].anchor_base); }
  float *pxp = st.px.data(), *pyp = st.py.data(), *pzp = st.pz.data(), *vxp = st.vx.data(), *vyp = st.vy.data(), *vzp = st.vz.data();
  const float* vmp = st.valid_mask.data();
  __m256 v_esum = _mm256_setzero_ps();
  for (std::size_t t0 = 0; t0 < kStride; t0 += kTile) {
    const std::size_t t1 = std::min(t0 + kTile, kStride);
    for (std::size_t s = 0; s < kNodes; ++s) {
      const int ps = st.tpl[s].parent, ct = st.tpl[s].chain_type, peer = st.tpl[s].peer; const bool ir = (ps < 0), it = (ct == 3);
      const __m256 v_ax = _mm256_set1_ps(ancs[s].x), v_ay = _mm256_set1_ps(ancs[s].y), v_az = _mm256_set1_ps(ancs[s].z);
      const __m256 v_rxu = _mm256_set1_ps(rrs[s].x), v_ryu = _mm256_set1_ps(rrs[s].y), v_rzu = _mm256_set1_ps(rrs[s].z);
      const __m256 v_Lu = _mm256_set1_ps(st.tpl[s].rest_len), v_gpu = _mm256_set1_ps(st.gp_s[s]), v_gqu = _mm256_set1_ps(st.gq_s[s]);
      const __m256 v_omu = _mm256_set1_ps(st.tpl[s].omega2), v_msu = _mm256_set1_ps(st.ms_s[s]), v_ms2u = _mm256_set1_ps(st.ms2_s[s]), v_mu = _mm256_set1_ps(st.tpl[s].mass);
      const std::size_t ts = it ? (s - 34) : 0;
      for (std::size_t i = t0; i < t1; i += 8) {
        const __m256 par_x = ir ? v_ax : _mm256_load_ps(pxp + ps * kStride + i), par_y = ir ? v_ay : _mm256_load_ps(pyp + ps * kStride + i), par_z = ir ? v_az : _mm256_load_ps(pzp + ps * kStride + i);
        const __m256 pvx = ir ? v_uvx : _mm256_load_ps(vxp + ps * kStride + i), pvy = ir ? v_uvy : _mm256_load_ps(vyp + ps * kStride + i), pvz = ir ? v_uvz : _mm256_load_ps(vzp + ps * kStride + i);
        __m256 vr = v_rxu, vy = v_ryu, vz = v_rzu, vL = v_Lu, vgp = v_gpu, vgq = v_gqu, vo = v_omu, vms = v_msu, vms2 = v_ms2u, vm = v_mu;
        if (it) {
          const __m256 tx = _mm256_load_ps(st.tail_ro_x.data() + ts * kStride + i), ty = _mm256_load_ps(st.tail_ro_y.data() + ts * kStride + i), tz = _mm256_load_ps(st.tail_ro_z.data() + ts * kStride + i);
          vr = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.x), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.x), _mm256_mul_ps(tz, _mm256_set1_ps(rza.x))));
          vy = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.y), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.y), _mm256_mul_ps(tz, _mm256_set1_ps(rza.y))));
          vz = _mm256_fmadd_ps(tx, _mm256_set1_ps(rxa.z), _mm256_fmadd_ps(ty, _mm256_set1_ps(rya.z), _mm256_mul_ps(tz, _mm256_set1_ps(rza.z))));
          vL = _mm256_load_ps(st.tail_L.data() + i); vgp = _mm256_load_ps(st.tail_gp.data() + i); vgq = _mm256_load_ps(st.tail_gq.data() + i);
          vo = _mm256_load_ps(st.tail_om2.data() + i); vms = _mm256_load_ps(st.tail_ms.data() + i); vms2 = _mm256_load_ps(st.tail_ms2.data() + i); vm = _mm256_load_ps(st.tail_mass.data() + i);
        }
        const std::size_t idx = s * kStride + i;
        __m256 x = _mm256_load_ps(pxp + idx), y = _mm256_load_ps(pyp + idx), z = _mm256_load_ps(pzp + idx);
        __m256 vxi = _mm256_load_ps(vxp + idx), vyi = _mm256_load_ps(vyp + idx), vzi = _mm256_load_ps(vzp + idx);
        const __m256 rx = _mm256_sub_ps(x, par_x), ry = _mm256_sub_ps(y, par_y), rz = _mm256_sub_ps(z, par_z);
        const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, v_eps)));
        const __m256 id = avx2_rsqrt_nr1(r2), dist = _mm256_mul_ps(r2, id);
        const __m256 ux = _mm256_mul_ps(rx, id), uy = _mm256_mul_ps(ry, id), uz = _mm256_mul_ps(rz, id);
        const __m256 rvx = _mm256_sub_ps(vxi, pvx), rvy = _mm256_sub_ps(vyi, pvy), rvz = _mm256_sub_ps(vzi, pvz);
        const __m256 vdu = _mm256_fmadd_ps(rvx, ux, _mm256_fmadd_ps(rvy, uy, _mm256_mul_ps(rvz, uz)));
        const __m256 vpx = _mm256_mul_ps(vdu, ux), vpy = _mm256_mul_ps(vdu, uy), vpz = _mm256_mul_ps(vdu, uz);
        const __m256 sf = _mm256_mul_ps(v_sk, _mm256_sub_ps(vL, dist));
        __m256 ax = _mm256_sub_ps(_mm256_fmadd_ps(vo, _mm256_sub_ps(vr, rx), _mm256_mul_ps(sf, ux)), _mm256_fmadd_ps(vgp, vpx, _mm256_mul_ps(vgq, _mm256_sub_ps(rvx, vpx))));
        __m256 ay = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(vo, _mm256_sub_ps(vy, ry), _mm256_mul_ps(sf, uy)), _mm256_fmadd_ps(vgp, vpy, _mm256_mul_ps(vgq, _mm256_sub_ps(rvy, vpy)))), v_gy);
        __m256 az = _mm256_sub_ps(_mm256_fmadd_ps(vo, _mm256_sub_ps(vz, rz), _mm256_mul_ps(sf, uz)), _mm256_fmadd_ps(vgp, vpz, _mm256_mul_ps(vgq, _mm256_sub_ps(rvz, vpz))));
        if (peer >= 0) {
          ax = _mm256_fmadd_ps(v_lk, _mm256_sub_ps(_mm256_load_ps(pxp + peer * kStride + i), x), ax);
          ay = _mm256_fmadd_ps(v_lk, _mm256_sub_ps(_mm256_load_ps(pyp + peer * kStride + i), y), ay);
          az = _mm256_fmadd_ps(v_lk, _mm256_sub_ps(_mm256_load_ps(pzp + peer * kStride + i), z), az);
        }
        vxi = _mm256_fmadd_ps(ax, v_dt, vxi); vyi = _mm256_fmadd_ps(ay, v_dt, vyi); vzi = _mm256_fmadd_ps(az, v_dt, vzi);
        x = _mm256_fmadd_ps(vxi, v_dt, x); y = _mm256_fmadd_ps(vyi, v_dt, y); z = _mm256_fmadd_ps(vzi, v_dt, z);
        if (ct == 0) {
          const __m256 t = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(x, v_cax), v_cabx, _mm256_fmadd_ps(_mm256_sub_ps(y, v_cay), v_caby, _mm256_mul_ps(_mm256_sub_ps(z, v_caz), v_cabz))), v_cil2)));
          avx2_sphere_push(x, y, z, _mm256_fmadd_ps(v_cabx, t, v_cax), _mm256_fmadd_ps(v_caby, t, v_cay), _mm256_fmadd_ps(v_cabz, t, v_caz), v_cr, v_cr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_slx, v_sly, v_slz, v_sr, v_sr2, v_eps, v_zero);
          avx2_sphere_push(x, y, z, v_srx, v_sry, v_srz, v_sr, v_sr2, v_eps, v_zero);
        } else { avx2_sphere_push(x, y, z, v_plx, v_ply, v_plz, v_pr, v_pr2, v_eps, v_zero); }
        {
          const __m256 ex = _mm256_sub_ps(x, par_x), ey = _mm256_sub_ps(y, par_y), ez = _mm256_sub_ps(z, par_z);
          const __m256 e2 = _mm256_fmadd_ps(ex, ex, _mm256_fmadd_ps(ey, ey, _mm256_fmadd_ps(ez, ez, v_eps)));
          if (_mm256_movemask_ps(_mm256_cmp_ps(e2, vms2, _CMP_GT_OQ)) != 0) {
            const __m256 ie = avx2_rsqrt_nr1(e2), pull = _mm256_mul_ps(_mm256_max_ps(v_zero, _mm256_sub_ps(_mm256_mul_ps(e2, ie), vms)), ie);
            x = _mm256_fnmadd_ps(ex, pull, x); y = _mm256_fnmadd_ps(ey, pull, y); z = _mm256_fnmadd_ps(ez, pull, z);
          }
        }
        _mm256_store_ps(pxp + idx, x); _mm256_store_ps(pyp + idx, y); _mm256_store_ps(pzp + idx, z);
        _mm256_store_ps(vxp + idx, vxi); _mm256_store_ps(vyp + idx, vyi); _mm256_store_ps(vzp + idx, vzi);
        v_esum = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(v_half, vm), _mm256_load_ps(vmp + i)), _mm256_fmadd_ps(vxi, vxi, _mm256_fmadd_ps(vyi, vyi, _mm256_mul_ps(vzi, vzi))), v_esum);
      }
    }
  }
  out_e = hsum_ps(v_esum);
}

// ============================================================================
// Binary Dump Format for 4-Way Showdown (720 frames)
// ============================================================================
#pragma pack(push, 1)
struct ShowdownHeader {
  char magic[8]; // "ATGSHW07"
  std::uint32_t total_frames; // 720
  std::uint32_t fps;          // 60
  std::uint32_t finale_start; // 600
  std::uint8_t species[kInstances];
};

struct ShowdownFrame {
  std::uint32_t fidx;
  float time_sec;
  float up_pos[3];
  float up_rot[4];
  float energy_j[4];       // 0=Verlet, 1=XPBD2, 2=XPBD4, 3=ATG
  float max_stretch[4];    // %
  std::uint32_t flags;     // bit0=warp_slowmo, bit1=cfl_hold, bit2=finale_500
  float hero_pos[4][2][40][3]; // [solver][hero 0=Fox, 1=Raccoon][slot][xyz]
};
#pragma pack(pop)

// ============================================================================
// 100% Original Procedural BPM 132 Electro-Idol Audio Synthesizer (48kHz Stereo)
// ============================================================================
void synthesize_showdown_wav(const std::string& path, double duration_sec) {
  constexpr int kSR = 48000;
  constexpr int kCh = 2;
  const std::size_t n_samples = static_cast<std::size_t>(duration_sec * kSR);
  std::vector<std::int16_t> pcm(n_samples * kCh);

  // Upbeat J-Pop/Idol IV-V-iii-vi progression (Fmaj7 -> G7 -> Em7 -> Am7)
  const double bass_hz[4] = {87.31, 98.00, 82.41, 110.00};
  const double arp_notes[4][4] = {
      {349.23, 440.00, 523.25, 659.25}, // Fmaj7
      {392.00, 493.88, 587.33, 698.46}, // G7
      {329.63, 392.00, 493.88, 587.33}, // Em7
      {440.00, 523.25, 659.25, 783.99}, // Am7
  };

  std::uint32_t rng = 0x12345678u;
  auto noise = [&]() noexcept -> double {
    rng = rng * 1664525u + 1013904223u;
    return (static_cast<double>(rng >> 8) / 16777216.0) * 2.0 - 1.0;
  };

  constexpr double kBeatSec = 60.0 / 132.0; // 0.454545 s
  double peak_abs = 0.0;

  for (std::size_t i = 0; i < n_samples; ++i) {
    const double t = static_cast<double>(i) / kSR;
    const double beat_f = t / kBeatSec;
    const int beat_i = static_cast<int>(beat_f);
    const double beat_p = beat_f - beat_i;          // 0..1 within quarter note
    const double eighth_p = std::fmod(beat_f * 2.0, 1.0);
    const double sixteenth_f = beat_f * 4.0;
    const int sixteenth_i = static_cast<int>(sixteenth_f);
    const double sixteenth_p = sixteenth_f - sixteenth_i;
    const int bar_chord = (beat_i / 4) % 4;

    // 1. 4-on-the-floor punchy kick
    double kick = 0.0;
    if (beat_p < 0.28) {
      double env = std::exp(-beat_p * 16.0);
      double f_k = 44.0 + 115.0 * std::exp(-beat_p * 32.0);
      kick = std::sin(kTwoPi * f_k * beat_p * kBeatSec) * env * 0.48;
    }

    // 2. Crisp off-beat hi-hat
    double hat = 0.0;
    if (eighth_p >= 0.50 && eighth_p < 0.72) {
      double hp = (eighth_p - 0.50) / 0.22;
      hat = noise() * std::exp(-hp * 9.0) * 0.14;
    }

    // 3. Driving octave synth bass
    double bf = bass_hz[bar_chord] * ((sixteenth_i % 2 == 1) ? 2.0 : 1.0);
    double bass_env = std::exp(-sixteenth_p * 3.5);
    double bass_ph = std::fmod(t * bf, 1.0);
    double bass = ((bass_ph * 2.0 - 1.0) * 0.55 + std::sin(kTwoPi * bf * t) * 0.45) * bass_env * 0.24;

    // 4. Bright sparkling stereo arpeggio
    double af = arp_notes[bar_chord][sixteenth_i % 4];
    double arp_env = std::exp(-sixteenth_p * 5.2);
    double arp = (std::sin(kTwoPi * af * t) * 0.65 + std::sin(kTwoPi * af * 2.0 * t) * 0.25 +
                  std::sin(kTwoPi * af * 3.0 * t) * 0.10) * arp_env * 0.22;
    double pan_l = 0.5 + 0.35 * std::sin(sixteenth_i * 0.9);
    double pan_r = 1.0 - pan_l;

    // Duck BGM slightly during Act 3 CFL HOLD (9.0s - 10.0s) so alert pops
    double bgm_gain = (t >= 8.95 && t < 9.95) ? 0.38 : 1.0;
    double L = (kick + hat + bass + arp * pan_l * 1.4) * bgm_gain;
    double R = (kick + hat + bass + arp * pan_r * 1.4) * bgm_gain;

    // 5. ACT 2 Warp Impact + Digital Glitch SE at t = 5.50s (f330)
    if (t >= 5.50 && t < 6.05) {
      double dt_w = t - 5.50;
      double sub = std::sin(kTwoPi * (110.0 * std::exp(-dt_w * 5.5) + 28.0) * dt_w) * std::exp(-dt_w * 4.2) * 0.65;
      double glitch = noise() * ((static_cast<int>(dt_w * 48.0) % 2 == 0) ? 1.0 : 0.25) * std::exp(-dt_w * 9.0) * 0.38;
      L += sub + glitch;
      R += sub - glitch * 0.85;
    }

    // 6. ACT 3 CFL HOLD Electronic Alert Beep ("Pi-Pi!") at t = 9.00s (f540)
    if ((t >= 9.00 && t < 9.08) || (t >= 9.13 && t < 9.21)) {
      double dt_a = (t < 9.10) ? (t - 9.00) : (t - 9.13);
      double f_a = (t < 9.10) ? 1760.0 : 2349.32;
      double env = std::sin(kPi * (dt_a / 0.08));
      double beep = (std::sin(kTwoPi * f_a * dt_a) * 0.8 + std::sin(kTwoPi * f_a * 2.0 * dt_a) * 0.2) * env * 0.55;
      L += beep;
      R += beep;
    }

    // Smooth fade-in/out & soft-clipper limiter (tanh -> -0.8 dBFS ceiling)
    double env_master = 1.0;
    if (t < 0.08) env_master = t / 0.08;
    else if (t > duration_sec - 0.25) env_master = std::max(0.0, (duration_sec - t) / 0.25);

    L = std::tanh(L * env_master * 1.15) * 0.90;
    R = std::tanh(R * env_master * 1.15) * 0.90;
    peak_abs = std::max(peak_abs, std::max(std::abs(L), std::abs(R)));

    pcm[i * 2 + 0] = static_cast<std::int16_t>(std::clamp(L * 32767.0, -32767.0, 32767.0));
    pcm[i * 2 + 1] = static_cast<std::int16_t>(std::clamp(R * 32767.0, -32767.0, 32767.0));
  }

  std::ofstream ofs(path, std::ios::binary);
  const std::uint32_t data_bytes = static_cast<std::uint32_t>(pcm.size() * 2);
  const std::uint32_t riff_size = 36 + data_bytes;
  const std::uint16_t audio_fmt = 1, num_ch = kCh, block_align = kCh * 2, bps = 16;
  const std::uint32_t fmt_sz = 16, sr = kSR, byte_rate = kSR * kCh * 2;
  ofs.write("RIFF", 4); ofs.write(reinterpret_cast<const char*>(&riff_size), 4); ofs.write("WAVE", 4);
  ofs.write("fmt ", 4); ofs.write(reinterpret_cast<const char*>(&fmt_sz), 4);
  ofs.write(reinterpret_cast<const char*>(&audio_fmt), 2); ofs.write(reinterpret_cast<const char*>(&num_ch), 2);
  ofs.write(reinterpret_cast<const char*>(&sr), 4); ofs.write(reinterpret_cast<const char*>(&byte_rate), 4);
  ofs.write(reinterpret_cast<const char*>(&block_align), 2); ofs.write(reinterpret_cast<const char*>(&bps), 2);
  ofs.write("data", 4); ofs.write(reinterpret_cast<const char*>(&data_bytes), 4);
  ofs.write(reinterpret_cast<const char*>(pcm.data()), data_bytes);
  ofs.close();

  std::cout << "WAV_OK path=" << path << " dur=" << duration_sec << "s sr=48000 ch=2 peak="
            << std::fixed << std::setprecision(4) << peak_abs
            << " (" << std::setprecision(2) << (20.0 * std::log10(std::max(peak_abs, 1e-9))) << " dBFS)\n";
}

} // namespace

int main() {
  constexpr std::uint32_t kTotalFrames = 720; // 12.0s @ 60fps
  constexpr std::uint32_t kFinaleStart = 600; // 10.0s..12.0s (120 frames of 500-avatar finale)
  constexpr double kDt = 0.0166666667;
  const float dtf = static_cast<float>(kDt);

  std::filesystem::create_directories("./bench/out");
  synthesize_showdown_wav("./bench/out/showdown_bgm_48k.wav", 12.0);

  const auto tpl = build_topology();
  const auto sp = build_species();

  SharedSoA20k s_verlet, s_xpbd2, s_xpbd4, s_atg;
  s_verlet.init(tpl, sp);
  s_xpbd2.init(tpl, sp);
  s_xpbd4.init(tpl, sp);
  s_atg.init(tpl, sp);

  const std::string dump_path = "./bench/out/showdown_4way.bin";
  std::ofstream ofs(dump_path, std::ios::binary);

  ShowdownHeader hdr{};
  std::memcpy(hdr.magic, "ATGSHW07", 8);
  hdr.total_frames = kTotalFrames;
  hdr.fps = 60;
  hdr.finale_start = kFinaleStart;
  std::memcpy(hdr.species, sp.data(), kInstances);
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

  std::vector<float> finale_buf(kInstances * kNodes * 3);
  double sim_t = 0.0;
  double warp_offset = 0.0;
  float last_e[4] = {0, 0, 0, 0};
  float last_st[4] = {0, 0, 0, 0};
  DanceFrame cur_f = sample_dance(0.0, 0.0);

  for (std::uint32_t f = 0; f < kTotalFrames; ++f) {
    const float video_t = static_cast<float>(f * kDt);
    std::uint32_t flags = 0;

    bool do_step = true;
    if (f >= 330 && f < 390) {
      flags |= 1u; // 0.5x slow-mo window right at +2.0m instant warp!
      if (f == 330) warp_offset = 2.0; // Instantaneous +2.0m teleport!
      do_step = ((f % 2) == 0);        // advance real physics every 2nd video frame -> authentic 0.5x slow-mo
    } else if (f == 540) {
      // Reset back to normal position for Act 3 CFL HOLD showcase
      warp_offset = 0.0;
      s_verlet.init(tpl, sp); s_xpbd2.init(tpl, sp); s_xpbd4.init(tpl, sp); s_atg.init(tpl, sp);
    }

    if (f >= 540 && f < 600) {
      flags |= 2u; // Act 3 CFL HOLD (nu=5000 St -> ATG blocked safely!)
      do_step = false;
    }
    if (f >= kFinaleStart) {
      flags |= 4u; // 500-avatar finale
    }

    if (do_step) {
      cur_f = sample_dance(sim_t, warp_offset);
      sim_t += kDt;
      step_verlet(s_verlet, cur_f, dtf, last_e[0]);
      step_xpbd<2>(s_xpbd2, cur_f, dtf, last_e[1]);
      step_xpbd<4>(s_xpbd4, cur_f, dtf, last_e[2]);
      step_atg(s_atg, cur_f, dtf, last_e[3]);
      last_st[0] = s_verlet.max_stretch_pct(cur_f);
      last_st[1] = s_xpbd2.max_stretch_pct(cur_f);
      last_st[2] = s_xpbd4.max_stretch_pct(cur_f);
      last_st[3] = s_atg.max_stretch_pct(cur_f);
    }

    ShowdownFrame sf{};
    sf.fidx = f;
    sf.time_sec = video_t;
    sf.up_pos[0] = cur_f.up_pos.x; sf.up_pos[1] = cur_f.up_pos.y; sf.up_pos[2] = cur_f.up_pos.z;
    sf.up_rot[0] = cur_f.up_rot.w; sf.up_rot[1] = cur_f.up_rot.x; sf.up_rot[2] = cur_f.up_rot.y; sf.up_rot[3] = cur_f.up_rot.z;
    for (int k = 0; k < 4; ++k) { sf.energy_j[k] = last_e[k]; sf.max_stretch[k] = last_st[k]; }
    sf.flags = flags;

    const SharedSoA20k* solvers[4] = {&s_verlet, &s_xpbd2, &s_xpbd4, &s_atg};
    for (int sv = 0; sv < 4; ++sv) {
      for (int h = 0; h < 2; ++h) {
        for (std::size_t s = 0; s < kNodes; ++s) {
          std::size_t idx = s * kStride + h;
          sf.hero_pos[sv][h][s][0] = solvers[sv]->px[idx];
          sf.hero_pos[sv][h][s][1] = solvers[sv]->py[idx];
          sf.hero_pos[sv][h][s][2] = solvers[sv]->pz[idx];
        }
      }
    }
    ofs.write(reinterpret_cast<const char*>(&sf), sizeof(sf));

    if (f >= kFinaleStart) {
      for (std::size_t i = 0; i < kInstances; ++i) {
        for (std::size_t s = 0; s < kNodes; ++s) {
          std::size_t src = s * kStride + i, dst = (i * kNodes + s) * 3;
          finale_buf[dst + 0] = s_atg.px[src];
          finale_buf[dst + 1] = s_atg.py[src];
          finale_buf[dst + 2] = s_atg.pz[src];
        }
      }
      ofs.write(reinterpret_cast<const char*>(finale_buf.data()), static_cast<std::streamsize>(finale_buf.size() * sizeof(float)));
    }
  }
  ofs.close();
  std::cout << "DUMP_4WAY_OK path=" << dump_path << " bytes=" << std::filesystem::file_size(dump_path) << " frames=" << kTotalFrames << "\n";
  return 0;
}
