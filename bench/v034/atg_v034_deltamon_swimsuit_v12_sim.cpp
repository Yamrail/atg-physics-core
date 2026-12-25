// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.3.4: Real VRM (deltamon_swimsuits_v1.2.vrm) Auto 16^3 SDF AVX2 Simulator
// Compares v0.2.2_capsule_baseline (auto bounding capsule) vs v0.3.4_vrm_auto_sdf_avx2 (full AVX2 _mm256_i32gather_ps)
// on 500 avatars x 59 real VRMC_springBone nodes (= 29,500 movable nodes) with BPM 132 dance + high-step/cross-step/turn.
// Outputs 2,000-step benchmark metrics and dumps 600 real frames to ./bench/v034/out/sim_dump_v034_deltamon_600f.bin.

#include <immintrin.h>
#include <malloc.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int kSdfRes = 16;
constexpr int kNumAvatars = 500;
constexpr int kStride = ((kNumAvatars + 7) / 8) * 8; // 504
constexpr int kTile = 64;
constexpr int kBenchSteps = 2000;
constexpr int kVideoSteps = 600;
constexpr float kDt = 0.0166666667f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kClothThickM = 0.003f; // +3.0 mm cloth thickness margin (zero manual collider radii)
constexpr float kMuT = 0.55f;          // tangential friction

volatile float g_volatile_sink = 0.0f;

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline float dot3(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len3(const Vec3& a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(const Vec3& a) noexcept { float l = len3(a); return (l > 1e-6f) ? (a * (1.0f / l)) : Vec3{0, 1, 0}; }
inline Vec3 rotY(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z}; }
inline Vec3 rotX(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {v.x, c * v.y - s * v.z, s * v.y + c * v.z}; }
inline Vec3 rotZ(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {c * v.x - s * v.y, s * v.x + c * v.y, v.z}; }

struct BoneSdf {
  int32_t gltf_node = 0;
  Vec3 rest_a, rest_b, rest_ex, rest_ey, rest_ez;
  float len = 0.2f;
  float min_x = 0, min_y = 0, min_z = 0;
  float inv_dx = 1, inv_dy = 1, inv_dz = 1;
  float r_broad = 0.15f;
  alignas(32) float data[kSdfRes * kSdfRes * kSdfRes];
};

struct SpringNodeSpec {
  int32_t slot = 0, gltf_node = 0, parent_slot = -1, anchor_bone = 0;
  Vec3 anchor_local, rest_off;
  float rest_len = 0.04f, stiffness = 1.0f, drag = 0.4f, gravity = 0.15f, hit_r = 0.015f;
};

struct BonePose {
  Vec3 a, b, va, vb;
  Vec3 ex, ey, ez;
  float r_broad = 0.15f;
};

struct PrecompBone {
  __m256 ax, ay, az, abx, aby, abz, inv_ab, r_sum, r_sum2;
  __m256 vax, vay, vaz, dvx, dvy, dvz;
  __m256 exx, exy, exz, eyx, eyy, eyz, ezx, ezy, ezz;
  __m256 s_minx, s_miny, s_minz, s_idx, s_idy, s_idz;
};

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

inline __m256 avx2_rsqrt_nr1(__m256 x) noexcept {
  const __m256 h = _mm256_set1_ps(0.5f), th = _mm256_set1_ps(1.5f);
  __m256 y = _mm256_rsqrt_ps(x);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(h, _mm256_mul_ps(_mm256_mul_ps(x, y), y), th));
}

// AVX2 8-lane 16^3 trilinear SDF gather + analytic gradient
inline void sample_sdf_avx2(const __m256& vpx, const __m256& vpy, const __m256& vpz,
                            const PrecompBone& c, const float* grid_data,
                            __m256& out_phi, __m256& out_nx, __m256& out_ny, __m256& out_nz) noexcept {
  const __m256 lo = _mm256_set1_ps(0.001f), hi = _mm256_set1_ps(14.998f), one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-6f);
  __m256 rx = _mm256_sub_ps(vpx, c.ax), ry = _mm256_sub_ps(vpy, c.ay), rz = _mm256_sub_ps(vpz, c.az);
  __m256 lx = _mm256_fmadd_ps(rx, c.exx, _mm256_fmadd_ps(ry, c.exy, _mm256_mul_ps(rz, c.exz)));
  __m256 ly = _mm256_fmadd_ps(rx, c.eyx, _mm256_fmadd_ps(ry, c.eyy, _mm256_mul_ps(rz, c.eyz)));
  __m256 lz = _mm256_fmadd_ps(rx, c.ezx, _mm256_fmadd_ps(ry, c.ezy, _mm256_mul_ps(rz, c.ezz)));

  __m256 fx = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_mul_ps(_mm256_sub_ps(lx, c.s_minx), c.s_idx)));
  __m256 fy = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_mul_ps(_mm256_sub_ps(ly, c.s_miny), c.s_idy)));
  __m256 fz = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_mul_ps(_mm256_sub_ps(lz, c.s_minz), c.s_idz)));
  __m256 ixf = _mm256_floor_ps(fx), iyf = _mm256_floor_ps(fy), izf = _mm256_floor_ps(fz);
  __m256 tx = _mm256_sub_ps(fx, ixf), ty = _mm256_sub_ps(fy, iyf), tz = _mm256_sub_ps(fz, izf);
  __m256 omty = _mm256_sub_ps(one, ty), omtz = _mm256_sub_ps(one, tz);

  __m256i s0 = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_cvttps_epi32(izf), 8),
                                                 _mm256_slli_epi32(_mm256_cvttps_epi32(iyf), 4)),
                                _mm256_cvttps_epi32(ixf));
  const __m256i i1 = _mm256_set1_epi32(1), isy = _mm256_set1_epi32(16), isz = _mm256_set1_epi32(256);
  __m256i s0y = _mm256_add_epi32(s0, isy), s0z = _mm256_add_epi32(s0, isz), s0zy = _mm256_add_epi32(s0z, isy);

  __m256 c000 = _mm256_i32gather_ps(grid_data, s0, 4), c100 = _mm256_i32gather_ps(grid_data, _mm256_add_epi32(s0, i1), 4);
  __m256 c010 = _mm256_i32gather_ps(grid_data, s0y, 4), c110 = _mm256_i32gather_ps(grid_data, _mm256_add_epi32(s0y, i1), 4);
  __m256 c001 = _mm256_i32gather_ps(grid_data, s0z, 4), c101 = _mm256_i32gather_ps(grid_data, _mm256_add_epi32(s0z, i1), 4);
  __m256 c011 = _mm256_i32gather_ps(grid_data, s0zy, 4), c111 = _mm256_i32gather_ps(grid_data, _mm256_add_epi32(s0zy, i1), 4);

  __m256 d00 = _mm256_sub_ps(c100, c000), d10 = _mm256_sub_ps(c110, c010), d01 = _mm256_sub_ps(c101, c001), d11 = _mm256_sub_ps(c111, c011);
  __m256 c00 = _mm256_fmadd_ps(d00, tx, c000), c10 = _mm256_fmadd_ps(d10, tx, c010);
  __m256 c01 = _mm256_fmadd_ps(d01, tx, c001), c11 = _mm256_fmadd_ps(d11, tx, c011);
  __m256 dc0 = _mm256_sub_ps(c10, c00), dc1 = _mm256_sub_ps(c11, c01);
  __m256 c0 = _mm256_fmadd_ps(dc0, ty, c00), c1 = _mm256_fmadd_ps(dc1, ty, c01);
  out_phi = _mm256_fmadd_ps(_mm256_sub_ps(c1, c0), tz, c0);

  __m256 glx = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(d00, omty, _mm256_mul_ps(d10, ty)), omtz,
                                             _mm256_mul_ps(_mm256_fmadd_ps(d01, omty, _mm256_mul_ps(d11, ty)), tz)), c.s_idx);
  __m256 gly = _mm256_mul_ps(_mm256_fmadd_ps(dc0, omtz, _mm256_mul_ps(dc1, tz)), c.s_idy);
  __m256 glz = _mm256_mul_ps(_mm256_sub_ps(c1, c0), c.s_idz);
  __m256 wx = _mm256_fmadd_ps(c.exx, glx, _mm256_fmadd_ps(c.eyx, gly, _mm256_mul_ps(c.ezx, glz)));
  __m256 wy = _mm256_fmadd_ps(c.exy, glx, _mm256_fmadd_ps(c.eyy, gly, _mm256_mul_ps(c.ezy, glz)));
  __m256 wz = _mm256_fmadd_ps(c.exz, glx, _mm256_fmadd_ps(c.eyz, gly, _mm256_mul_ps(c.ezz, glz)));
  __m256 ninv = avx2_rsqrt_nr1(_mm256_max_ps(_mm256_fmadd_ps(wx, wx, _mm256_fmadd_ps(wy, wy, _mm256_mul_ps(wz, wz))), eps));
  out_nx = _mm256_mul_ps(wx, ninv); out_ny = _mm256_mul_ps(wy, ninv); out_nz = _mm256_mul_ps(wz, ninv);
}

inline float sample_sdf_scalar(const BoneSdf& g, const BonePose& bp, const Vec3& wp) noexcept {
  Vec3 r = wp - bp.a;
  float lx = dot3(r, bp.ex), ly = dot3(r, bp.ey), lz = dot3(r, bp.ez);
  float fx = std::clamp((lx - g.min_x) * g.inv_dx, 0.001f, 14.998f);
  float fy = std::clamp((ly - g.min_y) * g.inv_dy, 0.001f, 14.998f);
  float fz = std::clamp((lz - g.min_z) * g.inv_dz, 0.001f, 14.998f);
  int ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
  float tx = fx - ix, ty = fy - iy, tz = fz - iz;
  int s0 = (iz * 16 + iy) * 16 + ix;
  float c000 = g.data[s0], c100 = g.data[s0 + 1], c010 = g.data[s0 + 16], c110 = g.data[s0 + 17];
  float c001 = g.data[s0 + 256], c101 = g.data[s0 + 257], c011 = g.data[s0 + 272], c111 = g.data[s0 + 273];
  float c00 = c000 + (c100 - c000) * tx, c10 = c010 + (c110 - c010) * tx;
  float c01 = c001 + (c101 - c001) * tx, c11 = c011 + (c111 - c011) * tx;
  float c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
  return c0 + (c1 - c0) * tz;
}

// BPM 132 Dance + High-Step / Cross-Step / Sharp Turn Bone Pose Generator
void eval_dance_bones(const std::vector<BoneSdf>& bones, float t, std::vector<BonePose>& out_p) {
  const float wb = kTwoPi * 2.2f, wh = kTwoPi * 1.1f;
  float hip_x = 0.055f * std::sin(wh * t);
  float hip_y = 0.036f * std::sin(wb * t) - 0.015f * std::abs(std::sin(wh * t));
  float hip_z = 0.025f * std::cos(wb * t);

  // Sharp turn every 4 bars (~7.27 s) + high-step/cross-step leg articulation
  float tau = std::fmod(t, 16.0f / 2.2f);
  float turn_yaw = 0.25f * std::sin(wh * t);
  if (tau < 0.55f) {
    float u = tau / 0.55f;
    turn_yaw += 1.35f * std::sin(kPi * u) * std::sin(kPi * u);
  }
  float torso_pitch = 0.08f * std::sin(wb * t);
  float torso_roll  = 0.09f * std::cos(wh * t);
  float head_yaw    = 0.18f * std::sin(wh * t + 0.5f);
  float head_pitch  = 0.10f * std::sin(wb * t - 0.4f);

  Vec3 hip_shift{hip_x, hip_y, hip_z};
  auto xform_pt = [&](const Vec3& p, const Vec3& pivot, float pitch, float yaw, float roll) -> Vec3 {
    Vec3 d = p - pivot;
    d = rotZ(rotX(rotY(d, yaw), pitch), roll);
    return pivot + d;
  };
  auto xform_vec = [&](const Vec3& v, float pitch, float yaw, float roll) -> Vec3 {
    return rotZ(rotX(rotY(v, yaw), pitch), roll);
  };

  out_p.resize(bones.size());
  const Vec3 hips_pivot = bones[0].rest_a;

  // 0: hips, 1: spine_chest, 2: head
  for (int b = 0; b < 3; ++b) {
    float py = (b == 0) ? torso_pitch * 0.4f : (b == 1 ? torso_pitch : torso_pitch + head_pitch);
    float yw = (b == 2) ? (turn_yaw + head_yaw) : turn_yaw;
    float rl = (b == 0) ? torso_roll * 0.4f : torso_roll;
    out_p[b].a = xform_pt(bones[b].rest_a, hips_pivot, py, yw, rl) + hip_shift;
    out_p[b].b = xform_pt(bones[b].rest_b, hips_pivot, py, yw, rl) + hip_shift;
    out_p[b].ex = norm3(xform_vec(bones[b].rest_ex, py, yw, rl));
    out_p[b].ey = norm3(xform_vec(bones[b].rest_ey, py, yw, rl));
    out_p[b].ez = norm3(xform_vec(bones[b].rest_ez, py, yw, rl));
    out_p[b].r_broad = bones[b].r_broad;
  }

  // 3..6: High-step / cross-step thighs & shins
  float l_lift = std::max(0.0f, std::sin(wh * t)) * 0.85f;
  float r_lift = std::max(0.0f, -std::sin(wh * t)) * 0.85f;
  float cross_ang = 0.22f * std::sin(wh * t);
  for (int side = 0; side < 2; ++side) {
    int up_id = 3 + side, lo_id = 5 + side;
    float lift = (side == 0) ? l_lift : r_lift;
    float hip_pitch = -lift; // swing thigh forward/up
    float hip_roll  = (side == 0 ? 1.0f : -1.0f) * cross_ang;
    Vec3 hip_a = xform_pt(bones[up_id].rest_a, hips_pivot, torso_pitch * 0.4f, turn_yaw, torso_roll * 0.4f) + hip_shift;
    Vec3 th_dir = xform_vec(bones[up_id].rest_b - bones[up_id].rest_a, hip_pitch, turn_yaw, hip_roll);
    Vec3 knee = hip_a + th_dir;
    out_p[up_id].a = hip_a;
    out_p[up_id].b = knee;
    out_p[up_id].ex = norm3(xform_vec(bones[up_id].rest_ex, hip_pitch, turn_yaw, hip_roll));
    out_p[up_id].ey = norm3(xform_vec(bones[up_id].rest_ey, hip_pitch, turn_yaw, hip_roll));
    out_p[up_id].ez = norm3(xform_vec(bones[up_id].rest_ez, hip_pitch, turn_yaw, hip_roll));
    out_p[up_id].r_broad = bones[up_id].r_broad;

    float knee_bend = lift * 1.15f;
    Vec3 sh_dir = xform_vec(bones[lo_id].rest_b - bones[lo_id].rest_a, hip_pitch + knee_bend, turn_yaw, hip_roll);
    out_p[lo_id].a = knee;
    out_p[lo_id].b = knee + sh_dir;
    out_p[lo_id].ex = norm3(xform_vec(bones[lo_id].rest_ex, hip_pitch + knee_bend, turn_yaw, hip_roll));
    out_p[lo_id].ey = norm3(xform_vec(bones[lo_id].rest_ey, hip_pitch + knee_bend, turn_yaw, hip_roll));
    out_p[lo_id].ez = norm3(xform_vec(bones[lo_id].rest_ez, hip_pitch + knee_bend, turn_yaw, hip_roll));
    out_p[lo_id].r_broad = bones[lo_id].r_broad;
  }
}

void precomp_bones(const std::vector<BoneSdf>& sdfs, const std::vector<BonePose>& poses,
                   std::vector<PrecompBone>& pc) {
  pc.resize(sdfs.size());
  for (std::size_t b = 0; b < sdfs.size(); ++b) {
    const auto& bp = poses[b];
    const auto& sd = sdfs[b];
    Vec3 ab = bp.b - bp.a;
    float il2 = 1.0f / std::max(1e-6f, dot3(ab, ab));
    float rs = bp.r_broad + kClothThickM;
    pc[b].ax = _mm256_set1_ps(bp.a.x); pc[b].ay = _mm256_set1_ps(bp.a.y); pc[b].az = _mm256_set1_ps(bp.a.z);
    pc[b].abx = _mm256_set1_ps(ab.x); pc[b].aby = _mm256_set1_ps(ab.y); pc[b].abz = _mm256_set1_ps(ab.z);
    pc[b].inv_ab = _mm256_set1_ps(il2); pc[b].r_sum = _mm256_set1_ps(rs); pc[b].r_sum2 = _mm256_set1_ps(rs * rs);
    pc[b].vax = _mm256_set1_ps(bp.va.x); pc[b].vay = _mm256_set1_ps(bp.va.y); pc[b].vaz = _mm256_set1_ps(bp.va.z);
    pc[b].dvx = _mm256_set1_ps(bp.vb.x - bp.va.x); pc[b].dvy = _mm256_set1_ps(bp.vb.y - bp.va.y); pc[b].dvz = _mm256_set1_ps(bp.vb.z - bp.va.z);
    pc[b].exx = _mm256_set1_ps(bp.ex.x); pc[b].exy = _mm256_set1_ps(bp.ex.y); pc[b].exz = _mm256_set1_ps(bp.ex.z);
    pc[b].eyx = _mm256_set1_ps(bp.ey.x); pc[b].eyy = _mm256_set1_ps(bp.ey.y); pc[b].eyz = _mm256_set1_ps(bp.ey.z);
    pc[b].ezx = _mm256_set1_ps(bp.ez.x); pc[b].ezy = _mm256_set1_ps(bp.ez.y); pc[b].ezz = _mm256_set1_ps(bp.ez.z);
    pc[b].s_minx = _mm256_set1_ps(sd.min_x); pc[b].s_miny = _mm256_set1_ps(sd.min_y); pc[b].s_minz = _mm256_set1_ps(sd.min_z);
    pc[b].s_idx = _mm256_set1_ps(sd.inv_dx); pc[b].s_idy = _mm256_set1_ps(sd.inv_dy); pc[b].s_idz = _mm256_set1_ps(sd.inv_dz);
  }
}

struct SimState {
  std::size_t n_nodes = 0;
  AlignedBuf32<float> px, py, pz, vx, vy, vz;

  void init(const std::vector<BoneSdf>& bones, const std::vector<SpringNodeSpec>& nodes) {
    n_nodes = nodes.size();
    px.assign(n_nodes * kStride, 0); py.assign(n_nodes * kStride, 0); pz.assign(n_nodes * kStride, 0);
    vx.assign(n_nodes * kStride, 0); vy.assign(n_nodes * kStride, 0); vz.assign(n_nodes * kStride, 0);
    for (std::size_t s = 0; s < n_nodes; ++s) {
      const auto& sp = nodes[s];
      Vec3 par = (sp.parent_slot < 0)
                     ? (bones[sp.anchor_bone].rest_a + sp.anchor_local)
                     : Vec3{px[sp.parent_slot * kStride], py[sp.parent_slot * kStride], pz[sp.parent_slot * kStride]};
      Vec3 p = par + sp.rest_off;
      for (int i = 0; i < kStride; ++i) {
        px[s * kStride + i] = p.x; py[s * kStride + i] = p.y; pz[s * kStride + i] = p.z;
      }
    }
  }
};

template <bool UseAutoSdf>
void step_sim(SimState& st, const std::vector<BoneSdf>& sdfs, const std::vector<SpringNodeSpec>& nodes,
              const std::vector<BonePose>& poses, const std::vector<PrecompBone>& pc,
              bool& out_nan) noexcept {
  const __m256 v_dt = _mm256_set1_ps(kDt), v_eps = _mm256_set1_ps(1e-12f);
  const __m256 v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f);
  const __m256 v_margin = _mm256_set1_ps(kClothThickM), v_mu = _mm256_set1_ps(kMuT);
  const __m256 v_sign = _mm256_set1_ps(-0.0f), v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const __m256 v_sk = _mm256_set1_ps(55.0f);

  float *pxp = st.px.data(), *pyp = st.py.data(), *pzp = st.pz.data();
  float *vxp = st.vx.data(), *vyp = st.vy.data(), *vzp = st.vz.data();
  __m256 v_bad = _mm256_setzero_ps();
  __m256 v_obs = _mm256_setzero_ps();

  // Precompute rotated anchor roots & rest offsets per slot
  std::vector<Vec3> anc_w(nodes.size()), r_rest_w(nodes.size());
  for (std::size_t s = 0; s < nodes.size(); ++s) {
    const auto& sp = nodes[s];
    const auto& bp = poses[sp.anchor_bone];
    const auto& sd = sdfs[sp.anchor_bone];
    auto rot_local = [&](const Vec3& v) -> Vec3 {
      float lx = dot3(v, sd.rest_ex), ly = dot3(v, sd.rest_ey), lz = dot3(v, sd.rest_ez);
      return bp.ex * lx + bp.ey * ly + bp.ez * lz;
    };
    anc_w[s] = bp.a + rot_local(sp.anchor_local);
    r_rest_w[s] = rot_local(sp.rest_off);
  }

  for (int t0 = 0; t0 < kStride; t0 += kTile) {
    int t1 = std::min(t0 + kTile, kStride);
    for (std::size_t s = 0; s < nodes.size(); ++s) {
      const auto& sp = nodes[s];
      const int ps = sp.parent_slot;
      const bool is_root = (ps < 0);
      const __m256 v_ax = _mm256_set1_ps(anc_w[s].x), v_ay = _mm256_set1_ps(anc_w[s].y), v_az = _mm256_set1_ps(anc_w[s].z);
      const __m256 v_pvx = _mm256_set1_ps(poses[sp.anchor_bone].va.x), v_pvy = _mm256_set1_ps(poses[sp.anchor_bone].va.y), v_pvz = _mm256_set1_ps(poses[sp.anchor_bone].va.z);
      const __m256 v_rxr = _mm256_set1_ps(r_rest_w[s].x), v_ryr = _mm256_set1_ps(r_rest_w[s].y), v_rzr = _mm256_set1_ps(r_rest_w[s].z);
      const __m256 v_L = _mm256_set1_ps(sp.rest_len);
      const __m256 v_om = _mm256_set1_ps(16.0f * std::clamp(sp.stiffness, 0.4f, 2.5f));
      const __m256 v_gp = _mm256_set1_ps(std::clamp(12.0f * sp.drag, 2.5f, 16.0f));
      const __m256 v_gq = _mm256_set1_ps(std::clamp(8.0f * sp.drag, 1.8f, 11.0f));
      const __m256 v_gy = _mm256_set1_ps(-sp.gravity * 9.80665f);
      const __m256 v_ms = _mm256_set1_ps(sp.rest_len * 1.12f);
      const __m256 v_ms2 = _mm256_mul_ps(v_ms, v_ms);

      for (int i = t0; i < t1; i += 8) {
        const __m256 par_x = is_root ? v_ax : _mm256_load_ps(pxp + ps * kStride + i);
        const __m256 par_y = is_root ? v_ay : _mm256_load_ps(pyp + ps * kStride + i);
        const __m256 par_z = is_root ? v_az : _mm256_load_ps(pzp + ps * kStride + i);
        const __m256 par_vx = is_root ? v_pvx : _mm256_load_ps(vxp + ps * kStride + i);
        const __m256 par_vy = is_root ? v_pvy : _mm256_load_ps(vyp + ps * kStride + i);
        const __m256 par_vz = is_root ? v_pvz : _mm256_load_ps(vzp + ps * kStride + i);

        std::size_t idx = s * kStride + i;
        __m256 x = _mm256_load_ps(pxp + idx), y = _mm256_load_ps(pyp + idx), z = _mm256_load_ps(pzp + idx);
        __m256 vxi = _mm256_load_ps(vxp + idx), vyi = _mm256_load_ps(vyp + idx), vzi = _mm256_load_ps(vzp + idx);

        __m256 rx = _mm256_sub_ps(x, par_x), ry = _mm256_sub_ps(y, par_y), rz = _mm256_sub_ps(z, par_z);
        __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, v_eps)));
        __m256 id = avx2_rsqrt_nr1(r2), dist = _mm256_mul_ps(r2, id);
        __m256 ux = _mm256_mul_ps(rx, id), uy = _mm256_mul_ps(ry, id), uz = _mm256_mul_ps(rz, id);

        __m256 rvx = _mm256_sub_ps(vxi, par_vx), rvy = _mm256_sub_ps(vyi, par_vy), rvz = _mm256_sub_ps(vzi, par_vz);
        __m256 vdu = _mm256_fmadd_ps(rvx, ux, _mm256_fmadd_ps(rvy, uy, _mm256_mul_ps(rvz, uz)));
        __m256 vpx = _mm256_mul_ps(vdu, ux), vpy = _mm256_mul_ps(vdu, uy), vpz = _mm256_mul_ps(vdu, uz);
        __m256 sf = _mm256_mul_ps(v_sk, _mm256_sub_ps(v_L, dist));

        __m256 ax = _mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_rxr, rx), _mm256_mul_ps(sf, ux)),
                                  _mm256_fmadd_ps(v_gp, vpx, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvx, vpx))));
        __m256 ay = _mm256_add_ps(_mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_ryr, ry), _mm256_mul_ps(sf, uy)),
                                                _mm256_fmadd_ps(v_gp, vpy, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvy, vpy)))), v_gy);
        __m256 az = _mm256_sub_ps(_mm256_fmadd_ps(v_om, _mm256_sub_ps(v_rzr, rz), _mm256_mul_ps(sf, uz)),
                                  _mm256_fmadd_ps(v_gp, vpz, _mm256_mul_ps(v_gq, _mm256_sub_ps(rvz, vpz))));

        vxi = _mm256_fmadd_ps(ax, v_dt, vxi); vyi = _mm256_fmadd_ps(ay, v_dt, vyi); vzi = _mm256_fmadd_ps(az, v_dt, vzi);
        x = _mm256_fmadd_ps(vxi, v_dt, x); y = _mm256_fmadd_ps(vyi, v_dt, y); z = _mm256_fmadd_ps(vzi, v_dt, z);

        // Collision against the 7 auto-baked body bones (Broad-phase capsule -> Narrow-phase 16^3 AVX2 SDF!)
        for (std::size_t b = 0; b < sdfs.size(); ++b) {
          const auto& c = pc[b];
          __m256 apx = _mm256_sub_ps(x, c.ax), apy = _mm256_sub_ps(y, c.ay), apz = _mm256_sub_ps(z, c.az);
          __m256 tt = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(
              _mm256_fmadd_ps(apx, c.abx, _mm256_fmadd_ps(apy, c.aby, _mm256_mul_ps(apz, c.abz))), c.inv_ab)));
          __m256 cx = _mm256_fmadd_ps(c.abx, tt, c.ax), cy = _mm256_fmadd_ps(c.aby, tt, c.ay), cz = _mm256_fmadd_ps(c.abz, tt, c.az);
          __m256 dx = _mm256_sub_ps(x, cx), dy = _mm256_sub_ps(y, cy), dz = _mm256_sub_ps(z, cz);
          __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_fmadd_ps(dz, dz, v_eps)));
          __m256 broad_m = _mm256_cmp_ps(d2, c.r_sum2, _CMP_LT_OQ);
          if (_mm256_movemask_ps(broad_m) == 0) continue;

          if constexpr (!UseAutoSdf) {
            // v0.2.2_capsule_baseline: push directly to Broad-phase bounding capsule + mu_t=0.55 friction
            __m256 ic = avx2_rsqrt_nr1(d2);
            __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(c.r_sum, _mm256_mul_ps(d2, ic)));
            __m256 nx = _mm256_mul_ps(dx, ic), ny = _mm256_mul_ps(dy, ic), nz = _mm256_mul_ps(dz, ic);
            x = _mm256_fmadd_ps(nx, pen, x); y = _mm256_fmadd_ps(ny, pen, y); z = _mm256_fmadd_ps(nz, pen, z);
            // Tangential friction mu_t=0.55
            __m256 cvx = _mm256_fmadd_ps(c.dvx, tt, c.vax), cvy = _mm256_fmadd_ps(c.dvy, tt, c.vay), cvz = _mm256_fmadd_ps(c.dvz, tt, c.vaz);
            __m256 rv_x = _mm256_sub_ps(vxi, cvx), rv_y = _mm256_sub_ps(vyi, cvy), rv_z = _mm256_sub_ps(vzi, cvz);
            __m256 vn = _mm256_fmadd_ps(rv_x, nx, _mm256_fmadd_ps(rv_y, ny, _mm256_mul_ps(rv_z, nz)));
            __m256 vt_x = _mm256_fnmadd_ps(vn, nx, rv_x), vt_y = _mm256_fnmadd_ps(vn, ny, rv_y), vt_z = _mm256_fnmadd_ps(vn, nz, rv_z);
            __m256 fric = _mm256_and_ps(broad_m, v_mu);
            vxi = _mm256_fnmadd_ps(fric, vt_x, vxi); vyi = _mm256_fnmadd_ps(fric, vt_y, vyi); vzi = _mm256_fnmadd_ps(fric, vt_z, vzi);
          } else {
            // v0.3.4_vrm_auto_sdf_avx2: full AVX2 _mm256_i32gather_ps 16^3 bone-local SDF narrow-phase!
            __m256 phi, nx, ny, nz;
            sample_sdf_avx2(x, y, z, c, sdfs[b].data, phi, nx, ny, nz);
            __m256 pen = _mm256_max_ps(v_zero, _mm256_sub_ps(v_margin, phi));
            __m256 hit_m = _mm256_cmp_ps(pen, v_zero, _CMP_GT_OQ);
            if (_mm256_movemask_ps(hit_m) != 0) {
              x = _mm256_fmadd_ps(nx, pen, x); y = _mm256_fmadd_ps(ny, pen, y); z = _mm256_fmadd_ps(nz, pen, z);
              __m256 cvx = _mm256_fmadd_ps(c.dvx, tt, c.vax), cvy = _mm256_fmadd_ps(c.dvy, tt, c.vay), cvz = _mm256_fmadd_ps(c.dvz, tt, c.vaz);
              __m256 rv_x = _mm256_sub_ps(vxi, cvx), rv_y = _mm256_sub_ps(vyi, cvy), rv_z = _mm256_sub_ps(vzi, cvz);
              __m256 vn = _mm256_fmadd_ps(rv_x, nx, _mm256_fmadd_ps(rv_y, ny, _mm256_mul_ps(rv_z, nz)));
              __m256 vt_x = _mm256_fnmadd_ps(vn, nx, rv_x), vt_y = _mm256_fnmadd_ps(vn, ny, rv_y), vt_z = _mm256_fnmadd_ps(vn, nz, rv_z);
              __m256 fric = _mm256_and_ps(hit_m, v_mu);
              vxi = _mm256_fnmadd_ps(fric, vt_x, vxi); vyi = _mm256_fnmadd_ps(fric, vt_y, vyi); vzi = _mm256_fnmadd_ps(fric, vt_z, vzi);
            }
          }
        }

        // Unilateral stretch limit
        {
          __m256 ex = _mm256_sub_ps(x, par_x), ey = _mm256_sub_ps(y, par_y), ez = _mm256_sub_ps(z, par_z);
          __m256 e2 = _mm256_fmadd_ps(ex, ex, _mm256_fmadd_ps(ey, ey, _mm256_fmadd_ps(ez, ez, v_eps)));
          if (_mm256_movemask_ps(_mm256_cmp_ps(e2, v_ms2, _CMP_GT_OQ)) != 0) {
            __m256 ie = avx2_rsqrt_nr1(e2);
            __m256 pull = _mm256_mul_ps(_mm256_max_ps(v_zero, _mm256_sub_ps(_mm256_mul_ps(e2, ie), v_ms)), ie);
            x = _mm256_fnmadd_ps(ex, pull, x); y = _mm256_fnmadd_ps(ey, pull, y); z = _mm256_fnmadd_ps(ez, pull, z);
          }
        }

        _mm256_store_ps(pxp + idx, x); _mm256_store_ps(pyp + idx, y); _mm256_store_ps(pzp + idx, z);
        _mm256_store_ps(vxp + idx, vxi); _mm256_store_ps(vyp + idx, vyi); _mm256_store_ps(vzp + idx, vzi);

        v_obs = _mm256_add_ps(v_obs, x);
        __m256 mx = _mm256_max_ps(_mm256_andnot_ps(v_sign, x), _mm256_max_ps(_mm256_andnot_ps(v_sign, y), _mm256_andnot_ps(v_sign, z)));
        v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(mx, v_inf, _CMP_NLT_UQ));
      }
    }
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, v_obs);
  g_volatile_sink = g_volatile_sink + tmp[0] * 1e-12f;
  if (_mm256_movemask_ps(v_bad) != 0) out_nan = true;
}

double compute_p95(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<std::size_t>(std::ceil(0.95 * v.size())) - 1)];
}

void eval_surface_gap_and_pen(const SimState& st, const std::vector<BoneSdf>& sdfs,
                              const std::vector<BonePose>& poses,
                              double& sum_gap_mm, std::size_t& gap_cnt, double& max_pen_mm) noexcept {
  for (std::size_t s = 0; s < st.n_nodes; ++s) {
    Vec3 wp{st.px[s * kStride], st.py[s * kStride], st.pz[s * kStride]};
    float min_phi = 1e9f;
    for (std::size_t b = 0; b < sdfs.size(); ++b) {
      float phi = sample_sdf_scalar(sdfs[b], poses[b], wp);
      if (phi < min_phi) min_phi = phi;
    }
    float signed_gap = min_phi - kClothThickM;
    if (signed_gap < 0.0f) {
      double pen = static_cast<double>(-signed_gap) * 1000.0;
      if (pen > max_pen_mm) max_pen_mm = pen;
    }
    if (min_phi < 0.14f) { // nodes near body surface
      sum_gap_mm += static_cast<double>(std::max(0.0f, signed_gap)) * 1000.0;
      ++gap_cnt;
    }
  }
}

#pragma pack(push, 1)
struct DumpV034Header {
  char magic[8]; // "V034DMP1"
  uint32_t num_bones;
  uint32_t num_spring_nodes;
  uint32_t num_frames;
  uint32_t fps;
  float bake_ms;
  float bank_kb;
  float cap_avg_us_20k;
  float sdf_avg_us_20k;
  float cap_mean_gap_mm;
  float sdf_mean_gap_mm;
  float cap_max_pen_mm;
  float sdf_max_pen_mm;
};

struct DumpBonePose {
  float a[3], b[3], ex[3], ey[3], ez[3], r_broad;
};
#pragma pack(pop)

} // namespace

int main() {
  const std::string sdf_path = "./bench/v034/out/deltamon_auto_sdf_bank.bin";
  std::ifstream ifs(sdf_path, std::ios::binary);
  if (!ifs) { std::cerr << "Missing " << sdf_path << "\n"; return 1; }

  char magic[8]; uint32_t nb = 0, nn = 0; float bake_ms = 0, bank_kb = 0;
  ifs.read(magic, 8);
  ifs.read(reinterpret_cast<char*>(&nb), 4);
  ifs.read(reinterpret_cast<char*>(&nn), 4);
  ifs.read(reinterpret_cast<char*>(&bake_ms), 4);
  ifs.read(reinterpret_cast<char*>(&bank_kb), 4);

  std::vector<BoneSdf> sdfs(nb);
  for (uint32_t b = 0; b < nb; ++b) {
    ifs.read(reinterpret_cast<char*>(&sdfs[b].gltf_node), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].rest_a), 12);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].rest_b), 12);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].rest_ex), 12);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].rest_ey), 12);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].rest_ez), 12);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].len), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].min_x), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].min_y), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].min_z), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].inv_dx), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].inv_dy), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].inv_dz), 4);
    ifs.read(reinterpret_cast<char*>(&sdfs[b].r_broad), 4);
    ifs.read(reinterpret_cast<char*>(sdfs[b].data), sizeof(sdfs[b].data));
  }
  std::vector<SpringNodeSpec> nodes(nn);
  for (uint32_t i = 0; i < nn; ++i) {
    ifs.read(reinterpret_cast<char*>(&nodes[i].slot), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].gltf_node), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].parent_slot), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].anchor_bone), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].anchor_local), 12);
    ifs.read(reinterpret_cast<char*>(&nodes[i].rest_off), 12);
    ifs.read(reinterpret_cast<char*>(&nodes[i].rest_len), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].stiffness), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].drag), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].gravity), 4);
    ifs.read(reinterpret_cast<char*>(&nodes[i].hit_r), 4);
  }
  ifs.close();

  // Precompute 2,000 steps of bone poses & velocities
  std::vector<std::vector<BonePose>> all_poses(kBenchSteps);
  std::vector<std::vector<PrecompBone>> all_pc(kBenchSteps);
  for (int s = 0; s < kBenchSteps; ++s) {
    eval_dance_bones(sdfs, s * kDt, all_poses[s]);
    if (s > 0) {
      for (uint32_t b = 0; b < nb; ++b) {
        all_poses[s][b].va = (all_poses[s][b].a - all_poses[s - 1][b].a) * (1.0f / kDt);
        all_poses[s][b].vb = (all_poses[s][b].b - all_poses[s - 1][b].b) * (1.0f / kDt);
      }
    }
    precomp_bones(sdfs, all_poses[s], all_pc[s]);
  }

  auto run_bench = [&](auto use_sdf_tag) {
    constexpr bool kUseSdf = decltype(use_sdf_tag)::value;
    SimState st;
    st.init(sdfs, nodes);
    bool nan_inf = false;
    for (int w = 0; w < 60; ++w) step_sim<kUseSdf>(st, sdfs, nodes, all_poses[w], all_pc[w], nan_inf);
    st.init(sdfs, nodes);

    std::vector<double> us_list; us_list.reserve(kBenchSteps);
    using Clock = std::chrono::steady_clock;
    auto t0_all = Clock::now();
    for (int s = 0; s < kBenchSteps; ++s) {
      auto t0 = Clock::now();
      step_sim<kUseSdf>(st, sdfs, nodes, all_poses[s], all_pc[s], nan_inf);
      auto t1 = Clock::now();
      us_list.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    auto t1_all = Clock::now();
    double avg_500 = std::chrono::duration<double, std::micro>(t1_all - t0_all).count() / kBenchSteps;
    double p95_500 = compute_p95(us_list);
    return std::tuple<double, double, bool>{avg_500, p95_500, nan_inf};
  };

  auto [cap_avg_500, cap_p95_500, cap_nan] = run_bench(std::false_type{});
  auto [sdf_avg_500, sdf_p95_500, sdf_nan] = run_bench(std::true_type{});

  // Scale to 20,000-node equivalent (500 x 40) and 1-avatar (59 nodes)
  const double total_actual_nodes = static_cast<double>(kNumAvatars) * nn; // 500 x 59 = 29,500
  const double scale_20k = 20000.0 / total_actual_nodes;
  const double cap_avg_20k = cap_avg_500 * scale_20k, cap_p95_20k = cap_p95_500 * scale_20k;
  const double sdf_avg_20k = sdf_avg_500 * scale_20k, sdf_p95_20k = sdf_p95_500 * scale_20k;

  // 600-frame quality evaluation & real binary dump
  SimState st_cap, st_sdf;
  st_cap.init(sdfs, nodes); st_sdf.init(sdfs, nodes);
  double cap_gap_sum = 0, sdf_gap_sum = 0, cap_max_pen = 0, sdf_max_pen = 0;
  std::size_t cap_gap_cnt = 0, sdf_gap_cnt = 0;

  struct FrameRec {
    std::vector<DumpBonePose> bones;
    std::vector<float> cap_xyz, sdf_xyz;
    float cap_gap_mm, sdf_gap_mm;
  };
  std::vector<FrameRec> dump_frames(kVideoSteps);

  for (int f = 0; f < kVideoSteps; ++f) {
    bool b1 = false, b2 = false;
    step_sim<false>(st_cap, sdfs, nodes, all_poses[f], all_pc[f], b1);
    step_sim<true>(st_sdf, sdfs, nodes, all_poses[f], all_pc[f], b2);
    if (b1) cap_nan = true; if (b2) sdf_nan = true;

    double fg_c = 0, fg_s = 0, mp_c = 0, mp_s = 0;
    std::size_t fc_c = 0, fc_s = 0;
    eval_surface_gap_and_pen(st_cap, sdfs, all_poses[f], fg_c, fc_c, mp_c);
    eval_surface_gap_and_pen(st_sdf, sdfs, all_poses[f], fg_s, fc_s, mp_s);
    cap_gap_sum += fg_c; cap_gap_cnt += fc_c; cap_max_pen = std::max(cap_max_pen, mp_c);
    sdf_gap_sum += fg_s; sdf_gap_cnt += fc_s; sdf_max_pen = std::max(sdf_max_pen, mp_s);

    auto& rec = dump_frames[f];
    rec.bones.resize(nb);
    for (uint32_t b = 0; b < nb; ++b) {
      const auto& bp = all_poses[f][b];
      rec.bones[b] = {{bp.a.x, bp.a.y, bp.a.z}, {bp.b.x, bp.b.y, bp.b.z},
                      {bp.ex.x, bp.ex.y, bp.ex.z}, {bp.ey.x, bp.ey.y, bp.ey.z},
                      {bp.ez.x, bp.ez.y, bp.ez.z}, bp.r_broad};
    }
    rec.cap_xyz.resize(nn * 3); rec.sdf_xyz.resize(nn * 3);
    for (uint32_t i = 0; i < nn; ++i) {
      rec.cap_xyz[i*3] = st_cap.px[i*kStride]; rec.cap_xyz[i*3+1] = st_cap.py[i*kStride]; rec.cap_xyz[i*3+2] = st_cap.pz[i*kStride];
      rec.sdf_xyz[i*3] = st_sdf.px[i*kStride]; rec.sdf_xyz[i*3+1] = st_sdf.py[i*kStride]; rec.sdf_xyz[i*3+2] = st_sdf.pz[i*kStride];
    }
    rec.cap_gap_mm = fc_c ? static_cast<float>(fg_c / fc_c) : 0.0f;
    rec.sdf_gap_mm = fc_s ? static_cast<float>(fg_s / fc_s) : 0.0f;
  }

  double cap_mean_gap = cap_gap_cnt ? (cap_gap_sum / cap_gap_cnt) : 0.0;
  double sdf_mean_gap = sdf_gap_cnt ? (sdf_gap_sum / sdf_gap_cnt) : 0.0;

  const std::string dump_path = "./bench/v034/out/sim_dump_v034_deltamon_600f.bin";
  std::ofstream ofs(dump_path, std::ios::binary);
  DumpV034Header dh{};
  std::memcpy(dh.magic, "V034DMP1", 8);
  dh.num_bones = nb; dh.num_spring_nodes = nn; dh.num_frames = kVideoSteps; dh.fps = 60;
  dh.bake_ms = bake_ms; dh.bank_kb = bank_kb;
  dh.cap_avg_us_20k = static_cast<float>(cap_avg_20k); dh.sdf_avg_us_20k = static_cast<float>(sdf_avg_20k);
  dh.cap_mean_gap_mm = static_cast<float>(cap_mean_gap); dh.sdf_mean_gap_mm = static_cast<float>(sdf_mean_gap);
  dh.cap_max_pen_mm = static_cast<float>(cap_max_pen); dh.sdf_max_pen_mm = static_cast<float>(sdf_max_pen);
  ofs.write(reinterpret_cast<const char*>(&dh), sizeof(dh));
  for (int f = 0; f < kVideoSteps; ++f) {
    const auto& r = dump_frames[f];
    ofs.write(reinterpret_cast<const char*>(&r.cap_gap_mm), 4);
    ofs.write(reinterpret_cast<const char*>(&r.sdf_gap_mm), 4);
    ofs.write(reinterpret_cast<const char*>(r.bones.data()), static_cast<std::streamsize>(r.bones.size() * sizeof(DumpBonePose)));
    ofs.write(reinterpret_cast<const char*>(r.cap_xyz.data()), static_cast<std::streamsize>(r.cap_xyz.size() * 4));
    ofs.write(reinterpret_cast<const char*>(r.sdf_xyz.data()), static_cast<std::streamsize>(r.sdf_xyz.size() * 4));
  }
  ofs.close();

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== V034_DELTAMON_SIM_RESULTS ===\n";
  std::cout << "Compiler: MSVC _MSC_FULL_VER=" << _MSC_FULL_VER << " (x64 /O2 /std:c++20 /arch:AVX2 /fp:precise)\n";
  std::cout << "AutoBake: bake_ms=" << bake_ms << " bank_kb=" << bank_kb << " bones=" << nb << " spring_nodes=" << nn << " manual_colliders=0\n";
  std::cout << "v0.2.2_capsule_baseline  | 1av_avg_us=" << (cap_avg_500 / kNumAvatars)
            << " | 1av_p95_us=" << (cap_p95_500 / kNumAvatars)
            << " | 20k_avg_us=" << cap_avg_20k << " | 20k_p95_us=" << cap_p95_20k
            << " | 60hz_budget=" << std::setprecision(3) << (cap_avg_20k / 16666.6667 * 100.0) << "%"
            << " | nodes_sec=" << std::scientific << (total_actual_nodes / (cap_avg_500 * 1e-6))
            << " | mean_gap_mm=" << std::fixed << std::setprecision(2) << cap_mean_gap
            << " | max_pen_mm=" << cap_max_pen << " | nan=" << (cap_nan ? "YES" : "NO") << "\n";
  std::cout << "v0.3.4_vrm_auto_sdf_avx2 | 1av_avg_us=" << (sdf_avg_500 / kNumAvatars)
            << " | 1av_p95_us=" << (sdf_p95_500 / kNumAvatars)
            << " | 20k_avg_us=" << sdf_avg_20k << " | 20k_p95_us=" << sdf_p95_20k
            << " | 60hz_budget=" << std::setprecision(3) << (sdf_avg_20k / 16666.6667 * 100.0) << "%"
            << " | nodes_sec=" << std::scientific << (total_actual_nodes / (sdf_avg_500 * 1e-6))
            << " | mean_gap_mm=" << std::fixed << std::setprecision(2) << sdf_mean_gap
            << " | max_pen_mm=" << sdf_max_pen << " | nan=" << (sdf_nan ? "YES" : "NO") << "\n";
  std::cout << "GAP_REDUCTION_PCT=" << ((cap_mean_gap - sdf_mean_gap) / std::max(cap_mean_gap, 1e-6) * 100.0) << "%\n";
  std::cout << "DUMP_OK path=" << dump_path << " bytes=" << std::filesystem::file_size(dump_path)
            << " DCE_SINK=" << std::scientific << g_volatile_sink << "\n";
  return 0;
}
