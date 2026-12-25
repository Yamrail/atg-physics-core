// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.4.9 — Exact Triangle-Level Residual Geometry Forensics,
// Real-Physics Multi-Avatar Dance Simulation Dumps (250 / 400 / 500 Avatars),
// and Synchronized Before/After Collision Comparison Dumps (NO_COLLIDER / AUTO_CAPSULE / ATG_SDF).
// INV-001..INV-010: Immutable VRM, real physics only, zero fabricated frames, CPU-only runtime.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kSdfRes = 16;
constexpr double kBudgetMs = 16.667;
constexpr float kDt = 0.0166666667f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kShellThickM = 0.003f;
constexpr float kShellSupportM = 0.025f;
constexpr float kSdf16ErrBoundM = 0.006f;
constexpr float kMuT = 0.55f;
constexpr float kMaxProjStepM = 0.025f;

volatile float g_dce_sink = 0.0f;

inline double now_ns() noexcept {
  static LARGE_INTEGER freq = []() { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return static_cast<double>(c.QuadPart) * 1e9 / static_cast<double>(freq.QuadPart);
}
inline double pct_val(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1))))];
}

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
inline float dot3(const Vec3& a, const Vec3& b) noexcept { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float len3(const Vec3& a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(const Vec3& a) noexcept { float l = len3(a); return (l > 1e-6f) ? (a * (1.0f / l)) : Vec3{0, 1, 0}; }
inline Vec3 rotX(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {v.x, c*v.y - s*v.z, s*v.y + c*v.z}; }
inline Vec3 rotY(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {c*v.x + s*v.z, v.y, -s*v.x + c*v.z}; }
inline Vec3 rotZ(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {c*v.x - s*v.y, s*v.x + c*v.y, v.z}; }

struct BoneSdf {
  int32_t gltf_node = 0;
  Vec3 rest_a, rest_b, rest_ex, rest_ey, rest_ez;
  float len = 0.2f;
  float min_x = 0, min_y = 0, min_z = 0, max_x = 0, max_y = 0, max_z = 0;
  float inv_dx = 1, inv_dy = 1, inv_dz = 1;
  float r_broad = 0.15f, r_exact_max = 0.20f, y_exact_lo = -0.10f, y_exact_hi = 0.30f;
  alignas(32) float data[kSdfRes * kSdfRes * kSdfRes];
};
struct SpringNode {
  int32_t slot = 0, gltf_node = 0, parent_slot = -1, anchor_bone = 0;
  uint32_t col_mask = 0x7FFu;
  Vec3 anchor_local, rest_off;
  float rest_len = 0.04f, stiffness = 1.0f, drag = 0.4f, gravity = 0.15f, hit_r = 0.015f;
};
struct BonePose { Vec3 a, b, va, vb, ex, ey, ez; float r_broad = 0.15f, r_exact_max = 0.20f; };
struct OracleTri { Vec3 v0, v1, v2, n; };
struct BoneOracle { float y_lo = 0, y_hi = 0; std::vector<OracleTri> tris; };

inline const char* bone_name(int b) {
  static const char* kNames[11] = {"hips","spine_chest","head","l_upper_arm","l_lower_arm","r_upper_arm","r_lower_arm","l_upper_leg","r_upper_leg","l_lower_leg","r_lower_leg"};
  return (b >= 0 && b < 11) ? kNames[b] : "unknown";
}

inline void sample_sdf_16_safe(const BoneSdf& g, const BonePose& bp, const Vec3& wp, float& out_phi, Vec3& out_n) noexcept {
  Vec3 r = wp - bp.a;
  float lx = dot3(r, bp.ex), ly = dot3(r, bp.ey), lz = dot3(r, bp.ez);
  float cx = std::clamp(lx, g.min_x, g.max_x), cy = std::clamp(ly, g.min_y, g.max_y), cz = std::clamp(lz, g.min_z, g.max_z);
  float ox = lx - cx, oy = ly - cy, oz = lz - cz;
  float out_d2 = ox*ox + oy*oy + oz*oz;
  if (out_d2 > 1e-10f) {
    float out_d = std::sqrt(out_d2); out_phi = out_d + 0.01f; float inv = 1.0f / out_d;
    out_n = norm3(bp.ex*(ox*inv) + bp.ey*(oy*inv) + bp.ez*(oz*inv)); return;
  }
  float fx = std::clamp((lx - g.min_x)*g.inv_dx, 0.001f, 14.998f);
  float fy = std::clamp((ly - g.min_y)*g.inv_dy, 0.001f, 14.998f);
  float fz = std::clamp((lz - g.min_z)*g.inv_dz, 0.001f, 14.998f);
  int ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
  float tx = fx - ix, ty = fy - iy, tz = fz - iz;
  int s0 = (iz*16 + iy)*16 + ix;
  float c000 = g.data[s0], c100 = g.data[s0+1], c010 = g.data[s0+16], c110 = g.data[s0+17];
  float c001 = g.data[s0+256], c101 = g.data[s0+257], c011 = g.data[s0+272], c111 = g.data[s0+273];
  float d00 = c100 - c000, d10 = c110 - c010, d01 = c101 - c001, d11 = c111 - c011;
  float c00 = c000 + d00*tx, c10 = c010 + d10*tx, c01 = c001 + d01*tx, c11 = c011 + d11*tx;
  float dc0 = c10 - c00, dc1 = c11 - c01;
  float c0 = c00 + dc0*ty, c1 = c01 + dc1*ty;
  out_phi = c0 + (c1 - c0)*tz;
  float glx = ((d00*(1.0f-ty) + d10*ty)*(1.0f-tz) + (d01*(1.0f-ty) + d11*ty)*tz)*g.inv_dx;
  float gly = (dc0*(1.0f-tz) + dc1*tz)*g.inv_dy;
  float glz = (c1 - c0)*g.inv_dz;
  if (glx*glx + gly*gly + glz*glz > 1e-8f) out_n = norm3(bp.ex*glx + bp.ey*gly + bp.ez*glz);
  else { Vec3 rad = bp.ex*lx + bp.ez*lz; out_n = (dot3(rad, rad) > 1e-8f) ? norm3(rad) : bp.ez; }
}

inline float pt_tri_dist2(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
  Vec3 ab = b - a, ac = c - a, ap = p - a;
  float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0 && d2 <= 0) return dot3(ap, ap);
  Vec3 bp = p - b; float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0 && d4 <= d3) return dot3(bp, bp);
  float vc = d1*d4 - d3*d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { float v = d1 / (d1 - d3); Vec3 q = a + ab*v; Vec3 dq = p - q; return dot3(dq, dq); }
  Vec3 cp = p - c; float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0 && d5 <= d6) return dot3(cp, cp);
  float vb = d5*d2 - d1*d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { float w = d2 / (d2 - d6); Vec3 q = a + ac*w; Vec3 dq = p - q; return dot3(dq, dq); }
  float va = d3*d6 - d5*d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) { float w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); Vec3 q = b + (c - b)*w; Vec3 dq = p - q; return dot3(dq, dq); }
  float denom = 1.0f / (va + vb + vc);
  float v = vb * denom, w = vc * denom;
  Vec3 q = a + ab*v + ac*w; Vec3 dq = p - q; return dot3(dq, dq);
}

struct OracleHit {
  int tri_id = -1;
  float dist_m = 1.0f, signed_dot = 1.0f;
  Vec3 local_pos{}, normal{};
  std::string verdict = "EXTERIOR_CLEAR";
};
inline OracleHit eval_oracle_exact(const BoneOracle& bo, const BonePose& bp, const Vec3& wp) noexcept {
  Vec3 r = wp - bp.a;
  Vec3 lp{dot3(r, bp.ex), dot3(r, bp.ey), dot3(r, bp.ez)};
  float best_d2 = 1e9f; int best_ti = -1; float best_sd = 1.0f; Vec3 best_n{0,1,0};
  for (size_t i = 0; i < bo.tris.size(); ++i) {
    const auto& t = bo.tris[i];
    float d2 = pt_tri_dist2(lp, t.v0, t.v1, t.v2);
    if (d2 < best_d2) { best_d2 = d2; best_ti = static_cast<int>(i); best_sd = dot3(lp - t.v0, t.n); best_n = t.n; }
  }
  OracleHit h; h.tri_id = best_ti; h.dist_m = std::sqrt(best_d2); h.signed_dot = best_sd; h.local_pos = lp; h.normal = best_n;
  if (best_sd < 0.0f) h.verdict = (h.dist_m <= kShellSupportM) ? "SHELL_PENETRATION" : "UNKNOWN_GEOMETRIC_INTERIOR";
  else if (h.dist_m < kShellThickM) h.verdict = "SHELL_PENETRATION";
  else h.verdict = "EXTERIOR_CLEAR";
  return h;
}

void eval_motion_pose(const std::vector<BoneSdf>& sdfs, int motion_id, float t, std::vector<BonePose>& out, float amp_scale = 1.0f) {
  float torso_pitch = 0, torso_yaw = 0, torso_roll = 0, head_yaw = 0, head_pitch = 0;
  float l_sh_z = -1.15f, l_sh_y = 0.15f, l_el_y = 0.25f, r_sh_z = 1.15f, r_sh_y = -0.15f, r_el_y = -0.25f;
  float l_hip_x = 0, r_hip_x = 0, l_knee_x = 0, r_knee_x = 0;
  Vec3 hip_shift{0, 0, 0};
  const float w1 = kTwoPi * 1.1f * amp_scale, w2 = kTwoPi * 2.2f * amp_scale;
  switch (motion_id % 6) {
    case 0: { float s = 0.5f - 0.5f*std::cos(w1*t); r_sh_z = lerpf(1.10f,-0.78f,s); r_sh_y = lerpf(-0.15f,-0.55f,s); r_el_y = lerpf(-0.25f,-1.75f,s); head_yaw = 0.28f*std::sin(w1*t); head_pitch = 0.18f*s; torso_roll = -0.10f*s; break; }
    case 1: { float sw = std::sin(w2*t); l_sh_z = -1.05f+0.25f*std::abs(sw); r_sh_z = 1.05f-0.25f*std::abs(sw); l_sh_y = 0.95f*sw; r_sh_y = -0.95f*sw; l_el_y = 0.45f+0.35f*std::max(0.0f,sw); r_el_y = -0.45f-0.35f*std::max(0.0f,-sw); torso_yaw = 0.32f*sw; hip_shift = {0,-0.025f*std::abs(sw),0}; break; }
    case 2: { float s = 0.5f - 0.5f*std::cos(w1*t); l_sh_z = lerpf(-1.05f,-0.55f,s); r_sh_z = lerpf(1.05f,0.55f,s); l_sh_y = lerpf(-0.45f,1.15f,s); r_sh_y = lerpf(0.45f,-1.15f,s); l_el_y = lerpf(0.15f,1.55f,s); r_el_y = lerpf(-0.15f,-1.55f,s); torso_pitch = 0.12f*s; break; }
    case 3: { float tr = std::sin(w2*t*0.85f); torso_yaw = 1.15f*tr; head_yaw = 0.45f*tr; l_sh_z = -0.95f; r_sh_z = 0.95f; l_sh_y = 0.40f*tr; r_sh_y = 0.40f*tr; l_hip_x = 0.25f*tr; r_hip_x = -0.25f*tr; break; }
    case 4: { float s = 0.5f - 0.5f*std::cos(w1*t); torso_pitch = 0.78f*s; head_pitch = 0.25f*s; l_sh_z = lerpf(-1.10f,-0.85f,s); r_sh_z = lerpf(1.10f,0.85f,s); l_sh_y = 0.55f*s; r_sh_y = -0.55f*s; hip_shift = {0,-0.06f*s,-0.05f*s}; l_hip_x = -0.25f*s; r_hip_x = -0.25f*s; l_knee_x = 0.35f*s; r_knee_x = 0.35f*s; break; }
    default: { float sw = std::sin(w2*t), s = 0.5f - 0.5f*std::cos(w1*t); torso_yaw = 0.90f*sw; torso_pitch = 0.45f*s; torso_roll = 0.18f*std::cos(w1*t); head_yaw = 0.42f*std::cos(w2*t); head_pitch = 0.22f*s; l_sh_z = lerpf(-1.05f,-0.40f,s); r_sh_z = lerpf(1.05f,-0.55f,s); l_sh_y = 0.95f*sw; r_sh_y = -0.95f*sw; l_el_y = 0.40f+1.05f*s; r_el_y = -0.40f-1.15f*s; l_hip_x = 0.45f*sw; r_hip_x = -0.45f*sw; l_knee_x = std::max(0.0f,0.65f*sw); r_knee_x = std::max(0.0f,-0.65f*sw); hip_shift = {0.06f*sw,-0.04f*s,0.03f*std::cos(w1*t)}; break; }
  }
  auto xf_t = [&](const Vec3& v) { return rotY(rotZ(rotX(v, torso_pitch), torso_roll), torso_yaw); };
  auto xf_h = [&](const Vec3& v) { return xf_t(rotY(rotX(v, head_pitch), head_yaw)); };
  auto xf_la = [&](const Vec3& v) { return xf_t(rotY(rotZ(v, l_sh_z), l_sh_y)); };
  auto xf_lf = [&](const Vec3& v) { return xf_la(rotY(v, l_el_y)); };
  auto xf_ra = [&](const Vec3& v) { return xf_t(rotY(rotZ(v, r_sh_z), r_sh_y)); };
  auto xf_rf = [&](const Vec3& v) { return xf_ra(rotY(v, r_el_y)); };
  Vec3 hip_a = sdfs[0].rest_a + hip_shift;
  auto set_b = [&](int i, const Vec3& a, auto fn) {
    out[i].a = a; out[i].ex = norm3(fn(sdfs[i].rest_ex)); out[i].ey = norm3(fn(sdfs[i].rest_ey)); out[i].ez = norm3(fn(sdfs[i].rest_ez));
    out[i].b = a + out[i].ey * sdfs[i].len; out[i].r_broad = sdfs[i].r_broad; out[i].r_exact_max = sdfs[i].r_exact_max;
  };
  set_b(0, hip_a, [&](const Vec3& v) { return rotY(v, torso_yaw*0.4f); });
  set_b(1, hip_a + rotY(sdfs[1].rest_a - sdfs[0].rest_a, torso_yaw*0.4f), xf_t);
  set_b(2, out[1].a + xf_t(sdfs[2].rest_a - sdfs[1].rest_a), xf_h);
  set_b(3, out[1].a + xf_t(sdfs[3].rest_a - sdfs[1].rest_a), xf_la);
  set_b(4, out[3].a + xf_la(sdfs[4].rest_a - sdfs[3].rest_a), xf_lf);
  set_b(5, out[1].a + xf_t(sdfs[5].rest_a - sdfs[1].rest_a), xf_ra);
  set_b(6, out[5].a + xf_ra(sdfs[6].rest_a - sdfs[5].rest_a), xf_rf);
  set_b(7, hip_a + rotY(sdfs[7].rest_a - sdfs[0].rest_a, torso_yaw*0.4f), [&](const Vec3& v) { return rotY(rotX(v, l_hip_x), torso_yaw*0.4f); });
  set_b(8, hip_a + rotY(sdfs[8].rest_a - sdfs[0].rest_a, torso_yaw*0.4f), [&](const Vec3& v) { return rotY(rotX(v, r_hip_x), torso_yaw*0.4f); });
  set_b(9, out[7].b, [&](const Vec3& v) { return rotY(rotX(v, l_hip_x + l_knee_x), torso_yaw*0.4f); });
  set_b(10, out[8].b, [&](const Vec3& v) { return rotY(rotX(v, r_hip_x + r_knee_x), torso_yaw*0.4f); });
}

class ExactCorePool {
 public:
  explicit ExactCorePool(int n_threads) : n_(n_threads), stop_(false), gen_(0), done_(0) {
    for (int t = 1; t < n_; ++t) {
      workers_.emplace_back([this, t]() {
        uint64_t my_gen = 0;
        for (;;) {
          gen_.wait(my_gen, std::memory_order_acquire);
          my_gen = gen_.load(std::memory_order_acquire);
          if (stop_.load(std::memory_order_relaxed)) return;
          fn_(t);
          if (done_.fetch_add(1, std::memory_order_release) + 1 == n_ - 1) done_.notify_one();
        }
      });
    }
  }
  ~ExactCorePool() {
    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release); gen_.notify_all();
    for (auto& w : workers_) if (w.joinable()) w.join();
  }
  void run(std::function<void(int)> f) {
    fn_ = std::move(f); done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_release); gen_.notify_all();
    fn_(0);
    while (true) { int d = done_.load(std::memory_order_acquire); if (d >= n_ - 1) break; done_.wait(d, std::memory_order_acquire); }
  }
 private:
  int n_; std::atomic<bool> stop_; std::atomic<uint64_t> gen_; std::atomic<int> done_;
  std::function<void(int)> fn_; std::vector<std::thread> workers_;
};

enum CollisionMode { CM_NO_COLLIDER = 0, CM_AUTO_CAPSULE = 1, CM_ATG_SDF = 2 };

struct GeoFinding {
  std::string finding_id, scenario_id, joint_region, semantic_class, oracle_verdict;
  int motion_id = 0, frame_id = 0, node_id = 0, bone_id = 0, tri_id = -1;
  float pen_mm = 0, residual_mm = 0;
  Vec3 local_pos{}, world_pos{}, normal{};
};

struct AvatarState {
  int id = 0, motion_id = 0; float phase = 0;
  std::vector<Vec3> pos, vel; std::vector<float> prev_pen;
  std::vector<BonePose> prev_bones, cur_bones;
  float max_pen_m = 0.0f;
  int worst_node = -1, worst_bone = -1;
  uint32_t unres_count = 0;

  void init(int i, float ph, int mid, const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes) {
    id = i; phase = ph; motion_id = mid; max_pen_m = 0; unres_count = 0;
    cur_bones.resize(sdfs.size()); prev_bones.resize(sdfs.size());
    eval_motion_pose(sdfs, mid, ph, cur_bones); prev_bones = cur_bones;
    pos.resize(nodes.size()); vel.assign(nodes.size(), {0,0,0}); prev_pen.assign(nodes.size(), 0.0f);
    for (size_t s = 0; s < nodes.size(); ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      pos[s] = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z + nd.rest_off;
    }
  }

  void step(const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes, float t,
            CollisionMode cm = CM_ATG_SDF, float amp_scale = 1.0f, bool v047_clamp = true) {
    prev_bones = cur_bones;
    eval_motion_pose(sdfs, motion_id, t + phase + kDt, cur_bones, amp_scale);
    for (size_t b = 0; b < cur_bones.size(); ++b) {
      cur_bones[b].va = (cur_bones[b].a - prev_bones[b].a) * (1.0f / kDt);
      cur_bones[b].vb = (cur_bones[b].b - prev_bones[b].b) * (1.0f / kDt);
    }
    const float target_t = kShellThickM + 0.004f;
    static const int kCoreFirst[11] = {0, 1, 2, 7, 8, 9, 10, 3, 5, 4, 6};
    uint32_t un_c = 0; float mp = 0.0f; int wn = -1, wb = -1;

    for (size_t s = 0; s < nodes.size(); ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      Vec3 anch = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z;
      Vec3 parent_p = (nd.parent_slot >= 0) ? pos[nd.parent_slot] : anch;
      Vec3 ac = (parent_p + nd.rest_off - pos[s]) * (nd.stiffness * 65.0f) + Vec3{0.0f, -9.81f * nd.gravity, 0.0f};
      vel[s] = (vel[s] + ac * kDt) * std::exp(-std::clamp(nd.drag * 5.0f, 0.3f, 8.0f) * kDt);
      pos[s] = pos[s] + vel[s] * kDt;
      Vec3 d = pos[s] - parent_p; float dl = len3(d);
      if (dl > 1e-6f) pos[s] = parent_p + d * (nd.rest_len / dl);

      if (cm == CM_NO_COLLIDER) {
        // Still measure true SDF penetration for fair before/after telemetry!
        float max_p = 0.0f;
        for (int b = 0; b < 11; ++b) {
          if (!(nd.col_mask & (1u << b))) continue;
          float phi = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cur_bones[b], pos[s], phi, nn);
          float pen = target_t - phi;
          if (pen > max_p) { max_p = pen; if (pen > mp) { mp = pen; wn = static_cast<int>(s); wb = b; } }
        }
        if (max_p > 0.002f) un_c++;
        continue;
      }

      if (cm == CM_AUTO_CAPSULE) {
        float max_p = 0.0f;
        for (int b = 0; b < 11; ++b) {
          if (!(nd.col_mask & (1u << b))) continue;
          const auto& cb = cur_bones[b];
          Vec3 ab = cb.b - cb.a; float u = std::clamp(dot3(pos[s] - cb.a, ab) / std::max(dot3(ab, ab), 1e-6f), 0.0f, 1.0f);
          Vec3 c = cb.a + ab * u; Vec3 rv = pos[s] - c; float rl = len3(rv);
          float rad = cb.r_broad + target_t;
          if (rl < rad && rl > 1e-6f) pos[s] = c + rv * (rad / rl);
          float phi = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cb, pos[s], phi, nn);
          float pen = target_t - phi;
          if (pen > max_p) { max_p = pen; if (pen > mp) { mp = pen; wn = static_cast<int>(s); wb = b; } }
        }
        if (max_p > 0.002f) un_c++;
        continue;
      }

      bool is_root = (nd.parent_slot == -1);
      uint32_t active_mask = 0; int node_max_risk = 0, cand_count = 0;
      for (int bi = 0; bi < 11; ++bi) {
        int b = kCoreFirst[bi]; if (!(nd.col_mask & (1u << b))) continue;
        const auto& cb = cur_bones[b];
        Vec3 rl = pos[s] - cb.a; Vec3 ab = cb.b - cb.a;
        float u = std::clamp(dot3(rl, ab) / std::max(dot3(ab, ab), 1e-6f), 0.0f, 1.0f);
        Vec3 rv = pos[s] - (cb.a + ab * u);
        float r_dist2 = dot3(rv, rv);
        float st = len3(vel[s] - (cb.va*(1.0f - u) + cb.vb*u)) * kDt;
        float ly = dot3(rl, cb.ey), lx = dot3(rl, cb.ex), lz = dot3(rl, cb.ez);
        float rex = cb.r_exact_max + target_t + kSdf16ErrBoundM + st + 0.020f;
        bool oy = (ly < sdfs[b].y_exact_lo - 0.030f - st) || (ly > sdfs[b].y_exact_hi + 0.030f + st);
        if ((oy || (lx*lx + lz*lz > rex*rex)) && prev_pen[s] <= 0.0f) continue;
        active_mask |= (1u << b); cand_count++;
        float hl = cb.r_broad + target_t + kSdf16ErrBoundM + 0.004f;
        if (r_dist2 <= hl*hl || st > 0.018f || prev_pen[s] > 0.001f) node_max_risk = 2;
        else node_max_risk = std::max(node_max_risk, 1);
      }
      if (active_mask == 0) { prev_pen[s] = 0.0f; continue; }

      int it_budget = (node_max_risk >= 2 || cand_count >= 2) ? (v047_clamp ? 6 : 4) : 2;
      float max_res = 0.0f; int local_wb = -1; uint32_t ichk = 0, imask = 0;
      for (int it = 0; it < it_budget; ++it) {
        max_res = 0.0f;
        for (int bi = 0; bi < 11; ++bi) {
          int b = kCoreFirst[bi]; if (!(active_mask & (1u << b))) continue;
          const auto& cb = cur_bones[b];
          float phi = 0; Vec3 n{0,1,0};
          sample_sdf_16_safe(sdfs[b], cb, pos[s], phi, n);
          float pen = target_t - phi;
          if (pen > 0.0f) {
            if (pen > max_res) { max_res = pen; local_wb = b; }
            if (!(ichk & (1u << b))) {
              ichk |= (1u << b);
              if (is_root && b == nd.anchor_bone) imask |= (1u << b);
              else if (pen > 0.002f) {
                float pp = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cb, parent_p, pp, nn);
                if (pp + nd.rest_len < target_t - 0.002f) imask |= (1u << b);
              }
            }
            bool is_infeas = (imask & (1u << b)) != 0;
            float proj_cap = (v047_clamp && !is_infeas && pen > 0.020f) ? 0.045f : kMaxProjStepM;
            float spen = is_infeas ? std::min(pen * 0.96f, kMaxProjStepM) : std::min(pen, proj_cap);
            pos[s] = pos[s] + n * spen;
            Vec3 ab = cb.b - cb.a; float u = std::clamp(dot3(pos[s] - cb.a, ab) / std::max(dot3(ab, ab), 1e-6f), 0.0f, 1.0f);
            Vec3 vrel = vel[s] - (cb.va*(1.0f - u) + cb.vb*u);
            float vn = dot3(vrel, n);
            if (vn < 0.0f) {
              Vec3 vt = vrel - n*vn; float vtl = len3(vt);
              float jt = std::min(kMuT*(-vn), vtl);
              vel[s] = vel[s] - n*vn - ((vtl > 1e-6f) ? vt*(jt / vtl) : Vec3{0,0,0});
            }
          }
        }
        if (it + 1 < it_budget) {
          Vec3 d2 = pos[s] - parent_p; float dl2 = len3(d2);
          if (dl2 > 1e-6f) pos[s] = parent_p + d2 * (nd.rest_len / dl2);
          if (max_res < 1e-4f && it >= 1) break;
        }
      }
      prev_pen[s] = max_res;
      if (max_res > mp) { mp = max_res; wn = static_cast<int>(s); wb = local_wb; }
      if (max_res > 0.002f) un_c++;
    }
    max_pen_m = mp; worst_node = wn; worst_bone = wb; unres_count = un_c;
  }
};

bool load_assets(std::vector<BoneSdf>& sdfs, std::vector<SpringNode>& nodes, std::vector<BoneOracle>& oracles) {
  std::ifstream fsdf("./bench/v036_penetration_correction/out/deltamon_v12_body_semantic_sdf_v036.bin", std::ios::binary);
  if (!fsdf) return false;
  char magic[8]; uint32_t nb = 0, nn = 0; float bms = 0, bkb = 0;
  fsdf.read(magic, 8); fsdf.read(reinterpret_cast<char*>(&nb), 4); fsdf.read(reinterpret_cast<char*>(&nn), 4);
  fsdf.read(reinterpret_cast<char*>(&bms), 4); fsdf.read(reinterpret_cast<char*>(&bkb), 4);
  sdfs.resize(nb);
  for (uint32_t b = 0; b < nb; ++b) {
    fsdf.read(reinterpret_cast<char*>(&sdfs[b].gltf_node), 4);
    fsdf.read(reinterpret_cast<char*>(&sdfs[b].rest_a), 12); fsdf.read(reinterpret_cast<char*>(&sdfs[b].rest_b), 12);
    fsdf.read(reinterpret_cast<char*>(&sdfs[b].rest_ex), 12); fsdf.read(reinterpret_cast<char*>(&sdfs[b].rest_ey), 12); fsdf.read(reinterpret_cast<char*>(&sdfs[b].rest_ez), 12);
    fsdf.read(reinterpret_cast<char*>(&sdfs[b].len), 4);
    fsdf.read(reinterpret_cast<char*>(&sdfs[b].min_x), 4); fsdf.read(reinterpret_cast<char*>(&sdfs[b].min_y), 4); fsdf.read(reinterpret_cast<char*>(&sdfs[b].min_z), 4);
    fsdf.read(reinterpret_cast<char*>(&sdfs[b].inv_dx), 4); fsdf.read(reinterpret_cast<char*>(&sdfs[b].inv_dy), 4); fsdf.read(reinterpret_cast<char*>(&sdfs[b].inv_dz), 4);
    fsdf.read(reinterpret_cast<char*>(&sdfs[b].r_broad), 4);
    sdfs[b].max_x = sdfs[b].min_x + 15.0f/sdfs[b].inv_dx; sdfs[b].max_y = sdfs[b].min_y + 15.0f/sdfs[b].inv_dy; sdfs[b].max_z = sdfs[b].min_z + 15.0f/sdfs[b].inv_dz;
    fsdf.read(reinterpret_cast<char*>(sdfs[b].data), sizeof(sdfs[b].data));
  }
  nodes.resize(nn);
  for (uint32_t i = 0; i < nn; ++i) {
    int32_t m = 0;
    fsdf.read(reinterpret_cast<char*>(&nodes[i].slot), 4); fsdf.read(reinterpret_cast<char*>(&nodes[i].gltf_node), 4);
    fsdf.read(reinterpret_cast<char*>(&nodes[i].parent_slot), 4); fsdf.read(reinterpret_cast<char*>(&nodes[i].anchor_bone), 4);
    fsdf.read(reinterpret_cast<char*>(&m), 4); nodes[i].col_mask = static_cast<uint32_t>(m);
    fsdf.read(reinterpret_cast<char*>(&nodes[i].anchor_local), 12); fsdf.read(reinterpret_cast<char*>(&nodes[i].rest_off), 12);
    fsdf.read(reinterpret_cast<char*>(&nodes[i].rest_len), 4); fsdf.read(reinterpret_cast<char*>(&nodes[i].stiffness), 4);
    fsdf.read(reinterpret_cast<char*>(&nodes[i].drag), 4); fsdf.read(reinterpret_cast<char*>(&nodes[i].gravity), 4);
    fsdf.read(reinterpret_cast<char*>(&nodes[i].hit_r), 4);
  }
  std::ifstream fora("./bench/v037_slam_grade/out/deltamon_v12_independent_oracle_tris.bin", std::ios::binary);
  if (!fora) return false;
  char omagic[8]; uint32_t onb = 0; fora.read(omagic, 8); fora.read(reinterpret_cast<char*>(&onb), 4);
  oracles.resize(onb);
  for (uint32_t b = 0; b < onb; ++b) {
    uint32_t nt = 0; fora.read(reinterpret_cast<char*>(&nt), 4);
    fora.read(reinterpret_cast<char*>(&oracles[b].y_lo), 4); fora.read(reinterpret_cast<char*>(&oracles[b].y_hi), 4);
    oracles[b].tris.resize(nt); fora.read(reinterpret_cast<char*>(oracles[b].tris.data()), static_cast<std::streamsize>(nt * sizeof(OracleTri)));
    float rmax = sdfs[b].r_broad;
    for (const auto& t : oracles[b].tris) rmax = std::max({rmax, std::hypot(t.v0.x, t.v0.z), std::hypot(t.v1.x, t.v1.z), std::hypot(t.v2.x, t.v2.z)});
    sdfs[b].r_exact_max = rmax; sdfs[b].y_exact_lo = oracles[b].y_lo; sdfs[b].y_exact_hi = oracles[b].y_hi;
  }
  return true;
}

} // namespace

int main() {
  const std::string out_dir = "./bench/v049_closure_public_evidence/raw_dumps";
  std::filesystem::create_directories(out_dir);

  std::vector<BoneSdf> sdfs; std::vector<SpringNode> nodes; std::vector<BoneOracle> oracles;
  if (!load_assets(sdfs, nodes, oracles)) { std::cerr << "FATAL: asset load failed\n"; return 1; }
  ExactCorePool pool(8);

  // ==========================================================================
  // 1. Exact Triangle-Level Residual Geometry Findings (T01)
  // ==========================================================================
  const char* kScen[7] = {"HAIR_ROOT_CONTACT_BURST","NECK_JOINT_CONTACT_BURST","SHOULDER_AXILLA_CONTACT_BURST",
                          "MULTI_BONE_CONTACT_CONFLICT","OPPOSING_NORMAL_CONSTRAINTS","HIGH_VELOCITY_THIN_SHELL","UNKNOWN_INTERIOR_BURST"};
  float kAmp[7] = {1.5f, 1.6f, 1.8f, 2.0f, 2.2f, 2.5f, 2.0f};
  std::vector<GeoFinding> findings;

  auto record_peak = [&](const std::string& fid, int sc_idx, const std::string& reg) {
    AvatarState av; av.init(sc_idx, 0.0f, sc_idx % 6, sdfs, nodes);
    float best_p = 0; int best_f = 0, best_n = 0, best_b = 0;
    Vec3 best_wp{}; BonePose best_bp{};
    for (int f = 0; f < 60; ++f) {
      av.step(sdfs, nodes, f * kDt, CM_ATG_SDF, kAmp[sc_idx], true);
      if (av.max_pen_m > best_p && av.worst_node >= 0 && av.worst_bone >= 0) {
        best_p = av.max_pen_m; best_f = f; best_n = av.worst_node; best_b = av.worst_bone;
        best_wp = av.pos[best_n]; best_bp = av.cur_bones[best_b];
      }
    }
    OracleHit oh = eval_oracle_exact(oracles[best_b], best_bp, best_wp);
    bool is_root_ov = (nodes[best_n].parent_slot == -1 && best_b == nodes[best_n].anchor_bone);
    std::string cls = is_root_ov ? "ALLOWED_STRUCTURAL_OVERLAP"
                      : (oh.verdict == "UNKNOWN_GEOMETRIC_INTERIOR" ? "GEOMETRY_UNCERTAINTY" : "CONTINUOUS_COLLISION_LIMITATION");
    findings.push_back({fid, kScen[sc_idx], reg, cls, oh.verdict, sc_idx % 6, best_f, best_n, best_b, oh.tri_id,
                        best_p * 1000.0f, best_p * 1000.0f, oh.local_pos, best_wp, oh.normal});
  };
  record_peak("ATG-GEO-001", 1, "NECK_JOINT");
  record_peak("ATG-GEO-002", 5, "HIGH_VELOCITY_THIN_SHELL");
  record_peak("ATG-GEO-003", 4, "OPPOSING_NORMAL_JOINT_INTERFACE");
  record_peak("ATG-GEO-004", 2, "SHOULDER_AXILLA");
  record_peak("ATG-GEO-005", 0, "HAIR_ROOT");

  // ==========================================================================
  // 2. Real-Physics Multi-Avatar Dance Dumps (250, 400, 500 Avatars x 180f = 3.0s @ 60fps)
  // ==========================================================================
  auto dump_dance = [&](int n_av, const std::string& fname) {
    const int n_frames = 180;
    std::vector<AvatarState> crowd(n_av);
    for (int i = 0; i < n_av; ++i) crowd[i].init(i, i * 0.037f, i % 6, sdfs, nodes);
    std::ofstream bf(out_dir + "/" + fname, std::ios::binary);
    uint32_t hdr[3] = {static_cast<uint32_t>(n_av), static_cast<uint32_t>(n_frames), 11};
    bf.write(reinterpret_cast<char*>(hdr), 12);
    std::vector<double> sms(n_frames);
    int exc = 0;
    for (int f = 0; f < n_frames; ++f) {
      float t = f * kDt; std::atomic<int> nxt{0};
      double t0 = now_ns();
      pool.run([&, t](int) {
        for (;;) { int k0 = nxt.fetch_add(8, std::memory_order_relaxed); if (k0 >= n_av) break;
          int k1 = std::min(n_av, k0 + 8); for (int k = k0; k < k1; ++k) crowd[k].step(sdfs, nodes, t, CM_ATG_SDF, 1.0f, true); }
      });
      double ms = (now_ns() - t0) * 1e-6;
      sms[f] = ms; if (ms > kBudgetMs) exc++;
      float fms = static_cast<float>(ms);
      bf.write(reinterpret_cast<char*>(&fms), 4);
      // Dump real hip + head + l/r hand + 4 representative SpringBone tips per avatar (8 Vec3 = 96B/av/frame)
      for (int i = 0; i < n_av; ++i) {
        Vec3 pts[8] = {
          crowd[i].cur_bones[0].a, crowd[i].cur_bones[2].b, crowd[i].cur_bones[4].b, crowd[i].cur_bones[6].b,
          crowd[i].pos[2], crowd[i].pos[25], crowd[i].pos[75], crowd[i].pos[130]
        };
        bf.write(reinterpret_cast<char*>(pts), sizeof(pts));
      }
      g_dce_sink += crowd[f % n_av].pos[0].y;
    }
    double avg = std::accumulate(sms.begin(), sms.end(), 0.0) / n_frames;
    double p99 = pct_val(sms, 0.99);
    std::cout << "DANCE_DUMP " << fname << " av=" << n_av << " f=" << n_frames << std::fixed << std::setprecision(3)
              << " avg=" << avg << "ms p99=" << p99 << "ms exc=" << (100.0*exc/n_frames) << "%\n";
    return std::array<double, 3>{avg, p99, static_cast<double>(exc) / n_frames};
  };
  auto d250 = dump_dance(250, "dance_250.bin");
  auto d400 = dump_dance(400, "dance_400.bin");
  auto d500 = dump_dance(500, "dance_500.bin");

  // ==========================================================================
  // 3. Synchronized Before/After Collision Comparison Dumps (180f = 3.0s @ 60fps)
  // ==========================================================================
  struct CmpStats { double left_avg_pen_mm, right_avg_pen_mm, left_max_pen_mm, right_max_pen_mm; };
  auto dump_compare = [&](const std::string& fname, int motion_id, float amp, CollisionMode left_m, CollisionMode right_m) -> CmpStats {
    const int n_frames = 180;
    AvatarState avL, avR;
    avL.init(0, 0.0f, motion_id, sdfs, nodes);
    avR.init(0, 0.0f, motion_id, sdfs, nodes);
    std::ofstream bf(out_dir + "/" + fname, std::ios::binary);
    uint32_t hdr[3] = {static_cast<uint32_t>(n_frames), 11, static_cast<uint32_t>(nodes.size())};
    bf.write(reinterpret_cast<char*>(hdr), 12);
    double sumL = 0, sumR = 0, maxL = 0, maxR = 0;
    for (int f = 0; f < n_frames; ++f) {
      float t = f * kDt;
      avL.step(sdfs, nodes, t, left_m, amp, true);
      avR.step(sdfs, nodes, t, right_m, amp, true);
      float pl = avL.max_pen_m * 1000.0f, pr = avR.max_pen_m * 1000.0f;
      sumL += pl; sumR += pr; maxL = std::max<double>(maxL, pl); maxR = std::max<double>(maxR, pr);
      float meta[4] = {pl, pr, static_cast<float>(avL.unres_count), static_cast<float>(avR.unres_count)};
      bf.write(reinterpret_cast<char*>(meta), 16);
      for (int b = 0; b < 11; ++b) {
        Vec3 ab[2] = {avR.cur_bones[b].a, avR.cur_bones[b].b};
        bf.write(reinterpret_cast<char*>(ab), sizeof(ab));
      }
      bf.write(reinterpret_cast<const char*>(avL.pos.data()), static_cast<std::streamsize>(nodes.size() * sizeof(Vec3)));
      bf.write(reinterpret_cast<const char*>(avR.pos.data()), static_cast<std::streamsize>(nodes.size() * sizeof(Vec3)));
    }
    std::cout << "COMPARE_DUMP " << fname << std::fixed << std::setprecision(2)
              << " | L_max=" << maxL << "mm -> R_max=" << maxR << "mm | L_avg=" << (sumL/n_frames) << "mm -> R_avg=" << (sumR/n_frames) << "mm\n";
    return {sumL / n_frames, sumR / n_frames, maxL, maxR};
  };
  auto c_main = dump_compare("compare_main.bin", 5, 1.0f, CM_NO_COLLIDER, CM_ATG_SDF);
  auto c_joint = dump_compare("compare_joint.bin", 1, 1.6f, CM_AUTO_CAPSULE, CM_ATG_SDF);
  auto c_thin = dump_compare("compare_thin_shell.bin", 5, 2.5f, CM_NO_COLLIDER, CM_ATG_SDF);

  // Save metadata JSON for Python video renderer & evidence sealer
  std::ofstream jf(out_dir + "/v049_sim_metadata.json");
  jf << std::fixed << std::setprecision(3) << "{\n  \"findings\": [\n";
  for (size_t i = 0; i < findings.size(); ++i) {
    const auto& x = findings[i];
    jf << "    {\"finding_id\": \"" << x.finding_id << "\", \"scenario_id\": \"" << x.scenario_id
       << "\", \"joint_region\": \"" << x.joint_region << "\", \"motion_id\": " << x.motion_id
       << ", \"frame_id\": " << x.frame_id << ", \"timestamp\": " << (x.frame_id * kDt)
       << ", \"node_id\": " << x.node_id << ", \"bone_id\": " << x.bone_id << ", \"bone_name\": \"" << bone_name(x.bone_id)
       << "\", \"triangle_id\": " << x.tri_id << ", \"penetration_depth_mm\": " << x.pen_mm
       << ", \"local_position\": [" << x.local_pos.x << "," << x.local_pos.y << "," << x.local_pos.z << "]"
       << ", \"world_position\": [" << x.world_pos.x << "," << x.world_pos.y << "," << x.world_pos.z << "]"
       << ", \"surface_normal\": [" << x.normal.x << "," << x.normal.y << "," << x.normal.z << "]"
       << ", \"semantic_contact_class\": \"" << x.semantic_class << "\", \"oracle_verdict\": \"" << x.oracle_verdict << "\"}"
       << (i + 1 < findings.size() ? "," : "") << "\n";
  }
  jf << "  ],\n  \"dance\": {\n"
     << "    \"250\": {\"avg_ms\": " << d250[0] << ", \"p99_ms\": " << d250[1] << ", \"exc_ratio\": " << d250[2] << ", \"frames\": 180},\n"
     << "    \"400\": {\"avg_ms\": " << d400[0] << ", \"p99_ms\": " << d400[1] << ", \"exc_ratio\": " << d400[2] << ", \"frames\": 180},\n"
     << "    \"500\": {\"avg_ms\": " << d500[0] << ", \"p99_ms\": " << d500[1] << ", \"exc_ratio\": " << d500[2] << ", \"frames\": 180}\n"
     << "  },\n  \"compare\": {\n"
     << "    \"main\": {\"left_mode\": \"NO_COLLIDER\", \"right_mode\": \"ATG_CORRECTED_ADAPTIVE_SDF\", \"left_avg_mm\": " << c_main.left_avg_pen_mm << ", \"right_avg_mm\": " << c_main.right_avg_pen_mm << ", \"left_max_mm\": " << c_main.left_max_pen_mm << ", \"right_max_mm\": " << c_main.right_max_pen_mm << "},\n"
     << "    \"joint\": {\"left_mode\": \"AUTO_CAPSULE\", \"right_mode\": \"ATG_CORRECTED_ADAPTIVE_SDF\", \"left_avg_mm\": " << c_joint.left_avg_pen_mm << ", \"right_avg_mm\": " << c_joint.right_avg_pen_mm << ", \"left_max_mm\": " << c_joint.left_max_pen_mm << ", \"right_max_mm\": " << c_joint.right_max_pen_mm << "},\n"
     << "    \"thin_shell\": {\"left_mode\": \"NO_COLLIDER\", \"right_mode\": \"ATG_CORRECTED_ADAPTIVE_SDF\", \"left_avg_mm\": " << c_thin.left_avg_pen_mm << ", \"right_avg_mm\": " << c_thin.right_avg_pen_mm << ", \"left_max_mm\": " << c_thin.left_max_pen_mm << ", \"right_max_mm\": " << c_thin.right_max_pen_mm << "}\n"
     << "  }\n}\n";
  return 0;
}
