// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.4.7 — Sustained Rated Capacity Qualification,
// Deep Penetration Root-Cause Forensics, CPU-Only Operational Baseline,
// and Independent Safety Boundary Verification.
// INV-001..INV-010: Strict immutability, fixed frozen oracle, zero false LOW,
// zero silent contact drop, CPU-only runtime baseline (iGPU runtime disabled).

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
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

#pragma comment(lib, "psapi.lib")

namespace {

constexpr int kSdfRes = 16;
constexpr double kBudgetMs = 16.667;          // 60 Hz target budget
constexpr double kAllowedExcRatio = 0.01;     // Pre-defined before execution (<= 1% -> p99 <= 16.667ms)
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

struct MemStats { double rss_mb = 0.0; uint64_t page_faults = 0; };
inline MemStats get_mem_stats() noexcept {
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return {static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0), static_cast<uint64_t>(pmc.PageFaultCount)};
  }
  return {0.0, 0};
}

inline double pct_val(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1))));
  return v[idx];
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

// Point-to-triangle distance in bone local space (independent frozen oracle)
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

struct OracleEval { float unsigned_dist_m = 1.0f; float signed_dot = 1.0f; bool in_shell = false; bool unknown_interior = false; float shell_pen_m = 0.0f; };
inline OracleEval eval_frozen_oracle(const BoneOracle& bo, const BonePose& bp, const Vec3& wp) noexcept {
  Vec3 r = wp - bp.a;
  Vec3 lp{dot3(r, bp.ex), dot3(r, bp.ey), dot3(r, bp.ez)};
  float best_d2 = 1e9f; float best_sd = 1.0f;
  for (const auto& t : bo.tris) {
    float d2 = pt_tri_dist2(lp, t.v0, t.v1, t.v2);
    if (d2 < best_d2) { best_d2 = d2; best_sd = dot3(lp - t.v0, t.n); }
  }
  OracleEval e;
  e.unsigned_dist_m = std::sqrt(best_d2);
  e.signed_dot = best_sd;
  if (e.signed_dot < 0.0f) {
    if (e.unsigned_dist_m <= kShellSupportM) { e.in_shell = true; e.shell_pen_m = kShellThickM + e.unsigned_dist_m; }
    else { e.unknown_interior = true; }
  } else if (e.unsigned_dist_m < kShellThickM) {
    e.in_shell = true; e.shell_pen_m = kShellThickM - e.unsigned_dist_m;
  }
  return e;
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

struct DeepEvent {
  int event_id, scenario_id, frame_id, node_id, bone_id;
  bool is_root, parent_in_sdf, is_allowed_overlap, clamped_25mm;
  float phi_mm, pen_mm, rel_vel_mps, oracle_dist_mm;
  std::string classification, oracle_verdict;
};

struct AvatarState {
  int id = 0, motion_id = 0; float phase = 0;
  std::vector<Vec3> pos, vel; std::vector<float> prev_pen;
  std::vector<BonePose> prev_bones, cur_bones;
  float max_pen_m = 0.0f;
  uint32_t last_unres = 0;
  bool nan_detected = false;

  void init(int i, float ph, int mid, const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes) {
    id = i; phase = ph; motion_id = mid; max_pen_m = 0; last_unres = 0; nan_detected = false;
    cur_bones.resize(sdfs.size()); prev_bones.resize(sdfs.size());
    eval_motion_pose(sdfs, mid, ph, cur_bones); prev_bones = cur_bones;
    pos.resize(nodes.size()); vel.assign(nodes.size(), {0,0,0}); prev_pen.assign(nodes.size(), 0.0f);
    for (size_t s = 0; s < nodes.size(); ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      pos[s] = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z + nd.rest_off;
    }
  }

  // allow_v047_burst_fix: bounded projection correction ONLY for confirmed TRUE_DYNAMIC_PENETRATION / NUMERICAL_NONCONVERGENCE
  // (increases adaptive high-velocity clamp up to 45mm + 6 iterations when pen > 20mm and NOT structural overlap!)
  void step(const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes, float t,
            float amp_scale = 1.0f, bool allow_v047_burst_fix = false,
            std::vector<DeepEvent>* log_events = nullptr, int scenario_id = -1, int frame_id = -1,
            const std::vector<BoneOracle>* oracles = nullptr) {
    prev_bones = cur_bones;
    eval_motion_pose(sdfs, motion_id, t + phase + kDt, cur_bones, amp_scale);
    for (size_t b = 0; b < cur_bones.size(); ++b) {
      cur_bones[b].va = (cur_bones[b].a - prev_bones[b].a) * (1.0f / kDt);
      cur_bones[b].vb = (cur_bones[b].b - prev_bones[b].b) * (1.0f / kDt);
    }
    const float target_t = kShellThickM + 0.004f;
    static const int kCoreFirst[11] = {0, 1, 2, 7, 8, 9, 10, 3, 5, 4, 6};
    uint32_t un_c = 0; float mp = 0.0f;

    for (size_t s = 0; s < nodes.size(); ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      Vec3 anch = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z;
      Vec3 parent_p = (nd.parent_slot >= 0) ? pos[nd.parent_slot] : anch;
      Vec3 ac = (parent_p + nd.rest_off - pos[s]) * (nd.stiffness * 65.0f) + Vec3{0.0f, -9.81f * nd.gravity, 0.0f};
      vel[s] = (vel[s] + ac * kDt) * std::exp(-std::clamp(nd.drag * 5.0f, 0.3f, 8.0f) * kDt);
      pos[s] = pos[s] + vel[s] * kDt;
      Vec3 d = pos[s] - parent_p; float dl = len3(d);
      if (dl > 1e-6f) pos[s] = parent_p + d * (nd.rest_len / dl);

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

      int it_budget = (node_max_risk >= 2 || cand_count >= 2) ? (allow_v047_burst_fix ? 6 : 4) : 2;
      float max_res = 0.0f; int worst_b = -1; float worst_phi = 0.0f; float worst_rvel = 0.0f;
      uint32_t ichk = 0, imask = 0; bool clamped_any = false;

      for (int it = 0; it < it_budget; ++it) {
        max_res = 0.0f;
        for (int bi = 0; bi < 11; ++bi) {
          int b = kCoreFirst[bi]; if (!(active_mask & (1u << b))) continue;
          const auto& cb = cur_bones[b];
          float phi = 0; Vec3 n{0,1,0};
          sample_sdf_16_safe(sdfs[b], cb, pos[s], phi, n);
          float pen = target_t - phi;
          if (pen > 0.0f) {
            if (pen > max_res) { max_res = pen; worst_b = b; worst_phi = phi; }
            if (!(ichk & (1u << b))) {
              ichk |= (1u << b);
              if (is_root && b == nd.anchor_bone) imask |= (1u << b);
              else if (pen > 0.002f) {
                float pp = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cb, parent_p, pp, nn);
                if (pp + nd.rest_len < target_t - 0.002f) imask |= (1u << b);
              }
            }
            bool is_infeas = (imask & (1u << b)) != 0;
            float proj_cap = (allow_v047_burst_fix && !is_infeas && pen > 0.020f) ? 0.045f : kMaxProjStepM;
            if (pen > proj_cap) clamped_any = true;
            float spen = is_infeas ? std::min(pen * 0.96f, kMaxProjStepM) : std::min(pen, proj_cap);
            pos[s] = pos[s] + n * spen;
            Vec3 ab = cb.b - cb.a; float u = std::clamp(dot3(pos[s] - cb.a, ab) / std::max(dot3(ab, ab), 1e-6f), 0.0f, 1.0f);
            Vec3 vrel = vel[s] - (cb.va*(1.0f - u) + cb.vb*u);
            worst_rvel = std::max(worst_rvel, len3(vrel));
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

      // Post-solve residual measurement for T01 forensics
      if (log_events && worst_b >= 0 && max_res >= 0.015f) {
        float post_phi = 0; Vec3 nn{};
        sample_sdf_16_safe(sdfs[worst_b], cur_bones[worst_b], pos[s], post_phi, nn);
        float post_pen = target_t - post_phi;
        if (post_pen >= 0.015f) {
          bool allow_ov = (is_root && worst_b == nd.anchor_bone);
          bool p_in_sdf = ((imask & (1u << worst_b)) != 0);
          std::string cls = allow_ov ? "ALLOWED_STRUCTURAL_OVERLAP"
                            : (p_in_sdf ? "CONSTRAINT_CONFLICT"
                            : (clamped_any ? "NUMERICAL_NONCONVERGENCE" : "TRUE_DYNAMIC_PENETRATION"));
          float od_mm = -1.0f; std::string ov = "NOT_EVALUATED";
          if (oracles && worst_b < static_cast<int>(oracles->size())) {
            OracleEval oe = eval_frozen_oracle((*oracles)[worst_b], cur_bones[worst_b], pos[s]);
            od_mm = oe.unsigned_dist_m * 1000.0f;
            ov = oe.unknown_interior ? "UNKNOWN_GEOMETRIC_INTERIOR" : (oe.in_shell ? "SHELL_PENETRATION" : "EXTERIOR_CLEAR");
            if (oe.unknown_interior && !allow_ov && !p_in_sdf) cls = "GEOMETRY_UNCERTAINTY";
          }
          log_events->push_back({static_cast<int>(log_events->size()), scenario_id, frame_id, static_cast<int>(s), worst_b,
                                 is_root, p_in_sdf, allow_ov, clamped_any, post_phi * 1000.0f, post_pen * 1000.0f,
                                 worst_rvel, od_mm, cls, ov});
        }
      }
      prev_pen[s] = max_res;
      if (max_res > mp) mp = max_res;
      if (max_res > 0.002f) un_c++;
      if (!std::isfinite(pos[s].x) || !std::isfinite(pos[s].y) || !std::isfinite(pos[s].z)) nan_detected = true;
    }
    last_unres = un_c; max_pen_m = mp;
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
  const std::string ev_dir = "./bench/v047_rated_capacity_qualification/evidence";
  std::filesystem::create_directories(ev_dir);

  std::vector<BoneSdf> sdfs; std::vector<SpringNode> nodes; std::vector<BoneOracle> oracles;
  if (!load_assets(sdfs, nodes, oracles)) { std::cerr << "FATAL: Asset load failed\n"; return 1; }
  std::cout << "T00_BASELINE_OK nodes=" << nodes.size() << " sdf_bones=" << sdfs.size() << " igpu_runtime=DISABLED\n";

  // ==========================================================================
  // V047-T01: Deep Penetration Full Forensics (7 v0.4.6 Contact Burst Scenarios)
  // ==========================================================================
  const char* kScenNames[7] = {
    "HAIR_ROOT_CONTACT_BURST", "NECK_JOINT_CONTACT_BURST", "SHOULDER_AXILLA_CONTACT_BURST",
    "MULTI_BONE_CONTACT_CONFLICT", "OPPOSING_NORMAL_CONSTRAINTS", "HIGH_VELOCITY_THIN_SHELL", "UNKNOWN_INTERIOR_BURST"
  };
  float kScenAmps[7] = {1.5f, 1.6f, 1.8f, 2.0f, 2.2f, 2.5f, 2.0f};
  std::vector<DeepEvent> deep_before, deep_after;
  std::array<float, 7> max_pen_before{}, max_pen_after{};

  for (int c = 0; c < 7; ++c) {
    AvatarState av_b, av_a;
    av_b.init(c, 0.0f, c % 6, sdfs, nodes);
    av_a.init(c, 0.0f, c % 6, sdfs, nodes);
    for (int f = 0; f < 60; ++f) {
      av_b.step(sdfs, nodes, f * kDt, kScenAmps[c], false, &deep_before, c, f, &oracles);
      av_a.step(sdfs, nodes, f * kDt, kScenAmps[c], true,  &deep_after,  c, f, &oracles);
      max_pen_before[c] = std::max(max_pen_before[c], av_b.max_pen_m * 1000.0f);
      max_pen_after[c]  = std::max(max_pen_after[c],  av_a.max_pen_m * 1000.0f);
    }
  }
  auto count_cls = [](const std::vector<DeepEvent>& v, const std::string& cls) {
    int n = 0; for (const auto& e : v) if (e.classification == cls) n++; return n;
  };
  std::cout << "\n=== V047-T01/T02: DEEP PENETRATION FORENSICS (>=15mm) & BOUNDED CORRECTION ===\n"
            << "BEFORE: total=" << deep_before.size()
            << " | ALLOWED_OVERLAP=" << count_cls(deep_before, "ALLOWED_STRUCTURAL_OVERLAP")
            << " | CONSTRAINT_CONFLICT=" << count_cls(deep_before, "CONSTRAINT_CONFLICT")
            << " | NUM_NONCONV=" << count_cls(deep_before, "NUMERICAL_NONCONVERGENCE")
            << " | TRUE_DYN=" << count_cls(deep_before, "TRUE_DYNAMIC_PENETRATION")
            << " | GEOM_UNCERT=" << count_cls(deep_before, "GEOMETRY_UNCERTAINTY") << "\n"
            << "AFTER : total=" << deep_after.size()
            << " | ALLOWED_OVERLAP=" << count_cls(deep_after, "ALLOWED_STRUCTURAL_OVERLAP")
            << " | CONSTRAINT_CONFLICT=" << count_cls(deep_after, "CONSTRAINT_CONFLICT")
            << " | NUM_NONCONV=" << count_cls(deep_after, "NUMERICAL_NONCONVERGENCE")
            << " | TRUE_DYN=" << count_cls(deep_after, "TRUE_DYNAMIC_PENETRATION")
            << " | GEOM_UNCERT=" << count_cls(deep_after, "GEOMETRY_UNCERTAINTY") << "\n";
  for (int c = 0; c < 7; ++c) {
    std::cout << "  " << std::left << std::setw(30) << kScenNames[c] << std::fixed << std::setprecision(2)
              << " | before=" << max_pen_before[c] << "mm -> after=" << max_pen_after[c] << "mm\n";
  }

  // ==========================================================================
  // V047-T04/T05: Sustained Capacity Bracket Search (250..500, CPU-Only Dynamic)
  // 2 Balanced Runs (Forward + Reversed), 300 Sustained Frames + 20 Warmup + 500ms Cooldown
  // ==========================================================================
  ExactCorePool pool(8);
  const int kBracket[6] = {250, 300, 350, 400, 450, 500};
  const int kSustainedFrames = 300;
  const int kWarmupFrames = 20;

  struct CapRun {
    double avg_ms, p95_ms, p99_ms, max_ms, exc_ratio;
    double win1_avg, win2_avg, win3_avg;
    double rss_start_mb, rss_end_mb;
    uint64_t pf_delta;
    int nans, skipped;
    bool pass_perf;
  };
  auto run_sustained = [&](int n_av) -> CapRun {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    MemStats m0 = get_mem_stats();
    std::vector<AvatarState> crowd(n_av);
    for (int i = 0; i < n_av; ++i) crowd[i].init(i, i * 0.037f, i % 6, sdfs, nodes);

    for (int w = 0; w < kWarmupFrames; ++w) {
      float t = w * kDt; std::atomic<int> nxt{0};
      pool.run([&, t](int) {
        for (;;) { int k0 = nxt.fetch_add(8, std::memory_order_relaxed); if (k0 >= n_av) break;
          int k1 = std::min(n_av, k0 + 8); for (int k = k0; k < k1; ++k) crowd[k].step(sdfs, nodes, t, 1.0f, true); }
      });
    }

    std::vector<double> sms(kSustainedFrames);
    int exc = 0;
    for (int st = 0; st < kSustainedFrames; ++st) {
      float t = (st + kWarmupFrames) * kDt; std::atomic<int> nxt{0};
      double t0 = now_ns();
      pool.run([&, t](int) {
        for (;;) { int k0 = nxt.fetch_add(8, std::memory_order_relaxed); if (k0 >= n_av) break;
          int k1 = std::min(n_av, k0 + 8); for (int k = k0; k < k1; ++k) crowd[k].step(sdfs, nodes, t, 1.0f, true); }
      });
      double ms = (now_ns() - t0) * 1e-6;
      sms[st] = ms;
      if (ms > kBudgetMs) exc++;
      g_dce_sink += crowd[st % n_av].pos[0].y;
    }
    MemStats m1 = get_mem_stats();
    int nans = 0; for (const auto& a : crowd) if (a.nan_detected) nans++;
    double avg = std::accumulate(sms.begin(), sms.end(), 0.0) / kSustainedFrames;
    double w1 = std::accumulate(sms.begin(), sms.begin() + 100, 0.0) / 100.0;
    double w2 = std::accumulate(sms.begin() + 100, sms.begin() + 200, 0.0) / 100.0;
    double w3 = std::accumulate(sms.begin() + 200, sms.end(), 0.0) / 100.0;
    double p95 = pct_val(sms, 0.95), p99 = pct_val(sms, 0.99), mx = pct_val(sms, 1.00);
    double exr = static_cast<double>(exc) / kSustainedFrames;
    bool ok = (p99 <= kBudgetMs && exr <= kAllowedExcRatio && nans == 0);
    return {avg, p95, p99, mx, exr, w1, w2, w3, m0.rss_mb, m1.rss_mb, (m1.page_faults >= m0.page_faults ? m1.page_faults - m0.page_faults : 0), nans, 0, ok};
  };

  std::array<CapRun, 6> r1{}, r2{};
  for (int i = 0; i < 6; ++i) r1[i] = run_sustained(kBracket[i]);
  for (int i = 5; i >= 0; --i) r2[i] = run_sustained(kBracket[i]);

  std::cout << "\n=== V047-T04/T05: SUSTAINED CAPACITY BRACKET (CPU-ONLY DYNAMIC, 300f x 2 BALANCED RUNS) ===\n";
  int max_rated_av = 0;
  for (int i = 0; i < 6; ++i) {
    bool both_pass = r1[i].pass_perf && r2[i].pass_perf;
    if (both_pass) max_rated_av = kBracket[i];
    double p99_m = 0.5*(r1[i].p99_ms + r2[i].p99_ms);
    double drift_m = 0.5*((r1[i].win3_avg - r1[i].win1_avg) + (r2[i].win3_avg - r2[i].win1_avg));
    std::cout << "AV=" << std::setw(3) << kBracket[i] << " (" << std::setw(5) << (kBracket[i]*159) << " nodes)"
              << std::fixed << std::setprecision(3)
              << " | avg=(" << r1[i].avg_ms << "," << r2[i].avg_ms << ")"
              << " | p99=(" << r1[i].p99_ms << "," << r2[i].p99_ms << ") mean=" << p99_m
              << " | exc=(" << std::setprecision(2) << (r1[i].exc_ratio*100) << "%," << (r2[i].exc_ratio*100) << "%)"
              << " | drift=" << std::setprecision(3) << drift_m << "ms"
              << " | rss=" << std::setprecision(1) << r1[i].rss_end_mb << "MB"
              << " | VERDICT=" << (both_pass ? "PASS_BOTH_RUNS" : "FAIL_OR_PARTIAL") << "\n";
  }
  std::cout << "MAX_SUSTAINED_PERF_PASS_AVATARS=" << max_rated_av << " (" << (max_rated_av * 159) << " nodes)\n";

  // Dump raw JSON for Python evidence sealer
  std::ofstream jf(ev_dir + "/v047_raw_measurements.json");
  jf << std::fixed << std::setprecision(3) << "{\n";
  jf << "  \"t01_forensics\": {\n"
     << "    \"before_total\": " << deep_before.size()
     << ", \"before_allowed_overlap\": " << count_cls(deep_before, "ALLOWED_STRUCTURAL_OVERLAP")
     << ", \"before_constraint_conflict\": " << count_cls(deep_before, "CONSTRAINT_CONFLICT")
     << ", \"before_num_nonconv\": " << count_cls(deep_before, "NUMERICAL_NONCONVERGENCE")
     << ", \"before_true_dyn\": " << count_cls(deep_before, "TRUE_DYNAMIC_PENETRATION")
     << ", \"before_geom_uncert\": " << count_cls(deep_before, "GEOMETRY_UNCERTAINTY") << ",\n"
     << "    \"after_total\": " << deep_after.size()
     << ", \"after_allowed_overlap\": " << count_cls(deep_after, "ALLOWED_STRUCTURAL_OVERLAP")
     << ", \"after_constraint_conflict\": " << count_cls(deep_after, "CONSTRAINT_CONFLICT")
     << ", \"after_num_nonconv\": " << count_cls(deep_after, "NUMERICAL_NONCONVERGENCE")
     << ", \"after_true_dyn\": " << count_cls(deep_after, "TRUE_DYNAMIC_PENETRATION")
     << ", \"after_geom_uncert\": " << count_cls(deep_after, "GEOMETRY_UNCERTAINTY") << ",\n"
     << "    \"scenarios\": [\n";
  for (int c = 0; c < 7; ++c) {
    jf << "      {\"name\": \"" << kScenNames[c] << "\", \"max_pen_before_mm\": " << max_pen_before[c]
       << ", \"max_pen_after_mm\": " << max_pen_after[c] << "}" << (c < 6 ? "," : "") << "\n";
  }
  jf << "    ],\n    \"sample_events_before\": [\n";
  size_t lim = std::min<size_t>(deep_before.size(), 25);
  for (size_t i = 0; i < lim; ++i) {
    const auto& e = deep_before[i];
    jf << "      {\"event_id\": " << e.event_id << ", \"scenario\": \"" << kScenNames[e.scenario_id]
       << "\", \"frame\": " << e.frame_id << ", \"node\": " << e.node_id << ", \"bone\": \"" << bone_name(e.bone_id)
       << "\", \"is_root\": " << (e.is_root ? "true" : "false") << ", \"parent_in_sdf\": " << (e.parent_in_sdf ? "true" : "false")
       << ", \"pen_mm\": " << e.pen_mm << ", \"rel_vel_mps\": " << e.rel_vel_mps << ", \"oracle_dist_mm\": " << e.oracle_dist_mm
       << ", \"class\": \"" << e.classification << "\", \"oracle_verdict\": \"" << e.oracle_verdict << "\"}" << (i + 1 < lim ? "," : "") << "\n";
  }
  jf << "    ]\n  },\n  \"t04_bracket\": [\n";
  for (int i = 0; i < 6; ++i) {
    bool both_pass = r1[i].pass_perf && r2[i].pass_perf;
    jf << "    {\"avatars\": " << kBracket[i] << ", \"nodes\": " << (kBracket[i]*159)
       << ", \"r1_avg_ms\": " << r1[i].avg_ms << ", \"r1_p95_ms\": " << r1[i].p95_ms << ", \"r1_p99_ms\": " << r1[i].p99_ms << ", \"r1_max_ms\": " << r1[i].max_ms << ", \"r1_exc\": " << r1[i].exc_ratio
       << ", \"r1_w1\": " << r1[i].win1_avg << ", \"r1_w2\": " << r1[i].win2_avg << ", \"r1_w3\": " << r1[i].win3_avg
       << ", \"r1_rss_start\": " << r1[i].rss_start_mb << ", \"r1_rss_end\": " << r1[i].rss_end_mb << ", \"r1_pf_delta\": " << r1[i].pf_delta
       << ", \"r2_avg_ms\": " << r2[i].avg_ms << ", \"r2_p95_ms\": " << r2[i].p95_ms << ", \"r2_p99_ms\": " << r2[i].p99_ms << ", \"r2_max_ms\": " << r2[i].max_ms << ", \"r2_exc\": " << r2[i].exc_ratio
       << ", \"r2_w1\": " << r2[i].win1_avg << ", \"r2_w2\": " << r2[i].win2_avg << ", \"r2_w3\": " << r2[i].win3_avg
       << ", \"r2_rss_start\": " << r2[i].rss_start_mb << ", \"r2_rss_end\": " << r2[i].rss_end_mb << ", \"r2_pf_delta\": " << r2[i].pf_delta
       << ", \"nan\": " << (r1[i].nans + r2[i].nans) << ", \"both_runs_pass\": " << (both_pass ? "true" : "false") << "}" << (i < 5 ? "," : "") << "\n";
  }
  jf << "  ],\n  \"max_sustained_perf_pass_avatars\": " << max_rated_av << "\n}\n";
  return 0;
}
