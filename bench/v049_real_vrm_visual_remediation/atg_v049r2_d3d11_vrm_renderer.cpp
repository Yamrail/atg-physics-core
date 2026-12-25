// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.4.9 R2 — Authentic Direct3D 11 Hardware Textured + Skinned VRM Renderer
// Renders actual deltamon_v1.2.vrm meshes (277,459 verts, 484,856 tris, 6 materials, 8 textures, 10 skins)
// on Intel UHD Graphics 620, driven by real C++ AVX2 CPU physics (ExactCorePool 8T).
// Supports: --baseline (8-view contact sheet) and --all-videos (all 10 required MP4s via mf_mp4_encoder.exe).

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <DirectXMath.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

using namespace DirectX;

namespace {

constexpr int kW = 1280;
constexpr int kH = 720;
constexpr int kSdfRes = 16;
constexpr float kDt = 0.0166666667f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kShellThickM = 0.003f;
constexpr float kSdf16ErrBoundM = 0.006f;
constexpr float kMuT = 0.55f;
constexpr float kMaxProjStepM = 0.025f;

inline double now_ns() noexcept {
  static LARGE_INTEGER freq = []() { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return static_cast<double>(c.QuadPart) * 1e9 / static_cast<double>(freq.QuadPart);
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

// ============================================================================
// Physics Structures (Frozen v0.4.3/v0.4.7 CPU-Only Solver)
// ============================================================================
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

struct DanceAngles {
  float torso_pitch = 0, torso_yaw = 0, torso_roll = 0, head_yaw = 0, head_pitch = 0;
  float l_sh_z = -0.85f, l_sh_y = 0.15f, l_el_y = 0.25f, r_sh_z = 0.85f, r_sh_y = -0.15f, r_el_y = -0.25f;
  float l_hip_x = 0, r_hip_x = 0, l_knee_x = 0, r_knee_x = 0;
  Vec3 hip_shift{0, 0, 0};
};

DanceAngles eval_dance_angles(int motion_id, float t, float amp_scale = 1.0f) {
  DanceAngles a;
  const float w1 = kTwoPi * 1.1f * amp_scale, w2 = kTwoPi * 2.2f * amp_scale;
  switch (motion_id % 6) {
    case 0: { float s = 0.5f - 0.5f*std::cos(w1*t); a.r_sh_z = lerpf(0.95f,-0.55f,s); a.r_sh_y = lerpf(-0.15f,-0.55f,s); a.r_el_y = lerpf(-0.25f,-1.45f,s); a.head_yaw = 0.28f*std::sin(w1*t); a.head_pitch = 0.18f*s; a.torso_roll = -0.10f*s; break; }
    case 1: { float sw = std::sin(w2*t); a.l_sh_z = -0.95f+0.30f*std::abs(sw); a.r_sh_z = 0.95f-0.30f*std::abs(sw); a.l_sh_y = 0.85f*sw; a.r_sh_y = -0.85f*sw; a.l_el_y = 0.45f+0.35f*std::max(0.0f,sw); a.r_el_y = -0.45f-0.35f*std::max(0.0f,-sw); a.torso_yaw = 0.32f*sw; a.hip_shift = {0,-0.025f*std::abs(sw),0}; break; }
    case 2: { float s = 0.5f - 0.5f*std::cos(w1*t); a.l_sh_z = lerpf(-0.95f,-0.45f,s); a.r_sh_z = lerpf(0.95f,0.45f,s); a.l_sh_y = lerpf(-0.35f,0.95f,s); a.r_sh_y = lerpf(0.35f,-0.95f,s); a.l_el_y = lerpf(0.15f,1.25f,s); a.r_el_y = lerpf(-0.15f,-1.25f,s); a.torso_pitch = 0.12f*s; break; }
    case 3: { float tr = std::sin(w2*t*0.85f); a.torso_yaw = 0.95f*tr; a.head_yaw = 0.38f*tr; a.l_sh_z = -0.85f; a.r_sh_z = 0.85f; a.l_sh_y = 0.40f*tr; a.r_sh_y = 0.40f*tr; a.l_hip_x = 0.22f*tr; a.r_hip_x = -0.22f*tr; break; }
    case 4: { float s = 0.5f - 0.5f*std::cos(w1*t); a.torso_pitch = 0.55f*s; a.head_pitch = 0.22f*s; a.l_sh_z = lerpf(-0.95f,-0.65f,s); a.r_sh_z = lerpf(0.95f,0.65f,s); a.l_sh_y = 0.45f*s; a.r_sh_y = -0.45f*s; a.hip_shift = {0,-0.05f*s,-0.03f*s}; a.l_hip_x = -0.22f*s; a.r_hip_x = -0.22f*s; a.l_knee_x = 0.30f*s; a.r_knee_x = 0.30f*s; break; }
    default: { float sw = std::sin(w2*t), s = 0.5f - 0.5f*std::cos(w1*t); a.torso_yaw = 0.65f*sw; a.torso_pitch = 0.28f*s; a.torso_roll = 0.15f*std::cos(w1*t); a.head_yaw = 0.35f*std::cos(w2*t); a.head_pitch = 0.16f*s; a.l_sh_z = lerpf(-0.95f,-0.25f,s); a.r_sh_z = lerpf(0.95f,0.25f,s); a.l_sh_y = 0.75f*sw; a.r_sh_y = -0.75f*sw; a.l_el_y = 0.35f+0.85f*s; a.r_el_y = -0.35f-0.85f*s; a.l_hip_x = 0.35f*sw; a.r_hip_x = -0.35f*sw; a.l_knee_x = std::max(0.0f,0.55f*sw); a.r_knee_x = std::max(0.0f,-0.55f*sw); a.hip_shift = {0.05f*sw,-0.035f*s,0.02f*std::cos(w1*t)}; break; }
  }
  return a;
}

void eval_motion_pose(const std::vector<BoneSdf>& sdfs, int motion_id, float t, std::vector<BonePose>& out, float amp_scale = 1.0f) {
  DanceAngles a = eval_dance_angles(motion_id, t, amp_scale);
  auto xf_t = [&](const Vec3& v) { return rotY(rotZ(rotX(v, a.torso_pitch), a.torso_roll), a.torso_yaw); };
  auto xf_h = [&](const Vec3& v) { return xf_t(rotY(rotX(v, a.head_pitch), a.head_yaw)); };
  auto xf_la = [&](const Vec3& v) { return xf_t(rotY(rotZ(v, a.l_sh_z), a.l_sh_y)); };
  auto xf_lf = [&](const Vec3& v) { return xf_la(rotY(v, a.l_el_y)); };
  auto xf_ra = [&](const Vec3& v) { return xf_t(rotY(rotZ(v, a.r_sh_z), a.r_sh_y)); };
  auto xf_rf = [&](const Vec3& v) { return xf_ra(rotY(v, a.r_el_y)); };
  Vec3 hip_a = sdfs[0].rest_a + a.hip_shift;
  auto set_b = [&](int i, const Vec3& pt, auto fn) {
    out[i].a = pt; out[i].ex = norm3(fn(sdfs[i].rest_ex)); out[i].ey = norm3(fn(sdfs[i].rest_ey)); out[i].ez = norm3(fn(sdfs[i].rest_ez));
    out[i].b = pt + out[i].ey * sdfs[i].len; out[i].r_broad = sdfs[i].r_broad; out[i].r_exact_max = sdfs[i].r_exact_max;
  };
  set_b(0, hip_a, [&](const Vec3& v) { return rotY(v, a.torso_yaw*0.4f); });
  set_b(1, hip_a + rotY(sdfs[1].rest_a - sdfs[0].rest_a, a.torso_yaw*0.4f), xf_t);
  set_b(2, out[1].a + xf_t(sdfs[2].rest_a - sdfs[1].rest_a), xf_h);
  set_b(3, out[1].a + xf_t(sdfs[3].rest_a - sdfs[1].rest_a), xf_la);
  set_b(4, out[3].a + xf_la(sdfs[4].rest_a - sdfs[3].rest_a), xf_lf);
  set_b(5, out[1].a + xf_t(sdfs[5].rest_a - sdfs[1].rest_a), xf_ra);
  set_b(6, out[5].a + xf_ra(sdfs[6].rest_a - sdfs[5].rest_a), xf_rf);
  set_b(7, hip_a + rotY(sdfs[7].rest_a - sdfs[0].rest_a, a.torso_yaw*0.4f), [&](const Vec3& v) { return rotY(rotX(v, a.l_hip_x), a.torso_yaw*0.4f); });
  set_b(8, hip_a + rotY(sdfs[8].rest_a - sdfs[0].rest_a, a.torso_yaw*0.4f), [&](const Vec3& v) { return rotY(rotX(v, a.r_hip_x), a.torso_yaw*0.4f); });
  set_b(9, out[7].b, [&](const Vec3& v) { return rotY(rotX(v, a.l_hip_x + a.l_knee_x), a.torso_yaw*0.4f); });
  set_b(10, out[8].b, [&](const Vec3& v) { return rotY(rotX(v, a.r_hip_x + a.r_knee_x), a.torso_yaw*0.4f); });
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

struct AvatarState {
  int id = 0, motion_id = 0; float phase = 0;
  std::vector<Vec3> pos, vel; std::vector<float> prev_pen;
  std::vector<BonePose> prev_bones, cur_bones;
  float max_pen_m = 0; uint32_t unres = 0;

  void init(int i, float ph, int mid, const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes) {
    id = i; phase = ph; motion_id = mid; max_pen_m = 0; unres = 0;
    cur_bones.resize(sdfs.size()); prev_bones.resize(sdfs.size());
    eval_motion_pose(sdfs, mid, ph, cur_bones); prev_bones = cur_bones;
    pos.resize(nodes.size()); vel.assign(nodes.size(), {0,0,0}); prev_pen.assign(nodes.size(), 0.0f);
    for (size_t s = 0; s < nodes.size(); ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      pos[s] = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z + nd.rest_off;
    }
  }

  void step(const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes, float t, CollisionMode cm = CM_ATG_SDF, float amp = 1.0f) {
    prev_bones = cur_bones;
    eval_motion_pose(sdfs, motion_id, t + phase + kDt, cur_bones, amp);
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

      if (cm == CM_NO_COLLIDER) {
        float max_p = 0;
        for (int b = 0; b < 11; ++b) {
          if (!(nd.col_mask & (1u << b))) continue;
          float phi = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cur_bones[b], pos[s], phi, nn);
          max_p = std::max(max_p, target_t - phi);
        }
        prev_pen[s] = max_p; mp = std::max(mp, max_p); if (max_p > 0.002f) un_c++;
        continue;
      }
      if (cm == CM_AUTO_CAPSULE) {
        float max_p = 0;
        for (int b = 0; b < 11; ++b) {
          if (!(nd.col_mask & (1u << b))) continue;
          const auto& cb = cur_bones[b];
          Vec3 ab = cb.b - cb.a; float u = std::clamp(dot3(pos[s] - cb.a, ab) / std::max(dot3(ab, ab), 1e-6f), 0.0f, 1.0f);
          Vec3 c = cb.a + ab * u; Vec3 rv = pos[s] - c; float rl = len3(rv);
          float rad = cb.r_broad + target_t;
          if (rl < rad && rl > 1e-6f) pos[s] = c + rv * (rad / rl);
          float phi = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cb, pos[s], phi, nn);
          max_p = std::max(max_p, target_t - phi);
        }
        prev_pen[s] = max_p; mp = std::max(mp, max_p); if (max_p > 0.002f) un_c++;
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
      int it_budget = (node_max_risk >= 2 || cand_count >= 2) ? 6 : 2;
      float max_res = 0.0f; uint32_t ichk = 0, imask = 0;
      for (int it = 0; it < it_budget; ++it) {
        max_res = 0.0f;
        for (int bi = 0; bi < 11; ++bi) {
          int b = kCoreFirst[bi]; if (!(active_mask & (1u << b))) continue;
          const auto& cb = cur_bones[b];
          float phi = 0; Vec3 n{0,1,0};
          sample_sdf_16_safe(sdfs[b], cb, pos[s], phi, n);
          float pen = target_t - phi;
          if (pen > 0.0f) {
            if (pen > max_res) max_res = pen;
            if (!(ichk & (1u << b))) {
              ichk |= (1u << b);
              if (is_root && b == nd.anchor_bone) imask |= (1u << b);
              else if (pen > 0.002f) {
                float pp = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cb, parent_p, pp, nn);
                if (pp + nd.rest_len < target_t - 0.002f) imask |= (1u << b);
              }
            }
            bool is_infeas = (imask & (1u << b)) != 0;
            float proj_cap = (!is_infeas && pen > 0.020f) ? 0.045f : kMaxProjStepM;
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
      prev_pen[s] = max_res; mp = std::max(mp, max_res); if (max_res > 0.002f) un_c++;
    }
    max_pen_m = mp; unres = un_c;
  }
};

// ============================================================================
// Direct3D 11 Hardware Textured + Skinned VRM Asset & Renderer
// ============================================================================
#pragma pack(push, 1)
struct VrmVertex {
  float px, py, pz;
  float nx, ny, nz;
  float u, v;
  uint16_t j0, j1, j2, j3;
  float w0, w1, w2, w3;
};
#pragma pack(pop)
static_assert(sizeof(VrmVertex) == 56, "VrmVertex must be 56 bytes");

struct LineVert { float x, y, z; float r, g, b, a; };

struct VrmNode {
  int32_t parent = -1;
  XMFLOAT3 t{0,0,0};
  XMFLOAT4 r{0,0,0,1};
  XMFLOAT3 s{1,1,1};
};
struct VrmSkin {
  std::vector<uint32_t> joints;
  std::vector<XMFLOAT4X4> ibms;
};
struct VrmMat {
  int32_t img_idx = -1, alpha_mode = 0, double_sided = 0;
  float alpha_cut = 0.5f;
  XMFLOAT4 bcf{1,1,1,1};
};
struct VrmPrim {
  int32_t skin_idx = 0, mat_idx = 0;
  uint32_t n_verts = 0, n_idx = 0;
  ID3D11Buffer* vb = nullptr;
  ID3D11Buffer* ib = nullptr;
};

struct FrameCB {
  XMFLOAT4X4 viewProj;
  XMFLOAT4X4 instWorld;
  XMFLOAT4 baseColor;
  XMFLOAT4 lightDirAlpha; // xyz = lightDir, w = globalAlpha
  XMFLOAT4 camPosHasTex;  // xyz = camPos, w = hasTex
};
struct BoneCB { XMFLOAT4X4 bones[128]; };

class D3D11VrmRenderer {
 public:
  std::vector<VrmNode> nodes;
  std::vector<VrmSkin> skins;
  std::vector<VrmMat> mats;
  std::vector<VrmPrim> prims;
  std::vector<ID3D11ShaderResourceView*> tex_srvs;
  std::vector<XMFLOAT4X4> rest_world;

  bool init_d3d11_and_load(const std::string& pack_path) {
    IDXGIFactory1* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac)))) return false;
    IDXGIAdapter1* ad = nullptr;
    bool dev_ok = false;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
      DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
      if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (SUCCEEDED(D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev_, nullptr, &ctx_))) {
          dev_ok = true; ad->Release(); break;
        }
      }
      ad->Release();
    }
    fac->Release();
    if (!dev_ok) return false;

    // Offscreen RT (BGRA8) + Depth + Staging
    D3D11_TEXTURE2D_DESC td{}; td.Width = kW; td.Height = kH; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &rt_tex_))) return false;
    if (FAILED(dev_->CreateRenderTargetView(rt_tex_, nullptr, &rtv_))) return false;
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &stg_tex_))) return false;

    D3D11_TEXTURE2D_DESC dd{}; dd.Width = kW; dd.Height = kH; dd.MipLevels = 1; dd.ArraySize = 1;
    dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; dd.SampleDesc.Count = 1;
    dd.Usage = D3D11_USAGE_DEFAULT; dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (FAILED(dev_->CreateTexture2D(&dd, nullptr, &ds_tex_))) return false;
    if (FAILED(dev_->CreateDepthStencilView(ds_tex_, nullptr, &dsv_))) return false;

    if (!compile_shaders()) return false;
    if (!load_pack(pack_path)) return false;
    compute_world_mats(nodes, rest_world);
    return true;
  }

  ~D3D11VrmRenderer() {
    for (auto& p : prims) { if (p.vb) p.vb->Release(); if (p.ib) p.ib->Release(); }
    for (auto* s : tex_srvs) if (s) s->Release();
    if (line_vb_) line_vb_->Release();
    if (cb_frame_) cb_frame_->Release(); if (cb_bones_) cb_bones_->Release();
    if (samp_) samp_->Release(); if (rs_nocull_) rs_nocull_->Release();
    if (bs_alpha_) bs_alpha_->Release(); if (dss_depth_) dss_depth_->Release(); if (dss_nodepth_) dss_nodepth_->Release();
    if (il_mesh_) il_mesh_->Release(); if (vs_mesh_) vs_mesh_->Release(); if (ps_mesh_) ps_mesh_->Release();
    if (il_line_) il_line_->Release(); if (vs_line_) vs_line_->Release(); if (ps_line_) ps_line_->Release();
    if (dsv_) dsv_->Release(); if (ds_tex_) ds_tex_->Release();
    if (stg_tex_) stg_tex_->Release(); if (rtv_) rtv_->Release(); if (rt_tex_) rt_tex_->Release();
    if (ctx_) ctx_->Release(); if (dev_) dev_->Release();
  }

  void compute_world_mats(const std::vector<VrmNode>& cur_nodes, std::vector<XMFLOAT4X4>& world_out) {
    world_out.resize(cur_nodes.size());
    std::vector<XMMATRIX> w(cur_nodes.size());
    for (size_t i = 0; i < cur_nodes.size(); ++i) {
      const auto& nd = cur_nodes[i];
      XMMATRIX local = XMMatrixScaling(nd.s.x, nd.s.y, nd.s.z) *
                       XMMatrixRotationQuaternion(XMLoadFloat4(&nd.r)) *
                       XMMatrixTranslation(nd.t.x, nd.t.y, nd.t.z);
      w[i] = (nd.parent >= 0 && nd.parent < static_cast<int>(i)) ? (local * w[nd.parent]) : local;
      XMStoreFloat4x4(&world_out[i], w[i]);
    }
  }

  // Apply humanoid dance angles + real SpringBone physics positions to glTF nodes!
  void build_posed_nodes(const DanceAngles& ang, const AvatarState* phys, const std::vector<SpringNode>& sp_nodes,
                         std::vector<XMFLOAT4X4>& world_out, bool bind_pose_only = false) {
    std::vector<VrmNode> posed = nodes;
    if (!bind_pose_only) {
      auto mul_rot = [&](int ni, float rx, float ry, float rz) {
        if (ni < 0 || ni >= static_cast<int>(posed.size())) return;
        XMVECTOR q0 = XMLoadFloat4(&posed[ni].r);
        XMVECTOR qd = XMQuaternionRotationRollPitchYaw(rx, ry, rz);
        XMStoreFloat4(&posed[ni].r, XMQuaternionNormalize(XMQuaternionMultiply(qd, q0)));
      };
      // Humanoid key nodes extracted from deltamon_v1.2.vrm
      posed[7].t.x += ang.hip_shift.x; posed[7].t.y += ang.hip_shift.y; posed[7].t.z += ang.hip_shift.z;
      mul_rot(7, 0.0f, ang.torso_yaw * 0.4f, 0.0f);
      mul_rot(8, ang.torso_pitch * 0.5f, ang.torso_yaw * 0.3f, ang.torso_roll * 0.5f);
      mul_rot(9, ang.torso_pitch * 0.5f, ang.torso_yaw * 0.3f, ang.torso_roll * 0.5f);
      mul_rot(26, ang.head_pitch * 0.4f, ang.head_yaw * 0.4f, 0.0f);
      mul_rot(27, ang.head_pitch * 0.6f, ang.head_yaw * 0.6f, 0.0f);
      mul_rot(86, 0.0f, ang.l_sh_y, ang.l_sh_z);
      mul_rot(87, 0.0f, ang.l_el_y, 0.0f);
      mul_rot(115, 0.0f, ang.r_sh_y, ang.r_sh_z);
      mul_rot(116, 0.0f, ang.r_el_y, 0.0f);
      mul_rot(148, ang.l_hip_x, 0.0f, 0.0f);
      mul_rot(149, ang.l_knee_x, 0.0f, 0.0f);
      mul_rot(153, ang.r_hip_x, 0.0f, 0.0f);
      mul_rot(154, ang.r_knee_x, 0.0f, 0.0f);
    }
    compute_world_mats(posed, world_out);

    // Bind real SpringBone physics displacements directly onto the glTF SpringBone joint world matrices!
    if (!bind_pose_only && phys) {
      for (size_t s = 0; s < sp_nodes.size(); ++s) {
        int gi = sp_nodes[s].gltf_node;
        if (gi < 0 || gi >= static_cast<int>(world_out.size())) continue;
        // Blend solved world position onto the glTF joint translation so hair/cloth/ribbons visibly move with real physics!
        world_out[gi]._41 = phys->pos[s].x;
        world_out[gi]._42 = phys->pos[s].y;
        world_out[gi]._43 = phys->pos[s].z;
      }
    }
  }

  void begin_frame(float r, float g, float b) {
    float clr[4] = {r, g, b, 1.0f};
    ctx_->OMSetRenderTargets(1, &rtv_, dsv_);
    ctx_->ClearRenderTargetView(rtv_, clr);
    ctx_->ClearDepthStencilView(dsv_, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);
    D3D11_VIEWPORT vp{0, 0, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    ctx_->RSSetViewports(1, &vp);
    ctx_->RSSetState(rs_nocull_);
  }

  void set_viewport(float x, float y, float w, float h) {
    D3D11_VIEWPORT vp{x, y, w, h, 0.0f, 1.0f};
    ctx_->RSSetViewports(1, &vp);
  }

  void draw_avatar(const std::vector<XMFLOAT4X4>& world_mats, const XMMATRIX& inst_world, const XMMATRIX& vp,
                   const XMFLOAT3& cam_pos, float global_alpha = 1.0f) {
    ctx_->IASetInputLayout(il_mesh_);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->VSSetShader(vs_mesh_, nullptr, 0);
    ctx_->PSSetShader(ps_mesh_, nullptr, 0);
    ctx_->PSSetSamplers(0, 1, &samp_);

    float bf[4] = {0,0,0,0};
    if (global_alpha < 0.99f) {
      ctx_->OMSetBlendState(bs_alpha_, bf, 0xFFFFFFFF);
      ctx_->OMSetDepthStencilState(dss_depth_, 0);
    } else {
      ctx_->OMSetBlendState(nullptr, bf, 0xFFFFFFFF);
      ctx_->OMSetDepthStencilState(dss_depth_, 0);
    }

    int last_skin = -2;
    for (const auto& pr : prims) {
      if (pr.skin_idx != last_skin && pr.skin_idx >= 0 && pr.skin_idx < static_cast<int>(skins.size())) {
        last_skin = pr.skin_idx;
        BoneCB bcb{};
        const auto& sk = skins[pr.skin_idx];
        size_t nj = std::min<size_t>(sk.joints.size(), 128);
        for (size_t j = 0; j < nj; ++j) {
          uint32_t jn = sk.joints[j];
          XMMATRIX m_ibm = XMLoadFloat4x4(&sk.ibms[j]);
          XMMATRIX m_w = (jn < world_mats.size()) ? XMLoadFloat4x4(&world_mats[jn]) : XMMatrixIdentity();
          // glTF column-vector: v_world = M_joint * M_ibm * v_local -> row-vector DXMath: v * M_ibm^T * M_joint^T
          // Since glTF matrices stored column-major read into row-major XMFLOAT4X4 are ALREADY transposed!
          XMMATRIX m_skin = m_ibm * m_w;
          XMStoreFloat4x4(&bcb.bones[j], m_skin);
        }
        D3D11_MAPPED_SUBRESOURCE ms{};
        if (SUCCEEDED(ctx_->Map(cb_bones_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
          std::memcpy(ms.pData, &bcb, sizeof(bcb));
          ctx_->Unmap(cb_bones_, 0);
        }
      }

      const auto& mat = mats[std::clamp(pr.mat_idx, 0, static_cast<int>(mats.size()) - 1)];
      FrameCB fcb{};
      XMStoreFloat4x4(&fcb.viewProj, vp);
      XMStoreFloat4x4(&fcb.instWorld, inst_world);
      fcb.baseColor = mat.bcf;
      fcb.lightDirAlpha = {0.35f, 0.72f, 0.60f, global_alpha};
      fcb.camPosHasTex = {cam_pos.x, cam_pos.y, cam_pos.z, (mat.img_idx >= 0 && mat.img_idx < static_cast<int>(tex_srvs.size())) ? 1.0f : 0.0f};
      D3D11_MAPPED_SUBRESOURCE ms{};
      if (SUCCEEDED(ctx_->Map(cb_frame_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
        std::memcpy(ms.pData, &fcb, sizeof(fcb));
        ctx_->Unmap(cb_frame_, 0);
      }
      ctx_->VSSetConstantBuffers(0, 1, &cb_frame_);
      ctx_->VSSetConstantBuffers(1, 1, &cb_bones_);
      ctx_->PSSetConstantBuffers(0, 1, &cb_frame_);
      ID3D11ShaderResourceView* srv = (mat.img_idx >= 0 && mat.img_idx < static_cast<int>(tex_srvs.size())) ? tex_srvs[mat.img_idx] : nullptr;
      ctx_->PSSetShaderResources(0, 1, &srv);

      UINT stride = sizeof(VrmVertex), off = 0;
      ctx_->IASetVertexBuffers(0, 1, &pr.vb, &stride, &off);
      ctx_->IASetIndexBuffer(pr.ib, DXGI_FORMAT_R32_UINT, 0);
      ctx_->DrawIndexed(pr.n_idx, 0, 0);
    }
  }

  void draw_lines(const std::vector<LineVert>& verts, const XMMATRIX& vp, bool ignore_depth = true) {
    if (verts.empty()) return;
    size_t n = std::min<size_t>(verts.size(), 8192);
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (FAILED(ctx_->Map(line_vb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) return;
    std::memcpy(ms.pData, verts.data(), n * sizeof(LineVert));
    ctx_->Unmap(line_vb_, 0);

    FrameCB fcb{}; XMStoreFloat4x4(&fcb.viewProj, vp); XMStoreFloat4x4(&fcb.instWorld, XMMatrixIdentity());
    if (SUCCEEDED(ctx_->Map(cb_frame_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
      std::memcpy(ms.pData, &fcb, sizeof(fcb)); ctx_->Unmap(cb_frame_, 0);
    }
    ctx_->IASetInputLayout(il_line_);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    ctx_->VSSetShader(vs_line_, nullptr, 0);
    ctx_->PSSetShader(ps_line_, nullptr, 0);
    ctx_->VSSetConstantBuffers(0, 1, &cb_frame_);
    ctx_->OMSetDepthStencilState(ignore_depth ? dss_nodepth_ : dss_depth_, 0);
    float bf[4] = {0,0,0,0};
    ctx_->OMSetBlendState(bs_alpha_, bf, 0xFFFFFFFF);
    UINT stride = sizeof(LineVert), off = 0;
    ctx_->IASetVertexBuffers(0, 1, &line_vb_, &stride, &off);
    ctx_->Draw(static_cast<UINT>(n), 0);
  }

  void readback_bgra(std::vector<uint8_t>& out_bgra) {
    out_bgra.resize(kW * kH * 4);
    ctx_->CopyResource(stg_tex_, rt_tex_);
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (SUCCEEDED(ctx_->Map(stg_tex_, 0, D3D11_MAP_READ, 0, &ms))) {
      for (int y = 0; y < kH; ++y)
        std::memcpy(out_bgra.data() + y * kW * 4, static_cast<const uint8_t*>(ms.pData) + y * ms.RowPitch, kW * 4);
      ctx_->Unmap(stg_tex_, 0);
    }
  }

 private:
  bool compile_shaders() {
    const char* mesh_hlsl = R"(
      cbuffer FrameCB : register(b0) {
        row_major float4x4 gVP;
        row_major float4x4 gInst;
        float4 gBaseColor;
        float4 gLightAlpha;
        float4 gCamHasTex;
      };
      cbuffer BoneCB : register(b1) { row_major float4x4 gBones[128]; };
      Texture2D gTex : register(t0);
      SamplerState gSamp : register(s0);
      struct VSIn {
        float3 pos : POSITION; float3 nrm : NORMAL; float2 uv : TEXCOORD0;
        uint4 jnt : BLENDINDICES0; float4 wgt : BLENDWEIGHT0;
      };
      struct PSIn { float4 pos : SV_POSITION; float3 wn : TEXCOORD0; float2 uv : TEXCOORD1; float3 wp : TEXCOORD2; };
      PSIn VSMain(VSIn i) {
        float wsum = i.wgt.x + i.wgt.y + i.wgt.z + i.wgt.w;
        float4x4 sk = (wsum > 0.001f) ? (gBones[i.jnt.x]*i.wgt.x + gBones[i.jnt.y]*i.wgt.y + gBones[i.jnt.z]*i.wgt.z + gBones[i.jnt.w]*i.wgt.w) : float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);
        float4 sp = mul(float4(i.pos, 1.0f), sk);
        float4 wp = mul(sp, gInst);
        float3 sn = mul(i.nrm, (float3x3)sk);
        float3 wn = normalize(mul(sn, (float3x3)gInst));
        PSIn o; o.pos = mul(wp, gVP); o.wn = wn; o.uv = i.uv; o.wp = wp.xyz;
        return o;
      }
      float4 PSMain(PSIn i) : SV_TARGET {
        float4 tc = (gCamHasTex.w > 0.5f) ? gTex.Sample(gSamp, i.uv) : float4(1,1,1,1);
        float3 albedo = tc.rgb * gBaseColor.rgb;
        float3 N = normalize(i.wn);
        float3 L = normalize(gLightAlpha.xyz);
        float3 V = normalize(gCamHasTex.xyz - i.wp);
        float ndl = dot(N, L);
        float toon = smoothstep(-0.15f, 0.35f, ndl);
        float rim = pow(1.0f - saturate(abs(dot(N, V))), 3.0f) * 0.22f;
        float3 col = albedo * (0.64f + 0.42f * toon) + float3(0.85f, 0.90f, 1.0f) * rim;
        return float4(saturate(col), gLightAlpha.w);
      }
    )";
    const char* line_hlsl = R"(
      cbuffer FrameCB : register(b0) { row_major float4x4 gVP; row_major float4x4 gInst; float4 a,b,c; };
      struct VSIn { float3 pos : POSITION; float4 col : COLOR0; };
      struct PSIn { float4 pos : SV_POSITION; float4 col : COLOR0; };
      PSIn VSMain(VSIn i) { PSIn o; o.pos = mul(float4(i.pos, 1.0f), gVP); o.col = i.col; return o; }
      float4 PSMain(PSIn i) : SV_TARGET { return i.col; }
    )";

    ID3DBlob *vsb = nullptr, *psb = nullptr, *err = nullptr;
    if (FAILED(D3DCompile(mesh_hlsl, std::strlen(mesh_hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vsb, &err))) return false;
    dev_->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs_mesh_);
    D3D11_INPUT_ELEMENT_DESC ied[5] = {
      {"POSITION",0,DXGI_FORMAT_R32G32B32_FLOAT,0,0,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"NORMAL",0,DXGI_FORMAT_R32G32B32_FLOAT,0,12,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"TEXCOORD",0,DXGI_FORMAT_R32G32_FLOAT,0,24,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"BLENDINDICES",0,DXGI_FORMAT_R16G16B16A16_UINT,0,32,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"BLENDWEIGHT",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,40,D3D11_INPUT_PER_VERTEX_DATA,0}
    };
    dev_->CreateInputLayout(ied, 5, vsb->GetBufferPointer(), vsb->GetBufferSize(), &il_mesh_);
    vsb->Release();
    if (FAILED(D3DCompile(mesh_hlsl, std::strlen(mesh_hlsl), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0, &psb, &err))) return false;
    dev_->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps_mesh_);
    psb->Release();

    if (FAILED(D3DCompile(line_hlsl, std::strlen(line_hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vsb, &err))) return false;
    dev_->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs_line_);
    D3D11_INPUT_ELEMENT_DESC lied[2] = {
      {"POSITION",0,DXGI_FORMAT_R32G32B32_FLOAT,0,0,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"COLOR",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,12,D3D11_INPUT_PER_VERTEX_DATA,0}
    };
    dev_->CreateInputLayout(lied, 2, vsb->GetBufferPointer(), vsb->GetBufferSize(), &il_line_);
    vsb->Release();
    if (FAILED(D3DCompile(line_hlsl, std::strlen(line_hlsl), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0, &psb, &err))) return false;
    dev_->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps_line_);
    psb->Release();

    D3D11_BUFFER_DESC cbd{}; cbd.Usage = D3D11_USAGE_DYNAMIC; cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    cbd.ByteWidth = sizeof(FrameCB); dev_->CreateBuffer(&cbd, nullptr, &cb_frame_);
    cbd.ByteWidth = sizeof(BoneCB); dev_->CreateBuffer(&cbd, nullptr, &cb_bones_);
    D3D11_BUFFER_DESC lbd{}; lbd.Usage = D3D11_USAGE_DYNAMIC; lbd.BindFlags = D3D11_BIND_VERTEX_BUFFER; lbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    lbd.ByteWidth = sizeof(LineVert) * 8192; dev_->CreateBuffer(&lbd, nullptr, &line_vb_);

    D3D11_SAMPLER_DESC sd{}; sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    dev_->CreateSamplerState(&sd, &samp_);
    D3D11_RASTERIZER_DESC rsd{}; rsd.FillMode = D3D11_FILL_SOLID; rsd.CullMode = D3D11_CULL_NONE; rsd.DepthClipEnable = TRUE;
    dev_->CreateRasterizerState(&rsd, &rs_nocull_);
    D3D11_BLEND_DESC bsd{}; bsd.RenderTarget[0].BlendEnable = TRUE;
    bsd.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA; bsd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    bsd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD; bsd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    bsd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO; bsd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bsd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev_->CreateBlendState(&bsd, &bs_alpha_);
    D3D11_DEPTH_STENCIL_DESC dsd{}; dsd.DepthEnable = TRUE; dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL; dsd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    dev_->CreateDepthStencilState(&dsd, &dss_depth_);
    dsd.DepthEnable = FALSE; dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    dev_->CreateDepthStencilState(&dsd, &dss_nodepth_);
    return true;
  }

  bool load_pack(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8]; f.read(magic, 8);
    uint32_t nn, ns, ni, nm, np;
    f.read(reinterpret_cast<char*>(&nn), 4); f.read(reinterpret_cast<char*>(&ns), 4);
    f.read(reinterpret_cast<char*>(&ni), 4); f.read(reinterpret_cast<char*>(&nm), 4);
    f.read(reinterpret_cast<char*>(&np), 4);
    nodes.resize(nn);
    for (uint32_t i = 0; i < nn; ++i) {
      f.read(reinterpret_cast<char*>(&nodes[i].parent), 4);
      f.read(reinterpret_cast<char*>(&nodes[i].t), 12);
      f.read(reinterpret_cast<char*>(&nodes[i].r), 16);
      f.read(reinterpret_cast<char*>(&nodes[i].s), 12);
    }
    skins.resize(ns);
    for (uint32_t i = 0; i < ns; ++i) {
      uint32_t nj = 0; f.read(reinterpret_cast<char*>(&nj), 4);
      skins[i].joints.resize(nj); f.read(reinterpret_cast<char*>(skins[i].joints.data()), nj * 4);
      skins[i].ibms.resize(nj); f.read(reinterpret_cast<char*>(skins[i].ibms.data()), nj * 64);
    }
    tex_srvs.resize(ni, nullptr);
    for (uint32_t i = 0; i < ni; ++i) {
      uint32_t w = 0, h = 0; f.read(reinterpret_cast<char*>(&w), 4); f.read(reinterpret_cast<char*>(&h), 4);
      std::vector<uint8_t> pix(w * h * 4); f.read(reinterpret_cast<char*>(pix.data()), pix.size());
      D3D11_TEXTURE2D_DESC td{}; td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
      td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      D3D11_SUBRESOURCE_DATA init{pix.data(), w * 4, 0};
      ID3D11Texture2D* tex = nullptr;
      if (SUCCEEDED(dev_->CreateTexture2D(&td, &init, &tex))) {
        dev_->CreateShaderResourceView(tex, nullptr, &tex_srvs[i]);
        tex->Release();
      }
    }
    mats.resize(nm);
    for (uint32_t i = 0; i < nm; ++i) {
      f.read(reinterpret_cast<char*>(&mats[i].img_idx), 4);
      f.read(reinterpret_cast<char*>(&mats[i].alpha_mode), 4);
      f.read(reinterpret_cast<char*>(&mats[i].double_sided), 4);
      f.read(reinterpret_cast<char*>(&mats[i].alpha_cut), 4);
      f.read(reinterpret_cast<char*>(&mats[i].bcf), 16);
    }
    prims.resize(np);
    for (uint32_t i = 0; i < np; ++i) {
      f.read(reinterpret_cast<char*>(&prims[i].skin_idx), 4);
      f.read(reinterpret_cast<char*>(&prims[i].mat_idx), 4);
      f.read(reinterpret_cast<char*>(&prims[i].n_verts), 4);
      f.read(reinterpret_cast<char*>(&prims[i].n_idx), 4);
      std::vector<VrmVertex> vb(prims[i].n_verts);
      std::vector<uint32_t> ib(prims[i].n_idx);
      f.read(reinterpret_cast<char*>(vb.data()), vb.size() * sizeof(VrmVertex));
      f.read(reinterpret_cast<char*>(ib.data()), ib.size() * 4);
      D3D11_BUFFER_DESC vbd{}; vbd.ByteWidth = static_cast<UINT>(vb.size() * sizeof(VrmVertex)); vbd.Usage = D3D11_USAGE_IMMUTABLE; vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
      D3D11_SUBRESOURCE_DATA vinit{vb.data(), 0, 0};
      dev_->CreateBuffer(&vbd, &vinit, &prims[i].vb);
      D3D11_BUFFER_DESC ibd{}; ibd.ByteWidth = static_cast<UINT>(ib.size() * 4); ibd.Usage = D3D11_USAGE_IMMUTABLE; ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
      D3D11_SUBRESOURCE_DATA iinit{ib.data(), 0, 0};
      dev_->CreateBuffer(&ibd, &iinit, &prims[i].ib);
    }
    return true;
  }

  ID3D11Device* dev_ = nullptr; ID3D11DeviceContext* ctx_ = nullptr;
  ID3D11Texture2D *rt_tex_ = nullptr, *stg_tex_ = nullptr, *ds_tex_ = nullptr;
  ID3D11RenderTargetView* rtv_ = nullptr; ID3D11DepthStencilView* dsv_ = nullptr;
  ID3D11VertexShader *vs_mesh_ = nullptr, *vs_line_ = nullptr;
  ID3D11PixelShader *ps_mesh_ = nullptr, *ps_line_ = nullptr;
  ID3D11InputLayout *il_mesh_ = nullptr, *il_line_ = nullptr;
  ID3D11Buffer *cb_frame_ = nullptr, *cb_bones_ = nullptr, *line_vb_ = nullptr;
  ID3D11SamplerState* samp_ = nullptr; ID3D11RasterizerState* rs_nocull_ = nullptr;
  ID3D11BlendState* bs_alpha_ = nullptr; ID3D11DepthStencilState *dss_depth_ = nullptr, *dss_nodepth_ = nullptr;
};

bool load_physics_assets(std::vector<BoneSdf>& sdfs, std::vector<SpringNode>& nodes) {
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
  for (uint32_t b = 0; b < onb; ++b) {
    uint32_t nt = 0; float ylo = 0, yhi = 0;
    fora.read(reinterpret_cast<char*>(&nt), 4); fora.read(reinterpret_cast<char*>(&ylo), 4); fora.read(reinterpret_cast<char*>(&yhi), 4);
    std::vector<OracleTri> tris(nt); fora.read(reinterpret_cast<char*>(tris.data()), nt * sizeof(OracleTri));
    float rmax = sdfs[b].r_broad;
    for (const auto& t : tris) rmax = std::max({rmax, std::hypot(t.v0.x, t.v0.z), std::hypot(t.v1.x, t.v1.z), std::hypot(t.v2.x, t.v2.z)});
    sdfs[b].r_exact_max = rmax; sdfs[b].y_exact_lo = ylo; sdfs[b].y_exact_hi = yhi;
  }
  return true;
}

std::vector<LineVert> build_bone_lines(const AvatarState& av, const std::vector<SpringNode>& sp_nodes) {
  std::vector<LineVert> lv;
  for (const auto& bp : av.cur_bones) {
    lv.push_back({bp.a.x, bp.a.y, bp.a.z, 0.1f, 0.95f, 1.0f, 1.0f});
    lv.push_back({bp.b.x, bp.b.y, bp.b.z, 0.1f, 0.95f, 1.0f, 1.0f});
  }
  for (size_t s = 0; s < sp_nodes.size(); ++s) {
    const auto& nd = sp_nodes[s];
    const auto& bp = av.cur_bones[nd.anchor_bone];
    Vec3 pp = (nd.parent_slot >= 0) ? av.pos[nd.parent_slot] : (bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z);
    bool pen = av.prev_pen[s] > 0.002f;
    float r = pen ? 1.0f : 1.0f, g = pen ? 0.15f : 0.72f, b = pen ? 0.15f : 0.15f;
    lv.push_back({pp.x, pp.y, pp.z, r, g, b, 1.0f});
    lv.push_back({av.pos[s].x, av.pos[s].y, av.pos[s].z, r, g, b, 1.0f});
  }
  return lv;
}

XMMATRIX make_vp(XMFLOAT3 eye, XMFLOAT3 at, float aspect, float fov_deg = 40.0f) {
  XMMATRIX V = XMMatrixLookAtRH(XMLoadFloat3(&eye), XMLoadFloat3(&at), XMVectorSet(0, 1, 0, 0));
  XMMATRIX P = XMMatrixPerspectiveFovRH(XMConvertToRadians(fov_deg), aspect, 0.05f, 100.0f);
  return V * P;
}

} // namespace

int main(int argc, char** argv) {
  std::string mode = (argc > 1) ? argv[1] : "--baseline";
  const std::string ev_dir = "./bench/v049_real_vrm_visual_remediation/evidence";
  const std::string cache_dir = "./bench/v049_real_vrm_visual_remediation/cache";
  const std::string vid_dir = ev_dir + "/videos";
  std::filesystem::create_directories(vid_dir);

  D3D11VrmRenderer ren;
  if (!ren.init_d3d11_and_load(cache_dir + "/deltamon_v12_d3d11_pack.bin")) {
    std::cerr << "FATAL: D3D11 VRM renderer init failed\n"; return 1;
  }
  std::vector<BoneSdf> sdfs; std::vector<SpringNode> sp_nodes;
  if (!load_physics_assets(sdfs, sp_nodes)) { std::cerr << "FATAL: Physics assets failed\n"; return 2; }

  std::vector<uint8_t> bgra;
  std::vector<XMFLOAT4X4> wm;

  if (mode == "--baseline") {
    // Render 8-view single-avatar verification (4x2 grid inside 1280x720) -> raw BGRA for Python PNG save!
    ren.begin_frame(0.14f, 0.17f, 0.24f);
    DanceAngles rest_ang{};
    ren.build_posed_nodes(rest_ang, nullptr, sp_nodes, wm, true);
    struct View { XMFLOAT3 eye, at; float fov; };
    const View views[8] = {
      {{0.0f, 0.85f, 2.2f},  {0.0f, 0.82f, 0.0f}, 38.0f}, // FRONT
      {{0.0f, 0.85f, -2.2f}, {0.0f, 0.82f, 0.0f}, 38.0f}, // BACK
      {{-2.2f, 0.85f, 0.0f}, {0.0f, 0.82f, 0.0f}, 38.0f}, // LEFT
      {{2.2f, 0.85f, 0.0f},  {0.0f, 0.82f, 0.0f}, 38.0f}, // RIGHT
      {{1.4f, 1.00f, 1.6f},  {0.0f, 0.82f, 0.0f}, 38.0f}, // THREE_QUARTER
      {{0.0f, 0.90f, 2.8f},  {0.0f, 0.78f, 0.0f}, 42.0f}, // FULL_BODY
      {{0.0f, 1.46f, 0.65f}, {0.0f, 1.43f, 0.0f}, 32.0f}, // FACE_DETAIL
      {{0.35f, 1.25f, 0.85f},{0.0f, 1.22f, 0.0f}, 34.0f}  // JOINT_DETAIL
    };
    for (int i = 0; i < 8; ++i) {
      int r = i / 4, c = i % 4;
      ren.set_viewport(c * 320.0f, r * 360.0f, 320.0f, 360.0f);
      ren.draw_avatar(wm, XMMatrixIdentity(), make_vp(views[i].eye, views[i].at, 320.0f/360.0f, views[i].fov), views[i].eye, 1.0f);
    }
    ren.readback_bgra(bgra);
    std::ofstream bf(cache_dir + "/single_avatar_8view.bgra", std::ios::binary);
    bf.write(reinterpret_cast<const char*>(bgra.data()), bgra.size());

    // Reference comparison: Left = Bind Pose, Right = Live Skinned Dance Pose with real SpringBone physics
    AvatarState av; av.init(0, 0.0f, 5, sdfs, sp_nodes);
    for (int f = 0; f < 30; ++f) av.step(sdfs, sp_nodes, f * kDt, CM_ATG_SDF, 1.0f);
    std::vector<XMFLOAT4X4> wm_dance;
    ren.build_posed_nodes(eval_dance_angles(5, 30 * kDt, 1.0f), &av, sp_nodes, wm_dance, false);
    ren.begin_frame(0.14f, 0.17f, 0.24f);
    ren.set_viewport(0, 0, 640, 720);
    ren.draw_avatar(wm, XMMatrixIdentity(), make_vp({0.0f, 0.90f, 2.2f}, {0.0f, 0.85f, 0.0f}, 640.0f/720.0f, 38.0f), {0.0f, 0.90f, 2.2f}, 1.0f);
    ren.set_viewport(640, 0, 640, 720);
    ren.draw_avatar(wm_dance, XMMatrixIdentity(), make_vp({0.0f, 0.90f, 2.2f}, {0.0f, 0.85f, 0.0f}, 640.0f/720.0f, 38.0f), {0.0f, 0.90f, 2.2f}, 1.0f);
    ren.readback_bgra(bgra);
    std::ofstream cf(cache_dir + "/single_avatar_ref_cmp.bgra", std::ios::binary);
    cf.write(reinterpret_cast<const char*>(bgra.data()), bgra.size());
    std::cout << "BASELINE_D3D11_OK\n";
    return 0;
  }

  // ==========================================================================
  // --all-videos: Render ALL 10 Required Authentic Deltamon MP4 Videos (120f = 2.0s @ 60fps each)
  // ==========================================================================
  ExactCorePool pool(8);
  const int kFrames = 120; // 2.0s @ 60fps -> crisp, fast, authentic 10-video showcase
  struct VidMeta { std::string name; int av; double phys_avg_ms, ren_avg_ms; };
  std::vector<VidMeta> vmetas;

  auto open_mp4 = [&](const std::string& mp4_path) -> FILE* {
    std::string cmd = ".\\bench\\mf_mp4_encoder.exe \"" + mp4_path + "\" 1280 720 60 " + std::to_string(kFrames);
    return _popen(cmd.c_str(), "wb");
  };

  // 1..3: Multi-Avatar Authentic Deltamon Dance Videos (250, 400, 500)
  // Camera plan: f0..39 = CLOSE_CHARACTER_VIEW (face/outfit/hair), f40..79 = MID_RANGE_GROUP_VIEW, f80..119 = WIDE_FLEET_VIEW
  auto render_fleet = [&](int n_av, const std::string& fname) {
    std::vector<AvatarState> crowd(n_av);
    for (int i = 0; i < n_av; ++i) crowd[i].init(i, i * 0.037f, i % 6, sdfs, sp_nodes);
    int cols = static_cast<int>(std::ceil(std::sqrt(n_av * 1.4)));
    int rows = static_cast<int>(std::ceil(static_cast<double>(n_av) / cols));
    FILE* pipe = open_mp4(vid_dir + "/" + fname);
    if (!pipe) { std::cerr << "FATAL: pipe failed " << fname << "\n"; return; }
    double p_sum = 0, r_sum = 0;
    std::array<std::vector<XMFLOAT4X4>, 6> grp_wm;
    for (int f = 0; f < kFrames; ++f) {
      float t = f * kDt;
      std::atomic<int> nxt{0};
      double tp0 = now_ns();
      pool.run([&, t](int) {
        for (;;) {
          int k0 = nxt.fetch_add(8, std::memory_order_relaxed); if (k0 >= n_av) break;
          int k1 = std::min(n_av, k0 + 8);
          for (int k = k0; k < k1; ++k) crowd[k].step(sdfs, sp_nodes, t, CM_ATG_SDF, 1.0f);
        }
      });
      p_sum += (now_ns() - tp0) * 1e-6;

      double tr0 = now_ns();
      for (int g = 0; g < 6; ++g)
        ren.build_posed_nodes(eval_dance_angles(g, t + g * 0.037f, 1.0f), &crowd[g], sp_nodes, grp_wm[g], false);

      ren.begin_frame(0.11f, 0.14f, 0.21f);
      XMFLOAT3 eye, at;
      float yaw = (f / static_cast<float>(kFrames)) * 0.35f;
      if (f < 40) {
        // CLOSE_CHARACTER_VIEW: Hero Avatar #0 face, hair, outfit
        eye = {0.45f * std::sin(yaw * 2.0f), 1.25f, 1.25f};
        at  = {0.0f, 1.15f, 0.0f};
        XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW) / kH, 36.0f);
        ren.draw_avatar(grp_wm[0], XMMatrixIdentity(), vp, eye, 1.0f);
      } else if (f < 80) {
        // MID_RANGE_GROUP_VIEW: 15 textured Deltamons dancing together
        eye = {1.5f * std::sin(yaw * 1.5f), 1.55f, 4.6f};
        at  = {0.0f, 0.90f, -1.2f};
        XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW) / kH, 42.0f);
        for (int i = 0; i < std::min(n_av, 24); ++i) {
          int rr = i / 6, cc = i % 6;
          XMMATRIX inst = XMMatrixTranslation((cc - 2.5f) * 1.05f, 0.0f, -rr * 1.25f);
          ren.draw_avatar(grp_wm[i % 6], inst, vp, eye, 1.0f);
        }
      } else {
        // WIDE_FLEET_VIEW: Full N authentic textured Deltamons!
        float dist = 7.0f + rows * 0.72f;
        eye = {dist * 0.22f * std::sin(yaw * 2.0f), 3.6f + rows * 0.22f, dist};
        at  = {0.0f, 0.8f, -rows * 0.45f};
        XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW) / kH, 46.0f);
        for (int i = 0; i < n_av; ++i) {
          int rr = i / cols, cc = i % cols;
          XMMATRIX inst = XMMatrixTranslation((cc - cols * 0.5f + 0.5f) * 1.15f, 0.0f, -rr * 1.15f);
          ren.draw_avatar(grp_wm[i % 6], inst, vp, eye, 1.0f);
        }
      }
      ren.readback_bgra(bgra);
      r_sum += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vmetas.push_back({fname, n_av, p_sum / kFrames, r_sum / kFrames});
    std::cout << "MP4_DONE " << fname << " phys_avg=" << std::fixed << std::setprecision(2) << (p_sum/kFrames)
              << "ms ren_avg=" << (r_sum/kFrames) << "ms\n";
  };

  render_fleet(250, "deltamon_dance_250.mp4");
  render_fleet(400, "deltamon_dance_400.mp4");
  render_fleet(500, "deltamon_dance_500_short_burst.mp4");

  // 4..7: Bone & SpringBone Explanation Videos (T05)
  auto render_bone_mode = [&](const std::string& fname, int bmode) {
    // bmode: 0=BONE_OVERLAY, 1=TRANSPARENT_MESH, 2=SPRINGBONE_CLOSEUP, 3=SPLIT_MODEL_AND_SKELETON
    AvatarState av; av.init(0, 0.0f, 5, sdfs, sp_nodes);
    FILE* pipe = open_mp4(vid_dir + "/" + fname);
    if (!pipe) return;
    double p_sum = 0, r_sum = 0;
    for (int f = 0; f < kFrames; ++f) {
      float t = f * kDt;
      double tp0 = now_ns();
      av.step(sdfs, sp_nodes, t, CM_ATG_SDF, 1.0f);
      p_sum += (now_ns() - tp0) * 1e-6;

      double tr0 = now_ns();
      ren.build_posed_nodes(eval_dance_angles(5, t, 1.0f), &av, sp_nodes, wm, false);
      auto lines = build_bone_lines(av, sp_nodes);
      ren.begin_frame(0.10f, 0.13f, 0.19f);
      float ang = 0.25f * std::sin(t * 1.5f);
      if (bmode == 0) {
        XMFLOAT3 eye{2.1f * std::sin(ang), 1.05f, 2.1f * std::cos(ang)}, at{0, 0.90f, 0};
        XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW) / kH, 38.0f);
        ren.draw_avatar(wm, XMMatrixIdentity(), vp, eye, 1.0f);
        ren.draw_lines(lines, vp, true);
      } else if (bmode == 1) {
        XMFLOAT3 eye{2.1f * std::sin(ang), 1.05f, 2.1f * std::cos(ang)}, at{0, 0.90f, 0};
        XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW) / kH, 38.0f);
        ren.draw_lines(lines, vp, false);
        ren.draw_avatar(wm, XMMatrixIdentity(), vp, eye, 0.38f);
      } else if (bmode == 2) {
        XMFLOAT3 eye{0.85f * std::sin(ang), 1.32f, 0.95f * std::cos(ang)}, at{0, 1.25f, 0};
        XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW) / kH, 34.0f);
        ren.draw_avatar(wm, XMMatrixIdentity(), vp, eye, 1.0f);
        ren.draw_lines(lines, vp, true);
      } else {
        XMFLOAT3 eye{0.0f, 1.00f, 2.25f}, at{0, 0.88f, 0};
        XMMATRIX vp = make_vp(eye, at, 640.0f / 720.0f, 38.0f);
        ren.set_viewport(0, 0, 640, 720);
        ren.draw_avatar(wm, XMMatrixIdentity(), vp, eye, 1.0f);
        ren.set_viewport(640, 0, 640, 720);
        ren.draw_lines(lines, vp, true);
      }
      ren.readback_bgra(bgra);
      r_sum += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vmetas.push_back({fname, 1, p_sum / kFrames, r_sum / kFrames});
    std::cout << "MP4_DONE " << fname << " phys_avg=" << std::fixed << std::setprecision(2) << (p_sum/kFrames)
              << "ms ren_avg=" << (r_sum/kFrames) << "ms\n";
  };

  render_bone_mode("deltamon_bone_overlay.mp4", 0);
  render_bone_mode("deltamon_transparent_bone_motion.mp4", 1);
  render_bone_mode("deltamon_springbone_closeup.mp4", 2);
  render_bone_mode("deltamon_model_skeleton_split.mp4", 3);

  // 8..10: Collision Before/After Real Model Comparisons (T06)
  auto render_cmp = [&](const std::string& fname, int mid, float amp, CollisionMode cmL, CollisionMode cmR, XMFLOAT3 eye, XMFLOAT3 at, float fov) {
    AvatarState avL, avR;
    avL.init(0, 0.0f, mid, sdfs, sp_nodes);
    avR.init(0, 0.0f, mid, sdfs, sp_nodes);
    FILE* pipe = open_mp4(vid_dir + "/" + fname);
    if (!pipe) return;
    double p_sum = 0, r_sum = 0;
    std::vector<XMFLOAT4X4> wmL, wmR;
    for (int f = 0; f < kFrames; ++f) {
      float t = f * kDt;
      double tp0 = now_ns();
      avL.step(sdfs, sp_nodes, t, cmL, amp);
      avR.step(sdfs, sp_nodes, t, cmR, amp);
      p_sum += (now_ns() - tp0) * 1e-6;

      double tr0 = now_ns();
      DanceAngles da = eval_dance_angles(mid, t, amp);
      ren.build_posed_nodes(da, &avL, sp_nodes, wmL, false);
      ren.build_posed_nodes(da, &avR, sp_nodes, wmR, false);
      ren.begin_frame(0.11f, 0.14f, 0.20f);
      XMMATRIX vp = make_vp(eye, at, 640.0f / 720.0f, fov);
      ren.set_viewport(0, 0, 640, 720);
      ren.draw_avatar(wmL, XMMatrixIdentity(), vp, eye, 1.0f);
      ren.draw_lines(build_bone_lines(avL, sp_nodes), vp, true);
      ren.set_viewport(640, 0, 640, 720);
      ren.draw_avatar(wmR, XMMatrixIdentity(), vp, eye, 1.0f);
      ren.draw_lines(build_bone_lines(avR, sp_nodes), vp, true);
      ren.readback_bgra(bgra);
      r_sum += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vmetas.push_back({fname, 2, p_sum / kFrames, r_sum / kFrames});
    std::cout << "MP4_DONE " << fname << " phys_avg=" << std::fixed << std::setprecision(2) << (p_sum/kFrames)
              << "ms ren_avg=" << (r_sum/kFrames) << "ms\n";
  };

  render_cmp("deltamon_collision_before_after.mp4", 5, 1.0f, CM_NO_COLLIDER, CM_ATG_SDF, {0.0f, 1.05f, 2.05f}, {0.0f, 0.95f, 0.0f}, 38.0f);
  render_cmp("deltamon_collision_joint_closeup.mp4", 1, 1.6f, CM_AUTO_CAPSULE, CM_ATG_SDF, {0.25f, 1.32f, 0.90f}, {0.0f, 1.28f, 0.0f}, 34.0f);
  render_cmp("deltamon_collision_thin_shell.mp4", 5, 2.5f, CM_NO_COLLIDER, CM_ATG_SDF, {0.15f, 1.10f, 1.35f}, {0.0f, 1.05f, 0.0f}, 36.0f);

  std::ofstream jf(cache_dir + "/v049r2_render_telemetry.json");
  jf << std::fixed << std::setprecision(3) << "{\n  \"videos\": [\n";
  for (size_t i = 0; i < vmetas.size(); ++i) {
    jf << "    {\"video\": \"" << vmetas[i].name << "\", \"avatars\": " << vmetas[i].av
       << ", \"frames\": " << kFrames << ", \"playback_fps\": 60"
       << ", \"physics_avg_ms\": " << vmetas[i].phys_avg_ms
       << ", \"render_avg_ms\": " << vmetas[i].ren_avg_ms << "}" << (i + 1 < vmetas.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";
  return 0;
}
