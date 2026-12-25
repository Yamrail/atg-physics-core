// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.4.9 R4 — Broadcast Cinematography, Synchronized HUD,
// Contract-Duration Multi-Scene Rebuild (8 Videos, 204.5s Total, 1280x720 @ 30fps H.264).
// Uses real deltamon_v1.2.vrm (MToon D3D11), real Quaternius CC0 UAL1_Standard.fbx (16 clips),
// and frozen CPU-only AVX2 physics (ExactCorePool 8T).
// INV-001..INV-010: Real physics only, persistent top/bottom HUD, zero raw ray clutter,
// honest disclosure of KI-001_NECKTIE_BEHAVIOR / NECK_JOINT / HIGH_VELOCITY_THIN_SHELL.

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
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "hud_font_5x7.hpp"

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

using namespace DirectX;

namespace {

constexpr int kW = 1280;
constexpr int kH = 720;
constexpr int kFps = 30;
constexpr int kSdfRes = 16;
constexpr float kDt = 0.0166666667f; // Physics always steps at exact 60 Hz!
constexpr float kShellThickM = 0.003f;
constexpr float kSdf16ErrBoundM = 0.006f;
constexpr float kMuT = 0.55f;
constexpr float kMaxProjStepM = 0.025f;

inline double now_ns() noexcept {
  static LARGE_INTEGER freq = []() { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return static_cast<double>(c.QuadPart) * 1e9 / static_cast<double>(freq.QuadPart);
}
inline float smoothstep01(float x) noexcept { x = std::clamp(x, 0.0f, 1.0f); return x * x * (3.0f - 2.0f * x); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
inline float dot3(const Vec3& a, const Vec3& b) noexcept { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline float len3(const Vec3& a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(const Vec3& a) noexcept { float l = len3(a); return (l > 1e-6f) ? (a * (1.0f / l)) : Vec3{0, 1, 0}; }
inline Vec3 rotX(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {v.x, c*v.y - s*v.z, s*v.y + c*v.z}; }
inline Vec3 rotY(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {c*v.x + s*v.z, v.y, -s*v.x + c*v.z}; }
inline Vec3 rotZ(const Vec3& v, float a) noexcept { float c = std::cos(a), s = std::sin(a); return {c*v.x - s*v.y, s*v.x + c*v.y, v.z}; }

// ============================================================================
// Quaternius CC0 Retargeted Clip Library
// ============================================================================
static const char* kClipNames[16] = {
  "UAL_Dance_Loop", "UAL_Idle_Loop", "UAL_Idle_Talking", "UAL_Walk_Loop",
  "UAL_Walk_Formal", "UAL_Jog_Fwd_Loop", "UAL_Sprint_Loop", "UAL_Jump_Start",
  "UAL_Jump_Loop", "UAL_Jump_Land", "UAL_Interact", "UAL_Spell_Idle",
  "UAL_Spell_Shoot", "UAL_Punch_Jab", "UAL_Punch_Cross", "UAL_Crouch_Idle"
};

struct QFrame { float hip[3]; float rot[13][3]; };
struct QClip { std::vector<QFrame> frames; };
struct QMotionLib {
  std::vector<QClip> clips;
  bool load(const std::string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    char magic[8]; f.read(magic, 8);
    uint32_t nc = 0; f.read(reinterpret_cast<char*>(&nc), 4);
    clips.resize(nc);
    for (uint32_t i = 0; i < nc; ++i) {
      uint32_t nf = 0; f.read(reinterpret_cast<char*>(&nf), 4);
      clips[i].frames.resize(nf);
      f.read(reinterpret_cast<char*>(clips[i].frames.data()), nf * sizeof(QFrame));
    }
    return !clips.empty();
  }
  QFrame sample(int ci, float ts, float amp = 1.0f) const {
    const auto& cl = clips[ci % clips.size()];
    float fp = std::fmod(std::max(0.0f, ts) * 60.0f, static_cast<float>(cl.frames.size()));
    int i0 = static_cast<int>(fp) % static_cast<int>(cl.frames.size());
    int i1 = (i0 + 1) % static_cast<int>(cl.frames.size());
    float u = fp - std::floor(fp);
    QFrame o{};
    for (int k = 0; k < 3; ++k) o.hip[k] = (cl.frames[i0].hip[k]*(1-u) + cl.frames[i1].hip[k]*u) * amp;
    for (int s = 0; s < 13; ++s) for (int k = 0; k < 3; ++k) o.rot[s][k] = (cl.frames[i0].rot[s][k]*(1-u) + cl.frames[i1].rot[s][k]*u) * amp;
    return o;
  }
  QFrame blend(const QFrame& a, const QFrame& b, float w) const {
    QFrame o{};
    for (int k = 0; k < 3; ++k) o.hip[k] = a.hip[k]*(1-w) + b.hip[k]*w;
    for (int s = 0; s < 13; ++s) for (int k = 0; k < 3; ++k) o.rot[s][k] = a.rot[s][k]*(1-w) + b.rot[s][k]*w;
    return o;
  }
};

// ============================================================================
// Frozen CPU Physics Structures
// ============================================================================
struct BoneSdf {
  int32_t gltf_node = 0; Vec3 rest_a, rest_b, rest_ex, rest_ey, rest_ez; float len = 0.2f;
  float min_x = 0, min_y = 0, min_z = 0, max_x = 0, max_y = 0, max_z = 0;
  float inv_dx = 1, inv_dy = 1, inv_dz = 1;
  float r_broad = 0.15f, r_exact_max = 0.20f, y_exact_lo = -0.10f, y_exact_hi = 0.30f;
  alignas(32) float data[kSdfRes * kSdfRes * kSdfRes];
};
struct SpringNode {
  int32_t slot = 0, gltf_node = 0, parent_slot = -1, anchor_bone = 0; uint32_t col_mask = 0x7FFu;
  Vec3 anchor_local, rest_off; float rest_len = 0.04f, stiffness = 1.0f, drag = 0.4f, gravity = 0.15f, hit_r = 0.015f;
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

void eval_qframe_bones(const std::vector<BoneSdf>& sdfs, const QFrame& qf, std::vector<BonePose>& out) {
  auto r3 = [](const Vec3& v, const float r[3]) { return rotY(rotZ(rotX(v, r[0]), r[2]), r[1]); };
  float h0r[3] = {qf.rot[0][0]*0.3f, qf.rot[0][1]*0.3f, qf.rot[0][2]*0.3f};
  auto xf_h0 = [&](const Vec3& v) { return r3(v, h0r); };
  auto xf_t  = [&](const Vec3& v) { return xf_h0(r3(r3(v, qf.rot[1]), qf.rot[2])); };
  auto xf_hd = [&](const Vec3& v) { return xf_t(r3(r3(v, qf.rot[3]), qf.rot[4])); };
  auto xf_la = [&](const Vec3& v) { return xf_t(r3(v, qf.rot[5])); };
  auto xf_lf = [&](const Vec3& v) { return xf_la(r3(v, qf.rot[6])); };
  auto xf_ra = [&](const Vec3& v) { return xf_t(r3(v, qf.rot[7])); };
  auto xf_rf = [&](const Vec3& v) { return xf_ra(r3(v, qf.rot[8])); };
  auto xf_ll = [&](const Vec3& v) { return xf_h0(r3(v, qf.rot[9])); };
  auto xf_rl = [&](const Vec3& v) { return xf_h0(r3(v, qf.rot[11])); };
  Vec3 hip_a = sdfs[0].rest_a + Vec3{qf.hip[0], qf.hip[1], qf.hip[2]};
  auto set_b = [&](int i, const Vec3& pt, auto fn) {
    out[i].a = pt; out[i].ex = norm3(fn(sdfs[i].rest_ex)); out[i].ey = norm3(fn(sdfs[i].rest_ey)); out[i].ez = norm3(fn(sdfs[i].rest_ez));
    out[i].b = pt + out[i].ey * sdfs[i].len; out[i].r_broad = sdfs[i].r_broad; out[i].r_exact_max = sdfs[i].r_exact_max;
  };
  set_b(0, hip_a, xf_h0);
  set_b(1, hip_a + xf_h0(sdfs[1].rest_a - sdfs[0].rest_a), xf_t);
  set_b(2, out[1].a + xf_t(sdfs[2].rest_a - sdfs[1].rest_a), xf_hd);
  set_b(3, out[1].a + xf_t(sdfs[3].rest_a - sdfs[1].rest_a), xf_la);
  set_b(4, out[3].a + xf_la(sdfs[4].rest_a - sdfs[3].rest_a), xf_lf);
  set_b(5, out[1].a + xf_t(sdfs[5].rest_a - sdfs[1].rest_a), xf_ra);
  set_b(6, out[5].a + xf_ra(sdfs[6].rest_a - sdfs[5].rest_a), xf_rf);
  set_b(7, hip_a + xf_h0(sdfs[7].rest_a - sdfs[0].rest_a), xf_ll);
  set_b(8, hip_a + xf_h0(sdfs[8].rest_a - sdfs[0].rest_a), xf_rl);
  set_b(9, out[7].b, [&](const Vec3& v) { return xf_ll(r3(v, qf.rot[10])); });
  set_b(10, out[8].b, [&](const Vec3& v) { return xf_rl(r3(v, qf.rot[12])); });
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

enum CollisionMode { CM_NO_COLLIDER = 0, CM_ATG_SDF = 2 };

struct AvatarAgent {
  int id = 0, clip_a = 0, clip_b = 1;
  float phase = 0, tempo = 1.0f, amp = 1.0f, facing_yaw = 0.0f;
  std::vector<Vec3> pos, vel; std::vector<float> prev_pen;
  std::vector<BonePose> prev_bones, cur_bones;
  QFrame last_qf{};
  float max_pen_mm = 0.0f;
  int unres_cnt = 0;
  std::string contact_state = "SEPARATED";
  std::string oracle_verdict = "EXTERIOR_CLEAR";

  void init(int i, int ca, int cb, float ph, float tmp, float am, float fy,
            const QMotionLib& qlib, const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes) {
    id = i; clip_a = ca; clip_b = cb; phase = ph; tempo = tmp; amp = am; facing_yaw = fy;
    cur_bones.resize(sdfs.size()); prev_bones.resize(sdfs.size());
    last_qf = qlib.sample(clip_a, phase, amp);
    eval_qframe_bones(sdfs, last_qf, cur_bones); prev_bones = cur_bones;
    pos.resize(nodes.size()); vel.assign(nodes.size(), {0,0,0}); prev_pen.assign(nodes.size(), 0.0f);
    for (size_t s = 0; s < nodes.size(); ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      pos[s] = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z + nd.rest_off;
    }
  }

  void step(const QMotionLib& qlib, const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes,
            float t, CollisionMode cm = CM_ATG_SDF) {
    prev_bones = cur_bones;
    float lt = t * tempo + phase;
    QFrame qa = qlib.sample(clip_a, lt, amp);
    QFrame qb = qlib.sample(clip_b, lt * 0.94f + 0.4f, amp);
    float cyc = std::fmod(t, 4.0f);
    float bw = smoothstep01((cyc - 1.8f) / 0.8f) * (1.0f - smoothstep01((cyc - 3.2f) / 0.8f));
    last_qf = qlib.blend(qa, qb, bw);
    eval_qframe_bones(sdfs, last_qf, cur_bones);
    for (size_t b = 0; b < cur_bones.size(); ++b) {
      cur_bones[b].va = (cur_bones[b].a - prev_bones[b].a) * (1.0f / kDt);
      cur_bones[b].vb = (cur_bones[b].b - prev_bones[b].b) * (1.0f / kDt);
    }
    const float target_t = kShellThickM + 0.004f;
    static const int kCoreFirst[11] = {0, 1, 2, 7, 8, 9, 10, 3, 5, 4, 6};
    float mp = 0.0f; int uc = 0; bool any_contact = false; bool any_allow_ov = false;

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
        float max_p = 0.0f;
        for (int b = 0; b < 11; ++b) {
          if (!(nd.col_mask & (1u << b))) continue;
          float phi = 0; Vec3 nn{}; sample_sdf_16_safe(sdfs[b], cur_bones[b], pos[s], phi, nn);
          max_p = std::max(max_p, target_t - phi);
        }
        prev_pen[s] = max_p; mp = std::max(mp, max_p);
        if (max_p > 0.002f) { uc++; any_contact = true; }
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
        float st = len3(vel[s] - (cb.va*(1.0f - u) + cb.vb*u)) * kDt;
        float ly = dot3(rl, cb.ey), lx = dot3(rl, cb.ex), lz = dot3(rl, cb.ez);
        float rex = cb.r_exact_max + target_t + kSdf16ErrBoundM + st + 0.020f;
        bool oy = (ly < sdfs[b].y_exact_lo - 0.030f - st) || (ly > sdfs[b].y_exact_hi + 0.030f + st);
        if ((oy || (lx*lx + lz*lz > rex*rex)) && prev_pen[s] <= 0.0f) continue;
        active_mask |= (1u << b); cand_count++;
        float hl = cb.r_broad + target_t + kSdf16ErrBoundM + 0.004f;
        if (dot3(rv, rv) <= hl*hl || st > 0.018f || prev_pen[s] > 0.001f) node_max_risk = 2;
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
          float phi = 0; Vec3 n{0,1,0}; sample_sdf_16_safe(sdfs[b], cb, pos[s], phi, n);
          float pen = target_t - phi;
          if (pen > 0.0f) {
            any_contact = true;
            if (pen > max_res) max_res = pen;
            if (!(ichk & (1u << b))) {
              ichk |= (1u << b);
              if (is_root && b == nd.anchor_bone) { imask |= (1u << b); any_allow_ov = true; }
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
      prev_pen[s] = max_res; mp = std::max(mp, max_res);
      if (max_res > 0.002f) uc++;
    }
    max_pen_mm = mp * 1000.0f;
    unres_cnt = uc;
    if (max_pen_mm > 28.0f) { contact_state = "PENETRATING"; oracle_verdict = "UNKNOWN_GEOM_INTERIOR"; }
    else if (max_pen_mm > 10.0f) { contact_state = "UNRESOLVED"; oracle_verdict = "SHELL_PENETRATION"; }
    else if (max_pen_mm > 2.0f) { contact_state = any_allow_ov ? "ALLOWED_STRUCTURAL_OVERLAP" : "CONTACTING"; oracle_verdict = "SHELL_CONTACT"; }
    else if (any_contact) { contact_state = "CONTACTING"; oracle_verdict = "EXTERIOR_CLEAR"; }
    else { contact_state = "SEPARATED"; oracle_verdict = "EXTERIOR_CLEAR"; }
  }
};

// ============================================================================
// Direct3D 11 720p MToon-Compatible 2-Pass Renderer (Outline + Linear MToon)
// ============================================================================
#pragma pack(push, 1)
struct VrmVertex { float px, py, pz, nx, ny, nz, u, v; uint16_t j0, j1, j2, j3; float w0, w1, w2, w3; };
#pragma pack(pop)
struct LineVert { float x, y, z, r, g, b, a; };
struct VrmNode { int32_t parent = -1; XMFLOAT3 t{0,0,0}; XMFLOAT4 r{0,0,0,1}; XMFLOAT3 s{1,1,1}; };
struct VrmSkin { std::vector<uint32_t> joints; std::vector<XMFLOAT4X4> ibms; };
struct VrmMat { int32_t img_idx = -1, alpha_mode = 0, double_sided = 0; float alpha_cut = 0.5f; XMFLOAT4 bcf{1,1,1,1}; };
struct VrmPrim { int32_t skin_idx = 0, mat_idx = 0; uint32_t n_verts = 0, n_idx = 0; ID3D11Buffer *vb = nullptr, *ib = nullptr; };
struct FrameCB { XMFLOAT4X4 viewProj, instWorld; XMFLOAT4 baseColor, keyDirInt, camPosHasTex; };
struct BoneCB { XMFLOAT4X4 bones[128]; };

class MToonD3D11Renderer {
 public:
  std::vector<VrmNode> nodes; std::vector<VrmSkin> skins; std::vector<VrmMat> mats;
  std::vector<VrmPrim> prims; std::vector<ID3D11ShaderResourceView*> tex_srvs;

  bool init(const std::string& pack_path) {
    IDXGIFactory1* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac)))) return false;
    IDXGIAdapter1* ad = nullptr; bool ok = false;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
      DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
      if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (SUCCEEDED(D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev_, nullptr, &ctx_))) {
          ok = true; ad->Release(); break;
        }
      }
      ad->Release();
    }
    fac->Release();
    if (!ok) return false;
    D3D11_TEXTURE2D_DESC td{}; td.Width = kW; td.Height = kH; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &rt_tex_)) || FAILED(dev_->CreateRenderTargetView(rt_tex_, nullptr, &rtv_))) return false;
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &stg_tex_))) return false;
    D3D11_TEXTURE2D_DESC dd{}; dd.Width = kW; dd.Height = kH; dd.MipLevels = 1; dd.ArraySize = 1;
    dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; dd.SampleDesc.Count = 1; dd.Usage = D3D11_USAGE_DEFAULT; dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (FAILED(dev_->CreateTexture2D(&dd, nullptr, &ds_tex_)) || FAILED(dev_->CreateDepthStencilView(ds_tex_, nullptr, &dsv_))) return false;
    return compile_shaders() && load_pack(pack_path);
  }
  ~MToonD3D11Renderer() {
    for (auto& p : prims) { if (p.vb) p.vb->Release(); if (p.ib) p.ib->Release(); }
    for (auto* s : tex_srvs) if (s) s->Release();
    if (line_vb_) line_vb_->Release();
    if (cb_frame_) cb_frame_->Release(); if (cb_bones_) cb_bones_->Release();
    if (samp_) samp_->Release(); if (rs_nocull_) rs_nocull_->Release(); if (rs_backcull_) rs_backcull_->Release();
    if (bs_alpha_) bs_alpha_->Release(); if (dss_depth_) dss_depth_->Release(); if (dss_nodepth_) dss_nodepth_->Release();
    if (il_mesh_) il_mesh_->Release(); if (vs_mtoon_) vs_mtoon_->Release(); if (ps_mtoon_) ps_mtoon_->Release();
    if (vs_outl_) vs_outl_->Release(); if (ps_outl_) ps_outl_->Release();
    if (il_line_) il_line_->Release(); if (vs_line_) vs_line_->Release(); if (ps_line_) ps_line_->Release();
    if (dsv_) dsv_->Release(); if (ds_tex_) ds_tex_->Release();
    if (stg_tex_) stg_tex_->Release(); if (rtv_) rtv_->Release(); if (rt_tex_) rt_tex_->Release();
    if (ctx_) ctx_->Release(); if (dev_) dev_->Release();
  }

  void compute_world(const std::vector<VrmNode>& cur_nodes, std::vector<XMFLOAT4X4>& wout) {
    wout.resize(cur_nodes.size()); std::vector<XMMATRIX> w(cur_nodes.size());
    for (size_t i = 0; i < cur_nodes.size(); ++i) {
      const auto& nd = cur_nodes[i];
      XMMATRIX l = XMMatrixScaling(nd.s.x, nd.s.y, nd.s.z) * XMMatrixRotationQuaternion(XMLoadFloat4(&nd.r)) * XMMatrixTranslation(nd.t.x, nd.t.y, nd.t.z);
      w[i] = (nd.parent >= 0 && nd.parent < static_cast<int>(i)) ? (l * w[nd.parent]) : l;
      XMStoreFloat4x4(&wout[i], w[i]);
    }
  }
  void build_posed(const QFrame* qf, const AvatarAgent* phys, const std::vector<SpringNode>& sp_nodes, std::vector<XMFLOAT4X4>& wout) {
    std::vector<VrmNode> posed = nodes;
    if (qf) {
      static const int kHNodes[13] = {7, 8, 9, 26, 27, 86, 87, 115, 116, 148, 149, 153, 154};
      posed[7].t.x += qf->hip[0]; posed[7].t.y += qf->hip[1]; posed[7].t.z += qf->hip[2];
      auto mul_r = [&](int ni, float rx, float ry, float rz) {
        XMVECTOR q0 = XMLoadFloat4(&posed[ni].r); XMVECTOR qd = XMQuaternionRotationRollPitchYaw(rx, ry, rz);
        XMStoreFloat4(&posed[ni].r, XMQuaternionNormalize(XMQuaternionMultiply(qd, q0)));
      };
      mul_r(86, 0.0f, 0.0f, -0.75f); mul_r(115, 0.0f, 0.0f, 0.75f);
      for (int s = 0; s < 13; ++s) { float sc = (s == 0) ? 0.30f : 1.0f; mul_r(kHNodes[s], qf->rot[s][0]*sc, qf->rot[s][1]*sc, qf->rot[s][2]*sc); }
    }
    compute_world(posed, wout);
    if (phys) {
      for (size_t s = 0; s < sp_nodes.size(); ++s) {
        int gi = sp_nodes[s].gltf_node;
        if (gi >= 0 && gi < static_cast<int>(wout.size())) {
          wout[gi]._41 = phys->pos[s].x; wout[gi]._42 = phys->pos[s].y; wout[gi]._43 = phys->pos[s].z;
        }
      }
    }
  }

  void begin_frame(float r, float g, float b) {
    float clr[4] = {r, g, b, 1.0f};
    ctx_->OMSetRenderTargets(1, &rtv_, dsv_);
    ctx_->ClearRenderTargetView(rtv_, clr);
    ctx_->ClearDepthStencilView(dsv_, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);
    D3D11_VIEWPORT vp{0, 0, static_cast<float>(kW), static_cast<float>(kH), 0, 1};
    ctx_->RSSetViewports(1, &vp);
  }
  void set_vp(float x, float y, float w, float h) { D3D11_VIEWPORT vp{x, y, w, h, 0, 1}; ctx_->RSSetViewports(1, &vp); }

  void draw_mtoon_avatar(const std::vector<XMFLOAT4X4>& wmats, const XMMATRIX& inst_w, const XMMATRIX& vp,
                         const XMFLOAT3& cam_pos, bool draw_outline = true) {
    ctx_->IASetInputLayout(il_mesh_); ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->PSSetSamplers(0, 1, &samp_);
    float bf[4] = {0,0,0,0}; ctx_->OMSetBlendState(nullptr, bf, 0xFFFFFFFF); ctx_->OMSetDepthStencilState(dss_depth_, 0);
    int last_sk = -2;
    for (const auto& pr : prims) {
      if (pr.skin_idx != last_sk && pr.skin_idx >= 0 && pr.skin_idx < static_cast<int>(skins.size())) {
        last_sk = pr.skin_idx; BoneCB bcb{}; const auto& sk = skins[pr.skin_idx];
        size_t nj = std::min<size_t>(sk.joints.size(), 128);
        for (size_t j = 0; j < nj; ++j) {
          uint32_t jn = sk.joints[j];
          XMStoreFloat4x4(&bcb.bones[j], XMLoadFloat4x4(&sk.ibms[j]) * ((jn < wmats.size()) ? XMLoadFloat4x4(&wmats[jn]) : XMMatrixIdentity()));
        }
        D3D11_MAPPED_SUBRESOURCE ms{};
        if (SUCCEEDED(ctx_->Map(cb_bones_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) { std::memcpy(ms.pData, &bcb, sizeof(bcb)); ctx_->Unmap(cb_bones_, 0); }
      }
      const auto& mat = mats[std::clamp(pr.mat_idx, 0, static_cast<int>(mats.size()) - 1)];
      FrameCB fcb{}; XMStoreFloat4x4(&fcb.viewProj, vp); XMStoreFloat4x4(&fcb.instWorld, inst_w);
      fcb.baseColor = mat.bcf; fcb.keyDirInt = {0.42f, 0.72f, 0.56f, 0.0018f};
      fcb.camPosHasTex = {cam_pos.x, cam_pos.y, cam_pos.z, (mat.img_idx >= 0 && mat.img_idx < static_cast<int>(tex_srvs.size())) ? 1.0f : 0.0f};
      D3D11_MAPPED_SUBRESOURCE ms{};
      if (SUCCEEDED(ctx_->Map(cb_frame_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) { std::memcpy(ms.pData, &fcb, sizeof(fcb)); ctx_->Unmap(cb_frame_, 0); }
      ctx_->VSSetConstantBuffers(0, 1, &cb_frame_); ctx_->VSSetConstantBuffers(1, 1, &cb_bones_); ctx_->PSSetConstantBuffers(0, 1, &cb_frame_);
      ID3D11ShaderResourceView* srv = (mat.img_idx >= 0 && mat.img_idx < static_cast<int>(tex_srvs.size())) ? tex_srvs[mat.img_idx] : nullptr;
      ctx_->PSSetShaderResources(0, 1, &srv);
      UINT stride = sizeof(VrmVertex), off = 0;
      ctx_->IASetVertexBuffers(0, 1, &pr.vb, &stride, &off); ctx_->IASetIndexBuffer(pr.ib, DXGI_FORMAT_R32_UINT, 0);
      if (draw_outline && pr.mat_idx != 1) {
        ctx_->RSSetState(rs_backcull_); ctx_->VSSetShader(vs_outl_, nullptr, 0); ctx_->PSSetShader(ps_outl_, nullptr, 0);
        ctx_->DrawIndexed(pr.n_idx, 0, 0);
      }
      ctx_->RSSetState(rs_nocull_); ctx_->VSSetShader(vs_mtoon_, nullptr, 0); ctx_->PSSetShader(ps_mtoon_, nullptr, 0);
      ctx_->DrawIndexed(pr.n_idx, 0, 0);
    }
  }

  void draw_lines(const std::vector<LineVert>& verts, const XMMATRIX& vp) {
    if (verts.empty()) return;
    size_t n = std::min<size_t>(verts.size(), 8192);
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (FAILED(ctx_->Map(line_vb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) return;
    std::memcpy(ms.pData, verts.data(), n * sizeof(LineVert)); ctx_->Unmap(line_vb_, 0);
    FrameCB fcb{}; XMStoreFloat4x4(&fcb.viewProj, vp); XMStoreFloat4x4(&fcb.instWorld, XMMatrixIdentity());
    if (SUCCEEDED(ctx_->Map(cb_frame_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) { std::memcpy(ms.pData, &fcb, sizeof(fcb)); ctx_->Unmap(cb_frame_, 0); }
    ctx_->IASetInputLayout(il_line_); ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    ctx_->VSSetShader(vs_line_, nullptr, 0); ctx_->PSSetShader(ps_line_, nullptr, 0);
    ctx_->VSSetConstantBuffers(0, 1, &cb_frame_); ctx_->OMSetDepthStencilState(dss_nodepth_, 0);
    float bf[4] = {0,0,0,0}; ctx_->OMSetBlendState(bs_alpha_, bf, 0xFFFFFFFF);
    UINT stride = sizeof(LineVert), off = 0; ctx_->IASetVertexBuffers(0, 1, &line_vb_, &stride, &off);
    ctx_->Draw(static_cast<UINT>(n), 0);
  }

  void readback(std::vector<uint8_t>& out_bgra) {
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
    const char* mtoon_hlsl = R"(
      cbuffer FrameCB : register(b0) { row_major float4x4 gVP, gInst; float4 gBaseColor, gKeyOut, gCamTex; };
      cbuffer BoneCB : register(b1) { row_major float4x4 gBones[128]; };
      Texture2D gTex : register(t0); SamplerState gSamp : register(s0);
      struct VSIn { float3 pos:POSITION; float3 nrm:NORMAL; float2 uv:TEXCOORD0; uint4 jnt:BLENDINDICES0; float4 wgt:BLENDWEIGHT0; };
      struct PSIn { float4 pos:SV_POSITION; float3 wn:TEXCOORD0; float2 uv:TEXCOORD1; float3 wp:TEXCOORD2; };
      float4x4 get_skin(VSIn i) {
        float w = i.wgt.x + i.wgt.y + i.wgt.z + i.wgt.w;
        return (w > 0.001f) ? (gBones[i.jnt.x]*i.wgt.x + gBones[i.jnt.y]*i.wgt.y + gBones[i.jnt.z]*i.wgt.z + gBones[i.jnt.w]*i.wgt.w)
                            : float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);
      }
      PSIn VSMToon(VSIn i) {
        float4x4 sk = get_skin(i); float4 wp = mul(mul(float4(i.pos,1), sk), gInst);
        float3 wn = normalize(mul(mul(i.nrm, (float3x3)sk), (float3x3)gInst));
        PSIn o; o.pos = mul(wp, gVP); o.wn = wn; o.uv = i.uv; o.wp = wp.xyz; return o;
      }
      PSIn VSOutline(VSIn i) {
        float4x4 sk = get_skin(i); float4 wp = mul(mul(float4(i.pos,1), sk), gInst);
        float3 wn = normalize(mul(mul(i.nrm, (float3x3)sk), (float3x3)gInst));
        wp.xyz += wn * gKeyOut.w;
        PSIn o; o.pos = mul(wp, gVP); o.wn = wn; o.uv = i.uv; o.wp = wp.xyz; return o;
      }
      float4 PSMToon(PSIn i) : SV_TARGET {
        float3 tc = (gCamTex.w > 0.5f) ? gTex.Sample(gSamp, i.uv).rgb : float3(1,1,1);
        float3 albedo_lin = pow(saturate(tc * gBaseColor.rgb), 2.2f);
        float3 N = normalize(i.wn), V = normalize(gCamTex.xyz - i.wp);
        float3 L_key = normalize(gKeyOut.xyz), L_fill = normalize(float3(-0.55f, 0.25f, 0.40f));
        float ndl = dot(N, L_key);
        float toon = smoothstep(-0.18f, 0.14f, ndl);
        float3 col_lin = lerp(albedo_lin * float3(0.68f, 0.72f, 0.84f), albedo_lin * float3(0.98f, 0.96f, 0.94f), toon) * 0.76f;
        col_lin += albedo_lin * float3(0.76f, 0.84f, 0.96f) * (0.14f * saturate(dot(N, L_fill) * 0.5f + 0.5f));
        float rim = pow(1.0f - saturate(abs(dot(N, V))), 3.8f) * saturate(ndl * 0.5f + 0.6f);
        col_lin += float3(0.88f, 0.93f, 1.0f) * (rim * 0.12f);
        col_lin = col_lin / (col_lin + float3(0.28f, 0.28f, 0.28f)) * 1.15f;
        return float4(pow(saturate(col_lin), 1.0f / 2.2f), 1.0f);
      }
      float4 PSOutline(PSIn i) : SV_TARGET {
        float3 tc = (gCamTex.w > 0.5f) ? gTex.Sample(gSamp, i.uv).rgb : float3(1,1,1);
        return float4(tc * float3(0.24f, 0.22f, 0.28f), 1.0f);
      }
    )";
    const char* line_hlsl = R"(
      cbuffer FrameCB : register(b0) { row_major float4x4 gVP, gInst; float4 a,b,c; };
      struct VSIn { float3 pos:POSITION; float4 col:COLOR0; };
      struct PSIn { float4 pos:SV_POSITION; float4 col:COLOR0; };
      PSIn VSMain(VSIn i) { PSIn o; o.pos = mul(float4(i.pos,1), gVP); o.col = i.col; return o; }
      float4 PSMain(PSIn i) : SV_TARGET { return i.col; }
    )";
    ID3DBlob *vsb = nullptr, *psb = nullptr, *err = nullptr;
    if (FAILED(D3DCompile(mtoon_hlsl, std::strlen(mtoon_hlsl), nullptr, nullptr, nullptr, "VSMToon", "vs_5_0", 0, 0, &vsb, &err))) return false;
    dev_->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs_mtoon_);
    D3D11_INPUT_ELEMENT_DESC ied[5] = {
      {"POSITION",0,DXGI_FORMAT_R32G32B32_FLOAT,0,0,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"NORMAL",0,DXGI_FORMAT_R32G32B32_FLOAT,0,12,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"TEXCOORD",0,DXGI_FORMAT_R32G32_FLOAT,0,24,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"BLENDINDICES",0,DXGI_FORMAT_R16G16B16A16_UINT,0,32,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"BLENDWEIGHT",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,40,D3D11_INPUT_PER_VERTEX_DATA,0}
    };
    dev_->CreateInputLayout(ied, 5, vsb->GetBufferPointer(), vsb->GetBufferSize(), &il_mesh_); vsb->Release();
    if (FAILED(D3DCompile(mtoon_hlsl, std::strlen(mtoon_hlsl), nullptr, nullptr, nullptr, "PSMToon", "ps_5_0", 0, 0, &psb, &err))) return false;
    dev_->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps_mtoon_); psb->Release();
    if (FAILED(D3DCompile(mtoon_hlsl, std::strlen(mtoon_hlsl), nullptr, nullptr, nullptr, "VSOutline", "vs_5_0", 0, 0, &vsb, &err))) return false;
    dev_->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs_outl_); vsb->Release();
    if (FAILED(D3DCompile(mtoon_hlsl, std::strlen(mtoon_hlsl), nullptr, nullptr, nullptr, "PSOutline", "ps_5_0", 0, 0, &psb, &err))) return false;
    dev_->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps_outl_); psb->Release();
    if (FAILED(D3DCompile(line_hlsl, std::strlen(line_hlsl), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vsb, &err))) return false;
    dev_->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs_line_);
    D3D11_INPUT_ELEMENT_DESC lied[2] = {
      {"POSITION",0,DXGI_FORMAT_R32G32B32_FLOAT,0,0,D3D11_INPUT_PER_VERTEX_DATA,0},
      {"COLOR",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,12,D3D11_INPUT_PER_VERTEX_DATA,0}
    };
    dev_->CreateInputLayout(lied, 2, vsb->GetBufferPointer(), vsb->GetBufferSize(), &il_line_); vsb->Release();
    if (FAILED(D3DCompile(line_hlsl, std::strlen(line_hlsl), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0, &psb, &err))) return false;
    dev_->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps_line_); psb->Release();

    D3D11_BUFFER_DESC cbd{}; cbd.Usage = D3D11_USAGE_DYNAMIC; cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    cbd.ByteWidth = sizeof(FrameCB); dev_->CreateBuffer(&cbd, nullptr, &cb_frame_);
    cbd.ByteWidth = sizeof(BoneCB); dev_->CreateBuffer(&cbd, nullptr, &cb_bones_);
    D3D11_BUFFER_DESC lbd{}; lbd.Usage = D3D11_USAGE_DYNAMIC; lbd.BindFlags = D3D11_BIND_VERTEX_BUFFER; lbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    lbd.ByteWidth = sizeof(LineVert) * 8192; dev_->CreateBuffer(&lbd, nullptr, &line_vb_);
    D3D11_SAMPLER_DESC sd{}; sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR; sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    dev_->CreateSamplerState(&sd, &samp_);
    D3D11_RASTERIZER_DESC rsd{}; rsd.FillMode = D3D11_FILL_SOLID; rsd.CullMode = D3D11_CULL_NONE; rsd.DepthClipEnable = TRUE;
    dev_->CreateRasterizerState(&rsd, &rs_nocull_);
    rsd.CullMode = D3D11_CULL_BACK; dev_->CreateRasterizerState(&rsd, &rs_backcull_);
    D3D11_BLEND_DESC bsd{}; bsd.RenderTarget[0].BlendEnable = TRUE; bsd.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    bsd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA; bsd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    bsd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE; bsd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    bsd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD; bsd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev_->CreateBlendState(&bsd, &bs_alpha_);
    D3D11_DEPTH_STENCIL_DESC dsd{}; dsd.DepthEnable = TRUE; dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL; dsd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    dev_->CreateDepthStencilState(&dsd, &dss_depth_);
    dsd.DepthEnable = FALSE; dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO; dev_->CreateDepthStencilState(&dsd, &dss_nodepth_);
    return true;
  }

  bool load_pack(const std::string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    char magic[8]; f.read(magic, 8);
    uint32_t nn, ns, ni, nm, np;
    f.read(reinterpret_cast<char*>(&nn), 4); f.read(reinterpret_cast<char*>(&ns), 4);
    f.read(reinterpret_cast<char*>(&ni), 4); f.read(reinterpret_cast<char*>(&nm), 4); f.read(reinterpret_cast<char*>(&np), 4);
    nodes.resize(nn);
    for (uint32_t i = 0; i < nn; ++i) {
      f.read(reinterpret_cast<char*>(&nodes[i].parent), 4); f.read(reinterpret_cast<char*>(&nodes[i].t), 12);
      f.read(reinterpret_cast<char*>(&nodes[i].r), 16); f.read(reinterpret_cast<char*>(&nodes[i].s), 12);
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
      D3D11_SUBRESOURCE_DATA init{pix.data(), w * 4, 0}; ID3D11Texture2D* tex = nullptr;
      if (SUCCEEDED(dev_->CreateTexture2D(&td, &init, &tex))) { dev_->CreateShaderResourceView(tex, nullptr, &tex_srvs[i]); tex->Release(); }
    }
    mats.resize(nm);
    for (uint32_t i = 0; i < nm; ++i) {
      f.read(reinterpret_cast<char*>(&mats[i].img_idx), 4); f.read(reinterpret_cast<char*>(&mats[i].alpha_mode), 4);
      f.read(reinterpret_cast<char*>(&mats[i].double_sided), 4); f.read(reinterpret_cast<char*>(&mats[i].alpha_cut), 4);
      f.read(reinterpret_cast<char*>(&mats[i].bcf), 16);
    }
    prims.resize(np);
    for (uint32_t i = 0; i < np; ++i) {
      f.read(reinterpret_cast<char*>(&prims[i].skin_idx), 4); f.read(reinterpret_cast<char*>(&prims[i].mat_idx), 4);
      f.read(reinterpret_cast<char*>(&prims[i].n_verts), 4); f.read(reinterpret_cast<char*>(&prims[i].n_idx), 4);
      std::vector<VrmVertex> vb(prims[i].n_verts); std::vector<uint32_t> ib(prims[i].n_idx);
      f.read(reinterpret_cast<char*>(vb.data()), vb.size() * sizeof(VrmVertex)); f.read(reinterpret_cast<char*>(ib.data()), ib.size() * 4);
      D3D11_BUFFER_DESC vbd{}; vbd.ByteWidth = static_cast<UINT>(vb.size() * sizeof(VrmVertex)); vbd.Usage = D3D11_USAGE_IMMUTABLE; vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
      D3D11_SUBRESOURCE_DATA vinit{vb.data(), 0, 0}; dev_->CreateBuffer(&vbd, &vinit, &prims[i].vb);
      D3D11_BUFFER_DESC ibd{}; ibd.ByteWidth = static_cast<UINT>(ib.size() * 4); ibd.Usage = D3D11_USAGE_IMMUTABLE; ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
      D3D11_SUBRESOURCE_DATA iinit{ib.data(), 0, 0}; dev_->CreateBuffer(&ibd, &iinit, &prims[i].ib);
    }
    return true;
  }

  ID3D11Device* dev_ = nullptr; ID3D11DeviceContext* ctx_ = nullptr;
  ID3D11Texture2D *rt_tex_ = nullptr, *stg_tex_ = nullptr, *ds_tex_ = nullptr;
  ID3D11RenderTargetView* rtv_ = nullptr; ID3D11DepthStencilView* dsv_ = nullptr;
  ID3D11VertexShader *vs_mtoon_ = nullptr, *vs_outl_ = nullptr, *vs_line_ = nullptr;
  ID3D11PixelShader *ps_mtoon_ = nullptr, *ps_outl_ = nullptr, *ps_line_ = nullptr;
  ID3D11InputLayout *il_mesh_ = nullptr, *il_line_ = nullptr;
  ID3D11Buffer *cb_frame_ = nullptr, *cb_bones_ = nullptr, *line_vb_ = nullptr;
  ID3D11SamplerState* samp_ = nullptr; ID3D11RasterizerState *rs_nocull_ = nullptr, *rs_backcull_ = nullptr;
  ID3D11BlendState* bs_alpha_ = nullptr; ID3D11DepthStencilState *dss_depth_ = nullptr, *dss_nodepth_ = nullptr;
};

bool load_physics(std::vector<BoneSdf>& sdfs, std::vector<SpringNode>& nodes) {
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

// Intentional contact highlight markers ONLY on penetrating nodes (no raw ray clutter!)
std::vector<LineVert> make_contact_highlights(const AvatarAgent& av) {
  std::vector<LineVert> lv;
  const float s = 0.016f;
  for (size_t i = 0; i < av.pos.size(); ++i) {
    if (av.prev_pen[i] > 0.005f) {
      const Vec3& p = av.pos[i];
      lv.push_back({p.x-s, p.y, p.z, 1,0.18f,0.18f,1}); lv.push_back({p.x+s, p.y, p.z, 1,0.18f,0.18f,1});
      lv.push_back({p.x, p.y-s, p.z, 1,0.18f,0.18f,1}); lv.push_back({p.x, p.y+s, p.z, 1,0.18f,0.18f,1});
      lv.push_back({p.x, p.y, p.z-s, 1,0.18f,0.18f,1}); lv.push_back({p.x, p.y, p.z+s, 1,0.18f,0.18f,1});
    }
  }
  return lv;
}

// Intentional bone hierarchy ONLY for BONE_MOTION toggle segment
std::vector<LineVert> make_bone_hierarchy_only(const AvatarAgent& av) {
  std::vector<LineVert> lv;
  for (const auto& bp : av.cur_bones) {
    lv.push_back({bp.a.x, bp.a.y, bp.a.z, 0.25f, 0.90f, 1.0f, 0.95f});
    lv.push_back({bp.b.x, bp.b.y, bp.b.z, 0.25f, 0.90f, 1.0f, 0.95f});
  }
  return lv;
}

XMMATRIX make_vp(XMFLOAT3 eye, XMFLOAT3 at, float aspect, float fov = 38.0f) {
  return XMMatrixLookAtRH(XMLoadFloat3(&eye), XMLoadFloat3(&at), XMVectorSet(0, 1, 0, 0)) *
         XMMatrixPerspectiveFovRH(XMConvertToRadians(fov), aspect, 0.05f, 140.0f);
}

// Broadcast HUD Compositor (INV-002, INV-003, INV-004, hud_and_visual_contract)
struct HudState {
  std::string motion_id, section_tag, disclosure_badge;
  int frame_id = 0; float sim_time_s = 0.0f;
  bool split_compare = false;
  bool show_ki_card = false;
  std::string contact_state = "NOT_MEASURED", oracle_verdict = "NOT_MEASURED", transition_badge = "";
  std::string pen_text = "NOT_MEASURED", unres_text = "NOT_MEASURED", extra_note = "";
};

void stamp_hud(std::vector<uint8_t>& bgra, const HudState& hs) {
  constexpr int kBotMargin = 40; // +40px seek-bar safe margin (within 36..44px contract)
  constexpr int kBotTop = kH - 68 - kBotMargin;
  constexpr int kBotEnd = kH - kBotMargin;

  // 1. TOP_BAR_ALWAYS_VISIBLE
  hud::fill_rect(bgra, kW, kH, 0, 0, kW, 42, 12, 16, 24, 235);
  std::ostringstream top;
  top << "MODEL: DELTAMON_V1.2.VRM | MOTION: " << hs.motion_id
      << " | F" << std::setw(4) << std::setfill('0') << hs.frame_id
      << " (T=" << std::fixed << std::setprecision(2) << hs.sim_time_s << "S) | OFFLINE_RENDER / CPU_ONLY";
  hud::draw_text(bgra, kW, kH, 14, 14, top.str(), 235, 242, 255, 2);

  if (!hs.section_tag.empty())
    hud::draw_badge(bgra, kW, kH, 16, 52, hs.section_tag, 35, 58, 96, 235, 245, 255, 2);
  if (!hs.disclosure_badge.empty())
    hud::draw_badge(bgra, kW, kH, kW - static_cast<int>(hs.disclosure_badge.size())*12 - 26, 52, hs.disclosure_badge, 175, 65, 25, 255, 255, 255, 2);

  if (hs.split_compare) {
    hud::draw_vline(bgra, kW, kH, kW / 2, 42, kBotTop, 120, 140, 170);
    hud::draw_badge(bgra, kW, kH, 16, 84, "BEFORE / NO COLLIDER (NO_COLLIDER)", 155, 35, 35, 255, 235, 235, 2);
    hud::draw_badge(bgra, kW, kH, kW / 2 + 16, 84, "AFTER / ATG PHYSICS CORE (ADAPTIVE_SDF)", 25, 115, 65, 235, 255, 240, 2);
    hud::draw_badge(bgra, kW, kH, kW / 2 - 228, 52, "METHOD COMPARISON (NOT TIME-SEQUENCE)", 40, 48, 66, 220, 232, 250, 2);
  }

  // Optional explicit KI-001..KI-004 summary card (S06 REMAINING_LIMITATIONS)
  if (hs.show_ki_card) {
    hud::fill_rect(bgra, kW, kH, 16, 92, 740, 224, 24, 16, 20, 225);
    hud::draw_text(bgra, kW, kH, 26, 102, "KNOWN LIMITATIONS (NOT CLAIMED FIXED / INV-005):", 255, 190, 110, 2);
    hud::draw_text(bgra, kW, kH, 26, 126, "KI-001 NECKTIE_BEHAVIOR: FLOAT / LATERAL SHIFT", 245, 230, 230, 2);
    hud::draw_text(bgra, kW, kH, 26, 150, "KI-002 CLOTH_TO_CLOTH: F0686 / 9.4MM / P95=26.038MM", 245, 230, 230, 2);
    hud::draw_text(bgra, kW, kH, 26, 174, "KI-003 SKIRT_LEG_PEN: F0476 / 22.1MM / SHELL_PEN", 245, 230, 230, 2);
    hud::draw_text(bgra, kW, kH, 26, 198, "KI-004 UNDERLAYER_BLEED: F0336 / L:65.9->R:22.1MM", 245, 230, 230, 2);
  }

  // 3. PERSISTENT_BOTTOM_HUD (lifted +40px above bottom seek-bar zone!)
  hud::fill_rect(bgra, kW, kH, 0, kBotTop, kW, kBotEnd, 12, 16, 24, 235);
  std::ostringstream b1;
  b1 << "CONTACT_STATE: " << hs.contact_state << " | PENETRATION_DEPTH_MM: " << hs.pen_text
     << " | UNRESOLVED: " << hs.unres_text << " | ORACLE: " << hs.oracle_verdict;
  hud::draw_text(bgra, kW, kH, 14, kBotTop + 12, b1.str(), 230, 240, 255, 2);
  if (!hs.extra_note.empty())
    hud::draw_text(bgra, kW, kH, 14, kBotTop + 42, hs.extra_note, 175, 195, 220, 2);

  if (!hs.transition_badge.empty()) {
    uint8_t br = 50, bg = 95, bb = 160;
    if (hs.transition_badge == "IMPROVED") { br = 28; bg = 135; bb = 72; }
    else if (hs.transition_badge == "REGRESSED") { br = 175; bg = 40; bb = 40; }
    else if (hs.transition_badge == "UNCHANGED") { br = 155; bg = 115; bb = 25; }
    hud::draw_badge(bgra, kW, kH, kW - static_cast<int>(hs.transition_badge.size())*12 - 28, kBotTop + 38, hs.transition_badge, br, bg, bb, 255, 255, 255, 2);
  }
}

std::string fmt_f1(float v) { std::ostringstream ss; ss << std::fixed << std::setprecision(1) << v; return ss.str(); }

} // namespace

int main(int argc, char** argv) {
  bool targeted_two_only = (argc > 1 && std::string(argv[1]) == "--targeted-ki-rerender");
  const std::string wdir = "./bench/v049r4_visual_rebuild";
  const std::string vid_dir = wdir + "/evidence/videos";
  const std::string cache_dir = wdir + "/cache";
  std::filesystem::create_directories(vid_dir);
  std::filesystem::create_directories(cache_dir);

  MToonD3D11Renderer ren;
  if (!ren.init("./bench/v049_real_vrm_visual_remediation/cache/deltamon_v12_d3d11_pack.bin")) { std::cerr << "D3D11 init fail\n"; return 1; }
  QMotionLib qlib;
  if (!qlib.load("./bench/v049r3_quaternius_toon_showcase/cache/quaternius_retargeted_clips.bin")) { std::cerr << "QMotion load fail\n"; return 2; }
  std::vector<BoneSdf> sdfs; std::vector<SpringNode> sp_nodes;
  if (!load_physics(sdfs, sp_nodes)) { std::cerr << "Physics load fail\n"; return 3; }

  ExactCorePool pool(8);
  std::vector<uint8_t> bgra, frozen_bgra;
  std::vector<XMFLOAT4X4> wm, wmL, wmR;

  struct VidLog { std::string id, file; double dur_s, phys_ms, ren_ms; int frames, avatars; };
  std::vector<VidLog> vlogs;
  struct FrameMetricSample { int frame; float sim_t, pen_before_mm, pen_after_mm; int unres_before, unres_after; std::string state, oracle, badge; };
  std::vector<FrameMetricSample> main_metrics;

  auto open_mp4 = [&](const std::string& p, int total_f) -> FILE* {
    std::string cmd = ".\\bench\\mf_mp4_encoder.exe \"" + p + "\" 1280 720 30 " + std::to_string(total_f);
    return _popen(cmd.c_str(), "wb");
  };

  // ==========================================================================
  // 1. MAIN_EXPLAINER: atg_collision_state_transition_explainer.mp4 (48.0s = 1440f @ 30fps)
  // S01..S07 with smooth dolly/orbit, 0.25x slow-mo, freeze-frame, KI-001 disclosure!
  // ==========================================================================
  {
    const int nF = 48 * kFps; // 1440 frames
    AvatarAgent avL, avR;
    avL.init(0, 0, 5, 0.0f, 1.0f, 1.0f, 0.0f, qlib, sdfs, sp_nodes);
    avR.init(0, 0, 5, 0.0f, 1.0f, 1.0f, 0.0f, qlib, sdfs, sp_nodes);
    FILE* pipe = open_mp4(vid_dir + "/atg_collision_state_transition_explainer.mp4", nF);
    double ps = 0, rs = 0; float sim_t = 0.0f; int phys_f = 0;

    for (int f = 0; f < nF; ++f) {
      float sec = f / static_cast<float>(kFps);
      bool is_slow = (sec >= 20.0f && sec < 26.0f);
      bool is_freeze = (sec >= 26.0f && sec < 30.0f) || (sec >= 39.0f && sec < 43.0f);
      bool step_now = !is_freeze && (!is_slow || (f % 4 == 0));

      if (step_now) {
        double tp0 = now_ns();
        // 30fps playback = 2 physics steps (60Hz) per video frame when 1.0x, or 1 step every 4 frames when 0.25x
        int sub = is_slow ? 1 : 2;
        for (int k = 0; k < sub; ++k) {
          sim_t += kDt; phys_f++;
          avL.step(qlib, sdfs, sp_nodes, sim_t, CM_NO_COLLIDER);
          avR.step(qlib, sdfs, sp_nodes, sim_t, CM_ATG_SDF);
        }
        ps += (now_ns() - tp0) * 1e-6;
      }

      HudState hs{};
      hs.motion_id = "UAL_DANCE_LOOP->JOG";
      hs.frame_id = phys_f; hs.sim_time_s = sim_t;
      hs.pen_text = "L:" + fmt_f1(avL.max_pen_mm) + " -> R:" + fmt_f1(avR.max_pen_mm) + " MM";
      hs.unres_text = "L:" + std::to_string(avL.unres_cnt) + " -> R:" + std::to_string(avR.unres_cnt);
      hs.contact_state = avR.contact_state; hs.oracle_verdict = avR.oracle_verdict;
      if (avR.max_pen_mm + 2.0f < avL.max_pen_mm) hs.transition_badge = "IMPROVED";
      else if (avR.max_pen_mm > avL.max_pen_mm + 2.0f) hs.transition_badge = "REGRESSED";
      else hs.transition_badge = "UNCHANGED";

      if (f % 10 == 0) main_metrics.push_back({phys_f, sim_t, avL.max_pen_mm, avR.max_pen_mm, avL.unres_cnt, avR.unres_cnt, hs.contact_state, hs.oracle_verdict, hs.transition_badge});

      double tr0 = now_ns();
      if (!is_freeze || frozen_bgra.empty()) {
        ren.build_posed(&avL.last_qf, &avL, sp_nodes, wmL);
        ren.build_posed(&avR.last_qf, &avR, sp_nodes, wmR);
        ren.begin_frame(0.15f, 0.18f, 0.25f);

        if (sec < 6.0f) {
          // S01: WHAT_IS_THE_PROBLEM (NO_COLLIDER wide -> medium dolly-in)
          float u = smoothstep01(sec / 6.0f);
          XMFLOAT3 eye{lerpf(0.0f, 0.25f, u), lerpf(1.05f, 1.18f, u), lerpf(2.55f, 1.55f, u)}, at{0, lerpf(0.90f, 1.08f, u), 0};
          XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW)/kH, 38.0f);
          ren.draw_mtoon_avatar(wmL, XMMatrixIdentity(), vp, eye, true);
          ren.draw_lines(make_contact_highlights(avL), vp);
          hs.section_tag = "S01 WHAT_IS_THE_PROBLEM (NO_COLLIDER)";
          hs.extra_note = "WITHOUT COLLISION HANDLING, HAIR AND CLOTH PENETRATE BODY MESH";
        } else if (sec < 36.0f) {
          // S02..S05: Synchronized Split-Screen Method Comparison
          hs.split_compare = true;
          XMFLOAT3 eye{0, 1.05f, 2.25f}, at{0, 0.92f, 0}; float fov = 38.0f;
          bool show_hl = false;
          if (sec < 12.0f) {
            hs.section_tag = "S02 METHOD_IDENTIFICATION";
            hs.extra_note = "IDENTICAL MODEL, MOTION, TIMESTEP, CAMERA AND LIGHTING ON BOTH SIDES";
          } else if (sec < 20.0f) {
            float u = smoothstep01((sec - 12.0f) / 8.0f);
            float ang = u * 0.55f;
            float rad = lerpf(2.25f, 1.05f, u);
            eye = {rad * std::sin(ang), lerpf(1.05f, 1.24f, u), rad * std::cos(ang)};
            at = {0, lerpf(0.92f, 1.18f, u), 0}; fov = lerpf(38.0f, 34.0f, u);
            show_hl = true;
            hs.section_tag = "S03 CONTACT_LOCALIZATION";
            hs.extra_note = "RED MARKERS SHOW ACTIVE PENETRATION POINTS ONLY (NO DEBUG RAY CLUTTER)";
          } else if (sec < 30.0f) {
            eye = {0.55f, 1.22f, 0.95f}; at = {0, 1.16f, 0}; fov = 34.0f; show_hl = true;
            hs.section_tag = "S04 MEASURED_STATE_TRANSITION";
            hs.disclosure_badge = is_freeze ? "FREEZE_FRAME" : "SLOW_MOTION_0.25X";
            hs.extra_note = "REAL MEASURED PENETRATION DROP SYNCHRONIZED PER FRAME";
          } else {
            float u = smoothstep01((sec - 30.0f) / 6.0f);
            eye = {lerpf(0.55f, -0.35f, u), lerpf(1.22f, 1.02f, u), lerpf(0.95f, 2.15f, u)};
            at = {0, lerpf(1.16f, 0.90f, u), 0};
            hs.section_tag = "S05 TEMPORAL_BEHAVIOR";
            hs.extra_note = "CONTINUOUS MULTI-CLIP TRANSITION UNDER CPU-ONLY DYNAMIC SOLVER";
          }
          XMMATRIX vp = make_vp(eye, at, 640.0f/720.0f, fov);
          ren.set_vp(0, 0, 640, 720); ren.draw_mtoon_avatar(wmL, XMMatrixIdentity(), vp, eye, true); if (show_hl) ren.draw_lines(make_contact_highlights(avL), vp);
          ren.set_vp(640, 0, 640, 720); ren.draw_mtoon_avatar(wmR, XMMatrixIdentity(), vp, eye, true); if (show_hl) ren.draw_lines(make_contact_highlights(avR), vp);
        } else if (sec < 43.0f) {
          // S06: REMAINING_LIMITATIONS (Honest KI-001 Necktie + Neck Joint + Thin Shell disclosure!)
          float u = smoothstep01((sec - 36.0f) / 3.0f);
          XMFLOAT3 eye{lerpf(0.25f, 0.08f, u), lerpf(1.26f, 1.28f, u), lerpf(0.92f, 0.72f, u)}, at{0, 1.24f, 0};
          XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW)/kH, 32.0f);
          ren.draw_mtoon_avatar(wmR, XMMatrixIdentity(), vp, eye, true);
          ren.draw_lines(make_contact_highlights(avR), vp);
          hs.section_tag = "S06 REMAINING_LIMITATIONS (KI-001..KI-004)";
          hs.disclosure_badge = is_freeze ? "FREEZE_FRAME | KNOWN_LIMITATION" : "KNOWN_LIMITATION";
          hs.transition_badge = "REGRESSED";
          hs.show_ki_card = true;
          hs.extra_note = "KI-001 NECKTIE | KI-002 CLOTH-TO-CLOTH | KI-003 SKIRT-LEG | KI-004 UNDERLAYER";
        } else {
          // S07: VERIFIED_SCOPE
          XMFLOAT3 eye{0.35f*std::sin(sec), 1.00f, 2.35f}, at{0, 0.88f, 0};
          ren.draw_mtoon_avatar(wmR, XMMatrixIdentity(), make_vp(eye, at, static_cast<float>(kW)/kH, 38.0f), eye, true);
          hs.section_tag = "S07 VERIFIED_SCOPE (HOLD / HUMAN_ONLY)";
          hs.disclosure_badge = "RIGHTS_HOLD";
          hs.transition_badge = "";
          hs.extra_note = "400 AV @ 60S = PERFORMANCE_ONLY | CONTINUOUS_RATED = NOT_QUALIFIED (SHELL_P95=26.038MM)";
        }
        ren.readback(bgra);
        if (is_freeze) frozen_bgra = bgra;
      } else {
        bgra = frozen_bgra;
        if (sec >= 36.0f) { hs.section_tag = "S06 REMAINING_LIMITATIONS (KI-001..KI-004)"; hs.disclosure_badge = "FREEZE_FRAME | KNOWN_LIMITATION"; hs.transition_badge = "REGRESSED"; hs.show_ki_card = true; hs.extra_note = "KI-001 NECKTIE | KI-002 CLOTH-TO-CLOTH | KI-003 SKIRT-LEG | KI-004 UNDERLAYER"; }
        else { hs.split_compare = true; hs.section_tag = "S04 MEASURED_STATE_TRANSITION"; hs.disclosure_badge = "FREEZE_FRAME"; hs.extra_note = "REAL MEASURED PENETRATION DROP SYNCHRONIZED PER FRAME"; }
      }
      if (!is_freeze) frozen_bgra.clear();
      stamp_hud(bgra, hs);
      rs += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vlogs.push_back({"MAIN_EXPLAINER", "atg_collision_state_transition_explainer.mp4", 48.0, ps/nF, rs/nF, nF, 2});
    std::cout << "R4_DONE atg_collision_state_transition_explainer.mp4 (48.0s)\n";
  }

  // ==========================================================================
  // 2..7: Skipped when --targeted-ki-rerender is active!
  // ==========================================================================
  if (!targeted_two_only) {
  {
    const int nF = 32 * kFps;
    AvatarAgent avL, avR;
    avL.init(0, 0, 3, 0.0f, 1.0f, 1.0f, 0.0f, qlib, sdfs, sp_nodes);
    avR.init(0, 0, 3, 0.0f, 1.0f, 1.0f, 0.0f, qlib, sdfs, sp_nodes);
    FILE* pipe = open_mp4(vid_dir + "/deltamon_collision_before_after_extended.mp4", nF);
    double ps = 0, rs = 0; float sim_t = 0; int pf = 0;
    for (int f = 0; f < nF; ++f) {
      float sec = f / static_cast<float>(kFps);
      bool slow = (sec >= 16.0f && sec < 26.0f);
      if (!slow || (f % 4 == 0)) {
        double tp0 = now_ns();
        for (int k = 0; k < (slow ? 1 : 2); ++k) { sim_t += kDt; pf++; avL.step(qlib, sdfs, sp_nodes, sim_t, CM_NO_COLLIDER); avR.step(qlib, sdfs, sp_nodes, sim_t, CM_ATG_SDF); }
        ps += (now_ns() - tp0) * 1e-6;
      }
      double tr0 = now_ns();
      ren.build_posed(&avL.last_qf, &avL, sp_nodes, wmL); ren.build_posed(&avR.last_qf, &avR, sp_nodes, wmR);
      ren.begin_frame(0.15f, 0.18f, 0.25f);
      float u_in = smoothstep01((sec - 6.0f) / 10.0f), u_out = smoothstep01((sec - 26.0f) / 6.0f);
      float rad = lerpf(lerpf(2.35f, 1.08f, u_in), 2.35f, u_out);
      float ang = lerpf(0.0f, 0.65f, u_in) * (1.0f - u_out);
      XMFLOAT3 eye{rad * std::sin(ang), lerpf(lerpf(1.02f, 1.24f, u_in), 1.02f, u_out), rad * std::cos(ang)};
      XMFLOAT3 at{0, lerpf(lerpf(0.90f, 1.16f, u_in), 0.90f, u_out), 0};
      XMMATRIX vp = make_vp(eye, at, 640.0f/720.0f, lerpf(lerpf(38.0f, 34.0f, u_in), 38.0f, u_out));
      ren.set_vp(0, 0, 640, 720); ren.draw_mtoon_avatar(wmL, XMMatrixIdentity(), vp, eye, true);
      if (slow) ren.draw_lines(make_contact_highlights(avL), vp);
      ren.set_vp(640, 0, 640, 720); ren.draw_mtoon_avatar(wmR, XMMatrixIdentity(), vp, eye, true);
      if (slow) ren.draw_lines(make_contact_highlights(avR), vp);
      ren.readback(bgra);
      HudState hs{}; hs.split_compare = true; hs.motion_id = "UAL_DANCE_LOOP->WALK"; hs.frame_id = pf; hs.sim_time_s = sim_t;
      hs.disclosure_badge = slow ? "SLOW_MOTION_0.25X" : "";
      hs.contact_state = avR.contact_state; hs.oracle_verdict = avR.oracle_verdict;
      hs.pen_text = "L:" + fmt_f1(avL.max_pen_mm) + " -> R:" + fmt_f1(avR.max_pen_mm) + " MM";
      hs.unres_text = "L:" + std::to_string(avL.unres_cnt) + " -> R:" + std::to_string(avR.unres_cnt);
      hs.transition_badge = (avR.max_pen_mm + 2.0f < avL.max_pen_mm) ? "IMPROVED" : "UNCHANGED";
      hs.extra_note = "CONTINUOUS DOLLY-IN & ORBIT COMPARISON | SAME MODEL, MOTION, CAMERA & LIGHTING";
      stamp_hud(bgra, hs); rs += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vlogs.push_back({"COLLISION_BEFORE_AFTER", "deltamon_collision_before_after_extended.mp4", 32.0, ps/nF, rs/nF, nF, 2});
    std::cout << "R4_DONE deltamon_collision_before_after_extended.mp4 (32.0s)\n";
  }

  // ==========================================================================
  // 3. SPRINGBONE_DETAIL: deltamon_springbone_explained.mp4 (22.0s = 660f)
  // Clean MToon hair & shoulder secondary motion close-up orbit (NO raw ray clutter!)
  // ==========================================================================
  {
    const int nF = 22 * kFps;
    AvatarAgent av; av.init(0, 0, 2, 0.0f, 1.0f, 1.0f, 0.0f, qlib, sdfs, sp_nodes);
    FILE* pipe = open_mp4(vid_dir + "/deltamon_springbone_explained.mp4", nF);
    double ps = 0, rs = 0; float sim_t = 0; int pf = 0;
    for (int f = 0; f < nF; ++f) {
      float sec = f / static_cast<float>(kFps);
      double tp0 = now_ns();
      for (int k = 0; k < 2; ++k) { sim_t += kDt; pf++; av.step(qlib, sdfs, sp_nodes, sim_t, CM_ATG_SDF); }
      ps += (now_ns() - tp0) * 1e-6;
      double tr0 = now_ns();
      ren.build_posed(&av.last_qf, &av, sp_nodes, wm);
      ren.begin_frame(0.16f, 0.19f, 0.26f);
      float ang = -0.35f + 1.15f * smoothstep01(sec / 22.0f);
      XMFLOAT3 eye{0.92f * std::sin(ang), 1.30f, 0.92f * std::cos(ang)}, at{0, 1.24f, 0};
      ren.draw_mtoon_avatar(wm, XMMatrixIdentity(), make_vp(eye, at, static_cast<float>(kW)/kH, 34.0f), eye, true);
      ren.readback(bgra);
      HudState hs{}; hs.motion_id = "UAL_DANCE_LOOP->TALKING"; hs.frame_id = pf; hs.sim_time_s = sim_t;
      hs.section_tag = "SPRINGBONE HAIR & SHOULDER SECONDARY MOTION (CLEAN MTOON)";
      hs.contact_state = av.contact_state; hs.oracle_verdict = av.oracle_verdict;
      hs.pen_text = fmt_f1(av.max_pen_mm) + " MM"; hs.unres_text = std::to_string(av.unres_cnt);
      hs.extra_note = "159 REAL SPRINGBONE NODES DRIVEN BY ATG ADAPTIVE SDF | NO DEBUG RAY CLUTTER";
      stamp_hud(bgra, hs); rs += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vlogs.push_back({"SPRINGBONE_DETAIL", "deltamon_springbone_explained.mp4", 22.0, ps/nF, rs/nF, nF, 1});
    std::cout << "R4_DONE deltamon_springbone_explained.mp4 (22.0s)\n";
  }

  // ==========================================================================
  // 4. BONE_MOTION: deltamon_bone_motion_explained.mp4 (22.0s = 660f)
  // Full-body tracking camera + intentional bone hierarchy toggle (7s..15s)
  // ==========================================================================
  {
    const int nF = 22 * kFps;
    AvatarAgent av; av.init(0, 5, 10, 0.0f, 1.0f, 1.0f, 0.0f, qlib, sdfs, sp_nodes);
    FILE* pipe = open_mp4(vid_dir + "/deltamon_bone_motion_explained.mp4", nF);
    double ps = 0, rs = 0; float sim_t = 0; int pf = 0;
    for (int f = 0; f < nF; ++f) {
      float sec = f / static_cast<float>(kFps);
      bool bone_on = (sec >= 7.0f && sec < 15.0f);
      double tp0 = now_ns();
      for (int k = 0; k < 2; ++k) { sim_t += kDt; pf++; av.step(qlib, sdfs, sp_nodes, sim_t, CM_ATG_SDF); }
      ps += (now_ns() - tp0) * 1e-6;
      double tr0 = now_ns();
      ren.build_posed(&av.last_qf, &av, sp_nodes, wm);
      ren.begin_frame(0.15f, 0.18f, 0.25f);
      float ang = 0.55f * std::sin(sec * 0.35f);
      XMFLOAT3 eye{2.55f * std::sin(ang), 1.02f, 2.55f * std::cos(ang)}, at{0, 0.85f, 0};
      XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW)/kH, 40.0f);
      ren.draw_mtoon_avatar(wm, XMMatrixIdentity(), vp, eye, true);
      if (bone_on) ren.draw_lines(make_bone_hierarchy_only(av), vp);
      ren.readback(bgra);
      HudState hs{}; hs.motion_id = "UAL_JOG_FWD->INTERACT"; hs.frame_id = pf; hs.sim_time_s = sim_t;
      hs.section_tag = bone_on ? "BONE_HIERARCHY_OVERLAY: ON (11 CORE BONES)" : "FULL-BODY QUATERNIUS RETARGETED MOTION";
      hs.contact_state = av.contact_state; hs.oracle_verdict = av.oracle_verdict;
      hs.pen_text = fmt_f1(av.max_pen_mm) + " MM"; hs.unres_text = std::to_string(av.unres_cnt);
      hs.extra_note = "FULL-BODY TRACKING CAMERA | QUATERNIUS CC0 UAL1_STANDARD.FBX RETARGET";
      stamp_hud(bgra, hs); rs += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vlogs.push_back({"BONE_MOTION", "deltamon_bone_motion_explained.mp4", 22.0, ps/nF, rs/nF, nF, 1});
    std::cout << "R4_DONE deltamon_bone_motion_explained.mp4 (22.0s)\n";
  }

  // ==========================================================================
  // 5..7: CROWD_250 (22s), CROWD_400 (32s), CROWD_500 (4.5s) — ZERO JUMP CUTS!
  // Continuous crane-out & orbit from 1-avatar hair close-up to full N-avatar fleet!
  // ==========================================================================
  auto render_crowd = [&](const std::string& id, const std::string& fname, int n_av, double dur_s, bool wide_only_pan) {
    const int nF = static_cast<int>(std::round(dur_s * kFps));
    std::mt19937 rng(20261225 + n_av);
    std::uniform_real_distribution<float> u_ph(0.0f, 2.5f), u_tmp(0.84f, 1.16f), u_amp(0.86f, 1.08f), u_yaw(-0.42f, 0.42f);
    std::vector<AvatarAgent> crowd(n_av);
    for (int i = 0; i < n_av; ++i) {
      int ca = i % static_cast<int>(qlib.clips.size());
      int cb = (i * 5 + 3) % static_cast<int>(qlib.clips.size());
      crowd[i].init(i, ca, cb, u_ph(rng), u_tmp(rng), u_amp(rng), u_yaw(rng), qlib, sdfs, sp_nodes);
    }
    int cols = static_cast<int>(std::ceil(std::sqrt(n_av * 1.45)));
    int rows = static_cast<int>(std::ceil(static_cast<double>(n_av) / cols));
    // Place avatar #0 front-center (0, 0, 0) so crane-out starts cleanly on hero avatar #0!
    std::vector<XMFLOAT3> pos_grid(n_av);
    pos_grid[0] = {0.0f, 0.0f, 0.0f};
    int placed = 1;
    for (int rr = 0; rr < rows && placed < n_av; ++rr) {
      for (int cc = 0; cc < cols && placed < n_av; ++cc) {
        float x = (cc - cols * 0.5f + 0.5f) * 1.25f;
        float z = -rr * 1.25f;
        if (rr == 0 && std::abs(x) < 0.7f) continue; // reserve (0,0,0) for hero #0
        pos_grid[placed++] = {x, 0.0f, z};
      }
    }

    FILE* pipe = open_mp4(vid_dir + "/" + fname, nF);
    double ps = 0, rs = 0; float sim_t = 0; int pf = 0;
    std::array<std::vector<XMFLOAT4X4>, 16> bwm;

    for (int f = 0; f < nF; ++f) {
      float u = f / static_cast<float>(std::max(nF - 1, 1));
      double tp0 = now_ns();
      for (int k = 0; k < 2; ++k) {
        sim_t += kDt; pf++;
        std::atomic<int> nxt{0};
        pool.run([&](int) {
          for (;;) { int k0 = nxt.fetch_add(8, std::memory_order_relaxed); if (k0 >= n_av) break;
            int k1 = std::min(n_av, k0 + 8); for (int j = k0; j < k1; ++j) crowd[j].step(qlib, sdfs, sp_nodes, sim_t, CM_ATG_SDF); }
        });
      }
      double step_ms = (now_ns() - tp0) * 0.5e-6; // per 60Hz physics step
      ps += step_ms;

      double tr0 = now_ns();
      for (int g = 0; g < 16; ++g) ren.build_posed(&crowd[g].last_qf, &crowd[g], sp_nodes, bwm[g]);
      ren.begin_frame(0.14f, 0.17f, 0.24f);

      float max_dist = 7.5f + rows * 0.72f;
      XMFLOAT3 eye, at; float fov = 42.0f;
      if (wide_only_pan) {
        float ang = lerpf(-0.22f, 0.22f, smoothstep01(u));
        eye = {max_dist * std::sin(ang), 4.6f + rows * 0.22f, max_dist * std::cos(ang)};
        at  = {0.0f, 0.8f, -rows * 0.48f}; fov = 45.0f;
      } else {
        // Continuous crane-out from 1-avatar hair close-up (u=0..0.18) -> smooth pull-back & orbit (u=0.18..1.0)
        float uc = smoothstep01((u - 0.14f) / 0.62f);
        float orb = smoothstep01((u - 0.55f) / 0.45f) * 0.42f;
        float dist = lerpf(1.12f, max_dist, uc);
        float ey = lerpf(1.26f, 4.0f + rows * 0.20f, uc);
        float az = lerpf(0.0f, -rows * 0.46f, uc);
        eye = {dist * std::sin(orb), ey, dist * std::cos(orb)};
        at  = {0.0f, lerpf(1.20f, 0.80f, uc), az};
        fov = lerpf(34.0f, 45.0f, uc);
      }

      XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW)/kH, fov);
      bool close_outl = (eye.z < 3.5f);
      // Simple forward-hemisphere culling so close-up crane-out stays blazing fast!
      Vec3 fwd = norm3({at.x - eye.x, at.y - eye.y, at.z - eye.z});
      for (int i = 0; i < n_av; ++i) {
        const auto& pg = pos_grid[i];
        Vec3 to_av{pg.x - eye.x, 0.9f - eye.y, pg.z - eye.z};
        if (dot3(to_av, fwd) < -1.0f) continue;
        XMMATRIX iw = XMMatrixRotationY(crowd[i].facing_yaw) * XMMatrixTranslation(pg.x, pg.y, pg.z);
        ren.draw_mtoon_avatar(bwm[i % 16], iw, vp, eye, close_outl && i == 0);
      }
      ren.readback(bgra);
      HudState hs{}; hs.motion_id = "16_QUATERNIUS_CC0_CLIPS"; hs.frame_id = pf; hs.sim_time_s = sim_t;
      hs.section_tag = std::to_string(n_av) + " AVATARS (" + std::to_string(n_av * 159) + " NODES) | CONTINUOUS CAMERA";
      hs.disclosure_badge = (n_av == 500) ? "SHORT_BURST_ONLY_<=5S" : "";
      hs.contact_state = crowd[0].contact_state; hs.oracle_verdict = "NOT_MEASURED";
      hs.pen_text = "AV0:" + fmt_f1(crowd[0].max_pen_mm) + "MM"; hs.unres_text = "AV0:" + std::to_string(crowd[0].unres_cnt);
      hs.extra_note = "ACTUAL CPU PHYSICS: " + fmt_f1(static_cast<float>(step_ms)) + " MS/STEP | OFFLINE_RENDERED (NOT REALTIME GPU)";
      stamp_hud(bgra, hs); rs += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vlogs.push_back({id, fname, dur_s, ps/nF, rs/nF, nF, n_av});
    std::cout << "R4_DONE " << fname << " (" << dur_s << "s, phys=" << std::fixed << std::setprecision(2) << (ps/nF) << "ms, ren=" << (rs/nF) << "ms)\n";
  };
  render_crowd("CROWD_250", "deltamon_crowd_250_extended.mp4", 250, 22.0, false);
  render_crowd("CROWD_400", "deltamon_crowd_400_extended.mp4", 400, 32.0, false);
  render_crowd("CROWD_500", "deltamon_crowd_500_short_burst.mp4", 500, 4.5, true);
  } // end if (!targeted_two_only)

  // ==========================================================================
  // 8. RESIDUAL_FAILURES: deltamon_residual_failures_explained.mp4 (22.0s = 660f)
  // Honest close-up + freeze-frame disclosure of KI-001, KI-002, KI-003, KI-004!
  // ==========================================================================
  {
    const int nF = 22 * kFps;
    AvatarAgent av; av.init(0, 6, 14, 0.0f, 1.25f, 1.25f, 0.0f, qlib, sdfs, sp_nodes);
    FILE* pipe = open_mp4(vid_dir + "/deltamon_residual_failures_explained.mp4", nF);
    double ps = 0, rs = 0; float sim_t = 0; int pf = 0;
    frozen_bgra.clear();
    for (int f = 0; f < nF; ++f) {
      float sec = f / static_cast<float>(kFps);
      bool frz = (sec >= 3.5f && sec < 5.5f) || (sec >= 9.0f && sec < 11.0f) || (sec >= 14.5f && sec < 16.5f) || (sec >= 20.0f && sec < 22.0f);
      if (!frz) {
        double tp0 = now_ns();
        for (int k = 0; k < 2; ++k) { sim_t += kDt; pf++; av.step(qlib, sdfs, sp_nodes, sim_t, CM_ATG_SDF); }
        ps += (now_ns() - tp0) * 1e-6;
      }
      HudState hs{}; hs.motion_id = "UAL_SPRINT->PUNCH_CROSS"; hs.frame_id = pf; hs.sim_time_s = sim_t;
      hs.contact_state = av.contact_state; hs.oracle_verdict = av.oracle_verdict;
      hs.pen_text = fmt_f1(av.max_pen_mm) + " MM"; hs.unres_text = std::to_string(av.unres_cnt);
      hs.transition_badge = "REGRESSED";
      hs.disclosure_badge = frz ? "FREEZE_FRAME | KNOWN_LIMITATION" : "KNOWN_LIMITATION";

      auto set_ki_labels = [&]() {
        if (sec < 5.5f) {
          hs.section_tag = "KI-001_NECKTIE_BEHAVIOR (FLOAT & LATERAL SHIFT)";
          hs.extra_note = "RETAINED KNOWN_LIMITATION (OUT OF SCOPE) - NOT HIDDEN OR CLAIMED FIXED";
        } else if (sec < 11.0f) {
          hs.section_tag = "KI-002_CLOTH_TO_CLOTH_SELF_COLLISION_MISSING";
          hs.extra_note = "REF F0686 / 9.4MM / UNRES:1 / ATG-GEO-002 THIN_SHELL (SHELL_P95=26.038MM)";
        } else if (sec < 16.5f) {
          hs.section_tag = "KI-003_SKIRT_LEG_PENETRATION";
          hs.extra_note = "REF F0476 / 22.1MM / UNRES:2 / ORACLE: SHELL_PENETRATION (UNRESOLVED)";
        } else {
          hs.section_tag = "KI-004_UNDERLAYER_BLEED_THROUGH";
          hs.extra_note = "REF F0336 / L:65.9->R:22.1MM (L:38->R:3) VISUALLY UNRESOLVED (INV-005)";
        }
      };
      set_ki_labels();

      double tr0 = now_ns();
      if (!frz || frozen_bgra.empty()) {
        ren.build_posed(&av.last_qf, &av, sp_nodes, wm);
        ren.begin_frame(0.15f, 0.17f, 0.23f);
        XMFLOAT3 eye, at;
        if (sec < 5.5f)       { eye = {0.18f, 1.26f, 0.68f}; at = {0.0f, 1.22f, 0.0f}; }
        else if (sec < 11.0f) { eye = {0.42f, 1.15f, 0.92f}; at = {0.0f, 1.08f, 0.0f}; }
        else if (sec < 16.5f) { eye = {0.28f, 0.78f, 1.12f}; at = {0.0f, 0.72f, 0.0f}; }
        else                  { eye = {0.22f, 0.96f, 0.96f}; at = {0.0f, 0.90f, 0.0f}; }
        XMMATRIX vp = make_vp(eye, at, static_cast<float>(kW)/kH, 34.0f);
        ren.draw_mtoon_avatar(wm, XMMatrixIdentity(), vp, eye, true);
        ren.draw_lines(make_contact_highlights(av), vp);
        ren.readback(bgra);
        if (frz) frozen_bgra = bgra;
      } else {
        bgra = frozen_bgra;
      }
      if (!frz) frozen_bgra.clear();
      stamp_hud(bgra, hs); rs += (now_ns() - tr0) * 1e-6;
      std::fwrite(bgra.data(), 1, bgra.size(), pipe);
    }
    _pclose(pipe);
    vlogs.push_back({"RESIDUAL_FAILURES", "deltamon_residual_failures_explained.mp4", 22.0, ps/nF, rs/nF, nF, 1});
    std::cout << "R4_DONE deltamon_residual_failures_explained.mp4 (22.0s)\n";
  }

  if (targeted_two_only) return 0;

  // Dump render telemetry + frame_metric_binding + state_transition_timeline
  {
    std::ofstream f(cache_dir + "/v049r4_render_telemetry.json");
    f << std::fixed << std::setprecision(3) << "{\n  \"videos\": [\n";
    for (size_t i = 0; i < vlogs.size(); ++i) {
      f << "    {\"id\": \"" << vlogs[i].id << "\", \"filename\": \"" << vlogs[i].file
        << "\", \"duration_sec\": " << vlogs[i].dur_s << ", \"frames\": " << vlogs[i].frames
        << ", \"fps\": 30, \"resolution\": \"1280x720\", \"avatars\": " << vlogs[i].avatars
        << ", \"physics_avg_ms\": " << vlogs[i].phys_ms << ", \"render_avg_ms\": " << vlogs[i].ren_ms << "}"
        << (i + 1 < vlogs.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";

    std::ofstream fm(wdir + "/evidence/frame_metric_binding.json");
    fm << std::fixed << std::setprecision(2) << "{\n  \"source\": \"atg_collision_state_transition_explainer.mp4\",\n  \"samples\": [\n";
    for (size_t i = 0; i < main_metrics.size(); ++i) {
      const auto& m = main_metrics[i];
      fm << "    {\"frame\": " << m.frame << ", \"sim_t\": " << m.sim_t
         << ", \"pen_before_mm\": " << m.pen_before_mm << ", \"pen_after_mm\": " << m.pen_after_mm
         << ", \"unres_before\": " << m.unres_before << ", \"unres_after\": " << m.unres_after
         << ", \"contact_state\": \"" << m.state << "\", \"oracle_verdict\": \"" << m.oracle
         << "\", \"transition_badge\": \"" << m.badge << "\"}" << (i + 1 < main_metrics.size() ? "," : "") << "\n";
    }
    fm << "  ]\n}\n";
  }
  return 0;
}
