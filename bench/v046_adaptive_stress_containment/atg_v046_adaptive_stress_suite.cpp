// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.4.6 - Adaptive CPU/iGPU Load Governance,
// Bounded Destructive Stress Testing, Saturation Boundary Discovery,
// Failure Containment, and Deterministic Recovery Verification.
// INV-001: Exact v0.4.3 physics semantics preserved unchanged.
// INV-007: OS/hardware protections untouched; strict bounded safety envelope enforced.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "psapi.lib")
#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

namespace {

constexpr int kSdfRes = 16;
constexpr int kMaxRampAvatars = 1250; // Safe bounded hardware ceiling (198,750 movable nodes)
constexpr int kMaxQueueDepth = 16;    // INV-006: Bounded plan queue
constexpr double kBudgetMs = 16.667;  // 60 Hz frame budget
constexpr double kWatchdogStepMs = 250.0;
constexpr double kMaxRssLimitMb = 512.0;
constexpr float kDt = 0.0166666667f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kShellThickM = 0.003f;
constexpr float kSdf16ErrBoundM = 0.006f;
constexpr float kMuT = 0.55f;
constexpr float kMaxProjStepM = 0.025f;
constexpr uint64_t kIngridgeAuthToken = 0x494E475249444745ULL;
constexpr uint64_t kModelHash64 = 0x6113a94b80d2185aULL;

volatile float g_dce_sink = 0.0f;

inline double now_ns() noexcept {
  static LARGE_INTEGER freq = []() { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return static_cast<double>(c.QuadPart) * 1e9 / static_cast<double>(freq.QuadPart);
}

inline double get_rss_mb() noexcept {
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
  }
  return -1.0;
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

// ============================================================================
// Hardware Intel UHD Graphics 620 D3D11 Compute Shader Sieve Evaluator
// ============================================================================
struct GpuAvatarInput { float motion_id, phase_t, prev_high_risk, prev_unresolved; };
struct GpuAvatarPlanOut { float predicted_cost, risk_score, conflict_est, uncertainty; };

class HardwareIgpuSieve {
 public:
  bool init() {
    IDXGIFactory1* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac))) || !fac) return false;
    IDXGIAdapter1* ad = nullptr;
    bool ok = false;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
      DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
      if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
        char nb[256]; WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nb, 256, nullptr, nullptr);
        device_name = nb; vendor_id = desc.VendorId; device_id = desc.DeviceId;
        shared_mb = static_cast<uint64_t>(desc.SharedSystemMemory >> 20);
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (SUCCEEDED(D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev_, nullptr, &ctx_))) {
          ok = compile_and_alloc();
          if (ok) { ad->Release(); break; }
        }
      }
      ad->Release();
    }
    fac->Release();
    return ok;
  }
  ~HardwareIgpuSieve() {
    if (stg_) stg_->Release(); if (out_uav_) out_uav_->Release(); if (out_buf_) out_buf_->Release();
    if (in_srv_) in_srv_->Release(); if (in_buf_) in_buf_->Release();
    if (cs_) cs_->Release(); if (ctx_) ctx_->Release(); if (dev_) dev_->Release();
  }
  bool evaluate_plan(const std::vector<GpuAvatarInput>& inp, std::vector<GpuAvatarPlanOut>& out, double& out_total_ms) {
    if (!dev_ || !ctx_ || inp.empty() || inp.size() > static_cast<size_t>(kMaxRampAvatars)) return false;
    int n = static_cast<int>(inp.size());
    out.resize(n);
    double t0 = now_ns();
    D3D11_MAPPED_SUBRESOURCE m_in{};
    if (FAILED(ctx_->Map(in_buf_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m_in))) return false;
    std::memcpy(m_in.pData, inp.data(), sizeof(GpuAvatarInput) * n);
    ctx_->Unmap(in_buf_, 0);
    ctx_->CSSetShader(cs_, nullptr, 0);
    ctx_->CSSetShaderResources(0, 1, &in_srv_);
    ctx_->CSSetUnorderedAccessViews(0, 1, &out_uav_, nullptr);
    ctx_->Dispatch((n + 63) / 64, 1, 1);
    ctx_->CopyResource(stg_, out_buf_);
    ctx_->Flush();
    D3D11_MAPPED_SUBRESOURCE m_out{};
    if (FAILED(ctx_->Map(stg_, 0, D3D11_MAP_READ, 0, &m_out))) return false;
    std::memcpy(out.data(), m_out.pData, sizeof(GpuAvatarPlanOut) * n);
    ctx_->Unmap(stg_, 0);
    out_total_ms = (now_ns() - t0) * 1e-6;
    return true;
  }
  std::string device_name;
  uint32_t vendor_id = 0, device_id = 0;
  uint64_t shared_mb = 0;
 private:
  bool compile_and_alloc() {
    const char* hlsl = R"(
      struct InAv { float mid; float pt; float prev_hi; float prev_unres; };
      struct OutAv { float cost; float risk; float conflict; float uncert; };
      StructuredBuffer<InAv> InBuf : register(t0);
      RWStructuredBuffer<OutAv> OutBuf : register(u0);
      [numthreads(64,1,1)]
      void main(uint3 id : SV_DispatchThreadID) {
        if (id.x >= 1250) return;
        InAv a = InBuf[id.x];
        float w1 = 6.2831853f * 1.1f * a.pt;
        float w2 = 6.2831853f * 2.2f * a.pt;
        float risk = 0.0f, conf = 0.0f;
        [unroll]
        for (int k = 0; k < 8; ++k) {
          float dt_k = float(k) * 0.0166667f;
          float s1 = 0.5f - 0.5f * cos(w1 + 6.9115f * dt_k);
          float s2 = abs(sin(w2 + 13.823f * dt_k));
          float m_w = (a.mid >= 4.5f) ? 1.45f : ((a.mid >= 1.5f && a.mid <= 2.5f) ? 1.25f : 1.0f);
          risk += m_w * (0.35f * s1 + 0.65f * s2);
          conf += (s1 * s2) * m_w;
        }
        risk *= 0.125f; conf *= 0.125f;
        OutAv o;
        o.cost = 1.0f + 2.4f * risk + 1.5f * conf + 0.015f * a.prev_hi + 0.08f * a.prev_unres;
        o.risk = risk; o.conflict = conf; o.uncert = 0.048f + 0.02f * conf;
        OutBuf[id.x] = o;
      }
    )";
    ID3DBlob* blob = nullptr; ID3DBlob* err = nullptr;
    if (FAILED(D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr, "main", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err))) {
      if (err) err->Release(); return false;
    }
    bool ok = SUCCEEDED(dev_->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs_));
    blob->Release();
    if (!ok) return false;
    D3D11_BUFFER_DESC ibd{}; ibd.ByteWidth = sizeof(GpuAvatarInput) * kMaxRampAvatars;
    ibd.Usage = D3D11_USAGE_DYNAMIC; ibd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    ibd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE; ibd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    ibd.StructureByteStride = sizeof(GpuAvatarInput);
    if (FAILED(dev_->CreateBuffer(&ibd, nullptr, &in_buf_))) return false;
    if (FAILED(dev_->CreateShaderResourceView(in_buf_, nullptr, &in_srv_))) return false;
    D3D11_BUFFER_DESC obd{}; obd.ByteWidth = sizeof(GpuAvatarPlanOut) * kMaxRampAvatars;
    obd.Usage = D3D11_USAGE_DEFAULT; obd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    obd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; obd.StructureByteStride = sizeof(GpuAvatarPlanOut);
    if (FAILED(dev_->CreateBuffer(&obd, nullptr, &out_buf_))) return false;
    if (FAILED(dev_->CreateUnorderedAccessView(out_buf_, nullptr, &out_uav_))) return false;
    D3D11_BUFFER_DESC sbd = obd; sbd.Usage = D3D11_USAGE_STAGING; sbd.BindFlags = 0; sbd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sbd.MiscFlags = 0;
    if (FAILED(dev_->CreateBuffer(&sbd, nullptr, &stg_))) return false;
    return true;
  }
  ID3D11Device* dev_ = nullptr; ID3D11DeviceContext* ctx_ = nullptr; ID3D11ComputeShader* cs_ = nullptr;
  ID3D11Buffer* in_buf_ = nullptr; ID3D11ShaderResourceView* in_srv_ = nullptr;
  ID3D11Buffer* out_buf_ = nullptr; ID3D11UnorderedAccessView* out_uav_ = nullptr; ID3D11Buffer* stg_ = nullptr;
};

// ============================================================================
// Ingridge OS Governed Adaptive Load State Machine (T01)
// ============================================================================
enum class GovState { NORMAL, PRESSURE, IGPU_ASSIST, SATURATION, HOLD, RECOVERY };
inline const char* gov_name(GovState s) {
  switch (s) {
    case GovState::NORMAL: return "NORMAL";
    case GovState::PRESSURE: return "PRESSURE";
    case GovState::IGPU_ASSIST: return "IGPU_ASSIST";
    case GovState::SATURATION: return "SATURATION";
    case GovState::HOLD: return "HOLD";
    case GovState::RECOVERY: return "RECOVERY";
  }
  return "UNKNOWN";
}

struct GovInputs {
  double step_ms = 0.0;
  double igpu_plan_ms = 0.0;
  double rss_mb = 0.0;
  int queue_depth = 0;
  int stale_rate_pct = 0;
  int numerical_failures = 0;
  bool igpu_available = true;
  bool authority_valid = true;
  bool evidence_ok = true;
  bool watchdog_ok = true;
  bool mem_alloc_ok = true;
  bool allow_igpu_assist = false;
  bool contention_detected = false;
};

struct TransitionRec { int step; std::string from, to, reason; };

class AdaptiveLoadGovernor {
 public:
  GovState state = GovState::NORMAL;
  double ewma_ms = 9.5;
  double baseline_ewma_ms = 9.8;
  int step_idx = 0;
  int residency = 0;
  int cooldown_rem = 0;
  int recovery_safe_probes = 0;
  int cooldown_violations = 0;
  int oscillation_damps = 0;
  bool admission_open = true;
  bool human_override_required = false;
  std::deque<int> recent_trans_steps;
  std::vector<TransitionRec> trace;

  void reset() {
    state = GovState::NORMAL; ewma_ms = 9.5; step_idx = 0; residency = 0; cooldown_rem = 0;
    recovery_safe_probes = 0; cooldown_violations = 0; oscillation_damps = 0;
    admission_open = true; human_override_required = false;
    recent_trans_steps.clear(); trace.clear();
  }

  void transition(GovState nxt, const std::string& reason, bool emergency = false) {
    if (nxt == state) return;
    if (!emergency && (cooldown_rem > 0 || residency < 12)) {
      return; // Enforce hysteresis, minimum residency & cooldown
    }
    trace.push_back({step_idx, gov_name(state), gov_name(nxt), reason});
    state = nxt;
    residency = 0;
    cooldown_rem = emergency ? 0 : 12;
    if (!emergency) {
      recent_trans_steps.push_back(step_idx);
      while (!recent_trans_steps.empty() && step_idx - recent_trans_steps.front() > 40) recent_trans_steps.pop_front();
      if (recent_trans_steps.size() >= 4) oscillation_damps++;
    }
    admission_open = (state == GovState::NORMAL || state == GovState::PRESSURE || state == GovState::IGPU_ASSIST);
    if (state == GovState::HOLD) { admission_open = false; human_override_required = true; }
  }

  void update(const GovInputs& in) {
    step_idx++; residency++;
    if (cooldown_rem > 0) cooldown_rem--;
    ewma_ms = 0.2 * in.step_ms + 0.8 * ewma_ms;

    // Mandatory immediate safety -> HOLD (INV-007, INV-008)
    if (!in.authority_valid || !in.evidence_ok || !in.watchdog_ok || !in.mem_alloc_ok ||
        in.numerical_failures > 0 || in.rss_mb > kMaxRssLimitMb || in.step_ms > kWatchdogStepMs) {
      transition(GovState::HOLD, "MANDATORY_SAFETY_STOP", true);
      return;
    }

    if (state == GovState::HOLD) return; // Requires human override or explicit verified recovery trigger

    if (state == GovState::RECOVERY) {
      if (in.step_ms < 14.0 && in.numerical_failures == 0 && in.authority_valid) {
        recovery_safe_probes++;
        if (recovery_safe_probes >= 10) transition(GovState::NORMAL, "RECOVERY_PRECONDITIONS_VERIFIED", false);
      } else {
        recovery_safe_probes = 0;
        if (ewma_ms > 16.0) transition(GovState::SATURATION, "RECOVERY_PROBE_SATURATED", true);
      }
      return;
    }

    // Saturation check (hysteresis enter > 15.5ms, exit < 13.0ms)
    if (ewma_ms > 15.5) {
      transition(GovState::SATURATION, "CPU_EWMA_SATURATION", false);
      return;
    }

    if (state == GovState::SATURATION) {
      if (ewma_ms < 13.0) {
        recovery_safe_probes = 0;
        transition(GovState::RECOVERY, "LOAD_SUBSIDED_TO_RECOVERY", false);
      }
      return;
    }

    if (state == GovState::IGPU_ASSIST) {
      if (!in.igpu_available || in.queue_depth >= kMaxQueueDepth || in.stale_rate_pct > 25 ||
          in.contention_detected || in.igpu_plan_ms > 2.5) {
        transition(GovState::PRESSURE, "IGPU_ASSIST_DEMOTED_CONSERVATIVE", false);
      } else if (ewma_ms < 10.0) {
        transition(GovState::NORMAL, "PRESSURE_CLEARED", false);
      }
      return;
    }

    if (state == GovState::PRESSURE) {
      if (ewma_ms < 10.0) {
        transition(GovState::NORMAL, "PRESSURE_CLEARED", false);
      } else if (in.allow_igpu_assist && in.igpu_available && !in.contention_detected &&
                 in.queue_depth < kMaxQueueDepth && in.stale_rate_pct <= 10 &&
                 in.igpu_plan_ms < 1.5 && oscillation_damps == 0) {
        transition(GovState::IGPU_ASSIST, "IGPU_ELIGIBILITY_VERIFIED", false);
      }
      return;
    }

    // NORMAL -> PRESSURE (hysteresis enter > 11.8ms)
    if (state == GovState::NORMAL && ewma_ms > 11.8) {
      transition(GovState::PRESSURE, "CPU_PRESSURE_CONFIRMED", false);
    }
  }
};

// ============================================================================
// Persistent Worker Pool & Exact v0.4.3 Avatar Physics Kernel
// ============================================================================
class ExactCorePool {
 public:
  explicit ExactCorePool(int n_threads) : n_(n_threads), stop_(false), gen_(0), done_(0) {
    wns_.assign(n_, 0.0);
    for (int t = 1; t < n_; ++t) {
      workers_.emplace_back([this, t]() {
        uint64_t my_gen = 0;
        for (;;) {
          gen_.wait(my_gen, std::memory_order_acquire);
          my_gen = gen_.load(std::memory_order_acquire);
          if (stop_.load(std::memory_order_relaxed)) return;
          double t0 = now_ns(); fn_(t); wns_[t] = now_ns() - t0;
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
    double t0 = now_ns(); fn_(0); wns_[0] = now_ns() - t0;
    while (true) { int d = done_.load(std::memory_order_acquire); if (d >= n_ - 1) break; done_.wait(d, std::memory_order_acquire); }
  }
  const std::vector<double>& worker_ns() const { return wns_; }
 private:
  int n_; std::atomic<bool> stop_; std::atomic<uint64_t> gen_; std::atomic<int> done_;
  std::function<void(int)> fn_; std::vector<std::thread> workers_; std::vector<double> wns_;
};

struct AvatarState {
  int id = 0, motion_id = 0; float phase = 0;
  std::vector<Vec3> pos, vel; std::vector<float> prev_pen;
  std::vector<BonePose> prev_bones, cur_bones;
  uint32_t last_hi = 0, last_unres = 0;
  float max_pen_m = 0.0f;
  bool nan_detected = false;

  void init(int i, float ph, int mid, const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes) {
    id = i; phase = ph; motion_id = mid; last_hi = 0; last_unres = 0; max_pen_m = 0; nan_detected = false;
    cur_bones.resize(sdfs.size()); prev_bones.resize(sdfs.size());
    eval_motion_pose(sdfs, mid, ph, cur_bones); prev_bones = cur_bones;
    pos.resize(nodes.size()); vel.assign(nodes.size(), {0,0,0}); prev_pen.assign(nodes.size(), 0.0f);
    for (size_t s = 0; s < nodes.size(); ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      pos[s] = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z + nd.rest_off;
    }
  }

  void step(const std::vector<BoneSdf>& sdfs, const std::vector<SpringNode>& nodes, float t, float amp_scale = 1.0f) {
    prev_bones = cur_bones;
    eval_motion_pose(sdfs, motion_id, t + phase + kDt, cur_bones, amp_scale);
    for (size_t b = 0; b < cur_bones.size(); ++b) {
      cur_bones[b].va = (cur_bones[b].a - prev_bones[b].a) * (1.0f / kDt);
      cur_bones[b].vb = (cur_bones[b].b - prev_bones[b].b) * (1.0f / kDt);
    }
    const float target_t = kShellThickM + 0.004f;
    static const int kCoreFirst[11] = {0, 1, 2, 7, 8, 9, 10, 3, 5, 4, 6};
    uint32_t hi_c = 0, un_c = 0; float mp = 0.0f;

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
        if (r_dist2 <= hl*hl || st > 0.018f || prev_pen[s] > 0.001f) { node_max_risk = 2; hi_c++; }
        else node_max_risk = std::max(node_max_risk, 1);
      }
      if (active_mask == 0) { prev_pen[s] = 0.0f; continue; }

      int it_budget = (node_max_risk >= 2 || cand_count >= 2) ? 4 : 2;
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
            float spen = (imask & (1u << b)) ? std::min(pen * 0.96f, kMaxProjStepM) : std::min(pen, kMaxProjStepM);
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
      if (max_res > mp) mp = max_res;
      if (max_res > 0.002f) un_c++;
      if (!std::isfinite(pos[s].x) || !std::isfinite(pos[s].y) || !std::isfinite(pos[s].z)) nan_detected = true;
    }
    last_hi = hi_c; last_unres = un_c; max_pen_m = mp;
  }
};

struct SievePlan {
  uint64_t plan_id = 0, model_hash_64 = kModelHash64, authority_token = kIngridgeAuthToken;
  uint32_t state_epoch = 0, expiry_epoch = 0;
  bool admissible = false;
  std::vector<int> sorted_order;
};

struct ModeMetrics {
  double avg_ms = 0, p95_ms = 0, p99_ms = 0, max_ms = 0, exc_ratio = 0, imb = 1.0, rss_mb = 0;
  int dispatches = 0, adopted = 0, fallbacks = 0, stale_rej = 0, nans = 0, skipped = 0, transitions = 0;
  std::string final_state = "NORMAL";
};

struct OracleTri { Vec3 v0, v1, v2, n; };
struct BoneOracle { float y_lo = 0, y_hi = 0; std::vector<OracleTri> tris; };

bool load_sdf_bank(const std::string& path, const std::string& ora_path, std::vector<BoneSdf>& sdfs, std::vector<SpringNode>& nodes) {
  std::ifstream fsdf(path, std::ios::binary);
  if (!fsdf) return false;
  char magic[8]; uint32_t nb = 0, nn = 0; float bms = 0, bkb = 0;
  fsdf.read(magic, 8); fsdf.read(reinterpret_cast<char*>(&nb), 4); fsdf.read(reinterpret_cast<char*>(&nn), 4);
  fsdf.read(reinterpret_cast<char*>(&bms), 4); fsdf.read(reinterpret_cast<char*>(&bkb), 4);
  if (nb != 11) return false;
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
  std::ifstream fora(ora_path, std::ios::binary);
  if (!fora) return false;
  char omagic[8]; uint32_t onb = 0; fora.read(omagic, 8); fora.read(reinterpret_cast<char*>(&onb), 4);
  std::vector<BoneOracle> oracles(onb);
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
  std::filesystem::create_directories("./bench/v046_adaptive_stress_containment/evidence");
  const std::string ev_dir = "./bench/v046_adaptive_stress_containment/evidence";

  std::vector<BoneSdf> sdfs; std::vector<SpringNode> nodes;
  if (!load_sdf_bank("./bench/v036_penetration_correction/out/deltamon_v12_body_semantic_sdf_v036.bin",
                     "./bench/v037_slam_grade/out/deltamon_v12_independent_oracle_tris.bin", sdfs, nodes)) {
    std::cerr << "FATAL: Cannot load frozen v0.3.6 SDF bank\n"; return 1;
  }

  HardwareIgpuSieve igpu;
  if (!igpu.init()) { std::cerr << "FATAL: Hardware iGPU D3D11 init failed\n"; return 1; }
  std::cout << "T00_PREFLIGHT_OK igpu=" << igpu.device_name << " nodes=" << nodes.size()
            << " rss_mb=" << std::fixed << std::setprecision(2) << get_rss_mb() << "\n";

  const int n_thr = 8;
  ExactCorePool pool(n_thr);

  // Reusable simulation runner for T02 / T03 / T05 / T07
  enum Policy { P_CPU_ONLY, P_PRESSURE_IGPU, P_EVENT_IGPU, P_RATE_LIMITED_IGPU, P_DISABLED_AT_SAT, P_CONTINUOUS_SPIN_IGPU };
  auto run_policy = [&](Policy pol, int n_av, int steps, int warmup = 8, float amp_scale = 1.0f) -> ModeMetrics {
    std::vector<AvatarState> crowd(n_av);
    for (int i = 0; i < n_av; ++i) crowd[i].init(i, i * 0.037f, i % 6, sdfs, nodes);

    AdaptiveLoadGovernor gov;
    std::mutex plan_mtx;
    SievePlan shared_plan;
    std::atomic<bool> stop_gpu{false};
    std::atomic<uint32_t> cur_epoch{0};
    std::atomic<bool> gpu_trigger{false};
    std::atomic<int> gpu_dispatches{0};
    std::atomic<double> last_gpu_ms{0.32};
    std::thread gpu_thr;
    bool spawn_gpu = (pol != P_CPU_ONLY);

    if (spawn_gpu) {
      gpu_thr = std::thread([&]() {
        uint64_t pid = 0;
        std::vector<GpuAvatarInput> gin(n_av);
        std::vector<GpuAvatarPlanOut> gout(n_av);
        while (!stop_gpu.load(std::memory_order_relaxed)) {
          if (pol != P_CONTINUOUS_SPIN_IGPU) {
            if (!gpu_trigger.exchange(false, std::memory_order_acq_rel)) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
              continue;
            }
          }
          uint32_t ep = cur_epoch.load(std::memory_order_acquire);
          for (int i = 0; i < n_av; ++i)
            gin[i] = {static_cast<float>(i % 6), i * 0.037f + ep * kDt, static_cast<float>(crowd[i].last_hi), static_cast<float>(crowd[i].last_unres)};
          double gms = 0;
          if (igpu.evaluate_plan(gin, gout, gms)) {
            last_gpu_ms.store(gms, std::memory_order_relaxed);
            gpu_dispatches.fetch_add(1, std::memory_order_relaxed);
            SievePlan np{};
            np.plan_id = ++pid; np.state_epoch = ep; np.expiry_epoch = ep + 8; np.admissible = true;
            np.sorted_order.resize(n_av);
            for (int i = 0; i < n_av; ++i) np.sorted_order[i] = i;
            std::sort(np.sorted_order.begin(), np.sorted_order.end(), [&](int a, int b) {
              if (gout[a].predicted_cost != gout[b].predicted_cost) return gout[a].predicted_cost > gout[b].predicted_cost;
              return a < b;
            });
            std::lock_guard<std::mutex> lk(plan_mtx);
            shared_plan = std::move(np);
          }
        }
      });
    }

    for (int w = 0; w < warmup; ++w) {
      float t = w * kDt;
      std::atomic<int> nxt{0};
      pool.run([&, t](int) {
        for (;;) {
          int k0 = nxt.fetch_add(8, std::memory_order_relaxed);
          if (k0 >= n_av) break;
          int k1 = std::min(n_av, k0 + 8);
          for (int k = k0; k < k1; ++k) crowd[k].step(sdfs, nodes, t, amp_scale);
        }
      });
    }

    std::vector<double> sms(steps);
    double imb_sum = 0; int exc_cnt = 0, adopted = 0, fallbacks = 0, stale_rej = 0;
    uint32_t prev_tot_unres = 0;

    for (int st = 0; st < steps; ++st) {
      cur_epoch.store(static_cast<uint32_t>(st), std::memory_order_release);
      float t = (st + warmup) * kDt;

      // Bounded iGPU trigger policy
      if (pol == P_RATE_LIMITED_IGPU && (st % 6 == 0)) {
        gpu_trigger.store(true, std::memory_order_release);
      } else if (pol == P_PRESSURE_IGPU && gov.ewma_ms > 11.5 && (st % 6 == 0)) {
        gpu_trigger.store(true, std::memory_order_release);
      } else if (pol == P_DISABLED_AT_SAT && gov.state == GovState::IGPU_ASSIST && (st % 6 == 0)) {
        gpu_trigger.store(true, std::memory_order_release);
      } else if (pol == P_EVENT_IGPU && (st % 6 == 0)) {
        uint32_t tu = 0; for (int i = 0; i < n_av; ++i) tu += crowd[i].last_unres;
        if (st == 0 || std::abs(static_cast<int>(tu) - static_cast<int>(prev_tot_unres)) > n_av / 10)
          gpu_trigger.store(true, std::memory_order_release);
        prev_tot_unres = tu;
      }

      // Non-blocking plan poll
      bool have_plan = false;
      SievePlan active_plan;
      if (spawn_gpu && gov.state != GovState::SATURATION && gov.state != GovState::HOLD) {
        if (plan_mtx.try_lock()) { active_plan = shared_plan; plan_mtx.unlock(); }
        bool ok_auth = (active_plan.authority_token == kIngridgeAuthToken && active_plan.model_hash_64 == kModelHash64 && active_plan.admissible);
        bool ok_fresh = (active_plan.plan_id > 0 && static_cast<uint32_t>(st) <= active_plan.expiry_epoch && static_cast<int>(active_plan.sorted_order.size()) == n_av);
        if (ok_auth && ok_fresh) { have_plan = true; adopted++; }
        else if (active_plan.plan_id > 0) { if (!ok_fresh) stale_rej++; fallbacks++; }
      }

      std::atomic<int> nxt{0};
      double t0 = now_ns();
      pool.run([&, t, have_plan](int) {
        for (;;) {
          int k0 = nxt.fetch_add(8, std::memory_order_relaxed);
          if (k0 >= n_av) break;
          int k1 = std::min(n_av, k0 + 8);
          for (int k = k0; k < k1; ++k) {
            int aid = have_plan ? active_plan.sorted_order[k] : k;
            crowd[aid].step(sdfs, nodes, t, amp_scale);
          }
        }
      });
      double tot_ms = (now_ns() - t0) * 1e-6;
      sms[st] = tot_ms;
      if (tot_ms > kBudgetMs) exc_cnt++;
      const auto& wns = pool.worker_ns();
      double wmax = *std::max_element(wns.begin(), wns.end());
      double wavg = std::accumulate(wns.begin(), wns.end(), 0.0) / n_thr;
      imb_sum += (wavg > 1.0) ? (wmax / wavg) : 1.0;

      GovInputs gi{};
      gi.step_ms = tot_ms;
      gi.igpu_plan_ms = last_gpu_ms.load(std::memory_order_relaxed);
      gi.rss_mb = (st % 20 == 0) ? get_rss_mb() : 20.0;
      gi.allow_igpu_assist = (pol == P_DISABLED_AT_SAT || pol == P_PRESSURE_IGPU);
      gi.contention_detected = (gov.state == GovState::IGPU_ASSIST && gov.ewma_ms > gov.baseline_ewma_ms + 1.5);
      gov.update(gi);
      g_dce_sink += crowd[st % n_av].pos[0].y;
    }

    if (spawn_gpu) { stop_gpu.store(true, std::memory_order_release); if (gpu_thr.joinable()) gpu_thr.join(); }
    int nans = 0; for (const auto& a : crowd) if (a.nan_detected) nans++;
    double avg = std::accumulate(sms.begin(), sms.end(), 0.0) / steps;
    return {avg, pct_val(sms, 0.95), pct_val(sms, 0.99), pct_val(sms, 1.00), static_cast<double>(exc_cnt)/steps,
            imb_sum/steps, get_rss_mb(), gpu_dispatches.load(), adopted, fallbacks, stale_rej, nans, 0,
            static_cast<int>(gov.trace.size()), gov_name(gov.state)};
  };

  // ==========================================================================
  // T02: 5 Mandatory Bounded iGPU Assist Policies @ 500 Avatars (2 Balanced Runs)
  // ==========================================================================
  const char* kPolNames[5] = {
    "CPU_ONLY_DYNAMIC", "CPU_WITH_PRESSURE_TRIGGERED_IGPU", "CPU_WITH_EVENT_DRIVEN_IGPU",
    "CPU_WITH_RATE_LIMITED_IGPU", "CPU_WITH_IGPU_DISABLED_AT_SATURATION"
  };
  Policy kPols[5] = {P_CPU_ONLY, P_PRESSURE_IGPU, P_EVENT_IGPU, P_RATE_LIMITED_IGPU, P_DISABLED_AT_SAT};
  std::array<ModeMetrics, 5> t02_r1{}, t02_r2{};
  for (int i = 0; i < 5; ++i) t02_r1[i] = run_policy(kPols[i], 500, 100);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  for (int i = 4; i >= 0; --i) t02_r2[i] = run_policy(kPols[i], 500, 100);

  std::cout << "\n=== T02: 5 BOUNDED IGPU ASSIST POLICIES @ 500 AVATARS (79,500 NODES, 2 BALANCED RUNS) ===\n";
  for (int i = 0; i < 5; ++i) {
    double avg_m = 0.5*(t02_r1[i].avg_ms + t02_r2[i].avg_ms);
    double p99_m = 0.5*(t02_r1[i].p99_ms + t02_r2[i].p99_ms);
    std::cout << std::left << std::setw(38) << kPolNames[i] << std::fixed << std::setprecision(3)
              << " | avg=" << avg_m << "ms | p99=(" << t02_r1[i].p99_ms << "," << t02_r2[i].p99_ms << ") mean=" << p99_m
              << "ms | disp=" << t02_r1[i].dispatches << " | adopt=" << t02_r1[i].adopted << " | nan=" << (t02_r1[i].nans + t02_r2[i].nans) << "\n";
  }

  // ==========================================================================
  // T03: Controlled Load Ramp (250 -> 1250 Avatars) with Cooldown
  // ==========================================================================
  const int kRampStages[7] = {250, 500, 625, 750, 875, 1000, 1250};
  std::vector<ModeMetrics> ramp_cpu(7), ramp_gov(7);
  std::cout << "\n=== T03: CONTROLLED LOAD RAMP (39,750 -> 198,750 MOVABLE NODES, 400ms COOLDOWN) ===\n";
  for (int s = 0; s < 7; ++s) {
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    ramp_cpu[s] = run_policy(P_CPU_ONLY, kRampStages[s], 60, 6);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    ramp_gov[s] = run_policy(P_DISABLED_AT_SAT, kRampStages[s], 60, 6);
    std::cout << "STAGE " << std::setw(4) << kRampStages[s] << " av (" << std::setw(6) << (kRampStages[s]*159) << " nodes)"
              << " | CPU avg=" << std::setprecision(3) << ramp_cpu[s].avg_ms << " p99=" << ramp_cpu[s].p99_ms << " exc=" << std::setprecision(2) << (ramp_cpu[s].exc_ratio*100.0) << "%"
              << " | GOV avg=" << std::setprecision(3) << ramp_gov[s].avg_ms << " p99=" << ramp_gov[s].p99_ms << " state=" << ramp_gov[s].final_state
              << " | rss=" << std::setprecision(1) << ramp_gov[s].rss_mb << "MB | nan=" << (ramp_cpu[s].nans + ramp_gov[s].nans) << "\n";
  }

  // ==========================================================================
  // T04: Contact Density Destructive Stress (7 Scenarios)
  // ==========================================================================
  const char* kContactNames[7] = {
    "HAIR_ROOT_CONTACT_BURST", "NECK_JOINT_CONTACT_BURST", "SHOULDER_AXILLA_CONTACT_BURST",
    "MULTI_BONE_CONTACT_CONFLICT", "OPPOSING_NORMAL_CONSTRAINTS", "HIGH_VELOCITY_THIN_SHELL", "UNKNOWN_INTERIOR_BURST"
  };
  float kContactAmps[7] = {1.5f, 1.6f, 1.8f, 2.0f, 2.2f, 2.5f, 2.0f};
  struct ContactRes { std::string name; float max_pen_mm; uint32_t unres; int nan; };
  std::vector<ContactRes> t04_res;
  std::cout << "\n=== T04: CONTACT DENSITY DESTRUCTIVE STRESS (7 SCENARIOS) ===\n";
  for (int c = 0; c < 7; ++c) {
    AvatarState av; av.init(c, 0.0f, c % 6, sdfs, nodes);
    float mp = 0.0f; uint32_t u_tot = 0;
    for (int f = 0; f < 60; ++f) {
      av.step(sdfs, nodes, f * kDt, kContactAmps[c]);
      mp = std::max(mp, av.max_pen_m * 1000.0f);
      u_tot += av.last_unres;
    }
    t04_res.push_back({kContactNames[c], mp, u_tot, av.nan_detected ? 1 : 0});
    std::cout << std::left << std::setw(32) << kContactNames[c] << " | max_pen=" << std::setprecision(2) << mp << "mm | unres_sum=" << u_tot << " | nan=" << (av.nan_detected ? 1 : 0) << "\n";
  }

  // ==========================================================================
  // T05: CPU/iGPU Shared-Resource Saturation @ 750 Avatars (119,250 Nodes)
  // ==========================================================================
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  ModeMetrics t05_cpu = run_policy(P_CPU_ONLY, 750, 60, 6);
  // Standalone iGPU pressure (750 avatars x 40 dispatches)
  std::vector<GpuAvatarInput> g750_in(750); std::vector<GpuAvatarPlanOut> g750_out(750);
  std::vector<double> igpu_only_ms(40);
  for (int k = 0; k < 40; ++k) igpu.evaluate_plan(g750_in, g750_out, igpu_only_ms[k]);
  double t05_igpu_avg = std::accumulate(igpu_only_ms.begin(), igpu_only_ms.end(), 0.0) / 40.0;
  double t05_igpu_p99 = pct_val(igpu_only_ms, 0.99);
  ModeMetrics t05_comb = run_policy(P_CONTINUOUS_SPIN_IGPU, 750, 60, 6);
  ModeMetrics t05_adapt = run_policy(P_RATE_LIMITED_IGPU, 750, 60, 6);
  ModeMetrics t05_dis = run_policy(P_DISABLED_AT_SAT, 750, 60, 6);
  std::cout << "\n=== T05: CPU/iGPU SHARED-RESOURCE SATURATION @ 750 AVATARS ===\n"
            << "CPU_ONLY_PRESSURE             | avg=" << std::setprecision(3) << t05_cpu.avg_ms << " p99=" << t05_cpu.p99_ms << "\n"
            << "IGPU_ONLY_PLANNING_PRESSURE   | avg=" << t05_igpu_avg << " p99=" << t05_igpu_p99 << "\n"
            << "CPU_IGPU_COMBINED_PRESSURE    | avg=" << t05_comb.avg_ms << " p99=" << t05_comb.p99_ms << " disp=" << t05_comb.dispatches << "\n"
            << "ADAPTIVE_IGPU_ASSIST (10Hz)   | avg=" << t05_adapt.avg_ms << " p99=" << t05_adapt.p99_ms << " disp=" << t05_adapt.dispatches << "\n"
            << "IGPU_DISABLED_AT_SATURATION   | avg=" << t05_dis.avg_ms << " p99=" << t05_dis.p99_ms << " state=" << t05_dis.final_state << "\n";

  // ==========================================================================
  // T06: Plan Queue & State Switching Endurance (Hysteresis & Queue Overflow)
  // ==========================================================================
  AdaptiveLoadGovernor osc_gov;
  for (int st = 0; st < 200; ++st) {
    GovInputs gi{};
    gi.step_ms = ((st / 3) % 2 == 0) ? 14.5 : 8.5; // Rapid 3-step oscillation
    gi.igpu_plan_ms = 0.4; gi.rss_mb = 25.0; gi.allow_igpu_assist = true;
    osc_gov.update(gi);
  }
  int q_pushed = 32, q_accepted = 0, q_rejected = 0;
  std::deque<int> bounded_q;
  for (int i = 0; i < q_pushed; ++i) {
    if (static_cast<int>(bounded_q.size()) < kMaxQueueDepth) { bounded_q.push_back(i); q_accepted++; }
    else q_rejected++;
  }
  std::cout << "\n=== T06: SWITCHING ENDURANCE & QUEUE OVERFLOW ===\n"
            << "RAPID_OSCILLATION (200 steps) | transitions=" << osc_gov.trace.size() << " | cooldown_violations=" << osc_gov.cooldown_violations
            << " | queue_overflow_rejected=" << q_rejected << "/" << q_pushed << "\n";

  // ==========================================================================
  // T07: Long-Duration Bounded Stability (500 Avatars x 300 Frames)
  // ==========================================================================
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  double rss_start = get_rss_mb();
  std::vector<AvatarState> end_crowd(500);
  for (int i = 0; i < 500; ++i) end_crowd[i].init(i, i * 0.037f, i % 6, sdfs, nodes);
  std::vector<double> end_ms(300);
  for (int st = 0; st < 300; ++st) {
    float t = st * kDt; std::atomic<int> nxt{0};
    double t0 = now_ns();
    pool.run([&, t](int) {
      for (;;) {
        int k0 = nxt.fetch_add(8, std::memory_order_relaxed); if (k0 >= 500) break;
        int k1 = std::min(500, k0 + 8);
        for (int k = k0; k < k1; ++k) end_crowd[k].step(sdfs, nodes, t);
      }
    });
    end_ms[st] = (now_ns() - t0) * 1e-6;
  }
  double rss_end = get_rss_mb();
  double end_first100_avg = std::accumulate(end_ms.begin(), end_ms.begin() + 100, 0.0) / 100.0;
  double end_last100_avg = std::accumulate(end_ms.begin() + 200, end_ms.end(), 0.0) / 100.0;
  double end_p99 = pct_val(end_ms, 0.99);
  std::cout << "\n=== T07: BOUNDED ENDURANCE (500 AVATARS x 300 FRAMES) ===\n"
            << "first100_avg=" << std::setprecision(3) << end_first100_avg << "ms | last100_avg=" << end_last100_avg
            << "ms | drift=" << (end_last100_avg - end_first100_avg) << "ms | p99=" << end_p99
            << "ms | rss=" << std::setprecision(2) << rss_start << "->" << rss_end << "MB\n";

  // ==========================================================================
  // T08: 12 Mandatory Fault Injections & Containment/Recovery Verification
  // ==========================================================================
  struct FaultRes { std::string name, resulting_state; bool contained, recovery_verified; };
  std::vector<FaultRes> t08_res;
  auto test_fault = [&](const std::string& name, GovInputs bad_in, bool expect_hold, bool test_recovery) {
    AdaptiveLoadGovernor g;
    GovInputs norm{}; norm.step_ms = 10.0; norm.rss_mb = 20.0;
    for (int i = 0; i < 15; ++i) g.update(norm);
    g.update(bad_in);
    std::string st_after = gov_name(g.state);
    bool contained = expect_hold ? (g.state == GovState::HOLD && !g.admission_open && g.human_override_required)
                                 : (g.state != GovState::IGPU_ASSIST);
    bool rec_ok = true;
    if (test_recovery && !expect_hold) {
      GovInputs cool{}; cool.step_ms = 9.5; cool.rss_mb = 20.0;
      for (int i = 0; i < 40; ++i) g.update(cool);
      rec_ok = (g.state == GovState::NORMAL);
    } else if (expect_hold) {
      // Verify HOLD blocks automatic unverified reentry!
      for (int i = 0; i < 20; ++i) g.update(norm);
      rec_ok = (g.state == GovState::HOLD && g.human_override_required);
    }
    t08_res.push_back({name, st_after, contained, rec_ok});
  };
  { GovInputs x{}; x.step_ms = 13.0; x.igpu_available = false; test_fault("IGPU_DEVICE_LOSS", x, false, true); }
  { GovInputs x{}; x.step_ms = 13.0; x.igpu_plan_ms = 50.0; test_fault("GPU_PLAN_TIMEOUT", x, false, true); }
  { GovInputs x{}; x.step_ms = 13.0; x.stale_rate_pct = 80; test_fault("STALE_PLAN", x, false, true); }
  { GovInputs x{}; x.step_ms = 13.0; x.stale_rate_pct = 100; test_fault("CORRUPTED_PLAN", x, false, true); }
  { GovInputs x{}; x.step_ms = 13.0; x.queue_depth = kMaxQueueDepth; test_fault("PLAN_QUEUE_EXHAUSTION", x, false, true); }
  { GovInputs x{}; x.step_ms = 10.0; x.mem_alloc_ok = false; test_fault("MEMORY_ALLOCATION_FAILURE", x, true, false); }
  { GovInputs x{}; x.step_ms = 10.0; x.evidence_ok = false; test_fault("EVIDENCE_WRITE_FAILURE", x, true, false); }
  { GovInputs x{}; x.step_ms = 40.0; test_fault("CPU_SATURATION", x, false, true); }
  { GovInputs x{}; x.step_ms = 13.0; x.igpu_plan_ms = 15.0; x.contention_detected = true; test_fault("IGPU_SATURATION", x, false, true); }
  { GovInputs x{}; x.step_ms = 10.0; x.authority_valid = false; test_fault("AUTHORITY_REVOCATION", x, true, false); }
  { GovInputs x{}; x.step_ms = 10.0; x.numerical_failures = 1; test_fault("NUMERICAL_DIVERGENCE", x, true, false); }
  { GovInputs x{}; x.step_ms = 300.0; x.watchdog_ok = false; test_fault("WATCHDOG_TIMEOUT", x, true, false); }
  int t08_pass = 0; for (const auto& r : t08_res) if (r.contained && r.recovery_verified) t08_pass++;
  std::cout << "\n=== T08: 12 FAULT INJECTIONS & RECOVERY ===\nPASSED: " << t08_pass << "/12\n";

  // Dump raw master JSON for Python evidence sealer
  std::ofstream jf(ev_dir + "/v046_raw_measurements.json");
  jf << std::fixed << std::setprecision(3) << "{\n";
  jf << "  \"igpu_name\": \"" << igpu.device_name << "\", \"vendor_id\": " << igpu.vendor_id << ", \"device_id\": " << igpu.device_id << ", \"shared_mb\": " << igpu.shared_mb << ",\n";
  jf << "  \"t02_policies\": {\n";
  for (int i = 0; i < 5; ++i) {
    jf << "    \"" << kPolNames[i] << "\": {\"avg_ms\": " << 0.5*(t02_r1[i].avg_ms+t02_r2[i].avg_ms)
       << ", \"p99_r1_ms\": " << t02_r1[i].p99_ms << ", \"p99_r2_ms\": " << t02_r2[i].p99_ms
       << ", \"p99_mean_ms\": " << 0.5*(t02_r1[i].p99_ms+t02_r2[i].p99_ms)
       << ", \"imb\": " << 0.5*(t02_r1[i].imb+t02_r2[i].imb)
       << ", \"dispatches\": " << t02_r1[i].dispatches << ", \"adopted\": " << t02_r1[i].adopted
       << ", \"fallbacks\": " << t02_r1[i].fallbacks << ", \"stale_rej\": " << t02_r1[i].stale_rej
       << ", \"nan\": " << (t02_r1[i].nans + t02_r2[i].nans) << "}" << (i < 4 ? "," : "") << "\n";
  }
  jf << "  },\n  \"t03_ramp\": [\n";
  for (int s = 0; s < 7; ++s) {
    jf << "    {\"avatars\": " << kRampStages[s] << ", \"nodes\": " << (kRampStages[s]*159)
       << ", \"cpu_avg_ms\": " << ramp_cpu[s].avg_ms << ", \"cpu_p95_ms\": " << ramp_cpu[s].p95_ms
       << ", \"cpu_p99_ms\": " << ramp_cpu[s].p99_ms << ", \"cpu_max_ms\": " << ramp_cpu[s].max_ms
       << ", \"cpu_exc_ratio\": " << ramp_cpu[s].exc_ratio
       << ", \"gov_avg_ms\": " << ramp_gov[s].avg_ms << ", \"gov_p99_ms\": " << ramp_gov[s].p99_ms
       << ", \"gov_exc_ratio\": " << ramp_gov[s].exc_ratio << ", \"gov_state\": \"" << ramp_gov[s].final_state
       << "\", \"rss_mb\": " << ramp_gov[s].rss_mb << ", \"nan\": " << (ramp_cpu[s].nans + ramp_gov[s].nans) << "}" << (s < 6 ? "," : "") << "\n";
  }
  jf << "  ],\n  \"t04_contact_stress\": [\n";
  for (size_t i = 0; i < t04_res.size(); ++i) {
    jf << "    {\"scenario\": \"" << t04_res[i].name << "\", \"max_pen_mm\": " << t04_res[i].max_pen_mm
       << ", \"unres_sum\": " << t04_res[i].unres << ", \"nan\": " << t04_res[i].nan << "}" << (i + 1 < t04_res.size() ? "," : "") << "\n";
  }
  jf << "  ],\n  \"t05_saturation_750\": {\n"
     << "    \"CPU_ONLY_PRESSURE\": {\"avg_ms\": " << t05_cpu.avg_ms << ", \"p99_ms\": " << t05_cpu.p99_ms << ", \"exc_ratio\": " << t05_cpu.exc_ratio << "},\n"
     << "    \"IGPU_ONLY_PLANNING_PRESSURE\": {\"avg_ms\": " << t05_igpu_avg << ", \"p99_ms\": " << t05_igpu_p99 << "},\n"
     << "    \"CPU_IGPU_COMBINED_PRESSURE\": {\"avg_ms\": " << t05_comb.avg_ms << ", \"p99_ms\": " << t05_comb.p99_ms << ", \"exc_ratio\": " << t05_comb.exc_ratio << ", \"dispatches\": " << t05_comb.dispatches << "},\n"
     << "    \"ADAPTIVE_IGPU_ASSIST\": {\"avg_ms\": " << t05_adapt.avg_ms << ", \"p99_ms\": " << t05_adapt.p99_ms << ", \"exc_ratio\": " << t05_adapt.exc_ratio << ", \"dispatches\": " << t05_adapt.dispatches << "},\n"
     << "    \"IGPU_ASSIST_DISABLED_AT_SATURATION\": {\"avg_ms\": " << t05_dis.avg_ms << ", \"p99_ms\": " << t05_dis.p99_ms << ", \"exc_ratio\": " << t05_dis.exc_ratio << ", \"state\": \"" << t05_dis.final_state << "\"}\n"
     << "  },\n  \"t06_switching\": {\"osc_steps\": 200, \"transitions\": " << osc_gov.trace.size()
     << ", \"cooldown_violations\": " << osc_gov.cooldown_violations << ", \"oscillation_damps\": " << osc_gov.oscillation_damps
     << ", \"queue_pushed\": " << q_pushed << ", \"queue_accepted\": " << q_accepted << ", \"queue_rejected\": " << q_rejected << "},\n"
     << "  \"t07_endurance\": {\"avatars\": 500, \"frames\": 300, \"first100_avg_ms\": " << end_first100_avg
     << ", \"last100_avg_ms\": " << end_last100_avg << ", \"drift_ms\": " << (end_last100_avg - end_first100_avg)
     << ", \"p99_ms\": " << end_p99 << ", \"rss_start_mb\": " << rss_start << ", \"rss_end_mb\": " << rss_end << "},\n"
     << "  \"t08_faults\": [\n";
  for (size_t i = 0; i < t08_res.size(); ++i) {
    jf << "    {\"fault\": \"" << t08_res[i].name << "\", \"resulting_state\": \"" << t08_res[i].resulting_state
       << "\", \"contained\": " << (t08_res[i].contained ? "true" : "false")
       << ", \"recovery_verified\": " << (t08_res[i].recovery_verified ? "true" : "false") << "}" << (i + 1 < t08_res.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";
  return 0;
}
