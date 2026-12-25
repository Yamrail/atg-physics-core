// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.4.1 - Read-Only Exhaustive Forensics Audit of v0.4.0 Unresolved Contacts (1,541 events)
// + 100% Exhaustive Independent Triangle-Mesh Oracle Falsification of ALL 562,747 LOW-Risk Evaluations!
// STRICTLY READ-ONLY: ZERO solver edits, ZERO SDF rebakes, ZERO mask changes, ZERO mutations to v0.3.5..v0.4.0!

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kSdfRes = 16;
constexpr float kDt = 0.0166666667f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kShellThickM = 0.003f;
constexpr float kShellSupportM = 0.025f;
constexpr float kSdf16ErrBoundM = 0.006f;
constexpr float kMuT = 0.55f;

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
  float r_broad = 0.15f;
  alignas(32) float data[kSdfRes * kSdfRes * kSdfRes];
};
struct SpringNode {
  int32_t slot = 0, gltf_node = 0, parent_slot = -1, anchor_bone = 0;
  uint32_t col_mask = 0x7FFu;
  Vec3 anchor_local, rest_off;
  float rest_len = 0.04f, stiffness = 1.0f, drag = 0.4f, gravity = 0.15f, hit_r = 0.015f;
};
struct BonePose { Vec3 a, b, va, vb, ex, ey, ez; float r_broad = 0.15f; };
struct OracleTri { Vec3 v0, v1, v2, n; };
struct BoneOracle { float y_lo = 0, y_hi = 0; std::vector<OracleTri> tris; };

enum OracleClass { ORA_SEPARATED = 0, ORA_SHELL_PENETRATION = 1, ORA_UNKNOWN_INTERIOR = 2 };

inline float point_tri_dist_sq(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c, Vec3& out_q) noexcept {
  Vec3 ab = b - a, ac = c - a, ap = p - a;
  float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { out_q = a; return dot3(ap, ap); }
  Vec3 bp = p - b;
  float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { out_q = b; return dot3(bp, bp); }
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) { out_q = a + ab * (d1 / (d1 - d3)); Vec3 d = p - out_q; return dot3(d, d); }
  Vec3 cp = p - c;
  float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { out_q = c; return dot3(cp, cp); }
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) { out_q = a + ac * (d2 / (d2 - d6)); Vec3 d = p - out_q; return dot3(d, d); }
  float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) { out_q = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))); Vec3 d = p - out_q; return dot3(d, d); }
  float denom = 1.0f / (va + vb + vc);
  out_q = a + ab * (vb * denom) + ac * (vc * denom);
  Vec3 d = p - out_q; return dot3(d, d);
}

inline void eval_frozen_oracle(const BoneOracle& bo, const BonePose& bp, const Vec3& wp,
                               OracleClass& out_cls, float& out_pen_m, float& out_unsign_m) noexcept {
  Vec3 r = wp - bp.a;
  Vec3 lp{dot3(r, bp.ex), dot3(r, bp.ey), dot3(r, bp.ez)};
  if (lp.y < bo.y_lo - 0.12f || lp.y > bo.y_hi + 0.12f || (lp.x*lp.x + lp.z*lp.z) > 0.16f) {
    out_cls = ORA_SEPARATED; out_pen_m = 0.0f; out_unsign_m = 0.25f; return;
  }
  float best_d2 = 1e18f; Vec3 best_q{}, best_n{0, 1, 0};
  for (const auto& t : bo.tris) {
    Vec3 q{};
    float d2 = point_tri_dist_sq(lp, t.v0, t.v1, t.v2, q);
    if (d2 < best_d2) { best_d2 = d2; best_q = q; best_n = t.n; }
  }
  float d_tri = std::sqrt(best_d2);
  out_unsign_m = d_tri;
  bool in_y = (lp.y >= bo.y_lo && lp.y <= bo.y_hi);
  bool inward = in_y && (std::hypot(lp.x, lp.z) < std::hypot(best_q.x, best_q.z)) && (dot3(lp - best_q, best_n) < 0.0f);
  if (inward && d_tri > kShellSupportM) { out_cls = ORA_UNKNOWN_INTERIOR; out_pen_m = 0.0f; return; }
  if (inward) { out_cls = ORA_SHELL_PENETRATION; out_pen_m = kShellThickM + d_tri; return; }
  if (d_tri < kShellThickM) { out_cls = ORA_SHELL_PENETRATION; out_pen_m = kShellThickM - d_tri; return; }
  out_cls = ORA_SEPARATED; out_pen_m = 0.0f;
}

inline void sample_sdf_16_safe(const BoneSdf& g, const BonePose& bp, const Vec3& wp, float& out_phi, Vec3& out_n, bool& out_vg) noexcept {
  Vec3 r = wp - bp.a;
  float lx = dot3(r, bp.ex), ly = dot3(r, bp.ey), lz = dot3(r, bp.ez);
  float cx = std::clamp(lx, g.min_x, g.max_x), cy = std::clamp(ly, g.min_y, g.max_y), cz = std::clamp(lz, g.min_z, g.max_z);
  float ox = lx - cx, oy = ly - cy, oz = lz - cz;
  float out_d2 = ox*ox + oy*oy + oz*oz;
  if (out_d2 > 1e-10f) {
    float out_d = std::sqrt(out_d2); out_phi = out_d + 0.01f; float inv = 1.0f / out_d;
    out_n = norm3(bp.ex*(ox*inv) + bp.ey*(oy*inv) + bp.ez*(oz*inv)); out_vg = true; return;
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
  if (glx*glx + gly*gly + glz*glz > 1e-8f) { out_n = norm3(bp.ex*glx + bp.ey*gly + bp.ez*glz); out_vg = true; }
  else { Vec3 rad = bp.ex*lx + bp.ez*lz; out_n = (dot3(rad, rad) > 1e-8f) ? norm3(rad) : bp.ez; out_vg = false; }
}

const char* kMotionNames[6] = {
    "M01_HAIR_BRUSH_BACK", "M02_ARM_SWING_TORSO_SLEEVE", "M03_CROSS_ARM_AND_UNCROSS",
    "M04_RAPID_TORSO_TURN", "M05_BEND_AND_RECOVER", "M06_HIGH_AMPLITUDE_COMBINED_MOTION",
};
const char* kBoneNames[11] = {
    "hips", "spine_chest", "head", "leftUpperArm", "leftLowerArm",
    "rightUpperArm", "rightLowerArm", "leftUpperLeg", "rightUpperLeg", "leftLowerLeg", "rightLowerLeg"
};
const char* kRegionIds[10] = {"J01","J02","J03","J04","J05","J06","J07","J08","J09","J10"};
const char* kRegionNames[10] = {
    "SHOULDER_TORSO_UPPER_ARM", "AXILLA_SLEEVE_TORSO", "HIP_PELVIS_UPPER_LEG",
    "KNEE_UPPER_LOWER_LEG", "NECK_HEAD_TORSO", "SLEEVE_ROOT_SHOULDER",
    "SKIRT_WAIST_HIPS", "HAIR_ROOT_SCALP", "ACCESSORY_ATTACHMENT", "NON_JOINT_REGION"
};

void eval_motion_pose(const std::vector<BoneSdf>& sdfs, int motion_id, float t, std::vector<BonePose>& out) {
  float torso_pitch = 0, torso_yaw = 0, torso_roll = 0, head_yaw = 0, head_pitch = 0;
  float l_sh_z = -1.15f, l_sh_y = 0.15f, l_el_y = 0.25f, r_sh_z = 1.15f, r_sh_y = -0.15f, r_el_y = -0.25f;
  float l_hip_x = 0, r_hip_x = 0, l_knee_x = 0, r_knee_x = 0;
  Vec3 hip_shift{0, 0, 0};
  const float w1 = kTwoPi * 1.1f, w2 = kTwoPi * 2.2f;
  switch (motion_id) {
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
    out[i].b = a + out[i].ey * sdfs[i].len; out[i].r_broad = sdfs[i].r_broad;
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

// Classify spatial joint interface region J01..J10 strictly by bone hierarchy + 3D joint distance (NOT name-only!)
int classify_joint_region(const std::vector<BonePose>& bones, const SpringNode& nd, int target_bone, const Vec3& wp, float& out_dist_mm) {
  // Joint centers in 3D:
  Vec3 j_sh_l = bones[3].a, j_sh_r = bones[5].a;
  Vec3 j_hip_l = bones[7].a, j_hip_r = bones[8].a;
  Vec3 j_knee_l = bones[9].a, j_knee_r = bones[10].a;
  Vec3 j_neck = bones[2].a;
  Vec3 j_waist = bones[0].a;

  float d_sh = std::min(len3(wp - j_sh_l), len3(wp - j_sh_r));
  float d_hip = std::min(len3(wp - j_hip_l), len3(wp - j_hip_r));
  float d_knee = std::min(len3(wp - j_knee_l), len3(wp - j_knee_r));
  float d_neck = len3(wp - j_neck);
  float d_waist = len3(wp - j_waist);

  bool is_root = (nd.parent_slot == -1);
  // Check structural attachment roots first (bone hierarchy + proximity)
  if (is_root && nd.anchor_bone == 2 && target_bone == 2) { out_dist_mm = d_neck * 1000.0f; return 7; } // J08 HAIR_ROOT_SCALP
  if (is_root && nd.anchor_bone == 0 && target_bone == 0) { out_dist_mm = d_waist * 1000.0f; return 6; } // J07 SKIRT_WAIST_HIPS

  // Spatial proximity to anatomical joints (within 140 mm of joint center)
  float best_d = 1e9f; int best_r = 9; // default J10 NON_JOINT_REGION
  auto chk = [&](float d, int reg) { if (d < best_d && d < 0.14f) { best_d = d; best_r = reg; } };
  if (target_bone == 1 || target_bone == 3 || target_bone == 5) chk(d_sh, (nd.anchor_bone == 1) ? 1 : 0); // J02 AXILLA / J01 SHOULDER
  if (target_bone == 0 || target_bone == 7 || target_bone == 8) chk(d_hip, (nd.anchor_bone == 0) ? 6 : 2); // J07 SKIRT_WAIST / J03 HIP
  if (target_bone == 7 || target_bone == 8 || target_bone == 9 || target_bone == 10) chk(d_knee, 3); // J04 KNEE
  if (target_bone == 1 || target_bone == 2) chk(d_neck, 4); // J05 NECK
  if (best_r == 9) {
    out_dist_mm = std::min({d_sh, d_hip, d_knee, d_neck, d_waist}) * 1000.0f;
  } else {
    out_dist_mm = best_d * 1000.0f;
  }
  return best_r;
}

struct UnresolvedEvent {
  int event_id = 0, motion_id = 0, frame_id = 0, slot = 0, anchor_bone = 0, target_bone = 0, region_id = 9;
  bool is_root = false, opposing_normals = false, multi_contact = false, length_conflict = false;
  float dist_to_joint_mm = 0, res_before_mm = 0, res_after_mm = 0, min_normal_dot = 1.0f, v_rel = 0, unsign_oracle_mm = 0;
  int consumed_iters = 0, assigned_budget = 0;
  OracleClass oracle_cls = ORA_SEPARATED;
  float oracle_pen_mm = 0;
  std::string semantic_cls, exhaust_reason;
};

} // namespace

int main() {
  const std::string ev_dir = "./bench/v041_unresolved_contact_forensics/evidence";
  std::filesystem::create_directories(ev_dir);

  // Load v0.3.6 derived 16^3 SDF & v0.3.7 independent oracle triangles (STRICTLY READ-ONLY!)
  std::ifstream fsdf("./bench/v036_penetration_correction/out/deltamon_v12_body_semantic_sdf_v036.bin", std::ios::binary);
  if (!fsdf) return 1;
  char magic[8]; uint32_t nb = 0, nn = 0; float bms = 0, bkb = 0;
  fsdf.read(magic, 8); fsdf.read(reinterpret_cast<char*>(&nb), 4); fsdf.read(reinterpret_cast<char*>(&nn), 4);
  fsdf.read(reinterpret_cast<char*>(&bms), 4); fsdf.read(reinterpret_cast<char*>(&bkb), 4);
  std::vector<BoneSdf> sdfs(nb);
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
  std::vector<SpringNode> nodes(nn);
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
  fsdf.close();

  std::ifstream fora("./bench/v037_slam_grade/out/deltamon_v12_independent_oracle_tris.bin", std::ios::binary);
  if (!fora) return 2;
  char omagic[8]; uint32_t onb = 0; fora.read(omagic, 8); fora.read(reinterpret_cast<char*>(&onb), 4);
  std::vector<BoneOracle> oracles(onb);
  for (uint32_t b = 0; b < onb; ++b) {
    uint32_t nt = 0; fora.read(reinterpret_cast<char*>(&nt), 4);
    fora.read(reinterpret_cast<char*>(&oracles[b].y_lo), 4); fora.read(reinterpret_cast<char*>(&oracles[b].y_hi), 4);
    oracles[b].tris.resize(nt); fora.read(reinterpret_cast<char*>(oracles[b].tris.data()), static_cast<std::streamsize>(nt * sizeof(OracleTri)));
  }
  fora.close();

  // Exact replay of v0.4.0 across all 6 motions x 120 frames = 720 frames (831,600 pair evaluations)
  static const int kCoreFirst[11] = {0, 1, 2, 7, 8, 9, 10, 3, 5, 4, 6};
  const float target_t = kShellThickM + 0.004f;

  uint64_t tot_evals = 0, low_cnt = 0, med_cnt = 0, high_cnt = 0;
  uint64_t low_oracle_checked = 0, low_false_neg_shell = 0, low_false_neg_unknown = 0;
  std::array<uint64_t, 10> reg_total_evals{}, reg_unresolved{};
  std::vector<UnresolvedEvent> events;
  events.reserve(2000);
  std::set<std::pair<int,int>> uniq_pairs;
  std::set<int> uniq_nodes;
  std::set<std::pair<int,int>> uniq_frames;
  std::map<std::string, int> sem_counts, exhaust_counts;
  int opposing_cnt = 0, multi_cnt = 0, length_conflict_cnt = 0;
  int unresolved_in_high = 0, unresolved_out_high = 0;

  for (int mid = 0; mid < 6; ++mid) {
    std::vector<BonePose> prev_bones(nb), cur_bones(nb);
    eval_motion_pose(sdfs, mid, 0.0f, cur_bones); prev_bones = cur_bones;
    std::vector<Vec3> pos(nn), vel(nn, {0,0,0});
    std::vector<float> prev_pen(nn, 0.0f);
    for (uint32_t s = 0; s < nn; ++s) {
      const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
      pos[s] = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z + nd.rest_off;
    }

    for (int f = 0; f < 120; ++f) {
      prev_bones = cur_bones;
      eval_motion_pose(sdfs, mid, (f + 1) * kDt, cur_bones);
      for (uint32_t b = 0; b < nb; ++b) {
        cur_bones[b].va = (cur_bones[b].a - prev_bones[b].a) * (1.0f / kDt);
        cur_bones[b].vb = (cur_bones[b].b - prev_bones[b].b) * (1.0f / kDt);
      }

      for (uint32_t s = 0; s < nn; ++s) {
        const auto& nd = nodes[s]; const auto& bp = cur_bones[nd.anchor_bone];
        Vec3 anch = bp.a + bp.ex*nd.anchor_local.x + bp.ey*nd.anchor_local.y + bp.ez*nd.anchor_local.z;
        Vec3 parent_p = (nd.parent_slot >= 0) ? pos[nd.parent_slot] : anch;
        Vec3 acc = (parent_p + nd.rest_off - pos[s]) * (nd.stiffness * 65.0f) + Vec3{0.0f, -9.81f * nd.gravity, 0.0f};
        vel[s] = (vel[s] + acc * kDt) * std::exp(-std::clamp(nd.drag * 5.0f, 0.3f, 8.0f) * kDt);
        pos[s] = pos[s] + vel[s] * kDt;
        Vec3 d = pos[s] - parent_p; float dl = len3(d);
        if (dl > 1e-6f) pos[s] = parent_p + d * (nd.rest_len / dl);

        uint32_t active_mask = 0;
        int node_max_risk = 0, cand_count = 0;
        for (int bi = 0; bi < 11; ++bi) {
          int b = kCoreFirst[bi];
          if (!(nd.col_mask & (1u << b))) continue;
          tot_evals++;
          float dj_tmp = 0;
          int reg_tmp = classify_joint_region(cur_bones, nd, b, pos[s], dj_tmp);
          reg_total_evals[reg_tmp]++;

          const auto& cb = cur_bones[b];
          Vec3 ab = cb.b - cb.a; float ab2 = std::max(dot3(ab, ab), 1e-6f);
          float u = std::clamp(dot3(pos[s] - cb.a, ab) / ab2, 0.0f, 1.0f);
          Vec3 rv = pos[s] - (cb.a + ab * u);
          float r_dist = std::sqrt(std::max(dot3(rv, rv), 0.0f));
          Vec3 bvel = cb.va*(1.0f - u) + cb.vb*u;
          float v_rel = len3(vel[s] - bvel);
          float d_lb = r_dist - cb.r_broad - target_t - kSdf16ErrBoundM;
          float step_travel = v_rel * kDt;

          if (d_lb > step_travel + 0.015f && prev_pen[s] <= 0.0f) {
            low_cnt++;
            // V041-T06: 100% EXHAUSTIVE INDEPENDENT TRIANGLE-MESH ORACLE AUDIT OF EVERY SINGLE LOW-RISK EVALUATION!
            low_oracle_checked++;
            OracleClass oc; float opm = 0, oum = 0;
            eval_frozen_oracle(oracles[b], cb, pos[s], oc, opm, oum);
            if (oc == ORA_SHELL_PENETRATION) low_false_neg_shell++;
            else if (oc == ORA_UNKNOWN_INTERIOR) low_false_neg_unknown++;
            continue;
          }
          active_mask |= (1u << b);
          cand_count++;
          if (d_lb <= 0.004f || step_travel > 0.018f || prev_pen[s] > 0.001f) { high_cnt++; node_max_risk = std::max(node_max_risk, 2); }
          else { med_cnt++; node_max_risk = std::max(node_max_risk, 1); }
        }

        if (active_mask == 0) { prev_pen[s] = 0.0f; continue; }

        int it_budget = (node_max_risk >= 2 || cand_count >= 2) ? 4 : 2;
        float res_before = 0.0f, max_residual = 0.0f;
        int worst_bone = -1, consumed = 0;
        std::vector<Vec3> hit_normals;
        int hit_bones_last = 0;
        for (int it = 0; it < it_budget; ++it) {
          consumed = it + 1;
          max_residual = 0.0f; worst_bone = -1; hit_normals.clear(); hit_bones_last = 0;
          for (int bi = 0; bi < 11; ++bi) {
            int b = kCoreFirst[bi];
            if (!(active_mask & (1u << b))) continue;
            const auto& cb = cur_bones[b];
            float phi = 0.0f; Vec3 n{0, 1, 0}; bool vg = true;
            sample_sdf_16_safe(sdfs[b], cb, pos[s], phi, n, vg);
            float pen = target_t - phi;
            if (pen > 0.0f) {
              hit_bones_last++; hit_normals.push_back(n);
              if (pen > max_residual) { max_residual = pen; worst_bone = b; }
              pos[s] = pos[s] + n * pen;
              Vec3 ab = cb.b - cb.a; float u = std::clamp(dot3(pos[s] - cb.a, ab) / std::max(dot3(ab, ab), 1e-6f), 0.0f, 1.0f);
              Vec3 vrel = vel[s] - (cb.va*(1.0f - u) + cb.vb*u);
              float vn = dot3(vrel, n);
              if (vn < 0.0f) {
                Vec3 vt = vrel - n * vn; float vtl = len3(vt);
                float j_t = std::min(kMuT * (-vn), vtl);
                vel[s] = vel[s] - n*vn - ((vtl > 1e-6f) ? vt*(j_t / vtl) : Vec3{0, 0, 0});
              }
            }
          }
          if (it == 0) res_before = max_residual;
          if (it + 1 < it_budget) {
            Vec3 d2 = pos[s] - parent_p; float dl2 = len3(d2);
            if (dl2 > 1e-6f) pos[s] = parent_p + d2 * (nd.rest_len / dl2);
            if (max_residual < 1e-4f && it >= 1) break;
          }
        }
        prev_pen[s] = max_residual;

        if (max_residual > 0.002f && worst_bone >= 0) {
          UnresolvedEvent ev;
          ev.event_id = static_cast<int>(events.size()) + 1;
          ev.motion_id = mid; ev.frame_id = f; ev.slot = static_cast<int>(s);
          ev.anchor_bone = nd.anchor_bone; ev.target_bone = worst_bone;
          ev.is_root = (nd.parent_slot == -1);
          ev.region_id = classify_joint_region(cur_bones, nd, worst_bone, pos[s], ev.dist_to_joint_mm);
          ev.res_before_mm = res_before * 1000.0f;
          ev.res_after_mm = max_residual * 1000.0f;
          ev.assigned_budget = it_budget; ev.consumed_iters = consumed;
          ev.multi_contact = (hit_bones_last >= 2);
          float mdot = 1.0f;
          for (size_t i = 0; i < hit_normals.size(); ++i)
            for (size_t j = i + 1; j < hit_normals.size(); ++j)
              mdot = std::min(mdot, dot3(hit_normals[i], hit_normals[j]));
          ev.min_normal_dot = mdot;
          ev.opposing_normals = (mdot < -0.30f);
          ev.length_conflict = (std::abs(ev.res_after_mm - ev.res_before_mm) < 1.0f && consumed == it_budget);

          OracleClass oc; float opm = 0, oum = 0;
          eval_frozen_oracle(oracles[worst_bone], cur_bones[worst_bone], pos[s], oc, opm, oum);
          ev.oracle_cls = oc; ev.oracle_pen_mm = opm * 1000.0f; ev.unsign_oracle_mm = oum * 1000.0f;

          if (ev.is_root && worst_bone == nd.anchor_bone) ev.semantic_cls = "ALLOWED_STRUCTURAL_OVERLAP";
          else if (oc == ORA_UNKNOWN_INTERIOR) ev.semantic_cls = "AMBIGUOUS_OPEN_SURFACE";
          else if (oc == ORA_SHELL_PENETRATION) ev.semantic_cls = "NEW_DYNAMIC_PENETRATION";
          else ev.semantic_cls = "INITIAL_GEOMETRIC_OVERLAP";

          if (ev.opposing_normals || ev.multi_contact || ev.length_conflict) ev.exhaust_reason = "NONCONVERGENT_CONSTRAINT";
          else if (oc == ORA_UNKNOWN_INTERIOR) ev.exhaust_reason = "GEOMETRY_UNKNOWN";
          else ev.exhaust_reason = "ITERATION_LIMIT";

          if (node_max_risk >= 2) unresolved_in_high++; else unresolved_out_high++;
          if (ev.opposing_normals) opposing_cnt++;
          if (ev.multi_contact) multi_cnt++;
          if (ev.length_conflict) length_conflict_cnt++;
          reg_unresolved[ev.region_id]++;
          uniq_pairs.insert({ev.slot, ev.target_bone});
          uniq_nodes.insert(ev.slot);
          uniq_frames.insert({ev.motion_id, ev.frame_id});
          sem_counts[ev.semantic_cls]++;
          exhaust_counts[ev.exhaust_reason]++;
          events.push_back(ev);
        }
      }
    }
  }

  std::cout << "=== V041 EXHAUSTIVE 1,541 FORENSICS & 100% LOW-RISK AUDIT ===\n";
  std::cout << "ACCOUNTING: total_evals=" << tot_evals << " (LOW=" << low_cnt << " MED=" << med_cnt << " HIGH=" << high_cnt << ")\n";
  std::cout << "UNRESOLVED: total_events=" << events.size() << " unique_pairs=" << uniq_pairs.size()
            << " unique_nodes=" << uniq_nodes.size() << " unique_frames=" << uniq_frames.size()
            << " in_high=" << unresolved_in_high << " out_high=" << unresolved_out_high << "\n";
  std::cout << "CONFLICTS:  opposing_normals=" << opposing_cnt << " multi_contact=" << multi_cnt << " length_pushpull=" << length_conflict_cnt << "\n";
  std::cout << "LOW_ORACLE: checked=" << low_oracle_checked << "/" << low_cnt << " (100.00%) false_neg_shell=" << low_false_neg_shell
            << " false_neg_unknown=" << low_false_neg_unknown << "\n";
  for (int r = 0; r < 10; ++r) {
    if (reg_total_evals[r] > 0 || reg_unresolved[r] > 0) {
      double rate = reg_total_evals[r] ? (100.0 * reg_unresolved[r] / reg_total_evals[r]) : 0.0;
      std::cout << "  " << kRegionIds[r] << " " << std::left << std::setw(26) << kRegionNames[r]
                << " | unres=" << std::setw(5) << reg_unresolved[r] << " / evals=" << std::setw(7) << reg_total_evals[r]
                << " | rate=" << std::fixed << std::setprecision(4) << rate << "%\n";
    }
  }

  // Write core forensic JSON artifacts
  {
    std::ofstream fa(ev_dir + "/contact_accounting_reconciliation.json");
    fa << "{\n  \"total_contact_evaluations\": " << tot_evals << ",\n"
       << "  \"low_risk_evaluations\": " << low_cnt << ",\n  \"medium_risk_evaluations\": " << med_cnt << ",\n  \"high_risk_evaluations\": " << high_cnt << ",\n"
       << "  \"sum_check_diff\": " << (static_cast<int64_t>(tot_evals) - static_cast<int64_t>(low_cnt + med_cnt + high_cnt)) << ",\n"
       << "  \"unresolved_events\": " << events.size() << ",\n  \"expected_v040_unresolved\": 1541,\n"
       << "  \"unexplained_counter_difference\": " << (static_cast<int64_t>(events.size()) - 1541) << ",\n"
       << "  \"unique_unresolved_pairs\": " << uniq_pairs.size() << ",\n  \"unique_unresolved_nodes\": " << uniq_nodes.size() << ",\n"
       << "  \"unique_unresolved_frames\": " << uniq_frames.size() << ",\n  \"repeated_unresolved_events\": " << (events.size() - uniq_pairs.size()) << ",\n"
       << "  \"unresolved_within_high\": " << unresolved_in_high << ",\n  \"unresolved_outside_high\": " << unresolved_out_high << "\n}\n";

    std::ofstream fi(ev_dir + "/contact_event_inventory.json");
    fi << std::fixed << std::setprecision(3) << "{\n  \"total_events\": " << events.size() << ",\n  \"events\": [\n";
    for (size_t i = 0; i < events.size(); ++i) {
      const auto& e = events[i];
      fi << "    {\"event_id\": \"V041-EV-" << std::setw(4) << std::setfill('0') << e.event_id << std::setfill(' ')
         << "\", \"motion_id\": \"" << kMotionNames[e.motion_id] << "\", \"frame_id\": " << e.frame_id
         << ", \"source_node_id\": " << e.slot << ", \"source_bone\": \"" << kBoneNames[e.anchor_bone]
         << "\", \"target_bone\": \"" << kBoneNames[e.target_bone] << "\", \"joint_interface_id\": \"" << kRegionIds[e.region_id]
         << "\", \"distance_to_joint_interface_mm\": " << e.dist_to_joint_mm
         << ", \"res_before_mm\": " << e.res_before_mm << ", \"res_after_mm\": " << e.res_after_mm
         << ", \"budget\": " << e.assigned_budget << ", \"consumed\": " << e.consumed_iters
         << ", \"semantic_class\": \"" << e.semantic_cls << "\", \"exhaust_reason\": \"" << e.exhaust_reason
         << "\", \"oracle_pen_mm\": " << e.oracle_pen_mm << "}" << (i + 1 < events.size() ? "," : "") << "\n";
    }
    fi << "  ]\n}\n";

    std::ofstream fj(ev_dir + "/joint_contact_distribution.json");
    fj << std::fixed << std::setprecision(5) << "{\n  \"regions\": [\n";
    for (int r = 0; r < 10; ++r) {
      double rate = reg_total_evals[r] ? (static_cast<double>(reg_unresolved[r]) / reg_total_evals[r]) : 0.0;
      fj << "    {\"region_id\": \"" << kRegionIds[r] << "\", \"name\": \"" << kRegionNames[r]
         << "\", \"unresolved_count\": " << reg_unresolved[r] << ", \"total_evals\": " << reg_total_evals[r]
         << ", \"conditional_rate\": " << rate << "}" << (r < 9 ? "," : "") << "\n";
    }
    fj << "  ]\n}\n";

    std::ofstream fs(ev_dir + "/semantic_overlap_classification.json");
    fs << "{\n  \"total_unresolved\": " << events.size() << ",\n  \"counts\": {\n";
    size_t k = 0;
    for (const auto& [nm, cnt] : sem_counts) fs << "    \"" << nm << "\": " << cnt << (++k < sem_counts.size() ? "," : "") << "\n";
    fs << "  }\n}\n";

    std::ofstream fc(ev_dir + "/constraint_conflict_matrix.json");
    fc << "{\n  \"total_unresolved\": " << events.size() << ",\n  \"opposing_contact_normals\": " << opposing_cnt
       << ",\n  \"multi_contact_conflict\": " << multi_cnt << ",\n  \"length_vs_sdf_pushpull_conflict\": " << length_conflict_cnt << "\n}\n";

    std::ofstream fb(ev_dir + "/budget_exhaustion_results.json");
    fb << "{\n  \"total_unresolved\": " << events.size() << ",\n  \"reasons\": {\n";
    k = 0;
    for (const auto& [nm, cnt] : exhaust_counts) fb << "    \"" << nm << "\": " << cnt << (++k < exhaust_counts.size() ? "," : "") << "\n";
    fb << "  }\n}\n";

    std::ofstream fl(ev_dir + "/low_risk_oracle_results.json");
    fl << std::fixed << std::setprecision(6) << "{\n  \"verification_mode\": \"EXHAUSTIVE_100PCT_INDEPENDENT_ORACLE\",\n"
       << "  \"reported_low_events\": " << low_cnt << ",\n  \"independently_verified_events\": " << low_oracle_checked << ",\n"
       << "  \"unverified_population\": " << (low_cnt - low_oracle_checked) << ",\n"
       << "  \"false_negative_shell_penetration\": " << low_false_neg_shell << ",\n"
       << "  \"false_negative_unknown_interior\": " << low_false_neg_unknown << ",\n"
       << "  \"false_negative_shell_rate\": " << (low_cnt ? static_cast<double>(low_false_neg_shell) / low_cnt : 0.0) << "\n}\n";
  }

  return 0;
}
