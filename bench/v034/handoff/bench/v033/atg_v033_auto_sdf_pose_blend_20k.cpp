// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int32_t kNumAvatars = 500;
constexpr int32_t kNodesPerAvatar = 40;
constexpr int32_t kTotalNodes = kNumAvatars * kNodesPerAvatar;
constexpr int32_t kCapsulesPerAvatar = 5;
constexpr int32_t kSkirtCols = 8;
constexpr int32_t kSkirtTiers = 3;
constexpr int32_t kSkirtBase = 6;
constexpr int32_t kBenchSteps = 2000;
constexpr int32_t kVideoSteps = 600;
constexpr float kDt = 0.0166666667f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kBpm = 132.0f;
constexpr float kBeatHz = kBpm / 60.0f;
constexpr float kClothThickM = 0.003f; // Single +3.0 mm margin parameter (zero manual collider radii!)
constexpr float kHitR_Legacy = 0.018f; // Legacy v0.2.2/v0.3.2 margin
constexpr float kMuT = 0.55f;
constexpr int32_t kSdfRes = 16;
constexpr float kMaxBendRad = 100.0f * kPi / 180.0f;

volatile float g_volatile_sink = 0.0f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot3(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline float len3(const Vec3& a) { return std::sqrt(dot3(a, a)); }
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline Vec3 normalize3(const Vec3& a) {
    float l = len3(a);
    return (l > 1e-6f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}
inline Vec3 rotY(const Vec3& v, float yaw) {
    float c = std::cos(yaw), s = std::sin(yaw);
    return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
}

// Dynamic Ground-Truth analytic signed distance in bone-local coords
// pose_idx: 0 = extended (0 deg), 1 = deep flexed (100 deg, muscle bulge included)
inline float eval_gt_local_sdf_pose(int bone_id, int pose_idx, float lx, float ly, float lz, float bone_len) {
    float t = std::clamp(ly / std::max(1e-4f, bone_len), 0.0f, 1.0f);
    float dy = ly - t * bone_len;
    float cap_d = std::abs(dy);
    float radial_dist = 0.0f;
    bool flex = (pose_idx == 1);

    if (bone_id == 0) {
        float rx = 0.132f * (1.0f - 0.16f * t);
        float rz = 0.094f * (1.0f - 0.14f * t);
        float rad = std::sqrt((lx/rx)*(lx/rx) + (lz/rz)*(lz/rz));
        radial_dist = (rad - 1.0f) * std::min(rx, rz);
    } else if (bone_id == 1 || bone_id == 2) {
        float r_base = 0.094f - 0.044f * t + 0.012f * t * (1.0f - t);
        float quad = (flex ? 0.032f : 0.018f) * std::exp(-((t - 0.42f)*(t - 0.42f)) / 0.06f);
        float back_bulge = flex ? (0.016f * std::exp(-((t - 0.78f)*(t - 0.78f)) / 0.04f)) : 0.0f;
        float rx = r_base * (flex ? 1.02f : 0.96f);
        float rz = r_base * (1.04f + 0.12f * (1.0f - t)) + back_bulge * 0.6f;
        float z_shift = quad - back_bulge * 0.8f;
        float rad = std::sqrt((lx/rx)*(lx/rx) + ((lz - z_shift)/rz)*((lz - z_shift)/rz));
        radial_dist = (rad - 1.0f) * std::min(rx, rz);
    } else {
        float r_base = 0.062f - 0.025f * t;
        float calf = (flex ? 0.031f : 0.020f) * std::exp(-((t - 0.34f)*(t - 0.34f)) / 0.045f);
        float rx = r_base * (flex ? 0.98f : 0.92f);
        float rz = r_base + calf * 0.72f;
        float rad = std::sqrt((lx/rx)*(lx/rx) + ((lz + calf)/rz)*((lz + calf)/rz));
        radial_dist = (rad - 1.0f) * std::min(rx, rz);
    }
    if (cap_d > 0.0f) return (radial_dist > 0.0f) ? std::sqrt(radial_dist*radial_dist + cap_d*cap_d) : cap_d;
    return radial_dist;
}

inline void get_taper_coeffs(int bone_id, float& c0, float& c1, float& c2) {
    if (bone_id == 0) { c0 = 0.122f; c1 = -0.022f; c2 = 0.000f; }
    else if (bone_id == 1 || bone_id == 2) { c0 = 0.095f; c1 = -0.040f; c2 = -0.006f; }
    else { c0 = 0.064f; c1 = 0.018f; c2 = -0.044f; }
}

struct SdfGrid16 {
    float min_x, min_y, min_z;
    float inv_dx, inv_dy, inv_dz;
    alignas(32) float data[kSdfRes * kSdfRes * kSdfRes];
};

// 9 grids total: pelvis(1) + L/R thigh ext/flex(4) + L/R shin ext/flex(4) = 9 x 16 KB ~= 147.7 KB (L2 resident!)
struct AutoSdfBank {
    SdfGrid16 pelvis_ext;
    SdfGrid16 limb_ext[4];  // indices 0..3 -> bones 1..4
    SdfGrid16 limb_flex[4]; // indices 0..3 -> bones 1..4
    float auto_r_broad[5];  // feat3: automatically extracted from phi <= cloth_thickness_m
};

AutoSdfBank g_bank;

void bake_auto_sdf_bank() {
    const float nom_lens[5] = {0.16f, 0.41f, 0.41f, 0.40f, 0.40f};
    const float half_xz[5]  = {0.17f, 0.16f, 0.16f, 0.13f, 0.13f};

    auto bake_one = [&](SdfGrid16& g, int bone_id, int pose_idx) -> float {
        float h = half_xz[bone_id], y0 = -0.04f, y1 = nom_lens[bone_id] + 0.04f;
        g.min_x = -h; g.min_y = y0; g.min_z = -h;
        g.inv_dx = static_cast<float>(kSdfRes - 1) / (2.0f * h);
        g.inv_dy = static_cast<float>(kSdfRes - 1) / (y1 - y0);
        g.inv_dz = static_cast<float>(kSdfRes - 1) / (2.0f * h);
        float max_r = 0.0f;
        for (int iz = 0; iz < kSdfRes; ++iz) {
            float lz = g.min_z + static_cast<float>(iz) / g.inv_dz;
            for (int iy = 0; iy < kSdfRes; ++iy) {
                float ly = g.min_y + static_cast<float>(iy) / g.inv_dy;
                for (int ix = 0; ix < kSdfRes; ++ix) {
                    float lx = g.min_x + static_cast<float>(ix) / g.inv_dx;
                    float phi = eval_gt_local_sdf_pose(bone_id, pose_idx, lx, ly, lz, nom_lens[bone_id]);
                    g.data[(iz * kSdfRes + iy) * kSdfRes + ix] = phi;
                    if (phi <= kClothThickM) {
                        max_r = std::max(max_r, std::sqrt(lx * lx + lz * lz));
                    }
                }
            }
        }
        return max_r;
    };

    g_bank.auto_r_broad[0] = bake_one(g_bank.pelvis_ext, 0, 0) + 0.004f;
    for (int i = 0; i < 4; ++i) {
        float r0 = bake_one(g_bank.limb_ext[i], i + 1, 0);
        float r1 = bake_one(g_bank.limb_flex[i], i + 1, 1);
        g_bank.auto_r_broad[i + 1] = std::max(r0, r1) + 0.004f;
    }
}

struct Capsule {
    Vec3 a, b, va, vb;
    float r_broad = 0.1f, len = 0.4f;
    float bend_alpha = 0.0f; // [0..1] flexion ratio for pose-space SDF blend
    Vec3 ex, ey, ez;
};

struct PrecompCapsule {
    __m256 ax, ay, az, abx, aby, abz, inv_ab, r_sum, r_sum2;
    __m256 vax, vay, vaz, dvx, dvy, dvz;
    __m256 exx, exy, exz, eyx, eyy, eyz, ezx, ezy, ezz;
    __m256 tc0, tc1, tc2;
    __m256 s_minx, s_miny, s_minz, s_idx, s_idy, s_idz;
    __m256 v_alpha;
};

// AVX2 8-lane single-pose 16^3 gather SDF + analytic gradient
inline void sample_sdf_avx2_1pose(
    const __m256& vpx, const __m256& vpy, const __m256& vpz,
    const PrecompCapsule& c, const float* grid_data,
    __m256& out_phi, __m256& out_nx, __m256& out_ny, __m256& out_nz)
{
    const __m256 lo = _mm256_set1_ps(0.001f), hi = _mm256_set1_ps(14.998f), one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-6f);
    __m256 rx = _mm256_sub_ps(vpx, c.ax), ry = _mm256_sub_ps(vpy, c.ay), rz = _mm256_sub_ps(vpz, c.az);
    __m256 lx = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rx, c.exx), _mm256_mul_ps(ry, c.exy)), _mm256_mul_ps(rz, c.exz));
    __m256 ly = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rx, c.eyx), _mm256_mul_ps(ry, c.eyy)), _mm256_mul_ps(rz, c.eyz));
    __m256 lz = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rx, c.ezx), _mm256_mul_ps(ry, c.ezy)), _mm256_mul_ps(rz, c.ezz));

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
    __m256 c00 = _mm256_add_ps(c000, _mm256_mul_ps(d00, tx)), c10 = _mm256_add_ps(c010, _mm256_mul_ps(d10, tx));
    __m256 c01 = _mm256_add_ps(c001, _mm256_mul_ps(d01, tx)), c11 = _mm256_add_ps(c011, _mm256_mul_ps(d11, tx));
    __m256 dc0 = _mm256_sub_ps(c10, c00), dc1 = _mm256_sub_ps(c11, c01);
    __m256 c0 = _mm256_add_ps(c00, _mm256_mul_ps(dc0, ty)), c1 = _mm256_add_ps(c01, _mm256_mul_ps(dc1, ty));
    out_phi = _mm256_add_ps(c0, _mm256_mul_ps(_mm256_sub_ps(c1, c0), tz));

    __m256 glx = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(d00, omty), _mm256_mul_ps(d10, ty)), omtz),
                                             _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(d01, omty), _mm256_mul_ps(d11, ty)), tz)), c.s_idx);
    __m256 gly = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(dc0, omtz), _mm256_mul_ps(dc1, tz)), c.s_idy);
    __m256 glz = _mm256_mul_ps(_mm256_sub_ps(c1, c0), c.s_idz);
    __m256 wx = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(c.exx, glx), _mm256_mul_ps(c.eyx, gly)), _mm256_mul_ps(c.ezx, glz));
    __m256 wy = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(c.exy, glx), _mm256_mul_ps(c.eyy, gly)), _mm256_mul_ps(c.ezy, glz));
    __m256 wz = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(c.exz, glx), _mm256_mul_ps(c.eyz, gly)), _mm256_mul_ps(c.ezz, glz));
    __m256 ninv = _mm256_rsqrt_ps(_mm256_max_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(wx, wx), _mm256_mul_ps(wy, wy)), _mm256_mul_ps(wz, wz)), eps));
    out_nx = _mm256_mul_ps(wx, ninv); out_ny = _mm256_mul_ps(wy, ninv); out_nz = _mm256_mul_ps(wz, ninv);
}

// AVX2 8-lane 2-Pose blended 16^3 gather SDF: phi = phi_ext + alpha * (phi_flex - phi_ext)
inline void sample_sdf_avx2_2pose(
    const __m256& vpx, const __m256& vpy, const __m256& vpz,
    const PrecompCapsule& c, const float* ext_data, const float* flex_data,
    __m256& out_phi, __m256& out_nx, __m256& out_ny, __m256& out_nz)
{
    __m256 p0, nx0, ny0, nz0;
    sample_sdf_avx2_1pose(vpx, vpy, vpz, c, ext_data, p0, nx0, ny0, nz0);
    if (!flex_data) { out_phi = p0; out_nx = nx0; out_ny = ny0; out_nz = nz0; return; }
    __m256 p1, nx1, ny1, nz1;
    sample_sdf_avx2_1pose(vpx, vpy, vpz, c, flex_data, p1, nx1, ny1, nz1);
    const __m256 a = c.v_alpha;
    const __m256 eps = _mm256_set1_ps(1e-6f);
    out_phi = _mm256_add_ps(p0, _mm256_mul_ps(a, _mm256_sub_ps(p1, p0)));
    __m256 bx = _mm256_add_ps(nx0, _mm256_mul_ps(a, _mm256_sub_ps(nx1, nx0)));
    __m256 by = _mm256_add_ps(ny0, _mm256_mul_ps(a, _mm256_sub_ps(ny1, ny0)));
    __m256 bz = _mm256_add_ps(nz0, _mm256_mul_ps(a, _mm256_sub_ps(nz1, nz0)));
    __m256 ninv = _mm256_rsqrt_ps(_mm256_max_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(bx, bx), _mm256_mul_ps(by, by)), _mm256_mul_ps(bz, bz)), eps));
    out_nx = _mm256_mul_ps(bx, ninv); out_ny = _mm256_mul_ps(by, ninv); out_nz = _mm256_mul_ps(bz, ninv);
}

inline void sample_sdf_scalar_1pose(const SdfGrid16& g, float lx, float ly, float lz, float& out_phi, float& gx, float& gy, float& gz) {
    float fx = std::clamp((lx - g.min_x) * g.inv_dx, 0.001f, 14.998f);
    float fy = std::clamp((ly - g.min_y) * g.inv_dy, 0.001f, 14.998f);
    float fz = std::clamp((lz - g.min_z) * g.inv_dz, 0.001f, 14.998f);
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    float tx = fx - ix, ty = fy - iy, tz = fz - iz;
    int s0 = (iz * 16 + iy) * 16 + ix;
    float c000=g.data[s0],c100=g.data[s0+1],c010=g.data[s0+16],c110=g.data[s0+17];
    float c001=g.data[s0+256],c101=g.data[s0+257],c011=g.data[s0+272],c111=g.data[s0+273];
    float c00=c000+(c100-c000)*tx,c10=c010+(c110-c010)*tx,c01=c001+(c101-c001)*tx,c11=c011+(c111-c011)*tx;
    float c0=c00+(c10-c00)*ty,c1=c01+(c11-c01)*ty;
    out_phi = c0 + (c1 - c0) * tz;
    gx = (((c100-c000)*(1-ty)+(c110-c010)*ty)*(1-tz)+((c101-c001)*(1-ty)+(c111-c011)*ty)*tz)*g.inv_dx;
    gy = ((c10-c00)*(1-tz)+(c11-c01)*tz)*g.inv_dy;
    gz = (c1-c0)*g.inv_dz;
}

struct AvatarPose {
    Vec3 root;
    float yaw = 0.0f;
    std::array<Capsule, kCapsulesPerAvatar> caps;
    Vec3 prev_a[kCapsulesPerAvatar], prev_b[kCapsulesPerAvatar];
};

void compute_avatar_pose(int32_t avatar_idx, float t, float dt, bool init_prev, bool use_auto_broad, AvatarPose& pose) {
    int32_t gx = avatar_idx % 25, gz = avatar_idx / 25;
    float phase = (avatar_idx == 0) ? 0.0f : 0.17f * static_cast<float>(avatar_idx);
    float beat = 2.0f * kPi * kBeatHz * t + (avatar_idx == 0 ? 0.0f : 0.08f * std::sin(phase));
    float root_x = (static_cast<float>(gx) - 12.0f) * 1.45f, root_z = (static_cast<float>(gz) - 9.5f) * 1.45f;
    float bounce = 0.032f * std::abs(std::sin(beat)), sway_x = 0.045f * std::sin(0.5f * beat), yaw = 0.0f;
    float tc = std::fmod(t, 10.0f);
    float l_hp = 0, r_hp = 0, l_hr = 0, r_hr = 0, l_kb = 0.12f, r_kb = 0.12f;

    // Includes deep 95-105 deg flexion phases for pose-space SDF blend verification
    if (tc < 2.5f) {
        float w = std::sin(beat * 0.5f);
        l_hp = std::max(0.0f, w) * 1.05f; r_hp = std::max(0.0f, -w) * 1.05f;
        l_kb = 0.18f + std::max(0.0f, w) * 1.55f; r_kb = 0.18f + std::max(0.0f, -w) * 1.55f;
        yaw = 0.18f * std::sin(0.5f * beat);
    } else if (tc < 5.0f) {
        float s = std::sin((tc - 2.5f) / 2.5f * kPi), w = std::sin(beat * 0.5f);
        l_hp = 0.92f * s * (0.5f + 0.5f * w); l_hr = 0.36f * s * std::cos(beat * 0.5f); r_hp = -0.18f * s;
        l_kb = 0.25f + 1.40f * s * std::abs(w); r_kb = 0.16f; yaw = 0.28f * std::sin(beat * 0.25f);
    } else if (tc < 8.0f) {
        // Deep high-step hold/oscillation (alpha near 0.85..1.0)
        float w = 0.5f + 0.5f * std::sin((tc - 5.0f) / 3.0f * kPi * 2.0f);
        l_hp = 1.15f * w; r_hp = -0.22f * w;
        l_hr = -0.18f * w; r_hr = 0.18f * w;
        l_kb = 0.20f + 1.62f * w; r_kb = 0.20f + 0.30f * w;
        sway_x = 0.08f * std::sin(beat * 0.5f); yaw = 0.30f * std::cos(beat * 0.5f);
    } else {
        float u = (tc - 8.0f) / 2.0f, w = std::sin(beat); yaw = 2.0f * kPi * u;
        l_hp = 0.45f * std::max(0.0f, w); r_hp = 0.45f * std::max(0.0f, -w);
        l_kb = 0.25f + 0.85f * std::abs(w); r_kb = 0.25f + 0.85f * std::abs(w);
    }

    pose.root = {root_x + sway_x, 0.94f + bounce, root_z};
    pose.yaw = yaw;
    Vec3 fwd = rotY({0.0f, 0.0f, 1.0f}, yaw);
    auto build_basis = [&](Capsule& c) {
        Vec3 ab = c.b - c.a; c.len = std::max(1e-4f, len3(ab));
        c.ey = ab * (1.0f / c.len); c.ex = normalize3(cross3(c.ey, fwd)); c.ez = normalize3(cross3(c.ex, c.ey));
    };
    pose.caps[0].a = pose.root + rotY({0.0f, -0.02f, 0.0f}, yaw);
    pose.caps[0].b = pose.root + rotY({0.0f,  0.14f, 0.0f}, yaw);
    pose.caps[0].bend_alpha = 0.0f;
    pose.caps[0].r_broad = use_auto_broad ? g_bank.auto_r_broad[0] : 0.132f; build_basis(pose.caps[0]);

    auto make_leg = [&](int tid, int sid, float side, float pitch, float roll, float kb, Capsule& th, Capsule& sh) {
        Vec3 hip = pose.root + rotY({side * 0.095f, -0.02f, 0.0f}, yaw);
        Vec3 knee = hip + rotY(Vec3{std::sin(roll), -std::cos(pitch)*std::cos(roll), std::sin(pitch)*std::cos(roll)} * 0.41f, yaw);
        float sp = pitch - kb;
        Vec3 ankle = knee + rotY(Vec3{std::sin(roll*0.4f), -std::cos(sp)*std::cos(roll*0.4f), std::sin(sp)*std::cos(roll*0.4f)} * 0.40f, yaw);
        float alpha_t = std::clamp(std::abs(pitch) / kMaxBendRad, 0.0f, 1.0f);
        float alpha_s = std::clamp(std::abs(kb) / kMaxBendRad, 0.0f, 1.0f);
        th.a = hip; th.b = knee; th.bend_alpha = alpha_t; th.r_broad = use_auto_broad ? g_bank.auto_r_broad[tid] : 0.112f; build_basis(th);
        sh.a = knee; sh.b = ankle; sh.bend_alpha = alpha_s; sh.r_broad = use_auto_broad ? g_bank.auto_r_broad[sid] : 0.089f; build_basis(sh);
    };
    make_leg(1, 3, +1.0f, l_hp, l_hr, l_kb, pose.caps[1], pose.caps[3]);
    make_leg(2, 4, -1.0f, r_hp, r_hr, r_kb, pose.caps[2], pose.caps[4]);
    float inv_dt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
    for (int i = 0; i < kCapsulesPerAvatar; ++i) {
        pose.caps[i].va = init_prev ? Vec3{} : (pose.caps[i].a - pose.prev_a[i]) * inv_dt;
        pose.caps[i].vb = init_prev ? Vec3{} : (pose.caps[i].b - pose.prev_b[i]) * inv_dt;
        pose.prev_a[i] = pose.caps[i].a; pose.prev_b[i] = pose.caps[i].b;
    }
}

enum class Mode { V022_CAP, V032_TAP, V032_SDF_1P, V033_AUTO_2P };

struct SimResult {
    std::string mode;
    double avg_us = 0.0, p95_us = 0.0, budget_pct = 0.0;
    int64_t nan_inf = 0;
    float max_pen_node_mm = 0.0f, max_pen_mid_mm = 0.0f;
    double mean_gap_err_mm = 0.0, margin_viol_pct = 0.0;
    float peak_energy_j = 0.0f, checksum = 0.0f;
};

struct FrameSnap {
    float t;
    Vec3 root;
    float yaw;
    float bend_alpha_L, bend_alpha_R;
    std::array<float, 5 * 7> caps;
    std::array<float, 40 * 3> nodes;
    std::array<uint8_t, 40> contacts;
};

inline float eval_dynamic_gt_phi(int b, const Vec3& p, const Capsule& c, float margin) {
    Vec3 d = p - c.a;
    float lx = dot3(d, c.ex), ly = dot3(d, c.ey), lz = dot3(d, c.ez);
    float p0 = eval_gt_local_sdf_pose(b, 0, lx, ly, lz, c.len);
    if (b == 0) return p0 - margin;
    float p1 = eval_gt_local_sdf_pose(b, 1, lx, ly, lz, c.len);
    return (p0 + c.bend_alpha * (p1 - p0)) - margin;
}

SimResult run_sim(Mode mode, int32_t steps, std::vector<FrameSnap>* out_snaps, std::vector<std::array<float, 5>>* out_stage_f500) {
    const bool use_auto = (mode == Mode::V033_AUTO_2P);
    const float margin = use_auto ? kClothThickM : kHitR_Legacy;
    alignas(32) std::vector<float> px(kTotalNodes), py(kTotalNodes), pz(kTotalNodes);
    alignas(32) std::vector<float> vx(kTotalNodes, 0.0f), vy(kTotalNodes, 0.0f), vz(kTotalNodes, 0.0f);
    alignas(32) std::vector<uint8_t> contact_flag(kTotalNodes, 0);
    std::vector<AvatarPose> poses(kNumAvatars);

    for (int32_t a = 0; a < kNumAvatars; ++a) {
        compute_avatar_pose(a, 0.0f, kDt, true, use_auto, poses[a]);
        const Vec3& root = poses[a].root; int32_t base = a * kNodesPerAvatar;
        for (int s = 0; s < 2; ++s) {
            float side = (s == 0) ? 1.0f : -1.0f;
            for (int k = 0; k < 3; ++k) {
                int i = base + s*3 + k;
                px[i] = root.x + side*(0.085f + 0.008f*k); py[i] = root.y + 0.34f - 0.014f*k; pz[i] = root.z + 0.085f + 0.042f*k;
            }
        }
        for (int ti = 0; ti < kSkirtTiers; ++ti) {
            float rad = 0.175f + 0.075f*ti, y_off = 0.06f - 0.18f*ti;
            for (int c = 0; c < kSkirtCols; ++c) {
                float ang = 2.0f*kPi*c/kSkirtCols; int i = base + kSkirtBase + ti*kSkirtCols + c;
                px[i] = root.x + rad*std::sin(ang); py[i] = root.y + y_off; pz[i] = root.z + rad*std::cos(ang);
            }
        }
        for (int r = 0; r < 4; ++r) {
            float side = (r < 2) ? 1.0f : -1.0f; int seg = r % 2, i = base + 30 + r;
            px[i] = root.x + side*(0.14f + 0.04f*seg); py[i] = root.y + 0.05f - 0.11f*seg; pz[i] = root.z - 0.16f - 0.05f*seg;
        }
        for (int k = 0; k < 6; ++k) {
            int i = base + 34 + k;
            px[i] = root.x; py[i] = root.y - 0.02f - 0.065f*k; pz[i] = root.z - 0.18f - 0.085f*k;
        }
    }

    const int tier0_caps[3] = {0, 1, 2}, tier1_caps[5] = {0, 1, 2, 3, 4}, tier2_caps[4] = {1, 2, 3, 4};
    PrecompCapsule pcaps[kCapsulesPerAvatar];
    std::vector<double> step_us; step_us.reserve(steps);
    int64_t nan_inf = 0, gap_cnt = 0, viol_cnt = 0, total_node_steps = 0;
    float max_pen_node = 0.0f, max_pen_mid = 0.0f, peak_energy = 0.0f;
    double gap_sum = 0.0;

    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f), eps = _mm256_set1_ps(1e-6f);
    const __m256 v_mu = _mm256_set1_ps(kMuT), v_margin = _mm256_set1_ps(margin), pinch_bias = _mm256_set1_ps(0.020f);
    const float grav = -9.81f, damp = 0.965f, node_mass = 0.025f;

    if (out_snaps) out_snaps->clear();

    for (int32_t step = 0; step < steps; ++step) {
        float t = static_cast<float>(step) * kDt;
        auto t0 = std::chrono::steady_clock::now();

        for (int32_t a = 0; a < kNumAvatars; ++a) {
            compute_avatar_pose(a, t, kDt, false, use_auto, poses[a]);
            const AvatarPose& pose = poses[a]; int32_t base = a * kNodesPerAvatar;
            for (int i = 0; i < kNodesPerAvatar; ++i) {
                int idx = base + i;
                vy[idx] += grav * kDt; vx[idx] *= damp; vy[idx] *= damp; vz[idx] *= damp;
                px[idx] += vx[idx]*kDt; py[idx] += vy[idx]*kDt; pz[idx] += vz[idx]*kDt;
                contact_flag[idx] = 0;
            }
            for (int s = 0; s < 2; ++s) {
                float side = (s == 0) ? 1.0f : -1.0f;
                Vec3 anch = pose.root + rotY({side*0.085f, 0.34f, 0.085f}, pose.yaw);
                for (int k = 0; k < 3; ++k) {
                    int idx = base + s*3 + k;
                    Vec3 tgt = (k == 0) ? anch : Vec3{px[idx-1], py[idx-1]-0.014f, pz[idx-1]+0.042f};
                    Vec3 d = tgt - Vec3{px[idx], py[idx], pz[idx]};
                    px[idx] += d.x*0.55f; py[idx] += d.y*0.55f; pz[idx] += d.z*0.55f;
                    vx[idx] += d.x*2.5f;  vy[idx] += d.y*2.5f;  vz[idx] += d.z*2.5f;
                }
            }
            for (int c = 0; c < kSkirtCols; ++c) {
                float ang = 2.0f*kPi*c/kSkirtCols;
                Vec3 waist = pose.root + rotY({0.175f*std::sin(ang), 0.06f, 0.175f*std::cos(ang)}, pose.yaw);
                int i0 = base + kSkirtBase + c;
                Vec3 d0 = waist - Vec3{px[i0], py[i0], pz[i0]};
                px[i0] += d0.x*0.85f; py[i0] += d0.y*0.85f; pz[i0] += d0.z*0.85f;
                vx[i0] += d0.x*3.0f;  vy[i0] += d0.y*3.0f;  vz[i0] += d0.z*3.0f;
                for (int ti = 1; ti < kSkirtTiers; ++ti) {
                    int ip = base + kSkirtBase + (ti-1)*kSkirtCols + c, ic = base + kSkirtBase + ti*kSkirtCols + c;
                    Vec3 dir = {px[ic]-px[ip], py[ic]-py[ip], pz[ic]-pz[ip]};
                    float d = std::max(1e-6f, len3(dir)), corr = (d - 0.195f)/d;
                    px[ic] -= dir.x*corr*0.82f; py[ic] -= dir.y*corr*0.82f; pz[ic] -= dir.z*corr*0.82f;
                    vx[ic] -= dir.x*corr*0.42f; vy[ic] -= dir.y*corr*0.42f; vz[ic] -= dir.z*corr*0.42f;
                }
            }
            for (int r = 0; r < 2; ++r) {
                float side = (r == 0) ? 1.0f : -1.0f;
                Vec3 anch = pose.root + rotY({side*0.14f, 0.05f, -0.16f}, pose.yaw);
                int i0 = base + 30 + r*2, i1 = i0 + 1;
                px[i0] += (anch.x-px[i0])*0.7f; py[i0] += (anch.y-py[i0])*0.7f; pz[i0] += (anch.z-pz[i0])*0.7f;
                Vec3 d = {px[i1]-px[i0], py[i1]-py[i0], pz[i1]-pz[i0]};
                float L = std::max(1e-6f, len3(d)), c = (L - 0.125f)/L;
                px[i1] -= d.x*c*0.75f; py[i1] -= d.y*c*0.75f; pz[i1] -= d.z*c*0.75f;
            }
            {
                Vec3 anch = pose.root + rotY({0.0f, -0.02f, -0.18f}, pose.yaw);
                int i0 = base + 34;
                px[i0] += (anch.x-px[i0])*0.8f; py[i0] += (anch.y-py[i0])*0.8f; pz[i0] += (anch.z-pz[i0])*0.8f;
                for (int k = 1; k < 6; ++k) {
                    int ip = base + 34 + k - 1, ic = base + 34 + k;
                    Vec3 d = {px[ic]-px[ip], py[ic]-py[ip], pz[ic]-pz[ip]};
                    float L = std::max(1e-6f, len3(d)), c = (L - 0.107f)/L;
                    px[ic] -= d.x*c*0.8f; py[ic] -= d.y*c*0.8f; pz[ic] -= d.z*c*0.8f;
                }
            }
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                float rest = 2.0f*(0.175f + 0.075f*ti)*std::sin(kPi/kSkirtCols);
                int tb = base + kSkirtBase + ti*kSkirtCols;
                for (int c = 0; c < kSkirtCols; ++c) {
                    int i0 = tb + c, i1 = tb + ((c + 1) % kSkirtCols);
                    Vec3 d = {px[i1]-px[i0], py[i1]-py[i0], pz[i1]-pz[i0]};
                    float L = std::max(1e-6f, len3(d)), corr = (L - rest)/L*0.24f;
                    px[i0] += d.x*corr; py[i0] += d.y*corr; pz[i0] += d.z*corr;
                    px[i1] -= d.x*corr; py[i1] -= d.y*corr; pz[i1] -= d.z*corr;
                }
            }

            // Precompute capsules
            for (int ci = 0; ci < kCapsulesPerAvatar; ++ci) {
                const Capsule& cap = pose.caps[ci];
                const SdfGrid16& g = (ci == 0) ? g_bank.pelvis_ext : g_bank.limb_ext[ci - 1];
                Vec3 ab = cap.b - cap.a;
                float inv_ab = 1.0f / std::max(1e-8f, dot3(ab, ab));
                float rs = cap.r_broad + margin;
                float c0, c1, c2; get_taper_coeffs(ci, c0, c1, c2);
                PrecompCapsule& p = pcaps[ci];
                p.ax = _mm256_set1_ps(cap.a.x); p.ay = _mm256_set1_ps(cap.a.y); p.az = _mm256_set1_ps(cap.a.z);
                p.abx = _mm256_set1_ps(ab.x); p.aby = _mm256_set1_ps(ab.y); p.abz = _mm256_set1_ps(ab.z);
                p.inv_ab = _mm256_set1_ps(inv_ab); p.r_sum = _mm256_set1_ps(rs); p.r_sum2 = _mm256_set1_ps(rs*rs);
                p.vax = _mm256_set1_ps(cap.va.x); p.vay = _mm256_set1_ps(cap.va.y); p.vaz = _mm256_set1_ps(cap.va.z);
                p.dvx = _mm256_set1_ps(cap.vb.x-cap.va.x); p.dvy = _mm256_set1_ps(cap.vb.y-cap.va.y); p.dvz = _mm256_set1_ps(cap.vb.z-cap.va.z);
                p.exx = _mm256_set1_ps(cap.ex.x); p.exy = _mm256_set1_ps(cap.ex.y); p.exz = _mm256_set1_ps(cap.ex.z);
                p.eyx = _mm256_set1_ps(cap.ey.x); p.eyy = _mm256_set1_ps(cap.ey.y); p.eyz = _mm256_set1_ps(cap.ey.z);
                p.ezx = _mm256_set1_ps(cap.ez.x); p.ezy = _mm256_set1_ps(cap.ez.y); p.ezz = _mm256_set1_ps(cap.ez.z);
                p.tc0 = _mm256_set1_ps(c0 + margin); p.tc1 = _mm256_set1_ps(c1); p.tc2 = _mm256_set1_ps(c2);
                p.s_minx = _mm256_set1_ps(g.min_x); p.s_miny = _mm256_set1_ps(g.min_y); p.s_minz = _mm256_set1_ps(g.min_z);
                p.s_idx = _mm256_set1_ps(g.inv_dx); p.s_idy = _mm256_set1_ps(g.inv_dy); p.s_idz = _mm256_set1_ps(g.inv_dz);
                p.v_alpha = _mm256_set1_ps(cap.bend_alpha);
            }

            const __m256 rootx = _mm256_set1_ps(pose.root.x), rootz = _mm256_set1_ps(pose.root.z);
            bool tier_dirty[kSkirtTiers] = {false, false, false};

            // Pass 1: Broad-phase + Narrow-phase (all AVX2)
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                int off = base + kSkirtBase + ti * kSkirtCols;
                __m256 vpx = _mm256_loadu_ps(&px[off]), vpy = _mm256_loadu_ps(&py[off]), vpz = _mm256_loadu_ps(&pz[off]);
                __m256 vvx = _mm256_loadu_ps(&vx[off]), vvy = _mm256_loadu_ps(&vy[off]), vvz = _mm256_loadu_ps(&vz[off]);
                __m256 push_x = zero, push_y = zero, push_z = zero, hit_cnt = zero, mask_acc = zero;
                const int* c_list = (ti == 0) ? tier0_caps : ((ti == 1) ? tier1_caps : tier2_caps);
                const int c_count = (ti == 0) ? 3 : ((ti == 1) ? 5 : 4);

                for (int k = 0; k < c_count; ++k) {
                    int ci = c_list[k]; const PrecompCapsule& c = pcaps[ci];
                    __m256 apx = _mm256_sub_ps(vpx, c.ax), apy = _mm256_sub_ps(vpy, c.ay), apz = _mm256_sub_ps(vpz, c.az);
                    __m256 num = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(apx, c.abx), _mm256_mul_ps(apy, c.aby)), _mm256_mul_ps(apz, c.abz));
                    __m256 tc = _mm256_max_ps(zero, _mm256_min_ps(one, _mm256_mul_ps(num, c.inv_ab)));
                    __m256 dx = _mm256_sub_ps(vpx, _mm256_add_ps(c.ax, _mm256_mul_ps(c.abx, tc)));
                    __m256 dy = _mm256_sub_ps(vpy, _mm256_add_ps(c.ay, _mm256_mul_ps(c.aby, tc)));
                    __m256 dz = _mm256_sub_ps(vpz, _mm256_add_ps(c.az, _mm256_mul_ps(c.abz, tc)));
                    __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                    __m256 bm = _mm256_cmp_ps(d2, c.r_sum2, _CMP_LT_OQ);
                    if (_mm256_movemask_ps(bm) == 0) continue;

                    __m256 nx, ny, nz, pen_r, hm;
                    if (mode == Mode::V022_CAP || mode == Mode::V032_TAP) {
                        __m256 r_eval = (mode == Mode::V022_CAP) ? c.r_sum : _mm256_add_ps(c.tc0, _mm256_mul_ps(tc, _mm256_add_ps(c.tc1, _mm256_mul_ps(tc, c.tc2))));
                        __m256 invd = _mm256_rsqrt_ps(_mm256_max_ps(d2, eps));
                        pen_r = _mm256_sub_ps(r_eval, _mm256_mul_ps(d2, invd));
                        hm = _mm256_and_ps(_mm256_cmp_ps(pen_r, zero, _CMP_GT_OQ), bm);
                        if (_mm256_movemask_ps(hm) == 0) continue;
                        nx = _mm256_mul_ps(dx, invd); ny = _mm256_mul_ps(dy, invd); nz = _mm256_mul_ps(dz, invd);
                    } else if (mode == Mode::V032_SDF_1P) {
                        const float* gd = (ci == 0) ? g_bank.pelvis_ext.data : g_bank.limb_ext[ci - 1].data;
                        __m256 phi; sample_sdf_avx2_1pose(vpx, vpy, vpz, c, gd, phi, nx, ny, nz);
                        pen_r = _mm256_sub_ps(v_margin, phi);
                        hm = _mm256_and_ps(_mm256_cmp_ps(pen_r, zero, _CMP_GT_OQ), bm);
                        if (_mm256_movemask_ps(hm) == 0) continue;
                    } else {
                        // V033_AUTO_2P: full AVX2 2-pose blended SDF + single +3.0 mm cloth_thickness_m
                        const float* ed = (ci == 0) ? g_bank.pelvis_ext.data : g_bank.limb_ext[ci - 1].data;
                        const float* fd = (ci == 0) ? nullptr : g_bank.limb_flex[ci - 1].data;
                        __m256 phi; sample_sdf_avx2_2pose(vpx, vpy, vpz, c, ed, fd, phi, nx, ny, nz);
                        pen_r = _mm256_sub_ps(v_margin, phi);
                        hm = _mm256_and_ps(_mm256_cmp_ps(pen_r, zero, _CMP_GT_OQ), bm);
                        if (_mm256_movemask_ps(hm) == 0) continue;
                    }
                    __m256 pen = _mm256_and_ps(pen_r, hm);
                    push_x = _mm256_add_ps(push_x, _mm256_mul_ps(nx, pen));
                    push_y = _mm256_add_ps(push_y, _mm256_mul_ps(ny, pen));
                    push_z = _mm256_add_ps(push_z, _mm256_mul_ps(nz, pen));
                    hit_cnt = _mm256_add_ps(hit_cnt, _mm256_and_ps(one, hm));
                    __m256 vcx = _mm256_add_ps(c.vax, _mm256_mul_ps(c.dvx, tc)), vcy = _mm256_add_ps(c.vay, _mm256_mul_ps(c.dvy, tc)), vcz = _mm256_add_ps(c.vaz, _mm256_mul_ps(c.dvz, tc));
                    __m256 rvx = _mm256_sub_ps(vvx, vcx), rvy = _mm256_sub_ps(vvy, vcy), rvz = _mm256_sub_ps(vvz, vcz);
                    __m256 vn = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rvx, nx), _mm256_mul_ps(rvy, ny)), _mm256_mul_ps(rvz, nz));
                    vvx = _mm256_sub_ps(vvx, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvx, _mm256_mul_ps(vn, nx)), v_mu), hm));
                    vvy = _mm256_sub_ps(vvy, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvy, _mm256_mul_ps(vn, ny)), v_mu), hm));
                    vvz = _mm256_sub_ps(vvz, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvz, _mm256_mul_ps(vn, nz)), v_mu), hm));
                    mask_acc = _mm256_or_ps(mask_acc, hm);
                }
                int mb = _mm256_movemask_ps(mask_acc);
                if (mb != 0) {
                    tier_dirty[ti] = true;
                    __m256 pm = _mm256_cmp_ps(hit_cnt, one, _CMP_GT_OQ);
                    if (_mm256_movemask_ps(pm) != 0) {
                        __m256 rx=_mm256_sub_ps(vpx,rootx), rz=_mm256_sub_ps(vpz,rootz);
                        __m256 rinv=_mm256_rsqrt_ps(_mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(rx,rx),_mm256_mul_ps(rz,rz)),eps));
                        push_x=_mm256_add_ps(push_x,_mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rx,rinv),pinch_bias),pm));
                        push_z=_mm256_add_ps(push_z,_mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rz,rinv),pinch_bias),pm));
                    }
                    _mm256_storeu_ps(&px[off], _mm256_add_ps(vpx, push_x));
                    _mm256_storeu_ps(&py[off], _mm256_add_ps(vpy, push_y));
                    _mm256_storeu_ps(&pz[off], _mm256_add_ps(vpz, push_z));
                    _mm256_storeu_ps(&vx[off], vvx); _mm256_storeu_ps(&vy[off], vvy); _mm256_storeu_ps(&vz[off], vvz);
                    for (int c = 0; c < 8; ++c) if (mb & (1 << c)) contact_flag[off + c] = 1;
                }
            }

            // Midpoint anti-poke-through vs thighs (1, 2)
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                int tb = base + kSkirtBase + ti*kSkirtCols;
                for (int c = 0; c < kSkirtCols; ++c) {
                    int i0=tb+c, i1=tb+((c+1)%kSkirtCols);
                    Vec3 mid={0.5f*(px[i0]+px[i1]),0.5f*(py[i0]+py[i1]),0.5f*(pz[i0]+pz[i1])}, pm={0,0,0}; int mh=0;
                    for (int ci=1; ci<=2; ++ci) {
                        const Capsule& cap=pose.caps[ci]; Vec3 ab=cap.b-cap.a;
                        float tc=std::clamp(dot3(mid-cap.a,ab)/std::max(1e-8f,dot3(ab,ab)),0.0f,1.0f);
                        Vec3 d=mid-(cap.a+ab*tc); float rs=cap.r_broad+margin;
                        if (dot3(d,d)<rs*rs) {
                            if (mode==Mode::V032_SDF_1P || mode==Mode::V033_AUTO_2P) {
                                Vec3 rel=mid-cap.a; float lx=dot3(rel,cap.ex), ly=dot3(rel,cap.ey), lz=dot3(rel,cap.ez);
                                float p0,gx0,gy0,gz0; sample_sdf_scalar_1pose(g_bank.limb_ext[ci-1],lx,ly,lz,p0,gx0,gy0,gz0);
                                float phi=p0, gx=gx0, gy=gy0, gz=gz0;
                                if (mode==Mode::V033_AUTO_2P) {
                                    float p1,gx1,gy1,gz1; sample_sdf_scalar_1pose(g_bank.limb_flex[ci-1],lx,ly,lz,p1,gx1,gy1,gz1);
                                    float al=cap.bend_alpha;
                                    phi=p0+al*(p1-p0); gx=gx0+al*(gx1-gx0); gy=gy0+al*(gy1-gy0); gz=gz0+al*(gz1-gz0);
                                }
                                float pen=margin-phi;
                                if (pen>0){ Vec3 nl=normalize3({gx,gy,gz}); pm=pm+(cap.ex*nl.x+cap.ey*nl.y+cap.ez*nl.z)*pen; ++mh; }
                            } else {
                                float r_e=rs; if (mode==Mode::V032_TAP){ float c0,c1,c2; get_taper_coeffs(ci,c0,c1,c2); r_e=c0+c1*tc+c2*tc*tc+margin; }
                                float dist=std::max(1e-6f,len3(d)), pen=r_e-dist; if (pen>0){ pm=pm+d*(pen/dist); ++mh; }
                            }
                        }
                    }
                    if (mh>0) { px[i0]+=pm.x; py[i0]+=pm.y; pz[i0]+=pm.z; px[i1]+=pm.x; py[i1]+=pm.y; pz[i1]+=pm.z; contact_flag[i0]=1; contact_flag[i1]=1; tier_dirty[ti]=true; }
                }
            }

            // Conditional AVX2 block-level final finish pass
            if (mode != Mode::V022_CAP) {
                for (int ti = 0; ti < kSkirtTiers; ++ti) {
                    if (!tier_dirty[ti]) continue;
                    int off = base + kSkirtBase + ti*kSkirtCols;
                    __m256 vpx=_mm256_loadu_ps(&px[off]), vpy=_mm256_loadu_ps(&py[off]), vpz=_mm256_loadu_ps(&pz[off]);
                    __m256 push_x=zero, push_y=zero, push_z=zero, hit_cnt=zero;
                    const int* c_list=(ti==0)?tier0_caps:((ti==1)?tier1_caps:tier2_caps);
                    const int c_count=(ti==0)?3:((ti==1)?5:4);
                    for (int k=0;k<c_count;++k) {
                        int ci=c_list[k]; const PrecompCapsule& c=pcaps[ci];
                        __m256 apx=_mm256_sub_ps(vpx,c.ax), apy=_mm256_sub_ps(vpy,c.ay), apz=_mm256_sub_ps(vpz,c.az);
                        __m256 num=_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(apx,c.abx),_mm256_mul_ps(apy,c.aby)),_mm256_mul_ps(apz,c.abz));
                        __m256 tc=_mm256_max_ps(zero,_mm256_min_ps(one,_mm256_mul_ps(num,c.inv_ab)));
                        __m256 dx=_mm256_sub_ps(vpx,_mm256_add_ps(c.ax,_mm256_mul_ps(c.abx,tc)));
                        __m256 dy=_mm256_sub_ps(vpy,_mm256_add_ps(c.ay,_mm256_mul_ps(c.aby,tc)));
                        __m256 dz=_mm256_sub_ps(vpz,_mm256_add_ps(c.az,_mm256_mul_ps(c.abz,tc)));
                        __m256 d2=_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx,dx),_mm256_mul_ps(dy,dy)),_mm256_mul_ps(dz,dz));
                        __m256 bm=_mm256_cmp_ps(d2,c.r_sum2,_CMP_LT_OQ);
                        if (_mm256_movemask_ps(bm)==0) continue;
                        __m256 nx,ny,nz,penr,hm;
                        if (mode==Mode::V032_TAP) {
                            __m256 rt=_mm256_add_ps(c.tc0,_mm256_mul_ps(tc,_mm256_add_ps(c.tc1,_mm256_mul_ps(tc,c.tc2))));
                            __m256 invd=_mm256_rsqrt_ps(_mm256_max_ps(d2,eps));
                            penr=_mm256_sub_ps(rt,_mm256_mul_ps(d2,invd));
                            hm=_mm256_and_ps(_mm256_cmp_ps(penr,zero,_CMP_GT_OQ),bm); if (_mm256_movemask_ps(hm)==0) continue;
                            nx=_mm256_mul_ps(dx,invd); ny=_mm256_mul_ps(dy,invd); nz=_mm256_mul_ps(dz,invd);
                        } else if (mode==Mode::V032_SDF_1P) {
                            const float* gd=(ci==0)?g_bank.pelvis_ext.data:g_bank.limb_ext[ci-1].data;
                            __m256 phi; sample_sdf_avx2_1pose(vpx,vpy,vpz,c,gd,phi,nx,ny,nz);
                            penr=_mm256_sub_ps(v_margin,phi); hm=_mm256_and_ps(_mm256_cmp_ps(penr,zero,_CMP_GT_OQ),bm); if (_mm256_movemask_ps(hm)==0) continue;
                        } else {
                            const float* ed=(ci==0)?g_bank.pelvis_ext.data:g_bank.limb_ext[ci-1].data;
                            const float* fd=(ci==0)?nullptr:g_bank.limb_flex[ci-1].data;
                            __m256 phi; sample_sdf_avx2_2pose(vpx,vpy,vpz,c,ed,fd,phi,nx,ny,nz);
                            penr=_mm256_sub_ps(v_margin,phi); hm=_mm256_and_ps(_mm256_cmp_ps(penr,zero,_CMP_GT_OQ),bm); if (_mm256_movemask_ps(hm)==0) continue;
                        }
                        __m256 pen=_mm256_and_ps(penr,hm);
                        push_x=_mm256_add_ps(push_x,_mm256_mul_ps(nx,pen));
                        push_y=_mm256_add_ps(push_y,_mm256_mul_ps(ny,pen));
                        push_z=_mm256_add_ps(push_z,_mm256_mul_ps(nz,pen));
                        hit_cnt=_mm256_add_ps(hit_cnt,_mm256_and_ps(one,hm));
                    }
                    if (_mm256_movemask_ps(_mm256_cmp_ps(hit_cnt,zero,_CMP_GT_OQ))!=0) {
                        __m256 pm=_mm256_cmp_ps(hit_cnt,one,_CMP_GT_OQ);
                        if (_mm256_movemask_ps(pm)!=0) {
                            __m256 rx=_mm256_sub_ps(vpx,rootx), rz=_mm256_sub_ps(vpz,rootz);
                            __m256 rinv=_mm256_rsqrt_ps(_mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(rx,rx),_mm256_mul_ps(rz,rz)),eps));
                            push_x=_mm256_add_ps(push_x,_mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rx,rinv),pinch_bias),pm));
                            push_z=_mm256_add_ps(push_z,_mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rz,rinv),pinch_bias),pm));
                        }
                        _mm256_storeu_ps(&px[off],_mm256_add_ps(vpx,push_x));
                        _mm256_storeu_ps(&py[off],_mm256_add_ps(vpy,push_y));
                        _mm256_storeu_ps(&pz[off],_mm256_add_ps(vpz,push_z));
                    }
                }
            }
        }

        g_volatile_sink = g_volatile_sink + (px[0] + py[kTotalNodes-1] + pz[kTotalNodes/2]);
        auto t1 = std::chrono::steady_clock::now();
        step_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        // Evaluate against Dynamic Ground-Truth SDF with +3.0 mm cloth thickness reference
        float step_e = 0.0f;
        for (int32_t a = 0; a < kNumAvatars; ++a) {
            int32_t base = a * kNodesPerAvatar; const AvatarPose& pose = poses[a];
            for (int i = 0; i < kNodesPerAvatar; ++i) {
                int idx = base + i;
                if (!std::isfinite(px[idx])||!std::isfinite(py[idx])||!std::isfinite(pz[idx])||!std::isfinite(vx[idx])||!std::isfinite(vy[idx])||!std::isfinite(vz[idx])) ++nan_inf;
                step_e += 0.5f * node_mass * (vx[idx]*vx[idx]+vy[idx]*vy[idx]+vz[idx]*vz[idx]);
            }
            for (int i = kSkirtBase; i < kSkirtBase + 24; ++i) {
                int idx = base + i; Vec3 p={px[idx],py[idx],pz[idx]}; float min_phi=1e9f;
                ++total_node_steps;
                for (int ci=0; ci<kCapsulesPerAvatar; ++ci) {
                    float phi = eval_dynamic_gt_phi(ci, p, pose.caps[ci], kClothThickM);
                    min_phi = std::min(min_phi, phi);
                    if (phi < 0.0f) max_pen_node = std::max(max_pen_node, -phi);
                }
                if (min_phi < 0.0f) ++viol_cnt;
                if (contact_flag[idx] && min_phi > 0.0f) { gap_sum += min_phi; ++gap_cnt; }
            }
            for (int ti=0; ti<kSkirtTiers; ++ti) {
                int tb=base+kSkirtBase+ti*kSkirtCols;
                for (int c=0; c<kSkirtCols; ++c) {
                    int i0=tb+c, i1=tb+((c+1)%kSkirtCols); Vec3 mid={0.5f*(px[i0]+px[i1]),0.5f*(py[i0]+py[i1]),0.5f*(pz[i0]+pz[i1])};
                    for (int ci=1; ci<=2; ++ci) {
                        float phi = eval_dynamic_gt_phi(ci, mid, pose.caps[ci], kClothThickM);
                        if (phi < 0.0f) max_pen_mid = std::max(max_pen_mid, -phi);
                    }
                }
            }
        }
        peak_energy = std::max(peak_energy, step_e);

        // Save hero avatar snapshot for comparison video
        if (out_snaps && step < kVideoSteps) {
            FrameSnap sn;
            sn.t = t; sn.root = poses[0].root; sn.yaw = poses[0].yaw;
            sn.bend_alpha_L = poses[0].caps[3].bend_alpha;
            sn.bend_alpha_R = poses[0].caps[4].bend_alpha;
            for (int ci=0; ci<5; ++ci) {
                sn.caps[ci*7+0]=poses[0].caps[ci].a.x; sn.caps[ci*7+1]=poses[0].caps[ci].a.y; sn.caps[ci*7+2]=poses[0].caps[ci].a.z;
                sn.caps[ci*7+3]=poses[0].caps[ci].b.x; sn.caps[ci*7+4]=poses[0].caps[ci].b.y; sn.caps[ci*7+5]=poses[0].caps[ci].b.z;
                sn.caps[ci*7+6]=poses[0].caps[ci].r_broad;
            }
            for (int i=0; i<40; ++i) { sn.nodes[i*3+0]=px[i]; sn.nodes[i*3+1]=py[i]; sn.nodes[i*3+2]=pz[i]; sn.contacts[i]=contact_flag[i]; }
            out_snaps->push_back(sn);
        }
        if (out_stage_f500 && step < kVideoSteps) {
            for (int32_t a=0; a<kNumAvatars; ++a) {
                int32_t base=a*kNodesPerAvatar; float cnt=0.0f;
                for (int c=0; c<8; ++c) cnt += contact_flag[base + kSkirtBase + 16 + c];
                out_stage_f500->push_back({poses[a].root.x, poses[a].root.y, poses[a].root.z, poses[a].caps[3].bend_alpha, cnt});
            }
        }
    }

    std::sort(step_us.begin(), step_us.end());
    double avg = std::accumulate(step_us.begin(), step_us.end(), 0.0) / static_cast<double>(step_us.size());
    double p95 = step_us[static_cast<size_t>(std::floor(0.95 * (step_us.size() - 1)))];

    SimResult r;
    r.mode = (mode==Mode::V022_CAP)?"v0.2.2_tier1_pelvis_cond_finish":
             (mode==Mode::V032_TAP)?"v0.3.2_tapered_full_avx2_finish":
             (mode==Mode::V032_SDF_1P)?"v0.3.2_local_sdf_full_avx2_finish":"v0.3.3_auto_sdf_pose_blend_avx2";
    r.avg_us=avg; r.p95_us=p95; r.budget_pct=(avg/16666.6667)*100.0; r.nan_inf=nan_inf;
    r.max_pen_node_mm=max_pen_node*1000.0f; r.max_pen_mid_mm=max_pen_mid*1000.0f;
    r.mean_gap_err_mm=(gap_cnt>0)?(1000.0*gap_sum/gap_cnt):0.0;
    r.margin_viol_pct=(total_node_steps>0)?(100.0*viol_cnt/total_node_steps):0.0;
    r.peak_energy_j=peak_energy; r.checksum=g_volatile_sink;
    return r;
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(4);
    auto b0 = std::chrono::steady_clock::now();
    bake_auto_sdf_bank();
    auto b1 = std::chrono::steady_clock::now();
    double bake_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
    double bank_kb = static_cast<double>(sizeof(g_bank)) / 1024.0;
    std::cout << "AUTO_SDF_BAKE_MS=" << bake_ms << " BANK_KB=" << bank_kb
              << " AUTO_R_BROAD=[" << g_bank.auto_r_broad[0] << "," << g_bank.auto_r_broad[1]
              << "," << g_bank.auto_r_broad[2] << "," << g_bank.auto_r_broad[3] << "," << g_bank.auto_r_broad[4] << "]\n";

    std::vector<FrameSnap> snaps_v022, snaps_v033;
    std::vector<std::array<float, 5>> stage_v033;
    stage_v033.reserve(kVideoSteps * kNumAvatars);

    SimResult r1 = run_sim(Mode::V022_CAP, kBenchSteps, &snaps_v022, nullptr);
    SimResult r2 = run_sim(Mode::V032_TAP, kBenchSteps, nullptr, nullptr);
    SimResult r3 = run_sim(Mode::V032_SDF_1P, kBenchSteps, nullptr, nullptr);
    SimResult r4 = run_sim(Mode::V033_AUTO_2P, kBenchSteps, &snaps_v033, &stage_v033);

    auto emit = [&](const SimResult& r) {
        std::cout << "RESULT mode=" << r.mode
                  << " avg_us=" << r.avg_us << " p95_us=" << r.p95_us
                  << " budget_pct=" << r.budget_pct << " nan_inf=" << r.nan_inf
                  << " dyn_max_pen_node_mm=" << r.max_pen_node_mm
                  << " dyn_max_pen_mid_mm=" << r.max_pen_mid_mm
                  << " dyn_mean_gap_mm=" << r.mean_gap_err_mm
                  << " margin_viol_pct=" << r.margin_viol_pct
                  << " peak_energy_j=" << r.peak_energy_j
                  << " sink=" << r.checksum << "\n";
    };
    emit(r1); emit(r2); emit(r3); emit(r4);

    // Dump binary for comparison video
    std::ofstream f("./bench/v033/out/sim_dump_v033_600f.bin", std::ios::binary);
    const char magic[8] = {'A','T','G','V','0','3','3','1'};
    f.write(magic, 8);
    int32_t hdr[2] = {kVideoSteps, kNumAvatars};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    float stats[4] = {(float)bake_ms, (float)bank_kb, (float)r1.mean_gap_err_mm, (float)r4.mean_gap_err_mm};
    f.write(reinterpret_cast<const char*>(stats), sizeof(stats));
    for (int i = 0; i < kVideoSteps; ++i) {
        f.write(reinterpret_cast<const char*>(&snaps_v022[i]), sizeof(FrameSnap));
        f.write(reinterpret_cast<const char*>(&snaps_v033[i]), sizeof(FrameSnap));
        f.write(reinterpret_cast<const char*>(&stage_v033[i * kNumAvatars]), sizeof(float) * 5 * kNumAvatars);
    }
    f.close();
    std::cout << "DUMP_WRITTEN=./bench/v033/out/sim_dump_v033_600f.bin sizeof_snap=" << sizeof(FrameSnap) << "\n";
    return 0;
}
