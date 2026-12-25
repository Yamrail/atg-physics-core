// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int32_t kNumAvatars = 500;
constexpr int32_t kNodesPerAvatar = 40;
constexpr int32_t kTotalNodes = kNumAvatars * kNodesPerAvatar; // 20,000
constexpr int32_t kCapsulesPerAvatar = 5;
constexpr int32_t kSkirtCols = 8;
constexpr int32_t kSkirtTiers = 3;
constexpr int32_t kSkirtBase = 6;
constexpr int32_t kBenchSteps = 2000;
constexpr float kDt = 0.0166666667f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kBpm = 132.0f;
constexpr float kBeatHz = kBpm / 60.0f;
constexpr float kHitR = 0.018f;
constexpr float kMuT = 0.55f;
constexpr int32_t kSdfRes = 16; // 16^3 = 4,096 floats = 16 KB/bone, 80 KB total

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

struct Capsule {
    Vec3 a, b;
    Vec3 va, vb;
    float r_broad = 0.1f; // envelope capsule radius for broad-phase
    float len = 0.4f;
    // Orthonormal bone-local basis: ex (lateral), ey (along A->B), ez (anterior/forward)
    Vec3 ex, ey, ez;
};

struct PrecompCapsule {
    __m256 ax, ay, az;
    __m256 abx, aby, abz;
    __m256 inv_ab;
    __m256 r_sum, r_sum2;
    __m256 vax, vay, vaz;
    __m256 dvx, dvy, dvz;
    // Bone-local basis for SDF transform
    __m256 exx, exy, exz;
    __m256 eyx, eyy, eyz;
    __m256 ezx, ezy, ezz;
};

// Ground-truth analytic signed distance in bone-local coordinates (x=lateral, y=along A->B, z=forward)
// Returns signed distance phi (meters; negative = inside body)
inline float eval_gt_local_sdf(int bone_id, float lx, float ly, float lz, float bone_len) {
    float t = std::clamp(ly / std::max(1e-4f, bone_len), 0.0f, 1.0f);
    float cl_y = t * bone_len;
    float dy = ly - cl_y;

    if (bone_id == 0) {
        // Pelvis: flattened ellipsoid (wider X, shallower Z) with waist taper toward t=1
        float rx = 0.132f * (1.0f - 0.16f * t);
        float rz = 0.094f * (1.0f - 0.14f * t);
        float ex = lx / rx;
        float ez = lz / rz;
        float rad = std::sqrt(ex*ex + ez*ez);
        float radial_dist = (rad - 1.0f) * std::min(rx, rz);
        float cap_d = std::abs(dy);
        if (cap_d > 0.0f) return (radial_dist > 0.0f) ? std::sqrt(radial_dist*radial_dist + cap_d*cap_d) : cap_d;
        return radial_dist;
    } else if (bone_id == 1 || bone_id == 2) {
        // Thigh: thick hip tapering toward knee + anterior quadriceps bulge (+Z)
        float r_base = 0.094f - 0.044f * t + 0.012f * t * (1.0f - t);
        float quad_bulge = 0.018f * std::exp(-((t - 0.42f)*(t - 0.42f)) / 0.06f);
        float z_shift = quad_bulge;
        float rx = r_base * 0.96f;
        float rz = r_base * (1.04f + 0.12f * (1.0f - t));
        float ex = lx / rx;
        float ez = (lz - z_shift) / rz;
        float rad = std::sqrt(ex*ex + ez*ez);
        float radial_dist = (rad - 1.0f) * std::min(rx, rz);
        float cap_d = std::abs(dy);
        if (cap_d > 0.0f) return (radial_dist > 0.0f) ? std::sqrt(radial_dist*radial_dist + cap_d*cap_d) : cap_d;
        return radial_dist;
    } else {
        // Shin: calf bulge (-Z around t=0.35) tapering to slim ankle (t=1.0)
        float r_base = 0.062f - 0.025f * t;
        float calf = 0.020f * std::exp(-((t - 0.35f)*(t - 0.35f)) / 0.045f);
        float z_shift = -calf;
        float rx = r_base * 0.92f;
        float rz = r_base + calf * 0.65f;
        float ex = lx / rx;
        float ez = (lz - z_shift) / rz;
        float rad = std::sqrt(ex*ex + ez*ez);
        float radial_dist = (rad - 1.0f) * std::min(rx, rz);
        float cap_d = std::abs(dy);
        if (cap_d > 0.0f) return (radial_dist > 0.0f) ? std::sqrt(radial_dist*radial_dist + cap_d*cap_d) : cap_d;
        return radial_dist;
    }
}

// Quadratic tapered radius R(t) used by v0.3.0_tapered
inline void get_taper_coeffs(int bone_id, float& c0, float& c1, float& c2) {
    if (bone_id == 0) { c0 = 0.122f; c1 = -0.022f; c2 = 0.000f; } // pelvis taper
    else if (bone_id == 1 || bone_id == 2) { c0 = 0.095f; c1 = -0.040f; c2 = -0.006f; } // thigh taper
    else { c0 = 0.064f; c1 = 0.018f; c2 = -0.044f; } // shin calf-to-ankle quadratic
}

// Pre-baked 16x16x16 bone-local SDF grid (4,096 floats = 16 KB/bone, 80 KB total)
struct SdfGrid16 {
    float min_x, min_y, min_z;
    float inv_dx, inv_dy, inv_dz;
    alignas(32) float data[kSdfRes * kSdfRes * kSdfRes];
};

std::array<SdfGrid16, kCapsulesPerAvatar> g_sdf_grids;

void bake_sdf_grids() {
    const float nom_lens[5] = {0.16f, 0.41f, 0.41f, 0.40f, 0.40f};
    const float half_xz[5]  = {0.16f, 0.14f, 0.14f, 0.11f, 0.11f};
    for (int b = 0; b < kCapsulesPerAvatar; ++b) {
        SdfGrid16& g = g_sdf_grids[b];
        float h = half_xz[b];
        float y0 = -0.04f, y1 = nom_lens[b] + 0.04f;
        g.min_x = -h; g.min_y = y0; g.min_z = -h;
        g.inv_dx = static_cast<float>(kSdfRes - 1) / (2.0f * h);
        g.inv_dy = static_cast<float>(kSdfRes - 1) / (y1 - y0);
        g.inv_dz = static_cast<float>(kSdfRes - 1) / (2.0f * h);
        for (int iz = 0; iz < kSdfRes; ++iz) {
            float lz = g.min_z + static_cast<float>(iz) / g.inv_dz;
            for (int iy = 0; iy < kSdfRes; ++iy) {
                float ly = g.min_y + static_cast<float>(iy) / g.inv_dy;
                for (int ix = 0; ix < kSdfRes; ++ix) {
                    float lx = g.min_x + static_cast<float>(ix) / g.inv_dx;
                    g.data[(iz * kSdfRes + iy) * kSdfRes + ix] = eval_gt_local_sdf(b, lx, ly, lz, nom_lens[b]);
                }
            }
        }
    }
}

inline void sample_sdf_trilinear(const SdfGrid16& g, float lx, float ly, float lz,
                                 float& out_phi, float& gx, float& gy, float& gz) {
    float fx = std::clamp((lx - g.min_x) * g.inv_dx, 0.001f, static_cast<float>(kSdfRes - 1.002f));
    float fy = std::clamp((ly - g.min_y) * g.inv_dy, 0.001f, static_cast<float>(kSdfRes - 1.002f));
    float fz = std::clamp((lz - g.min_z) * g.inv_dz, 0.001f, static_cast<float>(kSdfRes - 1.002f));
    int ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
    float tx = fx - ix, ty = fy - iy, tz = fz - iz;
    int s0 = (iz * kSdfRes + iy) * kSdfRes + ix;
    int sy = kSdfRes, sz = kSdfRes * kSdfRes;
    float c000 = g.data[s0],        c100 = g.data[s0 + 1];
    float c010 = g.data[s0 + sy],   c110 = g.data[s0 + sy + 1];
    float c001 = g.data[s0 + sz],   c101 = g.data[s0 + sz + 1];
    float c011 = g.data[s0 + sz + sy], c111 = g.data[s0 + sz + sy + 1];
    float c00 = c000 + (c100 - c000) * tx;
    float c10 = c010 + (c110 - c010) * tx;
    float c01 = c001 + (c101 - c001) * tx;
    float c11 = c011 + (c111 - c011) * tx;
    float c0 = c00 + (c10 - c00) * ty;
    float c1 = c01 + (c11 - c01) * ty;
    out_phi = c0 + (c1 - c0) * tz;
    // Analytic gradient of trilinear interpolant
    float ddx = ((c100 - c000)*(1-ty) + (c110 - c010)*ty)*(1-tz) + ((c101 - c001)*(1-ty) + (c111 - c011)*ty)*tz;
    float ddy = (c10 - c00)*(1-tz) + (c11 - c01)*tz;
    float ddz = c1 - c0;
    gx = ddx * g.inv_dx;
    gy = ddy * g.inv_dy;
    gz = ddz * g.inv_dz;
}

struct AvatarPose {
    Vec3 root;
    float yaw = 0.0f;
    std::array<Capsule, kCapsulesPerAvatar> caps;
    Vec3 prev_a[kCapsulesPerAvatar];
    Vec3 prev_b[kCapsulesPerAvatar];
};

void compute_avatar_pose(int32_t avatar_idx, float t, float dt, bool init_prev, bool tight_broad, AvatarPose& pose) {
    int32_t gx = avatar_idx % 25;
    int32_t gz = avatar_idx / 25;
    float phase = (avatar_idx == 0) ? 0.0f : 0.17f * static_cast<float>(avatar_idx);
    float beat = 2.0f * kPi * kBeatHz * t + (avatar_idx == 0 ? 0.0f : 0.08f * std::sin(phase));
    float root_x = (static_cast<float>(gx) - 12.0f) * 1.45f;
    float root_z = (static_cast<float>(gz) - 9.5f) * 1.45f;
    float bounce = 0.032f * std::abs(std::sin(beat));
    float sway_x = 0.045f * std::sin(0.5f * beat);
    float yaw = 0.0f;

    float tc = std::fmod(t, 10.0f);
    float l_hip_pitch = 0.0f, r_hip_pitch = 0.0f, l_hip_roll = 0.0f, r_hip_roll = 0.0f;
    float l_knee_bend = 0.12f, r_knee_bend = 0.12f;

    if (tc < 2.5f) {
        float w = std::sin(beat * 0.5f);
        l_hip_pitch = std::max(0.0f, w) * 0.92f;
        r_hip_pitch = std::max(0.0f, -w) * 0.92f;
        l_knee_bend = 0.15f + std::max(0.0f, w) * 0.85f;
        r_knee_bend = 0.15f + std::max(0.0f, -w) * 0.85f;
        yaw = 0.18f * std::sin(0.5f * beat);
    } else if (tc < 5.0f) {
        float s = std::sin((tc - 2.5f) / 2.5f * kPi);
        float w = std::sin(beat * 0.5f);
        l_hip_pitch = 0.85f * s * (0.5f + 0.5f * w);
        l_hip_roll = 0.36f * s * std::cos(beat * 0.5f);
        r_hip_pitch = -0.18f * s;
        l_knee_bend = 0.18f + 0.35f * std::abs(w);
        r_knee_bend = 0.12f;
        yaw = 0.28f * std::sin(beat * 0.25f);
    } else if (tc < 7.5f) {
        float w = std::sin(beat * 0.5f);
        l_hip_pitch = 0.42f * w;
        r_hip_pitch = -0.42f * w;
        l_hip_roll = -0.28f * std::abs(w);
        r_hip_roll = 0.28f * std::abs(w);
        l_knee_bend = 0.28f + 0.25f * std::abs(w);
        r_knee_bend = 0.28f + 0.25f * std::abs(w);
        sway_x = 0.10f * w;
        yaw = 0.32f * std::cos(beat * 0.5f);
    } else {
        float u = (tc - 7.5f) / 2.5f;
        yaw = 2.0f * kPi * u;
        float w = std::sin(beat);
        l_hip_pitch = 0.35f * std::max(0.0f, w);
        r_hip_pitch = 0.35f * std::max(0.0f, -w);
        l_knee_bend = 0.22f + 0.35f * std::abs(w);
        r_knee_bend = 0.22f + 0.35f * std::abs(w);
    }

    pose.root = {root_x + sway_x, 0.94f + bounce, root_z};
    pose.yaw = yaw;
    Vec3 fwd = rotY({0.0f, 0.0f, 1.0f}, yaw);

    auto build_basis = [&](Capsule& c) {
        Vec3 ab = c.b - c.a;
        c.len = std::max(1e-4f, len3(ab));
        c.ey = ab * (1.0f / c.len);
        c.ex = normalize3(cross3(c.ey, fwd));
        c.ez = normalize3(cross3(c.ex, c.ey));
    };

    pose.caps[0].a = pose.root + rotY({0.0f, -0.02f, 0.0f}, yaw);
    pose.caps[0].b = pose.root + rotY({0.0f,  0.14f, 0.0f}, yaw);
    pose.caps[0].r_broad = tight_broad ? 0.135f : 0.132f;
    build_basis(pose.caps[0]);

    auto make_leg = [&](float side, float pitch, float roll, float knee_bend, Capsule& thigh, Capsule& shin) {
        Vec3 hip = pose.root + rotY({side * 0.095f, -0.02f, 0.0f}, yaw);
        Vec3 t_dir = {std::sin(roll), -std::cos(pitch)*std::cos(roll), std::sin(pitch)*std::cos(roll)};
        Vec3 knee = hip + rotY(t_dir * 0.41f, yaw);
        float sp = pitch - knee_bend;
        Vec3 s_dir = {std::sin(roll*0.4f), -std::cos(sp)*std::cos(roll*0.4f), std::sin(sp)*std::cos(roll*0.4f)};
        Vec3 ankle = knee + rotY(s_dir * 0.40f, yaw);
        thigh.a = hip; thigh.b = knee; thigh.r_broad = tight_broad ? 0.112f : 0.118f; build_basis(thigh);
        shin.a = knee; shin.b = ankle; shin.r_broad = tight_broad ? 0.089f : 0.090f;  build_basis(shin);
    };
    make_leg(+1.0f, l_hip_pitch, l_hip_roll, l_knee_bend, pose.caps[1], pose.caps[3]);
    make_leg(-1.0f, r_hip_pitch, r_hip_roll, r_knee_bend, pose.caps[2], pose.caps[4]);

    float inv_dt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
    for (int i = 0; i < kCapsulesPerAvatar; ++i) {
        if (init_prev) {
            pose.caps[i].va = {0.0f, 0.0f, 0.0f};
            pose.caps[i].vb = {0.0f, 0.0f, 0.0f};
        } else {
            pose.caps[i].va = (pose.caps[i].a - pose.prev_a[i]) * inv_dt;
            pose.caps[i].vb = (pose.caps[i].b - pose.prev_b[i]) * inv_dt;
        }
        pose.prev_a[i] = pose.caps[i].a;
        pose.prev_b[i] = pose.caps[i].b;
    }
}

enum class Mode { V022_CAPSULE, V030_TAPERED, V030_LOCAL_SDF, V031_TAPERED_FINISH, V031_LOCAL_SDF_FINISH };

struct SimResult {
    std::string mode;
    double avg_us = 0.0;
    double p95_us = 0.0;
    double budget_pct = 0.0;
    double broad_skip_pct = 0.0;
    double narrow_exec_pct = 0.0;
    double finish_fire_pct = 0.0;
    int64_t nan_inf = 0;
    float max_pen_node_mm = 0.0f;
    float max_pen_mid_mm = 0.0f;
    double mean_gap_err_mm = 0.0;
    float peak_energy_j = 0.0f;
    float checksum = 0.0f;
};

inline float eval_gt_world_phi(int bone_id, const Vec3& p, const Capsule& cap) {
    Vec3 d = p - cap.a;
    float lx = dot3(d, cap.ex);
    float ly = dot3(d, cap.ey);
    float lz = dot3(d, cap.ez);
    return eval_gt_local_sdf(bone_id, lx, ly, lz, cap.len) - kHitR;
}

SimResult run_sim(Mode mode, int32_t steps) {
    alignas(32) std::vector<float> px(kTotalNodes), py(kTotalNodes), pz(kTotalNodes);
    alignas(32) std::vector<float> vx(kTotalNodes, 0.0f), vy(kTotalNodes, 0.0f), vz(kTotalNodes, 0.0f);
    alignas(32) std::vector<uint8_t> contact_flag(kTotalNodes, 0);
    const bool is_v031 = (mode == Mode::V031_TAPERED_FINISH || mode == Mode::V031_LOCAL_SDF_FINISH);
    const bool is_tapered = (mode == Mode::V030_TAPERED || mode == Mode::V031_TAPERED_FINISH);
    const bool is_sdf = (mode == Mode::V030_LOCAL_SDF || mode == Mode::V031_LOCAL_SDF_FINISH);
    std::vector<AvatarPose> poses(kNumAvatars);

    for (int32_t a = 0; a < kNumAvatars; ++a) {
        compute_avatar_pose(a, 0.0f, kDt, true, is_v031, poses[a]);
        const Vec3& root = poses[a].root;
        int32_t base = a * kNodesPerAvatar;
        for (int s = 0; s < 2; ++s) {
            float side = (s == 0) ? 1.0f : -1.0f;
            for (int k = 0; k < 3; ++k) {
                int idx = base + s * 3 + k;
                px[idx] = root.x + side * (0.085f + 0.008f * k);
                py[idx] = root.y + 0.34f - 0.014f * k;
                pz[idx] = root.z + 0.085f + 0.042f * k;
            }
        }
        for (int ti = 0; ti < kSkirtTiers; ++ti) {
            float rad = 0.175f + 0.075f * ti;
            float y_off = 0.06f - 0.18f * ti;
            for (int c = 0; c < kSkirtCols; ++c) {
                float ang = 2.0f * kPi * static_cast<float>(c) / static_cast<float>(kSkirtCols);
                int idx = base + kSkirtBase + ti * kSkirtCols + c;
                px[idx] = root.x + rad * std::sin(ang);
                py[idx] = root.y + y_off;
                pz[idx] = root.z + rad * std::cos(ang);
            }
        }
        for (int r = 0; r < 4; ++r) {
            float side = (r < 2) ? 1.0f : -1.0f;
            int seg = r % 2;
            int idx = base + 30 + r;
            px[idx] = root.x + side * (0.14f + 0.04f * seg);
            py[idx] = root.y + 0.05f - 0.11f * seg;
            pz[idx] = root.z - 0.16f - 0.05f * seg;
        }
        for (int k = 0; k < 6; ++k) {
            int idx = base + 34 + k;
            px[idx] = root.x;
            py[idx] = root.y - 0.02f - 0.065f * k;
            pz[idx] = root.z - 0.18f - 0.085f * k;
        }
    }

    const int tier0_caps[3] = {0, 1, 2};
    const int tier1_caps[5] = {0, 1, 2, 3, 4};
    const int tier2_caps[4] = {1, 2, 3, 4};
    PrecompCapsule pcaps[kCapsulesPerAvatar];

    std::vector<double> step_us;
    step_us.reserve(steps);
    int64_t nan_inf = 0;
    int64_t broad_tests = 0, broad_skips = 0;
    int64_t finish_total = 0, finish_fired = 0;
    float max_pen_node = 0.0f, max_pen_mid = 0.0f;
    double gap_sum = 0.0;
    int64_t gap_cnt = 0;
    float peak_energy = 0.0f;

    const __m256 zero = _mm256_setzero_ps();
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 eps  = _mm256_set1_ps(1e-6f);
    const __m256 v_mu = _mm256_set1_ps(kMuT);
    const __m256 pinch_bias = _mm256_set1_ps(0.024f);
    const float grav = -9.81f, damp = 0.965f, node_mass = 0.025f;

    for (int32_t step = 0; step < steps; ++step) {
        float t = static_cast<float>(step) * kDt;
        auto t0 = std::chrono::steady_clock::now();

        for (int32_t a = 0; a < kNumAvatars; ++a) {
            compute_avatar_pose(a, t, kDt, false, is_v031, poses[a]);
            const AvatarPose& pose = poses[a];
            int32_t base = a * kNodesPerAvatar;

            // 1. Explicit integrate
            for (int i = 0; i < kNodesPerAvatar; ++i) {
                int idx = base + i;
                vy[idx] += grav * kDt;
                vx[idx] *= damp; vy[idx] *= damp; vz[idx] *= damp;
                px[idx] += vx[idx] * kDt; py[idx] += vy[idx] * kDt; pz[idx] += vz[idx] * kDt;
                contact_flag[idx] = 0;
            }

            // 2. Structural constraints
            for (int s = 0; s < 2; ++s) {
                float side = (s == 0) ? 1.0f : -1.0f;
                Vec3 anch = pose.root + rotY({side * 0.085f, 0.34f, 0.085f}, pose.yaw);
                for (int k = 0; k < 3; ++k) {
                    int idx = base + s * 3 + k;
                    Vec3 target = (k == 0) ? anch : Vec3{px[idx - 1], py[idx - 1] - 0.014f, pz[idx - 1] + 0.042f};
                    Vec3 d = target - Vec3{px[idx], py[idx], pz[idx]};
                    px[idx] += d.x * 0.55f; py[idx] += d.y * 0.55f; pz[idx] += d.z * 0.55f;
                    vx[idx] += d.x * 2.5f;  vy[idx] += d.y * 2.5f;  vz[idx] += d.z * 2.5f;
                }
            }
            for (int c = 0; c < kSkirtCols; ++c) {
                float ang = 2.0f * kPi * static_cast<float>(c) / static_cast<float>(kSkirtCols);
                Vec3 waist = pose.root + rotY({0.175f * std::sin(ang), 0.06f, 0.175f * std::cos(ang)}, pose.yaw);
                int idx0 = base + kSkirtBase + c;
                Vec3 d0 = waist - Vec3{px[idx0], py[idx0], pz[idx0]};
                px[idx0] += d0.x * 0.85f; py[idx0] += d0.y * 0.85f; pz[idx0] += d0.z * 0.85f;
                vx[idx0] += d0.x * 3.0f;  vy[idx0] += d0.y * 3.0f;  vz[idx0] += d0.z * 3.0f;
                for (int ti = 1; ti < kSkirtTiers; ++ti) {
                    int p_idx = base + kSkirtBase + (ti - 1) * kSkirtCols + c;
                    int c_idx = base + kSkirtBase + ti * kSkirtCols + c;
                    Vec3 dir = {px[c_idx]-px[p_idx], py[c_idx]-py[p_idx], pz[c_idx]-pz[p_idx]};
                    float d = std::max(1e-6f, len3(dir));
                    float corr = (d - 0.195f) / d;
                    px[c_idx] -= dir.x*corr*0.82f; py[c_idx] -= dir.y*corr*0.82f; pz[c_idx] -= dir.z*corr*0.82f;
                    vx[c_idx] -= dir.x*corr*0.42f; vy[c_idx] -= dir.y*corr*0.42f; vz[c_idx] -= dir.z*corr*0.42f;
                }
            }
            for (int r = 0; r < 2; ++r) {
                float side = (r == 0) ? 1.0f : -1.0f;
                Vec3 anch = pose.root + rotY({side * 0.14f, 0.05f, -0.16f}, pose.yaw);
                int i0 = base + 30 + r * 2, i1 = i0 + 1;
                px[i0] += (anch.x - px[i0])*0.7f; py[i0] += (anch.y - py[i0])*0.7f; pz[i0] += (anch.z - pz[i0])*0.7f;
                Vec3 d = {px[i1]-px[i0], py[i1]-py[i0], pz[i1]-pz[i0]};
                float L = std::max(1e-6f, len3(d)), c = (L - 0.125f) / L;
                px[i1] -= d.x*c*0.75f; py[i1] -= d.y*c*0.75f; pz[i1] -= d.z*c*0.75f;
            }
            {
                Vec3 anch = pose.root + rotY({0.0f, -0.02f, -0.18f}, pose.yaw);
                int i0 = base + 34;
                px[i0] += (anch.x - px[i0])*0.8f; py[i0] += (anch.y - py[i0])*0.8f; pz[i0] += (anch.z - pz[i0])*0.8f;
                for (int k = 1; k < 6; ++k) {
                    int ip = base + 34 + k - 1, ic = base + 34 + k;
                    Vec3 d = {px[ic]-px[ip], py[ic]-py[ip], pz[ic]-pz[ip]};
                    float L = std::max(1e-6f, len3(d)), c = (L - 0.107f) / L;
                    px[ic] -= d.x*c*0.8f; py[ic] -= d.y*c*0.8f; pz[ic] -= d.z*c*0.8f;
                }
            }
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                float rad = 0.175f + 0.075f * ti;
                float rest = 2.0f * rad * std::sin(kPi / static_cast<float>(kSkirtCols));
                int tbase = base + kSkirtBase + ti * kSkirtCols;
                for (int c = 0; c < kSkirtCols; ++c) {
                    int i0 = tbase + c, i1 = tbase + ((c + 1) % kSkirtCols);
                    Vec3 d = {px[i1]-px[i0], py[i1]-py[i0], pz[i1]-pz[i0]};
                    float L = std::max(1e-6f, len3(d)), corr = (L - rest) / L * 0.24f;
                    px[i0] += d.x*corr; py[i0] += d.y*corr; pz[i0] += d.z*corr;
                    px[i1] -= d.x*corr; py[i1] -= d.y*corr; pz[i1] -= d.z*corr;
                }
            }

            // 3. Precompute capsules
            for (int ci = 0; ci < kCapsulesPerAvatar; ++ci) {
                const Capsule& cap = pose.caps[ci];
                Vec3 ab = cap.b - cap.a;
                float inv_ab = 1.0f / std::max(1e-8f, dot3(ab, ab));
                float rs = cap.r_broad + kHitR;
                pcaps[ci].ax = _mm256_set1_ps(cap.a.x);
                pcaps[ci].ay = _mm256_set1_ps(cap.a.y);
                pcaps[ci].az = _mm256_set1_ps(cap.a.z);
                pcaps[ci].abx = _mm256_set1_ps(ab.x);
                pcaps[ci].aby = _mm256_set1_ps(ab.y);
                pcaps[ci].abz = _mm256_set1_ps(ab.z);
                pcaps[ci].inv_ab = _mm256_set1_ps(inv_ab);
                pcaps[ci].r_sum = _mm256_set1_ps(rs);
                pcaps[ci].r_sum2 = _mm256_set1_ps(rs * rs);
                pcaps[ci].vax = _mm256_set1_ps(cap.va.x);
                pcaps[ci].vay = _mm256_set1_ps(cap.va.y);
                pcaps[ci].vaz = _mm256_set1_ps(cap.va.z);
                pcaps[ci].dvx = _mm256_set1_ps(cap.vb.x - cap.va.x);
                pcaps[ci].dvy = _mm256_set1_ps(cap.vb.y - cap.va.y);
                pcaps[ci].dvz = _mm256_set1_ps(cap.vb.z - cap.va.z);
                pcaps[ci].exx = _mm256_set1_ps(cap.ex.x); pcaps[ci].exy = _mm256_set1_ps(cap.ex.y); pcaps[ci].exz = _mm256_set1_ps(cap.ex.z);
                pcaps[ci].eyx = _mm256_set1_ps(cap.ey.x); pcaps[ci].eyy = _mm256_set1_ps(cap.ey.y); pcaps[ci].eyz = _mm256_set1_ps(cap.ey.z);
                pcaps[ci].ezx = _mm256_set1_ps(cap.ez.x); pcaps[ci].ezy = _mm256_set1_ps(cap.ez.y); pcaps[ci].ezz = _mm256_set1_ps(cap.ez.z);
            }

            const __m256 rootx = _mm256_set1_ps(pose.root.x);
            const __m256 rootz = _mm256_set1_ps(pose.root.z);
            

            bool tier_dirty[kSkirtTiers] = {false, false, false};
            // 4. Two-phase collision per skirt tier
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                int off = base + kSkirtBase + ti * kSkirtCols;
                __m256 vpx = _mm256_loadu_ps(&px[off]);
                __m256 vpy = _mm256_loadu_ps(&py[off]);
                __m256 vpz = _mm256_loadu_ps(&pz[off]);
                __m256 vvx = _mm256_loadu_ps(&vx[off]);
                __m256 vvy = _mm256_loadu_ps(&vy[off]);
                __m256 vvz = _mm256_loadu_ps(&vz[off]);
                __m256 push_x = zero, push_y = zero, push_z = zero, hit_cnt = zero, mask_acc = zero;

                const int* c_list = (ti == 0) ? tier0_caps : ((ti == 1) ? tier1_caps : tier2_caps);
                const int c_count = (ti == 0) ? 3 : ((ti == 1) ? 5 : 4);

                for (int k = 0; k < c_count; ++k) {
                    int ci = c_list[k];
                    const PrecompCapsule& c = pcaps[ci];
                    ++broad_tests;

                    // Broad-phase envelope capsule d2 < R_broad^2
                    __m256 apx = _mm256_sub_ps(vpx, c.ax);
                    __m256 apy = _mm256_sub_ps(vpy, c.ay);
                    __m256 apz = _mm256_sub_ps(vpz, c.az);
                    __m256 num = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(apx, c.abx), _mm256_mul_ps(apy, c.aby)), _mm256_mul_ps(apz, c.abz));
                    __m256 tc = _mm256_max_ps(zero, _mm256_min_ps(one, _mm256_mul_ps(num, c.inv_ab)));
                    __m256 dx = _mm256_sub_ps(vpx, _mm256_add_ps(c.ax, _mm256_mul_ps(c.abx, tc)));
                    __m256 dy = _mm256_sub_ps(vpy, _mm256_add_ps(c.ay, _mm256_mul_ps(c.aby, tc)));
                    __m256 dz = _mm256_sub_ps(vpz, _mm256_add_ps(c.az, _mm256_mul_ps(c.abz, tc)));
                    __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                    __m256 broad_mask = _mm256_cmp_ps(d2, c.r_sum2, _CMP_LT_OQ);
                    int bmb = _mm256_movemask_ps(broad_mask);
                    if (bmb == 0) {
                        ++broad_skips;
                        continue;
                    }

                    // Narrow-phase dispatch
                    if (mode == Mode::V022_CAPSULE) {
                        __m256 inv_dist = _mm256_rsqrt_ps(_mm256_max_ps(d2, eps));
                        __m256 dist = _mm256_mul_ps(d2, inv_dist);
                        __m256 pen = _mm256_and_ps(_mm256_sub_ps(c.r_sum, dist), broad_mask);
                        __m256 nx = _mm256_mul_ps(dx, inv_dist);
                        __m256 ny = _mm256_mul_ps(dy, inv_dist);
                        __m256 nz = _mm256_mul_ps(dz, inv_dist);
                        push_x = _mm256_add_ps(push_x, _mm256_mul_ps(nx, pen));
                        push_y = _mm256_add_ps(push_y, _mm256_mul_ps(ny, pen));
                        push_z = _mm256_add_ps(push_z, _mm256_mul_ps(nz, pen));
                        hit_cnt = _mm256_add_ps(hit_cnt, _mm256_and_ps(one, broad_mask));
                        __m256 vcx = _mm256_add_ps(c.vax, _mm256_mul_ps(c.dvx, tc));
                        __m256 vcy = _mm256_add_ps(c.vay, _mm256_mul_ps(c.dvy, tc));
                        __m256 vcz = _mm256_add_ps(c.vaz, _mm256_mul_ps(c.dvz, tc));
                        __m256 rvx = _mm256_sub_ps(vvx, vcx), rvy = _mm256_sub_ps(vvy, vcy), rvz = _mm256_sub_ps(vvz, vcz);
                        __m256 vn = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rvx, nx), _mm256_mul_ps(rvy, ny)), _mm256_mul_ps(rvz, nz));
                        vvx = _mm256_sub_ps(vvx, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvx, _mm256_mul_ps(vn, nx)), v_mu), broad_mask));
                        vvy = _mm256_sub_ps(vvy, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvy, _mm256_mul_ps(vn, ny)), v_mu), broad_mask));
                        vvz = _mm256_sub_ps(vvz, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvz, _mm256_mul_ps(vn, nz)), v_mu), broad_mask));
                        mask_acc = _mm256_or_ps(mask_acc, broad_mask);
                    } else if (is_tapered) {
                        // Quadratic tapered radius R(t) = c0 + c1*t + c2*t^2
                        float c0, c1, c2;
                        get_taper_coeffs(ci, c0, c1, c2);
                        __m256 r_t = _mm256_add_ps(_mm256_set1_ps(c0 + kHitR),
                                     _mm256_mul_ps(tc, _mm256_add_ps(_mm256_set1_ps(c1), _mm256_mul_ps(tc, _mm256_set1_ps(c2)))));
                        __m256 inv_dist = _mm256_rsqrt_ps(_mm256_max_ps(d2, eps));
                        __m256 dist = _mm256_mul_ps(d2, inv_dist);
                        __m256 pen_raw = _mm256_sub_ps(r_t, dist);
                        __m256 hit_m = _mm256_and_ps(_mm256_cmp_ps(pen_raw, zero, _CMP_GT_OQ), broad_mask);
                        if (_mm256_movemask_ps(hit_m) == 0) continue;
                        __m256 pen = _mm256_and_ps(pen_raw, hit_m);
                        __m256 nx = _mm256_mul_ps(dx, inv_dist), ny = _mm256_mul_ps(dy, inv_dist), nz = _mm256_mul_ps(dz, inv_dist);
                        push_x = _mm256_add_ps(push_x, _mm256_mul_ps(nx, pen));
                        push_y = _mm256_add_ps(push_y, _mm256_mul_ps(ny, pen));
                        push_z = _mm256_add_ps(push_z, _mm256_mul_ps(nz, pen));
                        hit_cnt = _mm256_add_ps(hit_cnt, _mm256_and_ps(one, hit_m));
                        __m256 vcx = _mm256_add_ps(c.vax, _mm256_mul_ps(c.dvx, tc));
                        __m256 vcy = _mm256_add_ps(c.vay, _mm256_mul_ps(c.dvy, tc));
                        __m256 vcz = _mm256_add_ps(c.vaz, _mm256_mul_ps(c.dvz, tc));
                        __m256 rvx = _mm256_sub_ps(vvx, vcx), rvy = _mm256_sub_ps(vvy, vcy), rvz = _mm256_sub_ps(vvz, vcz);
                        __m256 vn = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rvx, nx), _mm256_mul_ps(rvy, ny)), _mm256_mul_ps(rvz, nz));
                        vvx = _mm256_sub_ps(vvx, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvx, _mm256_mul_ps(vn, nx)), v_mu), hit_m));
                        vvy = _mm256_sub_ps(vvy, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvy, _mm256_mul_ps(vn, ny)), v_mu), hit_m));
                        vvz = _mm256_sub_ps(vvz, _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(rvz, _mm256_mul_ps(vn, nz)), v_mu), hit_m));
                        mask_acc = _mm256_or_ps(mask_acc, hit_m);
                    } else {
                        // v0.3.0_local_sdf: transform only hit lanes into bone-local 16^3 SDF grid
                        const Capsule& cap = pose.caps[ci];
                        const SdfGrid16& g = g_sdf_grids[ci];
                        alignas(32) float spx[8], spy[8], spz[8], svx[8], svy[8], svz[8], stc[8];
                        _mm256_store_ps(spx, vpx); _mm256_store_ps(spy, vpy); _mm256_store_ps(spz, vpz);
                        _mm256_store_ps(svx, vvx); _mm256_store_ps(svy, vvy); _mm256_store_ps(svz, vvz);
                        _mm256_store_ps(stc, tc);
                        alignas(32) float px_add[8] = {}, py_add[8] = {}, pz_add[8] = {}, hc_add[8] = {}, hm_out[8] = {};
                        bool any_hit = false;
                        for (int lane = 0; lane < 8; ++lane) {
                            if (!(bmb & (1 << lane))) continue;
                            Vec3 rel = {spx[lane] - cap.a.x, spy[lane] - cap.a.y, spz[lane] - cap.a.z};
                            float lx = dot3(rel, cap.ex), ly = dot3(rel, cap.ey), lz = dot3(rel, cap.ez);
                            float phi, glx, gly, glz;
                            sample_sdf_trilinear(g, lx, ly, lz, phi, glx, gly, glz);
                            float pen = kHitR - phi;
                            if (pen > 0.0f) {
                                any_hit = true;
                                Vec3 n_loc = normalize3({glx, gly, glz});
                                Vec3 n_w = cap.ex * n_loc.x + cap.ey * n_loc.y + cap.ez * n_loc.z;
                                px_add[lane] = n_w.x * pen;
                                py_add[lane] = n_w.y * pen;
                                pz_add[lane] = n_w.z * pen;
                                hc_add[lane] = 1.0f;
                                hm_out[lane] = 1.0f;
                                Vec3 vc = cap.va + (cap.vb - cap.va) * stc[lane];
                                Vec3 rv = {svx[lane] - vc.x, svy[lane] - vc.y, svz[lane] - vc.z};
                                float vn = dot3(rv, n_w);
                                svx[lane] -= (rv.x - vn * n_w.x) * kMuT;
                                svy[lane] -= (rv.y - vn * n_w.y) * kMuT;
                                svz[lane] -= (rv.z - vn * n_w.z) * kMuT;
                            }
                        }
                        if (any_hit) {
                            push_x = _mm256_add_ps(push_x, _mm256_load_ps(px_add));
                            push_y = _mm256_add_ps(push_y, _mm256_load_ps(py_add));
                            push_z = _mm256_add_ps(push_z, _mm256_load_ps(pz_add));
                            hit_cnt = _mm256_add_ps(hit_cnt, _mm256_load_ps(hc_add));
                            vvx = _mm256_load_ps(svx); vvy = _mm256_load_ps(svy); vvz = _mm256_load_ps(svz);
                            mask_acc = _mm256_or_ps(mask_acc, _mm256_cmp_ps(_mm256_load_ps(hm_out), zero, _CMP_GT_OQ));
                        }
                    }
                }

                int mb = _mm256_movemask_ps(mask_acc);
                if (mb != 0) {
                    tier_dirty[ti] = true;
                    __m256 pinch_mask = _mm256_cmp_ps(hit_cnt, one, _CMP_GT_OQ);
                    if (_mm256_movemask_ps(pinch_mask) != 0) {
                        __m256 rx = _mm256_sub_ps(vpx, rootx), rz = _mm256_sub_ps(vpz, rootz);
                        __m256 rinv = _mm256_rsqrt_ps(_mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(rx, rx), _mm256_mul_ps(rz, rz)), eps));
                        push_x = _mm256_add_ps(push_x, _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rx, rinv), pinch_bias), pinch_mask));
                        push_z = _mm256_add_ps(push_z, _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rz, rinv), pinch_bias), pinch_mask));
                    }
                    _mm256_storeu_ps(&px[off], _mm256_add_ps(vpx, push_x));
                    _mm256_storeu_ps(&py[off], _mm256_add_ps(vpy, push_y));
                    _mm256_storeu_ps(&pz[off], _mm256_add_ps(vpz, push_z));
                    _mm256_storeu_ps(&vx[off], vvx);
                    _mm256_storeu_ps(&vy[off], vvy);
                    _mm256_storeu_ps(&vz[off], vvz);
                    for (int c = 0; c < 8; ++c) if (mb & (1 << c)) contact_flag[off + c] = 1;
                }
            }

            // Circumferential midpoint check vs thighs (1, 2)
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                int tbase = base + kSkirtBase + ti * kSkirtCols;
                for (int c = 0; c < kSkirtCols; ++c) {
                    int i0 = tbase + c, i1 = tbase + ((c + 1) % kSkirtCols);
                    Vec3 mid = {0.5f*(px[i0]+px[i1]), 0.5f*(py[i0]+py[i1]), 0.5f*(pz[i0]+pz[i1])};
                    Vec3 pm = {0.0f, 0.0f, 0.0f};
                    int mh = 0;
                    for (int ci = 1; ci <= 2; ++ci) {
                        const Capsule& cap = pose.caps[ci];
                        Vec3 ab = cap.b - cap.a;
                        float tc = std::clamp(dot3(mid - cap.a, ab) / std::max(1e-8f, dot3(ab, ab)), 0.0f, 1.0f);
                        Vec3 d = mid - (cap.a + ab * tc);
                        float rs = cap.r_broad + kHitR;
                        if (dot3(d, d) < rs * rs) {
                            if (is_sdf) {
                                Vec3 rel = mid - cap.a;
                                float phi, gx, gy, gz;
                                sample_sdf_trilinear(g_sdf_grids[ci], dot3(rel, cap.ex), dot3(rel, cap.ey), dot3(rel, cap.ez), phi, gx, gy, gz);
                                float pen = kHitR - phi;
                                if (pen > 0.0f) {
                                    Vec3 nl = normalize3({gx, gy, gz});
                                    pm = pm + (cap.ex*nl.x + cap.ey*nl.y + cap.ez*nl.z) * pen;
                                    ++mh;
                                }
                            } else {
                                float r_eval = cap.r_broad + kHitR;
                                if (is_tapered) {
                                    float c0, c1, c2; get_taper_coeffs(ci, c0, c1, c2);
                                    r_eval = c0 + c1*tc + c2*tc*tc + kHitR;
                                }
                                float dist = std::max(1e-6f, len3(d));
                                float pen = r_eval - dist;
                                if (pen > 0.0f) { pm = pm + d * (pen / dist); ++mh; }
                            }
                        }
                    }
                    if (mh > 0) {
                        px[i0] += pm.x; py[i0] += pm.y; pz[i0] += pm.z;
                        px[i1] += pm.x; py[i1] += pm.y; pz[i1] += pm.z;
                        contact_flag[i0] = 1; contact_flag[i1] = 1;
                        tier_dirty[ti] = true;
                    }
                }
            }

            // v0.3.1 fix1: conditional 1-pass narrow-phase final node projection ONLY on dirty tiers
            if (is_v031) {
                for (int ti = 0; ti < kSkirtTiers; ++ti) {
                    ++finish_total;
                    if (!tier_dirty[ti]) continue;
                    ++finish_fired;
                    int off = base + kSkirtBase + ti * kSkirtCols;
                    const int* c_list = (ti == 0) ? tier0_caps : ((ti == 1) ? tier1_caps : tier2_caps);
                    const int c_count = (ti == 0) ? 3 : ((ti == 1) ? 5 : 4);

                    for (int lane = 0; lane < 8; ++lane) {
                        int idx = off + lane;
                        Vec3 p = {px[idx], py[idx], pz[idx]};
                        Vec3 push = {0.0f, 0.0f, 0.0f};
                        int hits = 0;
                        for (int k = 0; k < c_count; ++k) {
                            int ci = c_list[k];
                            const Capsule& cap = pose.caps[ci];
                            Vec3 ab = cap.b - cap.a;
                            float tc = std::clamp(dot3(p - cap.a, ab) / std::max(1e-8f, dot3(ab, ab)), 0.0f, 1.0f);
                            Vec3 d = p - (cap.a + ab * tc);
                            float rs = cap.r_broad + kHitR;
                            if (dot3(d, d) >= rs * rs) continue;

                            if (is_tapered) {
                                float c0, c1, c2; get_taper_coeffs(ci, c0, c1, c2);
                                float r_eval = c0 + c1*tc + c2*tc*tc + kHitR;
                                float dist = std::max(1e-6f, len3(d));
                                float pen = r_eval - dist;
                                if (pen > 0.0f) { push = push + d * (pen / dist); ++hits; }
                            } else {
                                Vec3 rel = p - cap.a;
                                float phi, glx, gly, glz;
                                sample_sdf_trilinear(g_sdf_grids[ci], dot3(rel, cap.ex), dot3(rel, cap.ey), dot3(rel, cap.ez), phi, glx, gly, glz);
                                float pen = kHitR - phi;
                                if (pen > 0.0f) {
                                    Vec3 nl = normalize3({glx, gly, glz});
                                    Vec3 nw = cap.ex * nl.x + cap.ey * nl.y + cap.ez * nl.z;
                                    push = push + nw * pen;
                                    ++hits;
                                }
                            }
                        }
                        if (hits > 0) {
                            if (hits >= 2) {
                                float rx = p.x - pose.root.x, rz = p.z - pose.root.z;
                                float rl = std::max(1e-4f, std::sqrt(rx*rx + rz*rz));
                                push.x += (rx / rl) * 0.024f;
                                push.z += (rz / rl) * 0.024f;
                            }
                            px[idx] += push.x; py[idx] += push.y; pz[idx] += push.z;
                            contact_flag[idx] = 1;
                        }
                    }
                }
            }
        }

        g_volatile_sink = g_volatile_sink + (px[0] + py[kTotalNodes - 1] + pz[kTotalNodes / 2]);
        auto t1 = std::chrono::steady_clock::now();
        step_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        // Diagnostics against analytic GROUND-TRUTH surface (identical for all 3 modes!)
        float step_e = 0.0f;
        for (int32_t a = 0; a < kNumAvatars; ++a) {
            int32_t base = a * kNodesPerAvatar;
            const AvatarPose& pose = poses[a];
            for (int i = 0; i < kNodesPerAvatar; ++i) {
                int idx = base + i;
                if (!std::isfinite(px[idx]) || !std::isfinite(py[idx]) || !std::isfinite(pz[idx]) ||
                    !std::isfinite(vx[idx]) || !std::isfinite(vy[idx]) || !std::isfinite(vz[idx])) ++nan_inf;
                step_e += 0.5f * node_mass * (vx[idx]*vx[idx] + vy[idx]*vy[idx] + vz[idx]*vz[idx]);
            }
            for (int i = kSkirtBase; i < kSkirtBase + 24; ++i) {
                int idx = base + i;
                Vec3 p = {px[idx], py[idx], pz[idx]};
                float min_phi = 1e9f;
                for (int ci = 0; ci < kCapsulesPerAvatar; ++ci) {
                    float phi = eval_gt_world_phi(ci, p, pose.caps[ci]);
                    min_phi = std::min(min_phi, phi);
                    if (phi < 0.0f) max_pen_node = std::max(max_pen_node, -phi);
                }
                if (contact_flag[idx] && min_phi > 0.0f) {
                    gap_sum += static_cast<double>(min_phi);
                    ++gap_cnt;
                }
            }
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                int tbase = base + kSkirtBase + ti * kSkirtCols;
                for (int c = 0; c < kSkirtCols; ++c) {
                    int i0 = tbase + c, i1 = tbase + ((c + 1) % kSkirtCols);
                    Vec3 mid = {0.5f*(px[i0]+px[i1]), 0.5f*(py[i0]+py[i1]), 0.5f*(pz[i0]+pz[i1])};
                    for (int ci = 1; ci <= 2; ++ci) {
                        float phi = eval_gt_world_phi(ci, mid, pose.caps[ci]);
                        if (phi < 0.0f) max_pen_mid = std::max(max_pen_mid, -phi);
                    }
                }
            }
        }
        peak_energy = std::max(peak_energy, step_e);
    }

    std::sort(step_us.begin(), step_us.end());
    double avg = std::accumulate(step_us.begin(), step_us.end(), 0.0) / static_cast<double>(step_us.size());
    double p95 = step_us[static_cast<size_t>(std::floor(0.95 * (step_us.size() - 1)))];

    SimResult r;
    r.mode = (mode == Mode::V022_CAPSULE)         ? "v0.2.2_tier1_pelvis_cond_finish" :
             (mode == Mode::V030_TAPERED)         ? "v0.3.0_tapered" :
             (mode == Mode::V030_LOCAL_SDF)       ? "v0.3.0_local_sdf" :
             (mode == Mode::V031_TAPERED_FINISH)  ? "v0.3.1_tapered_cond_finish" :
                                                    "v0.3.1_local_sdf_cond_finish";
    r.avg_us = avg;
    r.p95_us = p95;
    r.budget_pct = (avg / 16666.6667) * 100.0;
    r.broad_skip_pct = 100.0 * static_cast<double>(broad_skips) / static_cast<double>(std::max<int64_t>(1, broad_tests));
    r.narrow_exec_pct = 100.0 - r.broad_skip_pct;
    r.finish_fire_pct = (finish_total > 0) ? (100.0 * static_cast<double>(finish_fired) / static_cast<double>(finish_total)) : 0.0;
    r.nan_inf = nan_inf;
    r.max_pen_node_mm = max_pen_node * 1000.0f;
    r.max_pen_mid_mm = max_pen_mid * 1000.0f;
    r.mean_gap_err_mm = (gap_cnt > 0) ? (1000.0 * gap_sum / static_cast<double>(gap_cnt)) : 0.0;
    r.peak_energy_j = peak_energy;
    r.checksum = g_volatile_sink;
    return r;
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(4);
    auto b0 = std::chrono::steady_clock::now();
    bake_sdf_grids();
    auto b1 = std::chrono::steady_clock::now();
    std::cout << "SDF_BAKE_MS=" << std::chrono::duration<double, std::milli>(b1 - b0).count()
              << " GRID_BYTES=" << sizeof(g_sdf_grids) << "\n";

    SimResult r1 = run_sim(Mode::V022_CAPSULE, kBenchSteps);
    SimResult r2 = run_sim(Mode::V030_TAPERED, kBenchSteps);
    SimResult r3 = run_sim(Mode::V030_LOCAL_SDF, kBenchSteps);
    SimResult r4 = run_sim(Mode::V031_TAPERED_FINISH, kBenchSteps);
    SimResult r5 = run_sim(Mode::V031_LOCAL_SDF_FINISH, kBenchSteps);

    auto emit = [&](const SimResult& r) {
        std::cout << "RESULT mode=" << r.mode
                  << " avg_us=" << r.avg_us
                  << " p95_us=" << r.p95_us
                  << " delta_v022_us=" << (r.avg_us - r1.avg_us)
                  << " budget_pct=" << r.budget_pct
                  << " broad_skip_pct=" << r.broad_skip_pct
                  << " narrow_exec_pct=" << r.narrow_exec_pct
                  << " finish_fire_pct=" << r.finish_fire_pct
                  << " nan_inf=" << r.nan_inf
                  << " gt_max_pen_node_mm=" << r.max_pen_node_mm
                  << " gt_max_pen_mid_mm=" << r.max_pen_mid_mm
                  << " gt_mean_gap_err_mm=" << r.mean_gap_err_mm
                  << " peak_energy_j=" << r.peak_energy_j
                  << " sink=" << r.checksum << "\n";
    };
    emit(r1);
    emit(r2);
    emit(r3);
    emit(r4);
    emit(r5);
    return 0;
}
