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
constexpr int32_t kSkirtBase = 6; // nodes 6..29 (24 nodes)
constexpr int32_t kBenchSteps = 2000;
constexpr float kDt = 0.0166666667f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kBpm = 132.0f;
constexpr float kBeatHz = kBpm / 60.0f; // 2.2 Hz

volatile float g_volatile_sink = 0.0f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot3(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline float len3(const Vec3& a) { return std::sqrt(dot3(a, a)); }

struct Capsule {
    Vec3 a, b;
    Vec3 va, vb;
    float r = 0.06f;
};

struct PrecompCapsule {
    __m256 ax, ay, az;
    __m256 abx, aby, abz;
    __m256 inv_ab;
    __m256 r_sum, r_sum2;
    __m256 vax, vay, vaz;
    __m256 dvx, dvy, dvz; // vb - va
};

struct AvatarPose {
    Vec3 root;
    float yaw = 0.0f;
    std::array<Capsule, kCapsulesPerAvatar> caps;
    Vec3 prev_a[kCapsulesPerAvatar];
    Vec3 prev_b[kCapsulesPerAvatar];
};

inline Vec3 rotY(const Vec3& v, float yaw) {
    float c = std::cos(yaw);
    float s = std::sin(yaw);
    return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
}

void compute_avatar_pose(int32_t avatar_idx, float t, float dt, bool init_prev, AvatarPose& pose) {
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
    float l_hip_pitch = 0.0f, r_hip_pitch = 0.0f;
    float l_hip_roll = 0.0f, r_hip_roll = 0.0f;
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

    Vec3 pA = pose.root + rotY({0.0f, -0.02f, 0.0f}, yaw);
    Vec3 pB = pose.root + rotY({0.0f,  0.14f, 0.0f}, yaw);

    auto make_leg = [&](float side, float pitch, float roll, float knee_bend, Capsule& thigh, Capsule& shin) {
        Vec3 hip = pose.root + rotY({side * 0.095f, -0.02f, 0.0f}, yaw);
        float L_thigh = 0.41f;
        float L_shin = 0.40f;
        Vec3 t_dir_local = {std::sin(roll), -std::cos(pitch) * std::cos(roll), std::sin(pitch) * std::cos(roll)};
        Vec3 knee = hip + rotY(t_dir_local * L_thigh, yaw);
        float s_pitch = pitch - knee_bend;
        Vec3 s_dir_local = {std::sin(roll * 0.4f), -std::cos(s_pitch) * std::cos(roll * 0.4f), std::sin(s_pitch) * std::cos(roll * 0.4f)};
        Vec3 ankle = knee + rotY(s_dir_local * L_shin, yaw);
        thigh.a = hip; thigh.b = knee; thigh.r = 0.088f;
        shin.a = knee; shin.b = ankle; shin.r = 0.062f;
    };

    pose.caps[0].a = pA; pose.caps[0].b = pB; pose.caps[0].r = 0.132f;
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

enum class Mode { V010, V020, V021, V022 };

struct SimResult {
    std::string mode;
    double avg_us = 0.0;
    double p95_us = 0.0;
    double budget_pct = 0.0;
    double skip_rate_pct = 0.0;
    double cond_finish_fire_pct = 0.0;
    int64_t nan_inf_count = 0;
    float max_pen_node_mm = 0.0f;
    float max_pen_midpoint_mm = 0.0f;
    double contact_rate_pct = 0.0;
    float peak_energy_j = 0.0f;
    float checksum = 0.0f;
};

// v0.2.0 unoptimized AVX2 capsule kernel (no early-out, no precomp)
inline void resolve_capsule_v020(
    __m256& px, __m256& py, __m256& pz,
    __m256& vx, __m256& vy, __m256& vz,
    const Capsule& cap, float hit_radius, float mu_t,
    __m256& out_contact_mask)
{
    const __m256 ax = _mm256_set1_ps(cap.a.x);
    const __m256 ay = _mm256_set1_ps(cap.a.y);
    const __m256 az = _mm256_set1_ps(cap.a.z);
    const __m256 abx = _mm256_set1_ps(cap.b.x - cap.a.x);
    const __m256 aby = _mm256_set1_ps(cap.b.y - cap.a.y);
    const __m256 abz = _mm256_set1_ps(cap.b.z - cap.a.z);
    const __m256 inv_ab = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_set1_ps(std::max(1e-8f, dot3(cap.b - cap.a, cap.b - cap.a))));
    const __m256 r_sum = _mm256_set1_ps(cap.r + hit_radius);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 eps = _mm256_set1_ps(1e-6f);

    __m256 apx = _mm256_sub_ps(px, ax);
    __m256 apy = _mm256_sub_ps(py, ay);
    __m256 apz = _mm256_sub_ps(pz, az);
    __m256 num = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(apx, abx), _mm256_mul_ps(apy, aby)), _mm256_mul_ps(apz, abz));
    __m256 t = _mm256_max_ps(zero, _mm256_min_ps(one, _mm256_mul_ps(num, inv_ab)));

    __m256 dx = _mm256_sub_ps(px, _mm256_add_ps(ax, _mm256_mul_ps(abx, t)));
    __m256 dy = _mm256_sub_ps(py, _mm256_add_ps(ay, _mm256_mul_ps(aby, t)));
    __m256 dz = _mm256_sub_ps(pz, _mm256_add_ps(az, _mm256_mul_ps(abz, t)));
    __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
    __m256 dist = _mm256_sqrt_ps(_mm256_max_ps(d2, eps));
    __m256 pen = _mm256_sub_ps(r_sum, dist);
    __m256 mask = _mm256_cmp_ps(pen, zero, _CMP_GT_OQ);
    __m256 inv_dist = _mm256_div_ps(one, dist);
    __m256 nx = _mm256_mul_ps(dx, inv_dist);
    __m256 ny = _mm256_mul_ps(dy, inv_dist);
    __m256 nz = _mm256_mul_ps(dz, inv_dist);
    __m256 push = _mm256_and_ps(pen, mask);
    px = _mm256_add_ps(px, _mm256_mul_ps(nx, push));
    py = _mm256_add_ps(py, _mm256_mul_ps(ny, push));
    pz = _mm256_add_ps(pz, _mm256_mul_ps(nz, push));

    __m256 vcx = _mm256_add_ps(_mm256_set1_ps(cap.va.x), _mm256_mul_ps(_mm256_set1_ps(cap.vb.x - cap.va.x), t));
    __m256 vcy = _mm256_add_ps(_mm256_set1_ps(cap.va.y), _mm256_mul_ps(_mm256_set1_ps(cap.vb.y - cap.va.y), t));
    __m256 vcz = _mm256_add_ps(_mm256_set1_ps(cap.va.z), _mm256_mul_ps(_mm256_set1_ps(cap.vb.z - cap.va.z), t));
    __m256 rvx = _mm256_sub_ps(vx, vcx);
    __m256 rvy = _mm256_sub_ps(vy, vcy);
    __m256 rvz = _mm256_sub_ps(vz, vcz);
    __m256 vn = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rvx, nx), _mm256_mul_ps(rvy, ny)), _mm256_mul_ps(rvz, nz));
    __m256 vtx = _mm256_sub_ps(rvx, _mm256_mul_ps(vn, nx));
    __m256 vty = _mm256_sub_ps(rvy, _mm256_mul_ps(vn, ny));
    __m256 vtz = _mm256_sub_ps(rvz, _mm256_mul_ps(vn, nz));
    const __m256 mu = _mm256_set1_ps(mu_t);
    vx = _mm256_sub_ps(vx, _mm256_and_ps(_mm256_mul_ps(vtx, mu), mask));
    vy = _mm256_sub_ps(vy, _mm256_and_ps(_mm256_mul_ps(vty, mu), mask));
    vz = _mm256_sub_ps(vz, _mm256_and_ps(_mm256_mul_ps(vtz, mu), mask));

    out_contact_mask = _mm256_or_ps(out_contact_mask, mask);
}

// v0.2.1 folded AVX2 capsule kernel: opt1 precomp + opt2 movemask early-out + opt4 push sum accumulation
inline bool resolve_capsule_v021(
    const __m256& px, const __m256& py, const __m256& pz,
    __m256& vx, __m256& vy, __m256& vz,
    const PrecompCapsule& c, __m256 mu,
    __m256& push_sum_x, __m256& push_sum_y, __m256& push_sum_z,
    __m256& hit_count, __m256& out_contact_mask)
{
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 eps = _mm256_set1_ps(1e-6f);

    __m256 apx = _mm256_sub_ps(px, c.ax);
    __m256 apy = _mm256_sub_ps(py, c.ay);
    __m256 apz = _mm256_sub_ps(pz, c.az);
    __m256 num = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(apx, c.abx), _mm256_mul_ps(apy, c.aby)), _mm256_mul_ps(apz, c.abz));
    __m256 t = _mm256_max_ps(zero, _mm256_min_ps(one, _mm256_mul_ps(num, c.inv_ab)));

    __m256 dx = _mm256_sub_ps(px, _mm256_add_ps(c.ax, _mm256_mul_ps(c.abx, t)));
    __m256 dy = _mm256_sub_ps(py, _mm256_add_ps(c.ay, _mm256_mul_ps(c.aby, t)));
    __m256 dz = _mm256_sub_ps(pz, _mm256_add_ps(c.az, _mm256_mul_ps(c.abz, t)));
    __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));

    // opt2: early-out before sqrt / rsqrt / friction decomposition if all 8 lanes miss
    __m256 mask = _mm256_cmp_ps(d2, c.r_sum2, _CMP_LT_OQ);
    if (_mm256_movemask_ps(mask) == 0) {
        return true; // skipped
    }

    __m256 inv_dist = _mm256_rsqrt_ps(_mm256_max_ps(d2, eps));
    __m256 dist = _mm256_mul_ps(d2, inv_dist);
    __m256 pen = _mm256_and_ps(_mm256_sub_ps(c.r_sum, dist), mask);
    __m256 nx = _mm256_mul_ps(dx, inv_dist);
    __m256 ny = _mm256_mul_ps(dy, inv_dist);
    __m256 nz = _mm256_mul_ps(dz, inv_dist);

    push_sum_x = _mm256_add_ps(push_sum_x, _mm256_mul_ps(nx, pen));
    push_sum_y = _mm256_add_ps(push_sum_y, _mm256_mul_ps(ny, pen));
    push_sum_z = _mm256_add_ps(push_sum_z, _mm256_mul_ps(nz, pen));
    hit_count = _mm256_add_ps(hit_count, _mm256_and_ps(one, mask));

    // Tangential friction wrap (only executed when at least 1 lane hits)
    __m256 vcx = _mm256_add_ps(c.vax, _mm256_mul_ps(c.dvx, t));
    __m256 vcy = _mm256_add_ps(c.vay, _mm256_mul_ps(c.dvy, t));
    __m256 vcz = _mm256_add_ps(c.vaz, _mm256_mul_ps(c.dvz, t));
    __m256 rvx = _mm256_sub_ps(vx, vcx);
    __m256 rvy = _mm256_sub_ps(vy, vcy);
    __m256 rvz = _mm256_sub_ps(vz, vcz);
    __m256 vn = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rvx, nx), _mm256_mul_ps(rvy, ny)), _mm256_mul_ps(rvz, nz));
    __m256 vtx = _mm256_sub_ps(rvx, _mm256_mul_ps(vn, nx));
    __m256 vty = _mm256_sub_ps(rvy, _mm256_mul_ps(vn, ny));
    __m256 vtz = _mm256_sub_ps(rvz, _mm256_mul_ps(vn, nz));
    vx = _mm256_sub_ps(vx, _mm256_and_ps(_mm256_mul_ps(vtx, mu), mask));
    vy = _mm256_sub_ps(vy, _mm256_and_ps(_mm256_mul_ps(vty, mu), mask));
    vz = _mm256_sub_ps(vz, _mm256_and_ps(_mm256_mul_ps(vtz, mu), mask));

    out_contact_mask = _mm256_or_ps(out_contact_mask, mask);
    return false;
}

inline float eval_capsule_penetration(const Vec3& p, const Capsule& cap, float hit_radius) {
    Vec3 ab = cap.b - cap.a;
    float ab2 = std::max(1e-8f, dot3(ab, ab));
    float t = std::clamp(dot3(p - cap.a, ab) / ab2, 0.0f, 1.0f);
    Vec3 c = cap.a + ab * t;
    float d = len3(p - c);
    return std::max(0.0f, (cap.r + hit_radius) - d);
}

SimResult run_sim(Mode mode, int32_t steps) {
    alignas(32) std::vector<float> px(kTotalNodes), py(kTotalNodes), pz(kTotalNodes);
    alignas(32) std::vector<float> vx(kTotalNodes, 0.0f), vy(kTotalNodes, 0.0f), vz(kTotalNodes, 0.0f);
    alignas(32) std::vector<uint8_t> contact_flag(kTotalNodes, 0);
    std::vector<AvatarPose> poses(kNumAvatars);

    for (int32_t a = 0; a < kNumAvatars; ++a) {
        compute_avatar_pose(a, 0.0f, kDt, true, poses[a]);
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

    std::vector<double> step_us;
    step_us.reserve(steps);
    int64_t nan_inf = 0;
    float max_pen_node = 0.0f;
    float max_pen_mid = 0.0f;
    int64_t contact_node_steps = 0;
    int64_t total_skirt_node_steps = 0;
    int64_t movemask_tests = 0;
    int64_t movemask_skips = 0;
    int64_t cond_tiers_total = 0;
    int64_t cond_tiers_fired = 0;
    float peak_energy = 0.0f;

    const float hit_r = 0.018f;
    const float mu_t = 0.55f;
    const __m256 v_mu = _mm256_set1_ps(mu_t);
    const float grav = -9.81f;
    const float damp = 0.965f;
    const float k_anchor_vert = 0.42f;
    const float k_ring = (mode == Mode::V010) ? 0.18f : 0.48f;
    const float node_mass = 0.025f;

    // Static capsule filter lists (opt3)
    const int tier0_caps[3] = {0, 1, 2};     // upper skirt: pelvis + L/R thighs
    const int tier12_caps[4] = {1, 2, 3, 4}; // v0.2.1 mid/lower skirt: L/R thighs + L/R shins
    const int tier1_v022_caps[5] = {0, 1, 2, 3, 4}; // v0.2.2 fix1: mid skirt with pelvis restored

    PrecompCapsule pcaps[kCapsulesPerAvatar];

    for (int32_t step = 0; step < steps; ++step) {
        float t = static_cast<float>(step) * kDt;
        auto t0 = std::chrono::steady_clock::now();

        for (int32_t a = 0; a < kNumAvatars; ++a) {
            compute_avatar_pose(a, t, kDt, false, poses[a]);
            const AvatarPose& pose = poses[a];
            int32_t base = a * kNodesPerAvatar;

            // 1. Explicit velocity update + integrate positions
            for (int i = 0; i < kNodesPerAvatar; ++i) {
                int idx = base + i;
                vy[idx] += grav * kDt;
                vx[idx] *= damp;
                vy[idx] *= damp;
                vz[idx] *= damp;
                px[idx] += vx[idx] * kDt;
                py[idx] += vy[idx] * kDt;
                pz[idx] += vz[idx] * kDt;
                contact_flag[idx] = 0;
            }

            // 2. Structural constraints (bust, skirt vertical, ribbons, tail)
            for (int s = 0; s < 2; ++s) {
                float side = (s == 0) ? 1.0f : -1.0f;
                Vec3 anchor = pose.root + rotY({side * 0.085f, 0.34f, 0.085f}, pose.yaw);
                for (int k = 0; k < 3; ++k) {
                    int idx = base + s * 3 + k;
                    Vec3 target = (k == 0) ? anchor : Vec3{px[idx - 1], py[idx - 1] - 0.014f, pz[idx - 1] + 0.042f};
                    Vec3 d = target - Vec3{px[idx], py[idx], pz[idx]};
                    px[idx] += d.x * 0.55f; py[idx] += d.y * 0.55f; pz[idx] += d.z * 0.55f;
                    vx[idx] += d.x * 2.5f;  vy[idx] += d.y * 2.5f;  vz[idx] += d.z * 2.5f;
                }
            }
            for (int c = 0; c < kSkirtCols; ++c) {
                float ang = 2.0f * kPi * static_cast<float>(c) / static_cast<float>(kSkirtCols);
                Vec3 waist_anchor = pose.root + rotY({0.175f * std::sin(ang), 0.06f, 0.175f * std::cos(ang)}, pose.yaw);
                int idx0 = base + kSkirtBase + c;
                Vec3 d0 = waist_anchor - Vec3{px[idx0], py[idx0], pz[idx0]};
                px[idx0] += d0.x * 0.85f; py[idx0] += d0.y * 0.85f; pz[idx0] += d0.z * 0.85f;
                vx[idx0] += d0.x * 3.0f;  vy[idx0] += d0.y * 3.0f;  vz[idx0] += d0.z * 3.0f;
                for (int ti = 1; ti < kSkirtTiers; ++ti) {
                    int p_idx = base + kSkirtBase + (ti - 1) * kSkirtCols + c;
                    int c_idx = base + kSkirtBase + ti * kSkirtCols + c;
                    Vec3 dir = {px[c_idx] - px[p_idx], py[c_idx] - py[p_idx], pz[c_idx] - pz[p_idx]};
                    float d = std::max(1e-6f, len3(dir));
                    float corr = (d - 0.195f) / d;
                    px[c_idx] -= dir.x * corr * 0.82f;
                    py[c_idx] -= dir.y * corr * 0.82f;
                    pz[c_idx] -= dir.z * corr * 0.82f;
                    vx[c_idx] -= dir.x * corr * k_anchor_vert;
                    vy[c_idx] -= dir.y * corr * k_anchor_vert;
                    vz[c_idx] -= dir.z * corr * k_anchor_vert;
                }
            }
            for (int r = 0; r < 2; ++r) {
                float side = (r == 0) ? 1.0f : -1.0f;
                Vec3 anch = pose.root + rotY({side * 0.14f, 0.05f, -0.16f}, pose.yaw);
                int i0 = base + 30 + r * 2, i1 = i0 + 1;
                px[i0] += (anch.x - px[i0]) * 0.7f; py[i0] += (anch.y - py[i0]) * 0.7f; pz[i0] += (anch.z - pz[i0]) * 0.7f;
                Vec3 d = {px[i1] - px[i0], py[i1] - py[i0], pz[i1] - pz[i0]};
                float L = std::max(1e-6f, len3(d));
                float c = (L - 0.125f) / L;
                px[i1] -= d.x * c * 0.75f; py[i1] -= d.y * c * 0.75f; pz[i1] -= d.z * c * 0.75f;
            }
            {
                Vec3 anch = pose.root + rotY({0.0f, -0.02f, -0.18f}, pose.yaw);
                int i0 = base + 34;
                px[i0] += (anch.x - px[i0]) * 0.8f; py[i0] += (anch.y - py[i0]) * 0.8f; pz[i0] += (anch.z - pz[i0]) * 0.8f;
                for (int k = 1; k < 6; ++k) {
                    int ip = base + 34 + k - 1, ic = base + 34 + k;
                    Vec3 d = {px[ic] - px[ip], py[ic] - py[ip], pz[ic] - pz[ip]};
                    float L = std::max(1e-6f, len3(d));
                    float c = (L - 0.107f) / L;
                    px[ic] -= d.x * c * 0.8f; py[ic] -= d.y * c * 0.8f; pz[ic] -= d.z * c * 0.8f;
                }
            }

            // 3. Circumferential ring constraints
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                float rad = 0.175f + 0.075f * ti;
                float rest = 2.0f * rad * std::sin(kPi / static_cast<float>(kSkirtCols));
                int tbase = base + kSkirtBase + ti * kSkirtCols;
                for (int c = 0; c < kSkirtCols; ++c) {
                    int i0 = tbase + c, i1 = tbase + ((c + 1) % kSkirtCols);
                    Vec3 d = {px[i1] - px[i0], py[i1] - py[i0], pz[i1] - pz[i0]};
                    float L = std::max(1e-6f, len3(d));
                    float corr = (L - rest) / L * 0.5f * k_ring;
                    px[i0] += d.x * corr; py[i0] += d.y * corr; pz[i0] += d.z * corr;
                    px[i1] -= d.x * corr; py[i1] -= d.y * corr; pz[i1] -= d.z * corr;
                }
            }

            // 4. Collision response
            if (mode == Mode::V010) {
                Vec3 s_centers[2] = {(pose.caps[0].a + pose.caps[0].b) * 0.5f, (pose.caps[1].a + pose.caps[1].b) * 0.5f};
                float s_r[2] = {0.132f, 0.095f};
                for (int i = kSkirtBase; i < kSkirtBase + 24; ++i) {
                    int idx = base + i;
                    Vec3 p = {px[idx], py[idx], pz[idx]};
                    for (int s = 0; s < 2; ++s) {
                        Vec3 d = p - s_centers[s];
                        float dist = std::max(1e-6f, len3(d));
                        float pen = (s_r[s] + hit_r) - dist;
                        if (pen > 0.0f) {
                            p = p + d * (pen / dist);
                            contact_flag[idx] = 1;
                        }
                    }
                    px[idx] = p.x; py[idx] = p.y; pz[idx] = p.z;
                }
            } else if (mode == Mode::V020) {
                for (int ti = 0; ti < kSkirtTiers; ++ti) {
                    int off = base + kSkirtBase + ti * kSkirtCols;
                    __m256 vpx = _mm256_loadu_ps(&px[off]);
                    __m256 vpy = _mm256_loadu_ps(&py[off]);
                    __m256 vpz = _mm256_loadu_ps(&pz[off]);
                    __m256 vvx = _mm256_loadu_ps(&vx[off]);
                    __m256 vvy = _mm256_loadu_ps(&vy[off]);
                    __m256 vvz = _mm256_loadu_ps(&vz[off]);
                    __m256 mask_acc = _mm256_setzero_ps();
                    for (int ci = 0; ci < kCapsulesPerAvatar; ++ci) {
                        resolve_capsule_v020(vpx, vpy, vpz, vvx, vvy, vvz, pose.caps[ci], hit_r, mu_t, mask_acc);
                    }
                    _mm256_storeu_ps(&px[off], vpx);
                    _mm256_storeu_ps(&py[off], vpy);
                    _mm256_storeu_ps(&pz[off], vpz);
                    _mm256_storeu_ps(&vx[off], vvx);
                    _mm256_storeu_ps(&vy[off], vvy);
                    _mm256_storeu_ps(&vz[off], vvz);
                    int mb = _mm256_movemask_ps(mask_acc);
                    for (int c = 0; c < 8; ++c) if (mb & (1 << c)) contact_flag[off + c] = 1;
                }
                // Midpoint check vs thighs (1, 2)
                for (int ti = 0; ti < kSkirtTiers; ++ti) {
                    int tbase = base + kSkirtBase + ti * kSkirtCols;
                    for (int c = 0; c < kSkirtCols; ++c) {
                        int i0 = tbase + c, i1 = tbase + ((c + 1) % kSkirtCols);
                        Vec3 mid = {0.5f * (px[i0] + px[i1]), 0.5f * (py[i0] + py[i1]), 0.5f * (pz[i0] + pz[i1])};
                        for (int ci = 1; ci <= 2; ++ci) {
                            const Capsule& cap = pose.caps[ci];
                            Vec3 ab = cap.b - cap.a;
                            float tc = std::clamp(dot3(mid - cap.a, ab) / std::max(1e-8f, dot3(ab, ab)), 0.0f, 1.0f);
                            Vec3 d = mid - (cap.a + ab * tc);
                            float dist = std::max(1e-6f, len3(d));
                            float pen = (cap.r + hit_r) - dist;
                            if (pen > 0.0f) {
                                Vec3 push = d * (pen / dist);
                                px[i0] += push.x; py[i0] += push.y; pz[i0] += push.z;
                                px[i1] += push.x; py[i1] += push.y; pz[i1] += push.z;
                                mid = mid + push;
                                contact_flag[i0] = 1; contact_flag[i1] = 1;
                            }
                        }
                    }
                }
                // 2-pass exact projection
                for (int iter = 0; iter < 2; ++iter) {
                    for (int i = kSkirtBase; i < kSkirtBase + 24; ++i) {
                        int idx = base + i;
                        Vec3 p = {px[idx], py[idx], pz[idx]};
                        for (int ci = 0; ci < kCapsulesPerAvatar; ++ci) {
                            const Capsule& cap = pose.caps[ci];
                            Vec3 ab = cap.b - cap.a;
                            float tc = std::clamp(dot3(p - cap.a, ab) / std::max(1e-8f, dot3(ab, ab)), 0.0f, 1.0f);
                            Vec3 d = p - (cap.a + ab * tc);
                            float dist = std::max(1e-6f, len3(d));
                            float pen = (cap.r + hit_r) - dist;
                            if (pen > 0.0f) { p = p + d * (pen / dist); contact_flag[idx] = 1; }
                        }
                        px[idx] = p.x; py[idx] = p.y; pz[idx] = p.z;
                    }
                }
            } else {
                // v0.2.1: opt1 precomp constants outside node loop
                for (int ci = 0; ci < kCapsulesPerAvatar; ++ci) {
                    const Capsule& cap = pose.caps[ci];
                    Vec3 ab = cap.b - cap.a;
                    float inv_ab = 1.0f / std::max(1e-8f, dot3(ab, ab));
                    float rs = cap.r + hit_r;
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
                }

                // opt2 + opt3 + opt4: static part filter + movemask early-out + 1-pass summed push with pinch escape
                const __m256 rootx = _mm256_set1_ps(pose.root.x);
                const __m256 rootz = _mm256_set1_ps(pose.root.z);
                const __m256 one = _mm256_set1_ps(1.0f);
                const __m256 pinch_bias = _mm256_set1_ps(0.028f); // radial outward escape when hit_count >= 2

                bool tier_dirty[kSkirtTiers] = {false, false, false};
                for (int ti = 0; ti < kSkirtTiers; ++ti) {
                    int off = base + kSkirtBase + ti * kSkirtCols;
                    __m256 vpx = _mm256_loadu_ps(&px[off]);
                    __m256 vpy = _mm256_loadu_ps(&py[off]);
                    __m256 vpz = _mm256_loadu_ps(&pz[off]);
                    __m256 vvx = _mm256_loadu_ps(&vx[off]);
                    __m256 vvy = _mm256_loadu_ps(&vy[off]);
                    __m256 vvz = _mm256_loadu_ps(&vz[off]);
                    __m256 push_x = _mm256_setzero_ps();
                    __m256 push_y = _mm256_setzero_ps();
                    __m256 push_z = _mm256_setzero_ps();
                    __m256 hit_cnt = _mm256_setzero_ps();
                    __m256 mask_acc = _mm256_setzero_ps();

                    const int* c_list = (ti == 0) ? tier0_caps : ((mode == Mode::V022 && ti == 1) ? tier1_v022_caps : tier12_caps);
                    const int c_count = (ti == 0) ? 3 : ((mode == Mode::V022 && ti == 1) ? 5 : 4);
                    for (int k = 0; k < c_count; ++k) {
                        ++movemask_tests;
                        bool skipped = resolve_capsule_v021(vpx, vpy, vpz, vvx, vvy, vvz, pcaps[c_list[k]], v_mu,
                                                            push_x, push_y, push_z, hit_cnt, mask_acc);
                        if (skipped) ++movemask_skips;
                    }

                    int mb = _mm256_movemask_ps(mask_acc);
                    if (mb != 0) {
                        tier_dirty[ti] = true;
                        // opt4: pinch escape bias away from pelvis center in XZ plane for lanes with hit_count >= 2
                        __m256 pinch_mask = _mm256_cmp_ps(hit_cnt, one, _CMP_GT_OQ);
                        if (_mm256_movemask_ps(pinch_mask) != 0) {
                            __m256 rx = _mm256_sub_ps(vpx, rootx);
                            __m256 rz = _mm256_sub_ps(vpz, rootz);
                            __m256 rlen_inv = _mm256_rsqrt_ps(_mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(rx, rx), _mm256_mul_ps(rz, rz)), _mm256_set1_ps(1e-6f)));
                            __m256 bx = _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rx, rlen_inv), pinch_bias), pinch_mask);
                            __m256 bz = _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rz, rlen_inv), pinch_bias), pinch_mask);
                            push_x = _mm256_add_ps(push_x, bx);
                            push_z = _mm256_add_ps(push_z, bz);
                        }
                        vpx = _mm256_add_ps(vpx, push_x);
                        vpy = _mm256_add_ps(vpy, push_y);
                        vpz = _mm256_add_ps(vpz, push_z);
                        _mm256_storeu_ps(&px[off], vpx);
                        _mm256_storeu_ps(&py[off], vpy);
                        _mm256_storeu_ps(&pz[off], vpz);
                        _mm256_storeu_ps(&vx[off], vvx);
                        _mm256_storeu_ps(&vy[off], vvy);
                        _mm256_storeu_ps(&vz[off], vvz);
                        for (int c = 0; c < 8; ++c) if (mb & (1 << c)) contact_flag[off + c] = 1;
                    }
                }

                // Single-pass circumferential midpoint check vs thighs (1, 2) with pinch radial escape
                for (int ti = 0; ti < kSkirtTiers; ++ti) {
                    int tbase = base + kSkirtBase + ti * kSkirtCols;
                    for (int c = 0; c < kSkirtCols; ++c) {
                        int i0 = tbase + c, i1 = tbase + ((c + 1) % kSkirtCols);
                        Vec3 mid = {0.5f * (px[i0] + px[i1]), 0.5f * (py[i0] + py[i1]), 0.5f * (pz[i0] + pz[i1])};
                        Vec3 push_m = {0.0f, 0.0f, 0.0f};
                        int m_hits = 0;
                        for (int ci = 1; ci <= 2; ++ci) {
                            const Capsule& cap = pose.caps[ci];
                            Vec3 ab = cap.b - cap.a;
                            float tc = std::clamp(dot3(mid - cap.a, ab) / std::max(1e-8f, dot3(ab, ab)), 0.0f, 1.0f);
                            Vec3 d = mid - (cap.a + ab * tc);
                            float dist2 = dot3(d, d);
                            float rs = cap.r + hit_r;
                            if (dist2 < rs * rs) {
                                float dist = std::max(1e-6f, std::sqrt(dist2));
                                push_m = push_m + d * ((rs - dist) / dist);
                                ++m_hits;
                            }
                        }
                        if (m_hits > 0) {
                            if (m_hits >= 2) {
                                // Escape outward from pelvis center in XZ
                                float rx = mid.x - pose.root.x;
                                float rz = mid.z - pose.root.z;
                                float rl = std::max(1e-4f, std::sqrt(rx*rx + rz*rz));
                                push_m.x += (rx / rl) * 0.028f;
                                push_m.z += (rz / rl) * 0.028f;
                            }
                            px[i0] += push_m.x; py[i0] += push_m.y; pz[i0] += push_m.z;
                            px[i1] += push_m.x; py[i1] += push_m.y; pz[i1] += push_m.z;
                            contact_flag[i0] = 1; contact_flag[i1] = 1;
                            tier_dirty[ti] = true;
                        }
                    }
                }

                // v0.2.2 fix2: conditional 1-pass final node projection ONLY on dirty tiers (~17.6% + midpoint hits)
                if (mode == Mode::V022) {
                    for (int ti = 0; ti < kSkirtTiers; ++ti) {
                        ++cond_tiers_total;
                        if (!tier_dirty[ti]) continue;
                        ++cond_tiers_fired;
                        int off = base + kSkirtBase + ti * kSkirtCols;
                        __m256 vpx = _mm256_loadu_ps(&px[off]);
                        __m256 vpy = _mm256_loadu_ps(&py[off]);
                        __m256 vpz = _mm256_loadu_ps(&pz[off]);
                        __m256 push_x = _mm256_setzero_ps();
                        __m256 push_y = _mm256_setzero_ps();
                        __m256 push_z = _mm256_setzero_ps();
                        __m256 hit_cnt = _mm256_setzero_ps();
                        const __m256 zero = _mm256_setzero_ps();
                        const __m256 eps = _mm256_set1_ps(1e-6f);

                        const int* c_list = (ti == 0) ? tier0_caps : ((ti == 1) ? tier1_v022_caps : tier12_caps);
                        const int c_count = (ti == 0) ? 3 : ((ti == 1) ? 5 : 4);
                        for (int k = 0; k < c_count; ++k) {
                            const PrecompCapsule& c = pcaps[c_list[k]];
                            __m256 apx = _mm256_sub_ps(vpx, c.ax);
                            __m256 apy = _mm256_sub_ps(vpy, c.ay);
                            __m256 apz = _mm256_sub_ps(vpz, c.az);
                            __m256 num = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(apx, c.abx), _mm256_mul_ps(apy, c.aby)), _mm256_mul_ps(apz, c.abz));
                            __m256 tc = _mm256_max_ps(zero, _mm256_min_ps(one, _mm256_mul_ps(num, c.inv_ab)));
                            __m256 dx = _mm256_sub_ps(vpx, _mm256_add_ps(c.ax, _mm256_mul_ps(c.abx, tc)));
                            __m256 dy = _mm256_sub_ps(vpy, _mm256_add_ps(c.ay, _mm256_mul_ps(c.aby, tc)));
                            __m256 dz = _mm256_sub_ps(vpz, _mm256_add_ps(c.az, _mm256_mul_ps(c.abz, tc)));
                            __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                            __m256 mask = _mm256_cmp_ps(d2, c.r_sum2, _CMP_LT_OQ);
                            if (_mm256_movemask_ps(mask) == 0) continue;
                            __m256 inv_dist = _mm256_rsqrt_ps(_mm256_max_ps(d2, eps));
                            __m256 dist = _mm256_mul_ps(d2, inv_dist);
                            __m256 pen = _mm256_and_ps(_mm256_sub_ps(c.r_sum, dist), mask);
                            push_x = _mm256_add_ps(push_x, _mm256_mul_ps(_mm256_mul_ps(dx, inv_dist), pen));
                            push_y = _mm256_add_ps(push_y, _mm256_mul_ps(_mm256_mul_ps(dy, inv_dist), pen));
                            push_z = _mm256_add_ps(push_z, _mm256_mul_ps(_mm256_mul_ps(dz, inv_dist), pen));
                            hit_cnt = _mm256_add_ps(hit_cnt, _mm256_and_ps(one, mask));
                        }
                        if (_mm256_movemask_ps(_mm256_cmp_ps(hit_cnt, zero, _CMP_GT_OQ)) != 0) {
                            __m256 pinch_mask = _mm256_cmp_ps(hit_cnt, one, _CMP_GT_OQ);
                            if (_mm256_movemask_ps(pinch_mask) != 0) {
                                __m256 rx = _mm256_sub_ps(vpx, rootx);
                                __m256 rz = _mm256_sub_ps(vpz, rootz);
                                __m256 rlen_inv = _mm256_rsqrt_ps(_mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(rx, rx), _mm256_mul_ps(rz, rz)), eps));
                                push_x = _mm256_add_ps(push_x, _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rx, rlen_inv), pinch_bias), pinch_mask));
                                push_z = _mm256_add_ps(push_z, _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(rz, rlen_inv), pinch_bias), pinch_mask));
                            }
                            _mm256_storeu_ps(&px[off], _mm256_add_ps(vpx, push_x));
                            _mm256_storeu_ps(&py[off], _mm256_add_ps(vpy, push_y));
                            _mm256_storeu_ps(&pz[off], _mm256_add_ps(vpz, push_z));
                        }
                    }
                }
            }
        }

        g_volatile_sink = g_volatile_sink + (px[0] + py[kTotalNodes - 1] + pz[kTotalNodes / 2]);

        auto t1 = std::chrono::steady_clock::now();
        step_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        // Diagnostics (identical apples-to-apples check across ALL 5 capsules)
        float step_energy = 0.0f;
        for (int32_t a = 0; a < kNumAvatars; ++a) {
            int32_t base = a * kNodesPerAvatar;
            const AvatarPose& pose = poses[a];
            for (int i = 0; i < kNodesPerAvatar; ++i) {
                int idx = base + i;
                if (!std::isfinite(px[idx]) || !std::isfinite(py[idx]) || !std::isfinite(pz[idx]) ||
                    !std::isfinite(vx[idx]) || !std::isfinite(vy[idx]) || !std::isfinite(vz[idx])) ++nan_inf;
                step_energy += 0.5f * node_mass * (vx[idx]*vx[idx] + vy[idx]*vy[idx] + vz[idx]*vz[idx]);
            }
            for (int i = kSkirtBase; i < kSkirtBase + 24; ++i) {
                int idx = base + i;
                ++total_skirt_node_steps;
                if (contact_flag[idx]) ++contact_node_steps;
                Vec3 p = {px[idx], py[idx], pz[idx]};
                for (int ci = 0; ci < kCapsulesPerAvatar; ++ci) {
                    max_pen_node = std::max(max_pen_node, eval_capsule_penetration(p, pose.caps[ci], hit_r));
                }
            }
            for (int ti = 0; ti < kSkirtTiers; ++ti) {
                int tbase = base + kSkirtBase + ti * kSkirtCols;
                for (int c = 0; c < kSkirtCols; ++c) {
                    int i0 = tbase + c, i1 = tbase + ((c + 1) % kSkirtCols);
                    Vec3 mid = {0.5f * (px[i0] + px[i1]), 0.5f * (py[i0] + py[i1]), 0.5f * (pz[i0] + pz[i1])};
                    for (int ci = 1; ci <= 2; ++ci) {
                        max_pen_mid = std::max(max_pen_mid, eval_capsule_penetration(mid, pose.caps[ci], hit_r));
                    }
                }
            }
        }
        peak_energy = std::max(peak_energy, step_energy);
    }

    std::sort(step_us.begin(), step_us.end());
    double avg = std::accumulate(step_us.begin(), step_us.end(), 0.0) / static_cast<double>(step_us.size());
    double p95 = step_us[static_cast<size_t>(std::floor(0.95 * (step_us.size() - 1)))];

    SimResult r;
    r.mode = (mode == Mode::V010) ? "v0.1.0_sphere_baseline" :
             (mode == Mode::V020) ? "v0.2.0_5cap_avx2_wrap_midcheck" :
             (mode == Mode::V021) ? "v0.2.1_folded_collider_pinch_escape" :
                                    "v0.2.2_tier1_pelvis_cond_finish";
    r.avg_us = avg;
    r.p95_us = p95;
    r.budget_pct = (avg / 16666.6667) * 100.0;
    r.skip_rate_pct = (movemask_tests > 0) ? (100.0 * static_cast<double>(movemask_skips) / static_cast<double>(movemask_tests)) : 0.0;
    r.cond_finish_fire_pct = (cond_tiers_total > 0) ? (100.0 * static_cast<double>(cond_tiers_fired) / static_cast<double>(cond_tiers_total)) : 0.0;
    r.nan_inf_count = nan_inf;
    r.max_pen_node_mm = max_pen_node * 1000.0f;
    r.max_pen_midpoint_mm = max_pen_mid * 1000.0f;
    r.contact_rate_pct = 100.0 * static_cast<double>(contact_node_steps) / static_cast<double>(std::max<int64_t>(1, total_skirt_node_steps));
    r.peak_energy_j = peak_energy;
    r.checksum = g_volatile_sink;
    return r;
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(4);
    SimResult r1 = run_sim(Mode::V010, kBenchSteps);
    SimResult r2 = run_sim(Mode::V020, kBenchSteps);
    SimResult r3 = run_sim(Mode::V021, kBenchSteps);
    SimResult r4 = run_sim(Mode::V022, kBenchSteps);

    auto emit = [&](const SimResult& r) {
        std::cout << "RESULT mode=" << r.mode
                  << " avg_us=" << r.avg_us
                  << " p95_us=" << r.p95_us
                  << " budget_pct=" << r.budget_pct
                  << " vs_v020_x=" << (r2.avg_us / r.avg_us)
                  << " delta_v010_us=" << (r.avg_us - r1.avg_us)
                  << " skip_pct=" << r.skip_rate_pct
                  << " cond_fire_pct=" << r.cond_finish_fire_pct
                  << " nan_inf=" << r.nan_inf_count
                  << " max_pen_node_mm=" << r.max_pen_node_mm
                  << " max_pen_mid_mm=" << r.max_pen_midpoint_mm
                  << " contact_pct=" << r.contact_rate_pct
                  << " peak_energy_j=" << r.peak_energy_j
                  << " sink=" << r.checksum << "\n";
    };
    emit(r1);
    emit(r2);
    emit(r3);
    emit(r4);
    return 0;
}
