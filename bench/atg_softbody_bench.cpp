// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_CPP_BENCH_001
// Naive C++ VRM 1.0 SpringBone (AoS / Tree / Quaternion / Branching Colliders)
// vs.
// ATG Common-Index Piping (SoA / Norm+Dot Stretch-Shear Viscosity in St / Branchless Unilateral Constraints / Pre-Run CFL Gate)

#include "../assets/atg_bench/atg_softbody_bench_topology.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {

using namespace atg_bench;

// ============================================================================
// DCE Prevention Sink
// ============================================================================
volatile double g_volatile_sink = 0.0;

inline void consume_step_observables(double com_disp, double total_energy) noexcept {
  g_volatile_sink = g_volatile_sink + (com_disp * 1e-12 + total_energy * 1e-12);
}

// ============================================================================
// CPU Brand String Detection (MSVC / x86_64)
// ============================================================================
std::string get_cpu_brand_string() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  int cpu_info[4] = {0, 0, 0, 0};
  __cpuid(cpu_info, 0x80000000);
  unsigned int max_ext = static_cast<unsigned int>(cpu_info[0]);
  if (max_ext >= 0x80000004) {
    char brand[49];
    std::memset(brand, 0, sizeof(brand));
    __cpuid(cpu_info, 0x80000002);
    std::memcpy(brand + 0, cpu_info, 16);
    __cpuid(cpu_info, 0x80000003);
    std::memcpy(brand + 16, cpu_info, 16);
    __cpuid(cpu_info, 0x80000004);
    std::memcpy(brand + 32, cpu_info, 16);
    std::string s(brand);
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
  }
#endif
  return "Unknown CPU";
}

// ============================================================================
// Math Helpers (Vec3 / Quat)
// ============================================================================
struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;

  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
  Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
  Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
};

inline Vec3 to_vec3(const Vec3Const& c) noexcept { return {c.x, c.y, c.z}; }
inline double dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length_sq(const Vec3& v) noexcept { return dot(v, v); }
inline double length(const Vec3& v) noexcept { return std::sqrt(length_sq(v)); }
inline Vec3 normalize_safe(const Vec3& v) noexcept {
  double len = length(v);
  if (len > 1e-12) {
    double inv = 1.0 / len;
    return {v.x * inv, v.y * inv, v.z * inv};
  }
  return {0.0, 0.0, 1.0};
}

struct Quat {
  double w = 1.0;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

inline Quat quat_normalize(const Quat& q) noexcept {
  double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  if (n > 1e-12) {
    double inv = 1.0 / n;
    return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
  }
  return {1.0, 0.0, 0.0, 0.0};
}

inline Quat quat_mul(const Quat& a, const Quat& b) noexcept {
  return {
      a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
      a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
      a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
      a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  };
}

inline Vec3 quat_rotate(const Quat& q, const Vec3& v) noexcept {
  Vec3 u{q.x, q.y, q.z};
  Vec3 t = cross(u, v) * 2.0;
  return v + t * q.w + cross(u, t);
}

inline Quat quat_from_to(const Vec3& from_unit, const Vec3& to_unit) noexcept {
  double d = dot(from_unit, to_unit);
  if (d >= 0.9999999) {
    return {1.0, 0.0, 0.0, 0.0};
  }
  if (d <= -0.9999999) {
    Vec3 axis = cross({1.0, 0.0, 0.0}, from_unit);
    if (length_sq(axis) < 1e-8) {
      axis = cross({0.0, 1.0, 0.0}, from_unit);
    }
    axis = normalize_safe(axis);
    return {0.0, axis.x, axis.y, axis.z};
  }
  Vec3 c = cross(from_unit, to_unit);
  Quat q{1.0 + d, c.x, c.y, c.z};
  return quat_normalize(q);
}

inline Quat quat_from_euler_xyz(double rx, double ry, double rz) noexcept {
  double cx = std::cos(rx * 0.5), sx = std::sin(rx * 0.5);
  double cy = std::cos(ry * 0.5), sy = std::sin(ry * 0.5);
  double cz = std::cos(rz * 0.5), sz = std::sin(rz * 0.5);
  return quat_normalize({
      cx * cy * cz + sx * sy * sz,
      sx * cy * cz - cx * sy * sz,
      cx * sy * cz + sx * cy * sz,
      cx * cy * sz - sx * sy * cz,
  });
}

// ============================================================================
// Common Thorax Acceleration & Motion Input Waveform (Sine + Step Impulse)
// Identical input driving both baseline_naive_springbone & atg_common_index_piping
// ============================================================================
struct ThoraxInputFrame {
  Vec3 upper_chest_pos;
  Vec3 upper_chest_vel;
  Vec3 upper_chest_acc;
  Quat upper_chest_rot;
};

inline ThoraxInputFrame evaluate_thorax_waveform(std::size_t step, double dt) noexcept {
  const double t = static_cast<double>(step) * dt;
  constexpr double kTwoPi = 6.28318530717958647692;

  // Sinusoidal gait/jogging carrier
  const double wy = kTwoPi * 2.2;
  const double wx = kTwoPi * 1.1;
  const double wz = kTwoPi * 2.2;

  const double ay_sin = 0.035; // 3.5 cm vertical amplitude
  const double ax_sin = 0.012; // 1.2 cm lateral amplitude
  const double az_sin = 0.015; // 1.5 cm sagittal amplitude

  double dy = ay_sin * std::sin(wy * t);
  double vy = ay_sin * wy * std::cos(wy * t);
  double ay = -ay_sin * wy * wy * std::sin(wy * t);

  double dx = ax_sin * std::sin(wx * t);
  double vx = ax_sin * wx * std::cos(wx * t);
  double ax = -ax_sin * wx * wx * std::sin(wx * t);

  double dz = az_sin * std::cos(wz * t);
  double vz = -az_sin * wz * std::sin(wz * t);
  double az = -az_sin * wz * wz * std::cos(wz * t);

  // Periodic step-impulse landing shock every 0.50 s (30 frames at 60 Hz)
  const double period = 0.50;
  const double tau = std::fmod(t, period);
  double imp_y = 0.0, imp_vy = 0.0, imp_ay = 0.0;
  double imp_z = 0.0, imp_vz = 0.0, imp_az = 0.0;
  if (tau < 0.05) {
    // Smooth C1-bounded landing step pulse (half-sine pulse of 50 ms)
    const double phase = (tau / 0.05) * 3.14159265358979323846;
    const double s = std::sin(phase);
    const double c = std::cos(phase);
    imp_ay = -14.0 * s;
    imp_az = 4.5 * s;
    imp_vy = -14.0 * (0.05 / 3.14159265358979323846) * (1.0 - c);
    imp_vz = 4.5 * (0.05 / 3.14159265358979323846) * (1.0 - c);
    imp_y = -0.008 * s;
    imp_z = 0.003 * s;
  }

  ThoraxInputFrame f;
  f.upper_chest_pos = {
      kUpperChestRestPos.x + dx,
      kUpperChestRestPos.y + dy + imp_y,
      kUpperChestRestPos.z + dz + imp_z,
  };
  f.upper_chest_vel = {vx, vy + imp_vy, vz + imp_vz};
  f.upper_chest_acc = {ax, ay + imp_ay, az + imp_az};

  // Small torso pitch/yaw/roll sway
  double pitch = 0.04 * std::sin(wy * t);
  double yaw = 0.03 * std::sin(wx * t);
  double roll = 0.02 * std::cos(wx * t);
  f.upper_chest_rot = quat_from_euler_xyz(pitch, yaw, roll);
  return f;
}

// ============================================================================
// Implementation 1: baseline_naive_springbone
// AoS struct Bone / Pointer & Index Tree Traversal / Quaternion Update /
// Bone-Independent dragForce / Brute-force if-branching Sphere & Capsule Colliders
// ============================================================================
struct NaiveCollider {
  ColliderShape shape;
  Vec3 local_head;
  Vec3 local_tail;
  Vec3 world_head;
  Vec3 world_tail;
  double radius;
};

struct NaiveBone {
  int id = -1;
  NaiveBone* parent = nullptr;
  std::vector<NaiveBone*> children;

  bool is_anchor = false;
  Vec3 local_offset;     // offset from parent
  Vec3 initial_local_dir;
  double bone_length = 0.0;
  double mass = 0.1;
  double stiffness = kStiffness;
  double drag_force = kDragForce;
  double gravity_power = kGravityPower;
  double hit_radius = kHitRadiusM;

  Vec3 world_head;
  Vec3 current_tail;
  Vec3 prev_tail;
  Quat local_rotation;
  Quat world_rotation;
};

struct NaiveAvatar {
  // 0: chest, 1: upperChest, 2..7: 6 movable nodes
  std::vector<std::unique_ptr<NaiveBone>> bones;
  std::vector<NaiveCollider> colliders;
  Vec3 rest_com_local;
  double total_mass = 0.0;

  void init() {
    bones.clear();
    bones.reserve(kAnchorCount + kNodesPerAvatar);
    for (std::size_t i = 0; i < kAnchorCount + kNodesPerAvatar; ++i) {
      bones.push_back(std::make_unique<NaiveBone>());
      bones[i]->id = static_cast<int>(i);
    }

    // Anchor 0: chest
    NaiveBone* chest = bones[0].get();
    chest->is_anchor = true;
    chest->world_head = to_vec3(kChestRestPos);
    chest->current_tail = to_vec3(kUpperChestRestPos);
    chest->prev_tail = chest->current_tail;

    // Anchor 1: upperChest
    NaiveBone* upper = bones[1].get();
    upper->is_anchor = true;
    upper->parent = chest;
    chest->children.push_back(upper);
    upper->local_offset = to_vec3(kUpperChestRestPos) - to_vec3(kChestRestPos);
    upper->world_head = to_vec3(kUpperChestRestPos);
    upper->current_tail = upper->world_head;
    upper->prev_tail = upper->world_head;

    // Movable 6 bones
    total_mass = 0.0;
    Vec3 com_sum{0.0, 0.0, 0.0};
    for (std::size_t k = 0; k < kNodesPerAvatar; ++k) {
      const NodeSpec& spec = kNodeSpecs[k];
      NaiveBone* b = bones[kAnchorCount + k].get();
      b->is_anchor = false;
      b->bone_length = spec.rest_length_m;
      b->mass = spec.mass_kg;
      b->stiffness = spec.stiffness;
      b->drag_force = spec.drag_force;
      b->gravity_power = spec.gravity_power;
      b->hit_radius = spec.hit_radius_m;

      Vec3 rest_off = to_vec3(spec.rest_offset);
      b->initial_local_dir = normalize_safe(rest_off);

      if (spec.parent_node == kParentUpperChest) {
        b->parent = upper;
        upper->children.push_back(b);
        b->local_offset = to_vec3(spec.anchor_base);
        b->world_head = upper->world_head + b->local_offset;
      } else {
        NaiveBone* p = bones[kAnchorCount + static_cast<std::size_t>(spec.parent_node)].get();
        b->parent = p;
        p->children.push_back(b);
        b->local_offset = to_vec3(kNodeSpecs[static_cast<std::size_t>(spec.parent_node)].rest_offset);
        b->world_head = p->current_tail;
      }
      b->current_tail = b->world_head + rest_off;
      b->prev_tail = b->current_tail;
      b->world_rotation = {1.0, 0.0, 0.0, 0.0};
      b->local_rotation = {1.0, 0.0, 0.0, 0.0};

      com_sum += (b->current_tail - upper->world_head) * b->mass;
      total_mass += b->mass;
    }
    rest_com_local = com_sum * (1.0 / total_mass);

    // Colliders
    colliders.clear();
    colliders.reserve(kCollidersPerAvatar);
    for (std::size_t c = 0; c < kCollidersPerAvatar; ++c) {
      const ColliderSpec& cs = kColliderSpecs[c];
      NaiveCollider nc;
      nc.shape = cs.shape;
      nc.local_head = to_vec3(cs.head);
      nc.local_tail = to_vec3(cs.tail);
      nc.world_head = upper->world_head + nc.local_head;
      nc.world_tail = upper->world_head + nc.local_tail;
      nc.radius = cs.radius_m;
      colliders.push_back(nc);
    }
  }

  void resolve_colliders_naive(Vec3& next_tail, double hit_radius) const noexcept {
    for (const NaiveCollider& col : colliders) {
      if (col.shape == ColliderShape::Sphere) {
        Vec3 diff = next_tail - col.world_head;
        double dist_sq = length_sq(diff);
        double min_r = col.radius + hit_radius;
        if (dist_sq < min_r * min_r) {
          double dist = std::sqrt(dist_sq);
          Vec3 normal = (dist > 1e-12) ? (diff * (1.0 / dist)) : Vec3{0.0, 0.0, 1.0};
          next_tail = col.world_head + normal * min_r;
        }
      } else if (col.shape == ColliderShape::Capsule) {
        Vec3 ab = col.world_tail - col.world_head;
        double ab_len_sq = length_sq(ab);
        double t = 0.0;
        if (ab_len_sq > 1e-12) {
          t = dot(next_tail - col.world_head, ab) / ab_len_sq;
          if (t < 0.0) t = 0.0;
          else if (t > 1.0) t = 1.0;
        }
        Vec3 closest = col.world_head + ab * t;
        Vec3 diff = next_tail - closest;
        double dist_sq = length_sq(diff);
        double min_r = col.radius + hit_radius;
        if (dist_sq < min_r * min_r) {
          double dist = std::sqrt(dist_sq);
          Vec3 normal = (dist > 1e-12) ? (diff * (1.0 / dist)) : Vec3{0.0, 0.0, 1.0};
          next_tail = closest + normal * min_r;
        }
      }
    }
  }

  void traverse_and_step(NaiveBone* bone, double dt, Vec3& com_accum, double& energy_accum) noexcept {
    if (!bone->is_anchor) {
      NaiveBone* parent = bone->parent;
      if (parent->is_anchor) {
        bone->world_head = parent->world_head + quat_rotate(parent->world_rotation, bone->local_offset);
      } else {
        bone->world_head = parent->current_tail;
      }

      // VRM 1.0 VRMC_springBone Verlet integration with bone-independent dragForce
      Vec3 inertia = (bone->current_tail - bone->prev_tail) * (1.0 - bone->drag_force);
      Vec3 rest_dir_world = quat_rotate(parent->world_rotation, bone->initial_local_dir);
      Vec3 stiffness_disp = rest_dir_world * (bone->stiffness * bone->bone_length * 18.0 * dt * dt);
      Vec3 gravity_disp = Vec3{kGravityDir[0], kGravityDir[1], kGravityDir[2]} *
                          (bone->gravity_power * kGravityAccel * dt * dt);

      Vec3 next_tail = bone->current_tail + inertia + stiffness_disp + gravity_disp;

      // Length constraint
      Vec3 dir = normalize_safe(next_tail - bone->world_head);
      next_tail = bone->world_head + dir * bone->bone_length;

      // Brute-force branching collider resolution
      resolve_colliders_naive(next_tail, bone->hit_radius);

      // Re-apply bone length constraint after collision pushout
      dir = normalize_safe(next_tail - bone->world_head);
      next_tail = bone->world_head + dir * bone->bone_length;

      // Quaternion attitude update
      Quat delta_q = quat_from_to(rest_dir_world, dir);
      bone->world_rotation = quat_normalize(quat_mul(delta_q, parent->world_rotation));
      bone->local_rotation = delta_q;

      // Velocity & energy observable
      Vec3 vel = (next_tail - bone->current_tail) * (1.0 / dt);
      energy_accum += 0.5 * bone->mass * length_sq(vel);

      bone->prev_tail = bone->current_tail;
      bone->current_tail = next_tail;

      com_accum += (bone->current_tail - bones[1]->world_head) * bone->mass;
    }

    // Pointer-chasing tree traversal to children
    for (NaiveBone* child : bone->children) {
      traverse_and_step(child, dt, com_accum, energy_accum);
    }
  }

  void step(const ThoraxInputFrame& frame, double dt, double& out_com_disp, double& out_energy,
            bool& out_has_nan_inf) noexcept {
    NaiveBone* chest = bones[0].get();
    NaiveBone* upper = bones[1].get();
    chest->world_head = frame.upper_chest_pos - upper->local_offset;
    chest->world_rotation = frame.upper_chest_rot;
    upper->world_head = frame.upper_chest_pos;
    upper->world_rotation = frame.upper_chest_rot;

    for (NaiveCollider& col : colliders) {
      col.world_head = upper->world_head + quat_rotate(upper->world_rotation, col.local_head);
      col.world_tail = upper->world_head + quat_rotate(upper->world_rotation, col.local_tail);
    }

    Vec3 com_accum{0.0, 0.0, 0.0};
    double energy_accum = 0.0;
    traverse_and_step(chest, dt, com_accum, energy_accum);

    Vec3 com_local = com_accum * (1.0 / total_mass);
    Vec3 rest_com_rot = quat_rotate(upper->world_rotation, rest_com_local);
    out_com_disp = length(com_local - rest_com_rot);
    out_energy = energy_accum;

    if (!std::isfinite(out_com_disp) || !std::isfinite(out_energy)) {
      out_has_nan_inf = true;
    }
    for (std::size_t k = 0; k < kNodesPerAvatar; ++k) {
      const Vec3& p = bones[kAnchorCount + k]->current_tail;
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        out_has_nan_inf = true;
      }
    }
  }
};

// ============================================================================
// Implementation 2: atg_common_index_piping
// SoA Fixed-Stride Common-Index Flat Arrays /
// Relative Displacement Norm + Dot Product Stretch & Shear Viscosity [nu_par, nu_perp in St] /
// Branchless Unilateral Torso & Clothing Constraints [max(0, d)] /
// Pre-Execution Deterministic CFL Gate
// ============================================================================
struct AtgSoftbodySoA {
  std::size_t instances = 0;
  std::size_t total_nodes = 0;

  // Kinematic viscosity in Stokes (cm^2/s)
  double nu_parallel_st = 10.0;
  double nu_perp_st = 6.5;

  // SoA flat arrays indexed by [slot * instances + inst]
  // Slot order: 0=L1, 1=L2, 2=Lend, 3=R1, 4=R2, 5=Rend (topologically sorted!)
  std::vector<double> px, py, pz;
  std::vector<double> vx, vy, vz;

  // Per-slot constant tables (6 elements, kept in L1 / registers)
  std::array<int, kNodesPerAvatar> parent_slot{};
  std::array<double, kNodesPerAvatar> anchor_bx{}, anchor_by{}, anchor_bz{};
  std::array<double, kNodesPerAvatar> rest_ox{}, rest_oy{}, rest_oz{};
  std::array<double, kNodesPerAvatar> rest_len{};
  std::array<double, kNodesPerAvatar> inv_rest_len2{};
  std::array<double, kNodesPerAvatar> mass{};
  std::array<double, kNodesPerAvatar> gamma_par{};
  std::array<double, kNodesPerAvatar> gamma_perp{};

  double total_mass = 0.0;
  Vec3 rest_com_local{};

  bool cfl_gate_passed = false;
  double cfl_dt_max = 0.0;

  bool init_with_cfl_gate(std::size_t num_instances, double dt_sec, double nu_stokes) {
    instances = num_instances;
    total_nodes = num_instances * kNodesPerAvatar;
    nu_parallel_st = nu_stokes;
    nu_perp_st = 0.65 * nu_stokes;

    // Deterministic Pre-Execution CFL Gate: dt < (L_min^2) / (6.0 * nu_max)
    const double nu_max = std::max(nu_parallel_st, nu_perp_st);
    cfl_dt_max = compute_cfl_dt_max(nu_max);
    cfl_gate_passed = check_cfl_gate(dt_sec, nu_max);
    if (!cfl_gate_passed) {
      return false; // HOLD: refuse to allocate/execute unstable regime
    }

    px.assign(total_nodes, 0.0);
    py.assign(total_nodes, 0.0);
    pz.assign(total_nodes, 0.0);
    vx.assign(total_nodes, 0.0);
    vy.assign(total_nodes, 0.0);
    vz.assign(total_nodes, 0.0);

    // Convert Stokes (cm^2/s) -> SI (m^2/s): 1 St = 1e-4 m^2/s
    const double nu_par_si = nu_parallel_st * 1e-4;
    const double nu_perp_si = nu_perp_st * 1e-4;

    total_mass = 0.0;
    Vec3 com_sum{0.0, 0.0, 0.0};
    std::array<Vec3, kNodesPerAvatar> rest_pos_world{};

    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      const NodeSpec& sp = kNodeSpecs[s];
      parent_slot[s] = sp.parent_node;
      anchor_bx[s] = sp.anchor_base.x;
      anchor_by[s] = sp.anchor_base.y;
      anchor_bz[s] = sp.anchor_base.z;
      rest_ox[s] = sp.rest_offset.x;
      rest_oy[s] = sp.rest_offset.y;
      rest_oz[s] = sp.rest_offset.z;
      rest_len[s] = sp.rest_length_m;
      inv_rest_len2[s] = 1.0 / (sp.rest_length_m * sp.rest_length_m);
      mass[s] = sp.mass_kg;

      // Discrete viscous damping rates (1/s): gamma = 2 * nu / L^2
      // CFL gate guarantees dt < L_min^2 / (6 * nu) => gamma * dt < 1/3 (strictly contractive)
      gamma_par[s] = 2.0 * nu_par_si * inv_rest_len2[s];
      gamma_perp[s] = 2.0 * nu_perp_si * inv_rest_len2[s];

      Vec3 p_world;
      if (sp.parent_node == kParentUpperChest) {
        p_world = to_vec3(kUpperChestRestPos) + to_vec3(sp.anchor_base) + to_vec3(sp.rest_offset);
      } else {
        p_world = rest_pos_world[static_cast<std::size_t>(sp.parent_node)] + to_vec3(sp.rest_offset);
      }
      rest_pos_world[s] = p_world;
      com_sum += (p_world - to_vec3(kUpperChestRestPos)) * sp.mass_kg;
      total_mass += sp.mass_kg;

      const std::size_t base = s * instances;
      for (std::size_t i = 0; i < instances; ++i) {
        px[base + i] = p_world.x;
        py[base + i] = p_world.y;
        pz[base + i] = p_world.z;
      }
    }
    rest_com_local = com_sum * (1.0 / total_mass);
    return true;
  }

  void step(const ThoraxInputFrame& frame, double dt, double& out_com_disp_max_avatar,
            double& out_total_energy, bool& out_has_nan_inf) noexcept {
    // Pre-transform thorax colliders and rotated rest vectors ONCE per step (shared across instances)
    const Vec3 up_pos = frame.upper_chest_pos;
    const Vec3 up_vel = frame.upper_chest_vel;
    const Quat up_rot = frame.upper_chest_rot;

    // Pre-rotated capsule & sphere world coordinates (3 colliders)
    const Vec3 cap_a = up_pos + quat_rotate(up_rot, to_vec3(kColliderSpecs[0].head));
    const Vec3 cap_b = up_pos + quat_rotate(up_rot, to_vec3(kColliderSpecs[0].tail));
    const Vec3 cap_ab = cap_b - cap_a;
    const double cap_inv_len2 = 1.0 / (length_sq(cap_ab) + 1e-18);
    const double cap_min_r = kColliderSpecs[0].radius_m + kHitRadiusM;

    const Vec3 sph_l = up_pos + quat_rotate(up_rot, to_vec3(kColliderSpecs[1].head));
    const double sph_l_min_r = kColliderSpecs[1].radius_m + kHitRadiusM;

    const Vec3 sph_r = up_pos + quat_rotate(up_rot, to_vec3(kColliderSpecs[2].head));
    const double sph_r_min_r = kColliderSpecs[2].radius_m + kHitRadiusM;

    const double gx = kGravityDir[0] * kGravityPower * kGravityAccel;
    const double gy = kGravityDir[1] * kGravityPower * kGravityAccel;
    const double gz = kGravityDir[2] * kGravityPower * kGravityAccel;

    // Spring stiffness frequency squared (rad/s)^2 calibrated to VRM stiffness=1.0
    constexpr double kOmega2 = 18.0 * kStiffness;
    constexpr double kStretchK = 65.0; // axial stretch restoring rate
    constexpr double kEps = 1e-18;

    const std::size_t n = instances;
    double* __restrict px_ptr = px.data();
    double* __restrict py_ptr = py.data();
    double* __restrict pz_ptr = pz.data();
    double* __restrict vx_ptr = vx.data();
    double* __restrict vy_ptr = vy.data();
    double* __restrict vz_ptr = vz.data();

    // Update slots 0..5 in topological order; each inner loop over inst is unit-stride & branchless
    for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
      const std::size_t dst_base = s * n;
      const int p_slot = parent_slot[s];

      const Vec3 r_rest = quat_rotate(up_rot, {rest_ox[s], rest_oy[s], rest_oz[s]});
      const double L_rest = rest_len[s];
      const double g_par = gamma_par[s];
      const double g_perp = gamma_perp[s];
      const double max_stretch_len = L_rest * 1.12; // clothing unilateral outer-stretch limit

      const Vec3 anchor_world =
          up_pos + quat_rotate(up_rot, {anchor_bx[s], anchor_by[s], anchor_bz[s]});

      const double* __restrict p_px = (p_slot >= 0) ? (px_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_py = (p_slot >= 0) ? (py_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_pz = (p_slot >= 0) ? (pz_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_vx = (p_slot >= 0) ? (vx_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_vy = (p_slot >= 0) ? (vy_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;
      const double* __restrict p_vz = (p_slot >= 0) ? (vz_ptr + static_cast<std::size_t>(p_slot) * n) : nullptr;

      double* __restrict d_px = px_ptr + dst_base;
      double* __restrict d_py = py_ptr + dst_base;
      double* __restrict d_pz = pz_ptr + dst_base;
      double* __restrict d_vx = vx_ptr + dst_base;
      double* __restrict d_vy = vy_ptr + dst_base;
      double* __restrict d_vz = vz_ptr + dst_base;

      const bool is_root_child = (p_slot < 0);

      for (std::size_t i = 0; i < n; ++i) {
        const double par_x = is_root_child ? anchor_world.x : p_px[i];
        const double par_y = is_root_child ? anchor_world.y : p_py[i];
        const double par_z = is_root_child ? anchor_world.z : p_pz[i];
        const double par_vx = is_root_child ? up_vel.x : p_vx[i];
        const double par_vy = is_root_child ? up_vel.y : p_vy[i];
        const double par_vz = is_root_child ? up_vel.z : p_vz[i];

        double x = d_px[i];
        double y = d_py[i];
        double z = d_pz[i];
        double vx_i = d_vx[i];
        double vy_i = d_vy[i];
        double vz_i = d_vz[i];

        // Relative displacement & norm
        const double rx = x - par_x;
        const double ry = y - par_y;
        const double rz = z - par_z;
        const double dist = std::sqrt(rx * rx + ry * ry + rz * rz + kEps);
        const double inv_dist = 1.0 / dist;
        const double ux = rx * inv_dist;
        const double uy = ry * inv_dist;
        const double uz = rz * inv_dist;

        // Relative velocity decomposition via dot product: v_par (stretch) + v_perp (shear)
        const double rvx = vx_i - par_vx;
        const double rvy = vy_i - par_vy;
        const double rvz = vz_i - par_vz;
        const double v_dot_u = rvx * ux + rvy * uy + rvz * uz;

        const double vpar_x = v_dot_u * ux;
        const double vpar_y = v_dot_u * uy;
        const double vpar_z = v_dot_u * uz;

        const double vperp_x = rvx - vpar_x;
        const double vperp_y = rvy - vpar_y;
        const double vperp_z = rvz - vpar_z;

        // Restoring spring + axial stretch + separated stretch/shear kinematic viscosity + gravity
        const double stretch_err = L_rest - dist;
        const double ax = kOmega2 * (r_rest.x - rx) + kStretchK * stretch_err * ux -
                          (g_par * vpar_x + g_perp * vperp_x) + gx;
        const double ay = kOmega2 * (r_rest.y - ry) + kStretchK * stretch_err * uy -
                          (g_par * vpar_y + g_perp * vperp_y) + gy;
        const double az = kOmega2 * (r_rest.z - rz) + kStretchK * stretch_err * uz -
                          (g_par * vpar_z + g_perp * vperp_z) + gz;

        // Semi-implicit Euler
        vx_i += ax * dt;
        vy_i += ay * dt;
        vz_i += az * dt;
        x += vx_i * dt;
        y += vy_i * dt;
        z += vz_i * dt;

        // --- Branchless Unilateral Constraint 1: UpperChest_Capsule [max(0, d)] ---
        {
          const double apx = x - cap_a.x;
          const double apy = y - cap_a.y;
          const double apz = z - cap_a.z;
          const double t_raw = (apx * cap_ab.x + apy * cap_ab.y + apz * cap_ab.z) * cap_inv_len2;
          const double t = std::min(1.0, std::max(0.0, t_raw));
          const double cx = cap_a.x + cap_ab.x * t;
          const double cy = cap_a.y + cap_ab.y * t;
          const double cz = cap_a.z + cap_ab.z * t;
          const double dx = x - cx;
          const double dy = y - cy;
          const double dz = z - cz;
          const double cd = std::sqrt(dx * dx + dy * dy + dz * dz + kEps);
          const double pen = std::max(0.0, cap_min_r - cd);
          const double push = pen / cd;
          x += dx * push;
          y += dy * push;
          z += dz * push;
          // Branchless inward velocity cancellation
          const double vn = ((vx_i - up_vel.x) * dx + (vy_i - up_vel.y) * dy + (vz_i - up_vel.z) * dz) / cd;
          const double active = (pen > 0.0) ? 1.0 : 0.0;
          const double v_corr = active * std::min(0.0, vn) / cd;
          vx_i -= dx * v_corr;
          vy_i -= dy * v_corr;
          vz_i -= dz * v_corr;
        }

        // --- Branchless Unilateral Constraint 2: UpperChest_Sphere_L [max(0, d)] ---
        {
          const double dx = x - sph_l.x;
          const double dy = y - sph_l.y;
          const double dz = z - sph_l.z;
          const double cd = std::sqrt(dx * dx + dy * dy + dz * dz + kEps);
          const double pen = std::max(0.0, sph_l_min_r - cd);
          const double push = pen / cd;
          x += dx * push;
          y += dy * push;
          z += dz * push;
          const double vn = ((vx_i - up_vel.x) * dx + (vy_i - up_vel.y) * dy + (vz_i - up_vel.z) * dz) / cd;
          const double active = (pen > 0.0) ? 1.0 : 0.0;
          const double v_corr = active * std::min(0.0, vn) / cd;
          vx_i -= dx * v_corr;
          vy_i -= dy * v_corr;
          vz_i -= dz * v_corr;
        }

        // --- Branchless Unilateral Constraint 3: UpperChest_Sphere_R [max(0, d)] ---
        {
          const double dx = x - sph_r.x;
          const double dy = y - sph_r.y;
          const double dz = z - sph_r.z;
          const double cd = std::sqrt(dx * dx + dy * dy + dz * dz + kEps);
          const double pen = std::max(0.0, sph_r_min_r - cd);
          const double push = pen / cd;
          x += dx * push;
          y += dy * push;
          z += dz * push;
          const double vn = ((vx_i - up_vel.x) * dx + (vy_i - up_vel.y) * dy + (vz_i - up_vel.z) * dz) / cd;
          const double active = (pen > 0.0) ? 1.0 : 0.0;
          const double v_corr = active * std::min(0.0, vn) / cd;
          vx_i -= dx * v_corr;
          vy_i -= dy * v_corr;
          vz_i -= dz * v_corr;
        }

        // --- Branchless Unilateral Clothing Outer-Stretch Constraint [max(0, d)] ---
        {
          const double ex = x - par_x;
          const double ey = y - par_y;
          const double ez = z - par_z;
          const double ed = std::sqrt(ex * ex + ey * ey + ez * ez + kEps);
          const double over = std::max(0.0, ed - max_stretch_len);
          const double pull = over / ed;
          x -= ex * pull;
          y -= ey * pull;
          z -= ez * pull;
        }

        d_px[i] = x;
        d_py[i] = y;
        d_pz[i] = z;
        d_vx[i] = vx_i;
        d_vy[i] = vy_i;
        d_vz[i] = vz_i;
      }
    }

    // Compute observables: CoM displacement (avatar 0 + energy sum across all instances) & NaN/Inf check
    const Vec3 rest_com_rot = quat_rotate(up_rot, rest_com_local);
    double total_energy = 0.0;
    double max_com_disp = 0.0;
    bool has_bad = false;

    const double inv_total_mass = 1.0 / total_mass;
    for (std::size_t i = 0; i < n; ++i) {
      double cx = 0.0, cy = 0.0, cz = 0.0;
      for (std::size_t s = 0; s < kNodesPerAvatar; ++s) {
        const std::size_t idx = s * n + i;
        const double m = mass[s];
        const double lx = px_ptr[idx] - up_pos.x;
        const double ly = py_ptr[idx] - up_pos.y;
        const double lz = pz_ptr[idx] - up_pos.z;
        const double vx_i = vx_ptr[idx];
        const double vy_i = vy_ptr[idx];
        const double vz_i = vz_ptr[idx];
        cx += lx * m;
        cy += ly * m;
        cz += lz * m;
        total_energy += 0.5 * m * (vx_i * vx_i + vy_i * vy_i + vz_i * vz_i);
        if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz) ||
            !std::isfinite(vx_i) || !std::isfinite(vy_i) || !std::isfinite(vz_i)) {
          has_bad = true;
        }
      }
      const double dcx = cx * inv_total_mass - rest_com_rot.x;
      const double dcy = cy * inv_total_mass - rest_com_rot.y;
      const double dcz = cz * inv_total_mass - rest_com_rot.z;
      const double disp = std::sqrt(dcx * dcx + dcy * dcy + dcz * dcz);
      if (disp > max_com_disp) max_com_disp = disp;
    }

    out_com_disp_max_avatar = max_com_disp;
    out_total_energy = total_energy;
    if (has_bad || !std::isfinite(total_energy) || !std::isfinite(max_com_disp)) {
      out_has_nan_inf = true;
    }
  }
};

// ============================================================================
// Benchmark Harness
// ============================================================================
struct ScaleConfig {
  const char* name;
  std::size_t instances;
  std::size_t steps;
  std::size_t p95_batch; // batch size for QPC p95 sampling to avoid 100ns QPC quantization
};

struct BenchOutcome {
  double avg_ns_per_step = 0.0;
  double p95_ns_per_step = 0.0;
  double throughput_nodes_per_sec = 0.0;
  double max_com_disp_m = 0.0;
  double max_energy_j = 0.0;
  bool nan_inf_detected = false;
  bool cfl_passed = true;
};

double compute_p95(std::vector<double>& samples) {
  if (samples.empty()) return 0.0;
  std::sort(samples.begin(), samples.end());
  const std::size_t idx = static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(samples.size()))) - 1;
  return samples[std::min(idx, samples.size() - 1)];
}

BenchOutcome run_baseline(const ScaleConfig& sc, double dt) {
  std::vector<NaiveAvatar> avatars(sc.instances);
  for (auto& a : avatars) a.init();

  // Warmup (200 steps)
  constexpr std::size_t kWarmup = 200;
  for (std::size_t w = 0; w < kWarmup; ++w) {
    ThoraxInputFrame f = evaluate_thorax_waveform(w, dt);
    double com_max = 0.0, e_sum = 0.0;
    bool bad = false;
    for (auto& a : avatars) {
      double cd = 0.0, e = 0.0;
      a.step(f, dt, cd, e, bad);
      if (cd > com_max) com_max = cd;
      e_sum += e;
    }
    consume_step_observables(com_max, e_sum);
  }

  // Re-init cleanly for measured run
  for (auto& a : avatars) a.init();

  BenchOutcome res;
  const std::size_t num_batches = (sc.steps + sc.p95_batch - 1) / sc.p95_batch;
  std::vector<double> batch_ns_per_step;
  batch_ns_per_step.reserve(num_batches);

  using Clock = std::chrono::steady_clock;
  const auto t_total_start = Clock::now();

  for (std::size_t step = 0; step < sc.steps;) {
    const std::size_t batch_end = std::min(step + sc.p95_batch, sc.steps);
    const std::size_t count = batch_end - step;
    const auto t0 = Clock::now();
    for (; step < batch_end; ++step) {
      const ThoraxInputFrame f = evaluate_thorax_waveform(step, dt);
      double com_max = 0.0;
      double e_sum = 0.0;
      for (auto& a : avatars) {
        double cd = 0.0, e = 0.0;
        a.step(f, dt, cd, e, res.nan_inf_detected);
        if (cd > com_max) com_max = cd;
        e_sum += e;
      }
      if (com_max > res.max_com_disp_m) res.max_com_disp_m = com_max;
      if (e_sum > res.max_energy_j) res.max_energy_j = e_sum;
      consume_step_observables(com_max, e_sum);
    }
    const auto t1 = Clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    batch_ns_per_step.push_back(ns / static_cast<double>(count));
  }

  const auto t_total_end = Clock::now();
  const double total_ns = std::chrono::duration<double, std::nano>(t_total_end - t_total_start).count();
  res.avg_ns_per_step = total_ns / static_cast<double>(sc.steps);
  res.p95_ns_per_step = compute_p95(batch_ns_per_step);
  res.throughput_nodes_per_sec =
      (static_cast<double>(sc.instances * kNodesPerAvatar)) / (res.avg_ns_per_step * 1e-9);
  return res;
}

BenchOutcome run_atg(const ScaleConfig& sc, double dt, double nu_stokes) {
  BenchOutcome res;
  AtgSoftbodySoA sim;
  if (!sim.init_with_cfl_gate(sc.instances, dt, nu_stokes)) {
    res.cfl_passed = false;
    return res;
  }

  // Warmup (200 steps)
  constexpr std::size_t kWarmup = 200;
  for (std::size_t w = 0; w < kWarmup; ++w) {
    ThoraxInputFrame f = evaluate_thorax_waveform(w, dt);
    double cd = 0.0, e = 0.0;
    bool bad = false;
    sim.step(f, dt, cd, e, bad);
    consume_step_observables(cd, e);
  }

  // Re-init cleanly for measured run
  sim.init_with_cfl_gate(sc.instances, dt, nu_stokes);

  const std::size_t num_batches = (sc.steps + sc.p95_batch - 1) / sc.p95_batch;
  std::vector<double> batch_ns_per_step;
  batch_ns_per_step.reserve(num_batches);

  using Clock = std::chrono::steady_clock;
  const auto t_total_start = Clock::now();

  for (std::size_t step = 0; step < sc.steps;) {
    const std::size_t batch_end = std::min(step + sc.p95_batch, sc.steps);
    const std::size_t count = batch_end - step;
    const auto t0 = Clock::now();
    for (; step < batch_end; ++step) {
      const ThoraxInputFrame f = evaluate_thorax_waveform(step, dt);
      double cd = 0.0, e = 0.0;
      sim.step(f, dt, cd, e, res.nan_inf_detected);
      if (cd > res.max_com_disp_m) res.max_com_disp_m = cd;
      if (e > res.max_energy_j) res.max_energy_j = e;
      consume_step_observables(cd, e);
    }
    const auto t1 = Clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    batch_ns_per_step.push_back(ns / static_cast<double>(count));
  }

  const auto t_total_end = Clock::now();
  const double total_ns = std::chrono::duration<double, std::nano>(t_total_end - t_total_start).count();
  res.avg_ns_per_step = total_ns / static_cast<double>(sc.steps);
  res.p95_ns_per_step = compute_p95(batch_ns_per_step);
  res.throughput_nodes_per_sec =
      (static_cast<double>(sc.instances * kNodesPerAvatar)) / (res.avg_ns_per_step * 1e-9);
  return res;
}

} // namespace

int main() {
  constexpr double kDt = 0.0166666667; // 60 Hz
  constexpr std::array<double, 3> kNuList = {10.0, 50.0, 100.0};
  constexpr std::array<double, 4> kCflCheckNu = {10.0, 50.0, 100.0, 5000.0};

  constexpr std::array<ScaleConfig, 3> kScales = {{
      {"single_avatar_6nodes", 1, 100000, 100},
      {"crowd_100avatars_600nodes", 100, 10000, 10},
      {"dense_mesh_6000nodes", 1000, 2000, 1},
  }};

  std::cout << "=== BUILD_ENV ===\n";
  std::cout << "CPU: " << get_cpu_brand_string() << "\n";
#if defined(_MSC_VER)
  std::cout << "Compiler: MSVC _MSC_FULL_VER=" << _MSC_FULL_VER << " (x64)\n";
#endif
  std::cout << "L_min_cm: " << std::fixed << std::setprecision(4) << kLMinCm
            << ", dt_sec: " << std::setprecision(10) << kDt << "\n\n";

  // 1. Pre-execution CFL Gate Verification
  std::cout << "=== CFL_GATE_CHECK ===\n";
  std::cout << "nu_stokes | dt_max_sec | dt_sec | ratio(dt/dt_max) | gate_status | solver_init_returned\n";
  for (double nu : kCflCheckNu) {
    const double dt_max = compute_cfl_dt_max(nu);
    const bool pass = check_cfl_gate(kDt, nu);
    AtgSoftbodySoA probe;
    const bool init_ok = probe.init_with_cfl_gate(1, kDt, nu);
    std::cout << std::fixed << std::setprecision(1) << nu << " | "
              << std::setprecision(6) << dt_max << " | "
              << std::setprecision(6) << kDt << " | "
              << std::setprecision(4) << (kDt / dt_max) << " | "
              << (pass ? "PASS" : "HOLD") << " | "
              << (init_ok ? "ALLOWED" : "BLOCKED_HOLD") << "\n";
  }
  std::cout << "\n";

  // 2. Benchmark Matrix
  std::cout << "=== BENCH_RESULTS ===\n";
  std::cout << "scale | instances | steps | nu_st | impl | avg_ns | p95_ns | speedup | nodes_per_sec | max_com_disp_m | max_energy_j | nan_inf\n";

  for (const ScaleConfig& sc : kScales) {
    // Baseline is bone-independent dragForce (independent of nu), run once per scale
    const BenchOutcome base = run_baseline(sc, kDt);
    std::cout << sc.name << " | " << sc.instances << " | " << sc.steps << " | "
              << "N/A(drag=0.45)" << " | baseline_naive_springbone | "
              << std::fixed << std::setprecision(2) << base.avg_ns_per_step << " | "
              << base.p95_ns_per_step << " | "
              << "1.00x | "
              << std::scientific << std::setprecision(3) << base.throughput_nodes_per_sec << " | "
              << std::fixed << std::setprecision(6) << base.max_com_disp_m << " | "
              << std::setprecision(6) << base.max_energy_j << " | "
              << (base.nan_inf_detected ? "YES" : "NO") << "\n";

    for (double nu : kNuList) {
      const BenchOutcome atg = run_atg(sc, kDt, nu);
      const double speedup = base.avg_ns_per_step / atg.avg_ns_per_step;
      std::cout << sc.name << " | " << sc.instances << " | " << sc.steps << " | "
                << std::fixed << std::setprecision(1) << nu << " | atg_common_index_piping | "
                << std::fixed << std::setprecision(2) << atg.avg_ns_per_step << " | "
                << atg.p95_ns_per_step << " | "
                << std::setprecision(2) << speedup << "x | "
                << std::scientific << std::setprecision(3) << atg.throughput_nodes_per_sec << " | "
                << std::fixed << std::setprecision(6) << atg.max_com_disp_m << " | "
                << std::setprecision(6) << atg.max_energy_j << " | "
                << (atg.nan_inf_detected ? "YES" : "NO") << "\n";
    }
  }

  std::cout << "\nDCE_SINK=" << std::scientific << std::setprecision(6) << g_volatile_sink << "\n";
  return 0;
}
