// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace atg_bench {

// ============================================================================
// VRM 1.0 VRMC_springBone Benchmark Topology (Read-Only Spec)
// Anchors: chest, upperChest
// Movable Nodes (6):
//   0: J_Sec_L_Bust1
//   1: J_Sec_L_Bust2
//   2: J_Sec_L_Bust_end
//   3: J_Sec_R_Bust1
//   4: J_Sec_R_Bust2
//   5: J_Sec_R_Bust_end
// Colliders (3):
//   0: UpperChest_Capsule (capsule on upperChest)
//   1: UpperChest_Sphere_L (sphere on upperChest)
//   2: UpperChest_Sphere_R (sphere on upperChest)
// ============================================================================

inline constexpr std::size_t kAnchorCount = 2;
inline constexpr std::size_t kNodesPerAvatar = 6;
inline constexpr std::size_t kEdgesPerAvatar = 6;
inline constexpr std::size_t kCollidersPerAvatar = 3;

// VRM 1.0 VRMC_springBone joint parameters
inline constexpr double kStiffness = 1.0;
inline constexpr double kDragForce = 0.45;
inline constexpr double kGravityPower = 0.15;
inline constexpr double kHitRadiusM = 0.025; // 2.5 cm

// Minimum rest edge length (cm & m)
inline constexpr double kLMinCm = 3.7696;
inline constexpr double kLMinM = 0.037696;

// Gravity acceleration vector (m/s^2) * gravityPower is applied per VRM 1.0
inline constexpr std::array<double, 3> kGravityDir = {0.0, -1.0, 0.0};
inline constexpr double kGravityAccel = 9.80665;

// Anchor indices: -1 means attached to upperChest anchor root
inline constexpr int kParentUpperChest = -1;

struct Vec3Const {
  double x;
  double y;
  double z;
};

enum class ColliderShape : std::uint8_t {
  Capsule = 0,
  Sphere = 1,
};

struct NodeSpec {
  const char* name;
  int parent_node;       // -1 = upperChest anchor attachment
  int side;              // 0 = Left, 1 = Right
  Vec3Const anchor_base; // attachment offset on upperChest (used when parent_node == -1)
  Vec3Const rest_offset; // rest vector from parent to this node (m)
  double rest_length_m;  // ||rest_offset|| (m)
  double mass_kg;        // lumped nodal mass (kg)
  double stiffness;
  double drag_force;
  double gravity_power;
  double hit_radius_m;
};

struct ColliderSpec {
  const char* name;
  ColliderShape shape;
  Vec3Const head; // local to upperChest (m); for Sphere, center == head == tail
  Vec3Const tail; // local to upperChest (m)
  double radius_m;
};

// Anchor rest positions in avatar root space (m)
inline constexpr Vec3Const kChestRestPos = {0.0, 1.12, 0.0};
inline constexpr Vec3Const kUpperChestRestPos = {0.0, 1.24, 0.0};

// Movable 6-node specification (exact rest lengths, min = 0.037696 m)
inline constexpr std::array<NodeSpec, kNodesPerAvatar> kNodeSpecs = {{
    {
        "J_Sec_L_Bust1",
        kParentUpperChest,
        0,
        {0.072, -0.025, 0.065},
        {0.006, -0.008, 0.040792156108742276},
        0.042000,
        0.16,
        kStiffness,
        kDragForce,
        kGravityPower,
        kHitRadiusM,
    },
    {
        "J_Sec_L_Bust2",
        0,
        0,
        {0.0, 0.0, 0.0},
        {0.004, -0.006, 0.03883619445826277},
        0.039500,
        0.12,
        kStiffness,
        kDragForce,
        kGravityPower,
        kHitRadiusM,
    },
    {
        "J_Sec_L_Bust_end",
        1,
        0,
        {0.0, 0.0, 0.0},
        {0.002, -0.005, 0.03730936097013724},
        kLMinM,
        0.08,
        kStiffness,
        kDragForce,
        kGravityPower,
        kHitRadiusM,
    },
    {
        "J_Sec_R_Bust1",
        kParentUpperChest,
        1,
        {-0.072, -0.025, 0.065},
        {-0.006, -0.008, 0.040792156108742276},
        0.042000,
        0.16,
        kStiffness,
        kDragForce,
        kGravityPower,
        kHitRadiusM,
    },
    {
        "J_Sec_R_Bust2",
        3,
        1,
        {0.0, 0.0, 0.0},
        {-0.004, -0.006, 0.03883619445826277},
        0.039500,
        0.12,
        kStiffness,
        kDragForce,
        kGravityPower,
        kHitRadiusM,
    },
    {
        "J_Sec_R_Bust_end",
        4,
        1,
        {0.0, 0.0, 0.0},
        {-0.002, -0.005, 0.03730936097013724},
        kLMinM,
        0.08,
        kStiffness,
        kDragForce,
        kGravityPower,
        kHitRadiusM,
    },
}};

// 3 Thorax Colliders (1 Capsule + 2 Spheres) in upperChest local space
inline constexpr std::array<ColliderSpec, kCollidersPerAvatar> kColliderSpecs = {{
    {
        "UpperChest_Capsule",
        ColliderShape::Capsule,
        {0.0, -0.055, 0.005},
        {0.0, 0.060, 0.005},
        0.082,
    },
    {
        "UpperChest_Sphere_L",
        ColliderShape::Sphere,
        {0.062, -0.025, 0.032},
        {0.062, -0.025, 0.032},
        0.048,
    },
    {
        "UpperChest_Sphere_R",
        ColliderShape::Sphere,
        {-0.062, -0.025, 0.032},
        {-0.062, -0.025, 0.032},
        0.048,
    },
}};

// Deterministic CFL Gate: dt < (L_min^2) / (6.0 * nu)
// Units: L_min in cm (3.7696 cm), nu in Stokes (cm^2/s) -> dt_max in seconds.
// Equivalently in SI: L_min_m^2 / (6.0 * (nu_stokes * 1e-4)) produces the exact same value.
inline constexpr double compute_cfl_dt_max(double nu_stokes) noexcept {
  if (nu_stokes <= 0.0) {
    return 0.0;
  }
  return (kLMinCm * kLMinCm) / (6.0 * nu_stokes);
}

inline constexpr bool check_cfl_gate(double dt_sec, double nu_stokes) noexcept {
  if (dt_sec <= 0.0 || nu_stokes <= 0.0) {
    return false;
  }
  return dt_sec < compute_cfl_dt_max(nu_stokes);
}

} // namespace atg_bench
