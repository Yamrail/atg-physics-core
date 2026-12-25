# ATG Physics Core (`v0.1.0-alpha` Pre-Release)

> **Language:** English (Primary) | [日本語版 README_ja.md](./README_ja.md)  
> **Status:** Experimental Pre-Release (`v0.1.0-alpha`) — MIT License  
> **Secondary Mirror (Videos & Artifacts):** [Hugging Face (`YamRail/atg-physics-core-artifacts`)](https://huggingface.co/datasets/YamRail/atg-physics-core-artifacts)

---

## 1. Overview

**ATG Physics Core** is an experimental, C++20 / AVX2 SIMD soft-body and secondary-motion benchmark suite investigating an explicit common-index Structure-of-Arrays (SoA) formulation with:

1. **Anisotropic Stretch/Shear Kinematic Viscosity (`nu_parallel`, `nu_perp` in Stokes, cm²/s)** decomposed via relative displacement norm and velocity dot product.
2. **Branchless Unilateral Constraints (`max(0, d)`)** with distance-squared SIMD mask bypass for sphere/capsule colliders and outer-stretch limits.
3. **Deterministic Pre-Execution CFL Safety Gate** (`dt < L_min² / (6.0 * nu)`) that verifies stability prior to stepping and cleanly blocks (`HOLD`) or requests substepping under unstable parameter regimes.
4. **Heterogeneous Parameter SoA Arrays** allowing mixed physical profiles (e.g., 4 distinct animal tail species + multi-tier frill skirts + VRM 1.0 bust chains) to execute in a single branchless 8-lane AVX2 loop.

All reported numbers and rendered demonstration videos are generated directly from compiled C++ binaries without post-hoc interpolation or synthetic animation.

---

## 2. Relationship to Existing Production Solvers

Real-time secondary motion and cloth simulation in games and virtual avatars rely on well-established, battle-tested production solvers:

- **VRM 1.0 `VRMC_springBone`**: An open, widely adopted standard for portable avatar secondary motion with predictable artistic control.
- **Verlet + Distance Projection (e.g., KawaiiPhysics and lightweight AAA secondary-motion rigs)**: Extremely fast, simple, and effective for maintaining rigid-length chains with minimal CPU cost.
- **XPBD (Extended Position Based Dynamics — e.g., Unreal Chaos Cloth, Magica Cloth 2, Havok)**: The de facto production standard for high-stiffness cloth and complex constraints, offering unconditional stability even at zero compliance (`alpha = 0`).

This repository does **not** claim to replace XPBD or Verlet. Rather, it benchmarks all four approaches under the **same AVX2 8-lane SoA optimization level** (32-byte aligned SoA, `_mm256_rsqrt_ps` + 1 Newton-Raphson step, 64-avatar L1 cache blocking, branchless distance-squared collider bypass, MSVC `/O2 /std:c++20 /arch:AVX2` without `/fp:fast`) to document concrete speed, physical response, and stress-test trade-offs.

---

## 3. 20,000-Node Fair 4-Way AVX2 Benchmark (`atg_softbody_pro_showdown_20k.cpp`)

**Workload:** 500 avatars × 40 movable nodes = **20,000 movable nodes** (VRM 1.0 bust 6 + multi-tier frill skirt 24 + waist ribbon 4 + mixed 4-species tail 6 `[Cat 180 / Dog 160 / Fox 125 / Raccoon 35]`), driven by a BPM 132 dance motion profile for 2,000 steps at 60 Hz (`dt = 16.67 ms`).  
**Hardware / Compiler:** Intel Core i5-8250U (single-threaded), MSVC 19.51 x64 (`/O2 /std:c++20 /arch:AVX2 /EHsc /W4`, default `/fp:precise`).

### 3.1 Computation Speed

| Implementation | avg [µs/step] | p95 [µs/step] | 60 Hz Budget [%] | Time vs ATG | Throughput [nodes/sec] | NaN / Inf |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `pro_verlet_avx2_f32_iter1` | `77.63` | `115.40` | `0.466%` | `0.70x` (1.43x faster) | `2.576e+08` | NO |
| `atg_avx2_f32_rsqrt_20k` | `111.33` | `151.80` | `0.668%` | `1.00x` | `1.796e+08` | NO |
| `pro_xpbd_avx2_f32_sub2` | `163.34` | `243.30` | `0.980%` | `1.47x` (ATG 1.47x faster) | `1.224e+08` | NO |
| `pro_xpbd_avx2_f32_sub4` | `343.99` | `477.80` | `2.064%` | `3.09x` (ATG 3.09x faster) | `5.814e+07` | NO |

### 3.2 Physical Response & Extreme Stress Tests

| Implementation | Normal Max `\|d-L\|/L` [%] | Normal Mean / Peak Energy [J] | +2.0m Warp Peak Energy [J] | +2.0m Warp Settle | Extreme Parameter Stress |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `pro_verlet_avx2_f32_iter1` | `22.51%` | `146.24` / `1,238.61` | `4.78 MJ` | `2 frames` | `50x omega2`: stable (`1.18%` stretch, `NaN=NO`) |
| `pro_xpbd_avx2_f32_sub2` | `33.80%` | `2,119.20` / `5,497.09` | `4.37 MJ` | `6 frames` | `alpha=0`: unconditionally stable (`12.76%`, `NaN=NO`) |
| `pro_xpbd_avx2_f32_sub4` | `23.41%` | `5,994.38` / `12,834.81` | `6.29 MJ` | `8 frames` | `alpha=0`: unconditionally stable (`10.45%`, `NaN=NO`) |
| `atg_avx2_f32_rsqrt_20k` | `82.71%`\* | `252.37` / `329.68` | `3.32 kJ` | `113 frames` | `nu=5000 St`: pre-run CFL gate **`HOLD_BLOCKED`** (`NaN=NO`) |

\*See **Known Limitations** regarding inner compression measurement.  
**f32 vs f64 Precision:** Across all 20,000 nodes × 600 steps (12M node-steps), `atg_avx2_f32_rsqrt_20k` stays within **`0.012653 mm`** max L2 position error against the scalar `double` reference (`0.000427 mm` on the 3,000-node VRM bust benchmark).

---

## 4. Known Limitations

1. **Unilateral Outer-Only Stretch Clamp:** `atg_avx2_f32_rsqrt_20k` clamps outer stretch (`dist <= 1.12 * L`) but does not enforce an inner compression projection (`dist < L`). Under heavy collider pushout, inward compression contributes to `|d - L| / L` (`82.71%`). For inextensible cords or stiff garments, adding a bilateral projection pass or hybrid XPBD constraint is recommended.
2. **Explicit CFL Stability Bound:** Because viscous damping is integrated explicitly, regimes violating `dt < L_min² / (6 * nu)` require automatic substepping or are intentionally halted (`HOLD`) by the pre-execution CFL gate. Unlike XPBD (`alpha = 0`), explicit integration is not unconditionally stable without the CFL gate.
3. **Slow Warp Energy Decay Without Teleport Reset:** While ATG avoids the multi-megajoule velocity spike seen in position-differentiated solvers during an instantaneous `+2.0 m` teleport (`3.32 kJ` vs `4.37–6.29 MJ`), it takes longer (`113 frames`) to settle unless paired with a standard game-engine teleport reset.
4. **Platform Scope:** The included MP4 muxer/verifier (`mf_mp4_av_encoder.cpp`, `mf_mp4_verify_av.cpp`) targets Windows Media Foundation (x64 MSVC). The core simulation benchmarks use standard C++20 and AVX2 intrinsics (`<immintrin.h>`).

---

## 5. Build & Run Instructions (Windows / MSVC x64)

Open a **Visual Studio x64 Native Tools Command Prompt** in the repository root:

```bat
:: 1. 500-avatar (3,000-node) VRM 1.0 bust benchmark (f32 AVX2 vs f64 reference vs AoS baseline)
cl /nologo /O2 /std:c++20 /arch:AVX2 /EHsc /W4 /Fe:atg_softbody_dance500_bench.exe bench\atg_softbody_dance500_bench.cpp
atg_softbody_dance500_bench.exe

:: 2. 20,000-node frill-skirt + 4-species tail stress benchmark & binary frame dumper
cl /nologo /O2 /std:c++20 /arch:AVX2 /EHsc /W4 /Fe:atg_softbody_frill_tail_20k.exe bench\atg_softbody_frill_tail_20k.cpp
atg_softbody_frill_tail_20k.exe

:: 3. Fair 4-way AVX2 Pro Showdown (Verlet / XPBD sub2 / XPBD sub4 / ATG AVX2)
cl /nologo /O2 /std:c++20 /arch:AVX2 /EHsc /W4 /Fe:atg_softbody_pro_showdown_20k.exe bench\atg_softbody_pro_showdown_20k.cpp
atg_softbody_pro_showdown_20k.exe
```

To reproduce the 12-second 60 fps H.264 + AAC MP4 showdown video:

```bat
cl /nologo /O2 /std:c++20 /EHsc /W3 /Fe:bench\mf_mp4_av_encoder.exe bench\mf_mp4_av_encoder.cpp
cl /nologo /O2 /std:c++20 /arch:AVX2 /EHsc /W4 /Fe:bench\dump_4way_showdown.exe bench\dump_4way_showdown.cpp
cl /nologo /O2 /std:c++20 /arch:AVX2 /EHsc /W3 /Fe:bench\render_4way_showdown.exe bench\render_4way_showdown.cpp
bench\dump_4way_showdown.exe
bench\render_4way_showdown.exe
```

---

## 6. Repository Contents & Integrity

See [`SHA256SUMS.txt`](./SHA256SUMS.txt) for cryptographic checksums of all released source files, topology headers, and rendered MP4 artifacts.

## 7. License

Released under the [MIT License](./LICENSE). Copyright (c) 2026 Takehiro Otsu.
