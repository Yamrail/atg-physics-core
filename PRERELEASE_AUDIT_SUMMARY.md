# Prerelease Audit & Approval Summary (`PRERELEASE_AUDIT_SUMMARY.md`)

> **Language Authority / 言語規定**: English is authoritative (Primary). Japanese below is a reference translation (Secondary) verified for semantic parity.  
> **Work Order**: `ATG_PHYSICS_CORE_PRERELEASE_PUBLISH_R003` | **Policy**: `ATG_LICENSE_AUDIT_POLICY.md` (`SHA-256: 485c43606cf074dc2a7d4a6a27b95458b870bca3832a1fb0cf5bb710ced25398`)  
> **Code Track Status**: **`APPROVED_BY_HUMAN`** (`HUMAN_OWNER` at `2026-12-25T23:16:00+09:00`) | **Media Track Status**: **`RIGHTS_HOLD`**

---

## English (Authoritative / Primary)

### 1. Final Gate Verdicts (R003)

| Gate | Final Verdict | Basis |
| :--- | :---: | :--- |
| **`G_A_THIRD_PARTY`** | **`VERIFIED_WITHIN_SCOPE`** | `80/80 (100.0%)` self-authored source files carry `SPDX-License-Identifier: AGPL-3.0-or-later`; zero UniVRM/Khronos/third-party font copying; Quaternius mirror provenance disclosed & FBX non-bundled; `ATG_LICENSE_AUDIT_POLICY.md` placed. |
| **`G_B_MODEL_USAGE`** | **`HOLD` (Media Track `RIGHTS_HOLD`)** | Zero `.vrm` binaries, zero derived mesh/SDF packs, and zero BlendAI videos/screenshots included in this repository. Model-derived media remains strictly under **`RIGHTS_HOLD`** (`B-HOLD-001`, `B-HOLD-002`). |
| **`G_C_TRIBUTE`** | **`VERIFIED_WITHIN_SCOPE`** | `C-HOLD-001` resolved and approved by `HUMAN_OWNER` at `2026-12-25T23:16:00+09:00`; JA (Primary) / EN (Secondary) parity and anti-endorsement verified. |
| **`G_D_CONSISTENCY`** | **`VERIFIED_WITHIN_SCOPE`** | Zero contradictions, zero local-path/secret leaks, 100.0% SPDX coverage, unaltered official GNU AGPLv3 (`LICENSE`, SHA-256 `d8a6cc31abc16b6748c7a21f21611f5a1ec33f67d22ca23d7da1c19b95496bee`), language authority parity verified. |
| **`G_E_RELEASE`** | **`APPROVED_BY_HUMAN_CODE_TRACK_ONLY`** | Code Prerelease Track approved for `Yamrail/atg-physics-core` (`prerelease: true`); Media Track strictly isolated under `RIGHTS_HOLD`. |

### 2. Known Physics Limitations Referenced (`KI-001`..`KI-004`)
- `KI-001_NECKTIE_BEHAVIOR`: Necktie floating / lateral shift (retained known limitation).
- `KI-002_CLOTH_TO_CLOTH_SELF_COLLISION_MISSING`: Cloth-to-cloth self-collision not implemented (`SHELL_P95 = 26.038 mm`).
- `KI-003_SKIRT_LEG_PENETRATION`: Thigh-through-skirt penetration under jog/sprint (`22.1 mm`, `SHELL_PENETRATION`).
- `KI-004_UNDERLAYER_BLEED_THROUGH`: Visual underlayer bleed-through remains despite depth reduction (`65.9 mm -> 22.1 mm`).

---

## 日本語（参考訳 / Secondary）

### 1. 最終ゲート判定（R003）
- **`G_A_THIRD_PARTY`**: **`VERIFIED_WITHIN_SCOPE`**（自作ソース 80/80 = 100.0% SPDX 付与済、第三者コード流用ゼロ、ポリシー配置済）。
- **`G_B_MODEL_USAGE`**: **`HOLD`（Media Track `RIGHTS_HOLD` 維持）**（VRM 本体・動画・スクショの混入ゼロを確認済。モデル由来メディアは引き続き `RIGHTS_HOLD` で隔離）。
- **`G_C_TRIBUTE`**: **`VERIFIED_WITHIN_SCOPE`**（`C-HOLD-001` は `HUMAN_OWNER` により `2026-12-25T23:16:00+09:00` に承認・解消済）。
- **`G_D_CONSISTENCY`**: **`VERIFIED_WITHIN_SCOPE`**（矛盾・機密漏洩・絶対パス漏洩ゼロ、無改変 GNU AGPLv3 確認済）。
- **`G_E_RELEASE`**: **`APPROVED_BY_HUMAN_CODE_TRACK_ONLY`**（コード・文書プレリリースのみ承認済、Media Track は公開禁止維持）。
