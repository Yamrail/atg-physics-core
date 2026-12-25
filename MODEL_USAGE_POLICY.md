# Model Usage & Rights Isolation Policy (`MODEL_USAGE_POLICY.md`)

> **Language Authority / 言語規定**: English is authoritative (Primary). Japanese below is a reference translation (Secondary) verified for semantic parity.  
> **Work Order**: `ATG_PHYSICS_CORE_PRERELEASE_AUDIT_DOCS_R002` | **Evidence**: `audit/model_usage_ledger.json`, `audit/audit_b_verdict.json`  
> **Gate Verdict (`G_B_MODEL_USAGE`)**: **`HOLD`** (`media_track_release_status = RIGHTS_HOLD`)

---

## English (Authoritative / Primary)

### 1. Core Principles
1. **Strict Non-Bundling**: Third-party `.vrm` binaries and derived geometry/SDF caches (`deltamon_v12_d3d11_pack.bin`, baked SDF grids) MUST NEVER be committed to Git, included in GitHub Releases, or packaged into public archives.
2. **Non-Bundling ≠ Media Publication Permission**: Excluding a `.vrm` file does **NOT** authorize public distribution of screenshots, rendered videos, or reconstructible geometry derived from that model.
3. **Fail-Closed `UNKNOWN` Rule**: Whenever public media permission is `UNKNOWN` or lacks verified written authorization from the rights holder, all affected outputs remain quarantined under **`RIGHTS_HOLD`**.

### 2. Automated Non-Bundling Verification
- `ATG_PHYSICS_CORE_V049R4_GEMINI_VISUAL_EVIDENCE_RC.zip`: `0` `.vrm` files, `0` derived mesh/SDF binary packs (`non_bundled_verified = true`).
- `ATG_PHYSICS_CORE_V049R3_QUATERNIUS_TOON_RC.zip`: `0` `.vrm` files, `0` derived mesh/SDF binary packs (`non_bundled_verified = true`).
- `ATG_PHYSICS_CORE_PRERELEASE_AUDIT_DOCS_RC.zip` & `./release/`: `0` `.vrm` files.

### 3. Model-by-Model Permission Matrix

#### 3.1 `deltamon_v1.2.vrm` (`MOD-001`, Primary Normal-Outfit Verification Model)
- **Name / Version**: デルタもんVRM1.0 (`v1.2`, VRM 1.0) | **Rights Holder**: `BlendAI` (`https://vrm.dev/licenses/1.0/`)
- **Identity**: `34,023,676 bytes`, `SHA-256: 6113a94b80d2185a191067e80a6812bf6a73ffb27a4c81c67ab4d0ecd49b898b`
- **VRM Metadata**: `allowRedistribution=false`, `modification=prohibited`, `avatarPermission=onlyAuthor`, `commercialUsage=personalNonProfit`, `creditNotation=required`

| Use Case | Verdict | Handling |
| :--- | :--- | :--- |
| Local non-commercial technical verification | `PERMITTED_LOCAL_ONLY` | Local `.gitignore`d isolation; original bytes immutable |
| Commercial usage | **`PROHIBITED`** | `commercialUsage=personalNonProfit` |
| Model modification | **`PROHIBITED`** | `modification=prohibited` |
| Model binary redistribution | **`PROHIBITED`** | `allowRedistribution=false` (Verified NOT bundled) |
| Public screenshots & videos (`v0.4.9 R2/R3/R4` MP4s/PNGs) | **`UNKNOWN` → `RIGHTS_HOLD`** | `avatarPermission=onlyAuthor` & `commercialUsage=personalNonProfit`; no written BlendAI clearance on file (`B-HOLD-001`) |
| Derived geometry/SDF binary caches | **`PROHIBITED` → `ISOLATED_LOCAL_ONLY`** | Reconstructible mesh derivative (`B-HOLD-002`) |
| Aggregate scalar numerical metrics (JSON/tables) | `CONDITIONAL_REVIEW` | No geometry/texture embedded; credit `BlendAI / デルタもんVRM1.0` required if model is named |

#### 3.2 `deltamon_swimsuits_v1.2.vrm` (`MOD-002`, Excluded Historical v0.3.4 Model)
- **Name / Version**: デルタもん(スク水) (`v1.1`, VRM 1.0) | **Rights Holder**: `BlendAI` | `50,534,432 bytes`, `SHA-256: e21d418f6d3e2dc1ae00760ac4814baf6ca4bf1e622f0c2682565bd8e4e9daee`
- **Status**: Identical restrictive metadata; excluded from v0.3.5+ primary tests and all public archives (`RIGHTS_HOLD`).

#### 3.3 Procedural Synthetic Benchmark Topologies (`MOD-003`)
- Self-authored C++ mathematical topologies (`atg_softbody_bench_topology.hpp`, 6-node / 40-node procedural benchmarks), Copyright Takehiro Otsu → **`VERIFIED_WITHIN_SCOPE`** under the applicable code license.

### 4. Unblock Conditions for Public Media Track
To lift `RIGHTS_HOLD` on public demonstration videos/screenshots, the human project owner must either: (1) obtain explicit written publication clearance from `BlendAI` (or verify an official BlendAI guideline expressly permitting public benchmark video release), **OR** (2) re-render public videos using a `CC0-1.0` or explicitly public-distribution-permitted VRM model.

---

## 日本語（参考訳 / Secondary）

### 1. 基本原則および非同梱検証
- 第三者 VRM モデル本体および派生幾何・SDF バイナリキャッシュは、Git・GitHub Release・公開アーカイブへ一切同梱しません（全 RC ZIP および `./release/` にて `.vrm` 0 件を自動検証済み）。
- **非同梱は動画・スクショ公開許諾を意味しません**。権利者の明示許諾が確認できない用途（`UNKNOWN`）はすべて **`RIGHTS_HOLD`** として隔離します。

### 2. モデル別許諾状況と解除条件
- **`deltamon_v1.2.vrm` / `deltamon_swimsuits_v1.2.vrm`（権利者: BlendAI）**: 再配布禁止・改変禁止・`avatarPermission=onlyAuthor`・`commercialUsage=personalNonProfit`・クレジット表記必須。これらを描画した `v0.4.9 R2/R3/R4` 動画・スクショは **`UNKNOWN` → `RIGHTS_HOLD`**（`B-HOLD-001`）、派生幾何キャッシュはローカル永久隔離（`B-HOLD-002`）を維持します。
- **自作プロシージャル検証モデル（`MOD-003`）**: 自作数理形状であり `VERIFIED_WITHIN_SCOPE`。
- **メディアトラック解除条件**: BlendAI からの明示的な書面許諾（または公式ガイドラインでの明示的許容確認）を取得するか、`CC0-1.0` 等の公開許諾明確な VRM モデルへ差し替えて再レンダリングする必要があります。
