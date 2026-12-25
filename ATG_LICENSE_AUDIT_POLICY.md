# ATG License & Rights Audit Policy (`ATG_LICENSE_AUDIT_POLICY.md`)

> **Language Authority / 言語規定**: English is the authoritative text (Primary). Japanese below is a reference translation (Secondary) verified for semantic parity.  
> **Governance**: `INGRIDGE_OS` | **Release Authority**: `HUMAN_ONLY` | **Policy ID**: `ATG_LICENSE_AUDIT_POLICY_V1_0`

---

## English (Authoritative / Primary)

### 1. Purpose & Scope
This policy governs licensing, third-party rights auditing, VRM model isolation, and acknowledgement hygiene for the **ATG Physics Core VRM-oriented GitHub Prerelease Candidate** (Unity Asset Store editions are explicitly out of scope).

### 2. Self-Authored Code Licensing Rules
1. **License Identifier**: All self-authored Core, Solver, and VRM compatibility adapter source files MUST be licensed under **`AGPL-3.0-or-later`**. The identifier `AGPL-3.0-only` is **rejected**.
2. **Verbatim License Text**: The repository root `LICENSE` file MUST contain the official, unmodified English text of the GNU Affero General Public License, Version 3. No custom translation may alter its legal effect.
3. **Per-File SPDX Headers**: 100% of self-authored source files staged for public distribution MUST carry `SPDX-License-Identifier: AGPL-3.0-or-later` and copyright attribution (`Copyright (C) 2026 Takehiro Otsu`). Third-party source files MUST NOT receive self-authored SPDX headers.
4. **Historical Transition**: Earlier copies of `v0.1.0-alpha` previously distributed under the MIT License remain governed by MIT for that tag (no retroactive revocation); this prerelease and subsequent releases transition to `AGPL-3.0-or-later`.
5. **Anti-Circumvention**: Technical boundaries (FFI, C ABI, IPC, DLL loading, process isolation) MUST NOT be asserted as proof of legal independence under GNU AGPLv3.

### 3. Three Independent Audit Tracks & Integrated Gates
- **AUDIT_A (`G_A_THIRD_PARTY`)**: Maintain a complete SBOM / third-party inventory distinguishing specification references (e.g., VRM 1.0, glTF 2.0) from code inclusion (e.g., UniVRM). Quarantine any asset with unknown origin or permission as `HOLD`.
- **AUDIT_B (`G_B_MODEL_USAGE`)**: Record rights holders, VRM metadata, and per-use-case permissions for every model used in testing. Third-party VRM binaries and derived mesh/SDF caches MUST NEVER be bundled. Non-bundling alone does NOT confer screenshot/video publication rights; any `UNKNOWN` media right MUST remain under **`RIGHTS_HOLD`**.
- **AUDIT_C (`G_C_TRIBUTE`)**: Strictly separate legally required notices (`LICENSE`, `COPYRIGHT`, `NOTICE`, `THIRD_PARTY_LICENSES.md`) from voluntary tribute (`TRIBUTE_AND_ACKNOWLEDGEMENTS.md`). Verify all names, roles, and citations against primary sources, prohibit endorsement/affiliation implications, and verify JA/EN semantic parity.
- **Gate D (`G_D_CONSISTENCY`)**: Verify zero contradictions across A/B/C boundaries and never promote `UNKNOWN` to `VERIFIED_WITHIN_SCOPE`.
- **Gate E (`G_E_RELEASE`)**: Final publication authority is strictly **`HUMAN_ONLY`**; automated `git push`, GitHub Release creation, and Hugging Face uploads are prohibited.

### 4. Language Authority Matrix
- **Unaltered Official Legal Text**: `LICENSE` (English GNU AGPLv3 verbatim).
- **Japanese Primary / English Secondary**: `TRIBUTE_AND_ACKNOWLEDGEMENTS.md`.
- **English Primary / Japanese Secondary**: `COPYRIGHT`, `NOTICE`, `THIRD_PARTY_LICENSES.md`, `THIRD_PARTY_RIGHTS_AUDIT.md`, `LICENSE_BOUNDARY.md`, `MODEL_USAGE_POLICY.md`, `PRERELEASE_AUDIT_SUMMARY.md`, and `ATG_LICENSE_AUDIT_POLICY.md`.

---

## 日本語（参考訳 / Secondary）

### 1. 目的および適用範囲
本ポリシーは、**ATG Physics Core VRM向けGitHubプレリリース公開候補**（Unity Asset Store版は対象外）におけるライセンス管理、第三者権利監査、VRMモデル隔離、および謝辞の衛生管理を規定します。

### 2. 自作コードのライセンス規定
1. **SPDX識別子**: 自作の Core・Solver・VRM互換アダプター等のソースファイルはすべて **`AGPL-3.0-or-later`** とし、`AGPL-3.0-only` は採択しません。
2. **公式原文の無改変収録**: `LICENSE` には GNU Affero General Public License v3 の公式英文全文を無改変で収録し、独自翻訳によって法的効力を変更しません。
3. **ファイル単位のSPDXヘッダ**: 公開ステージングされる自作ソースファイルの 100% に `SPDX-License-Identifier: AGPL-3.0-or-later` と著作権表示を付与します。第三者コードには付与しません。
4. **ライセンス移行注記**: 過去に MIT ライセンスで頒布された `v0.1.0-alpha` の既頒布コピーの権利は取り消さず、本プレリリース以降へ `AGPL-3.0-or-later` を適用します。
5. **技術境界の法的援用禁止**: FFI・IPC・プロセス分離等の技術的境界を、AGPLv3 上の法的独立性の証明として扱いません。

### 3. 三領域独立監査および統合ゲート
- **AUDIT_A (`G_A_THIRD_PARTY`)**: 仕様参照（VRM 1.0, glTF 2.0 等）とコード取り込み（UniVRM 等）を区別した台帳を作成し、出典・許諾不明資産は `HOLD` 隔離します。
- **AUDIT_B (`G_B_MODEL_USAGE`)**: 検証用VRMモデルのメタデータと用途別可否を記録し、モデル本体および派生幾何キャッシュを非同梱とします。非同梱のみで動画・スクショ公開許諾とはみなさず、`UNKNOWN` は **`RIGHTS_HOLD`** とします。
- **AUDIT_C (`G_C_TRIBUTE`)**: 法的必須表示と任意の敬意表明を厳格に分離し、一次資料照合・協賛誤認防止・和英意味一致を検証します。
- **Gate D / E**: 境界矛盾ゼロおよび `UNKNOWN` の `VERIFIED_WITHIN_SCOPE` 昇格禁止を確認し、最終公開承認は **`HUMAN_ONLY`**（自動公開禁止）とします。

### 4. 言語規定マトリクス
- **公式英文原文（無改変）**: `LICENSE`
- **和文（正）・英文（副）**: `TRIBUTE_AND_ACKNOWLEDGEMENTS.md`
- **英文（正）・和文（副）**: `COPYRIGHT`, `NOTICE`, `THIRD_PARTY_LICENSES.md`, `THIRD_PARTY_RIGHTS_AUDIT.md`, `LICENSE_BOUNDARY.md`, `MODEL_USAGE_POLICY.md`, `PRERELEASE_AUDIT_SUMMARY.md`, `ATG_LICENSE_AUDIT_POLICY.md`
