# License Boundary Matrix (`LICENSE_BOUNDARY.md`)

> **Language Authority / 言語規定**: English is authoritative (Primary). Japanese below is a reference translation (Secondary) verified for semantic parity.  
> **Work Order**: `ATG_PHYSICS_CORE_PRERELEASE_AUDIT_DOCS_R002` | **Policy**: `staging/ATG_LICENSE_AUDIT_POLICY.md` | **Gate (`G_D_CONSISTENCY`)**: **`VERIFIED_WITHIN_SCOPE`**

---

## English (Authoritative / Primary)

### 1. Boundary Matrix

| Domain / Artifact Class | Governing License / Policy | Legal Effect | Bundled in Code Repo? | Override Permitted? | R002 Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Self-Authored Core, Solver, VRM Compat Adapter (`adapters/vrm_compat`), Benchmarks, Renderers, `hud_font_5x7.hpp` (`staging/src/`, 80/80 files)** | **`AGPL-3.0-or-later`** (Verbatim GNU AGPLv3 in `LICENSE`; `AGPL-3.0-only` rejected) | Legally binding copyleft license | Yes (upon human approval) | No | `HOLD_UNTIL_HUMAN_SIGN_OFF` (`SPDX 100%`) |
| **Historical `v0.1.0-alpha` Tag (`release/github_v0.1.0-alpha/`)** | `MIT` (as previously distributed) | Remains MIT for already-distributed copies (no retroactive revocation) | Historical tag only | No | Preserved read-only |
| **VRM 1.0 & glTF 2.0 Specifications** | Public specifications (reference only; zero UniVRM/Khronos code) | Specification reference only | No | N/A | `VERIFIED_WITHIN_SCOPE` |
| **MSVC / Windows SDK / Python / NumPy / Pillow** | OS System Libraries (AGPLv3 §1) / Permissive offline dev tools | External toolchain / runtime | No | No | `VERIFIED_WITHIN_SCOPE` |
| **Quaternius `UAL1_Standard.fbx`** | `CC0-1.0` (GitHub mirror provenance disclosed) | Public domain dedication (motion data only) | No | Does NOT override VRM model terms | `VERIFIED_NOT_BUNDLED_MIRROR_NOTED` |
| **Third-Party VRM Models (`deltamon_v1.2.vrm`, `deltamon_swimsuits_v1.2.vrm`)** | **VRM 1.0 / BlendAI Terms** (`allowRedistribution=false`, `modification=prohibited`, `avatarPermission=onlyAuthor`, `commercialUsage=personalNonProfit`) | Legally binding third-party rights | **Strictly Excluded** | **NEVER** overwritten by AGPLv3 | `ISOLATED_RIGHTS_HOLD` |
| **Model-Rendered Videos, Screenshots & Derived Mesh/SDF Caches** | Governed by BlendAI + `MODEL_USAGE_POLICY.md` | Requires explicit rights clearance | **Strictly Excluded** | Non-bundling of `.vrm` does NOT grant rights | **`RIGHTS_HOLD`** (`B-HOLD-001`, `B-HOLD-002`) |
| **Voluntary Tribute (`TRIBUTE_AND_ACKNOWLEDGEMENTS.md`)** | Non-binding voluntary statement (JA Primary / EN Secondary) | **No legal effect**; no endorsement; does NOT alter `LICENSE` | Yes | Cannot modify `LICENSE` or `NOTICE` | `PARTIAL` (`C-HOLD-001` owner review) |

### 2. Mandatory Legal Boundaries & License Transition Rules
1. **License Transition (`v0.1.0-alpha` MIT → `AGPL-3.0-or-later`)**: Copies of `v0.1.0-alpha` previously distributed under the MIT License retain their MIT rights without revocation. This VRM-oriented prerelease candidate and subsequent releases transition to `AGPL-3.0-or-later`.
2. **No Third-Party License Overwrite**: Self-authored `AGPL-3.0-or-later` declarations never override third-party libraries, specifications, or VRM model terms.
3. **No FFI / IPC Legal Independence Claim**: Technical boundaries (FFI, C ABI, DLLs, IPC, process separation) are **NOT** treated as proof of legal independence under GNU AGPLv3.
4. **Official English AGPLv3 Supremacy**: Only the unaltered English text in `LICENSE` is legally binding; no translation modifies its legal effect.
5. **Two-Track Release Separation**: The **Code Track** (`HOLD_UNTIL_HUMAN_SIGN_OFF`, zero VRM binaries/media) is strictly separated from the **Media Track** (`RIGHTS_HOLD`). Unity Asset Store editions are out of scope.

---

## 日本語（参考訳 / Secondary）

### 1. 境界ルールとライセンス移行注記
- **自作コード（80/80 ファイル SPDX 100% 付与済）**: `AGPL-3.0-or-later` を適用（`AGPL-3.0-only` は不採択）。公式英文 `LICENSE` のみが法的効力を持ち、和文参考訳で効力を変更しません。
- **ライセンス移行注記（MIT → AGPL-3.0-or-later）**: 既に MIT ライセンスで頒布された `v0.1.0-alpha` コピーの権利は取り消さず、本プレリリース候補以降へ `AGPL-3.0-or-later` を適用します。
- **第三者権利の非上書き・FFI/IPC 非免責**: 自作コードの宣言で第三者ライブラリや VRM モデル規約を上書きせず、FFI・IPC・プロセス分離を AGPLv3 上の法的独立性の証明として扱いません。
- **2トラック分離**: コードトラック（`HOLD_UNTIL_HUMAN_SIGN_OFF`、VRM・動画非同梱）とモデル由来メディアトラック（`RIGHTS_HOLD`）を厳格に分離します。任意の敬意宣言（`TRIBUTE_AND_ACKNOWLEDGEMENTS.md`、和文正・英文副）は法的効力を持たず、`LICENSE`・`NOTICE` を改変しません。
