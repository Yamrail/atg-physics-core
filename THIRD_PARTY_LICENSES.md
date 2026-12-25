# Third-Party Licenses (`THIRD_PARTY_LICENSES.md`)

> **Language Authority / 言語規定**: English is authoritative (Primary). Japanese below is a reference translation (Secondary) verified for semantic parity.  
> **Work Order**: `ATG_PHYSICS_CORE_PRERELEASE_AUDIT_DOCS_R002` | **Policy**: `staging/ATG_LICENSE_AUDIT_POLICY.md` | **Evidence**: `audit/third_party_inventory.json`

---

## English (Authoritative / Primary)

This document enumerates all third-party specifications, system libraries, offline development tools, motion assets, and quarantined VRM models identified in **AUDIT_A**. Self-authored declarations (`AGPL-3.0-or-later`) never overwrite third-party licenses.

### 1. Summary Inventory

| ID | Name | Version | Origin | Copyright Holder | License / SPDX | Bundled in Code Repo? | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `TP-002` | VRM 1.0 Specification (`VRMC_vrm`, `VRMC_springBone`, `VRMC_materials_mtoon`) | 1.0 | `github.com/vrm-c/vrm-specification` | VRM Consortium | Specification Reference Only (zero UniVRM code) | No | `VERIFIED_WITHIN_SCOPE` |
| `TP-003` | Khronos glTF 2.0 Specification | 2.0 | `registry.khronos.org/glTF/` | The Khronos Group Inc. | Specification Reference Only (zero external parser code) | No | `VERIFIED_WITHIN_SCOPE` |
| `TP-004` | PBD / XPBD Academic Literature | 2007 / 2016 | Academic papers (Müller et al., Macklin et al.) | Original authors | Algorithm Reference Only | No | `VERIFIED_WITHIN_SCOPE` |
| `TP-005` | MSVC Toolset & Windows SDK (Win32, D3D11, DXGI, DirectXMath, Media Foundation, PSAPI) | MSVC 14.51 / Win10-11 SDK | Microsoft Corporation | Microsoft Corporation | Proprietary (AGPLv3 §1 System Libraries) | No | `VERIFIED_WITHIN_SCOPE` |
| `TP-006` | Python 3.12 / NumPy / Pillow | 3.12 / 2.5.5 / 13.0.0 | PSF / PyPI | PSF / NumPy Developers / Jeffrey A. Clark & contributors | `PSF-2.0` / `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` / `MIT-CMU` | No | `VERIFIED_WITHIN_SCOPE` (Offline dev only) |
| `TP-007` | Quaternius Universal Animation Library Standard (`UAL1_Standard.fbx`) | `UAL1_Standard` | GitHub mirror `github.com/IAFahim/quaternius.universalAnimationLibrary.standard` | Quaternius (Public Domain Dedication) | `CC0-1.0` | **No** | `VERIFIED_NOT_BUNDLED_MIRROR_NOTED` (`A-HOLD-002` documented) |
| `TP-009` | BlendAI VRM Models (`deltamon_v1.2.vrm`, `deltamon_swimsuits_v1.2.vrm`) | v1.2 / v1.1 | Local human-supplied VRM files | BlendAI | VRM 1.0 Custom (`allowRedistribution=false`, `modification=prohibited`, `avatarPermission=onlyAuthor`, `commercialUsage=personalNonProfit`) | **No (Excluded)** | `ISOLATED_RIGHTS_HOLD` |
| `TP-010` | Historical Handoff ZIP (`atg_physics_core_v020_to_v034_handoff.zip`) | v0.2.0..v0.3.4 | User upload | Takehiro Otsu | `UNKNOWN_FOR_CURRENT_STAGING` | **No (Excluded)** | `ISOLATED_HOLD` |

> **Self-Authored Font (`TP-008`)**: `hud_font_5x7.hpp` is a self-authored 5×7 ASCII bitmap table (`AGPL-3.0-or-later`). Zero third-party `.ttf`/`.otf` fonts are bundled.

### 2. Quaternius CC0-1.0 Provenance & Mirror Note (`A-HOLD-002`)
- **Asset**: `UAL1_Standard.fbx` (`24,908,124 bytes`), used only in offline visual verification. **NOT bundled** in the GitHub code repository or RC staging package.
- **License File Verified**: Local `LICENSE` (`7,048 bytes`, `SHA-256: a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499`) verified verbatim as Creative Commons Zero v1.0 Universal (`CC0-1.0`, <https://creativecommons.org/publicdomain/zero/1.0/legalcode>).
- **Mirror Provenance Disclosure**: Acquired via third-party GitHub mirror (`https://github.com/IAFahim/quaternius.universalAnimationLibrary.standard`) rather than direct download from `quaternius.com`. While verbatim `CC0-1.0` text is verified and raw FBX is not redistributed in the code track, direct upstream provenance verification against `quaternius.com` is required before any future public redistribution of retargeted motion binaries. `CC0-1.0` does **not** override any VRM model license.

### 3. Offline Python Tooling (`TP-006`)
Not bundled in repository: **Python 3.12** (`PSF-2.0`), **NumPy 2.5.5** (`BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`), **Pillow 13.0.0** (`MIT-CMU`).

---

## 日本語（参考訳 / Secondary）

本書は **AUDIT_A** で特定した第三者仕様・システムライブラリ・オフライン開発ツール・モーション素材・隔離対象 VRM モデルの一覧です。自作コードの `AGPL-3.0-or-later` 宣言は第三者ライセンスを上書きしません。

### 1. 主な確認結果
- **仕様参照のみ（コード非流用）**: VRM 1.0 仕様（VRMコンソーシアム、`UniVRM` コード流用ゼロ）、glTF 2.0 仕様（Khronos Group）、PBD/XPBD 学術論文（アルゴリズム参照のみ）。
- **システム・開発ツール（非再配布）**: MSVC / Windows SDK（AGPLv3 §1 システムライブラリ例外）、Python 3.12 (`PSF-2.0`)・NumPy 2.5.5・Pillow 13.0.0（オフライン評価スクリプト用、リポジトリ非同梱）。
- **自作フォント (`TP-008`)**: `hud_font_5x7.hpp` は自作 5×7 ASCII ビットマップ表であり、第三者 `.ttf`/`.otf` フォントは一切非同梱。
- **Quaternius `CC0-1.0` モーションのミラー経由出自注記 (`A-HOLD-002`)**: `UAL1_Standard.fbx` は GitHub ミラー（`IAFahim/quaternius.universalAnimationLibrary.standard`）経由で取得し、同梱 `LICENSE`（`7,048 B`, SHA-256 `a2010f34...`）が `CC0-1.0` 原文であることを検証済みです。FBX 本体はコードリポジトリ非同梱ですが、将来リターゲット済みモーションデータを公開する場合は `quaternius.com` 一次配布元での直接照合を推奨します。また `CC0-1.0` は VRM モデルの権利を上書きしません。
- **隔離資産 (`TP-009`, `TP-010`)**: BlendAI 権利の VRM 2 モデル（`deltamon_v1.2.vrm`, `deltamon_swimsuits_v1.2.vrm`）および過去ハンドオフ ZIP は公開ステージングから厳格に除外されています（`RIGHTS_HOLD` / `HOLD`）。
