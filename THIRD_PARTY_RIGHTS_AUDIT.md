# Third-Party Rights Audit Report (`THIRD_PARTY_RIGHTS_AUDIT.md`)

> **Language Authority / 言語規定**: English is authoritative (Primary). Japanese below is a reference translation (Secondary) verified for semantic parity.  
> **Work Order**: `ATG_PHYSICS_CORE_PRERELEASE_AUDIT_DOCS_R002` | **Policy**: `staging/ATG_LICENSE_AUDIT_POLICY.md` | **Evidence**: `audit/third_party_inventory.json`, `audit/audit_a_verdict.json`  
> **Gate Verdict (`G_A_THIRD_PARTY`, Code Track)**: **`VERIFIED_WITHIN_SCOPE`** (All R001 Code-Track Audit A holds `A-HOLD-001`, `A-HOLD-002`, `A-HOLD-003` remediated; restricted VRM models remain isolated under `RIGHTS_HOLD`)

---

## English (Authoritative / Primary)

### 1. Audit Scope & Programmatic Verification
1. **Clean-Room Source Scan**: Scanned all `80` self-authored `.cpp`, `.hpp`, `.h`, and `.py` files across `assets/` and `bench/`. Confirmed zero UniVRM (C#/Unity) code, zero `tinygltf`/`cgltf`/`nlohmann/json` headers, zero third-party `.ttf`/`.otf` fonts, and zero redistributed Microsoft Windows SDK headers or binaries.
2. **SPDX Header Remediation (`A-HOLD-001` → `RESOLVED`)**: Staged all `80` self-authored source files into `staging/src/` (preserving read-only historical archives untouched) and programmatically inserted `SPDX-License-Identifier: AGPL-3.0-or-later` and `Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)` headers. Automated verification confirmed **`80 / 80 (100.0%)`** coverage; zero third-party files received self-authored headers.
3. **Quaternius Mirror Provenance Disclosure (`A-HOLD-002` → `DOCUMENTED_AND_NON_BUNDLED`)**: Confirmed `UAL1_Standard.fbx` is NOT bundled in the code track; explicitly disclosed its GitHub mirror origin (`IAFahim/quaternius.universalAnimationLibrary.standard`) and verified verbatim `CC0-1.0` `LICENSE` (`SHA-256: a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499`) in both `THIRD_PARTY_LICENSES.md` and this report, noting direct `quaternius.com` verification is required before any future public redistribution of retargeted motion caches.
4. **Local Policy Document Placement (`A-HOLD-003` → `RESOLVED`)**: Placed `staging/ATG_LICENSE_AUDIT_POLICY.md` under repository management and bound its path and SHA-256 hash in `audit/third_party_inventory.json` and `audit/audit_a_verdict.json`.
5. **Verbatim GNU AGPLv3 Verification**: Confirmed `staging/LICENSE` is byte-identical to the official FSF GNU AGPLv3 text (`34,020 bytes`, `SHA-256: d8a6cc31abc16b6748c7a21f21611f5a1ec33f67d22ca23d7da1c19b95496bee`).

### 2. Quarantined / Isolated Assets (Excluded from Staging & RC Archive)

| Asset | Quarantine Status | Reason |
| :--- | :--- | :--- |
| `deltamon_v1.2.vrm` (`BlendAI`) | **EXCLUDED / `RIGHTS_HOLD`** | `allowRedistribution=false`, `modification=prohibited`, `avatarPermission=onlyAuthor` |
| `deltamon_swimsuits_v1.2.vrm` (`BlendAI`) | **EXCLUDED / `RIGHTS_HOLD`** | Same restrictive VRM 1.0 metadata |
| `atg_physics_core_v020_to_v034_handoff.zip` | **EXCLUDED / `HOLD`** | Historical upload excluded from current AGPLv3 staging scope |

### 3. Remediation Status Summary

| Hold ID | R001 Status | R002 Status | Resolution Evidence |
| :--- | :---: | :---: | :--- |
| `A-HOLD-001` | `HOLD` | **`RESOLVED`** | `80 / 80 (100.0%)` staged self-authored sources in `staging/src/` verified with `SPDX-License-Identifier: AGPL-3.0-or-later`. |
| `A-HOLD-002` | `REVIEW` | **`DOCUMENTED`** | Mirror provenance (`IAFahim/...`) explicitly disclosed; raw FBX not bundled in code track; upstream check required if motion caches are ever published. |
| `A-HOLD-003` | `UNKNOWN` | **`RESOLVED`** | `staging/ATG_LICENSE_AUDIT_POLICY.md` placed under repo control and hash-bound in `audit/audit_a_verdict.json`. |

---

## 日本語（参考訳 / Secondary）

### 1. 監査範囲および機械検証結果
- **クリーンルーム実装確認**: 自作ソース 80 ファイルを全件スキャンし、UniVRM・glTF 外部パーサ・第三者フォント・Windows SDK バイナリの流用・同梱がゼロであることを確認しました。
- **`A-HOLD-001` 解消（SPDX 100% 付与）**: 過去証跡の不変性を保持したまま自作ソース全 80 ファイルを `staging/src/` へステージングし、**80/80（100.0%）** へ `SPDX-License-Identifier: AGPL-3.0-or-later` と著作権ヘッダを一括付与・自動検証しました（第三者コードへの誤付与ゼロ）。
- **`A-HOLD-002` 出自注記明記**: Quaternius `UAL1_Standard.fbx`（`CC0-1.0` 原文検証済）がコードリポジトリ非同梱であること、および GitHub ミラー経由の取得経緯を本書と `THIRD_PARTY_LICENSES.md` に明記しました。
- **`A-HOLD-003` 解消（ポリシー配置）**: `staging/ATG_LICENSE_AUDIT_POLICY.md` をリポジトリ管理下へ配置し、監査台帳から参照パスおよび SHA-256 を確定しました。
- **隔離資産**: BlendAI 権利の VRM 2 モデルおよび過去ハンドオフ ZIP は公開ステージングから厳格に除外されています。
- **Gate A 判定（コードトラック）**: **`VERIFIED_WITHIN_SCOPE`**（メディアトラックの `RIGHTS_HOLD` および全体の `HOLD / HUMAN_ONLY` は維持）。
