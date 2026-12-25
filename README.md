# ATG Physics Core (VRM-Oriented Code Prerelease `v0.4.9-prerelease.1`)

- **License (Self-Authored Code)**: **`AGPL-3.0-or-later`** (See [`LICENSE`](LICENSE) for the unaltered official GNU AGPLv3 text, and [`COPYRIGHT`](COPYRIGHT) / [`LICENSE_BOUNDARY.md`](LICENSE_BOUNDARY.md)).
- **Historical Transition Note**: Earlier `v0.1.0-alpha` copies distributed under the MIT License remain governed by MIT without retroactive revocation. This VRM-oriented prerelease candidate and subsequent releases transition to `AGPL-3.0-or-later`.
- **Scope**: Code & audit documentation prerelease only (Unity Asset Store edition is out of scope).
- **VRM Model & Media Isolation (`RIGHTS_HOLD`)**: Third-party VRM models (including `deltamon_v1.2.vrm` / `deltamon_swimsuits_v1.2.vrm`, Copyright BlendAI), derived mesh/SDF binary caches, and model-rendered videos/screenshots are **strictly excluded** from this repository and remain under **`RIGHTS_HOLD`**. See [`MODEL_USAGE_POLICY.md`](MODEL_USAGE_POLICY.md).
- **Tribute & Acknowledgements**: See [`TRIBUTE_AND_ACKNOWLEDGEMENTS.md`](TRIBUTE_AND_ACKNOWLEDGEMENTS.md) (Japanese Primary / English Secondary) for our tribute to Hiroko Ashiyama (VN3 License founder) and acknowledgements to the VRM Consortium, Khronos Group, prior physics researchers, and Quaternius.

## Governance & Audit Gate Status (`R003`)
| Gate | Status | Reference |
| :--- | :---: | :--- |
| `G_A_THIRD_PARTY` | `VERIFIED_WITHIN_SCOPE` | [`THIRD_PARTY_RIGHTS_AUDIT.md`](THIRD_PARTY_RIGHTS_AUDIT.md), [`audit/audit_a_verdict.json`](audit/audit_a_verdict.json) |
| `G_B_MODEL_USAGE` | `HOLD` (`Media Track = RIGHTS_HOLD`) | [`MODEL_USAGE_POLICY.md`](MODEL_USAGE_POLICY.md), [`audit/audit_b_verdict.json`](audit/audit_b_verdict.json) |
| `G_C_TRIBUTE` | `VERIFIED_WITHIN_SCOPE` (`C-HOLD-001` approved) | [`TRIBUTE_AND_ACKNOWLEDGEMENTS.md`](TRIBUTE_AND_ACKNOWLEDGEMENTS.md), [`audit/audit_c_verdict.json`](audit/audit_c_verdict.json) |
| `G_D_CONSISTENCY` | `VERIFIED_WITHIN_SCOPE` | [`LICENSE_BOUNDARY.md`](LICENSE_BOUNDARY.md), [`audit/integrated_gate_verdict.json`](audit/integrated_gate_verdict.json) |
| `G_E_RELEASE` | `APPROVED_BY_HUMAN_CODE_TRACK_ONLY` | [`PRERELEASE_AUDIT_SUMMARY.md`](PRERELEASE_AUDIT_SUMMARY.md) |

## Known Physics Limitations (`KI-001`–`KI-004`, Not Claimed Fixed)
- **`KI-001_NECKTIE_BEHAVIOR`**: Necktie floating / lateral shift under torso twist (retained known limitation).
- **`KI-002_CLOTH_TO_CLOTH_SELF_COLLISION_MISSING`**: Cloth-to-cloth self-collision not implemented (`SHELL_P95 = 26.038 mm`).
- **`KI-003_SKIRT_LEG_PENETRATION`**: Thigh-through-skirt penetration under jog/sprint (`22.1 mm`, `SHELL_PENETRATION`).
- **`KI-004_UNDERLAYER_BLEED_THROUGH`**: Visual underlayer bleed-through remains despite depth reduction (`65.9 mm -> 22.1 mm`).

## Documentation Index
- [`LICENSE`](LICENSE) — Official GNU AGPLv3 (unaltered)
- [`COPYRIGHT`](COPYRIGHT) — Self-authored copyright & MIT -> AGPLv3 transition notice
- [`NOTICE`](NOTICE) — Legally required notices (separated from voluntary tribute)
- [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) — Third-party specification/tool/asset licenses
- [`THIRD_PARTY_RIGHTS_AUDIT.md`](THIRD_PARTY_RIGHTS_AUDIT.md) — Audit A findings & clean-room verification
- [`TRIBUTE_AND_ACKNOWLEDGEMENTS.md`](TRIBUTE_AND_ACKNOWLEDGEMENTS.md) — Voluntary tribute & acknowledgements (JA primary / EN secondary)
- [`LICENSE_BOUNDARY.md`](LICENSE_BOUNDARY.md) — Code vs. VRM model vs. tribute boundary matrix
- [`MODEL_USAGE_POLICY.md`](MODEL_USAGE_POLICY.md) — VRM non-bundling & `RIGHTS_HOLD` policy
- [`ATG_LICENSE_AUDIT_POLICY.md`](ATG_LICENSE_AUDIT_POLICY.md) — Repository license & rights audit policy
- [`PRERELEASE_AUDIT_SUMMARY.md`](PRERELEASE_AUDIT_SUMMARY.md) — Final R003 audit & approval summary
- [`README_ja.md`](README_ja.md) — Japanese overview
