# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import json
import zipfile
from pathlib import Path

BASE = Path(r".")
WDIR = BASE / "bench" / "v049r4_visual_rebuild"
EV = WDIR / "evidence"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

ki_list = [
    {
        "id": "KI-001_NECKTIE_BEHAVIOR",
        "status": "KNOWN_LIMITATION_RETAINED",
        "symptom": "三角ネクタイの胸面からの浮き上がり・体ひねり時の横ズレ挙動",
        "handling": "修正対象外として保持。S06 および RESIDUAL_FAILURES で明示。"
    },
    {
        "id": "KI-002_CLOTH_TO_CLOTH_SELF_COLLISION_MISSING",
        "status": "KNOWN_LIMITATION_ADDED",
        "evidence_frame": "F0686 (T=11.43s) / MOTION: UAL_SPRINT->PUNCH_CROSS",
        "measured_context": "CONTACT_STATE: ALLOWED_STRUCTURAL_OVERLAP / PENETRATION_DEPTH_MM: 9.4 mm / UNRESOLVED: 1 / ATG-GEO-002: THIN_SHELL (SHELL_P95=26.038mm)",
        "symptom": "袖・腕周りの布地と胴体・腰回り布地との間など、布地同士（Cloth-to-Cloth）の接触・干渉が解決されていない",
        "handling": "改善済みとせず、薄膜・布地間接触の未対応領域として S06 および RESIDUAL_FAILURES へ明記する。"
    },
    {
        "id": "KI-003_SKIRT_LEG_PENETRATION",
        "status": "KNOWN_LIMITATION_ADDED",
        "evidence_frame": "F0476 (T=7.93s) / MOTION: UAL_JOG_FWD->INTERACT",
        "measured_context": "CONTACT_STATE: UNRESOLVED / PENETRATION_DEPTH_MM: 22.1 mm / UNRESOLVED: 2 / ORACLE: SHELL_PENETRATION",
        "symptom": "走行・歩行モーション時に太もも（脚部）がスカート表面を突き抜けて露出する",
        "handling": "UNRESOLVED / SHELL_PENETRATION のまま隠蔽せず開示する。"
    },
    {
        "id": "KI-004_UNDERLAYER_BLEED_THROUGH",
        "status": "KNOWN_LIMITATION_ADDED",
        "evidence_frame": "F0336 (T=5.60s) / MOTION: UAL_DANCE_LOOP->WALK",
        "measured_context": "BEFORE vs AFTER 比較にて L:65.9 mm -> R:22.1 mm（UNRESOLVED: L:38 -> R:3）へ軽減したが未解消",
        "symptom": "腰・スカート周辺で下層メッシュ（インナー／緑色パーツ等）の色・形状が表層へ突き抜けて露出する",
        "handling": "数値上は貫通量・未解決件数が減少しているが、視覚的な下層露出が残存するため完全解決とは主張しない（INV-005）。"
    }
]

(EV / "known_limitations_registry.json").write_text(
    json.dumps({"known_limitations_registry": ki_list}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

ce = json.loads((EV / "counterexample_registry.json").read_text(encoding="utf-8"))
existing_ids = {x["id"] for x in ce["counterexamples"]}
for k in ki_list:
    if k["id"] not in existing_ids:
        ce["counterexamples"].append({
            "id": k["id"], "status": k["status"],
            "evidence_frame": k.get("evidence_frame", ""),
            "measured_context": k.get("measured_context", ""),
            "description": k["symptom"], "handling": k["handling"]
        })
(EV / "counterexample_registry.json").write_text(json.dumps(ce, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

rep = (EV / "final_v049r4_rebuild_report.md").read_text(encoding="utf-8").strip()
if "KI-002_CLOTH_TO_CLOTH_SELF_COLLISION_MISSING" not in rep:
    rep += "\n\n## Known Limitations Registry (KI-001..KI-004)\n"
    for k in ki_list:
        ef = k.get("evidence_frame", "retained")
        rep += f"- **{k['id']}** (`{k['status']}`): {k['symptom']} ({ef}) — {k['handling']}\n"
    (EV / "final_v049r4_rebuild_report.md").write_text(rep + "\n", encoding="utf-8")

all_ev = sorted([p for p in EV.rglob("*") if p.is_file() and p.name != "V049R4_SHA256SUMS.txt"])
(EV / "V049R4_SHA256SUMS.txt").write_text(
    "\n".join(f"{sha256_file(p)}  {p.relative_to(EV).as_posix()}" for p in all_ev) + "\n", encoding="utf-8"
)

zp = WDIR / "ATG_PHYSICS_CORE_V049R4_GEMINI_VISUAL_EVIDENCE_RC.zip"
with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(EV.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(EV).as_posix())

print(f"UPDATED_R4_SEALED files={len(all_ev)+1} zip_kb={zp.stat().st_size // 1024} sha256={sha256_file(zp)}")
