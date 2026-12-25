# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import os

BASE = os.path.join(".", "bench", "v036_penetration_correction")
EV_DIR = os.path.join(BASE, "evidence")
OUT_DIR = os.path.join(BASE, "out")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

REQUIRED_24 = [
    "baseline_integrity.json",
    "penetration_definition.md",
    "metric_validation_results.json",
    "per_node_penetration_trace.json",
    "mesh_semantic_inventory.json",
    "semantic_classification_evidence.json",
    "initial_state_validation.json",
    "coordinate_transform_parity.json",
    "sdf_integrity_results.json",
    "sdf_reference_geometry_results.json",
    "collision_target_matrix.json",
    "collision_exclusion_justification.json",
    "solver_correction_results.json",
    "contact_response_trace.json",
    "deformation_parity_results.json",
    "root_cause_matrix.json",
    "causal_ablation_results.json",
    "physics_regression_results.json",
    "actual_500_avatar_results.json",
    "governance_verification.json",
    "adversarial_test_results.json",
    "counterexample_registry.json",
    "unresolved_unknowns.json",
    "final_penetration_root_cause_report.md",
]

missing = [x for x in REQUIRED_24 if not os.path.exists(os.path.join(EV_DIR, x))]
if missing:
    raise RuntimeError(f"MISSING_REQUIRED_V036_EVIDENCE: {missing}")

mp4_path = os.path.join(OUT_DIR, "v036_before_after_m01_m06_1080p60.mp4")
targets = [os.path.join(EV_DIR, x) for x in REQUIRED_24] + [
    os.path.join(BASE, "rca_001_to_007_diagnostics.py"),
    os.path.join(BASE, "atg_v036_ablation_and_regression.cpp"),
    os.path.join(BASE, "make_v036_hud.py"),
    os.path.join(BASE, "render_v036_before_after.cpp"),
    mp4_path,
]

sums_path = os.path.join(EV_DIR, "V036_PENETRATION_CORRECTION_SHA256SUMS.txt")
lines = [f"{sha256_file(p)}  {p.replace(chr(92), '/')}" for p in targets]
with open(sums_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

mp4_size = os.path.getsize(mp4_path)
mp4_sha = sha256_file(mp4_path)
print(f"V036_SEAL_OK required_artifacts=25/25 hashed_entries={len(lines)} mp4_size={mp4_size} mp4_sha256={mp4_sha}")
