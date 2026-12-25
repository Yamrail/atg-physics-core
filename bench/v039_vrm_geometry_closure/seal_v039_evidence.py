# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import os

BASE = os.path.join(".", "bench", "v039_vrm_geometry_closure")
EV_DIR = os.path.join(BASE, "evidence")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

REQUIRED_21 = [
    "baseline_integrity.json",
    "oracle_freeze_manifest.json",
    "geometry_qualification.json",
    "semantic_mesh_registry.json",
    "contact_contract.json",
    "contact_pair_trace.json",
    "derived_geometry_manifest.json",
    "geometry_error_bounds.json",
    "historical_remeasurement.json",
    "residual_penetration_registry.json",
    "solver_correction_results.json",
    "causal_ablation_results.json",
    "motion_regression_results.json",
    "penetration_comparison.json",
    "actual_500_avatar_results.json",
    "performance_regression.json",
    "adversarial_verification_results.json",
    "counterexample_registry.json",
    "governance_verification.json",
    "unresolved_unknowns.json",
    "final_v039_vrm_closure_report.md",
]

missing = [x for x in REQUIRED_21 if not os.path.exists(os.path.join(EV_DIR, x))]
if missing:
    raise RuntimeError(f"MISSING_V039_EVIDENCE: {missing}")

targets = [os.path.join(EV_DIR, x) for x in REQUIRED_21] + [
    os.path.join(BASE, "freeze_v039_oracle_and_contract.py"),
    os.path.join(BASE, "atg_v039_vrm_closure_suite.cpp"),
]
sums_path = os.path.join(EV_DIR, "V039_VRM_CLOSURE_SHA256SUMS.txt")
lines = [f"{sha256_file(p)}  {p.replace(chr(92), '/')}" for p in targets]
with open(sums_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print(f"V039_SEAL_OK required_artifacts=22/22 hashed_entries={len(lines)}")
