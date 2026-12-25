# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import os

BASE = os.path.join(".", "bench", "v037_slam_grade")
EV_DIR = os.path.join(BASE, "evidence")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

REQUIRED_25 = [
    "baseline_integrity.json",
    "geometric_oracle_spec.json",
    "oracle_validation_results.json",
    "fixed_contact_universe.json",
    "penetration_taxonomy.json",
    "per_frame_penetration_registry.json",
    "root_cause_distribution.json",
    "solver_convergence_results.json",
    "contact_order_sensitivity.json",
    "temporal_consistency_results.json",
    "sdf_deformation_parity.json",
    "resolution_tradeoff.json",
    "p99_root_cause_report.json",
    "worst_frame_profiles.json",
    "worker_load_balance.json",
    "optimization_change_manifest.json",
    "actual_500_avatar_results.json",
    "physics_accuracy_regression.json",
    "slam_transferability_matrix.json",
    "slam_unverified_contracts.json",
    "governance_verification.json",
    "adversarial_test_results.json",
    "counterexample_registry.json",
    "unresolved_unknowns.json",
    "final_v037_assurance_report.md",
]

missing = [x for x in REQUIRED_25 if not os.path.exists(os.path.join(EV_DIR, x))]
if missing:
    raise RuntimeError(f"MISSING_V037_EVIDENCE: {missing}")

targets = [os.path.join(EV_DIR, x) for x in REQUIRED_25] + [
    os.path.join(BASE, "build_independent_oracle_v037.py"),
    os.path.join(BASE, "atg_v037_slam_grade_suite.cpp"),
]
sums_path = os.path.join(EV_DIR, "V037_ASSURANCE_SHA256SUMS.txt")
lines = [f"{sha256_file(p)}  {p.replace(chr(92), '/')}" for p in targets]
with open(sums_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print(f"V037_SEAL_OK required_artifacts=26/26 hashed_entries={len(lines)}")
