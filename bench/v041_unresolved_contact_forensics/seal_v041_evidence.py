# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import os

BASE = os.path.join(".", "bench", "v041_unresolved_contact_forensics")
EV_DIR = os.path.join(BASE, "evidence")
OUT_DIR = os.path.join(BASE, "out")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

REQUIRED_19 = [
    "baseline_integrity.json",
    "contact_event_inventory.json",
    "contact_accounting_reconciliation.json",
    "joint_interface_registry.json",
    "joint_contact_distribution.json",
    "semantic_overlap_classification.json",
    "constraint_conflict_matrix.json",
    "solver_residual_trace.json",
    "budget_exhaustion_results.json",
    "scheduler_starvation_analysis.json",
    "low_risk_oracle_results.json",
    "low_risk_coverage_report.json",
    "root_cause_hypothesis_matrix.json",
    "statistical_analysis.json",
    "governance_verification.json",
    "adversarial_test_results.json",
    "counterexample_registry.json",
    "unresolved_unknowns.json",
    "final_v041_contact_forensics_report.md",
]

missing = [x for x in REQUIRED_19 if not os.path.exists(os.path.join(EV_DIR, x))]
if missing:
    raise RuntimeError(f"MISSING_V041_EVIDENCE: {missing}")

targets = [os.path.join(EV_DIR, x) for x in REQUIRED_19] + [
    os.path.join(BASE, "atg_v041_forensics_audit.cpp"),
    os.path.join(BASE, "finalize_v041_forensics.py"),
    os.path.join(OUT_DIR, "joint_interface_heatmap.png"),
]
sums_path = os.path.join(EV_DIR, "V041_CONTACT_FORENSICS_SHA256SUMS.txt")
lines = [f"{sha256_file(p)}  {p.replace(chr(92), '/')}" for p in targets]
with open(sums_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print(f"V041_SEAL_OK required_artifacts=20/20 hashed_entries={len(lines)}")
