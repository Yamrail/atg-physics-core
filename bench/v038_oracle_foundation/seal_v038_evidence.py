# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import os

BASE = os.path.join(".", "bench", "v038_oracle_foundation")
EV_DIR = os.path.join(BASE, "evidence")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

REQUIRED_18 = [
    "baseline_integrity.json",
    "historical_oracle_audit.json",
    "oracle_claim_traceability.json",
    "analytic_reference_results.json",
    "topology_inventory.json",
    "semantic_geometry_registry.json",
    "fixed_pair_audit.json",
    "qualified_contact_universe.json",
    "multi_oracle_agreement.json",
    "oracle_disagreement_registry.json",
    "historical_metric_reclassification.json",
    "oracle_falsification_results.json",
    "numerical_error_bounds.json",
    "temporal_contact_results.json",
    "slam_oracle_transferability.json",
    "counterexample_registry.json",
    "unresolved_unknowns.json",
    "final_oracle_foundation_report.md",
]

missing = [x for x in REQUIRED_18 if not os.path.exists(os.path.join(EV_DIR, x))]
if missing:
    raise RuntimeError(f"MISSING_V038_EVIDENCE: {missing}")

targets = [os.path.join(EV_DIR, x) for x in REQUIRED_18] + [
    os.path.join(BASE, "reconstruct_and_falsify_oracle_v038.py"),
]
sums_path = os.path.join(EV_DIR, "V038_ORACLE_FOUNDATION_SHA256SUMS.txt")
lines = [f"{sha256_file(p)}  {p.replace(chr(92), '/')}" for p in targets]
with open(sums_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print(f"V038_SEAL_OK required_artifacts=19/19 hashed_entries={len(lines)}")
