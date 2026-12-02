"""Bind the data ledgers, development manifests and frozen parent models before allocation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from weldstudy.xml_audit import sha256_file


def register(plan, audit, screening, candidate_view, policy, source_evidence, pair_evidence,
             pilot_work, scale_work, budget_work, short_plan, long_plan, output):
    design = json.loads(plan.read_text(encoding="utf-8"))
    ledgers = {"content_groups": screening / "private_reference/content_groups.jsonl",
               "source_evidence": source_evidence, "pair_evidence": pair_evidence,
               "policy": policy, "audit_images": audit / "images.jsonl",
               "candidate_manifest": candidate_view / "samples.csv",
               "pilot_manifest": pilot_work / "view/samples.csv", "scale_manifest": scale_work / "view/samples.csv"}
    parents = {}
    for work, recipe in ((scale_work, short_plan), (budget_work, long_plan)):
        expected = json.loads(recipe.read_text(encoding="utf-8"))
        freeze = work / "run/outputs_frozen.json"
        record = json.loads(freeze.read_text(encoding="utf-8"))
        locks = record["locked_inputs"]
        if (record["study_id"] != expected["study_id"]
                or record["study_id"] != design["source_studies"][str(expected["updates"])]
                or locks["plan_sha256"] != sha256_file(recipe)
                or locks["input_seal_sha256"] != sha256_file(work / "input_seal.json")
                or any(sha256_file(work / "run" / file) != digest for file, digest in record["files"].items())):
            raise ValueError("Parent matrix conflicts with its registered inputs or outputs")
        parents[record["study_id"]] = {"matrix_sha256": sha256_file(freeze), "frozen_utc": record["frozen_utc"],
                                       "input_seal_sha256": locks["input_seal_sha256"], "plan_sha256": locks["plan_sha256"]}
    result = {"study_id": design["study_id"], "plan_sha256": sha256_file(plan), "parents": parents,
              "inputs_sha256": {name: sha256_file(path) for name, path in ledgers.items()},
              "registered_utc": datetime.now(timezone.utc).isoformat()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "audit", "screening", "candidate-view", "policy", "source-evidence", "pair-evidence",
                 "pilot-work", "scale-work", "budget-work", "short-plan", "long-plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    register(**vars(parser.parse_args()))
