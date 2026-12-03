"""Run the registered within-receipt matrix with only the sealed training view readable."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.run_fixed_corpus_isolated import profile_entry
from scripts.run_receipt_holdout import PROBE
from weldstudy.receipt_holdout import now, publish_json, read
from weldstudy.xml_audit import sha256_file


def launch(plan_path, work, private, source, reference, check_only=False):
    repo = Path.cwd().resolve()
    plan_path, work, private, source, reference = [
        p.resolve() for p in (plan_path, work, private, source, reference)]
    view, seal, output = work / "train/view", work / "train/input_seal.json", work / "train/run"
    split = private / "split_verification.json"
    plan = read(plan_path)
    seal_record = read(seal)
    allocation_path = private / "allocation.json"
    allocation, verification = read(allocation_path), read(split)
    if (verification["allocation_sha256"] != sha256_file(allocation_path)
            or not verification["all_intersections_zero"] or not verification["all_opaque_orders_replayed"]
            or verification["final_references_opened"]
            or verification["model_array_hashes_verified"] != sum(allocation["role_counts"].values())
            or allocation["input_seal_sha256"]["train"] != sha256_file(seal)):
        raise ValueError("Training requires the independently verified allocation and its original seal")
    if (plan["study_id"] != "RC-M01" or plan["study_id"] != seal_record["study_id"]
            or sha256_file(plan_path) != seal_record["plan_sha256"]
            or sha256_file(view / "samples.csv") != seal_record["manifest_sha256"]):
        raise ValueError("Training plan or sample manifest differs from the sealed allocation")

    first = next((view / "arrays").glob("*.npy"))
    inputs = [plan_path, seal, view / "samples.csv", first]
    blocked = {
        "calibration_manifest": work / "calibration/view/samples.csv",
        "final_manifest": work / "final/view/samples.csv",
        "calibration_array": next((work / "calibration/view/arrays").glob("*.npy")),
        "final_array": next((work / "final/view/arrays").glob("*.npy")),
        "reference_table": reference,
        "allocation": allocation_path,
        "split_verification": split,
        "source_path_config": repo / "config/paths.local.json",
    }
    if not all(p.is_file() for p in blocked.values()) or not source.is_dir():
        raise ValueError("The split, original source and isolation probes must exist")
    # The source directory is probed directly, without opening a raw image or XML file.
    blocked["original_source"] = source
    allowed_dirs = (repo / ".venv", repo / "src", view, output)
    allowed = " ".join([*(profile_entry("subpath", p) for p in allowed_dirs),
                        profile_entry("literal", plan_path), profile_entry("literal", seal)])
    restricted = " ".join(profile_entry("subpath", p) for p in (source, private, reference))
    boundary = profile_entry("subpath", repo)
    policy = private / "training_profile.sb"
    policy.write_text("\n".join([
        "(version 1)", "(allow default)", "(deny network*)",
        f"(deny file-read* {restricted} (require-all {boundary} (require-not (require-any {allowed}))))",
        f"(deny file-write* {restricted} (require-all {boundary} (require-not {profile_entry('subpath', output)})))",
    ]) + "\n", encoding="utf-8")
    command = ["/usr/bin/sandbox-exec", "-f", str(policy), sys.executable, "-B"]
    args = [[str(p) for p in inputs], {k: str(p) for k, p in blocked.items()},
            [str(p) for p in inputs], plan["device"]]
    probe = subprocess.run([*command, "-c", PROBE, json.dumps(args)], cwd=repo / "src",
                           capture_output=True, text=True, check=False)
    if probe.returncode:
        raise RuntimeError(probe.stderr)
    modules = ("fixed_corpus_scale", "fixed_corpus_pilot", "train", "contrastive", "augment", "models",
               "features", "masked_data")
    dependencies = {m: sha256_file(repo / f"src/weldstudy/{m}.py") for m in modules}
    record = {**json.loads(probe.stdout), "study_id": plan["study_id"], "plan_sha256": sha256_file(plan_path),
              "input_seal_sha256": sha256_file(seal), "split_verification_sha256": sha256_file(split),
              "allocation_sha256": sha256_file(blocked["allocation"]), "policy_sha256": sha256_file(policy),
              "software_sha256": dependencies, "launcher_sha256": sha256_file(Path(__file__)),
              "package_lock_sha256": sha256_file(repo / "requirements-training-macos-arm64.lock.txt")}
    proof = private / "training_access.json"
    if proof.exists():
        prior = read(proof)
        prior.pop("checked_utc")
        if prior != record:
            raise ValueError("Access proof, inputs or training software changed since the original probe")
    else:
        publish_json(proof, {**record, "checked_utc": now()})
    print("Verified read-only training inputs and denied calibration, final, source and reference access.", flush=True)
    if not check_only:
        subprocess.run([*command, "-m", "weldstudy.fixed_corpus_scale", "--plan-path", str(plan_path),
                        "--view", str(view), "--seal-path", str(seal), "--out", str(output)],
                       cwd=repo / "src", check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan-path", "work", "private", "source", "reference"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    launch(**vars(parser.parse_args()))
