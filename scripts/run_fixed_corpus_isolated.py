"""Launch the fixed-corpus pilot with source and reference reads denied on macOS."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from weldstudy.review_tasks import write_json
from weldstudy.xml_audit import sha256_file


ACCESS_CHECK = """
import json
from pathlib import Path
import sys

import torch

device, manifest, allowed_image, targets = sys.argv[1:]
with Path(manifest).open(encoding='utf-8') as stream:
    assert stream.readline().strip() == 'sample_id,array_file'
with Path(allowed_image).open('rb') as stream:
    assert stream.read(6) == b'\\x93NUMPY'
passed = []
for name, path in json.loads(targets).items():
    try:
        with Path(path).open('rb'):
            raise RuntimeError(f'{name} was accessible')
    except PermissionError:
        passed.append(name)
assert torch.ones(8, device=device).sum().item() == 8
print(json.dumps({'allowed_manifest_and_array': True, 'denied_reads': passed, 'device_probe': device}))
"""


def profile_entry(filter_type, path):
    return f"({filter_type} {json.dumps(str(path.resolve()), ensure_ascii=False)})"


def launch(plan_path, work, audit, candidate_view, private):
    repo = Path.cwd().resolve()
    work = work.resolve()
    dataset_root = Path(json.loads((audit / "summary.json").read_text(encoding="utf-8"))["dataset_root"]).resolve()
    view = work / "view"
    seal = work / "input_seal.json"
    out = work / "run"
    deny_dirs = {dataset_root, audit.resolve(), candidate_view.resolve(), private.resolve(), repo / "reports", repo / "data"}
    deny_dirs.update(p.resolve() for p in (repo / "work").iterdir() if p.is_dir() and p.resolve() != work)
    if any(work.is_relative_to(path) for path in deny_dirs):
        raise ValueError("Use an isolated working directory for the allowed cohort")
    blocked_configs = sorted((repo / "config").glob("*.local.json"))
    unreadable = [profile_entry("subpath", p) for p in sorted(deny_dirs)]
    unreadable += [profile_entry("literal", p) for p in blocked_configs]
    readonly = [profile_entry("subpath", view), profile_entry("literal", seal), profile_entry("literal", plan_path)]
    policy = private / "learning_profile.sb"
    policy.write_text("\n".join([
        "(version 1)", "(allow default)", "(deny network*)",
        f"(deny file-read* {' '.join(unreadable)})",
        f"(deny file-write* {' '.join(unreadable + readonly)})",
    ]) + "\n", encoding="utf-8")
    prefix = ("/usr/bin/sandbox-exec", "-f", str(policy.resolve()), sys.executable)
    with (audit / "images.jsonl").open(encoding="utf-8") as file:
        annotated = next(row for row in map(json.loads, file) if row["xml_path"])
    targets = {
        "source_tiff": dataset_root / annotated["image_path"],
        "source_xml": dataset_root / annotated["xml_path"],
        "private_references": private / "references.private.jsonl",
        "full_candidate_manifest": candidate_view / "samples.csv",
        "outside_cohort_array": next(path for path in (candidate_view / "arrays").glob("*.npy")
                                     if not (view / "arrays" / path.name).exists()),
    }
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    command = [*prefix, "-c", ACCESS_CHECK, plan["device"], str(view / "samples.csv"),
               str(next((view / "arrays").glob("*.npy"))),
               json.dumps({name: str(path.resolve()) for name, path in targets.items()})]
    check = subprocess.run(command, capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError(check.stderr.strip())
    proof = json.loads(check.stdout)
    proof["checked_utc"] = datetime.now(timezone.utc).isoformat()
    proof["plan_sha256"] = sha256_file(plan_path)
    proof["input_seal_sha256"] = sha256_file(seal)
    proof["policy_sha256"] = sha256_file(policy)
    entrypoint = "fixed_corpus_scale" if "sizes" in plan else "fixed_corpus_pilot"
    proof["runner_sha256"] = sha256_file(repo / f"src/weldstudy/{entrypoint}.py")
    first_check = private / "access_verification.json"
    if first_check.exists():
        write_json(private / f"access_recheck_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}.json", proof)
    else:
        write_json(first_check, proof)
    print("Read isolation verified for sealed input, originals, references and the unfiltered cache", flush=True)
    subprocess.run([*prefix, "-m", f"weldstudy.{entrypoint}", "--plan-path", str(plan_path),
                    "--view", str(view), "--seal-path", str(seal), "--out", str(out)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan-path", "work", "audit", "candidate-view", "private"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    launch(**vars(parser.parse_args()))
