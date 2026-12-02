"""Stage frozen encoders and centers, then run isolated image-only held-out inference on macOS."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scripts.run_fixed_corpus_isolated import profile_entry
from weldstudy import augment, features, masked_data, models, receipt_holdout
from weldstudy.receipt_holdout import cases, now, publish_json, read
from weldstudy.xml_audit import sha256_file


def stage(plan, registration, parents, dest):
    fixed = read(registration)
    source_proofs = {}
    for study, directory in parents.items():
        stamp = fixed["parents"][study]
        frozen = directory / "run/outputs_frozen.json"
        proof = read(frozen)
        if (sha256_file(frozen) != stamp["matrix_sha256"] or proof["study_id"] != study
                or proof["frozen_utc"] != stamp["frozen_utc"] or proof["frozen_utc"] >= fixed["registered_utc"]
                or sha256_file(directory / "input_seal.json") != stamp["input_seal_sha256"]
                or proof["locked_inputs"]["input_seal_sha256"] != stamp["input_seal_sha256"]
                or proof["locked_inputs"]["plan_sha256"] != stamp["plan_sha256"]):
            raise ValueError("Registered training matrix differs from the parent archive")
        source_proofs[study] = proof
    with TemporaryDirectory(dir=dest.parent) as temp:
        output = Path(temp) / "models"
        output.mkdir()
        files = {}
        for key, updates, size, seed, arm in cases(plan):
            study = plan["source_studies"][str(updates)]
            directory, proof = parents[study], source_proofs[study]
            prefix = f"seed{seed}-n{size}/{arm}"
            name = f"{prefix}.pt"
            weight = output / f"{key}.pt"
            copyfile(directory / "run" / name, weight)
            files[weight.name] = sha256_file(weight)
            if files[weight.name] != proof["files"][name]:
                raise ValueError("Checkpoint bytes differ from the registered parent matrix")
            centers = {}
            for fit, suffix in (("common", "common"), ("own", "clusters")):
                name = f"{prefix}_{suffix}.npz"
                path = directory / "run" / name
                if sha256_file(path) != proof["files"][name]:
                    raise ValueError("Frozen center archive has changed")
                with np.load(path, allow_pickle=False) as archive:
                    centers[fit] = archive["centers"]
            center_path = output / f"{key}.centers.npz"
            np.savez(center_path, **centers)
            files[center_path.name] = sha256_file(center_path)
        bundle = {"parents": fixed["parents"], "registration_sha256": sha256_file(registration), "files": files}
        publish_json(output / "bundle.json", bundle)
        if dest.exists():
            if (read(dest / "bundle.json") != bundle
                    or any(sha256_file(dest / name) != h for name, h in files.items())):
                raise ValueError("Existing staged model bundle differs from frozen parents")
        else:
            output.rename(dest)


PROBE = """
import json, socket, sys
from pathlib import Path
import torch
yes, no, readonly, device = json.loads(sys.argv[1])
for path in yes:
    with open(path, 'rb') as stream:
        assert stream.read(1)
for name, path in no.items():
    try:
        with open(path, 'rb'):
            raise RuntimeError('readable: '+name)
    except PermissionError:
        pass
for path in readonly:
    try:
        with open(path, 'r+b'):
            raise RuntimeError('mutable input')
    except PermissionError:
        pass
try:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        raise RuntimeError('network bind allowed')
except PermissionError:
    pass
assert torch.ones(2, device=device).sum().item() == 2
print(json.dumps({'denied_reads': list(no), 'allowed_reads': len(yes), 'readonly_inputs': len(readonly),
                  'network_bind_denied': True, 'device': device}))
"""


def launch(plan_path, work, private, short_work, long_work, audit, candidate_view):
    repo = Path.cwd().resolve()
    plan_path, work, private = (p.resolve() for p in (plan_path, work, private))
    plan = read(plan_path)
    registration = private / "registration.json"
    if not (read(registration)["plan_sha256"] == sha256_file(plan_path) == read(work / "input_seal.json")["plan_sha256"]):
        raise ValueError("The new plan must match the allocated and registered version")
    parents = {plan["source_studies"]["128"]: short_work.resolve(), plan["source_studies"]["512"]: long_work.resolve()}
    staged = work / "models"
    stage(plan, registration, parents, staged)
    view = work / "view"
    output = work / "run"
    seal = work / "input_seal.json"
    source = Path(read(audit / "summary.json")["dataset_root"]).resolve()
    if (not work.is_relative_to(repo / "work") or any(p.is_relative_to(work) or work.is_relative_to(p)
            for p in (source, private, candidate_view.resolve(), *parents.values()))):
        raise ValueError("Use separate private evidence, holdout view and parent run directories")

    # Within this project the child can read only runtime code, registered inputs and its output.
    readable = [repo / ".venv", repo / "src", repo / "scripts", view, staged, output]
    allowed = " ".join([*(profile_entry("subpath", p) for p in readable), profile_entry("literal", plan_path),
                        profile_entry("literal", seal)])
    external = " ".join(profile_entry("subpath", p) for p in (source, private, audit, candidate_view, *parents.values()))
    policy = private / "inference_profile.sb"
    policy.write_text("\n".join([
        "(version 1)", "(allow default)", "(deny network*)",
        f'(deny file-read* {external} (require-all {profile_entry("subpath", repo)} (require-not (require-any {allowed}))))',
        f'(deny file-write* {external} (require-all {profile_entry("subpath", repo)} (require-not {profile_entry("subpath", output)})))',
    ])+"\n")
    # Probes receive the forbidden paths separately from inference, which receives only locks and opaque inputs.
    prefix = ["/usr/bin/sandbox-exec", "-f", str(policy), sys.executable, "-B"]
    first_key = next(cases(plan))[0]
    first_array = next((view / "arrays").glob("*.npy"))
    targets = {"source_tiff": next(p for p in source.rglob("*") if p.suffix.lower() in (".tif", ".tiff")),
               "source_xml": next(p for p in source.rglob("*") if p.suffix.lower() == ".xml"),
               "reference_table": private / "prepared/references.private.jsonl", "registration": registration,
               "full_candidate_manifest": candidate_view / "samples.csv",
               "development_array": next((short_work / "view/arrays").glob("*.npy")),
               "training_archive": long_work / "run/seed17-n512/baseline_clusters.npz"}
    if not all(path.is_file() for path in targets.values()):
        raise ValueError("Each isolation probe needs an actual existing file")
    inputs = [view / "samples.csv", first_array, staged / (first_key+".pt"), staged / (first_key+".centers.npz"),
              seal, plan_path]
    probe = subprocess.run([*prefix, "-c", PROBE, json.dumps([[str(p) for p in inputs],
        {k: str(p.resolve()) for k, p in targets.items()}, [str(p) for p in inputs], plan["device"]])],
        cwd=repo / "src", capture_output=True, text=True, check=False)
    if probe.returncode:
        raise RuntimeError(probe.stderr)
    locks = {"plan_sha256": sha256_file(plan_path), "input_seal_sha256": sha256_file(seal),
             "bundle_sha256": sha256_file(staged / "bundle.json"), "registration_sha256": sha256_file(registration),
             "runner_sha256": sha256_file(Path(receipt_holdout.__file__)), "launcher_sha256": sha256_file(Path(__file__)),
             "policy_sha256": sha256_file(policy), "dependencies_sha256": {
                 m.__name__: sha256_file(Path(m.__file__)) for m in (models, features, augment, masked_data)}}
    proof = {**json.loads(probe.stdout), **locks}
    access = private / "access_verification.json"
    if access.exists():
        existing = read(access)
        existing.pop("checked_utc")
        if proof != existing:
            raise ValueError("Prior access check used different inputs or code")
    else:
        publish_json(access, {**proof, "checked_utc": now()})
    locks["access_sha256"] = sha256_file(access)
    print("Verified read-only inference inputs and access probes", flush=True)
    subprocess.run([*prefix, "-m", "weldstudy.receipt_holdout", "--work", str(work), "--plan-path", str(plan_path),
                    "--locked-inputs", json.dumps(locks)], cwd=repo / "src", check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan-path", "work", "private", "short-work", "long-work", "audit", "candidate-view"):
        parser.add_argument("--"+name, type=Path, required=True)
    launch(**vars(parser.parse_args()))
