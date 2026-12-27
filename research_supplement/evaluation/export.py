"""Prepare the restricted RC-M01 review packets from a read-only author archive."""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from research_supplement.data.receipt import ROOT, STUDY, PARENT, read, check_file

FROZEN = "85043980599e4f8c6710ea9610ca70d372c07d06"
ROLES = ("train", "calibration", "final")
CONFIG = ROOT / "config/receipt_main.v1.json"


def csv_bytes(rows):
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return text.getvalue().encode()


class Packet:
    def __init__(self, path, prefix):
        self.path, self.prefix = path, prefix
        self.sums = {}
        self.archive = ZipFile(path.with_suffix(".partial"), "x", ZIP_DEFLATED, compresslevel=1)

    def put(self, name, value, expected=None):
        raw = value.read_bytes() if isinstance(value, Path) else value
        h = hashlib.sha256(raw).hexdigest()
        if name in self.sums or (expected and h != expected):
            raise ValueError(f"Duplicate or unsealed input {name}")
        self.sums[name] = h
        kind = ZIP_STORED if name.endswith((".pt", ".zip")) else ZIP_DEFLATED
        self.archive.writestr(self.prefix + "/" + name, raw, compress_type=kind)

    def finish(self):
        index = "".join(f"{h}  {name}\n" for name, h in sorted(self.sums.items()))
        self.archive.writestr(self.prefix + "/SHA256SUMS", index.encode())
        self.archive.close()
        self.path.with_suffix(".partial").rename(self.path)


def manifests(project):
    work = project / "work" / STUDY
    evidence = project / "reports/local" / STUDY
    parent = project / "reports/local" / PARENT
    ledger = parent / "prepared/component_roles.private.jsonl"
    reference = project / "reports/audit/2026-11-29-screening-v1/private_reference/content_groups.jsonl"
    plan = read(evidence / "allocation.json")
    check_file(CONFIG, plan["plan_sha256"])
    check_file(ledger, plan["parent_component_ledger_sha256"])
    check_file(reference, plan["reference_ledger_sha256"])
    groups = {}
    for row in map(json.loads, ledger.read_text().splitlines()):
        for sid in row["eligible_members"]:
            groups[sid] = row["anchor"]
    split = []
    sizes = read(CONFIG)["sizes"]
    for role in ROLES:
        seal = work / role / "input_seal.json"
        csv_path = work / role / "view/samples.csv"
        check_file(seal, plan["input_seal_sha256"][role])
        check_file(csv_path, read(seal)["manifest_sha256"])
        with csv_path.open(newline="") as stream:
            for order, item in enumerate(csv.DictReader(stream), 1):
                sid = item["sample_id"]
                flags = {f"train_{n}": int(role == "train" and order <= n) for n in sizes}
                split.append(dict(sample_id=sid, role=role, order=order, component=groups[sid],
                                  **flags, physical_weld="unknown", source_film="unknown"))
    selected = {r["sample_id"] for r in split}
    with reference.open(encoding="utf-8") as stream:
        refs = {r["sample_id"]: r["reference_label"] for r in map(json.loads, stream)
                if r["sample_id"] in selected and r["eligible_candidate"] and not r["xml_variant_difference"]}
    if len(split) != len(refs) or set(refs) != selected:
        raise ValueError("Incomplete 1:1 label join")
    labels = [dict(sample_id=s, reference_label=refs[s]) for s in sorted(refs)]
    return csv_bytes(split), csv_bytes(labels), ledger


def export(project, out):
    split, labels, ledger = manifests(project)
    work = project / "work" / STUDY
    ev = project / "reports/local" / STUDY
    run = work / "train/run"
    site = work / "final/inference"
    infer = site / "run"
    matrix = read(run/"outputs_frozen.json")
    final = read(infer/"outputs_frozen.json")
    bundle = read(site/"models/bundle.json")
    check_file(run/"outputs_frozen.json", read(ev/"training_verification.json")["matrix_sha256"])
    check_file(infer/"outputs_frozen.json", read(ev/"final_score/receipt.json")["prediction_freeze_sha256"])
    check_file(site/"models/bundle.json", final["locked_inputs"]["bundle_sha256"])
    for full, folder, name in [(False,"core6","01-core6.zip"), (True,"archive18","02-archive18.zip")]:
        z = Packet(out/name, folder)
        z.put("configs/receipt_main.v1.json", CONFIG)
        z.put("configs/split.csv", split)
        z.put("configs/components.jsonl", ledger)
        z.put("scoring/references.csv", labels)
        for tag in ("pilot","scale"):
            z.put(f"configs/history-{tag}.csv", project/"work"/f"fixed-corpus-{tag}-20261202-r1/view/samples.csv")
        z.put("configs/old-holdout.csv", project/"work"/PARENT/"view/samples.csv")
        z.put("configs/registration.json", project/"reports/local"/PARENT/"registration.json")
        for role in ROLES:
            for fn in ("input_seal.json","view/samples.csv"):
                z.put(f"work/{role}/{fn}", work/role/fn)
        for fn in ("allocation.json","split_verification.json","training_verification.json",
                   "training_access.json","evaluation_handoff.json","final_inference_access.json",
                   "final_score/receipt.json","final_score/aggregate.json",
                   "training.log","final-inference.log","final-scoring.log"):
            z.put("evidence/"+fn, ev/fn)
        z.put("work/train/run/outputs_frozen.json", run/"outputs_frozen.json")
        for fn in ("models/bundle.json","run/outputs_frozen.json","input_seal.json","evaluation_recipe.json"):
            z.put("work/final/inference/"+fn, site/fn)
        for rel, expected in matrix["files"].items():
            if full or ("-n4416/" in rel and not rel.endswith(".pt")) or rel == "matrix_start.json":
                z.put("work/train/run/"+rel, run/rel, expected)
        for fn, expected in final["files"].items():
            if full or "-n4416-" in fn:
                key = fn.removesuffix(".npz")
                center = key+".centers.npz"
                z.put("work/final/inference/models/"+center, site/"models"/center, bundle["files"][center])
                z.put("work/final/inference/run/"+fn, infer/fn, expected)
                z.put("work/final/inference/run/receipts/"+key+".json", infer/"receipts"/(key+".json"))
        if full:
            source = subprocess.check_output(["git", "archive", "--format=zip", FROZEN, "src", "scripts",
                                               "config", "docs/receipt_holdout_common_ari_20261202.json",
                                               "requirements-training-macos-arm64.lock.txt", "pyproject.toml"], cwd=ROOT)
            z.put("software/frozen-source.zip", source)
        z.put("README.txt", (
            "RC-M01 受限复核。请勿公开上传、转发逐图记录或用于调参。\n"
            "在论文仓库根目录运行 python -m research_supplement.evaluation.replay /实际解压目录/" + folder +
            "\nconfigs/split.csv 行号从 1 起。scoring/references.csv 仅供核对冻结输出。"
            "component 是记录关联组，母片和焊口未知。\n"
            "封存总清单覆盖 18 个终点。core6 只带最大档六终点的向量、中心、预测和日志。"
            "archive18 含三档及全部 18 个终点权重。二者各自独立。\n").encode())
        z.finish()
        print(name, len(z.sums), "members, plus SHA256SUMS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("project","out"):
        p.add_argument("--"+flag, type=lambda x: Path(x).resolve(), required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.out.is_relative_to(ROOT) or args.out.is_relative_to(args.project):
        p.error("Private packets must stay outside both repositories")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    export(**vars(args))
