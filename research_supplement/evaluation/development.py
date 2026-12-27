"""Export a private subset sufficient for the two-direction geometry and S3 checks."""
import argparse
import csv
import os
from pathlib import Path

from research_supplement.data.receipt import ROOT, read, check_file
from research_supplement.evaluation.export import Packet

DETAIL = "attention-detail-20261214-r1"


def export(project, projection, out):
    base = project / "work" / DETAIL
    evidence = project / "reports/local" / DETAIL / "aggregate"
    z = Packet(out/"04-development.zip", "development")
    history = read(base/"results_frozen.json")
    check_file(base/"scoring_frozen.json", history["score"])
    check_file(evidence/"assessment.json", history["assessment"])
    registered = read(base/"scoring_frozen.json")["inputs"]
    check_file(base/"precheck.json", registered[f"work/{DETAIL}/precheck.json"])
    manifests = read(base/"precheck.json")["inputs"]
    assessed = read(evidence/"assessment.json")["outputs"]
    for fn in ("scoring_frozen.json", "results_frozen.json", "precheck.json"):
        z.put(f"{DETAIL}/{fn}", base/fn)
    z.put("assessment/assessment.json", evidence/"assessment.json")
    with (ROOT / "config/attention_seeds.20261213.csv").open() as f:
        seeds = [r["initialization"] for r in csv.DictReader(f)]
    for scope, folds in (("threefold",3), ("expanded",1)):
        for i in range(1,folds+1):
            rel = f"private/{scope}-fold{i}-geometry.npz"
            z.put("assessment/"+rel, evidence/rel, assessed[rel])
        for stage in ("features","fits","predictions"):
            path = f"{DETAIL}/base/{stage}/{scope}"
            lock = base/"base"/stage/scope/"frozen.json"
            z.put(path+"/frozen.json", lock, manifests[f"work/{path}/frozen.json"])
            files = read(lock)["files"]
            for i in range(1,folds+1):
                prefix = f"fold{i}/query/" if stage == "features" else f"fold{i}-"
                for seed in seeds:
                    fn = f"{prefix}seed{seed}.npz"
                    z.put(f"{path}/{fn}", lock.parent/fn, files[fn])
    for key, extra in (("coordinates", ("sealed.json", "settings.json", "technical.csv")),
                       ("colors", ("verified.json", "support.csv"))):
        for fn in extra:
            z.put(f"projection/{key}/{fn}", projection/key/fn)
    for row in read(projection/"coordinates/sealed.json")["files"]:
        fn = row["archive"]
        z.put("projection/coordinates/"+fn, projection/"coordinates"/fn, row["projection"])
    for fn, expected in read(projection/"colors/verified.json")["files"].items():
        z.put("projection/colors/"+fn, projection/"colors"/fn, expected)
    z.put("README.txt", (
        "仅限受控复核。开发向量、中心、逐图预测、既有参考和投影。禁止公开。\n"
        "按仓库 research_supplement/figures/README.md 的开发命令复算。"
        "这是图5几何分析与私有图S3所需的子集，不含全部中间层特征图或其他开发训练权重。\n").encode())
    z.finish()
    print("Development packet", len(z.sums), "members, plus SHA256SUMS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("project","projection","out"):
        p.add_argument("--"+flag, type=lambda x: Path(x).resolve(), required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.out.is_relative_to(ROOT) or args.out.is_relative_to(args.project):
        p.error("Keep development records outside Git")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    export(**vars(args))
