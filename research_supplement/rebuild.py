"""Rebuild public tables and bilingual figures without writing into the manuscript tree."""
import argparse
from pathlib import Path
import subprocess
import sys

from research_supplement.verify import ROOT, HERE, digest, read, check

DEVELOPMENT = ("spatial_ab_counts","attention_budget_counts","attention_seeds_counts",
               "kernel_scale_counts","gate_learning","detail_depth","placement",
               "frozen_reference_counts","gray_objective")


def run(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target",choices=("all","plots","tables","development"))
    parser.add_argument("--out",type=Path,default=ROOT/"reports/analysis/rc-review")
    parser.add_argument("--zh-font",default="STHeiti")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/"reports/analysis"):
        parser.error("Use reports/analysis or an output directory outside the repository")
    if args.target in ("all","development"):
        for check_name in DEVELOPMENT:
            run("-I",f"scripts/verify_{check_name}.py")
    if args.target == "development":
        return
    out.mkdir(parents=True,exist_ok=True)
    if args.target=="all":
        run("-m","scripts.verify_receipt_main_counts")
        run("-m","scripts.boundary_analysis","--out",out/"diagnostics")
        for f in ("pairs","paired","fit_shift","readout","pore","external"):
            check(digest(out/f"diagnostics/{f}.csv")==digest(ROOT/f"docs/boundary_20261215/{f}.csv"), f)
        run("-m","scripts.witw.verify")
        run("-m","scripts.witw.verify_bilingual")
    if args.target in ("all","tables"):
        run("-m","scripts.witw.tables","--folder",out/"tables","--zip",out/"ESM_2.zip")
    if args.target in ("all","plots"):
        run("-m","scripts.witw.figures",out/"en","--pdf-only")
        run("-m","scripts.witw.figures",out/"zh","--zh","--zh-font",args.zh_font,"--pdf-only")
    outputs = [r for r in read(HERE/"figures/outputs.csv") if args.target in ("all",r["target"])]
    differences = [r["output"] for r in outputs if digest(out/r["output"])!=r["sha256"]]
    if differences:
        raise SystemExit("Rebuilt bytes differ. Check environment and fonts before interpreting: "
                         +", ".join(differences))
    print(len(outputs),"rebuilt files match the published SHA-256 values")
    if args.target=="all":
        run("-m","research_supplement.verify","--rebuilt",out)


if __name__=="__main__":
    main()
