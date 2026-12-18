"""After the coordinate freeze, verify reference alignment against every historical cell."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scripts.witw.embed import (ARMS, DOCS, ROOT, SCHEDULE, SETTINGS, TASKS, check,
                                clock, frozen, read, schedule, sha)

LABELS = ("内凹", "咬边", "成形不良", "未焊透", "未熔合", "气孔", "焊瘤", "裂纹")


def run(root, assessment, maps, out):
    seal = read(maps/"sealed.json")
    desc = read(check(maps/"settings.json", seal["settings"]))
    assert desc["schedule"] == sha(SCHEDULE) and desc["specification"] == sha(DOCS/"design.md")
    assert desc["options"] == [list(t) for t in SETTINGS]
    assert desc["script"] == sha(Path(__file__).with_name("embed.py"))
    history = read(root/"results_frozen.json")
    files = {v["archive"]: v for v in seal["files"]}
    assert len(files) == 128
    for item in files.values():
        check(maps/item["archive"], item["projection"])
    check(maps/"technical.csv", seal["technical"])
    out.mkdir(mode=0o700)
    (out/"checked.json").write_text(json.dumps(dict(coordinates=sha(maps/"sealed.json"), at=clock())))
    outputs = read(check(assessment/"assessment.json", history["assessment"]))["outputs"]
    saved = frozen(root, "predictions")
    cells = ROOT / "docs" / "development_detail_depth_cells_20261214.csv"
    check(cells, outputs[cells.name])
    with cells.open() as f:
        ref = {(r["scope"], r["fold"], int(r["pair"]), r["arm"]): r for r in csv.DictReader(f)}
    summary, private, seen = [], {}, set()
    checked = 0
    for scope, fold, n in TASKS:
        rel = f"private/{scope}-{fold}-geometry.npz"
        with np.load(check(assessment/rel, outputs[rel]), allow_pickle=False) as g:
            ids, y = g["q_ids"], g["q_labels"].astype(int)
        assert y.shape == (n,) and 0 <= y.min() <= y.max() < 8
        assert not seen.intersection(ids)
        seen.update(ids)
        counts = np.bincount(y, minlength=8)
        summary.append(dict(scope=scope, fold=fold, n=n, **dict(zip(LABELS, counts))))
        for s in schedule():
            pair = int(s["pair"])
            target = f"{scope}-{fold}-{pair:02}.npz"
            name = f'{fold}-seed{s["initialization"]}.npz'
            pred = check(root/"base"/"predictions"/scope/name, saved[scope][name])
            with np.load(pred, allow_pickle=False) as p, np.load(maps/target, allow_pickle=False) as bank:
                np.testing.assert_array_equal(bank["ids"], ids)
                np.testing.assert_array_equal(p["ids"], ids)
                for arm in ARMS:
                    c = ref[scope, fold, pair, arm]
                    tab = np.array([list(map(int, c[key].split())) for key in LABELS])
                    labels = p["pred_"+arm].astype(int)
                    np.testing.assert_array_equal(np.bincount(8*y+labels, minlength=64).reshape(8,8), tab)
                    checked += 1
                    for opt in range(len(SETTINGS)):
                        z = bank[f"{arm}_{opt}"]
                        assert z.shape == (n, 2) and np.isfinite(z).all()
        report = out/f"{scope}-{fold}.npy"
        np.save(report, y, allow_pickle=False)
        private[report.name] = sha(report)
    assert checked == 384 and len(seen) == 1203
    with (out/"support.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out/"verified.json").write_text(json.dumps(dict(files=private, checked=checked, at=clock(),
                                            lock=sha(maps/"sealed.json")), indent=2))
    print("Verified", checked, "class-by-cluster tables on", len(seen), "distinct development queries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "assessment", "maps", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    run(a.archive, a.assessment, a.maps, a.output)
