"""Label-free post hoc projection of the four frozen development query sets."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import numpy as np
import sklearn
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "witw_20261219"
SCHEDULE = ROOT / "config" / "attention_seeds.20261213.csv"
TASKS = (("threefold", "fold1", 51), ("threefold", "fold2", 71),
         ("threefold", "fold3", 70), ("expanded", "fold1", 1011))
SETTINGS = ((20, 20261219), (10, 20261219), (30, 20261219), (20, 20261220))
ARMS = ("A4", "B4p", "B4")
KW = dict(n_components=2, early_exaggeration=12.0, learning_rate="auto", max_iter=2000,
          n_iter_without_progress=300, min_grad_norm=1e-7, metric="euclidean", init="random",
          method="barnes_hut", angle=0.5, n_jobs=1)


def clock():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError("Archive checksum mismatch for " + path.name)
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def schedule():
    with SCHEDULE.open() as f:
        plan = list(csv.DictReader(f))
    assert [int(x["pair"]) for x in plan] == list(range(1, 33))
    return plan


def frozen(root, stage):
    lock = read(root / "results_frozen.json")
    scoring = read(check(root / "scoring_frozen.json", lock["score"]))["inputs"]
    key = "work/" + root.name + "/"
    manifests = read(check(root / "precheck.json", scoring[key + "precheck.json"]))["inputs"]
    return {sc: read(check(root / rel, manifests[key + rel]))["files"]
            for sc in ("threefold", "expanded") for rel in [f"base/{stage}/{sc}/frozen.json"]}


def nearest(x):
    distances = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    return distances.argsort(axis=1, kind="stable")[:, :5]


def project(args):
    src, source_sha, target, n, tag = args
    scope, fold, pair = tag
    rows = []
    with np.load(check(src, source_sha), allow_pickle=False) as v, threadpool_limits(limits=1):
        assert len(set(v["ids"])) == n
        packet = dict(ids=v["ids"])
        for arm in ARMS:
            x = v[arm]
            assert x.shape == (n, 512) and np.isfinite(x).all()
            np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, rtol=0, atol=1e-10)
            nn = nearest(x)
            for opt, (perp, rng) in enumerate(SETTINGS):
                algo = TSNE(perplexity=perp, random_state=rng, **KW)
                z = algo.fit_transform(x)
                assert z.shape == (n, 2) and np.isfinite(z).all()
                assert np.isfinite(algo.kl_divergence_) and algo.n_iter_ > 250
                matches = (nn[:, :, None] == nearest(z)[:, None, :]).any(axis=2).sum()
                packet[f"{arm}_{opt}"] = z
                rows.append(dict(scope=scope, fold=fold, pair=pair, arm=arm, n=n, option=opt,
                                 perplexity=perp, random_state=rng, iterations=int(algo.n_iter_) + 1,
                                 learning_rate=float(algo.learning_rate_), kl=float(algo.kl_divergence_),
                                 neighbors_kept=int(matches), neighbors_total=5*n))
    np.savez(target, **packet)
    return dict(source=source_sha, projection=sha(target), archive=target.name, records=rows)


def run(root, out, jobs):
    start = clock()
    settings = dict(specification=sha(DOCS/"design.md"), script=sha(Path(__file__)),
                    schedule=sha(SCHEDULE), version=sklearn.__version__, options=SETTINGS, tsne=KW)
    paths = []
    plan = schedule()
    records = frozen(root, "features")
    out.mkdir(mode=0o700)
    (out/"settings.json").write_text(json.dumps(dict(start=start, **settings), indent=2))
    for scope, fold, n in TASKS:
        for r in plan:
            pair = int(r["pair"])
            name = f'{fold}/query/seed{r["initialization"]}.npz'
            src = root/"base"/"features"/scope/name
            dest = out/f"{scope}-{fold}-{pair:02}.npz"
            paths.append((src, records[scope][name], dest, n, (scope, fold, pair)))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        items = list(pool.map(project, paths))
    rows = [r for item in items for r in item.pop("records")]
    expected = set(product(((s, f) for s, f, n in TASKS), range(1,33), ARMS, range(4)))
    assert len(rows) == 1536 and expected == {((r["scope"], r["fold"]), r["pair"], r["arm"], r["option"]) for r in rows}
    with (out/"technical.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for rec in items:
        check(out/rec["archive"], rec["projection"])
    seal = dict(settings=sha(out/"settings.json"), technical=sha(out/"technical.csv"),
                files=items, frozen=clock())
    (out/"sealed.json").write_text(json.dumps(seal, indent=2))
    print("Frozen", len(items), "archives with", len(rows), "label-free maps at", seal["frozen"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    a = cli.parse_args()
    run(a.archive, a.output, a.jobs)
