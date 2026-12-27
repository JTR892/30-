"""Independently replay K-means on the archived training features only, in memory."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from research_supplement.data.receipt import read, check_file
from research_supplement.evaluation.export import CONFIG


def refit(x, centers, assignments, config):
    """Recompute one fit using only its original training prefix."""
    model = KMeans(n_clusters=config["k"], random_state=config["kmeans_seed"],
                   n_init=config["kmeans_n_init"], max_iter=config["kmeans_max_iter"]).fit(x)
    _, order = linear_sum_assignment(cdist(model.cluster_centers_,centers))
    expected = centers[order]
    np.testing.assert_allclose(model.cluster_centers_,expected,atol=1e-6,rtol=0)
    np.testing.assert_array_equal(order[model.predict(x)],assignments)
    return float(np.abs(model.cluster_centers_-expected).max())


def check_training_fits(root):
    train = root / "work/train/run"
    frozen = read(train/"outputs_frozen.json")
    check_file(CONFIG, frozen["locked_inputs"]["plan_sha256"])
    config = read(CONFIG)
    fits, checked, error = 0, 0, 0.
    for pair in frozen["paired_runs"]:
        if not (train/pair).is_dir():
            continue
        for arm in config["models"]:
            sources = [f"{pair}/{arm}_{s}.npz" for s in ("clusters","common")]
            for file in sources:
                check_file(train/file, frozen["files"][file])
            with np.load(train/sources[0], allow_pickle=False) as own, \
                 np.load(train/sources[1], allow_pickle=False) as common:
                features = own["features"]
                if not np.array_equal(own["sample_ids"][:config["common_count"]],common["sample_ids"]):
                    raise ValueError("Non-nested center input")
                for data in (own, common):
                    if data is common and len(features)==config["common_count"]:
                        np.testing.assert_array_equal(common["centers"],own["centers"])
                        np.testing.assert_array_equal(common["assignments"],own["assignments"])
                    else:
                        x = features[:len(data["sample_ids"])]
                        error = max(error,refit(x,data["centers"],data["assignments"],config))
                        fits += 1
                    checked += 1
    target = (30,36) if (root/"software/frozen-source.zip").is_file() else (12,12)
    if (fits,checked)!=target:
        raise ValueError("Missing training fits")
    print(f"{fits} independent fits, {checked} recorded center sets, max absolute error {error:.9g}")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    check_training_fits(p.parse_args().root)
