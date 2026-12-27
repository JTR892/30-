"""Verify archived weights on the three training prefixes with the original encoder code."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from research_supplement.evaluation.replay import SUP, require, read, check_file


def verify(packet, stage):
    for line in (SUP/"environment/frozen-source.sha256").read_text().splitlines():
        expected, file = line.split("  ",1)
        check_file(stage/file, expected)
    sys.path.insert(0,str(stage/"src"))
    from weldstudy import models
    from weldstudy.fixed_corpus_pilot import sealed_dataset
    from weldstudy.features import extract_features
    from weldstudy.augment import RadiographViews

    require(Path(models.__file__).resolve().is_relative_to(stage/"src"),"Wrong source version")
    train = stage/"work/train"
    plan, dataset = sealed_dataset(stage/"config/receipt_main.v1.json",train/"view",train/"input_seal.json")
    device = torch.device(plan["device"])
    torch.set_num_threads(2)
    transform = RadiographViews(tuple(plan["image_size"]),plan["brightness_jitter"],plan["flip_probability"])
    folder = packet/"work/train/run"
    matrix = read(folder/"outputs_frozen.json")
    check_file(folder/"outputs_frozen.json",read(packet/"evidence/training_verification.json")["matrix_sha256"])
    total, worst = 0, 0.
    for group in matrix["paired_runs"]:
        recipe = read(folder/group/"pair_frozen.json")["recipe"]
        size = recipe["cohort_size"]
        pair = models.paired_models(attention_at=plan["attention_at"],hidden_dim=plan["hidden_dim"],
                                    projection_dim=plan["projection_dim"],initialization_seed=recipe["initialization_seed"])
        for arm,net in zip(plan["models"],pair):
            model, bank = f"{group}/{arm}.pt", f"{group}/{arm}_clusters.npz"
            for f in (model,bank):
                check_file(folder/f,matrix["files"][f])
            state = torch.load(folder/model,map_location="cpu",weights_only=True)
            require(state["final_step"]==276 and state["plan"]==recipe, "Unexpected endpoint")
            net.load_state_dict(state["model"],strict=True)
            fresh = extract_features(net.to(device),dataset,transform,range(size),
                                     batch_size=plan["batch_size"],device=device)
            with np.load(folder/bank,allow_pickle=False) as f:
                np.testing.assert_array_equal(f["sample_ids"],[r["sample_id"] for r in dataset.samples[:size]])
                original = f["features"]
            error = float(np.max(np.abs(fresh-original)))
            print(group,arm,"max absolute error",error,flush=True)
            np.testing.assert_allclose(fresh,original,atol=1e-6,rtol=0)
            total += size
            worst = max(error,worst)
    require(total==46368,"Training feature count")
    print(total,"training vectors from 18 checkpoints, maximum absolute error",worst)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("packet","stage"):
        cli.add_argument(name,type=lambda s: Path(s).resolve())
    verify(**vars(cli.parse_args()))
