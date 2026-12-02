"""
Simple experiment logger: one row per run, saved to a CSV file.

Usage example (at the bottom of this file):
    start = time.time()
    ... train your model ...
    log_result("results.csv", dataset="cifar10", method="cnn",
               params={"lr": 0.001, "conv_blocks": 3, "dropout": 0.3},
               seed=0, val_acc=0.78, test_acc=None,
               train_time=time.time() - start)
"""

import os
from datetime import datetime

import pandas as pd


def log_result(csv_path, dataset, method, params, seed, best_epoch,
               best_val_acc, test_acc=None, train_time=None):
    """Append one run to the CSV. Creates the file if it doesn't exist.

    params: dict of the hyperparameters for this run, e.g.
            {"lr": 0.001, "dropout": 0.3}  (CNN)
            {"features": "sift", "vocab_size": 200, "classifier": "svm"}  (BoW)
    Each key becomes its own column, so CNN and BoW runs can share one file.
    """
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset,
        "method": method,
        "seed": seed,
        **params,                      # unpack hyperparameters into columns
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "train_time_s": train_time,
    }
    new_row = pd.DataFrame([row])

    if os.path.exists(csv_path):
        # concat handles new columns (e.g. BoW params after CNN params)
        df = pd.concat([pd.read_csv(csv_path), new_row], ignore_index=True)
    else:
        df = new_row

    df.to_csv(csv_path, index=False)


def summarise(csv_path, dataset, method, param_names):
    """Average over seeds: mean and std of val accuracy for each setting.

    param_names: list of the hyperparameter columns you varied,
                 e.g. ["lr", "conv_blocks", "dropout"]
    """
    df = pd.read_csv(csv_path)
    df = df[(df["dataset"] == dataset) & (df["method"] == method)]
    summary = (df.groupby(param_names)
                 .agg(val_mean=("val_acc", "mean"),
                      val_std=("val_acc", "std"),
                      n_seeds=("seed", "count"),
                      time_mean_s=("train_time_s", "mean"))
                 .reset_index()
                 .sort_values("val_mean", ascending=False))
    return summary


# ---------------------------------------------------------------------------
# Example: a 3x3x3 grid with 3 seeds. Replace fake_train with your own code.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import itertools
    import random
    import time

    def fake_train(lr, conv_blocks, dropout, seed):
        """Stand-in for your real training function. Returns val accuracy."""
        random.seed(seed)
        return round(random.uniform(0.6, 0.8), 4)

    grid = {
        "lr": [0.01, 0.001, 0.0001],
        "conv_blocks": [2, 3, 4],
        "dropout": [0.0, 0.3, 0.5],
    }
    seeds = [0, 1, 2]

    for lr, blocks, drop in itertools.product(*grid.values()):
        for seed in seeds:
            start = time.time()
            val_acc = fake_train(lr, blocks, drop, seed)
            log_result("results.csv", dataset="cifar10", method="cnn",
                       params={"lr": lr, "conv_blocks": blocks, "dropout": drop},
                       seed=seed, val_acc=val_acc,
                       train_time=time.time() - start)

    print(summarise("results.csv", "cifar10", "cnn",
                    ["lr", "conv_blocks", "dropout"]).head())