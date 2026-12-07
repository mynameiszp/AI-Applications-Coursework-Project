import os
from datetime import datetime

import pandas as pd


def log_result(csv_path, dataset, method, params, seed, best_epoch,
               best_val_acc, test_acc=None, train_time=None):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset,
        "method": method,
        "seed": seed,
        **params,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "train_time_s": train_time,
    }
    new_row = pd.DataFrame([row])

    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), new_row], ignore_index=True)
    else:
        df = new_row

    df.to_csv(csv_path, index=False)


def summarise(csv_path, dataset, method, param_names):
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
