"""
Hyperparameter search for the CNN defined in training_cnn.py / src/model_cnn.py.

YOU choose the hyperparameters and their values in SEARCH_SPACE below
(and justify them in the report). This script only runs the experiments
and records the results so you can analyse and plot them yourself.

Modes:
  ofat  - one-factor-at-a-time: vary one hyperparameter, keep the rest at BASELINE
          (3 params x 3 values = 7 unique runs per seed)
  grid  - full grid: every combination (3 x 3 x 3 = 27 runs per seed)

Usage:
  python hyperparameter_search.py                      # ofat, settings below
  python hyperparameter_search.py --mode grid
  python hyperparameter_search.py --epochs 15 --seeds 42 43 44
  python hyperparameter_search.py --summary            # only print the results table

Results are appended to hp_results/runs.jsonl (one JSON line per run, incl.
per-epoch curves). Finished runs are skipped, so you can stop and resume.
"""
import argparse
import itertools
import json
import os
import statistics
import time

from src.cnn.training_cnn import train_model, load_training_data, get_dataset_kwargs, Dataset

# ---------------------------------------------------------------------------
# Settings - edit these
# ---------------------------------------------------------------------------
DATASET = Dataset.CIFAR_10

# Values used for every hyperparameter that is not being varied
BASELINE = {
    "learning_rate": 1e-3,
    "batch_size": 128,
    "weight_decay": 5e-4,
    "label_smoothing": 0.1,
    "dropout": 0.0,
}

# The hyperparameters to explore and their values (choose and justify your own)
SEARCH_SPACE = {
    "learning_rate": [1e-3, 5e-3],   # baseline + lr 0.005
    "weight_decay": [5e-4],          # baseline only (kept so the column shows)
    "dropout": [0.0, 0.2],           # baseline + dropout 0.2
}

SEEDS = [42]
N_EPOCHS = 70          # shorter than the final run, to keep the search affordable
OUT_DIR = "hp_results"

# These keys are passed to Net(**kwargs); everything else goes to train_model()
MODEL_KWARGS = {"dropout"}


# ---------------------------------------------------------------------------
def build_configs(mode):
    """Yield (varied_param, config) pairs."""
    if mode == "grid":
        keys = list(SEARCH_SPACE)
        for values in itertools.product(*(SEARCH_SPACE[k] for k in keys)):
            cfg = dict(BASELINE)
            cfg.update(zip(keys, values))
            yield "grid", cfg
    else:
        for name, values in SEARCH_SPACE.items():
            for v in values:
                cfg = dict(BASELINE)
                cfg[name] = v
                yield name, cfg


def run_key(cfg, seed, n_epochs):
    return json.dumps({"cfg": cfg, "seed": seed, "epochs": n_epochs}, sort_keys=True)


def load_runs(path):
    runs = []
    if os.path.exists(path):
        with open(path) as f:
            runs = [json.loads(line) for line in f if line.strip()]
    return runs


def run_one(data, cfg, seed, n_epochs):
    model_kwargs = dict(get_dataset_kwargs(DATASET))
    model_kwargs.update({k: cfg[k] for k in MODEL_KWARGS if k in cfg})
    train_args = {k: v for k, v in cfg.items() if k not in MODEL_KWARGS}

    start = time.time()
    _, train_losses, train_accs, val_losses, val_accs = train_model(
        DATASET, data, n_epochs=n_epochs, seed=seed,
        return_state_dict_only=False, kwargs=model_kwargs, **train_args)
    elapsed = time.time() - start

    best_epoch = max(range(len(val_accs)), key=lambda i: val_accs[i])
    return {
        "best_val_acc": val_accs[best_epoch],
        "best_epoch": best_epoch + 1,
        "epochs_run": len(val_accs),
        "train_time_s": round(elapsed, 1),
        "curves": {"train_loss": train_losses, "train_acc": train_accs,
                   "val_loss": val_losses, "val_acc": val_accs},
    }


def print_summary(runs):
    """Mean +/- std of best val accuracy per configuration (over seeds)."""
    if not runs:
        print("No results yet.")
        return
    groups = {}
    for r in runs:
        key = json.dumps(r["cfg"], sort_keys=True)
        groups.setdefault(key, []).append(r["best_val_acc"])

    varied = [k for k in SEARCH_SPACE]
    header = " | ".join(f"{k:>15}" for k in varied) + " |   val acc (mean ± std)  | seeds"
    print("\n" + header)
    print("-" * len(header))
    rows = sorted(groups.items(), key=lambda kv: -statistics.mean(kv[1]))
    for key, accs in rows:
        cfg = json.loads(key)
        std = statistics.stdev(accs) if len(accs) > 1 else 0.0
        cols = " | ".join(f"{cfg.get(k, '-'):>15}" for k in varied)
        print(f"{cols} |   {statistics.mean(accs):.4f} ± {std:.4f}     | {len(accs)}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ofat", "grid"], default="ofat")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--summary", action="store_true", help="only print results")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "runs.jsonl")
    runs = load_runs(out_path)

    if args.summary:
        print_summary(runs)
        return

    done = {run_key(r["cfg"], r["seed"], r["n_epochs"]) for r in runs}

    # Unique configs (in OFAT the baseline appears once per parameter - run it once)
    todo, seen = [], set()
    for varied, cfg in build_configs(args.mode):
        for seed in args.seeds:
            key = run_key(cfg, seed, args.epochs)
            if key in seen or key in done:
                continue
            seen.add(key)
            todo.append((varied, cfg, seed))

    print(f"{len(todo)} runs to do ({len(done)} already finished) -> {out_path}")
    if not todo:
        print_summary(runs)
        return

    data = load_training_data(DATASET)

    for i, (varied, cfg, seed) in enumerate(todo, 1):
        print(f"\n=== Run {i}/{len(todo)} | varied: {varied} | seed {seed} | {cfg} ===")
        result = run_one(data, cfg, seed, args.epochs)
        record = {"mode": args.mode, "varied": varied, "cfg": cfg,
                  "seed": seed, "n_epochs": args.epochs, **result}
        with open(out_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        runs.append(record)
        print(f"-> best val acc {result['best_val_acc']:.4f} at epoch {result['best_epoch']} "
              f"({result['train_time_s']:.0f}s)")

    print_summary(runs)


if __name__ == "__main__":
    main()