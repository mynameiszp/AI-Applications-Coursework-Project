import os
from statistics import median

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from submission import engine
from submission.fashion_model import Net
from submission.fashion_training import get_transforms, load_training_data


class CrossValidatedSearch:
    def __init__(self,
        dataset,
        configs,
        n_splits=5,
        max_epochs=100,
        seed=138,
        use_gpu=True,
    ):
        if not configs:
            raise ValueError("Provide at least one hyperparameter configuration.")
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if max_epochs < 1:
            raise ValueError("max_epochs must be at least 1.")
        if not hasattr(dataset, "targets"):
            raise ValueError("Cross-validation requires dataset.targets for stratification.")

        self.dataset = dataset
        self.configs = configs
        self.n_splits = n_splits
        self.max_epochs = max_epochs
        self.seed = seed
        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )

        targets = torch.as_tensor(dataset.targets).cpu().numpy()
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )
        self.folds = list(splitter.split(np.zeros(len(targets)), targets))

    def _train_and_score_fold(self, config, fold_index, train_indices, val_indices):
        engine.set_seed(self.seed + fold_index)

        train_data = engine.SubsetWithTransform(self.dataset, train_indices, transform=get_transforms("train"))
        val_data = engine.SubsetWithTransform(self.dataset, val_indices, transform=get_transforms("eval"))

        # data loaders
        train_loader = torch.utils.data.DataLoader(train_data,
                                                   batch_size=config["batch_size"],
                                                   shuffle=True,
                                                   )
        val_loader = torch.utils.data.DataLoader(val_data,
                                                 batch_size=config["batch_size"],
                                                 shuffle=False,
                                                 )

        # Initialization

        model = Net().to(self.device)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)

        best_accuracy = -1.0
        best_epoch = 0
        epochs_without_improvement = 0
        patience = 8

        for epoch in range(1, self.max_epochs + 1):
            engine.train(model, train_loader, criterion, optimizer, self.device)
            val_loss, val_accuracy = engine.evaluate(model, val_loader, criterion, self.device)

            scheduler.step(val_loss)

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_epoch = epoch
                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print("Stopping: validation accuracy has not improved.")
                break

        return best_accuracy, best_epoch

    def run(self):
        results = []

        for config_index, config in enumerate(self.configs):
            print(
                f"\nStarting config {config_index + 1}/{len(self.configs)}: {config}",
                flush=True
            )

            fold_accuracies = []
            best_epochs = []

            for fold_index, (train_indices, val_indices) in enumerate(self.folds):
                print(f"Starting fold {fold_index + 1}/{self.n_splits}", flush=True)
                accuracy, best_epoch = self._train_and_score_fold(
                    config,
                    fold_index,
                    train_indices,
                    val_indices,
                )
                fold_accuracies.append(accuracy)
                best_epochs.append(best_epoch)

                print(
                    f"config={config}, fold={fold_index + 1}/{self.n_splits}, "
                    f"best val accuracy={accuracy:.4f} at epoch {best_epoch}"
                )

            result = {
                **config,
                "mean_accuracy": float(np.mean(fold_accuracies)),
                "std_accuracy": float(np.std(fold_accuracies)),
                "fold_accuracies": fold_accuracies,
                "best_epochs": best_epochs,
            }
            results.append(result)

            print(
                f"CV result: {config}, "
                f"mean accuracy={result['mean_accuracy']:.4f} "
                f"+/- {result['std_accuracy']:.4f}, "
            )

        return max(results, key=lambda result: result["mean_accuracy"])


def main():
    dataset = load_training_data()

    configs = [
        {"learning_rate": lr, "weight_decay": wd, "batch_size": 32}
        for lr in (0.0005, 0.001)
        for wd in (0.0001, 0.0005)
    ]

    search = CrossValidatedSearch(
        dataset,
        configs=configs,
        n_splits=3,
        max_epochs=60,
        seed=42,
    )
    best = search.run()

    print(
        f"Selected config: lr={best['learning_rate']}, "
        f"weight_decay={best['weight_decay']}, "
        f"batch_size={best['batch_size']}, "
        f"CV accuracy={best['mean_accuracy']:.4f} "
        f"+/- {best['std_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()