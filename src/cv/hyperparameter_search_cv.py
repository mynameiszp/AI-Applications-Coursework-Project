from src.cv.training_cv import train_model
from src import utils
from src.utils import SIFT_Method


def grid_search(dataset_name, dataset, seed):
    steps = [4, 8, 12]
    ks = [100, 500, 2500]
    Cs = [0.1, 1.0, 10.0]
    classifier = utils.Classifier.LINEAR_SVC   # chosen from the first grid search

    results = []
    for step in steps:
        for k in ks:
            for C in Cs:
                _, val_accuracy = train_model(dataset_name, dataset, method=SIFT_Method.DENSE,
                                              step=step, k=k, classifier=classifier, C=C, seed=seed)
                results.append({"method": SIFT_Method.DENSE, "step": step, "k": k,
                                "C": C, "val_accuracy": val_accuracy})

    # Detector: step is not used, so only vary k and C
    for k in ks:
        for C in Cs:
            _, val_accuracy = train_model(dataset_name, dataset, method=SIFT_Method.DETECTOR,
                                          k=k, classifier=classifier, C=C, seed=seed)
            results.append({"method": SIFT_Method.DETECTOR, "step": None, "k": k,
                            "C": C, "val_accuracy": val_accuracy})
    return results


def plot_accuracy_vs_k(dataset_name, results, C):
    import matplotlib.pyplot as plt  # imported here so marking doesn't need matplotlib
    save_path = f"{dataset_name}_bow_accuracy_vs_k_C{C}.png"

    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = sorted({(r["method"].name, r["step"]) for r in results if r["C"] == C}, key=str)
    for method_name, step in lines:
        rows = sorted([r for r in results if r["C"] == C
                       and r["method"].name == method_name and r["step"] == step],
                      key=lambda r: r["k"])
        label = f"{method_name} step={step}" if step is not None else method_name
        ax.plot([r["k"] for r in rows], [r["val_accuracy"] for r in rows], marker="o", label=label)

    ax.set_xlabel("Vocabulary size k")
    ax.set_ylabel("Validation accuracy")
    ax.set_title(f"{dataset_name} BoW validation accuracy vs k (linear SVM, C={C})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    print(f"Saved {save_path}")


def main():
    dataset_name = utils.Dataset.CIFAR_10
    training_data = utils.load_training_data(dataset_name)
    seed = 42

    results = grid_search(dataset_name, training_data, seed)
    for C in [0.1, 1.0, 10.0]:
        plot_accuracy_vs_k(dataset_name, results, C)

    results.sort(key=lambda r: r["val_accuracy"], reverse=True)
    print("Top 5 settings:")
    for r in results[:5]:
        print(f"  {r['method'].name}, step={r['step']}, k={r['k']}, C={r['C']}: "
              f"val accuracy={r['val_accuracy']:.4f}")


if __name__ == "__main__":
    main()