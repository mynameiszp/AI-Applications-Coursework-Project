import os
import joblib
import numpy as np

from src import utils
from src.cv.training_cv import encode_images


def plot_confusion_matrix(confusion, classes, dataset_name, save_path):
    import matplotlib.pyplot as plt  # imported here so marking doesn't need matplotlib
    n = len(classes)
    # Normalise each row -> fraction of each true class predicted as each class
    norm = confusion / confusion.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=45, ha="right")
    ax.set_yticks(range(n), classes)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"BoW {dataset_name.name} test confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    print(f"Saved {save_path}")


def load_test_arrays(dataset_name, dsize):
    test_set = utils.load_test_data(dataset_name)
    if dataset_name == utils.Dataset.CIFAR_10:
        X_test, y_test = test_set.data, np.array(test_set.targets)
    else:
        X_test, y_test = utils.to_numpy(test_set, dsize)
    return X_test, y_test, list(test_set.classes)


def main():
    dataset_name = utils.Dataset.ICUB_WORLD

    # Load the trained model (vocabulary + classifier + feature settings)
    model = joblib.load(os.path.join('src', 'cv', f'model_bow_{dataset_name.name}.joblib'))
    print(f"Model: {model['method'].name}, step={model['step']}, k={model['kmeans'].n_clusters}, "
          f"grid_sizes={model['grid_sizes']}, use_sqrt={model['use_sqrt']}, dsize={model['dsize']}")

    # Test set: never used in training or tuning
    X_test, y_test, classes = load_test_arrays(dataset_name, model["dsize"])
    n = len(classes)
    print(f"Test images: {len(y_test)}, classes: {n}")

    # Encode test images EXACTLY like training images (k-means is NOT refitted)
    test_hist = encode_images(X_test, model)
    preds = model["clf"].predict(test_hist)

    test_acc = np.mean(preds == y_test)
    print(f"Test accuracy: {test_acc:.4f}")

    # Confusion matrix: rows = true class, columns = predicted class
    confusion = np.zeros((n, n), dtype=int)
    for t, p in zip(y_test, preds):
        confusion[t, p] += 1

    print("\nPer-class accuracy:")
    for i, name in enumerate(classes):
        acc = confusion[i, i] / confusion[i].sum()
        print(f"  {name:>10}: {acc:.4f}")

    print("\nConfusion matrix (rows = true, cols = predicted):")
    print("           " + " ".join(f"{c[:5]:>5}" for c in classes))
    for i, name in enumerate(classes):
        print(f"{name:>10} " + " ".join(f"{v:>5}" for v in confusion[i].tolist()))

    plot_confusion_matrix(confusion, classes, dataset_name,
                          save_path=f"bow_confusion_matrix_{dataset_name.name}.png")


if __name__ == "__main__":
    main()