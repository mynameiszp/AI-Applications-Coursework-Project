import os
import joblib
import torchvision
import numpy as np

from src.cv.training_cv import encode_images

CLASSES = ["plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def plot_confusion_matrix(confusion, save_path="bow_confusion_matrix.png"):
    import matplotlib.pyplot as plt  # imported here so marking doesn't need matplotlib
    # Normalise each row -> fraction of each true class predicted as each class
    norm = confusion / confusion.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("BoW test confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    print(f"Saved {save_path}")


def main():
    # Test set: 10,000 images never used in training or tuning
    test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=True)
    X_test, y_test = test_set.data, np.array(test_set.targets)

    # Load the trained model (vocabulary + classifier + feature settings)
    model = joblib.load(os.path.join('src', 'cv', 'model_bow.joblib'))
    print(f"Model: {model['method'].name}, step={model['step']}, k={model['kmeans'].n_clusters}, "
          f"grid_sizes={model['grid_sizes']}, use_sqrt={model['use_sqrt']}")

    # Encode test images EXACTLY like training images (k-means is NOT refitted)
    test_hist = encode_images(X_test, model)
    preds = model["clf"].predict(test_hist)

    test_acc = np.mean(preds == y_test)
    print(f"Test accuracy: {test_acc:.4f}")

    # Confusion matrix: rows = true class, columns = predicted class
    confusion = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_test, preds):
        confusion[t, p] += 1

    print("\nPer-class accuracy:")
    for i, name in enumerate(CLASSES):
        acc = confusion[i, i] / confusion[i].sum()
        print(f"  {name:>6}: {acc:.4f}")

    print("\nConfusion matrix (rows = true, cols = predicted):")
    print("       " + " ".join(f"{c[:5]:>5}" for c in CLASSES))
    for i, name in enumerate(CLASSES):
        print(f"{name:>6} " + " ".join(f"{v:>5}" for v in confusion[i].tolist()))

    plot_confusion_matrix(confusion)


if __name__ == "__main__":
    main()