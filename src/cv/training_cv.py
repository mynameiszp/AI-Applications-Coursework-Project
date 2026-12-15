import os
import time
import joblib
import torch
import numpy as np

from src.cnn import engine
from src.cv.model_cv import extract_all, build_vocabulary, bow_histograms, make_classifier
from src.result_logger import log_result
from src import utils
from src.utils import SIFT_Method


def train_model(dataset_name,
                dataset,
                val_dataset=None,
                method=SIFT_Method.DENSE,
                step=8,
                k=500,
                classifier=utils.Classifier.LINEAR_SVM,
                C=1.0,
                seed=None,
                dsize=(64, 64),
                max_samples=200000,
                grid_sizes=(1,),
                use_sqrt=True):
    if seed is not None:
        engine.set_seed(seed)

    if val_dataset is None:            # CIFAR: keep your existing code
        subset = utils.get_subset(dataset, images_per_class=5000, seed=seed)
        train_size = int(0.8 * len(subset))
        val_size = len(subset) - train_size
        train_split, val_split = torch.utils.data.random_split(subset, [train_size, val_size])

        subset_idx = np.array(subset.indices)
        train_idx = subset_idx[train_split.indices]
        val_idx = subset_idx[val_split.indices]
        X_all, y_all = dataset.data, np.array(dataset.targets)
        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_val, y_val = X_all[val_idx], y_all[val_idx]
    else:                              # iCub: split by object
        X_train, y_train = utils.to_numpy(dataset, dsize)
        X_val, y_val = utils.to_numpy(val_dataset, dsize)

    start = time.time()

    # 1. Local features: SIFT descriptors for every image
    train_desc, train_pos = extract_all(X_train, method, step=step, dsize=dsize)
    val_desc, val_pos = extract_all(X_val, method, step=step, dsize=dsize)

    # 2. Visual vocabulary: k-means on TRAINING descriptors only
    kmeans = build_vocabulary(train_desc, k, max_samples=max_samples)

    # 3. Encode every image as a histogram of visual words
    train_hist = bow_histograms(train_desc, train_pos, kmeans, grid_sizes, use_sqrt)
    val_hist = bow_histograms(val_desc, val_pos, kmeans, grid_sizes, use_sqrt)

    # 4. Classifier: the only supervised step
    clf = make_classifier(classifier, C)
    clf.fit(train_hist, y_train)

    train_accuracy = clf.score(train_hist, y_train)
    val_accuracy = clf.score(val_hist, y_val)
    train_time = time.time() - start

    avg_descriptors = np.mean([len(d) for d in train_desc])
    print(f"[{method.name}, step={step}, k={k}, {classifier}, C={C}] "
          f"Train Accuracy: {train_accuracy:.4f}, Val Accuracy: {val_accuracy:.4f}, "
          f"Avg descriptors: {avg_descriptors:.1f}, Time: {train_time:.1f}s")

    params = {"method": method.name, "step": step if method == SIFT_Method.DENSE else None,
              "dsize": dsize[0], "k": k, "classifier": classifier,
              "train_images": len(y_train), "max_samples": max_samples,
              "avg_descriptors": round(float(avg_descriptors), 1),
              "train_accuracy": round(train_accuracy, 4),
              "grid_sizes": grid_sizes, "use_sqrt": use_sqrt, "C": C}

    log_result("results_cv.csv", dataset_name, "bow-sift", params,
               seed, 0, val_accuracy, train_time=train_time)

    model = {"kmeans": kmeans, "clf": clf, "method": method, "step": step, "dsize": dsize, "grid_sizes": grid_sizes, "use_sqrt": use_sqrt}
    return model, val_accuracy

def encode_images(images, model):
    # Same processing for val and test: SIFT -> nearest visual word -> histogram
    desc, pos = extract_all(images, model["method"], step=model["step"], dsize=model["dsize"])
    return bow_histograms(desc, pos, model["kmeans"], model["grid_sizes"], model["use_sqrt"])

def main():
    dataset_name = utils.Dataset.ICUB_WORLD
    training_data = utils.load_training_data(dataset_name)
    val_data = utils.ICubWorld(utils.extract_archives(utils.ICUB_DIR), split="val")
    model, _ = train_model(dataset_name, training_data, val_dataset=val_data,
                           method=SIFT_Method.DENSE, step=4, k=2500, classifier=utils.Classifier.LINEAR_SVM, seed=42,
                           use_sqrt=True, C=0.1) #grid_sizes=(1,3)

    model_save_path = os.path.join('src', 'cv', f'model_bow_{dataset_name.name}.joblib')
    joblib.dump(model, model_save_path)
    print(f"Saved {model_save_path}")


if __name__ == "__main__":
    main()