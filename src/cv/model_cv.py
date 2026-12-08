import cv2
import numpy as np
import torch
from src import utils
from src.utils import SIFT_Method
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import KNeighborsClassifier

SEED = 42

def extract_descriptors(sift, img, method, step=4, dsize=(64, 64)):
    # TODO: grayscale → upscale → dense grid OR detector → SIFT descriptors (n, 128)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, dsize) # HYPERPARAMETER dsize
    descriptors = None
    match method:
        case SIFT_Method.DENSE:
            patch_size = step * 2
            keypoints = []
            for x in range(step, dsize[0] - step + 1, step):
                for y in range(step, dsize[1] - step + 1, step):
                    kp = cv2.KeyPoint(x, y, patch_size)
                    keypoints.append(kp)
            keypoints, descriptors = sift.compute(gray, keypoints)
        case SIFT_Method.DETECTOR:
            keypoints, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is None:
        descriptors = np.zeros((0, 128), np.float32)
    return descriptors

def show_keypoints(gray, keypoints):
    sift_image = cv2.drawKeypoints(gray, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imshow('Original', cv2.resize(gray, (256,256)))
    cv2.imshow('SIFT Keypoints', cv2.resize(sift_image, (256,256)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def extract_all(dataset, method, step=4, dsize=(64, 64)): # HYPERPARAMETER step
    sift = cv2.SIFT_create()
    return [extract_descriptors(sift, img, method=method, step=step, dsize=dsize)
            for img in dataset]

def build_vocabulary(desc_list, k, max_samples=200000): # HYPERPARAMETER k
    all_desc = np.vstack([d for d in desc_list if len(d) > 0])
    # For report need to mention it and justify max_samples.
    rng = np.random.default_rng(SEED)
    if len(all_desc) > max_samples:
        idx = rng.choice(len(all_desc), max_samples, replace=False)
        all_desc = all_desc[idx]
    kmeans = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3, random_state=SEED)
    kmeans.fit(all_desc)
    return kmeans

def bow_histograms(desc_list, kmeans):
    k = kmeans.n_clusters
    histograms = np.zeros((len(desc_list), k), np.float32)

    for i, d in enumerate(desc_list):
        if len(d) == 0:
            continue
        words = kmeans.predict(d)
        histograms[i] = np.bincount(words, minlength=k)

    sums = histograms.sum(axis=1, keepdims=True)
    histograms /= np.maximum(sums, 1)
    return histograms

def make_classifier(name): # HYPERPARAMETER name
    match name:
        case "linear_svm":
            return LinearSVC(C=1.0, max_iter=5000, random_state=SEED)
        case "rbf_svm":
            return SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED)
        case "knn":
            return KNeighborsClassifier(n_neighbors=5)
        case _:
            raise ValueError(f"Unknown classifier: {name}")
