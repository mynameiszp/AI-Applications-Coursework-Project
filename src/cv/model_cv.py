import cv2
import numpy as np
from src import utils
from src.utils import SIFT_Method
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import KNeighborsClassifier

SEED = 42

def extract_descriptors(sift, img, method, step=4, dsize=(64, 64)):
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

    if descriptors is None or len(keypoints) == 0:
        return np.zeros((0, 128), np.float32), np.zeros((0, 2), np.float32)

    positions = np.array([kp.pt for kp in keypoints], np.float32) / np.array(dsize, np.float32)
    return descriptors, positions

def show_keypoints(gray, keypoints):
    sift_image = cv2.drawKeypoints(gray, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imshow('Original', cv2.resize(gray, (256,256)))
    cv2.imshow('SIFT Keypoints', cv2.resize(sift_image, (256,256)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def extract_all(dataset, method, step=4, dsize=(64, 64)): # HYPERPARAMETER step
    sift = cv2.SIFT_create()
    results = [extract_descriptors(sift, img, method=method, step=step, dsize=dsize)
               for img in dataset]
    desc_list = [r[0] for r in results]
    pos_list = [r[1] for r in results]
    return desc_list, pos_list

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

def bow_histograms(desc_list, pos_list, kmeans, grid_sizes=(1,), use_sqrt=True):
    k = kmeans.n_clusters
    n_cells = sum(g * g for g in grid_sizes)
    histograms = np.zeros((len(desc_list), n_cells * k), np.float32)

    for i, (d, pos) in enumerate(zip(desc_list, pos_list)):
        if len(d) == 0:
            continue
        words = kmeans.predict(d)
        parts = []
        for g in grid_sizes:
            col = np.minimum((pos[:, 0] * g).astype(int), g - 1)
            row = np.minimum((pos[:, 1] * g).astype(int), g - 1)
            cell = row * g + col
            for c in range(g * g):
                parts.append(np.bincount(words[cell == c], minlength=k))
        histograms[i] = np.concatenate(parts)

    histograms /= np.maximum(histograms.sum(axis=1, keepdims=True), 1)
    if use_sqrt:
        histograms = np.sqrt(histograms)
    return histograms

def make_classifier(name, C=1.0):   # HYPERPARAMETER name, C
    match name:
        case utils.Classifier.LINEAR_SVM:
            return LinearSVC(C=C, max_iter=5000, random_state=SEED)
        case utils.Classifier.RBF_SVM:
            return SVC(kernel="rbf", C=C, gamma="scale", random_state=SEED)
        case utils.Classifier.KNN:
            return KNeighborsClassifier(n_neighbors=5)
        case _:
            raise ValueError(f"Unknown classifier: {name}")
