import cv2
import numpy as np
import torch
from src import utils
from src.utils import SIFT_Method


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

def build_vocabulary(desc_list, k):
    ...

def bow_histograms(desc_list, kmeans):
    # TODO: predict word for each descriptor → count → normalise → (n_images, k)
    ...

def make_classifier(name):
    # TODO: return an SVM or kNN
    ...

def main():
    dataset_name = utils.Dataset.CIFAR_10
    training_data = utils.load_training_data(dataset_name)

    X = training_data.data
    y = np.array(training_data.targets)
    descriptors = extract_all(X[:10], SIFT_Method.DENSE, step=4)

    avg = np.mean([len(d) for d in descriptors])
    print("Average descriptors per image:", avg)

if __name__ == "__main__":
    main()