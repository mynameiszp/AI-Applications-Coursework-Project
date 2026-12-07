import cv2
import numpy as np

def extract_descriptors(img, method, step):
    # TODO: grayscale → upscale → dense grid OR detector → SIFT descriptors (n, 128)
    ...

def extract_all(images, method, step):
    # TODO: run extract_descriptors on every image → list of arrays
    ...

def build_vocabulary(desc_list, k):
    # TODO: stack descriptors → sample → fit k-means → return kmeans
    ...

def bow_histograms(desc_list, kmeans):
    # TODO: predict word for each descriptor → count → normalise → (n_images, k)
    ...

def make_classifier(name):
    # TODO: return an SVM or kNN
    ...