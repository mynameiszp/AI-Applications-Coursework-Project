from enum import Enum
import torch, torchvision
import numpy as np

class Dataset(Enum):
    CIFAR_10 = 1,
    ICUB_WORLD = 2

class SIFT_Method(Enum):
    DENSE = 1,
    DETECTOR = 2

class Classifier(Enum):
    LINEAR_SVC = 1,
    RBF_SVC = 2,
    KNN = 3,

def load_training_data(dataset_name):
    print(f"Loading {dataset_name} dataset...")
    dataset = None
    match dataset_name:
        case Dataset.CIFAR_10:
            dataset = torchvision.datasets.CIFAR10(
                root="./data",
                train=True,
                download=True,
            )
        case _:
            print(f"Failed to load {dataset_name} dataset...")
    # TODO: add Dataset.ICUB_WORLD later
    return dataset

def get_subset(dataset, images_per_class, seed):
    rng = np.random.default_rng(seed)
    y = np.array(dataset.targets)
    idx = np.concatenate([
        rng.choice(np.where(y == c)[0],
                   min(images_per_class, int((y == c).sum())),
                   replace=False)
        for c in np.unique(y)
    ])

    return torch.utils.data.Subset(dataset, idx.tolist())