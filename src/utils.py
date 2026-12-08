from enum import Enum
import torchvision

class Dataset(Enum):
    CIFAR_10 = 1,
    ICUB_WORLD = 2

class SIFT_Method(Enum):
    DENSE = 1,
    DETECTOR = 2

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