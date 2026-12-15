from enum import Enum
import torch, torchvision
import numpy as np
import tarfile, zipfile
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset as TorchDataset

from src.cnn import engine

ICUB_DIR = Path("./icub")

class Dataset(Enum):
    CIFAR_10 = 1,
    ICUB_WORLD = 2

class SIFT_Method(Enum):
    DENSE = 1,
    DETECTOR = 2

class Classifier(Enum):
    LINEAR_SVM = 1,
    RBF_SVM = 2,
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
        case Dataset.ICUB_WORLD:
            root = extract_archives(ICUB_DIR)
            splits = {s: ICubWorld(root, split=s) for s in ("train", "val", "test")}

            total = sum(len(d) for d in splits.values())
            for name, d in splits.items():
                print(f"{name:5s}: {len(d):6d} images  ({100 * len(d) / total:.1f}%)")
            print(f"total: {total:6d}")

            dataset = ICubWorld(root, split="train")
            #print(compute_mean_std(dataset, image_size=64))
        case _:
            print(f"Failed to load {dataset_name} dataset...")
    return dataset

def compute_mean_std(dataset, image_size=64, batch_size=256):
    T = torchvision.transforms
    tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor()])  # no Normalize here
    data = engine.SubsetWithTransform(dataset, list(range(len(dataset))), tf)
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, num_workers=2)

    total = torch.zeros(3)
    total_sq = torch.zeros(3)
    n_pixels = 0
    for x, _ in loader:                      # x shape: [B, 3, H, W]
        total += x.sum(dim=[0, 2, 3])        # sum per channel
        total_sq += (x ** 2).sum(dim=[0, 2, 3])
        n_pixels += x.shape[0] * x.shape[2] * x.shape[3]

    mean = total / n_pixels
    std = (total_sq / n_pixels - mean ** 2).sqrt()   # Var = E[x²] − (E[x])²
    return tuple(mean.tolist()), tuple(std.tolist())

def load_test_data(dataset_name):
    match dataset_name:
        case Dataset.CIFAR_10:
            return torchvision.datasets.CIFAR10(root="./data", train=False, download=True)
        case Dataset.ICUB_WORLD:
            return ICubWorld(extract_archives(ICUB_DIR), split="test")

def extract_archives(root):
    out = root / "extracted"
    if out.exists():                      # extract only once
        return out
    for archive in root.iterdir():
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
        elif archive.name.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(archive) as t:
                t.extractall(out, filter="data")
    return out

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

def _category_and_object(path):
    # finds e.g. ("book", "book3") anywhere in the path
    for cat, obj in zip(path.parts, path.parts[1:]):
        if obj.startswith(cat) and obj[len(cat):].isdigit():
            return cat, obj
    return None

class ICubWorld(TorchDataset):
    def __init__(self, root, split="train", n_test_objects=2, n_val_objects=1,
                 step=10, transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val' or 'test', got {split}")
        self.transform = transform

        # 1. group frames by sequence folder
        sequences = {}
        for p in Path(root).rglob("*.jpg"):
            info = _category_and_object(p)
            if info:
                sequences.setdefault(p.parent, []).append((p, *info))

        # 2. which objects belong to each category
        objects = {}
        for frames in sequences.values():
            _, cat, obj = frames[0]
            objects.setdefault(cat, set()).add(obj)

        # 3. assign each object to train / val / test
        num = lambda cat, obj: int(obj[len(cat):])
        split_of = {}
        for cat, objs in objects.items():
            ordered = sorted(objs, key=lambda o: num(cat, o))
            for o in ordered[-n_test_objects:]:
                split_of[o] = "test"
            for o in ordered[-(n_test_objects + n_val_objects):-n_test_objects]:
                split_of[o] = "val"

        self.classes = sorted(objects)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # 4. keep every `step`-th frame of the objects in this split
        self.samples = []
        for frames in sequences.values():
            for p, cat, obj in sorted(frames)[::step]:
                if split_of.get(obj, "train") == split:
                    self.samples.append((p, self.class_to_idx[cat]))

        # a targets list, in case utils.get_subset needs labels the way CIFAR10 has them
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

def to_numpy(dataset, size):
    """PIL dataset -> (N, H, W, 3) uint8 array + labels, resized once on load."""
    X = np.stack([np.array(img.convert("RGB").resize(size)) for img, _ in dataset])
    y = np.array(dataset.targets)
    return X, y
