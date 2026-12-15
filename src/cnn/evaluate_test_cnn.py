import torch, torchvision

from src import utils
from src.cnn import engine
from src.cnn.model_cnn import Net
from src.cnn.training_cnn import get_transforms, get_dataset_kwargs
from src.utils import Dataset

CIFAR10_CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
ICUB_WORLD_CLASSES = ['book', 'cellphone', 'hairbrush', 'hairclip', 'mouse', 'pencilcase', 'perfume', 'ringbinder', 'sunglasses', 'wallet']

def main():
    dataset_name = Dataset.ICUB_WORLD
    classes = get_classes(dataset_name)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    IMAGE_SIZE = 64
    test_set = utils.load_test_data(dataset_name)
    test_data = engine.SubsetWithTransform(
        test_set, list(range(len(test_set))), get_transforms('eval', IMAGE_SIZE)
    )
    loader = torch.utils.data.DataLoader(test_data, batch_size=256, shuffle=False)

    # Load the trained model
    model = Net(**get_dataset_kwargs(dataset_name))
    model.load_state_dict(torch.load("src/cnn/model_weights_cnn.pth", map_location=device))
    model.to(device)
    model.eval()

    # Overall accuracy (plain CE loss, no label smoothing, for an honest loss)
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc = engine.evaluate(model, loader, criterion, device)
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    # Confusion matrix: rows = true class, columns = predicted class
    confusion = torch.zeros(10, 10, dtype=torch.long)
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images.to(device)).argmax(dim=1).cpu()
            for t, p in zip(labels, preds):
                confusion[t, p] += 1

    print("\nPer-class accuracy:")
    for i, name in enumerate(classes):
        acc = confusion[i, i].item() / confusion[i].sum().item()
        print(f"  {name:>6}: {acc:.4f}")

    print("\nConfusion matrix (rows = true, cols = predicted):")
    print("       " + " ".join(f"{c[:5]:>5}" for c in classes))
    for i, name in enumerate(classes):
        print(f"{name:>6} " + " ".join(f"{v:>5}" for v in confusion[i].tolist()))

    # Save confusion matrix as a heatmap image
    import matplotlib.pyplot as plt

    cm = confusion.numpy()
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), classes, rotation=45, ha="right")
    ax.set_yticks(range(10), classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{dataset_name} test confusion matrix (acc = {test_acc:.4f})")

    # write the count in each cell; white text on dark cells
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "black")

    fig.colorbar(im, ax=ax, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=200)
    print("Saved confusion_matrix.png")

def get_classes(dataset_name):
    match dataset_name:
        case Dataset.CIFAR_10:
            return CIFAR10_CLASSES
        case Dataset.ICUB_WORLD:
            return ICUB_WORLD_CLASSES
        case _:
            return None


if __name__ == "__main__":
    main()