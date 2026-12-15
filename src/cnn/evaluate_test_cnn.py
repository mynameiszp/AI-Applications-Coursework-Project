import torch, torchvision
from src.cnn import engine
from src.cnn.model_cnn import Net
from src.cnn.training_cnn import get_transforms, get_dataset_kwargs
from src.utils import Dataset

CLASSES = ["plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True,
        transform=get_transforms("eval"))
    loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False)

    # Load the trained model
    model = Net(**get_dataset_kwargs(Dataset.CIFAR_10))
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
    for i, name in enumerate(CLASSES):
        acc = confusion[i, i].item() / confusion[i].sum().item()
        print(f"  {name:>6}: {acc:.4f}")

    print("\nConfusion matrix (rows = true, cols = predicted):")
    print("       " + " ".join(f"{c[:5]:>5}" for c in CLASSES))
    for i, name in enumerate(CLASSES):
        print(f"{name:>6} " + " ".join(f"{v:>5}" for v in confusion[i].tolist()))

    # Save confusion matrix as a heatmap image (row-normalised, same style as BoW)
    import matplotlib.pyplot as plt

    cm = confusion.numpy()
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("CIFAR-10 CNN test confusion matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=200)
    print("Saved confusion_matrix.png")

if __name__ == "__main__":
    main()