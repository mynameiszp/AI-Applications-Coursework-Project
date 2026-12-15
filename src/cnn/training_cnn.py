import os
import time
import torch, torchvision

from src.cnn import engine
from src.cnn.model_cnn import Net
from src.result_logger import log_result
from src import utils

def train_model(dataset_name,
                dataset,
                n_epochs,
                batch_size=128,
                learning_rate=0.001,
                USE_GPU=True,
                seed=None,
                return_state_dict_only=True,
                kwargs=None,
                weight_decay=5e-4,
                label_smoothing=0.1,
                val_dataset=None,
                image_size=32):
    if kwargs is None:
        kwargs = {}

    if seed is not None:
        engine.set_seed(seed)

    if USE_GPU and torch.cuda.is_available():
        device = torch.device('cuda')
    elif USE_GPU and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    images_per_class = 5000
    dataset = utils.get_subset(dataset, images_per_class=images_per_class, seed=seed)

    if val_dataset is None:
        # Create train-val split
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_split, val_split = torch.utils.data.random_split(dataset, [train_size, val_size])
        # Datasets with transforms
        train_data = engine.SubsetWithTransform(dataset, train_split.indices, get_transforms('train', dataset_name=dataset_name))
        val_data = engine.SubsetWithTransform(dataset, val_split.indices, get_transforms('eval', dataset_name=dataset_name))
        train_eval_data = engine.SubsetWithTransform(dataset, train_split.indices, get_transforms('eval', dataset_name=dataset_name))
    else:  # iCub: split by object
        all_idx = list(range(len(dataset)))
        train_data = engine.SubsetWithTransform(dataset, all_idx, get_transforms('train', image_size, dataset_name=dataset_name))
        train_eval_data = engine.SubsetWithTransform(dataset, all_idx, get_transforms('eval', image_size, dataset_name=dataset_name))
        val_data = engine.SubsetWithTransform(val_dataset, list(range(len(val_dataset))),
                                              get_transforms('eval', image_size, dataset_name=dataset_name))

    # Dataloaders
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=2, persistent_workers=True)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False)
    train_eval_loader = torch.utils.data.DataLoader(train_eval_data, batch_size=batch_size, shuffle=False)

    # Model, loss, optimizer, scheduler
    model = Net(**kwargs)
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    criterion.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Training loop with early stopping
    train_losses, val_losses, val_accuracies, train_accuracies = [], [], [], []
    best_val_accuracy = -1.0
    best_epoch = 0
    best_weights = None
    epochs_without_improvement = 0
    patience = 10
    start = time.time()
    train_accuracy = 0

    for epoch in range(n_epochs):
        train_loss = engine.train(model, train_loader, criterion, optimizer, device)
        if (epoch + 1) % 5 == 0 or epoch == n_epochs - 1:
            _, train_accuracy = engine.evaluate(model, train_eval_loader, criterion, device)
        print(f"Epoch [{epoch + 1}/{n_epochs}], Training Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.4f}")

        val_loss, val_accuracy = engine.evaluate(model, val_loader, criterion, device)
        print(f"Epoch [{epoch + 1}/{n_epochs}], Val Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}, "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        scheduler.step()
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            best_weights = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Stopping early at epoch {epoch + 1}: no val improvement for {patience} epochs.")
            break

    if best_weights is None:
        raise ValueError("Training must run for at least one epoch.")

    model.load_state_dict(best_weights)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = {"arch": "resnet9", "conv_channels": "64-128-128res-256-512-512res",
              "dropout": kwargs.get("dropout", 0), "n_params": n_params, "lr": learning_rate,
              "batch_size": batch_size, "images_per_class": images_per_class,
              "weight_decay": 5e-4, "label_smoothing": 0.1, "scheduler": "cosine"}

    log_result("results_cnn.csv", dataset_name, "resnet-9", params,
               seed, best_epoch, best_val_accuracy, train_time=time.time() - start)
    print(f"best val accuracy={best_val_accuracy:.4f} at epoch {best_epoch}")

    # Return the model's state_dict (weights) - DO NOT CHANGE THIS
    if return_state_dict_only:
        return model.state_dict()
    return model.state_dict(), train_losses, train_accuracies, val_losses, val_accuracies

NORM_STATS = {
    utils.Dataset.CIFAR_10:   ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    utils.Dataset.ICUB_WORLD: ((0.3446, 0.3087, 0.2760), (0.2520, 0.2292, 0.2081)),
}

def get_transforms(mode='train', image_size=32, dataset_name=utils.Dataset.CIFAR_10):
    T = torchvision.transforms
    mean, std = NORM_STATS[dataset_name]
    norm = T.Normalize(mean, std)
    resize = T.Resize((image_size, image_size))
    if mode == 'train':
        return T.Compose([resize, T.RandomCrop(image_size, padding=image_size // 8),
                          T.RandomHorizontalFlip(), T.ToTensor(), norm, T.RandomErasing(p=0.5)])
    elif mode == 'eval':
        return T.Compose([resize, T.ToTensor(), norm])
    raise ValueError(f"Unknown mode {mode} for transforms, must be 'train' or 'eval'.")

def get_dataset_kwargs(dataset_name):
    match dataset_name:
        case utils.Dataset.CIFAR_10:
            return {"input_channels": 3, "num_classes": 10}
        case utils.Dataset.ICUB_WORLD:
            return {"input_channels": 3, "num_classes": 10}
    return None

def plot_accuracy(dataset_name, train_accuracies, val_accuracies):
    import matplotlib.pyplot as plt  # imported here so marking doesn't need matplotlib
    save_path = f"{dataset_name}_accuracy_curve.png"
    epochs = range(1, len(val_accuracies) + 1)
    # Skip epochs where train accuracy wasn't computed (None)
    train_points = [(e, a) for e, a in zip(epochs, train_accuracies) if a is not None]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([e for e, _ in train_points], [a for _, a in train_points],  label="Train accuracy")
    ax.plot(epochs, val_accuracies, label="Validation accuracy")

    best = max(range(len(val_accuracies)), key=lambda i: val_accuracies[i])
    ax.axvline(best + 1, linestyle="--", color="grey", linewidth=1)
    ax.annotate(f"best val {val_accuracies[best]:.4f}\n(epoch {best + 1})",
                xy=(best + 1, val_accuracies[best]), xytext=(10, -30),
                textcoords="offset points", fontsize=8)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{dataset_name} train vs validation accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    print(f"Saved {save_path}")

ICUB_IMAGE_SIZE = 64

def main():
    dataset_name = utils.Dataset.ICUB_WORLD
    training_data = utils.load_training_data(dataset_name)

    val_data, image_size = None, 32
    if dataset_name == utils.Dataset.ICUB_WORLD:
        val_data = utils.ICubWorld(utils.extract_archives(utils.ICUB_DIR), split="val")
        image_size = ICUB_IMAGE_SIZE

    print(training_data.classes, len(training_data), "val:", len(val_data) if val_data else "random split")
    model_weights, train_losses, train_accs, val_losses, val_accs = train_model(
        dataset_name, training_data, n_epochs=100, seed=42, return_state_dict_only=False,
        kwargs=get_dataset_kwargs(dataset_name), val_dataset=val_data, image_size=image_size)
    plot_accuracy(dataset_name, train_accs, val_accs)

    model_save_path = os.path.join('src/cnn', f'model_weights_cnn_{dataset_name.name}.pth')
    torch.save(model_weights, f=model_save_path)

if __name__ == "__main__":
    main()