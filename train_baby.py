"""
=============================================================================
train_baby.py: student CNN trained from scratch (supervised baseline)
=============================================================================

Trains the compact student CNN (SmallCNN, < 500K parameters) on the 399
labeled images with plain cross-entropy, and saves a TorchScript model.pt.

This is the supervised baseline. distill.py imports SmallCNN and
Preprocess from this file, so the architecture defined here is also the
one that gets distilled.

Data (not included in the repo):
  - data/train/      : 399 labeled 256x256 RGB JPEGs + labels.csv (7 classes)
  - data/unlabeled/  : 798 unlabeled images (used by the teacher / distill.py)

Deployment contract:
  - The model is called with x of shape (B, 3, 256, 256), float32 in [0, 1].
  - It must return (B, 7) float logits.
  - Preprocessing (resize, normalize) lives inside the saved module.
  - Total parameters must be < 500,000.
=============================================================================
"""
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader, random_split

DATA_ROOT = Path(__file__).parent / "data" / "train"
NUM_CLASSES = 7
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EPOCHS = 80
BATCH_SIZE = 16
LR = 1e-3
PREPROCESS_SIZE = 128
LR_MIN = 1e-6       # cosine annealing floor


# =============================================================================
# Dataset
# =============================================================================
class ImageDataset(Dataset):
    def __init__(self, root: Path):
        self.root = Path(root)
        self.df = pd.read_csv(self.root / "labels.csv")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = torchvision.io.read_image(str(self.root / row["filename"]))  # uint8 (3,H,W)
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] == 4:
            img = img[:3]
        img = img.float() / 255.0  # float in [0,1] — matches the server contract
        return img, int(row["label"])


# =============================================================================
# Preprocess wrapper — enforces the (B, 3, 256, 256) server contract
# =============================================================================
class Preprocess(nn.Module):
    """Wraps your network. Resizes the server's 256x256 input to `size`
    and normalizes with ImageNet mean/std before forwarding."""

    def __init__(self, net: nn.Module, size: int = 64,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.net = net
        self.size = size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, 256, 256) float in [0, 1]
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.net(x)


# =============================================================================
# Student CNN: 442,567 params with the 128x128 preprocess size (cap: 500K)
# =============================================================================
class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=2), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=2), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                           # 132x132 -> 66x66
            nn.Conv2d(64, 128, 3, padding=2), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                           # 68x68 -> 34x34
            nn.Conv2d(128, 256, 3, padding=2), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),                                   # 1x1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# =============================================================================
# Training loop
# =============================================================================
def train_one_epoch(model, loader, opt, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / total


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def log_run(data: dict) -> None:
    import csv
    import datetime
    log_path = Path(__file__).parent / "results" / "runs_log.csv"
    FIELDS = [
        "timestamp", "script", "val_acc", "n_params",
        "backbone", "image_size",
        "epochs", "learning_rate", "lr_schedule", "weight_decay",
        "batch_size", "batch_size_unlabeled",
        "preprocess_size", "conv_channels", "dropout",
        "T", "alpha",
    ]
    row = {f: "" for f in FIELDS}
    row["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row.update(data)
    log_path.parent.mkdir(exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    try:
        with log_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"Run logged -> {log_path}")
    except PermissionError:
        # runs_log.csv is open in another program (e.g. Excel). Write to a
        # timestamped fallback so this run's data is not lost.
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = log_path.parent / f"runs_log_{stamp}.csv"
        with fallback.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(row)
        print(f"WARNING: runs_log.csv is open in another app (close Excel?).")
        print(f"Run saved to fallback -> {fallback.name}")


# =============================================================================
# Main
# =============================================================================
def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 80/20 train/val split (seed=0, reproducible).
    ds = ImageDataset(DATA_ROOT)
    n_val = max(1, len(ds) // 5)
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(
        ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    inner = SmallCNN()
    model = Preprocess(inner, size=PREPROCESS_SIZE).to(device)

    n_params = count_params(model)
    print(f"Total parameters: {n_params:,}")
    assert n_params <= 500_000, f"Over cap: {n_params:,}"

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    best_val_acc, val_acc = 0.0, 0.0
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, opt, device)
        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        scheduler.step()
        print(f"Epoch {epoch:2d}  train_loss={train_loss:.3f}  "
              f"train_acc={train_acc:.3f}  val_acc={val_acc:.3f}  "
              f"lr={opt.param_groups[0]['lr']:.2e}")

    conv_channels = [m.out_channels for m in model.modules() if isinstance(m, nn.Conv2d)]
    dropout_rate = next((m.p for m in model.modules() if isinstance(m, nn.Dropout)), 0.0)
    log_run({
        "script": "train_baby",
        "val_acc": round(best_val_acc, 4),
        "n_params": n_params,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "lr_schedule": f"CosineAnnealingLR(T_max={EPOCHS}, eta_min={LR_MIN})",
        "batch_size": BATCH_SIZE,
        "preprocess_size": PREPROCESS_SIZE,
        "conv_channels": str(conv_channels),
        "dropout": dropout_rate,
        "weight_decay": opt.param_groups[0].get("weight_decay", 0),
    })

    # Restore the best-on-val checkpoint so the saved model matches the logged val_acc.
    if best_state is not None:
        model.load_state_dict(best_state)

    # Save — move to cpu + eval mode for deployment.
    model_cpu = model.cpu().eval()
    # Sanity check: the saved model must forward correctly on the server-shaped input.
    with torch.inference_mode():
        dummy = torch.rand(2, 3, 256, 256)
        out = model_cpu(dummy)
        assert out.shape == (2, 7), f"Output shape mismatch: {tuple(out.shape)}"

    # TorchScript before saving so the model can be loaded without these
    # class definitions on the import path.
    scripted = torch.jit.script(model_cpu)
    torch.jit.save(scripted, "model.pt")
    print(f"Best val_acc={best_val_acc:.4f} - saved model.pt")


if __name__ == "__main__":
    main()
