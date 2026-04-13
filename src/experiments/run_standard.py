from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.loaders.cwru import build_phase1_dataset
from src.models.cnn1d import CNN1D


def make_split(x: np.ndarray, y: np.ndarray, groups: np.ndarray):
    train_files = {"97", "105", "118", "130", "169", "185", "197"}
    test_files = {"209", "222", "234"}

    train_mask = np.isin(groups, list(train_files))
    test_mask = np.isin(groups, list(test_files))

    x_train = x[train_mask]
    y_train = y[train_mask]
    x_test = x[test_mask]
    y_test = y[test_mask]

    return x_train, y_train, x_test, y_test


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    (results_dir / "logs").mkdir(exist_ok=True)
    (results_dir / "checkpoints").mkdir(exist_ok=True)
    (results_dir / "tables").mkdir(exist_ok=True)

    x, y, groups, meta = build_phase1_dataset(
        root_dir="data/raw/cwru_phase1_expanded",
        window_size=1024,
        stride=512,
        normalize=True,
    )

    x_train, y_train, x_test, y_test = make_split(x, y, groups)

    print("Train shape:", x_train.shape, y_train.shape)
    print("Test shape:", x_test.shape, y_test.shape)
    print("Train label counts:", Counter(y_train.tolist()))
    print("Test label counts:", Counter(y_test.tolist()))

    x_train = np.expand_dims(x_train, axis=1).astype(np.float32)  # (N, 1, 1024)
    x_test = np.expand_dims(x_test, axis=1).astype(np.float32)

    train_dataset = TensorDataset(
        torch.tensor(x_train),
        torch.tensor(y_train, dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = CNN1D(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 15
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        print(f"Epoch {epoch:02d} | loss={epoch_loss:.4f} | acc={epoch_acc:.4f}")

    training_time = time.time() - start_time

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(yb.numpy().tolist())

    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="macro")
    cm = confusion_matrix(all_targets, all_preds)

    print("\nTest Accuracy:", acc)
    print("Test Macro F1:", f1)
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n")
    print(classification_report(all_targets, all_preds, digits=4))

    torch.save(model.state_dict(), results_dir / "checkpoints" / "cnn1d_cwru_phase1.pt")

    metrics = {
        "dataset": "CWRU phase1 expanded",
        "model": "1D-CNN",
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "test_accuracy": acc,
        "test_macro_f1": f1,
        "training_time_sec": training_time,
        "confusion_matrix": cm.tolist(),
    }

    with open(results_dir / "tables" / "cnn1d_cwru_phase1_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved:")
    print(results_dir / "checkpoints" / "cnn1d_cwru_phase1.pt")
    print(results_dir / "tables" / "cnn1d_cwru_phase1_metrics.json")


if __name__ == "__main__":
    main()