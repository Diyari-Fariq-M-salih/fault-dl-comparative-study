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
from src.models.ae_classifier import AEClassifier


run_name = "ae_classifier_cwru_faultonly_v1_nonoverlap_valsplit"


def filter_fault_only_and_remap(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
):
    keep_mask = np.isin(y, [1, 2, 3])

    x = x[keep_mask]
    y = y[keep_mask]
    groups = groups[keep_mask]

    remap = {1: 0, 2: 1, 3: 2}
    y = np.array([remap[int(label)] for label in y], dtype=np.int64)

    return x, y, groups


def make_split(x: np.ndarray, y: np.ndarray, groups: np.ndarray):
    train_files = {"105", "118", "130"}
    val_files = {"169", "185", "197"}
    test_files = {"209", "222", "234"}

    train_mask = np.isin(groups, list(train_files))
    val_mask = np.isin(groups, list(val_files))
    test_mask = np.isin(groups, list(test_files))

    x_train = x[train_mask]
    y_train = y[train_mask]

    x_val = x[val_mask]
    y_val = y[val_mask]

    x_test = x[test_mask]
    y_test = y[test_mask]

    return x_train, y_train, x_val, y_val, x_test, y_test


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    (results_dir / "logs").mkdir(exist_ok=True)
    (results_dir / "checkpoints").mkdir(exist_ok=True)
    (results_dir / "tables").mkdir(exist_ok=True)

    x, y, groups, meta = build_phase1_dataset(
        root_dir="data/raw/cwru_phase1_expanded",
        window_size=1024,
        stride=1024,
        normalize=True,
    )

    x, y, groups = filter_fault_only_and_remap(x, y, groups)
    x_train, y_train, x_val, y_val, x_test, y_test = make_split(x, y, groups)

    print("Train shape:", x_train.shape, y_train.shape)
    print("Val shape:", x_val.shape, y_val.shape)
    print("Test shape:", x_test.shape, y_test.shape)
    print("Train label counts:", Counter(y_train.tolist()))
    print("Val label counts:", Counter(y_val.tolist()))
    print("Test label counts:", Counter(y_test.tolist()))

    x_train = np.expand_dims(x_train, axis=1).astype(np.float32)
    x_val = np.expand_dims(x_val, axis=1).astype(np.float32)
    x_test = np.expand_dims(x_test, axis=1).astype(np.float32)

    train_dataset = TensorDataset(
        torch.tensor(x_train),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_dataset = TensorDataset(
        torch.tensor(x_val),
        torch.tensor(y_val, dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = AEClassifier(input_dim=1024, latent_dim=64, num_classes=3).to(device)

    cls_criterion = nn.CrossEntropyLoss()
    recon_criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 20
    best_val_loss = float("inf")
    best_state = None
    patience = 4
    patience_counter = 0
    recon_weight = 0.2

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_running_loss = 0.0
        train_correct = 0
        train_total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            recon, logits = model(xb)
            target_flat = xb.squeeze(1)

            cls_loss = cls_criterion(logits, yb)
            recon_loss = recon_criterion(recon, target_flat)
            loss = cls_loss + recon_weight * recon_loss

            loss.backward()
            optimizer.step()

            train_running_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == yb).sum().item()
            train_total += yb.size(0)

        train_loss = train_running_loss / train_total
        train_acc = train_correct / train_total

        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                recon, logits = model(xb)
                target_flat = xb.squeeze(1)

                cls_loss = cls_criterion(logits, yb)
                recon_loss = recon_criterion(recon, target_flat)
                loss = cls_loss + recon_weight * recon_loss

                val_running_loss += loss.item() * xb.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
                val_total += yb.size(0)

        val_loss = val_running_loss / val_total
        val_acc = val_correct / val_total

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    training_time = time.time() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            _, logits = model(xb)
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
    print(classification_report(all_targets, all_preds, digits=4, zero_division=0))

    checkpoint_path = results_dir / "checkpoints" / f"{run_name}.pt"
    metrics_path = results_dir / "tables" / f"{run_name}_metrics.json"

    torch.save(model.state_dict(), checkpoint_path)

    metrics = {
        "run_name": run_name,
        "dataset": "CWRU fault-only",
        "model": "AE+Classifier",
        "classes": ["inner_race", "ball", "outer_race"],
        "label_mapping": {
            "inner_race": 0,
            "ball": 1,
            "outer_race": 2,
        },
        "window_size": 1024,
        "stride": 1024,
        "normalize": True,
        "split": {
            "train_files": ["105", "118", "130"],
            "val_files": ["169", "185", "197"],
            "test_files": ["209", "222", "234"],
        },
        "model_config": {
            "input_dim": 1024,
            "latent_dim": 64,
            "recon_weight": recon_weight,
        },
        "train_shape": list(x_train.shape),
        "val_shape": list(x_val.shape),
        "test_shape": list(x_test.shape),
        "test_accuracy": acc,
        "test_macro_f1": f1,
        "training_time_sec": training_time,
        "best_val_loss": best_val_loss,
        "confusion_matrix": cm.tolist(),
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved:")
    print(checkpoint_path)
    print(metrics_path)


if __name__ == "__main__":
    main()