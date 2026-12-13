import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from resnet1d import ResNet1D

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(X[i:i + bs].to(device))).cpu())
    return torch.cat(out).numpy()


def evaluate(y, probs, threshold=0.5):
    auroc = [roc_auc_score(y[:, k], probs[:, k]) for k in range(5)]
    auprc = [average_precision_score(y[:, k], probs[:, k]) for k in range(5)]
    pred = (probs >= threshold).astype(int)
    return {
        "macro_auroc": float(np.mean(auroc)),
        "macro_auprc": float(np.mean(auprc)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "auroc_per_class": dict(zip(CLASSES, [float(a) for a in auroc])),
    }


def train_model(name, data, base=32, kernel=3, dropout=0.5, lr=1e-3, wd=1e-2,
                epochs=20, bs=64, seed=42, patience=6, pos_weight=False):
    torch.manual_seed(seed)
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    X_train, y_train = X_train.to(device), y_train.to(device)

    model = ResNet1D(base=base, kernel=kernel, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pw = (len(y_train) - y_train.sum(0)) / y_train.sum(0) if pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(X_train) + bs - 1) // bs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps)

    history = {"train_loss": [], "val_loss": [], "val_auroc": [], "val_f1": []}
    best_auroc, best_epoch, bad = 0.0, 0, 0
    config = {"base": base, "kernel": kernel, "dropout": dropout}

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_train), device=device)
        total = 0.0
        for i in range(0, len(X_train), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                scheduler.step()
                continue
            optimizer.zero_grad()
            loss = criterion(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)

        probs = predict(model, X_val)
        val_loss = F.binary_cross_entropy(
            torch.from_numpy(probs).clamp(1e-7, 1 - 1e-7), y_val
        ).item()
        m = evaluate(y_val.numpy(), probs)

        history["train_loss"].append(total / len(X_train))
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(m["macro_auroc"])
        history["val_f1"].append(m["macro_f1"])
        print(f"{name} | epoch {epoch:2d} | train {total / len(X_train):.3f} | "
              f"val {val_loss:.3f} | AUROC {m['macro_auroc']:.3f} | F1 {m['macro_f1']:.3f}")

        if m["macro_auroc"] > best_auroc:
            best_auroc, best_epoch, bad = m["macro_auroc"], epoch, 0
            torch.save({"state_dict": model.state_dict(), "config": config,
                        "epoch": epoch, "val": m}, f"ResNet1D/results/{name}.pt")
        else:
            bad += 1
            if bad >= patience:
                break

    print(f"{name}: best val AUROC {best_auroc:.4f} at epoch {best_epoch} ({n_params:,} params)")
    return {"name": name, "params": n_params, "best_epoch": best_epoch,
            "best_val_auroc": best_auroc, "history": history, "config": config}
