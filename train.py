"""Train the QNN and classical baselines on MNIST 0-vs-1 (8 PCA features); write results/metrics.json."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from data import prepare
from model import QNNClassifier, tiny_mlp


def accuracy(model, x, y):
    with torch.no_grad():
        return float(((model(x) > 0.5).float() == y).float().mean())


def fit(model, x_tr, y_tr, x_te, y_te, epochs, lr, batch_size, seed, name):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCELoss()
    history = []
    for epoch in range(1, epochs + 1):
        t0, total = time.time(), 0.0
        for idx in torch.randperm(len(x_tr)).split(batch_size):
            opt.zero_grad()
            p = model(x_tr[idx]).clamp(1e-6, 1 - 1e-6)  # BCE is undefined at exactly 0 or 1
            loss = loss_fn(p, y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        rec = {
            "epoch": epoch,
            "loss": total / len(x_tr),
            "train_acc": accuracy(model, x_tr, y_tr),
            "test_acc": accuracy(model, x_te, y_te),
            "seconds": time.time() - t0,
        }
        history.append(rec)
        print(f"[{name}] epoch {epoch:2d} loss {rec['loss']:.4f} train {rec['train_acc']:.4f} "
              f"test {rec['test_acc']:.4f} ({rec['seconds']:.0f}s)", flush=True)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.manual_seed(args.seed)  # before model construction, so weight init is reproducible

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f_tr, y_tr, f_te, y_te, pipe = prepare(args.n_train, args.seed)
    x_tr, x_te = torch.from_numpy(f_tr), torch.from_numpy(f_te)
    t_tr, t_te = torch.from_numpy(y_tr), torch.from_numpy(y_te)

    logreg = LogisticRegression().fit(f_tr, y_tr)
    results = {
        "config": vars(args),
        "n_test": len(y_te),
        "pca_explained_variance_ratio": pipe.named_steps["pca"].explained_variance_ratio_.tolist(),
        "models": {
            "logreg": {"params": logreg.coef_.size + logreg.intercept_.size,
                       "test_acc": float(logreg.score(f_te, y_te))},
        },
    }
    print(f"[logreg] test {results['models']['logreg']['test_acc']:.4f}")

    for name, model in [("mlp", tiny_mlp()), ("qnn", QNNClassifier(args.reps, args.seed))]:
        hist = fit(model, x_tr, t_tr, x_te, t_te, args.epochs, args.lr, args.batch_size, args.seed, name)
        with torch.no_grad():
            pred = (model(x_te) > 0.5).float()
        results["models"][name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "test_acc": hist[-1]["test_acc"],
            "history": hist,
            "test_pred": pred.int().tolist(),
        }
        torch.save(model.state_dict(), out / f"{name}.pt")

    results["test_labels"] = y_te.astype(int).tolist()
    (out / "metrics.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({k: {"params": v["params"], "test_acc": v["test_acc"]} for k, v in results["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
