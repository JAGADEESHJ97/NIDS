"""Model evaluation: per-class metrics, FPR, confusion matrix, ROC-AUC, inference latency."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from nids import config

BENIGN_ID = config.CLASS_TO_ID["BENIGN"]


def false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of truly benign flows flagged as any attack."""
    benign = y_true == BENIGN_ID
    return float((y_pred[benign] != BENIGN_ID).mean()) if benign.any() else 0.0


def detection_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of attack flows flagged as any attack (binary recall)."""
    attack = y_true != BENIGN_ID
    return float((y_pred[attack] != BENIGN_ID).mean()) if attack.any() else 0.0


def latency(model, X: pd.DataFrame, n: int = 200) -> dict[str, float]:
    rows = X.sample(min(n, len(X)), random_state=0)
    single = []
    for i in range(len(rows)):
        r = rows.iloc[[i]]
        t0 = time.perf_counter()
        model.predict_proba(r)
        single.append((time.perf_counter() - t0) * 1e3)
    batch = X.iloc[: min(len(X), 10_000)]
    t0 = time.perf_counter()
    model.predict_proba(batch)
    per_flow_batch = (time.perf_counter() - t0) * 1e3 / len(batch)
    return {"single_ms_median": float(np.median(single)), "batch_ms_per_flow": float(per_flow_batch)}


def evaluate(model, X: pd.DataFrame, y: np.ndarray) -> dict:
    proba = model.predict_proba(X)
    y_pred = np.argmax(proba, axis=1)
    labels = list(range(len(config.CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y, y_pred, labels=labels, zero_division=0)
    present = np.unique(y)
    try:
        y_bin = label_binarize(y, classes=labels)
        auc = float(roc_auc_score(y_bin[:, present], proba[:, present], average="macro"))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_precision": float(np.mean(p[present])),
        "macro_recall": float(np.mean(r[present])),
        "roc_auc_ovr_macro": auc,
        "false_positive_rate": false_positive_rate(y, y_pred),
        "detection_rate": detection_rate(y, y_pred),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(config.CLASSES)
        },
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
        "_proba": proba,  # stripped before JSON
    }


def plot_confusion(cm: list[list[int]], title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm, dtype=float)
    norm = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(config.CLASSES)), config.CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(config.CLASSES)), config.CLASSES)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{int(cm_arr[i, j])}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_roc(y: np.ndarray, proba: np.ndarray, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(config.CLASSES):
        yi = (y == i).astype(int)
        if yi.min() == yi.max():
            continue
        fpr, tpr, _ = roc_curve(yi, proba[:, i])
        ax.plot(fpr, tpr, label=f"{c} (AUC {roc_auc_score(yi, proba[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(results: dict[str, dict], best: str, out_dir: Path, dataset_note: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    (out_dir / "metrics.json").write_text(json.dumps(clean, indent=2))

    lines = [
        "# Model Comparison Report", "",
        f"Dataset: {dataset_note}", "",
        f"**Selected model: {best}** (highest validation macro-F1)", "",
        "## Test-set summary", "",
        "| Model | Accuracy | Macro-F1 | Macro Recall | Detection rate | FPR | ROC-AUC | Latency (single, ms) | Latency (batch, ms/flow) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in clean.items():
        lat = m.get("latency", {})
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['macro_recall']:.4f} | "
            f"{m['detection_rate']:.4f} | {m['false_positive_rate']:.4f} | {m['roc_auc_ovr_macro']:.4f} | "
            f"{lat.get('single_ms_median', float('nan')):.3f} | {lat.get('batch_ms_per_flow', float('nan')):.5f} |"
        )
    lines += ["", "Targets: accuracy >= 0.95, FPR < 0.05. Macro-F1 is the headline metric because "
              "BENIGN dominates the data and inflates plain accuracy.", ""]
    for name, m in clean.items():
        lines += [f"## {name}", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for c, pc in m["per_class"].items():
            lines.append(f"| {c} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |")
        lines += ["", f"![{name} confusion matrix](cm_{name}.png)", f"![{name} ROC](roc_{name}.png)", ""]
    path = out_dir / "model_comparison.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
