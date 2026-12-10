"""Metrics, perturbations and figures."""
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from .data import CLASS_NAMES, GROUP_NAMES, NUM_CLASSES


def perturb(X, kind, seed=0):
    """Return a corrupted copy of uint8 images to mimic bad conditions."""
    rng = np.random.default_rng(seed)
    Xf = X.astype(np.float32)
    if kind == "clean":
        return X.copy()
    if kind == "dark":        # night / underexposure
        Xf = Xf * 0.35
    elif kind == "bright":    # glare / overexposure
        Xf = np.clip(Xf * 1.8 + 20, 0, 255)
    elif kind == "noise":
        Xf = Xf + rng.normal(0, 25, Xf.shape)
    elif kind == "blur":      # motion/defocus
        Xf = np.stack([cv2.GaussianBlur(x, (5, 5), 1.5) for x in Xf])
    elif kind == "occlusion":  # 10x10 patch (≈10% area) blacked out
        Xf = Xf.copy()
        h, w = X.shape[1:3]
        s = max(int(0.32 * h), 2)
        for i in range(len(Xf)):
            y0, x0 = rng.integers(0, h - s), rng.integers(0, w - s)
            Xf[i, y0:y0 + s, x0:x0 + s] = 0
    else:
        raise ValueError(kind)
    return np.clip(Xf, 0, 255).astype(np.uint8)


PERTURBATIONS = ["clean", "dark", "bright", "noise", "blur", "occlusion"]


def metrics(y, p):
    """Accuracy and macro-F1."""
    return dict(accuracy=float(accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, average="macro", zero_division=0)))


def per_class_recall(y, p):
    """Recall per class (nan if class absent)."""
    cm = confusion_matrix(y, p, labels=range(NUM_CLASSES))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.diag(cm) / cm.sum(1)


def top_confusions(y, p, k=8):
    """Most frequent (true, predicted) mistakes."""
    cm = confusion_matrix(y, p, labels=range(NUM_CLASSES))
    np.fill_diagonal(cm, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:k], cm.shape))[0]
    return [dict(true=CLASS_NAMES[i], pred=CLASS_NAMES[j], count=int(cm[i, j]))
            for i, j in idx if cm[i, j] > 0]


def fig_overall(res, path):
    names = list(res.keys())
    acc = [res[n]["clean"]["accuracy"] for n in names]
    plt.figure(figsize=(6, 3.2))
    bars = plt.bar(names, acc, color="#4C78A8")
    plt.ylim(0, 1.05); plt.ylabel("Test accuracy (43 classes)")
    for b, a in zip(bars, acc):
        plt.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.3f}", ha="center")
    plt.xticks(rotation=15); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def fig_robust(res, path):
    names = [n for n in res if "robust" in res[n]]
    w = 0.8 / max(len(names), 1)
    plt.figure(figsize=(7.5, 3.4))
    for i, n in enumerate(names):
        vals = [res[n]["robust"][k]["accuracy"] for k in PERTURBATIONS]
        plt.bar(np.arange(len(PERTURBATIONS)) + i * w, vals, w, label=n)
    plt.xticks(np.arange(len(PERTURBATIONS)) + w * (len(names) - 1) / 2, PERTURBATIONS)
    plt.ylabel("Test accuracy"); plt.ylim(0, 1.05); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def fig_group(group_acc, path):
    names = list(group_acc.keys())
    plt.figure(figsize=(6, 3.2))
    vals = [group_acc[n] for n in names]
    bars = plt.bar(names, vals, color="#F58518")
    plt.ylim(0, 1.05); plt.ylabel("Accuracy (4 sign families)")
    for b, a in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.3f}", ha="center")
    plt.xticks(rotation=15); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def fig_per_class(recall, path):
    order = np.argsort(np.nan_to_num(recall, nan=1.0))
    plt.figure(figsize=(7.5, 3.4))
    plt.bar(range(NUM_CLASSES), np.nan_to_num(recall)[order], color="#54A24B")
    plt.xticks(range(NUM_CLASSES), [CLASS_NAMES[i] for i in order],
               rotation=90, fontsize=6)
    plt.ylabel("Recall"); plt.ylim(0, 1.05); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def fig_failures(X, y, p, conf, path, n=12):
    wrong = np.where(y != p)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:n]  # most confident mistakes
    if len(wrong) == 0:
        return False
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
    axs = np.atleast_2d(axs)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, i in zip(axs.ravel(), wrong):
        ax.imshow(X[i]); ax.set_title(
            f"T:{CLASS_NAMES[y[i]][:14]}\nP:{CLASS_NAMES[p[i]][:14]}", fontsize=6)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return True
