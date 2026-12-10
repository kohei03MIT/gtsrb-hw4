"""Load GTSRB, cache it as small arrays, and make leakage-safe splits."""
import os
import numpy as np

NUM_CLASSES = 43

CLASS_NAMES = [
    "Speed 20", "Speed 30", "Speed 50", "Speed 60", "Speed 70", "Speed 80",
    "End speed 80", "Speed 100", "Speed 120", "No passing",
    "No passing (trucks)", "Right-of-way at junction", "Priority road",
    "Yield", "Stop", "No vehicles", "No trucks", "No entry",
    "General caution", "Curve left", "Curve right", "Double curve",
    "Bumpy road", "Slippery road", "Narrows right", "Road work",
    "Traffic signals", "Pedestrians", "Children", "Bicycles",
    "Ice/snow", "Wild animals", "End all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Straight or right",
    "Straight or left", "Keep right", "Keep left", "Roundabout",
    "End no passing", "End no passing (trucks)",
]

# Coarse sign families used for the rule-based (non-AI) comparison.
GROUP_NAMES = ["prohibitory (red circle)", "warning (red triangle)",
               "mandatory (blue)", "other"]
CLASS_TO_GROUP = np.full(NUM_CLASSES, 3, dtype=int)
for _c in [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 17]:
    CLASS_TO_GROUP[_c] = 0
for _c in [11] + list(range(18, 32)):
    CLASS_TO_GROUP[_c] = 1
for _c in range(33, 41):
    CLASS_TO_GROUP[_c] = 2


def _synthetic(n_tracks_per_class=6, frames=8, n_test=1500, size=32, seed=0):
    """Make fake sign-like images; only for smoke-testing the pipeline."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 255, size=(NUM_CLASSES, 3))
    def make(c):
        img = np.ones((size, size, 3)) * rng.uniform(80, 160)
        yy, xx = np.mgrid[:size, :size]
        r = np.hypot(yy - size / 2, xx - size / 2)
        img[r < size * 0.4] = base[c]
        return np.clip(img + rng.normal(0, 12, img.shape), 0, 255)
    X, y, g = [], [], []
    for c in range(NUM_CLASSES):
        for t in range(n_tracks_per_class):
            for _ in range(frames):
                X.append(make(c)); y.append(c); g.append(f"{c}_{t}")
    yte = rng.integers(0, NUM_CLASSES, n_test)
    Xte = np.stack([make(c) for c in yte])
    return dict(Xtr=np.stack(X).astype(np.uint8), ytr=np.array(y),
                gtr=np.array(g), Xte=Xte.astype(np.uint8), yte=yte)


def load_gtsrb(root="data", size=32, synthetic=False):
    """Download (via torchvision) and cache GTSRB as uint8 arrays.

    Returns dict with Xtr, ytr, gtr (track id for group-wise splitting),
    Xte, yte. Train/test follow the official GTSRB split.
    """
    if synthetic:
        return _synthetic(size=size)
    cache = os.path.join(root, f"gtsrb_{size}.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        return {k: d[k] for k in d.files}
    from PIL import Image
    from torchvision.datasets import GTSRB

    def read(split):
        ds = GTSRB(root=root, split=split, download=True)
        X, y, g = [], [], []
        for path, label in ds._samples:
            try:
                im = Image.open(path).convert("RGB").resize((size, size))
            except Exception as e:  # corrupt/missing file: skip, keep going
                print(f"skip {path}: {e}")
                continue
            X.append(np.asarray(im)); y.append(label)
            # Train files are <track>_<frame>.ppm inside a class folder.
            stem = os.path.basename(path).split(".")[0]
            g.append(f"{label}_{stem.split('_')[0]}")
        return np.stack(X), np.array(y), np.array(g)

    Xtr, ytr, gtr = read("train")
    Xte, yte, _ = read("test")
    os.makedirs(root, exist_ok=True)
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, gtr=gtr, Xte=Xte, yte=yte)
    return dict(Xtr=Xtr, ytr=ytr, gtr=gtr, Xte=Xte, yte=yte)


def split_train_val(d, val_frac=0.2, seed=0):
    """Split by physical sign (track), so near-duplicate frames of one
    sign never land in both train and validation."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr, va = next(gss.split(d["Xtr"], d["ytr"], groups=d["gtr"]))
    assert not set(d["gtr"][tr]) & set(d["gtr"][va])
    return tr, va
