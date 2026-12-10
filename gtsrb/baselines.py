"""Non-AI and classical baselines."""
import numpy as np
from matplotlib.colors import rgb_to_hsv
from .data import CLASS_TO_GROUP


def majority_class(ytr):
    """Return the most frequent training class id."""
    return int(np.bincount(ytr).argmax())


def rule_based_group(X, min_frac=0.08):
    """Hand-written color/shape rules -> sign family (0..3).

    No learning: blue-dominant -> mandatory; red with a narrow top
    (pointing up) -> warning triangle; red otherwise -> prohibitory
    circle; else other.
    """
    n, h, w, _ = X.shape
    hsv = rgb_to_hsv(X.astype(np.float32) / 255.0)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((H < 0.04) | (H > 0.95)) & (S > 0.5) & (V > 0.25)
    blue = (H > 0.55) & (H < 0.7) & (S > 0.5) & (V > 0.2)
    nr, nb = red.sum((1, 2)), blue.sum((1, 2))
    q = max(h // 4, 1)
    top, bot = red[:, :q].sum((1, 2)), red[:, -q:].sum((1, 2))
    area = h * w
    out = np.full(n, 3)
    is_blue = (nb > nr) & (nb > min_frac * area)
    is_red = ~is_blue & (nr > min_frac * area)
    tri = is_red & (top < 0.6 * bot)
    out[is_blue] = 2
    out[is_red] = 0
    out[tri] = 1
    return out


def hog_features(X):
    """HOG descriptor for each image (grayscale)."""
    from skimage.feature import hog
    import cv2
    feats = []
    for im in X:
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        feats.append(hog(g, orientations=9, pixels_per_cell=(4, 4),
                         cells_per_block=(2, 2)))
    return np.asarray(feats, dtype=np.float32)


class HogSVM:
    """Classical ML baseline: HOG features + linear SVM."""

    def __init__(self, C=0.1):
        from sklearn.svm import LinearSVC
        self.clf = LinearSVC(C=C, max_iter=3000)

    def fit(self, X, y):
        self.clf.fit(hog_features(X), y)
        return self

    def predict(self, X):
        return self.clf.predict(hog_features(X))


def to_group(y):
    """Map class ids to sign-family ids."""
    return CLASS_TO_GROUP[np.asarray(y)]
