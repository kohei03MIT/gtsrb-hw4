"""CNN models, training loop and prediction (PyTorch)."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import NUM_CLASSES


class SmallCNN(nn.Module):
    """Small VGG-style CNN for 32x32 sign crops."""

    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128 * 4 * 4, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class ResNet18FT(nn.Module):
    """ImageNet-pretrained ResNet-18, fine-tuned; input upsampled to 64px."""

    def __init__(self, n_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18
        self.net = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.net.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        x = F.interpolate(x, size=64, mode="bilinear", align_corners=False)
        return self.net(x)


def make_model(name):
    """Build a model by name: 'small_cnn' or 'resnet18'."""
    return {"small_cnn": SmallCNN, "resnet18": ResNet18FT}[name]()


def _prep(xb):
    return (xb.permute(0, 3, 1, 2).float() / 255.0 - 0.5) / 0.5


def _augment(x):
    """Small random affine + brightness jitter. No flips (signs are chiral)."""
    n = x.shape[0]
    ang = (torch.rand(n, device=x.device) - 0.5) * 2 * 0.17  # ~±10°
    sc = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    tx, ty = [(torch.rand(n, device=x.device) - 0.5) * 0.2 for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1),
                         torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    gain = 0.6 + torch.rand(n, 1, 1, 1, device=x.device) * 0.8
    return ((x * 0.5 + 0.5) * gain).clamp(0, 1).sub(0.5).div(0.5)


@torch.no_grad()
def predict_proba(model, X, device, bs=512):
    """Return softmax probabilities (N, 43) for uint8 images (N,H,W,3)."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = _prep(torch.from_numpy(X[i:i + bs]).to(device))
        out.append(F.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out)


def train_model(name, Xtr, ytr, Xva, yva, epochs, device, seed=0, lr=2e-3, bs=128):
    """Train and keep the weights with the best validation accuracy.

    Returns (model, history). The test set is never touched here.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = _augment(_prep(Xt[idx].to(device)))
            yb = yt[idx].to(device)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        acc = float((predict_proba(model, Xva, device).argmax(1) == yva).mean())
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(Xt), val_acc=acc))
        print(f"[{name}] epoch {ep+1}/{epochs} loss={tot/len(Xt):.4f} val_acc={acc:.4f}")
        if acc > best:
            best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, hist
