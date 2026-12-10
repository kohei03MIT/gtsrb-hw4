"""Classify sign images with the trained model, tolerating bad input.

Usage: python predict.py img1.png img2.jpg ...
"""
import sys, os
import numpy as np

CONF_THRESHOLD = 0.6
EXTS = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}


def classify(path, model, dev):
    """Return (label, confidence, note) or raise ValueError with a clear message."""
    from PIL import Image
    from gtsrb.data import CLASS_NAMES
    from gtsrb.nets import predict_proba
    if not os.path.isfile(path):
        raise ValueError("file not found")
    if os.path.splitext(path)[1].lower() not in EXTS:
        raise ValueError("unsupported file type")
    try:
        im = Image.open(path).convert("RGB")
    except Exception as e:
        raise ValueError(f"cannot read image ({type(e).__name__})")
    if min(im.size) < 8:
        raise ValueError("image too small (<8px)")
    x = np.asarray(im.resize((32, 32)))[None]
    prob = predict_proba(model, x, dev)[0]
    k = int(prob.argmax())
    note = "" if prob[k] >= CONF_THRESHOLD else "LOW CONFIDENCE - treat as unknown"
    return CLASS_NAMES[k], float(prob[k]), note


if __name__ == "__main__":
    import json, torch
    from gtsrb.nets import make_model
    info = json.load(open("results/results.json"))
    wfile = info.get("selected_model_file")
    if not wfile or not os.path.exists(wfile):
        sys.exit("No trained weights found. Run run_all.py first.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(os.path.basename(wfile).replace(".pt", ""))
    model.load_state_dict(torch.load(wfile, map_location=dev)); model.to(dev)
    for p in sys.argv[1:] or []:
        try:
            lab, c, note = classify(p, model, dev)
            print(f"{p}: {lab} ({c:.2f}) {note}")
        except ValueError as e:
            print(f"{p}: ERROR - {e}")
