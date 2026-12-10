"""Run the full experiment and write results/results.json + figures.

Usage:  python run_all.py                # full run (GPU recommended)
        python run_all.py --synthetic --no-cnn --quick   # smoke test
"""
import argparse, json, os, time
import numpy as np
from gtsrb import data as D, baselines as B, evaluate as E

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs-small", type=int, default=12)
ap.add_argument("--epochs-resnet", type=int, default=6)
ap.add_argument("--no-cnn", action="store_true")
ap.add_argument("--synthetic", action="store_true", help="fake data, smoke test only")
ap.add_argument("--quick", action="store_true", help="subsample for speed")
args = ap.parse_args()

np.random.seed(args.seed)
os.makedirs("results", exist_ok=True)
t0 = time.time()
d = D.load_gtsrb(synthetic=args.synthetic)
tr, va = D.split_train_val(d, seed=args.seed)
Xtr, ytr = d["Xtr"][tr], d["ytr"][tr]
Xva, yva = d["Xtr"][va], d["ytr"][va]
Xte, yte = d["Xte"], d["yte"]
if args.quick:
    Xte, yte = Xte[:1500], yte[:1500]
print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)}")

out = dict(meta=dict(n_train=len(Xtr), n_val=len(Xva), n_test=len(Xte),
                     seed=args.seed, synthetic=args.synthetic), models={})
res = {}
yte_g = B.to_group(yte)
group_acc = {}

# --- 1. Majority class
maj = B.majority_class(ytr)
res["Majority class"] = dict(clean=E.metrics(yte, np.full(len(yte), maj)))

# --- 2. Rule-based (non-AI), family level only
rg = B.rule_based_group(Xte)
group_acc["Rule-based (no ML)"] = float((rg == yte_g).mean())
rule_robust = {k: float((B.rule_based_group(E.perturb(Xte, k)) == yte_g).mean())
               for k in E.PERTURBATIONS}
out["rule_based"] = dict(group_acc=group_acc["Rule-based (no ML)"], robust_group_acc=rule_robust)

# --- 3. HOG + linear SVM (classical ML)
svm = B.HogSVM().fit(Xtr, ytr)
p = svm.predict(Xte)
res["HOG+SVM"] = dict(clean=E.metrics(yte, p),
                      robust={k: E.metrics(yte, svm.predict(E.perturb(Xte, k)))
                              for k in E.PERTURBATIONS})
group_acc["HOG+SVM"] = float((B.to_group(p) == yte_g).mean())
print("HOG+SVM", res["HOG+SVM"]["clean"])

# --- 4. CNNs
best_name, best_val, best_pred = None, -1, None
if not args.no_cnn:
    import torch
    from gtsrb import nets as N
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    for name, ep, label in [("small_cnn", args.epochs_small, "Small CNN (scratch)"),
                            ("resnet18", args.epochs_resnet, "ResNet18 (pretrained)")]:
        if dev == "cpu" and name == "resnet18":
            print("skip resnet18 on CPU (too slow); rerun on GPU for the comparison")
            continue
        model, hist = N.train_model(name, Xtr, ytr, Xva, yva, ep, dev, args.seed)
        val_acc = max(h["val_acc"] for h in hist)
        prob = N.predict_proba(model, Xte, dev)
        p = prob.argmax(1)
        res[label] = dict(
            clean=E.metrics(yte, p), val_acc=val_acc, history=hist,
            robust={k: E.metrics(yte, N.predict_proba(model, E.perturb(Xte, k), dev).argmax(1))
                    for k in E.PERTURBATIONS})
        group_acc[label] = float((B.to_group(p) == yte_g).mean())
        print(label, res[label]["clean"])
        if val_acc > best_val:   # select by VALIDATION accuracy, not test
            best_name, best_val, best_pred = label, val_acc, (p, prob.max(1))
            torch.save(model.state_dict(), f"results/{name}.pt")
            out["selected_model_file"] = f"results/{name}.pt"

# --- figures / analysis on the selected model
E.fig_overall(res, "docs/fig_overall.png")
E.fig_robust(res, "docs/fig_robust.png")
E.fig_group(group_acc, "docs/fig_group.png")
out["selected_model"] = best_name
if best_pred is not None:
    p, conf = best_pred
    E.fig_per_class(E.per_class_recall(yte, p), "docs/fig_per_class.png")
    out["fail_fig"] = E.fig_failures(Xte, yte, p, conf, "docs/fig_failures.png")
    out["top_confusions"] = E.top_confusions(yte, p)
    rec = E.per_class_recall(yte, p)
    worst = np.argsort(np.nan_to_num(rec, nan=1.0))[:5]
    out["worst_classes"] = [dict(name=D.CLASS_NAMES[i], recall=float(rec[i])) for i in worst]

out["models"] = res
out["group_acc"] = group_acc
out["runtime_sec"] = round(time.time() - t0, 1)
with open("results/results.json", "w") as f:
    json.dump(out, f, indent=2)
print("saved results/results.json")
