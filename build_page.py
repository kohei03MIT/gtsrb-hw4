"""Build docs/index.html from results/results.json (numbers are never hand-typed)."""
import json, html, os

R = json.load(open("results/results.json"))
M = R["models"]
f = lambda x: f"{x:.3f}"
meta = R["meta"]
sel = R.get("selected_model")

def table(headers, rows):
    h = "".join(f"<th>{html.escape(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"

main_rows = [[html.escape(n), f(v["clean"]["accuracy"]), f(v["clean"]["macro_f1"]),
              f(v["val_acc"]) if "val_acc" in v else "–"] for n, v in M.items()]
perts = ["clean", "dark", "bright", "noise", "blur", "occlusion"]
rob_rows = [[html.escape(n)] + [f(v["robust"][k]["accuracy"]) for k in perts]
            for n, v in M.items() if "robust" in v]
rb = R["rule_based"]["robust_group_acc"]
grp_rows = [[html.escape(n), f(a)] for n, a in R["group_acc"].items()]
conf_rows = [[html.escape(c["true"]), html.escape(c["pred"]), c["count"]]
             for c in R.get("top_confusions", [])]
worst = ", ".join(f"{html.escape(w['name'])} ({w['recall']:.2f})" for w in R.get("worst_classes", []))
fail_img = '<img src="fig_failures.png" alt="most confident errors">' if R.get("fail_fig") else ""
# Section 4 lists only models that actually have results in results.json.
MODEL_DESC = [
    ("Majority class", "<b>Majority class</b> — floor for what “no information” gives."),
    ("Rule-based (no ML)", "<b>Rule-based (no ML)</b> — HSV color thresholds + a top-vs-bottom red-pixel shape test; predicts the 4 sign families only."),
    ("HOG+SVM", "<b>HOG + linear SVM</b> — classical ML with hand-designed features; fast, no GPU, but features are fixed."),
    ("Small CNN (scratch)", "<b>Small CNN (from scratch)</b> — learns features end-to-end; tiny (≈0.4M parameters), "
     f"well matched to 32×32 images and {meta['n_train']:,} training images."),
    ("ResNet18 (pretrained)", "<b>ResNet-18 (ImageNet-pretrained, fine-tuned)</b> — larger, benefits from pretraining, but is slower (needs GPU) and is overkill for low-resolution crops."),
]
present = set(M) | set(R.get("group_acc", {}))
model_list = "\n".join(f"<li>{d}</li>" for k, d in MODEL_DESC if k in present)
resnet_note = ("" if "ResNet18 (pretrained)" in M else
               "<li>ResNet-18 (ImageNet-pretrained) was <b>not evaluated</b>: no CUDA GPU was available, "
               "so the experiment ran on CPU only, where <code>run_all.py</code> skips ResNet-18. "
               "The CNN comparison therefore covers only the Small CNN.</li>")
# Describe model selection truthfully: best epoch by validation accuracy, and which CNNs were trained.
cnns = [n for n, v in M.items() if "history" in v]
if len(cnns) == 1:
    h = max(M[cnns[0]]["history"], key=lambda e: e["val_acc"])
    selection_text = (f"For the <b>{html.escape(cnns[0])}</b>, the weights from the best epoch "
                      f"(epoch {h['epoch']}, validation accuracy {h['val_acc']:.4f}) were chosen by validation accuracy. "
                      "It is the only CNN that was trained in this run, so there was no selection between CNNs.")
elif cnns:
    selection_text = ("For each CNN, the best epoch was chosen by validation accuracy; among "
                      f"{', '.join(html.escape(c) for c in cnns)}, the model with the highest validation accuracy "
                      f"was selected: <b>{html.escape(str(sel))}</b>.")
else:
    selection_text = "No CNN was trained in this run."
warn = ('<p class="warn">⚠ These numbers come from SYNTHETIC smoke-test data, not GTSRB.</p>'
        if meta.get("synthetic") else "")

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Traffic Sign Recognition with a CNN — HW4</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#222}}
table{{border-collapse:collapse;margin:1rem 0;font-size:.92rem}}
th,td{{border:1px solid #ccc;padding:.35rem .6rem;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
img{{max-width:100%}} h2{{margin-top:2rem}} .warn{{background:#fee;padding:.5rem}}
code{{background:#f3f3f3;padding:0 .25rem}}
</style></head><body>
<h1>Traffic Sign Recognition for Driver Assistance</h1>
{warn}
<h2>1. Problem</h2>
<p>A driver-assistance system must recognize the traffic sign in front of the car.
<b>Input:</b> a cropped color image of a sign. <b>Output:</b> one of 43 sign classes (GTSRB).
A wrong answer matters: confusing a speed limit with another speed limit, or missing a stop sign,
has real safety consequences.</p>

<h2>2. Why AI/ML?</h2>
<p>Hand-written rules can separate coarse families by color and shape
(red circle / red triangle / blue disc), but cannot separate the 43 fine classes: eight speed limits
differ only by the digits inside the sign, and real photos vary in lighting, blur, angle and occlusion.
Learning image features from labeled examples is the standard way to handle this variation.
The ML model is the core of the solution; the rule-based system is used only as a non-AI comparison.</p>

<h2>3. Data</h2>
<p><a href="https://benchmark.ini.rub.de/gtsrb_dataset.html">German Traffic Sign Recognition Benchmark (GTSRB)</a>,
downloaded through <code>torchvision.datasets.GTSRB</code>. Images are resized to 32×32 RGB.
We use the official train/test split ({meta['n_train']+meta['n_val']:,} train images, {meta['n_test']:,} test images).
The training images are 30-frame tracks of the same physical sign, so random splitting would leak
near-duplicates into validation. We therefore split train → train ({meta['n_train']:,}) / validation
({meta['n_val']:,}) <b>by sign track</b>. The test set is used only for the final reported numbers;
model selection uses validation accuracy only.</p>

<h2>4. Models and why</h2>
<ul>
{model_list}
</ul>
<p>{selection_text}</p>

<h2>5. Evaluation</h2>
<p>Metrics: <b>accuracy</b> and <b>macro-F1</b> (average of per-class F1, so rare classes count equally —
GTSRB is class-imbalanced). Per-class recall and the most frequent confusions are reported to see
<i>which</i> mistakes occur, since not all errors are equally dangerous.</p>
{table(["Model","Test accuracy","Test macro-F1","Val accuracy"], main_rows)}
<img src="fig_overall.png" alt="overall accuracy">

<h2>6. Comparison with a non-AI approach</h2>
<p>The rule-based method can only name the sign family, so all models are compared on the 4 families
(models' 43-class predictions are mapped to families).</p>
{table(["Method","Family-level accuracy"], grp_rows)}
<img src="fig_group.png" alt="family-level accuracy">

<h2>7. Robustness to bad conditions</h2>
<p>We corrupt the <i>test</i> images (never used in training) to mimic night, glare, sensor noise,
blur and partial occlusion. No model was trained on these corruptions.
The CNN was trained with brightness/affine augmentation while HOG+SVM was trained without any,
so the robustness comparison is not perfectly like-for-like.</p>
{table(["Model"]+perts, rob_rows)}
<p>Rule-based family accuracy under the same corruptions: {", ".join(f"{k}: {rb[k]:.3f}" for k in perts)}.</p>
<img src="fig_robust.png" alt="robustness">

<h2>8. Where it still fails</h2>
<p>Lowest-recall classes ({html.escape(str(sel))}): {worst or "n/a"}.</p>
{table(["True class","Predicted as","Count"], conf_rows)}
<img src="fig_per_class.png" alt="per-class recall">
<p>Most confident mistakes: the 12 errors with the highest model confidence (not the most frequent errors).</p>{fail_img}

<h2>9. Limitations</h2>
<ul>
<li>German signs only; other countries use different designs.</li>
<li>Classification of pre-cropped signs. A real system must first <i>detect</i> signs in full frames.</li>
<li>Synthetic corruptions are only a proxy for real night/rain/glare conditions.</li>
<li>Single train/val split and a single seed (seed={meta['seed']}); no confidence intervals.</li>
{resnet_note}
<li>Not safety-certified; this is a course project, not a deployable system.</li>
</ul>

<h2>10. Reproduce</h2>
<p>See the README: <code>pip install -r requirements.txt && python run_all.py && python build_page.py</code>.
Total runtime of the run shown here: {R['runtime_sec']} s.</p>
</body></html>"""
os.makedirs("docs", exist_ok=True)
open("docs/index.html", "w").write(page)
print("wrote docs/index.html")
