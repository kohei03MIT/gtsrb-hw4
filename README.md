# Traffic Sign Recognition (GTSRB) — HW4

CNN vs. classical ML vs. rule-based baselines for 43-class traffic sign recognition.
Webpage: **https://kohei03mit.github.io/gtsrb-hw4/**

## Reproduce (Colab GPU recommended, ~15–25 min)
```bash
pip install -r requirements.txt
python run_all.py          # downloads GTSRB (torchvision), trains, evaluates -> results/results.json, docs/*.png
python build_page.py       # builds docs/index.html from results.json
python predict.py some_sign.png   # try the trained model (handles bad files / low confidence)
```
Options: `--epochs-small 12 --epochs-resnet 6 --seed 0`.
Note: ResNet-18 needs a CUDA GPU; on CPU, `run_all.py` skips it and trains only the Small CNN (Apple MPS is not used: the augmentation's `grid_sample(padding_mode="border")` is unsupported there).
Smoke test without data/GPU: `python run_all.py --synthetic --no-cnn --quick` (fake data; numbers meaningless).

## Data
GTSRB, https://benchmark.ini.rub.de/gtsrb_dataset.html — downloaded automatically.
Official train/test split. Train is split into train/val **by sign track** to avoid frame leakage.
Test set is only used for final numbers; model selection uses validation accuracy.
No API keys are used.

## Layout
- `gtsrb/data.py` loading + group-wise split · `gtsrb/baselines.py` majority, rule-based, HOG+SVM
- `gtsrb/nets.py` Small CNN, ResNet-18, training · `gtsrb/evaluate.py` metrics, corruptions, figures
- `run_all.py` experiment · `build_page.py` webpage · `predict.py` inference with input validation
