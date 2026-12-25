# Smart Drawing Recognition and Shape Correction

Computer Vision (1905322), University of Jordan, First Semester 2026–2027.
Team: Hala Alturk, Aya Alhen, Tasneem Alqudah, Leen Sawalha.

## Task
Classify hand-drawn sketches into 10 categories and convert recognised
geometric shapes (circle, square, triangle, hexagon, line) into clean, regular shapes.

## Dataset
Google Quick, Draw! (numpy bitmap files, 28x28 greyscale), licensed under
CC BY 4.0: https://github.com/googlecreativelab/quickdraw-dataset

Classes: circle, square, triangle, hexagon, star, line, house, sun, tree, apple.

Split per class: 2000 train / 500 validation / 500 test (30,000 images, seed 42).
**The test set has not been used yet.** It is used once, at Stage 5.

## Setup
```
pip install -r requirements.txt
```
All commands below run from the repository root. Everything runs on a CPU.

## Stage 2–3: data preparation and checks (owner: Hala)
```
python check_dataset.py            # downloads raw files, runs quality checks
python prepare_data.py             # removes duplicates, samples, splits, writes manifest
python scripts/data_report.py      # re-checks prepared.npz and manifest -> results/data_report.json
python scripts/near_duplicates.py  # flags val/test items close to a training image
```
Raw `.npy` files (data/raw/) are not stored in this repository; the scripts download them.

## Stage 3–4: classical baseline, HOG + Hu moments + linear SVM (owner: Aya)
```
python scripts/train_svm.py        # tunes C on validation -> models/svm_baseline.joblib, results/svm_baseline_val.json
```
**E1, stroke normalisation:** `scripts/e1_svm_dilation.ipynb` (Google Colab; clones this
repository) retrains the SVM with a 1-pixel dilation on train and validation
-> `results/e1_baseline.json`, `results/e1_svm_dilation1px_train_val.json`.

## Stage 4: improved method, small CNN (owner: Tasneem)
```
python scripts/train_cnn.py            # with augmentation    -> models/cnn.pt,       results/cnn_val.json
python scripts/train_cnn.py --no-aug   # E2 ablation          -> models/cnn_noaug.pt, results/cnn_noaug_val.json
```

## Shape correction (owner: Leen)
`src/sdr/Smart_Drawing_Recognition_Shape_Correction_Clean.ipynb` (Stage 3 method, Colab).
**E3, correction tolerance, and the end-to-end evaluation with E1:** see `E3/README.md`
(`E3/E3_EndToEnd.ipynb`, results in `E3/results/`).

## Stage 4: robustness, failure analysis and the "ask when unsure" extension (owner: Hala)
```
python scripts/run_e4.py                             # E4: rotation and dilation, near-duplicates, failure cases
python scripts/run_ask_when_unsure.py                # extension, SVM
python scripts/run_ask_when_unsure.py --model cnn    # extension, CNN
```
Outputs: `results/e4_*` and `results/ask_*`.
The thresholds chosen on validation are fixed for the final test evaluation:
t = 0.35 (SVM) and t = 0.30 (CNN).

## Visual check (Stage 3)
Two raters judged 50 corrected drawings: `visual_check_results/`.

## Main files
| Path | Purpose |
|---|---|
| src/sdr/config.py, data.py | Class order, paths, seed; `load_split()` |
| src/sdr/evaluation.py | Shared scoring: macro F1, accuracy, confusion matrix, timing |
| src/sdr/preprocessing.py, features.py | Crop, pad, resize; HOG + Hu features |
| src/sdr/models/svm_baseline.py, cnn.py | Classifiers with the same `predict_proba` interface |
| data/manifest.csv, data/prepared.npz | One row per image (id, class, split, hash); final arrays |
| models/ | Trained SVM and CNN models |
| results/ | Every result as JSON, CSV or PNG |
| tests/ | Unit tests (`pytest tests`) |
