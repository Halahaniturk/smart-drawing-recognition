# Smart Drawing Recognition and Shape Correction

Computer Vision (1905322), University of Jordan, First Semester 2026–2027.
Team: Hala Alturk, Aya Alhen, Tasneem Alqudah, Leen Sawalha.

## Task
Classify hand-drawn sketches into 10 categories and convert recognised
geometric shapes into clean, regular shapes.

## Dataset
Google Quick, Draw! (numpy bitmap files, 28x28 greyscale), licensed under
CC BY 4.0: https://github.com/googlecreativelab/quickdraw-dataset

Classes: circle, square, triangle, hexagon, star, line, house, sun, tree, apple.

## Setup
```
pip install -r requirements.txt
```

## Reproduce the data preparation
```
python check_dataset.py     # downloads raw files, runs quality checks
python prepare_data.py      # removes duplicates, samples, splits, writes manifest
```
Raw `.npy` files (data/raw/) are not stored in this repository; the scripts
download them automatically.

## Files
| File | Purpose |
|---|---|
| check_dataset.py | Quality checks: dimensions, type, empty images, duplicates, samples grid |
| prepare_data.py | Cleaning, fixed sampling (seed 42), train/val/test split, manifest |
| data/manifest.csv | One row per image: id, class, source index, split, hash |
| data/prepared.npz | Final images and labels for each split |
| data/check_report.txt, data/prep_report.txt | Outputs of the checks |
| data/samples_grid.png | 10 random drawings per class |

## Split
Per class: 2000 train / 500 validation / 500 test (30,000 images in total).
The test set is not used until the final evaluation.
