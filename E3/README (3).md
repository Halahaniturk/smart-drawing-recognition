# E3: Shape Correction Experiment

Which contour-approximation value (epsilon) gives the best shape correction? Tested on five shapes: circle, square, triangle, hexagon and line.

Author: Leen Sawalha (0231682)

## Method

- **Data:** 150 Quick, Draw! drawings per shape, split into 50 tuning and 100 reporting drawings (seed 42).
- **Epsilon values:** 0.01, 0.02 and 0.04, compared on the tuning drawings only.
- **Success:** the correction passes the geometric validity checks and its normalized Chamfer distance is at most 0.05.

## Results on the reporting drawings

| Shape | Selected epsilon | E3 success | Earlier method |
|---|---|---|---|
| Circle | 0.01 | 78% | 87% |
| Square | 0.01 | 65% | 88% |
| Triangle | 0.04 | 82% | 82% |
| Hexagon | 0.04 | 45% | 87% |
| Line | 0.01 | 63% | 92% |
| **Overall** | | **66.6% (333/500)** | **87.2% (436/500)** |

The earlier method fits circles, squares and lines to the full contour, and tries many epsilon values for each hexagon. It performed better than one fixed epsilon per shape.

**Hexagon threshold:** tightening the Chamfer limit from 0.05 to 0.03 changed nothing. Both limits accepted 28 of 50 tuning hexagons with E3, and 48 of 50 with the earlier method.

## End-to-end results (SVM + correction, 500 reporting drawings)

| | Previous SVM | E1 SVM, 1 px thickening |
|---|---|---|
| Classification accuracy | 64.0% | 76.6% |
| End-to-end, earlier correction | 58.6% | **68.2%** |
| End-to-end, E3 correction | 42.0% | 50.8% |

The E1 SVM was retrained in the notebook with the E1 settings (C=0.01, seed 42). Circles remain the main weakness: 12 of 100 were classified correctly.

## Files

| File | Contents |
|---|---|
| `E3_EndToEnd.ipynb` | End-to-end evaluation with line thickening |
| `results/e3_tuning_summary.csv` | All three epsilon values for each shape |
| `results/e3_reporting_summary.csv` | E3 results with the selected epsilon values |
| `results/e3_hexagon_threshold_summary.csv` | Hexagon limits 0.03 and 0.05, E3 method |
| `results/e3_end_to_end_summary.csv` | End-to-end results per shape |

The epsilon tuning, reporting and hexagon threshold code is in `src/sdr/Shape_Correction_E3_Cleaned (1).ipynb`. The earlier correction method is in `src/sdr/Smart_Drawing_Recognition_Shape_Correction_Clean.ipynb`.

## How to run

Open `E3_EndToEnd.ipynb` or the Cleaned notebook in Google Colab and choose **Runtime > Run all**. `E3_EndToEnd.ipynb` downloads the drawings and Aya's code by itself.
