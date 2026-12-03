# Formula One Pit-Lane Time Prediction, and a Data Audit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madeleinekirk/Formula-One-Project/blob/main/Formula_One_Project.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-regression-red)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

This project began as an attempt to predict Formula One **lap time variation** from weather, tire strategy and driver-behavior data (2018 to 2024). The first version scored R² ≈ 0.996 to 0.9998 with every model, which is too good to be true for sports data. So I audited the dataset.

**What the audit found:** the column named `Lap Time Variation` is an exact linear rescaling of **average pit-stop time**. Two of the "driver behavior" features are built directly from it. After removing the leaks and splitting by race, the project now answers the question this data can support: **how well can a driver's pit-lane time be predicted for a race the model has never seen?**

<p align="center">
  <img src="assets/data_audit.png" width="95%" alt="Three scatter plots showing engineered columns are exact transforms of pit time and finishing position">
</p>

---

## Highlights

- **Found target leakage by reverse-engineering the features.** Simple least-squares fits show that each engineered column is an exact formula (R² = 1.0):

  | Column (as named in the dataset) | What it actually is |
  |---|---|
  | `Lap Time Variation` | 0.000329 × `AvgPitStopTime` − 0.00545 |
  | `Driver Aggression Score` | 0.30 × target + 0.15 × `Fast Lap Attempts` + 0.20 × `Tire Usage Aggression` + 0.10 × `Position Changes` + 0.25 × normalized pit stops |
  | `Fast Lap Attempts` | \|`AvgPitStopTime` − 66.56\| |
  | `Position Changes` | (finishing position − 1) / 23 |
  | `Tire Usage Aggression` | pit stops / laps |

- **Showed where the 0.99 scores came from.** Using the original setup with a Ridge model:

  | Setup | Test R² |
  |---|---|
  | Original: random row split, leaky features | 0.995 |
  | Race-grouped split, leaky features | 0.991 |
  | Race-grouped split, leaky features removed | −0.70 |

- **Rebuilt the pipeline the right way:**
  - one row per driver per race, instead of duplicated stint rows
  - a test set of **25 held-out races**
  - `GroupKFold` tuning, so tuning folds are race-grouped too
  - all preprocessing inside scikit-learn `Pipeline`s
  - a mean baseline to measure every model against
- **Handled red-flag races separately.** About 10% of driver-races log more than 60 s of "pit time", mostly 200 to 3,000 s, because a race stoppage was counted as pit time. In 15 of those 19 races, nearly the whole field is affected at once.

## Results

Target: average pit-lane time per driver per race, in seconds (races with no red-flag stoppage, 2,241 driver-races across 125 races). Test set: 432 driver-races from 25 races the models never saw. The fixed seed (`SEED = 42`) gives the same numbers on every run.

| Model | Test R² | Test MAE (s) | Test RMSE (s) | Race-grouped CV R² (mean ± std) |
|---|---|---|---|---|
| Baseline (predict the mean) | −0.03 | 3.73 | 5.10 | −0.01 ± 0.01 |
| Linear Regression | 0.35 | 2.47 | 4.05 | 0.45 ± 0.13 |
| Ridge | 0.38 | 2.30 | 3.96 | 0.46 ± 0.13 |
| Lasso | 0.37 | 2.37 | 4.00 | 0.45 ± 0.13 |
| Random Forest | 0.44 | 2.24 | 3.75 | 0.37 ± 0.19 |
| **XGBoost** | **0.51** | **2.04** | **3.53** | 0.35 ± 0.21 |

<p align="center">
  <img src="assets/model_comparison.png" width="90%" alt="Test R² and MAE by model, with the mean baseline in grey">
</p>

**Takeaways**

- XGBoost has the lowest test error: **2.04 s MAE, 45% lower than the baseline**. In cross-validation, though, the regularized linear models score higher and vary less. With only about 100 training races, I read this as "all models reach roughly R² 0.35 to 0.5 on unseen races," not as a clear win for one model.
- **The circuit drives pit time.** In permutation importance on the test races, shuffling `Circuit` raises MAE by about 1.8 to 2.0 s. No other feature comes close, because pit-lane length and speed limit are set by the circuit. Weather and tire-compound shares add almost nothing once the circuit is known.

<p align="center">
  <img src="assets/permutation_importance.png" width="60%" alt="Permutation importance: Circuit dominates">
  <img src="assets/pit_time_by_circuit.png" width="38%" alt="Average pit time by circuit">
</p>

## Notebook outline

1. **Setup:** fixed seed, relative data path, a figure helper that saves to `assets/`
2. **Loading and cleaning:** drops 373 rows with no race metadata, repairs broken text encoding in circuit names, converts `Pit_Time` to numbers
3. **Data audit:** least-squares fits that reveal what each engineered column really is
4. **Modeling table:** one row per driver-race, stint lengths and tire-compound shares, a race ID for grouping
5. **Exploratory analysis:** the two-group pit-time distribution, and pit time by circuit, season, constructor and weather
6. **Why the original scores were too good:** removes the leaks one at a time
7. **Modeling:** baseline, Linear, Ridge, Lasso, Random Forest and XGBoost with race-grouped tuning
8. **Diagnostics:** residual plots and learning curves for every model, each set in one figure
9. **Interpretation:** permutation importance on held-out races, cross-checked across two model families
10. **Red-flag races:** which races are affected and why they're analyzed separately
11. **Conclusions and limitations**

<p align="center">
  <img src="assets/learning_curves.png" width="95%" alt="Learning curves for five models with race-grouped cross-validation">
</p>

## Run it yourself

The dataset isn't stored in this repository. Download `race_data.csv` from Kaggle: [F1 Stint Data with Aggression Scores](https://www.kaggle.com/datasets/akashrane2609/f1-stint-data-with-aggression-scores).

```bash
git clone https://github.com/madeleinekirk/Formula-One-Project.git
cd Formula-One-Project
pip install -r requirements.txt
# put race_data.csv in this folder, or: export F1_DATA_PATH=/path/to/race_data.csv
jupyter notebook Formula_One_Project.ipynb
```

In Colab, click the badge above, upload `race_data.csv` to the session, and choose **Run all**. A full run takes about 1.5 minutes on 4 CPU cores.

## Limitations

- There are only about 125 races of normal data, so test scores depend noticeably on which races are held out (see the CV standard deviations).
- `AvgPitStopTime` is total pit-lane time averaged over stops. It mixes pit-lane length, time stationary in the box and incidents, and this data can't separate them.
- The dataset doesn't document how its engineered columns were built. The formulas above were reverse-engineered from the values.
- Studying real lap-time consistency, the original goal, would need lap-level data, for example from the [FastF1](https://github.com/theOehrly/Fast-F1) library.

## Repository structure

```
├── Formula_One_Project.ipynb   # full analysis, executed with outputs
├── assets/                     # figures exported by the notebook
├── requirements.txt
├── LICENSE
└── README.md
```

## License

The code is released under the MIT License. The dataset belongs to its Kaggle author and is subject to the license listed on its Kaggle page.
