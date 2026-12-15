---
license: cc-by-nc-4.0
tags:
  - tabular-regression
  - random-forest
  - oil-and-gas
  - educational
---

# ManyWells baseline Random Forest for WOIL

This model predicts `WOIL`, the oil mass flow rate in kg/s, from ten simulated well measurements. It is the baseline Random Forest used in the Stage 2 project notebook.

## Inputs, in required order

`CHK`, `PBH`, `PWH`, `PDC`, `TBH`, `TWH`, `WGL`, `FGAS`, `FOIL`, `FWAT`.

The app applies the matching `StandardScaler` before prediction. Do not pass raw inputs directly to this estimator.

## Baseline model

`RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=2, max_samples=0.7, random_state=42, n_jobs=-1)`

## Evaluation reported by the project

Held-out testing results: R² = 0.985768, RMSE = 0.724797 kg/s, MAE = 0.376605 kg/s. These results come from simulated data and should not be interpreted as a guarantee on real wells.

## Training data and attribution

The model was trained for a non-commercial educational project using the ManyWells `manywells-nscl-1` dataset: https://huggingface.co/datasets/solution-seeker-as/manywells. The dataset is licensed CC BY-NC 4.0. Retain this attribution and license notice when sharing this derived artifact. The data are simulated.

## Intended use and limitations

Educational demonstration of a regression model and a web prediction form. Not for operational well control, safety decisions, or commercial use. Inputs should use the documented units and remain within the dataset's feature ranges; mass fractions are fractions, not percentages.
