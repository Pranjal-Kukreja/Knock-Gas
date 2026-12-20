# Ensemble and class-weighting study

Script: `code/ensemble_study.py` (`extract`, `study`, `score`, `extras`). Every model is validated by leaving out whole cylinders. Predictions for the held-out cylinders were frozen (sha256 in this folder) before their weights were read, and every candidate is listed in the tables.

The model in the app is the ensemble of the pitch line, a Gaussian process on both ring pitches and the 3 nearest cylinders, fitted on the 26 selected cylinders (`code/export_ensemble.py` writes it to `app/ensemble.js`).

Leave-one-cylinder-out on the 26 selected cylinders (average miss, points of a full cylinder; 1 point = 0.142 kg):

| model | miss |
|---|---|
| pitch line | 9.8 |
| ensemble: line + Gaussian process + 3-nearest | 9.4 |
| ensemble: line + Gaussian process + forest | 9.4 |
| non-negative stack of line, GP, 3-nearest and forest | 9.5 |
| ridge on 11 averages | 9.6 |
| guessing the average | 16.9 |

All candidates and the per-band errors are in `train_loo_results.csv`. Held-out cylinders (`heldout_results.csv`, `heldout_predictions_vs_true.csv`) and cross-validation on all labelled cylinders together (`combined_loo_results.csv`) are included. The held-out set covers 0 to 99 % full, so it includes cylinders well outside the 12 to 80 % range the models were built on.
