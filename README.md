# Knock Check

Can you tell how much gas is left in an LPG cylinder just by knocking on it?

Knock the steel wall with a spoon, record the sound, and look at the pitch of the ring. A fuller cylinder is heavier and rings **lower**.

![pitch vs level](figures/pitch_vs_level.png)

## The app

**Live app: [knock-gas-app.vercel.app](https://knock-gas-app.vercel.app/)** (open it on a phone over https). `app/` is a phone web app (no install, runs in the browser, nothing leaves the phone unless the user ticks the optional share box when adding a cylinder). It records knocks at five spots, finds the two main rings, and turns their pitch into a gas level with the ensemble described below, plus a run-out forecast and a rebook reminder. See [app/README.md](app/README.md) for how to deploy and try it.

## Data

[Dataset](https://drive.google.com/drive/folders/1GJHMVNCcbBE4vnUExKBIGCWp_3y2A9oS?usp=sharing): the raw recordings, one zip per cylinder.

| | |
|---|---|
| Cylinders recorded in homes | 54 (P.1 to P.43 and 11 of the 13 v-series) |
| Selected for the analysis | 26 cylinders (12 to 80 % full), 15 clean knocks each; the first ten (P.1 to P.10) were weighed on an uncalibrated scale, so they are not used for training |
| Held out | blind-test cylinders (two rounds of 5) and a further set of cylinders recorded later (`results/ensemble_study`) |
| Setup | a steel spoon, 5 knock spots from bottom to top, several knocks per spot |
| Label | gas level = (gross weight - tare) / 14.2 x 100, in % of a full cylinder, from a calibrated scale (analysed cylinders) |

### How the data is collected

We built a small website for recording sessions. It only accepts knocks inside a set loudness window (not too soft, not too loud) and rejects double hits. Every accepted knock is stored in a CSV file together with its audio, spot, loudness and weight, so each session is exported ready to analyse.

## Results

| | result |
|---|---|
| Model used in the app | an ensemble: the average of a straight line on the higher-ring pitch (`level % = 260 - 0.205 x pitch (Hz)`), a Gaussian process on both ring pitches and the 3 nearest cylinders (`code/ensemble_study.py`, `code/export_ensemble.py`) |
| Rank correlation of pitch with level | about -0.87 |
| Typical miss on held-out cylinders (12 to 80 % full) | about **9 to 10 points of a full cylinder (about 1.4 kg of gas)**; leave-one-cylinder-out 9.4 points for the ensemble, 9.8 for the line |
| Guessing the average instead | about 17 points |
| Fresh test on 5 new cylinders | **9.7 points** (guessing: 12.8) |

The models were built on cylinders 12 to 80 % full; outside that range the app marks the result as a hint. The held-out set (`results/ensemble_study`) also covers cylinders from 0 to 99 % full.

"Points" means percentage points of a full cylinder. 1 point = 1 % = 0.142 kg of gas. The accuracy numbers come from validation that always keeps all knocks of a cylinder together, either in training or in the held-out set.

## Figures

[figures/README.md](figures/README.md) is a gallery of the plots behind every stage: the signal, the physics check, the ideas we tested and ruled out, the twins, the model comparison and the whole-spectrum models. [JOURNEY.md](JOURNEY.md) tells the story in order.

![model comparison](figures/gallery/04_models/model_comparison_leave_one_out.png)

## Code and features

Everything is plain Python (numpy, pandas, scipy, scikit-learn, matplotlib): `pip install -r requirements.txt`.

**Features (F50).** `code/analysis.py` finds the ring modes of each cylinder from its knocks and computes, for every knock, the ring pitches, ring strength, fade rates, spectral centroid, ring length and a 20-band spectrum shape. Each cylinder is then summarised by about 50 numbers (mean, trend along the height, range, contrast and step between spots). `code/extract_more.py` adds about 85 more (ring widths, ring splitting, ratios between rings, attack, decay, MFCCs). The resulting tables are in `features/`.

**Models (F50 + ML).** All models are validated by leaving out whole cylinders:

| script | what it does |
|---|---|
| `code/analysis_kfold.py` | random split by cylinder with k-fold validation, repeated 300 times |
| `code/analysis_mlr.py` | multiple linear regression with 1 to 4 inputs |
| `code/ensemble_study.py` | ensembles and class weights, validated by leave-one-cylinder-out and scored on held-out cylinders (results in `results/ensemble_study`) |
| `code/export_ensemble.py` | fits the ensemble and writes it to `app/ensemble.js` for the app |
| `code/analysis_models.py` | 20+ models (ridge, elastic net, PLS, SVR, Gaussian process, random forest, gradient boosting, per-knock models, 3-band classifier) |
| `code/analysis_more.py` | scans every extra feature, with nested leave-one-out models |
| `code/analysis_twins*.py`, `code/analysis_twin_profiles*.py` | twin analysis (cylinders with the same level) |
| `code/analysis_spectrum.py`, `code/spectrum_*.py` | models that read the whole spectrum (work in progress) |
| `code/blind_test.py` | fit, predict new recordings from audio only, freeze the predictions with a hash, then score once |

Run from the `code/` folder, e.g. `python analysis_mlr.py`. The scripts read `features/` and write their outputs next to themselves. `analysis.py`, `extract_more.py` and `blind_test.py` need the recordings (`audio/*.wav` plus `knocks.csv` per cylinder, which are not in this repo). `results/` has the main result tables, including the blind test on 5 new cylinders.

## Next milestones

- **Nearly empty and nearly full cylinders.** A dedicated rule for the two ends, because they behave differently from the middle range.
- **Below about 30 % and above 65 %.** More cylinders at both ends.
- **The same cylinder at several fill levels**, to compare a cylinder with its own baseline (the "tuner" idea).
- **A spectrum-based model** is in progress.
- A clean final test: new cylinders recorded after the model is frozen.

## Read the story

[JOURNEY.md](JOURNEY.md) tells it in order: what we tried, what we found, and why we changed course.
