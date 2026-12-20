# The journey

Each stage: the **question**, what we **did**, the **result**, and **where it led**.
"Points" = percentage points of a full cylinder (1 point = 1 % = 0.142 kg of gas).

---

## Stage 0 - Round 1, Day 1 (Dec 15): three cylinders, hand-made rules

**Question.** Can the sound of a knock tell us how full a cylinder is?

**Did.**
- Recorded five knocks at each of 5 spots (bottom to top) on three 14.2 kg cylinders, plus a silent clip of room noise. The true levels were kept back, so the test was blind.
- Plain signal analysis in Python (numpy, scipy): cut rumble below about 150 Hz, found each knock as a sudden jump in loudness (more than 14 dB in about 10 ms), and used an FFT (a way of splitting a sound into its pitches) to find the main rings, for example 680, 840, 1120 and 1430 Hz.
- Also measured how the energy was split between rings, how bright the sound was, and how fast the ring faded. The ring pitch turned out to be the cleanest of these.
- **No model was trained.** The level guesses were made by hand with rules: a lower ring means more liquid, no change from spot to spot means full or empty, faster fading means more liquid.

**Result.**
- In our first blind test, the half-full cylinder matched: the rules put the liquid line between spots 3 and 4, and a wet-cloth test put the level at 40-60 %. This led us to the baseline method.
- The other two guesses were swapped (I guessed "fairly full, 60-70 %" and "nearly empty, 10-20 %"; the truth was empty and full). That showed loudness and fade rules were not reliable enough and pointed us to pitch.
- **One clue held up:** the full cylinder rang lowest (about 680 Hz against about 840 Hz).

**Where it led.** The pitch clue became the "tuner" design: compare each cylinder with its own baseline instead of using one table for all cylinders. The next step was to record many more cylinders, with exact weights.

---

## Stage 1 (Dec 19) - a properly weighed dataset

**Did.** Recorded a large set of cylinders (P.11 onwards) and weighed each one on a calibrated scale, writing the tare in the notes. The target became **gas level = (gross weight - tare) / 14.2 x 100**, in % of a full cylinder.

**Result.**
- The higher-ring pitch falls steadily as the cylinder fills (rank correlation -0.91 in our first full analysis of the weighed data, about -0.87 on the final validation set; the lower ring about -0.75).
- A straight line on the higher-ring pitch is off by about **10 points** on cylinders it never saw, against about 17 for guessing the average.

![pitch vs level](figures/pitch_vs_level.png)

The physics agrees: liquid adds mass to the wall, so the pitch falls as the gas weight rises (higher ring -0.91, about -26 Hz per kg; the empty-cylinder weight does not explain it).

![pitch against gas weight](figures/gallery/01_signal/A_pitch_vs_weight.png)

**Where it led.** The signal is real. Next: check that it is not caused by the metal ends, the knock height or chance.

---

## Stage 2 - checking the signal

- **Metal ends.** Spots 1 and 5 sit near the thick metal ends, so we repeated the analysis on spots 1-4 and 2-4. The result is the same, so the ends are not the cause.
- **Height pattern.** A liquid line could show up as a pattern along the height. The data show no shared pattern, which keeps the focus on the pitch.
- **Weight or recording time hiding behind the pitch.** The correlation is about zero.

![leftover vs tare](figures/gallery/01_signal/T3_leftover_vs_tare.png)

We also tested ideas that did not hold up (a liquid line along the height, wet-versus-dry frequency bands, a shared profile shape along the height). They are shown with their verdicts in [Ideas that did not work](#ideas-that-did-not-work) below.

---

## Stage 3 - twins

**Idea.** If two cylinders hold almost the same amount of gas, what do they share? Twin = level within 3 points (a bit more, 6, at the ends).

**Result.** Twin cylinders share the **ring pitches** (their twin ratio is about 0.5, where 1.0 would mean no better than random pairs). This confirmed the pitch as the main feature. The shape of the sweep along the height is not shared, so the model is built on the average pitch.

![twin ratio](figures/gallery/03_twins/T2_twin_ratio.png)

![twin profiles](figures/twin_profiles.png)

---

## Stage 4 - the first blind test

**Did.** Fixed the model first, predicted from audio only (no weights read), saved the predictions with a hash, then scored once.

**Result.** **15.0 points** average miss on 5 cylinders, including one empty and one full cylinder. The two ends need their own rule (listed under Next).

---

## Stage 5 - random splits with cross-validation

**Did.** Four random cylinders held out as the test, the rest split into 5 parts for validation, repeated for 300 different random splits. All knocks of a cylinder always stay together.

**Result.** Typical test error **about 10 points (1.5 kg)**, against about 17 for guessing the average. The straight line on the higher-ring pitch, the 3-nearest-cylinders model and the both-pitches line are all within half a point of each other.

![k-fold overview](figures/kfold_overview.png)

---

## Stage 6 - a second blind test

**Result.** **9.7 points** average miss on 5 new cylinders, against 12.8 for guessing. The ranking was right and four of five were within 9 points.

---

## Stage 7 - more models and features

**Did.** Curves, forests, boosting, Gaussian processes, per-knock models, about 85 extra features (ring widths, ring splitting, ratios between rings, attack, decay, MFCCs) and models that read the whole spectrum instead of one pitch.

**Result.** The whole ring pattern shifts down as the cylinder fills, which supports the pitch result, and several models reach about the same error as the straight line (see the chart below). We are continuing to work on a spectrum-based model, and richer models should help as the number of cylinders grows.

![model comparison](figures/gallery/04_models/model_comparison_leave_one_out.png)

![spectra sorted by level](figures/spectra_sorted_by_level.png)

---

---

## Stage 8 - from a straight line to an ensemble

**Did.** Tried class weights (the three bands below 30 %, 30 to 65 % and above 65 % weighted by how rare they are) and ensembles that average different models. The ensemble the app now uses averages a straight line on the higher-ring pitch, a Gaussian process on both ring pitches and the 3 nearest recorded cylinders. All of it is in `code/ensemble_study.py`; `code/export_ensemble.py` writes the fitted model to `app/ensemble.js`.

**Result.** Leave-one-cylinder-out on the 26 selected cylinders: **9.4 points (1.3 kg)** for the ensemble, against 9.8 (1.4 kg) for the line alone. The app uses the ensemble because it does not rest on a single model's assumptions. Class weights did not lower the error. The held-out cylinders (`results/ensemble_study`, [chart](figures/gallery/04_models/heldout_line_vs_ensemble.png)) reach from 0 to 99 % full and show where the next gains are: the two ends.

---

## Ideas that did not work

Each of these was a real hypothesis, tested on the weighed cylinders and kept in the repo so the search is visible. The full gallery, with a sentence for each figure, is in [figures/README.md](figures/README.md).

| idea | verdict | figure |
|---|---|---|
| A liquid line along the height (below the liquid the wall rings shorter and quieter) | no consistent pattern in 24 cylinders | [heatmaps](figures/gallery/02_ideas_that_did_not_work/B_wet_dry_heatmaps.png) |
| Wet-versus-dry frequency bands | none of 20 bands changes the same way in all cylinders | [bands](figures/gallery/02_ideas_that_did_not_work/C_band_contrast.png) |
| A shared profile shape along the height | no common shape | [profiles](figures/gallery/02_ideas_that_did_not_work/P1_profiles_common.png) |
| Predict the level from the whole 5-spot sweep | worse than the average pitch | [sweep](figures/gallery/02_ideas_that_did_not_work/P5_whole_sweep_predictions.png) |
| Twin cylinders share a whole profile or spectrum | only the two ring pitches are shared | [twins](figures/gallery/03_twins/) |
| Read the whole spectrum with a curve model | adds little beyond the pitch | [spectrum](figures/gallery/05_whole_spectrum/) |

## What we learned

1. **The average pitch of the two main rings is the signal.** A fuller cylinder rings lower.
2. **More cylinders at both ends, and a reference recording per cylinder, are the next levers.** Several models reach about the same error on the middle range.
3. **Judge by held-out cylinders, never by held-out knocks.**

## Next

1. A clean test set: new cylinders at 10 to 90 %, recorded after the model is frozen, with answers hidden until predictions are saved.
2. **The same cylinder at several fill levels**, to try the "compare with its own baseline" (tuner) idea.
3. A separate rule for nearly empty and nearly full cylinders.
4. More cylinders below 30 % and above 65 %.
5. The spectrum-based model.
