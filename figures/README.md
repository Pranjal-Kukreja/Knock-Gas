# Figure gallery

Every plot here comes from the analysis scripts in `code/` (or from the result tables in `results/`). They are organised by what we were asking. The ideas that were ruled out are shown on purpose: each one narrowed the search and led to the pitch-based model the app uses today.

"Points" = percentage points of a full cylinder (1 point = 1 % = 0.142 kg of gas). Figures labelled A, B, C, E, P and T come from the first full run on 24 cylinders (P.12 left out); the others use the final 26. The conclusions are the same on both.

## 01 - The signal: a fuller cylinder rings lower

| figure | what it shows | what we learned |
|---|---|---|
| [`across_cylinders_mean_vs_weight.png`](gallery/01_signal/across_cylinders_mean_vs_weight.png) | every sound feature of every cylinder against its gas weight | the two ring pitches fall with gas (rank correlation about -0.75 and -0.87); most other features show no link |
| [`profile_higher_ring_hz.png`](gallery/01_signal/profile_higher_ring_hz.png), [`profile_lower_ring_hz.png`](gallery/01_signal/profile_lower_ring_hz.png) | the ring pitch at each of the 5 knock spots, one line per cylinder, coloured by level | the lines are flat along the height and sit at different heights by level: the pitch of the whole cylinder carries the signal |
| [`A_pitch_vs_weight.png`](gallery/01_signal/A_pitch_vs_weight.png) | the physics idea that liquid adds mass to the wall, so the pitch falls as gas weight rises, with a simple added-mass model over the data | it holds: higher ring rank correlation -0.91 with gas weight (about -26 Hz per kg), lower ring -0.79; the pitch does not follow the empty-cylinder weight, so it is the gas and not the steel |
| [`E_spectrograms.png`](gallery/01_signal/E_spectrograms.png) | spectrograms at each spot for six cylinders | rings are horizontal lines that fade slowly; they sit lower on fuller cylinders |
| [`T3_leftover_vs_tare.png`](gallery/01_signal/T3_leftover_vs_tare.png) | the pitch left over after the level fit, against the stamped tare weight | the leftover is not explained by tare, so tare is not hiding behind the pitch |

## 02 - Ideas we tested and ruled out

| figure | idea | result |
|---|---|---|
| [`B_decay_curves.png`](gallery/02_ideas_that_did_not_work/B_decay_curves.png), [`B_wet_dry_heatmaps.png`](gallery/02_ideas_that_did_not_work/B_wet_dry_heatmaps.png) | a "liquid line": spots below the liquid should ring shorter and quieter than spots above it | no consistent pattern along the height: across 24 cylinders the counts going the predicted way were 10 to 14, coin-toss levels |
| [`C_band_contrast.png`](gallery/02_ideas_that_did_not_work/C_band_contrast.png), [`C_low_minus_high_spectrum.png`](gallery/02_ideas_that_did_not_work/C_low_minus_high_spectrum.png), [`C_spot_frequency_heatmaps.png`](gallery/02_ideas_that_did_not_work/C_spot_frequency_heatmaps.png) | frequency bands where low (wet) spots differ from high (dry) spots | none of the 20 frequency bands changes the same way in all 24 cylinders |
| [`P1_profiles_common.png`](gallery/02_ideas_that_did_not_work/P1_profiles_common.png), [`P3_gradient_and_agreement.png`](gallery/02_ideas_that_did_not_work/P3_gradient_and_agreement.png) | a shared shape of each feature along the height | no common shape; the step position is not stable |
| [`P4_cylinder_distances.png`](gallery/02_ideas_that_did_not_work/P4_cylinder_distances.png), [`P5_whole_sweep_predictions.png`](gallery/02_ideas_that_did_not_work/P5_whole_sweep_predictions.png) | predict a level from the whole 5-spot sweep | worse than the plain average pitch (22.4 and 11.3 points against about 10) |
| [`feature_vs_loudness.png`](gallery/02_ideas_that_did_not_work/feature_vs_loudness.png) | do the features just follow how hard the knock was? | the ring pitch does not depend on how hard the knock was, so the pitch is a clean signal; only the overall dB level follows loudness |
| [`across_cylinders_contrast_vs_weight.png`](gallery/02_ideas_that_did_not_work/across_cylinders_contrast_vs_weight.png) | low-spot minus high-spot contrast of each feature against gas weight | the cylinder-wide average pitch is the clearest link, so that is what we use |
| [`pca.png`](gallery/02_ideas_that_did_not_work/pca.png) | principal components of the per-spot features | the first two components do not separate cylinders by level, so the level is not a big source of variation compared to cylinder-to-cylinder differences |

## 03 - Twins: cylinders with the same gas level

| figure | what it shows | what we learned |
|---|---|---|
| [`T1_twin_pairs.png`](gallery/03_twins/T1_twin_pairs.png) | two cylinders with almost the same level, compared along the height | ring pitches agree; the shape along the height does not |
| [`T2_twin_ratio.png`](gallery/03_twins/T2_twin_ratio.png) | how alike twins are in each feature (1.0 = no better than random pairs) | only the two ring pitches are clearly more alike in twins (about 0.45 and 0.57) |
| [`T1b_twin_profiles.png`](gallery/03_twins/T1b_twin_profiles.png), [`T2_twin_spectra.png`](gallery/03_twins/T2_twin_spectra.png) | twin profiles and whole spectra | the whole-spectrum shape is not shared either |
| [`E1_low_twins_profiles.png`](gallery/03_twins/E1_low_twins_profiles.png), [`E2_high_twins_profiles_3pt.png`](gallery/03_twins/E2_high_twins_profiles_3pt.png) | twins at the empty and full ends only | no shared pattern at the ends either |

## 04 - Models

| figure | what it shows |
|---|---|
| [`model_comparison_leave_one_out.png`](gallery/04_models/model_comparison_leave_one_out.png) | the error of every model we tried (lines, forests, boosting, GP, SVR, ensembles, class weights), each tested on cylinders it never saw |
| [`heldout_line_vs_ensemble.png`](gallery/04_models/heldout_line_vs_ensemble.png) | the straight line and the ensemble on the 12 held-out cylinders (0 to 99 % full) |
| [`lofo_predictions_all_folders.png`](gallery/04_models/lofo_predictions_all_folders.png) | leave-one-cylinder-out predictions of the early model families |
| [`kfold_overview.png`](gallery/04_models/kfold_overview.png) | the random-split cross-validation: one split, the spread over 300 splits, and validation against test error |

## 05 - Reading the whole spectrum instead of one pitch

| figure | what it shows | what we learned |
|---|---|---|
| [`S1_spectra_sorted_by_level.png`](gallery/05_whole_spectrum/S1_spectra_sorted_by_level.png) | the spectrum of every cylinder, sorted by level | the whole ring pattern moves down as the cylinder fills |
| [`S2_similarity_vs_level_gap.png`](gallery/05_whole_spectrum/S2_similarity_vs_level_gap.png) | spectrum similarity against the gap in level | cylinders with similar levels look somewhat more alike |
| [`S3_pitch_vs_spectrum_shift.png`](gallery/05_whole_spectrum/S3_pitch_vs_spectrum_shift.png) | average pitch against whole-spectrum shift, each with level | the whole-spectrum shift tells the same story as the pitch but is noisier |
| [`S4_curve_model_weights.png`](gallery/05_whole_spectrum/S4_curve_model_weights.png) | which parts of the spectrum a whole-curve model uses | it uses the ring region where the pitch already lives, so it adds little beyond the pitch |

Other plots in the repo root of `figures/`: [`pitch_vs_level.png`](pitch_vs_level.png), [`spectra_sorted_by_level.png`](spectra_sorted_by_level.png), [`twin_profiles.png`](twin_profiles.png), [`twin_spectra.png`](twin_spectra.png), [`kfold_overview.png`](kfold_overview.png).
