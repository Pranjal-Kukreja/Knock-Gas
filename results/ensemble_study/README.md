# Class weighting and ensembles vs the plain pitch line

Script: `code/ensemble_study.py` (extract, study, score, extras). Models are chosen and judged on the 26 selected cylinders by leave-one-cylinder-out error. Predictions for the held-out cylinders were frozen (sha256 in this folder) before their weights were read, and every candidate is reported.

Held-out set: 12 cylinders (P.39 to P.43, v.4, v.7, v.9 to v.13). v.6 gave no two clear rings. P.43 has the same weights as P.42 (24.0 kg, tare 16.0) but a very different pitch, so it is reported with and without. For v.* the note is read as the full-cylinder weight (tare = note - 14.2); this reading is unconfirmed.

| | 26 selected, leave-one-out | held-out, all 12 | held-out, inside 12-80 % | held-out, outside 12-80 % |
|---|---|---|---|---|
| pitch line | 9.8 | 16.0 | 11.7 | 21.9 |
| pitch line, class-weighted | 10.2 | 16.3 | 13.0 | 20.9 |
| best ensemble on the 26 (line + GP + 3-nearest) | 9.4 | 16.2 | 11.5 | 22.9 |
| ridge on 11 averages | 9.6 | 14.8 | 8.7 | 23.4 |
| guessing the average | 16.9 | 27.3 | 14.5 | 45.2 |

(points of a full cylinder; 1 point = 0.142 kg)

Findings: class weights and ensembles do not give a reliable gain. The held-out error is dominated by the ends: the three lowest cylinders (0, 12, 13 % full) are all read as 40 to 50 %, by every model.
