# Knock Check (phone web app)

Static site, no build step. Open it on the phone over **https** (the microphone needs it).

## Deploy on Vercel
1. Put this folder in a GitHub repo (or run `npx vercel` inside it).
2. In Vercel: New Project → import the repo → Framework preset **Other**, no build command, output directory = this folder.
3. Open the https URL on the iQOO in Chrome and allow the microphone. "Add to Home screen" makes it open like an app.

## Try it without a cylinder
Add `?demo=1` to the URL: the app makes up knocks and runs them through the real analysis. Results are marked as demo data.
`?demo=1&fill=0.3` sets how full the made-up cylinder is (0 to 1) for checks after the baseline. Demo knocks ring where the ring model expects them for that fill level.

## Files
- `index.html`, `styles.css`: page and Cream instrument (E) design.
- `app.js`: screens, routing (phone back gesture works), saved data (localStorage on the phone).
- `mic.js`: microphone, knock detection, verdicts (same thresholds as the Knock Recorder), demo mode.
- `dsp.js`: FFT and knock analysis, copied from the Knock Recorder.
- `ensemble.js`: the fitted ensemble as plain numbers, written by `code/export_ensemble.py`. Do not edit by hand.
- `ring.js`: the ring model. Finds the cylinder's two main rings from the good knocks of a check and turns the two ring pitches into a gas level with an ensemble (the average of a straight line on the higher ring, a Gaussian process and the 3 nearest dataset cylinders; fitted on 14.2 kg cylinders 12-80 % full; typical miss about 9 to 10 points, 1.4 kg). A port of the Python analysis in the Knock Gas repo; on every cylinder in our dataset it gives the same pitch to within 0.13 Hz. The coefficients are in `RING.MODEL`.
- `estimate.js`: level estimate and forecast. The level comes from the ring model for 14.2 kg cylinders. If it cannot run (fewer than 9 clean knocks, rings not found, other cylinder size) it falls back to the older baseline-plus-usage estimate, whose constants (pitch span 5%, 0.47 kg/day, rebook 4 days early) are provisional and not validated.
- `sw.js`: offline cache. Bump `VERSION` after changing files.
- `vercel.json`: allows the microphone and turns off stale caching.

Data stays on the phone by default. Clearing site data deletes the cylinders.

## Sharing knocks (optional)
On the Add cylinder screen there is a box, off by default: "Would you like to share your knock recordings with Knock Gas?". If it is ticked, the good knocks of each check on that cylinder are sent to `api/upload.js`, which saves them in the `data/` folder of this repository (branch `user-data`). Ticking it also shows an optional field for the weight of the cylinder on a scale. Stored per upload: the WAV clips and their spot numbers, the cylinder size, the tare and weight if typed, the app's own estimate and the time of the check. Not stored: the cylinder's name, the user, the place. The repository is public, so shared recordings are public.

Set up (Vercel, Project Settings, Environment Variables): `GITHUB_TOKEN` (a fine-grained token with Contents read and write on this repository only). Optional: `GITHUB_REPO`, `DATA_BRANCH`. Without the token the app keeps everything on the phone.
- `api/upload.js`: the upload function.
