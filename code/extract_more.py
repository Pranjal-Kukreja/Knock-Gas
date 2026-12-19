#!/usr/bin/env python3
"""Extract extra features (beyond analysis.py) for the cylinder pool. Reads audio only; labels are NOT used here.
Writes features/extra_ring_table.csv (every persistent ring of every cylinder) and features/extra_knock_features.csv (one row per knock)."""
import warnings; warnings.filterwarnings("ignore")
import sys; from pathlib import Path
import numpy as np, pandas as pd
from scipy import signal, fft as sfft
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import analysis as A
POOL = HERE.parent / "features"
sel_all = pd.read_csv(POOL / "selected_knocks.csv")
main = pd.read_csv(POOL / "main_rings.csv")
print(main.head(3).to_string())

def mel_fb(sr, nfft_freqs, n=26, lo=100, hi=8000):
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(lo), mel(min(hi, sr / 2 - 1)), n + 2)); fb = np.zeros((n, len(nfft_freqs)))
    for i in range(n):
        a, b, c = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((nfft_freqs - a) / (b - a), (c - nfft_freqs) / (c - b)), 0, None)
    return fb

def knock_extra(x, sr, onset):
    out = {}
    peak = np.abs(x).max()
    ms = lambda t: int(round(t * sr / 1000))
    seg = x[onset:onset + ms(20)]
    sm = np.sqrt(np.convolve(x[onset:onset + ms(30)] ** 2, np.ones(ms(1)) / ms(1), "same"))
    out["attack_ms"] = float(np.argmax(sm)) / sr * 1000
    out["crest_db"] = 20 * np.log10(peak / (np.sqrt(np.mean(seg ** 2)) + 1e-12))
    env, n = A.frame_db(x, sr); k_on = onset // n; k0 = k_on + int(np.argmax(env[k_on:k_on + 15]))
    stop = env[k0] - 25.0; below = np.where(env[k0:] < stop)[0]; end = k0 + (below[0] if len(below) else len(env) - k0 - 1)
    out["bb_decay_db_s"] = -np.polyfit(np.arange(k0, end + 1) * A.FRAME_S, env[k0:end + 1], 1)[0] if end - k0 >= 3 else np.nan
    e = lambda a, b: np.mean(x[onset + ms(a):onset + ms(b)] ** 2) + 1e-20
    out["early_late_db"] = 10 * np.log10(e(15, 65) / e(65, 315))
    start = onset + ms(15); N = int(0.5 * sr); s = x[start:start + N]; s = np.pad(s, (0, N - len(s)))
    nf = 1 << int(np.ceil(np.log2(2 * N))); P = np.abs(np.fft.rfft(s * np.hanning(N), nf)) ** 2; f = np.fft.rfftfreq(nf, 1 / sr)
    band = lambda a, b: P[(f >= a) & (f < b)].sum() + 1e-20
    mid = band(300, 3000)
    out["low_rel_db"] = 10 * np.log10(band(50, 300) / mid); out["high_rel_db"] = 10 * np.log10(band(3000, min(8000, sr / 2)) / mid)
    m = (f >= 300) & (f <= 3000); pm = P[m] + 1e-20; fm = f[m]
    out["flatness_db"] = 10 * np.log10(np.exp(np.mean(np.log(pm))) / pm.mean())
    cs = np.cumsum(pm) / pm.sum(); out["rolloff85_hz"] = float(fm[np.searchsorted(cs, 0.85)])
    cen = (fm * pm).sum() / pm.sum(); out["bandwidth_hz"] = float(np.sqrt(((fm - cen) ** 2 * pm).sum() / pm.sum()))
    fb = mel_fb(sr, f); le = np.log(fb @ P + 1e-20); mf = sfft.dct(le, norm="ortho")[1:13]
    for i, v in enumerate(mf): out[f"mfcc{i + 1}"] = float(v)
    return out

ring_rows, knock_rows = [], []
for fo in main.iloc[:, 0].astype(str):
    sel = sel_all[sel_all.folder == fo].reset_index(drop=True)
    clips, modes, med, freqs, rel = A.prepare_folder(POOL / "raw" / fo, sel)
    for k, (c, (_, r)) in enumerate(zip(clips, sel.iterrows())):
        d = knock_extra(c["x"], c["sr"], c["onset"]); d.update(folder=fo, spot=int(r.spot), id=int(r.id)); knock_rows.append(d)
    lo, hi = main[main.iloc[:, 0].astype(str) == fo][["lower_hz", "higher_hz"]].values[0] if "lower_hz" in main else (np.nan, np.nan)
    for m in modes:
        band = np.abs(freqs - m["hz"]) <= m["half"]
        fades = [A.fade_rate(c["x"], c["sr"], c["onset"], m["hz"]) for c in clips]
        peakdb = [c["rel"][band].max() for c in clips]
        # width (-3 dB) and neighbour peak in the median spectrum
        i0 = int(np.argmin(np.abs(freqs - m["hz"]))); pk = med[i0]
        l = i0
        while l > 0 and med[l] >= pk - 3: l -= 1
        r_ = i0
        while r_ < len(med) - 1 and med[r_] >= pk - 3: r_ += 1
        width = freqs[r_] - freqs[l]
        near = (np.abs(freqs - m["hz"]) <= 80) & (np.abs(freqs - m["hz"]) >= 12)
        pks, pr = signal.find_peaks(np.where(near, med, med.min()), prominence=3)
        if len(pks):
            j = pks[np.argmax(med[pks])]; sep, below = float(freqs[j] - m["hz"]), float(pk - med[j])
        else:
            sep, below = np.nan, np.nan
        ring_rows.append(dict(folder=fo, hz=m["hz"], median_db=m["median_db"], width_hz=width, fade_db_s=np.nanmean(fades), fade_sd=np.nanstd(fades),
                              knock_db=np.mean(peakdb), neighbour_sep_hz=sep, neighbour_below_db=below, present=m["present"]))
    print(fo, len(modes), "rings", flush=True)
R = pd.DataFrame(ring_rows); K = pd.DataFrame(knock_rows)
R.to_csv(POOL / "extra_ring_table.csv", index=False); K.to_csv(POOL / "extra_knock_features.csv", index=False)
print(R.shape, K.shape)
