#!/usr/bin/env python3
"""
Knock Check analysis: which knock-sound features predict the gas level in an LPG cylinder?

Usage (rerunnable, outputs go next to this script unless --out is given):
    python analysis.py <export1> <export2> ... [--tare-csv tares.csv] [--out DIR]

Each <export> is an unzipped export folder (with knocks.csv + audio/) or a .zip of one.
Zips are unpacked into <out>/raw/<name>/ ; the original folders are only ever READ.

Tare: read from the `notes` column of every knocks.csv ("TW 15.8" = tare weight 15.8 kg, the empty cylinder).
A CSV with columns  folder,tare_kg  given by --tare-csv overrides the notes.

Plain-word glossary used in the outputs
  spot            position of a knock along the cylinder, 1 = bottom
  ring            a steady tone the cylinder wall keeps making after the hit (a "mode")
  lower ring      the lower-pitched of the two main rings found for that cylinder
  higher ring     the higher-pitched of the two main rings found for that cylinder
  fade rate       how fast a ring dies away, in dB per second (bigger = dies faster)
  gross weight    cylinder + gas, as read on the scale (kg)
  tare (TW)       the empty cylinder (kg)
  gas weight      gross minus tare = the LPG left in the cylinder (kg); this is the thing to predict (target y)
Gas level in % of a full cylinder = gas weight / 14.2 * 100, so an error of 1 kg is about 7 %.
"""
import argparse
import itertools
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.io import wavfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------------------------------------------------------- settings
FMIN, FMAX = 300.0, 3000.0        # frequency range we look at (Hz)
WIN_DELAY_S, WIN_LEN_S = 0.015, 0.5   # analysis window: starts 15 ms after the hit, 0.5 s long
MIN_SEP_HZ = 60.0                 # two rings must be at least this far apart
BAND_HALF_HZ = 40.0               # each ring is tracked in +-40 Hz around its frequency
MODE_MIN_DB = 10.0                # a ring must stand >= 10 dB above the floor (median of knocks)
MODE_PRESENT_DB = 12.0            # ... and >= 12 dB in a single knock to count as "present"
MODE_PRESENT_SHARE = 0.8          # ... in at least 80 % of the knocks (12 of 15)
MAX_MODES = 6                     # besides every ring in 550-1300 Hz, the strongest 6 elsewhere are tracked
RING1_TIE_DB = 6.0                 # lower ring = LOWEST ring within this many dB of the strongest one in the window
RING1_WINDOW = (600.0, 870.0)      # lower ring = strongest persistent mode in this window
RING2_RATIO = (1.20, 1.55)         # higher ring = strongest persistent mode between 1.20x and 1.55x the lower ring
RING_MIN_DB = 20.0                 # a ring must stand >= 20 dB above the floor in the median spectrum
FADE_HALF_HZ = 10.0                # fade band-pass half-width (Hz); 0 = old rule f/24, which let neighbouring peaks interfere
FRAME_S = 0.010                   # 10 ms frames for loudness-vs-time curves
FULL_GAS_KG = 14.2
TARE_OVERRIDE = {}                 # filled from --tare-csv
GROUPS = {}                        # folder -> tuple of folders that are the same physical cylinder (held out together)
SPOTS = (1, 5)                    # spots analysed (first, last); set by --spots; 3 good knocks per spot are used
KNOCKS_PER_SPOT = 3
SHORT_NOISE_S = 0.020             # flag knocks with < 20 ms of pre-hit noise reference

# plain-language names of the per-knock features (used in tables and plots)
FEATURES = {
    "strongest_peak_hz":      "strongest peak frequency (what the app calls pitch_hz)",
    "lower_ring_hz":          "frequency of the lower ring",
    "higher_ring_hz":         "frequency of the higher ring",
    "lower_ring_db":          "strength of the lower ring above the noise floor (dB)",
    "higher_ring_db":         "strength of the higher ring above the noise floor (dB)",
    "ring_diff_db":           "higher-ring strength minus lower-ring strength (dB)",
    "band_ratio_db":          "energy ratio higher-ring band / lower-ring band (dB)",
    "centroid_hz":            "spectral centroid, 300-3000 Hz (the 'centre of mass' of the sound)",
    "lower_ring_fade_db_s":   "fade rate of the lower ring (dB per second)",
    "higher_ring_fade_db_s":  "fade rate of the higher ring (dB per second)",
    "ring_ms":                "ring duration (ms until 30 dB below peak, or 2x noise)",
}
CHECK_VARS = {"peak_dbfs": "peak loudness (dBFS)", "snr_db": "signal-to-noise (dB)"}


# ----------------------------------------------------------------------------- loading
def locate_export(arg, raw_dir):
    """Return (name, folder containing knocks.csv). Unzips into raw_dir if needed."""
    p = Path(arg).expanduser()
    if p.suffix.lower() == ".zip":
        name = p.stem
        dest = raw_dir / name
        if not dest.exists():
            dest.mkdir(parents=True)
            with zipfile.ZipFile(p) as z:
                z.extractall(dest)
        p = dest
    else:
        name = p.name
    if (p / "knocks.csv").exists():
        return name, p
    hits = sorted(p.rglob("knocks.csv"))
    if not hits:
        sys.exit(f"No knocks.csv found in {arg}")
    return name, hits[0].parent


def read_knocks(folder_name, folder):
    df = pd.read_csv(folder / "knocks.csv", dtype=str, keep_default_na=False)
    for c in ["id", "spot", "spot_height_cm", "weight_kg", "peak_dbfs", "clipped", "snr_db", "ring_ms",
              "fade_db_per_s", "pitch_hz", "pitch_level_db", "pitch2_hz", "pitch3_hz", "double_hit",
              "sample_rate"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")      # "-" / blank -> NaN
    df["folder"] = folder_name
    df["folder_path"] = str(folder)
    df["gross_kg"] = df["weight_kg"]                    # the typed weight is the GROSS weight (properly calibrated scale)
    tw = df["notes"].str.extract(r"(?i)\bTW\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)")[0].astype(float)
    if folder_name in TARE_OVERRIDE:
        tw = pd.Series(float(TARE_OVERRIDE[folder_name]), index=df.index)
    df["tare_kg"] = tw
    df["gas_kg"] = df["gross_kg"] - df["tare_kg"]       # target: gas left in the cylinder (kg)
    df["clock_h"] = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata").map(
        lambda t: t.hour + t.minute / 60 if pd.notna(t) else np.nan)    # recording time of day (India time)
    return df


def select_knocks(df, n=None):
    """Good knocks only; n per folder, balanced across spots, best SNR first, ties -> lower id."""
    good = df[(df.verdict == "good") & df.spot.between(*SPOTS)]
    n = n or KNOCKS_PER_SPOT * (SPOTS[1] - SPOTS[0] + 1)
    queues = {s: g.sort_values(["snr_db", "id"], ascending=[False, True])["id"].tolist()
              for s, g in good.groupby("spot")}
    spots = sorted(queues)
    chosen = {s: [] for s in spots}
    if len(good) <= n:                                 # not enough: use all, never pad
        return good.sort_values(["spot", "id"]).copy(), True
    base = n // len(spots)
    for s in spots:                                    # equal share per spot where possible
        chosen[s] = queues[s][:base]
    snr = good.set_index("id")["snr_db"]
    while sum(len(v) for v in chosen.values()) < n:    # leftovers: best remaining SNR overall
        left = [(snr[q[len(chosen[s])]], -q[len(chosen[s])], s)
                for s, q in queues.items() if len(chosen[s]) < len(q)]
        if not left:
            break
        _, _, s = max(left)
        chosen[s].append(queues[s][len(chosen[s])])
    ids = [i for v in chosen.values() for i in v]
    return good[good.id.isin(ids)].sort_values(["spot", "id"]).copy(), False


# ----------------------------------------------------------------------------- spectrum helpers
def parabolic(y, i):
    """Refine a peak position by fitting a parabola through 3 points (returns fractional index)."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = y[i - 1], y[i], y[i + 1]
    d = a - 2 * b + c
    return float(i) if d == 0 else i + 0.5 * (a - c) / d


def read_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x[:, 0]
    return sr, x / 32768.0


def frame_db(x, sr):
    """10 ms RMS in dB (one value per frame)."""
    n = int(round(FRAME_S * sr))
    k = len(x) // n
    rms = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-12), n


def knock_spectrum(x, sr, onset):
    """Log spectrum (dB above the median floor) in 300-3000 Hz, plus linear power."""
    start = onset + int(round(WIN_DELAY_S * sr))
    n = int(round(WIN_LEN_S * sr))
    seg = x[start:start + n]
    seg = np.pad(seg, (0, n - len(seg)))
    nfft = 1 << int(np.ceil(np.log2(2 * n)))           # zero padding, >= 2x length, power of 2
    X = np.fft.rfft(seg * np.hanning(n), nfft)
    f = np.fft.rfftfreq(nfft, 1 / sr)
    m = (f >= FMIN) & (f <= FMAX)
    power = np.abs(X[m]) ** 2
    db = 10 * np.log10(power + 1e-20)
    return f[m], db - np.median(db), power


def fade_rate(x, sr, onset, f0, half_hz=None):
    """Band-pass around f0, 10 ms RMS (dB), straight-line fit of the decay -> positive dB/s, or NaN."""
    if not np.isfinite(f0):
        return np.nan
    half_hz = FADE_HALF_HZ if half_hz is None else half_hz
    half = half_hz if half_hz > 0 else f0 / 24.0       # narrow band: one ring only (old rule: roughly Q = 12)
    sos = signal.butter(4, [f0 - half, f0 + half], btype="band", fs=sr, output="sos")
    env, n = frame_db(signal.sosfilt(sos, x), sr)
    k_on = onset // n
    noise_frames = env[2:max(k_on - 1, 2)]             # skip the filter's start-up frames
    noise_db = np.median(noise_frames) if len(noise_frames) else -np.inf
    k0 = k_on + int(np.argmax(env[k_on:k_on + 15]))    # envelope peak just after the hit
    stop_level = max(env[k0] - 25.0, noise_db + 3.0)
    below = np.where(env[k0:] < stop_level)[0]
    end = k0 + (below[0] if len(below) else len(env) - k0 - 1)
    if end - k0 + 1 < 4:                               # fewer than 4 points: too short to fit
        return np.nan
    t = np.arange(k0, end + 1) * FRAME_S
    return -np.polyfit(t, env[k0:end + 1], 1)[0]


def ring_duration_ms(x, sr, onset, noise_rms):
    """Time from the hit until the sound is 30 dB below its peak or down to 2x the noise."""
    env, n = frame_db(x, sr)
    k_on = onset // n
    k0 = k_on + int(np.argmax(env[k_on:k_on + 15]))
    stop_level = max(env[k0] - 30.0, 20 * np.log10(2 * noise_rms + 1e-12))
    below = np.where(env[k0:] < stop_level)[0]
    end = k0 + (below[0] if len(below) else len(env) - k0)
    return (end - k_on) * FRAME_S * 1000.0


# ----------------------------------------------------------------------------- modes per cylinder
def detect_modes(freqs, rel):
    """Find the ring modes of ONE cylinder from its knocks. rel: (n_knocks, n_freqs) dB above floor."""
    med = np.median(rel, axis=0)                       # median spectrum: random peaks cancel
    df = freqs[1] - freqs[0]
    peaks, _ = signal.find_peaks(med, distance=int(MIN_SEP_HZ / df), prominence=4)
    cands = []
    for p in peaks:
        if med[p] < MODE_MIN_DB:
            continue
        band = np.abs(freqs - freqs[p]) <= BAND_HALF_HZ
        present = int(np.sum(rel[:, band].max(axis=1) >= MODE_PRESENT_DB))
        if present >= MODE_PRESENT_SHARE * len(rel):
            cands.append({"hz": float(freqs[p]), "median_db": float(med[p]), "present": present})
    cands = sorted(cands, key=lambda c: -c["median_db"])
    cands = [c for c in cands if 550.0 <= c["hz"] <= 1300.0] + [c for c in cands if not 550.0 <= c["hz"] <= 1300.0][:MAX_MODES]
    cands = sorted(cands, key=lambda c: c["hz"])       # order by frequency (all rings between 550 and 1300 Hz are kept: that is where the main rings are chosen)
    for i, c in enumerate(cands):                      # band half-width: never overlap a neighbour
        gaps = [abs(c["hz"] - o["hz"]) for j, o in enumerate(cands) if j != i]
        c["half"] = min(BAND_HALF_HZ, min(gaps) / 2) if gaps else BAND_HALF_HZ
    return cands, med


def match_modes(modes_by, ref=None):
    """Choose the two main rings of every cylinder by one fixed rule (same rule for all cylinders):
       lower ring  = the lowest persistent ring between 600 and 870 Hz that is within 6 dB of the strongest one there;
       higher ring = the strongest persistent ring between 1.20x and 1.55x the lower ring's frequency.
    Why a rule and not 'group by frequency': with 25 cylinders the rings of different cylinders overlap (dozens of rings between
    600 and 1250 Hz), so grouping by frequency chains everything into one blob. The rule follows the order of the rings
    (first main ring, then the next one up) and skips close neighbours of the first ring (within 20 %), which are
    usually its twin (a cylinder is never perfectly round).
    Returns ({folder: (lower, higher)}, list of summaries for the report). A cylinder with no ring that fits gets None."""
    matched = {}
    for fo, ms in modes_by.items():
        if ref and fo in ref:                          # same two rings as in the all-spots run (so that sub-sets of spots compare like with like)
            pick = []
            for hz in ref[fo]:
                near = [m for m in ms if abs(m["hz"] - hz) <= 30.0]
                pick.append(min(near, key=lambda m: abs(m["hz"] - hz)) if near else None)
            if all(pick):
                matched[fo] = tuple(pick)
                continue
        strong = [m for m in ms if m["median_db"] >= RING_MIN_DB]
        lo_c = [m for m in strong if RING1_WINDOW[0] <= m["hz"] <= RING1_WINDOW[1]]
        if lo_c:
            top_db = max(m["median_db"] for m in lo_c)
            lo = min((m for m in lo_c if m["median_db"] >= top_db - RING1_TIE_DB), key=lambda m: m["hz"])
        else:
            lo = None
        hi = None
        if lo:
            hi_c = [m for m in strong if RING2_RATIO[0] * lo["hz"] <= m["hz"] <= RING2_RATIO[1] * lo["hz"]]
            hi = max(hi_c, key=lambda m: m["median_db"]) if hi_c else None
        matched[fo] = (lo, hi)
    zones = []
    for k, name in ((0, "lower ring"), (1, "higher ring")):
        items = [(matched[fo][k]["hz"], matched[fo][k]["median_db"], fo, matched[fo][k]) for fo in matched if matched[fo][k]]
        zones.append(dict(items=items, n_folders=len(items), strength=sum(i[1] for i in items),
                          median_hz=float(np.median([i[0] for i in items])) if items else np.nan, name=name))
    # band half-width: never overlap the other main ring
    for fo, (lo, hi) in matched.items():
        if lo and hi:
            lo["half"] = hi["half"] = min(BAND_HALF_HZ, abs(hi["hz"] - lo["hz"]) / 2)
    return matched, zones


# ----------------------------------------------------------------------------- per-folder feature extraction
def prepare_folder(folder, sel):
    """Load the selected clips of one folder, compute spectra, detect that cylinder's rings."""
    clips = []
    for _, r in sel.iterrows():
        sr, x = read_wav(Path(folder) / r["audio_file"])
        peak = np.abs(x).max()
        onset = int(np.argmax(np.abs(x) > 0.1 * peak))
        f, rel, power = knock_spectrum(x, sr, onset)
        clips.append(dict(row=r, sr=sr, x=x, onset=onset, peak=peak, f=f, rel=rel, power=power))

    freqs = clips[0]["f"]
    rel_mat = np.vstack([c["rel"] for c in clips])
    modes, med_spec = detect_modes(freqs, rel_mat)
    return clips, modes, med_spec, freqs, rel_mat


def compute_features(name, clips, modes, lo_mode, hi_mode):
    """Recompute every feature for the clips of one cylinder (lo_mode/hi_mode = matched main rings)."""
    rows = []
    for c in clips:
        r, x, sr, onset = c["row"], c["x"], c["sr"], c["onset"]
        f, rel, power = c["f"], c["rel"], c["power"]
        noise = x[:onset] - np.mean(x[:onset]) if onset > 10 else np.array([np.nan])
        noise_rms = float(np.sqrt(np.mean(noise ** 2))) if onset > 10 else np.nan
        peak_db = 20 * np.log10(c["peak"] + 1e-12)
        d = dict(folder=name, id=int(r["id"]), spot=int(r["spot"]),
                 gas_kg=r["gas_kg"], gross_kg=r["gross_kg"], tare_kg=r["tare_kg"], onset_ms=onset / sr * 1000,
                 short_noise_ref=int(onset < SHORT_NOISE_S * sr),
                 peak_dbfs=peak_db,
                 snr_db=peak_db - 20 * np.log10(noise_rms + 1e-12) if np.isfinite(noise_rms) else np.nan)
        # 1. strongest peak
        i = int(np.argmax(rel))
        d["strongest_peak_hz"] = f[0] + parabolic(rel, i) * (f[1] - f[0])
        # 2./3. every tracked ring: frequency and strength above floor (ring1 = lowest frequency)
        for k, m in enumerate(modes, start=1):
            band = np.abs(f - m["hz"]) <= m["half"]
            j = int(np.argmax(np.where(band, rel, -np.inf)))
            d[f"ring{k}_hz"] = f[0] + parabolic(rel, j) * (f[1] - f[0])
            d[f"ring{k}_db"] = rel[j]
        # the two main rings
        if lo_mode is not None:
            bl, bh = (np.abs(f - lo_mode["hz"]) <= lo_mode["half"]), (np.abs(f - hi_mode["hz"]) <= hi_mode["half"])
            for tag, m, band in (("lower", lo_mode, bl), ("higher", hi_mode, bh)):
                j = int(np.argmax(np.where(band, rel, -np.inf)))
                d[f"{tag}_ring_hz"] = f[0] + parabolic(rel, j) * (f[1] - f[0])
                d[f"{tag}_ring_db"] = rel[j]
            d["ring_diff_db"] = d["higher_ring_db"] - d["lower_ring_db"]
            d["band_ratio_db"] = 10 * np.log10(power[bh].sum() / power[bl].sum())
            d["lower_ring_fade_db_s"] = fade_rate(x, sr, onset, d["lower_ring_hz"])
            d["higher_ring_fade_db_s"] = fade_rate(x, sr, onset, d["higher_ring_hz"])
        # 6. spectral centroid
        d["centroid_hz"] = float(np.sum(f * power) / np.sum(power))
        # 8. ring duration
        d["ring_ms"] = ring_duration_ms(x, sr, onset, noise_rms) if np.isfinite(noise_rms) else np.nan
        # 10. coarse shape: 1/6-octave band energies, mean removed
        edges = np.minimum(FMIN * 2.0 ** (np.arange(21) / 6.0), FMAX)
        en = np.array([10 * np.log10(power[(f >= a) & (f < b + (b == FMAX) * 1e-9)].sum() + 1e-20)
                       for a, b in zip(edges[:-1], edges[1:])])
        en -= en.mean()
        for a, v in zip(edges[:-1], en):
            d[f"shape_{int(round(a))}hz"] = v
        # the app's own numbers, kept for comparison
        for c_app in ["pitch_hz", "ring_ms", "fade_db_per_s", "snr_db", "peak_dbfs", "double_hit"]:
            d[f"app_{c_app}"] = r[c_app]
        rows.append(d)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage-1 main
def stage1():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--tare-csv", default=None)
    ap.add_argument("--spots", default="1-5", help="spots to analyse, e.g. 1-5 (all), 1-4 or 2-4; 3 good knocks per spot")
    ap.add_argument("--rings-from", default=None, help="main_rings.csv of an earlier all-spots run: reuse the same two rings per cylinder")
    ap.add_argument("--sensitivity-drop", nargs="*", default=[],
                    help="folders to leave out in an extra sensitivity run; every model is also run without them")
    ap.add_argument("--group", nargs="*", default=[],
                    help="folders that are the SAME physical cylinder, e.g. A+B; they are held out together in a sensitivity run")
    args = ap.parse_args()
    global SPOTS
    SPOTS = tuple(int(v) for v in args.spots.split("-"))
    if args.tare_csv:
        t = pd.read_csv(args.tare_csv)
        TARE_OVERRIDE.update(dict(zip(t["folder"].astype(str), t["tare_kg"])))

    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    all_knocks, sel_list, prep = [], [], {}
    for arg in args.exports:                                  # pass 1: load, select, detect rings
        name, folder = locate_export(arg, out / "raw")
        df = read_knocks(name, folder)
        sel, short = select_knocks(df)
        sel_list.append(sel.assign(selected_short=int(short)))
        all_knocks.append(df)
        prep[name] = prepare_folder(folder, sel)
    modes_by = {n: p[1] for n, p in prep.items()}
    ref = None
    if args.rings_from:
        rr = pd.read_csv(args.rings_from).set_index("folder")
        ref = {fo: (r.lower_hz, r.higher_hz) for fo, r in rr.iterrows()}
    matched, zones = match_modes(modes_by, ref)                # pass 2: choose the two main rings of every cylinder
    pd.DataFrame({fo: dict(lower_hz=m[0]["hz"] if m[0] else np.nan, higher_hz=m[1]["hz"] if m[1] else np.nan)
                  for fo, m in matched.items()}).T.rename_axis("folder").to_csv(out / "main_rings.csv")
    feats = []
    for name, (clips, modes, med, freqs, rel_mat) in prep.items():   # pass 3: features
        lo, hi = matched[name]
        if lo is None or hi is None:
            print(f"WARNING {name}: could not find both main rings; ring features will be empty")
        feats.append(compute_features(name, clips, modes, lo, hi))
        print(f"{name}: tracked rings {[round(m['hz']) for m in modes]}  main: "
              f"{[round(m['hz']) if m else None for m in (lo, hi)]}")
    spec_by = {n: (p[3], p[4], p[2]) for n, p in prep.items()}
    modes_by = {n: (prep[n][1], matched[n]) for n in prep}
    knocks = pd.concat(all_knocks, ignore_index=True)
    sel = pd.concat(sel_list, ignore_index=True)
    feats = pd.concat(feats, ignore_index=True)
    sel[["folder", "id", "spot", "snr_db", "gross_kg", "tare_kg", "gas_kg", "audio_file"]].to_csv(out / "selected_knocks.csv", index=False)
    feats.to_csv(out / "features_per_knock.csv", index=False)
    return args, out, knocks, sel, feats, modes_by, spec_by, zones



# ============================================================================= STAGE 2: statistics
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DESCS = ["mean", "slope", "range", "contrast"]
DESC_TEXT = {"mean": "the cylinder's average (absolute value)",
             "slope": "slope along the height (change per spot, relative to that cylinder)",
             "range": "range between spot averages (relative to that cylinder)",
             "contrast": "low spots minus high spots (relative to that cylinder)"}


def find_step(spot_means, allow_sign=False):
    """Where along the height does a feature change most? Returns (first spot after the change, size, kind).
    With allow_sign=True a sign change (e.g. +dB to -dB) wins over a plain biggest jump."""
    v, idx = spot_means.values, spot_means.index.values
    jumps = np.diff(v)
    flips = [i for i in range(len(v) - 1) if v[i] * v[i + 1] < 0] if allow_sign else []
    if flips:
        i, kind = max(flips, key=lambda j: abs(jumps[j])), "sign change"
    else:
        i, kind = int(np.argmax(np.abs(jumps))), "biggest jump"
    return int(idx[i + 1]), float(jumps[i]), kind


def spot_table(feats):
    """features_per_spot: mean and standard deviation of every feature for each (folder, spot)."""
    cols = list(FEATURES) + list(CHECK_VARS)
    g = feats.groupby(["folder", "spot"])
    t = g[cols].mean().add_suffix("_mean").join(g[cols].std().add_suffix("_sd")).join(g.size().rename("n"))
    return t.reset_index()


def repeat_and_force(feats):
    """Per folder and feature: repeatability within a spot, and force dependence (loudness correlation)."""
    rows = []
    for fo, d in feats.groupby("folder"):
        for col in list(FEATURES) + list(CHECK_VARS):
            dd = d[list(dict.fromkeys(["spot", col, "peak_dbfs"]))].dropna()
            if len(dd) < 6:
                continue
            sm = dd.groupby("spot")[col].transform("mean")
            ss_w, ss_t = ((dd[col] - sm) ** 2).sum(), ((dd[col] - dd[col].mean()) ** 2).sum()
            dof = len(dd) - dd.spot.nunique()
            means = dd.groupby("spot")[col].mean()
            # force dependence: remove each spot's mean from both, then correlate with loudness
            fx = dd[col] - sm
            lx = dd["peak_dbfs"] - dd.groupby("spot")["peak_dbfs"].transform("mean")
            r = np.corrcoef(fx, lx)[0, 1] if fx.std() > 0 and lx.std() > 0 and col != "peak_dbfs" else np.nan
            rows.append(dict(folder=fo, feature=col, n=len(dd), eta2_spot=1 - ss_w / ss_t if ss_t > 0 else np.nan,
                             within_spot_sd=np.sqrt(ss_w / dof) if dof > 0 else np.nan,
                             spot_range=means.max() - means.min(), loudness_r=r))
    return pd.DataFrame(rows)


def pooled_force_r(feats):
    """Pooled (all folders) within-spot correlation with loudness for each feature."""
    out = {}
    for col in list(FEATURES) + ["snr_db"]:
        dd = feats[["folder", "spot", col, "peak_dbfs"]].dropna()
        g = dd.groupby(["folder", "spot"])
        fx, lx = dd[col] - g[col].transform("mean"), dd["peak_dbfs"] - g["peak_dbfs"].transform("mean")
        out[col] = np.corrcoef(fx, lx)[0, 1] if fx.std() > 0 and lx.std() > 0 else np.nan
    return pd.Series(out)


def descriptor_value(d, col, desc):
    """mean / slope / range / contrast of one feature along the height, for one cylinder's knocks."""
    sm = d.groupby("spot")[col].mean()
    sp = sm.index.values.astype(float)
    ok = sm.notna().values
    if desc == "mean":
        return d[col].mean()
    if desc == "slope":
        return np.polyfit(sp[ok], sm.values[ok], 1)[0] if ok.sum() > 2 else np.nan
    if desc == "range":
        return sm.max() - sm.min()
    m = 2 if len(sm) >= 4 else 1                             # contrast: two lowest spots minus two highest (one each if only 3 spots)
    return sm.iloc[:m].mean() - sm.iloc[-m:].mean()


def folder_descriptors(feats, weights, extra):
    """One row per folder: for each feature its mean, slope, range and low-minus-high contrast along the
    height, plus the 'step' positions. This is the table used for all folder-level (n = number of cylinders) analysis."""
    rows = []
    for fo, d in feats.groupby("folder"):
        r = {"folder": fo, "level_pct": weights[fo]}
        for col in FEATURES:
            for desc in DESCS:
                r[f"{col}__{desc}"] = descriptor_value(d, col, desc)
        # step positions (first spot after the change) and their size
        for col, sign in (("ring_diff_db", True), ("lower_ring_fade_db_s", False), ("ring_ms", False)):
            sm = d.groupby("spot")[col].mean()
            pos, size, kind = find_step(sm, allow_sign=sign)
            r[f"{col}__step_pos"], r[f"{col}__step_size"], r[f"{col}__step_kind"] = pos, size, kind
        rows.append(r)
    D = pd.DataFrame(rows).set_index("folder")
    # bookkeeping columns (never used as features): gross, tare, % of a full cylinder, time of day of the recording
    D["gross_kg"] = extra["gross_kg"].reindex(D.index)
    D["tare_kg"] = extra["tare_kg"].reindex(D.index)
    D["gas_kg"] = D["level_pct"] / 100 * FULL_GAS_KG
    D["pct_full"] = D["level_pct"]
    D["clock_h"] = extra["clock_h"].reindex(D.index)
    return D


_PERMS = {}


def spearman_exact(x, y):
    """Spearman rho with an EXACT two-sided permutation p-value when n <= 8 (scipy's p-value is only an
    approximation and is too optimistic for tiny n). Ties are handled with average ranks."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan, np.nan
    rho = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    if n > 8:
        return rho, float(stats.spearmanr(x, y)[1])
    if n not in _PERMS:
        _PERMS[n] = np.array(list(itertools.permutations(range(n))))
    ryp = ry[_PERMS[n]]
    rxc, ryc = rx - rx.mean(), ryp - ryp.mean(axis=1, keepdims=True)
    r = (ryc @ rxc) / (np.sqrt((rxc ** 2).sum()) * np.sqrt((ryc ** 2).sum(axis=1)))
    return rho, float(np.mean(np.abs(r) >= abs(rho) - 1e-12))


def cylinder_correlations(D, keep):
    """Spearman correlation of every folder-level descriptor with gas weight (n = len(keep))."""
    rows = []
    sub = D.loc[keep]
    for c in D.columns:
        if "__" not in c or c.endswith(("_kind",)) or sub[c].dtype == object or sub[c].isna().any() or sub[c].nunique() < 2:
            continue
        rho, p = spearman_exact(sub[c], sub["level_pct"])
        rows.append(dict(descriptor=c, spearman_rho=rho, p_value=p, pearson_r=np.corrcoef(sub[c], sub["level_pct"])[0, 1]))
    return pd.DataFrame(rows).set_index("descriptor")


def control_correlations(D, keep):
    """Rank correlation of every cylinder-level descriptor with the gas weight AND with two things that are NOT gas:
    the empty-cylinder weight (tare) and the clock time of the recording. A descriptor that follows tare tracks the
    steel, not the gas; one that follows the clock tracks drift (phone, room, hand), not the gas."""
    rows = {}
    sub = D.loc[keep]
    for c in D.columns:
        if "__" not in c or c.endswith("_kind") or sub[c].dtype == object or sub[c].isna().any() or sub[c].nunique() < 2:
            continue
        rows[c] = dict(rho_gas=stats.spearmanr(sub[c], sub["level_pct"])[0], rho_tare=stats.spearmanr(sub[c], sub["tare_kg"])[0],
                       rho_clock=stats.spearmanr(sub[c], sub["clock_h"])[0])
    T = pd.DataFrame(rows).T
    T.index.name = "descriptor"
    return T


def descriptor_columns(D, keep):
    sub = D.loc[keep]
    return [c for c in D.columns if "__" in c and not c.endswith("_kind") and sub[c].dtype != object
            and not sub[c].isna().any() and sub[c].nunique() > 1]


def bootstrap_rho(feats, weights, descs, n_boot=300, seed=0):
    """Resample knocks (within each cylinder and spot) and recompute the correlation with weight.
    Shows whether a correlation survives knock-to-knock noise. It cannot capture the bigger risk,
    that only a limited number of cylinders exist."""
    rng = np.random.default_rng(seed)
    groups = {fo: [g.index.values for _, g in d.groupby("spot")] for fo, d in feats.groupby("folder")}
    store = {k: [] for k in descs}
    for _ in range(n_boot):
        rows = {}
        for fo, idxs in groups.items():
            take = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idxs])
            d = feats.loc[take]
            rows[fo] = {k: descriptor_value(d, *k.split("__")) for k in descs}
        T = pd.DataFrame(rows).T
        W = weights.reindex(T.index)
        for k in descs:
            store[k].append(stats.spearmanr(T[k], W)[0] if T[k].nunique() > 1 else np.nan)
    return pd.DataFrame({k: [np.nanmedian(v), np.nanpercentile(v, 5), np.nanpercentile(v, 95)]
                         for k, v in store.items()}, index=["median_rho", "p05", "p95"]).T


def separation_check(D, keep):
    """Split the cylinders at the biggest gap in gas weight (here: the light ones vs the heavy ones).
    Count descriptors that separate the two groups perfectly, and how many would do so by pure chance."""
    w = D.loc[keep, "level_pct"].sort_values()
    i = int(np.argmax(np.diff(w.values)))
    light, heavy = list(w.index[:i + 1]), list(w.index[i + 1:])
    cols = descriptor_columns(D, keep)
    perfect = [c for c in cols if D.loc[light, c].max() < D.loc[heavy, c].min() or D.loc[light, c].min() > D.loc[heavy, c].max()]
    from math import comb
    p_chance = 2.0 / comb(len(keep), len(light))
    return dict(light=light, heavy=heavy, gap_pct=float(np.diff(w.values)[i]), n_desc=len(cols), perfect=perfect,
                expected_by_chance=p_chance * len(cols), p_chance_each=p_chance)


# ============================================================================= STAGE 2: models (leave-one-folder-out)
def lofo(fn, D, y, keep):
    """Leave-one-folder-out: for each folder, fit on the others (fn gets train rows only) and predict it."""
    preds = {}
    for t in keep:
        train = [k for k in keep if k != t and k not in GROUPS.get(t, ())]
        preds[t] = float(fn(D.loc[train], y.loc[train], D.loc[[t]]))
    return pd.Series(preds)


def pick_top(Dtr, ytr, k):
    """Feature selection INSIDE the training folds: the k descriptors most correlated with the target."""
    ok = [c for c in Dtr.columns if Dtr[c].notna().all() and Dtr[c].std() > 0]
    r = pd.Series({c: abs(np.corrcoef(Dtr[c], ytr)[0, 1]) for c in ok}).sort_values(ascending=False)
    return list(r.index[:k])


def fold_picks(D, keep, cols):
    """Which single descriptor the in-fold selection chose for each held-out cylinder."""
    y = D["level_pct"]
    out = {}
    for t in keep:
        tr = [k for k in keep if k != t and k not in GROUPS.get(t, ())]
        c = pick_top(D.loc[tr, cols], y.loc[tr], 1)
        out[t] = c[0] if c else "none"
    return out


def m_mean(Dtr, ytr, Dte):
    return ytr.mean()


def m_best_single(Dtr, ytr, Dte, cols):
    c = pick_top(Dtr[cols], ytr, 1)
    if not c or Dte[c].isna().any().any():
        return ytr.mean()
    a, b = np.polyfit(Dtr[c[0]], ytr, 1)
    return a * Dte[c[0]].iloc[0] + b


def m_ridge_top(k, cols):
    def f(Dtr, ytr, Dte):
        c = pick_top(Dtr[cols], ytr, k)
        if not c or Dte[c].isna().any().any():
            return ytr.mean()
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1, 10, 100]))
        model.fit(Dtr[c], ytr)
        return model.predict(Dte[c])[0]
    return f


def m_fixed(cols):
    """Ordinary line / plane through fixed, pre-chosen descriptors (physics baseline). No selection."""
    def f(Dtr, ytr, Dte):
        if Dte[cols].isna().any().any() or Dtr[cols].isna().any().any():
            return ytr.mean()
        return LinearRegression().fit(Dtr[cols], ytr).predict(Dte[cols])[0]
    return f


def m_ridge_fixed(cols):
    def f(Dtr, ytr, Dte):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1, 10, 100]))
        model.fit(Dtr[cols], ytr)
        return model.predict(Dte[cols])[0]
    return f


KNOCK_MODELS = {
    "ridge": lambda: Ridge(alpha=10.0),
    "k-nearest-neighbours (k=5)": lambda: KNeighborsRegressor(n_neighbors=5),
    "random forest": lambda: RandomForestRegressor(n_estimators=200, max_depth=3, random_state=0),
    "gradient boosting": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                                           subsample=0.8, random_state=0),
}


def knock_level_lofo(feats, weights, cols, make_model, keep, relative):
    """Per-knock model. Scaling/imputing is fitted on training folders only; the predictions for the
    held-out folder are averaged into ONE prediction for that cylinder."""
    d = feats[feats.folder.isin(keep)].reset_index(drop=True)
    X = d[cols].copy()
    if relative:   # each cylinder against its own knocks: z-score within the cylinder, add the spot number
        X = X.groupby(d.folder).transform(lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else np.nan))
        X = X.replace([np.inf, -np.inf], np.nan)
        X["spot"] = d["spot"]
    y = d.folder.map(weights)
    preds = {}
    for t in keep:
        tr = (~d.folder.isin([t, *GROUPS.get(t, ())])).values
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), make_model())
        pipe.fit(X[tr], y[tr])
        preds[t] = float(np.mean(pipe.predict(X[~tr])))
    return pd.Series(preds)


def score(preds, y):
    err = (preds - y.loc[preds.index]).abs()
    rho = stats.spearmanr(preds, y.loc[preds.index])[0] if preds.nunique() > 1 else np.nan
    return dict(mae_pct=err.mean(), mae_kg_equiv=err.mean() / 100 * FULL_GAS_KG, spearman_pred_vs_true=rho)


def run_all_models(feats, D, keep, label):
    """Run every combined approach with leave-one-folder-out; returns (results table, predictions table)."""
    y = D["level_pct"]
    desc_cols = descriptor_columns(D, list(D.index))
    mean_cols = [c for c in desc_cols if c.endswith("__mean")]
    profile_cols = [c for c in desc_cols if c.endswith(("__slope", "__range", "__contrast", "__step_pos", "__step_size"))]
    knock_cols = [c for c in FEATURES if c != "strongest_peak_hz"] + ["strongest_peak_hz"]
    preds = {}
    preds["baseline: always the training mean"] = lofo(m_mean, D, y, keep)
    preds["baseline: best single descriptor (chosen in training folds)"] = lofo(
        lambda a, b, c: m_best_single(a, b, c, desc_cols), D, y, keep)
    preds["best single, absolute values only (cylinder means)"] = lofo(
        lambda a, b, c: m_best_single(a, b, c, mean_cols), D, y, keep)
    preds["best single, relative-to-own-cylinder only (profile shape)"] = lofo(
        lambda a, b, c: m_best_single(a, b, c, profile_cols), D, y, keep)
    for k in (2, 3):
        preds[f"ridge on the top {k} descriptors (chosen in training folds)"] = lofo(m_ridge_top(k, desc_cols), D, y, keep)
    preds["physics: lower-ring pitch of the cylinder"] = lofo(m_fixed(["lower_ring_hz__mean"]), D, y, keep)
    preds["physics: step position of ring difference"] = lofo(m_fixed(["ring_diff_db__step_pos"]), D, y, keep)
    preds["physics: lower-ring pitch + step position"] = lofo(
        m_fixed(["lower_ring_hz__mean", "ring_diff_db__step_pos"]), D, y, keep)
    for name, mk in KNOCK_MODELS.items():
        preds[f"per-knock {name}, absolute features"] = knock_level_lofo(feats, y, knock_cols, mk, keep, False)
        preds[f"per-knock {name}, relative-to-own-cylinder features"] = knock_level_lofo(feats, y, knock_cols, mk, keep, True)
    P = pd.DataFrame(preds).T
    res = pd.DataFrame({k: score(v, y) for k, v in preds.items()}).T
    res.loc["baseline: always the training mean", "spearman_pred_vs_true"] = np.nan   # meaningless for a constant
    base = res.loc["baseline: always the training mean", "mae_pct"]
    best = res.loc["baseline: best single descriptor (chosen in training folds)", "mae_pct"]
    res["beats_mean_baseline"] = res["mae_pct"] < base
    res["beats_best_single"] = res["mae_pct"] < best
    res.insert(0, "label_set", label)
    return res, P


def single_descriptor_lofo(D, keep):
    """For each folder-level descriptor on its own: leave-one-folder-out error of a straight line."""
    y = D["level_pct"]
    out = {}
    for c in descriptor_columns(D, keep):
        p = lofo(m_fixed([c]), D, y, keep)
        out[c] = (p - y.loc[p.index]).abs().mean()
    return pd.Series(out)


# ============================================================================= STAGE 3: plots
PCA_FEATS = [f for f in FEATURES if f != "strongest_peak_hz"]    # the strongest peak hops between rings


def weight_colors(weights):
    """One colour per folder, light-to-dark by gas weight, the same in every plot."""
    order = weights.sort_values().index
    cm = plt.cm.viridis(np.linspace(0.05, 0.9, len(order)))
    return {fo: cm[i] for i, fo in enumerate(order)}


def plot_spectra(out, spec_by, modes_by, feats):
    for fo, (freqs, rel, med) in spec_by.items():
        spots = feats[feats.folder == fo]["spot"].values
        modes, (lo, hi) = modes_by[fo]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        cm = plt.cm.plasma(np.linspace(0, 0.85, max(spots)))
        for r, sp in zip(rel, spots):
            ax.plot(freqs, r, lw=0.5, alpha=0.5, color=cm[sp - 1])
        ax.plot(freqs, med, "k", lw=1.6, label="median of the selected knocks")
        for m in modes:
            tag = "lower ring" if m is lo else "higher ring" if m is hi else "other ring"
            ax.axvline(m["hz"], ls="--", lw=1, color="tab:red" if m in (lo, hi) else "gray")
            ax.text(m["hz"], ax.get_ylim()[1] * 0.98, f" {m['hz']:.0f} Hz\n {tag}", va="top", fontsize=7)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("strength above the noise floor (dB)")
        ax.set_title(f"{fo}: spectra of the selected knocks (colour = spot, dark = bottom) and detected rings")
        handles = [plt.Line2D([], [], color=cm[i], label=f"spot {i + 1}") for i in range(max(spots))]
        ax.legend(handles=handles + [plt.Line2D([], [], color="k", label="median")], fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(out / "plots" / f"spectrum_{fo}.png", dpi=110)
        plt.close(fig)


def plot_profiles(out, spot_tbl, weights, cols):
    for col in cols:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for fo, g in spot_tbl.groupby("folder"):
            ax.errorbar(g.spot, g[f"{col}_mean"], yerr=g[f"{col}_sd"], marker="o", capsize=2, lw=1.2,
                        color=weight_colors(weights)[fo], label=f"{fo} ({weights[fo]:.0f} %)")
        ax.set_xlabel("spot (1 = bottom)")
        ax.set_ylabel(FEATURES.get(col, col), fontsize=8)
        ax.set_title(f"{col}: per-spot average +- spread (colour = gas weight)", fontsize=9)
        ax.set_xticks(sorted(spot_tbl.spot.unique()))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "plots" / f"profile_{col}.png", dpi=110)
        plt.close(fig)


def plot_loudness(out, feats, weights, pooled):
    cols = list(FEATURES) + ["snr_db"]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    cmap = weight_colors(weights)
    for ax, col in zip(axes.ravel(), cols):
        for fo, d in feats.groupby("folder"):
            dd = d[["spot", col, "peak_dbfs"]].dropna()
            ax.scatter(dd.peak_dbfs - dd.groupby("spot").peak_dbfs.transform("mean"),
                       dd[col] - dd.groupby("spot")[col].transform("mean"), s=12, color=cmap[fo], label=fo)
        ax.set_title(f"{col}\npooled r = {pooled[col]:.2f}" + ("  FLAG" if abs(pooled[col]) > 0.3 else ""), fontsize=8)
        ax.set_xlabel("loudness minus its spot average (dB)", fontsize=7)
        ax.set_ylabel("feature minus its spot average", fontsize=7)
    axes.ravel()[0].legend(fontsize=6)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Does the feature depend on how hard the knock was? (each spot's average removed)")
    fig.tight_layout()
    fig.savefig(out / "plots" / "feature_vs_loudness.png", dpi=110)
    plt.close(fig)


def plot_across(out, D, weights, desc):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, col in zip(axes.ravel(), FEATURES):
        c = f"{col}__{desc}"
        ax.scatter(D.level_pct, D[c], color=[weight_colors(weights)[f] for f in D.index], s=40)
        for fo in D.index:
            ax.annotate(fo, (D.loc[fo, "level_pct"], D.loc[fo, c]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        rho = stats.spearmanr(D.level_pct, D[c])[0] if D[c].notna().all() and D[c].nunique() > 1 else np.nan
        ax.set_title(f"{col} ({desc})\nSpearman rho = {rho:.2f}", fontsize=8)
        ax.set_xlabel("gas weight (kg)", fontsize=7)
    for ax in axes.ravel()[len(FEATURES):]:
        ax.set_visible(False)
    fig.suptitle(f"Across cylinders: {DESC_TEXT[desc]} vs gas weight")
    fig.tight_layout()
    fig.savefig(out / "plots" / f"across_cylinders_{desc}_vs_weight.png", dpi=110)
    plt.close(fig)


def plot_pca(out, spot_tbl, D, weights):
    cm = weight_colors(weights)
    cols = [f"{c}_mean" for c in PCA_FEATS]
    X = spot_tbl[cols].copy()
    Xrel = X.groupby(spot_tbl.folder).transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (title, M) in zip(axes[:2], (("absolute values", X), ("relative to each cylinder's own spots", Xrel))):
        Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(M))
        p = PCA(2).fit(Z)
        T = p.transform(Z)
        for fo in spot_tbl.folder.unique():
            m = (spot_tbl.folder == fo).values
            ax.plot(T[m, 0], T[m, 1], "-", color=cm[fo], lw=0.6)
            ax.scatter(T[m, 0], T[m, 1], color=cm[fo], label=f"{fo} ({weights[fo]:.0f} %)", s=30)
            for (x_, y_), sp in zip(T[m], spot_tbl.spot[m]):
                ax.annotate(str(sp), (x_, y_), fontsize=7, xytext=(2, 2), textcoords="offset points")
        ax.set_title(f"PCA of per-spot averages, {title}\n(numbers = spot; explained {p.explained_variance_ratio_.sum() * 100:.0f}%)", fontsize=9)
        ax.set_xlabel("component 1")
        ax.set_ylabel("component 2")
        ax.legend(fontsize=6)
    M = D[[f"{c}__mean" for c in PCA_FEATS]]
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(M))
    p = PCA(2).fit(Z)
    T = p.transform(Z)
    axes[2].scatter(T[:, 0], T[:, 1], c=[cm[f] for f in D.index], s=60)
    for (x_, y_), fo in zip(T, D.index):
        axes[2].annotate(f"{fo}\n{D.loc[fo, 'level_pct']:.0f} %", (x_, y_), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[2].set_title(f"PCA of cylinder averages (explained {p.explained_variance_ratio_.sum() * 100:.0f}%)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "plots" / "pca.png", dpi=110)
    plt.close(fig)


def plot_lofo(out, P, res, D, tag):
    pick = ["baseline: always the training mean", "baseline: best single descriptor (chosen in training folds)",
            "physics: lower-ring pitch of the cylinder", "physics: lower-ring pitch + step position",
            "ridge on the top 2 descriptors (chosen in training folds)"]
    knock_best = res[res.index.str.startswith("per-knock")].mae_pct.idxmin()
    pick.append(knock_best)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, name in zip(axes.ravel(), pick):
        y = D.level_pct.loc[P.columns]
        ax.plot([y.min(), y.max()], [y.min(), y.max()], "k:", lw=1)
        ax.scatter(y, P.loc[name], s=40)
        for fo in P.columns:
            ax.annotate(fo, (y[fo], P.loc[name, fo]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{name}\nMAE {res.loc[name, 'mae_pct']:.1f} % of a full cylinder (= {res.loc[name, 'mae_kg_equiv']:.2f} kg)", fontsize=8)
        ax.set_xlabel("true gas weight (kg)")
        ax.set_ylabel("predicted when this cylinder was held out (kg)")
    fig.suptitle(f"Leave-one-folder-out predictions ({tag}); dotted line = perfect")
    fig.tight_layout()
    fig.savefig(out / "plots" / f"lofo_predictions_{tag.replace(' ', '_')}.png", dpi=110)
    plt.close(fig)


# ============================================================================= STAGE 3b: report
GLOSSARY = [
    ("gross / tare / gas weight / % full", "gross = cylinder + gas on the scale; tare (TW) = empty cylinder; gas weight = gross - tare is what we predict; % full = gas / 14.2 x 100."),
    ("spot", "the knock position along the cylinder; spot 1 is the bottom."),
    ("ring (lower ring, higher ring)", "a steady musical tone the cylinder keeps making after a knock. 'Lower' and 'higher' are the two main ones, found for every cylinder and matched across cylinders by frequency."),
    ("Hz", "pitch in cycles per second; bigger = higher note."),
    ("dB (decibel)", "a loudness-ratio scale; 'strength above the noise floor' is how many dB a tone stands above the typical background of the same recording."),
    ("dBFS", "loudness of a recording relative to the loudest the phone can record; 0 is the maximum and -20 is quieter."),
    ("SNR (signal-to-noise ratio)", "how many dB louder the knock is than the room noise just before it."),
    ("fade rate (dB per second)", "how fast a ring dies away; bigger = dies faster."),
    ("spectral centroid", "the average pitch of the sound weighted by how strong each pitch is (its 'centre of mass')."),
    ("standard deviation / spread", "the typical size of the differences between repeated measurements."),
    ("eta2_of_spot (eta squared)", "the share of a cylinder's knock-to-knock variation that is explained by which spot was knocked (0 = none, 1 = all)."),
    ("Pearson r", "a number from -1 to +1 saying how well two things follow a straight line together (0 = no link)."),
    ("Spearman / rank correlation (rho)", "the same idea but using only the order of the values, so it ignores how big the gaps are."),
    ("p-value", "how often a correlation this strong would appear by luck if there were no real link; small (under 0.05) is encouraging, but see Bonferroni."),
    ("Bonferroni / multiple tests", "when about 50 numbers are checked, a few will look 'significant' by luck; the Bonferroni limit is 0.05 divided by the number of checks."),
    ("descriptor and its suffix", "one number describing a feature for a whole cylinder: __mean = its average; __slope = change per spot going up; __range = highest minus lowest spot average; __contrast = average of the two lowest spots minus the two highest; __step_pos = the spot where the biggest change happens (first spot after it); __step_size = the size of that change."),
    ("leave-one-folder-out", "hide one cylinder, fit the method on all the others, predict the hidden one, and repeat for each cylinder. This is the honest test, since knocks from one cylinder are near-copies of each other."),
    ("error (% of a full cylinder)", "the average size of the miss on the hidden cylinders, in percentage points of a full cylinder (10 points = 1.42 kg of gas)."),
    ("baseline", "a dumb method to beat: always guess the average weight of the training cylinders."),
    ("imputing / standardising", "filling a missing value with the training middle value / rescaling each number to a common size; both are fitted on the training cylinders only."),
    ("ridge regression", "a straight-line model that keeps its coefficients small so that it does not over-fit when there is little data."),
    ("k-nearest neighbours", "predicts by finding the 5 most similar training knocks and averaging their weights."),
    ("random forest / gradient boosting", "models made of many small decision trees; flexible, but with few training cylinders they tend to memorise."),
    ("PCA (principal component analysis)", "squashes many numbers into two axes that keep as much of the variation as possible, to draw a picture of which cylinders or spots look alike."),
    ("re-sampling (bootstrap)", "re-drawing the knocks of each cylinder with replacement many times to see how much a result moves by luck of the knocks."),
]


def fmt(v, nd=2):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def md(df, nd=2, index=True, index_name=""):
    """Small markdown-table writer (no extra libraries needed)."""
    cols = ([df.index.name or index_name] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = ([str(idx)] if index else []) + [fmt(v, nd) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def inventory_table(knocks, sel, args):
    rows = {}
    for fo, d in knocks.groupby("folder", sort=False):
        good = d[d.verdict == "good"]
        rows[fo] = {
            "cylinder ID": ", ".join(sorted(d.cylinder.unique())),
            "level field": ", ".join(sorted(d.level.unique())),
            "gross kg": ", ".join(sorted({fmt(v, 2).rstrip("0").rstrip(".") for v in d.gross_kg.dropna()})) or "blank",
            "tare kg": ", ".join(sorted({fmt(v, 2).rstrip("0").rstrip(".") for v in d.tare_kg.dropna()})) or "blank",
            "gas kg": ", ".join(sorted({fmt(v, 2).rstrip("0").rstrip(".") for v in d.gas_kg.dropna()})) or "blank",
            "phone / striker": f"{', '.join(sorted(d.phone.unique()))} / {', '.join(sorted(d.striker.unique()))}",
            "knocks": len(d),
            "verdicts": ", ".join(f"{v} {n}" for v, n in d.verdict.value_counts().items()),
            "spots": d.spot.nunique(),
            "good per spot": "/".join(str(good[good.spot == s].shape[0]) for s in sorted(d.spot.unique())),
            "double (lost)": int((d.verdict == "double").sum()),
            "selected": int((sel.folder == fo).sum()),
        }
    return pd.DataFrame(rows).T


def feature_summary(R):
    rf, pooled, corr, single = R["rf"], R["pooled"], R["corr"]["all folders"], R["single"]["all folders"]
    base = R["models"]["all folders"].loc["baseline: always the training mean", "mae_pct"]
    rows = {}
    for f in FEATURES:
        d = rf[rf.feature == f]
        descs = [c for c in corr.index if c.startswith(f + "__") and "step" not in c]
        best = corr.loc[descs].spearman_rho.abs().idxmax() if descs else None
        rows[f] = dict(
            eta2_of_spot=d.eta2_spot.mean(), within_spot_sd=d.within_spot_sd.mean(),
            n_folders=len(d), spot_range=d.spot_range.mean(), spot_range_over_sd=(d.spot_range / d.within_spot_sd).mean(),
            loudness_r_pooled=pooled.get(f, np.nan), folders_flagged=int((d.loudness_r.abs() > 0.3).sum()),
            flagged_pos=int((d.loudness_r > 0.3).sum()), flagged_neg=int((d.loudness_r < -0.3).sum()),
            best_descriptor=best.split("__")[1] if best else "", rho=corr.loc[best, "spearman_rho"] if best else np.nan,
            p=corr.loc[best, "p_value"] if best else np.nan, line_fit_error_pct=single.get(best, np.nan) if best else np.nan,
            mean_baseline_error_pct=base)
    T = pd.DataFrame(rows).T
    num = T.drop(columns=["best_descriptor"]).astype(float)
    # ranking: repeatability (high eta2 good), force independence (small |r| good), weight link (small error good)
    T["rank_score"] = ((-num.eta2_of_spot).rank() + num.loudness_r_pooled.abs().rank() + num.line_fit_error_pct.rank()) / 3
    T["rank"] = T.rank_score.rank(method="first").astype(int)
    return T.sort_values("rank")


def plain_advice(f, r):
    """One plain-language sentence about what to do with this feature alone (rule-based from the numbers)."""
    if f.endswith("_db_s"):
        unit = "dB/s"
    elif f.endswith("_db"):
        unit = "dB"
    elif f.endswith("_ms"):
        unit = "ms"
    else:
        unit = "Hz"
    bits = []
    if abs(r.loudness_r_pooled) > 0.3:
        bits.append(f"it follows how hard you knock (pooled r = {r.loudness_r_pooled:.2f}), so correct for loudness first")
    elif r.folders_flagged >= 3 and min(r.flagged_pos, r.flagged_neg) >= 1:
        bits.append(f"pooled r with loudness is {r.loudness_r_pooled:.2f}, but only because opposite effects cancel: it passes the 0.3 flag in "
                    f"{int(r.folders_flagged)} of {int(r.n_folders)} cylinders ({int(r.flagged_pos)} positive, {int(r.flagged_neg)} negative), so how it reacts to force "
                    "seems to differ from cylinder to cylinder; a force test is needed before trusting it")
    elif r.folders_flagged >= 3:
        bits.append(f"it leans the same way with loudness in {int(r.folders_flagged)} of {int(r.n_folders)} cylinders (pooled r = {r.loudness_r_pooled:.2f}); watch it")
    else:
        bits.append(f"it is not linked to loudness (pooled r = {r.loudness_r_pooled:.2f})")
    bits.append(f"spot averages span {r.spot_range:.1f} {unit} on average against a knock-to-knock spread of {r.within_spot_sd:.1f} {unit}"
                + (" (a profile along the height is readable)" if r.spot_range_over_sd >= 3 else " (the height profile is hard to read)"))
    how = {"mean": "using the cylinder's average value", "slope": "using its trend along the height",
           "range": "using how much it varies along the height", "contrast": "using low spots minus high spots"}[r.best_descriptor]
    verdict = "better than" if r.line_fit_error_pct < r.mean_baseline_error_pct else "no better than"
    bits.append(f"best link to weight is {how} (rank correlation {r.rho:.2f}, p = {r.p:.3f}); a straight line on it is "
                f"off by {r.line_fit_error_pct:.1f} % of a full cylinder on a held-out cylinder, {verdict} guessing the average "
                f"({r.mean_baseline_error_pct:.1f} %)")
    return "; ".join(bits) + "."


def write_report(R):
    out, args, D = R["out"], R["args"], R["D"]
    knocks, sel, feats = R["knocks"], R["sel"], R["feats"]
    tag_all = "all folders"
    tag_drop = [t for t in R["sets"] if t != tag_all]
    L = []
    P = L.append
    P("# Knock Check: which knock features predict the gas level?\n")
    P(f"Generated by `analysis.py` from {len(D)} exports ({', '.join(D.index)}). All numbers below are recomputed "
      "from the WAV files each time the script runs. Nothing in the original export folders was changed.\n")

    P("## 0. How to read this report (what is predicted)\n")
    P("- **What we predict (y).** The level of gas, as **gas weight = gross weight - tare weight** in kg, then divided by 14.2 kg (a full cylinder's gas) to give the **level y in % of a full cylinder**. Gross weight is what the "
      "(properly calibrated) scale read with the cylinder full of gas; the tare (TW) is the empty cylinder, noted by you in each export's `notes` "
      "column. Everything below predicts this y, so an error of 10 points means about 1.4 kg of gas.")
    P("- **What we use to predict (X).** Features computed from the knock sounds (ring pitch, ring strength, fade rate, ...), as in the first analysis.")
    P("- Spot 1 is the **bottom** (confirmed). Spot heights in cm were not recorded. In every cylinder the spots were knocked in the order 1, 2, 3, 4, 5.")
    P("The cylinders in this analysis (sorted by gas weight):\n")
    illus = D[["gross_kg", "tare_kg", "gas_kg", "level_pct"]].sort_values("level_pct")
    illus.columns = ["gross kg (scale)", "tare kg (TW)", "gas kg = gross - tare", "level y = gas / 14.2 (% of full)"]
    P(md(illus, 1, index_name="folder") + "\n")
    P("A value above 100 % (if any) means the scale, the tare or the 14.2 kg figure is off by a few hundred grams, which is normal.\n")

    P("### Plain-words glossary\n")
    for term, text in GLOSSARY:
        P(f"- **{term}**: {text}")
    P("")

    P("## 1. Inventory\n")
    P(md(inventory_table(knocks, sel, args), index_name="folder") + "\n")
    lab = knocks.groupby("folder").cylinder.agg(lambda x: ", ".join(sorted(set(x))))
    odd = [f"{fo} (cylinder field says {c})" for fo, c in lab.items() if c != fo]
    P(f"- **{len(D)} exports** ({', '.join(D.index)}). The folder name is used as the cylinder ID. "
      + (f"The `cylinder` field inside the file disagrees with the folder name for: {', '.join(odd)}. " if odd else "")
      + "All recorded on the same day (19 Dec 2026) with the same phone and striker, all 48 kHz mono 16-bit.")
    dbl = knocks[knocks.verdict == "double"].groupby("folder").size().reindex(D.index).fillna(0).astype(int)
    nsel = sel.groupby("folder").size()
    P(f"- **Selection.** Spots {SPOTS[0]} to {SPOTS[1]} are analysed. Every folder has at least 3 good knocks per spot, so exactly 3 per spot are used "
      f"({int(nsel.min())} knocks per cylinder; nothing is padded; `selected_knocks.csv`). Knocks marked *double* (double hits) are excluded: "
      f"{int((knocks.verdict == 'double').sum())} in total over all exports.")
    P(f"- {int(feats.short_noise_ref.sum())} selected knocks have less than 20 ms of pre-hit noise reference "
      "(earliest onset in the set: " + f"{feats.onset_ms.min():.0f} ms).\n")

    P("## 2. Ring detection and matching across cylinders\n")
    P("A *ring* is a steady tone the cylinder wall keeps making after the hit. For each cylinder I averaged the spectra of the selected knocks "
      "(median, each already measured in dB above that knock's own floor), took the prominent peaks at least 60 Hz apart, and kept the ones "
      f"found in at least {int(MODE_PRESENT_SHARE * 100)} % of the knocks. Each ring is then tracked in its own +-40 Hz band in every knock.\n")
    rows = {}
    for fo, (modes, (lo, hi)) in R["modes_by"].items():
        rows[fo] = {"tracked rings (Hz, median strength dB, knocks present)": "; ".join(
            f"{m['hz']:.0f} ({m['median_db']:.0f} dB, {m['present']})" for m in modes),
            "lower ring": f"{lo['hz']:.0f}" if lo else "-", "higher ring": f"{hi['hz']:.0f}" if hi else "-"}
    P(md(pd.DataFrame(rows).T, index_name="folder") + "\n")
    lowf, highf = D["lower_ring_hz__mean"], D["higher_ring_hz__mean"]
    P("**Matching rule (the same for every cylinder).** The **lower ring** is the lowest persistent ring between 600 and 870 Hz that is within 6 dB of the strongest one there. "
      "The **higher ring** is the strongest persistent ring between 1.20 and 1.55 times the lower ring's frequency (this skips the twin of the lower ring, "
      "which sits within 20 % of it, since a real cylinder is never perfectly round). With many cylinders the rings of different cylinders overlap, so a rule "
      "that follows the order of the rings is more reliable than grouping rings by frequency. It is still a **guess** that, for example, the 'higher ring' of "
      "P.20 is the same kind of vibration as that of P.11; see the spread of frequencies below. Rings found:\n")
    zrows = {z["name"]: {"cylinders with this ring": z["n_folders"],
             "range (Hz)": f"{min(i[0] for i in z['items']):.0f}-{max(i[0] for i in z['items']):.0f}",
             "median (Hz)": round(z["median_hz"])} for z in R["zones"]}
    P(md(pd.DataFrame(zrows).T, index_name="main rings") + "\n")
    P(f"- Lower ring: {lowf.min():.0f}-{lowf.max():.0f} Hz across cylinders (sd {lowf.std():.0f} Hz). "
      f"Higher ring: {highf.min():.0f}-{highf.max():.0f} Hz (sd {highf.std():.0f} Hz). "
      f"Both are found in {min(z['n_folders'] for z in R['zones'])} of {len(D)} cylinders, and the ratio higher/lower is "
      f"{(highf / lowf).min():.2f}-{(highf / lowf).max():.2f}, (your earlier cylinder had {1132 / 855:.2f}). "
      "The absolute pitch differs from cylinder to cylinder by far more than the typical knock-to-knock spread.")
    sw = R["spot_tbl"].groupby("folder")["strongest_peak_hz_mean"].agg(lambda x: x.max() - x.min())
    P(f"- The app's `pitch_hz` (strongest peak) hops between rings: in {sw.idxmax()} its spot averages differ by {sw.max():.0f} Hz "
      f"(median over cylinders {sw.median():.0f} Hz), while the tracked ring frequencies repeat to about 6 Hz at the same spot. "
      "That is why the tracked ring frequencies are used as the pitch features.\n")

    P("## 3. One feature at a time\n")
    P("Columns: **eta2_of_spot** = share of a cylinder's variation explained by knock position (high = repeatable and position-dependent; averaged over cylinders). "
      "**within_spot_sd** = spread between knocks at the same spot. **spot_range_over_sd** = how big the change along the height is compared with that spread. "
      "**loudness_r_pooled** = correlation with peak loudness after removing each spot's average (flag if |r| > 0.3). "
      "**rho / p** = Spearman correlation of the best one of four cylinder-level descriptors (average, slope, range, low-minus-high) with gas weight, n = "
      f"{len(R['sets'][tag_all])} cylinders. **line_fit_error_pct** = leave-one-folder-out error of a straight line on that descriptor "
      "(the descriptor was picked after looking at all cylinders, so this is optimistic).\n")
    FS = feature_summary(R)
    P(md(FS[["rank", "eta2_of_spot", "within_spot_sd", "spot_range", "spot_range_over_sd", "loudness_r_pooled", "folders_flagged", "best_descriptor",
             "rho", "p", "line_fit_error_pct", "mean_baseline_error_pct"]], index_name="feature") + "\n")
    FS.to_csv(out / "feature_ranking.csv")
    P("Ranking = average of three ranks: repeatability, independence from loudness, and weight-link error. It is a rough guide, not a test.\n")
    P("**What I would do with only this one feature**\n")
    for f, r in FS.iterrows():
        P(f"{int(r['rank'])}. **{f}** ({FEATURES[f]}): {plain_advice(f, r)}")
    P("")
    rf = R["rf"]
    P("**Loudness (force) dependence, per cylinder** (within-spot correlation; values beyond +-0.3 are the ones to worry about, "
      "but with only 9-15 knocks per cylinder a single r is itself uncertain by about +-0.6):\n")
    piv = rf[rf.feature.isin(list(FEATURES) + ["snr_db"])].pivot(index="feature", columns="folder", values="loudness_r").reindex(list(FEATURES) + ["snr_db"])
    piv["pooled"] = R["pooled"]
    P(md(piv, index_name="feature") + "\n")
    rd = piv.loc["ring_diff_db"].drop("pooled")
    from scipy.stats import t as tdist
    ns = rf[rf.feature == "ring_diff_db"].set_index("folder")
    nsp = feats.groupby("folder").spot.nunique()
    dof = ns["n"] - nsp.reindex(ns.index) - 1               # 15 knocks - 5 spot averages removed - 1
    tcrit = tdist.ppf(0.975, dof)
    rcrit = tcrit / np.sqrt(tcrit ** 2 + dof)
    strong = [f"{k} ({v:.2f})" for k, v in rd.items() if abs(v) > rcrit[k]]
    opp = [f"{k} ({v:+.2f})" for k, v in rd.items() if v > 0.3]
    same = [f"{k} ({v:+.2f})" for k, v in rd.items() if v < -0.3]
    P(f"- **Your earlier finding** (strength difference between the two rings gets weaker as the knock gets louder, r about -0.4 to -0.5) "
      f"**repeats in some cylinders and reverses in others**. With the spot averages removed, each cylinder's correlation is uncertain by about "
      f"+-{rcrit.median():.2f} (95 % band), so only |r| above {rcrit.median():.2f} is individually convincing. Same direction as before (r below -0.3): "
      f"{', '.join(same) or 'none'}; strongest case and beyond the band: {', '.join(strong) or 'none'}. Opposite direction (r above +0.3): {', '.join(opp) or 'none'}. "
      f"The pooled r of {piv.loc['ring_diff_db', 'pooled']:.2f} comes from these cancelling, not from the effect being absent. "
      "So loudness may matter for this feature, but differently for different cylinders, and a proper force test is needed to settle it. "
      "SNR, as expected, follows loudness closely (it is built from it), so SNR is not a level feature.\n")
    P("(Band note: loudness-dependence r values are computed after removing each spot's average, which leaves only a handful of degrees of freedom per cylinder, "
      "so a single cylinder's r has a wide 95 % band, printed above.)\n")

    P("## 4. Cylinder-level patterns (n = cylinders)\n")
    for tag, c in R["corr"].items():
        n = len(R["sets"][tag])
        t = c.assign(abs_rho=c.spearman_rho.abs()).sort_values("abs_rho", ascending=False).head(10).drop(columns="abs_rho")
        P(f"**{tag}** (n = {n}; {len(c)} descriptors tested; at p < 0.05 about {0.05 * len(c):.1f} would pass by chance alone, "
          f"{int((c.p_value < 0.05).sum())} did, and after a Bonferroni correction the p needed is < {0.05 / len(c):.4f}; "
          "descriptors of the same feature are near-copies of each other, so the real number of independent tests is smaller, but at least the number of features). "
          "Top 10 by |rank correlation| with gas weight:\n")
        P(md(t, 3, index_name="descriptor") + "\n")
    P("**Does the correlation survive knock-to-knock noise?** Knocks were re-sampled within each cylinder and spot 300 times and the correlation recomputed "
      f"(median and 5-95 % range). This only tests knock noise, not the bigger problem that only {len(D)} cylinders exist:\n")
    P(md(R["boot"], 2, index_name="descriptor") + "\n")
    ctl = R["controls"].assign(a=lambda t: t.rho_gas.abs()).sort_values("a", ascending=False).head(10).drop(columns="a")
    P("**Control check: is the link really about the gas?** The same top descriptors, correlated (rank correlation, all cylinders) with three things: "
      "the gas weight, the **tare** (the empty cylinder's own weight, a property of the steel and not of the gas) and the **clock time** of the recording "
      "(all cylinders were recorded within a few hours, so slow drift in the phone, the room or the hand could mimic a level effect). "
      "A descriptor that follows tare or clock as strongly as it follows gas is not trustworthy as a level signal (`descriptor_controls_tare_clock.csv` has all of them).\n")
    P(md(ctl, 2, index_name="descriptor") + "\n")
    cg = R["controls"]
    P(f"- Correlation of gas weight itself with the clock time: {stats.spearmanr(D.level_pct, D.clock_h)[0]:+.2f}; with tare: {stats.spearmanr(D.level_pct, D.tare_kg)[0]:+.2f} "
      "(if the first is far from 0, drift and level are mixed up; if the second is, tare and level are).\n")
    sp = R["sep"][tag_all]
    if len(sp["light"]) >= 2 and len(sp["heavy"]) >= 2 and sp["gap_pct"] >= 20:
        P(f"**Light vs heavy.** The weights split at a {sp['gap_pct']:.0f} %-point gap into light ({', '.join(sp['light'])}) and heavy ({', '.join(sp['heavy'])}). "
          f"{len(sp['perfect'])} of {sp['n_desc']} descriptors separate the two groups perfectly, but pure chance would give about "
          f"{sp['expected_by_chance']:.1f} (each descriptor has a {sp['p_chance_each'] * 100:.0f} % chance). So 'it separates light from heavy' alone is weak evidence. "
          f"Separating descriptors: {', '.join(sp['perfect']) if sp['perfect'] else 'none'}.\n")
    else:
        P("**Light vs heavy.** Not run: the weights have no gap big enough (largest gap "
          f"{sp['gap_pct']:.0f} points) to form two groups of at least two cylinders, so the check would be meaningless.\n")

    P("## 5. Combined approaches (leave-one-folder-out)\n")
    P("**How it was validated.** For each cylinder in turn: fit on the other cylinders, predict the held-out one. Feature selection, scaling and imputing are done "
      "inside the training cylinders only. Per-knock models predict every selected knock of the held-out cylinder and the predictions are averaged into one number. "
      "The target y is the level in % of a full cylinder = (gross - tare) / 14.2 x 100; errors are in percentage points (10 points = 1.42 kg of gas). Two dumb baselines: always predict the training mean, and the best single descriptor "
      "(chosen inside the training cylinders among all descriptors).\n")
    P("**What each approach assumes:**\n")
    P("- *Cylinder average (absolute)*: the ring pitch or strength of a cylinder tells its level directly. Fails if cylinders differ in shape/steel more than gas level changes the sound.")
    P("- *Profile along the height (relative to the cylinder's own spots)*: a liquid line shows up as a change between spots, whatever the cylinder's own pitch. Fails if knocks are too noisy or the line falls between spots.")
    P("- *Physics baseline (no model selection)*: lower-ring pitch of the cylinder and the spot where the two rings swap strength, each with a plain straight-line fit. Fails if pitch differs by cylinder.")
    P("- *Ridge regression on the top 2-3 descriptors*: a straight-line model that is gentle with few data; fails when the top descriptors chosen from ~50 are chance hits.")
    P("- *k-nearest neighbours / random forest / gradient boosting on single knocks*: look for 'sounds like' matches. With few training cylinders they can mostly memorise the cylinders; shown because they were asked for.")
    P("- *Absolute vs relative features*: relative = each knock's features standardised against its own cylinder's knocks (plus the spot number), which removes pitch differences between cylinders and keeps only the profile.\n")
    for tag in R["sets"]:
        res = R["models"][tag].drop(columns="label_set").sort_values("mae_pct")
        res = res.rename(columns={"mae_pct": "error_pct_points", "mae_kg_equiv": "error_kg_equiv", "spearman_pred_vs_true": "rank_corr_pred_vs_true"})
        P(f"**Results, {tag}** (n = {len(R['sets'][tag])}; sorted by error):\n")
        P(md(res, 2, index_name="approach") + "\n")
        Pm = R["preds"][tag]
        show = ["baseline: always the training mean", "baseline: best single descriptor (chosen in training folds)",
                "physics: lower-ring pitch of the cylinder", "physics: step position of ring difference",
                "ridge on the top 2 descriptors (chosen in training folds)",
                "per-knock random forest, absolute features"]
        tbl = Pm.loc[show].T
        tbl.columns = ["training mean", "best single", "physics: lower ring", "physics: step", "ridge top 2", "random forest"]
        tbl.insert(0, "true level %", D.level_pct.loc[tbl.index])
        dcols = descriptor_columns(D, list(D.index))
        mcols = [c for c in dcols if c.endswith("__mean")]
        pk = pd.DataFrame({"best single, all descriptors": fold_picks(D, R["sets"][tag], dcols),
                           "best single, cylinder averages only": fold_picks(D, R["sets"][tag], mcols)})
        pk.index.name = "held-out cylinder"
        P("Which descriptor the in-fold selection chose when each cylinder was held out (it changes from fold to fold when the signal is weak):\n")
        P(md(pk, index_name="held-out cylinder") + "\n")
        hr = R["single"][tag].get("higher_ring_hz__mean", np.nan)
        P(f"For comparison, a fixed straight line on the higher-ring pitch alone (chosen by me after seeing all the cylinders, so optimistic) "
          f"has a leave-one-folder-out error of {hr:.1f} % of a full cylinder ({hr / 100 * FULL_GAS_KG:.1f} kg) for {tag}.\n")
        P(f"{len(res)} approaches were tried, so the best-looking one is flattered by chance; judge them as a group, and against the "
          "'without' table. Rank correlations of approaches whose error equals the baseline (they simply predict the training mean) are meaningless "
          "(a constant guess is built to anti-correlate when each cylinder is left out).\n")
        P(f"Per-cylinder predictions vs truth, {tag} (kg):\n")
        P(md(tbl, 1, index_name="held-out cylinder") + "\n")
    P("Plots of these predictions: `plots/lofo_predictions_*.png`.\n")

    P("## 6. Plots\n")
    P("- `plots/spectrum_P.N.png`: the spectra of each cylinder with detected rings marked.")
    P("- `plots/profile_<feature>.png`: per-spot average +- spread, one line per cylinder (colour = gas weight).")
    P("- `plots/feature_vs_loudness.png`: each feature against knock loudness (spot averages removed).")
    P("- `plots/across_cylinders_mean_vs_weight.png`, `plots/across_cylinders_contrast_vs_weight.png`: cylinder-level descriptor against gas weight.")
    P("- `plots/pca.png`: PCA of spot averages (absolute and relative to each cylinder) and of cylinder averages.\n")

    interp = out / "interpretation.md"
    P("## 7. Interpretation, concrete rule, limitations, next data\n")
    if interp.exists():
        P(interp.read_text())
        P("\n*(Section 7 is written by hand for the specific exports named in its text. If you rerun with different exports, the numbers above refresh "
          "but this section does not: re-read it against the new tables.)*")
    else:
        P("_No interpretation.md found next to analysis.py._")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    print("wrote REPORT.md")


# ============================================================================= STAGE 4: run everything
def compute_everything():
    args, out, knocks, sel, feats, modes_by, spec_by, zones = stage1()
    weights = knocks.groupby("folder")["gas_kg"].first() / FULL_GAS_KG * 100      # target y: % of a full cylinder
    weights = weights.reindex(feats.folder.unique())
    R = dict(args=args, out=out, knocks=knocks, sel=sel, feats=feats, modes_by=modes_by, spec_by=spec_by,
             zones=zones, weights=weights)

    R["spot_tbl"] = spot_table(feats)
    R["spot_tbl"].to_csv(out / "features_per_spot.csv", index=False)
    R["rf"] = repeat_and_force(feats)
    R["rf"].to_csv(out / "feature_stats_by_folder.csv", index=False)
    R["pooled"] = pooled_force_r(feats)

    extra = knocks[knocks.verdict == "good"].groupby("folder")[["gross_kg", "tare_kg", "clock_h"]].agg(
        {"gross_kg": "first", "tare_kg": "first", "clock_h": "mean"})
    D = folder_descriptors(feats, weights, extra)
    D.to_csv(out / "features_per_folder.csv")
    R["D"] = D

    known = [f for f in D.index if np.isfinite(D.loc[f, "level_pct"])]
    drop = [f for f in args.sensitivity_drop if f in known]
    sets = {"all folders": known}
    if drop:
        sets[f"without {', '.join(drop)}"] = [f for f in known if f not in drop]
    grouped_tag = None
    if args.group:
        grouped_tag = f"{' + '.join(args.group)} held out together"
        sets[grouped_tag] = list(known)
    R["sets"], R["grouped_tag"] = sets, grouped_tag
    R["corr"], R["single"], R["models"], R["preds"] = {}, {}, {}, {}
    for tag, keep in sets.items():
        GROUPS.clear()
        if tag == grouped_tag:
            GROUPS.update({f: tuple(g for g in args.group if g != f) for f in args.group})
        else:
            R["corr"][tag] = cylinder_correlations(D, keep)
        R["single"][tag] = single_descriptor_lofo(D, keep)
        R["models"][tag], R["preds"][tag] = run_all_models(feats, D, keep, tag)
    GROUPS.clear()
    R["controls"] = control_correlations(D, sets["all folders"])
    R["controls"].to_csv(out / "descriptor_controls_tare_clock.csv")
    R["sep"] = {tag: separation_check(D, keep) for tag, keep in sets.items() if tag != grouped_tag}
    top = (R["corr"]["all folders"].assign(a=lambda t: t.spearman_rho.abs()).sort_values("a", ascending=False).index)
    top = [c for c in top if "step" not in c][:6] + ["higher_ring_hz__mean", "lower_ring_hz__mean"]
    R["boot"] = bootstrap_rho(feats, weights, list(dict.fromkeys(top)))
    R["boot"].to_csv(out / "bootstrap_correlations.csv")
    pd.concat(R["models"].values()).to_csv(out / "lofo_results.csv")
    pd.concat({t: p for t, p in R["preds"].items()}).to_csv(out / "lofo_predictions.csv")
    pd.concat({t: c for t, c in R["corr"].items()}).to_csv(out / "descriptor_correlations.csv")

    plot_spectra(out, spec_by, modes_by, feats)
    plot_profiles(out, R["spot_tbl"], weights, list(FEATURES) + list(CHECK_VARS))
    plot_loudness(out, feats, weights, R["pooled"])
    for d in ("mean", "contrast"):
        plot_across(out, D, weights, d)
    plot_pca(out, R["spot_tbl"], D, weights)
    for tag in sets:
        plot_lofo(out, R["preds"][tag], R["models"][tag], D, tag)
    return R


def main():
    R = compute_everything()
    if "write_report" in globals():
        write_report(R)


if __name__ == "__main__":
    main()
