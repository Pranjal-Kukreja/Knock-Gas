#!/usr/bin/env python3
"""Does the WHOLE spectrum (not the average pitch) carry the level? cylinder pool; held-out test cylinders not used."""
import warnings; warnings.filterwarnings("ignore")
import sys; from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.cross_decomposition import PLSRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import analysis as A
POOL = HERE.parent / "features"; OUT = HERE / "spectrum_test"
D = pd.read_csv(POOL / "features_per_folder.csv", index_col=0).sort_values("level_pct"); y = D.level_pct.values.astype(float); n = len(D); names = list(D.index)
sel_all = pd.read_csv(POOL / "selected_knocks.csv"); G = 600; grid = np.exp(np.linspace(np.log(300), np.log(3000), G)); dlog = np.log(10) / G
cache = POOL / "spectra.npz"
if cache.exists():
    z = np.load(cache, allow_pickle=True); S, SP = z["S"], z["SP"]
else:
    S = np.zeros((n, G)); SP = np.zeros((n, 5, G))
    for i, fo in enumerate(names):
        sel = sel_all[sel_all.folder == fo].reset_index(drop=True)
        clips, modes, med, freqs, rel = A.prepare_folder(POOL / "raw" / fo, sel)
        spots = sel.spot.values
        def to_grid(v): 
            k = max(1, int(round(len(freqs) / (G * 1.6)))); v = np.convolve(v, np.ones(k) / k, "same"); return np.interp(grid, freqs, np.clip(v, 0, 40))
        S[i] = to_grid(np.median(rel, axis=0))
        for s in range(5): SP[i, s] = to_grid(np.median(rel[spots == s + 1], axis=0))
        print(fo, flush=True)
    np.savez(cache, S=S, SP=SP)
# ---------------- 1. picture: spectra sorted by level
fig, ax = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw=dict(width_ratios=[2.2, 1]))
im = ax[0].imshow(S, aspect="auto", origin="lower", extent=[0, G, -0.5, n - 0.5], cmap="magma", vmin=0, vmax=40)
ax[0].set_yticks(range(n)); ax[0].set_yticklabels([f"{nm}  {lv:.0f}%" for nm, lv in zip(names, y)], fontsize=7)
tk = [300, 500, 800, 1200, 2000, 3000]; ax[0].set_xticks([np.interp(np.log(t), np.log(grid), range(G)) for t in tk]); ax[0].set_xticklabels(tk); ax[0].set_xlabel("frequency (Hz, log scale)")
ax[0].set_title("Knock spectrum of every cylinder (bright = strong ring), sorted: emptiest at the bottom, fullest at the top"); plt.colorbar(im, ax=ax[0], label="dB above background")
for lab, mk, col in (("below 30 %", y < 30, "tab:blue"), ("30-65 %", (y >= 30) & (y <= 65), "tab:gray"), ("above 65 %", y > 65, "tab:red")):
    m = S[mk].mean(0); ax[1].plot(grid, m, color=col, label=f"{lab} (n={mk.sum()})")
ax[1].set_xscale("log"); ax[1].set_xlim(550, 1400); ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel("average dB above background"); ax[1].legend(); ax[1].set_title("Average spectrum of each group (zoom 550-1400 Hz)")
plt.tight_layout(); plt.savefig(OUT / "S1_spectra_sorted_by_level.png", dpi=110); plt.close()
# ---------------- 2. are cylinders with similar level similar in spectrum?
Z = S - S.mean(1, keepdims=True); Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True); I, J = np.triu_indices(n, 1)
dist_plain = 1 - (Zn @ Zn.T)[I, J]; dy = np.abs(y[I] - y[J])
def aligned_dist(a, b, K=45):
    best = -1
    for k in range(-K, K + 1):
        if k >= 0: x1, x2 = a[k:], b[:G - k]
        else: x1, x2 = a[:G + k], b[-k:]
        c = np.corrcoef(x1, x2)[0, 1]; best = max(best, c)
    return 1 - best
dist_al = np.array([aligned_dist(S[i], S[j]) for i, j in zip(I, J)])
pitch_gap = np.abs(D.higher_ring_hz__mean.values[I] - D.higher_ring_hz__mean.values[J])
rng = np.random.default_rng(1)
def mantel(d, nperm=5000):
    obs = stats.spearmanr(d, dy)[0]; null = []
    for _ in range(nperm):
        p = rng.permutation(n); yy = y[p]; null.append(stats.spearmanr(d, np.abs(yy[I] - yy[J]))[0])
    return obs, float(np.mean(np.array(null) >= obs))
res = {}
for nm, d in (("spectrum curves compared directly", dist_plain), ("spectrum curves after sliding one to best fit", dist_al), ("average pitch of the higher ring (for comparison)", pitch_gap)):
    obs, p = mantel(d)
    twin = dy <= 3; pct = np.mean([np.mean(d < v) for v in d[twin]]) * 100
    ratio = d[twin].mean() / d.mean()
    K_ = twin.sum(); top = np.argsort(d)[:K_]; hit = int(twin[top].sum())
    res[nm] = dict(corr_gap_vs_levelgap=obs, p=p, twin_pairs=int(twin.sum()), twin_to_all_ratio=ratio, twin_mean_percentile=pct, twins_in_most_alike=f"{hit} of {K_} (chance {K_ * twin.mean():.1f})")
R2 = pd.DataFrame(res).T; print(R2.round(2).to_string()); R2.round(3).to_csv(OUT / "spectrum_similarity.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, d, t in zip(ax, (dist_plain, dist_al, pitch_gap), ("curves compared directly", "curves after sliding to best fit", "higher-ring pitch gap (Hz)")):
    a.scatter(dy, d, s=9, alpha=.5, color="tab:gray"); a.scatter(dy[dy <= 3], d[dy <= 3], s=14, color="tab:red", label="twins (gap <= 3 points)")
    a.set_xlabel("difference in gas level between the two cylinders (points)"); a.set_ylabel("how different their spectra are" if d is not pitch_gap else "pitch gap (Hz)"); a.set_title(t, fontsize=10); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "S2_similarity_vs_level_gap.png", dpi=110); plt.close()
# ---------------- 3. models that read the whole curve (leave one cylinder out)
def shift_to(ref, b, K=45):
    """log-frequency shift (in bins, fractional) that best lines b up with ref."""
    cs = []
    for k in range(-K, K + 1):
        x1, x2 = (ref[k:], b[:G - k]) if k >= 0 else (ref[:G + k], b[-k:]); cs.append(np.corrcoef(x1, x2)[0, 1])
    cs = np.array(cs); i = int(np.argmax(cs))
    if 0 < i < len(cs) - 1: d = cs[i - 1] - 2 * cs[i] + cs[i + 1]; i = i + (0.5 * (cs[i - 1] - cs[i + 1]) / d if d != 0 else 0)
    return i - K
def apply_shift(b, k): return np.interp(np.arange(G) + k * -1, np.arange(G), b)    # slide b by k bins (edges held)
def build_ref(Str):
    ref = np.median(Str, 0)
    for _ in range(3):
        sh = [shift_to(ref, b) for b in Str]; ref = np.mean([apply_shift(b, -s) if False else np.interp(np.arange(G) + s, np.arange(G), b) for b, s in zip(Str, sh)], 0)
    return ref
def shift_value(ref, b): return shift_to(ref, b)
band = np.asarray(pd.cut(y, [0, 30, 65, 100], labels=["<30", "30-65", ">65"])); rows, preds = {}, {}
def record(nm, p):
    e = np.abs(p - y); preds[nm] = p; rows[nm] = dict(all=e.mean(), low=e[band == "<30"].mean(), mid=e[band == "30-65"].mean(), high=e[band == ">65"].mean(), spread_of_predictions=p.std())
Hp = D.higher_ring_hz__mean.values.reshape(-1, 1)
record("average pitch (higher ring), straight line", np.array([LinearRegression().fit(np.delete(Hp, i, 0), np.delete(y, i)).predict(Hp[[i]])[0] for i in range(n)]))
p = np.zeros(n); shifts = np.zeros(n)
for i in range(n):
    tr = np.arange(n) != i; ref = build_ref(S[tr]); s_tr = np.array([shift_value(ref, b) for b in S[tr]]); s_i = shift_value(ref, S[i]); shifts[i] = s_i
    p[i] = LinearRegression().fit(s_tr.reshape(-1, 1), y[tr]).predict([[s_i]])[0]
record("slide-to-fit shift of the whole spectrum, straight line", p)
print("correlation of whole-spectrum shift with level (leave-one-out shifts):", round(stats.spearmanr(shifts, y)[0], 2), " with higher-ring pitch:", round(stats.spearmanr(shifts, Hp[:, 0])[0], 2))
def spec_model(mk, X):
    return np.array([np.ravel(mk().fit(X[np.arange(n) != i], y[np.arange(n) != i]).predict(X[[i]]))[0] for i in range(n)])
Xc = S[:, ::5]
record("ridge on the whole curve (120 points)", spec_model(lambda: RidgeCV(alphas=np.logspace(0, 5, 20)), Xc))
for k in (2, 3, 4): record(f"PLS ({k} components) on the whole curve", spec_model(lambda k=k: PLSRegression(k), Xc))
cc = np.zeros(n)
for i in range(n):
    tr = np.arange(n) != i; d = 1 - (Zn[tr] @ Zn[i]); cc[i] = y[tr][np.argsort(d)[:3]].mean()
record("3 cylinders with the most similar curve", cc)
ccs = np.zeros(n)
for i in range(n):
    tr = np.arange(n) != i; ref = S[i]; d = np.array([aligned_dist(ref, b) for b in S[tr]]); ccs[i] = y[tr][np.argsort(d)[:3]].mean()
record("3 cylinders with the most similar curve (after sliding)", ccs)
M = pd.DataFrame(rows).T.round(1); print(M.to_string()); M.to_csv(OUT / "spectrum_models.csv"); pd.DataFrame(preds, index=names).assign(true=y).round(1).to_csv(OUT / "spectrum_loo_predictions.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].scatter(Hp[:, 0], y, c="tab:blue"); ax[0].set_xlabel("average higher-ring pitch (Hz)"); ax[0].set_ylabel("gas level (%)"); ax[0].set_title("average pitch vs level")
ax[1].scatter(shifts, y, c="tab:red"); ax[1].set_xlabel("how far the whole spectrum is slid to fit the others (bins, + = shifted up)"); ax[1].set_ylabel("gas level (%)"); ax[1].set_title("whole-spectrum shift vs level")
plt.tight_layout(); plt.savefig(OUT / "S3_pitch_vs_spectrum_shift.png", dpi=110); plt.close()
