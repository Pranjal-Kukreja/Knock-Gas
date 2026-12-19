#!/usr/bin/env python3
"""Twins on today's cylinder pool: do cylinders with (almost) the same gas level have the same sweep along the height, and the same spectrum?
Twin rule: level gap <= 3 points in the middle band (30-65 %), <= 6 points below 30 % and above 65 % (band of the pair's mean level)."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; POOL = HERE.parent / "features"; OUT = HERE / "twin_profiles"
D = pd.read_csv(POOL / "features_per_folder.csv", index_col=0).sort_values("level_pct"); names = list(D.index); y = D.level_pct.values.astype(float); n = len(D)
SPOT = pd.read_csv(POOL / "features_per_spot.csv"); KX = pd.read_csv(POOL / "extra_knock_features.csv")
KXs = KX.groupby(["folder", "spot"]).mean(numeric_only=True).drop(columns=["id"]).reset_index()
main5 = {"lower_ring_hz_mean": "lower ring pitch", "higher_ring_hz_mean": "higher ring pitch", "lower_ring_fade_db_s_mean": "lower ring fade",
         "higher_ring_fade_db_s_mean": "higher ring fade", "ring_diff_db_mean": "higher-minus-lower ring strength"}
old_cols = [c for c in SPOT.columns if c.endswith("_mean") and c not in ("peak_dbfs_mean", "snr_db_mean")]
new_cols = [c for c in KXs.columns if c not in ("folder", "spot")]
def prof(df, col): return df.pivot(index="folder", columns="spot", values=col).loc[names].values          # (cylinders, spots)
PROF = {c: prof(SPOT, c) for c in old_cols}; PROF.update({c: prof(KXs, c) for c in new_cols})
def leftover(P):
    sd = P.std(1, keepdims=True); Z = (P - P.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1); return Z - Z.mean(0)          # own z-profile minus the others' common profile
I, J = np.triu_indices(n, 1)
def twin_mask(yy, W=6.0):
    dy = np.abs(yy[I] - yy[J]); m = (yy[I] + yy[J]) / 2; return dy <= np.where((m < 30) | (m > 65), W, 3.0)
tw = twin_mask(y); print("twin pairs:", int(tw.sum()), "of", len(I))
def pair_dist(L): return np.sqrt(((L[I] - L[J]) ** 2).mean(1))
rng = np.random.default_rng(4); NP = 2000; perms = [rng.permutation(n) for _ in range(NP)]; twins_perm = [twin_mask(y[p]) for p in perms]
rows = {}
for c, P in PROF.items():
    if np.isnan(P).any() or (P.std(1) == 0).all(): continue
    d = pair_dist(leftover(P)); obs = d[tw].mean() / d.mean()
    null = np.array([d[t].mean() / d.mean() for t in twins_perm]); rows[c] = dict(twin_ratio=obs, p=float(np.mean(null <= obs)), pct_rank=float(np.mean([np.mean(d < v) for v in d[tw]]) * 100))
R = pd.DataFrame(rows).T.sort_values("twin_ratio")
comb = sum(pair_dist(leftover(PROF[c])) ** 2 for c in main5) ** .5; obs = comb[tw].mean() / comb.mean(); null = np.array([comb[t].mean() / comb.mean() for t in twins_perm])
print(f"\nSHAPE ALONG THE HEIGHT, the 5 features of your picture together: twin ratio {obs:.2f} (1 = twins look no more alike than random pairs), p = {np.mean(null <= obs):.3f}")
print(f"all {len(R)} per-spot features, most twin-like first (shape only):"); print(R.head(10).round(3).to_string()); print(f"by chance, p<0.05 for about {0.05 * len(R):.1f} features; observed {int((R.p < 0.05).sum())}, p<0.01: {int((R.p < 0.01).sum())}")
R.round(3).to_csv(OUT / "twin_profile_scan.csv")
# --- figure 1: the tightest twin pairs, like the picture
gap = np.abs(y[I] - y[J]); order = np.argsort(gap); pairs, used = [], set()
for k in order:
    a, b = I[k], J[k]
    if tw[k] and a not in used and b not in used: pairs.append((a, b)); used |= {a, b}
    if len(pairs) == 4: break
fig, ax = plt.subplots(len(pairs), 5, figsize=(19, 3.6 * len(pairs)))
for r, (a, b) in enumerate(pairs):
    for c_, (col, ttl) in enumerate(main5.items()):
        L = leftover(PROF[col]); a_ = ax[r, c_]
        for i in range(n):
            if i not in (a, b): a_.plot(range(1, 6), L[i], color="0.75", lw=.7)
        a_.plot(range(1, 6), L[a], color="tab:red", lw=2.6, marker="o", label=f"{names[a]} ({y[a]:.1f} %)"); a_.plot(range(1, 6), L[b], color="tab:blue", lw=2.6, marker="o", label=f"{names[b]} ({y[b]:.1f} %)")
        a_.axhline(0, color="k", lw=.4); a_.set_xticks(range(1, 6))
        if r == 0: a_.set_title(ttl, fontsize=10)
        if c_ == 0: a_.set_ylabel("leftover shape (z)"); a_.legend(fontsize=8, loc="lower left")
        if r == len(pairs) - 1: a_.set_xlabel("spot (1 = bottom)")
fig.suptitle("Twin pairs (almost the same gas level), shape along the height after removing the shared shape. Thick lines = the twins; grey = the other 24 cylinders. If level mattered, red and blue would lie on top of each other.", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, .96]); plt.savefig(OUT / "T1_twin_profiles.png", dpi=95); plt.close()
# --- figure 2: spectra of the twins
z = np.load(HERE.parent / "features" / "spectra.npz", allow_pickle=True); S, SP = z["S"], z["SP"]; G = S.shape[1]; grid = np.exp(np.linspace(np.log(300), np.log(3000), G))
Zc = S - S.mean(1, keepdims=True); Zn = Zc / np.linalg.norm(Zc, axis=1, keepdims=True); dS = 1 - (Zn @ Zn.T)[I, J]
def aligned(a, b, K=45):
    best = -1
    for k in range(-K, K + 1):
        x1, x2 = (a[k:], b[:G - k]) if k >= 0 else (a[:G + k], b[-k:]); best = max(best, np.corrcoef(x1, x2)[0, 1])
    return 1 - best
tw_idx = np.where(tw)[0]; dA = np.array([aligned(S[I[k]], S[J[k]]) for k in tw_idx]); allA = np.array([aligned(S[i], S[j]) for i, j in zip(I, J)])
rank = [float(np.mean(allA < v) * 100) for v in dA]
T = pd.DataFrame({"cylinder A": [names[I[k]] for k in tw_idx], "cylinder B": [names[J[k]] for k in tw_idx], "level A": y[I[tw_idx]].round(1), "level B": y[J[tw_idx]].round(1),
                  "spectrum difference (aligned)": dA.round(3), "more alike than this % of all pairs": np.round(100 - np.array(rank), 0)}).sort_values("spectrum difference (aligned)")
T.to_csv(OUT / "twin_pairs_spectrum.csv", index=False); print("\ntwin pairs ranked by how alike their whole spectrum is (best first):"); print(T.head(6).to_string(index=False)); print("... worst:"); print(T.tail(3).to_string(index=False))
print("median 'more alike than %' over twin pairs:", T["more alike than this % of all pairs"].median(), "(50 = no better than random pairs)")
sel = [(a, b) for a, b in pairs]; fig, ax = plt.subplots(len(sel), 2, figsize=(15, 3.2 * len(sel)))
m = (grid >= 550) & (grid <= 1400)
for r, (a, b) in enumerate(sel):
    ax[r, 0].plot(grid[m], S[a][m], color="tab:red", label=f"{names[a]} {y[a]:.1f} %"); ax[r, 0].plot(grid[m], S[b][m], color="tab:blue", label=f"{names[b]} {y[b]:.1f} %"); ax[r, 0].legend(fontsize=8); ax[r, 0].set_ylabel("dB above floor")
    ax[r, 1].plot(grid[m], S[a][m] - S.mean(0)[m], color="tab:red"); ax[r, 1].plot(grid[m], S[b][m] - S.mean(0)[m], color="tab:blue"); ax[r, 1].axhline(0, color="k", lw=.4); ax[r, 1].set_title("same, minus the average spectrum of all cylinders", fontsize=9)
ax[-1, 0].set_xlabel("frequency (Hz)"); ax[-1, 1].set_xlabel("frequency (Hz)"); ax[0, 0].set_title("Whole-cylinder spectrum of the twins (550-1400 Hz, the main rings)", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "T2_twin_spectra.png", dpi=95); plt.close()
fig, ax = plt.subplots(2, 5, figsize=(19, 5.6)); mm = (grid >= 600) & (grid <= 1250)
for r, (a, b) in enumerate(sel[:2]):
    for s in range(5):
        ax[r, s].plot(grid[mm], SP[a, s][mm], color="tab:red", label=names[a]); ax[r, s].plot(grid[mm], SP[b, s][mm], color="tab:blue", label=names[b]); ax[r, s].set_title(f"{names[a]} vs {names[b]}, spot {s + 1}", fontsize=9)
ax[0, 0].legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT / "T3_twin_spectra_by_spot.png", dpi=95); plt.close()
print("pairs plotted:", [(names[a], names[b], round(abs(y[a] - y[b]), 2)) for a, b in pairs])
