import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, RidgeCV
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; OUT = HERE / "spectrum_test"
D = pd.read_csv(HERE.parent / "features/features_per_folder.csv", index_col=0).sort_values("level_pct"); y = D.level_pct.values; n = len(D)
z = np.load(HERE.parent / "features" / "spectra.npz", allow_pickle=True); S = z["S"]; G = S.shape[1]; grid = np.exp(np.linspace(np.log(300), np.log(3000), G))
H = D.higher_ring_hz__mean.values.reshape(-1, 1); band = np.asarray(pd.cut(y, [0, 30, 65, 100], labels=["<30", "30-65", ">65"]))
def ridge_loo(X): return np.array([RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X[np.arange(n) != i], y[np.arange(n) != i]).predict(X[[i]])[0] for i in range(n)])
def rep(p): e = np.abs(p - y); return dict(all=e.mean(), low=e[band == "<30"].mean(), mid=e[band == "30-65"].mean(), high=e[band == ">65"].mean())
rows = {}
def fr(a, b): return (grid >= a) & (grid <= b)
for nm, mk, step in (("300-3000 Hz, 120 points", fr(300, 3000), 5), ("300-3000 Hz, 60 points", fr(300, 3000), 10), ("300-3000 Hz, 300 points", fr(300, 3000), 2),
                     ("only 550-1400 Hz (main rings)", fr(550, 1400), 2), ("only 550-1400 Hz, coarse", fr(550, 1400), 4), ("only 600-1250 Hz", fr(600, 1250), 2),
                     ("only 1400-3000 Hz (upper rings)", fr(1400, 3000), 4), ("only 300-450 Hz (the glow)", fr(300, 450), 1), ("500-3000 Hz (no glow)", fr(500, 3000), 5)):
    X = S[:, mk][:, ::step]; rows["ridge, " + nm] = rep(ridge_loo(X))
Xp = np.hstack([S[:, fr(500, 3000)][:, ::5], (H - H.mean()) / H.std() * 5])
rows["ridge, 500-3000 Hz curve + average pitch"] = rep(ridge_loo(Xp))
rows["average pitch line (reference)"] = rep(np.array([LinearRegression().fit(np.delete(H, i, 0), np.delete(y, i)).predict(H[[i]])[0] for i in range(n)]))
T = pd.DataFrame(rows).T.round(1); print(T.to_string()); T.to_csv(OUT / "spectrum_robustness.csv")
# 300 random splits, 4 test cylinders, same splits for both
X = S[:, fr(300, 3000)][:, ::5]; X2 = S[:, fr(500, 3000)][:, ::5]; X3 = S[:, fr(550, 1400)][:, ::2]; e = {k: [] for k in ("curve 300-3000", "curve 500-3000", "curve 550-1400", "pitch line", "average")}
for s in range(300):
    perm = np.random.default_rng(1000 + s).permutation(n); te, tr = perm[:4], perm[4:]
    for k, XX in (("curve 300-3000", X), ("curve 500-3000", X2), ("curve 550-1400", X3)): e[k].append(np.abs(RidgeCV(alphas=np.logspace(0, 5, 20)).fit(XX[tr], y[tr]).predict(XX[te]) - y[te]).mean())
    e["pitch line"].append(np.abs(LinearRegression().fit(H[tr], y[tr]).predict(H[te]) - y[te]).mean()); e["average"].append(np.abs(y[tr].mean() - y[te]).mean())
print("\n300 random splits (4 test cylinders each), typical error: median (middle half)")
for k, v in e.items(): v = np.array(v); print(f"  {k:16s} {np.median(v):.1f} ({np.percentile(v, 25):.1f}-{np.percentile(v, 75):.1f}); better than pitch line in {np.mean(v < np.array(e['pitch line'])) * 100:.0f} % of splits")
# which frequencies does the curve model use?  coefficients on all cylinders + glow check
mk = fr(300, 3000); Xf = S[:, mk][:, ::5]; gf = grid[mk][::5]; m = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(Xf, y); print("\nchosen ridge strength", m.alpha_)
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(gf, m.coef_, color="k"); ax[0].axhline(0, color="gray", lw=.5); ax[0].set_ylabel("weight in the model\n(+ = more level)"); ax[0].set_title("Which parts of the spectrum the whole-curve model uses")
ax[1].plot(grid, S.mean(0), color="tab:gray"); ax[1].set_ylabel("average spectrum (dB)"); ax[1].set_xscale("log"); ax[1].set_xlabel("frequency (Hz)")
for a in ax: a.axvspan(300, 450, color="tab:orange", alpha=.15)
plt.tight_layout(); plt.savefig(OUT / "S4_curve_model_weights.png", dpi=110)
band_w = {nm: np.abs(m.coef_[(gf >= a) & (gf < b)]).sum() / np.abs(m.coef_).sum() for nm, a, b in (("300-450 (the glow)", 300, 450), ("450-700", 450, 700), ("700-1400 (main rings)", 700, 1400), ("1400-3000", 1400, 3000))}
print("share of the model's total weight by region:", {k: f"{v * 100:.0f} %" for k, v in band_w.items()}, "(share of the axis in log-frequency: 300-450 15%, 450-700 19%, 700-1400 30%, 1400-3000 36%)")
# is the glow tied to tare/clock/level?
glow = S[:, fr(300, 450)].mean(1); tare = D.index.map(pd.read_csv(HERE.parent / "features/features_per_folder.csv", index_col=0).get("tare_kg", pd.Series(dtype=float))) if "tare_kg" in pd.read_csv(HERE.parent / "features/features_per_folder.csv", index_col=0) else None
print("glow vs level, spearman:", round(stats.spearmanr(glow, y)[0], 2), " cylinders with strong glow (>3 dB):", int((glow > 3).sum()), "levels:", np.sort(y[glow > 3]).round(0))
