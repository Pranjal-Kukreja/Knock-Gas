import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import RidgeCV, LinearRegression
HERE = Path(".").resolve()
D = pd.read_csv(Path(__file__).resolve().parent.parent / "features" / "features_per_folder.csv", index_col=0).sort_values("level_pct"); y = D.level_pct.values.astype(float); n = len(D); H = D.higher_ring_hz__mean.values.reshape(-1, 1)
S = np.load(Path(__file__).resolve().parent.parent / "features" / "spectra.npz", allow_pickle=True)["S"]; G = S.shape[1]; grid = np.exp(np.linspace(np.log(300), np.log(3000), G)); lo, hi = np.searchsorted(grid, 549), np.searchsorted(grid, 1401)
band = np.asarray(pd.cut(y, [0, 30, 65, 100], labels=["<30", "30-65", ">65"]))
def pool(X, w): k = X.shape[-1] // w; return X[..., :k * w].reshape(*X.shape[:-1], k, w).mean(-1)
CFG = {(rn, w): pool(S[:, a:b], w) for rn, (a, b) in {"main 550-1400": (lo, hi), "all 300-3000": (0, G)}.items() for w in (3, 5, 10)}
rid = lambda: RidgeCV(alphas=np.logspace(0, 5, 20))
def inner_best(tr):
    best = None; idx = np.where(tr)[0]
    for k, X in CFG.items():
        e = np.mean([abs(rid().fit(X[np.delete(idx, j)], y[np.delete(idx, j)]).predict(X[[idx[j]]])[0] - y[idx[j]]) for j in range(len(idx))])
        if best is None or e < best[0]: best = (e, k)
    return best[1]
p = np.zeros(n); ch = []
for i in range(n):
    tr = np.arange(n) != i; k = inner_best(tr); ch.append(str(k)); p[i] = rid().fit(CFG[k][tr], y[tr]).predict(CFG[k][[i]])[0]
e = np.abs(p - y); print("NESTED leave-one-out: all %.1f low %.1f mid %.1f high %.1f" % (e.mean(), e[band == "<30"].mean(), e[band == "30-65"].mean(), e[band == ">65"].mean()), pd.Series(ch).value_counts().to_dict())
pe = np.array([abs(LinearRegression().fit(np.delete(H, i, 0), np.delete(y, i)).predict(H[[i]])[0] - y[i]) for i in range(n)]); print("pitch line leave-one-out: %.1f" % pe.mean())
res = {k: [] for k in ("main w3", "main w5", "main w10", "all w5", "pitch line")}
for s in range(300):
    perm = np.random.default_rng(1000 + s).permutation(n); te, tr = perm[:4], perm[4:]
    for nm, key in (("main w3", ("main 550-1400", 3)), ("main w5", ("main 550-1400", 5)), ("main w10", ("main 550-1400", 10)), ("all w5", ("all 300-3000", 5))):
        X = CFG[key]; res[nm].append(np.abs(rid().fit(X[tr], y[tr]).predict(X[te]) - y[te]).mean())
    res["pitch line"].append(np.abs(LinearRegression().fit(H[tr], y[tr]).predict(H[te]) - y[te]).mean())
pl = np.array(res["pitch line"]); print("300 random splits:")
for k, v in res.items(): v = np.array(v); print(f"  {k:11s} {np.median(v):.1f} ({np.percentile(v, 25):.1f}-{np.percentile(v, 75):.1f}) better than pitch line in {np.mean(v < pl) * 100:.0f} %")
