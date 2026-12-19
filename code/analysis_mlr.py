#!/usr/bin/env python3
"""Multiple linear regression (ordinary least squares, several inputs) on the cylinder pool.
Compared by (a) leave-one-cylinder-out and (b) 300 random splits (4 test cylinders each). Input choice is redone inside each training set.
Held-out test cylinders are not used here."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE.parent / "features" / "features_per_folder.csv", index_col=0); y = D.level_pct.values.astype(float)
HI, LO = "higher_ring_hz__mean", "lower_ring_hz__mean"
cols = [c for c in D.columns if "__" in c and not c.endswith("_kind") and D[c].dtype != object and D[c].notna().all() and D[c].nunique() > 1]
means = [c for c in cols if c.endswith("__mean")]

def ols(sel): return lambda Dtr, ytr, Dte: LinearRegression().fit(Dtr[sel], ytr).predict(Dte[sel])
def topcorr(m):
    def f(Dtr, ytr, Dte):
        r = pd.Series({c: abs(np.corrcoef(Dtr[c], ytr)[0, 1]) for c in cols}).sort_values(ascending=False); s = list(r.index[:m])
        return LinearRegression().fit(Dtr[s], ytr).predict(Dte[s]); 
    return f
def forward(m, pool):
    def f(Dtr, ytr, Dte):
        s = []
        for _ in range(m):
            best = min((c for c in pool if c not in s), key=lambda c: ((LinearRegression().fit(Dtr[s + [c]], ytr).predict(Dtr[s + [c]]) - ytr) ** 2).sum())
            s.append(best)
        return LinearRegression().fit(Dtr[s], ytr).predict(Dte[s])
    return f
def ridge_all(Dtr, ytr, Dte):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))).fit(Dtr[cols], ytr).predict(Dte[cols])
MODELS = {"guess the average": lambda Dtr, ytr, Dte: np.full(len(Dte), ytr.mean()),
          "1 input: higher pitch": ols([HI]),
          "2 inputs: both pitches": ols([HI, LO]),
          "3 inputs: both pitches + ring loudness gap": ols([HI, LO, "ring_diff_db__mean"]),
          "4 inputs: both pitches + both fade rates": ols([HI, LO, "lower_ring_fade_db_s__mean", "higher_ring_fade_db_s__mean"]),
          "all 11 per-cylinder averages (least squares)": ols(means),
          "2 inputs picked in-fold (correlation)": topcorr(2),
          "3 inputs picked in-fold (correlation)": topcorr(3),
          "2 inputs picked in-fold (step-wise, from averages)": forward(2, means),
          "3 inputs picked in-fold (step-wise, from averages)": forward(3, means),
          "all ~50 descriptors, ridge (shrunk)": ridge_all}
n = len(D)
loo = {m: np.zeros(n) for m in MODELS}
for i in range(n):
    tr = np.arange(n) != i
    for m, fn in MODELS.items(): loo[m][i] = fn(D[tr], y[tr], D[~tr])[0]
rows = {m: dict(LOO_error=np.mean(np.abs(loo[m] - y))) for m in MODELS}
S = 300; errs = {m: [] for m in MODELS}
for s in range(S):
    perm = np.random.default_rng(1000 + s).permutation(n); te, tr = perm[:4], perm[4:]
    for m, fn in MODELS.items(): errs[m].append(np.mean(np.abs(fn(D.iloc[tr], y[tr], D.iloc[te]) - y[te])))
for m in MODELS:
    e = np.array(errs[m]); rows[m].update(split_median=np.median(e), split_q25=np.percentile(e, 25), split_q75=np.percentile(e, 75), split_worst=e.max())
R = pd.DataFrame(rows).T.round(1); R.to_csv(HERE / "mlr_results.csv"); print(R.to_string())
# coefficients of the 2- and 3-input models fitted on all cylinders
for nm, sel in (("both pitches", [HI, LO]), ("+ loudness gap", [HI, LO, "ring_diff_db__mean"])):
    X = D[sel]; lr = LinearRegression().fit(X, y); print(nm, dict(zip(sel, lr.coef_.round(3))), "intercept", round(lr.intercept_, 1), "R2", round(lr.score(X, y), 2))
print("corr(higher,lower pitch)", round(np.corrcoef(D[HI], D[LO])[0, 1], 2))
