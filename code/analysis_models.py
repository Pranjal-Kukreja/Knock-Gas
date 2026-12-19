#!/usr/bin/env python3
"""Wide model search on the cylinder pool. Every score is leave-one-CYLINDER-out (all 15 knocks of the held-out cylinder are unseen).
Hyper-parameters are fixed in advance (no tuning on the held-out cylinder). Held-out test cylinders are NOT used."""
import warnings; warnings.filterwarnings("ignore")
import sys; from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet, LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE.parent / "features" / "features_per_folder.csv", index_col=0); y = D.level_pct.values.astype(float); n = len(D)
K = pd.read_csv(HERE.parent / "features" / "features_per_knock.csv").set_index("folder").loc[D.index].reset_index()
HI, LO = "higher_ring_hz__mean", "lower_ring_hz__mean"
desc = [c for c in D.columns if "__" in c and not c.endswith("_kind") and D[c].dtype != object and D[c].notna().all() and D[c].nunique() > 1]
shape = [c for c in K.columns if c.startswith("shape_")]
S = K.groupby("folder")[shape].mean().loc[D.index]; S.columns = ["band_" + c[6:] for c in shape]        # average whole-spectrum shape per cylinder
D = D.join(S); band_cols = list(S.columns)
# per-knock feature set (no labels): the per-knock descriptors + spectrum shape
kcols = ["strongest_peak_hz", "lower_ring_hz", "lower_ring_db", "higher_ring_hz", "higher_ring_db", "ring_diff_db", "band_ratio_db",
         "lower_ring_fade_db_s", "higher_ring_fade_db_s", "centroid_hz", "ring_ms"] + shape
K = K.dropna(subset=kcols).reset_index(drop=True)
sc = lambda m: make_pipeline(StandardScaler(), m)
gp = lambda: make_pipeline(StandardScaler(), GaussianProcessRegressor(C(1.0) * RBF(1.0) + WhiteKernel(0.5), normalize_y=True, n_restarts_optimizer=2, random_state=0))
CYL = {   # name: (columns, model factory)
 "mean (baseline)": ([HI], lambda: make_pipeline(StandardScaler(), Ridge(1e9))),
 "line, higher pitch": ([HI], LinearRegression),
 "curve (degree 2), higher pitch": ([HI], lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), LinearRegression())),
 "Gaussian process, higher pitch": ([HI], gp),
 "SVR (curved), both pitches": ([HI, LO], lambda: sc(SVR(C=60, epsilon=2, gamma=0.3))),
 "Gaussian process, both pitches": ([HI, LO], gp),
 "random forest, both pitches": ([HI, LO], lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0)),
 "ridge, 11 averages": ([c for c in desc if c.endswith("__mean")], lambda: sc(Ridge(10))),
 "ridge, all ~50 descriptors": (desc, lambda: sc(Ridge(30))),
 "elastic net, all ~50 descriptors": (desc, lambda: sc(ElasticNet(0.5, l1_ratio=0.5, max_iter=20000))),
 "PLS 2 components, all ~50": (desc, lambda: sc(PLSRegression(2))),
 "ridge, whole spectrum (20 bands)": (band_cols, lambda: sc(Ridge(30))),
 "PLS 2 components, whole spectrum": (band_cols, lambda: sc(PLSRegression(2))),
 "ridge, pitches + spectrum": ([HI, LO] + band_cols, lambda: sc(Ridge(30))),
 "random forest, all ~50": (desc, lambda: RandomForestRegressor(300, min_samples_leaf=2, max_features=0.33, random_state=0)),
 "extra trees, all ~50": (desc, lambda: ExtraTreesRegressor(300, min_samples_leaf=2, max_features=0.33, random_state=0)),
 "gradient boosting, all ~50": (desc, lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.7, random_state=0)),
 "3 nearest cylinders, both pitches": ([HI, LO], lambda: sc(KNeighborsRegressor(3))),
}
KNOCK = {  # trained on single knocks (grouped by cylinder), cylinder prediction = median over its knocks
 "knocks: line on higher pitch": (["higher_ring_hz"], LinearRegression),
 "knocks: random forest, per-knock features": (kcols, lambda: RandomForestRegressor(300, min_samples_leaf=5, max_features=0.33, random_state=0, n_jobs=-1)),
 "knocks: gradient boosting, per-knock features": (kcols, lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.7, random_state=0)),
 "knocks: ridge, per-knock features": (kcols, lambda: sc(Ridge(100))),
 "knocks: SVR, per-knock features": (kcols, lambda: sc(SVR(C=60, epsilon=2, gamma="scale"))),
}
band = pd.cut(y, [0, 30, 65, 100], labels=["<30", "30-65", ">65"]); rows, preds = {}, {}
def record(name, p):
    p = np.asarray(p, float).ravel(); e = np.abs(p - y); preds[name] = p
    rows[name] = dict(error_all=e.mean(), low=e[band == "<30"].mean(), mid=e[band == "30-65"].mean(), high=e[band == ">65"].mean(),
                      rank_corr=pd.Series(p).corr(pd.Series(y), method="spearman"), spread_of_predictions=p.std())
for name, (cols, mk) in CYL.items():
    p = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i; p[i] = np.ravel(mk().fit(D.loc[tr, cols].values, y[tr]).predict(D.loc[~tr, cols].values))[0]
    record(name, p); print(f"{name:48s} {rows[name]['error_all']:.1f}", flush=True)
for name, (cols, mk) in KNOCK.items():
    p = np.zeros(n); yk = K.folder.map(dict(zip(D.index, y))).values
    for i, f in enumerate(D.index):
        tr = (K.folder != f).values; m = mk().fit(K.loc[tr, cols].values, yk[tr]); p[i] = np.median(m.predict(K.loc[~tr, cols].values))
    record(name, p); print(f"{name:48s} {rows[name]['error_all']:.1f}", flush=True)
R = pd.DataFrame(rows).T.sort_values("error_all"); R.round(2).to_csv(HERE / "models_results.csv"); pd.DataFrame(preds, index=D.index).assign(true=y).round(1).to_csv(HERE / "models_loo_predictions.csv")
print(); print(R.round(1).to_string())
# multinomial (classification into 3 bands)
yb = np.asarray(band.astype(str)); acc = {}
for name, cols in (("multinomial logistic, both pitches", [HI, LO]), ("multinomial logistic, ~50 descriptors", desc), ("multinomial logistic, whole spectrum", band_cols)):
    ok = 0; 
    for i in range(n):
        tr = np.arange(n) != i; m = sc(LogisticRegression(C=0.3, max_iter=5000)).fit(D.loc[tr, cols].values, yb[tr]); ok += m.predict(D.loc[~tr, cols].values)[0] == yb[i]
    acc[name] = ok / n
print("\nthree-band classification, leave-one-out accuracy (always saying '30-65' would give %.0f %%):" % (100 * (yb == "30-65").mean()))
for k, v in acc.items(): print(f"  {k}: {100 * v:.0f} %")
