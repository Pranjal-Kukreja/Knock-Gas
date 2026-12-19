#!/usr/bin/env python3
"""All extra features, tested against level, against what the pitch line leaves unexplained, in nested leave-one-cylinder-out models,
and separately at the ends (<30 % and >65 %). Held-out test cylinders are not used."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent; POOL = HERE.parent / "features"
D = pd.read_csv(POOL / "features_per_folder.csv", index_col=0); y = D.level_pct.values.astype(float); n = len(D)
M = pd.read_csv(POOL / "main_rings.csv").set_index("folder").loc[D.index]
R = pd.read_csv(POOL / "extra_ring_table.csv"); K = pd.read_csv(POOL / "extra_knock_features.csv")
HI, LO = "higher_ring_hz__mean", "lower_ring_hz__mean"
# ---------- 1. build the new cylinder-level features
rows = {}
WIN = {"w1.6-1.85": (1.6, 1.85), "w1.85-2.05": (1.85, 2.05), "w2.05-2.3": (2.05, 2.3), "w2.3-2.6": (2.3, 2.6), "w2.6-3.0": (2.6, 3.0)}
for fo in D.index:
    r = R[R.folder == fo].sort_values("hz"); lo, hi = M.loc[fo, "lower_hz"], M.loc[fo, "higher_hz"]; f = {}
    rl = r.loc[(r.hz - lo).abs().idxmin()]; rh = r.loc[(r.hz - hi).abs().idxmin()]
    f["ratio_hi_lo"] = hi / lo; f["diff_hi_lo_hz"] = hi - lo
    for nm, rr in (("lo", rl), ("hi", rh)):
        f[f"{nm}_width_hz"] = rr.width_hz; f[f"{nm}_Q"] = rr.hz / rr.width_hz; f[f"{nm}_fade_all"] = rr.fade_db_s; f[f"{nm}_fade_sd"] = rr.fade_sd
        f[f"{nm}_has_split"] = float(np.isfinite(rr.neighbour_sep_hz)); f[f"{nm}_split_sep_hz"] = abs(rr.neighbour_sep_hz) if np.isfinite(rr.neighbour_sep_hz) else 80.0
        f[f"{nm}_split_strength_db"] = max(0.0, 12 - rr.neighbour_below_db) if np.isfinite(rr.neighbour_below_db) else 0.0
    f["n_rings"] = len(r); f["n_rings_above_hi"] = int((r.hz > hi + 30).sum())
    f["median_gap_hz"] = np.median(np.diff(r.hz.values)); f["mean_log_ratio_all"] = np.mean(np.log(r.hz.values / lo))
    top = r.sort_values("median_db", ascending=False)
    f["top3_mean_hz"] = top.hz.head(3).mean(); f["top5_mean_hz"] = top.hz.head(5).mean()
    f["top5_mean_ratio"] = (top.hz.head(5) / lo).mean()
    f["all_rings_mean_db"] = r.median_db.mean(); f["all_rings_mean_fade"] = r.fade_db_s.mean(); f["all_rings_mean_width"] = r.width_hz.mean()
    for wn, (a, b) in WIN.items():
        w = r[(r.hz / lo >= a) & (r.hz / lo < b)]
        if len(w):
            s = w.loc[w.median_db.idxmax()]; f[f"{wn}_ratio"] = s.hz / lo; f[f"{wn}_db"] = s.median_db; f[f"{wn}_fade"] = s.fade_db_s; f[f"{wn}_width"] = s.width_hz
            f[f"{wn}_hz"] = s.hz
    rows[fo] = f
E1 = pd.DataFrame(rows).T
Ks = K.groupby(["folder", "spot"]).mean(numeric_only=True).drop(columns=["id"])
tcols = [c for c in K.columns if c not in ("folder", "spot", "id")]
for c in tcols:
    g = Ks[c].unstack("spot"); E1[c + "__mean"] = g.mean(1).loc[D.index]
    if not c.startswith("mfcc"):
        E1[c + "__slope"] = g.apply(lambda s: np.polyfit(s.index.values, s.values, 1)[0], axis=1).loc[D.index]
        E1[c + "__range"] = (g.max(1) - g.min(1)).loc[D.index]
E1 = E1.astype(float); present = E1.notna().sum()
E1 = E1.loc[:, present >= 20]; print("new features kept (present in >=20 cylinders):", E1.shape[1], "of", len(present))
E1.to_csv(POOL / "extra_features_per_cylinder.csv")
old = [c for c in D.columns if "__" in c and not c.endswith("_kind") and D[c].dtype != object and D[c].notna().all() and D[c].nunique() > 1]
new = list(E1.columns); A_ = D[old].join(E1)
# ---------- 2. each new feature vs level and vs what the pitch line leaves over
loo_res = np.array([y[i] - LinearRegression().fit(D.drop(D.index[i])[[HI]], np.delete(y, i)).predict(D.iloc[[i]][[HI]])[0] for i in range(n)])
def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b); return stats.spearmanr(a[m], b[m]) if m.sum() > 8 else (np.nan, np.nan)
T = pd.DataFrame({c: dict(corr_level=sp(E1[c].values, y)[0], p_level=sp(E1[c].values, y)[1], corr_pitch=sp(E1[c].values, D[HI].values)[0],
                          corr_leftover=sp(E1[c].values, loo_res)[0], p_leftover=sp(E1[c].values, loo_res)[1], n=int(E1[c].notna().sum())) for c in new}).T
T["q_leftover(BH)"] = np.nan; ok = T.p_leftover.notna(); pv = T.loc[ok, "p_leftover"]; o = pv.argsort(); rk = np.empty(len(pv)); rk[o.values] = np.arange(1, len(pv) + 1)
T.loc[ok, "q_leftover(BH)"] = np.minimum(1, pv * len(pv) / rk)
T.sort_values("p_leftover").round(3).to_csv(HERE / "more_feature_scan.csv")
pd.set_option("display.width", 220)
print("\n== new features most related to LEVEL (spearman):\n", T.reindex(T.corr_level.abs().sort_values(ascending=False).index).head(8)[["corr_level", "p_level", "corr_pitch", "n"]].round(2).to_string())
print("\n== new features most related to what the PITCH LINE LEAVES OVER (leave-one-out residual):\n", T.sort_values("p_leftover").head(8)[["corr_leftover", "p_leftover", "q_leftover(BH)", "corr_level", "corr_pitch", "n"]].round(3).to_string())
print("expected p<0.05 by chance among", len(new), "features:", round(0.05 * len(new), 1), "; observed:", int((T.p_leftover < 0.05).sum()))
# ---------- 3. nested leave-one-out models
band = pd.cut(y, [0, 30, 65, 100], labels=["<30", "30-65", ">65"]); mask = np.asarray(band)
def impute(Dtr, Dte, cols): med = Dtr[cols].median(); return Dtr[cols].fillna(med), Dte[cols].fillna(med)
def pitch_plus(k, pool):
    def fn(Dtr, ytr, Dte):
        res = ytr - LinearRegression().fit(Dtr[[HI]], ytr).predict(Dtr[[HI]]); a, b = impute(Dtr, Dte, pool)
        sc = pd.Series({c: abs(stats.spearmanr(a[c], res)[0]) if a[c].nunique() > 2 else 0 for c in pool}).sort_values(ascending=False); s = list(sc.index[:k])
        X1 = pd.concat([Dtr[[HI]], a[s]], axis=1); X2 = pd.concat([Dte[[HI]], b[s]], axis=1)
        return Ridge(1.0).fit((X1 - X1.mean()) / X1.std(), ytr).predict((X2 - X1.mean()) / X1.std())
    return fn
def generic(cols, mk, std=True):
    def fn(Dtr, ytr, Dte):
        a, b = impute(Dtr, Dte, cols); return np.ravel(mk().fit(a.values, ytr).predict(b.values))
    return fn
sc = lambda m: make_pipeline(StandardScaler(), m)
gp = lambda: sc(GaussianProcessRegressor(C(1.0) * RBF(1.0) + WhiteKernel(0.5), normalize_y=True, n_restarts_optimizer=1, random_state=0))
ALL = old + new
MODELS = {"pitch line (reference)": generic([HI], LinearRegression),
          "pitch + best 1 new feature (picked in-fold)": pitch_plus(1, new), "pitch + best 2 new features": pitch_plus(2, new), "pitch + best 3 new features": pitch_plus(3, new),
          "pitch + best 2 of ALL features": pitch_plus(2, [c for c in ALL if c != HI]),
          "ring-ratio features only (ridge)": generic([c for c in new if c.startswith(("ratio", "diff_hi", "w1", "w2", "top", "mean_log", "median_gap", "n_rings"))], lambda: sc(Ridge(10))),
          "time/spectrum/MFCC features only (ridge)": generic([c for c in new if "__" in c], lambda: sc(Ridge(30))),
          "all new features (ridge)": generic(new, lambda: sc(Ridge(50))),
          "all new + old features (ridge)": generic(ALL, lambda: sc(Ridge(80))),
          "all new + old features (PLS, 2 comp)": generic(ALL, lambda: sc(PLSRegression(2))),
          "all new + old features (random forest)": generic(ALL, lambda: RandomForestRegressor(300, min_samples_leaf=2, max_features=0.3, random_state=0)),
          "all new + old features (gradient boosting)": generic(ALL, lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.7, random_state=0))}
Dall = A_.copy(); res, preds = {}, {}
for nm, fn in MODELS.items():
    p = np.array([fn(Dall.drop(Dall.index[i]), np.delete(y, i), Dall.iloc[[i]])[0] for i in range(n)]); e = np.abs(p - y); preds[nm] = p
    res[nm] = dict(all=e.mean(), low=e[mask == "<30"].mean(), mid=e[mask == "30-65"].mean(), high=e[mask == ">65"].mean()); print(f"{nm:50s} {e.mean():.1f}", flush=True)
RM = pd.DataFrame(res).T.round(1); RM.to_csv(HERE / "more_models_results.csv"); print("\n", RM.to_string())
# ---------- 4. the two ends
rng = np.random.default_rng(3); NP = 3000
def end_scan(name, mk):
    idx = np.where(mk)[0]; yg = y[idx]; out = {}
    for c in ALL:
        v = A_[c].values[idx].astype(float); 
        if np.isfinite(v).sum() < len(idx) or np.unique(v).size < 3: continue
        out[c] = stats.spearmanr(v, yg)[0]
    S = pd.Series(out); null = np.array([pd.Series({c: stats.spearmanr(A_[c].values[idx], rng.permutation(yg))[0] for c in S.index}).abs().max() for _ in range(300)])
    top = S.reindex(S.abs().sort_values(ascending=False).index).head(8)
    print(f"\n== inside {name} (n={len(idx)}): strongest rank correlations with level among {len(S)} features")
    print(top.round(2).to_string()); print(f"   chance level: the BEST of {len(S)} features reaches |rho| >= {np.percentile(null, 95):.2f} in 95 % of shuffled runs (so only values above that are notable)")
    return top
end_scan("the LOW end (<30 %)", y < 30); end_scan("the HIGH end (>65 %)", y > 65)
def auc_scan(name, lab):
    out = {c: roc_auc_score(lab, A_[c].fillna(A_[c].median()).values) for c in ALL if A_[c].nunique() > 2}; S = pd.Series(out); S = (S - 0.5).abs() + 0.5
    null = np.array([max(max(roc_auc_score(p, A_[c].fillna(A_[c].median()).values), 1 - roc_auc_score(p, A_[c].fillna(A_[c].median()).values)) for c in S.index) for p in (rng.permutation(lab) for _ in range(100))])
    top = S.sort_values(ascending=False).head(8); print(f"\n== which single feature separates {name} from the rest (AUC; 0.5 = no separation, 1 = perfect)"); print(top.round(2).to_string())
    print(f"   chance: best-of-{len(S)} AUC reaches {np.percentile(null, 95):.2f} in 95 % of shuffled runs")
auc_scan("LOW (<30 %)", (y < 30).astype(int)); auc_scan("HIGH (>65 %)", (y > 65).astype(int))
# specialists: fit only on nearby levels
print("\n== specialist lines (trained only on cylinders on the same side of 45 %) vs the global line, leave-one-out error")
for nm, mk, side in (("low (<30 %)", y < 30, y < 45), ("high (>65 %)", y > 65, y >= 45)):
    g, s = [], []
    for i in np.where(mk)[0]:
        tr = np.arange(n) != i; sp_ = tr & side
        g.append(abs(LinearRegression().fit(D.loc[tr, [HI]], y[tr]).predict(D.iloc[[i]][[HI]])[0] - y[i])); s.append(abs(LinearRegression().fit(D.loc[sp_, [HI]], y[sp_]).predict(D.iloc[[i]][[HI]])[0] - y[i]))
    print(f"  {nm}: global line {np.mean(g):.1f}, specialist line {np.mean(s):.1f}")
pd.DataFrame(preds, index=D.index).assign(true=y).round(1).to_csv(HERE / "more_models_loo_predictions.csv")
