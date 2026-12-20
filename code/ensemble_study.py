#!/usr/bin/env python3
"""
Does class weighting or an ensemble beat the plain pitch line?  Protocol written down BEFORE scoring.

    python ensemble_study.py extract ZIPDIR      # label-blind features of the held-out cylinders -> features/test_features_per_folder.csv
    python ensemble_study.py study               # candidates on the 26 selected cylinders (leave-one-cylinder-out), freeze predictions
    python ensemble_study.py score  ZIPDIR       # read the weights once and score every frozen prediction

Rules (fixed before the held-out labels were scored):
  * Every model is chosen and judged on the 26 selected cylinders only, by leave-one-cylinder-out error.
  * Hyper-parameters are fixed in advance (no tuning), so the held-out cylinders can not leak into the choice.
  * Finalists = the plain line plus the 3 candidates with the lowest leave-one-out error on the 26.
  * ALL candidates are predicted from audio only, the predictions are hashed, and only then are the weights read.  All of them are reported.
Class weighting on a regression: the three bands (<30, 30-65, >65 % full) get weight N/(K*N_band), the same formula as class-weighted loss.
Oversampling a band is identical to that weight, so it is not run separately.  Audio augmentation does not change a cylinder's average pitch,
so it cannot change a model fitted on cylinder averages, and it is not run.
"""
import hashlib
import json
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, DotProduct, WhiteKernel
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.optimize import nnls

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A
from blind_test import load_label_blind

FEAT = HERE.parent / "features"
OUT = HERE / "ensemble_study_out"
HI, LO = "higher_ring_hz__mean", "lower_ring_hz__mean"
MEANS = [c for c in pd.read_csv(FEAT / "features_per_folder.csv", nrows=1).columns if c.endswith("__mean")]
TEST = ["P.39", "P.40", "P.41", "P.42", "P.43", "v.4", "v.6", "v.7", "v.9", "v.10", "v.11", "v.12", "v.13"]
FRESH = ["P.43", "v.6", "v.7", "v.9", "v.10", "v.11"]
BANDS = lambda y: np.where(np.asarray(y) < 30, 0, np.where(np.asarray(y) <= 65, 1, 2))


# ------------------------------------------------------------------ extraction (label-blind)
def extract(zipdir):
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        for name in TEST:
            name_, folder, df = load_label_blind(Path(zipdir) / f"{name}.zip", scratch)
            sel, _ = A.select_knocks(df)
            clips, modes, _, _, _ = A.prepare_folder(folder, sel)
            matched, _ = A.match_modes({name: modes})
            lo, hi = matched[name]
            if lo is None or hi is None:
                print("WARNING no two rings in", name)
                continue
            f = A.compute_features(name, clips, modes, lo, hi)
            D = A.folder_descriptors(f, pd.Series({name: np.nan}),
                                     pd.DataFrame({"gross_kg": [np.nan], "tare_kg": [np.nan], "clock_h": [np.nan]}, index=[name]))
            rows.append(D)
            print(name, "knocks", len(sel), "lo/hi", round(D[LO].iloc[0]), round(D[HI].iloc[0]))
    T = pd.concat(rows)
    T = T.drop(columns=[c for c in ("level_pct", "gross_kg", "tare_kg", "gas_kg", "pct_full", "clock_h") if c in T.columns])
    T.to_csv(FEAT / "test_features_per_folder.csv")


# ------------------------------------------------------------------ models
def band_weights(y):
    b = BANDS(y); n = len(y); cnt = np.bincount(b, minlength=3).astype(float)
    return (n / (3 * np.where(cnt == 0, 1, cnt)))[b]


def density_weights(y, bw=8.0):
    y = np.asarray(y, float)
    d = np.exp(-0.5 * ((y[:, None] - y[None, :]) / bw) ** 2).sum(1)
    w = 1 / d
    return w / w.mean()


class Line:
    """straight line on chosen columns, optional sample weights"""
    def __init__(self, cols, weight=None):
        self.cols, self.weight = cols, weight
    def fit(self, X, y):
        w = {None: None, "band": band_weights(y), "density": density_weights(y)}[self.weight]
        self.m = LinearRegression().fit(X[self.cols], y, sample_weight=w); return self
    def predict(self, X):
        return self.m.predict(X[self.cols])


class Sk:
    def __init__(self, make, cols, weight=None):
        self.make, self.cols, self.weight = make, cols, weight
    def fit(self, X, y):
        w = {None: None, "band": band_weights(y), "density": density_weights(y)}[self.weight]
        self.m = self.make()
        if w is None:
            self.m.fit(X[self.cols], y)
        else:
            step = self.m.steps[-1][0] if hasattr(self.m, "steps") else None
            kw = {f"{step}__sample_weight": w} if step else {"sample_weight": w}
            self.m.fit(X[self.cols], y, **kw)
        return self
    def predict(self, X):
        return self.m.predict(X[self.cols])


class Avg:
    def __init__(self, parts):
        self.parts = parts
    def fit(self, X, y):
        for p in self.parts: p.fit(X, y)
        return self
    def predict(self, X):
        return np.mean([p.predict(X) for p in self.parts], 0)


class LineThenForest:
    """pitch line + a small boosted correction on the residuals; still extrapolates like the line"""
    def __init__(self, cols, corr_cols):
        self.cols, self.corr_cols = cols, corr_cols
    def fit(self, X, y):
        self.l = LinearRegression().fit(X[self.cols], y)
        r = y - self.l.predict(X[self.cols])
        self.g = GradientBoostingRegressor(n_estimators=40, max_depth=1, learning_rate=0.1, subsample=0.8, random_state=0).fit(X[self.corr_cols], r)
        return self
    def predict(self, X):
        return self.l.predict(X[self.cols]) + self.g.predict(X[self.corr_cols])


class BaggedLine:
    def __init__(self, cols, n=200):
        self.cols, self.n = cols, n
    def fit(self, X, y):
        rng = np.random.default_rng(0); self.ms = []
        for _ in range(self.n):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i].round(3))) < 3: continue
            self.ms.append(LinearRegression().fit(X[self.cols].iloc[i], y[i]))
        return self
    def predict(self, X):
        return np.mean([m.predict(X[self.cols]) for m in self.ms], 0)


class Stack:
    """non-negative weights (sum free) on out-of-fold predictions of the parts; fitted inside each training set"""
    def __init__(self, parts):
        self.parts = parts
    def fit(self, X, y):
        n = len(y); O = np.zeros((n, len(self.parts)))
        for i in range(n):
            m = np.arange(n) != i
            for j, mk in enumerate(self.parts):
                O[i, j] = mk().fit(X[m], y[m]).predict(X[~m])[0]
        self.w, _ = nnls(np.c_[O], y)
        self.w = self.w / self.w.sum()
        self.fitted = [mk().fit(X, y) for mk in self.parts]
        return self
    def predict(self, X):
        return np.sum([w * m.predict(X) for w, m in zip(self.w, self.fitted)], 0)


def gp(cols):
    k = C(1.0) * DotProduct(sigma_0=1.0) + C(1.0) * RBF(length_scale=1.5) + WhiteKernel(0.1)
    return lambda: make_pipeline(StandardScaler(), GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0))


def candidates():
    two = [HI, LO]
    c = {}
    c["line_higher_pitch (baseline)"] = lambda: Line([HI])
    c["line_higher_pitch, band-weighted"] = lambda: Line([HI], "band")
    c["line_higher_pitch, density-weighted"] = lambda: Line([HI], "density")
    c["line_both_pitches"] = lambda: Line(two)
    c["line_both_pitches, band-weighted"] = lambda: Line(two, "band")
    c["bagged_line_higher_pitch"] = lambda: BaggedLine([HI])
    c["ridge_11_means"] = lambda: Sk(lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)), MEANS)
    c["svr_two_pitches"] = lambda: Sk(lambda: make_pipeline(StandardScaler(), SVR(C=100, epsilon=3, gamma=0.3)), two)
    c["gaussian_process_two_pitches"] = lambda: Sk(gp(two), two)
    c["3_nearest_two_pitches"] = lambda: Sk(lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(3)), two)
    c["random_forest_two_pitches"] = lambda: Sk(lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0), two)
    c["random_forest_11_means"] = lambda: Sk(lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0), MEANS)
    c["random_forest_11_means, band-weighted"] = lambda: Sk(lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0), MEANS, "band")
    c["gradient_boosting_11_means"] = lambda: Sk(lambda: GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0), MEANS)
    c["line + boosted correction"] = lambda: LineThenForest([HI], MEANS)
    c["average: line + gaussian_process"] = lambda: Avg([Line([HI]), Sk(gp(two), two)])
    c["average: line + GP + 3-nearest"] = lambda: Avg([Line([HI]), Sk(gp(two), two), Sk(lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(3)), two)])
    c["average: line + GP + forest"] = lambda: Avg([Line([HI]), Sk(gp(two), two), Sk(lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0), MEANS)])
    c["average: band-weighted line + GP + 3-nearest"] = lambda: Avg([Line([HI], "band"), Sk(gp(two), two), Sk(lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(3)), two)])
    c["stack (non-negative): line, GP, 3-nearest, forest"] = lambda: Stack([
        lambda: Line([HI]), lambda: Sk(gp(two), two),
        lambda: Sk(lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(3)), two),
        lambda: Sk(lambda: RandomForestRegressor(100, min_samples_leaf=2, random_state=0), MEANS)])
    return c


def loo_predictions(make, X, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        p[i] = make().fit(X[m], y[m]).predict(X[~m])[0]
    return p


def band_metrics(p, y):
    b, pb = BANDS(y), BANDS(p)
    out = {}
    for k, nm in enumerate(("below30", "mid", "above65")):
        s = b == k
        out[f"MAE_{nm}"] = np.abs(p[s] - y[s]).mean() if s.any() else np.nan
        out[f"bias_{nm}"] = (p[s] - y[s]).mean() if s.any() else np.nan
        out[f"recall_{nm}"] = (pb[s] == k).mean() if s.any() else np.nan
    out["balanced_acc"] = np.nanmean([out[f"recall_{n}"] for n in ("below30", "mid", "above65")])
    f1 = []
    for k in range(3):
        tp = ((pb == k) & (b == k)).sum(); pr = tp / max(1, (pb == k).sum()); rc = tp / max(1, (b == k).sum())
        f1.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    out["macro_F1"] = np.mean(f1)
    return out


def study():
    OUT.mkdir(exist_ok=True)
    D = pd.read_csv(FEAT / "features_per_folder.csv", index_col=0)
    y = D.level_pct.values.astype(float); X = D[[c for c in D.columns if c.endswith(("__mean",))]]
    cands = candidates(); rows = []; P = {}
    for name, mk in cands.items():
        p = loo_predictions(mk, X, y); P[name] = p
        rows.append({"model": name, "LOO_MAE": np.abs(p - y).mean(), "LOO_MAE_kg": np.abs(p - y).mean() * 0.142, **band_metrics(p, y)})
        print(f"{name:55s} {rows[-1]['LOO_MAE']:5.2f}", flush=True)
    R = pd.DataFrame(rows).set_index("model")
    R.loc["training average (guess)"] = {"LOO_MAE": np.abs(np.array([np.delete(y, i).mean() for i in range(len(y))]) - y).mean()}
    # 3-band classifier (ordinal view): balanced multinomial logistic on the two pitches
    pc = np.zeros(len(y), int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[m][[HI, LO]], BANDS(y[m]))
        pc[i] = clf.predict(X[~m][[HI, LO]])[0]
    b = BANDS(y); rec = [(pc[b == k] == k).mean() for k in range(3)]
    R.loc["3-band classifier (balanced logistic)", ["recall_below30", "recall_mid", "recall_above65", "balanced_acc"]] = rec + [np.mean(rec)]
    R.to_csv(OUT / "train_loo_results.csv")
    # finalists by the rule: baseline + 3 lowest LOO, simpler wins within 0.3
    reg = R.drop(index=["training average (guess)", "3-band classifier (balanced logistic)"])
    order = [n for n in reg.sort_values("LOO_MAE").index if n != "line_higher_pitch (baseline)"]
    fin = ["line_higher_pitch (baseline)"] + order[:3]
    (OUT / "finalists.json").write_text(json.dumps(fin, indent=1))
    print("finalists:", fin)
    # frozen predictions for every candidate on the held-out cylinders, from audio-derived features only
    T = pd.read_csv(FEAT / "test_features_per_folder.csv", index_col=0)
    XT = T[X.columns]; preds = {}
    for name, mk in cands.items():
        preds[name] = mk().fit(X, y).predict(XT)
    pred = pd.DataFrame(preds, index=T.index); pred["training average (guess)"] = y.mean()
    pred.to_csv(OUT / "frozen_predictions.csv")
    h = hashlib.sha256((OUT / "frozen_predictions.csv").read_bytes()).hexdigest()
    (OUT / "frozen_predictions.sha256").write_text(h + "\n")
    print("predictions frozen, sha256", h)


# ------------------------------------------------------------------ scoring (weights are read only here)
def true_levels(zipdir):
    out = {}
    for name in TEST:
        with zipfile.ZipFile(Path(zipdir) / f"{name}.zip") as z:
            k = [n for n in z.namelist() if n.endswith("knocks.csv")][0]
            d = pd.read_csv(z.open(k), dtype=str, keep_default_na=False)
        w = float(d["weight_kg"].iloc[0]); note = d["notes"].iloc[0].replace("TW", "").strip()
        note = float(note)
        tare = note - 14.2 if name.startswith("v.") else note        # v.*: the note is the full-cylinder weight (assumption, unconfirmed)
        out[name] = (w - tare) / 14.2 * 100
    return pd.Series(out)


def score(zipdir):
    P = pd.read_csv(OUT / "frozen_predictions.csv", index_col=0)
    assert hashlib.sha256((OUT / "frozen_predictions.csv").read_bytes()).hexdigest() == (OUT / "frozen_predictions.sha256").read_text().strip(), "predictions changed"
    y = true_levels(zipdir).reindex(P.index); y.to_csv(OUT / "heldout_true_levels.csv", header=["true_level_pct"])
    fin = json.loads((OUT / "finalists.json").read_text())
    sets = {"all": list(P.index), "fresh (never scored before)": [n for n in FRESH if n in P.index], "spent (scored in rounds 1-2)": [n for n in P.index if n not in FRESH],
            "inside 12-80 %": [n for n in P.index if 12 <= y[n] <= 80.5], "outside 12-80 %": [n for n in P.index if not 12 <= y[n] <= 80.5],
            "all without P.43 (same weights as P.42)": [n for n in P.index if n != "P.43"]}
    rows = {}
    for m in P.columns:
        rows[m] = {s: np.abs(P.loc[idx, m] - y[idx]).mean() for s, idx in sets.items()}
        rows[m]["finalist"] = m in fin
    R = pd.DataFrame(rows).T
    R.to_csv(OUT / "heldout_results.csv")
    pd.set_option("display.width", 250)
    print(y.round(1).to_string()); print(R.round(1).to_string())
    pd.concat([P.round(1), y.round(1).rename("TRUE")], axis=1).to_csv(OUT / "heldout_predictions_vs_true.csv")


# ------------------------------------------------------------------ added AFTER the held-out regression scores were seen (post-hoc, labelled as such)
def extras(zipdir):
    """(a) the balanced 3-band classifier (specified and run on the 26 in study(); here applied to the held-out cylinders)
       (b) leave-one-cylinder-out on the 26 + the held-out cylinders together (no test is left, so this is cross-validation).
           P.43 is left out (same weights as P.42, so it would leak) and v.6 has no features."""
    D = pd.read_csv(FEAT / "features_per_folder.csv", index_col=0); y = D.level_pct.values.astype(float)
    X = D[[c for c in D.columns if c.endswith("__mean")]]
    T = pd.read_csv(FEAT / "test_features_per_folder.csv", index_col=0)[X.columns]
    yt = pd.read_csv(OUT / "heldout_true_levels.csv", index_col=0).true_level_pct.reindex(T.index)
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[[HI, LO]], BANDS(y))
    pb = clf.predict(T[[HI, LO]]); tb = BANDS(yt.values)
    names = ["below 30", "30-65", "above 65"]
    cm = pd.crosstab(pd.Series([names[i] for i in tb], name="true band"), pd.Series([names[i] for i in pb], name="predicted band"))
    line_pb = BANDS(Line([HI]).fit(X, y).predict(T))
    print("held-out band accuracy: balanced classifier", (pb == tb).mean().round(2), "| regression line then thresholds", (line_pb == tb).mean().round(2))
    print(cm.to_string())
    print("per band recall (classifier):", {names[k]: round(float((pb[tb == k] == k).mean()), 2) for k in range(3) if (tb == k).any()})
    print("per band recall (line):      ", {names[k]: round(float((line_pb[tb == k] == k).mean()), 2) for k in range(3) if (tb == k).any()})
    pd.DataFrame({"true": yt.round(1), "true_band": [names[i] for i in tb], "classifier": [names[i] for i in pb], "line_band": [names[i] for i in line_pb]}).to_csv(OUT / "heldout_bands.csv")
    # (b) combined cross-validation
    keep = [n for n in T.index if n != "P.43"]
    Xc = pd.concat([X, T.loc[keep]]); yc = np.r_[y, yt.loc[keep].values]
    cands = {k: v for k, v in candidates().items() if not k.startswith("stack")}
    rows = []
    for name, mk in cands.items():
        p = loo_predictions(mk, Xc, yc)
        rows.append({"model": name, "LOO_MAE_all": np.abs(p - yc).mean(), **{k: v for k, v in band_metrics(p, yc).items() if k.startswith(("MAE", "bias"))},
                     "MAE_ends_only(<30,>65)": np.abs(p - yc)[BANDS(yc) != 1].mean()})
        print(f"{name:55s} {rows[-1]['LOO_MAE_all']:5.2f}  ends {rows[-1]['MAE_ends_only(<30,>65)']:5.2f}", flush=True)
    pc = np.zeros(len(yc), int)
    for i in range(len(yc)):
        m = np.arange(len(yc)) != i
        pc[i] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(Xc[m][[HI, LO]], BANDS(yc[m])).predict(Xc[~m][[HI, LO]])[0]
    bc = BANDS(yc); rec = [float((pc[bc == k] == k).mean()) for k in range(3)]
    print("combined LOO, balanced 3-band classifier: recall", np.round(rec, 2), "balanced acc", round(float(np.mean(rec)), 2), "n =", len(yc))
    print("combined n by band:", np.bincount(bc))
    pd.DataFrame(rows).set_index("model").to_csv(OUT / "combined_loo_results.csv")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "extract": extract(sys.argv[2])
    elif step == "study": study()
    elif step == "score": score(sys.argv[2])
    elif step == "extras": extras(sys.argv[2])
