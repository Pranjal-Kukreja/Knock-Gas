#!/usr/bin/env python3
"""
Random train / validation / test split by CYLINDER, with k-fold cross-validation.

    python analysis_kfold.py [--pool features] [--seed 7] [--n-test 4] [--k 5] [--splits 300]

Why the cylinder and not the single recording: the knocks of one cylinder are near-copies of each other, so putting some in training and some in
the test set would let the model "recognise the cylinder". Every cylinder therefore goes entirely into one set.

For one random split (fixed seed, declared before looking):
  1. 4 cylinders are drawn at random and put away as the TEST set (touched only once, at the very end).
  2. The other cylinders are used with k-fold cross-validation: they are cut into k parts; each part in turn is the VALIDATION set while the
     model is fitted on the other parts. The average validation error is used to compare the candidate models and pick one.
     Everything that learns from labels (twin-feature choice, top-feature choice, scaling) is redone inside each fold.
  3. The chosen model is refitted on ALL the non-test cylinders and predicts the test cylinders once.
Then the whole procedure is repeated for many different random splits, to show how much the answer depends on luck of the draw.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A
import analysis_twins as T

HI, LO = "higher_ring_hz__mean", "lower_ring_hz__mean"
TWIN_THR, TWIN_THR_WIDE, TWIN_RATIO_MAX = 3.0, 5.0, 0.70


def desc_cols(D):
    return [c for c in D.columns if "__" in c and not c.endswith("_kind") and D[c].dtype != object and D[c].notna().all() and D[c].nunique() > 1]


def m_mean(Dtr, ytr, Dte, cols):
    return np.full(len(Dte), ytr.mean())


def m_hi(Dtr, ytr, Dte, cols):
    return LinearRegression().fit(Dtr[[HI]], ytr).predict(Dte[[HI]])


def m_both(Dtr, ytr, Dte, cols):
    return LinearRegression().fit(Dtr[[HI, LO]], ytr).predict(Dte[[HI, LO]])


def twin_select(Dtr, ytr, cols):
    X = (Dtr[cols] / Dtr[cols].std()).values
    r, npairs = T.twin_ratio(X, np.asarray(ytr, float), TWIN_THR)
    if npairs < 4:
        r, npairs = T.twin_ratio(X, np.asarray(ytr, float), TWIN_THR_WIDE)
    sel = [c for c, v in zip(cols, r) if np.isfinite(v) and v < TWIN_RATIO_MAX]
    return sel or [HI]


def m_twin(Dtr, ytr, Dte, cols):
    sel = twin_select(Dtr, ytr, cols)
    return LinearRegression().fit(Dtr[sel], ytr).predict(Dte[sel])


def m_knn(Dtr, ytr, Dte, cols):
    mu, sd = Dtr[[HI, LO]].mean(), Dtr[[HI, LO]].std()
    return KNeighborsRegressor(3).fit((Dtr[[HI, LO]] - mu) / sd, ytr).predict((Dte[[HI, LO]] - mu) / sd)


def m_ridge3(Dtr, ytr, Dte, cols):
    r = pd.Series({c: abs(np.corrcoef(Dtr[c], ytr)[0, 1]) for c in cols}).sort_values(ascending=False)
    sel = list(r.index[:3])
    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1, 10, 100]))
    return mdl.fit(Dtr[sel], ytr).predict(Dte[sel])


MODELS = {"guess the average": m_mean,
          "line on higher-ring pitch": m_hi,
          "line on both ring pitches": m_both,
          "twin features + line": m_twin,
          "3 nearest cylinders (both pitches)": m_knn,
          "ridge on the 3 best of ~50 descriptors": m_ridge3}


def cv_errors(D, y, idx, cols, k, seed, repeats):
    """Out-of-fold predictions for the cylinders in idx; returns {model: (mean abs error, [per-fold errors], predictions averaged over repeats)}."""
    res = {m: dict(fold=[], pred=np.zeros(len(idx))) for m in MODELS}
    for rep in range(repeats):
        for tr, va in KFold(k, shuffle=True, random_state=seed * 1000 + rep).split(idx):
            Dtr, Dva = D.iloc[idx[tr]], D.iloc[idx[va]]
            for m, fn in MODELS.items():
                p = fn(Dtr, y[idx[tr]], Dva, cols)
                res[m]["fold"].append(np.mean(np.abs(p - y[idx[va]])))
                res[m]["pred"][va] += p / repeats
    return {m: (float(np.mean(v["fold"])), v["fold"], v["pred"]) for m, v in res.items()}


def one_split(D, y, cols, seed, n_test, k, repeats):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(D))
    te, rest = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    cv = cv_errors(D, y, rest, cols, k, seed, repeats)
    chosen = min(MODELS, key=lambda m: cv[m][0])
    test = {m: fn(D.iloc[rest], y[rest], D.iloc[te], cols) for m, fn in MODELS.items()}
    return te, rest, cv, chosen, test


def md(df, nd=1, index_name=""):
    return A.md(df, nd, index_name=index_name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="features")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--splits", type=int, default=300)
    args = ap.parse_args()
    out = HERE / "kfold_split"
    (out / "plots").mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(HERE.parent / args.pool / "features_per_folder.csv", index_col=0)
    y = D.level_pct.values.astype(float)
    cols = desc_cols(D)
    names = list(D.index)

    # ---- the one split I show in detail
    te, rest, cv, chosen, test = one_split(D, y, cols, args.seed, args.n_test, args.k, repeats=10)
    cvt = pd.DataFrame({m: {"validation error, mean (points)": cv[m][0], "spread over folds (sd)": float(np.std(cv[m][1])),
                            "in kg": cv[m][0] / 100 * 14.2} for m in MODELS}).T
    tt = pd.DataFrame({"true level (%)": y[te], **{m: test[m] for m in MODELS}}, index=[names[i] for i in te])
    test_err = pd.DataFrame({m: {"test error, mean (points)": float(np.mean(np.abs(test[m] - y[te]))),
                                 "in kg": float(np.mean(np.abs(test[m] - y[te]))) / 100 * 14.2,
                                 "worst miss (points)": float(np.max(np.abs(test[m] - y[te])))} for m in MODELS}).T
    cvt.to_csv(out / "single_split_validation.csv")
    tt.to_csv(out / "single_split_test_predictions.csv")

    # ---- many random splits
    rows = []
    for s in range(args.splits):
        te_s, rest_s, cv_s, ch_s, test_s = one_split(D, y, cols, s, args.n_test, args.k, repeats=2)
        r = {"split": s, "chosen": ch_s, "cv_error_of_chosen": cv_s[ch_s][0], "test_error_of_chosen": float(np.mean(np.abs(test_s[ch_s] - y[te_s])))}
        for m in MODELS:
            r["test::" + m] = float(np.mean(np.abs(test_s[m] - y[te_s])))
            r["cv::" + m] = cv_s[m][0]
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(out / "repeated_splits.csv", index=False)
    summ = pd.DataFrame({m: {"median test error (points)": R["test::" + m].median(), "mean": R["test::" + m].mean(),
                             "25th-75th percentile": f"{R['test::' + m].quantile(.25):.1f} - {R['test::' + m].quantile(.75):.1f}",
                             "worst split": R["test::" + m].max(), "median validation error": R["cv::" + m].median(),
                             "picked as best by validation": f"{(R.chosen == m).mean() * 100:.0f} %"} for m in MODELS}).T
    summ.loc["whole procedure (validation picks the model)"] = {"median test error (points)": R.test_error_of_chosen.median(), "mean": R.test_error_of_chosen.mean(),
                                                               "25th-75th percentile": f"{R.test_error_of_chosen.quantile(.25):.1f} - {R.test_error_of_chosen.quantile(.75):.1f}",
                                                               "worst split": R.test_error_of_chosen.max(), "median validation error": R.cv_error_of_chosen.median(),
                                                               "picked as best by validation": ""}
    summ.to_csv(out / "repeated_splits_summary.csv")
    gap = (R.test_error_of_chosen - R.cv_error_of_chosen)

    # ---- pictures
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    oof = cv[chosen][2]
    ax[0].scatter(y[rest], oof, c="tab:blue", s=26, label=f"validation (out-of-fold), {len(rest)} cylinders")
    ax[0].scatter(y[te], test[chosen], c="tab:red", s=60, marker="D", label=f"TEST, {len(te)} cylinders")
    for i_, p_ in zip(te, test[chosen]):
        ax[0].annotate(names[i_], (y[i_], p_), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax[0].plot([0, 100], [0, 100], "k:", lw=1)
    ax[0].set_xlabel("true level (% of full)")
    ax[0].set_ylabel("predicted level (%)")
    ax[0].set_title(f"split seed {args.seed}, chosen model: {chosen}", fontsize=9)
    ax[0].legend(fontsize=7)
    order_m = list(MODELS)
    ax[1].boxplot([R["test::" + m] for m in order_m] + [R.test_error_of_chosen], labels=[m.replace(" (both pitches)", "").replace("ridge on the 3 best of ~50 descriptors", "ridge 3 best") for m in order_m] + ["validation\npicks"], showmeans=True)
    ax[1].set_ylabel("test error (points of % full)")
    ax[1].set_title(f"{args.splits} random splits: test error of each approach", fontsize=9)
    ax[1].tick_params(axis="x", rotation=40, labelsize=7)
    ax[2].scatter(R.cv_error_of_chosen, R.test_error_of_chosen, s=10, alpha=0.5)
    lim = max(R.cv_error_of_chosen.max(), R.test_error_of_chosen.max()) + 1
    ax[2].plot([0, lim], [0, lim], "k:", lw=1)
    ax[2].set_xlabel("validation error of the chosen model (what k-fold promised)")
    ax[2].set_ylabel("test error of the same model")
    ax[2].set_title("Does the validation error predict the test error?", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "plots" / "kfold_overview.png", dpi=115)
    plt.close(fig)

    # ---- report
    L = []
    P = L.append
    P("# Random split + k-fold validation\n")
    P(f"**Pool:** {len(D)} cylinders with levels between 10 % and 90 %. "
      f"The pooled levels run from {y.min():.0f} % to {y.max():.0f} %, so nothing is below 10 % or above 90 %. Unit of the split = **the cylinder** (all 15 knocks go together), "
      "because knocks of one cylinder are near-copies.\n")
    P(f"**Procedure for one split:** {args.n_test} cylinders are drawn at random as the **test set** and put away. The other {len(rest)} are used for **{args.k}-fold cross-validation**: "
      "cut into k parts, each part in turn is the validation set. The average validation error picks the best of 6 candidate models. "
      "Anything that learns from labels (which features to use, scaling) is redone inside every fold. The chosen model is then refitted on all the non-test cylinders and predicts the test cylinders once.\n")
    P("**Candidate models:** guess the average; a straight line on the higher-ring pitch; a straight line on both ring pitches; the twin-feature model "
      f"(features whose twin ratio is below {TWIN_RATIO_MAX}, found inside each training set, then a straight line); the 3 nearest cylinders in pitch; "
      "and ridge regression on the 3 best of about 50 descriptors.\n")
    P(f"## 1. The split I show in detail (seed {args.seed}, chosen before running)\n")
    P(f"- Test cylinders (hidden until the end): **{', '.join(names[i] for i in te)}** (true levels {', '.join(f'{v:.0f} %' for v in y[te])}).")
    P(f"- Validation / training cylinders: {', '.join(names[i] for i in rest)}.\n")
    P(f"**Validation results** ({args.k}-fold, repeated 10 times with different fold cuts; error = average miss in points of a full cylinder, 1 point = 0.14 kg):\n")
    P(md(cvt, 2, "model") + "\n")
    P(f"Best on validation: **{chosen}**. That is the model that was then applied to the test cylinders.\n")
    P("**Test results** (each model refitted on all the non-test cylinders; only the chosen model counts as the official result, the others are shown for comparison):\n")
    P(md(tt, 1, "test cylinder") + "\n")
    P(md(test_err, 2, "model") + "\n")
    P(f"## 2. The same procedure repeated for {args.splits} different random splits\n")
    P("A test set of 4 cylinders is a very small exam, so the single split above can be lucky or unlucky. Here the test cylinders are drawn again and again "
      "(each time the 4 test cylinders are different and the validation picks the model afresh):\n")
    P(md(summ, 2, "approach") + "\n")
    P(f"- Validation error of the chosen model vs its test error: on average the test error is {gap.mean():+.1f} points relative to the validation error "
      f"(middle half of splits: {gap.quantile(.25):+.1f} to {gap.quantile(.75):+.1f}). Positive = the test was harder than validation suggested.")
    P("- Pictures: `plots/kfold_overview.png` (left: the shown split; middle: test error of each approach over all splits; right: validation error vs test error).\n")
    interp = out / "kfold_interpretation.md"
    P("## 3. Interpretation\n")
    P(interp.read_text() if interp.exists() else "_No kfold_interpretation.md found._")
    (out / "KFOLD.md").write_text("\n".join(L) + "\n")
    print("wrote KFOLD.md")
    print(cvt.round(2).to_string()); print(tt.round(1).to_string()); print(test_err.round(2).to_string()); print(summ.round(2).to_string())
    print("gap", round(gap.mean(), 2), gap.quantile([.25, .5, .75]).round(2).tolist())
    print(R.chosen.value_counts().to_dict())


if __name__ == "__main__":
    main()
