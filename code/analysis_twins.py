#!/usr/bin/env python3
"""
"Twin" analysis: cylinders whose level y = (gross - tare) / 14.2 (in % of a full cylinder) is almost the same.

Run AFTER analysis.py (reads <out>/features_per_folder.csv and features_per_knock.csv):
    python analysis_twins.py --out <folder that analysis.py wrote to> [--thr 3]

Idea (yours): if two cylinders hold the same amount of gas, which sound features come out the same? A feature that tracks the gas should
agree in twins, while a feature that mostly reflects the individual cylinder (its steel, its foot ring, how it was held) will not.

  twin pair        two cylinders whose level differs by at most THR points (1 point = 1 % of a full cylinder = 0.14 kg of gas)
  twin ratio       (average difference of a feature inside twin pairs) / (average difference over ALL pairs), both measured in
                   units of the feature's spread over the cylinders. 1 = the feature ignores the level; well below 1 = twins agree.
  p                how often shuffling the levels among the cylinders (and re-finding the twins) gives a ratio this low.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A

RNG = np.random.default_rng(5)
N_PERM = 5000
FEATS = ["lower_ring_hz", "higher_ring_hz", "lower_ring_fade_db_s", "higher_ring_fade_db_s", "ring_diff_db"]
NAMES = {"lower_ring_hz": "lower ring pitch", "higher_ring_hz": "higher ring pitch", "lower_ring_fade_db_s": "lower ring fade",
         "higher_ring_fade_db_s": "higher ring fade", "ring_diff_db": "higher-minus-lower ring strength"}


def pf(p):
    return "" if p is None or not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def twin_ratio(X, y, thr):
    """X: (n, k) values scaled by their spread. Returns (ratio per column, number of twin pairs)."""
    n = len(y)
    i, j = np.triu_indices(n, 1)
    dy = np.abs(y[i] - y[j])
    m = dy <= thr
    if m.sum() == 0:
        return np.full(X.shape[1], np.nan), 0
    d = np.abs(X[i] - X[j])
    return d[m].mean(0) / d.mean(0), int(m.sum())


def twin_ratio_perm(X, y, thr, n_perm=N_PERM):
    out = np.empty((n_perm, X.shape[1]))
    for k in range(n_perm):
        out[k] = twin_ratio(X, y[RNG.permutation(len(y))], thr)[0]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--thr", type=float, default=3.0, help="largest level difference (points of %% full) that still counts as twins")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(out / "features_per_folder.csv", index_col=0)
    feats = pd.read_csv(out / "features_per_knock.csv")
    order = list(D.sort_values("level_pct", kind="stable").index)
    D = D.loc[order]
    y = D.level_pct.values.astype(float)
    n = len(y)
    spots = sorted(feats.spot.unique())
    thr = args.thr

    # ---------------------------------------------------------------- the pairs
    i, j = np.triu_indices(n, 1)
    dy = np.abs(y[i] - y[j])
    sel = np.where(dy <= thr)[0]
    pairs = pd.DataFrame({"cylinder A": [order[i[k]] for k in sel], "cylinder B": [order[j[k]] for k in sel],
                          "level A (%)": y[i[sel]], "level B (%)": y[j[sel]], "level gap (points)": dy[sel]})
    for c, nm in (("higher_ring_hz__mean", "higher-ring pitch gap (Hz)"), ("lower_ring_hz__mean", "lower-ring pitch gap (Hz)"),
                  ("lower_ring_fade_db_s__mean", "lower-ring fade gap (dB/s)"), ("tare_kg", "tare gap (kg)")):
        v = D[c].values
        pairs[nm] = np.abs(v[i[sel]] - v[j[sel]])
    pairs = pairs.sort_values("level gap (points)").reset_index(drop=True)
    pairs.to_csv(out / "twins_pairs.csv", index=False)
    allp = pd.DataFrame({"higher": np.abs(D.higher_ring_hz__mean.values[i] - D.higher_ring_hz__mean.values[j]),
                         "lower": np.abs(D.lower_ring_hz__mean.values[i] - D.lower_ring_hz__mean.values[j])})
    slope_hi = np.polyfit(y, D.higher_ring_hz__mean.values, 1)[0]            # Hz per point of level

    # ---------------------------------------------------------------- feature-by-feature twin ratio
    cols = [c for c in D.columns if "__" in c and not c.endswith("_kind") and D[c].dtype != object and D[c].notna().all() and D[c].nunique() > 1]
    X = (D[cols] / D[cols].std()).values
    obs, npairs = twin_ratio(X, y, thr)
    null = twin_ratio_perm(X, y, thr)
    p = np.array([np.mean(null[:, k] <= obs[k] + 1e-12) for k in range(len(cols))])
    T = pd.DataFrame({"twin ratio": obs, "p (levels shuffled)": p}, index=cols).sort_values("twin ratio")
    T["p (levels shuffled)"] = T["p (levels shuffled)"].astype(float)
    T.to_csv(out / "twins_feature_ratio.csv")

    # ---------------------------------------------------------------- shape of the whole sweep in twins
    def medians(f):
        return pd.DataFrame({fo: feats[feats.folder == fo].groupby("spot")[f].median().reindex(spots) for fo in order}).T
    M = {f: medians(f) for f in FEATS}
    Z = {f: M[f].sub(M[f].mean(axis=1), axis=0).div(M[f].std(axis=1, ddof=1).replace(0, np.nan), axis=0) for f in FEATS}
    fp_shape = np.nan_to_num(np.hstack([Z[f].values for f in FEATS]))
    fp_abs = np.hstack([((M[f] - M[f].values.mean()) / M[f].values.std()).values for f in FEATS])
    rows_fp = {}
    for name, F in (("absolute whole sweep (values at every spot)", fp_abs), ("shape only (own average removed, own spread = 1)", fp_shape)):
        Fs = F / F.std(0).clip(1e-9)
        dist = np.sqrt(((F[:, None, :] - F[None, :, :]) ** 2).sum(-1))
        ratio_obs = dist[i, j][dy <= thr].mean() / dist[i, j].mean()
        nl = []
        for _ in range(N_PERM):
            yp = y[RNG.permutation(n)]
            m = np.abs(yp[i] - yp[j]) <= thr
            nl.append(dist[i, j][m].mean() / dist[i, j].mean() if m.any() else np.nan)
        rows_fp[name] = {"twin ratio (distance in twins / distance over all pairs)": ratio_obs, "p (levels shuffled)": pf(np.nanmean(np.array(nl) <= ratio_obs + 1e-12))}
    TF = pd.DataFrame(rows_fp).T

    # ---------------------------------------------------------------- are the twins the MOST alike / most correlated pairs of all?
    def pair_dist(F):
        return np.sqrt(((F[i] - F[j]) ** 2).sum(1))
    Fp = (D[["higher_ring_hz__mean", "lower_ring_hz__mean"]] / D[["higher_ring_hz__mean", "lower_ring_hz__mean"]].std()).values
    Cs = np.corrcoef(fp_shape)                                         # correlation between two cylinders' shape-only sweeps
    measures = {"both ring pitches (cylinder averages)": pair_dist(Fp),
                "absolute whole sweep (values at every spot)": pair_dist(fp_abs),
                "shape of the sweep (1 - correlation of the shapes)": 1 - Cs[i, j]}
    K = max(int(npairs), 1)
    rows_rank = {}
    for name, d_ in measures.items():
        pct = stats.rankdata(d_) / len(d_) * 100                       # 1 % = the most alike pair of all
        obs_pct = pct[dy <= thr].mean()
        top = np.argsort(d_)[:K]
        obs_top = int((dy[top] <= thr).sum())
        gap_top = float(np.median(dy[top]))
        nl_pct, nl_top = [], []
        for _ in range(N_PERM):
            yp = y[RNG.permutation(n)]
            dyp = np.abs(yp[i] - yp[j])
            mp = dyp <= thr
            nl_pct.append(pct[mp].mean() if mp.any() else np.nan)
            nl_top.append((dyp[top] <= thr).sum())
        rows_rank[name] = {"where twins rank among all pairs (average percentile; 50 = no information, 1 = most alike)": obs_pct,
                           "p (levels shuffled)": pf(np.nanmean(np.array(nl_pct) <= obs_pct + 1e-12)),
                           f"twins among the {K} most alike pairs (chance: {K * K / len(d_):.1f})": obs_top,
                           f"median level gap of the {K} most alike pairs (points; all pairs: {np.median(dy):.0f})": gap_top}
    TRK = pd.DataFrame(rows_rank).T

    # ---------------------------------------------------------------- is the leftover scatter explained by tare?
    hi, lo = D.higher_ring_hz__mean.values, D.lower_ring_hz__mean.values
    tare = D.tare_kg.values
    clock = D.clock_h.values
    res = {}
    for nm, v in (("higher ring pitch", hi), ("lower ring pitch", lo)):
        b, a = np.polyfit(y, v, 1)
        r = v - (a + b * y)
        res[nm] = dict(sd_of_leftover_Hz=r.std(ddof=2), rank_corr_leftover_vs_tare=stats.spearmanr(r, tare)[0], p_tare=stats.spearmanr(r, tare)[1],
                       rank_corr_leftover_vs_clock=stats.spearmanr(r, clock)[0], p_clock=stats.spearmanr(r, clock)[1])
    TR = pd.DataFrame(res).T
    # twin pairs: does the pitch gap follow the tare gap?
    ptw = pairs[["higher-ring pitch gap (Hz)", "tare gap (kg)"]]
    r_tw = stats.spearmanr(ptw.iloc[:, 0], ptw.iloc[:, 1]) if len(ptw) >= 5 else (np.nan, np.nan)
    # held-out error with and without the stamped tare as a second input
    from sklearn.linear_model import LinearRegression

    def lofo(cols_):
        pred = np.empty(n)
        for k in range(n):
            tr = np.arange(n) != k
            pred[k] = LinearRegression().fit(cols_[tr], y[tr]).predict(cols_[[k]])[0]
        return np.mean(np.abs(pred - y))
    e_mean = np.mean([abs(y[k] - np.delete(y, k).mean()) for k in range(n)])
    e_hi = lofo(hi[:, None])
    e_hi_tare = lofo(np.column_stack([hi, tare]))
    e_both = lofo(np.column_stack([hi, lo]))
    e_both_tare = lofo(np.column_stack([hi, lo, tare]))
    TE = pd.DataFrame({"held-out error (points of % full)": {"guess the average": e_mean, "higher-ring pitch": e_hi, "higher-ring pitch + stamped tare": e_hi_tare,
                                                               "both ring pitches": e_both, "both ring pitches + stamped tare": e_both_tare}})
    TE["error in kg"] = TE.iloc[:, 0] / 100 * 14.2

    # ---------------------------------------------------------------- pictures
    # 1: twin pairs side by side (higher-ring pitch and lower-ring fade along the spots)
    pr = pairs.copy()
    chosen, used = [], set()
    for _, r in pr.iterrows():                              # closest pairs first, each cylinder at most once
        if r["cylinder A"] not in used and r["cylinder B"] not in used:
            chosen.append(r)
            used |= {r["cylinder A"], r["cylinder B"]}
    chosen = chosen[:8]
    if chosen:
        fig, axes = plt.subplots(2, len(chosen), figsize=(2.9 * len(chosen), 5.6), squeeze=False, sharex=True)
        for k, r in enumerate(chosen):
            for row, (f, lab) in enumerate((("higher_ring_hz", "higher-ring pitch (Hz)"), ("lower_ring_fade_db_s", "lower-ring fade (dB/s)"))):
                ax = axes[row, k]
                for fo, col in ((r["cylinder A"], "tab:blue"), (r["cylinder B"], "tab:orange")):
                    ax.plot(spots, M[f].loc[fo].values, "-o", ms=3, color=col, label=f"{fo} ({D.loc[fo, 'level_pct']:.0f} %, tare {D.loc[fo, 'tare_kg']:.1f})" if row == 0 else None)
                if row == 0:
                    ax.set_title(f"gap {r['level gap (points)']:.1f} pts", fontsize=8)
                    ax.legend(fontsize=6)
                if k == 0:
                    ax.set_ylabel(lab, fontsize=8)
                ax.set_xlabel("spot" if row == 1 else "")
                ax.set_xticks(spots)
        fig.suptitle("Twin pairs (almost the same level): two sweeps compared. Same colour order in both rows.", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "plots" / "T1_twin_pairs.png", dpi=115)
        plt.close(fig)
    # 2: twin ratios
    show = T[[c.endswith("__mean") for c in T.index]].head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([c.replace("__mean", "") for c in show.index], show["twin ratio"], color=["tab:green" if p_ < 0.01 else "0.6" for p_ in show["p (levels shuffled)"]])
    ax.axvline(1, color="k", lw=1)
    ax.set_xlabel("twin ratio (1 = ignores the level; smaller = twins agree)")
    ax.set_title(f"Cylinder averages: how alike are cylinders of the same level ({npairs} twin pairs)? green = p < 0.01", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "plots" / "T2_twin_ratio.png", dpi=115)
    plt.close(fig)
    # 3: leftover scatter vs tare
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    b, a = np.polyfit(y, hi, 1)
    axes[0].scatter(y, hi, c="k", s=25)
    axes[0].plot(y, a + b * y, "tab:blue")
    for fo, x_, y_ in zip(order, y, hi):
        axes[0].annotate(fo, (x_, y_), fontsize=6, xytext=(2, 2), textcoords="offset points")
    axes[0].set_xlabel("level (% of full)")
    axes[0].set_ylabel("higher-ring pitch (Hz)")
    axes[0].set_title("pitch vs level (line = fit)", fontsize=9)
    rr = hi - (a + b * y)
    axes[1].scatter(tare, rr, c=y, cmap="viridis", s=30)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xlabel("stamped tare (kg)")
    axes[1].set_ylabel("pitch left over after the level fit (Hz)")
    axes[1].set_title(f"leftover vs tare: rank corr {res['higher ring pitch']['rank_corr_leftover_vs_tare']:+.2f}", fontsize=9)
    axes[2].scatter(ptw.iloc[:, 1], ptw.iloc[:, 0], s=25)
    axes[2].set_xlabel("tare gap inside a twin pair (kg)")
    axes[2].set_ylabel("higher-ring pitch gap inside the pair (Hz)")
    axes[2].set_title(f"twin pairs: pitch gap vs tare gap, rank corr {r_tw[0]:+.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "plots" / "T3_leftover_vs_tare.png", dpi=115)
    plt.close(fig)

    # ---------------------------------------------------------------- write TWINS.md
    L = []
    P = L.append
    P("# Twin cylinders: same level, what else is the same?\n")
    P(f"{n} cylinders, spots {spots[0]} to {spots[-1]}. Level y = (gross - tare) / 14.2 in % of a full cylinder. **Twins** = two cylinders whose level differs by at most {thr:g} points "
      f"({thr * 0.142:.2f} kg of gas), which gives **{npairs} twin pairs** out of {n * (n - 1) // 2} possible pairs. Generated by `analysis_twins.py`.\n")
    P("## 1. The twin pairs\n")
    P(A.md(pairs, 1, index=False) + "\n")
    P(f"The line through all cylinders has a slope of {slope_hi:+.2f} Hz per point of level for the higher ring, so a level gap of {thr:g} points should by itself shift the higher-ring pitch by about "
      f"{abs(slope_hi) * thr:.0f} Hz. The actual higher-ring pitch gap inside twin pairs has median **{pairs.iloc[:, 5].median():.0f} Hz**, against a median of **{allp.higher.median():.0f} Hz** for random pairs "
      f"(lower ring: {pairs.iloc[:, 6].median():.0f} Hz in twins, {allp.lower.median():.0f} Hz for random pairs). So even cylinders with the same gas differ by about "
      f"{pairs.iloc[:, 5].median() / max(abs(slope_hi), 1e-9):.0f} points of level in pitch terms: that is the noise floor that cylinder-to-cylinder differences put on any pitch-based reading.\n")
    P("## 2. Which features agree in twins?\n")
    P("For every cylinder-level descriptor: the average difference inside twin pairs divided by the average difference over all pairs (both in units of the descriptor's spread). "
      "1 means the descriptor ignores the level; a small number means cylinders of the same level look alike. The p-value shuffles the levels among the cylinders "
      f"{N_PERM:,} times and re-finds the twins each time. About {len(cols)} descriptors are listed, so a few p-values below 0.05 are expected by luck; descriptors of one feature are near-copies of each other.\n")
    Tt = T.copy()
    Tt["p (levels shuffled)"] = Tt["p (levels shuffled)"].map(pf)
    P("Ten best and five worst:\n")
    P(A.md(pd.concat([Tt.head(10), Tt.tail(5)]), 2, index_name="descriptor") + "\n")
    P("## 3. Do twins have the same whole sweep (pattern along the height)?\n")
    P("Same ratio, but for the distance between two cylinders' whole sweeps (the five main features at every spot):\n")
    P(A.md(TF, 2, index_name="fingerprint") + "\n")
    P("## 3b. Are the twins the most alike (most correlated) pairs of all?\n")
    P(f"Two ways to read your question. (1) Rank all {n * (n - 1) // 2} pairs of cylinders from most alike to least alike and see where the twin pairs fall (average percentile: 50 would mean no information, 1 would mean the twins are the most alike pairs). "
      f"(2) Take the {K} most alike pairs and count how many are twins, and how far apart in level they are. 'Alike' is measured three ways: the two ring pitches, the whole sweep in absolute values, and the shape of the sweep alone "
      "(correlation between two cylinders' shape-only sweeps; this is the most literal 'most correlated').\n")
    P(A.md(TRK, 2, index_name="similarity measured by") + "\n")
    P("## 4. Is the leftover difference between twins explained by tare?\n")
    P("After removing what the level explains (a straight line of pitch on level), the pitch that is left over is the individual cylinder. Does it follow the stamped tare or the clock time of the recording?\n")
    P(A.md(TR, 2, index_name="ring") + "\n")
    P(f"Inside twin pairs: rank correlation between the pitch gap and the tare gap is {r_tw[0]:+.2f} ({len(ptw)} pairs, overlapping, so descriptive only).\n")
    P("If the stamped tare were typed in as a second input, does the held-out error drop? (leave-one-cylinder-out, plain straight-line models):\n")
    P(A.md(TE, 2, index_name="model") + "\n")
    P("Pictures: `plots/T1_twin_pairs.png` (the closest pairs, sweep by sweep), `plots/T2_twin_ratio.png`, `plots/T3_leftover_vs_tare.png`.\n")
    interp = out / "twins_interpretation.md"
    P("## 5. Interpretation\n")
    P(interp.read_text() if interp.exists() else "_No twins_interpretation.md found._")
    (out / "TWINS.md").write_text("\n".join(L) + "\n")
    print("wrote TWINS.md")


if __name__ == "__main__":
    main()
