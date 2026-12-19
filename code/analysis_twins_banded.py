#!/usr/bin/env python3
"""Twins with a band-dependent window, on the cylinder pool (held-out test cylinders are not used).
Pair is assigned to a band by the mean level of the two cylinders: low < 30 %, middle 30-65 %, high > 65 %.
Twin window: 3 points in the middle, W points (5, 6, 7 tried) in low and high. Cylinders from different bands are never twins unless the pair mean falls in a band and the gap is within that band's window."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE.parent / "features" / "features_per_folder.csv", index_col=0).sort_values("level_pct"); y = D.level_pct.values.astype(float)
cols = [c for c in D.columns if "__" in c and not c.endswith("_kind") and D[c].dtype != object and D[c].notna().all() and D[c].nunique() > 1]
X = (D[cols] / D[cols].std()).values; n = len(y); I, J = np.triu_indices(n, 1)
HI, LO = cols.index("higher_ring_hz__mean"), cols.index("lower_ring_hz__mean")
rng = np.random.default_rng(11); NP = 2000
def band(m): return np.where(m < 30, 0, np.where(m > 65, 2, 1))      # 0 low, 1 middle, 2 high
def twins(yy, W):
    dy = np.abs(yy[I] - yy[J]); b = band((yy[I] + yy[J]) / 2); thr = np.where(b == 1, 3.0, W)
    return dy <= thr, b
def ratios(yy, W):
    """twin ratio per feature for: all twins, low-band twins, high-band twins, plus counts"""
    m, b = twins(yy, W); d = np.abs(X[I] - X[J]); out = []
    for sel in (m, m & (b == 0), m & (b == 2), m & (b == 1)):
        out.append(d[sel].mean(0) / d.mean(0) if sel.sum() else np.full(X.shape[1], np.nan))
    return out, [int(s.sum()) for s in (m, m & (b == 0), m & (b == 2), m & (b == 1))]
lines = ["# Twins with a wider window at the ends (cylinder pool)\n",
         "Window: 3 points in the middle band (30-65 %), W points below 30 % and above 65 %. A pair belongs to the band of its mean level.\n"]
allrows = {}
for W in (5, 6, 7):
    obs, cnt = ratios(y, W); total_pairs = len(I)
    null = [ratios(y[rng.permutation(n)], W)[0] for _ in range(NP)]
    rows = []
    for k, nm in enumerate(["all twins", "low twins (<30 %)", "high twins (>65 %)", "middle twins (30-65 %)"]):
        nl = np.array([z[k] for z in null])
        p = np.array([np.nanmean(nl[:, f] <= obs[k][f] + 1e-12) if np.isfinite(obs[k][f]) else np.nan for f in range(len(cols))])
        for f, c in enumerate(cols): rows.append(dict(W=W, group=nm, feature=c, ratio=obs[k][f], p=p[f], n_pairs=cnt[k]))
    R = pd.DataFrame(rows); allrows[W] = R
    lines.append(f"## Window W = {W} points at the ends\n")
    lines.append(f"Twin pairs: {cnt[0]} of {total_pairs} ({cnt[0] / total_pairs * 100:.1f} %): {cnt[1]} low, {cnt[3]} middle, {cnt[2]} high.\n")
    for g in ["all twins", "low twins (<30 %)", "high twins (>65 %)"]:
        r = R[R.group == g].dropna().sort_values("ratio").head(6)
        lines.append(f"**{g}** ({int(R[R.group == g].n_pairs.iloc[0])} pairs) - six most twin-like features (ratio 1 = no better than random pairs):\n")
        lines.append("| feature | twin ratio | p (levels shuffled) |\n|---|---|---|")
        lines += [f"| {a.feature} | {a.ratio:.2f} | {a.p:.3f} |" for a in r.itertuples()]
        lines.append("")
# pitch gap in Hz for twins vs random pairs, by band, W=6
m, b = twins(y, 6)
lines.append("## Typical pitch gap (higher ring, Hz) between twins vs. other pairs, W = 6\n")
lines.append("| group | pairs | median gap, twins (Hz) | median gap, all pairs in that band (Hz) |\n|---|---|---|---|")
dh = np.abs(D.higher_ring_hz__mean.values[I] - D.higher_ring_hz__mean.values[J])
for nm, bb in (("low", 0), ("middle", 1), ("high", 2)):
    s = m & (b == bb); a = b == bb
    lines.append(f"| {nm} | {s.sum()} | {np.median(dh[s]) if s.sum() else np.nan:.0f} | {np.median(dh[a]):.0f} |")
lines.append("")
# inside each end, what moves with level? (rank correlation, tiny n: caution)
lines.append("## Inside each end: rank correlation of the cylinder averages with level (tiny groups, hints only)\n")
for nm, mk in (("low (<30 %)", y < 30), ("high (>65 %)", y > 65), ("middle (30-65 %)", (y >= 30) & (y <= 65))):
    Dg, yg = D[mk], y[mk]; rr = pd.Series({c: stats.spearmanr(Dg[c], yg)[0] for c in cols if c.endswith("__mean")}).sort_values(key=abs, ascending=False)
    lines.append(f"**{nm}**, n = {mk.sum()}: " + ", ".join(f"{c.replace('__mean', '')} {v:+.2f}" for c, v in rr.head(4).items()) + "  \n")
(HERE / "TWINS_BANDED.md").write_text("\n".join(lines)); pd.concat(allrows.values()).to_csv(HERE / "twins_banded_ratios.csv", index=False)
print("\n".join(lines))
