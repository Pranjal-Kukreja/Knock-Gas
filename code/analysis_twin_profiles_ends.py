#!/usr/bin/env python3
"""Twins at the ends only (below 30 % and above 65 %), fixed cylinder pool. Twin window: 6 points (and 3 points as a stricter check)."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import itertools, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; POOL = HERE.parent / "features"; OUT = HERE / "twin_profiles"
D = pd.read_csv(POOL / "features_per_folder.csv", index_col=0).sort_values("level_pct"); names = list(D.index); y = D.level_pct.values.astype(float); n = len(D)
SPOT = pd.read_csv(POOL / "features_per_spot.csv"); KX = pd.read_csv(POOL / "extra_knock_features.csv")
KXs = KX.groupby(["folder", "spot"]).mean(numeric_only=True).drop(columns=["id"]).reset_index()
main5 = {"lower_ring_hz_mean": "lower ring pitch", "higher_ring_hz_mean": "higher ring pitch", "lower_ring_fade_db_s_mean": "lower ring fade",
         "higher_ring_fade_db_s_mean": "higher ring fade", "ring_diff_db_mean": "higher-minus-lower ring strength"}
def prof(df, col): return df.pivot(index="folder", columns="spot", values=col).loc[names].values
PROF = {c: prof(SPOT, c) for c in SPOT.columns if c.endswith("_mean") and c not in ("peak_dbfs_mean", "snr_db_mean")}
PROF.update({c: prof(KXs, c) for c in KXs.columns if c not in ("folder", "spot")})
def leftover(P):
    sd = P.std(1, keepdims=True); Z = (P - P.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1); return Z - Z.mean(0)
LEFT = {c: leftover(P) for c, P in PROF.items() if not np.isnan(P).any() and (P.std(1) > 0).all()}
E1 = pd.read_csv(POOL / "extra_features_per_cylinder.csv", index_col=0).loc[names]
old = [c for c in D.columns if "__" in c and not c.endswith("_kind") and D[c].dtype != object and D[c].notna().all() and D[c].nunique() > 1]
CYL = D[old].join(E1); CYL = CYL.loc[:, CYL.notna().all() & (CYL.std() > 0)]; CYLZ = ((CYL - CYL.mean()) / CYL.std()).values; cyl_cols = list(CYL.columns)
rng = np.random.default_rng(8)
def end_analysis(label, members, W, NP=3000):
    idx = np.array(members); m = len(idx); li, lj = np.triu_indices(m, 1); I, J = idx[li], idx[lj]
    def twins(yy): return np.abs(yy[li] - yy[lj]) <= W            # yy: levels of the end cylinders in 'idx' order
    yl = y[idx]; tw = twins(yl); print(f"\n##### {label}: {m} cylinders, {len(li)} pairs, twin window {W} points -> {int(tw.sum())} twin pairs")
    perms = [rng.permutation(m) for _ in range(NP)]; tw_p = [twins(yl[p]) for p in perms]
    out = []
    def test(dist, name, kind):
        obs = dist[tw].mean() / dist.mean(); null = np.array([dist[t].mean() / dist.mean() for t in tw_p if t.sum() > 0]); out.append(dict(feature=name, kind=kind, twin_ratio=obs, p=float(np.mean(null <= obs))))
    for c, L in LEFT.items(): test(np.sqrt(((L[I] - L[J]) ** 2).mean(1)), c, "shape along height")
    for k, c in enumerate(cyl_cols): test(np.abs(CYLZ[I, k] - CYLZ[J, k]), c, "cylinder average")
    comb = sum(np.sqrt(((LEFT[c][I] - LEFT[c][J]) ** 2).mean(1)) ** 2 for c in main5) ** .5; test(comb, "the 5 features of the picture, shape together", "shape along height (combined)")
    R = pd.DataFrame(out).sort_values("p"); R["twin_pairs"] = int(tw.sum()); R.to_csv(OUT / f"ends_{label.split()[0]}_W{int(W)}.csv", index=False)
    for kd in ("shape along height", "cylinder average"):
        s = R[R.kind == kd]; print(f"  {kd}: {len(s)} features tested; p<0.05 for {int((s.p < 0.05).sum())} (chance ~{0.05 * len(s):.1f}); p<0.01 for {int((s.p < 0.01).sum())} (chance ~{0.01 * len(s):.1f})"); print(s.head(6)[["feature", "twin_ratio", "p"]].round(3).to_string(index=False))
    print("  combined 5-feature shape:", R[R.kind.str.contains("combined")][["twin_ratio", "p"]].round(3).to_dict("records")[0])
    return I[tw], J[tw]
low = np.where(y < 30)[0]; high = np.where(y > 65)[0]
lowT = end_analysis("low end (<30 %)", low, 6.0); highT6 = end_analysis("high end (>65 %)", high, 6.0); highT3 = end_analysis("high end (>65 %)", high, 3.0)
# ---------------- figures
def fig_pairs(pairs, title, fname, rawpitch=True):
    pairs = sorted(pairs, key=lambda ab: abs(y[ab[0]] - y[ab[1]])); r = len(pairs)
    fig, ax = plt.subplots(r, 5, figsize=(18, 2.9 * r + .8), squeeze=False)
    for k, (a, b) in enumerate(pairs):
        for c_, (col, ttl) in enumerate(main5.items()):
            L = LEFT[col]; a_ = ax[k, c_]
            for i in range(n):
                if i not in (a, b): a_.plot(range(1, 6), L[i], color="0.82", lw=.6)
            a_.plot(range(1, 6), L[a], color="tab:red", lw=2.4, marker="o", label=f"{names[a]} {y[a]:.1f} %"); a_.plot(range(1, 6), L[b], color="tab:blue", lw=2.4, marker="o", label=f"{names[b]} {y[b]:.1f} %")
            a_.axhline(0, color="k", lw=.4); a_.set_xticks(range(1, 6))
            if k == 0: a_.set_title(ttl, fontsize=10)
            if c_ == 0: a_.legend(fontsize=8, loc="lower left"); a_.set_ylabel("leftover shape (z)")
    fig.suptitle(title, fontsize=11); plt.tight_layout(rect=[0, 0, 1, .97]); plt.savefig(OUT / fname, dpi=90); plt.close()
def fig_raw(pairs, members, title, fname):
    pairs = sorted(pairs, key=lambda ab: abs(y[ab[0]] - y[ab[1]])); cols = ["lower_ring_hz_mean", "higher_ring_hz_mean", "lower_ring_fade_db_s_mean", "higher_ring_fade_db_s_mean", "ring_diff_db_mean"]
    pal = plt.cm.tab20(np.linspace(0, 1, 2 * len(pairs)))
    fig, ax = plt.subplots(1, 5, figsize=(18, 4)); 
    for c_, col in enumerate(cols):
        for i in members: ax[c_].plot(range(1, 6), PROF[col][i], color="0.85", lw=.8)
        for k, (a, b) in enumerate(pairs):
            ax[c_].plot(range(1, 6), PROF[col][a], color=pal[2 * k], lw=1.8); ax[c_].plot(range(1, 6), PROF[col][b], color=pal[2 * k + 1], lw=1.8, ls="--")
        ax[c_].set_title(main5[col] + " (raw values)", fontsize=10); ax[c_].set_xlabel("spot (1 = bottom)"); ax[c_].set_xticks(range(1, 6))
    fig.suptitle(title + "  (grey = every cylinder at this end; each twin pair has one colour, solid and dashed)", fontsize=10); plt.tight_layout(rect=[0, 0, 1, .93]); plt.savefig(OUT / fname, dpi=90); plt.close()
fig_pairs(list(zip(*lowT)), "LOW end (<30 %): all twin pairs (gap <= 6 points). Thick red/blue = the twins, grey = all other cylinders", "E1_low_twins_profiles.png")
hp = list(zip(*highT3)); fig_pairs(hp, "HIGH end (>65 %): twin pairs with gap <= 3 points (the strictest twins)", "E2_high_twins_profiles_3pt.png")
fig_raw(list(zip(*lowT)), low, "LOW end twins, raw profiles", "E3_low_twins_raw.png"); fig_raw(hp, high, "HIGH end twins (gap <= 3), raw profiles", "E4_high_twins_raw.png")
print("\nlow twin pairs:", [(names[a], names[b], round(y[a], 1), round(y[b], 1)) for a, b in zip(*lowT)]); print("high twin pairs (<=3):", [(names[a], names[b], round(y[a], 1), round(y[b], 1)) for a, b in zip(*highT3)])
# ---------------- inside each end: does the shape change with level? (all cylinders at that end, not only twins)
from scipy import stats
for label, mem in (("LOW", low), ("HIGH", high)):
    rows = []
    for c, L in LEFT.items():
        rr = [stats.spearmanr(L[mem][:, s], y[mem])[0] for s in range(5)]; rows.append((c, max(rr, key=abs), int(np.argmax(np.abs(rr))) + 1))
    S = pd.DataFrame(rows, columns=["feature", "rho", "spot"]).set_index("feature").sort_values("rho", key=abs, ascending=False)
    null = [max(abs(stats.spearmanr(L[mem][:, s], rng.permutation(y[mem]))[0]) for L in LEFT.values() for s in range(5)) for _ in range(200)]
    print(f"\n{LABEL if False else label} end (n={len(mem)}): strongest link between the shape at ONE spot and level (best of {len(LEFT) * 5} feature-spot cells):"); print(S.head(5).round(2).to_string()); print(f"   chance: best cell reaches {np.percentile(null, 95):.2f} in 95 % of shuffles")
