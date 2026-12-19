#!/usr/bin/env python3
"""
Blind test on new cylinders: fit on the feature table, predict from audio only, score once.

    python blind_test.py predict EXPORT.zip [EXPORT.zip ...] [--out DIR]
    python blind_test.py score   labels.csv [--out DIR]          # labels.csv: cylinder,true_level_pct

predict never reads weight_kg, notes, level or cylinder columns. It writes predictions.csv and its sha256, so the
predictions are frozen before anyone looks at the answers. score refuses to run if predictions.csv changed.

Models (all fitted on features/features_per_folder.csv):
  line on the higher-ring pitch, line on both ring pitches, 3 nearest cylinders (both pitches), the training average.
"""
import argparse
import hashlib
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A

LABEL_COLUMNS = {"weight_kg", "notes", "level", "cylinder"}
HI, LO = "higher_ring_hz__mean", "lower_ring_hz__mean"


def load_label_blind(zip_path, scratch):
    name = Path(zip_path).stem
    dest = Path(scratch) / name
    if not dest.exists():
        dest.mkdir(parents=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
    folder = dest if (dest / "knocks.csv").exists() else sorted(dest.rglob("knocks.csv"))[0].parent
    df = pd.read_csv(folder / "knocks.csv", usecols=lambda c: c not in LABEL_COLUMNS, dtype=str, keep_default_na=False)
    for c in ("id", "spot", "snr_db"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["gas_kg"] = df["gross_kg"] = df["tare_kg"] = np.nan          # placeholders: labels are never read here
    df["folder"] = name
    return name, folder, df


def predict(zips, out):
    D = pd.read_csv(HERE.parent / "features" / "features_per_folder.csv", index_col=0)
    y = D.level_pct.values.astype(float)
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        for z in zips:
            name, folder, df = load_label_blind(z, scratch)
            sel, _ = A.select_knocks(df)
            clips, modes, _, _, _ = A.prepare_folder(folder, sel)
            matched, _ = A.match_modes({name: modes})
            lo, hi = matched[name]
            if lo is None or hi is None:
                print(f"WARNING {name}: could not find both rings")
                rows.append({"cylinder": name})
                continue
            f = A.compute_features(name, clips, modes, lo, hi)
            rows.append({"cylinder": name, "knocks_used": len(sel),
                         LO: A.descriptor_value(f, "lower_ring_hz", "mean"), HI: A.descriptor_value(f, "higher_ring_hz", "mean")})
    P = pd.DataFrame(rows).set_index("cylinder")
    ok = P[[LO, HI]].notna().all(axis=1)
    X = P.loc[ok, [LO, HI]]
    P.loc[ok, "pred_line_higher_pitch"] = LinearRegression().fit(D[[HI]], y).predict(X[[HI]])
    P.loc[ok, "pred_line_both_pitches"] = LinearRegression().fit(D[[HI, LO]], y).predict(X[[HI, LO]])
    mu, sd = D[[HI, LO]].mean(), D[[HI, LO]].std()
    P.loc[ok, "pred_3_nearest"] = KNeighborsRegressor(3).fit((D[[HI, LO]] - mu) / sd, y).predict((X[[HI, LO]] - mu) / sd)
    P["pred_baseline_average"] = y.mean()
    out.mkdir(parents=True, exist_ok=True)
    P.to_csv(out / "predictions.csv")
    h = hashlib.sha256((out / "predictions.csv").read_bytes()).hexdigest()
    (out / "predictions.sha256").write_text(h + "\n")
    print(P.round(1).to_string())
    print("sha256", h)


def score(labels_csv, out):
    P = pd.read_csv(out / "predictions.csv", index_col=0)
    h = hashlib.sha256((out / "predictions.csv").read_bytes()).hexdigest()
    assert h == (out / "predictions.sha256").read_text().strip(), "predictions changed after they were frozen"
    Y = pd.read_csv(labels_csv, index_col=0)
    R = P.join(Y[["true_level_pct"]])
    preds = [c for c in R.columns if c.startswith("pred_")]
    table = pd.DataFrame({c: {"mean abs error (points of % full)": (R[c] - R.true_level_pct).abs().mean(),
                             "in kg of gas": (R[c] - R.true_level_pct).abs().mean() * 0.142} for c in preds}).T
    R.to_csv(out / "scored.csv")
    print(R.round(1).to_string())
    print(table.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["predict", "score"])
    ap.add_argument("items", nargs="+")
    ap.add_argument("--out", default="blind_test_out")
    a = ap.parse_args()
    out = Path(a.out)
    predict(a.items, out) if a.step == "predict" else score(a.items[0], out)
