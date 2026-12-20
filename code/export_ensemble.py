#!/usr/bin/env python3
"""Fit the ensemble (average of the pitch line, a Gaussian process and the 3 nearest cylinders) on the 26 selected cylinders
and write it as plain numbers to app/ensemble.js, so the phone computes exactly what this script computes.

    python export_ensemble.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ensemble_study as E

D = pd.read_csv(E.FEAT / "features_per_folder.csv", index_col=0)
X = D[[E.HI, E.LO]]; y = D.level_pct.values.astype(float)
line = E.Line([E.HI]).fit(X, y)
gp = E.Sk(E.gp([E.HI, E.LO]), [E.HI, E.LO]).fit(X, y)
sc, g = gp.m.steps[0][1], gp.m.steps[1][1]
p = g.kernel_.get_params()
Xs = sc.transform(X)
model = {
    "line": {"intercept": float(line.m.intercept_), "slope": float(line.m.coef_[0])},
    "mean": sc.mean_.tolist(), "sd": sc.scale_.tolist(),
    "cylinders": [[round(float(a), 3), round(float(b), 3), round(float(c), 3)] for a, b, c in zip(X[E.HI], X[E.LO], y)],
    "gp": {"c1": p["k1__k1__k1__constant_value"], "s0": p["k1__k1__k2__sigma_0"], "c2": p["k1__k2__k1__constant_value"],
           "length": p["k1__k2__k2__length_scale"], "noise": p["k2__noise_level"],
           "alpha": g.alpha_.ravel().tolist(), "ymean": float(np.ravel(g._y_train_mean)[0]), "ystd": float(np.ravel(g._y_train_std)[0]),
           "Xs": Xs.tolist()},
}
print({k: v for k, v in model["gp"].items() if k not in ("alpha", "Xs")}, model["line"])
js = ("/* Written by code/export_ensemble.py. Do not edit by hand. */\n"
      "const ENSEMBLE = " + json.dumps(model, separators=(",", ":")) + ";\n")
(HERE.parent / "app" / "ensemble.js").write_text(js)
