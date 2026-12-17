"""Generate a SYNTHETIC stand-in for the digit dataset.

The real file (not redistributed) has 42,000 rows: a `label` column (0-9) plus 45 pixel
columns that were selected out of the 784 pixels of a 28x28 image.  This script draws each
pixel independently from per-class statistics stored in `synthetic_params.json`
(probability that the pixel is non-zero, and mean/std of its value when it is).  No real
row is stored or reproduced.

Because pixels are drawn independently, the synthetic data is NOT a realistic image
dataset: use it to run the notebook end to end, not to draw conclusions.

    python data/make_synthetic_data.py                 # 6,000 rows -> data/synthetic_digits.csv
    python data/make_synthetic_data.py --rows 42000 --seed 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def generate(n_rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    params = json.loads((HERE / "synthetic_params.json").read_text())
    rng = np.random.default_rng(seed)
    cols = params["pixel_columns"]
    labels = rng.choice(10, size=n_rows, p=np.array(params["class_share"]) / sum(params["class_share"]))
    X = np.zeros((n_rows, len(cols)), dtype=np.int64)
    for k in range(10):
        idx = np.where(labels == k)[0]
        st = params["classes"][str(k)]
        p, mu, sd = (np.array(st[key]) for key in ("p_nonzero", "mean_nonzero", "std_nonzero"))
        on = rng.random((len(idx), len(cols))) < p
        vals = np.clip(rng.normal(mu, np.maximum(sd, 1e-6), size=(len(idx), len(cols))), 1, 255)
        X[idx] = np.where(on, vals, 0).round().astype(np.int64)
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "label", labels.astype(np.int64))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE / "synthetic_digits.csv"))
    a = ap.parse_args()
    df = generate(a.rows, a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {df.shape[0]} rows x {df.shape[1]} columns (SYNTHETIC)")
