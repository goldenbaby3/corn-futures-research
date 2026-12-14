"""Expanding-window evaluation. Run from the repository root."""
import argparse
import hashlib
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .data import build
from .models import fit

LOOKBACK = 20
YEARS = range(2019, 2024)
OUT = Path("results")
SEEDS = (17, 43, 89)


def split_masks(dates, year):
    return dates.year < year-1, dates.year == year-1, dates.year == year


def scale(frame, mask):
    # Fit on unique training dates only, before expanding to overlapping windows.
    train = frame.loc[mask]
    median = train.median().fillna(0)
    train = train.fillna(median)
    sd = train.std().replace(0, 1)
    return ((frame.fillna(median)-train.mean())/sd).clip(-5, 5).to_numpy(np.float32)


def evaluate(features, labels, groups, out, quick=False):
    # The first 45 observations warm up all non-trade series.
    features = features.iloc[45:]
    df = labels.reindex(features.index).iloc[LOOKBACK-1:]
    methods = ["LSTM", "LSTM-all", "Attention"]
    if not quick:
        methods += [f"no-{k}" for k in groups if k != "price"]
    y = torch.tensor(df.y.values*100, dtype=torch.float32)
    rows, runs, weights = [], [], []
    for year in YEARS:
        masks = split_masks(df.index, year)
        tr, va, te = masks
        x = scale(features, features.index.year < year-1)
        x = torch.from_numpy(x).unfold(0, LOOKBACK, 1).transpose(1, 2).contiguous()
        actual = df[te].copy()
        actual["zero"] = 0.
        actual["momentum"] = features.loc[actual.index, "sum5"] / 5
        ridge = Ridge(alpha=100).fit(x[tr, -1].numpy(), df.y[tr])
        actual["Ridge"] = ridge.predict(x[te, -1].numpy())
        for method in methods:
            pred, attention = [], []
            for seed in SEEDS[:1] if quick else SEEDS:
                p, w, epoch = fit(method, groups, x, y, masks, seed, 2 if quick else 14)
                pred.append(p)
                if method == "Attention":
                    attention.append(w.mean(axis=0))
                runs.append([year, method, seed, epoch, tr.sum(), va.sum(), te.sum(),
                             np.mean(np.abs(df.y[te].values-p))*1e4])
            actual[method] = np.mean(pred, axis=0)
            if attention:
                weights.append([year, *np.mean(attention, axis=0)])
            print(year, method, flush=True)
        rows.append(actual)
    pd.DataFrame(runs, columns=["year","model","seed","epoch","train","valid","test",
                                "mae_bp"]).to_csv(out/"training.csv", index=False)
    pd.DataFrame(weights, columns=["year"] + [f"lag{i}" for i in range(LOOKBACK,0,-1)]).to_csv(
        out/"attention.csv", index=False)
    results = pd.concat(rows)
    results.index.name = "date"
    results.drop(columns=["open","close","range"]).to_csv(out/"predictions.csv", float_format="%.10f")
    return results


def main():
    from .stats import report
    cli = argparse.ArgumentParser()
    cli.add_argument("--quick", action="store_true")
    cli.add_argument("--lag", type=int, default=90, choices=[90, 120])
    args = cli.parse_args()
    out = Path("scratch") if args.quick else OUT
    if args.lag != 90:
        out = out / f"lag{args.lag}"
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, groups = build(args.lag)
    info = {"first": str(x.index.min().date()), "last": str(x.index.max().date()),
            "n": len(x), "groups": groups, "import_lag": args.lag,
            "panel_sha256": hashlib.sha256(pd.concat([x,y],axis=1).to_csv(
                float_format="%.8f",lineterminator="\n").encode()).hexdigest()}
    (out/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    with threadpool_limits(limits=1):
        predictions = evaluate(x, y, groups, out, args.quick)
    report(x, y, predictions, out)


if __name__ == "__main__":
    main()
