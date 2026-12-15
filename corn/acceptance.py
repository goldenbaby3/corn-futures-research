"""Recalculate the full-session acceptance metric without selecting any subset."""
from pathlib import Path
import math

import numpy as np
import pandas as pd

from .clean import require

ROOT = Path("results")
TARGET = .65


def read(name):
    return pd.read_csv(ROOT/name, index_col="date",parse_dates=["date"])


def collect():
    original = read("predictions.csv")
    a = read("optimization/directions.csv")
    b = read("optimization/plain_daily.csv")
    new = read("residual/transfer.csv")
    for df in (a,b,new):
        require(df.index.equals(original.index) and df.index.is_unique, "Dates changed")
        require(np.allclose(df.y,original.y,atol=1e-10,rtol=0), "Outcomes changed")
    require(len(a)==1213 and a.index.is_monotonic_increasing, "Unexpected test window")
    names = ["momentum","up","A0","A1","A2","A3","A4","A5","V","A6","A7","A8"]
    directions = a[names].copy()
    directions["B0"] = b.direction
    for model in ["Ridge","LSTM","LSTM-all"]:
        directions[model] = np.sign(original[model])
    for model in ["C1","C2","C3","C4","D1","D2","D3"]:
        directions[model] = new[model]
    require(directions.isin([-1,1]).all().all(), "All dates must have a direction")
    return original.y,directions


def grade(y, directions):
    require(y.index.equals(directions.index) and y.notna().all(), "Invalid labels")
    require(directions.isin([-1,1]).all().all(), "Abstentions forbidden")
    required = math.ceil(TARGET*len(y))
    rows = []
    for name,side in directions.items():
        correct = int((y*side>0).sum())
        directional = int(y.ne(0).sum())
        rows.append(dict(model=name,sessions=len(y),flat=len(y)-directional,correct=correct,
                         strict_accuracy=correct/len(y),required=required,
                         shortfall=max(0,required-correct),passed=correct>=required,
                         nonflat=directional,nonflat_accuracy=correct/directional))
    return pd.DataFrame(rows)


def main():
    y,model = collect()
    result = grade(y, model)
    result.to_csv(ROOT/"all_sessions.csv",index=False,float_format="%.10f")
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
