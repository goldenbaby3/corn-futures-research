"""Untuned, single-input LSTM benchmark on the original sessions."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import quotes
from .run import LOOKBACK, YEARS, split_masks
from .clean import require

DEST = Path("results/optimization")


class PlainLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=12, batch_first=True)
        self.head = nn.Linear(12, 1)

    def forward(self, x):
        states, _ = self.lstm(x)
        return self.head(states[:, -1]).squeeze(1)


def examples(returns):
    # Same warmup and first trainable date as the multivariate pipeline.
    # Window for d ends at d-1. Both inputs and target use percentage points.
    past = returns.shift(1).iloc[45:]
    x = torch.tensor(past.to_numpy()*100,dtype=torch.float32)
    x = x.unfold(0,LOOKBACK,1).unsqueeze(-1).contiguous()
    dates = past.index[LOOKBACK-1:]
    y = torch.tensor(returns.loc[dates].to_numpy()*100,dtype=torch.float32)
    return dates, x, y


def train_one(x,y,masks):
    torch.manual_seed(17)
    train, _, test = [torch.tensor(np.flatnonzero(m)) for m in masks]
    model = PlainLSTM()
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.MSELoss()
    for _ in range(10):
        for ids in train[torch.randperm(len(train))].split(64):
            optimizer.zero_grad()
            loss = criterion(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(x[test]).numpy()/100


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    q = quotes("C0")
    r = q.c/q.o-1
    dates, x, y = examples(r)
    reference = pd.read_csv("results/predictions.csv",index_col=0,parse_dates=True)
    frames = []
    for year in YEARS:
        masks = split_masks(dates,year)
        test_dates = dates[masks[-1]]
        prediction = train_one(x,y,masks)
        frames.append(pd.DataFrame({"y":r.loc[test_dates],"plain":prediction}))
    daily = pd.concat(frames)
    require(daily.index.equals(reference.index), "Inconsistent test sessions")
    require(np.allclose(daily.y,reference.y,rtol=0,atol=1e-10), "Inconsistent labels")
    require(np.isfinite(daily.plain).all() and (daily.plain!=0).all(), "Missing direction")
    daily["direction"] = np.sign(daily.plain).astype(int)
    rows = []
    for period,d in [("all",daily), *daily.groupby(daily.index.year)]:
        scored = d[d.y!=0]
        correct = int((scored.direction*scored.y>0).sum())
        rows.append(dict(period=period, signals=len(d),eligible=len(scored),correct=correct,
                         hit=correct/len(scored),pred_up=(d.direction>0).sum(),
                         mae_bp=(d.y-d.plain).abs().mean()*1e4))
    DEST.mkdir(exist_ok=True,parents=True)
    daily.to_csv(DEST/"plain_daily.csv",index_label="date",float_format="%.12f")
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST/"plain_scores.csv",index=False,float_format="%.8f")
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
