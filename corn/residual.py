"""Causal input transforms and a single backbone LSTM with a momentum shortcut."""
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .clean import require
from .data import build
from .models import CornLSTM
from .optimize import robust_scale, run_stage
from .run import YEARS, SEEDS, LOOKBACK, split_masks
from .stationary import local_panel, range_report

OUT = Path("results/residual")


class ResidualLSTM(nn.Module):
    """A2 backbone learns a correction to a bounded five-session momentum score."""
    def __init__(self, inputs, momentum_index):
        super().__init__()
        self.encoder = CornLSTM(inputs, attention=True, hidden=12)
        self.momentum_index = momentum_index

    def forward(self, x):
        correction, _ = self.encoder(x)
        momentum = x[:, -1, self.momentum_index]
        # Fixed weak prior, at most 0.15 log odds. The LSTM can reverse its sign.
        return correction + .15 * torch.tanh(momentum)


def train(x, returns, masks, seed, momentum_index):
    torch.manual_seed(seed)
    tr, va, te = masks
    train_idx = torch.tensor(np.flatnonzero(tr & (returns!=0)))
    valid_idx = torch.tensor(np.flatnonzero(va & (returns!=0)))
    y = torch.tensor(returns>0, dtype=torch.float32)
    positive = y[train_idx].sum()
    require(0 < positive < len(train_idx), "Both classes required")
    weight = (len(train_idx)-positive)/positive
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    model = ResidualLSTM(x.shape[-1],momentum_index)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=.0001)
    best, epoch_id, state = np.inf, 0, None
    for epoch in range(1,15):
        model.train()
        for idx in train_idx[torch.randperm(len(train_idx))].split(64):
            optimizer.zero_grad()
            criterion(model(x[idx]),y[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = criterion(model(x[valid_idx]),y[valid_idx]).item()
        if error < best:
            best, epoch_id = error, epoch
            state = copy.deepcopy(model.state_dict())
        elif epoch-epoch_id >= 4:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        return model(x[va]).sigmoid().numpy(), model(x[te]).sigmoid().numpy(), epoch_id


def threshold(valid, test, span=60):
    """Seed with same-model validation scores, update using past scores only."""
    require(len(valid)>=span, "Validation history too short")
    s = pd.Series(np.r_[valid[-span:],test])
    return s.shift().rolling(span).median().to_numpy()[span:]


def evaluate(panel, labels, groups):
    f = panel.iloc[45:]
    dates = f.index[LOOKBACK-1:]
    y = labels.loc[dates,"y"].to_numpy()
    saved = pd.read_csv("results/optimization/directions.csv",index_col=0,parse_dates=True)
    plain = pd.read_csv("results/optimization/plain_daily.csv",index_col=0,parse_dates=True)
    require(dates[dates.year>=2019].equals(saved.index) and saved.index.equals(plain.index),
            "Baseline date mismatch")
    require(np.allclose(saved.y,y[dates.year>=2019],rtol=0,atol=1e-10), "Baseline labels changed")
    all_days, training = [], []
    for year in YEARS:
        masks = split_masks(dates,year)
        tr, va, te = masks
        arr = robust_scale(f, f.index.year<year-1)
        x = torch.from_numpy(arr).unfold(0,LOOKBACK,1).transpose(1,2).contiguous()
        block = saved.loc[dates[te],["y","momentum","A2"]].copy()
        block["B0"] = plain.loc[block.index,"direction"]
        v1, t1, e1 = run_stage("A2",x,y,groups,masks)
        runs = [train(x,y,masks,seed,f.columns.get_loc("sum5")) for seed in SEEDS]
        v2 = np.mean([r[0] for r in runs],axis=0)
        t2 = np.mean([r[1] for r in runs],axis=0)
        for name,v,t,epochs,rolling in [("C1",v1,t1,e1,"C4"),
                                       ("C2",v2,t2,[r[2] for r in runs],"C3")]:
            cutoff = threshold(v,t)
            require(np.isfinite(t).all() and np.isfinite(cutoff).all(), "Invalid score")
            block[name+"_score"] = t
            block[rolling+"_threshold"] = cutoff
            block[name] = np.where(t>=.5,1,-1)
            block[rolling] = np.where(t>=cutoff,1,-1)
            training.append([year,name,int((tr&(y!=0)).sum()),int((va&(y!=0)).sum()),
                             te.sum(),*epochs,float(v.min()),float(v.max())])
        all_days.append(block)
    cols = ["year","model","train","valid","test",*[f"epoch_{s}" for s in SEEDS],
            "validation_min","validation_max"]
    return pd.concat(all_days),pd.DataFrame(training,columns=cols)


def summary(daily, names=None):
    out = []
    for period,data in [("all",daily),*daily.groupby(daily.index.year)]:
        d = data[data.y!=0]
        up, down = d.y>0, d.y<0
        for name in names or ["B0","A2","momentum","C1","C2","C3","C4"]:
            require(data[name].isin([-1,1]).all(), "No abstentions permitted")
            hit = d[name]*d.y>0
            recall_up, recall_down = hit[up].mean(), hit[down].mean()
            out.append([period,name,len(data),int((data[name]>0).sum()),len(d),
                        int(hit.sum()),hit.mean(),recall_up,recall_down,(recall_up+recall_down)/2])
    return pd.DataFrame(out,columns=["period","model","signals","pred_up","eligible","correct",
                                    "accuracy","up_recall","down_recall","balanced_accuracy"])


def paired(daily, pairs=None):
    """Sample the original session order, keeping flat sessions inside blocks."""
    rng = np.random.default_rng(17)
    n = len(daily)
    i = rng.integers(0,n,(3000,(n+19)//20))
    idx = ((i[:,:,None]+np.arange(20))%n).reshape(len(i),-1)[:,:n]
    scoring = daily.y.to_numpy()!=0
    rows = []
    for candidate,base in pairs or [("C1","A2"),("C2","C1"),("C3","C2"),("C4","C1"),
                           ("C3","A2"),("C3","momentum"),("C3","B0")]:
        diff = ((daily[candidate]*daily.y>0).astype(int)-
                (daily[base]*daily.y>0).astype(int)).to_numpy()
        boot = diff[idx].sum(axis=1)/scoring[idx].sum(axis=1)
        low, high = np.quantile(boot,[.025,.975])
        rows.append([candidate,base,int((diff>0).sum()),int((diff<0).sum()),
                     diff[scoring].mean(),low,high])
    return pd.DataFrame(rows,columns=["candidate","reference","gained","lost","difference","low","high"])


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True,parents=True)
    original,labels,groups = build(enhanced=True)
    panel, years = local_panel(original,groups)
    drift = range_report({"A2":original,"C1":panel},YEARS)
    drift.to_csv(OUT/"feature_drift.csv",index=False,float_format="%.8f")
    print("Reports",len(years),"new season or initial",years.ne(years.shift()).sum())
    with threadpool_limits(limits=1):
        daily, logs = evaluate(panel,labels,groups)
    scores, pairs = summary(daily),paired(daily)
    daily.to_csv(OUT/"daily.csv",index_label="date",float_format="%.12f")
    for table, name in [(logs,"training"),(scores,"scores"),(pairs,"paired")]:
        table.to_csv(OUT/(name+".csv"),index=False,float_format="%.10f")
    print(scores[scores.period=="all"].to_string(index=False))
    print(pairs.to_string(index=False))


if __name__=="__main__":
    main()
