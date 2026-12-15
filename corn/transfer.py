"""Paired comparison: same corn model, with or without earlier related-market training."""
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn

from .clean import illiquid, require
from .data import quotes, build
from .optimize import robust_scale
from .residual import OUT, paired, summary
from .run import LOOKBACK, SEEDS, YEARS, split_masks
from .stationary import local_panel, prior_z

SYMBOLS = ["C0", "CS0", "M0", "Y0", "JD0"]


def market_inputs(q):
    """End-of-session features, with scale differences removed before pooling."""
    r = q.c/q.o-1
    good = q.v.notna() & ~illiquid(q)
    masked = r.where(good)
    risk = masked.shift(1).rolling(20,min_periods=12).std().clip(lower=.0005)
    x = pd.DataFrame(index=q.index)
    x["body"] = masked/risk
    x["location"] = ((2*q.c-q.h-q.l)/(q.h-q.l).replace(0,np.nan)).where(good)
    for n in (3,5,20):
        x[f"move{n}"] = masked.rolling(n,min_periods=n-1).sum()/(np.sqrt(n)*risk)
    x["range"] = prior_z(((q.h-q.l)/q.o).where(good))
    x["volume"] = prior_z(np.log(q.v.where(good)))
    x["interest"] = prior_z(np.log1p(q.p.where(good)).diff())
    x["missing"] = (~good).astype(float)
    return x.clip(-4,4).fillna(0.0),r,good


def market_samples(dates):
    inputs = {s: market_inputs(quotes(s).reindex(dates)) for s in SYMBOLS}
    common = pd.concat([v[0].move5 for v in inputs.values()],axis=1).median(axis=1)
    samples = {}
    for symbol,(x,r,good) in inputs.items():
        x["relative"] = (x.move5-common).clip(-4,4)
        # Sign is known at prediction time. Never use the target day's return in the window.
        side = np.sign(r.shift().rolling(5).sum())
        z = torch.tensor(x.shift().iloc[45:].values,dtype=torch.float32)
        z = z.unfold(0,LOOKBACK,1).transpose(1,2).contiguous()
        index = dates[45+LOOKBACK-1:]
        side = side.loc[index].fillna(0).to_numpy()
        z[:,:,:5] *= torch.tensor(side,dtype=torch.float32)[:,None,None]
        z[:,:,-1] *= torch.tensor(side,dtype=torch.float32)[:,None]
        target = side*r.loc[index].fillna(0).to_numpy()
        if symbol!="C0":
            target[~good.loc[index].to_numpy()] = 0
        samples[symbol] = (z,target,side)
    return samples


class Continuation(nn.Module):
    """Shared sequence representation, plus a corn-specific external-factor head."""
    def __init__(self, features, context):
        super().__init__()
        self.encoder = nn.LSTM(features,12,batch_first=True)
        self.score = nn.Linear(12,1)
        self.shared = nn.Linear(12,1)
        self.local = nn.Sequential(nn.Linear(context+12,8),nn.Tanh(),nn.Linear(8,1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, x, context=None):
        states,_ = self.encoder(x)
        weights = self.score(states).softmax(dim=1)
        h = (weights*states).sum(1)
        logits = self.shared(h)
        if context is not None:
            logits = logits + self.local(torch.cat([h,context],1))
        return logits.squeeze(1)


def epoch(net, optimizer, x, y, context=None):
    net.train()
    for i in torch.randperm(len(x)).split(64):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[i],None if context is None else context[i]), y[i])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()


def datasets(samples, train):
    # Never pretrain on a validation or test date, even for another commodity.
    xs, ys = [], []
    for key in SYMBOLS[1:]:
        z,y,_ = samples[key]
        use = train & (y!=0)
        xs.append(z[use])
        ys.append(torch.tensor(y[use]>0,dtype=torch.float32))
    return torch.cat(xs),torch.cat(ys)


def fit_one(samples, context, split, seed, pool=None):
    torch.manual_seed(seed)
    x, y, _ = samples["C0"]
    tr,va,te = split
    model = Continuation(x.shape[2],context.shape[1])
    if pool is not None:
        first = torch.optim.Adam(model.parameters(),lr=.003)
        for _ in range(3):
            epoch(model,first,*pool)
    # Match the corn training minibatch order across the two variants.
    torch.manual_seed(seed+1000)
    opt = torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.0001)
    yt = torch.tensor(y>0,dtype=torch.float32)
    train, valid = tr&(y!=0), va&(y!=0)
    best, chosen = np.inf, 0
    for step in range(1,15):
        epoch(model,opt,x[train],yt[train],context[train])
        model.eval()
        with torch.no_grad():
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[valid],context[valid]),yt[valid]).item()
        if loss<best:
            best,chosen,state = loss,step,copy.deepcopy(model.state_dict())
        elif step-chosen>=4:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        return (model(x[va],context[va]).sigmoid().numpy(),
                model(x[te],context[te]).sigmoid().numpy(),chosen)


def reversal_gate(validation, actual, forecasts):
    threshold = float(np.quantile(validation,.2))
    active = (validation<=threshold)&(actual!=0)
    rate = float((actual[active]<0).mean()) if active.any() else 0.
    return (forecasts<=threshold)&(rate>.5),threshold,rate


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw,labels,groups = build(enhanced=True)
    panel,_ = local_panel(raw,groups)
    data = market_samples(raw.index)
    target = data["C0"][1]
    side = data["C0"][2]
    dates = raw.index[45+LOOKBACK-1:]
    daily = pd.read_csv(OUT/"daily.csv",index_col=0,parse_dates=True)
    require(daily.index.equals(dates[dates.year>=2019]),"Different sessions")
    require(np.array_equal(daily.momentum,side[dates.year>=2019]),"Different momentum")
    require(np.allclose(labels.loc[daily.index,"y"],daily.y,atol=1e-10),"Different target")
    logs = []
    for year in YEARS:
        split = split_masks(dates,year)
        tr,va,te = split
        f = panel.iloc[45:]
        context = torch.tensor(robust_scale(f,f.index.year<year-1)[LOOKBACK-1:,12:])
        pool = datasets(data,tr)
        for key,source in [("D1",None),("D2",pool)]:
            runs = [fit_one(data,context,split,seed,source) for seed in SEEDS]
            v,t = [np.mean([r[j] for r in runs],axis=0) for j in [0,1]]
            idx = dates[te]
            daily.loc[idx,key+"_continue"] = t
            daily.loc[idx,key] = side[te]*np.where(t>=.5,1,-1)
            rev,cutoff,rate = reversal_gate(v,target[va],t)
            if key=="D2":
                daily.loc[idx,"D3"] = side[te]*np.where(rev,-1,1)
            logs.append([year,key,len(source[0]) if source is not None else 0,
                         int((tr&(target!=0)).sum()),*[r[2] for r in runs],cutoff,rate])
        print("Completed",year,flush=True)
    daily.to_csv(OUT/"transfer.csv",index_label="date",float_format="%.12f")
    pd.DataFrame(logs,columns=["year","model","pretrain","corn_train","seed17","seed43",
                               "seed89","q20","validation_reversal"]).to_csv(
                                   OUT/"transfer_folds.csv",index=False)
    scores = summary(daily,["D1","D2","D3"])
    pairs = paired(daily,[("D2","D1"),("D2","A2"),("D2","momentum"),("D3","momentum")])
    scores.to_csv(OUT/"transfer_scores.csv",index=False,float_format="%.10f")
    pairs.to_csv(OUT/"transfer_pairs.csv",index=False,float_format="%.10f")
    print(scores[scores.period=="all"].to_string(index=False))
    print(pairs.to_string(index=False))


if __name__=="__main__":
    main()
