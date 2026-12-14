"""Compare fixed preprocessing and classification variants on identical trading days."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from .clean import require
from .data import build
from .models import fit
from .run import split_masks, scale, SEEDS, YEARS, LOOKBACK

OUT = Path("results/optimization")
STAGES = ["A1","A2","A3","A4","A5"]


def robust_scale(x, train):
    """Clip only fast-moving variables using quantiles fitted before validation."""
    q = x.loc[train].iloc[:, :12].quantile([.005, .995])
    clipped = x.copy()
    clipped[q.columns] = x[q.columns].clip(q.iloc[0], q.iloc[1], axis=1)
    return scale(clipped, train)


def sign(scores, stage):
    threshold = 0 if stage=="A1" else .5
    return np.where(scores>=threshold, 1, -1)


def hit(y, side):
    mask = np.asarray(y)!=0
    return (np.sign(np.asarray(y)[mask]) == np.asarray(side)[mask]).mean()


def strongest(val, test):
    cutoff = np.quantile(np.abs(val-.5), .80)
    return np.abs(test-.5)>=cutoff, cutoff


def run_stage(stage, x, y, groups, masks):
    tr, va, te = masks
    if stage == "A5":
        valid_train = tr & (y!=0)
        model = LogisticRegression(C=.01, max_iter=500)
        latest = x[:, -1].numpy()
        model.fit(latest[valid_train], (y[valid_train]>0).astype(int))
        return model.predict_proba(latest[va])[:,1], model.predict_proba(latest[te])[:,1], []
    method = "LSTM-all" if stage=="A4" else "Attention"
    values = torch.tensor(y*100, dtype=torch.float32)
    runs = [fit(method,groups,x,values,masks,seed,14,classify=stage!="A1",validation=True)
            for seed in SEEDS]
    return (np.mean([v for v,_,_ in runs],axis=0), np.mean([p for _,p,_ in runs],axis=0),
            [epoch for _,_,epoch in runs])


def compare():
    base = pd.read_csv("results/predictions.csv", index_col=0, parse_dates=True)
    clean, labels, groups = build(enhanced=True)
    changed, _, _ = build(enhanced=True, changes=True)
    panels = [clean.iloc[45:], changed.iloc[45:]]
    dates = panels[0].index[LOOKBACK-1:]
    y = labels.loc[dates, "y"].to_numpy()
    require(base.index.equals(dates[dates.year>=2019]), "Different test dates")
    require(np.allclose(base.y, y[dates.year>=2019], atol=1e-10, rtol=0), "Labels changed")
    logs, years = [], []
    for year in YEARS:
        masks = split_masks(dates, year)
        _, va, te = masks
        view = base.loc[dates[te]]
        block = pd.DataFrame({"y":view.y, "up":1, "momentum":np.sign(view.momentum),
                              "A0":np.sign(view.Attention)})
        inputs = [torch.from_numpy(robust_scale(x, x.index.year < year-1))
                  .unfold(0, LOOKBACK, 1).transpose(1, 2).contiguous() for x in panels]
        accuracy = {}
        for stage in STAGES:
            x = inputs[0 if stage in ("A1","A2") else 1]
            valid, test, epochs = run_stage(stage, x, y, groups, masks)
            require(np.isfinite(test).all() and np.isfinite(valid).all(), "Invalid predictions")
            accuracy[stage] = hit(y[va], sign(valid,stage))
            block[stage] = sign(test,stage)
            block[stage+"_score"] = test
            cutoff = None
            if stage in ["A2","A3"]:
                selected, cutoff = strongest(valid,test)
                block[stage+"_active"] = selected.astype(int)
            logs.append(dict(year=year, model=stage, valid_hit=accuracy[stage],
                             val_cutoff=cutoff, epochs="|".join(map(str, epochs))))
        choice = max(STAGES, key=accuracy.get)
        block["V"] = block[choice]
        block["chosen"] = choice
        years.append(block)
        print(year, "based on validation:", choice, flush=True)
    return pd.concat(years), pd.DataFrame(logs)


def quarter_masks(dates, quarter):
    period = dates.to_period("Q")
    return period<quarter-4, (period>=quarter-4)&(period<quarter), period==quarter


def followup(daily):
    clean, labels, groups = build(enhanced=True)
    x = clean.iloc[45:]
    dates = x.index[LOOKBACK-1:]
    y = labels.loc[dates, "y"].to_numpy()
    logs = []
    for year in YEARS:
        splits = [("A6", str(year), split_masks(dates,year), 5)]
        for q in pd.period_range(str(year)+"Q1",periods=4,freq="Q"):
            splits.extend([(stage, str(q), quarter_masks(dates,q), window)
                           for stage,window in (("A7",20),("A8",5))])
        for stage, test_period, masks, window in splits:
            tr, va, te = masks
            arr = robust_scale(x, x.index < dates[va][0])
            seq = torch.from_numpy(arr).unfold(0,LOOKBACK,1).transpose(1,2)
            val, test, epochs = run_stage(stage,seq[:,-window:].contiguous(),y,groups,masks)
            daily.loc[dates[te],stage] = sign(test,stage)
            daily.loc[dates[te],stage+"_score"] = test
            logs.append(dict(model=stage,period=test_period,train=tr.sum(),valid=va.sum(),
                             test=te.sum(),valid_hit=hit(y[va],sign(val,stage)),
                             epochs="|".join(map(str, epochs))))
        print("Follow-up",year,flush=True)
    require(daily[["A6","A7","A8"]].isin([-1,1]).all().all(), "Missing direction")
    return pd.DataFrame(logs)


def summarize(d):
    # Circular moving-block resampling of paired correctness differences.
    keep = d.y.ne(0)
    pred = d.loc[keep]
    n = len(pred)
    rng = np.random.default_rng(17)
    starts = rng.integers(0,n,(3000,(n+19)//20))
    idx = ((starts[:,:,None]+np.arange(20))%n).reshape(3000,-1)[:,:n]
    ref = (pred.A0*pred.y>0).astype(int)
    rows = []
    for name in ["up","momentum","A0",*STAGES,"V","A6","A7","A8","A2_active","A3_active"]:
        stage = name.split("_")[0]
        mask = d[name].eq(1) if "_" in name else pd.Series(True,index=d.index)
        low = high = np.nan
        if "_" not in name:
            delta = (pred[stage]*pred.y>0).astype(int)-ref
            low, high = np.quantile(delta.values[idx].mean(axis=1), [.025,.975])
        for year in ["all",*YEARS]:
            part = d if year=="all" else d[d.index.year==year]
            subset = part.loc[mask.reindex(part.index)]
            eligible = subset[subset.y!=0]
            correct = int((eligible.y*eligible[stage]>0).sum())
            up = eligible.y>0
            down = eligible.y<0
            rows.append({"pred_up":(subset[stage]>0).sum(),
                         "actual_up":up.sum(),"actual_down":down.sum(),
                         "up_correct":(up&(eligible[stage]>0)).sum(),
                         "down_correct":(down&(eligible[stage]<0)).sum(),
                         "model":name,"year":year,"signals":len(subset),
                         "coverage":len(subset)/len(part),"eligible":len(eligible),
                         "correct":correct,"hit":correct/len(eligible) if len(eligible) else np.nan,
                         "low_vs_A0":low if year=="all" else np.nan,
                         "high_vs_A0":high if year=="all" else np.nan})
    return pd.DataFrame(rows)


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        daily, folds = compare()
        extra = followup(daily)
    extra.to_csv(OUT/"followup.csv",index=False,float_format="%.10f")
    scores = summarize(daily)
    daily.to_csv(OUT/"directions.csv", index_label="date", float_format="%.10f")
    folds.to_csv(OUT/"validation.csv",index=False,float_format="%.10f")
    scores.to_csv(OUT/"scores.csv",index=False,float_format="%.8f")
    print(scores[scores.year=="all"].to_string(index=False))


if __name__=="__main__":
    main()
