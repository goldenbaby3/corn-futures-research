"""Paired uncertainty, two-way trading costs and pandemic-period analysis."""
import numpy as np
import pandas as pd

BEGIN, RELAX = "2020-01-23", "2022-12-07"
MODELS = ["zero", "momentum", "Ridge", "LSTM", "LSTM-all", "Attention"]


def phase(dates):
    return np.select([dates < BEGIN, dates < RELAX], ["pre", "during"], "after")


def hac(y, x, lags=10):
    """OLS with Bartlett Newey-West covariance, including a small-sample correction."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = x.shape
    inv = np.linalg.inv(x.T @ x)
    coef = inv @ x.T @ y
    u = x * (y-x@coef)[:, None]
    meat = u.T @ u
    for j in range(1, lags+1):
        cov = u[j:].T @ u[:-j]
        meat += (1-j/(lags+1)) * (cov + cov.T)
    return coef, np.sqrt(np.diag(inv @ meat @ inv)*n/(n-k))


def score(d, method):
    y, p = d.y.to_numpy(), d[method].to_numpy()
    err = p-y
    nz = (y != 0) & (p != 0)
    diff = (np.abs(err)-np.abs(d.Attention.to_numpy()-y))*1e4
    b, se = hac(diff, np.ones((len(diff), 1)))
    return dict(model=method, n=len(y), mae_bp=np.mean(abs(err))*1e4,
                rmse_bp=np.mean(err**2)**.5*1e4,
                hit=(np.sign(p[nz])==np.sign(y[nz])).mean() if nz.any() else np.nan,
                n_hit=nz.sum(), delta_bp=b[0], low=b[0]-1.96*se[0], high=b[0]+1.96*se[0])


def pnl(prediction, actual, cost, band=6):
    # Signal bands in basis points. Round trip for each active session.
    side = np.sign(prediction) * (abs(prediction) > band/1e4)
    net = side*actual - abs(side)*2*cost/1e4
    wealth = np.r_[1., (1+net).cumprod()]
    return dict(trades=int(abs(side).sum()), total=wealth[-1]-1,
                annual=wealth[-1]**(242/len(net))-1,
                sharpe=net.mean()/net.std(ddof=1)*np.sqrt(242) if net.std() else 0.,
                drawdown=np.min(wealth/np.maximum.accumulate(wealth)-1))


def covid(x, y, pred, save):
    table = []
    for label in ["pre","during","after"]:
        d = y[phase(y.index)==label]
        f = x.loc[d.index]
        o = pred[phase(pred.index)==label]
        table.append(dict(phase=label, n=len(d), first=d.index.min().date(),
                          last=d.index.max().date(), mean_close=d.close.mean(),
                          abs_bp=d.y.abs().mean()*1e4, range_bp=d.range.mean()*1e4,
                          vol=d.y.std()*np.sqrt(242), cn_su=f.cn_stocks_use.mean(),
                          us_su=f.us_stocks_use.mean(), br_su=f.br_stocks_use.mean(),
                          oos=len(o), attention_bp=(o.y-o.Attention).abs().mean()*1e4,
                          zero_bp=o.y.abs().mean()*1e4))
    save("phases", table)
    windows = []
    for event in [BEGIN, RELAX]:
        pos = y.index.searchsorted(event)
        for length in [10,20,40]:
            left, right = y.iloc[pos-length:pos], y.iloc[pos:pos+length]
            windows.append(dict(event=event, sessions=length, start=left.index[0].date(),
                                end=right.index[-1].date(), before_bp=left.y.abs().mean()*1e4,
                                after_bp=right.y.abs().mean()*1e4,
                                delta_bp=(right.y.abs().mean()-left.y.abs().mean())*1e4))
    save("events", windows)
    # Controlled ASSOCIATION only. Other simultaneous shocks cannot be separated.
    dates = y.index
    reg = pd.DataFrame({"intercept": 1., "during": phase(dates)=="during",
                        "after": phase(dates)=="after", "trend": np.arange(len(y))/242},
                       index=dates)
    months = pd.get_dummies(dates.month, drop_first=True, dtype=float)
    design = np.column_stack([reg.astype(float), months])
    coef = []
    for outcome, v in {"abs_bp": y.y.abs(), "range_bp": y.range, "return_bp": y.y}.items():
        for lag in (5,10,20):
            for trend in [True, False]:
                b, se = hac(v.values*1e4, design if trend else np.delete(design, 3, 1), lag)
                for j in [1,2]:
                    coef.append(dict(trend=trend, outcome=outcome, phase=reg.columns[j], lag=lag,
                                 effect=b[j], se=se[j], low=b[j]-1.96*se[j], high=b[j]+1.96*se[j]))
    save("regression", coef)


def report(x, y, pred, out):
    def save(key, rows):
        pd.DataFrame(rows).to_csv(out/(key+".csv"), index=False, float_format="%.8f")
    methods = MODELS + [m for m in pred if m.startswith("no-")]
    save("scores", [dict(period=period, **score(d,m)) for period,d in
                    [("all", pred), *pred.groupby(pred.index.year)] for m in methods])
    save("strategies", [dict(target=t,model=m,one_way_bp=c,band_bp=b,**pnl(pred[m],pred[t],c,b))
                        for t in ("y","fixed") for m in MODELS for b in (0,6,10) for c in (0,1,3,5,8)])
    covid(x, y, pred, save)
    # Daily rank associations, including signal correlation. No IID p-values.
    joined = x.loc[pred.index].join(pred[["y","Attention"]])
    joined["abs_y"] = joined.y.abs()
    corr = joined.corr(method="spearman")
    save("association", corr.loc[x.columns, ["y","abs_y","Attention"]].rename_axis("factor").reset_index())
