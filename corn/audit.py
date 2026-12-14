"""Generate QA tables. No raw price or trade series are exported."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .clean import illiquid, require
from .data import build, quotes, trade_table, RAW
from .fetch import sources, GAPS
from .wasde import files

OUT = Path("results/quality")


def check_trace(dates, trace):
    # A forecast on d is computed after the previous trading session closes.
    table = pd.DataFrame(trace, index=dates).shift(1)
    table["cutoff"] = dates.to_series().shift(1)
    for key, lag in {"weather":8,"trade":90,"wasde":2}.items():
        table[key+"_ready"] = table[key]+pd.Timedelta(days=lag)
        age = (table.cutoff - table[key+"_ready"]).dt.days
        require((age.dropna()>=0).all(), f"{key}: future observation detected")
        table[key+"_age_days"] = age.astype("Int64")
    return table


def market_events():
    events = []
    cal = quotes("C0").index
    for symbol in ["C0","CS0","M0","Y0","JD0"]:
        q = quotes(symbol).reindex(cal)
        for t in q.index[q.v.isna()]:
            events.append((symbol,t,"no_active_quote","use_observed_sessions_only"))
        for t in q.index[illiquid(q)]:
            action = "mask_two_log_changes" if symbol=="C0" else "skip_in_rolling_mean"
            events.append((symbol,t,"volume_below_1pct_of_trailing_median",action))
    return pd.DataFrame(events,columns=["symbol","session","reason","action"])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    inventory, trace = [], {}
    x, y, groups = build(enhanced=True,audit=inventory,trace=trace)
    old, baseline_y, _ = build()
    pd.testing.assert_frame_equal(y,baseline_y)
    sources_df = pd.DataFrame(inventory, columns=["source","file","input_rows","selected_rows",
                                                  "identical_duplicates","zero_volume"])
    sources_df.to_csv(OUT/"inventory.csv", index=False)
    print(sources_df.groupby("source").sum(numeric_only=True))
    table = check_trace(x.index,trace)
    table.to_csv(OUT/"availability.csv",index_label="prediction_day")
    market_events().to_csv(OUT/"events.csv",index=False)

    m = trade_table()
    origin = m.loc[:,["origin","estimated"]].copy()
    origin["restored"] = origin.index.strftime("%Y%m").isin(GAPS)
    origin["unit_price_flag"] = (m.usd/m.tons).notna() & ~(m.usd/m.tons).between(50,1000)
    origin.to_csv(OUT/"trade_sources.csv",index_label="month_end")

    # Report missingness before imputation, including the start-of-sample delay.
    details = []
    for group, cols in groups.items():
        for col in cols:
            a, b = old[col], x[col]
            details.append(dict(group=group, feature=col, old_missing=a.isna().sum(),
                                clean_missing=b.isna().sum(), after_warmup=b.iloc[45:].isna().sum(),
                                changed=(~np.isclose(a,b,equal_nan=True)).sum()))
    pd.DataFrame(details).to_csv(OUT/"features.csv",index=False)

    # Summarize fold-specific transforms without publishing provider data.
    rows = []
    view = x.iloc[45:]
    for year in range(2019,2024):
        train = view.loc[view.index.year < year-1]
        lo, hi = (train.iloc[:,:12].quantile(q) for q in (.005,.995))
        for name, data in [("train",train),("valid",view[view.index.year==year-1]),
                           ("test",view[view.index.year==year])]:
            clipped = ((data[lo.index]<lo)|(data[hi.index]>hi)).sum().sum()
            rows.append(dict(test_year=year,part=name,rows=len(data),
                             median_fills=data.isna().sum().sum(),winsorized=clipped))
    pd.DataFrame(rows).to_csv(OUT/"transforms.csv",index=False)
    # Local-only hashes help diagnose provider revisions between downloads.
    paths = [RAW/(k+".json") for k,_ in sources()] + [RAW/k for k in files()]
    snapshot = [(p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
    pd.DataFrame(snapshot,columns=["file","sha256"]).to_csv("data/snapshot.csv",index=False)
    print(f"{len(snapshot)} files; {len(x)} sessions; {x.shape[1]} features; "
          f"{len(m)} trade months; {m.tons.count()} usable weights")


if __name__=="__main__":
    main()
