"""One observation per session. All features are stamped at the PREVIOUS close."""
import json

import numpy as np
import pandas as pd

from .fetch import RAW, sources, GAPS
from .wasde import files
from .clean import (daily_quotes, weather_frame, trade_record, corn_reports, require,
                    illiquid, clean_market, transform_slow)

START, END = "2016-01-01", "2023-12-31"
REGIONS = {"cn": "China", "us": "United States", "br": "Brazil", "world": "World"}


def read(key):
    return json.loads((RAW / f"{key}.json").read_bytes())


def quotes(key, audit=None):
    return daily_quotes(read(key), key, START, END, audit)


def asof(frame, dates, lag):
    """Publish data no earlier than observation date + lag calendar days."""
    dated = frame.sort_index().copy()
    dated.index += pd.Timedelta(days=lag)
    require(dated.index.is_unique, "Duplicate release dates")
    return dated.reindex(dates, method="ffill")


def balances(dates, audit=None, trace=None):
    df = corn_reports(files(), REGIONS.values(), audit)
    require(df.release.between(START, END).all(), "Unexpected report dates")
    if trace is not None:
        releases = pd.Series(sorted(df.release.unique()))
        trace["wasde"] = asof(releases.set_axis(releases), dates, 2)
    df = df[df.MarketYear == df.groupby("release").MarketYear.transform("max")]
    out = {}
    for key, region in REGIONS.items():
        t = df[df.Region == region].pivot(index="release", columns="Attribute",
                                           values="Value").astype(float)
        if t.isna().any().any() or len(t) != df.release.nunique():
            raise ValueError(f"Incomplete balance for {region}")
        use = t["Domestic Total"] + t.Exports
        factors = {
            "stocks_use": t["Ending Stocks"] / use,
            "surplus": (t.Production - t["Domestic Total"]) / t["Domestic Total"],
            "feed_share": t["Domestic Feed"] / t["Domestic Total"],
            "trade": (t.Imports if key == "cn" else t.Exports) / t.Production,
            "output": t.Production,
        }
        # World exports are internal transfers, not additional final use.
        if key == "world":
            factors["stocks_use"] = t["Ending Stocks"] / t["Domestic Total"]
        keep = {"cn": ["stocks_use", "surplus", "feed_share", "trade"],
                "us": ["stocks_use", "output", "trade"],
                "br": ["stocks_use", "output", "trade"], "world": ["stocks_use"]}
        factors = {f: factors[f] for f in keep[key]}
        out[key] = asof(pd.DataFrame(factors).add_prefix(key + "_"), dates, 2)
    return out


def trade_table(enhanced=True):
    monthly = []
    for key, _ in sources():
        if not key.isnumeric():
            continue
        date = pd.to_datetime(key, format="%Y%m") + pd.offsets.MonthEnd(0)
        if not enhanced and key in GAPS:
            monthly.append((date, np.nan, np.nan, "original_gap", False))
            continue
        tons, usd, origin, estimated = trade_record(key, read(key))
        if not enhanced and origin == "qty_kg":
            tons = np.nan
        monthly.append((date, tons, usd, origin, estimated))
    cols = ["date", "tons", "usd", "origin", "estimated"]
    return pd.DataFrame(monthly, columns=cols).set_index("date")


def imports(dates, lag=90, enhanced=False, audit=None, trace=None):
    m = trade_table(enhanced)
    if trace is not None:
        trace["trade"] = asof(m.index.to_series(), dates, lag)
    if audit is not None:
        audit.append(("trade", "HS1005", int(m.usd.count()), int(m.tons.count()), 0, 0))
    x = pd.DataFrame({"log_tons": np.log1p(m.tons), "log_usd": np.log1p(m.usd),
                      "missing_tons": m.tons.isna().astype(float)})
    out = asof(x, dates, lag)
    out["missing_tons"] = out.missing_tons.fillna(1)
    return out


def weather(dates, audit=None, trace=None):
    out = []
    for site in ["changchun", "harbin", "shenyang", "usa", "brazil"]:
        w = weather_frame(read(site), site, START, END)
        if trace is not None:
            trace["weather"] = asof(w.index.to_series(), dates, 8)
        if audit is not None:
            audit.append(("weather", site, len(w), len(w), 0, 0))
        temp = w.temperature_2m_mean
        rain = w.precipitation_sum
        x = pd.DataFrame({"temp14": temp.rolling(14).mean(),
                          "rain14": np.log1p(rain.rolling(14).sum())})
        out.append(asof(x.add_prefix(site + "_"), dates, 8))
    china = sum(frame.to_numpy() for frame in out[:3]) / 3
    domestic = pd.DataFrame(china, index=dates, columns=["ne_temp14", "ne_rain14"])
    return pd.concat([domestic, *out[3:]], axis=1)


def calendar_contract(day):
    y, m = day.year % 100, day.month
    if m <= 2:
        return f"C{y}05"
    if m <= 6:
        return f"C{y}09"
    return f"C{y+1}01" if m <= 10 else f"C{y+1}05"


def alternative(dates, audit=None):
    symbols = pd.Series([calendar_contract(t) for t in dates], index=dates)
    result = pd.Series(index=dates, dtype=float)
    for ticker, group in symbols.groupby(symbols):
        q = quotes(ticker, audit).reindex(group.index)
        result.loc[group.index] = q.c / q.o - 1
    return result


def market(q):
    r = q.c / q.o - 1
    return pd.DataFrame({"intraday": r, "sum5": r.rolling(5).sum(),
                         "sum20": r.rolling(20).sum(), "vol20": r.rolling(20).std(),
                         "amplitude": (q.h - q.l) / q.o,
                         "volume": np.log(q.v).diff(), "oi": np.log1p(q.p).diff()})


def build(lag=90, enhanced=False, changes=False, audit=None, trace=None):
    q = quotes("C0", audit)
    dates = q.index
    cross = {}
    for symbol in ["CS0", "M0", "Y0", "JD0"]:
        raw = quotes(symbol, audit).reindex(dates)
        s = raw.mask(illiquid(raw), axis=0) if enhanced else raw
        r = s.c / s.o - 1
        if enhanced:
            # Scale a four-day observed mean to five days when one quote is suspect.
            cross[symbol + "_5"] = r.rolling(5, min_periods=4).mean()*5
        else:
            cross[symbol + "_5"] = r.rolling(5).sum()
        if symbol == "CS0":
            cross["starch_ratio"] = np.log(s.c / q.c)
    price = market(q)
    groups = {"price": clean_market(q, price) if enhanced else price,
              "chain": pd.DataFrame(cross).ffill(limit=1 if enhanced else 6),
              "weather": weather(dates, audit, trace),
              "imports": imports(dates, lag, enhanced, audit, trace),
              **balances(dates, audit, trace)}
    if changes:
        groups = transform_slow(groups)
    features = pd.concat(groups.values(), axis=1).shift(1)
    features.index.name = "date"
    labels = pd.DataFrame({"y": q.c/q.o - 1, "open": q.o, "close": q.c,
                           "range": (q.h-q.l)/q.o})
    labels["fixed"] = alternative(dates[dates.year >= 2019], audit)
    require(labels.loc["2019":, "fixed"].notna().all(), "Missing contract return")
    if not np.isfinite(features.drop(columns=["log_tons","log_usd"]).iloc[45:]).all().all():
        raise ValueError(features.isna().sum().to_string())
    return features, labels, {k: list(v) for k, v in groups.items()}
