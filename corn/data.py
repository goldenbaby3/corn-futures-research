"""One observation per session. All features are stamped at the PREVIOUS close."""
import json

import numpy as np
import pandas as pd

from .fetch import RAW, sources, GAPS
from .wasde import files

START, END = "2016-01-01", "2023-12-31"
REGIONS = {"cn": "China", "us": "United States", "br": "Brazil", "world": "World"}


def read(key):
    return json.loads((RAW / f"{key}.json").read_bytes())


def quotes(key):
    d = pd.DataFrame(read(key)).set_index("d").sort_index().loc[START:END].astype(float)
    d.index = pd.to_datetime(d.index)
    d = d[d.v > 0]
    assert d.index.is_unique and (d.l > 0).all()
    assert (d.h >= d[["c", "o"]].max(axis=1)).all()
    assert (d.l <= d[["c", "o"]].min(axis=1)).all()
    return d


def asof(frame, dates, lag):
    """Publish data no earlier than observation date + lag calendar days."""
    dated = frame.sort_index().copy()
    dated.index += pd.Timedelta(days=lag)
    assert dated.index.is_unique
    return dated.reindex(dates, method="ffill")


def balances(dates):
    frames = []
    for file in files():
        df = pd.read_csv(RAW / file, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip().str.replace("ï»¿", "", regex=False)
        corn = df[(df.ReportTitle.str.strip() == "World Corn Supply and Use") &
                  df.Region.isin(REGIONS.values())].copy()
        if corn.empty:
            raise ValueError(file)
        frames.append(corn)
    df = pd.concat(frames)
    df["release"] = pd.to_datetime(df.ReleaseDate, format="mixed").dt.normalize()
    assert df.release.between(START, END).all()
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


def imports(dates, lag=90):
    monthly = []
    for key, _ in sources():
        if not key.isnumeric():
            continue
        data = [] if key in GAPS else read(key)
        date = pd.to_datetime(key, format="%Y%m") + pd.offsets.MonthEnd(0)
        if not data:
            monthly.append((date, np.nan, np.nan))
            continue
        r, = data
        assert str(r["period"]) == key and str(r["cmdCode"]) == "1005"
        assert r["reporterCode"] == 156 and r["partnerCode"] == 0 and r["flowCode"] == "M"
        kg = r["netWgt"] or 0
        monthly.append((date, kg / 1000 if kg > 0 else np.nan, r["primaryValue"]))
    m = pd.DataFrame(monthly, columns=["date", "tons", "usd"]).set_index("date")
    if m.usd.notna().sum() < 80:
        raise ValueError("Insufficient trade coverage. Resume corn.fetch.")
    print("Trade observations", m.count().to_dict())
    x = pd.DataFrame({"log_tons": np.log1p(m.tons), "log_usd": np.log1p(m.usd),
                      "missing_tons": m.tons.isna().astype(float)})
    out = asof(x, dates, lag)
    out["missing_tons"] = out.missing_tons.fillna(1)
    return out


def weather(dates):
    out = []
    for site in ["changchun", "harbin", "shenyang", "usa", "brazil"]:
        w = pd.DataFrame(read(site)["daily"]).set_index("time").sort_index().loc[START:END]
        w.index = pd.to_datetime(w.index)
        assert w.index.equals(pd.date_range(START, END)) and not w.isna().any().any()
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


def alternative(dates):
    symbols = pd.Series([calendar_contract(t) for t in dates], index=dates)
    result = pd.Series(index=dates, dtype=float)
    for ticker, group in symbols.groupby(symbols):
        q = quotes(ticker).reindex(group.index)
        result.loc[group.index] = q.c / q.o - 1
    return result


def market(q):
    r = q.c / q.o - 1
    return pd.DataFrame({"intraday": r, "sum5": r.rolling(5).sum(),
                         "sum20": r.rolling(20).sum(), "vol20": r.rolling(20).std(),
                         "amplitude": (q.h - q.l) / q.o,
                         "volume": np.log(q.v).diff(), "oi": np.log1p(q.p).diff()})


def build(lag=90):
    q = quotes("C0")
    dates = q.index
    cross = {}
    for symbol in ["CS0", "M0", "Y0", "JD0"]:
        s = quotes(symbol).reindex(dates)
        r = s.c / s.o - 1
        cross[symbol + "_5"] = r.rolling(5).sum()
        if symbol == "CS0":
            cross["starch_ratio"] = np.log(s.c / q.c)
    groups = {"price": market(q), "chain": pd.DataFrame(cross).ffill(limit=6),
              "weather": weather(dates), "imports": imports(dates, lag), **balances(dates)}
    features = pd.concat(groups.values(), axis=1).shift(1)
    features.index.name = "date"
    labels = pd.DataFrame({"y": q.c/q.o - 1, "open": q.o, "close": q.c,
                           "range": (q.h-q.l)/q.o})
    labels["fixed"] = alternative(dates[dates.year >= 2019])
    assert labels.loc["2019":, "fixed"].notna().all()
    if not np.isfinite(features.drop(columns=["log_tons","log_usd"]).iloc[45:]).all().all():
        raise ValueError(features.isna().sum().to_string())
    return features, labels, {k: list(v) for k, v in groups.items()}
