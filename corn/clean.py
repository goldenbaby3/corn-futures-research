"""Source-level checks. Keep recorded quantities separate from fallback estimates."""
import numpy as np
import pandas as pd

from .fetch import RAW


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_rows(df, keys, source):
    """Ignore repeated identical records. Contradictions need source review."""
    df = df.drop_duplicates()
    conflict = df.duplicated(keys, keep=False)
    if conflict.any():
        sample = df.loc[conflict, keys].iloc[0].to_dict()
        raise ValueError(f"{source}: conflicting records for {sample}")
    return df


def daily_quotes(records, key, start, end, audit=None):
    fields = ["d", "o", "h", "l", "c", "v", "p"]
    raw = pd.DataFrame(records)[fields].copy()
    raw["d"] = pd.to_datetime(raw.d, format="%Y-%m-%d", errors="raise")
    raw = raw[raw.d.between(start, end)]
    for col in fields[1:]:
        raw[col] = pd.to_numeric(raw[col], errors="raise").astype(float)
    data = unique_rows(raw, ["d"], key).set_index("d").sort_index()
    require(len(data) and np.isfinite(data.values).all(), f"{key}: empty/non-finite")
    require((data[["v", "p"]] >= 0).all().all(), f"{key}: negative volume or interest")
    d = data[data.v > 0]
    require(len(d) and (d.l > 0).all() and
            (d.h >= d[["c", "o"]].max(axis=1)).all() and
            (d.l <= d[["c", "o"]].min(axis=1)).all(), f"{key}: invalid OHLC")
    if audit is not None:
        audit.append(("quotes", key, len(raw), len(d), len(raw)-len(data), int((data.v==0).sum())))
    return d


def weather_frame(obj, site, start, end):
    units = obj["daily_units"]
    require(units["precipitation_sum"] == "mm" and units["temperature_2m_mean"] == "°C",
            f"{site}: expected mm and Celsius")
    df = unique_rows(pd.DataFrame(obj["daily"]), ["time"], site).set_index("time")
    df.index = pd.to_datetime(df.index, format="%Y-%m-%d")
    df = df.sort_index().loc[start:end].astype(float)
    require(df.index.equals(pd.date_range(start, end)), f"{site}: incomplete daily series")
    require(np.isfinite(df.values).all() and df.temperature_2m_mean.between(-90,60).all()
            and (df.precipitation_sum >= 0).all(), f"{site}: invalid weather")
    return df


def trade_record(key, records):
    df = unique_rows(pd.DataFrame(records), ["period"], key)
    require(len(df)==1, f"{key}: expected one aggregated import record")
    r = df.iloc[0]
    require(str(r.period)==key and str(r.cmdCode)=="1005" and r.reporterCode==156
            and r.partnerCode==0 and r.flowCode=="M" and r.freqCode=="M"
            and r.customsCode=="C00" and r.partner2Code==0 and r.motCode==0,
            f"{key}: unexpected trade scope")
    usd = float(r.primaryValue)
    kg = 0. if pd.isna(r.netWgt) else float(r.netWgt)
    require(np.isfinite([usd,kg]).all() and min(usd,kg)>=0, f"{key}: invalid value")
    if kg > 0:
        return kg/1000, usd, "net_weight", bool(r.isNetWgtEstimated)
    if r.qtyUnitCode == 8 and pd.notna(r.qty) and 0 < float(r.qty) < np.inf:
        return float(r.qty)/1000, usd, "qty_kg", bool(r.isQtyEstimated)
    return np.nan, usd, "unavailable", False


def corn_reports(files, regions, audit=None):
    """Only materialize selected rows from each compressed or monthly report."""
    selected = []
    for name in files:
        rows = kept = 0
        for chunk in pd.read_csv(RAW/name, encoding="latin1", chunksize=20000, low_memory=False):
            rows += len(chunk)
            chunk.columns = chunk.columns.str.strip().str.replace("ï»¿", "", regex=False)
            frame = chunk[(chunk.ReportTitle.str.strip()=="World Corn Supply and Use") &
                          chunk.Region.isin(regions)].copy()
            require(frame.Unit.eq("Million Metric Tons").all(), f"{name}: unexpected unit")
            kept += len(frame)
            selected.append(frame[["ReleaseDate","Region","MarketYear","Attribute","Value"]])
        require(kept, f"{name}: no corn rows")
        if audit is not None:
            audit.append(("wasde", name, rows, kept, 0, 0))
    df = pd.concat(selected, ignore_index=True)
    df["Value"] = pd.to_numeric(df.Value, errors="raise")
    require(np.isfinite(df.Value).all() and (df.Value>=0).all(), "Invalid supply balance")
    df["release"] = pd.to_datetime(df.pop("ReleaseDate"), format="mixed").dt.normalize()
    return unique_rows(df, ["release","Region","MarketYear","Attribute"], "WASDE")


def illiquid(q):
    """Review flag, not grounds to delete a trading session."""
    return q.v < .01 * q.v.shift(1).rolling(20).median()


def clean_market(q, price):
    bad = illiquid(q)
    affected = bad | bad.shift(1, fill_value=False)
    for col in ("volume", "oi"):
        series = price[col].mask(affected)
        price[col] = series.fillna(series.shift(1).rolling(20,min_periods=10).median())
    return price


def transform_slow(groups):
    """Supply levels to 20-session changes, weather to same-month deviations."""
    for key in ["cn", "us", "br", "world"]:
        groups[key] = groups[key].diff(20)
    weather = groups["weather"]
    # Every row in a month uses only complete earlier years' same calendar month.
    period = weather.index.to_period("M")
    monthly = weather.groupby(period).mean()
    history = monthly.groupby(monthly.index.month).transform(
        lambda s: s.shift(1).expanding().mean())
    prior = history.reindex(period).set_axis(weather.index)
    groups["weather"] = (weather - prior).fillna(0.)
    return groups
