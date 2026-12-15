"""Point-in-time transformations for daily markets and infrequent releases."""
import numpy as np
import pandas as pd

from .clean import require, corn_reports
from .data import REGIONS, asof, trade_table
from .wasde import files


def prior_z(frame, span=60, minimum=15):
    """The day's value never enters its own reference distribution."""
    rolling = frame.shift(1).rolling(span, min_periods=minimum)
    std = rolling.std().replace(0, np.nan)
    return ((frame-rolling.mean())/std).clip(-4, 4).fillna(0.)


def release_change(levels, crop_year):
    """A first estimate for a new crop year is not a revision."""
    require(levels.index.equals(crop_year.index), "Misaligned crop reports")
    new_crop = crop_year.ne(crop_year.shift())
    return levels.diff().mask(new_crop, 0.)


def pulse(change, dates, delay):
    """Decay the most recent surprise by a factor of two every five sessions."""
    values = asof(change, dates, delay)
    source = asof(change.index.to_series(), dates, delay)
    age = source.groupby(source).cumcount()
    return values.mul(2.**(-age/5.), axis=0).fillna(0.)


def report_pulses(dates, groups):
    reports = corn_reports(files(), REGIONS.values())
    current = reports.groupby("release").MarketYear.max()
    latest = reports[reports.MarketYear.eq(reports.release.map(current))]
    frames = []
    for group, region in REGIONS.items():
        t = latest[latest.Region==region].pivot(index="release",columns="Attribute",values="Value")
        use = t["Domestic Total"]
        production = t.Production
        f = pd.DataFrame({
            "stocks_use": t["Ending Stocks"]/(use if group=="world" else use+t.Exports),
            "surplus": (production-use)/use,
            "feed_share": t["Domestic Feed"]/use,
            "trade": (t.Imports if group=="cn" else t.Exports)/production,
            "output": np.log(production),
        }).add_prefix(group+"_")[groups[group]]
        require(np.isfinite(f.to_numpy()).all(), "Invalid report factors")
        frames.append(release_change(f,current))
    events = pd.concat(frames,axis=1)
    return pulse(events,dates,2), current


def local_panel(aligned, groups):
    """Input is indexed by prediction date; raw releases still need a one-day lag."""
    dates = aligned.index
    relative = pd.DataFrame(index=dates)
    for name in ("price","chain"):
        columns = groups[name]
        relative[columns] = prior_z(aligned[columns])
    # Once-lagged features: their calendar cutoff already precedes the target.
    for col in groups["weather"]:
        relative[col] = prior_z(aligned[col].diff(5))
    monthly = trade_table()
    raw = np.log1p(monthly[["tons","usd"]]).add_prefix("log_")
    # Missing import levels must not create an artificial fall to zero.
    surprise = raw - raw.shift().rolling(3,min_periods=2).median()
    trade = pulse(surprise,dates,90).shift()
    relative[trade.columns] = trade
    relative["missing_tons"] = aligned.missing_tons
    reports, years = report_pulses(dates,groups)
    relative[reports.columns] = reports.shift()
    relative = relative.loc[:,aligned.columns]
    require(np.isfinite(relative.iloc[45:]).all().all(), "Incomplete transformed panel")
    return relative, years


def range_report(frames, years):
    """Nonmissing test observations outside each feature's training range."""
    rows = []
    for name, frame in frames.items():
        f = frame.iloc[45:]
        for year in years:
            history = f[f.index.year < year-1]
            test = f[f.index.year == year]
            outliers = ((test<history.min()) | (test>history.max())).sum()
            for col in frame:
                rows.append([name,year,col,test[col].count(),outliers[col],
                             outliers[col]/max(1,test[col].count())])
    return pd.DataFrame(rows,columns=["panel","year","feature","observed","outside","share"])
