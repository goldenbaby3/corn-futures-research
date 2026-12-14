import numpy as np
import pandas as pd
import torch

from corn.data import asof, calendar_contract, market
from corn.fetch import sources, GAPS
from corn.models import CornLSTM, select_inputs
from corn.run import scale, split_masks
from corn.stats import hac, phase, pnl


def test_release_delay_no_backfill():
    dates = pd.date_range("2020-02-01", periods=5)
    s = pd.DataFrame({"estimate": [10, 20]}, index=dates[[0, 2]])
    aligned = asof(s, dates, 2)
    assert aligned.iloc[:2].isna().all().all()
    assert aligned.estimate.iloc[2:].tolist() == [10, 10, 20]


def test_rolling_price_cannot_see_todays_close():
    idx = pd.date_range("2020-03-01", periods=40)
    q = pd.DataFrame(100., index=idx, columns=["o","h","l","c","v","p"])
    before = market(q).shift(1)
    q.iloc[-1, :] = 300
    q.iloc[-1, 3] = 200
    pd.testing.assert_frame_equal(before, market(q).shift(1))


def test_standardization_ignores_test_rows():
    d = pd.DataFrame({"a":[0., 1., np.nan, 3., 4.]})
    train = np.arange(len(d)) < 3
    a = scale(d, train)
    d.iloc[-2:] = 10000
    assert np.array_equal(a[:3], scale(d, train)[:3])
    assert a[2,0] == 0


def test_expanding_window():
    idx = pd.date_range("2016-01-01", "2023-12-31")
    tr, va, te = split_masks(idx, 2021)
    assert idx[tr].max() < idx[va].min() < idx[te].min()
    assert not np.any(tr & va | va & te | tr & te)
    assert idx[va].year.unique().tolist() == [2020]


def test_contract_and_event_boundaries():
    dates = pd.to_datetime(["2020-02-28","2020-03-02","2020-07-01","2020-11-02"])
    assert list(map(calendar_contract, dates)) == ["C2005","C2009","C2101","C2105"]
    assert list(phase(pd.to_datetime(["2020-01-22","2020-01-23","2022-12-07"]))) == [
        "pre","during","after"]


def test_cost_charged_on_both_legs_only_if_active():
    p = np.array([.01,-.01,.0001])
    result = pnl(p, np.array([.01,.01,.2]), 3)
    assert result["trades"] == 2
    assert np.isclose(result["total"], (1.01-.0006)*(.99-.0006)-1)
    assert result["drawdown"] < 0


def test_attention_distribution_and_ablation():
    x = torch.ones(3,20,2)
    z = select_inputs("no-us", {"price":["r"],"us":["stocks"]}, x)
    assert z[:,:,1].sum() == 0 and z[:,:,0].sum() == 60
    output, weights = CornLSTM(2, True)(z)
    assert output.shape == (3,)
    assert torch.allclose(weights.sum(1), torch.ones(3,1))


def test_hac_intercept():
    y = np.arange(20.)
    b, se = hac(y, np.ones((20,1)), 0)
    assert np.isclose(b[0], y.mean())
    assert np.isclose(se[0], y.std(ddof=1)/np.sqrt(20))


def test_trade_period():
    periods = [k for k,u in sources() if k.isnumeric()]
    assert min(periods) == "201601" and max(periods) == "202312"
    assert len(periods) == 96 and len(set(periods)-GAPS) == 88


def test_published_results():
    p = pd.read_csv("results/predictions.csv", index_col=0, parse_dates=True)
    summary = pd.read_csv("results/scores.csv").query("period == 'all'").set_index("model")
    assert len(p)==1213 and p.index.is_unique and p.index.is_monotonic_increasing
    assert set(p.index.year) == set(range(2019,2024))
    for name in summary.index:
        assert np.isclose((p[name]-p.y).abs().mean()*1e4, summary.at[name,"mae_bp"])
    assert p.fixed.notna().all()

def test_offline_replay_agrees_with_full_backtest():
    from corn.replay import replay
    table = pd.read_csv("results/strategies.csv")
    for target in ("y","fixed"):
        r = replay(target=target)
        row = table.query("target==@target and model=='Attention' and one_way_bp==3 and band_bp==6").iloc[0]
        for key in ["trades","total","drawdown"]:
            assert np.isclose(r[key], row[key], atol=1e-7)
