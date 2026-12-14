import numpy as np
import pandas as pd
import pytest

from corn.clean import (clean_market, daily_quotes, trade_record, weather_frame,
                        transform_slow)
from corn.audit import check_trace
from corn.data import market
from corn.optimize import quarter_masks, robust_scale, strongest, summarize


def test_quotes_identical_vs_conflict():
    row = dict(d="2018-02-01", o="12", h=15, l=9, c=11, v=77, p=28)
    def process(other):
        return daily_quotes([row,other],"C0","2018-01-01","2018-12-31")
    assert len(process(dict(row)))==1
    with pytest.raises(ValueError,match="conflicting"):
        process(dict(row,c=12))
    with pytest.raises(ValueError,match="invalid OHLC"):
        process(dict(row,d="2018-02-02",c=16))


def test_units_net_weight_preferred_and_wrong_code_ignored():
    record = dict(period="201605",cmdCode="1005",reporterCode=156,partnerCode=0,flowCode="M",
                  freqCode="M",customsCode="C00",partner2Code=0,motCode=0,primaryValue=1000,
                  netWgt=0,qty=3000,qtyUnitCode=8,isQtyEstimated=True,isNetWgtEstimated=False)
    assert trade_record("201605",[record]) == (3.,1000.,"qty_kg",True)
    assert trade_record("201605",[dict(record,netWgt=2000)]) == (2.,1000.,"net_weight",False)
    assert np.isnan(trade_record("201605",[dict(record,qtyUnitCode=-1)])[0])
    with pytest.raises(ValueError, match="scope"):
        trade_record("201605",[dict(record,reporterCode=76)])


def test_weather_requires_days_and_units():
    data = {"daily_units":{"temperature_2m_mean":"°C","precipitation_sum":"mm"},
            "daily":{"time":["2018-02-01"],"temperature_2m_mean":[5],"precipitation_sum":[1]}}
    with pytest.raises(ValueError,match="incomplete"):
        weather_frame(data,"usa","2018-02-01","2018-02-03")
    data["daily_units"]["temperature_2m_mean"]="°F"
    with pytest.raises(ValueError,match="Celsius"):
        weather_frame(data,"usa","2018-02-01","2018-02-01")


def test_volume_shock_mask_has_no_price_or_future_effect():
    d = pd.DataFrame(10000., index=range(25), columns=["o","h","l","c","v","p"])
    d.loc[21,["v","p"]] = 1
    d.loc[21,"c"] = 9800
    result = clean_market(d,market(d))
    assert result.loc[[21,22],["volume","oi"]].eq(0).all().all()
    assert np.isclose(result.loc[21,"intraday"],-.02)
    d.loc[24,:] = 999999
    pd.testing.assert_frame_equal(result.iloc[:24],clean_market(d,market(d)).iloc[:24])


def test_trace_catches_future_data():
    idx = pd.date_range("2021-04-01",periods=4)
    trace = {k:pd.Series(idx-pd.Timedelta(days=n),index=idx)
             for k,n in {"weather":8,"trade":90,"wasde":2}.items()}
    assert check_trace(idx,trace).weather_age_days.iloc[1]==0
    trace["wasde"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError,match="future"):
        check_trace(idx,trace)


def test_anomaly_uses_completed_years_only():
    idx = pd.date_range("2017-01-01",periods=800)
    def anomaly(frame):
        groups = {k:frame for k in ["cn","us","br","world","weather"]}
        return transform_slow(groups)["weather"]
    d = pd.DataFrame({"x":np.arange(800.)},index=idx)
    result = anomaly(d)
    assert result.loc["2018-01-01","x"] == 365-15
    d.iloc[366:,:] *= 100
    pd.testing.assert_frame_equal(result.iloc[:366],anomaly(d).iloc[:366])


def test_no_future_scaling_or_cutoff():
    x = pd.DataFrame(np.arange(300.).reshape(30,10))
    train = x.index<20
    z = robust_scale(x, train)
    x.iloc[20:,:] += 10000
    assert np.array_equal(z[:20],robust_scale(x,train)[:20])
    v = np.array([.3,.9,.4])
    assert strongest(v,np.array([.5]))[1] == strongest(v,np.array([1.]))[1]


def test_quarter_test_not_used_for_training():
    idx = pd.date_range("2018-01-01","2023-12-31")
    tr,va,te = quarter_masks(idx,pd.Period("2021Q3"))
    assert idx[tr].max() < idx[va].min() and idx[va].max() < idx[te].min()
    assert idx[te].min()==pd.Timestamp("2021-07-01")
    assert idx[va].min()==pd.Timestamp("2020-07-01")


def test_optimization_log_matches_daily_predictions():
    root = "results/optimization/"
    d = pd.read_csv(root+"directions.csv",index_col=0,parse_dates=True)
    orig = pd.read_csv("results/predictions.csv",index_col=0,parse_dates=True)
    pd.testing.assert_series_equal(d.y,orig.y)
    assert (np.sign(orig.Attention)==d.A0).all()
    assert (np.sign(orig.momentum)==d.momentum).all()
    scores = summarize(d)
    saved = pd.read_csv(root+"scores.csv")
    assert np.allclose(saved.hit,scores.hit,equal_nan=True)
    full = saved[(saved.year=="all") & (saved.coverage==1)]
    assert (full.eligible==1189).all() and (full.signals==1213).all()
    assert (saved.up_correct + saved.down_correct == saved.correct).all()
    val = pd.read_csv(root+"validation.csv")
    for year,block in d.groupby(d.index.year):
        local = val.loc[val.year==year]
        choice = local.loc[local.valid_hit.idxmax(),"model"]
        assert block.chosen.eq(choice).all() and block.V.eq(block[choice]).all()


def test_quality_tables():
    root = "results/quality/"
    trace = pd.read_csv(root+"availability.csv")
    assert len(trace)==1944
    for k in ["trade","wasde","weather"]:
        assert trace[k+"_age_days"].dropna().min()>=0
    m = pd.read_csv(root+"trade_sources.csv")
    assert len(m)==96 and m.restored.sum()==8
    assert m.origin.value_counts().to_dict()=={"net_weight":86,"qty_kg":3,"unavailable":7}


def test_plain_lstm_input_excludes_target_day():
    from corn.plain import examples
    sample = pd.Series(np.arange(100.)/100, index=pd.date_range("2017-01-01", periods=100))
    dates, x, y = examples(sample)
    assert dates[0] == sample.index[64]
    assert x.shape == (36,20,1)
    assert x[0,:,0].tolist() == list(range(44,64))
    assert y[0] == 64


def test_plain_lstm_uses_same_scoring_dates():
    d = pd.read_csv("results/optimization/plain_daily.csv", index_col=0)
    orig = pd.read_csv("results/predictions.csv",index_col=0)
    assert d.index.equals(orig.index) and np.allclose(d.y,orig.y,atol=1e-10,rtol=0)
    assert (np.sign(d.plain)==d.direction).all()
    score = pd.read_csv("results/optimization/plain_scores.csv").iloc[0]
    assert (d.y!=0).sum()==score.eligible==1189
    assert (d.y*d.plain>0).sum()==score.correct
    assert np.isclose(score.correct/score.eligible,score.hit)
