import numpy as np
import pandas as pd
import pytest
import torch

from corn.acceptance import collect, grade
from corn.residual import ResidualLSTM, threshold
from corn.stationary import prior_z, release_change, pulse
from corn.transfer import datasets, reversal_gate, SYMBOLS


def test_prior_z_cannot_see_future():
    x = pd.Series(np.arange(100.))
    prev = prior_z(x)
    x.iloc[50:] = 100000
    pd.testing.assert_series_equal(prev.iloc[:50],prior_z(x).iloc[:50])
    assert np.isclose(prev.iloc[60],(60-29.5)/pd.Series(np.arange(60)).std())


def test_new_season_is_not_a_revision():
    dates = pd.to_datetime(["2020-03-01","2020-04-01","2020-05-01","2020-06-01"])
    year = pd.Series([1,1,2,2],index=dates)
    x = pd.DataFrame({"supply":[4,7,30,27]}, index=dates)
    delta = release_change(x,year)
    assert delta.supply.tolist()==[0,3,0,-3]
    days = pd.date_range("2020-03-31",periods=15)
    impact = pulse(delta,days,2)
    assert impact.loc["2020-04-02","supply"]==0
    assert impact.loc["2020-04-03","supply"]==3
    assert np.isclose(impact.loc["2020-04-08","supply"],1.5)


def test_rolling_cutoff_excludes_current_prediction():
    val = np.arange(60.)
    a = threshold(val,[90.,91.,92.])
    b = threshold(val,[-1.,91.,92.])
    assert a[0]==b[0]==29.5 and a[1]!=b[1]


def test_residual_lstm_fixed_momentum_channel():
    model = ResidualLSTM(3,1).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        x = torch.zeros(3,20,3)
        x[:,-1,1] = torch.tensor([-1.,0.,1.])
        assert torch.allclose(model(x),.15*torch.tanh(x[:,-1,1]))


def test_transfer_only_uses_training_dates_and_nonflat_labels():
    rows = {}
    for symbol in SYMBOLS:
        rows[symbol] = (torch.arange(6),np.array([1.,0.,-1.,1.,1.,1.]),None)
    x,y = datasets(rows,np.arange(6)<3)
    assert x.tolist()==[0,2]*4 and y.tolist()==[1,0]*4


def test_reversal_gate_needs_validation_evidence():
    scores = np.arange(10)/10
    new = np.array([.05,.9])
    active,_,rate = reversal_gate(scores,np.ones(10),new)
    assert not active.any() and rate==0.
    active,_,rate = reversal_gate(scores,-np.ones(10),new)
    assert active.tolist()==[True,False] and rate==1.


def test_strict_score_and_reject_abstention():
    actual = pd.Series([.01,-.01,0.])
    d = pd.DataFrame({"m":[1,-1,1]})
    row = grade(actual,d).iloc[0]
    assert row.strict_accuracy==2/3 and row.nonflat_accuracy==1.
    d.iloc[-1,0]=0
    with pytest.raises(ValueError):
        grade(actual,d)


def test_all_models_match_offline_predictions():
    y,side = collect()
    summary = grade(y,side)
    saved = pd.read_csv("results/all_sessions.csv")
    pd.testing.assert_frame_equal(saved,summary,check_exact=False,atol=1e-9)
    assert saved.required.eq(789).all() and saved.flat.eq(24).all()
    assert saved.sessions.eq(1213).all() and saved.nonflat.eq(1189).all()


def test_transfer_and_threshold_replay():
    df = pd.read_csv("results/residual/transfer.csv",parse_dates=["date"])
    meta = pd.read_csv("results/residual/transfer_folds.csv").query("model=='D2'")
    for year,part in df.groupby(df.date.dt.year):
        cfg = meta[meta.year==year].iloc[0]
        rev = (part.D2_continue<=cfg.q20)&(cfg.validation_reversal>.5)
        assert np.array_equal(part.D3,part.momentum*np.where(rev,-1,1))
        assert np.array_equal(part.D2,part.momentum*np.where(part.D2_continue>=.5,1,-1))
        assert np.array_equal(part.C3,np.where(part.C2_score>=part.C3_threshold,1,-1))
        assert np.array_equal(part.C4,np.where(part.C1_score>=part.C4_threshold,1,-1))
