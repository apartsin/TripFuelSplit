import json

import numpy as np
import pandas as pd
import pytest

from tripfuelsplit import add_traffic, public_holidays, sources, us_traffic

DAYS = [dict(date="2016-10-03", **{"global": True}, counties=None, types=["Public"]), dict(date="2016-11-01", **{"global": False}, counties=["DE-NW", "DE-BY"], types=["Public"]),
        dict(date="2016-10-31", **{"global": False}, counties=["DE-SN"], types=["Public"]), dict(date="2016-12-24", **{"global": True}, counties=None, types=["Bank"])]


def test_holidays_follow_the_region_and_are_kept(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(sources, "_get", lambda u: asked.append(u) or json.dumps(DAYS).encode())
    assert public_holidays(tmp_path, "de", [2016], "DE-NW") == ["2016-10-03", "2016-11-01"]
    assert public_holidays(tmp_path, "de", [2016]) == ["2016-10-03"] and len(asked) == 1
    with pytest.raises(ValueError, match="known: DE-BY, DE-NW, DE-SN"):
        public_holidays(tmp_path, "de", [2016], "DE-NRW")


def _us(monkeypatch):
    t = pd.date_range("2018-01-01", "2018-12-31 23:00", freq="h")
    d = pd.DataFrame([(x, lane, t_) for t_ in t for lane in (1, 2) for x in (1,)], columns=["direction", "lane", "t"])
    d = d.assign(month=d.t.dt.month, day=d.t.dt.day, hours=d.t.dt.strftime("%H:00"), veh_count=100)
    d.loc[d.t == "2018-06-06 08:00", "veh_count"] = 200
    d = d[~((d.t == "2018-06-06 09:00") & (d.lane == 2))]                                  # one lane missing
    d = pd.concat([d, d[(d.lane == 2) & (d.month >= 9)].assign(lane=3, veh_count=50)])       # a third lane from September on
    stations = dict(features=[dict(attributes=dict(Station_Id="818239", state="MI"), geometry=dict(x=-83.76, y=42.41))])
    monkeypatch.setattr(sources, "_get", lambda u: d.drop(columns="t").to_csv(index=False).encode() if "resource" in u else json.dumps(stations).encode())


def test_us_counts_add_up_lanes_and_leave_out_incomplete_hours(tmp_path, monkeypatch):
    _us(monkeypatch)
    counts, points = us_traffic(tmp_path, 42, -84, 43, -83)
    c = counts.set_index("hour").vehicles
    assert c["2018-06-06 08:00"] == 400 and c["2018-06-06 07:00"] == 200 and pd.Timestamp("2018-06-06 09:00") not in c.index and len(c) == 8759 and c["2018-10-06 07:00"] == 200
    x = pd.DataFrame(dict(utc=pd.to_datetime(["2018-06-06 12:30", "2018-06-06 13:30", "2018-06-06 14:30"]), latitude=42.33, longitude=-83.76))
    y = add_traffic(x, counts, points, "America/Detroit", road=None)
    assert np.allclose(y.traffic_vs_usual, [2, np.nan, 1], equal_nan=True) and y[["vehicles_per_hour", "truck_share"]].isna().all().all() and np.allclose(y.count_point_km[[0, 2]], 8.9, atol=.05)


def test_unknown_year_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not 2017"):
        us_traffic(tmp_path, 42, -84, 43, -83, year=2017)
