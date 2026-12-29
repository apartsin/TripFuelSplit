import numpy as np
import pandas as pd
import pytest

from tripfuelsplit import TripFuelSplit, add_calendar, add_traffic, make_demo
from tripfuelsplit.demo import CAR, DRIVING, ROAD

POINTS = pd.DataFrame(dict(point=[1, 2], latitude=[52.0, 52.0], longitude=[7.0, 7.05], road=["A1", "B 54"]))


def _counts(hours, point=1):
    t = pd.Series(hours)
    return pd.DataFrame(dict(point=point, hour=t, vehicles=1000.0 + 10 * t.dt.hour, trucks=100.0))


def _row(when, road="A 1", lat=52.01, lon=7.0):
    return pd.DataFrame(dict(utc=pd.to_datetime([when]), latitude=lat, longitude=lon, road=road))


@pytest.fixture(scope="module")
def year():
    return _counts(pd.date_range("2016-01-01", "2016-12-31 23:00", freq="h"))


@pytest.mark.parametrize("utc, local_hour", [("2016-01-15 07:30", 8), ("2016-07-15 07:30", 9), ("2016-03-27 00:59", 1), ("2016-03-27 01:00", 3),
                                            ("2016-10-30 00:30", 2), ("2016-10-30 01:30", 2), ("2016-10-30 02:00", 3), ("2016-06-30 22:05", 0)])
def test_utc_becomes_local_clock_time(year, utc, local_hour):
    assert add_traffic(_row(utc), year, POINTS, "Europe/Berlin").vehicles_per_hour.iloc[0] == 1000 + 10 * local_hour


def test_times_with_a_zone(year):
    d = _row("2016-07-15 09:30")
    d["utc"] = d.utc.dt.tz_localize("Europe/Berlin")
    assert add_traffic(d, year, POINTS, "Europe/Berlin").vehicles_per_hour.iloc[0] == 1090


def test_counts_with_a_zone_are_refused(year):
    with pytest.raises(ValueError):
        add_traffic(_row("2016-07-15 09:30"), year.assign(hour=year.hour.dt.tz_localize("UTC")), POINTS, "Europe/Berlin")


def test_usual_and_trucks(year):
    c = year.copy()
    c.loc[c.hour == "2016-07-15 09:00", "vehicles"] *= 2
    r = add_traffic(_row("2016-07-15 07:30"), c, POINTS, "Europe/Berlin").iloc[0]
    assert np.isclose(r.traffic_vs_usual, 2) and np.isclose(r.truck_share, 100 / 2180) and 1.1 < r.count_point_km < 1.12


def test_no_guess(year):
    for d in (_row("2016-07-15 07:30", road="A 2"), _row("2016-07-15 07:30", lat=52.2), _row("2017-07-15 07:30"), _row("2016-07-15 07:30", road=None)):
        assert add_traffic(d, year, POINTS, "Europe/Berlin")[["traffic_vs_usual", "vehicles_per_hour", "truck_share", "count_point_km"]].isna().all(axis=None)
    assert add_traffic(_row("2016-07-15 07:30", road="B 54;A1"), year, POINTS, "Europe/Berlin").vehicles_per_hour.notna().all()


@pytest.fixture(scope="module")
def busy():
    """A demo fleet where traffic adds up to 30% fuel, known for the training cars."""
    d, _ = make_demo(cars=30, trips=16, pieces=8, places=100, seed=3)
    t = np.random.default_rng(3).uniform(0, 1, d.trip.nunique())
    d["traffic"] = t[pd.factorize(d.trip)[0]]
    d["litres"] *= np.exp(0.3 * d.traffic)
    new = d.car.isin(sorted(d.car.unique())[-8:])
    return d[~new].reset_index(drop=True), d[new].reset_index(drop=True)


def _miss(m, d):
    e = m.explain(d)
    return np.abs(np.log((e.expected + e.driving) / e.litres)).mean()


def test_known_missing_and_absent_traffic(busy):
    train, new = busy
    with_it = TripFuelSplit(ROAD + ["traffic"], DRIVING, CAR, optional=["traffic"], folds=2).fit(train)
    without = TripFuelSplit(ROAD, DRIVING, CAR, folds=2).fit(train)
    gap, absent = _miss(with_it, new.assign(traffic=np.nan)), _miss(with_it, new.drop(columns="traffic"))
    assert _miss(with_it, new) < 0.9 * _miss(without, new)         # used where it is known
    assert np.isclose(gap, absent)                                  # a missing column is a gap
    assert gap < 1.05 * _miss(without, new)                         # and nothing is lost where it is not


def test_optional_never_seen_in_training(busy):
    m = TripFuelSplit(ROAD + ["rain"], DRIVING, CAR, optional=["rain"], folds=2).fit(busy[0])
    e = m.explain(busy[1])
    assert np.isfinite(e[["expected", "driving", "unexplained"]]).all(axis=None) and np.allclose(e.expected + e.driving + e.unexplained, e.litres)


def test_optional_must_be_road():
    with pytest.raises(ValueError):
        TripFuelSplit(ROAD, DRIVING, CAR, optional=["power"])


def test_calendar_uses_the_local_day():
    d = pd.DataFrame(dict(utc=pd.to_datetime(["2016-10-02 21:59", "2016-10-02 22:30", "2016-10-03 22:30", "2016-10-09 12:00", "2017-10-03 12:00"])))
    r = add_calendar(d, "Europe/Berlin", holidays=["2016-10-03"], vacations=[("2016-10-04", "2016-10-09")])
    assert list(r.local_hour) == [23, 0, 0, 14, 14] and list(r.weekday) == [6, 0, 1, 6, 1]
    assert list(r.holiday[:4]) == [0, 1, 0, 0] and np.isnan(r.holiday.iloc[4]) and list(r.day_off[:4]) == [1, 1, 0, 1]
    assert list(r.vacation) == [0, 0, 1, 1, 0]
    assert add_calendar(d, "America/Detroit").local_hour.tolist() == [17, 18, 18, 8, 8] and add_calendar(d, "America/Detroit").vacation.isna().all()
