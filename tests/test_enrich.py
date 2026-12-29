import gzip
import json

import numpy as np
import pandas as pd
import pytest

from tripfuelsplit import facts as e
from tripfuelsplit import add_traffic, make_pieces

LAT, LON = 51.025, 6.02                     # inside one road map tile
C = np.cos(np.radians(LAT))
north = lambda m: LAT + m / e.M
east = lambda m: LON + m / e.M / C


def way(i, nodes, **tags):
    return dict(type="way", id=i, nodes=[n for n, _, _ in nodes], geometry=[dict(lat=north(y), lon=east(x)) for _, x, y in nodes], tags=tags)


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    """A main road to the east (50 km/h, then 35 mph), a parallel service road 25 m north of it, and one cross street with its own signal."""
    monkeypatch.setattr(e, "_get", lambda *a, **k: pytest.fail("a test must not use the network"))
    ways = [way(1, [(10, 0, 0), (14, 280, 0), (11, 300, 0), (12, 600, 0)], highway="primary", maxspeed="50", lanes="2", ref="B 54;B 235"),
            way(2, [(12, 600, 0), (13, 1200, 0)], highway="primary", maxspeed="35 mph"),
            way(3, [(20, 0, 25), (21, 1200, 25)], highway="service"),
            way(4, [(30, 300, -200), (31, 300, -12), (11, 300, 0), (32, 300, 200)], highway="residential", maxspeed="30")]
    marks = [dict(type="node", id=14, tags=dict(highway="crossing", crossing="traffic_signals")),       # the same signal, marked twice
             dict(type="node", id=11, tags=dict(highway="traffic_signals")), dict(type="node", id=31, tags=dict(highway="traffic_signals")),
             dict(type="node", id=13, tags=dict(highway="stop"))]
    (tmp_path / "roads").mkdir()
    y, x = int(np.floor(LAT / e.TILE)), int(np.floor(LON / e.TILE))
    (tmp_path / f"roads/{y}_{x}.json.gz").write_bytes(gzip.compress(json.dumps(dict(elements=ways + marks)).encode()))
    (tmp_path / "heights").mkdir()                                       # a hillside that climbs 3% to the east
    n = 1201
    h = np.tile(np.arange(n) / (n - 1) * e.M * np.cos(np.radians(51)) * .03, (n, 1)).round().astype(">i2")
    (tmp_path / "heights/N51E006.hgt.gz").write_bytes(gzip.compress(h.tobytes()))
    (tmp_path / "weather").mkdir()
    (tmp_path / "weather/stations.csv").write_text("USAF,WBAN,LAT,LON,BEGIN,END\n111111,99999,+51.100,+006.000,20100101,20200101\n222222,99999,+51.300,+006.000,20100101,20200101\n")
    (tmp_path / "weather/11111199999_2016.csv").write_text('DATE,TMP,WND,VIS,AA1\n2016-06-01T08:00:00,"+0100,1","090,1,N,0050,1","010000,1,N,1",\n2016-06-01T09:00:00,"+9999,9","090,1,N,0070,1","008000,1,N,1","01,0012,9,1"\n')
    (tmp_path / "weather/22222299999_2016.csv").write_text('DATE,TMP,WND,VIS,AA1\n2016-06-01T09:00:00,"+0140,1","090,1,N,0010,1","001000,1,N,1",\n')
    return str(tmp_path)


def drive(trip="a", noise=0.0, back=False, step=10, start="2016-06-01 08:00"):
    x = np.arange(5, 1190, step, float)
    r = np.random.default_rng(0)
    lat, lon = north(r.normal(0, noise, len(x))), east(x + r.normal(0, noise, len(x)))
    if back:
        lat, lon = lat[::-1], lon[::-1]
    return pd.DataFrame(dict(trip=trip, car="c", time=np.arange(len(x)) * step / 10., speed=36., litres_per_hour=3., lat=lat, lon=lon,
                             utc=pd.Timestamp(start) + pd.to_timedelta(np.arange(len(x)) * step / 10., unit="s")))


@pytest.mark.parametrize("noise,step", [(0, 10), (5, 10), (3, 70)])
def test_road_facts_are_right(folder, noise, step):
    d = e.enrich(drive(noise=noise, step=step), folder, weather_facts=False, slope=False)
    x = (d.lon - LON) * e.M * C
    assert (d.speed_limit[x < 560] == 50).all() and np.allclose(d.speed_limit[x > 640], 56.327, atol=.01)       # never the service road
    assert (d.road_class == 5).all()
    assert d.signals.sum() == 1 and d.junctions.sum() == 1                                                        # not the signal of the cross street
    assert d.crossings.sum() == 1
    assert d.stop_signs.sum() == (x.max() > 1175)                                                                 # only if the trip gets there
    assert d.road_distance.median() <= max(noise, .1)


def test_slope_has_a_direction(folder):
    up, down = (e.enrich(drive(back=b), folder, weather_facts=False, roads=False).slope for b in (False, True))
    assert abs(up[20:-20].mean() - 3) < .15 and abs(down[20:-20].mean() + 3) < .15


def test_weather_uses_the_next_station_for_gaps(folder):
    d = e.enrich(pd.concat([drive("a"), drive("b", start="2016-06-01 09:05")]), folder, when="utc", timezone="Europe/Berlin", roads=False, slope=False)
    a, b = d[d.trip == "a"].iloc[0], d[d.trip == "b"].iloc[0]
    assert (a.temperature, a.wind, a.rain) == (10, 5, 0)
    assert (b.temperature, b.wind, b.rain) == (14, 7, 1.2)
    assert a.hour == 10 and a.month == 6 and a.weekend == 0


def test_far_from_any_road_stays_empty(folder):
    p = drive()
    p["lat"] += 500 / e.M
    d = e.enrich(p, folder, weather_facts=False, slope=False)
    assert d.speed_limit.isna().all() and d.signals.sum() == 0


def test_pieces_count_signals_per_km(folder):
    p = make_pieces(e.enrich(drive(), folder, weather_facts=False), metres=2000, counts=e.COUNTS)
    assert len(p) == 1 and np.isclose(p.signals[0] * p.km[0], 1) and abs(p.slope[0] - 3) < .3


def test_limit_text():
    assert [e.limit_kmh(t) for t in ("50", "none", "DE:urban", "50; 30", "signals", None, "DE:zone:30", "DE:30")] == [50, 130, 50, 50, None, None, 30, 30]
    assert np.isclose(e.limit_kmh("35 mph"), 56.327)


def test_command_makes_pieces(folder, tmp_path):
    from tripfuelsplit.cli import main
    drive().to_csv(tmp_path / "r.csv", index=False)
    main(["enrich", str(tmp_path / "r.csv"), "--when", "utc", "--timezone", "Europe/Berlin", "--sources", folder, "--out", str(tmp_path / "p.csv")])
    t = pd.read_csv(tmp_path / "p.csv")
    assert len(t) == 3 and {"slope", "speed_limit", "signals", "temperature", "hour", "power", "place"} <= set(t.columns)


def test_a_web_page_is_not_weather(folder, monkeypatch):
    monkeypatch.setattr(e, "_get", lambda *a, **k: b"<!DOCTYPE html><title>We have moved</title>")
    with pytest.raises(ConnectionError):
        e.weather(LAT, LON, "2017-06-01 08:00", "2017-06-01 09:00", folder)


def test_weather_over_new_year(folder):
    head = "DATE,TMP,WND,VIS,AA1\n"
    row = '{},"+0{}0,1","090,1,N,0050,1","010000,1,N,1",\n'
    for y, t in ((2016, (("2016-12-31T23:00:00", "03"), ("2016-12-31T23:50:00", "04"))), (2017, (("2017-01-01T00:00:00", "05"), ("2017-01-01T01:00:00", "06")))):
        for station in ("11111199999", "22222299999"):
            with open(f"{folder}/weather/{station}_{y}.csv", "w") as f:
                f.write(head + "".join(row.format(*r) for r in t))
    w = e.weather(LAT, LON, "2016-12-31 23:00", "2017-01-01 01:00", folder)
    assert w.temperature.tolist() == [3, 4, 6]


def test_slope_leaves_a_bridge_empty():
    x = np.arange(0, 6000.0, 20)
    s = e._slope(np.where((x > 2500) & (x < 3500), 100.0, 250.0), x)      # a flat bridge over a valley 150 m deep
    assert np.nanmax(np.abs(s)) <= 12 and np.isnan(s).any() and np.allclose(s[x < 1900], 0) and np.allclose(s[x > 4100], 0)
    assert np.allclose(e._slope(x * .03, x)[50:-50], 3)


def _station_file(rows):
    return ("DATE,TMP,WND,VIS,AA1\n" + "".join(f'{t:%Y-%m-%dT%H:%M:%S},"+0100,1","090,1,N,0050,1","010000,1,N,1",{a}\n' for t, a in rows)).encode()


def test_no_rain_entry_is_dry_only_where_rain_is_sent():
    t = pd.date_range("2016-01-01", periods=1000, freq="h")
    six = e._hourly(_station_file([(x, '"06,0012,9,1"' if k % 6 == 0 else "") for k, x in enumerate(t)]))
    one = e._hourly(_station_file([(x, '"01,0012,9,1"' if k % 20 == 0 else "") for k, x in enumerate(t)]))
    assert six.rain.isna().all() and (one.rain == 0).sum() == 950 and (one.rain == 1.2).sum() == 50


def test_short_roads_between_two_records_are_not_jumped_over(tmp_path):
    ways = [way(k, [(k, 100 * k, 0), (k + 1, 100 * k + 100, 0)], highway="primary") for k in range(1, 21)]
    marks = [dict(type="node", id=k, tags=dict(highway="traffic_signals")) for k in range(2, 21)]
    (tmp_path / "roads").mkdir()
    y, x = int(np.floor(LAT / e.TILE)), int(np.floor(LON / e.TILE))
    for a in (y - 1, y, y + 1):
        for b in (x - 1, x, x + 1):
            (tmp_path / f"roads/{a}_{b}.json.gz").write_bytes(gzip.compress(json.dumps(dict(elements=ways + marks if (a, b) == (y, x) else [])).encode()))
    for step in (20, 139, 181):                                              # 5 seconds at 14, 100 and 130 km/h
        m = np.arange(110, 2090, step, float)
        p = pd.DataFrame(dict(trip="a", car="c", time=np.arange(len(m)) * 5.0, speed=step * .72, litres_per_hour=5., lat=LAT, lon=east(m)))
        d = e.enrich(p, str(tmp_path), weather_facts=False, slope=False)
        assert d.signals.sum() == sum(m[0] < 100 * k < m[-1] for k in range(2, 21))


def test_facts_by_km_and_missing_fuel():
    n = 400
    d = pd.DataFrame(dict(trip="a", car="c", time=np.arange(n) * 1.0, speed=36.0, litres_per_hour=3.6, slope=1.0))
    d.loc[10:310, ["speed", "slope"]] = [0.0, 4.0]                            # five minutes standing on a 4% slope
    assert make_pieces(d, metres=5000).slope[0] < 1.1
    full = make_pieces(d, metres=5000)
    d.loc[5::3, "litres_per_hour"] = np.nan
    with pytest.warns(UserWarning):
        gaps = make_pieces(d, metres=5000)
    assert np.isclose(gaps.litres[0], full.litres[0], rtol=.02) and np.isclose(gaps.km[0], full.km[0], rtol=.05)


def test_from_records_to_traffic_by_road_number(folder):
    """The road number found by enrich is the key for the counts; the second stretch has no number and so no count."""
    d = e.enrich(drive(), folder, when="utc", weather_facts=False, slope=False)
    x = (d.lon - LON) * e.M * C
    assert (d.road[x < 560] == "B 54;B 235").all() and d.road[x > 640].isna().all()
    counts = pd.DataFrame(dict(point=7, hour=pd.to_datetime(["2016-06-01 10:00"]), vehicles=500.0))             # 08:00 UTC is 10:00 in summer
    points = pd.DataFrame(dict(point=[7], latitude=[LAT], longitude=[LON], road=["B54"]))
    t = add_traffic(d, counts, points, "Europe/Berlin", lat="lat", lon="lon")
    assert (t.vehicles_per_hour[x < 560] == 500).all() and t.vehicles_per_hour[x > 640].isna().all()
    make_pieces(t, counts=e.COUNTS)


def test_unknown_engine_speed_is_not_zero():
    t = np.arange(0, 400.0)
    d = pd.DataFrame(dict(trip=1, car=1, time=t, speed=36.0, litres_per_hour=3.0, rpm=2000.0))
    d.loc[150:310, "rpm"] = np.nan
    p = make_pieces(d)
    assert np.allclose(p.revs.dropna(), 3333.3, rtol=.02) and p.revs.isna().any() and p.revs.notna().any()
    d.loc[100:160, "speed"], d["rpm"] = 0.0, 800.0
    full = make_pieces(d).wait_minutes.sum()
    d.loc[100:160, "rpm"] = np.nan
    assert np.isclose(make_pieces(d).wait_minutes.sum(), full) and full > 1
    d.loc[100:160, "rpm"] = 0.0
    assert make_pieces(d).wait_minutes.sum() == 0


def test_one_lost_record_is_not_a_gap():
    d = pd.DataFrame(dict(trip=1, car=1, time=np.arange(0, 1100, 5.5), speed=72.0, litres_per_hour=5.0))
    km = make_pieces(d).km.sum()
    assert np.isclose(make_pieces(d[d.index % 4 != 2]).km.sum(), km, rtol=.02)
    assert make_pieces(d[(d.index < 50) | (d.index > 60)]).km.sum() < .97 * km                    # a minute without records is one


@pytest.mark.parametrize("text", ["zone:30", "DE:zone:30", "DE:zone30", "30"])
def test_zone_limits(text):
    assert e.limit_kmh(text) == 30
