import gzip
import json

import numpy as np
import pandas as pd
import pytest

from tripfuelsplit import facts as e
from tripfuelsplit import make_pieces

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
    ways = [way(1, [(10, 0, 0), (14, 280, 0), (11, 300, 0), (12, 600, 0)], highway="primary", maxspeed="50", lanes="2"),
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
    assert [e.limit_kmh(t) for t in ("50", "none", "DE:urban", "50; 30", "signals", None)] == [50, 130, 50, 50, None, None]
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
