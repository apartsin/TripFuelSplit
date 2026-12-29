import json

import numpy as np
import pandas as pd
import pytest

from tripfuelsplit import TripFuelSplit, check_data, make_demo, make_pieces
from tripfuelsplit.cli import main
from tripfuelsplit.report import why_thirsty
from tripfuelsplit.demo import CAR, COST, DRIVING, JAMS, ROAD, WAIT


@pytest.fixture(scope="module")
def fleet():
    d, truth = make_demo(cars=40, trips=24, pieces=12, places=200, seed=1)
    d.loc[d.car == "car05", "litres"] *= 1.35                       # a car that burns 35% more
    bad = d.trip.isin(d[d.car == "car07"].trip.unique()[:1])
    d.loc[bad, "litres"] *= 1.6                                     # one strange trip
    return d, truth, TripFuelSplit(ROAD, DRIVING, CAR, place="place").fit(d)


def test_parts_add_up(fleet):
    e = fleet[2].explain()
    assert np.allclose(e.expected + e.driving + e.unexplained, e.litres)
    assert np.allclose(e[[f"driving_{c}" for c in DRIVING]].sum(axis=1), e.driving)
    assert np.isclose(e.litres.sum(), fleet[0].litres.sum())


def test_planted_costs_are_found(fleet):
    for c in DRIVING:
        assert abs(fleet[2].cost_[c] - COST[c]) < 0.012


def test_driving_litres_match_truth(fleet):
    d, truth, m = fleet
    e = m.explain().set_index("trip")
    q = ~e.car.isin(["car05", "car07"])
    pe, pt = e.driving / e.expected, (truth.driving / truth.need)[e.index]
    own = lambda v: v - v.groupby(e.car).transform("mean")
    cars = lambda v: v[q].groupby(e.car[q]).mean()
    assert np.corrcoef(own(pe)[q], own(pt)[q])[0, 1] > 0.85         # trips of the same car
    assert np.corrcoef(cars(pe), cars(pt))[0, 1] > 0.95             # habits of different cars


def test_car_facts_do_not_hide_habits(fleet):
    """Car facts used for expected driving work like a name tag and hide the habits of the car's driver."""
    d, truth, m = fleet
    name_tag = TripFuelSplit(ROAD, DRIVING, CAR, by_car=DRIVING, place="place").fit(d)
    real = (truth.driving / truth.need).groupby(truth.car).mean()
    like = lambda k: np.corrcoef((lambda e: (e.driving / e.expected).groupby(e.car).mean())(k.explain())[real.index], real)[0, 1]
    assert like(m) > like(name_tag) + 0.05


def test_check_orders_the_methods(fleet):
    c = fleet[2].check(repeats=100)["same_car"]
    a, ab = c["expected fuel only (A)"], c["expected + driving (A and B)"]
    assert ab > c["A + raw driving"] > a
    assert ab > c["average of the same road (simple rival)"]
    assert abs(c["A + shuffled driving (must add about 0)"] - a) < 2


def test_each_car_is_held_out(fleet):
    d, _, m = fleet
    for k, a in enumerate(m.models_):
        seen = set(a["table"]["own"].index.get_level_values("car"))
        assert not seen & set(m.fold_.index[m.fold_ == k])


def test_outliers_find_the_planted_car_and_trip(fleet):
    trips, cars = fleet[2].outliers()
    assert cars.car.iloc[0] == "car05" and len(cars) <= 5
    assert trips.car.iloc[0] == "car07"


def test_habits_and_drivers(fleet):
    d, _, m = fleet
    h = m.habits()
    assert (h.low <= h.driving_percent).all() and (h.driving_percent <= h.high).all()
    names = pd.Series(np.where(np.arange(d.trip.max() + 1) % 2, "Ann", "Ben"))
    assert set(m.habits(by=names).who) == {"Ann", "Ben"}


def test_new_trips_save_and_load(fleet, tmp_path):
    d, _, m = fleet
    new, _ = make_demo(cars=3, trips=3, pieces=12, places=200, seed=1)
    new["car"] = "new_" + new.car
    m.save(tmp_path / "m.pkl")
    a, b = m.explain(new), TripFuelSplit.load(tmp_path / "m.pkl").explain(new)
    pd.testing.assert_frame_equal(a, b)
    old = d[d.trip < 5]
    x, y = m.explain(old).set_index("trip"), m.explain().set_index("trip").loc[range(5)]
    assert np.allclose(x.expected, y.expected)                      # known cars keep their held-out model


def test_order_of_rows_does_not_matter():
    d, _ = make_demo(cars=10, trips=6, pieces=8, places=80)
    kw = dict(road=ROAD, driving=DRIVING, car_facts=CAR, place="place")
    m = TripFuelSplit(**kw)
    with pytest.warns(UserWarning):
        m.fit(d)
    e1 = m.explain(d).set_index("trip").sort_index()
    e2 = m.explain(d.sample(frac=1, random_state=3)).set_index("trip").sort_index()
    assert np.allclose(e1.expected, e2.expected) and np.allclose(e1.driving, e2.driving)


def test_bad_tables_are_refused():
    d, _ = make_demo(cars=10, trips=2, pieces=4)
    m = TripFuelSplit(ROAD, DRIVING, CAR)
    for change, word in ((lambda x: x.drop(columns="power"), "missing"), (lambda x: x.assign(power=np.nan), "gaps"),
                         (lambda x: x.assign(litres=0), "above 0"), (lambda x: x.assign(trip=0), "shared"), (lambda x: x[x.car < "car05"], "cars")):
        with pytest.raises(ValueError, match=word):
            m.fit(change(d))
    with pytest.raises(RuntimeError):
        m.explain()
    with pytest.raises(ValueError, match="both"):
        TripFuelSplit(["power"], ["power"])


def test_missing_facts_are_reported(fleet):
    assert fleet[2].missing_facts(fleet[0]).empty
    d = fleet[0].copy()
    d.loc[d.car == "car03", "engine_litres"] = np.nan
    assert fleet[2].missing_facts(d).to_dict() == {"car03": "engine_litres"}


@pytest.fixture(scope="module")
def waiting_fleet():
    d, truth = make_demo(cars=40, trips=24, pieces=12, places=200, seed=1, waiting=True)
    return d, truth, TripFuelSplit(ROAD, DRIVING + [WAIT], CAR, waiting=[WAIT], place="place").fit(d)


def test_waiting_and_moving_match_truth(waiting_fleet):
    _, truth, m = waiting_fleet
    e = m.explain().set_index("trip")
    t = truth.loc[e.index]
    assert np.allclose(e.waiting + e.moving, e.driving) and np.allclose(t.waiting + t.moving, t.driving)
    for c, other in (("waiting", "moving"), ("moving", "waiting")):
        assert np.corrcoef(e[c] / e.litres, t[c] / t.litres)[0, 1] > 0.9
        assert 0.85 < np.polyfit(t[c] / t.litres, e[c] / e.litres, 1)[0] < 1.1          # right size, not only right order
        assert abs(np.corrcoef(e[c] / e.litres, t[other] / t.litres)[0, 1]) < 0.3
    h = m.habits()
    assert np.allclose(h.waiting_percent + h.moving_percent, h.driving_percent)


def test_waiting_must_be_a_driving_column():
    with pytest.raises(ValueError, match="waiting"):
        TripFuelSplit(ROAD, DRIVING, CAR, waiting=["wait_minutes"])


def test_nothing_is_left_on_average(fleet, waiting_fleet):
    """A trip driven as usual should not show a lasting offset as unexplained fuel."""
    e = waiting_fleet[2].explain()
    assert abs(np.average(np.log(e.litres / (e.expected + e.driving)), weights=e.km)) < 0.002


def test_pieces_count_waiting():
    speed = np.r_[np.full(100, 36.0), np.zeros(60), np.full(101, 36.0)]
    x = make_pieces(pd.DataFrame({"trip": 1, "car": "a", "time": np.arange(len(speed)), "speed": speed, "litres_per_hour": 1.0, "rpm": 800}), metres=5000)
    assert np.isclose(x.wait_minutes[0] * x.km[0], 1, atol=0.02) and np.isclose(x.revs_waiting[0] * x.km[0], 800, atol=15)
    assert np.allclose(x.revs_moving + x.revs_waiting, x.revs)


def test_pieces_from_raw_records():
    t = np.arange(0, 201)                                            # 200 s at 36 km/h = 2 km, steady, heading north
    p = pd.DataFrame({"trip": 1, "car": "a", "time": t, "speed": 36.0, "litres_per_hour": 1.8, "lat": 40 + t * 10 / 111320, "lon": 20.0, "rpm": 1500, "temperature": 5})
    x = make_pieces(p)
    assert np.isclose(x.km.sum(), 2, atol=0.06) and np.isclose(x.litres.sum(), 0.1, atol=0.004)
    assert np.allclose(x.braking, 0) and np.allclose(x.launch, 0) and np.allclose(x.speed_sq, 100)
    assert (x.cruise > 0.97).all() and np.allclose(x.revs, 2500) and x.place.str.endswith("N").all() and (x.temperature == 5).all()
    assert np.allclose(x.power, (10 * 0.132 + 0.000302 * 1000) * 100 * 1.5)


def read(path):
    with open(path, encoding="utf8") as f:
        return f.read()


def test_report_page(fleet, waiting_fleet, tmp_path):
    for m, parts in ((fleet[-1], ["needed", "driving", "unexplained"]), (waiting_fleet[-1], ["needed", "moving", "waiting", "unexplained"])):
        t, top, shares = why_thirsty(m.explain())
        assert list(shares) == parts and np.isclose(sum(shares.values()), 100)
        assert np.allclose(t[parts].sum(axis=1), t.extra) and 0.08 < top.mean() < 0.12
        page = read(m.report(tmp_path / "r.html", title="A <b> & Co"))
        assert "A &lt;b&gt; &amp; Co" in page and "nan" not in page and "Do not act" not in page and "http" not in page
        assert ("Waiting longer than usual" in page) == ("waiting" in parts)


def test_report_shares_match_truth(waiting_fleet):
    """The shares of the thirstiest trips agree with the planted ones, on the same trips."""
    _, truth, m = waiting_fleet
    e = m.explain()
    t = truth.loc[e.trip].reset_index()
    known = e[["trip", "car", "km", "litres"]].assign(expected=t.need, driving=t.driving, waiting=t.waiting, moving=t.moving)
    found, true = why_thirsty(e)[2], why_thirsty(known)[2]
    assert all(abs(found[k] - true[k]) < 6 for k in found), (found, true)


def test_report_warns_when_the_split_is_no_better(fleet, tmp_path):
    c = fleet[-1].check(20)
    c.loc["average of the same road (simple rival)", ["all_trips", "same_car"]] = 99
    assert "Do not act on this page" in read(fleet[-1].report(tmp_path / "r.html", check=c))


def test_report_says_when_only_trips_of_the_same_car_can_be_compared(waiting_fleet, tmp_path):
    m = waiting_fleet[-1]
    c = m.check(20)
    c.loc["expected fuel only (A)", "all_trips"] = c.all_trips["expected + driving (A and B)"] + 2
    page = read(m.report(tmp_path / "r.html", check=c))
    assert 'class="trust same_car"' in page and "Do not use it to compare cars" in page and "Do not act on this page" not in page
    assert "usually driven in a costly way" not in page and "Where the most fuel lies" not in page and "<b>Cars:</b>" not in page and "nan" not in page
    c.loc["expected fuel only (A)", "same_car"] = c.same_car["expected + driving (A and B)"]              # nothing for trips of the same car either
    page = read(m.report(tmp_path / "r.html", check=c))
    assert 'class="trust bad"' in page and "the driving measures add nothing" in page
    c.loc["expected fuel only (A)", "all_trips"] = 0                                                       # weak only for trips of the same car
    assert 'class="trust bad"' in read(m.report(tmp_path / "r.html", check=c))
    c["same_car"] = np.nan                                                                                 # one trip per car: nothing is known about the same car
    assert 'class="trust bad"' in read(m.report(tmp_path / "r.html", check=c))


def test_red_box_when_driving_is_noise(tmp_path):
    """Driving that has nothing to do with the fuel must never get a milder box than red."""
    for seed in range(3):
        d, _ = make_demo(cars=20, trips=20, pieces=8, places=100, seed=seed)
        r = np.random.default_rng(seed)
        for c in DRIVING:
            d[c] = r.normal(0, 1, len(d))
        m = TripFuelSplit(ROAD, DRIVING, CAR, place="place").fit(d)
        page = read(m.report(tmp_path / "r.html"))
        gain = m.check(20).loc["expected + driving (A and B)"] - m.check(20).loc["expected fuel only (A)"]
        assert max(gain.all_trips, gain.same_car) < 1, gain
        assert 'class="trust same_car"' not in page
        assert 'class="trust bad"' in page or max(gain.all_trips, gain.same_car) > 0, gain


def test_report_for_few_new_trips(waiting_fleet, tmp_path):
    d, _, m = waiting_fleet
    page = read(m.report(tmp_path / "r.html", data=d[d.trip < 3]))
    assert "3 trips by 1 car," in page and "nan" not in page and "No car has the 10 trips" in page


def test_command_line(tmp_path):
    d, _ = make_demo(cars=20, trips=8, pieces=8, places=80)
    d.to_csv(tmp_path / "pieces.csv", index=False)
    (tmp_path / "c.json").write_text(json.dumps(dict(road=ROAD, driving=DRIVING, car_facts=CAR, place="place")))
    main(["report", str(tmp_path / "pieces.csv"), "--config", str(tmp_path / "c.json"), "--out", str(tmp_path / "out")])
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"trips.csv", "habits.csv", "review_trips.csv", "review_cars.csv", "check.csv", "missing_facts.csv", "model.pkl", "report.html", "data_check.csv", "value_trips.csv", "value_cars.csv"}
    assert len(pd.read_csv(tmp_path / "out" / "trips.csv")) == 160
    main(["checkdata", str(tmp_path / "pieces.csv"), "--out", str(tmp_path / "p.csv")])
    assert (tmp_path / "p.csv").exists()


# ---------- likely traffic jams ----------
@pytest.fixture(scope="module")
def jam_fleet():
    d, truth = make_demo(cars=40, trips=24, pieces=12, places=200, seed=1, waiting=True, jams=True)
    return d, truth, TripFuelSplit(ROAD, DRIVING + [WAIT], CAR, waiting=[WAIT], place="place", jams=JAMS).fit(d)


def test_planted_jams_are_found(jam_fleet):
    _, truth, m = jam_fleet
    e = m.explain().set_index("trip")
    t = truth.loc[e.index]
    assert np.allclose(e.waiting + e.moving + e.jam, e.driving) and np.allclose(e.expected + e.driving + e.unexplained, e.litres)
    assert np.allclose(e[[f"driving_{c}" for c in m.driving]].sum(axis=1), e.driving)
    real, marked = t.jam > 0, e.jam_km > 0
    assert (marked & real).sum() > 0.9 * real.sum() and (marked & ~real).sum() < 0.1 * real.sum()
    assert (e.jam[~marked] == 0).all()
    assert 0.8 < e.jam[real].sum() / t.jam[real].sum() < 1.3
    assert np.corrcoef(e.moving / e.litres, t.moving / t.litres)[0, 1] > 0.9


def test_a_fleet_without_jams_gets_almost_no_marks():
    d, _ = make_demo(cars=20, trips=10, pieces=10, places=100, seed=2, jams=True)
    d["moving_pace"] = 60 / (0.7 * d.speed_limit) * np.exp(np.random.default_rng(0).normal(0, 0.08, len(d)))
    d["stops"], d["pace"] = 0, d.moving_pace
    e = TripFuelSplit(ROAD, DRIVING, CAR, place="place", jams=JAMS).fit(d).explain()
    assert (e.jam_km > 0).mean() < 0.01


def test_jam_columns_are_checked(jam_fleet):
    d = jam_fleet[0]
    m = TripFuelSplit(ROAD, DRIVING, CAR, jams=JAMS)
    with pytest.raises(ValueError, match="pace above 0"):
        m.fit(d.assign(pace=0))
    with pytest.raises(ValueError, match="twice"):
        m.fit(d.assign(piece=0))
    with pytest.raises(ValueError, match="four"):
        TripFuelSplit(ROAD, DRIVING, jams=["pace"])


def test_pieces_count_stops_and_time():
    speed = np.r_[np.full(100, 36.0), np.zeros(10), np.full(50, 36.0), np.zeros(200), np.full(101, 36.0)]
    x = make_pieces(pd.DataFrame({"trip": 1, "car": "a", "time": np.arange(len(speed)), "speed": speed, "litres_per_hour": 1.0}), metres=5000)
    assert x.stops[0] == 1                                           # the stop of 200 s is a long stop, not a jam
    assert np.isclose(x.moving_pace[0] * x.km[0], 250 / 60, atol=0.1) and np.isclose(x.pace[0] * x.km[0], 260 / 60, atol=0.1)


# ---------- trust ----------
def test_trust_gives_reasons(fleet):
    d, _, m = fleet
    t = m.trust()
    assert (t.trust == "high").mean() > 0.8 and ((t.reason == "") == (t.trust == "high")).all()
    one = d[d.trip == 100]
    new = pd.concat([one.assign(trip="usual"), one.assign(trip="hot", temperature=70), one.assign(trip="truck", weight=9000), one.assign(trip="unknown", engine_litres=np.nan),
                     one.assign(trip="road", place=-1), one.head(1).assign(trip="short"), one.assign(trip="two", place=-1, weight=np.nan)])
    q = m.trust(new).set_index("trip")
    assert q.trust.to_dict() == {"usual": "high", "hot": "low", "truck": "low", "unknown": "medium", "road": "medium", "short": "low", "two": "low"}
    for k, w in (("hot", "temperature"), ("truck", "weight"), ("unknown", "engine_litres"), ("road", "no other car"), ("short", "very short")):
        assert w in q.reason[k]


# ---------- values ----------
def test_values_add_up(jam_fleet):
    m = jam_fleet[2]
    e, (t, c) = m.explain().set_index("trip"), m.value(price=2.0, fuel="diesel")
    x = t.set_index("trip").loc[e.index]
    assert np.allclose(x.above_usual_litres, e.driving - e.jam) and np.allclose(x.cost, 2 * e.litres) and np.allclose(x.co2_kg, 2.69 * e.litres)
    assert np.allclose(x.litres_per_100km, 100 * e.litres / e.km)
    for k in ("litres", "above_usual_litres", "above_usual_cost", "co2_kg", "km"):
        assert np.isclose(t[k].sum(), c[k].sum())
    assert t.above_usual_litres.is_monotonic_decreasing and c.above_usual_litres.is_monotonic_decreasing
    assert "cost" not in m.value()[0] and np.allclose(m.value(fuel=1.0)[0].co2_kg, m.value(fuel=1.0)[0].litres)


def test_report_shows_the_new_parts(jam_fleet, tmp_path):
    page = read(jam_fleet[2].report(tmp_path / "r.html", price=1.8, currency="EUR", problems=check_data(jam_fleet[0])))
    for w in ("Likely traffic jams", "high trust", "EUR ", "tonnes of CO", "Above usual, litres", "data check found 0"):
        assert w in page, w
    assert "nan" not in page


# ---------- data check ----------
def diary(shift=0, hours=0):
    """Trips of 12 commuting cars over 10 weeks, with fewer trips at weekends; weather from a service, joined by the written date."""
    r = np.random.default_rng(4)
    days = pd.date_range("2024-01-01", periods=80)                     # a Monday
    temp = pd.Series(np.cumsum(r.normal(0, 3, 80)), days)
    rows = []
    for day in days[4:74]:
        for car in range(12):
            for h in ([7, 8, 16, 17, 12] if day.dayofweek < 5 else [11, 15]):
                if r.random() < 0.8:
                    rows.append((car, day + pd.Timedelta(f"{h}h") + pd.Timedelta(f"{r.integers(60)}min"), temp[day] + 1.5 + r.normal(0, 1)))
    d = pd.DataFrame(rows, columns=["car", "when", "thermometer"])
    d["when"] += pd.Timedelta(f"{shift}D") + pd.Timedelta(f"{hours}h")
    d["weather"] = temp.reindex(d.when.dt.normalize()).to_numpy()
    return d.assign(trip=np.arange(len(d)), km=r.uniform(3, 9, len(d)), litres=lambda x: x.km * 0.08 * r.uniform(0.8, 1.2, len(x)))


def found(d, **k):
    return " | ".join(check_data(d, **k).problem)


def test_shifted_dates_are_found():
    how = dict(when="when", weather="weather", thermometer="thermometer")
    assert found(diary(), **how) == ""
    for shift in (2, -1):
        text = found(diary(shift), **how)
        assert "not Saturday and Sunday" in text and f"weather of {abs(shift)} day(s) {'earlier' if shift > 0 else 'later'}" in text, text
    assert "not at night" in found(diary(hours=12), when="when")


def test_problems_in_pieces_are_found(fleet):
    d = diary()
    assert found(d) == "" and found(fleet[0]) == ""
    two = pd.DataFrame({"trip": [1, 1, 2, 2], "car": "a", "km": 0.5, "litres": [0.03, 0.05, 0.04, 0.04]})
    assert found(two) == ""                                             # equal totals, different trips
    twice = pd.concat([d, d[d.trip == 5].assign(trip=9999)])
    gallons = d.assign(litres=np.where(d.car == 3, d.litres / 3.785, d.litres))
    for bad, word in ((d.assign(km=-1.0), "zero or negative"), (d.assign(trip=0), "shared by two cars"), (twice, "appears twice"),
                      (d.assign(litres=np.where(d.trip == 5, 90, d.litres)), "impossible fuel use"), (gallons, "a car uses over 3 times")):
        assert word in found(bad), word
    assert set(check_data(gallons).examples[0].split(", ")) <= set(map(str, d.trip[d.car == 3]))


def test_problems_in_raw_records_are_found():
    def trip(k, car, v=50.0):
        t = np.arange(300)
        return pd.DataFrame({"trip": k, "car": car, "time": t, "speed": v, "litres_per_hour": 4.0 + k / 10, "lat": 40 + t * v / 3.6 / 111195, "lon": 20.0})
    d = pd.concat([trip(k, "ab"[k % 2]) for k in range(6)], ignore_index=True)
    assert found(d) == ""

    def change(col, rows, value):
        x = d.copy()
        x.loc[rows, col] = value
        return x
    for bad, word in ((change("speed", 5, 400), "impossible speed"), (change("litres_per_hour", 5, -1), "impossible fuel rate"), (change("lat", 100, 41.0), "position jumps"),
                      (change("time", slice(100, 299), np.arange(200) + 160), "breaks of more than 10 seconds"), (change("time", 5, 4), "same time"),
                      (change("lat", slice(0, 299), 40.0), "stands still"), (change("speed", 5, np.nan), "gaps in speed"),
                      (d.assign(speed=np.where(d.car == "a", d.speed / 1.609, d.speed)), "miles per hour"), (d.iloc[::5], "slow records"), (d.iloc[::-1], "runs backwards")):
        assert word in found(bad), (word, found(bad))
