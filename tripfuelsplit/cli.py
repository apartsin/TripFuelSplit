"""Command line: tripfuelsplit demo | tripfuelsplit enrich RECORDS.csv --when UTC_TIME --out PIECES.csv | tripfuelsplit checkdata DATA.csv | tripfuelsplit report DATA.csv --config CONFIG.json --out FOLDER"""
import argparse
import json
import os

import pandas as pd

from .checks import check_data
from .demo import CAR, DRIVING, JAMS, ROAD, WAIT, make_demo
from .facts import COUNTS, enrich
from .model import TripFuelSplit
from .pieces import make_pieces
from .vehicle import add_car_facts


def report(data, config, out, title="Fleet fuel report", price=None, currency="", fuel="petrol", dates={}):
    os.makedirs(out, exist_ok=True)
    problems = check_data(data, **{k: config[k] for k in ("trip", "car", "km", "litres") if k in config}, **dates)
    problems.to_csv(os.path.join(out, "data_check.csv"), index=False)
    m = TripFuelSplit(**config).fit(data)
    check = m.check()
    trips, cars = m.outliers()
    per_trip, per_car = m.value(price, fuel)
    for name, t in {"trips": m.explain().merge(m.trust(), on="trip"), "value_trips": per_trip, "value_cars": per_car, "habits": m.habits(), "review_trips": trips, "review_cars": cars}.items():
        t.round(4).to_csv(os.path.join(out, name + ".csv"), index=False)
    check.to_csv(os.path.join(out, "check.csv"))
    m.missing_facts(data).to_csv(os.path.join(out, "missing_facts.csv"))
    m.save(os.path.join(out, "model.pkl"))
    page = m.report(os.path.join(out, "report.html"), title, check=check, price=price, currency=currency, fuel=fuel, problems=problems)
    _show(problems)
    print("\nFuel differences between trips explained, on cars the models did not see (percent):\n")
    print(check.to_string())
    print(f"\nFor review (suggestions, not confirmed faults): {len(trips)} trips, {len(cars)} cars\nOne-page summary: {page}\nTables: {out}")
    return m


def _show(problems):
    if not len(problems):
        print("Data check: no problem found")
    for r in problems.itertuples():
        where = f" [{r.trips} trips, {r.cars} cars; for example {r.examples}]" if r.trips else ""
        print(f"{r.level}: {r.problem}{where}. {r.what_to_do}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="tripfuelsplit", description="Split each trip's fuel into expected, driving and unexplained.")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("demo", help="run on a made-up fleet").add_argument("--out", default="tripfuelsplit_demo")
    r = s.add_parser("report", help="train on your table and write all results")
    r.add_argument("data"), r.add_argument("--config", required=True), r.add_argument("--out", default="tripfuelsplit_out"), r.add_argument("--title", default="Fleet fuel report")
    r.add_argument("--price", type=float, help="money per litre"), r.add_argument("--currency", default=""), r.add_argument("--fuel", default="petrol", help="petrol, diesel, or kg CO2 per litre")
    c = s.add_parser("checkdata", help="look for problems in a table before training")
    c.add_argument("data"), c.add_argument("--out", help="also write the list to this CSV file")
    for q in (r, c):
        q.add_argument("--when", help="column with local date and time"), q.add_argument("--weather", help="column with the temperature from a weather service"), q.add_argument("--thermometer", help="column with the car's own outside temperature")
    n = s.add_parser("enrich", help="add road, slope and weather facts to raw records and cut them into road pieces")
    n.add_argument("data"), n.add_argument("--out", required=True, help="CSV file for the road pieces"), n.add_argument("--when", help="column with UTC date and time; without it no weather is added")
    n.add_argument("--timezone", help="for example Europe/Berlin; adds local hour, weekend and month"), n.add_argument("--metres", type=float, default=500), n.add_argument("--sources", default="tripfuelsplit_sources", help="folder that keeps the downloaded maps, heights and weather")
    n.add_argument("--cars", help="CSV file with car facts (make, model, engine_cc, and cylinders, turbo, weight_kg or power_kw); the records then need make, model and engine_cc")
    n.add_argument("--records", help="also write the enriched records to this CSV file")
    a = p.parse_args(argv)
    dates = {k: getattr(a, k) for k in ("when", "weather", "thermometer") if getattr(a, k, None)}
    if a.cmd == "demo":
        report(make_demo(waiting=True, jams=True)[0], dict(road=ROAD, driving=DRIVING + [WAIT], car_facts=CAR, waiting=[WAIT], place="place", jams=JAMS), a.out, "Fuel report of a made-up fleet", 1.8, "EUR")
    elif a.cmd == "checkdata":
        t = check_data(pd.read_csv(a.data), **dates)
        _show(t)
        if a.out:
            t.to_csv(a.out, index=False)
    elif a.cmd == "enrich":
        raw = pd.read_csv(a.data)
        if a.cars:
            raw = add_car_facts(raw, pd.read_csv(a.cars))
        d = enrich(raw, a.sources, a.when, a.timezone, weather_facts=bool(a.when))
        if a.records:
            d.to_csv(a.records, index=False)
        t = make_pieces(d, a.metres, counts=COUNTS)
        t.to_csv(a.out, index=False)
        print(f"{len(t)} road pieces of {t.trip.nunique()} trips in {a.out}. Road found for {100 * d.road_distance.notna().mean():.0f}% of the records, speed limit for {100 * d.speed_limit.notna().mean():.0f}%.")
    else:
        with open(a.config, encoding="utf8") as f:
            report(pd.read_csv(a.data), json.load(f), a.out, a.title, a.price, a.currency, a.fuel, dates)


if __name__ == "__main__":
    main()
