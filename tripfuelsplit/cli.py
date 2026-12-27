"""Command line: tripfuelsplit demo | tripfuelsplit report DATA.csv --config CONFIG.json --out FOLDER"""
import argparse
import json
import os

import pandas as pd

from .demo import CAR, DRIVING, ROAD, WAIT, make_demo
from .model import TripFuelSplit


def report(data, config, out, title="Fleet fuel report"):
    os.makedirs(out, exist_ok=True)
    m = TripFuelSplit(**config).fit(data)
    check = m.check()
    trips, cars = m.outliers()
    for name, t in {"trips": m.explain(), "habits": m.habits(), "review_trips": trips, "review_cars": cars}.items():
        t.round(4).to_csv(os.path.join(out, name + ".csv"), index=False)
    check.to_csv(os.path.join(out, "check.csv"))
    m.missing_facts(data).to_csv(os.path.join(out, "missing_facts.csv"))
    m.save(os.path.join(out, "model.pkl"))
    page = m.report(os.path.join(out, "report.html"), title, check=check)
    print("Fuel differences between trips explained, on cars the models did not see (percent):\n")
    print(check.to_string())
    print(f"\nFor review (suggestions, not confirmed faults): {len(trips)} trips, {len(cars)} cars\nOne-page summary: {page}\nTables: {out}")
    return m


def main(argv=None):
    p = argparse.ArgumentParser(prog="tripfuelsplit", description="Split each trip's fuel into expected, driving and unexplained.")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("demo", help="run on a made-up fleet").add_argument("--out", default="tripfuelsplit_demo")
    r = s.add_parser("report", help="train on your table and write all results")
    r.add_argument("data"), r.add_argument("--config", required=True), r.add_argument("--out", default="tripfuelsplit_out"), r.add_argument("--title", default="Fleet fuel report")
    a = p.parse_args(argv)
    if a.cmd == "demo":
        report(make_demo(waiting=True)[0], dict(road=ROAD, driving=DRIVING + [WAIT], car_facts=CAR, waiting=[WAIT], place="place"), a.out, "Fuel report of a made-up fleet")
    else:
        with open(a.config, encoding="utf8") as f:
            report(pd.read_csv(a.data), json.load(f), a.out, a.title)


if __name__ == "__main__":
    main()
