"""A made-up fleet with known answers, for trying the tool and for its tests."""
import numpy as np
import pandas as pd

ROAD = ["slope", "speed_limit", "temperature"]
CAR = ["engine_litres", "weight"]
DRIVING = ["power", "braking", "cruise"]
COST = {"power": 0.10, "braking": 0.05, "cruise": -0.03}   # change of log fuel per unit of driving beyond the expected


WAIT = "wait_minutes"
JAMS = ["pace", "moving_pace", "stops", "piece"]
IDLE = 0.9                                                  # litres per hour of an engine that stands and runs


def make_demo(cars=60, trips=40, pieces=16, places=400, seed=0, waiting=False, jams=False):
    """Returns (pieces table, truth per trip). Fuel = need of the trip x cost of driving x noise.
    Hard roads also make everyone drive harder, so raw driving misleads and only the part beyond the expected counts.
    waiting=True adds minutes of standing: some places have more of it, some trips meet more than usual; truth then also has waiting and moving.
    jams=True adds time and stops of each piece, and a jam over two pieces to a tenth of the trips; truth then also has jam."""
    r = np.random.default_rng(seed)
    slope, limit, hidden = r.normal(0, 1, places), r.choice([50, 70, 100], places), r.normal(0, 0.12, places)
    litres, habit = r.choice([1.2, 1.6, 2.0, 3.0], cars), r.normal(0, 0.7, (cars, 3))
    weight = 900 + 350 * litres + r.normal(0, 80, cars)
    n = cars * trips * pieces
    car = np.repeat(np.arange(cars), trips * pieces)
    trip = np.repeat(np.arange(cars * trips), pieces)
    start = np.repeat(r.integers(0, places, cars * trips), pieces)
    place = (start + np.tile(np.arange(pieces), cars * trips)) % places
    temp = np.repeat(r.normal(12, 9, cars * trips), pieces)
    mood = np.repeat(r.normal(0, 0.8, (cars * trips, 3)), pieces, axis=0)
    beyond = habit[car] + mood + r.normal(0, 0.8, (n, 3))
    usual = np.column_stack([0.9 * slope[place] + hidden[place] * 4, -0.02 * (limit[place] - 70), 0.03 * (limit[place] - 70)])
    need = (np.log(0.055) + 0.25 * (litres[car] - 1.6) + 0.10 * slope[place] - 0.002 * (limit[place] - 70) + hidden[place]
            - 0.006 * np.minimum(temp - 15, 0))
    drive = beyond @ np.array([COST[c] for c in DRIVING])
    stand = np.zeros(n)
    if waiting:
        q = np.random.default_rng(seed + 7919)
        light = q.gamma(1.0, 0.5, places) * (q.random(places) < 0.4)                        # usual minutes per km at each place
        luck = np.repeat(q.gamma(0.5, 2.0, cars * trips), pieces)                           # how the lights and jams fell on this trip
        minutes = light[place] * luck * q.gamma(2.0, 0.5, n)
        stand = IDLE / 60 * (minutes - light[place])                                        # litres per km beyond the usual waiting
    jam, jam_litres = np.zeros(n, bool), np.zeros(n)
    if jams:
        q = np.random.default_rng(seed + 104729)
        at = np.flatnonzero(q.random(cars * trips) < 0.1) * pieces + 0
        at = at + q.integers(0, pieces - 1, len(at))
        jam[at], jam[at + 1] = True, True
        extra = np.column_stack([q.normal(2, 0.4, n), q.normal(2, 0.4, n), -q.normal(1, 0.3, n)]) * jam[:, None]      # more speeding up and braking, less steady driving
        beyond = beyond + extra
        jam_litres = np.exp(need + drive) * np.expm1(extra @ np.array([COST[c] for c in DRIVING]))
        drive_all = drive + extra @ np.array([COST[c] for c in DRIVING])
        moving_pace = 60 / (0.7 * limit[place]) * np.exp(q.normal(0, 0.08, n)) * np.where(jam, 2.2, 1)
        usual_stops = q.random(places) < 0.3
        stops = (usual_stops[place] & (q.random(n) < 0.5)).astype(int) + np.where(jam, q.integers(2, 5, n), 0)
    noise = np.repeat(r.normal(0, 0.03, cars * trips), pieces) + r.normal(0, 0.03, n)
    km = np.full(n, 0.5)
    d = pd.DataFrame({"trip": trip, "car": ["car%02d" % c for c in car], "place": place, "km": km, "litres": (np.exp(need + (drive_all if jams else drive)) + (IDLE / 60 * minutes if waiting else 0)) * np.exp(noise) * km,
                      "slope": slope[place], "speed_limit": limit[place], "temperature": temp, "engine_litres": litres[car], "weight": weight[car]})
    for j, c in enumerate(DRIVING):
        d[c] = usual[:, j] + beyond[:, j]
    base = np.exp(need) * km
    truth = pd.DataFrame({"trip": trip, "car": d.car, "need": base, "driving": base * (np.exp(drive) - 1), "litres": d.litres})
    if waiting:
        d[WAIT] = minutes
        truth["need"] += IDLE / 60 * light[place] * km
        truth["moving"], truth["waiting"] = truth.driving, stand * km
        truth["driving"] = truth.moving + truth.waiting
    if jams:
        d["piece"], d["moving_pace"], d["stops"] = np.tile(np.arange(pieces), cars * trips), moving_pace, stops
        d["pace"] = moving_pace + 0.4 * stops + (minutes if waiting else 0)
        truth["jam"] = jam_litres * km
        truth["driving"] += truth.jam
    truth = truth.groupby("trip").agg({"car": "first", **{c: "sum" for c in truth.columns[2:]}})
    return d, truth
