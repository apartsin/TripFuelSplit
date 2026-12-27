"""A made-up fleet with known answers, for trying the tool and for its tests."""
import numpy as np
import pandas as pd

ROAD = ["slope", "speed_limit", "temperature"]
CAR = ["engine_litres", "weight"]
DRIVING = ["power", "braking", "cruise"]
COST = {"power": 0.10, "braking": 0.05, "cruise": -0.03}   # change of log fuel per unit of driving beyond the expected


def make_demo(cars=60, trips=40, pieces=16, places=400, seed=0):
    """Returns (pieces table, truth per trip). Fuel = need of the trip x cost of driving x noise.
    Hard roads also make everyone drive harder, so raw driving misleads and only the part beyond the expected counts."""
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
    noise = np.repeat(r.normal(0, 0.03, cars * trips), pieces) + r.normal(0, 0.03, n)
    km = np.full(n, 0.5)
    d = pd.DataFrame({"trip": trip, "car": ["car%02d" % c for c in car], "place": place, "km": km, "litres": np.exp(need + drive + noise) * km,
                      "slope": slope[place], "speed_limit": limit[place], "temperature": temp, "engine_litres": litres[car], "weight": weight[car]})
    for j, c in enumerate(DRIVING):
        d[c] = usual[:, j] + beyond[:, j]
    base = np.exp(need) * km
    truth = pd.DataFrame({"trip": trip, "car": d.car, "need": base, "driving": base * (np.exp(drive) - 1), "litres": d.litres})
    truth = truth.groupby("trip").agg(car=("car", "first"), need=("need", "sum"), driving=("driving", "sum"), litres=("litres", "sum"))
    return d, truth
