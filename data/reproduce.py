"""Share of fuel differences explained for trips of the same car, with the tool's default model. Usage: python reproduce.py us_pieces.csv.gz"""
import sys

import pandas as pd

from tripfuelsplit import TripFuelSplit

ROAD = ["slope", "speed_limit", "road_class", "lanes", "oneway", "link", "signals", "stop_signs", "crossings", "bus_stops", "junctions", "minutes"]
DRIVING = ["revs_waiting", "revs_moving", "power", "braking", "launch", "speed_sq", "coast", "cruise"]

pieces = pd.read_csv(sys.argv[1])
m = TripFuelSplit(ROAD, DRIVING, ["engine_cc"], by_car=["revs_waiting", "revs_moving"]).fit(pieces)
print(m.check().round(1).to_string())
