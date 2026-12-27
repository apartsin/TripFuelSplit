"""Train on a made-up fleet and print the results. Replace make_demo() with your own table."""
from tripfuelsplit import TripFuelSplit, make_demo

pieces, _ = make_demo()
model = TripFuelSplit(road=["slope", "speed_limit", "temperature"], driving=["power", "braking", "cruise"],
                  car_facts=["engine_litres", "weight"], place="place")
model.fit(pieces)
print(model.check(), "\n")
print(model.explain().head(), "\n")
print(model.habits().head(), "\n")
trips, cars = model.outliers()
print("For review:", len(trips), "trips and", len(cars), "cars")
