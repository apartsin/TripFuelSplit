"""TripFuelSplit: split each trip's fuel into what the trip needed, how it was driven, and what is left."""
from .model import TripFuelSplit
from .pieces import make_pieces
from .demo import make_demo
from .checks import check_data, cylinder_filling
from .facts import enrich
from .vehicle import add_car_facts

__all__ = ["TripFuelSplit", "make_pieces", "make_demo", "check_data", "cylinder_filling", "enrich", "add_car_facts"]
__version__ = "0.6.0"
