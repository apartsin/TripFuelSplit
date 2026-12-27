"""TripFuelSplit: split each trip's fuel into what the trip needed, how it was driven, and what is left."""
from .model import TripFuelSplit
from .pieces import make_pieces
from .demo import make_demo

__all__ = ["TripFuelSplit", "make_pieces", "make_demo"]
__version__ = "0.2.0"
