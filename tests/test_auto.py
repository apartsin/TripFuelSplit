"""model='auto': the training cars choose the size of the first model."""
import numpy as np
import pytest

from tripfuelsplit import TripFuelSplit
from tripfuelsplit.demo import CAR, DRIVING, ROAD, make_demo


def fleet(cars=12, seed=3):
    d = make_demo(cars=cars, trips=12, pieces=8, seed=seed)[0]
    tag = np.random.default_rng(0).normal(0, 1, cars)                       # facts that say nothing but which car it is
    n = d.car.astype("category").cat.codes.to_numpy()
    return d.assign(built=tag[n], month=tag[::-1][n])


def model(**k):
    return TripFuelSplit(ROAD + ["month"], DRIVING, CAR + ["built"], model="auto", extra=["month", "built"], folds=3, **k)


@pytest.fixture(scope="module")
def fitted():
    d = fleet()
    return d, model().fit(d)


def test_every_group_of_cars_gets_a_choice_from_the_menu(fitted):
    c = fitted[1].choices_
    assert len(c) == 3 and set(c.chosen) <= set(c.columns[1:]) and np.isfinite(c.iloc[:, 1:].to_numpy(float)).all()
    assert fitted[1].explain().notna().all().all()


def test_a_simple_choice_ignores_the_extra_facts(fitted):
    d, m = fitted
    simple = m.choices_.chosen.str.startswith("core").to_numpy()
    assert simple.any()                                                     # name tags do not win in a fleet of 12 cars
    q = d[d.car.map(m.fold_).isin(np.flatnonzero(simple))]
    a, b = m.explain(q), m.explain(q.assign(month=99.0, built=-99.0))
    assert np.allclose(a.expected, b.expected)


def test_held_back_cars_play_no_part_in_the_choice(fitted):
    d, m = fitted
    k = d.car.map(m.fold_).to_numpy() == 0
    r = np.random.default_rng(1)
    spoilt = d.assign(litres=np.where(k, d.litres * np.exp(r.normal(0, 1, len(d))), d.litres))
    other = model().fit(spoilt)
    assert m.fold_.equals(other.fold_)
    assert m.choices_.iloc[0].equals(other.choices_.iloc[0])                # the group that was spoilt is judged by the same model as before
    assert not m.choices_.iloc[1:, 1:].equals(other.choices_.iloc[1:, 1:])


def test_extra_must_be_road_or_car_facts():
    with pytest.raises(ValueError):
        TripFuelSplit(ROAD, DRIVING, CAR, model="auto", extra=["power"])
