import numpy as np
import pandas as pd
import pytest

from tripfuelsplit import add_car_facts, check_data, cylinder_filling

SPECS = pd.DataFrame(dict(make=["Opel", "Opel", "Opel", "Ford"], model=["Corsa D", "Corsa D", "Corsa D", "C-Max"], engine_cc=[1398, 1364, 1364, 998],
                          year_from=[2006, 2012, 2012, 2012], year_to=[2014, 2014, 2014, 2019], cylinders=[4, 4, 4, 3], turbo=[0, 1, 0, 1], weight_kg=[1130, 1180, 1160, 1316]))


def test_car_facts_match_and_never_guess():
    d = pd.DataFrame(dict(make=["opel ", "FORD", "Opel", "Fiat", "Opel"], model=["corsa d", "C Max", "Corsa D", "Panda", "Corsa D"], engine_cc=[1400, 1000, 1364, 1200, 1400], year=[2013, 2014, 2013, 2010, 1999]), index=[5, 6, 7, 8, 9])
    r = add_car_facts(d, SPECS)
    assert list(r.index) == [5, 6, 7, 8, 9] and r.turbo.iloc[0] == 0 and r.cylinders.iloc[1] == 3
    assert np.isnan(r.turbo.iloc[2]) and r.cylinders.iloc[2] == 4          # two engines of the same size disagree on turbo
    assert r.loc[[8, 9], ["cylinders", "turbo", "weight_kg"]].isna().all().all() and list(r.car_facts_found) == [3, 3, 1, 0, 0]


def test_own_values_are_kept():
    d = pd.DataFrame(dict(make=["Ford"], model=["C-Max"], engine_cc=[998], weight_kg=[1500.0]))
    r = add_car_facts(d, SPECS)
    assert r.weight_kg.iloc[0] == 1500 and r.turbo.iloc[0] == 1


def test_missing_columns():
    with pytest.raises(ValueError):
        add_car_facts(pd.DataFrame(dict(make=["a"])), SPECS)


def _trip(name, full, cc=1600.0):
    t = np.arange(300.0)
    v = np.where(t % 60 < 20, 0, 40.0)
    rpm = np.where(v < 2, 800.0, 1800.0)
    share = np.where(v < 2, full, 0.6)
    return pd.DataFrame(dict(trip=name, car=name, time=t, speed=v, rpm=rpm, engine_cc=cc, litres_per_hour=share * rpm * cc * 1e-5 * 3600 / 14.7 / 745))


def test_diesel_is_found():
    d = pd.concat([_trip("petrol", 0.2), _trip("diesel", 0.8)], ignore_index=True)
    f = cylinder_filling(d)
    assert abs(f["petrol"] - 0.2) < 1e-6 and abs(f["diesel"] - 0.8) < 1e-6
    r = check_data(d)
    r = r[r.problem.str.contains("diesel")]
    assert len(r) == 1 and r.trips.iloc[0] == 1 and r.examples.iloc[0] == "diesel"
