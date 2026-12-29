"""Turn second-by-second vehicle records into road pieces with driving measures."""
import warnings

import numpy as np
import pandas as pd

DRIVING = ["power", "braking", "launch", "speed_sq", "coast", "cruise", "wait_minutes"]


def make_pieces(points, metres=500, place_metres=None, mass_kg=1500.0, counts=()):
    """One row per road piece from raw records.

    points: columns trip, car, time (seconds), speed (km/h), litres_per_hour; optional lat, lon, rpm.
    Any other column (weather, speed limit, slope, car facts) is averaged over the km of the piece if it is a number. Columns named in `counts`
    (how many signals, stop signs or junctions are passed at the record) become a number per km instead.

    Driving measures, per km or as a share of time:
      power     energy the car asks for at the wheels (speeding up, rolling, air), kJ per km for a car of `mass_kg`
      braking   speed lost by slowing down
      launch    speed gained below 30 km/h
      speed_sq  mean of speed squared
      coast     share of time slowing gently
      cruise    share of time at a steady speed above 20 km/h
      wait_minutes  minutes per km below 5 km/h with the engine running; name it in `waiting`
      pace, moving_pace, stops   minutes per km, minutes per km above 5 km/h, and number of stops of 3 seconds or more. Together with
                `piece` they are the four columns for `jams`. A stop of 3 minutes or more is not a jam and is left out of them
      revs      engine turns per km, only when rpm is given; revs_moving and revs_waiting are its two parts.
                Use either revs, or revs_moving with revs_waiting (then leave out wait_minutes)
    `place` is the map square (default: as long as a piece) and the direction of travel, only when lat and lon are given.
    """
    need = {"trip", "car", "time", "speed", "litres_per_hour"}
    if need - set(points.columns):
        raise ValueError(f"missing columns: {sorted(need - set(points.columns))}")
    d = points.sort_values(["trip", "time"], kind="stable").reset_index(drop=True)
    known = np.isfinite(d.speed.astype(float)) & np.isfinite(d.litres_per_hour.astype(float))
    if not known.all():                               # never counted as zero: the next record covers the time, up to the limit below
        warnings.warn(f"{int((~known).sum())} records without speed or fuel are left out")
        d = d[known].reset_index(drop=True)
    if "rpm" in d:
        d["rpm"] = d.rpm.groupby(d.trip).transform(lambda x: x.ffill(limit=5).bfill(limit=5))
    new = d.trip.ne(d.trip.shift())
    dt = d.time.diff().where(~new, 0.0)
    if (dt < 0).any():
        raise ValueError("time must grow within a trip")
    step = dt.where(~new).groupby(d.trip).transform("median").fillna(0)
    dt = dt.where(dt <= (2.5 * step).clip(10, 30), 0.0)      # a gap in the record is not driving; one lost record is not a gap
    v = d.speed / 3.6
    accel = (v.diff().where(~new, 0.0) / dt.replace(0, np.nan)).fillna(0).clip(-8, 8)
    km = v * dt / 1000
    along = km.groupby(d.trip).cumsum()
    piece = np.floor(along / (metres / 1000)).astype(int)
    moving = d.speed > 5
    kj = np.maximum(v * (1.1 * accel + 0.132) + 0.000302 * v ** 3, 0) * dt * mass_kg / 1000
    part = pd.DataFrame({
        "trip": d.trip, "piece": piece, "km": km, "seconds": dt, "litres": d.litres_per_hour * dt / 3600,
        "power": kj, "braking": v * (-accel).clip(lower=0) * dt, "launch": v * accel.clip(lower=0) * dt * (d.speed < 30),
        "speed_sq": v ** 2 * km, "coast": dt * (moving & (accel < -0.1) & (accel > -0.8)),
        "cruise": dt * ((d.speed > 20) & (accel.abs() < 0.15)), "wait_minutes": dt * ~moving / 60})
    if "rpm" in d:
        part["revs"] = d.rpm * dt / 60
        part["wait_minutes"] = part.wait_minutes.where(~(d.rpm <= 0), 0.0)      # engine off is not waiting with the engine running; unknown is not off
        part["_no_rpm"] = dt.where(d.rpm.isna(), 0.0)
        part["revs_moving"], part["revs_waiting"] = part.revs.where(moving, 0.0), part.revs.where(~moving, 0.0)
    still = ~moving
    stop = (still & ~(still.shift(fill_value=False) & ~new)).cumsum().where(still)          # one number per stop
    length = dt.groupby(stop).transform("sum")
    long = still & (length >= 180)
    part["_time"], part["_moving"] = dt.where(~long, 0) / 60, dt.where(moving, 0) / 60
    part["stops"] = (still & ~long & (length >= 3) & ~stop.duplicated()).astype(int)
    key = ["trip", "piece"]
    out = part.groupby(key, sort=False).sum(min_count=1)
    keep = [c for c in d.columns if c not in need | {"lat", "lon", "rpm"} and pd.api.types.is_numeric_dtype(d[c])]
    more = d[["trip", "car"] + keep + [c for c in ("lat", "lon") if c in d]].assign(piece=piece).groupby(key, sort=False)
    out["car"] = more["car"].first()
    if "rpm" in d:                                    # engine turns stay empty where too little is known, rather than too low
        out.loc[out.pop("_no_rpm") > 0.05 * out.seconds, ["revs", "revs_moving", "revs_waiting"]] = np.nan
    for c in keep:
        if c in counts:
            out[c] = more[c].sum() / out.km
        else:                                         # by km: how long the car stood somewhere must not enter the facts of the road
            by = [d.trip, piece]
            out[c] = (d[c] * km).groupby(by, sort=False).sum() / km.where(d[c].notna(), 0.0).groupby(by, sort=False).sum().replace(0, np.nan)
            low, high = more[c].min(), more[c].max()
            out[c] = out[c].where(low != high, low)    # one value stays exactly that value
    if {"lat", "lon"} <= set(d.columns):
        size = (place_metres or metres) / 111320
        first, last = more[["lat", "lon"]].first(), more[["lat", "lon"]].last()
        mid = (first + last) / 2
        shrink = np.cos(np.radians(mid.lat.round(1))).clip(lower=0.05)
        turn = np.degrees(np.arctan2((last.lon - first.lon) * shrink, last.lat - first.lat)) % 360
        way = (np.floor((turn + 45) / 90) % 4).astype(int)
        out["place"] = (np.floor(mid.lat / size).astype(int).astype(str) + "_" + np.floor(mid.lon * shrink / size).astype(int).astype(str)
                        + "_" + way.map({0: "N", 1: "E", 2: "S", 3: "W"}))
    out = out[(out.km > 0.05) & (out.litres > 0)].copy()
    out["moving_pace"] = out.pop("_moving").clip(lower=1e-3) / out.km
    out["pace"] = np.maximum(out.pop("_time") / out.km, out.moving_pace)
    for c in ["power", "braking", "launch", "speed_sq", "wait_minutes"] + (["revs", "revs_moving", "revs_waiting"] if "revs" in out else []):
        out[c] /= out.km
    for c in ["coast", "cruise"]:
        out[c] /= out.seconds
    return out.reset_index()
