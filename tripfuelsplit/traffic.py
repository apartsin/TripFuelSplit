"""Traffic facts from hourly vehicle counts at fixed points, for example those of a road agency."""
import re

import numpy as np
import pandas as pd

TRAFFIC = ["traffic_vs_usual", "vehicles_per_hour", "truck_share"]


def _road(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def _hours(t, timezone, name):
    """Start of the local clock hour, without a time zone. Times that carry a zone are converted; others are taken as UTC."""
    t = pd.Series(pd.to_datetime(t, utc=True))
    if t.isna().any():
        raise ValueError(f"{name}: a time cannot be read")
    return t.dt.tz_convert(timezone).dt.tz_localize(None).dt.floor("h")


def add_traffic(data, counts, points, timezone, when="utc", lat="latitude", lon="longitude", road="road", within_km=10.0, least=8):
    """The same table with three traffic facts for each row; a gap where no counting point fits. It never guesses.

    data:     columns `when` (UTC, or with a time zone), `lat`, `lon` and `road` (road number such as "A 1"; several may be split by ";").
    counts:   columns point, hour (LOCAL clock time at which the counted hour starts) and vehicles; optionally trucks.
    points:   columns point, latitude, longitude, road.
    timezone: where the counting points are, such as "Europe/Berlin". It turns the times of `data` into local clock time, summer time included.
    road=None: for points without a road number. A row then gets the nearest point on ANY road, so only traffic_vs_usual is given:
               it tells whether the area is busier than usual, not how many vehicles were on the road of the trip.
    A row gets the nearest point on the same road, at most `within_km` away, that has a count in that hour.

    traffic_vs_usual:  vehicles in that hour divided by the middle count of the same point, weekday, hour and year (at least `least` such hours).
    vehicles_per_hour: vehicles in that hour, both directions. truck_share: trucks among them.
    """
    for t, n, need in ((data, "data", {when, lat, lon} | ({road} if road else set())), (counts, "counts", {"point", "hour", "vehicles"}), (points, "points", {"point", "latitude", "longitude"} | ({"road"} if road else set()))):
        if need - set(t.columns):
            raise ValueError(f"missing columns in {n}: {sorted(need - set(t.columns))}")
    c = counts.assign(hour=pd.to_datetime(counts.hour))
    if c.hour.dt.tz is not None:
        raise ValueError("counts: hour must be local clock time without a time zone")
    c = c[c.vehicles >= 0]
    c = c.groupby(["point", "hour"], as_index=False)[["vehicles"] + (["trucks"] if "trucks" in c else [])].mean()          # the hour that comes twice when summer time ends
    by = [c.point, c.hour.dt.year, c.hour.dt.dayofweek, c.hour.dt.hour]
    g = c.groupby(by).vehicles
    usual = g.transform("median").where(g.transform("size") >= least)
    c["traffic_vs_usual"] = (c.vehicles / usual.where(usual > 0))
    c["vehicles_per_hour"] = c.vehicles.astype(float)
    c["truck_share"] = (c.trucks / c.vehicles.where(c.vehicles > 0)).where(c.trucks >= 0) if "trucks" in c else np.nan
    table = c.set_index(["point", "hour"])[TRAFFIC]
    hour = _hours(data[when].to_numpy() if data[when].dt.tz is None else data[when].array, timezone, "data").to_numpy()
    a, b = data[lat].to_numpy(float), data[lon].to_numpy(float)
    names = data[road].map(lambda s: frozenset(_road(x) for x in str(s).split(";")) if pd.notna(s) else frozenset()) if road else pd.Series([frozenset({""})] * len(data))
    q = points.drop_duplicates("point")
    q = q.assign(_r=q.road.map(_road) if road else "")
    best, facts = np.full(len(data), np.inf), np.full((len(data), 3), np.nan)
    for r, of in q.groupby("_r"):
        rows = np.flatnonzero(names.map(lambda s: r in s).to_numpy())
        for p in of.itertuples() if len(rows) else ():
            d = 111.32 * np.hypot(a[rows] - p.latitude, (b[rows] - p.longitude) * np.cos(np.radians(p.latitude)))
            near = d <= within_km
            i = rows[near]
            if len(i):
                v = table.reindex(pd.MultiIndex.from_arrays([np.full(len(i), p.point), hour[i]])).to_numpy(float)
                take = np.isfinite(v[:, 1]) & (d[near] < best[i])
                best[i[take]], facts[i[take]] = d[near][take], v[take]
    out = data.copy()
    if not road:
        facts[:, 1:] = np.nan
    out[TRAFFIC] = facts
    out["count_point_km"] = np.where(np.isfinite(best), best, np.nan)
    return out


CALENDAR = ["local_hour", "weekday", "day_off", "holiday", "vacation"]


def add_calendar(data, timezone, when="utc", holidays=None, vacations=None):
    """The same table with facts of the local calendar: local_hour (0 to 23), weekday (0 is Monday), day_off, holiday, vacation.

    holidays:  dates of public holidays where the cars drive, as days or text such as "2016-10-03". Regions differ: give those of the region.
    vacations: (first day, last day) of each school vacation, both included.
    The day is the LOCAL day: 22:30 UTC on 2 October is already the holiday of 3 October in Berlin. Left out, a list gives a gap, not a 0.
    A year without any listed holiday also gives a gap. day_off is 1 on Sundays and holidays.
    """
    t = _hours(data[when].to_numpy() if data[when].dt.tz is None else data[when].array, timezone, "data")
    day, out = t.dt.normalize(), data.copy()
    out["local_hour"], out["weekday"] = t.dt.hour.to_numpy(float), t.dt.dayofweek.to_numpy(float)
    off = pd.DatetimeIndex(pd.to_datetime(list(holidays))).normalize() if holidays is not None else pd.DatetimeIndex([])
    out["holiday"] = np.where(day.dt.year.isin(set(off.year)), day.isin(off), np.nan).astype(float)
    out["day_off"] = np.where(out.weekday == 6, 1.0, out.holiday)
    out["vacation"] = np.nan if vacations is None else np.any([day.between(pd.Timestamp(a), pd.Timestamp(b)).to_numpy() for a, b in vacations] or [np.zeros(len(day), bool)], axis=0).astype(float)
    return out
