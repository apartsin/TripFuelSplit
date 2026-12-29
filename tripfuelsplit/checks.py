"""Look for problems in the data before any model is trained."""
import numpy as np
import pandas as pd

COLUMNS = ["level", "problem", "rows", "trips", "cars", "examples", "what_to_do"]


DIESEL = 0.475          # middle of the empty gap between 12,122 petrol trips in the US (none above 0.45) and 19 odd trips in Germany (0.50 to 0.90)


def cylinder_filling(points, trip="trip"):
    """How full the cylinders are when the car stands or slows down, one number per trip (middle value; empty with fewer than 5 such records).

    points: trip, time (s), speed (km/h), rpm, engine_cc (engine size in cm3) and air (g/s) or litres_per_hour, which is turned back into air
    with the petrol formula. About 0.2 for petrol engines, 0.5 or more for diesels, which have no throttle.
    """
    d = points.sort_values([trip, "time"], kind="stable")
    v, rpm = d.speed.astype(float), d.rpm.astype(float)
    air = d.air.astype(float) if "air" in d else d.litres_per_hour.astype(float) * 14.7 * 745 / 3600
    slowing = v.groupby(d[trip]).shift(-1) - v < -4
    use = (rpm > 500) & (d.engine_cc > 0) & (((v < 2) & (rpm < 1200)) | ((v > 20) & slowing))
    full = (air / (rpm * d.engine_cc * 1e-5))[use].groupby(d[trip][use])
    return full.median().where(full.size() >= 5).rename("cylinder_filling")


def _far(a, b, c, d):
    """Metres between two positions given in degrees."""
    x = np.radians(d - b) * np.cos(np.radians((a + c) / 2))
    return 6371000 * np.hypot(x, np.radians(c - a))


class _List:
    def __init__(self, d, trip, car):
        self.d, self.trip, self.car, self.rows = d, trip, car, []

    def add(self, level, problem, mask, what):
        q = np.asarray(mask, bool)
        if q.any():
            t = self.d.loc[q, self.trip].unique()
            self.rows.append([level, problem, int(q.sum()), len(t), self.d.loc[q, self.car].nunique(), ", ".join(map(str, t[:5])), what])

    def note(self, problem, what, level="warning"):
        self.rows.append([level, problem, 0, 0, 0, "", what])

    def table(self):
        t = pd.DataFrame(self.rows, columns=COLUMNS)
        return t.sort_values("level", key=lambda s: s.map({"error": 0, "warning": 1}), kind="stable").reset_index(drop=True)


def check_data(data, when=None, weather=None, thermometer=None, trip="trip", car="car", km="km", litres="litres"):
    """Returns a table with one line per problem found; an empty table means that none of the checks fired.

    data: either second-by-second records (as for make_pieces: trip, car, time, speed, litres_per_hour, optional lat and lon)
          or the table of road pieces (trip, car, km, litres).
    when:        column with the local date and time (of the row or of the start of the trip). Needed for the check of shifted dates.
    weather:     column with the temperature from a weather service, joined by date.
    thermometer: column with the temperature measured by the car itself. With `when` and `weather` it shows weather joined to the wrong day.
    """
    d = data.reset_index(drop=True)
    points = {"time", "speed", "litres_per_hour"} <= set(d.columns)
    need = [trip, car] + ([] if points else [km, litres]) + [c for c in (when, weather, thermometer) if c]
    gone = [c for c in need if c not in d.columns]
    if gone:
        raise ValueError(f"missing columns: {gone}")
    if not len(d):
        raise ValueError("the table is empty")
    out = _List(d, trip, car)
    out.add("error", "a trip number is shared by two cars", d.groupby(trip)[car].transform("nunique") > 1, "make trip numbers unique")
    per_trip = _points(d, out, trip, car) if points else _pieces(d, out, trip, car, km, litres)
    _repeated(d, out, per_trip, trip, car)
    if points and {"rpm", "engine_cc"} <= set(d.columns):
        f = cylinder_filling(d, trip)
        out.add("warning", "the engine breathes like a diesel", d[trip].isin(f.index[f > DIESEL]), "a petrol engine is about 0.2 full at rest, a diesel 0.5 or more; check the fuel type and engine size, since fuel worked out from air flow with the petrol formula is far too high for a diesel")
    _units(d, out, per_trip, trip, car)
    if when:
        _dates(d, out, when, weather, thermometer, trip)
    return out.table()


def _points(d, out, trip, car):
    d_ = d.sort_values([trip, "time"], kind="stable")
    back = d.groupby(trip).time.diff() < 0
    out.add("error", "time runs backwards within a trip", back, "sort the records of each trip by time")
    out.add("error", "two records with the same time in one trip", d.duplicated([trip, "time"], keep="first"), "keep one record per moment")
    v, f = d.speed.astype(float), d.litres_per_hour.astype(float)
    out.add("error", "impossible speed (below 0 or above 250 km/h)", (v < 0) | (v > 250), "remove these records; check the unit (km/h)")
    out.add("error", "impossible fuel rate (below 0 or above 150 litres per hour)", (f < 0) | (f > 150), "remove these records; check the unit (litres per hour)")
    out.add("error", "gaps in speed or fuel", ~np.isfinite(v) | ~np.isfinite(f), "drop or fill these records")
    same = d_[trip].eq(d_[trip].shift())
    dt = d_.time.diff().where(same)
    out.add("warning", "breaks of more than 10 seconds in the record", (dt > 10).reindex(d.index), "the time and distance of a break are not counted; split the trip there or drop trips with long breaks")
    step = dt.groupby(d_[trip]).median()
    slow = step[step > 2].index
    out.add("warning", "slow records (more than 2 seconds apart)", d[trip].isin(slow), "braking and speeding up are blurred; the method was tested on records about one second apart")
    use = dt.where(dt <= 10, 0).fillna(0)
    t = pd.DataFrame({"trip": d_[trip], "car": d_[car], "km": v[d_.index] / 3600 * use, "litres": f[d_.index] / 3600 * use})
    t = _totals(t)
    if {"lat", "lon"} <= set(d.columns):
        m = pd.Series(_far(d_.lat.shift(), d_.lon.shift(), d_.lat, d_.lon), d_.index).where(same)
        drive = (v[d_.index] + v[d_.index].shift()).where(same) / 7.2 * dt
        jump = (m > 200) & (m > 3 * drive + 100) & (m / dt.replace(0, np.nan) > 250 / 3.6)
        out.add("warning", "position jumps", jump.reindex(d.index), "the place of these records is wrong; remove the records or correct the positions")
        q = (dt > 0) & (dt <= 10) & ~jump
        gps, odo = (m[q] / 1000).groupby(d_[trip][q]).sum(), (drive[q] / 1000).groupby(d_[trip][q]).sum()
        stuck = odo.index[(odo > 0.5) & (gps < 0.05 * odo)]
        out.add("warning", "position stands still while the car moves", d[trip].isin(stuck), "leave these trips out or use another source of positions")
        t["ratio"] = (gps / odo).where((odo > 0.5) & ~odo.index.isin(stuck)).reindex(t.index)
    return t


def _pieces(d, out, trip, car, km, litres):
    a, b = d[km].astype(float), d[litres].astype(float)
    out.add("error", "km or litres missing, zero or negative", ~(a > 0) | ~(b > 0), "drop these rows")
    ok = (a > 0) & (b > 0)
    t = pd.DataFrame({"trip": d[trip], "car": d[car], "km": a.where(ok, 0), "litres": b.where(ok, 0)})
    t = _totals(t)
    if "seconds" in d:
        out.add("error", "impossible speed (above 250 km/h)", a / d.seconds.where(d.seconds > 0) * 3600 > 250, "check km and seconds of these rows")
    return t


def _totals(t):
    return t.groupby("trip", sort=False).agg(car=("car", "first"), km=("km", "sum"), litres=("litres", "sum"), rows=("km", "size"), longest=("km", "max"), most=("litres", "max"))


def _repeated(d, out, t, trip, car):
    q = t.km > 0.2
    same = ["km", "litres", "longest", "most"]                       # equal totals alone can be chance
    k = t[q].assign(**{c: t[c].round(6) for c in same})
    twice = k.index[k.duplicated(["car", "rows"] + same, keep="first")]
    out.add("warning", "the same trip appears twice (same car, distance and fuel)", d[trip].isin(twice), "keep one copy")


def _units(d, out, t, trip, car):
    use = (100 * t.litres / t.km).where(t.km > 0.5)
    odd = use.index[(use < 1) | (use > 100)]
    out.add("warning", "impossible fuel use of a trip (below 1 or above 100 litres per 100 km)", d[trip].isin(odd), "check fuel and distance of these trips; heavy vehicles can pass 100 on very short trips")
    c = t[t.km > 0.5].groupby("car").agg(km=("km", "sum"), litres=("litres", "sum"), n=("km", "size"))
    c = c[c.n >= 3]
    if len(c) >= 5:
        rel = c.litres / c.km / (c.litres / c.km).median()
        far = rel.index[(rel > 3) | (rel < 1 / 3)]
        out.add("warning", "a car uses over 3 times or under a third of the fleet's middle fuel per km", d[car].isin(far), "check the units of these cars (a US gallon is 3.79 litres) and its fuel sensor")
    if "ratio" in t:
        r = t.groupby("car").ratio.median()
        for lo, hi, what in ((1.45, 1.8, "speed is probably in miles per hour"), (0.56, 0.69, "speed was probably converted from miles twice"), (3.2, 4.0, "speed is probably in metres per second")):
            cars = r.index[(r > lo) & (r < hi)]
            out.add("error", f"distance from speed and from position disagree by a fixed factor: {what}", d[car].isin(cars), "convert the speed of these cars to km/h")


def _dates(d, out, when, weather, thermometer, trip):
    time = pd.to_datetime(d[when], errors="coerce")
    out.add("error", "missing or unreadable dates", time.isna(), "correct the date column")
    d = d.assign(_t=time)[time.notna()]
    s = d.groupby(trip)._t.min()
    if len(s) < 200 or s.dt.normalize().nunique() < 28:
        out.note("too few trips or days to check the dates", "at least 200 trips over 28 days are needed", "note")
        return
    # weekends: two neighbouring quiet days
    days = pd.date_range(s.min().normalize(), s.max().normalize())
    n = s.dt.normalize().value_counts().reindex(days, fill_value=0)
    week = n.groupby(n.index.dayofweek).mean().reindex(range(7), fill_value=0).to_numpy()
    pair = np.array([(week[i] + week[(i + 1) % 7]) / 2 for i in range(7)])
    first, rest = int(pair.argmin()), np.delete(week, [pair.argmin(), (pair.argmin() + 1) % 7]).mean()
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    clear = pair[first] < 0.85 * rest and pair[first] < 0.9 * pair[5]
    if first != 5 and clear:
        out.note(f"the quietest two days are {names[first]} and {names[(first + 1) % 7]}, not Saturday and Sunday", f"the dates may be shifted by {min((first - 5) % 7, (5 - first) % 7)} day(s); fine if your fleet rests on these days")
    # hours: the quiet part of the day
    h = np.bincount(s.dt.hour, minlength=24)
    if (np.bincount(s.dt.hour, minlength=24) > 0).sum() > 1:
        quiet = np.array([h[np.arange(i, i + 5) % 24].sum() for i in range(24)])
        best = np.flatnonzero(quiet == quiet.min())
        middle = (best + 2) % 24
        if quiet.min() < 0.1 * h.sum() and not ((middle <= 6) | (middle >= 23)).any():
            out.note(f"the quietest hours of the day are around {int(middle[len(middle) // 2]):02d}:00, not at night", "the clock may be in another time zone, for example UTC; fine if your fleet works at night")
        elif first == 5 or not clear:
            w = s[(s.dt.dayofweek < 5)].dt.hour
            rush, other = w.isin([7, 8, 16, 17]).sum() / 4, w.isin([9, 10, 11, 12, 13, 14, 15]).sum() / 7
            if rush < 0.6 * other:
                out.note("no weekday rush hour in the start times", "fine for a fleet that works during the day; otherwise check the time zone", "note")
    if weather and thermometer:
        g = d.groupby(d._t.dt.normalize())[[weather, thermometer]].median().reindex(days).astype(float)
        if g.dropna().shape[0] < 28:
            return
        err = {}
        for k in range(-3, 4):
            e = (g[thermometer] - g[weather].shift(k)).dropna()
            err[k] = (e - e.median()).abs().mean() if len(e) >= 20 else np.inf
        best = min(err, key=err.get)
        if best and err[best] < 0.85 * err[0]:
            out.note(f"the car's thermometer fits the weather of {abs(best)} day(s) {'earlier' if best > 0 else 'later'} better than that of the same day",
                     "the weather was probably joined to the wrong dates; correct the calendar and join it again")
