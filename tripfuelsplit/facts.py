"""Add road, slope and weather facts to raw vehicle records from free public sources.

Sources: OpenStreetMap through the Overpass service (roads), AWS Terrain Tiles (heights), NOAA hourly station records (weather).
Only map areas, station numbers and years are sent to these services, never a position or a trip. Every file is kept in `folder` and used again.
"""
import csv
import gzip
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

OVERPASS = "https://overpass-api.de/api/interpreter"
HEIGHTS = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{0}/{1}.hgt.gz"
STATIONS = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
HOURLY = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station}.csv"
CLASS = {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3, "unclassified": 2, "residential": 1, "living_street": 0, "service": 0}
LIMIT_WORDS = {"none": 130.0, "walk": 7.0, "urban": 50.0, "rural": 100.0, "motorway": 130.0, "living_street": 7.0}
COUNTS = ["signals", "stop_signs", "crossings", "bus_stops", "junctions"]
ONE = [60.0, 30.0, 30.0, 30.0, 30.0]          # marks of one kind closer than this (metres along the trip) are one: a junction often has several
ROAD = ["slope", "speed_limit", "road_class", "lanes", "oneway", "link"]
WEATHER = ["temperature", "wind", "visibility", "rain"]
TILE = 0.05          # degrees
M = 111320.0         # metres in a degree of latitude


def _get(url, data=None, tries=4):
    """Bytes from a public service; None if the file does not exist there. Waits longer after each failure."""
    for k in range(tries):
        try:
            q = urllib.request.Request(url, data=data, headers={"User-Agent": "tripfuelsplit (python)"})
            with urllib.request.urlopen(q, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            error = e
        except OSError as e:
            error = e
        time.sleep(5 * 3 ** k)
    raise ConnectionError(f"{url.split('?')[0]} does not answer: {error}")


def _keep(folder, name, load):
    """The bytes of a kept file; loaded once. An empty file means that the service does not have it."""
    f = os.path.join(folder, name)
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        b = load() or b""
        with open(f + ".part", "wb") as o:
            o.write(b)
        os.replace(f + ".part", f)
    with open(f, "rb") as i:
        return i.read()


# ---- roads

def limit_kmh(text):
    """Speed limit in km/h from the OpenStreetMap text: '50', '35 mph', 'none', 'DE:urban', 'DE:zone:30'. None if it cannot be read."""
    t = re.sub(r"^(?:[a-z]{2}:)?(?:zone:?)?(?=\d)", "", str(text or "").split(";")[0].strip().lower())
    n = re.match(r"^(\d+(?:\.\d+)?)\s*(mph|km/h|kmh)?$", t)
    if n:
        return float(n[1]) * (1.609344 if n[2] == "mph" else 1.0)
    return LIMIT_WORDS.get(t.split(":")[-1])


def _tile(folder, y, x):
    def load():
        kinds = "|".join(k + "(_link)?" for k in CLASS)
        box = f"({y * TILE:.4f},{x * TILE:.4f},{(y + 1) * TILE:.4f},{(x + 1) * TILE:.4f})"
        q = (f'[out:json][timeout:110];way["highway"~"^({kinds})$"]{box}->.w;.w out body geom;'
             f'(node(w.w)["highway"~"^(traffic_signals|stop|crossing|bus_stop)$"];node(w.w)["crossing"];);out body;')
        time.sleep(1)
        b = _get(OVERPASS, urllib.parse.urlencode({"data": q}).encode())
        if b is None or b"runtime error" in b[-2000:] or b"runtime error" in b[:2000]:
            raise ConnectionError("the road service could not answer for one map area; run again later")
        return gzip.compress(b)
    b = _keep(folder, f"roads/{y}_{x}.json.gz", load)
    return json.loads(gzip.decompress(b))["elements"]


def load_roads(lat, lon, folder):
    """Roads around the positions: a dict of arrays for segments, ways and marked nodes."""
    pad = 0.002
    tiles = {(int(np.floor((a + i) / TILE)), int(np.floor((b + j) / TILE))) for a, b in set(zip(np.round(lat, 3), np.round(lon, 3))) for i in (-pad, pad) for j in (-pad, pad)}
    ways, marks = {}, {}
    for y, x in sorted(tiles):
        for e in _tile(folder, y, x):
            (ways if e["type"] == "way" else marks)[e["id"]] = e
    facts, seg, arms, on, refs = [], [], {}, {}, []
    for w in ways.values():
        if "geometry" not in w or len(w["nodes"]) < 2:
            continue
        t, n = w.get("tags", {}), len(facts)
        kind = t["highway"]
        lanes = re.match(r"\d+", t.get("lanes", ""))
        way = t.get("oneway", "yes" if kind.startswith("motorway") or t.get("junction") == "roundabout" else "no")
        facts.append((limit_kmh(t.get("maxspeed")), CLASS[kind.replace("_link", "")], float(lanes[0]) if lanes else None,
                      float(way in ("yes", "1", "true", "-1")), float(kind.endswith("_link"))))
        refs.append(t.get("ref"))
        g = [(p["lat"], p["lon"]) for p in w["geometry"]]
        if way == "-1":
            g.reverse()
        seg += [(*a, *b, n) for a, b in zip(g[:-1], g[1:])]
        for k, i in enumerate(w["nodes"]):
            arms[i] = arms.get(i, 0) + (1 if k in (0, len(w["nodes"]) - 1) else 2)
            on.setdefault(i, []).append((n, w["geometry"][k]["lat"], w["geometry"][k]["lon"]))
    node = []
    for i, uses in on.items():
        t = marks.get(i, {}).get("tags", {})
        h = t.get("highway")
        k = [h == "traffic_signals" or t.get("crossing") == "traffic_signals", h == "stop", h == "crossing" or "crossing" in t, h == "bus_stop", arms[i] >= 3]
        if any(k):
            node += [(a, b, n, i, *map(float, k)) for n, a, b in uses]
    ends = {}
    for i, uses in on.items():
        for n, _, _ in uses:
            ends.setdefault(n, set()).update(m for m, _, _ in uses)
    return dict(facts=np.array(facts, float).reshape(-1, 5), seg=np.array(seg, float).reshape(-1, 5), node=np.array(node, float).reshape(-1, 9), joined=ends, refs=refs)


def match_roads(lat, lon, roads, near=35.0, keep=6):
    """The road of each position of ONE trip, in order. Returns the way number (-1: none within `near` metres) and the distance in metres.

    Chooses the chain of roads that stays close to the positions, runs in the direction of travel, and moves between roads that meet.
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    way, dist = np.full(len(lat), -1), np.full(len(lat), np.nan)
    c = np.cos(np.radians(lat.mean()))
    p = np.c_[lat * M, lon * M * c]
    pick, last = [0], 0
    for i in range(1, len(p)):                                                    # one position per 8 m is enough
        if np.hypot(*(p[i] - p[last])) >= 8:
            pick.append(i)
            last = i
    q = p[pick]
    a, b, sw = roads["seg"][:, :2] * [M, M * c], roads["seg"][:, 2:4] * [M, M * c], roads["seg"][:, 4].astype(int)
    lo, hi = p.min(0) - 100, p.max(0) + 100
    use = np.where((np.minimum(a, b) < hi).all(1) & (np.maximum(a, b) > lo).all(1))[0]
    if not len(use):
        return way, dist
    a, b, sw = a[use], b[use], sw[use]
    length = np.hypot(*(b - a).T)
    parts = np.maximum(np.ceil(length / 30), 1).astype(int)
    s = np.repeat(np.arange(len(a)), parts)
    step = (np.arange(len(s)) - np.repeat(np.cumsum(parts) - parts, parts) + .5) / parts[s]
    found = KDTree(a[s] + (b - a)[s] * step[:, None]).query_radius(q, near + 15)
    move = np.empty_like(q)
    move[1:-1], move[0], move[-1] = q[2:] - q[:-2], q[min(1, len(q) - 1)] - q[0], q[-1] - q[max(len(q) - 2, 0)]
    options = []
    for k, f in enumerate(found):
        j = np.unique(s[f])
        ab = b[j] - a[j]
        t = np.clip(((q[k] - a[j]) * ab).sum(1) / np.maximum(length[j] ** 2, 1e-9), 0, 1)
        d = np.hypot(*(a[j] + ab * t[:, None] - q[k]).T)
        cosine = (ab @ move[k]) / np.maximum(length[j] * np.hypot(*move[k]), 1e-9) if np.hypot(*move[k]) > 5 else np.ones(len(j))
        one = roads["facts"][sw[j], 3] > 0
        angle = np.degrees(np.arccos(np.clip(np.where(one, cosine, np.abs(cosine)), -1, 1)))
        cost = (d / 10) ** 2 / 2 + np.minimum((angle / 25) ** 2 / 2, 8)
        best = {}
        for i in np.argsort(cost):
            if d[i] <= near and sw[j[i]] not in best:
                best[sw[j[i]]] = (cost[i], d[i])
                if len(best) == keep:
                    break
        options.append(best)
    k = 0
    chosen, away = np.full(len(q), -1), np.full(len(q), np.nan)
    while k < len(q):
        if not options[k]:
            k += 1
            continue
        start, total, back = k, {w: v[0] for w, v in options[k].items()}, []
        while k + 1 < len(q) and options[k + 1]:
            k += 1
            new, frm = {}, {}
            for w, (v, _) in options[k].items():
                meets = roads["joined"].get(w, ())
                frm[w] = min(total, key=lambda o: total[o] + (0 if o == w else 1.5 if o in meets else 6))
                o = frm[w]
                new[w] = v + total[o] + (0 if o == w else 1.5 if o in meets else 6)
            total = new
            back.append(frm)
        w = min(total, key=total.get)
        for i in range(k, start - 1, -1):
            chosen[i], away[i] = w, options[i][w][1]
            if i > start:
                w = back[i - start - 1][w]
        k += 1
    at = np.searchsorted(pick, np.arange(len(p)), side="right") - 1
    return chosen[at], away[at]


def _passed(lat, lon, seconds, way, roads):
    """Signals, stop signs, crossings, bus stops and junctions of the chosen road, each counted once when it is passed.
    Marks of one kind that belong to the same junction count as one."""
    out = np.zeros((len(lat), 5))
    n = roads["node"]
    c = np.cos(np.radians(lat.mean()))
    # short roads that lie wholly between two records: they join the two chosen roads, directly or as a pair
    ends, skipped = roads["joined"], {}
    for a, b in set(zip(way[:-1], way[1:])):
        if a >= 0 and b >= 0 and a != b and b not in ends.get(a, ()):
            x, y = ends.get(a, set()), ends.get(b, set())
            skipped[a, b] = (x & y) or {w for w in x if ends.get(w, set()) & y} | {w for w in y if ends.get(w, set()) & x}
    n = n[np.isin(n[:, 2], list(set(way) | set().union(*skipped.values()))) & (n[:, 0] > lat.min() - .001) & (n[:, 0] < lat.max() + .001) & (n[:, 1] > lon.min() - .002) & (n[:, 1] < lon.max() + .002)]
    if not len(n):
        return out
    p = np.c_[lat * M, lon * M * c]
    # positions between two records, so that nothing is jumped over at high speed
    gap = np.r_[np.hypot(*np.diff(p, axis=0).T), 0]
    many = np.clip(np.ceil(gap / 10), 1, 60).astype(int)
    i = np.repeat(np.arange(len(p)), many)
    f = (np.arange(len(i)) - np.repeat(np.cumsum(many) - many, many)) / many[i]
    dense = p[i] + (p[np.minimum(i + 1, len(p) - 1)] - p[i]) * f[:, None]
    seen, d = KDTree(dense).query_radius(n[:, :2] * [M, M * c], 25, return_distance=True)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(dense, axis=0).T))]
    done, passes = {}, []
    for r, near, away in zip(n, seen, d):
        ok = (way[i[near]] == r[2]) | (way[np.minimum(i[near] + 1, len(way) - 1)] == r[2])
        if skipped:
            ok |= np.array([r[2] in skipped.get((way[j], way[min(j + 1, len(way) - 1)]), ()) for j in i[near]], bool)
        near, away = near[ok], away[ok]
        o = np.argsort(near)
        near, away = near[o], away[o]
        for run in np.split(np.arange(len(near)), np.where(np.diff(seconds[i[near]]) > 60)[0] + 1) if len(near) else []:
            z0 = near[run[np.argmin(away[run])]]
            k = i[z0]
            if any(abs(seconds[k] - z) < 60 for z in done.get(r[3], [])):          # the same node on the next road
                continue
            done.setdefault(r[3], []).append(seconds[k])
            passes.append((along[z0], k, r[4:]))
    for j, one in enumerate(ONE):
        last = -np.inf
        for m, k, kinds in sorted(passes, key=lambda z: z[0]):
            if kinds[j] and m - last > one:
                out[k, j] += 1
                last = m
    return out


# ---- heights

def heights(lat, lon, folder):
    """Height above sea level in metres."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    out = np.full(len(lat), np.nan)
    y, x = np.floor(lat).astype(int), np.floor(lon).astype(int)
    for a, b in set(zip(y, x)):
        row = f"{'N' if a >= 0 else 'S'}{abs(a):02d}"
        name = f"{row}{'E' if b >= 0 else 'W'}{abs(b):03d}"
        raw = _keep(folder, f"heights/{name}.hgt.gz", lambda: _get(HEIGHTS.format(row, name)))
        if not raw:
            continue
        h = np.frombuffer(gzip.decompress(raw), ">i2").astype(float)
        n = int(round(len(h) ** .5))
        h = np.where(h < -1000, np.nan, h).reshape(n, n)
        k = (y == a) & (x == b)
        r, c = (a + 1 - lat[k]) * (n - 1), (lon[k] - b) * (n - 1)
        r0, c0 = np.minimum(r.astype(int), n - 2), np.minimum(c.astype(int), n - 2)
        u, v = r - r0, c - c0
        out[k] = (h[r0, c0] * (1 - u) + h[r0 + 1, c0] * u) * (1 - v) + (h[r0, c0 + 1] * (1 - u) + h[r0 + 1, c0 + 1] * u) * v
    return out


def _slope(height, metres, window=800.0, steepest=12.0):
    """Slope in percent along the road, from heights smoothed over the window. The heights are those of the ground: on a bridge or in a
    cutting they are not those of the road, so anything steeper than `steepest` is left empty."""
    ok = np.isfinite(height)
    if ok.sum() < 2 or metres[-1] < 50:
        return np.full(len(height), np.nan)
    grid = np.arange(0, metres[-1] + 10, 10.0)
    h = np.interp(grid, metres[ok], height[ok])
    k = int(window / 20)
    wide = np.pad(h, k, mode="reflect", reflect_type="odd")          # the hill goes on beyond both ends of the trip
    h = np.convolve(wide, np.ones(2 * k + 1) / (2 * k + 1), "valid")
    s = np.interp(metres, grid, np.gradient(h, 10.0) * 100)
    return np.where(np.abs(s) <= steepest, s, np.nan)


# ---- weather

def weather(lat, lon, first, last, folder, stations=4):
    """Hourly weather (UTC) from the nearest stations; gaps are filled from the next one, then from the hours around them."""
    first, last = pd.Timestamp(first).floor("h"), pd.Timestamp(last).ceil("h")
    text = _keep(folder, "weather/stations.csv", lambda: _get(STATIONS)).decode("utf8", "replace").splitlines()
    near = []
    for r in csv.DictReader(text):
        try:
            d = np.hypot((float(r["LAT"]) - lat) * M, (float(r["LON"]) - lon) * M * np.cos(np.radians(lat))) / 1000
        except ValueError:
            continue
        if d < 80 and r["BEGIN"] <= first.strftime("%Y%m%d") and r["END"] >= first.strftime("%Y%m%d") and (r["LAT"], r["LON"]) != ("+00.000", "+000.000"):
            near.append((d, r["USAF"] + r["WBAN"]))
    out, used = None, 0
    for d, station in sorted(near)[:12]:
        t = []
        for year in range(first.year, last.year + 1):
            b = _keep(folder, f"weather/{station}_{year}.csv", lambda: _station(year, station))
            if b:
                t.append(_hourly(b))
        if t:
            t = pd.concat(t)
            t = t[~t.index.duplicated()]                             # a record at 23:50 on 31 December counts for the new year
            out = t if out is None else out.combine_first(t)
            used += 1
        if used == stations:
            break
    hours = pd.date_range(first, last, freq="h")
    if out is None:
        warnings.warn("no weather station with hourly records within 80 km for these dates")
        return pd.DataFrame(np.nan, index=hours, columns=WEATHER)
    return out.reindex(hours).interpolate(limit=6, limit_area="inside")


def _station(year, station):
    b = _get(HOURLY.format(year=year, station=station))
    if b and b"DATE" not in b[:300]:
        raise ConnectionError("the weather service sent something that is not a station file; its address may have changed")
    return b


def _hourly(b):
    import io
    d = pd.read_csv(io.BytesIO(b), low_memory=False, usecols=lambda c: c in ("DATE", "TMP", "WND", "VIS", "AA1"))
    def g(c, i, miss, scale):
        if c not in d:
            return np.full(len(d), np.nan)
        x = pd.to_numeric(d[c].astype(str).str.split(",").str[i], errors="coerce")
        return (x.where(x != miss) / scale).values
    rain = np.full(len(d), np.nan)
    if "AA1" in d:                                                  # only totals of one hour. No entry means dry only where the station sends such totals
        one = g("AA1", 0, 99, 1) == 1
        hours = pd.to_datetime(d.DATE).dt.floor("h")
        sends = hours[one].nunique() >= 0.01 * hours.nunique()
        rain = np.where(one, g("AA1", 1, 9999, 10), np.where(d.AA1.isna() & sends, 0.0, np.nan))
    t = pd.DataFrame({"temperature": g("TMP", 0, 9999, 10), "wind": g("WND", 3, 9999, 10), "visibility": g("VIS", 0, 999999, 1000), "rain": rain},
                     index=pd.to_datetime(d.DATE).dt.round("h"))
    return t.groupby(level=0).agg({"temperature": "mean", "wind": "mean", "visibility": "min", "rain": "max"})


# ---- all together

def enrich(points, folder="tripfuelsplit_sources", when=None, timezone=None, roads=True, slope=True, weather_facts=True):
    """The same records with road, slope and weather columns added.

    points: columns trip, time (seconds), lat, lon. For weather also `when`, a column with date and time in UTC.
    timezone: for example "Europe/Berlin"; adds local hour, weekend and month.
    Adds  slope (percent, uphill positive), speed_limit (km/h), road_class (7 motorway to 0 service road), lanes, oneway, link, road_distance (metres
          between the position and the chosen road), road (its number, such as "A 1"; for add_traffic), signals, stop_signs, crossings, bus_stops, junctions (how many are passed at the record),
          temperature (C), wind (m/s), visibility (km), rain (mm in the hour). What a source does not know stays empty.
    Use `make_pieces(enriched, counts=COUNTS)` next.
    """
    missing = {"trip", "time", "lat", "lon"} - set(points.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if weather_facts and when is None:
        raise ValueError("name the UTC date and time column in `when`, or set weather_facts=False")
    d = points.sort_values(["trip", "time"], kind="stable").reset_index(drop=True)
    good = d.lat.between(-85, 85) & d.lon.between(-180, 180) & ~((d.lat == 0) & (d.lon == 0))
    new = {c: np.full(len(d), np.nan) for c in (ROAD[1:] + ["road_distance"] if roads else []) + (["slope"] if slope else [])}
    if roads:
        new.update({c: np.zeros(len(d)) for c in COUNTS}, road=np.full(len(d), None, dtype=object))
        net = load_roads(d.lat[good].values, d.lon[good].values, folder)
    if slope:
        h = np.full(len(d), np.nan)
        h[good] = heights(d.lat[good].values, d.lon[good].values, folder)
    for _, k in d[good].groupby("trip", sort=False).indices.items():
        k = np.where(good)[0][k]
        la, lo, s = d.lat.values[k], d.lon.values[k], d.time.values[k].astype(float)
        if slope:
            c = np.cos(np.radians(la.mean()))
            along = np.r_[0, np.cumsum(np.hypot(np.diff(la) * M, np.diff(lo) * M * c))]
            keep = np.r_[True, np.diff(along) > 0]
            new["slope"][k] = np.interp(along, along[keep], _slope(h[k][keep], along[keep]))
        if roads and len(k) > 1:
            w, away = match_roads(la, lo, net)
            hit = w >= 0
            for j, c in enumerate(["speed_limit", "road_class", "lanes", "oneway", "link"]):
                new[c][k[hit]] = net["facts"][w[hit], j]
            new["road_distance"][k] = away
            new["road"][k[hit]] = [net["refs"][i] for i in w[hit]]
            passed = _passed(la, lo, s, w, net)
            for j, c in enumerate(COUNTS):
                new[c][k] = passed[:, j]
    if when is not None:
        t = pd.to_datetime(d[when], utc=True)
        if weather_facts:
            cells = pd.Series(list(zip((d.lat / .5).round(), (d.lon / .5).round()))).where(good)
            for c in WEATHER:
                new[c] = np.full(len(d), np.nan)
            hour = t.dt.tz_localize(None).dt.round("h")
            for _, k in cells[good].groupby(cells[good]).indices.items():
                k = np.where(good)[0][k]
                f = weather(d.lat.values[k].mean(), d.lon.values[k].mean(), hour.iloc[k].min(), hour.iloc[k].max(), folder).reindex(hour.iloc[k])
                for c in WEATHER:
                    new[c][k] = f[c].values
        if timezone:
            t = t.dt.tz_convert(timezone)
            new.update(hour=t.dt.hour.values + t.dt.minute.values / 60, weekend=(t.dt.dayofweek >= 5).astype(float).values, month=t.dt.month.values.astype(float))
    return d.assign(**new)
