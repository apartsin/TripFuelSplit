"""Loads public holidays and hourly US vehicle counts from open services, once; later runs read the kept files. Only years, countries, states and a map area are sent."""
import io
import json
import urllib.parse

import pandas as pd

from .facts import _get, _keep

US_COUNTS = {2018: "4z2n-nkpd"}                       # data.transportation.gov, public domain (US government)
_STATIONS = "https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/NTAD_Travel_Monitoring_Analysis_System_Stations/FeatureServer/0/query"
_STATE = dict(zip("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split(),
                  [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56]))


def public_holidays(folder, country, years, region=None):
    """Days of the public holidays, for the `holidays` of add_calendar.

    country: two letters, such as "DE" or "US". region: such as "DE-NW" or "US-MI"; without it only the holidays of the whole country are given.
    Source: Nager.Date (date.nager.at), an open project, not a government service. School vacations are not included.
    """
    days = set()
    for y in sorted({int(y) for y in years}):
        rows = json.loads(_keep(folder, f"holidays/{country.upper()}_{y}.json", lambda y=y: _get(f"https://date.nager.at/api/v3/PublicHolidays/{y}/{country.upper()}")) or "[]")
        if not rows:
            raise ValueError(f"no holidays known for {country} in {y}")
        known = {c for r in rows for c in r["counties"] or []}
        if region and region not in known:
            raise ValueError(f"no holidays of its own for region {region}; known: {', '.join(sorted(known))}. Leave region out for the holidays of the whole country")
        days |= {r["date"] for r in rows if "Public" in r["types"] and (r["global"] or (region and region in (r["counties"] or [])))}
    return sorted(days)


def us_traffic(folder, south, west, north, east, year=2018):
    """(counts, points) of the US counting stations inside a map area, ready for add_traffic. The stations carry no road number: use add_traffic(..., road=None).

    Only lanes that report in at least 9 of 10 of the station's hours are added up, so that a lane added in mid-year does not look like more traffic;
    an hour is left out unless all of them are there: half a road is not a quiet road.
    Source: US Federal Highway Administration, Travel Monitoring Analysis System (public domain).
    """
    if year not in US_COUNTS:
        raise ValueError(f"US counts are known for {sorted(US_COUNTS)}, not {year}")
    q = dict(where="1=1", geometry=f"{west},{south},{east},{north}", geometryType="esriGeometryEnvelope", inSR=4326, outSR=4326, outFields="Station_Id,state", f="json")
    s = json.loads(_keep(folder, f"us_counts/stations_{south}_{west}_{north}_{east}.json", lambda: _answer(f"{_STATIONS}?{urllib.parse.urlencode(q)}")))
    if s.get("exceededTransferLimit"):
        raise ValueError("too many stations: choose a smaller area")
    points, counts = [], []
    for f in s["features"]:
        n, state = f["attributes"]["Station_Id"], f["attributes"]["state"]
        if state not in _STATE or not str(n).isalnum():
            continue
        ask = {"$select": "direction,lane,month,day,hours,veh_count", "$where": f"state_cd={_STATE[state]} and station_id='{n}'", "$order": "month,day,hours,direction,lane", "$limit": 500000}
        b = _keep(folder, f"us_counts/{year}_{state}_{n}.csv", lambda: _get(f"https://data.transportation.gov/resource/{US_COUNTS[year]}.csv?{urllib.parse.urlencode(ask)}"))
        d = pd.read_csv(io.BytesIO(b)) if b else pd.DataFrame()
        if len(d) == 0:
            continue
        d = d.drop_duplicates(["direction", "lane", "month", "day", "hours"])
        d["hour"] = pd.to_datetime(dict(year=year, month=d.month, day=d.day)) + pd.to_timedelta(d.hours.str[:2].astype(int), unit="h")
        share = d.groupby(["direction", "lane"]).hour.size() / d.hour.nunique()
        lanes = share.index[share >= min(0.9, share.max())]
        g = d[pd.MultiIndex.from_frame(d[["direction", "lane"]]).isin(lanes)].groupby("hour").veh_count.agg(["sum", "size"])
        g = g[g["size"] == len(lanes)]
        p = f"{state}{n}"
        counts.append(pd.DataFrame(dict(point=p, hour=g.index, vehicles=g["sum"].to_numpy(float))))
        points.append(dict(point=p, latitude=f["geometry"]["y"], longitude=f["geometry"]["x"], road=None))
    if not counts:
        raise ValueError("no counting station with counts in this area")
    return pd.concat(counts, ignore_index=True), pd.DataFrame(points)


def _answer(url):
    b = _get(url)
    if not b or "features" not in json.loads(b):
        raise ConnectionError("the station list does not answer")
    return b
