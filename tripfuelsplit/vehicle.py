"""Car facts from a table that you or a public source provide: cylinders, turbo, weight, power."""
import re

import numpy as np
import pandas as pd

FACTS = ["cylinders", "turbo", "weight_kg", "power_kw"]


def _name(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def add_car_facts(data, specs, cc_within=60, years=True):
    """The same table with cylinders, turbo (1 or 0), weight_kg and power_kw filled in from `specs`.

    data:  columns make, model, engine_cc and, if known, year (of the car).
    specs: columns make, model, engine_cc, any of the facts, and optionally year_from and year_to. One line per engine sold.
    A line fits when make and model are the same (capitals, blanks and signs do not count), the engine size differs by at most `cc_within` cm3
    and the year lies in the range. Of several lines, the closest engine size counts. Where the closest lines disagree on a fact, that fact stays empty:
    it is never guessed. Values already in `data` are kept. `car_facts_found` is the number of facts known afterwards.
    """
    need = {"make", "model", "engine_cc"}
    for t, n in ((data, "data"), (specs, "specs")):
        if need - set(t.columns):
            raise ValueError(f"missing columns in {n}: {sorted(need - set(t.columns))}")
    facts = [c for c in FACTS if c in specs.columns]
    if not facts:
        raise ValueError(f"specs holds none of the facts {FACTS}")
    s = specs.assign(_k=[_name(a) + "|" + _name(b) for a, b in zip(specs.make, specs.model)])
    key = ["make", "model", "engine_cc"] + (["year"] if years and "year" in data.columns else [])
    cars = data[key].drop_duplicates().reset_index(drop=True)
    rows = []
    for r in cars.itertuples(index=False):
        q = s[s._k == _name(r.make) + "|" + _name(r.model)]
        gap = (q.engine_cc.astype(float) - float(r.engine_cc)).abs() if pd.notna(r.engine_cc) else pd.Series(np.inf, q.index)
        q, gap = q[gap <= cc_within], gap[gap <= cc_within]
        if "year" in key and pd.notna(r.year) and {"year_from", "year_to"} <= set(s.columns):
            fits = ~(q.year_from > r.year) & ~(q.year_to < r.year)
            q, gap = q[fits], gap[fits]
        q = q[gap == gap.min()] if len(q) else q
        rows.append([q[c].iloc[0] if len(q) and q[c].notna().all() and q[c].nunique() == 1 else np.nan for c in facts])
    found = pd.concat([cars, pd.DataFrame(rows, columns=["_" + c for c in facts], index=cars.index, dtype=float)], axis=1)
    out = data.merge(found, on=key, how="left")
    out.index = data.index
    for c in facts:
        new = out.pop("_" + c)
        out[c] = out[c].where(out[c].notna(), new) if c in out else new
    out["car_facts_found"] = out[facts].notna().sum(axis=1)
    return out
