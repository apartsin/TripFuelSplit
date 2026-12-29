"""One page for a fleet manager: why the thirstiest trips used more fuel, which cars and trips to look at, and whether to trust it."""
import datetime
from html import escape

import numpy as np
import pandas as pd

PARTS = {"needed": ("Needed by the trip", "#257de0"), "moving": ("Driving while moving", "#f47230"), "driving": ("Driving", "#f47230"),
         "jam": ("Likely traffic jams", "#b8450f"), "waiting": ("Waiting longer than usual", "#fbc3a5"), "unexplained": ("Unexplained", "#b3b3b3")}


def why_thirsty(e, share=0.1):
    """Compares each trip with the usual trip of its own car, in litres per 100 km, and gives every part its share of the difference.
    e: the table of explain(). Returns (trips with columns usual, used, extra and one column per part; mask of the thirstiest `share`; shares in percent).
    Parts are compared as ratios (logs), as in the paper, so the parts of a trip add up to its extra fuel."""
    e = e.reset_index(drop=True)
    w, ci = e.km.to_numpy(float), pd.factorize(e.car)[0]
    own = lambda v: v - (np.bincount(ci, v * w) / np.bincount(ci, w))[ci]
    s = np.log1p(e.driving / e.expected).to_numpy()
    part = {"needed": np.log(e.expected / e.km).to_numpy()}
    split = [c for c in ("moving", "jam", "waiting") if c in e]
    if split:
        d = e.driving.to_numpy()
        flat = np.abs(d) < 1e-9 * e.expected.to_numpy()
        rate = np.where(flat, 1 / e.expected.to_numpy(), s / np.where(flat, 1, d))
        part.update({c: e[c].to_numpy() * rate for c in split})
    else:
        part["driving"] = s
    part["unexplained"] = np.log(e.litres / (e.expected + e.driving)).to_numpy()
    part = {k: own(v) for k, v in part.items()}
    total = own(np.log(e.litres / e.km).to_numpy())
    used = 100 * e.litres / e.km
    t = e[["trip", "car", "km"]].assign(usual=used * np.exp(-total), used=used)
    t["extra"] = t.used - t.usual
    size = np.where(np.abs(total) > 1e-12, t.extra / np.where(np.abs(total) > 1e-12, total, 1), t.usual)
    for k, v in part.items():
        t[k] = v * size
    top = total >= np.quantile(total, 1 - share)
    whole = (total * w)[top].sum()
    return t, top, {k: 100 * (v * w)[top].sum() / whole if whole > 1e-9 else 0.0 for k, v in part.items()}


def _name(v, n=18):
    v = str(v)
    return escape(v if len(v) <= n else v[:n - 1] + "\u2026")


def _n(v, d=0):
    s = f"{v:,.{d}f}"
    return s.replace("-", "\u2212" if float(s.replace(",", "")) else "")


def _bars(shares):
    """One bar per part, with its value; all bars start at a common zero line, which moves right if a part is negative."""
    lo, hi = min(0, *shares.values()), max(0, *shares.values())
    x0, width, h = 180, 390, 27
    x = lambda v: x0 + width * (v - lo) / max(hi - lo, 1e-9)
    out = [f'<svg viewBox="0 0 640 {h * len(shares) + 2}" role="img" aria-label="Where the extra fuel came from">']
    for i, (k, v) in enumerate(shares.items()):
        y = 3 + i * h
        out.append(f'<text x="{x0 - 10}" y="{y + 15}" text-anchor="end">{PARTS[k][0]}</text><rect x="{min(x(0), x(v)):.1f}" y="{y}" width="{max(abs(x(v) - x(0)), 1):.1f}" height="21" rx="2" fill="{PARTS[k][1]}"/>'
                   f'<text x="{max(x(0), x(v)) + 7:.1f}" y="{y + 15}" class="b">{_n(v)}%</text>')
    return "".join(out) + f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="0" y2="{h * len(shares)}" stroke="#777"/></svg>'


def _strip(r, parts, scale):
    """Small stacked bar of what added fuel to one trip; parts that saved fuel appear in the tooltip only."""
    x, out = 0.0, []
    for k in parts:
        if r[k] > 0:
            w = 150 * r[k] / scale
            out.append(f'<rect x="{x:.1f}" y="1" width="{max(w - 1, 0.5):.1f}" height="11" fill="{PARTS[k][1]}"/>')
            x += w
    tip = ", ".join(f"{PARTS[k][0].lower()} {_n(r[k], 1)}" for k in parts)
    return f'<svg viewBox="0 0 150 13" class="strip"><title>Litres per 100 km: {tip}</title>{"".join(out)}</svg>'


def _range(r, lo, hi):
    x = lambda v: 5 + 140 * (v - lo) / max(hi - lo, 1e-9)
    return (f'<svg viewBox="0 0 150 13" class="strip"><title>{_n(r.driving_percent, 1)}%, range {_n(r.low, 1)} to {_n(r.high, 1)}%</title><line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="0" y2="13" stroke="#999"/>'
            f'<line x1="{x(r.low):.1f}" x2="{x(r.high):.1f}" y1="6.5" y2="6.5" stroke="#333" stroke-width="1.5"/><circle cx="{x(r.driving_percent):.1f}" cy="6.5" r="4" fill="#f47230"/></svg>')


def _trust(check, cars):
    """("good", "same_car" or "bad", what to tell the reader). same_car: the split helps for trips of the same car, but not for comparing cars."""
    names = {"ours": "expected + driving (A and B)", "base": "expected fuel only (A)"}
    rival = next((k for k in check.index if k.startswith("average of the same road")), None)

    def weak(c):
        a = check[c]
        ours, base = a[names["ours"]], a[names["base"]]
        out = []
        if rival is not None and not ours > a[rival]:
            out.append("the simple average of the same road does as well or better")
        if not ours > 0:
            out.append("the split explains nothing on cars it had not seen")
        if not ours > base:
            out.append("the driving measures add nothing")
        return out
    a = check.all_trips
    text = f"On cars it had not seen, the split explains {_n(max(a[names['ours']], 0))}% of the fuel differences between trips"
    if rival is not None:
        text += f"; the average of the same road explains {_n(a[rival])}%" if a[rival] > 0 else "; the average of the same road explains none"
    text += "."
    if cars < 20:
        text += f" With only {cars} cars this result is uncertain."
    every, own = weak("all_trips"), weak("same_car")
    mixed = a["A + shuffled driving (must add about 0)"] - a[names["base"]] > 1
    if mixed or (every and own):
        bad = every + ["exchanged driving data should add nothing, but it does"] * bool(mixed)
        return "bad", text + " Do not act on this page: " + "; ".join(bad) + "."
    if every:
        return "same_car", text + (f" For trips of the same car it explains {_n(check.same_car[names['ours']])}%, and {_n(max(check.same_car[names['base']], 0))}% without the driving measures. "
                                   "Good for comparing trips of the same car. Do not use it to compare cars; the tables that compare cars are left out.")
    if own:
        return "bad", text + " Do not act on this page: for trips of the same car, " + "; ".join(own) + "."
    return "good", text


def _levels(trusted, problems):
    s = ""
    if trusted is not None:
        n = trusted.value_counts()
        s += f' Trips that fit what the model has learned from: {_n(100 * n.get("high", 0) / len(trusted))}% (high trust); {_n(100 * n.get("medium", 0) / len(trusted))}% medium, {_n(100 * n.get("low", 0) / len(trusted))}% low.'
    if problems is not None:
        k = int((problems.level != "note").sum())
        s += f' The data check found {k} possible problem{"" if k == 1 else "s"}' + (": " + escape("; ".join(problems.problem[problems.level != "note"].head(3))) + ("; and more" if k > 3 else "") if k else "") + "."
    return s


STYLE = """@page{size:A4;margin:11mm}*{box-sizing:border-box}
body{font:12.5px/1.4 "Segoe UI",Helvetica,Arial,sans-serif;color:#1a1a1a;background:#fff;max-width:188mm;margin:0 auto;padding:6px;-webkit-print-color-adjust:exact;print-color-adjust:exact}
h1{font-size:21px;margin:0}h2{font-size:14px;margin:13px 0 2px}p{margin:2px 0 5px}.sub,.note{color:#555}.note{font-size:11px}
.main{font-size:16px;line-height:1.35;margin:10px 0 7px}.trust{border-left:4px solid #17375e;background:#f2f5f9;padding:5px 9px;margin:7px 0}.trust.bad{border-color:#b3261e;background:#fdeeed}.trust.same_car{border-color:#b26a00;background:#fff6e5}
svg{display:block;width:100%;max-width:640px}svg text{font-size:12.5px;fill:#1a1a1a}svg .b{font-weight:600}.strip{width:150px;height:13px}
sub{line-height:0}.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th{font-weight:600;text-align:left;border-bottom:1px solid #999;font-size:11.5px}
td,th{padding:2px 8px 2px 0;vertical-align:middle}td{border-bottom:1px solid #eee}.n{text-align:right}.gap{padding-left:14px}
.two{display:flex;flex-wrap:wrap;gap:4px 18px}.two section{flex:1 1 260px}.key span{display:inline-block;margin-right:12px}.key i{display:inline-block;width:10px;height:10px;margin-right:4px;border-radius:2px}section{break-inside:avoid}"""

LEAD = {"needed": "was needed by the trip itself: the road, the traffic, the weather or a cold engine", "moving": "came from the driving while moving", "driving": "came from the way they were driven",
        "waiting": "came from waiting longer than usual", "jam": "went with likely traffic jams", "unexplained": "is not explained by the split"}


def write_report(model, path, title="Fleet fuel report", data=None, check=None, rows=4, price=None, currency="", fuel="petrol", problems=None):
    """Writes one HTML page that needs no other file; print it or save it as PDF from any browser."""
    e = model.explain(data)
    t, top, shares = why_thirsty(e)
    parts, cars, litres, wait, jams = list(shares), e.car.nunique(), e.litres.sum(), "waiting" in e, "jam" in e
    good, trust = _trust(model.check() if check is None else check, len(model.fold_))
    extra = 100 * np.expm1(np.average(np.log(t.used / t.usual)[top], weights=t.km[top]))
    most = max(shares, key=shares.get)
    trusted = model.trust(data).set_index("trip").trust if "trust" in model.train_ else None
    money = lambda v: escape(f"{currency} ") + _n(v) if currency else _n(v)
    per_trip, per_car = model.value(price, fuel, data)
    out = [f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{escape(title)}</title><style>{STYLE}</style></head><body>',
           f'<h1>{escape(title)}</h1><div class="sub">{len(e):,} trips by {cars:,} car{"" if cars == 1 else "s"}, {_n(e.km.sum())} km, {_n(litres)} litres ({_n(100 * litres / e.km.sum(), 1)} per 100 km), {_n(per_trip.co2_kg.sum() / 1000, 1)} tonnes of CO<sub>2</sub>{f", {money(per_trip.cost.sum())} for fuel" if price is not None else ""}. Made with TripFuelSplit on {datetime.date.today():%d %B %Y}.</div>',
           f'<p class="main">The thirstiest tenth of trips used {_n(extra)}% more fuel per km than usual for their car. The largest share of that extra, {_n(shares[most])}%, {LEAD[most]}.</p>',
           f'<div class="trust{"" if good == "good" else " " + good}"><b>Can you trust it?</b> {trust}{_levels(trusted, problems)}</div>',
           f'<section><h2>Where the extra fuel of the thirstiest trips came from</h2>{_bars(shares)}<p class="note">{int(top.sum()):,} trips, each compared with the usual trip of its own car. A minus means that this part saved fuel.</p></section>']
    over = lambda c: _n(100 * e[c].clip(lower=0).sum() / litres, 1) + "%"
    used = f'driving harder than usual while moving used {over("moving")} of the fuel{"," if jams else " and"} waiting longer than usual {over("waiting")}' + (f' and likely traffic jams {over("jam")}' if jams else "") if wait else f'driving harder than usual used {over("driving")} of the fuel'
    out.append(f"<p>Over all trips, {used}. Some trips always lie above the usual, so this is not a forecast of savings.</p>")

    x = t[top].sort_values("extra", ascending=False).head(rows)
    scale = max(1e-9, *(sum(max(r[k], 0) for k in parts) for _, r in x.iterrows()))
    out.append('<section><h2>The thirstiest trips and what added the fuel</h2><p class="key note">' + "".join(f'<span><i style="background:{PARTS[k][1]}"></i>{PARTS[k][0]}</span>' for k in parts) +
               '</p><div class="wide"><table><tr><th>Trip</th><th>Car</th><th class="n">km</th><th class="n">Used, l/100 km</th><th class="n">Usual for this car</th><th class="gap">What added fuel</th><th>Largest cause</th>' + ('<th>Trust</th>' if trusted is not None else "") + '</tr>')
    for _, r in x.iterrows():
        out.append(f'<tr><td>{_name(r.trip)}</td><td>{_name(r.car)}</td><td class="n">{_n(r.km, 1)}</td><td class="n">{_n(r.used, 1)}</td><td class="n">{_n(r.usual, 1)}</td><td class="gap">{_strip(r, parts, scale)}</td><td>{PARTS[max(parts, key=lambda k: r[k])][0]}</td>' + (f'<td>{trusted[r.trip]}</td>' if trusted is not None else "") + '</tr>')
    out.append("</table></div></section>")

    if good != "same_car":                                         # these two tables compare cars
        h = model.habits(data)
        costly = h[h.low > 0].head(rows)
        out.append("<section><h2>Cars that are usually driven in a costly way</h2>")
        if len(costly):
            lo, hi = min(0, costly.low.min()), costly.high.max()
            out.append('<div class="wide"><table><tr><th>Car</th><th class="n">Trips</th><th class="n">km</th><th class="n">Fuel added by driving</th>' + ('<th class="n">of this, waiting</th>' if wait else "") + '<th class="n">Likely range</th><th class="gap">Grey line = usual driving</th></tr>')
            for _, r in costly.iterrows():
                out.append(f'<tr><td>{_name(r.who)}</td><td class="n">{int(r.trips)}</td><td class="n">{_n(r.km)}</td><td class="n">{_n(r.driving_percent, 1)}%</td>' + (f'<td class="n">{_n(r.waiting_percent, 1)}%</td>' if wait else "") + f'<td class="n">{_n(r.low)} to {_n(r.high)}%</td><td class="gap">{_range(r, lo, hi)}</td></tr>')
            out.append(f'</table></div><p class="note">{int((h.low > 0).sum())} of the {len(h)} cars with at least 10 trips lie clearly above what is usual on their roads.</p>')
        else:
            out.append(f"<p>{f'None of the {len(h)} cars with at least 10 trips lies clearly above what is usual on its roads.' if len(h) else 'No car has the 10 trips needed for this list.'}</p>")
        out.append("</section>")

        top_cars = per_car[per_car.above_usual_litres > 0].head(3)
        if len(top_cars):
            out.append('<section><h2>Where the most fuel lies above usual driving</h2><div class="wide"><table><tr><th>Car</th><th class="n">Trips</th><th class="n">km</th><th class="n">Used, l/100 km</th><th class="n">Needed, l/100 km</th><th class="n">Above usual, litres</th>'
                       + ('<th class="n">of this, waiting</th>' if wait else "") + '<th class="n">CO<sub>2</sub>, kg</th>' + (f'<th class="n">Cost{escape(", " + currency) if currency else ""}</th>' if price is not None else "") + "</tr>")
            for _, r in top_cars.iterrows():
                out.append(f'<tr><td>{_name(r.car)}</td><td class="n">{int(r.trips)}</td><td class="n">{_n(r.km)}</td><td class="n">{_n(r.litres_per_100km, 1)}</td><td class="n">{_n(r.needed_per_100km, 1)}</td><td class="n">{_n(r.above_usual_litres, 1)}</td>'
                           + (f'<td class="n">{_n(r.of_this_waiting, 1)}</td>' if wait else "") + f'<td class="n">{_n(r.above_usual_co2_kg)}</td>' + (f'<td class="n">{_n(r.above_usual_cost)}</td>' if price is not None else "") + "</tr>")
            out.append(f'</table></div><p class="note">From driving harder {"or waiting longer " if wait else ""}than usual on the same roads{", without likely jams" if jams else ""}. A place to look first, not a forecast of savings.</p></section>')

    odd_trips, odd_cars = model.outliers(data)
    line = lambda f, c: ", ".join(f"{_name(r[c])} ({'+' if r.unexplained_percent > 0 else ''}{_n(r.unexplained_percent)}%)" for _, r in f.head(5).iterrows()) or "none"
    more = lambda f: f", and {len(f) - 5} more in the tables" if len(f) > 5 else ""
    cars_line = "" if good == "same_car" else f'<br><b>Cars:</b> {line(odd_cars, "car")}{more(odd_cars)}.'
    out.append(f'<div class="two"><section><h2>For a person to look at</h2><p>Much more (+) or less (\u2212) fuel than the split explains.{cars_line}<br><b>Trips:</b> {line(odd_trips, "trip")}{more(odd_trips)}.</p><p class="note">These are suggestions, not confirmed faults.</p></section>'
               '<section><h2>What to do with this</h2><p><b>Needed by the trip:</b> look at route, timing and choice of car.<br>' + ("<b>Waiting:</b> look at timing, route and engines left running.<br>" if wait else "") +
               "<b>Driving:</b> if it repeats over many trips, talk with the driver. The page shows how a trip was driven, not why: " + ("a jam that the rule missed also raises this part." if jams else "a traffic jam also raises this part.") + "</p></section></div></body></html>")
    with open(path, "w", encoding="utf8", newline="\n") as f:
        f.write("".join(out))
    return path
