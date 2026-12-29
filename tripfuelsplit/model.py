"""Model A: fuel and driving to expect from the road, the weather and the car. Model B: fuel from driving beyond the expected."""
import pickle
import warnings

import numpy as np
import pandas as pd


CO2 = {"petrol": 2.35, "diesel": 2.69}          # kg from the exhaust per litre burnt (US EPA: 8,887 and 10,180 g per US gallon)


SIZES = {"small": (100, 8, 200, 20), "medium": (200, 31, 40, 5), "large": (600, 63, 40, 5)}          # rounds, leaves, pieces per leaf, penalty
MENU = [("core facts, small", False, "small"), ("core facts, medium", False, "medium"), ("all facts, medium", True, "medium"), ("all facts, large", True, "large")]


def _trees(seed, size="medium"):
    from sklearn.ensemble import HistGradientBoostingRegressor
    rounds, leaves, least, penalty = SIZES[size]
    return HistGradientBoostingRegressor(max_iter=rounds, max_leaf_nodes=leaves, min_samples_leaf=least, learning_rate=0.08,
                                         l2_regularization=penalty, early_stopping=False, random_state=seed)


def _catboost(seed):
    try:
        from catboost import CatBoostRegressor
    except ImportError as e:
        raise ImportError("model='catboost' needs: pip install catboost") from e
    return CatBoostRegressor(iterations=1200, learning_rate=0.08, depth=8, l2_leaf_reg=5, random_seed=seed, verbose=0, allow_writing_files=False)


def _group_mean(v, w, g, n):
    return np.bincount(g, v * w, n) / np.maximum(np.bincount(g, w, n), 1e-12)


class TripFuelSplit:
    """Splits the fuel of each trip into expected + driving + unexplained litres.

    road:      columns the driver cannot change (road, traffic, weather, time). Numbers; gaps are allowed.
    driving:   columns that say how the piece was driven. Numbers without gaps.
    car_facts: columns about the car (engine size, weight). They shape the expected fuel, not the expected driving:
               otherwise a car's facts work like its name tag, and its driver's habits are learned as normal driving.
    by_car:    driving columns that do depend on the car itself, such as engine turns per km; these also use car_facts.
    waiting:   driving columns that measure standing with the engine running, such as wait_minutes. Their litres are then also
               shown apart from driving while moving. More waiting than usual can be a red light, a jam or a parked car: the tool cannot tell.
    place:   optional column naming the stretch of road (with direction). With it, the model also learns what the
             fleet's other cars usually burn and do there, each compared with its own usual level.
    jams:    optional: ("pace", "moving_pace", "stops", "piece"), the columns that make_pieces writes for minutes per km, minutes per km
             while moving, number of stops, and the running number of the piece within the trip. The litres that go with likely traffic
             jams are then shown apart. A piece is marked when it took at least 1.5 times the usual time (and 1.25 times while moving), and the car
             either stopped at two or more places, at least one more than usual, or the piece before or after was as slow. A mark is a sign of a jam, not a proof.
    optional: groups of road columns that some data have and others do not, such as [("traffic_vs_usual",), ("temperature", "rain")]. A missing
             column counts as a gap. In training, each group is blanked for `blank` of the trips, so that the model also learns to do without it.
    model:   "trees" (default), "catboost", or "auto": the training cars choose among four sizes, from few facts and small trees to all facts and
             large trees. Each is tried on training cars held back in turn; the simplest that is about as good as the best is taken. See `choices_`.
    extra:   for "auto": road columns and car facts that the simpler sizes leave out, such as weather, hour, month and year of build. In a small
             fleet such facts work like name tags of single cars.

    Every car is judged by a model that never saw that car: cars are dealt into `folds` groups, and each group is
    predicted by the model trained on the others. A car that was not in the training data gets the mean of all models.
    """

    def __init__(self, road, driving, car_facts=(), by_car=(), waiting=(), place=None, jams=None, trip="trip", car="car", km="km", litres="litres", model="trees", folds=5, seed=0, optional=(), blank=0.2, extra=()):
        if model not in ("trees", "catboost", "auto"):
            raise ValueError("model must be 'trees', 'catboost' or 'auto'")
        self.road, self.driving, self.place = list(road), list(driving), place
        self.trip, self.car, self.km, self.litres = trip, car, km, litres
        self.model, self.folds, self.seed = model, int(folds), seed
        self.car_facts, self.by_car, self.waiting = list(car_facts), list(by_car), list(waiting)
        self.jams = list(jams) if jams else None
        if self.jams and len(self.jams) != 4:
            raise ValueError("jams needs four columns: pace, moving pace, stops, piece number")
        self.optional, self.blank = [[g] if isinstance(g, str) else list(g) for g in optional], float(blank)
        if set(sum(self.optional, [])) - set(self.road):
            raise ValueError("optional may only name road columns")
        self.extra = list(extra)
        if set(self.extra) - set(self.road) - set(self.car_facts):
            raise ValueError("extra may only name road columns and car facts")
        if not 0 <= self.blank < 1:
            raise ValueError("blank must be at least 0 and below 1")
        named = self.road + self.car_facts + self.driving
        if len(set(named)) < len(named):
            raise ValueError(f"listed in two places, for example as both road and driving: {sorted({c for c in named if named.count(c) > 1})}")
        if set(self.by_car) - set(self.driving):
            raise ValueError("by_car may only name driving columns")
        if set(self.waiting) - set(self.driving):
            raise ValueError("waiting may only name driving columns")
        if not self.driving:
            raise ValueError("give at least one driving column")

    # ---------- reading the table ----------
    def _read(self, d):
        cols = [self.trip, self.car, self.km, self.litres, *self.road, *self.car_facts, *self.driving] + ([self.place] if self.place else [])
        cols += [c for c in (getattr(self, "jams", None) or []) if c not in cols]
        d = d.assign(**{c: np.nan for c in sum(getattr(self, "optional", []), []) if c not in d.columns})
        gone = [c for c in cols if c not in d.columns]
        if gone:
            raise ValueError(f"missing columns: {gone}")
        d = d[cols].reset_index(drop=True)
        for c in [self.km, self.litres, *self.driving]:
            if not np.isfinite(d[c].astype(float)).all():
                raise ValueError(f"column '{c}' has gaps or infinite values; drop or fill those rows first")
        if (d[self.km] <= 0).any() or (d[self.litres] <= 0).any():
            raise ValueError("km and litres must be above 0 in every row")
        if getattr(self, "jams", None):
            pace, moving, stops, piece = (d[c].astype(float) for c in self.jams)
            if not ((pace > 0) & (moving > 0) & (stops >= 0) & np.isfinite(piece)).all():
                raise ValueError("the jams columns need a pace above 0, a number of stops and a piece number in every row")
            if d.duplicated([self.trip, self.jams[3]]).any():
                raise ValueError("a piece number appears twice in one trip")
        if d.groupby(self.trip)[self.car].nunique().max() > 1:
            raise ValueError("a trip number is shared by two cars; make trip numbers unique")
        return d

    def _targets(self, d):
        T = np.column_stack([np.log(d[self.litres].astype(float) / d[self.km].astype(float)), d[self.driving].astype(float)])
        return np.column_stack([T, self._speed(d)]) if getattr(self, "jams", None) else T

    def _speed(self, d):
        """Log time per km, log time per km while moving, and stops."""
        return np.column_stack([np.log(d[self.jams[0]].astype(float)), np.log(d[self.jams[1]].astype(float)), d[self.jams[2]].astype(float)])

    def _jam(self, d, P):
        """Marks the pieces that look like a traffic jam, against the usual time and stops there."""
        got, usual = self._speed(d), P[:, 1 + len(self.driving):]
        slow = (got[:, 0] - usual[:, 0] >= np.log(1.5)) & (got[:, 1] - usual[:, 1] >= np.log(1.25))
        f = pd.DataFrame({"t": pd.factorize(d[self.trip])[0], "p": d[self.jams[3]].to_numpy(float), "s": slow}).sort_values(["t", "p"])
        near = np.zeros(len(f), bool)
        for k in (1, -1):
            near |= ((f.t == f.t.shift(k)) & ((f.p - f.p.shift(k)).abs() == 1) & f.s.shift(k, fill_value=False)).to_numpy()
        return slow & (((got[:, 2] >= 2) & (got[:, 2] - usual[:, 2] >= 1)) | pd.Series(near, f.index).sort_index().to_numpy())

    # ---------- what the other cars do on the same stretch ----------
    def _place_table(self, d, T):
        """Per place: summed difference of each car from its own usual level (roads and cars solved in turns)."""
        w = d[self.km].to_numpy(float)
        ci, cars = pd.factorize(d[self.car])
        pi, places = pd.factorize(d[self.place])
        n, m = len(cars), len(places)
        S = np.empty((len(d), T.shape[1]))
        for j, t in enumerate(T.T):
            level = _group_mean(t - np.average(t, weights=w), w, ci, n)
            for _ in range(5):
                road = np.bincount(pi, w * (t - level[ci]), m) / (np.bincount(pi, w, m) + 0.5)
                level = _group_mean(t - road[pi], w, ci, n)
            S[:, j] = (t - level[ci]) * w
        f = pd.DataFrame(np.column_stack([S, w])).assign(place=d[self.place].to_numpy(), car=d[self.car].to_numpy())
        return dict(all=f.drop(columns="car").groupby("place").sum(), own=f.groupby(["place", "car"]).sum())

    def _inputs(self, d, table):
        X = d[self.car_facts + self.road].to_numpy(float, copy=True) if self.car_facts + self.road else np.empty((len(d), 0))
        if table is None:
            return X
        a = table["all"].reindex(d[self.place]).to_numpy(float)
        own = table["own"].reindex(pd.MultiIndex.from_arrays([d[self.place], d[self.car]])).to_numpy(float)
        s = np.nan_to_num(a) - np.nan_to_num(own)
        w = s[:, -1]
        seen = w > 1e-6
        return np.column_stack([X, np.where(seen[:, None], s[:, :-1] / np.maximum(w, 1e-6)[:, None], np.nan), np.where(seen, w, 0)])

    # ---------- model A ----------
    def _fit_a(self, d, T, option=None):
        table = self._place_table(d, T) if self.place else None
        X, w = self._inputs(d, table), d[self.km].to_numpy(float)
        if getattr(self, "optional", None) and self.blank:
            rng, (ti, names), at = np.random.default_rng(self.seed), pd.factorize(d[self.trip]), {c: len(self.car_facts) + j for j, c in enumerate(self.road)}
            for g in self.optional:
                X[np.ix_((rng.random(len(names)) < self.blank)[ti], [at[c] for c in g])] = np.nan
        if X.shape[1] == len(self.car_facts):
            raise ValueError("give road columns, a place column, or both")
        make, drop = _catboost if self.model == "catboost" else _trees, []
        if option:
            _, every, size = option
            drop = [] if every else [(self.car_facts + self.road).index(c) for c in self.extra]
            X[:, drop], make = 0.0, lambda seed: _trees(seed, size)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return dict(table=table, drop=drop, models=[make(self.seed + j).fit(X[:, self._first(j):], t, sample_weight=w) for j, t in enumerate(T.T)])

    def _first(self, j):
        """Car facts are the first inputs; expected driving skips them unless the measure depends on the car."""
        return 0 if j == 0 or (j <= len(self.driving) and self.driving[j - 1] in self.by_car) else len(self.car_facts)

    def _predict_a(self, m, d):
        X = self._inputs(d, m["table"])
        if m.get("drop"):
            X[:, m["drop"]] = 0.0
        return np.column_stack([k.predict(X[:, self._first(j):]) for j, k in enumerate(m["models"])])

    def _choose(self, d, T, seed, groups=4, most=60000):
        """The simplest entry of the menu that is about as good as the best on training cars held back in turn: at most one standard error
        (over cars) worse. Judged by trips of the same car, expected + driving."""
        r = np.random.default_rng(seed)
        if len(d) > most:
            n = d.groupby(self.trip).size()
            n = n.iloc[r.permutation(len(n))]
            q = d[self.trip].isin(n.index[n.cumsum() <= most]).to_numpy()
            d, T = d[q].reset_index(drop=True), T[q]
        size = d.groupby(self.car)[self.km].sum().sort_values()
        f = pd.Series(np.concatenate([r.permutation(groups) for _ in range(-(-len(size) // groups))])[:len(size)], index=size.index)
        fold, loss = d[self.car].map(f).to_numpy(), []
        for option in MENU:
            P = np.zeros(T.shape)
            for k in range(groups):
                q = fold != k
                P[~q] = self._predict_a(self._fit_a(d[q].reset_index(drop=True), T[q], option), d[~q])
            t, X, _ = self._trips(d, P)
            w, e, g = t.km.to_numpy(), np.log(t.litres / t.expected).to_numpy(), t.car.map(f).to_numpy()
            left = e.copy()
            for k in range(groups):
                left[g == k] -= X[g == k] @ self._fit_b(e[g != k], X[g != k], w[g != k], t.car[g != k])
            c, names = pd.factorize(t.car)
            loss.append(np.bincount(c, w * (left - _group_mean(left, w, c, len(names))[c]) ** 2, len(names)))
        y = np.log(t.litres / t.km).to_numpy()
        total = (w * (y - _group_mean(y, w, c, len(names))[c]) ** 2).sum()
        best = min(loss, key=np.sum)
        for i, x in enumerate(loss):
            more = x - best
            if more.sum() <= np.sqrt(len(more)) * more.std(ddof=1):
                break
        return i, [100 * (1 - x.sum() / total) for x in loss]

    def _expect(self, d):
        """Expected log fuel and driving of each row, from models that did not see the row's car."""
        fold = d[self.car].map(self.fold_).to_numpy(float)
        out = np.zeros((len(d), 1 + len(self.driving) + (3 if getattr(self, "jams", None) else 0)))
        new = np.isnan(fold)
        for f, m in enumerate(self.models_):
            for q, share in ((fold == f, 1.0), (new, 1.0 / len(self.models_))):
                if q.any():
                    out[q] += share * self._predict_a(m, d[q])
        return out

    # ---------- trips ----------
    def _trips(self, d, P):
        w = d[self.km].to_numpy(float)
        ti, names = pd.factorize(d[self.trip])
        n = len(names)
        g = lambda v: np.bincount(ti, v, n)
        t = pd.DataFrame({"trip": names, "car": d.groupby(ti)[self.car].first().to_numpy(), "km": g(w),
                          "litres": g(d[self.litres].to_numpy(float)), "expected": g(np.exp(P[:, 0]) * w)})
        T = d[self.driving].to_numpy(float)
        off = (T - P[:, 1:1 + T.shape[1]]) * w[:, None]
        if getattr(self, "jams", None):                             # departures outside jams, then inside
            jam = self._jam(d, P)
            off = np.column_stack([off * ~jam[:, None], off * jam[:, None]])
            t["jam_km"] = g(w * jam)
        X = np.column_stack([g(v) for v in off.T]) / t.km.to_numpy()[:, None]
        raw = np.column_stack([g(v * w) for v in T.T]) / t.km.to_numpy()[:, None]
        return t, X, raw

    @staticmethod
    def _fit_b(y, X, w, car):
        """Cost of driving, learned only from differences between trips of the same car."""
        c, names = pd.factorize(car)
        n = len(names)
        z = np.column_stack([x - _group_mean(x, w, c, n)[c] for x in X.T])
        r = y - _group_mean(y, w, c, n)[c]
        return np.linalg.solve(z.T @ (z * w[:, None]) + 1e-3 * np.diag((z ** 2 * w[:, None]).sum(0) + 1e-12), z.T @ (r * w))

    # ---------- public ----------
    def fit(self, data):
        """Train on your fleet. data: one row per road piece."""
        d = self._read(data)
        r = np.random.default_rng(self.seed)
        size = d.groupby(self.car)[self.km].sum().sort_values()
        if len(size) < 2 * self.folds:
            raise ValueError(f"{len(size)} cars; at least {2 * self.folds} are needed for {self.folds} groups")
        if len(size) < 20:
            warnings.warn(f"only {len(size)} cars: expect wide ranges in check()")
        f = np.concatenate([r.permutation(self.folds) for _ in range(-(-len(size) // self.folds))])[:len(size)]
        self.fold_ = pd.Series(f, index=size.index)
        T, fold = self._targets(d), d[self.car].map(self.fold_).to_numpy()
        self.models_, rows = [], []
        for k in range(self.folds):
            a, b, option = d[fold != k].reset_index(drop=True), T[fold != k], None
            if self.model == "auto":
                i, scores = self._choose(a, b, self.seed + 1000 + k)
                option = MENU[i]
                rows.append([option[0], *scores])
            self.models_.append(self._fit_a(a, b, option))
        if rows:                                                   # percent explained on training cars held back; one row per group of cars
            self.choices_ = pd.DataFrame(rows, columns=["chosen"] + [m[0] for m in MENU]).round(1)
        P = self._expect(d)
        t, X, raw = self._trips(d, P)
        w, y = t.km.to_numpy(), np.log(t.litres / t.expected).to_numpy()
        self.centre_ = np.average(X, axis=0, weights=w)
        self.const_ = float(np.average(y, weights=w))              # fixed correction: a trip driven as usual leaves nothing on average
        cost = self._fit_b(y, X, w, t.car)
        n = len(self.driving)
        self.cost_ = pd.Series(cost[:n], index=self.driving)
        if self.jams:                                              # a trip without a jam has a jam part of exactly 0
            self.jam_cost_ = pd.Series(cost[n:], index=self.driving)
            self.const_ -= float(self.centre_[n:] @ cost[n:])
            self.centre_[n:] = 0
        self.range_ = []
        for k in range(self.folds):
            a = d.loc[fold != k, self.road + self.car_facts].astype(float)
            self.range_.append((a.min(), a.max()))
        self.train_ = dict(trips=t, X=X, raw=raw, usual=self._average(d) if self.place else None, trust=self._doubts(d))
        return self

    def _average(self, d):
        """The simple rival: average litres per km of the other groups' cars on the same stretch."""
        fold, out = d[self.car].map(self.fold_).to_numpy(), np.empty(len(d))
        for k in range(self.folds):
            a = d[fold != k]
            s = a.groupby(self.place)[[self.litres, self.km]].sum()
            v = d.loc[fold == k, self.place].map(s[self.litres] / s[self.km])
            out[fold == k] = v.fillna(a[self.litres].sum() / a[self.km].sum()).to_numpy()
        ti = pd.factorize(d[self.trip])[0]
        return np.bincount(ti, out * d[self.km].to_numpy(float))

    def explain(self, data=None):
        """One row per trip: litres = expected + driving + unexplained, and the driving part split by measure.
        With `waiting` columns named: driving = waiting + moving. With `jams`: driving = waiting + moving + jam."""
        self._ready()
        t, X = (self.train_["trips"], self.train_["X"]) if data is None else self._trips(*(lambda d: (d, self._expect(d)))(self._read(data)))[:2]
        t = t.assign(expected=t.expected * np.exp(getattr(self, "const_", 0.0)))
        jams, n = bool(getattr(self, "jams", None)), len(self.driving)
        part = (X - self.centre_) * (np.r_[self.cost_, self.jam_cost_] if jams else self.cost_.to_numpy())
        s = part.sum(1)
        drive = t.expected.to_numpy() * np.expm1(s)
        rate = np.where(np.abs(s) > 1e-9, drive / np.where(np.abs(s) > 1e-9, s, 1), t.expected)   # shares by size in log fuel
        out = t.assign(driving=drive, unexplained=t.litres - t.expected - drive)
        for j, c in enumerate(self.driving):
            out[f"driving_{c}"] = (part[:, j] + (part[:, n + j] if jams else 0)) * rate
        if jams:
            out["jam"] = part[:, n:].sum(1) * rate
        if getattr(self, "waiting", None):
            out["waiting"] = part[:, [self.driving.index(c) for c in self.waiting]].sum(1) * rate
        if jams or getattr(self, "waiting", None):
            out["moving"] = out.driving - (out.waiting if "waiting" in out else 0) - (out.jam if jams else 0)
        return out

    def check(self, repeats=500):
        """How much of the fuel differences between trips is explained, on cars the models did not see. Ranges resample cars."""
        self._ready()
        t, X, raw = self.train_["trips"], self.train_["X"], self.train_["raw"]
        w, a = t.km.to_numpy(), np.log(t.litres / t.expected).to_numpy()
        fold, r = t.car.map(self.fold_).to_numpy(), np.random.default_rng(self.seed)
        ci, cars = pd.factorize(t.car)

        def left(M):
            e = a.copy()
            for k in range(self.folds):
                q = fold != k
                e[~q] -= (M[~q] - np.average(M[q], axis=0, weights=w[q])) @ self._fit_b(a[q], M[q], w[q], t.car[q])
            return e
        mixed = X.copy()
        for k in range(len(cars)):
            q = np.flatnonzero(ci == k)
            mixed[q] = X[r.permutation(q)]
        rows = {}
        if self.train_["usual"] is not None:
            rows["average of the same road (simple rival)"] = np.log(t.litres / self.train_["usual"]).to_numpy()
        rows.update({"expected fuel only (A)": a, "expected + driving (A and B)": left(X), "A + raw driving": left(raw), "A + shuffled driving (must add about 0)": left(mixed)})
        n = len(cars)
        B = np.array([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(repeats)] + [np.ones(n)])
        centre = lambda v: v - np.average(v, weights=w)
        own = lambda v: v - _group_mean(v, w, ci, n)[ci]
        total = np.log(t.litres / t.km).to_numpy()
        out = []
        for name, e in rows.items():
            row = {"what": name}
            for label, f in (("all_trips", centre), ("same_car", own)):
                s = 100 * (1 - B @ np.bincount(ci, w * f(e) ** 2, n) / (B @ np.bincount(ci, w * f(total) ** 2, n)))
                row[label], row[label + "_low"], row[label + "_high"] = s[-1], *np.percentile(s[:-1], [2.5, 97.5])
            row["typical_error_percent"] = 100 * float(np.median(np.abs(np.expm1(centre(e)))))
            out.append(row)
        return pd.DataFrame(out).set_index("what").round(1)

    def habits(self, data=None, by=None, repeats=300, min_trips=10):
        """Fuel cost of how each car (or driver) is usually driven, in percent of the expected fuel, with a 95% range over trips.
        by: optional Series or dict from trip to driver; without it the rows are cars."""
        e = self.explain(data)
        more = [f"driving_{c}" for c in self.driving] + [c for c in ("waiting", "jam", "moving") if c in e]
        who = e.trip.map(by) if by is not None else e.car
        r, rows = np.random.default_rng(self.seed), []
        for k, g in e.groupby(who):
            if len(g) < min_trips:
                continue
            v, x = g[["driving"] + more].to_numpy(), g.expected.to_numpy()
            i = r.integers(0, len(g), (repeats, len(g)))
            b = 100 * v[:, 0][i].sum(1) / x[i].sum(1)
            rows.append([k, len(g), g.km.sum(), *(100 * v.sum(0) / x.sum())[:1], *np.percentile(b, [2.5, 97.5]), *(100 * v.sum(0) / x.sum())[1:]])
        cols = ["who", "trips", "km", "driving_percent", "low", "high"] + [f"{c.removeprefix('driving_')}_percent" for c in more]
        return pd.DataFrame(rows, columns=cols).sort_values("driving_percent", ascending=False).reset_index(drop=True)

    def outliers(self, data=None, trip_limit=3.5, car_limit=2.5, min_percent=10, min_trips=10):
        """Suggestions for a human to look at: trips and cars whose fuel the two models do not explain. Not confirmed faults.
        Returns (trips, cars). A trip is compared with trips of similar length; a car must stand out in both halves of its trips.
        Gaps smaller than `min_percent` of the fuel are left out, however unusual."""
        e = self.explain(data)
        gap = np.log(e.litres / (e.expected + e.driving))
        ci, cars = pd.factorize(e.car)
        w = e.km.to_numpy()
        level = _group_mean(gap.to_numpy(), w, ci, len(cars))
        rest = gap - level[ci]
        band = pd.qcut(e.km.rank(method="first"), min(5, max(1, len(e) // 50)), labels=False)
        mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9
        score = (rest - rest.groupby(band).transform("median")) / rest.groupby(band).transform(mad)
        size = 100 * np.expm1(gap)
        trips = e.assign(unexplained_percent=size, score=score)[(score.abs() > trip_limit) & (size.abs() >= min_percent)]
        half = e.groupby("car").cumcount() % 2
        count = np.bincount(ci, minlength=len(cars))
        ok = count >= min_trips
        z = []
        for h in (None, 0, 1):
            q = np.ones(len(e), bool) if h is None else (half == h).to_numpy()
            v = _group_mean(gap.to_numpy()[q], w[q], ci[q], len(cars))
            z.append((v - np.median(v[ok])) / mad(v[ok]) if ok.sum() > 2 else np.zeros(len(cars)))
        c = pd.DataFrame({"car": cars, "trips": count, "unexplained_percent": 100 * np.expm1(level), "score": z[0], "first_half": z[1], "second_half": z[2]})
        same = (np.sign(c.first_half) == np.sign(c.second_half)) & (np.minimum(c.first_half.abs(), c.second_half.abs()) > car_limit / 2)
        c = c[ok & (c.score.abs() > car_limit) & same & (c.unexplained_percent.abs() >= min_percent)]
        by = lambda f: f.reindex(f.score.abs().sort_values(ascending=False).index).reset_index(drop=True)
        return by(trips), by(c)

    # ---------- how far to trust the split of one trip ----------
    def _doubts(self, d):
        """Per trip: the share of its km that is outside what the model has seen, and the names of missing or unusual columns."""
        fold = d[self.car].map(self.fold_).to_numpy(float)
        w = d[self.km].to_numpy(float)
        ti, names = pd.factorize(d[self.trip])
        km = np.bincount(ti, w)
        out = pd.DataFrame({"trip": names, "km": km})
        if self.place:
            seen = np.zeros(len(d), bool)
            for f, m in enumerate(self.models_):
                q = (fold == f) | np.isnan(fold)
                if q.any():
                    seen[q] |= self._inputs(d[q], m["table"])[:, -1] > 1e-6
            out["new_road"] = np.bincount(ti, w * ~seen) / km
        X = d[self.road + self.car_facts].astype(float)
        lo, hi = (pd.concat([r[i] for r in self.range_], axis=1).T.reset_index(drop=True) for i in (0, 1))
        k = np.where(np.isnan(fold), 0, fold).astype(int)
        lo_, hi_ = lo.to_numpy()[k], hi.to_numpy()[k]
        new = np.isnan(fold)
        lo_[new], hi_[new] = lo.min().to_numpy(), hi.max().to_numpy()
        room = 0.05 * (hi_ - lo_)                                   # a little beyond the known range is still fine
        lo_, hi_ = lo_ - room, hi_ + room
        odd = ((X.to_numpy() < lo_) | (X.to_numpy() > hi_)) * w[:, None]
        gap = X.isna().to_numpy() * w[:, None]
        share = lambda M: np.column_stack([np.bincount(ti, v) / km for v in M.T]) if M.shape[1] else np.zeros((len(names), 0))
        a, r = len(self.road), np.array(self.road + self.car_facts, dtype=object)
        put = lambda M, c, limit: [", ".join(c[q > limit]) for q in M]
        O, G = share(odd), share(gap)
        out["odd_road"], out["odd_car"] = put(O[:, :a], r[:a], 0.25), put(O[:, a:], r[a:], 0.25)
        never = d[self.road].isna().all().to_numpy()
        out["gap_road"] = [", ".join(r[:a][(q > 0.5) & ~never]) for q in G[:, :a]]
        out["gap_car"] = put(G[:, a:], r[a:], 0.5)
        return out

    def trust(self, data=None):
        """One row per trip: trust = high, medium or low, and the reason in plain words.
        It says how well the trip fits what the model has learned from. It is not a measured error of the split."""
        self._ready()
        if "trust" not in self.train_:
            raise RuntimeError("this model was saved by an older version; call fit() again")
        e = self.explain(data)
        t = self.train_["trust"] if data is None else self._doubts(self._read(data))
        cut = lambda s: s if len(s) <= 60 else s[:57] + "..."
        rows = []
        for r, wait in zip(t.itertuples(), (e.waiting / e.litres if "waiting" in e else np.zeros(len(e)))):
            low, mid = [], []
            if r.km < 1:
                low.append("very short trip (under 1 km)")
            elif r.km < 2:
                mid.append("short trip (under 2 km)")
            if r.odd_road:
                low.append(f"conditions the model has not seen: {cut(r.odd_road)}")
            if r.odd_car:
                low.append(f"car unlike the others: {cut(r.odd_car)}")
            if r.gap_car:
                mid.append(f"car facts missing: {cut(r.gap_car)}")
            if r.gap_road:
                mid.append(f"road data missing: {cut(r.gap_road)}")
            if getattr(r, "new_road", 0) > 0.5:
                mid.append(f"{100 * r.new_road:.0f}% of the way is on roads no other car has driven")
            if wait > 0.3 and r.km < 5:
                mid.append("a long wait on a short trip: the waiting part can be too large")
            rows.append((r.trip, "low" if low or len(mid) > 1 else "medium" if mid else "high", "; ".join(low + mid)))
        return pd.DataFrame(rows, columns=["trip", "trust", "reason"])

    # ---------- values for managers ----------
    def value(self, price=None, fuel="petrol", data=None):
        """The split in units a manager uses. Returns (trips, cars), those with the most fuel above usual driving first.
        price: money per litre. fuel: "petrol", "diesel", or your own number of kg CO2 per litre (exhaust only).
        above_usual_litres is the fuel that went with driving harder and waiting longer than usual on the same roads, without likely jams.
        It shows where to look first. It is not a forecast of savings."""
        co2 = CO2[fuel] if fuel in CO2 else float(fuel)
        e = self.explain(data)
        t = e[["trip", "car", "km", "litres"]].copy()
        t["litres_per_100km"], t["needed_per_100km"] = 100 * e.litres / e.km, 100 * e.expected / e.km
        t["above_usual_litres"] = e.driving - (e.jam if "jam" in e else 0)
        if "waiting" in e:
            t["of_this_waiting"] = e.waiting
        if "jam" in e:
            t["jam_litres"] = e.jam
        c = t.groupby("car").agg(trips=("trip", "size"), **{k: (k, "sum") for k in t.columns[2:] if not k.endswith("100km")})
        c.insert(3, "litres_per_100km", 100 * c.litres / c.km)
        c.insert(4, "needed_per_100km", 100 * e.expected.groupby(e.car).sum() / c.km)
        for f in (t, c):
            f["co2_kg"], f["above_usual_co2_kg"] = co2 * f.litres, co2 * f.above_usual_litres
            if price is not None:
                f["cost"], f["above_usual_cost"] = price * f.litres, price * f.above_usual_litres
        by = lambda f: f.sort_values("above_usual_litres", ascending=False).reset_index(drop=True)
        return by(t), by(c.reset_index())

    def report(self, path, title="Fleet fuel report", data=None, check=None, price=None, currency="", fuel="petrol", problems=None):
        """Write a one-page HTML summary for a fleet manager. data: optional new trips; the trust line always comes from the training fleet.
        price and currency: show money next to litres. problems: the table of check_data(), to mention it on the page."""
        from .report import write_report
        self._ready()
        return write_report(self, path, title, data, check, price=price, currency=currency, fuel=fuel, problems=problems)

    def missing_facts(self, data):
        """Cars for which a road column or a car fact was never recorded: their split is less certain."""
        d = self._read(data)
        m = d[self.road + self.car_facts].isna().groupby(d[self.car]).all()
        return pd.Series({c: ", ".join(m.columns[r]) for c, r in zip(m.index, m.to_numpy(bool)) if r.any()}, name="never_recorded", dtype=object)

    def save(self, path):
        self._ready()
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        """Open only files you saved yourself: the format can run code."""
        with open(path, "rb") as f:
            m = pickle.load(f)
        if not isinstance(m, TripFuelSplit):
            raise ValueError("not a TripFuelSplit file")
        return m

    def _ready(self):
        if not hasattr(self, "models_"):
            raise RuntimeError("call fit() first")
