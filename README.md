# TripFuelSplit

TripFuelSplit splits the fuel of every trip into three parts, with models trained on your own fleet:

**fuel used = what the trip needed + how it was driven + what is left**

- **What the trip needed** (Model A): the fuel to expect from the road, the traffic, the weather and the car. Model A also learns how people usually drive on such a road.
- **How it was driven** (Model B): the extra or saved fuel from driving differently from the usual on that road.
  If you name a waiting column, this part is shown in two: **waiting** longer than usual at that place, and **driving while moving**.
  If you also name four time and stop columns, **likely traffic jams** are shown apart.
- **What is left**: fuel that neither model explains. Large and repeated leftovers are listed for a human to look at.

Every car is judged by a model that never saw that car.

This is not a calculator for sharing petrol costs. It is for fleets that log their trips and want to know why a trip used the fuel it did.

Status: first version. The tests use made-up fleets with known answers.

## Install

```
pip install git+https://github.com/apartsin/TripFuelSplit
tripfuelsplit demo          # try it on a made-up fleet
```

## Your data

One row per road piece (about 500 m works well):

| column | meaning |
|---|---|
| `trip`, `car` | which trip and which car; each trip belongs to one car |
| `km`, `litres` | length and fuel of the piece |
| road columns | what the driver cannot change: slope, speed limit, traffic, temperature, hour |
| car facts | engine size, weight and so on |
| driving columns | how the piece was driven: power, braking, steady speed and so on |
| `pace`, `moving_pace`, `stops`, `piece` (optional) | minutes per km, minutes per km while moving, number of stops, running number of the piece in the trip; needed to show likely jams |
| `place` (optional) | name of the road stretch and direction, so the model can learn from other cars on it |

No table yet? `make_pieces` builds one from second-by-second records (trip, car, time, speed, fuel rate, and optionally position and engine speed) and computes the driving columns and the four columns for jams.

## Add road, slope and weather facts

You need only the car's own records: `trip`, `car`, `time` (seconds), `speed` (km/h), `litres_per_hour`, `lat`, `lon`, and a column with the date and time in UTC.

```
tripfuelsplit enrich records.csv --when utc --timezone Europe/Berlin --out pieces.csv
```

or in Python:

```python
from tripfuelsplit import enrich, make_pieces
from tripfuelsplit.facts import COUNTS

d = enrich(records, when="utc", timezone="Europe/Berlin")
pieces = make_pieces(d, counts=COUNTS)
```

It finds the road of every record and adds

- from OpenStreetMap: speed limit, road class, lanes, one-way, link road, and the signals, stop signs, crossings, bus stops and junctions per km;
- from height maps: slope;
- from the nearest weather stations: temperature, wind, visibility and rain;
- local hour, weekend and month.

It works wherever these free sources have data. Only map areas, station numbers and years are sent to them, never a position or a trip. The downloads stay in a folder and are used again.

**Car facts.** `add_car_facts(records, specs)` (or `--cars specs.csv`) fills in cylinders, turbo, weight and power from a table of engines that you provide (make, model, engine_cc, and optionally year_from and year_to). Where two engines of the same size disagree, the fact stays empty; it is never guessed.

**Is it really a petrol car?** `cylinder_filling(records)` shows how full the cylinders are at rest and when slowing down, from air flow, engine speed and engine size: about 0.2 for petrol, 0.5 or more for diesels. `check_data` warns about such trips when the records hold `rpm` and `engine_cc`. Among 2,208 trips labelled petrol in the German enviroCar data it found 19 that breathe like a diesel; among 12,122 US trips of the Vehicle Energy Dataset, none.

**How good is it?** On 80 trips (536 km) around Ann Arbor, against the published road facts of the extended Vehicle Energy Dataset: the road was found for 99% of the distance; the speed limit was the same on 95% of the distance where both know it; the slope of 500 m pieces agreed closely (correlation 0.99, measured before version 0.7.0 began to smooth slopes over 800 m). Of the stops in mid-trip, 76% were within 60 m of a signal or stop sign found by the tool, against 23% of random places on the same trips. On 20 trips (248 km) around Mönchengladbach, Germany, the road was found for 99.8% of the distance and a speed limit for 89%.

**Limits.** Today's map is used for old trips. OpenStreetMap does not know every speed limit; those stay empty. Slopes on bridges and in tunnels are uncertain, since the heights are those of the ground; slopes are smoothed over 800 m, and those steeper than 12% stay empty. Very few bus stops are found. Rain stays empty at stations that do not report it every hour. The hourly station files used here end in August 2025; for later trips the weather columns stay empty.

**Credit the sources** when you share a table made this way: "© OpenStreetMap contributors" (a shared database made from it must use the same licence, ODbL), the terrain tiles on AWS with [their sources](https://github.com/tilezen/joerd/blob/master/docs/attribution.md), and NOAA for the weather.

## Add traffic and holidays

```python
from tripfuelsplit import add_calendar, add_traffic, public_holidays, us_traffic

d = add_calendar(d, "Europe/Berlin", when="utc", holidays=public_holidays("sources", "DE", [2016], "DE-NW"))
d = add_traffic(d, counts, points, "Europe/Berlin", when="utc", lat="lat", lon="lon", road="road")
```

- `add_traffic` takes hourly vehicle counts from any road agency: a table with point, hour and vehicles, and one with the place and road number of each point. A record gets the nearest point on the same road within 10 km: vehicles per hour, share of trucks, and traffic compared with the usual for that point, weekday and hour. Where no point fits, the cell stays empty.
- `us_traffic(folder, south, west, north, east)` loads the US government's hourly counts for a map area (2018 only). Its points have no road number, so use `add_traffic(..., road=None)`: this tells only whether the area was busier than usual. Many towns have no point nearby.
- `add_calendar` gives local hour, weekday, day off, public holiday and school vacation. `public_holidays` loads the holidays from [Nager.Date](https://date.nager.at), an open project.
- **Time matters.** Your records may be in UTC or carry a time zone; counts must be in local clock time. Both functions turn the records into local time, summer time included.

**Missing facts are fine.** Name the facts that some data lack, and the model learns to work with and without them; a missing column or an empty cell is then treated as unknown:

```python
TripFuelSplit(road=[..., "traffic_vs_usual", "temperature", "rain"], ..., optional=["traffic_vs_usual", ("temperature", "rain")])
```

## Ready-made trips from two countries

The folder [data](data) holds 16,255 real trips by 243 cars in the United States and Germany, already enriched with this tool, with a script that runs the default model on them.

## Check your data first

```
tripfuelsplit checkdata pieces.csv --when start_time --weather temperature --thermometer car_temperature
```

or `check_data(table, when=..., weather=..., thermometer=...)` in Python. It takes raw records or road pieces and lists each problem with examples and what to do:

- impossible speeds, fuel rates or fuel per km;
- breaks in the record, position jumps, a position that stands still while the car moves;
- the same trip twice, or one trip number used by two cars;
- cars that seem to use other units, such as miles or gallons;
- shifted dates: the quiet days are not the weekend, the quiet hours are not at night, or the car's own thermometer fits the weather of another day.

The date checks need at least 200 trips over 28 days. An empty list means that none of these checks fired, not that the data are perfect.

## Use

```python
from tripfuelsplit import TripFuelSplit, check_data

print(check_data(pieces))

m = TripFuelSplit(road=["slope", "speed_limit", "temperature"],
              driving=["power", "braking", "cruise", "wait_minutes"],
              waiting=["wait_minutes"],
              car_facts=["engine_litres", "weight"],
              place="place",
              jams=["pace", "moving_pace", "stops", "piece"]).fit(pieces)

m.check()        # how much is explained on unseen cars, next to simpler methods
m.explain()      # one row per trip: expected + driving + unexplained litres; driving = waiting + moving + jam
m.trust()        # high, medium or low per trip, with the reason
m.value(price=1.8, fuel="petrol")   # litres per 100 km, CO2 and money; trips and cars with the most fuel above usual driving first
m.habits()       # usual driving cost of each car or driver, with a range
m.outliers()     # trips and cars for review
m.explain(new)   # the same for new trips
m.report("report.html")   # one page for a fleet manager
m.save("fleet.pkl")
```

Or from the command line, with the same names in a JSON file:

```
tripfuelsplit report pieces.csv --config config.json --out results --title "Our fleet, May" --price 1.8 --currency EUR
```

This writes all tables and `report.html`, one page to read, print or save as PDF. It shows

- why the thirstiest tenth of trips used more fuel than usual for their car, and which trips these were;
- which cars are usually driven in a costly way, with a range;
- which cars have the most fuel above usual driving, in litres, CO2 and money;
- which cars and trips a person should look at;
- how many trips fit what the model has learned from, and what the data check found;
- whether to trust the split. The box turns red, and says not to act on the page, when the simple average does as well or the driving measures add nothing. It turns amber when the split helps for trips of the same car but not for comparing cars, which is common in small fleets; the tables that compare cars are then left out.

`TripFuelSplit(..., model="catboost")` uses CatBoost in place of the built-in trees; install it with `pip install catboost`.

**Not sure how large the model should be? Let your fleet choose.** Few cars need a simple model; many cars can use a larger one:

```python
m = TripFuelSplit(road + ["temperature", "month"], driving, car_facts + ["built"], model="auto", extra=["temperature", "month", "built"]).fit(d)
m.choices_        # what was chosen for each group of cars, and how well each size did
```

Four sizes are tried on training cars that are held back in turn, and the simplest that does about as well as the best is taken. The cars being judged play no part in the choice. Name in `extra` the facts that the two simpler sizes should leave out: in a small fleet, facts such as the year of build work like name tags of single cars. Fitting takes many times longer than with the default. On a busy computer it can be much faster with one thread: set `OMP_NUM_THREADS=1` before you start Python.

## Read `check()` first

- "Expected + driving" should beat "average of the same road". If it does not, use the simple average.
- "Shuffled driving" should add about 0.
- Ranges are wide for small fleets. At least 10 cars are needed; the tool warns below 20.

## Good to know

- **Car facts shape expected fuel, not expected driving.** Otherwise a car's facts work like its name tag, and its driver's habits are learned as normal. Name a measure in `by_car` only if it depends on the car itself, such as engine turns per km.
- **Engine turns per km are partly the gearbox.** They explain a lot of fuel within one car, but they can blame a driver for the car's gearing when cars are compared.
- **"Driving" means how the trip was driven, not why.** Load, wind or a trailer that you did not record can look like driving or end up in the leftover.
- **Waiting is not always the driver's choice.** A red light, a jam and a parked car with the engine running look the same here. On a very short trip with one long stop the waiting part can come out too large.
- **A likely jam is a sign, not a proof.** A piece is marked when it took at least 1.5 times the usual time there (1.25 times while moving), and the car also stopped at two or more places or the piece before or after was as slow. A jam that comes every day at that place and hour counts as usual.
- **`trust()` says how well a trip fits what the model has learned from.** Low: under 1 km, conditions outside the training data, or two smaller doubts together. It is not a measured error of the trip. On the 13,108 trips of our paper the median error was 7% for high, 10% for medium and 14% for low trust. Missing or unusual car facts matter when cars are compared, hardly for trips of one car.
- **`value()` shows where to look first, not what you will save.** Some trips always lie above the usual. CO2 is from the exhaust only: 2.35 kg per litre of petrol and 2.69 of diesel; give your own number for other fuels.
- **`outliers()` gives suggestions, not confirmed faults.** A car is listed only if it stands out in both halves of its trips.
- **`missing_facts()`** lists cars whose facts were never recorded; their split is less certain.
- Open saved models only if you made them yourself.

## Changes

**0.8.0** New: `model="auto"` lets the training cars choose the size of the first model, and `extra` names the facts that the simpler sizes leave out. The default model has not changed.

**0.7.0** Please update: `enrich` and `make_pieces` in 0.5.0 to 0.6.0 gave some wrong road and weather facts. Tables made with them should be built again.

- Slopes were mostly noise where the height map has buildings, bridges and cuttings; they are now smoothed over 800 m.
- An empty rain report was read as dry at stations that do not report rain every hour; it now stays empty.
- Road facts of a piece were averaged over records, so a place where the car stood still counted for more; they are now averaged over distance.
- Signals and other marks on short roads between two records were missed, and several between the same two records counted as one.
- Records without fuel or speed counted as zero; they are now left out, with a warning.
- Unknown engine speed counted as zero; the engine turns of such a piece now stay empty.
- One lost record in data with a slow rhythm no longer counts as a gap.
- Speed limits written as zones, such as "DE:zone:30", are now read.
- New: `add_traffic`, `us_traffic`, `add_calendar`, `public_holidays`, and `optional` facts.

## Licence

MIT. Alexander Apartsin and Yehudit Aperstein.
