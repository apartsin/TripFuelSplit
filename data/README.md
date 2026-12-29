# Enriched trips from two countries

Real car trips cut into pieces of about 500 m. Each piece has its fuel, how it was driven, and facts about the road, the slope and the weather that the original records lack.

| File | Pieces | Trips | Cars | km | Trips from |
|---|---|---|---|---|---|
| `us_pieces.csv.gz` | 148,778 | 13,420 | 195 | 72,118 | [Vehicle Energy Dataset](https://github.com/gsoh/VED), Ann Arbor, Michigan |
| `germany_pieces.csv.gz` | 68,215 | 2,835 | 48 | 33,581 | [enviroCar](https://envirocar.org), in and near Germany |

All cars run on petrol and measure their air flow; hybrids are left out. Trips are longer than 1 km.

```
pip install git+https://github.com/apartsin/TripFuelSplit
python reproduce.py us_pieces.csv.gz
```

prints how much of the fuel differences the tool explains on cars left out of the training.

## Columns

| Column | Meaning | Source |
|---|---|---|
| `trip`, `car`, `piece` | new random numbers; running number of the piece in the trip | made here |
| `group` (Germany) | `first`: 28 cars used to choose the setting; `new`: 20 cars opened afterwards | made here |
| `km`, `seconds` | length and time | records |
| `litres` | fuel, computed from air flow: 14.7 parts of air to one part of petrol by weight, 745 g per litre | records |
| `power`, `braking`, `launch`, `speed_sq` | energy at the wheels for a car of standard mass, without slope (kJ per km); speed lost by slowing down; speed gained below 30 km/h; mean of the squared speed. Formulas are in `make_pieces` | records |
| `coast`, `cruise` | share of time coasting and at steady speed | records |
| `wait_minutes`, `stops`, `pace`, `moving_pace` | minutes per km below 5 km/h with the engine running; number of stops of 3 seconds or more; minutes per km; minutes per km above 5 km/h | records |
| `revs_moving`, `revs_waiting` | engine turns per km while moving and while standing | records |
| `minutes` | minutes since the start of the trip. Slow driving raises them, so leave them out of the road facts and use the distance so far, as `reproduce.py` does | records |
| `slope` | percent, from ground heights smoothed over 800 m; uncertain on bridges and in tunnels | terrain tiles |
| `speed_limit` | km/h | OpenStreetMap |
| `road_class` | 0 service road or living street, 1 residential, 2 unclassified, 3 tertiary, 4 secondary, 5 primary, 6 trunk, 7 motorway; averaged over the piece | OpenStreetMap |
| `lanes`, `oneway`, `link` | number of lanes; share of the piece that is one-way or a ramp | OpenStreetMap |
| `signals`, `stop_signs`, `crossings`, `bus_stops`, `junctions` | number per km | OpenStreetMap |
| `temperature`, `wind`, `rain` | in steps of 5 degrees C and 5 m/s; 1 if it rained in that hour | NOAA |
| `hour`, `weekend`, `month` | local time | records |
| `engine_cc`, `cylinders`, `turbo`, `weight_kg` | car facts, engine size rounded to 100; Germany has the engine size only | records |
| `cylinder_filling`, `maybe_diesel` | how full the cylinders are at rest and when slowing down; 1 if the engine takes in air like a diesel | made here |

An empty cell means that the source does not say. Rain is empty for 78% of the German pieces, because many stations there do not report it every hour. The US dataset does not state its first day; we inferred 30 October 2017 from the station temperatures.

**Limits.** The facts come from today's map, not from the map of the day of the trip. German records come every 1 to 6 seconds, US records about every second, so braking and speeding up are blurred in the German table. Do not try to find out who drove or where: the tables hold no positions, dates or original car numbers.

## Licence and credit

Both tables are released under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/), because they contain facts from OpenStreetMap; the German trips come from enviroCar under the same licence. The Vehicle Energy Dataset and its extended version are under the Apache License 2.0. We changed the original data as described above.

Please credit:

- © OpenStreetMap contributors
- Slope: Terrain Tiles on AWS, with [their sources](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)
- Weather: National Oceanic and Atmospheric Administration, Integrated Surface Database

and cite the original datasets:

- G. Oh, D. J. LeBlanc, H. Peng. Vehicle Energy Dataset (VED), a large-scale dataset for vehicle energy consumption research. *IEEE Transactions on Intelligent Transportation Systems*, 23(4):3302–3312, 2022. https://doi.org/10.1109/TITS.2020.3035596
- S. Zhang, D. Fatih, F. Abdulqadir, T. Schwarz, X. Ma. Extended vehicle energy dataset (eVED): an enhanced large-scale dataset for deep learning on vehicle trip energy consumption. arXiv:2203.08630, 2022.
- A. Bröring, A. Remke, C. Stasch, C. Autermann, M. Rieke, J. Möllers. enviroCar: a citizen science platform for analyzing and mapping crowd-sourced car sensor data. *Transactions in GIS*, 19(3):362–376, 2015. https://doi.org/10.1111/tgis.12155
