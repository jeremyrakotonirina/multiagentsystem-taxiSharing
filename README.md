# City taxi sharing

Multi-agent simulation (Mesa) evaluating a taxi-sharing service: effect on traffic,
pollution, passengers' travel time and acceptability.

## Install

Python 3.12 or later:
    cd taxi_sharing
    python3.12 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Run

From this folder:

    solara run visualization/app.py    # interactive view, http://localhost:8765
    python run.py                      # all experiments on 30 days, writes results/
    python run.py ratio                # only some: scenarios, ratio, sensitivity

In the interface, click Reset after changing a parameter.

## Code

    abstract.py               generic classes: messages, perceive/decide/act cycle
    agents/passenger.py       Contract Net: CFP, choice of the offer, patience, tolerance
    agents/taxi.py            stops, route planning, sharing rules
    environment/cell.py       district and congestion
    environment/base_model.py clock, daily demand, metrics
    environment/grid_model.py grid city
    visualization/app.py      Solara interface
    run.py                    experiments, tables and figures

## Model in short

- One tick = 2 minutes, one day = 720 ticks. One grid cell = one district.
- Crossing a district takes its base cost (1 tick on highways, 2 otherwise), plus
  1 tick per driving taxi above its capacity. Parked taxis are not traffic.
- A passenger sends a CFP to nearby taxis, waits 2 ticks, then accepts the earliest
  arrival among the offers that fit both its patience and its detour tolerance.
- Sharing modes: `none`, `on_route` (fixed route, no detour) and `detour` (the taxi
  tries every insertion of the new stops and keeps the cheapest valid plan).
- A ride is limited to `max(direct × detour_ratio, direct + min_detour_ticks)`.
- Pollution = ticks driven by the taxis. Traffic is the same measure in taxi-hours:
  congested districts stay close to zero, so they cannot compare the scenarios.
- Waits include abandons and the passengers still waiting at midnight.
