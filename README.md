# Vanoise Express simulator

A Streamlit app that simulates a season of ski days at the Vanoise Express, the cable car linking La Plagne and Les Arcs, to compare **departure rules** on three things:

- **Profit**: revenue, costs and profit per day
- **Waiting**: how long skiers queue
- **Skiers carried** through the day

## The model

- Skiers arrive at random at each station (Poisson arrivals), faster during peak hours. Each skier makes one crossing.
- Two cabins leave at the same time, one from each station. The departure rule decides when. Who boards is drawn at random among the skiers waiting.
- **Wind** stops the lift: 0.5% of the time, 3 h per episode on average as standard.
- **Skiers react to waiting.** The days form a season. Each day, a station's arrival rate (normal and peak) changes by
  +0.1% per percentage point of yesterday's skiers who boarded within 2 min, and −0.2% per percentage point who waited more than 10 min
  (skiers still queueing at closing count as long waits). After adding the two, the change is capped at ±0.5% per day,
  and the rate always stays between −10% and +5% of the day-1 rate.
- **Revenue and costs (standard values):**
  - Revenue: each skier carried pays a 20 € fare. Skiers still queueing at closing pay nothing.
  - Costs: 20,000 € per day, plus 600 € per cabin trip (1,200 € per departure, one cabin from each station), plus 1,000 € per wind stop.

## Departure rules

| Rule | The cabins leave when... |
|---|---|
| `Time` | the next timetabled slot comes up (one departure per crossing time) |
| `Queue_max` | at least one station has a full cabin of skiers waiting |
| `Queue_max_and_time` | as `Queue_max`, or once the wait limit is reached (5 min as standard) |
| `Queue_max_station` | the chosen station has a full cabin of skiers waiting |
| `Queue_max_station_and_time` | as `Queue_max_station`, or once the wait limit is reached (5 min as standard) |

In the app, pick the rules to compare, keep the **Standard** scenario or switch to **Custom** to set every parameter, then press **Run simulation**.

## Run locally

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repository and set the main file to `app.py`.

## Files

- `app.py`: the Streamlit interface (rules, parameters, results and charts).
- `Vanoise.py`: the simulation engine (`Params`, `Simulator`, `Station`), the revenue and cost model (`daily_economics`)
  and the skier reaction (`wait_shares`, `next_demand`, `run_season`).
- `requirements.txt`: Python dependencies.
