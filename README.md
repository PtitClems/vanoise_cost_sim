# Vanoise Express simulator

A Streamlit app that simulates queues at the Vanoise Express, the cable car linking La Plagne and Les Arcs. Two cabins leave both stations at the same time, skiers arrive at random (Poisson arrivals, with optional peak hours), and wind can stop the lift.

You can compare five departure rules:

| Rule | The cabins leave when... |
|---|---|
| `Time` | the next timetabled slot comes up (one departure per trip duration) |
| `Queue_max` | at least one of the two stations has a full cabin's worth of skiers waiting |
| `Queue_max_and_time` | as `Queue_max`, or once the wait limit is reached |
| `Queue_max_station` | the chosen station has a full cabin's worth of skiers waiting |
| `Queue_max_station_and_time` | as `Queue_max_station`, or once the wait limit is reached |

Every parameter can be set in the sidebar: cabin capacity, trip duration, opening hours, arrival rates, peak hours, wind, number of simulated days and random seed.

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

- `app.py`: the Streamlit interface (parameters, metrics and charts).
- `Vanoise_v2.py`: the simulation engine (`Params`, `Simulator`, `Station`).
- `requirements.txt`: Python dependencies.
