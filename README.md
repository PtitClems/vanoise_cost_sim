# Vanoise Express simulator - https://vanoisecostsim.streamlit.app/

A Streamlit app that simulates whole ski days at the Vanoise Express, the cable car linking La Plagne and Les Arcs, to compare **departure rules** on three things:

- **Profitability**: revenue, costs and profit per day
- **Waiting**: how long skiers queue
- **Skiers carried** through the day

## The model

- Skiers arrive at random at each station (Poisson arrivals), faster during peak hours.
- Two cabins leave at the same time, one from each station. The departure rule decides when.
- **Skiers make random trips.** They spend a random amount of time on the other side and may cross several times. During the final hour before closing, the lift serves only skiers already on the other side who are returning home. Skiers still across at closing are counted as *stranded*.
- **Wind** stops the lift: 0.5% of the time, 3 h per episode on average as standard.
- **Profit and costs (standard values):**
  - Costs: 10,000 € per day, plus 300 € per cabin trip (600 € per departure, one cabin from each station), plus 1,000 € per wind stop.
  - Revenue: each skier who completes a round trip holds a 30 € weekly pass, so 30 € ÷ 7 counts towards the day's revenue.

## Departure rules

| Rule | The cabins leave when... |
|---|---|
| `Time` | the next timetabled slot comes up (one departure per crossing time) |
| `Queue_max` | at least one station has a full cabin of skiers waiting |
| `Queue_max_and_time` | as `Queue_max`, or once the wait limit is reached |
| `Queue_max_station` | the chosen station has a full cabin of skiers waiting |
| `Queue_max_station_and_time` | as `Queue_max_station`, or once the wait limit is reached |

In the app, pick the rules to compare, keep the **Standard** scenario or switch to **Custom** to set every parameter, then press **Run simulation**.

## Run locally

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py`: the Streamlit interface (rules, parameters, results and charts).
- `Vanoise.py`: the simulation engine (`Params`, `Simulator`, `Station`) and the economics model (`daily_economics`).
- `requirements.txt`: Python dependencies.
