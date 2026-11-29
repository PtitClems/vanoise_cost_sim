# Vanoise Express simulator - https://vanoisecostsim.streamlit.app/

A Streamlit app that simulates whole ski days at the Vanoise Express, the cable car linking La Plagne and Les Arcs, to compare **departure rules** on three things:

- **Profitability**: revenue, costs and profit per day
- **Waiting**: how long skiers queue
- **Skiers carried** through the day

## The model

- Skiers arrive at random at each station (Poisson arrivals): 600 per hour outside peak periods and 1,200 per hour at peaks as standard. Daily ID pools reset for each simulated day, with limits of 50,000 at La Plagne and 10,000 at Les Arcs.
- Two cabins leave at the same time, one from each station. The departure rule decides when.
- **Boarding is random.** Once the departure rule determines how many skiers can board, that many IDs are drawn from all skiers waiting at the station, including newly arrived and returning skiers. During the final hour, only skiers who came from the other side are eligible to board. Those still across at closing are counted as *stranded*.
- **Skiers make random trips.** They spend a random amount of time on the other side and may cross several times.
- **Wind** stops the lift: 0.5% of the time, 3 h per episode on average as standard.
- **Profit and costs (standard values):**
  - Costs: 30,000 € fixed per day, plus 500 € per cabin crossing (1,000 € per synchronized departure).
  - Wind delays have no direct cost; they reduce the number of skiers served.
  - Revenue: 200 € for each newly registered skier ID (one weekly pass), counted once even if they make multiple trips.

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
