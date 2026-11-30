# Vanoise Express simulator

A Streamlit app that simulates whole ski days at the Vanoise Express, the cable car linking La Plagne and Les Arcs, to compare **departure rules** on three things:

- **Profitability**: revenue, costs and profit per day
- **Waiting**: how long new Poisson-arrival customers queue (existing IDs at a station are not queue entries)
- **Skiers carried** through the day

## The model

- New customers arrive at each station by a Poisson process: 700 per hour normally and 1,500 per hour during peak periods. These events alone create new customers.
- Two cabins leave at the same time, one from each station. The departure rule decides when.
- **IDs are assigned when boarding.** A new customer gets an ID based on their queue arrival time and home station (`lp` for La Plagne, `la` for Les Arcs). The ID is retained on later crossings.
- **Boarding is random.** Once the departure rule determines how many skiers can board, the draw considers new queue customers and existing IDs at the station. Return IDs affect the draw only; they do not create Poisson arrivals or change queue counts. After each departure, the station saves a cutoff equal to the earlier of that service time and the queue-start time of the newest customer still waiting. At the next draw, an existing ID is eligible only if its last station-arrival time is earlier than this cutoff (or has no recorded station-arrival time). During the final hour, only IDs beginning with the other station's prefix can be selected. Those still across at closing are counted as *stranded*.
- **Skiers may make repeat trips.** After reaching the other station, an ID can be drawn for another crossing at a later departure. During the final hour, only IDs from the other side can board; if no eligible IDs remain, no skiers board.
- **Wind** stops the lift: 0.5% of the time, 3 h per episode on average as standard.
- **Profit and costs (standard values):**
  - Costs: 100,000 € fixed per day, plus 1,000 € per cabin crossing (2,000 € per synchronized departure).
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
