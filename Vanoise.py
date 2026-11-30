import bisect
from operator import itemgetter
import pandas as pd
import numpy as np
from pandas.api.types import is_numeric_dtype, is_bool_dtype
from typing import Dict, List, Optional, Tuple

QUEUING_DISCIPLINES = ['Time', 'Queue_max', 'Queue_max_and_time', 'Queue_max_station', 'Queue_max_station_and_time']
STATIONS = ['la_Plagne', 'les_Arcs']
ARRIVAL = itemgetter('arrival_time') # Sort key of the waiting list (used with bisect)

class Params:
    def __init__(self,
                 lamb: float, # average arrival rate/hour
                 seats: int,  # capacity of the lift
                 n: int= 1, # number of lifts per station
                 mu: float = 0.0,  # service duration per lift/hour
                 time_max: float = 17.0,
                 time_min: float = 9.0,
                 peak_hours: Optional[List[Tuple[float, float]]] = None,
                 peak_lamb: Optional[float] = None,
                 malfunction_args: Optional[Dict[str, float]] = None,
                 seed: Optional[int] = None,
                 max_wait: Optional[float] = None, # Only used by the '..._and_time' disciplines: max time (hours) the lift waits for a full queue before leaving anyway
                 queue_station: str = 'la_Plagne', # Only used by the 'Queue_max_station...' disciplines: the station whose queue decides the departure
                 demand: Optional[Dict[str, float]] = None): # Multiplier of lamb and peak_lamb per station (1 = rate set on day 1). Set day by day by next_demand

        self.n = n
        self.lamb = lamb
        self.seats = seats
        self.mu = mu
        self.time_max = time_max
        self.time_min = time_min
        self.peak_hours = peak_hours
        self.peak_lamb = peak_lamb
        self.malfunction_args = malfunction_args if malfunction_args is not None else {} # Avoids a mutable default shared between instances
        self.seed = seed
        self.max_wait = max_wait
        self.queue_station = queue_station
        self.demand = {name: 1.0 for name in STATIONS} if demand is None else {**{name: 1.0 for name in STATIONS}, **demand}

        if mu <= 0:
            raise ValueError(f"Service duration must be positive, got mu={mu}.")
        if lamb <= 0:
            raise ValueError(f"Arrival rate must be positive, got lamb={lamb}.")
        if peak_hours is not None and peak_lamb is None:
            raise ValueError("peak_hours was given without peak_lamb.")
        if max_wait is not None and max_wait <= 0:
            raise ValueError(f"max_wait must be positive, got max_wait={max_wait}.")
        if any(v <= 0 for v in self.demand.values()):
            raise ValueError(f"demand multipliers must be positive, got demand={self.demand}.")
        if queue_station not in STATIONS:
            raise ValueError(f"queue_station must be one of {STATIONS}, got queue_station={queue_station}.")


class Customer:
    def __init__(self,
                 arrival_time: float,
                 waiting_time_queue: float = 0.0,
                 service_time: float = 0.0,
                 service_end: float = 0.0):

        self.arrival_time = arrival_time
        self.waiting_time_queue = waiting_time_queue
        self.service_time =  service_time
        self.service_end = service_end

    def to_record(self) -> dict:
        return {
            'arrival_time': self.arrival_time,
            'waiting_time_queue': self.waiting_time_queue,
            'service_time': self.service_time,
            'service_ends': self.service_end,
            'waiting_time': 0.0,
        }

class Simulator:
    def __init__(self, params: Params, station_nb: int = 2):

        seeds = np.random.SeedSequence(params.seed).spawn(2 * station_nb + 1)
        names = [STATIONS[k] if k < len(STATIONS) else f'station_{k}' for k in range(station_nb)]

        self.parameters = params
        self.station_nb = station_nb
        # Each station has its own generator for arrivals and another one for the boarding draws,
        # so the stream of skiers is identical across queuing disciplines for a given seed (fairer comparison)
        self.stations: List[Station] = [Station(params, np.random.default_rng(seeds[1 + k]), names[k], np.random.default_rng(seeds[1 + station_nb + k])) for k in range(station_nb)]
        self.delayed: bool = False # Used to check whether the lift is delayed or not
        self.logs: List[dict] = []  # Keep a log of all events to see what has happened for debugging
        self.cust_record: List[dict] = [] #Keep a record for each customer
        self.now = params.time_min -0.25 # Customers are expected to arrive 15 minutes before the beginning of the lift's service
        self.rng = np.random.default_rng(seeds[0]) # Generator used for random malfunctions

    def wind_malfunction(self): #Wind malfunction function. Other malfunction sources can be added by merging their dataframes with this one before calling run_vanoise

      if not self.parameters.malfunction_args: # No wind parameters given: the whole day is calm
        return pd.DataFrame([{'time': self.parameters.time_min, 'delay': 'calm', 'delayed': False}])

      alpha = self.parameters.malfunction_args['alpha']
      beta = self.parameters.malfunction_args['beta']
      t_0 = self.parameters.time_min
      time_max = self.parameters.time_max
      weather_now = 'windy' if self.rng.random() < alpha / (alpha + beta) else 'calm' # Start in the long-run weather state: P(windy) = alpha / (alpha + beta)
      weather_rows = [{'time': t_0,
                      'delay': weather_now,
                      'delayed': weather_now == 'windy'}]

      while t_0 <= time_max:
        t_1 = t_0 + self.rng.exponential(1.0/ alpha) if weather_now == 'calm' else t_0 + self.rng.exponential(1.0/ beta)
        t_0 = t_1
        weather_now = 'windy' if weather_now == 'calm' else 'calm'
        weather_rows.append({'time': t_1,
                            'delay': weather_now,
                            'delayed': False if weather_now == 'calm' else True})

      df_weather = pd.DataFrame(weather_rows)

      return df_weather

    def wind_malfunction_record(self, wind, service_start, la_Plagne, les_Arcs):
      self.delayed = True
      present = la_Plagne.present_count(service_start) + les_Arcs.present_count(service_start)
      self.logs.append({
        'time': wind.loc[wind.time <= service_start].time.iloc[-1],
        'event': 'Delay',
        'l': present,
        'l_queue': present,
        'l_service': 0,
        'delayed': True,
        'delay_source': 'windy'
      })

    def depart(self, service_start, la_Plagne, les_Arcs): # Both cabins leave at service_start and reach the other station mu hours later
      self.delayed = False
      for station in (la_Plagne, les_Arcs):
        station.new_service(service_start)
      la_Plagne.total_entry += les_Arcs.end_service(service_start)
      les_Arcs.total_entry += la_Plagne.end_service(service_start)

    def wait_for_full(self, watched, min_start, deadline): # Queue rules: first time >= min_start when a watched station can fill a cabin, or the deadline
      seats = self.parameters.seats
      for station in self.stations:
        station.advance_to(min_start)
      t = min_start
      # Skiers are generated one at a time in time order across the watched stations, so the first station to fill is found exactly
      while not any(station.present_count(t) >= seats for station in watched):
        station = min(watched, key= lambda s: s.next_new)
        if station.next_new > deadline:
          return deadline
        station.run_arrival_custom()
        t = station.now
      return t

    def run_vanoise(self, malfunction_df, columns_dict, average = True, queuing_discipline = 'Time'): #Case studied here, where there are 2 stations and 2 lifts going back and forth, leaving and arriving at the same time (same service starting and end time for both lifts)

        if self.parameters.n != 1:
          raise ValueError(f"The Vanoise Express simulation has exactly 1 lift per station, got n={self.parameters.n}. \nA multiple lift simulation has not been coded yet. In the case of the Vanoise, please note that both lifts are fully dependent, sharing the same arrival and departure times.")
        if self.station_nb != 2:
          raise ValueError(f"The Vanoise Express simulation has exactly 2 stations, got station_nb={self.station_nb}. \nA multiple station simulation has not been coded yet")
        if queuing_discipline not in QUEUING_DISCIPLINES:
          raise ValueError(f'Queuing discipline entered: {queuing_discipline} did not match the queuing disciplines proposed in the Vanoise Express simulation function. Queuing disciplines available: {QUEUING_DISCIPLINES}')
        if queuing_discipline.endswith('_and_time') and self.parameters.max_wait is None:
          raise ValueError(f"The '{queuing_discipline}' discipline requires max_wait to be set in Params.")

        wind = malfunction_df # Only wind exists for now. Filter on malfunction_df.delay here once other delay sources are merged in
        la_Plagne = self.stations[0]
        les_Arcs = self.stations[1]
        time_max = self.parameters.time_max

      # Time-based queuing dicsipline ---------------------------------------------
        if queuing_discipline == 'Time':
          service_start = self.parameters.time_min

          while service_start < time_max:

            for station in (la_Plagne, les_Arcs):
              station.advance_to(service_start)
            self.now = service_start

            if wind.loc[wind.time <= service_start].delayed.iloc[-1]:
              self.wind_malfunction_record(wind, service_start, la_Plagne, les_Arcs)
              service_start = wind.loc[wind.time > service_start].time.iloc[0]

            #Possibility to add other sources of delay here, with the addition of a 'elif' statement and a new df as a slice of the malfunction_df

            else:
              self.depart(service_start, la_Plagne, les_Arcs)
              service_start += self.parameters.mu

      # Queue length-based queuing dicsipline  --------------------------------------
        else:
          min_service_start = self.parameters.time_min
          if 'station' in queuing_discipline: # Leave as soon as the chosen station is full
            watched = (la_Plagne,) if self.parameters.queue_station == 'la_Plagne' else (les_Arcs,)
          else: # Leave as soon as at least one of the two stations is full
            watched = (la_Plagne, les_Arcs)

          while min_service_start < time_max: # Same closing rule as the Time discipline: no departure at or after time_max

            # The '..._and_time' variants also leave once max_wait hours have passed since the lift was first able to leave
            if queuing_discipline.endswith('_and_time'):
              deadline = min(time_max, min_service_start + self.parameters.max_wait)
            else:
              deadline = time_max

            service_start = self.wait_for_full(watched, min_service_start, deadline)
            for station in (la_Plagne, les_Arcs):
              station.advance_to(service_start)
            self.now = service_start

            if service_start >= time_max: # The queue did not fill before closing: no more departures
              break

            if wind.loc[wind.time <= service_start].delayed.iloc[-1]:
              self.wind_malfunction_record(wind, service_start, la_Plagne, les_Arcs)
              min_service_start = min(wind.loc[wind.time > service_start].time.iloc[0], time_max +1)

            else:
              self.depart(service_start, la_Plagne, les_Arcs)
              min_service_start = service_start + self.parameters.mu

        for station in (la_Plagne, les_Arcs): # Record every skier who reached a station before closing, including those still waiting after the last departure
          station.advance_to(time_max)

        log_columns = ['time', 'event', 'l', 'l_queue', 'l_service', 'delayed', 'delay_source']
        customer_columns = ['arrival_time', 'waiting_time_queue', 'service_time', 'service_ends', 'waiting_time']
        logs = pd.DataFrame(self.logs, columns=log_columns).assign(station='all')
        la_Plagne_logs = pd.DataFrame(la_Plagne.logs, columns=log_columns).assign(station='la_Plagne')
        les_Arcs_logs = pd.DataFrame(les_Arcs.logs, columns=log_columns).assign(station='les_Arcs')
        la_Plagne_cust_record = pd.DataFrame(la_Plagne.cust_record, columns=customer_columns).assign(station='la_Plagne')
        les_Arcs_cust_record = pd.DataFrame(les_Arcs.cust_record, columns=customer_columns).assign(station='les_Arcs')
        self.logs = pd.concat([logs, la_Plagne_logs, les_Arcs_logs], ignore_index=True).sort_values(by='time', kind='stable').reset_index(drop=True)
        self.cust_record = pd.concat([la_Plagne_cust_record, les_Arcs_cust_record], ignore_index=True).sort_values(by='arrival_time', kind='stable').reset_index(drop=True)

        cust_serviced_total = la_Plagne.cust_serviced_total + les_Arcs.cust_serviced_total
        unserved_customers = ((self.cust_record.service_ends == 0) & (self.cust_record.arrival_time <= time_max)).sum() # Skiers still waiting at closing (skiers generated after closing are not counted)
        cust_record = self.cust_record.loc[self.cust_record.service_ends > 0]

        if average:

          mean_logs = self.logs[columns_dict['logs']['to_average']].mean().to_frame().T.add_suffix('_mu')
          mean_cust_record = cust_record[columns_dict['cust_record']['to_average']].mean().to_frame().T.add_suffix('_mu')

          count_logs = self.logs[columns_dict['logs']['to_count']].value_counts().to_frame().T.add_suffix('_count').reset_index(drop=True)

          logs = mean_logs.join(count_logs)
          cust_record = mean_cust_record

          cust_record['cust_served_count'] = cust_serviced_total
          cust_record['unserved_customers_count'] = unserved_customers
          cust_record['Total_entrance_la_Plagne'] = la_Plagne.total_entry
          cust_record['Total_entrance_les_Arcs'] = les_Arcs.total_entry
        else:
          logs = self.logs

        return logs, cust_record

class Station:
    def __init__(self, params: Params, rng: np.random.Generator, name: str = '', boarding_rng: Optional[np.random.Generator] = None):
        self.parameters = params
        self.name = name
        self.l_service = 0  # Skiers on the cabin that just left
        self.logs: List[dict] = []  # Keep a log of all events to see what has happened for debugging
        self.cust_record: List[dict] = [] # One row per skier who reached this station
        self.cust_total = 0
        self.cust_serviced_total = 0
        self.now = params.time_min -0.25
        self.rng = rng # Uses the generator created by the simulator
        self.demand = params.demand.get(name, 1.0) # Today's arrival-rate multiplier for this station
        self.boarding_rng = boarding_rng if boarding_rng is not None else rng # Draws who boards among the skiers waiting
        self.total_entry = 0 # Total number of arrivals for the station, used to check, in the case of nb_stations > 2, how many customers specifically arrived at this station
        self.waiting: List[dict] = [] # Skiers waiting at the station, sorted by arrival time (bisect). Rows are the same dicts as in cust_record
        self.on_board: List[dict] = [] # Rows of the skiers on the cabin that just left
        self.last_new_time = self.now # Arrival time of the last skier
        self.next_new = self.run_arrival() # Arrival time of the next skier

    def run_arrival(self): # Arrival time of the next skier under a Poisson process (rate lamb, peak_lamb during peak hours, both times today's demand)

        arrival_time = self.last_new_time
        while True:
            lamb = self.parameters.lamb * self.demand
            boundaries = []
            if self.parameters.peak_hours is not None and self.parameters.peak_lamb is not None:
                for start, end in self.parameters.peak_hours:
                    if start <= arrival_time < end:
                        lamb = self.parameters.peak_lamb * self.demand
                    if start > arrival_time:
                        boundaries.append(start)
                    if end > arrival_time:
                        boundaries.append(end)

            next_boundary = min(boundaries, default=float('inf'))
            candidate_time = arrival_time + self.rng.exponential(1.0 / lamb)
            if candidate_time < next_boundary:
                self.last_new_time = candidate_time
                return candidate_time
            arrival_time = next_boundary # Memorylessness: restart the draw at the rate change

    def run_arrival_custom(self): # Generate the next skier
        cust = Customer(arrival_time = self.next_new)
        self.next_new = self.run_arrival()
        self.now = cust.arrival_time
        self.add_customer(cust)

    def advance_to(self, t): # Generate every skier arriving no later than t
        while self.next_new <= t:
            self.run_arrival_custom()
        self.now = max(self.now, t)

    def add_customer(self, cust: Customer): # Record a skier and add them to the waiting list

        record = cust.to_record()
        self.cust_record.append(record)
        self.cust_total += 1
        bisect.insort_right(self.waiting, record, key= ARRIVAL)

        present = self.present_count(cust.arrival_time)
        self.logs.append({
            'time': cust.arrival_time,
            'event': 'Arrival',
            'l': present,
            'l_queue': present,
            'l_service': 0,
        })

    def present_count(self, t): # Skiers waiting at the station at time t (already arrived, not boarded)
        return bisect.bisect_right(self.waiting, t, key= ARRIVAL)

    def new_service(self, service_time): # Draw the skiers who board at random among those waiting

        n = self.present_count(service_time)
        self.l_service = min(self.parameters.seats, n)
        picked = set(self.boarding_rng.choice(n, size= self.l_service, replace= False).tolist()) if self.l_service else set()
        self.on_board = [self.waiting[i] for i in sorted(picked)]
        self.waiting = [r for i, r in enumerate(self.waiting[:n]) if i not in picked] + self.waiting[n:] # Stays sorted by arrival time

        for record in self.on_board:
            record['service_time'] = service_time
            record['waiting_time_queue'] = service_time - record['arrival_time']

        present_queue = self.present_count(service_time)
        self.logs.append({
            'time': service_time,
            'event': 'Service_start',
            'l': self.l_service + present_queue,
            'l_queue': present_queue,
            'l_service': self.l_service,
            'delayed': False,
            'delay_source': None
            })

    def end_service(self, service_time): # Add a log of service end

        for record in self.on_board:
          record['service_ends'] = record['service_time'] + self.parameters.mu
          record['waiting_time'] = record['waiting_time_queue'] + self.parameters.mu # Includes the trip: this is time in system (W), not queue waiting time (Wq)

        present_queue = self.present_count(service_time)
        self.logs.append({
            'time': service_time + self.parameters.mu,
            'event': 'Service_end',
            'l': present_queue,
            'l_queue': present_queue,
            'l_service': self.l_service,
            'delayed': False,
            'delay_source': None
        })

        arrivals = self.l_service
        self.cust_serviced_total += arrivals
        self.l_service= 0
        self.on_board = []

        return arrivals

# --------------------- END OF CLASS DEFINITIONS ---------------------------

def daily_economics(departures, delays, trips_carried, fare = 20.0, fixed_cost = 20_000.0, cost_per_cabin_trip = 600.0,
                    cost_per_delay = 1_000.0, stations = 2):
  """Revenue and costs for one day (works on numbers or on pandas Series).

  - Each skier carried pays the fare for their crossing.
  - Each departure sends one cabin from each station, so it costs cost_per_cabin_trip * stations.
  - Each wind delay costs cost_per_delay.
  """
  revenue = trips_carried * fare
  trip_cost = departures * stations * cost_per_cabin_trip
  delay_cost = delays * cost_per_delay
  total_cost = fixed_cost + trip_cost + delay_cost
  return {'Revenue': revenue, 'Fixed cost': fixed_cost, 'Cabin trip cost': trip_cost, 'Delay cost': delay_cost,
          'Total cost': total_cost, 'Profit': revenue - total_cost}

def wait_shares(cust_record, time_max, short_wait = 2 / 60, long_wait = 10 / 60):
  """Per station: share of the day's skiers who boarded within short_wait, and share who waited longer than long_wait.

  Skiers still in the queue at closing count with the time they had waited by closing (they never count as short waits).
  """
  c = cust_record.loc[cust_record.arrival_time <= time_max]
  served = c.service_ends > 0
  wait = np.where(served, c.waiting_time_queue, time_max - c.arrival_time)
  flags = pd.DataFrame({'station': c.station.to_numpy(), 'short': served.to_numpy() & (wait < short_wait), 'long': wait > long_wait})
  return flags.groupby('station')[['short', 'long']].mean()

def next_demand(demand, shares, up_per_pct = 0.1, down_per_pct = 0.2, max_daily_rise = 0.005, max_daily_fall = 0.005,
                cap = 1.05, floor = 0.90, **_):
  """Tomorrow's arrival-rate multiplier per station (applies to lamb and peak_lamb, relative to the rates set on day 1).

  Net change = +up_per_pct % per percentage point of skiers who waited less than short_wait
               -down_per_pct % per percentage point of skiers who waited more than long_wait.
  The net change is then limited to [-max_daily_fall, +max_daily_rise] (e.g. -0.6% + 0.2% = -0.4%, kept as is),
  and the multiplier always stays within [floor, cap].
  """
  out = {}
  for st in shares.index:
    change = up_per_pct * shares.loc[st, 'short'] - down_per_pct * shares.loc[st, 'long'] # Shares are fractions: 0.1 * 0.38 = +3.8%
    change = float(np.clip(change, -max_daily_fall, max_daily_rise))
    out[st] = float(np.clip(demand.get(st, 1.0) * (1 + change), floor, cap))
  return out

DEMAND_REACTION = {
  'short_wait': 2 / 60,     # Skiers boarding within this time (hours) push tomorrow's arrival rate up
  'long_wait': 10 / 60,     # Skiers waiting longer than this (hours) push it down
  'up_per_pct': 0.1,        # +0.1% of arrival rate per percentage point of short waits
  'down_per_pct': 0.2,      # -0.2% per percentage point of long waits (long waits weigh twice as much)
  'max_daily_rise': 0.005,  # After netting the two, the rate rises by at most 0.5% from one day to the next
  'max_daily_fall': 0.005,  # ... and falls by at most 0.5%
  'cap': 1.05,              # ... never exceeds 105% of the rate set on day 1
  'floor': 0.90,            # ... and never falls below 90% of it
}

def run_season(days, parameters, rule = 'Time', reaction = None):
  """Consecutive days where each day's arrival rate reacts to the previous day's waiting times (see next_demand).

  reaction overrides keys of DEMAND_REACTION. Returns (logs, cust_record, season): the first two as with
  run_loop(average=False) plus a 'day' column, and season with one row per day and station
  (demand used that day and the waiting shares it produced).
  """
  r = {**DEMAND_REACTION, **(reaction or {})}
  base_seed = parameters.get('seed')
  demand = dict(parameters.get('demand') or {name: 1.0 for name in STATIONS})
  all_logs, all_cust, season = [], [], []

  for day in range(1, days + 1):
    seed = None if base_seed is None else base_seed + day - 1
    sim = Simulator(Params(**{**parameters, 'seed': seed, 'demand': demand}))
    logs, _ = sim.run_vanoise(sim.wind_malfunction(), None, average= False, queuing_discipline= rule)
    shares = wait_shares(sim.cust_record, sim.parameters.time_max, r['short_wait'], r['long_wait'])
    for st in shares.index:
      season.append({'day': day, 'station': st, 'demand': demand[st], 'share_short': shares.loc[st, 'short'], 'share_long': shares.loc[st, 'long']})
    all_logs.append(logs.assign(day= day))
    all_cust.append(sim.cust_record.assign(day= day))
    demand = next_demand(demand, shares, **r)

  return pd.concat(all_logs, ignore_index=True), pd.concat(all_cust, ignore_index=True), pd.DataFrame(season)

def run_loop(simulations, parameters, columns_dict, rule = 'Time', average= True):

  main_df_logs = []
  main_df_cust_record = []
  base_seed = parameters.get('seed')

  for i in range(simulations):
    seed = None if base_seed is None else base_seed + i # Without a seed, each run gets fresh randomness
    sim = Simulator(Params(**{**parameters, 'seed': seed}))
    logs, cust_record= sim.run_vanoise(sim.wind_malfunction(), columns_dict, average= average, queuing_discipline= rule)
    main_df_logs.append(logs)
    main_df_cust_record.append(cust_record)

  main_df_logs = pd.concat(main_df_logs, ignore_index=True) # The lists hold DataFrames, so they must be concatenated, not passed to pd.DataFrame
  main_df_cust_record = pd.concat(main_df_cust_record, ignore_index=True)

  if average:
    main_df_logs = main_df_logs.fillna(value=0) # A missing event count means the event did not happen in that run
  else:
    main_df_logs = main_df_logs.fillna({'delayed': False, 'delay_source': 'none'}) # Keeps delayed boolean and delay_source text instead of turning them into 0

  return main_df_logs, main_df_cust_record


def plot_densities(df):
  from matplotlib import pyplot as plt # Imported here so that the Streamlit app does not need matplotlib

  columns = df.columns
  axes_nb = int(np.ceil(np.sqrt(columns.shape[0])))

  fig, axes = plt.subplots(axes_nb, axes_nb, figsize= (6, 6), layout= "constrained", squeeze= False) # squeeze=False keeps axes 2-D even with a single column

  for ax, col in zip(axes.flat, columns):
    data = df[col]
    if is_numeric_dtype(data) and not is_bool_dtype(data):
      ax.hist(data)
    else:
      data.value_counts().plot.bar(ax= ax)
    ax.set_title(col)

  for ax in axes.flat[len(columns):]: # Hide the empty subplots
    ax.set_visible(False)
  return fig

# ----------------------- TEST EXAMPLE --------------------------

if __name__ == "__main__":
  rule = 'Queue_max' # Queuing discipline: any of QUEUING_DISCIPLINES. The 'Queue_max_station...' rules use parameters['queue_station'], the '..._and_time' rules need parameters['max_wait']
  parameters = {'lamb':700, # Mean nb of arrivals per hour during off-peak hours
                'seats':200, #Capacity of the lift
                'mu':0.0834, #Fixed service duration
                'peak_lamb': 1500, # Peak-hour arrival rate per station
                'peak_hours': [(9.5, 10.5), (13, 14), (16, 17)], #Peak hours are designated based on pragmatic estimates
                'malfunction_args':{'alpha': 1 / 597, 'beta': 1 / 3}, #Wind 0.5% of the time, 3h per episode on average: calm spells last 597h on average
                'seed': 41}
  columns_dict = {'logs': {'to_count': 'event', 'to_average': ['l', 'l_queue', 'l_service']}, #This is more relevant under a Time-based queuing simulation
                  'cust_record':{'to_average': ['arrival_time', 'waiting_time_queue', 'waiting_time', 'service_time', 'service_ends']}} #Some measures such as the service time, end of service and arrival time are averaged for debugging purposes

  logs, cust_record = run_loop(1, parameters, columns_dict, rule, average= False)

  print(logs)
  print(cust_record)
  print(logs.loc[logs.station == 'la_Plagne'].shape[0])
  print(logs.loc[logs.station == 'les_Arcs'].shape[0])

  logs.to_csv(f'logs_{rule}.csv')
  cust_record.to_csv(f'cust_record_{rule}.csv')
