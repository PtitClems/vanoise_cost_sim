import bisect
import pandas as pd
import numpy as np
import seaborn as sns
from pandas.api.types import is_numeric_dtype, is_bool_dtype
from matplotlib import pyplot as plt
from typing import Dict, List, Optional, Tuple

QUEUING_DISCIPLINES = ['Time', 'Queue_max', 'Queue_max_and_time', 'Queue_max_station', 'Queue_max_station_and_time']
STATIONS = ['la_Plagne', 'les_Arcs']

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
                 queue_station: str = 'la_Plagne'): # Only used by the 'Queue_max_station...' disciplines: the station whose queue decides the departure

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

        if mu <= 0:
            raise ValueError(f"Service duration must be positive, got mu={mu}.")
        if lamb <= 0:
            raise ValueError(f"Arrival rate must be positive, got lamb={lamb}.")
        if peak_hours is not None and peak_lamb is None:
            raise ValueError("peak_hours was given without peak_lamb.")
        if max_wait is not None and max_wait <= 0:
            raise ValueError(f"max_wait must be positive, got max_wait={max_wait}.")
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

class Simulator:
    def __init__(self, params: Params, station_nb: int = 2):
      
        seeds = np.random.SeedSequence(params.seed).spawn(station_nb + 1)
        
        self.parameters = params
        self.station_nb = station_nb
        self.stations: List[Station] = [Station(params, np.random.default_rng(s)) for s in seeds[1:]] #Creates a list containing the stations. each station has its own independant generator for arrivals
        self.delayed: bool = False # Used to check whether the lift is delayed or not 
        self.logs: List[dict] = []  # Keep a log of all events to see what has happened for debugging
        self.cust_record: List[dict] = [] #Keep a record for each customer
        self.now = params.time_min -0.25 # Customers are expected to arrive 15 minutes before the beginning of the lift's service
        self.rng = np.random.default_rng(seeds[0]) # Creates a generator of random floats between 0 and 1 (practical for debugging, used throughout the code). This generator will be used for random malfunctions in particular
        
    def wind_malfunction(self): #Wind malfunction function. Other malfunction sources can be added by merging their dataframes with this one before calling run_vanoise

      if not self.parameters.malfunction_args: # No wind parameters given: the whole day is calm
        return pd.DataFrame([{'time': self.parameters.time_min, 'delay': 'calm', 'delayed': False}])

      alpha = self.parameters.malfunction_args['alpha']
      beta = self.parameters.malfunction_args['beta']
      t_0 = self.parameters.time_min
      time_max = self.parameters.time_max
      weather_now = 'windy' if self.rng.random() < alpha / (alpha + beta) else 'calm' # Start in the long-run weather state instead of always calm: P(windy) = alpha / (alpha + beta)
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
      self.logs.append({
        'time': wind.loc[wind.time <= service_start].time.iloc[-1],
        'event': 'Delay',
        'l': la_Plagne.l + les_Arcs.l,
        'l_queue': la_Plagne.l_queue + les_Arcs.l_queue,
        'l_service': la_Plagne.l_service + les_Arcs.l_service,
        'delayed': True,
        'delay_source': 'windy'
      })
    
    def run_vanoise(self, malfunction_df, columns_dict, average = True, queuing_discipline = 'Time'): #Case studied here, where there are 2 stations and 2 lifts going back and forth, leaving and arriving at the same time (same service starting and end time for both lifts)
      
        if self.parameters.n != 1:
          raise ValueError(f"The Vanoise Express simulation has exactly 1 lift per station, got n={self.parameters.n}. \nA multiple lift simulation has not been coded yet. In the case of the Vanoise, please note that both lifts are fully dependent, sharing the same arrival and departure times.")
        if self.station_nb != 2:
          raise ValueError(f"The Vanoise Express simulation has exactly 2 stations, got station_nb={self.station_nb}. \nA multiple station simulation has not been coded yet")
        
        wind = malfunction_df # Only wind exists for now. Filter on malfunction_df.delay here once other delay sources are merged in
        la_Plagne = self.stations[0]
        les_Arcs = self.stations[1]
      
      # Time-based queuing dicsipline ---------------------------------------------
        if queuing_discipline == 'Time':
          service_start = self.parameters.time_min

          while service_start < self.parameters.time_max:
            
            for station in (la_Plagne, les_Arcs):
              while station.now < service_start:
                station.run_arrival_custom()
            self.now = max(la_Plagne.now, les_Arcs.now)
            
            if wind.loc[wind.time <= service_start].delayed.iloc[-1]:
              self.wind_malfunction_record(wind, service_start, la_Plagne, les_Arcs)
              service_start = wind.loc[wind.time > service_start].time.iloc[0] 
            
            #Possibility to add other sources of delay here, with the addition of a 'elif' statement and a new df as a slice of the malfunction_df
            
            else:
              self.delayed = False
              for station in (la_Plagne, les_Arcs):
                station.new_service(service_start)
              la_Plagne.total_entry += les_Arcs.end_service(service_start)
              les_Arcs.total_entry += la_Plagne.end_service(service_start)
              service_start += self.parameters.mu

      # Queue length-based queuing dicsipline  --------------------------------------
        elif queuing_discipline[:5] == 'Queue':
          min_service_start = self.parameters.time_min
          time_max = self.parameters.time_max
          seats = self.parameters.seats

          while min_service_start < time_max: # Same closing rule as the Time discipline: no departure at or after time_max

            # The '..._and_time' variants also leave once max_wait hours have passed since the lift was first able to leave
            if queuing_discipline.endswith('_and_time'):
              if self.parameters.max_wait is None:
                raise ValueError(f"The '{queuing_discipline}' discipline requires max_wait to be set in Params.")
              deadline = min(time_max, min_service_start + self.parameters.max_wait)
            else:
              deadline = time_max

            match queuing_discipline:
              case 'Queue_max' | 'Queue_max_and_time': # Leave as soon as at least one of the two stations is full
                for station in (la_Plagne, les_Arcs):
                  while (station.now < deadline and station.l_queue < seats) or (station.now < min_service_start):
                    station.run_arrival_custom()
                self.now = service_start = min(la_Plagne.now, les_Arcs.now, deadline)
              case 'Queue_max_station' | 'Queue_max_station_and_time': # Leave as soon as the chosen station is full
                lead, other = (la_Plagne, les_Arcs) if self.parameters.queue_station == 'la_Plagne' else (les_Arcs, la_Plagne)
                while (lead.now < deadline and lead.l_queue < seats) or (lead.now < min_service_start):
                    lead.run_arrival_custom()
                self.now = service_start = min(lead.now, deadline)
                while other.now < service_start:
                    other.run_arrival_custom()
              case _:
                raise ValueError(f'Unknown queuing discipline: {queuing_discipline}. Available: {QUEUING_DISCIPLINES}')

            if service_start >= time_max: # The queue did not fill before closing: no more departures
              break

            if wind.loc[wind.time <= service_start].delayed.iloc[-1]:
              self.wind_malfunction_record(wind, service_start, la_Plagne, les_Arcs)
              min_service_start = min(wind.loc[wind.time > self.now].time.iloc[0], self.parameters.time_max +1)
            
            else:
              self.delayed = False
              for station in (la_Plagne, les_Arcs):
                station.new_service(service_start)
              la_Plagne.total_entry += les_Arcs.end_service(service_start)
              les_Arcs.total_entry += la_Plagne.end_service(service_start)
              service_start += self.parameters.mu
              min_service_start = service_start
        
        else:
          raise ValueError(f'Queuing discipline entered: {queuing_discipline} did not match the queuing disciplines proposed in the Vanoise Express simulation function. Queuing disciplines available: {QUEUING_DISCIPLINES}')
        
        logs = pd.DataFrame(self.logs).assign(station= 'all')
        la_Plagne_logs = pd.DataFrame(la_Plagne.logs).assign(station= 'la_Plagne')
        les_Arcs_logs = pd.DataFrame(les_Arcs.logs).assign(station= 'les_Arcs')
        la_Plagne_cust_record = pd.DataFrame(la_Plagne.cust_record).assign(station= 'la_Plagne')
        les_Arcs_cust_record = pd.DataFrame(les_Arcs.cust_record).assign(station= 'les_Arcs')
        self.logs = pd.concat([logs, la_Plagne_logs, les_Arcs_logs], ignore_index=True).sort_values(by='time').reset_index(drop=True)
        self.cust_record = pd.concat([la_Plagne_cust_record, les_Arcs_cust_record], ignore_index=True).sort_values(by='arrival_time').reset_index(drop=True)
        
        cust_serviced_total = la_Plagne.cust_serviced_total + les_Arcs.cust_serviced_total
        unserved_customers = (self.cust_record.service_ends == 0).sum()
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
    def __init__(self, params: Params, rng: np.random.Generator):
        self.parameters = params
        self.l = 0  # Current number of users in the system
        self.l_service = 0  # Current number of serviced users
        self.l_queue = 0  # Current number of waiting users
        self.logs: List[dict] = []  # Keep a log of all events to see what has happened for debugging
        self.cust_record: List[dict] = [] #Keep a record for each customer
        self.cust_total = 0
        self.cust_serviced_total = 0
        self.now = params.time_min -0.25
        self.last_arrival_time = self.now
        self.rng = rng # Uses the generator created by the simulator 
        self.first_last_customer = 0
        self.cutoff = 0
        self.total_entry = 0 # Total number of arrivals for the station, used to check, in the case of nb_stations > 2, how many customers specifically arrived at this station
    
    def run_arrival(self):
      
        lamb = self.parameters.lamb
        if self.parameters.peak_hours is not None and self.parameters.peak_lamb is not None: # Check if peak hour parameters have been indicated 
            for (start, end) in self.parameters.peak_hours: # Take the range of peak hours and check whether the current time falls during the peak hours. If so, then the value of lambda is change to that of peak_hours 
                if start <= self.now < end: 
                    lamb = self.parameters.peak_lamb
                    break
                
        self.now = self.rng.exponential(1.0/ lamb) + self.now
        
        return self.now # Return the arrival time of the next customer under a Poisson Law

    def run_arrival_custom(self):
      
        self.l_queue += 1 # Add one customer to the queue (idx is not defined here; the off-by-one is corrected in the Service_start log, see new_service)
        self.l = self.l_queue + self.l_service #Total number of customers in the system is updated to the sum of customers in the queue and in the lift
        
        cust = Customer(arrival_time = self.run_arrival())
        self.cust_total += 1
        self.last_arrival_time = cust.arrival_time
        
        self.logs.append({
            'time': self.now,
            'event': 'Arrival',
            'l': self.l,
            'l_queue': self.l_queue,
            'l_service': self.l_service,
        })
        
        self.cust_record.append({
            'arrival_time': cust.arrival_time,
            'waiting_time_queue': cust.waiting_time_queue,
            'service_time': cust.service_time,
            'service_ends': cust.service_end
        })

    def new_service(self, service_time): # Add a Log of the service time 

        idx = bisect.bisect_right(self.cust_record, service_time, lo= self.first_last_customer, key= lambda d: d['arrival_time'])
        self.cutoff = min(self.first_last_customer + self.parameters.seats, idx)
        self.l_service = self.cutoff - self.first_last_customer # Total serviced customers is the lowest between the capacity of the lift and the total number of customers in the queue
        self.l_queue -= self.l_service # Queue is updated 
        self.l = self.l_service + self.l_queue

        for ind in range(self.first_last_customer, self.cutoff):
          self.cust_record[ind]['service_time'] = service_time
          self.cust_record[ind]['waiting_time_queue'] = service_time - self.cust_record[ind]['arrival_time']

        present_queue = idx - self.cutoff # Customers actually at the station at service_time. self.l_queue can also include the last generated customer, whose arrival is after service_time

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

        for ind in range(self.first_last_customer, self.cutoff):
          self.cust_record[ind]['service_ends'] = self.cust_record[ind]['service_time'] + self.parameters.mu
          self.cust_record[ind]['waiting_time'] = self.cust_record[ind]['waiting_time_queue'] + self.parameters.mu # Includes the trip: this is time in system (W), not queue waiting time (Wq)
        
        self.logs.append({
            'time': service_time + self.parameters.mu,
            'event': 'Service_end',
            'l': self.l,
            'l_queue': self.l_queue,
            'l_service': self.l_service,
            'delayed': False,
            'delay_source': None
        })

        arrivals = self.l_service
        self.first_last_customer = self.cutoff
        self.cust_serviced_total += arrivals
        self.l -= arrivals
        self.l_service= 0
        
        return arrivals
    
# --------------------- END OF CLASS DEFINITIONS ---------------------------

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
                'peak_lamb': 1500, #The time-weighted average of peak lambda and normal lambda is 1000 (factual arrival rate)
                'peak_hours': [(9.5, 10.5), (13, 14), (16, 17)], #Peak hours are designated based on pragmatic estimates
                'malfunction_args':{'alpha': 0.1, 'beta': 0.8883}, #Mean calm and windy weather rates if weather is calm/windy respectively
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

  
# ----------------------- VISUALS --------------------------

