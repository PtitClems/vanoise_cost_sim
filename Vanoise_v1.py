import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from typing import Dict, List, Optional

class Params:
    def __init__(self,
                 lamb: float,  # average arrival rate/hour
                 seats: int,  # capacity of the lift 
                 mu: float = 0.0,  # service duration per lift/hour
                 time_max: float = 17.0,
                 time_min: float = 9.0,
                 peak_hours: Optional[List[int]] = None,
                 peak_lamb: float = 0.0,
                 malfunction_args: Optional[Dict[str, float]] = {},
                 seed: Optional[int] = None):

        self.lamb = lamb
        self.seats = seats
        self.mu = mu
        self.time_max = time_max
        self.time_min = time_min
        self.peak_hours = peak_hours
        self.peak_lamb = peak_lamb 
        self.malfunction_args = malfunction_args
        self.seed = seed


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
    def __init__(self, params: Params):
        self.parameters = params
        self.l = 0  # Current number of users in the system
        self.l_service = 0  # Current number of serviced users
        self.l_queue = 0  # Current number of waiting users
        self.delayed: bool = False # Used to check whether the lift is delayed or not 
        self.logs: List[dict] = []  # Keep a log of all events to see what has happened for debugging
        self.cust_record: List[dict] = [] #Keep a record for each customer
        self.cust_total = 0
        self.cust_serviced_total = 0
        self.now = params.time_min -0.25
        self.last_arrival_time = self.now
        self.rng = np.random.default_rng(params.seed) # Creates a generator of random floats between 0 and 1 (practical for debugging, used throughout the code)
        self.first_last_customer = 0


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
      
        self.l_queue += 1 # Add one customer to the queue 
        self.l_service = self.logs[-1]['l_service'] if self.cust_total > 0 else 0 # Checks whether the first customer has arrived or not. If no customer has arrived yet, the queue is at 0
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
            'delayed': True if self.delayed else False,
            'delay_source': self.delayed if self.delayed else None
        })
        
        self.cust_record.append({
            'arrival_time': cust.arrival_time,
            'waiting_time_queue': cust.waiting_time_queue,
            'service_time': cust.service_time,
            'service_ends': cust.service_end
        })

    def new_service(self, service_time): # Add a Log of the service time 
      
        print('Service start at time ', service_time)

        x = 1 if self.cust_record[-1]['arrival_time'] > service_time else 0
        cutoff = min(self.first_last_customer + self.parameters.seats, len(self.cust_record) - x)
        self.l_service = min(self.l_queue - x, self.parameters.seats) # Total serviced customers is the lowest between the capacity of the lift and the total number of customers in the queue
        self.l_queue -= self.l_service # Queue is updated 
        self.l = self.l_service + self.l_queue

        for ind in range(self.first_last_customer, cutoff):
          self.cust_record[ind]['service_time'] = service_time
          self.cust_record[ind]['waiting_time_queue'] = service_time - self.cust_record[ind]['arrival_time']

        self.logs.append({
            'time': service_time,
            'event': 'Service_start',
            'l': self.l,
            'l_queue': self.l_queue,
            'l_service': self.l_service,
            'delayed': False,
            'delay_source': None
            }) 

    def end_service(self, service_time): # Add a log of service end 

        print('Service end at time ', service_time + self.parameters.mu)
        x = 1 if self.cust_record[-1]['arrival_time'] > service_time else 0
        cutoff = min(self.first_last_customer + self.parameters.seats, len(self.cust_record) - x)

        for ind in range(self.first_last_customer, cutoff):
          self.cust_record[ind]['service_ends'] = self.cust_record[ind]['service_time'] + self.parameters.mu
          self.cust_record[ind]['waiting_time'] = self.cust_record[ind]['waiting_time_queue'] + self.parameters.mu
        
        self.logs.append({
            'time': service_time + self.parameters.mu,
            'event': 'Service_end',
            'l': self.l,
            'l_queue': self.l_queue,
            'l_service': self.l_service,
            'delayed': False,
            'delay_source': None
        })

        self.first_last_customer = cutoff
        self.cust_serviced_total += self.l_service
        self.l -= self.l_service
        self.l_service= 0
        
    def wind_malfunction(self): #Wind malfucntion function can be complemented by other malfunction functions with the addition of a merge before the call of run_all
      
      alpha = self.parameters.malfunction_args['alpha']
      beta = self.parameters.malfunction_args['beta']
      t_0 = self.parameters.time_min
      time_max = self.parameters.time_max
      weather_now = 'calm'
      weather_rows = [{'time': t_0,
                      'delay': weather_now,
                      'delayed': False}]

      while t_0 <= time_max:
        t_1 = t_0 + self.rng.exponential(1.0/ alpha) if weather_now == 'calm' else t_0 + self.rng.exponential(1.0/ beta)
        t_0 = t_1
        weather_now = 'windy' if weather_now == 'calm' else 'calm'
        weather_rows.append({'time': t_1,
                            'delay': weather_now,
                            'delayed': False if weather_now == 'calm' else True})
      
      df_weather = pd.DataFrame(weather_rows)
      
      return df_weather
    
    def run_all(self, malfunction_df, columns_dict, average = True, queuing_discipline = 'Time'):
      
        wind = malfunction_df.loc[(malfunction_df.delay == 'windy') | (malfunction_df.delay == 'calm')]
      
      # Time-based queuing dicsipline ---------------------------------------------
        if queuing_discipline == 'Time':
          print('Running Simulation...\nTime-based queuing discipline')
          service_start = self.parameters.time_min
          self.run_arrival_custom()

          while service_start < self.parameters.time_max:
            
            while self.last_arrival_time < service_start:
              self.run_arrival_custom()
            
            if wind.loc[wind.time <= self.now].delayed.iloc[-1]:
              print('Lift delayed due to windy weather at time ', self.now, 'next service will be at time ', wind.loc[wind.time > self.now].time.iloc[0])
              self.delayed = True
              self.logs.append({
                'time': wind.loc[wind.time <= self.now].time.iloc[-1],
                'event': 'Delay',
                'l': self.l,
                'l_queue': self.l_queue,
                'l_service': self.l_service,
                'delayed': True,
                'delay_source': 'windy'
              })
              service_start = wind.loc[wind.time > self.now].time.iloc[0] 
            
            #Possibility to add other sources of delay here, with the addition of a 'elif' statement and a new df as a slice of the malfunction_df
            
            else:
              self.delayed = False
              self.new_service(service_start)
              self.end_service(service_start)
              service_start += self.parameters.mu

      # Queue length-based queuing dicsipline  --------------------------------------
        elif queuing_discipline == 'Queue':
          print('Running Simulation...\nCapacity-based queuing discipline')
          min_service_start = self.parameters.time_min
          final_dispatch = False
          
          while (min_service_start < self.parameters.time_max) or (self.l_queue > 0 and not final_dispatch):

            while self.now < self.parameters.time_max and (self.l_queue < self.parameters.seats or self.now < min_service_start):
              self.run_arrival_custom()
              
            service_start = max(self.now, min_service_start)
            final_dispatch = True if service_start + self.parameters.mu > self.parameters.time_max else False 
            
            if wind.loc[wind.time <= self.now].delayed.iloc[-1]:
              print('Lift delayed due to windy weather at time ', self.now, 'next service will be at time ', wind.loc[wind.time > self.now].time.iloc[0])
              self.delayed = True
              self.logs.append({
                'time': wind.loc[wind.time <= self.now].time.iloc[-1],
                'event': 'Delay',
                'l': self.l,
                'l_queue': self.l_queue,
                'l_service': self.l_service,
                'delayed': True,
                'delay_source': 'windy'
              })
              min_service_start = min(wind.loc[wind.time > self.now].time.iloc[0], self.parameters.time_max +1)
            
            else:
              self.delayed = False
              self.new_service(service_start)
              self.end_service(service_start)
              service_start += self.parameters.mu
              min_service_start = service_start
        
        logs = pd.DataFrame(self.logs)
        cust_record = pd.DataFrame(self.cust_record)
        unserved_customers = (cust_record.service_ends == 0).sum()
        cust_record = cust_record.loc[cust_record.service_ends > 0]
        
        if average:
          mean_logs = logs[columns_dict['logs']['to_average']].mean().to_frame().T.add_suffix('_mu')
          mean_cust_record = cust_record[columns_dict['cust_record']['to_average']].mean().to_frame().T.add_suffix('_mu')
          
          count_logs = logs[columns_dict['logs']['to_count']].value_counts().to_frame().T.add_suffix('_count').reset_index(drop=True)
          
          logs = mean_logs.join(count_logs)
          cust_record = mean_cust_record
          
          cust_record['cust_served_count'] = self.cust_serviced_total
          cust_record['unserved_customers_count'] = unserved_customers
          cust_record['cust_arrived_count'] = self.cust_total
            
        return logs, cust_record
    
# --------------------- END OF CLASS DEFINITIONS ---------------------------

def run_loop(simulations, parameters, columns_dict, rule = 'Time', average= True):
  
  main_df_logs = pd.DataFrame()
  main_df_cust_record = pd.DataFrame()
  
  if average:
    for i in range(simulations):
      sim = Simulator(Params(**{**parameters, 'seed': parameters['seed'] + i}))
      logs, cust_record= sim.run_all(sim.wind_malfunction(), columns_dict, average= True, queuing_discipline= rule)
      main_df_logs = pd.concat([main_df_logs, logs], ignore_index=True)
      main_df_cust_record = pd.concat([main_df_cust_record, cust_record], ignore_index=True)

    return main_df_logs.fillna(value=0), main_df_cust_record
  
  else:
    for i in range(simulations):
      sim = Simulator(Params(**{**parameters, 'seed': parameters['seed'] + i}))
      logs, cust_record = sim.run_all(sim.wind_malfunction(), columns_dict, average= False, queuing_discipline= rule)
      main_df_logs = pd.concat([main_df_logs, logs], ignore_index=True)
      main_df_cust_record = pd.concat([main_df_cust_record, cust_record], ignore_index=True)
      
    return main_df_logs.fillna(value=0), main_df_cust_record


def plot_densities(df, numerical):

  columns = df.columns
  axes_nb = int(np.ceil(np.sqrt(columns.shape[0])))
  
  fig, axes = plt.subplots(axes_nb, axes_nb, figsize= (6, 6), layout= "constrained")
  i = 0
  j = 0
  
  for k in range(columns.shape[0]):
    if i == axes_nb:
      i= 0
      j= j+1
    axes[i, j].hist(df.iloc[:, k]) if numerical else df.iloc[:,k].plot.bar(ax= axes[i,j])
    axes[i, j].set_title(columns[k])
    i += 1
  return fig

# ----------------------- TEST EXAMPLE -------------------------- 

if __name__ == "__main__":
  parameters = {'lamb':700, # Mean nb of arrivals per hour during off-peak hours
                'seats':200,
                'mu':0.0834,
                'peak_lamb': 1500, #The time-weighted average of peak lambda and normal lambda is 1000 (factual arrival rate)
                'peak_hours': [(9.5, 10.5), (13, 14), (16, 17)], #Peak hours are designated based on pragmatic estimates
                'malfunction_args':{'alpha': 0.1667, 'beta': 0.8883}, #Mean calm and windy weather rates if weather is calm/windy respectively
                'seed': 41}
  columns_dict = {'logs': {'to_count': 'event', 'to_average': ['l', 'l_queue', 'l_service']}, #This is more relevant under a Time-based queuing simulation
                  'cust_record':{'to_average': ['arrival_time', 'waiting_time_queue', 'waiting_time', 'service_time', 'service_ends']}} #Some measures such as the service time, end of service and arrival time are averaged for debugging purposes

  logs, cust_record = run_loop(100, parameters, columns_dict, 'Time', average= True)

  print(logs)
  print(cust_record)

  logs.to_csv('logs.csv')
  cust_record.to_csv('cust_record.csv')

  plot_densities(logs, numerical= True)
  plot_densities(cust_record, numerical= True)
  plt.show()
