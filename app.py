"""Vanoise Express simulator - Streamlit app.

Run locally with:  streamlit run app.py
"""
from datetime import time, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from Vanoise import QUEUING_DISCIPLINES, STATIONS, Params, Simulator, daily_economics, next_demand, wait_shares

st.set_page_config(page_title="Vanoise Express simulator", page_icon="🚡", layout="wide")

# =============================================================================
# Text, standard values and colours
# =============================================================================

RULES = {
    'Time': {
        'name': 'Time',
        'how': 'The cabins follow a fixed timetable: they leave every trip duration (every 5 minutes as standard), full or not.',
        'pros': 'Short, predictable waits.',
        'cons': 'Many half-empty trips, so the highest running cost.',
    },
    'Queue_max': {
        'name': 'Queue max',
        'how': 'The cabins wait until one of the two stations has a full cabin of skiers waiting, then both leave.',
        'pros': 'Fewer, fuller trips.',
        'cons': 'Long waits when few skiers are around.',
    },
    'Queue_max_and_time': {
        'name': 'Queue max + time limit',
        'how': 'Like Queue max, but the cabins leave anyway once the wait limit is reached.',
        'pros': 'Full trips at busy times, capped waits at quiet times.',
        'cons': 'More trips than Queue max when it is quiet.',
    },
    'Queue_max_station': {
        'name': 'Queue max (one station)',
        'how': 'The cabins wait until the chosen station has a full cabin of skiers waiting.',
        'pros': 'Matches the busiest station.',
        'cons': 'Skiers at the other station may wait longer.',
    },
    'Queue_max_station_and_time': {
        'name': 'Queue max (one station) + time limit',
        'how': 'Like Queue max (one station), but the cabins leave anyway once the wait limit is reached.',
        'pros': 'Follows the busiest station without very long waits.',
        'cons': 'Depends on choosing the right station.',
    },
}
STATION_LABELS = {'la_Plagne': 'La Plagne', 'les_Arcs': 'Les Arcs'}

# Widget values of the standard scenario (also the starting values of the custom one)
STANDARD = {
    'seats': 200, 'trip_min': 5.0, 'opening': (time(9, 0), time(17, 0)),
    'lamb': 700, 'peak_lamb': 1500, 'n_peaks': 3,
    'peak_0': (time(9, 30), time(10, 30)), 'peak_1': (time(13, 0), time(14, 0)),
    'peak_2': (time(16, 0), time(17, 0)), 'peak_3': (time(11, 0), time(12, 0)),
    'wind_share_pct': 0.5, 'wind_duration_h': 3.0,
    'fixed_cost': 20_000, 'cabin_trip_cost': 600, 'delay_cost': 1_000,
    'fare': 20.0,
    'react': True, 'short_wait_min': 2.0, 'long_wait_min': 10.0, 'up_pct': 0.1, 'down_pct': 0.2,
    'max_rise_pct': 0.5, 'max_fall_pct': 0.5, 'cap_pct': 5.0, 'floor_pct': 10.0,
    'n_runs': 30, 'seed': 41,
}
RULE_DEFAULTS = {'rules': list(QUEUING_DISCIPLINES), 'queue_station': 'la_Plagne', 'max_wait_min': 5.0, 'mode': 'Standard'}
MAX_PEAKS = 4

# Colours: pairs of neighbouring slots of a colour-blind-checked palette
STATION_SCALE = alt.Scale(domain=['La Plagne', 'Les Arcs'], range=['#257de0', '#f47230'])
CASH_FLOW_SCALE = alt.Scale(domain=['Cash inflow', 'Cash outflow', 'Profit'], range=['#6a4ce2', '#ec4647', '#8c8c8c'])
REV_COST_SCALE = alt.Scale(domain=['Revenue', 'Total cost'], range=['#6a4ce2', '#ec4647'])
NEUTRAL = '#9c9c9c'
BEST = '#008a17'
# Chart labels use the page's text colour (Altair does not follow Streamlit's light/dark theme for text marks)
TEXT = {'dark': '#e6e6e6', 'light': '#262626'}.get(getattr(st.context.theme, 'type', None), '#8c8c8c')
TEXT_ON_BAR = '#191919'
CLOCK_AXIS = alt.Axis(labelExpr="timeFormat(datetime(2000, 0, 1, floor(datum.value), round((datum.value % 1) * 60)), '%H:%M')")


def clock(hours: float) -> str:
    minutes = int(round(hours * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def hours(t: time) -> float:
    return t.hour + t.minute / 60


def euros(v: float) -> str:
    return "0 €" if abs(v) < 0.5 else f"{v:,.0f} €".replace('-', '−')


def wind_rates(share_pct: float, duration_h: float) -> dict:
    """Wind share of time and average episode length -> rates of the calm/windy switching process."""
    f = share_pct / 100
    return {'alpha': f / (duration_h * (1 - f)), 'beta': 1 / duration_h}


# =============================================================================
# Simulation (cached: the same settings never run twice)
# =============================================================================

def rule_params(params: dict, rule: str) -> dict:
    """Drop settings a rule does not use, so changing them does not re-run that rule."""
    p = dict(params)
    if 'station' not in rule:
        p['queue_station'] = 'la_Plagne'
    if not rule.endswith('_and_time'):
        p['max_wait'] = None
    return p


@st.cache_data(show_spinner=False, max_entries=256)
def simulate(params: dict, rule: str, n_runs: int, seed: int, reaction: tuple | None = None) -> dict:
    """Run a season of n_runs consecutive days and return per-day results and small, pre-aggregated chart data.

    reaction: None (every day uses the rates set on day 1) or the items of the next_demand settings, used to set
    each day's arrival rate from the previous day's waiting times."""
    r = dict(reaction) if reaction else None
    short_wait, long_wait = (r['short_wait'], r['long_wait']) if r else (2 / 60, 10 / 60)
    demand = {s: 1.0 for s in STATIONS}
    demand_rows = []
    time_min, time_max, seats = params['time_min'], params['time_max'], params['seats']
    # Queue sampling times: every minute, offset by 30 s so samples never fall exactly on a departure (avoids a saw-tooth artefact)
    grid = np.arange(time_min - 0.25 + 0.5 / 60, time_max, 1 / 60)

    run_rows, station_rows, dep_rows, wind_rows = [], [], [], []
    waits = {s: [] for s in STATIONS}
    wait_by_hour, queue_days, fills, flows = [], [], [], []

    for i in range(n_runs):
        day = i + 1
        sim = Simulator(Params(**params, seed=seed + i, demand=demand))
        wind = sim.wind_malfunction()
        sim.run_vanoise(wind, None, average=False, queuing_discipline=rule)
        logs, cust = sim.logs, sim.cust_record
        cust = cust.loc[cust.arrival_time <= time_max]  # Skiers generated after closing are not part of the day
        served = cust.loc[cust.service_ends > 0]
        departures = logs.loc[logs.event == 'Service_start']
        wait_min = served.waiting_time_queue * 60

        # Wind periods during opening hours
        w_end = wind.time.shift(-1).fillna(time_max).clip(time_min, time_max)
        w_start = wind.time.clip(time_min, time_max)
        windy = wind.delayed.astype(bool) & (w_end > w_start)
        for a, b in zip(w_start[windy], w_end[windy]):
            wind_rows.append({'Day': day, 'start': a, 'end': b})

        longest_queue = 0
        for s in STATIONS:
            s_cust = cust.loc[cust.station == s]
            s_served = served.loc[served.station == s]
            s_deps = departures.loc[departures.station == s]

            # Exact queue length: skiers arrived so far minus skiers who boarded so far
            arrivals = np.sort(s_cust.arrival_time.to_numpy())
            boardings = np.sort(s_served.service_time.to_numpy())
            queue = np.searchsorted(arrivals, grid, 'right') - np.searchsorted(boardings, grid, 'right')
            queue_days.append(pd.DataFrame({'Day': day, 'Station': STATION_LABELS[s], 'hour': grid, 'People waiting': queue}))
            if arrivals.size:
                longest_queue = max(longest_queue, int((np.arange(1, arrivals.size + 1) - np.searchsorted(boardings, arrivals, 'right')).max()))

            waits[s].append(s_served.waiting_time_queue.to_numpy() * 60)
            fills.append(pd.DataFrame({'Station': STATION_LABELS[s], 'fill': s_deps.l_service.to_numpy() / seats}))
            dep_rows.append(pd.DataFrame({'Day': day, 'Station': STATION_LABELS[s], 'hour': s_deps.time.to_numpy(), 'On board': s_deps.l_service.to_numpy()}))

            arrival_bin = np.floor(s_served.arrival_time * 4) / 4  # 15-minute bins
            g = s_served.waiting_time_queue.groupby(arrival_bin).agg(['sum', 'count'])
            wait_by_hour.append(g.assign(Station=STATION_LABELS[s]).rename_axis('hour').reset_index())

            f = s_cust.groupby(np.floor(s_cust.arrival_time * 4) / 4).size().rename('n').reset_index()
            flows.append(f.rename(columns={'arrival_time': 'hour'}).assign(Station=STATION_LABELS[s]))

            station_rows.append({
                'Day': day, 'Station': STATION_LABELS[s],
                'Mean wait (min)': s_served.waiting_time_queue.mean() * 60,
                'Trips carried': len(s_served),
                'Average cabin fill': s_deps.l_service.mean() / seats,
            })

        run_rows.append({
            'Day': day,
            'Mean wait (min)': wait_min.mean(),
            '90th pct wait (min)': wait_min.quantile(0.9),
            'Share waiting over 15 min': (wait_min > 15).mean(),
            'Trips carried': len(served),
            'Never carried': int(cust.service_ends.eq(0).sum()),  # Still in the queue at closing: no fare
            'Departures': int((departures.station == 'la_Plagne').sum()),  # Both cabins leave together: count one station
            'Average cabin fill': departures.l_service.mean() / seats,
            'Wind stops': int((logs.event == 'Delay').sum()),
            'Wind downtime (min)': float((w_end[windy] - w_start[windy]).sum() * 60),
            'Longest queue': longest_queue,
            'Arrival rate (% of day 1)': 100 * np.mean(list(demand.values())),
        })

        # Today's waiting times set tomorrow's arrival rate
        shares = wait_shares(sim.cust_record, time_max, short_wait, long_wait)
        for s in STATIONS:
            demand_rows.append({'Day': day, 'Station': STATION_LABELS[s], 'Arrival rate (% of day 1)': 100 * demand[s],
                                'Short waits': shares.loc[s, 'short'], 'Long waits': shares.loc[s, 'long']})
        run_rows[-1]['Short waits'] = float(shares['short'].mean())  # Average of the two stations
        run_rows[-1]['Long waits'] = float(shares['long'].mean())
        if r:
            demand = next_demand(demand, shares, **r)

    # Waiting time distribution: share of carried skiers per 1-minute band
    all_waits = np.concatenate([np.concatenate(w) for w in waits.values()])
    top = max(1, int(np.ceil(np.percentile(all_waits, 99.5)))) if all_waits.size else 1
    bins = np.arange(0, top + 1, 1)
    hist = []
    for s, w in waits.items():
        w = np.concatenate(w)
        counts, _ = np.histogram(np.clip(w, 0, top - 1e-9), bins=bins)
        hist.append(pd.DataFrame({'Wait (min)': bins[:-1], 'Share': 100 * counts / max(1, w.size), 'Station': STATION_LABELS[s]}))
    hist = pd.concat(hist, ignore_index=True)
    hist['Band'] = hist['Wait (min)'].astype(int).astype(str) + '–' + (hist['Wait (min)'] + 1).astype(int).astype(str) + ' min'

    wbh = pd.concat(wait_by_hour).groupby(['Station', 'hour'], as_index=False)[['sum', 'count']].sum()
    wbh['Mean wait (min)'] = wbh['sum'] / wbh['count'] * 60

    qd = pd.concat(queue_days, ignore_index=True)
    qavg = qd.groupby(['Station', 'hour'], as_index=False)['People waiting'].mean()

    fl = pd.concat(flows).groupby(['Station', 'hour'], as_index=False).n.sum()
    fl['Skiers per hour'] = fl.n * 4 / n_runs
    fl = fl.loc[fl.hour < time_max]

    fill = pd.concat(fills)
    fill['bin'] = np.minimum(np.floor(fill.fill * 10) / 10, 0.9)  # 10% bands; a full cabin falls in 90–100%
    fill_hist = fill.groupby(['Station', 'bin']).size().rename('Departures per day').reset_index()
    fill_hist['Departures per day'] = fill_hist['Departures per day'] / n_runs
    fill_hist['Cabin fill'] = fill_hist['bin'].map(lambda b: f"{b:.0%}–{b + 0.1:.0%}")

    for df in (wbh, qavg, qd, fl):
        df['Time'] = df.hour.map(clock)

    return {
        'runs': pd.DataFrame(run_rows),
        'demand': pd.DataFrame(demand_rows),
        'stations': pd.DataFrame(station_rows),
        'wait_hist': hist,
        'wait_by_hour': wbh[['Station', 'hour', 'Time', 'Mean wait (min)']],
        'queue_avg': qavg,
        'queue_days': qd,
        'departures': pd.concat(dep_rows, ignore_index=True),
        'wind': pd.DataFrame(wind_rows, columns=['Day', 'start', 'end']),
        'flows': fl[['Station', 'hour', 'Time', 'Skiers per hour']],
        'fill_hist': fill_hist,
    }


def with_economics(runs: pd.DataFrame, economics: dict) -> pd.DataFrame:
    return runs.assign(**daily_economics(runs['Departures'], runs['Wind stops'], runs['Trips carried'], **economics))


# =============================================================================
# Charts
# =============================================================================

def bands_layer(df, x_title, label, color=NEUTRAL, opacity=0.14):
    """Shaded time periods (peak hours, wind). df has columns start, end."""
    if df is None or len(df) == 0:
        return None
    df = df.assign(Period=df.start.map(clock) + '–' + df.end.map(clock), What=label)
    return alt.Chart(df).mark_rect(color=color, opacity=opacity).encode(
        x=alt.X('start:Q', title=x_title, axis=CLOCK_AXIS), x2='end:Q',
        tooltip=[alt.Tooltip('What:N', title=''), alt.Tooltip('Period:N', title='When')])


def line_chart(df, x, y, x_title, y_title, color='Station', scale=STATION_SCALE, bands=(), hline=None,
               x_axis=CLOCK_AXIS, tooltip_x=alt.Tooltip('Time:N', title='Time'), interpolate='linear',
               points=False, y_format='.1f', height=320):
    """One line per series, with a hover crosshair and tooltip."""
    hover = alt.selection_point(fields=[x], nearest=True, on='pointerover', empty=False, clear='pointerout')
    enc = dict(
        x=alt.X(f'{x}:Q', title=x_title, axis=x_axis, scale=alt.Scale(nice=False, zero=False)),
        y=alt.Y(f'{y}:Q', title=y_title),
        color=alt.Color(f'{color}:N', scale=scale, legend=alt.Legend(orient='top', title=None)),
    )
    base = alt.Chart(df).encode(**enc)
    layers = [b for b in bands if b is not None]
    if hline is not None:
        value, label = hline
        ref = pd.DataFrame({'y': [value], 'label': [label]})
        layers.append(alt.Chart(ref).mark_rule(color=NEUTRAL, strokeDash=[4, 4]).encode(y=alt.Y('y:Q', title=y_title)))
        layers.append(alt.Chart(ref).mark_text(align='left', dx=4, dy=-6, color=NEUTRAL).encode(
            y='y:Q', x=alt.value(0), text='label:N'))
    layers.append(base.mark_line(strokeWidth=2, interpolate=interpolate,
                                 point=alt.OverlayMarkDef(filled=True, size=28) if points else False))
    layers.append(alt.Chart(df).mark_rule(color=NEUTRAL, strokeWidth=1).encode(x=f'{x}:Q').transform_filter(hover))
    layers.append(base.mark_point(size=80, filled=True).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[tooltip_x, alt.Tooltip(f'{color}:N', title=''), alt.Tooltip(f'{y}:Q', title=y_title, format=y_format)],
    ).add_params(hover))
    return alt.layer(*layers).properties(height=height)


def grouped_bars(df, x, y, x_title, y_title, y_format):
    return alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(f'{x}:N', title=x_title, sort=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('Station:N', scale=alt.Scale(paddingInner=0.08)),
        y=alt.Y(f'{y}:Q', title=y_title),
        color=alt.Color('Station:N', scale=STATION_SCALE, legend=alt.Legend(orient='top', title=None)),
        tooltip=[alt.Tooltip(f'{x}:N', title=x_title), alt.Tooltip('Station:N', title=''), alt.Tooltip(f'{y}:Q', title=y_title, format=y_format)],
    ).properties(height=320)


def compare_bars(comp, value, title, fmt, best='max'):
    """Horizontal bars, one per rule; the best rule is highlighted in green."""
    best_value = comp[value].max() if best == 'max' else comp[value].min()
    df = comp[['Rule', value]].assign(Best=np.isclose(comp[value], best_value))
    base = alt.Chart(df).encode(
        y=alt.Y('Rule:N', sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f'{value}:Q', title=title),
        tooltip=[alt.Tooltip('Rule:N'), alt.Tooltip(f'{value}:Q', title=title, format=fmt)],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.condition('datum.Best', alt.value(BEST), alt.value(NEUTRAL)))
    # Positive values: label after the bar. Negative values: label inside the bar, so it never covers the rule names
    pos = base.transform_filter(f"datum['{value}'] >= 0").mark_text(align='left', dx=4, color=TEXT).encode(text=alt.Text(f'{value}:Q', format=fmt))
    neg = base.transform_filter(f"datum['{value}'] < 0").mark_text(align='left', dx=4, color=TEXT_ON_BAR).encode(text=alt.Text(f'{value}:Q', format=fmt))
    return (bars + pos + neg).properties(height=46 * len(df))


def tradeoff_chart(comp):
    # Rules with the same result share one point and one label (e.g. a time limit that is never reached)
    pts = (comp.assign(_w=comp['Mean wait (min)'].round(2), _p=comp.Profit.round(0))
           .groupby(['_w', '_p'], as_index=False, sort=False)
           .agg({'Rule': ' & '.join, 'Mean wait (min)': 'first', 'Profit': 'first', 'Trips carried': 'first'})
           .sort_values('Mean wait (min)').reset_index(drop=True))
    pts['Above'] = pts.index % 2 == 0  # Alternate labels above and below the points so neighbours do not collide
    base = alt.Chart(pts).encode(
        x=alt.X('Mean wait (min):Q', title='Mean wait in the queue (min)', scale=alt.Scale(zero=False, padding=90)),
        y=alt.Y('Profit:Q', title='Profit per day (€)', scale=alt.Scale(zero=False, padding=40)),
        tooltip=[alt.Tooltip('Rule:N', title='Rule(s)'), alt.Tooltip('Mean wait (min):Q', format='.1f'),
                 alt.Tooltip('Profit:Q', format=',.0f', title='Profit (€)'), alt.Tooltip('Trips carried:Q', format=',.0f')],
    )
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=NEUTRAL, strokeDash=[4, 4]).encode(y='y:Q')
    above = base.transform_filter('datum.Above').mark_text(dy=-16, fontSize=12, color=TEXT).encode(text='Rule:N')
    below = base.transform_filter('!datum.Above').mark_text(dy=20, fontSize=12, color=TEXT).encode(text='Rule:N')
    return (zero + base.mark_point(size=140, filled=True, color='#6a4ce2', opacity=1) + above + below).properties(height=360)


def revenue_cost_bars(comp):
    df = comp.melt(id_vars='Rule', value_vars=['Revenue', 'Total cost'], var_name='Kind', value_name='Amount')
    base = alt.Chart(df).encode(
        y=alt.Y('Rule:N', sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset('Kind:N', scale=alt.Scale(paddingInner=0.1)),
        x=alt.X('Amount:Q', title='€ per day'),
        tooltip=['Rule:N', alt.Tooltip('Kind:N', title=''), alt.Tooltip('Amount:Q', format=',.0f', title='€ per day')],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color('Kind:N', scale=REV_COST_SCALE, legend=alt.Legend(orient='top', title=None)))
    labels = base.mark_text(align='left', dx=4, fontSize=11, color=TEXT).encode(text=alt.Text('Amount:Q', format=',.0f'))
    return (bars + labels).properties(height=70 * len(comp))


def waterfall(e: dict):
    """Average day: revenue, then each cost, then profit."""
    steps = [('Revenue', e['Revenue'], 'Cash inflow'), ('Fixed cost', -e['Fixed cost'], 'Cash outflow'),
             ('Cabin trips', -e['Cabin trip cost'], 'Cash outflow'), ('Wind delays', -e['Delay cost'], 'Cash outflow')]
    rows, level = [], 0.0
    for name, delta, kind in steps:
        rows.append({'Step': name, 'start': level, 'end': level + delta, 'Amount': delta, 'Kind': kind})
        level += delta
    rows.append({'Step': 'Profit', 'start': 0.0, 'end': level, 'Amount': level, 'Kind': 'Profit'})
    df = pd.DataFrame(rows)
    df['Label'] = [('+' if a > 0 and s != 'Profit' else '') + euros(a) for a, s in zip(df.Amount, df.Step)]
    df['top'] = df[['start', 'end']].max(axis=1)
    base = alt.Chart(df).encode(x=alt.X('Step:N', sort=None, title=None, axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(cornerRadius=4, size=48).encode(
        y=alt.Y('start:Q', title='€ per day'), y2='end:Q',
        color=alt.Color('Kind:N', scale=CASH_FLOW_SCALE, legend=alt.Legend(orient='top', title=None)),
        tooltip=['Step:N', alt.Tooltip('Label:N', title='Amount')])
    labels = base.mark_text(dy=-8, color=TEXT).encode(y='top:Q', text='Label:N')
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=NEUTRAL).encode(y='y:Q')
    return (zero + bars + labels).properties(height=340)


def profit_histogram(runs):
    """Number of days per profit band (bins computed here so the bars and the break-even line share one scale)."""
    values = runs.Profit.to_numpy()
    counts, edges = np.histogram(values, bins=int(min(20, max(4, len(values) // 2))))
    gap = (edges[1] - edges[0]) * 0.04
    df = pd.DataFrame({'start': edges[:-1] + gap, 'end': edges[1:] - gap, 'Days': counts, 'base': 0,
                       'Profit band': [f"{euros(a)} to {euros(b)}" for a, b in zip(edges[:-1], edges[1:])]})
    bars = alt.Chart(df).mark_bar(color='#6a4ce2', cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X('start:Q', title='Profit of the day (€)', scale=alt.Scale(zero=False)), x2='end:Q',
        y=alt.Y('Days:Q', title='Number of days', axis=alt.Axis(tickMinStep=1)), y2='base:Q',  # y2 makes these vertical bars
        tooltip=['Profit band:N', 'Days:Q'])
    layers = [bars]
    if edges[0] <= 0 <= edges[-1]:  # Show break-even only when it falls inside the range of daily profits
        layers.append(alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=NEUTRAL, strokeDash=[4, 4]).encode(x='x:Q'))
    return alt.layer(*layers).properties(height=300)


# =============================================================================
# Widget state: keep custom values when switching between Standard and Custom
# =============================================================================

for k, v in {**STANDARD, **RULE_DEFAULTS}.items():
    if k not in st.session_state:
        st.session_state[k] = v
    st.session_state[k] = st.session_state[k]  # Keeps the value even while its widget is hidden


def reset_custom():
    for k, v in STANDARD.items():
        st.session_state[k] = v


# =============================================================================
# Page: introduction
# =============================================================================

st.title("🚡 Vanoise Express simulator")
st.markdown(
    "The **Vanoise Express** links **La Plagne** and **Les Arcs** with two cabins that cross at the same time, one from each side. "
    "This app simulates whole ski days to compare **departure rules** on the three things that matter: "
    "**profit**, **time skiers wait** and **skiers carried**.")
st.markdown("**How to use it:** ① pick the departure rules to compare, ② keep the standard scenario or set your own, ③ press **Run simulation**.")

with st.expander("How the simulation works"):
    st.markdown(
        "- **Skiers arrive at random** at each station, at a steady average rate that rises during peak hours.\n"
        "- **Both cabins always leave together**, one from each station. The *departure rule* decides when.\n"
        "- **Who boards is drawn at random** among the skiers waiting when a cabin leaves. Each skier makes one crossing.\n"
        "- **Wind stops the lift.** While it is windy no cabin leaves, and queues build up.\n"
        "- **Revenue and costs:** each skier carried pays a fare. The lift costs a fixed amount per day, plus a cost for each cabin trip and for each wind stop. "
        "Skiers still waiting when the lift closes pay nothing.\n"
        "- **Skiers react to waiting.** The days form a season: the more skiers boarded quickly yesterday, the more come today, "
        "and the more waited long, the fewer come. The change is small, limited per day and limited in total.\n"
        "- **Results are averages** over the days of the season. Every rule faces the same random draws and the same weather, "
        "so the differences come from the rule and from how skiers react to it.")

# =============================================================================
# Step 1: departure rules
# =============================================================================

st.header("① Departure rules")
st.caption("Pick one rule to study it, or several to compare them side by side.")
rules_picked = st.pills("Rules to simulate", QUEUING_DISCIPLINES, selection_mode='multi', key='rules',
                        format_func=lambda r: RULES[r]['name'], label_visibility='collapsed')

cards = st.columns(len(QUEUING_DISCIPLINES))
for col, r in zip(cards, QUEUING_DISCIPLINES):
    with col.container(border=True, height='stretch'):
        st.markdown(f"**{RULES[r]['name']}**" + ("  ✅" if r in rules_picked else ""))
        st.caption(RULES[r]['how'])
        st.markdown(f"<small>👍 {RULES[r]['pros']}<br>👎 {RULES[r]['cons']}</small>", unsafe_allow_html=True)

needs_station = any('station' in r for r in rules_picked)
needs_limit = any(r.endswith('_and_time') for r in rules_picked)
if needs_station or needs_limit:
    c1, c2 = st.columns(2)
    if needs_station:
        c1.radio("Station that decides departures", STATIONS, format_func=STATION_LABELS.get, horizontal=True, key='queue_station',
                 help="For the 'one station' rules: the cabins leave when this station has a full cabin of skiers waiting. Standard: La Plagne.")
    if needs_limit:
        c2.number_input("Wait limit (minutes)", min_value=0.5, max_value=240.0, step=0.5, key='max_wait_min',
                        help="For the '+ time limit' rules: the cabins leave after waiting this long, even if the queue is not full. Standard: 5 min, so that nobody waits more than one crossing plus 5 minutes.")

# =============================================================================
# Step 2: parameters
# =============================================================================

st.header("② Parameters")
mode = st.radio("Parameter set", ['Standard', 'Custom'], horizontal=True, key='mode', label_visibility='collapsed',
                captions=['The reference scenario, ready to run', 'Set every parameter yourself'])

if mode == 'Standard':
    s = STANDARD
    peaks_txt = ', '.join(f"{a:%H:%M}–{b:%H:%M}" for a, b in (s[f'peak_{i}'] for i in range(s['n_peaks'])))
    cols = st.columns(3)
    blocks = [
        ("🚡 Lift and opening hours", [
            f"Each cabin holds **{s['seats']} skiers**.",
            f"A crossing takes **{s['trip_min']:g} minutes**, so the cabins can leave at most every {s['trip_min']:g} minutes.",
            f"Open from **{s['opening'][0]:%H:%M} to {s['opening'][1]:%H:%M}**. Skiers start arriving 15 minutes before opening."]),
        ("⛷️ Skiers", [
            f"**{s['lamb']:,} skiers per hour** arrive at each station outside peak hours (Poisson arrivals).",
            f"**{s['peak_lamb']:,} per hour** during peak hours: {peaks_txt}."]),
        ("🌬️ Wind", [
            f"Wind stops the lift **{s['wind_share_pct']:g}% of the time**, for **{s['wind_duration_h']:g} hours** per episode on average.",
            "So most days have no wind at all, and a windy day is costly."]),
        ("💶 Revenue and costs", [
            f"Each skier carried pays **{s['fare']:g} €** for the crossing.",
            f"Running the lift costs **{euros(s['fixed_cost'])} per day**.",
            f"Each cabin trip costs **{euros(s['cabin_trip_cost'])}**, so a departure (one cabin from each station) costs {euros(2 * s['cabin_trip_cost'])}.",
            f"Each wind stop costs **{euros(s['delay_cost'])}**."]),
        ("🔁 Skier reaction", [
            f"Each day, the arrival rate at a station rises by **{s['up_pct']:g}%** for every 1% of yesterday's skiers who boarded within "
            f"**{s['short_wait_min']:g} min**, and falls by **{s['down_pct']:g}%** for every 1% who waited more than **{s['long_wait_min']:g} min**.",
            f"After adding the two, it moves by at most **+{s['max_rise_pct']:g}% / −{s['max_fall_pct']:g}% per day**, and stays between **−{s['floor_pct']:g}%** and **+{s['cap_pct']:g}%** of the day-1 rate "
            "(normal and peak rates alike)."]),
        ("🎲 Simulation", [
            f"A season of **{s['n_runs']} consecutive days** for each rule.",
            f"Random seed **{s['seed']}**: the same settings always give the same results."]),
    ]
    for i, (title, lines) in enumerate(blocks):
        with cols[i % 3].container(border=True):
            st.markdown(f"**{title}**")
            st.markdown("\n".join(f"- {line}" for line in lines))
else:
    st.caption("Change any value below. Each one has an explanation: hover the ⓘ icon. Your values are kept if you switch back to Standard.")
    st.button("↺ Reset to the standard values", on_click=reset_custom)
    t_lift, t_ski, t_react, t_wind, t_economics, t_sim = st.tabs(["🚡 Lift and hours", "⛷️ Skiers", "🔁 Skier reaction", "🌬️ Wind", "💶 Revenue and costs", "🎲 Simulation"])
    with t_lift:
        c1, c2 = st.columns(2)
        c1.number_input("Cabin capacity (skiers)", min_value=1, max_value=2000, step=10, key='seats',
                        help="How many skiers fit in one cabin.")
        c2.number_input("Crossing time (minutes)", min_value=0.5, max_value=60.0, step=0.5, key='trip_min',
                        help="Time for a cabin to cross and be ready to leave again. The cabins can never leave more often than this.")
        st.slider("Opening hours", min_value=time(6, 0), max_value=time(21, 0), step=timedelta(minutes=15), format="HH:mm", key='opening',
                  help="First and last possible departure. Skiers start arriving 15 minutes before opening.")
    with t_ski:
        st.caption("Skiers arrive at random at each station (Poisson arrivals): these are average rates per station.")
        c1, c2 = st.columns(2)
        c1.number_input("Skiers per hour, outside peak hours", min_value=1, max_value=20000, step=50, key='lamb',
                        help="Average number of skiers arriving at each station per hour.")
        c2.number_input("Skiers per hour, during peak hours", min_value=1, max_value=20000, step=50, key='peak_lamb',
                        help="Average arrival rate at each station during the peak periods below.")
        st.number_input("Number of peak periods", min_value=0, max_value=MAX_PEAKS, step=1, key='n_peaks')
        peak_cols = st.columns(MAX_PEAKS)
        for i in range(st.session_state['n_peaks']):
            peak_cols[i].slider(f"Peak period {i + 1}", min_value=time(6, 0), max_value=time(21, 0), step=timedelta(minutes=15),
                                format="HH:mm", key=f'peak_{i}')
    with t_react:
        st.toggle("Skiers react to yesterday's waiting times", key='react',
                  help="Off: every day of the season uses the arrival rates set on day 1.")
        c1, c2, c3 = st.columns(3)
        c1.number_input("Quick boarding: less than (minutes)", min_value=0.0, max_value=60.0, step=0.5, key='short_wait_min',
                        help="Skiers who board within this time make the next day's arrival rate rise.")
        c2.number_input("Long wait: more than (minutes)", min_value=0.0, max_value=240.0, step=1.0, key='long_wait_min',
                        help="Skiers who wait longer than this, including those still waiting at closing, make the next day's arrival rate fall.")
        c1.number_input("Rise per 1% of quick boardings (%)", min_value=0.0, max_value=10.0, step=0.05, format="%.2f", key='up_pct')
        c2.number_input("Fall per 1% of long waits (%)", min_value=0.0, max_value=10.0, step=0.05, format="%.2f", key='down_pct',
                        help="If 30% boarded quickly and 10% waited long, the rate changes by 30 × the rise value − 10 × this value.")
        c3.empty()
        c1.number_input("Largest rise in one day (%)", min_value=0.0, max_value=100.0, step=0.1, key='max_rise_pct',
                        help="Applied after adding up the rise and the fall: smooths the growth from one day to the next.")
        c2.number_input("Largest fall in one day (%)", min_value=0.0, max_value=100.0, step=0.1, key='max_fall_pct',
                        help="Applied after adding up the rise and the fall: e.g. −0.6% + 0.2% = −0.4%, which stays as it is under a 0.5% limit.")
        c1.number_input("Highest rate (% above day 1)", min_value=0.0, max_value=1000.0, step=1.0, key='cap_pct')
        c2.number_input("Lowest rate (% below day 1)", min_value=0.0, max_value=99.0, step=1.0, key='floor_pct')
    with t_wind:
        st.caption("While it is windy the lift is stopped: no cabin leaves, and the queues build up.")
        c1, c2 = st.columns(2)
        c1.number_input("Share of time with wind (%)", min_value=0.0, max_value=50.0, step=0.1, format="%.1f", key='wind_share_pct',
                        help="Long-run share of time the lift is stopped by wind. Set to 0 to switch wind off.")
        c2.number_input("Average length of a wind episode (hours)", min_value=0.1, max_value=24.0, step=0.5, key='wind_duration_h',
                        help="How long the lift stays stopped each time the wind picks up.")
        share, dur = st.session_state['wind_share_pct'], st.session_state['wind_duration_h']
        if share > 0:
            calm = dur * (100 - share) / share
            st.caption(f"So calm spells last about {calm:,.0f} hours on average: during an "
                       f"{hours(st.session_state['opening'][1]) - hours(st.session_state['opening'][0]):g}-hour day, "
                       f"the wind stops the lift on roughly {min(100, 100 * (share / 100 + (hours(st.session_state['opening'][1]) - hours(st.session_state['opening'][0])) / (calm + dur))):.1f}% of days.")
    with t_economics:
        c1, c2, c3 = st.columns(3)
        c1.number_input("Fixed cost per day (€)", min_value=0, max_value=10_000_000, step=500, key='fixed_cost',
                        help="Staff, maintenance, energy base load... paid every day whatever happens.")
        c2.number_input("Cost per cabin trip (€)", min_value=0, max_value=100_000, step=50, key='cabin_trip_cost',
                        help="Cost of one cabin crossing. Each departure sends one cabin from each station, so it costs twice this.")
        c3.number_input("Cost per wind stop (€)", min_value=0, max_value=1_000_000, step=100, key='delay_cost',
                        help="Cost of each stop caused by wind (restart checks, staff, refunds...).")
        c1.number_input("Fare per crossing (€)", min_value=0.0, max_value=1_000.0, step=1.0, key='fare',
                        help="What each skier carried pays for one crossing. Skiers still waiting at closing pay nothing.")
    with t_sim:
        c1, c2 = st.columns(2)
        c1.slider("Days in the season", min_value=1, max_value=300, key='n_runs',
                  help="Consecutive days: with skier reaction on, each day's arrival rate depends on the day before. "
                       "Longer seasons take longer (about 0.1 s per day and rule).")
        c2.number_input("Random seed", min_value=0, max_value=10**9, step=1, key='seed',
                        help="The same seed and settings always give the same results. Change it to see other random days.")

# =============================================================================
# Resolve settings and run
# =============================================================================

src = STANDARD if mode == 'Standard' else {k: st.session_state[k] for k in STANDARD}
open_h, close_h = hours(src['opening'][0]), hours(src['opening'][1])
peaks = [(hours(a), hours(b)) for a, b in (src[f'peak_{i}'] for i in range(src['n_peaks']))]

errors = []
if not rules_picked:
    errors.append("Pick at least one departure rule in step ①.")
if close_h <= open_h:
    errors.append("Closing time must be after opening time.")
errors += [f"Peak period {i + 1} must end after it starts." for i, (a, b) in enumerate(peaks) if b <= a]

params = {
    'lamb': float(src['lamb']), 'seats': int(src['seats']), 'mu': src['trip_min'] / 60,
    'time_min': open_h, 'time_max': close_h,
    'peak_hours': peaks or None, 'peak_lamb': float(src['peak_lamb']) if peaks else None,
    'malfunction_args': wind_rates(src['wind_share_pct'], src['wind_duration_h']) if src['wind_share_pct'] > 0 else None,
    'max_wait': st.session_state['max_wait_min'] / 60, 'queue_station': st.session_state['queue_station'],
}
economics = {
    'fixed_cost': float(src['fixed_cost']), 'cost_per_cabin_trip': float(src['cabin_trip_cost']), 'cost_per_delay': float(src['delay_cost']),
    'fare': float(src['fare']),
}
reaction = tuple(sorted({
    'short_wait': src['short_wait_min'] / 60, 'long_wait': src['long_wait_min'] / 60, 'up_per_pct': src['up_pct'], 'down_per_pct': src['down_pct'],  # % per % of skiers: shares are fractions, so 0.1 × 0.30 = +3%
    'max_daily_rise': src['max_rise_pct'] / 100, 'max_daily_fall': src['max_fall_pct'] / 100, 'cap': 1 + src['cap_pct'] / 100, 'floor': 1 - src['floor_pct'] / 100,
}.items())) if src['react'] else None
config = {'params': params, 'economics': economics, 'rules': [r for r in QUEUING_DISCIPLINES if r in rules_picked],
          'n_runs': int(src['n_runs']), 'seed': int(src['seed']), 'reaction': reaction}

st.header("③ Run")
n_sims = len(config['rules']) * config['n_runs']
st.caption(f"{len(config['rules'])} rule{'s' if len(config['rules']) != 1 else ''} × {config['n_runs']} days = {n_sims} simulated days "
           f"(about {max(1, round(n_sims * 0.1))} s the first time, instant if you run the same settings again).")
if st.button("▶ Run simulation", type='primary', disabled=bool(errors)):
    st.session_state['config'] = config
for e in errors:
    st.error(e)

if 'economics' not in st.session_state.get('config', {'economics': None}):
    del st.session_state['config']
if 'config' not in st.session_state:
    st.info("Results will appear here after you press **Run simulation**.")
    st.stop()

cfg = st.session_state['config']
if cfg != config:
    st.warning("The settings changed since the last run. The results below are for the previous settings: press **Run simulation** to update them.")

p, pm, n_runs = cfg['params'], cfg['economics'], cfg['n_runs']
results = {}
progress = st.progress(0.0, text="Simulating...")
for j, r in enumerate(cfg['rules']):
    progress.progress(j / len(cfg['rules']), text=f"Simulating {n_runs} days with the '{RULES[r]['name']}' rule...")
    res = simulate(rule_params(p, r), r, n_runs, cfg['seed'], cfg['reaction'])
    results[r] = {**res, 'runs': with_economics(res['runs'], pm)}
progress.empty()

# =============================================================================
# Results: comparison of the rules
# =============================================================================

st.divider()
st.header("Results")
st.caption(f"Averages over a season of {n_runs} day{'s' if n_runs > 1 else ''} per rule. Hover any chart for exact values.")

comp = pd.DataFrame([{
    'Rule': RULES[r]['name'], 'rule': r,
    **results[r]['runs'][['Profit', 'Revenue', 'Total cost', 'Mean wait (min)', '90th pct wait (min)', 'Share waiting over 15 min',
                          'Trips carried', 'Never carried', 'Departures', 'Average cabin fill']].mean().to_dict(),
    'Arrival rate at the end (% of day 1)': results[r]['runs']['Arrival rate (% of day 1)'].iloc[-1],
} for r in cfg['rules']])

if len(cfg['rules']) > 1:
    st.subheader("How the rules compare")
    best_profit = comp.loc[comp.Profit.idxmax()]
    best_wait = comp.loc[comp['Mean wait (min)'].idxmin()]
    best_trips = comp.loc[comp['Trips carried'].idxmax()]
    c1, c2, c3 = st.columns(3)
    c1.metric("💶 Most profitable", best_profit.Rule, f"{euros(best_profit.Profit)} per day", delta_color='off', delta_arrow='off', border=True)
    c2.metric("⏱️ Shortest wait", best_wait.Rule, f"{best_wait['Mean wait (min)']:.1f} min on average", delta_color='off', delta_arrow='off', border=True)
    c3.metric("⛷️ Most skiers carried", best_trips.Rule, f"{best_trips['Trips carried']:,.0f} trips per day", delta_color='off', delta_arrow='off', border=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Profit per day (€)**")
        st.altair_chart(compare_bars(comp, 'Profit', '€ per day', ',.0f', 'max'), width='stretch')
    with c2:
        st.markdown("**Mean wait in the queue (min)**")
        st.altair_chart(compare_bars(comp, 'Mean wait (min)', 'Minutes', '.1f', 'min'), width='stretch')
    with c3:
        st.markdown("**Trips carried per day**")
        st.altair_chart(compare_bars(comp, 'Trips carried', 'Trips', ',.0f', 'max'), width='stretch')
    st.caption("Green marks the best rule on each measure.")

    if cfg['reaction'] and n_runs > 1:
        st.markdown("**Arrival rate over the season (% of the day-1 rate, both stations)**")
        season = pd.concat([results[r]['runs'][['Day', 'Arrival rate (% of day 1)']].assign(Rule=RULES[r]['name']) for r in cfg['rules']])
        st.altair_chart(line_chart(season, 'Day', 'Arrival rate (% of day 1)', 'Day of the season', '% of day 1', color='Rule', scale=alt.Scale(),
                                   x_axis=alt.Axis(tickMinStep=1, format='d'), tooltip_x=alt.Tooltip('Day:Q'), y_format='.1f', height=300), width='stretch')
        st.caption("Rules that keep waits short attract more skiers, up to the cap; rules with long waits lose skiers.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**The trade-off: profit against waiting**")
        st.altair_chart(tradeoff_chart(comp), width='stretch')
        st.caption("Each point is a rule. Up means more profit, left means shorter waits: the best rules sit top left. The dashed line is break-even.")
    with c2:
        st.markdown("**Revenue and costs per day**")
        st.altair_chart(revenue_cost_bars(comp), width='stretch')
        st.caption("Revenue grows with the skiers carried. Costs grow mostly with the number of departures.")

    with st.expander("Comparison table"):
        st.dataframe(comp.drop(columns='rule'), hide_index=True, width='stretch', column_config={
            'Profit': st.column_config.NumberColumn("Profit (€/day)", format="%.0f"),
            'Revenue': st.column_config.NumberColumn("Revenue (€/day)", format="%.0f"),
            'Total cost': st.column_config.NumberColumn("Total cost (€/day)", format="%.0f"),
            'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
            '90th pct wait (min)': st.column_config.NumberColumn("90% wait less than (min)", format="%.1f"),
            'Share waiting over 15 min': st.column_config.NumberColumn("Waiting over 15 min", format="percent"),
            'Trips carried': st.column_config.NumberColumn(format="%.0f"),
            'Never carried': st.column_config.NumberColumn("Still waiting at closing", format="%.0f"),
            'Departures': st.column_config.NumberColumn(format="%.0f"),
            'Average cabin fill': st.column_config.NumberColumn(format="percent"),
            'Arrival rate at the end (% of day 1)': st.column_config.NumberColumn(format="%.1f"),
        })
        st.download_button("Download the comparison (CSV)", comp.drop(columns='rule').to_csv(index=False), file_name="vanoise_comparison.csv", mime="text/csv")

# =============================================================================
# Results: one rule in detail
# =============================================================================

st.subheader("One rule in detail")
if len(cfg['rules']) > 1:
    rule = st.selectbox("Rule to look at", cfg['rules'], format_func=lambda r: RULES[r]['name'])
else:
    rule = cfg['rules'][0]
res, runs = results[rule], results[rule]['runs']
settings = []
if 'station' in rule:
    settings.append(f"deciding station: {STATION_LABELS[p['queue_station']]}")
if rule.endswith('_and_time'):
    settings.append(f"wait limit: {p['max_wait'] * 60:g} min")
st.caption(f"**{RULES[rule]['name']}**: {RULES[rule]['how']}" + (f" ({', '.join(settings)})" if settings else ""))


def day_range(col, fmt):
    return f"Lowest and highest day: {fmt(runs[col].min())} to {fmt(runs[col].max())}." if len(runs) > 1 else None


m = runs.mean(numeric_only=True)
k = st.columns(4)
k[0].metric("💶 Profit per day", euros(m['Profit']), border=True,
            help=f"Revenue {euros(m['Revenue'])} minus costs {euros(m['Total cost'])}. " + (day_range('Profit', euros) or ''))
k[1].metric("⏱️ Mean wait in the queue", f"{m['Mean wait (min)']:.1f} min", border=True,
            help="Average time between reaching the station and boarding, over all trips. " + (day_range('Mean wait (min)', lambda v: f'{v:.1f} min') or ''))
k[2].metric("⛷️ Trips carried per day", f"{m['Trips carried']:,.0f}", border=True,
            help="Skiers who crossed, from both stations. Each one pays the fare. " + (day_range('Trips carried', lambda v: f'{v:,.0f}') or ''))
k[3].metric("⌛ Still waiting at closing", f"{m['Never carried']:,.0f}", border=True,
            help="Skiers in the queue when the lift closed: they never crossed and paid nothing.")
k = st.columns(4)
k[0].metric("Revenue per day", euros(m['Revenue']), border=True)
k[1].metric("Costs per day", euros(m['Total cost']), border=True,
            help=f"Fixed {euros(m['Fixed cost'])} + cabin trips {euros(m['Cabin trip cost'])} + wind {euros(m['Delay cost'])}.")
k[2].metric("Departures per day", f"{m['Departures']:,.0f}", border=True,
            help="Each departure sends one cabin from each station.")
k[3].metric("Average cabin fill", f"{m['Average cabin fill']:.0%}", border=True,
            help="How full the cabins are when they leave, over both stations.")

windy_days = runs.loc[runs['Wind downtime (min)'] > 0, 'Day'].tolist()
tabs = st.tabs(["💶 Profit", "⏱️ Waiting", "👥 Queues", "🎿 Arrivals", "📅 One day, departure by departure", "🏔️ Per station", "📄 Data"])

with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Cash flow on an average day**")
        st.altair_chart(waterfall({key: m[key] for key in ['Revenue', 'Fixed cost', 'Cabin trip cost', 'Delay cost']}), width='stretch')
        st.caption("Start from the revenue, take away each cost: what is left is the profit.")
    with c2:
        st.markdown("**Profit from one day to the next**")
        st.altair_chart(profit_histogram(runs), width='stretch')
        st.caption("Each bar counts the days with a profit in that band. The dashed line, when it is in range, is break-even. Windy days sit on the left.")
    break_even = m['Total cost'] / pm['fare'] if pm['fare'] > 0 else float('inf')
    c1, c2, c3 = st.columns(3)
    c1.metric("Skiers needed to break even", f"{break_even:,.0f}", f"{m['Trips carried'] - break_even:+,.0f} vs actual", border=True,
              help="Total cost per day ÷ fare. A positive difference means the rule is profitable.")
    c2.metric("Cost per trip carried", f"{m['Total cost'] / max(1, m['Trips carried']):.2f} €", border=True)
    c3.metric("Profit per departure", euros(m['Profit'] / max(1, m['Departures'])), border=True,
              help=f"{m['Departures']:.0f} departures per day on average.")

with tabs[1]:
    c1, c2 = st.columns(2)
    peak_df = pd.DataFrame(p['peak_hours'] or [], columns=['start', 'end'])
    with c1:
        st.markdown("**Mean wait depending on when skiers arrive**")
        st.altair_chart(line_chart(res['wait_by_hour'], 'hour', 'Mean wait (min)', 'Arrival time', 'Mean wait (min)',
                                   bands=[bands_layer(peak_df, 'Arrival time', 'Peak hours')]), width='stretch')
        st.caption("Grey bands are peak hours. Each point averages the skiers arriving in a 15-minute window.")
    with c2:
        st.markdown("**How long skiers wait**")
        st.altair_chart(line_chart(res['wait_hist'], 'Wait (min)', 'Share', 'Wait in the queue (min)', '% of trips',
                                   x_axis=alt.Axis(), tooltip_x=alt.Tooltip('Band:N', title='Wait'), interpolate='step-after'), width='stretch')
        st.caption("Share of trips in each 1-minute waiting band.")
    c1, c2, c3 = st.columns(3)
    c1.metric("90% of skiers wait less than", f"{m['90th pct wait (min)']:.1f} min", border=True)
    c2.metric("Trips with more than 15 min of waiting", f"{m['Share waiting over 15 min']:.0%}", border=True)
    c3.metric("Longest queue of the day", f"{m['Longest queue']:,.0f} skiers", border=True, help="At either station, averaged over the days.")

with tabs[2]:
    st.markdown("**Skiers waiting at each station during the day**")
    st.altair_chart(line_chart(res['queue_avg'], 'hour', 'People waiting', 'Time of day', 'Skiers waiting',
                               bands=[bands_layer(peak_df, 'Time of day', 'Peak hours')], hline=(p['seats'], 'One full cabin')), width='stretch')
    st.caption("Average over all simulated days, minute by minute. Grey bands are peak hours. Above the dashed line, "
               "some skiers will not fit in the next cabin.")

with tabs[3]:
    st.markdown("**Skiers reaching each station, per hour**")
    st.altair_chart(line_chart(res['flows'], 'hour', 'Skiers per hour', 'Time of day', 'Skiers per hour',
                               bands=[bands_layer(peak_df, 'Time of day', 'Peak hours')], y_format=',.0f'), width='stretch')
    st.caption("Average over all simulated days, in 15-minute steps. Grey bands are peak hours.")
    if n_runs > 1:
        st.markdown("**Arrival rate day by day (% of the day-1 rate)**")
        st.altair_chart(line_chart(res['demand'], 'Day', 'Arrival rate (% of day 1)', 'Day of the season', '% of day 1',
                                   x_axis=alt.Axis(tickMinStep=1, format='d'), tooltip_x=alt.Tooltip('Day:Q'), y_format='.1f', height=280), width='stretch')
        st.caption("Each day's rate comes from the waiting times of the day before." if cfg['reaction'] else "Skier reaction is off: the rate stays at its day-1 value.")
    c1, c2 = st.columns(2)
    c1.metric("✅ Carried", f"{m['Trips carried']:,.0f}", border=True)
    c2.metric("⌛ Still waiting at closing", f"{m['Never carried']:,.0f}", border=True,
              help="Skiers in the queue when the lift closed: they never crossed.")

with tabs[4]:
    if n_runs > 1:
        day = st.slider("Day to show", 1, n_runs, value=windy_days[0] if windy_days else 1)
    else:
        day = 1
    st.caption(("Wind stopped the lift on day " + ", ".join(map(str, windy_days)) + "." if windy_days
                else "No simulated day had wind. Try more days, or more wind in the custom parameters."))
    wind_day = res['wind'].loc[res['wind'].Day == day]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Skiers on board at each departure**")
        st.altair_chart(line_chart(res['departures'].loc[res['departures'].Day == day].assign(Time=lambda d: d.hour.map(clock)),
                                   'hour', 'On board', 'Departure time', 'Skiers on board', points=True, y_format='.0f',
                                   bands=[bands_layer(wind_day, 'Departure time', 'Wind: lift stopped', color='#257de0', opacity=0.12)],
                                   hline=(p['seats'], 'Full cabin')), width='stretch')
        st.caption("Each dot is one departure. Gaps are wind stops (blue bands) or the cabins waiting for a full queue.")
    with c2:
        st.markdown("**Skiers waiting during that day**")
        st.altair_chart(line_chart(res['queue_days'].loc[res['queue_days'].Day == day], 'hour', 'People waiting', 'Time of day', 'Skiers waiting',
                                   bands=[bands_layer(wind_day, 'Time of day', 'Wind: lift stopped', color='#257de0', opacity=0.12)],
                                   y_format='.0f'), width='stretch')
    d = runs.loc[runs.Day == day].iloc[0]
    c = st.columns(4)
    c[0].metric("Profit that day", euros(d['Profit']), border=True)
    c[1].metric("Mean wait that day", f"{d['Mean wait (min)']:.1f} min", border=True)
    c[2].metric("Departures that day", f"{d['Departures']:.0f}", border=True)
    c[3].metric("Wind downtime that day", f"{d['Wind downtime (min)']:.0f} min", border=True)

with tabs[5]:
    st.markdown("**Each station on an average day**")
    per_station = res['stations'].groupby('Station', as_index=False)[['Mean wait (min)', 'Trips carried', 'Average cabin fill']].mean()
    st.dataframe(per_station, hide_index=True, width='stretch', column_config={
        'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
        'Trips carried': st.column_config.NumberColumn("Trips leaving from here", format="%.0f"),
        'Average cabin fill': st.column_config.NumberColumn(format="percent"),
    })
    st.markdown("**How full the cabins leave**")
    st.altair_chart(grouped_bars(res['fill_hist'], 'Cabin fill', 'Departures per day', 'Cabin fill', 'Departures per day', '.1f'), width='stretch')
    st.caption("Number of departures per day in each fill band, for each station.")

with tabs[6]:
    st.markdown("**One row per simulated day**")
    st.dataframe(runs, hide_index=True, width='stretch', column_config={
        'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
        '90th pct wait (min)': st.column_config.NumberColumn(format="%.1f"),
        'Share waiting over 15 min': st.column_config.NumberColumn(format="percent"),
        'Average cabin fill': st.column_config.NumberColumn(format="percent"),
        'Wind downtime (min)': st.column_config.NumberColumn(format="%.0f"),
        'Arrival rate (% of day 1)': st.column_config.NumberColumn(format="%.1f"),
        'Short waits': st.column_config.NumberColumn("Boarded quickly", format="percent"),
        'Long waits': st.column_config.NumberColumn("Waited long", format="percent"),
        **{c: st.column_config.NumberColumn(f"{c} (€)", format="%.0f") for c in
           ['Revenue', 'Fixed cost', 'Cabin trip cost', 'Delay cost', 'Total cost', 'Profit']},
    })
    st.download_button("Download as CSV", runs.to_csv(index=False), file_name=f"vanoise_{rule}_{n_runs}days.csv", mime="text/csv")

st.divider()
st.caption("Ideas to go further: give waiting a cost (skiers who wait too long may give up and not pay), "
           "or test a bigger cabin or a faster crossing in the custom parameters.")
