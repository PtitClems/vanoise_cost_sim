"""Vanoise Express simulator - Streamlit app.

Run locally with:  streamlit run app.py
"""
from datetime import time, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from Vanoise import queuing_disciplines, stations, Params, Simulator, daily_economics

st.set_page_config(page_title="Vanoise Express simulator", page_icon="🚡", layout="wide")

# =============================================================================
# Text, standard values and colours
# =============================================================================

rules = {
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
station_labels = {'la_Plagne': 'La Plagne', 'les_Arcs': 'Les Arcs'}

# Widget values of the standard scenario (also the starting values of the custom one)
standard = {
    'seats': 200, 'trip_min': 5.0, 'opening': (time(9, 0), time(17, 0)),
    'lamb': 700, 'peak_lamb': 1500, 'n_peaks': 3,
    'peak_0': (time(9, 30), time(10, 30)), 'peak_1': (time(13, 0), time(14, 0)),
    'peak_2': (time(16, 0), time(17, 0)), 'peak_3': (time(11, 0), time(12, 0)),
    'wind_share_pct': 0.5, 'wind_duration_h': 3.0,
    'fixed_cost': 100_000, 'cabin_trip_cost': 1_000,
    'pass_price': 200.0, 'stranded_cost': 0,
    'n_runs': 30, 'seed': 41,
}
rule_defaults = {'rules': list(queuing_disciplines), 'queue_station': 'la_Plagne', 'max_wait_min': 10.0, 'mode': 'Standard'}
max_peaks = 4

# Colours: pairs of neighbouring slots of a colour-blind-checked palette
station_scale = alt.Scale(domain=['La Plagne', 'Les Arcs'], range=['#257de0', '#f47230'])
trip_scale = alt.Scale(domain=['Going out', 'Coming back'], range=['#00b894', '#f2a600'])
profit_cost_scale = alt.Scale(domain=['Revenue', 'Costs', 'Profit'], range=['#6a4ce2', '#ec4647', '#8c8c8c'])
rev_cost_scale = alt.Scale(domain=['Revenue', 'Total cost'], range=['#6a4ce2', '#ec4647'])
neutral = '#9c9c9c'
best = '#008a17'
# Chart labels use the page's text colour (Altair does not follow Streamlit's light/dark theme for text marks)
text = {'dark': '#e6e6e6', 'light': '#262626'}.get(getattr(st.context.theme, 'type', None), '#8c8c8c')
text_on_bar = '#191919'
clock_axis = alt.Axis(labelExpr="timeFormat(datetime(2000, 0, 1, floor(datum.value), round((datum.value % 1) * 60)), '%H:%M')")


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
def simulate(params: dict, rule: str, n_runs: int, seed: int) -> dict:
    """Run n_runs independent days and return per-day results and small, pre-aggregated chart data."""
    time_min, time_max, seats = params['time_min'], params['time_max'], params['seats']
    # Queue sampling times: every minute, offset by 30 s so samples never fall exactly on a departure (avoids a saw-tooth artefact)
    grid = np.arange(time_min - 0.25 + 0.5 / 60, time_max, 1 / 60)

    run_rows, station_rows, dep_rows, wind_rows = [], [], [], []
    waits = {s: [] for s in stations}
    wait_by_hour, queue_days, fills, flows = [], [], [], []

    for i in range(n_runs):
        day = i + 1
        sim = Simulator(Params(**params, seed=seed + i))
        wind = sim.wind_malfunction()
        sim.run_vanoise(wind, None, average=False, queuing_discipline=rule)
        registered_skiers = sum(len(station.registered_customer_ids) for station in sim.stations)
        logs, cust = sim.logs, sim.cust_record
        cust = cust.loc[cust.arrival_time <= time_max]  # Skiers generated after closing are not part of the day
        served = cust.loc[cust.service_ends > 0]
        departures = logs.loc[logs.event == 'Service_start']
        queued_served = served.loc[served.queue_entry]
        wait_min = queued_served.waiting_time_queue * 60
        round_trips = int(served.trip.eq('return').sum())
        latest_trip = (
            served.sort_values('service_time')
            .drop_duplicates(['origin', 'cust_id'], keep='last')
        )
        stranded_count = int(latest_trip.trip.eq('outbound').sum())

        # Wind periods during opening hours
        w_end = wind.time.shift(-1).fillna(time_max).clip(time_min, time_max)
        w_start = wind.time.clip(time_min, time_max)
        windy = wind.delayed.astype(bool) & (w_end > w_start)
        for a, b in zip(w_start[windy], w_end[windy]):
            wind_rows.append({'Day': day, 'start': a, 'end': b})

        longest_queue = 0
        for s in stations:
            s_cust = cust.loc[cust.station == s]
            s_served = served.loc[served.station == s]
            s_queue_served = s_served.loc[s_served.queue_entry]
            s_deps = departures.loc[departures.station == s]

            # Exact queue length: skiers arrived so far minus skiers who boarded so far
            queue_arrivals = s_cust.loc[s_cust.queue_entry]
            queue_boardings = s_served.loc[s_served.queue_entry]
            arrivals = np.sort(queue_arrivals.arrival_time.to_numpy())
            boardings = np.sort(queue_boardings.service_time.to_numpy())
            queue = np.searchsorted(arrivals, grid, 'right') - np.searchsorted(boardings, grid, 'right')
            queue_days.append(pd.DataFrame({'Day': day, 'Station': station_labels[s], 'hour': grid, 'People waiting': queue}))
            if arrivals.size:
                longest_queue = max(longest_queue, int((np.arange(1, arrivals.size + 1) - np.searchsorted(boardings, arrivals, 'right')).max()))

            waits[s].append(s_queue_served.waiting_time_queue.to_numpy() * 60)
            fills.append(pd.DataFrame({'Station': station_labels[s], 'fill': s_deps.l_service.to_numpy() / seats}))
            dep_rows.append(pd.DataFrame({'Day': day, 'Station': station_labels[s], 'hour': s_deps.time.to_numpy(), 'On board': s_deps.l_service.to_numpy()}))

            arrival_bin = np.floor(s_queue_served.arrival_time * 4) / 4  # 15-minute bins
            g = s_queue_served.waiting_time_queue.groupby(arrival_bin).agg(['sum', 'count'])
            wait_by_hour.append(g.assign(Station=station_labels[s]).rename_axis('hour').reset_index())

            f = (
                s_served.assign(hour=np.floor(s_served.service_time * 4) / 4)
                .groupby(['hour', 'trip'])
                .size()
                .rename('n')
                .reset_index()
            )
            flows.append(f.assign(Station=station_labels[s]))

            station_rows.append({
                'Day': day, 'Station': station_labels[s],
                'Mean wait (min)': s_queue_served.waiting_time_queue.mean() * 60,
                'Trips carried': len(s_served),
                'Skiers who came back here': int(s_served.trip.eq('return').sum()),
                'Average cabin fill': s_deps.l_service.mean() / seats,
            })

        run_rows.append({
            'Day': day,
            'Mean wait (min)': wait_min.mean(),
            '90th pct wait (min)': wait_min.quantile(0.9),
            'Share waiting over 15 min': (wait_min > 15).mean(),
            'Trips carried': len(served),
            'Round trips': round_trips,
            'New skiers registered': registered_skiers,
            'Stranded': stranded_count,
            'Never carried': int((cust.queue_entry & cust.cust_id.isna()).sum()),
            'Departures': int((departures.station == 'la_Plagne').sum()),  # Both cabins leave together: count one station
            'Average cabin fill': departures.l_service.mean() / seats,
            'Wind stops': int((logs.event == 'Delay').sum()),
            'Wind downtime (min)': float((w_end[windy] - w_start[windy]).sum() * 60),
            'Longest queue': longest_queue,
        })

    # Waiting time distribution: share of carried skiers per 1-minute band
    all_waits = np.concatenate([np.concatenate(w) for w in waits.values()])
    top = max(1, int(np.ceil(np.percentile(all_waits, 99.5)))) if all_waits.size else 1
    bins = np.arange(0, top + 1, 1)
    hist = []
    for s, w in waits.items():
        w = np.concatenate(w)
        counts, _ = np.histogram(np.clip(w, 0, top - 1e-9), bins=bins)
        hist.append(pd.DataFrame({'Wait (min)': bins[:-1], 'Share': 100 * counts / max(1, w.size), 'Station': station_labels[s]}))
    hist = pd.concat(hist, ignore_index=True)
    hist['Band'] = hist['Wait (min)'].astype(int).astype(str) + '–' + (hist['Wait (min)'] + 1).astype(int).astype(str) + ' min'

    wbh = pd.concat(wait_by_hour).groupby(['Station', 'hour'], as_index=False)[['sum', 'count']].sum()
    wbh['Mean wait (min)'] = wbh['sum'] / wbh['count'] * 60

    qd = pd.concat(queue_days, ignore_index=True)
    qavg = qd.groupby(['Station', 'hour'], as_index=False)['People waiting'].mean()

    fl = pd.concat(flows).groupby(['Station', 'hour', 'trip'], as_index=False).n.sum()
    fl['Skiers per hour'] = fl.n * 4 / n_runs
    fl['Trip'] = fl.trip.map({'outbound': 'Going out', 'return': 'Coming back'})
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
        'stations': pd.DataFrame(station_rows),
        'wait_hist': hist,
        'wait_by_hour': wbh[['Station', 'hour', 'Time', 'Mean wait (min)']],
        'queue_avg': qavg,
        'queue_days': qd,
        'departures': pd.concat(dep_rows, ignore_index=True),
        'wind': pd.DataFrame(wind_rows, columns=['Day', 'start', 'end']),
        'flows': fl[['Station', 'hour', 'Time', 'Trip', 'Skiers per hour']],
        'fill_hist': fill_hist,
    }


def with_economics(runs: pd.DataFrame, economics: dict) -> pd.DataFrame:
    return runs.assign(**daily_economics(
        runs['Departures'], runs['New skiers registered'], runs['Stranded'], **economics
    ))


# =============================================================================
# Charts
# =============================================================================

def bands_layer(df, x_title, label, color=neutral, opacity=0.14):
    """Shaded time periods (peak hours, wind). df has columns start, end."""
    if df is None or len(df) == 0:
        return None
    df = df.assign(Period=df.start.map(clock) + '–' + df.end.map(clock), What=label)
    return alt.Chart(df).mark_rect(color=color, opacity=opacity).encode(
        x=alt.X('start:Q', title=x_title, axis=clock_axis), x2='end:Q',
        tooltip=[alt.Tooltip('What:N', title=''), alt.Tooltip('Period:N', title='When')])


def line_chart(df, x, y, x_title, y_title, color='Station', scale=station_scale, bands=(), hline=None,
               x_axis=clock_axis, tooltip_x=alt.Tooltip('Time:N', title='Time'), interpolate='linear',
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
        layers.append(alt.Chart(ref).mark_rule(color=neutral, strokeDash=[4, 4]).encode(y=alt.Y('y:Q', title=y_title)))
        layers.append(alt.Chart(ref).mark_text(align='left', dx=4, dy=-6, color=neutral).encode(
            y='y:Q', x=alt.value(0), text='label:N'))
    layers.append(base.mark_line(strokeWidth=2, interpolate=interpolate,
                                 point=alt.OverlayMarkDef(filled=True, size=28) if points else False))
    layers.append(alt.Chart(df).mark_rule(color=neutral, strokeWidth=1).encode(x=f'{x}:Q').transform_filter(hover))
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
        color=alt.Color('Station:N', scale=station_scale, legend=alt.Legend(orient='top', title=None)),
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
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.condition('datum.Best', alt.value(best), alt.value(neutral)))
    # Positive values: label after the bar. Negative values: label inside the bar, so it never covers the rule names
    pos = base.transform_filter(f"datum['{value}'] >= 0").mark_text(align='left', dx=4, color=text).encode(text=alt.Text(f'{value}:Q', format=fmt))
    neg = base.transform_filter(f"datum['{value}'] < 0").mark_text(align='left', dx=4, color=text_on_bar).encode(text=alt.Text(f'{value}:Q', format=fmt))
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
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=neutral, strokeDash=[4, 4]).encode(y='y:Q')
    above = base.transform_filter('datum.Above').mark_text(dy=-16, fontSize=12, color=text).encode(text='Rule:N')
    below = base.transform_filter('!datum.Above').mark_text(dy=20, fontSize=12, color=text).encode(text='Rule:N')
    return (zero + base.mark_point(size=140, filled=True, color='#6a4ce2', opacity=1) + above + below).properties(height=360)


def revenue_cost_bars(comp):
    df = comp.melt(id_vars='Rule', value_vars=['Revenue', 'Total cost'], var_name='Kind', value_name='Amount')
    base = alt.Chart(df).encode(
        y=alt.Y('Rule:N', sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset('Kind:N', scale=alt.Scale(paddingInner=0.1)),
        x=alt.X('Amount:Q', title='€ per day'),
        tooltip=['Rule:N', alt.Tooltip('Kind:N', title=''), alt.Tooltip('Amount:Q', format=',.0f', title='€ per day')],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color('Kind:N', scale=rev_cost_scale, legend=alt.Legend(orient='top', title=None)))
    labels = base.mark_text(align='left', dx=4, fontSize=11, color=text).encode(text=alt.Text('Amount:Q', format=',.0f'))
    return (bars + labels).properties(height=70 * len(comp))


def waterfall(e: dict):
    """Average day: revenue, then each cost, then profit."""
    steps = [('Revenue', e['Revenue'], 'Revenue'), ('Fixed cost', -e['Fixed cost'], 'Costs'),
             ('Cabin trips', -e['Cabin trip cost'], 'Costs')]
    if e['Stranded skier cost'] > 0:
        steps.append(('Stranded skiers', -e['Stranded skier cost'], 'Costs'))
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
        color=alt.Color('Kind:N', scale=profit_cost_scale, legend=alt.Legend(orient='top', title=None)),
        tooltip=['Step:N', alt.Tooltip('Label:N', title='Amount')])
    labels = base.mark_text(dy=-8, color=text).encode(y='top:Q', text='Label:N')
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=neutral).encode(y='y:Q')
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
        layers.append(alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=neutral, strokeDash=[4, 4]).encode(x='x:Q'))
    return alt.layer(*layers).properties(height=300)


# =============================================================================
# Widget state: keep custom values when switching between Standard and Custom
# =============================================================================

for k, v in {**standard, **rule_defaults}.items():
    if k not in st.session_state:
        st.session_state[k] = v
    st.session_state[k] = st.session_state[k]  # Keeps the value even while its widget is hidden


def reset_custom():
    for k, v in standard.items():
        st.session_state[k] = v


# =============================================================================
# Page: introduction
# =============================================================================

st.title("🚡 Vanoise Express simulator")
st.markdown(
    "The **Vanoise Express** links **La Plagne** and **Les Arcs** with two cabins that cross at the same time, one from each side. "
    "This app simulates whole ski days to compare **departure rules** on the three things that matter: "
    "**profitability**, **time skiers wait** and **skiers carried**.")
st.markdown("**How to use it:** ① pick the departure rules to compare, ② keep the standard scenario or set your own, ③ press **Run simulation**.")

with st.expander("How the simulation works"):
    st.markdown(
        "- **New skiers arrive by a Poisson process** at each station: 700 per hour normally and 1,500 per hour during peak periods. These events create unassigned customers and are the only source of new customers.\n"
        "- At service, each selected new customer receives an ID based on their station and queue arrival time: `lp` at La Plagne or `la` at Les Arcs. IDs are assigned only once, on first boarding.\n"
        "- **Both cabins always leave together**, one from each station. The *departure rule* decides when.\n"
        "- Once a departure rule determines how many skiers can board, the simulator randomly draws from unassigned queue customers and eligible IDs already at the station. Existing IDs mark repeat crossings; they do not create Poisson arrivals or change queue counts. After each departure, the station saves a cutoff equal to the earlier of that service time and the queue-start time of the newest customer still waiting. At the next draw, an ID is eligible only if its last station-arrival time is earlier than this cutoff, or it has no recorded station-arrival time.\n"
        "- **Skiers may make repeat trips.** After reaching the other station, an ID can be drawn for another crossing at a later departure. During the final hour, only IDs beginning with the other station's prefix can be drawn; if none are present, no skiers board. Those still across at closing are **stranded**.\n"
        "- **Wind stops the lift.** While it is windy no cabin leaves, and queues build up.\n"
        "- **Profit and costs:** the lift costs a fixed amount per day, plus a cost for each cabin trip. Wind has no direct cost. "
        "Each new skier buys one weekly pass, counted once when their ID is assigned on first boarding.\n"
        "- **Results are averages** over many independent simulated days. Every rule sees exactly the same skiers arriving "
        "and the same weather, so the differences come from the rule alone.")

# =============================================================================
# Step 1: departure rules
# =============================================================================

st.header("① Departure rules")
st.caption("Pick one rule to study it, or several to compare them side by side.")
rules_picked = st.pills("Rules to simulate", queuing_disciplines, selection_mode='multi', key='rules',
                        format_func=lambda r: rules[r]['name'], label_visibility='collapsed')

cards = st.columns(len(queuing_disciplines))
for col, r in zip(cards, queuing_disciplines):
    with col.container(border=True, height='stretch'):
        st.markdown(f"**{rules[r]['name']}**" + ("  ✅" if r in rules_picked else ""))
        st.caption(rules[r]['how'])
        st.markdown(f"<small>👍 {rules[r]['pros']}<br>👎 {rules[r]['cons']}</small>", unsafe_allow_html=True)

needs_station = any('station' in r for r in rules_picked)
needs_limit = any(r.endswith('_and_time') for r in rules_picked)
if needs_station or needs_limit:
    c1, c2 = st.columns(2)
    if needs_station:
        c1.radio("Station that decides departures", stations, format_func=station_labels.get, horizontal=True, key='queue_station',
                 help="For the 'one station' rules: the cabins leave when this station has a full cabin of skiers waiting. Standard: La Plagne.")
    if needs_limit:
        c2.number_input("Wait limit (minutes)", min_value=0.5, max_value=240.0, step=0.5, key='max_wait_min',
                        help="For the '+ time limit' rules: the cabins leave after waiting this long, even if the queue is not full. Standard: 10 min.")

# =============================================================================
# Step 2: parameters
# =============================================================================

st.header("② Parameters")
mode = st.radio("Parameter set", ['Standard', 'Custom'], horizontal=True, key='mode', label_visibility='collapsed',
                captions=['The reference scenario, ready to run', 'Set every parameter yourself'])

if mode == 'Standard':
    s = standard
    peaks_txt = ', '.join(f"{a:%H:%M}–{b:%H:%M}" for a, b in (s[f'peak_{i}'] for i in range(s['n_peaks'])))
    cols = st.columns(3)
    blocks = [
        ("🚡 Lift and opening hours", [
            f"Each cabin holds **{s['seats']} skiers**.",
            f"A crossing takes **{s['trip_min']:g} minutes**, so the cabins can leave at most every {s['trip_min']:g} minutes.",
            f"Open from **{s['opening'][0]:%H:%M} to {s['opening'][1]:%H:%M}**. Skiers start arriving 15 minutes before opening."]),
        ("⛷️ Skiers", [
            f"**{s['lamb']:,} new skiers per hour** arrive at each station outside peak hours.",
            f"**{s['peak_lamb']:,} per hour** during peak hours: {peaks_txt}."]),
        ("🔁 Return trips", [
            "After reaching the other station, a skier can be drawn for another crossing at a later departure, subject to the station's saved arrival-time cutoff.",
            "At each departure, IDs are randomly chosen after the number of seats to fill is known. In the final hour, only skiers who came from the other side are eligible."]),
        ("🌬️ Wind", [
            f"Wind stops the lift **{s['wind_share_pct']:g}% of the time**, for **{s['wind_duration_h']:g} hours** per episode on average.",
            "Wind reduces the number of skiers served, but has no direct cost."]),
        ("💶 Profit and costs", [
            f"Running the lift costs **{euros(s['fixed_cost'])} per day**.",
            f"Each cabin trip costs **{euros(s['cabin_trip_cost'])}**, so a departure (one cabin from each station) costs {euros(2 * s['cabin_trip_cost'])}.",
            f"Each newly registered skier contributes **{euros(s['pass_price'])}** in weekly-pass revenue, counted once on registration."]),
        ("🎲 Simulation", [
            f"**{s['n_runs']} simulated days** for each rule.",
            f"Random seed **{s['seed']}**: the same settings always give the same results."]),
    ]
    for i, (title, lines) in enumerate(blocks):
        with cols[i % 3].container(border=True):
            st.markdown(f"**{title}**")
            st.markdown("\n".join(f"- {line}" for line in lines))
else:
    st.caption("Change any value below. Each one has an explanation: hover the ⓘ icon. Your values are kept if you switch back to Standard.")
    st.button("↺ Reset to the standard values", on_click=reset_custom)
    t_lift, t_ski, t_ret, t_wind, t_profit, t_sim = st.tabs(["🚡 Lift and hours", "⛷️ Skiers", "🔁 Return trips", "🌬️ Wind", "💶 Profit and costs", "🎲 Simulation"])
    with t_lift:
        c1, c2 = st.columns(2)
        c1.number_input("Cabin capacity (skiers)", min_value=1, max_value=2000, step=10, key='seats',
                        help="How many skiers fit in one cabin.")
        c2.number_input("Crossing time (minutes)", min_value=0.5, max_value=60.0, step=0.5, key='trip_min',
                        help="Time for a cabin to cross and be ready to leave again. The cabins can never leave more often than this.")
        st.slider("Opening hours", min_value=time(6, 0), max_value=time(21, 0), step=timedelta(minutes=15), format="HH:mm", key='opening',
                  help="First and last possible departure. Skiers start arriving 15 minutes before opening.")
    with t_ski:
        st.caption("New skiers arrive at random at each station: these are average rates per station.")
        c1, c2 = st.columns(2)
        c1.number_input("New skiers per hour, outside peak hours", min_value=1, max_value=20000, step=50, key='lamb',
                        help="Average number of new skiers arriving at each station per hour.")
        c2.number_input("New skiers per hour, during peak hours", min_value=1, max_value=20000, step=50, key='peak_lamb',
                        help="Average arrival rate at each station during the peak periods below.")
        st.number_input("Number of peak periods", min_value=0, max_value=max_peaks, step=1, key='n_peaks')
        peak_cols = st.columns(max_peaks)
        for i in range(st.session_state['n_peaks']):
            peak_cols[i].slider(f"Peak period {i + 1}", min_value=time(6, 0), max_value=time(21, 0), step=timedelta(minutes=15),
                                format="HH:mm", key=f'peak_{i}')
    with t_ret:
        st.caption("Skiers spend random durations at the other station and may make more than one round trip.")
        st.info("From 1 hour before closing, the lift carries only skiers already on the other side who are returning home.")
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
    with t_profit:
        c1, c2, c3 = st.columns(3)
        c1.number_input("Fixed cost per day (€)", min_value=0, max_value=10_000_000, step=500, key='fixed_cost',
                        help="Staff, maintenance, energy base load... paid every day whatever happens.")
        c2.number_input("Cost per cabin trip (€)", min_value=0, max_value=100_000, step=50, key='cabin_trip_cost',
                        help="Cost of one cabin crossing. Each departure sends one cabin from each station, so it costs twice this.")
        c3.number_input("Weekly pass revenue per new skier (€)", min_value=0.0, max_value=10_000.0, step=1.0, key='pass_price',
                        help="Count one weekly pass when a new skier receives an ID on their first boarding; additional trips add no revenue.")
        c1.number_input("Cost per stranded skier (€)", min_value=0, max_value=10_000, step=10, key='stranded_cost',
                        help="Optional: what it costs to bring back a skier stuck on the wrong side at closing (a taxi or bus by road). Standard: 0 €.")
    with t_sim:
        c1, c2 = st.columns(2)
        c1.slider("Simulated days per rule", min_value=1, max_value=300, key='n_runs',
                  help="Each day is simulated independently. More days give steadier averages but take longer (about 0.15 s per day and rule).")
        c2.number_input("Random seed", min_value=0, max_value=10**9, step=1, key='seed',
                        help="The same seed and settings always give the same results. Change it to see other random days.")

# =============================================================================
# Resolve settings and run
# =============================================================================

src = standard if mode == 'Standard' else {k: st.session_state[k] for k in standard}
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
    'return_trips': True, 'closing_return_window': 1.0,
}
economics = {
    'fixed_cost': float(src['fixed_cost']), 'cost_per_cabin_trip': float(src['cabin_trip_cost']),
    'revenue_per_registration': float(src['pass_price']), 'cost_per_stranded': float(src['stranded_cost']),
}
config = {'params': params, 'economics': economics, 'rules': [r for r in queuing_disciplines if r in rules_picked],
          'n_runs': int(src['n_runs']), 'seed': int(src['seed'])}

st.header("③ Run")
n_sims = len(config['rules']) * config['n_runs']
st.caption(f"{len(config['rules'])} rule{'s' if len(config['rules']) != 1 else ''} × {config['n_runs']} days = {n_sims} simulated days "
           f"(about {max(1, round(n_sims * 0.15))} s the first time, instant if you run the same settings again).")
if st.button("▶ Run simulation", type='primary', disabled=bool(errors)):
    st.session_state['config'] = config
for e in errors:
    st.error(e)

if 'config' not in st.session_state:
    st.info("Results will appear here after you press **Run simulation**.")
    st.stop()

cfg = st.session_state['config']
if cfg != config:
    st.warning("The settings changed since the last run. The results below are for the previous settings: press **Run simulation** to update them.")

p, economics, n_runs = cfg['params'], cfg['economics'], cfg['n_runs']
results = {}
progress = st.progress(0.0, text="Simulating...")
for j, r in enumerate(cfg['rules']):
    progress.progress(j / len(cfg['rules']), text=f"Simulating {n_runs} days with the '{rules[r]['name']}' rule...")
    res = simulate(rule_params(p, r), r, n_runs, cfg['seed'])
    results[r] = {**res, 'runs': with_economics(res['runs'], economics)}
progress.empty()

# =============================================================================
# Results: comparison of the rules
# =============================================================================

st.divider()
st.header("Results")
st.caption(f"Averages over {n_runs} simulated day{'s' if n_runs > 1 else ''} per rule. Hover any chart for exact values.")

comp = pd.DataFrame([{
    'Rule': rules[r]['name'], 'rule': r,
    **results[r]['runs'][['Profit', 'Revenue', 'Total cost', 'Mean wait (min)', '90th pct wait (min)', 'Share waiting over 15 min',
                          'Trips carried', 'Round trips', 'New skiers registered', 'Stranded', 'Never carried', 'Departures', 'Average cabin fill']].mean().to_dict(),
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
    st.caption("Green marks the best rule on each measure. A skier who goes and comes back counts as two trips.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**The trade-off: profitability against waiting**")
        st.altair_chart(tradeoff_chart(comp), width='stretch')
        st.caption("Each point is a rule. Up means more profit, left means shorter waits: the best rules sit top left. The dashed line is break-even.")
    with c2:
        st.markdown("**Revenue and costs per day**")
        st.altair_chart(revenue_cost_bars(comp), width='stretch')
        st.caption("Revenue grows with newly registered skiers. Costs grow mostly with the number of departures.")

    with st.expander("Comparison table"):
        st.dataframe(comp.drop(columns='rule'), hide_index=True, width='stretch', column_config={
            'Profit': st.column_config.NumberColumn("Profit (€/day)", format="%.0f"),
            'Revenue': st.column_config.NumberColumn("Revenue (€/day)", format="%.0f"),
            'Total cost': st.column_config.NumberColumn("Total cost (€/day)", format="%.0f"),
            'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
            '90th pct wait (min)': st.column_config.NumberColumn("90% wait less than (min)", format="%.1f"),
            'Share waiting over 15 min': st.column_config.NumberColumn("Waiting over 15 min", format="percent"),
            'Trips carried': st.column_config.NumberColumn(format="%.0f"),
            'Round trips': st.column_config.NumberColumn(format="%.0f"),
            'New skiers registered': st.column_config.NumberColumn(format="%.0f"),
            'Stranded': st.column_config.NumberColumn("Stranded at closing", format="%.0f"),
            'Never carried': st.column_config.NumberColumn(format="%.0f"),
            'Departures': st.column_config.NumberColumn(format="%.0f"),
            'Average cabin fill': st.column_config.NumberColumn(format="percent"),
        })
        st.download_button("Download the comparison (CSV)", comp.drop(columns='rule').to_csv(index=False), file_name="vanoise_comparison.csv", mime="text/csv")

# =============================================================================
# Results: one rule in detail
# =============================================================================

st.subheader("One rule in detail")
if len(cfg['rules']) > 1:
    rule = st.selectbox("Rule to look at", cfg['rules'], format_func=lambda r: rules[r]['name'])
else:
    rule = cfg['rules'][0]
res, runs = results[rule], results[rule]['runs']
settings = []
if 'station' in rule:
    settings.append(f"deciding station: {station_labels[p['queue_station']]}")
if rule.endswith('_and_time'):
    settings.append(f"wait limit: {p['max_wait'] * 60:g} min")
st.caption(f"**{rules[rule]['name']}**: {rules[rule]['how']}" + (f" ({', '.join(settings)})" if settings else ""))


def day_range(col, fmt):
    return f"Lowest and highest day: {fmt(runs[col].min())} to {fmt(runs[col].max())}." if len(runs) > 1 else None


m = runs.mean(numeric_only=True)
k = st.columns(4)
k[0].metric("💶 Profit per day", euros(m['Profit']), border=True,
            help=f"Revenue {euros(m['Revenue'])} minus costs {euros(m['Total cost'])}. " + (day_range('Profit', euros) or ''))
k[1].metric("⏱️ Mean wait in the queue", f"{m['Mean wait (min)']:.1f} min", border=True,
            help="Average time new Poisson-arrival customers spend in the queue. Existing IDs at a station are not queue entries. " + (day_range('Mean wait (min)', lambda v: f'{v:.1f} min') or ''))
k[2].metric("⛷️ Trips carried per day", f"{m['Trips carried']:,.0f}", border=True,
            help="Every crossing counts: a skier who goes and comes back counts twice. " + (day_range('Trips carried', lambda v: f'{v:,.0f}') or ''))
k[3].metric("🆕 New skiers registered", f"{m['New skiers registered']:,.0f}", border=True,
            help="A new customer gets one ID on their first boarding. That ID is retained for any later crossings.")
k = st.columns(4)
k[0].metric("Revenue per day", euros(m['Revenue']), border=True)
k[1].metric("Costs per day", euros(m['Total cost']), border=True,
            help=f"Fixed {euros(m['Fixed cost'])} + cabin trips {euros(m['Cabin trip cost'])}; wind delays have no direct cost"
                 + (f" + stranded skiers {euros(m['Stranded skier cost'])}" if m['Stranded skier cost'] > 0 else "") + ".")
k[2].metric("🧍 Stranded at closing", f"{m['Stranded']:,.0f}", border=True,
            help="Skiers who crossed but were still on the wrong side when the lift closed.")
k[3].metric("Average cabin fill", f"{m['Average cabin fill']:.0%}", border=True,
            help="How full the cabins are when they leave, over both stations.")

windy_days = runs.loc[runs['Wind downtime (min)'] > 0, 'Day'].tolist()
tabs = st.tabs(["💶 Profit and costs", "⏱️ Waiting", "👥 Queues", "🔁 Skier flows", "📅 One day, departure by departure", "🏔️ Per station", "📄 Data"])

with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Where costs go on an average day**")
        st.altair_chart(waterfall({key: m[key] for key in ['Revenue', 'Fixed cost', 'Cabin trip cost', 'Stranded skier cost']}), width='stretch')
        st.caption("Start from the revenue, take away each cost: what is left is the profit.")
    with c2:
        st.markdown("**Profit from one day to the next**")
        st.altair_chart(profit_histogram(runs), width='stretch')
        st.caption("Each bar counts the days with a profit in that band. The dashed line, when it is in range, is break-even. Windy days sit on the left.")
    revenue_per_registration = economics['revenue_per_registration']
    break_even = m['Total cost'] / revenue_per_registration if revenue_per_registration > 0 else float('inf')
    c1, c2, c3 = st.columns(3)
    c1.metric("New registrations needed to break even", f"{break_even:,.0f}",
              f"{m['New skiers registered'] - break_even:+,.0f} vs actual", border=True,
              help="Total cost per day ÷ revenue per newly registered skier. A positive difference means the rule is profitable.")
    c2.metric("Cost per trip carried", f"{m['Total cost'] / max(1, m['Trips carried']):.2f} €", border=True)
    c3.metric("Profit per departure", euros(m['Profit'] / max(1, m['Departures'])), border=True,
              help=f"{m['Departures']:.0f} departures per day on average.")

with tabs[1]:
    c1, c2 = st.columns(2)
    peak_df = pd.DataFrame(p['peak_hours'] or [], columns=['start', 'end'])
    with c1:
        st.markdown("**Mean wait by time of queue arrival**")
        st.altair_chart(line_chart(res['wait_by_hour'], 'hour', 'Mean wait (min)', 'Arrival time', 'Mean wait (min)',
                                   bands=[bands_layer(peak_df, 'Arrival time', 'Peak hours')]), width='stretch')
        st.caption("Grey bands are peak hours. Only new Poisson-arrival customers are included in queue-wait statistics.")
    with c2:
        st.markdown("**How long skiers wait**")
        st.altair_chart(line_chart(res['wait_hist'], 'Wait (min)', 'Share', 'Wait in the queue (min)', '% of queued customers',
                                   x_axis=alt.Axis(), tooltip_x=alt.Tooltip('Band:N', title='Wait'), interpolate='step-after'), width='stretch')
        st.caption("Share of new queue customers carried in each 1-minute waiting band.")
    c1, c2, c3 = st.columns(3)
    c1.metric("90% of queued customers wait less than", f"{m['90th pct wait (min)']:.1f} min", border=True)
    c2.metric("Queue customers waiting over 15 min", f"{m['Share waiting over 15 min']:.0%}", border=True)
    c3.metric("Longest queue of the day", f"{m['Longest queue']:,.0f} skiers", border=True, help="At either station, averaged over the days.")

with tabs[2]:
    st.markdown("**Skiers waiting at each station during the day**")
    st.altair_chart(line_chart(res['queue_avg'], 'hour', 'People waiting', 'Time of day', 'Skiers waiting',
                               bands=[bands_layer(peak_df, 'Time of day', 'Peak hours')], hline=(p['seats'], 'One full cabin')), width='stretch')
    st.caption("This queue counts new Poisson-arrival customers only. IDs from previous crossings affect the boarding draw, not the new-customer arrival rate or queue size.")

with tabs[3]:
    st.markdown("**Trips carried from each station, per hour**")
    c1, c2 = st.columns(2)
    for col, s in zip((c1, c2), stations):
        with col:
            st.markdown(f"*{station_labels[s]}*")
            st.altair_chart(line_chart(res['flows'].loc[res['flows'].Station == station_labels[s]], 'hour', 'Skiers per hour', 'Departure time',
                                       'Skiers per hour', color='Trip', scale=trip_scale, y_format=',.0f', height=280), width='stretch')
    st.caption("*Going out* and *coming back* count actual outbound and return crossings. Return IDs are considered at service draws and do not change the Poisson arrival rate of new customers.")
    c1, c2, c3 = st.columns(3)
    c1.metric("✅ Went and came back", f"{m['Round trips']:,.0f}", border=True)
    c2.metric("🧍 Stranded on the other side", f"{m['Stranded']:,.0f}", border=True,
              help="Crossed, but could not get a cabin back before closing.")
    c3.metric("⌛ Never got on", f"{m['Never carried']:,.0f}", border=True,
              help="New skiers still in the queue at closing: they never crossed.")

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
    per_station = res['stations'].groupby('Station', as_index=False)[['Mean wait (min)', 'Trips carried', 'Skiers who came back here', 'Average cabin fill']].mean()
    st.dataframe(per_station, hide_index=True, width='stretch', column_config={
        'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
        'Trips carried': st.column_config.NumberColumn("Trips leaving from here", format="%.0f"),
        'Skiers who came back here': st.column_config.NumberColumn("Of which skiers going home", format="%.0f"),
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
        **{c: st.column_config.NumberColumn(f"{c} (€)", format="%.0f") for c in
           ['Revenue', 'Fixed cost', 'Cabin trip cost', 'Delay cost', 'Stranded skier cost', 'Total cost', 'Profit']},
    })
    st.download_button("Download as CSV", runs.to_csv(index=False), file_name=f"vanoise_{rule}_{n_runs}days.csv", mime="text/csv")

st.divider()
st.caption("Ideas to go further: add a cost for waiting (skiers who wait too long may not renew their pass), "
           "add a bus for stranded skiers, or test a bigger cabin or a faster crossing in the custom parameters.")
