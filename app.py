"""Vanoise Express simulator - Streamlit app.

Run locally with:  streamlit run app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from Vanoise_v2 import QUEUING_DISCIPLINES, STATIONS, Params, Simulator

st.set_page_config(page_title="Vanoise Express simulator", page_icon="🚡", layout="wide")

# ----------------------------- Labels & styling -----------------------------

RULE_LABELS = {
    'Time': 'Time: fixed timetable, one departure every trip',
    'Queue_max': 'Queue max: leave when at least one station is full',
    'Queue_max_and_time': 'Queue max + time limit: leave when one station is full or the wait limit is reached',
    'Queue_max_station': 'Queue max (one station): leave when the chosen station is full',
    'Queue_max_station_and_time': 'Queue max (one station) + time limit: chosen station full or wait limit reached',
}
RULE_SHORT = {
    'Time': 'Time',
    'Queue_max': 'Queue max',
    'Queue_max_and_time': 'Queue max + time',
    'Queue_max_station': 'Queue max (station)',
    'Queue_max_station_and_time': 'Queue max (station) + time',
}
STATION_LABELS = {'la_Plagne': 'La Plagne', 'les_Arcs': 'Les Arcs'}
STATION_SCALE = alt.Scale(domain=list(STATION_LABELS.values()), range=['#257de0', '#f47230'])
BAR_COLOR = '#257de0'
PEAK_COLOR = '#9c9c9c'
CLOCK_AXIS = alt.Axis(labelExpr="timeFormat(datetime(2000, 0, 1, floor(datum.value), round((datum.value % 1) * 60)), '%H:%M')")


def clock(hours: float) -> str:
    minutes = int(round(hours * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ----------------------------- Simulation -----------------------------

def windy_minutes(wind: pd.DataFrame, time_min: float, time_max: float) -> float:
    """Minutes of wind (lift stopped) during opening hours."""
    end = wind.time.shift(-1).fillna(time_max)
    start = wind.time.clip(time_min, time_max)
    end = end.clip(time_min, time_max)
    return float(((end - start) * wind.delayed.astype(bool)).sum() * 60)


@st.cache_data(show_spinner=False, max_entries=64)
def simulate(params: dict, rule: str, n_runs: int, seed: int) -> dict:
    """Run n_runs simulated days and return summaries and pre-aggregated chart data."""
    time_min, time_max, seats = params['time_min'], params['time_max'], params['seats']
    grid = np.round(np.arange(time_min - 0.25, time_max + 1e-9, 5 / 60), 6)  # Every 5 minutes, from first arrivals to closing

    run_rows, station_rows = [], []
    waits = {s: [] for s in STATIONS}
    wait_by_hour, queue_by_hour, fills = [], [], []

    for i in range(n_runs):
        sim = Simulator(Params(**params, seed=seed + i))
        wind = sim.wind_malfunction()
        sim.run_vanoise(wind, None, average=False, queuing_discipline=rule)
        logs, cust = sim.logs, sim.cust_record  # Full records, including customers who were never served

        served = cust.loc[cust.service_ends > 0]
        unserved = cust.loc[(cust.service_ends == 0) & (cust.arrival_time <= time_max)]  # Ignore customers generated after closing
        departures = logs.loc[logs.event == 'Service_start']

        run_rows.append({
            'Day': i + 1,
            'Mean wait (min)': served.waiting_time_queue.mean() * 60,
            '90th pct wait (min)': served.waiting_time_queue.quantile(0.9) * 60,
            'Max wait (min)': served.waiting_time_queue.max() * 60,
            'Served': len(served),
            'Not served': len(unserved),
            'Departures': int((departures.station == 'la_Plagne').sum()),  # Both cabins leave together: count one station
            'Cabin fill rate': departures.l_service.mean() / seats,
            'Wind stops': int((logs.event == 'Delay').sum()),
            'Wind downtime (min)': windy_minutes(wind, time_min, time_max),
        })

        for s in STATIONS:
            s_served = served.loc[served.station == s]
            s_deps = departures.loc[departures.station == s]
            station_rows.append({
                'Day': i + 1,
                'Station': STATION_LABELS[s],
                'Mean wait (min)': s_served.waiting_time_queue.mean() * 60,
                'Served': len(s_served),
                'Not served': int((unserved.station == s).sum()),
                'Cabin fill rate': s_deps.l_service.mean() / seats,
            })
            waits[s].append(s_served.waiting_time_queue.to_numpy() * 60)
            fills.append(pd.DataFrame({'Station': STATION_LABELS[s], 'fill': s_deps.l_service.to_numpy() / seats}))

            # Mean wait by arrival time (15-minute bins)
            arrival_bin = np.floor(s_served.arrival_time * 4) / 4
            g = s_served.waiting_time_queue.groupby(arrival_bin).agg(['sum', 'count'])
            wait_by_hour.append(g.assign(Station=STATION_LABELS[s]).rename_axis('hour').reset_index())

            # Queue length sampled every 5 minutes (state after the last event before each grid time)
            s_logs = logs.loc[(logs.station == s) & logs.event.isin(['Arrival', 'Service_start']), ['time', 'l_queue']].sort_values('time')
            sampled = pd.merge_asof(pd.DataFrame({'time': grid}), s_logs, on='time', direction='backward').fillna({'l_queue': 0})
            queue_by_hour.append(sampled.assign(Station=STATION_LABELS[s]))

    # Distribution of queue waiting time, as share of served customers per 1-minute bin
    all_waits = np.concatenate([np.concatenate(w) for w in waits.values()])
    top = max(1, int(np.ceil(np.percentile(all_waits, 99.5)))) if all_waits.size else 1
    bins = np.arange(0, top + 1, 1)
    hist = []
    for s, w in waits.items():
        w = np.concatenate(w)
        counts, _ = np.histogram(np.clip(w, 0, top - 1e-9), bins=bins)
        hist.append(pd.DataFrame({'Wait (min)': bins[:-1], 'Share': counts / max(1, w.size), 'Station': STATION_LABELS[s]}))

    wbh = pd.concat(wait_by_hour).groupby(['Station', 'hour'], as_index=False)[['sum', 'count']].sum()
    wbh['Mean wait (min)'] = wbh['sum'] / wbh['count'] * 60
    wbh['Time'] = wbh.hour.map(clock)

    qbh = pd.concat(queue_by_hour).groupby(['Station', 'time'], as_index=False).l_queue.mean()
    qbh = qbh.rename(columns={'time': 'hour', 'l_queue': 'People waiting'})
    qbh['Time'] = qbh.hour.map(clock)

    fill = pd.concat(fills)
    fill['Fill bin'] = np.minimum(np.floor(fill.fill * 10) / 10, 0.9)  # 10% bins, a full cabin falls in the 90-100% bin
    fill_hist = fill.groupby(['Station', 'Fill bin']).size().rename('Departures').reset_index()
    fill_hist['Departures'] = fill_hist.Departures / n_runs
    fill_hist['Range'] = fill_hist['Fill bin'].map(lambda b: f"{b:.0%}–{b + 0.1:.0%}")

    return {
        'runs': pd.DataFrame(run_rows),
        'stations': pd.DataFrame(station_rows),
        'wait_hist': pd.concat(hist, ignore_index=True),
        'wait_by_hour': wbh[['Station', 'hour', 'Time', 'Mean wait (min)']],
        'queue_by_hour': qbh,
        'fill_hist': fill_hist,
    }


# ----------------------------- Charts -----------------------------

def peak_layer(peaks):
    if not peaks:
        return None
    df = pd.DataFrame(peaks, columns=['start', 'end'])
    df['Label'] = df.start.map(clock) + '–' + df.end.map(clock)
    return alt.Chart(df).mark_rect(color=PEAK_COLOR, opacity=0.12).encode(
        x='start:Q', x2='end:Q', tooltip=[alt.Tooltip('Label:N', title='Peak hours')])


def station_lines(df, x, y, x_title, y_title, peaks=None, x_axis=CLOCK_AXIS, tooltip_x='Time:N', interpolate='linear'):
    """Line per station with a hover crosshair and tooltip."""
    hover = alt.selection_point(fields=[x], nearest=True, on='pointerover', empty=False, clear='pointerout')
    base = alt.Chart(df).encode(
        x=alt.X(f'{x}:Q', title=x_title, axis=x_axis, scale=alt.Scale(nice=False)),
        y=alt.Y(f'{y}:Q', title=y_title),
        color=alt.Color('Station:N', scale=STATION_SCALE, legend=alt.Legend(orient='top', title=None)),
    )
    lines = base.mark_line(strokeWidth=2, interpolate=interpolate)
    points = base.mark_point(size=70, filled=True, opacity=1).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[tooltip_x, 'Station:N', alt.Tooltip(f'{y}:Q', format='.1f')],
    ).add_params(hover)
    crosshair = alt.Chart(df).mark_rule(color=PEAK_COLOR, strokeWidth=1).encode(x=f'{x}:Q').transform_filter(hover)
    layers = [lines, crosshair, points]
    if peaks:
        layers.insert(0, peak_layer(peaks))
    return alt.layer(*layers).properties(height=320)


def grouped_bars(df, x, y, x_title, y_title, y_format):
    return alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(f'{x}:N', title=x_title, sort=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('Station:N', scale=alt.Scale(paddingInner=0.08)),
        y=alt.Y(f'{y}:Q', title=y_title),
        color=alt.Color('Station:N', scale=STATION_SCALE, legend=alt.Legend(orient='top', title=None)),
        tooltip=[alt.Tooltip(f'{x}:N', title=x_title), 'Station:N', alt.Tooltip(f'{y}:Q', format=y_format)],
    ).properties(height=320)


def rule_bars(df, value, title, fmt, highlight):
    """Horizontal bars comparing disciplines on one measure; the selected discipline is emphasised."""
    base = alt.Chart(df).encode(
        y=alt.Y('Discipline:N', sort=None, title=None),
        x=alt.X(f'{value}:Q', title=title),
        tooltip=['Discipline:N', alt.Tooltip(f'{value}:Q', format=fmt)],
    )
    bars = base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        color=alt.condition(alt.datum.Discipline == RULE_SHORT[highlight], alt.value(BAR_COLOR), alt.value('#9dc8f7')))
    labels = base.mark_text(align='left', dx=4).encode(text=alt.Text(f'{value}:Q', format=fmt))
    return (bars + labels).properties(height=220)


# ----------------------------- Sidebar: parameters -----------------------------

with st.sidebar:
    st.header("Queuing discipline")
    rule = st.selectbox("Departure rule", QUEUING_DISCIPLINES, format_func=lambda r: RULE_SHORT[r],
                        help="\n\n".join(f"**{RULE_SHORT[r]}**: {RULE_LABELS[r].split(': ', 1)[1]}" for r in QUEUING_DISCIPLINES))
    st.caption(RULE_LABELS[rule])
    queue_station = st.radio("Station whose queue decides departures", STATIONS, format_func=STATION_LABELS.get, horizontal=True,
                             help="Used by the 'Queue max (station)' rules.")
    max_wait_min = st.number_input("Wait limit before leaving anyway (min)", min_value=0.5, max_value=240.0, value=10.0, step=0.5,
                                   help="Used by the '+ time' rules: the cabin leaves after this long even if the queue is not full.")

    st.header("Lift")
    seats = st.number_input("Cabin capacity (people)", min_value=1, max_value=2000, value=200, step=10)
    trip_min = st.number_input("Trip duration (min)", min_value=0.5, max_value=60.0, value=5.0, step=0.5,
                               help="Time between a departure and the cabin being ready to leave again.")
    time_min, time_max = st.slider("Opening hours", min_value=5.0, max_value=22.0, value=(9.0, 17.0), step=0.25,
                                   help="Skiers start arriving 15 minutes before opening.")
    st.caption(f"Open {clock(time_min)} to {clock(time_max)}")

    st.header("Arrivals (per station)")
    lamb = st.number_input("Off-peak arrivals per hour", min_value=1, max_value=20000, value=700, step=50)
    use_peaks = st.toggle("Peak hours", value=True)
    peak_lamb, peaks = None, []
    if use_peaks:
        peak_lamb = st.number_input("Peak arrivals per hour", min_value=1, max_value=20000, value=1500, step=50)
        peak_table = st.data_editor(
            pd.DataFrame({'Start (h)': [9.5, 13.0, 16.0], 'End (h)': [10.5, 14.0, 17.0]}),
            num_rows='dynamic', hide_index=True, key='peaks',
            column_config={c: st.column_config.NumberColumn(c, min_value=0.0, max_value=24.0, step=0.25, format="%.2f")
                           for c in ['Start (h)', 'End (h)']},
        )
        peaks = [(float(a), float(b)) for a, b in peak_table.dropna().itertuples(index=False)]

    st.header("Wind")
    use_wind = st.toggle("Wind stops the lift", value=True)
    calm_h, windy_min = 10.0, 67.5
    if use_wind:
        calm_h = st.number_input("Average calm spell (hours)", min_value=0.1, max_value=100.0, value=10.0, step=0.5)
        windy_min = st.number_input("Average windy spell (min)", min_value=1.0, max_value=600.0, value=67.5, step=5.0)
        st.caption(f"The lift is stopped about {windy_min / 60 / (calm_h + windy_min / 60):.0%} of the time in the long run.")

    st.header("Simulation")
    n_runs = st.slider("Simulated days", min_value=1, max_value=300, value=30,
                       help="Each day is an independent simulation. More days give more stable averages but take longer.")
    seed = st.number_input("Random seed", min_value=0, max_value=10**9, value=41, step=1,
                           help="Same seed and settings give the same results.")
    compare = st.checkbox("Also compare all disciplines", value=False,
                          help="Runs every rule with the same settings and seed. Takes about five times longer.")
    run_clicked = st.button("Run simulation", type="primary", width="stretch")

# ----------------------------- Validation -----------------------------

errors = []
if time_max <= time_min:
    errors.append("Closing time must be after opening time.")
for a, b in peaks:
    if b <= a:
        errors.append(f"Peak {clock(a)}–{clock(b)}: the end must be after the start.")

params = {
    'lamb': float(lamb),
    'seats': int(seats),
    'mu': trip_min / 60,
    'time_min': float(time_min),
    'time_max': float(time_max),
    'peak_hours': peaks or None,
    'peak_lamb': float(peak_lamb) if peaks else None,
    'malfunction_args': {'alpha': 1 / calm_h, 'beta': 60 / windy_min} if use_wind else None,
    'max_wait': max_wait_min / 60,
    'queue_station': queue_station,
}
config = {'params': params, 'rule': rule, 'n_runs': int(n_runs), 'seed': int(seed), 'compare': compare}

if run_clicked:
    if errors:
        for e in errors:
            st.sidebar.error(e)
    else:
        st.session_state['config'] = config

# ----------------------------- Main page -----------------------------

st.title("🚡 Vanoise Express simulator")
st.write("The Vanoise Express links La Plagne and Les Arcs with two cabins that leave both stations at the same time. "
         "Choose a departure rule and the lift, arrival and wind settings in the sidebar, then press **Run simulation**.")

if 'config' not in st.session_state:
    st.info("Set the parameters in the sidebar and press **Run simulation**.")
    st.stop()

cfg = st.session_state['config']
if cfg != config:
    st.warning("The sidebar settings changed since the last run. Press **Run simulation** to update the results.")

p, cfg_rule = cfg['params'], cfg['rule']
with st.spinner(f"Simulating {cfg['n_runs']} days with the '{RULE_SHORT[cfg_rule]}' rule..."):
    res = simulate(p, cfg_rule, cfg['n_runs'], cfg['seed'])
runs = res['runs']

st.subheader(f"{RULE_SHORT[cfg_rule]}, averaged over {cfg['n_runs']} simulated day{'s' if cfg['n_runs'] > 1 else ''}")
st.caption(RULE_LABELS[cfg_rule].split(': ', 1)[1].capitalize()
           + (f" (deciding station: {STATION_LABELS[p['queue_station']]})" if 'station' in cfg_rule else "")
           + (f" (wait limit: {p['max_wait'] * 60:g} min)" if cfg_rule.endswith('_and_time') else ""))

def spread(col, fmt):
    return f"Day-to-day range: {fmt.format(runs[col].min())} to {fmt.format(runs[col].max())}" if len(runs) > 1 else None

k = st.columns(6)
k[0].metric("Mean wait in queue", f"{runs['Mean wait (min)'].mean():.1f} min", help=spread('Mean wait (min)', '{:.1f} min'))
k[1].metric("90% of skiers wait less than", f"{runs['90th pct wait (min)'].mean():.1f} min", help=spread('90th pct wait (min)', '{:.1f} min'))
k[2].metric("Skiers carried per day", f"{runs['Served'].mean():,.0f}", help=spread('Served', '{:,.0f}'))
k[3].metric("Left waiting at closing", f"{runs['Not served'].mean():,.0f}", help=spread('Not served', '{:,.0f}'))
k[4].metric("Average cabin fill", f"{runs['Cabin fill rate'].mean():.0%}", help=spread('Cabin fill rate', '{:.0%}'))
k[5].metric("Wind downtime per day", f"{runs['Wind downtime (min)'].mean():.0f} min", help=spread('Wind downtime (min)', '{:.0f} min'))

tabs = st.tabs(["Waiting times", "Queues during the day", "Cabin usage", "Per station"]
               + (["Compare disciplines"] if cfg['compare'] else []) + ["Data"])

with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Mean wait by time of arrival**")
        st.altair_chart(station_lines(res['wait_by_hour'], 'hour', 'Mean wait (min)', 'Arrival time', 'Mean wait (min)',
                                      peaks=p['peak_hours']), width="stretch")
        st.caption("Grey bands are peak hours. Each point averages skiers arriving in a 15-minute window.")
    with c2:
        st.markdown("**How long skiers wait**")
        hist = res['wait_hist'].assign(Share=lambda d: d.Share * 100, Label=lambda d: d['Wait (min)'].astype(int).astype(str) + '–' + (d['Wait (min)'] + 1).astype(int).astype(str) + ' min')
        st.altair_chart(station_lines(hist, 'Wait (min)', 'Share', 'Wait in queue (min)', '% of skiers',
                                      x_axis=alt.Axis(), tooltip_x=alt.Tooltip('Label:N', title='Wait'), interpolate='step-after'),
                        width="stretch")
        st.caption("Share of carried skiers in each 1-minute waiting band.")

with tabs[1]:
    st.markdown("**People waiting at each station**")
    st.altair_chart(station_lines(res['queue_by_hour'], 'hour', 'People waiting', 'Time of day', 'People waiting',
                                  peaks=p['peak_hours']), width="stretch")
    st.caption(f"Average queue length sampled every 5 minutes. A cabin holds {p['seats']} people.")

with tabs[2]:
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("**How full the cabins leave**")
        st.altair_chart(grouped_bars(res['fill_hist'], 'Range', 'Departures', 'Cabin fill', 'Departures per day', '.1f'), width="stretch")
    with c2:
        st.metric("Departures per day", f"{runs['Departures'].mean():.0f}")
        st.metric("Stops for wind per day", f"{runs['Wind stops'].mean():.1f}")
        st.caption("A wind stop is counted each time a departure is blocked by wind.")

with tabs[3]:
    per_station = res['stations'].groupby('Station', as_index=False)[['Mean wait (min)', 'Served', 'Not served', 'Cabin fill rate']].mean()
    st.dataframe(per_station, hide_index=True, width="stretch", column_config={
        'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
        'Served': st.column_config.NumberColumn("Carried per day", format="%d"),
        'Not served': st.column_config.NumberColumn("Left waiting at closing", format="%d"),
        'Cabin fill rate': st.column_config.NumberColumn("Average cabin fill", format="percent"),
    })

if cfg['compare']:
    with tabs[4]:
        rows = []
        bar = st.progress(0.0, text="Running every discipline...")
        for j, r in enumerate(QUEUING_DISCIPLINES):
            rr = simulate(p, r, cfg['n_runs'], cfg['seed'])['runs']
            rows.append({'Discipline': RULE_SHORT[r],
                         'Mean wait (min)': rr['Mean wait (min)'].mean(),
                         '90th pct wait (min)': rr['90th pct wait (min)'].mean(),
                         'Carried per day': rr['Served'].mean(),
                         'Left waiting at closing': rr['Not served'].mean(),
                         'Average cabin fill': rr['Cabin fill rate'].mean(),
                         'Departures per day': rr['Departures'].mean()})
            bar.progress((j + 1) / len(QUEUING_DISCIPLINES), text=f"Ran {RULE_SHORT[r]}")
        bar.empty()
        comp = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        c1.markdown("**Mean wait in queue (min)**")
        c1.altair_chart(rule_bars(comp, 'Mean wait (min)', 'Minutes', '.1f', cfg_rule), width="stretch")
        c2.markdown("**Skiers left waiting at closing**")
        c2.altair_chart(rule_bars(comp, 'Left waiting at closing', 'People per day', ',.0f', cfg_rule), width="stretch")
        st.dataframe(comp, hide_index=True, width="stretch", column_config={
            'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
            '90th pct wait (min)': st.column_config.NumberColumn(format="%.1f"),
            'Carried per day': st.column_config.NumberColumn(format="%d"),
            'Left waiting at closing': st.column_config.NumberColumn(format="%d"),
            'Average cabin fill': st.column_config.NumberColumn(format="percent"),
            'Departures per day': st.column_config.NumberColumn(format="%.0f"),
        })
        st.caption(f"All rules use the same settings and seed. Deciding station: {STATION_LABELS[p['queue_station']]}; "
                   f"wait limit: {p['max_wait'] * 60:g} min.")

with tabs[-1]:
    st.markdown("**One row per simulated day**")
    st.dataframe(runs, hide_index=True, width="stretch", column_config={
        'Cabin fill rate': st.column_config.NumberColumn(format="percent"),
        'Mean wait (min)': st.column_config.NumberColumn(format="%.1f"),
        '90th pct wait (min)': st.column_config.NumberColumn(format="%.1f"),
        'Max wait (min)': st.column_config.NumberColumn(format="%.1f"),
        'Wind downtime (min)': st.column_config.NumberColumn(format="%.0f"),
    })
    st.download_button("Download as CSV", runs.to_csv(index=False), file_name=f"vanoise_{cfg_rule}_{cfg['n_runs']}days.csv", mime="text/csv")
