"""Batch experiments: compare the fleet configurations over many simulated days.

Three experiments, each on SEEDS days. Results are written to results/.

    scenarios    the fleet configurations, at two demand levels
                 -> summary.csv (mean, sd), differences.csv (paired with the baseline)
    ratio        how far detours can go: detour_ratio from 1.1 to 2.0
                 -> study_ratio.csv
    sensitivity  do the conclusions depend on the patience or on the fleet size?
                 -> study_patience.csv, study_taxis.csv

Traffic is measured by the time taxis spend driving. Congested districts are
also reported, but they stay close to zero with these parameters, so they
cannot be used to compare the scenarios.

Usage:  python run.py                  # everything (about 4 minutes)
        python run.py ratio            # only the listed experiments
"""

import statistics as st
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", category=FutureWarning)

from environment.base_model import MINUTES_PER_TICK, TICKS_PER_DAY, TICKS_PER_HOUR
from environment.grid_model import CityGridModel

SEEDS = range(30)
DEMANDS = (1.0, 1.5)
BASELINE = "No sharing"
OUTPUT = Path(__file__).resolve().parent / "results"

# (name, parameters, color, line style): colors follow the entity, in a fixed order
SCENARIOS = [
    ("No sharing", dict(max_capacity=1, sharing="none"), "#2a78d6", "-"),
    ("On route, 2 seats", dict(max_capacity=2, sharing="on_route"), "#eb6834", "--"),
    ("Detour, 2 seats", dict(max_capacity=2, sharing="detour"), "#1baf7a", "-"),
    ("Detour, 4 seats", dict(max_capacity=4, sharing="detour"), "#eda100", "--"),
    ("30 taxis, no sharing", dict(n_taxis=30, max_capacity=1, sharing="none"), "#6250d6", ":"),
]

# Series of the two studies: same names and colors as in SCENARIOS
NO_SHARING = ("No sharing", dict(max_capacity=1, sharing="none"), "#2a78d6")
SHARING = ("Detour, 2 seats", dict(max_capacity=2, sharing="detour"), "#1baf7a")

RATIOS = (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0)
PATIENCES = (10, 15, 20, 30, 40)     # in ticks: 20 to 80 minutes
FLEET_SIZES = (10, 15, 20, 25, 30, 40)

METRICS = {
    "requests": "Requests",
    "served_pct": "Served (%)",
    "shared_pct": "Shared rides (%)",
    "wait_min": "Wait (min)",
    "ride_min": "Ride (min)",
    "detour_pct": "Longer than direct (%)",
    "satisfied_pct": "Within tolerance (%)",
    "refused_per_100": "Offers refused per 100 requests",
    "pollution": "Pollution (driving ticks)",
    "traffic_hours": "Traffic (taxi-hours driven)",
    "peak_taxis": "Busy taxis at peak",
    "pollution_per_trip": "Pollution per served trip",
    "empty_pct": "Driving empty (%)",
    "jams": "Congested districts (mean)",
}


def run_day(params: dict, demand: float, seed: int):
    """Simulate one day. Returns its indicators and its time series."""
    model = CityGridModel(seed=seed, demand_scale=demand, **params)
    for _ in range(TICKS_PER_DAY):
        model.step()

    served = model.served_trips()
    unfinished = model.unfinished_waits()
    # every request that waited counts: served, abandoned, or still waiting at midnight
    waits = [t["wait"] for t in model.trips] + unfinished
    requests = len(model.trips) + len(unfinished)
    ride = sum(t["ride"] for t in served)
    direct = sum(t["direct"] for t in served)
    empty = sum(t.ticks_empty for t in model.taxis)
    driving = empty + sum(t.ticks_loaded for t in model.taxis)
    series = model.datacollector.get_model_vars_dataframe()

    hourly = pd.DataFrame(model.trips)
    hourly = hourly.assign(hour=(hourly["request_tick"] / TICKS_PER_HOUR).astype(int))
    hourly_wait = hourly.groupby("hour")["wait"].mean() * MINUTES_PER_TICK

    indicators = {
        "requests": requests,
        "served_pct": 100 * len(served) / requests,
        "shared_pct": 100 * sum(t["shared"] for t in served) / len(served),
        "wait_min": st.mean(waits) * MINUTES_PER_TICK,
        "ride_min": st.mean(t["ride"] for t in served) * MINUTES_PER_TICK,
        "detour_pct": 100 * (ride / direct - 1),
        "satisfied_pct": 100 * st.mean(t["satisfied"] for t in served),
        "refused_per_100": 100 * model.refused_offers / requests,
        "pollution": model.total_pollution,
        # Same measure as pollution, in a unit that speaks to the city council
        "traffic_hours": model.total_pollution * MINUTES_PER_TICK / 60,
        "peak_taxis": series["BusyTaxis"].max(),
        "pollution_per_trip": model.total_pollution / len(served),
        "empty_pct": 100 * empty / driving,
        "jams": series["ActiveJams"].mean(),
    }
    return indicators, series, hourly_wait


def run_all():
    """Run every scenario at every demand level, for every seed."""
    days, series, hourly = [], {}, {}
    for demand in DEMANDS:
        for name, params, _, _ in SCENARIOS:
            print(f"demand x{demand}: {name} ...", flush=True)
            for seed in SEEDS:
                indicators, day_series, day_hourly = run_day(params, demand, seed)
                days.append({"demand": demand, "scenario": name, "seed": seed, **indicators})
                series.setdefault((demand, name), []).append(day_series)
                hourly.setdefault((demand, name), []).append(day_hourly)
    return pd.DataFrame(days), series, hourly


def run_study(parameter: str, values: tuple, cases: list) -> pd.DataFrame:
    """Vary one parameter of the given cases, at normal demand, for every seed."""
    days = []
    for name, params, _ in cases:
        for value in values:
            print(f"{parameter}={value}: {name} ...", flush=True)
            for seed in SEEDS:
                indicators, _, _ = run_day({**params, parameter: value}, 1.0, seed)
                days.append({"case": name, parameter: value, "seed": seed, **indicators})
    return pd.DataFrame(days)


def write_study(days: pd.DataFrame, parameter: str, path: Path) -> None:
    """Write one row per case and value of the studied parameter (mean ± sd)."""
    grouped = days.groupby(["case", parameter], sort=False)[list(METRICS)]
    table = grouped.mean().round(2).astype(str) + " ± " + grouped.std().round(2).astype(str)
    table.rename(columns=METRICS).to_csv(path)
    print(table.rename(columns=METRICS).to_string())


def write_tables(days: pd.DataFrame) -> None:
    """Write the summary table and the differences with the baseline."""
    order = [s[0] for s in SCENARIOS]
    grouped = days.groupby(["demand", "scenario"], sort=False)[list(METRICS)]
    means, sds = grouped.mean(), grouped.std()
    summary = means.round(2).astype(str) + " ± " + sds.round(2).astype(str)
    summary.rename(columns=METRICS).to_csv(OUTPUT / "summary.csv")

    rows = []
    for demand in DEMANDS:
        base = days[(days.demand == demand) & (days.scenario == BASELINE)].set_index("seed")
        for name in order[1:]:
            other = days[(days.demand == demand) & (days.scenario == name)].set_index("seed")
            row = {"demand": demand, "scenario": name}
            for metric in ("served_pct", "wait_min", "ride_min", "pollution_per_trip"):
                # Paired comparison: same seed in both scenarios, day by day
                diff = other[metric] - base[metric]
                ci = 1.96 * diff.std() / np.sqrt(len(diff))  # 95% confidence interval
                row[METRICS[metric]] = f"{diff.mean():+.2f} ± {ci:.2f}"
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT / "differences.csv", index=False)
    print(summary.rename(columns=METRICS).T.to_string())
    print(pd.DataFrame(rows).to_string(index=False))


def style(ax) -> None:
    """Keep the grid and the axes discreet, so that the data stand out."""
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ad")
    ax.tick_params(colors="#52514e", length=0)


def plot_lines(curves: dict, ylabel: str, title: str, path: Path, x=None) -> None:
    """One line per scenario, against the hour of the day."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    for name, _, color, line in SCENARIOS:
        y = curves[name]
        ax.plot(x if x is not None else y.index, y, color=color, linestyle=line, linewidth=2, label=name)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(days: pd.DataFrame, demand: float, path: Path) -> None:
    """One small chart per indicator: each has its own scale."""
    shown = ["served_pct", "wait_min", "ride_min", "pollution_per_trip"]
    names = [s[0] for s in SCENARIOS]
    colors = [s[2] for s in SCENARIOS]
    data = days[days.demand == demand].groupby("scenario")[shown]
    means, sds = data.mean().loc[names], data.std().loc[names]

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), dpi=200, sharey=True)
    for ax, metric in zip(axes, shown):
        y = np.arange(len(names))
        ax.barh(y, means[metric], color=colors, height=0.62, xerr=sds[metric],
                error_kw=dict(ecolor="#52514e", elinewidth=1, capsize=2))
        for yi, m, s in zip(y, means[metric], sds[metric]):
            ax.text(m + s, yi, f"  {m:.1f}", va="center", fontsize=8, color="#0b0b0b")
        ax.set_title(METRICS[metric], loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xlim(0, (means[metric] + sds[metric]).max() * 1.25)
        ax.set_yticks(y, names, fontsize=8.5)
        style(ax)
        ax.grid(False, axis="y")
    axes[0].invert_yaxis()  # shared by all panels
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_study(days: pd.DataFrame, parameter: str, xlabel: str, shown: list,
               cases: list, path: Path, scale: float = 1) -> None:
    """One small chart per indicator against the studied parameter.

    The line is the mean over the seeds, the band one standard deviation.
    """
    fig, axes = plt.subplots(1, len(shown), figsize=(2.75 * len(shown), 3.1), dpi=200)
    for ax, metric in zip(axes, shown):
        for name, _, color in cases:
            data = days[days.case == name].groupby(parameter)[metric]
            mean, sd = data.mean(), data.std()
            x = mean.index * scale
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=color, linewidth=2, marker="o", markersize=4, label=name)
        ax.set_title(METRICS[metric], loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8.5)
        style(ax)
    if len(cases) > 1:  # the title of the figure names a single series otherwise
        axes[-1].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_scenarios() -> None:
    """Compare the fleet configurations."""
    days, series, hourly = run_all()
    days.to_csv(OUTPUT / "days.csv", index=False)
    write_tables(days)
    write_figures(days, series, hourly)


def run_ratio_study() -> None:
    """Acceptability: how long a ride can the taxis impose on the passengers?"""
    days = run_study("detour_ratio", RATIOS, [SHARING])
    write_study(days, "detour_ratio", OUTPUT / "study_ratio.csv")
    plot_study(days, "detour_ratio", "Max ride / direct ride",
               ["shared_pct", "pollution_per_trip", "ride_min", "satisfied_pct", "refused_per_100"],
               [SHARING], OUTPUT / "study_ratio.png")


def run_sensitivity() -> None:
    """Do the conclusions change with the patience or the fleet size?"""
    shown = ["served_pct", "wait_min", "traffic_hours", "pollution_per_trip"]
    cases = [NO_SHARING, SHARING]
    days = run_study("patience_ticks", PATIENCES, cases)
    write_study(days, "patience_ticks", OUTPUT / "study_patience.csv")
    plot_study(days, "patience_ticks", "Patience (min)", shown, cases,
               OUTPUT / "study_patience.png", scale=MINUTES_PER_TICK)
    days = run_study("n_taxis", FLEET_SIZES, cases)
    write_study(days, "n_taxis", OUTPUT / "study_taxis.csv")
    plot_study(days, "n_taxis", "Number of taxis", shown, cases, OUTPUT / "study_taxis.png")


def write_figures(days: pd.DataFrame, series: dict, hourly: dict) -> None:
    """Write the figures of the report, for each demand level."""
    hours = np.arange(TICKS_PER_DAY + 1) / TICKS_PER_HOUR
    for demand in DEMANDS:
        suffix = f"demand_{demand}".replace(".", "_")
        names = [s[0] for s in SCENARIOS]
        wait = {n: pd.concat(hourly[(demand, n)], axis=1).mean(axis=1).reindex(range(24)) for n in names}
        plot_lines(wait, "Mean wait (min)",
                   "Waiting time by hour of request (abandons included)",
                   OUTPUT / f"wait_by_hour_{suffix}.png")
        queue = {n: np.mean([s["WaitingPassengers"] for s in series[(demand, n)]], axis=0) for n in names}
        plot_lines(queue, "Passengers waiting", "Passengers waiting in the street",
                   OUTPUT / f"queue_{suffix}.png", x=hours)
        pollution = {n: np.mean([s["TotalPollution"] for s in series[(demand, n)]], axis=0) for n in names}
        plot_lines(pollution, "Driving ticks", "Cumulative pollution over the day",
                   OUTPUT / f"pollution_{suffix}.png", x=hours)
        plot_tradeoff(days, demand, OUTPUT / f"tradeoff_{suffix}.png")


EXPERIMENTS = {"scenarios": run_scenarios, "ratio": run_ratio_study, "sensitivity": run_sensitivity}

if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or EXPERIMENTS:
        EXPERIMENTS[name]()
    print(f"Results written to {OUTPUT}")
