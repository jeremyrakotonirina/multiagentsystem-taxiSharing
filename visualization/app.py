"""Solara interface of the simulation.

Launch from the project folder:   solara run visualization/app.py
Then open the URL printed in the terminal (usually http://localhost:8765).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import solara
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from mesa.visualization import SolaraViz, make_plot_component
from mesa.visualization.utils import update_counter

from abstract import BaseDistrictType, BaseTaxiState
from agents.passenger import PassengerAgent
from agents.taxi import TaxiAgent
from environment.grid_model import CityGridModel

DISTRICT_COLORS = {
    BaseDistrictType.RESIDENTIAL: "#c8e6c9",
    BaseDistrictType.BUSINESS: "#bbdefb",
    BaseDistrictType.HIGHWAY: "#cfd8dc",
}
CONGESTED_COLOR = "#ff8a80"
TAXI_COLORS = {
    BaseTaxiState.IDLE: "#2e7d32",
    BaseTaxiState.PRE_BOOKED: "#fbc02d",
    BaseTaxiState.TO_PASSENGER: "#0277bd",
    BaseTaxiState.IN_TRANSIT: "#c62828",
}
# Up to 4 taxis per district are drawn in separate quadrants
QUADRANTS = [(-0.22, 0.22), (0.22, 0.22), (-0.22, -0.22), (0.22, -0.22)]


def draw_district(ax, pos, cell, model) -> None:
    """Draw one district with its waiting passengers and its taxis."""
    x, y = pos
    color = CONGESTED_COLOR if cell.is_congested() else DISTRICT_COLORS[cell.district_type]
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="#90a4ae", lw=0.8))

    agents = model.get_agents_at(pos)
    waiting = sum(isinstance(a, PassengerAgent) for a in agents)  # onboard passengers left the grid
    if waiting:
        ax.scatter([x], [y], color="#e65100", marker="^", s=90, zorder=4, edgecolors="black")
        ax.text(x, y - 0.36, f"P:{waiting}", fontsize=7, weight="bold", color="#bf360c",
                ha="center", va="center", zorder=5)

    taxis = [a for a in agents if isinstance(a, TaxiAgent)]
    for i, taxi in enumerate(taxis[:4]):
        dx, dy = QUADRANTS[i] if len(taxis) > 1 else (0, 0)
        ax.scatter([x + dx], [y + dy], color=TAXI_COLORS[taxi.state], marker="o", s=210,
                   zorder=6, edgecolors="white", lw=0.8)
        ax.text(x + dx, y + dy, f"{len(taxi.passengers)}/{taxi.max_capacity}", fontsize=6.5,
                weight="bold", color="white", ha="center", va="center", zorder=7)
    if len(taxis) > 4:
        ax.text(x + 0.32, y - 0.38, f"+{len(taxis) - 4}", fontsize=6.5, weight="bold",
                color="#b71c1c", ha="center", va="center", zorder=8)


def legend_handles():
    """Legend entries of the city map."""
    def taxi(color, label):
        return Line2D([], [], marker="o", color="none", markerfacecolor=color,
                      markeredgecolor="black", markersize=9, label=label)
    return [
        Patch(color=DISTRICT_COLORS[BaseDistrictType.RESIDENTIAL], label="Residential"),
        Patch(color=DISTRICT_COLORS[BaseDistrictType.BUSINESS], label="Business"),
        Patch(color=DISTRICT_COLORS[BaseDistrictType.HIGHWAY], label="Highway (fast)"),
        Patch(color=CONGESTED_COLOR, label="Congested"),
        Line2D([], [], marker="^", color="none", markerfacecolor="#e65100",
               markeredgecolor="black", markersize=9, label="Waiting passengers"),
        taxi(TAXI_COLORS[BaseTaxiState.IDLE], "Taxi idle"),
        taxi(TAXI_COLORS[BaseTaxiState.PRE_BOOKED], "Taxi negotiating"),
        taxi(TAXI_COLORS[BaseTaxiState.TO_PASSENGER], "Taxi going to a pickup"),
        taxi(TAXI_COLORS[BaseTaxiState.IN_TRANSIT], "Taxi carrying (onboard/seats)"),
    ]


@solara.component
def FleetMap(model):
    """City map: passengers onboard / seats are written on each taxi."""
    update_counter.get()  # redraw at each step
    fig = Figure(figsize=(6.6, 4.4))
    ax, ax_legend = fig.subplots(1, 2, width_ratios=[1.7, 1])
    for pos, cell in model.cell_agents.items():
        draw_district(ax, pos, cell, model)
    hour = model.current_hour
    ax.set_title(f"{int(hour):02d}:{int(hour % 1 * 60):02d} | sharing: {model.sharing}",
                 fontsize=10, weight="bold")
    ax.set_xlim(-0.5, model.width - 0.5)
    ax.set_ylim(-0.5, model.height - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(model.width))
    ax.set_yticks(range(model.height))
    ax_legend.axis("off")
    ax_legend.legend(handles=legend_handles(), loc="center left", frameon=False, fontsize=8)
    fig.tight_layout()
    solara.FigureMatplotlib(fig)


@solara.component
def TrafficHistogram(model):
    """How evenly the traffic is spread over the districts."""
    update_counter.get()  # redraw at each step
    fig = Figure(figsize=(5, 3.2))
    ax = fig.subplots()
    ax.hist([c.history_traffic for c in model.cell_agents.values()], bins=10,
            color="#2a78d6", edgecolor="white")
    ax.set_title("Crossings per district", fontsize=10, weight="bold")
    ax.set_xlabel("Taxi crossings since midnight")
    ax.set_ylabel("Districts")
    fig.tight_layout()
    solara.FigureMatplotlib(fig)


# Parameters shown in the interface: they apply after a click on Reset
model_params = {
    "n_taxis": {"type": "SliderInt", "value": 20, "label": "Number of taxis", "min": 5, "max": 50, "step": 1},
    "max_capacity": {"type": "SliderInt", "value": 2, "label": "Seats per taxi", "min": 1, "max": 4, "step": 1},
    "sharing": {"type": "Select", "value": "detour", "label": "Sharing mode",
                "values": ["none", "on_route", "detour"]},
    "detour_ratio": {"type": "SliderFloat", "value": 1.3, "label": "Max ride / direct ride",
                     "min": 1.0, "max": 2.0, "step": 0.1},
    "demand_scale": {"type": "SliderFloat", "value": 1.0, "label": "Demand scale",
                     "min": 0.2, "max": 3.0, "step": 0.1},
    "cfp_radius": {"type": "SliderInt", "value": 3, "label": "CFP radius", "min": 1, "max": 10, "step": 1},
    "patience_ticks": {"type": "SliderInt", "value": 20, "label": "Patience (ticks)",
                       "min": 5, "max": 60, "step": 5},
}

# (component, page): page 0 follows the day, page 1 shows the totals
components = [
    (FleetMap, 0),
    make_plot_component({"WaitingPassengers": "#eb6834", "Onboard": "#2a78d6", "BusyTaxis": "#1baf7a"}),
    make_plot_component({"WaitLastHour": "#2a78d6"}),
    make_plot_component({"TripsDone": "#1baf7a", "SharedTrips": "#eda100", "Abandoned": "#eb6834"}, page=1),
    make_plot_component({"TotalPollution": "#2a78d6"}, page=1),
    (TrafficHistogram, 1),
]

model = CityGridModel(max_capacity=2, sharing="detour")

page = SolaraViz(model, components=components, model_params=model_params,
                 name="City taxi sharing")
page  # noqa: B018  (Solara picks up the `page` variable)
