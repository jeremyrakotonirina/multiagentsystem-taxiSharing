"""Simulation logic independent of the spatial topology: clock, demand, metrics."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, List, Optional

import mesa

from abstract import BaseDistrictType, BasePassengerState, BaseTaxiState, BaseUrbanMobilityModel, PositionType
from agents.passenger import PassengerAgent
from agents.taxi import TaxiAgent
from environment.cell import DistrictCell

MINUTES_PER_TICK = 2
TICKS_PER_HOUR = 60 / MINUTES_PER_TICK
TICKS_PER_DAY = int(24 * TICKS_PER_HOUR)

# Requests per hour and per district, by period of the day (before demand_scale)
HOURLY_RATES = {
    BaseDistrictType.RESIDENTIAL: {"morning_rush": 0.9, "day": 0.15, "evening_rush": 0.15, "night": 0.05},
    BaseDistrictType.BUSINESS: {"morning_rush": 0.15, "day": 0.15, "evening_rush": 1.1, "night": 0.0},
}
TO_OPPOSITE_ZONE = 0.8  # share of trips going to the other type of zone
OPPOSITE = {BaseDistrictType.RESIDENTIAL: BaseDistrictType.BUSINESS,
            BaseDistrictType.BUSINESS: BaseDistrictType.RESIDENTIAL}


def period_of(hour: float) -> str:
    """Period of the day, used to select the demand rates."""
    if hour < 6 or hour >= 22:
        return "night"
    if 7 <= hour < 9:
        return "morning_rush"
    if 17 <= hour < 19:
        return "evening_rush"
    return "day"


class UrbanMobilityModel(BaseUrbanMobilityModel[PositionType]):
    """Global simulation logic. Subclasses provide the spatial topology.

    The model plays the role of the environment: agents perceive and act only
    through its methods, and it delivers their messages.
    """

    def __init__(
        self,
        n_taxis: int = 20,
        max_capacity: int = 1,
        sharing: str = "none",        # "none", "on_route" or "detour"
        detour_ratio: float = 1.3,    # longest shared ride, as a ratio of the direct ride
        min_detour_ticks: int = 2,    # margin kept on short rides, where a ratio gives nothing
        max_pickup_delay: int = 5,    # ticks a booked pickup can be postponed
        demand_scale: float = 1.0,    # multiplies HOURLY_RATES
        cfp_radius: int = 3,          # initial search radius (in districts)
        offer_timeout: int = 2,       # CNP deadline, in ticks
        patience_ticks: int = 20,     # longest total wait a passenger accepts (40 min)
        tolerance_min: float = 1.2,   # passengers' own tolerance is drawn in this range
        tolerance_max: float = 1.6,
        seed: Optional[int] = None,
    ) -> None:
        """Create the city, the taxis and the data collector."""
        super().__init__(seed=seed)
        if sharing not in ("none", "on_route", "detour"):
            raise ValueError(f"unknown sharing mode: {sharing}")
        self.n_taxis = n_taxis
        self.max_capacity = max_capacity
        self.sharing = sharing
        self.detour_ratio = detour_ratio
        self.min_detour_ticks = min_detour_ticks
        self.max_pickup_delay = max_pickup_delay
        self.demand_scale = demand_scale
        self.cfp_radius = cfp_radius
        self.offer_timeout = offer_timeout
        self.patience_ticks = patience_ticks
        self.tolerance_min = tolerance_min
        self.tolerance_max = tolerance_max

        self.cell_agents: Dict[PositionType, DistrictCell] = {}
        self.total_pollution = 0
        self.trips: List[Dict] = []       # one record per finished request, served or abandoned
        self.refused_offers = 0

        self._init_topology()
        self.zones = {zone: [p for p, c in self.cell_agents.items() if c.district_type == zone]
                      for zone in OPPOSITE}
        self.trip_districts = self.zones[BaseDistrictType.RESIDENTIAL] + self.zones[BaseDistrictType.BUSINESS]
        for _ in range(n_taxis):
            TaxiAgent(self, self.space[self.random.choice(self.trip_districts)], max_capacity)

        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Hour": lambda m: m.current_hour,
                "WaitingPassengers": lambda m: m.count_waiting_passengers(),
                "Onboard": lambda m: sum(len(t.passengers) for t in m.taxis),
                "BusyTaxis": lambda m: sum(t.state != BaseTaxiState.IDLE for t in m.taxis),
                "ActiveJams": lambda m: m.count_congested_cells(),
                "TotalPollution": "total_pollution",
                "TripsDone": lambda m: m.count_trips(),
                "SharedTrips": lambda m: sum(t["shared"] for t in m.served_trips()),
                "Abandoned": lambda m: sum(t["abandoned"] for t in m.trips),
                "WaitLastHour": lambda m: m.wait_last_hour(),
            }
        )
        self.datacollector.collect(self)

    @abstractmethod
    def _init_topology(self) -> None:
        """Create the spatial topology (self.space) and fill self.cell_agents."""

    # ---------------- environment services ----------------

    @property
    def taxis(self):
        """All the taxi agents."""
        return self.agents_by_type.get(TaxiAgent, [])

    @property
    def current_hour(self) -> float:
        """Hour of the day between 0 and 24."""
        return (self.current_step % TICKS_PER_DAY) / TICKS_PER_HOUR

    def get_cell_agent(self, pos: PositionType) -> DistrictCell:
        """District located at pos."""
        return self.cell_agents[pos]

    def traversal_ticks(self, pos: PositionType) -> int:
        """Current time to cross the district at pos."""
        return self.cell_agents[pos].compute_traversal_ticks()

    def estimate_ticks_between(self, origin: PositionType, dest: PositionType) -> int:
        """Sum of traversal times along the route (current traffic)."""
        return sum(self.traversal_ticks(p) for p in self.plan_route(origin, dest))

    def direct_ride_ticks(self, origin: PositionType, dest: PositionType) -> int:
        """Ride alone from origin to dest: driving + 1 tick to alight."""
        return self.estimate_ticks_between(origin, dest) + 1

    def ride_limit(self, direct_ticks: int, ratio: Optional[float] = None) -> float:
        """Longest acceptable ride for a given direct ride.

        A pure ratio would allow no detour at all on short rides (1.3 x 2 ticks
        gives 0.6 extra tick), hence the minimum margin min_detour_ticks.
        """
        ratio = self.detour_ratio if ratio is None else ratio
        return max(direct_ticks * ratio, direct_ticks + self.min_detour_ticks)

    def add_pollution(self, units: int) -> None:
        """Add driving ticks to the city's total."""
        self.total_pollution += units

    def count_driving_taxis_at(self, pos: PositionType) -> int:
        """Taxis on a mission in a district: parked taxis are not traffic."""
        return sum(isinstance(a, TaxiAgent) and a.is_driving for a in self.get_agents_at(pos))

    def count_congested_cells(self) -> int:
        """Number of districts above their capacity."""
        return sum(cell.is_congested() for cell in self.cell_agents.values())

    def count_waiting_passengers(self) -> int:
        """Passengers still in the street, booked or not."""
        return sum(p.state != BasePassengerState.IN_TAXI
                   for p in self.agents_by_type.get(PassengerAgent, []))

    # ---------------- demand ----------------

    def spawn_passengers(self) -> None:
        """Daily demand: to work in the morning, back home in the evening."""
        period = period_of(self.current_hour)
        for zone, districts in self.zones.items():
            # Rates are per hour, so that demand does not depend on the tick length
            probability = HOURLY_RATES[zone][period] * self.demand_scale / TICKS_PER_HOUR
            for origin in districts:
                if self.random.random() < probability:
                    self._spawn_from(origin, zone)

    def _spawn_from(self, origin: PositionType, zone: BaseDistrictType) -> None:
        """Create a passenger at origin, with a destination and its own tolerance."""
        if self.random.random() < TO_OPPOSITE_ZONE:
            destination = self.random.choice(self.zones[OPPOSITE[zone]])
        else:
            destination = self.random.choice([p for p in self.trip_districts if p != origin])
        tolerance = self.random.uniform(self.tolerance_min, self.tolerance_max)
        PassengerAgent(self, origin, destination, tolerance_ratio=tolerance)

    # ---------------- metrics ----------------

    def record_trip(self, request_tick: int, wait: int, ride: int, direct: int,
                    shared: bool, satisfied: bool) -> None:
        """Store a finished trip. Durations are in ticks."""
        self.trips.append({"request_tick": request_tick, "end_tick": self.current_step,
                           "wait": wait, "ride": ride, "direct": direct, "shared": shared,
                           "satisfied": satisfied, "abandoned": False})

    def record_abandon(self, request_tick: int) -> None:
        """Store a passenger who gave up: its wait must count in the results."""
        self.trips.append({"request_tick": request_tick, "end_tick": self.current_step,
                           "wait": self.current_step - request_tick, "ride": None, "direct": None,
                           "shared": False, "satisfied": False, "abandoned": True})

    def record_refused_offers(self, count: int) -> None:
        """Count offers refused because the wait or the detour was too long."""
        self.refused_offers += count

    def served_trips(self) -> List[Dict]:
        """Trips that reached their destination."""
        return [t for t in self.trips if not t["abandoned"]]

    def count_trips(self) -> int:
        """Number of passengers served so far."""
        return len(self.served_trips())

    def wait_last_hour(self) -> float:
        """Mean wait of the requests finished in the last hour, abandons included."""
        horizon = self.current_step - TICKS_PER_HOUR
        recent = [t["wait"] for t in reversed(self.trips[-200:]) if t["end_tick"] >= horizon]
        return sum(recent) / len(recent) if recent else 0.0

    def unfinished_waits(self) -> List[int]:
        """Waits of the passengers still in the street when the simulation stops."""
        return [self.current_step - p.request_tick for p in self.agents_by_type.get(PassengerAgent, [])
                if p.state != BasePassengerState.IN_TAXI]

    # ---------------- runtime ----------------

    def step(self) -> None:
        """Advance one tick: new demand, then every agent once in random order.

        The random order avoids favouring some agents. Messages are delivered
        immediately but read at the receiver's next turn: this tick, or the next.
        """
        super().step()  # current_step += 1
        self.spawn_passengers()
        self.agents.shuffle_do("step")  # districts' step() is a no-op
        self.datacollector.collect(self)
