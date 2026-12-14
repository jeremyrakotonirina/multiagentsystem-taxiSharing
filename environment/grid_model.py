"""Grid city: one cell = one district."""

from typing import List, Tuple

from mesa.discrete_space import OrthogonalVonNeumannGrid

from abstract import BaseDistrictType
from environment.base_model import UrbanMobilityModel
from environment.cell import DistrictCell
from agents.taxi import TaxiAgent

Coord = Tuple[int, int]

# (base traversal cost in ticks, number of driving taxis before congestion starts)
DISTRICT_PARAMS = {
    BaseDistrictType.HIGHWAY: (1, 4),
    BaseDistrictType.RESIDENTIAL: (2, 2),
    BaseDistrictType.BUSINESS: (2, 2),
}


def manhattan(a: Coord, b: Coord) -> int:
    """Distance in districts: taxis cannot drive diagonally."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class CityGridModel(UrbanMobilityModel[Coord]):
    """City layout: central cross of highways, residential west, business east."""

    def __init__(self, width: int = 10, height: int = 10, **kwargs) -> None:
        """Create the city. kwargs are the parameters of UrbanMobilityModel."""
        # Set first: the parent constructor builds the grid from these values
        self.width = width
        self.height = height
        super().__init__(**kwargs)

    def _init_topology(self) -> None:
        """Create the grid and one DistrictCell per cell."""
        # Cells accept several agents by default, like Mesa's MultiGrid
        self.space = OrthogonalVonNeumannGrid((self.width, self.height), torus=False, random=self.random)
        for cell in self.space.all_cells:
            pos = cell.coordinate
            zone = self._zone_of(pos)
            cost, capacity = DISTRICT_PARAMS[zone]
            self.cell_agents[pos] = DistrictCell(self, pos, zone, capacity, cost)

    def _zone_of(self, pos: Coord) -> BaseDistrictType:
        """Type of a district. Homes and offices are apart, which creates daily flows."""
        x, y = pos
        if x == self.width // 2 or y == self.height // 2:
            return BaseDistrictType.HIGHWAY
        return BaseDistrictType.RESIDENTIAL if x < self.width // 2 else BaseDistrictType.BUSINESS

    def move_agent(self, agent, next_pos: Coord) -> None:
        """Move an agent to a district and count the crossing."""
        agent.cell = self.space[next_pos]
        self.cell_agents[next_pos].record_crossing()

    def remove_agent_from_space(self, agent) -> None:
        """Remove an agent from the grid and from the simulation."""
        agent.remove()

    def get_agents_at(self, pos: Coord) -> List:
        """Agents located in a district (onboard passengers have left the grid)."""
        return list(self.space[pos].agents)

    def get_nearby_taxis(self, pos: Coord, radius: int) -> List[TaxiAgent]:
        """Environment-level 'yellow pages': taxis within a Manhattan radius."""
        return [t for t in self.taxis if manhattan(t.coord, pos) <= radius]

    def plan_route(self, origin: Coord, dest: Coord) -> List[Coord]:
        """Manhattan route: along x first, then along y.

        The route is deterministic, so a taxi can estimate a whole plan before
        driving it: this is what stop insertion relies on. Its price is that
        taxis do not look for highways or avoid congestion.
        """
        x, y = origin
        route = []
        while x != dest[0]:
            x += 1 if dest[0] > x else -1
            route.append((x, y))
        while y != dest[1]:
            y += 1 if dest[1] > y else -1
            route.append((x, y))
        return route
