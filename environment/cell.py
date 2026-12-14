"""District: passive environment entity computing its traversal time."""

from abstract import BaseDistrictCell, BaseDistrictType, PositionType


class DistrictCell(BaseDistrictCell[PositionType]):
    """A district of the city. Districts are the grid cells, conceptually: they are
    not placed in the grid, but stored in model.cell_agents."""

    def __init__(self, model, pos: PositionType, district_type: BaseDistrictType,
                 max_capacity: int, base_traversal_cost: int,
                 congestion_penalty: float = 1.0) -> None:
        """Create a district with its capacity and its cost in ticks."""
        super().__init__(model, district_type, max_capacity, base_traversal_cost)
        self.pos = pos
        self.congestion_penalty = congestion_penalty
        self.history_traffic = 0

    def get_taxis_count(self) -> int:
        """Taxis on a mission here. Parked taxis are not traffic."""
        return self.model.count_driving_taxis_at(self.pos)

    def is_congested(self) -> bool:
        """True if more taxis are driving here than the district can absorb."""
        return self.get_taxis_count() > self.max_capacity

    def compute_traversal_ticks(self) -> int:
        """Ticks to cross the district: base cost + 1 tick per taxi above capacity."""
        excess = max(0, self.get_taxis_count() - self.max_capacity)
        return int(self.base_traversal_cost + excess * self.congestion_penalty)

    def record_crossing(self) -> None:
        """Count one taxi entering the district (traffic histogram)."""
        self.history_traffic += 1
