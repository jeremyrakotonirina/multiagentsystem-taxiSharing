"""Taxi agent: answers CFPs and drives along a planned list of stops

Three behaviours, chosen by model.sharing:
    "none"      one passenger at a time
    "on_route"  fixed route: only trips lying on it are shared (no detour)
    "detour"    the route is re-planned by inserting the new stops, as long as
                every accepted passenger stays within the duration that was promised
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from mesa.discrete_space import CellAgent

from abstract import BaseTaxiAgent, BaseTaxiState, MessageType, PositionType


class Stop:
    """A planned pickup or drop-off on the taxi's route."""

    def __init__(self, index: int, coord, passenger, event: str) -> None:
        """Create a stop for a passenger at a given position of the route."""
        # Absolute position in the planned route (the route may cross the same
        # district twice, so a coordinate alone is ambiguous).
        self.index = index
        self.coord = coord
        self.passenger = passenger
        self.event = event  # "pickup" or "dropoff"


class TaxiAgent(BaseTaxiAgent[PositionType], CellAgent):
    """Taxi driving district by district.

    FSM: IDLE -> PRE_BOOKED (proposal sent) -> TO_PASSENGER (accepted, empty)
         -> IN_TRANSIT (at least one passenger onboard) -> IDLE (no stop left)

    Beliefs:
        ticks_left      ticks still needed to cross the current district
        path            districts still to cross
        progress        absolute index of the current district in the planned route
        stops           pickups / drop-offs ordered along the route
        booked          passengers accepted but not yet picked up
        passengers      passengers onboard (from BaseTaxiAgent)
        deadlines       "detour" mode: latest pickup / drop-off tick promised to each passenger
        proposed_to     passenger we are waiting an answer from
        cfps            CFP messages received this turn
    """

    def __init__(self, model: Any, cell, max_capacity: int = 1) -> None:
        """Create an idle taxi parked in the given grid cell."""
        super().__init__(model, max_capacity=max_capacity)
        self.cell = cell
        self.ticks_left: int = 0
        self.path: List = []
        self.progress: int = 0
        self.stops: List[Stop] = []
        self.booked: List = []
        self.shared_with: set = set()  # passengers who shared the car at some point
        self.deadlines: Dict = {}      # passenger -> {"pickup": tick, "dropoff": tick}
        self.proposed_to = None
        self.proposal_tick: int = 0
        self.cfps: List = []
        self.accepted = None  # ACCEPT message received this turn

        # statistics: ticks spent driving (one unit of pollution each)
        self.ticks_empty = 0
        self.ticks_loaded = 0
        self.ticks_shared = 0

    # ---------------- helpers (local reasoning) ----------------

    @property
    def coord(self):
        """Current (x, y) position of the taxi."""
        return self.cell.coordinate

    @property
    def route(self) -> List:
        """Current district followed by the planned path."""
        return [self.coord] + self.path

    @property
    def is_driving(self) -> bool:
        """A parked taxi is not traffic: only taxis on a mission count."""
        return self.state in (BaseTaxiState.TO_PASSENGER, BaseTaxiState.IN_TRANSIT)

    def free_seats(self) -> int:
        """Seats left once onboard and booked passengers are counted."""
        return self.max_capacity - len(self.passengers) - len(self.booked)

    def can_take_request(self) -> bool:
        """True if the taxi may answer a CFP this turn.

        An idle taxi always can. A busy one only if sharing is enabled and a
        seat is left. Whether the trip really fits is checked by evaluate_request.
        """
        if self.proposed_to is not None:  # one negotiation at a time
            return False
        if self.state == BaseTaxiState.IDLE:
            return True
        return self.model.sharing != "none" and self.free_seats() > 0

    def estimate_ticks_to(self, target_pos) -> int:
        """Driving time from here to target_pos, under the current traffic."""
        return self.model.estimate_ticks_between(self.coord, target_pos)

    def choose_next_position(self, target_pos=None):
        """Next district: the route is already planned, we just follow it."""
        return self.path[0] if self.path else self.coord

    def stop_here(self) -> Optional[Stop]:
        """Next stop planned at the current route position (drop-offs first)."""
        # Compare route indexes, not coordinates: the route can pass through
        # the destination of a passenger before picking this passenger up.
        here = [s for s in self.stops if s.index == self.progress]
        # Dropping off first frees a seat for a pickup planned in the same district
        here.sort(key=lambda s: s.event != "dropoff")
        return here[0] if here else None

    def cancel_proposal(self) -> None:
        """Forget the pending proposal; a taxi with no mission becomes free again."""
        self.proposed_to = None
        if self.state == BaseTaxiState.PRE_BOOKED:
            self.state = BaseTaxiState.IDLE

    # ---------------- "on_route" sharing ----------------

    def match_on_route(self, origin, destination) -> Optional[Tuple[int, int]]:
        """Relative route indexes (i, j) of origin then destination, or None.

        This is the "no route change" rule: the trip is accepted only if the
        taxi already passes through origin and then, later, through destination.
        Only the first occurrence of origin is tried, which keeps the wait short.
        """
        route = self.route
        # origin may be the current district only if we are not about to leave it
        start = 0 if self.ticks_left > 0 else 1
        for i in range(start, len(route)):
            if route[i] == origin:
                for j in range(i + 1, len(route)):
                    if route[j] == destination:
                        return i, j
                return None
        return None

    def ticks_along_route(self, start: int, end: int) -> int:
        """Ticks from route index start to end, including the stops in between."""
        districts = sum(self.model.traversal_ticks(c) for c in self.path[start:end])
        stops = sum(1 for s in self.stops if self.progress + start <= s.index < self.progress + end)
        return districts + stops

    # ---------------- "detour" sharing: re-planning by stop insertion ----------------

    def simulate_plan(self, seq: List[Tuple]) -> Optional[Dict]:
        """Estimate a sequence of (coord, passenger, event) from the current position.

        Returns the path, the route index of each stop, the estimated tick of
        each stop and the finish tick; None if the seats are exceeded.
        """
        # Nothing is changed here: the plan is only estimated, so that several
        # candidates can be compared before choosing one.
        t = self.model.current_step + self.ticks_left  # finish crossing this district first
        pos, path, indexes, times = self.coord, [], [], {}
        load = len(self.passengers)
        for coord, passenger, event in seq:
            segment = self.model.plan_route(pos, coord)
            t += sum(self.model.traversal_ticks(c) for c in segment)
            path += segment
            pos = coord
            indexes.append(len(path))
            t += 1  # boarding / alighting takes one tick
            times[(passenger, event)] = t
            # Seats are checked at every stop, not only at the end of the tour
            load += 1 if event == "pickup" else -1
            if load > self.max_capacity:
                return None
        return {"path": path, "indexes": indexes, "times": times, "finish": t}

    def respects_deadlines(self, plan: Dict) -> bool:
        """No already accepted passenger is delayed beyond what we promised.

        A passenger already onboard has no "pickup" entry in the plan: only
        the drop-off deadline still applies.
        """
        for passenger, limits in self.deadlines.items():
            for event, limit in limits.items():
                eta = plan["times"].get((passenger, event))
                if eta is not None and eta > limit:
                    return False
        return True

    def best_insertion(self, passenger, origin, destination) -> Optional[Tuple]:
        """Cheapest way to insert (pickup, drop-off) into the current stop list.

        Tries every pair of positions (pickup before drop-off) and keeps the
        feasible plan that adds the fewest ticks to the whole tour.
        Returns (sequence, plan, added_ticks) or None.
        """
        current = [(s.coord, s.passenger, s.event) for s in self.stops]
        base = self.simulate_plan(current)
        max_ride = self.model.ride_limit(self.model.direct_ride_ticks(origin, destination))
        best = None
        # i = position of the pickup, j >= i = position of the drop-off. The order
        # of the existing stops is kept, so the search stays O(stops^2) plans.
        for i in range(len(current) + 1):
            for j in range(i, len(current) + 1):
                seq = (current[:i] + [(origin, passenger, "pickup")] + current[i:j]
                       + [(destination, passenger, "dropoff")] + current[j:])
                plan = self.simulate_plan(seq)
                if plan is None or not self.respects_deadlines(plan):
                    continue  # too many seats needed, or a promise would be broken
                times = plan["times"]
                if times[(passenger, "dropoff")] - times[(passenger, "pickup")] > max_ride:
                    continue  # the newcomer's own ride would be too long
                # Fewest extra ticks = least extra driving, hence least pollution
                added = plan["finish"] - base["finish"]
                if best is None or added < best[2]:
                    best = (seq, plan, added)
        return best

    def apply_plan(self, seq: List[Tuple], plan: Dict, new_passenger) -> None:
        """Replace the route by the new plan and promise deadlines to the newcomer."""
        self.path = plan["path"]
        self.progress = 0  # stop indexes of a new plan are relative to the current district
        self.stops = [Stop(idx, coord, p, event)
                      for (coord, p, event), idx in zip(seq, plan["indexes"])]
        pickup = plan["times"][(new_passenger, "pickup")]
        origin = next(c for c, p, e in seq if p is new_passenger and e == "pickup")
        destination = next(c for c, p, e in seq if p is new_passenger and e == "dropoff")
        # Promise: a limited pickup delay and a limited ride, computed from the
        # direct trip so that successive insertions cannot accumulate detours.
        self.deadlines[new_passenger] = {
            "pickup": pickup + self.model.max_pickup_delay,
            "dropoff": pickup + self.model.ride_limit(
                self.model.direct_ride_ticks(origin, destination)),
        }

    # ---------------- answering a CFP ----------------

    def evaluate_request(self, msg) -> Optional[Dict]:
        """Can we serve this CFP? Returns {eta, ride, cost} or None.

        eta and ride are announced to the passenger; cost is private and lets
        the taxi choose between several CFPs. All values are in ticks.
        """
        origin, destination = msg.content["origin"], msg.content["destination"]
        if self.model.sharing == "detour":
            found = self.best_insertion(msg.sender, origin, destination)
            if found is None:
                return None
            _, plan, added = found
            pickup = plan["times"][(msg.sender, "pickup")]
            return {"eta": pickup - self.model.current_step,
                    "ride": plan["times"][(msg.sender, "dropoff")] - pickup,
                    "cost": added}
        if self.state == BaseTaxiState.IDLE:  # "none" and "on_route": empty taxi
            eta = self.estimate_ticks_to(origin)
            ride = self.model.direct_ride_ticks(origin, destination)
            return {"eta": eta, "ride": ride, "cost": eta + ride}
        # "on_route" with a passenger: the extra driving is zero, hence cost 0
        match = self.match_on_route(origin, destination)
        if match is None:
            return None
        i, j = match
        return {"eta": self.ticks_left + self.ticks_along_route(0, i),
                "ride": self.ticks_along_route(i, j) + 1,
                "cost": 0}

    # ---------------- PRS cycle ----------------

    def perceive(self) -> None:
        """Sort the messages into beliefs. Only the taxi's own state is updated."""
        super().perceive()
        self.cfps = []
        self.accepted = None
        for msg in self.current_messages:
            if msg.performative == MessageType.CFP:
                self.cfps.append(msg)
            # ACCEPT and REJECT only count from the passenger of the pending
            # offer: an answer that comes after our timeout must be ignored.
            elif msg.performative == MessageType.ACCEPT and msg.sender is self.proposed_to:
                self.accepted = msg
            elif msg.performative == MessageType.REJECT and msg.sender is self.proposed_to:
                self.cancel_proposal()  # the offer is dead

        # Safety timeout: a passenger who left or never answers must not block
        # the taxi. The margin covers the passenger's own CNP deadline.
        if (self.proposed_to is not None and self.accepted is None
                and self.model.current_step - self.proposal_tick > self.model.offer_timeout + 2):
            self.cancel_proposal()

    def decide(self) -> Tuple:
        """Choose exactly one action. Rules are tried by decreasing priority."""
        # 1. A passenger accepted our proposal
        if self.accepted is not None:
            return ("accept_ride", self.accepted)

        # 2. Pickup / drop-off in the current district (once it is fully reached)
        if self.ticks_left == 0:
            stop = self.stop_here()
            if stop is not None:
                return (stop.event, stop)
            # 3. Follow the planned route
            if self.path:
                return ("move", self.choose_next_position())

        # 4. Answer calls for proposals (possible while crossing a district)
        # One proposal at a time: promising the same seat twice would force a
        # cancellation. The other CFPs get a REFUSE so nobody waits for us.
        if self.cfps:
            if self.can_take_request():
                offers = [(m, self.evaluate_request(m)) for m in self.cfps]
                offers = [(m, o) for m, o in offers if o is not None]
                if offers:
                    # serve the request that costs the fewest extra ticks
                    best, offer = min(offers, key=lambda mo: (mo[1]["cost"], mo[1]["eta"]))
                    others = [m for m in self.cfps if m is not best]
                    return ("answer_cfps", best, offer, others)
            return ("refuse_all", self.cfps)

        return ("wait",)

    def act(self, action: Tuple) -> None:
        """Execute the action chosen by decide(), then let time pass."""
        kind = action[0]

        if kind == "accept_ride":
            self._accept_ride(action[1])

        elif kind == "move":
            self._record_driving_tick()
            self.path.pop(0)
            self.progress += 1
            self.model.move_agent(self, action[1])
            # entering the district costs its traversal time (this tick included)
            self.ticks_left = self.model.traversal_ticks(self.coord) - 1
            return  # the tick is already counted above

        elif kind == "pickup":
            stop = action[1]
            self.stops.remove(stop)
            self.booked.remove(stop.passenger)
            self.passengers.append(stop.passenger)
            if len(self.passengers) >= 2:
                self.shared_with.update(self.passengers)  # used for the shared-trip metric
            # The passenger updates its own state when it reads this message
            self.send_message(stop.passenger, MessageType.INFORM, {"event": "pickup"})
            self.state = BaseTaxiState.IN_TRANSIT

        elif kind == "dropoff":
            stop = action[1]
            self.stops.remove(stop)
            self.passengers.remove(stop.passenger)
            shared = stop.passenger in self.shared_with
            self.shared_with.discard(stop.passenger)
            self.deadlines.pop(stop.passenger, None)
            self.send_message(stop.passenger, MessageType.INFORM,
                              {"event": "dropoff", "shared": shared})
            if not self.stops:
                self.path = []
                self.state = BaseTaxiState.IDLE
            elif not self.passengers:  # empty, but a booked passenger is still waiting
                self.state = BaseTaxiState.TO_PASSENGER

        elif kind == "answer_cfps":
            best, offer, others = action[1], action[2], action[3]
            # A busy taxi keeps its state: only an idle taxi becomes PRE_BOOKED
            self.send_message(best.sender, MessageType.PROPOSE,
                              {"eta": offer["eta"], "ride": offer["ride"]})
            for m in others:
                self.send_message(m.sender, MessageType.REFUSE)
            self.proposed_to = best.sender
            self.proposal_tick = self.model.current_step
            if self.state == BaseTaxiState.IDLE:
                self.state = BaseTaxiState.PRE_BOOKED

        elif kind == "refuse_all":
            for m in action[1]:
                self.send_message(m.sender, MessageType.REFUSE)

        self._time_passes()

    def _accept_ride(self, msg) -> None:
        """Add the passenger who answered ACCEPT to the route.

        The offer was computed some ticks ago: it is checked again, and the
        booking is cancelled if the taxi can no longer honour it.
        """
        passenger = msg.sender
        origin, destination = msg.content["origin"], msg.content["destination"]
        self.proposed_to = None

        if self.model.sharing == "detour":
            # re-plan with the current situation (we may have moved meanwhile)
            found = self.best_insertion(passenger, origin, destination)
            if found is None:
                self._cancel_booking(passenger)
                return
            self.apply_plan(found[0], found[1], passenger)

        elif self.state == BaseTaxiState.PRE_BOOKED:
            # first passenger: plan the route
            to_origin = self.model.plan_route(self.coord, origin)
            self.path = to_origin + self.model.plan_route(origin, destination)
            self.progress = 0
            self._add_stops(passenger, len(to_origin), len(self.path), origin, destination)

        else:
            match = self.match_on_route(origin, destination)
            if match is None or self.free_seats() <= 0:
                self._cancel_booking(passenger)
                return
            self._add_stops(passenger, match[0], match[1], origin, destination)

        self.booked.append(passenger)
        if self.state == BaseTaxiState.PRE_BOOKED:
            self.state = BaseTaxiState.TO_PASSENGER

    def _add_stops(self, passenger, i: int, j: int, origin, destination) -> None:
        """Add a pickup and a drop-off at relative route indexes i and j."""
        self.stops += [Stop(self.progress + i, origin, passenger, "pickup"),
                       Stop(self.progress + j, destination, passenger, "dropoff")]
        self.stops.sort(key=lambda s: (s.index, s.event != "dropoff"))

    def _cancel_booking(self, passenger) -> None:
        """We moved meanwhile and can no longer serve this passenger."""
        self.send_message(passenger, MessageType.REFUSE, {"reason": "no longer feasible"})
        if self.state == BaseTaxiState.PRE_BOOKED:
            self.state = BaseTaxiState.IDLE

    def _record_driving_tick(self) -> None:
        """Count one tick of driving: one unit of pollution for the city."""
        self.model.add_pollution(1)
        if not self.passengers:
            self.ticks_empty += 1
        else:
            self.ticks_loaded += 1
            if len(self.passengers) >= 2:
                self.ticks_shared += 1

    def _time_passes(self) -> None:
        """Crossing a district goes on while the driver talks or waits."""
        if self.ticks_left > 0:
            self._record_driving_tick()
            self.ticks_left -= 1
