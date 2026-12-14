"""Passenger agent: calls a taxi through the Contract Net Protocol (CNP)"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from mesa.discrete_space import CellAgent

from abstract import BasePassengerAgent, BasePassengerState, MessageType, PositionType


class PassengerAgent(BasePassengerAgent[PositionType], CellAgent):
    """Commuter who broadcast a CFP and chooses the offer arriving the earliest

    Beliefs:
        offers          PROPOSE messages received for the current CFP
        cfp_tick        tick of the last CFP sent (None = not sent yet)
        cfp_radius      current search radius (grows if nobody answers)
        booked_taxi     taxi that accepted the ride
        late_offers     proposals received after the choice (to be rejected)
        booking_failed  the booked taxi cancelled (REFUSE after ACCEPT)
        tolerance_ratio longest ride this passenger accepts, as a ratio of the direct ride
    """

    def __init__(self, model: Any, origin: PositionType, destination: PositionType,
                 tolerance_ratio: float) -> None:
        """Create a passenger waiting in the street at origin."""
        super().__init__(model, origin, destination)
        self.cell = model.space[origin]
        self.tolerance_ratio = tolerance_ratio
        self.request_tick: int = model.current_step
        self.pickup_tick: Optional[int] = None
        # Reference for every detour: the ride alone, under the traffic of the request
        self.direct_ticks: int = model.direct_ride_ticks(origin, destination)

        self.offers: List = []
        self.late_offers: List = []
        self.cfp_tick: Optional[int] = None
        self.cfp_radius: int = model.cfp_radius
        self.booked_taxi = None
        self.got_pickup = False
        self.got_dropoff = False
        self.booking_failed = False
        self.shared = False  # told by the taxi at drop-off

    # ---------------- helpers (local reasoning) ----------------

    def accepts_ride(self, ride_ticks: int) -> bool:
        """True if this ride stays within the passenger's own detour tolerance."""
        return ride_ticks <= self.model.ride_limit(self.direct_ticks, self.tolerance_ratio)

    def accepts_offer(self, offer: dict) -> bool:
        """The ride must be tolerable and the total wait within the passenger's patience."""
        waited = self.model.current_step - self.request_tick
        return self.accepts_ride(offer["ride"]) and waited + offer["eta"] <= self.model.patience_ticks

    # ---------------- PRS cycle ----------------

    def perceive(self) -> None:
        """Sort the messages into beliefs. Offers accumulate until the CNP deadline."""
        super().perceive()  # flush mailbox into self.current_messages
        for msg in self.current_messages:
            if msg.performative == MessageType.PROPOSE:
                if self.state == BasePassengerState.WAITING_OFFERS:
                    self.offers.append(msg)
                else:
                    self.late_offers.append(msg)
            elif msg.performative == MessageType.INFORM and msg.sender is self.booked_taxi:
                event = msg.content.get("event")
                if event == "pickup":
                    self.got_pickup = True
                elif event == "dropoff":
                    self.got_dropoff = True
                    self.shared = msg.content.get("shared", False)
            elif (msg.performative == MessageType.REFUSE and msg.sender is self.booked_taxi
                  and self.state == BasePassengerState.WAITING_TAXI):
                self.booking_failed = True
            # other REFUSE: nothing to remember, the taxi is simply not an option

    def decide(self) -> Tuple:
        """Choose exactly one action according to the passenger's lifecycle state."""
        now = self.model.current_step
        if self.state == BasePassengerState.WAITING_OFFERS:
            # Patience only applies before booking: a booked taxi is on its way
            if now - self.request_tick > self.model.patience_ticks:
                return ("give_up",)
            if self.cfp_tick is None:
                return ("cfp",)
            if now - self.cfp_tick >= self.model.offer_timeout:  # CNP deadline
                acceptable = [m for m in self.offers if self.accepts_offer(m.content)]
                if acceptable:
                    # earliest arrival = waiting time + ride time announced by the taxi
                    best = min(acceptable, key=lambda m: m.content["eta"] + m.content["ride"])
                    return ("choose", best)
                if self.offers:
                    return ("reject_all",)  # every offer is too long a wait or detour
                return ("cfp_wider",)
            return ("wait",)

        # Late offers are rejected when nothing more urgent happens, to free the taxis
        if self.state == BasePassengerState.WAITING_TAXI:
            if self.booking_failed:
                return ("rebook",)
            if self.got_pickup:
                return ("board",)
        if self.state == BasePassengerState.IN_TAXI and self.got_dropoff:
            return ("alight",)
        if self.late_offers:
            return ("reject_late",)
        return ("wait",)

    def act(self, action: Tuple) -> None:
        """Execute the action chosen by decide().

        Sending several messages at once counts as one communicative action:
        answering all the bidders of a call for proposals.
        """
        kind = action[0]

        if kind in ("cfp", "cfp_wider"):
            if kind == "cfp_wider":  # nobody answered: search further away
                self.cfp_radius += self.model.cfp_radius
            for taxi in self.model.get_nearby_taxis(self.cell.coordinate, self.cfp_radius):
                self.send_message(taxi, MessageType.CFP,
                                  {"origin": self.origin, "destination": self.destination})
            self.cfp_tick = self.model.current_step

        elif kind == "choose":
            best = action[1]
            self.booked_taxi = best.sender
            self.send_message(best.sender, MessageType.ACCEPT,
                              {"origin": self.origin, "destination": self.destination})
            for msg in self.offers:
                if msg is not best:
                    self.send_message(msg.sender, MessageType.REJECT)
            self.offers = []
            self.state = BasePassengerState.WAITING_TAXI

        elif kind == "reject_all":
            for msg in self.offers:
                self.send_message(msg.sender, MessageType.REJECT)
            self.model.record_refused_offers(len(self.offers))
            self.offers = []
            self.cfp_tick = None  # new call next turn

        elif kind == "rebook":
            # the taxi cancelled: start a new call for proposals next turn
            self.booked_taxi = None
            self.booking_failed = False
            self.cfp_tick = None
            self.state = BasePassengerState.WAITING_OFFERS

        elif kind == "reject_late":
            for msg in self.late_offers:
                self.send_message(msg.sender, MessageType.REJECT)
            self.late_offers = []

        elif kind == "board":
            self.pickup_tick = self.model.current_step
            self.cell = None  # leaves the street, now inside the taxi
            self.state = BasePassengerState.IN_TAXI

        elif kind == "alight":
            self.state = BasePassengerState.ARRIVED
            ride = self.model.current_step - self.pickup_tick
            # Statistics go to the model: they do not exist once the agent is removed
            self.model.record_trip(
                request_tick=self.request_tick,
                wait=self.pickup_tick - self.request_tick,
                ride=ride,
                direct=self.direct_ticks,
                shared=self.shared,
                satisfied=self.accepts_ride(ride),
            )
            self.model.remove_agent_from_space(self)

        elif kind == "give_up":
            for msg in self.offers:
                self.send_message(msg.sender, MessageType.REJECT)
            self.model.record_abandon(self.request_tick)
            self.model.remove_agent_from_space(self)
