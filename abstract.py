"""
Abstract Meta-Model for Multi-Agent Urban Mobility and Taxi-Sharing Simulations.

Provides generic base classes, type definitions, and communication primitives
independent of any spatial topology (ex: MultiGrid, NetworkGrid, GeoSpace)
or visualization library.

Design Patterns & MAS :
- Strict Encapsulation: Inter-agent interactions occur strictly through direct messaging (mailbox).
- Loop : perceive() -> decide() -> act().
- Genericity : PositionType is a TypeVar, allowing discrete grid coordinates, graph nodes,
  or continuous/geographic locations without modifying agent communication protocols.
"""

from __future__ import annotations # avoid errors when using type hints for classes defined later in the file
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, Generic, List, Optional, Tuple, TypeVar, Union # to support generic types and type hints

import mesa

# Generic type variable for spatial representation (e.g., Tuple[int, int] for grids,
# str/int for graph nodes, or Tuple[float, float] for geographic coordinates).
PositionType = TypeVar("PositionType")


# =====================================================================
# 1. EXTENSIBLE ENUMERATIONS
# =====================================================================

class BaseDistrictType(Enum):
    """Zoning categories for spatial entities.

    Extend or subclass this Enum to add domain-specific districts (ex. PARKING, INDUSTRIAL, SCHOOL)
    """
    RESIDENTIAL = "residential"
    BUSINESS = "business"
    HIGHWAY = "highway"


class BaseTaxiState(Enum):
    """Operational states defining the finite state machine (FSM) of a Taxi.

    Extend with custom operational states (ex. RECHARGING, REFUSING).
    """
    IDLE = "idle"
    PRE_BOOKED = "pre_booked"
    TO_PASSENGER = "to_passenger"
    IN_TRANSIT = "in_transit"


class BasePassengerState(Enum):
    """Lifecycle states of a Passenger agent during trip negotiation and transit.

    Extend with custom behavioral states (ex. CANCELLED, WALKING, WAITING_BUS).
    """
    WAITING_OFFERS = "waiting_offers"
    WAITING_TAXI = "waiting_taxi"
    IN_TAXI = "in_taxi"
    ARRIVED = "arrived"


class MessageType(Enum):
    """Standardized FIPA-ACL communicative performatives for negotiation (CNP).

    Extend with additional performatives (ex. INFORM, CANCEL, QUERY_IF).
    """
    CFP = "cfp"                       # Call For Proposals
    PROPOSE = "propose"               # Quotation submitted by an available taxi
    REFUSE = "refuse"                 # Rejection sent by a taxi
    ACCEPT = "accept-proposal"        # Proposal acceptance confirmation from passenger
    REJECT = "reject-proposal"        # Proposal decline notification to unselected bidders
    INFORM = "inform"                 # Informative message (arrival, completion)


# =====================================================================
# 2. COMMUNICATION LAYER (FIPA-ACL & MAILBOX)
# =====================================================================

class Message():
    """Standardized direct interaction message conforming to FIPA-ACL conventions.

    Attributes:
        sender (BaseCommunicatingAgent): Reference to the agent initiating the message.
        receiver (BaseCommunicatingAgent): Reference to the designated receiving agent.
        performative (MessageType): The illocutionary intent of the message.
        content (Dict[str, Any]): Structured payload dictionary (e.g., positions, ETAs, fares).
    """

    def __init__(
        self,
        sender: BaseCommunicatingAgent,
        receiver: BaseCommunicatingAgent,
        performative: MessageType,
        content: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize a direct FIPA-ACL message.

        Args:
            sender: The transmitting agent instance.
            receiver: The designated receiving agent instance.
            performative: Speech-act classification (MessageType).
            content: Payload data dictionary. Defaults to an empty dict if None.
        """
        self.sender: BaseCommunicatingAgent = sender
        self.receiver: BaseCommunicatingAgent = receiver
        self.performative: MessageType = performative
        self.content: Dict[str, Any] = content if content is not None else {}


class BaseCommunicatingAgent(mesa.Agent, Generic[PositionType], ABC):
    """Abstract agent enforcing mailbox communication and the PRS execution cycle.

    Encapsulation is strictly maintained: agents cannot directly read or mutate other
    agents' attributes. All data exchange is mediated via asynchronous message queues.

    Attributes:
        pos (Optional[PositionType]): Spatial position within the environment (if situated).
        mailbox (List[Message]): Inbound message queue populated by the environment.
        current_messages (List[Message]): Messages collected for the current decision turn.
    """

    def __init__(self, model: BaseUrbanMobilityModel[PositionType]) -> None:
        """Initialize the communicating agent with an empty mailbox and register it.

        Args:
            model: Reference to the parent BaseUrbanMobilityModel environment.
        """
        super().__init__(model)
        self.pos: Optional[PositionType] = None
        self.mailbox: List[Message] = []
        self.current_messages: List[Message] = []

    def notify(self, message: Message) -> None:
        """Deliver a message into the agent's inbound mailbox.

        Called exclusively by the environment's message router.

        Args:
            message: The Message instance being delivered.
        """
        self.mailbox.append(message)

    def send_message(
        self,
        receiver: BaseCommunicatingAgent[PositionType],
        performative: MessageType,
        content: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Delegate message transmission to the environment router.

        Args:
            receiver: Targeted recipient agent.
            performative: Speech-act classification.
            content: Context dictionary payload (default is None).
        """
        msg = Message(sender=self, receiver=receiver, performative=performative, content=content)
        self.model.route_message(msg)

    def read_messages(self) -> List[Message]:
        """Flush and return all pending messages from the inbound mailbox.

        Returns:
            List of all Message instances received since the last read.
        """
        messages: List[Message] = list(self.mailbox)
        self.mailbox.clear()
        return messages

    def step(self) -> None:
        """Execute one complete procedural PRS cycle (Perceive -> Decide -> Act)."""
        self.perceive()
        action: Any = self.decide()
        self.act(action)

    def perceive(self) -> None:
        """Phase 1: Ingest pending mailbox messages and observe situational state."""
        self.current_messages = self.read_messages()

    @abstractmethod
    def decide(self) -> Any:
        """Phase 2: Deliberate over internal beliefs and messages to formulate an intended action.

        Returns:
            Action descriptor (e.g., tuple, command object, or state transition token).
        """
        pass

    @abstractmethod
    def act(self, action: Any) -> None:
        """Phase 3: Execute the deliberated action on internal state or the environment.

        Args:
            action: The action descriptor returned by decide().
        """
        pass


# =====================================================================
# 3. SPATIAL CONTAINER AGENT (BASE SPECIFICATION)
# =====================================================================

class BaseDistrictCell(mesa.Agent, Generic[PositionType], ABC):
    """Abstract spatial entity representing an urban district, cell, or network node.

    Attributes:
        pos (PositionType): Spatial identifier (e.g., coordinate tuple, graph node ID).
        district_type (Union[BaseDistrictType, str]): Categorical zoning designation.
        max_capacity (int): Saturation threshold before congestion delays occur.
        base_traversal_cost (int): Baseline ticks/steps required to traverse when uncontested.
    """

    def __init__(
        self,
        model: BaseUrbanMobilityModel[PositionType],
        district_type: Union[BaseDistrictType, str],
        max_capacity: int,
        base_traversal_cost: int,
        **kwargs: Any,
    ) -> None:
        """Initialize the spatial container entity.

        Args:
            model: Reference to the parent BaseUrbanMobilityModel.
            pos: Spatial identifier of this cell or node.
            district_type: Categorical functional role.
            max_capacity: Capacity limit before congestion penalizes throughput.
            base_traversal_cost: Nominal traversal cost without traffic.
            **kwargs: Custom attributes dynamically attached to the instance.
        """
        super().__init__(model)
        self.pos: Optional[PositionType] = None  # Will be set by the environment when placed
        self.district_type: Union[BaseDistrictType, str] = district_type
        self.max_capacity: int = max_capacity
        self.base_traversal_cost: int = base_traversal_cost

        for key, value in kwargs.items():
            setattr(self, key, value)

    @abstractmethod
    def get_taxis_count(self) -> int:
        """Count the number of taxi agents currently occupying this spatial entity.

        Returns:
            Integer count of taxis present in this cell or node.
        """
        pass

    @abstractmethod
    def compute_traversal_ticks(self) -> int:
        """Calculate the dynamic traversal delay under current traffic conditions.

        Returns:
            Calculated integer steps/ticks required to traverse or wait in this cell.
        """
        pass

    def step(self) -> None:
        """Optional procedural hook for active spatial elements (e.g., dynamic lights)."""
        pass


# =====================================================================
# 4. PASSENGER AGENT (BASE SPECIFICATION)
# =====================================================================

class BasePassengerAgent(BaseCommunicatingAgent[PositionType], ABC):
    """Abstract commuter agent requesting transport via Contract Net Protocol.

    Attributes:
        origin (PositionType): Departure location identifier.
        destination (PositionType): Arrival location identifier.
        state (Union[BasePassengerState, str]): Current lifecycle status.
    """

    def __init__(
        self,
        model: BaseUrbanMobilityModel[PositionType],
        origin: PositionType,
        destination: PositionType,
        state: Union[BasePassengerState, str] = BasePassengerState.WAITING_OFFERS,
        **kwargs: Any,
    ) -> None:
        """Initialize the commuter agent.

        Args:
            model: Parent simulation model environment.
            origin: Departure position.
            destination: Arrival position.
            state: Initial lifecycle state.
            **kwargs: Custom attributes (e.g., tolerance_ratio, budget, max_wait_time).
        """
        super().__init__(model)
        self.origin: PositionType = origin
        self.destination: PositionType = destination
        self.state: Union[BasePassengerState, str] = state

        for key, value in kwargs.items():
            setattr(self, key, value)


# =====================================================================
# 5. TAXI AGENT (BASE SPECIFICATION)
# =====================================================================

class BaseTaxiAgent(BaseCommunicatingAgent[PositionType], ABC):
    """Abstract autonomous vehicle agent serving passenger requests.

    Attributes:
        state (Union[BaseTaxiState, str]): Current operational state.
        max_capacity (int): Maximum concurrent passenger seating limit.
        passengers (List[BasePassengerAgent]): Currently onboard passengers.
        destination (Optional[PositionType]): Immediate spatial target.
    """

    def __init__(
        self,
        model: BaseUrbanMobilityModel[PositionType],
        max_capacity: int = 1,
        state: Union[BaseTaxiState, str] = BaseTaxiState.IDLE,
        **kwargs: Any,
    ) -> None:
        """Initialize the autonomous vehicle agent.

        Args:
            model: Reference to the parent BaseUrbanMobilityModel.
            max_capacity: Seating limit for passengers (default 1).
            state: Initial operational state (default IDLE).
            **kwargs: Custom attributes (e.g., speed, fuel, route_queue, profit).
        """
        super().__init__(model)
        self.max_capacity: int = max_capacity
        self.state: Union[BaseTaxiState, str] = state
        self.passengers: List[BasePassengerAgent] = []
        self.destination: Optional[PositionType] = None

        for key, value in kwargs.items():
            setattr(self, key, value)

    @abstractmethod
    def can_take_request(self) -> bool:
        """Check if the vehicle has operational capacity to participate in a CFP.

        Returns:
            True if eligible to submit a proposal, otherwise False.
        """
        pass

    @abstractmethod
    def estimate_ticks_to(self, target_pos: PositionType) -> int:
        """Estimate arrival duration from the current position to target_pos.

        Args:
            target_pos: Destination waypoint identifier.

        Returns:
            Estimated ticks required under perceived traffic conditions.
        """
        pass

    @abstractmethod
    def choose_next_position(self, target_pos: PositionType) -> PositionType:
        """Determine the next intermediate spatial step toward target_pos.

        Args:
            target_pos: Ultimate waypoint position.

        Returns:
            Next adjacent position identifier.
        """
        pass


# =====================================================================
# 6. ENVIRONMENT MODEL (GENERIC URBAN MOBILITY MODEL BASE)
# =====================================================================

class BaseUrbanMobilityModel(mesa.Model, Generic[PositionType], ABC):
    """Abstract simulation environment orchestrating time, agents, and message passing.

    Leaves spatial data structures (MultiGrid, NetworkGrid, GeoSpace) and observational
    metrics to specific concrete implementations.

    Attributes:
        current_step (int): Global simulation step clock.
        space (Any): Spatial container (grid, graph, continuous plane, or GIS layer).
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        """Initialize the model container with a clock and seed.

        Args:
            seed: RNG seed for reproducible experiments (default None).
        """
        super().__init__(rng=seed)
        self.current_step: int = 0
        self.space: Any = None

    def route_message(self, message: Message) -> None:
        """Route a message to the target agent's mailbox under environmental control.

        Args:
            message: The Message instance to deliver.
        """
        message.receiver.notify(message)

    @abstractmethod
    def move_agent(self, agent: mesa.Agent, next_pos: PositionType) -> None:
        """Move an agent to a new position in the concrete spatial representation.

        Args:
            agent: The agent to relocate.
            next_pos: Destination position.
        """
        pass

    @abstractmethod
    def remove_agent_from_space(self, agent: mesa.Agent) -> None:
        """Remove an agent from the spatial container (e.g., upon arrival or exit).

        Args:
            agent: The agent to remove.
        """
        pass

    @abstractmethod
    def get_agents_at(self, pos: PositionType) -> List[mesa.Agent]:
        """Retrieve all agents currently occupying a specific spatial position.

        Args:
            pos: The spatial identifier to query.

        Returns:
            List of agents present at the specified position.
        """
        pass

    @abstractmethod
    def get_cell_agent(self, pos: PositionType) -> BaseDistrictCell[PositionType]:
        """Retrieve the spatial container entity (cell/node) at a given position.

        Args:
            pos: The spatial identifier to query.

        Returns:
            The BaseDistrictCell instance corresponding to the position.
        """
        pass

    @abstractmethod
    def get_nearby_taxis(self, pos: PositionType, radius: Any) -> List[BaseTaxiAgent]:
        """Query taxis within a given spatial proximity threshold.

        Args:
            pos: Reference position.
            radius: Neighborhood threshold (distance, hop count, or metric radius).

        Returns:
            List of BaseTaxiAgent instances matching proximity criteria.
        """
        pass

    @abstractmethod
    def estimate_ticks_between(self, origin: PositionType, dest: PositionType) -> int:
        """Estimate traversal duration between two spatial positions.

        Args:
            origin: Origin position.
            dest: Destination position.

        Returns:
            Estimated ticks required to traverse from start to end.
        """
        pass

    @abstractmethod
    def plan_route(self, origin: PositionType, dest: PositionType) -> List[PositionType]:
        """Compute the positions crossed between two spatial positions.

        Args:
            origin: Start position (excluded from the result).
            dest: Target position (included in the result).

        Returns:
            Ordered list of positions; empty if origin == dest.
        """
        pass

    @abstractmethod
    def spawn_passengers(self) -> None:
        """Generate travel demand based on simulation time and urban zoning rules."""
        pass

    def step(self) -> None:
        """Advance the simulation by one discrete tick.

        Subclasses should extend this method to handle demand generation,
        agent execution (ex. self.agents.shuffle_do('step')), and data collection.
        """
        self.current_step += 1
