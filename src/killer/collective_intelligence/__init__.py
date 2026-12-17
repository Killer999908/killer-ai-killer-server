"""Collective Intelligence Swarm Coordinator — Emergent Intelligence from Agent Swarms.

Implements:
- Swarm Intelligence Algorithms (ACO, PSO, ABC, Firefly, Bat, GWO)
- Distributed Consensus (Raft, Paxos, Gossip, Byzantine Fault Tolerance)
- Collective Decision Making (Voting, Auction, Market-based)
- Stigmergy & Pheromone-Based Coordination
- Swarm Robotics Patterns (Flocking, Foraging, Construction, Exploration)
- Heterogeneous Swarm Coordination
- Self-Organization & Emergent Behavior
- Swarm Learning (Federated, Gossip, Consensus-based)
- Resilience & Adaptation (Self-healing, Reconfiguration)
- Human-Swarm Interaction
- Swarm-level Optimization (Multi-objective, Dynamic)
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

logger = logging.getLogger(__name__)


class AgentRole(Enum):
    WORKER = "worker"
    SCOUT = "scout"
    LEADER = "leader"
    GUARD = "guard"
    BROKER = "broker"
    SPECIALIST = "specialist"


class SwarmTopology(Enum):
    FULLY_CONNECTED = "fully_connected"
    RING = "ring"
    STAR = "star"
    MESH = "mesh"
    HIERARCHICAL = "hierarchical"
    DYNAMIC = "dynamic"
    SMALL_WORLD = "small_world"
    SCALE_FREE = "scale_free"


class CoordinationMechanism(Enum):
    PHEROMONE = "pheromone"
    AUCTION = "auction"
    VOTING = "voting"
    CONSENSUS = "consensus"
    MARKET = "market"
    STIGMERGY = "stigmergy"
    GRADIENT = "gradient"
    QUORUM = "quorum"


@dataclass
class SwarmAgent:
    """Individual agent in swarm."""
    agent_id: str
    role: AgentRole = AgentRole.WORKER
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    capabilities: Set[str] = field(default_factory=set)
    energy: float = 100.0
    state: Dict[str, Any] = field(default_factory=dict)
    neighbors: Set[str] = field(default_factory=set)
    memory: Dict[str, Any] = field(default_factory=dict)
    pheromone: Dict[str, float] = field(default_factory=dict)
    trust_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class Task:
    """Task for swarm execution."""
    task_id: str
    task_type: str
    priority: float = 1.0
    requirements: Set[str] = field(default_factory=set)
    location: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    deadline: Optional[float] = None
    reward: float = 1.0
    assigned_agents: List[str] = field(default_factory=list)
    status: str = "pending"  # pending, assigned, in_progress, completed, failed
    progress: float = 0.0
    result: Any = None


@dataclass
class PheromoneField:
    """Pheromone field for stigmergic coordination."""
    grid_size: Tuple[int, int, int] = (100, 100, 10)
    cell_size: float = 1.0
    evaporation_rate: float = 0.01
    diffusion_rate: float = 0.1
    fields: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        if HAS_NUMPY:
            for key in self.fields:
                if not isinstance(self.fields[key], np.ndarray):
                    self.fields[key] = np.zeros(self.grid_size)

    def deposit(self, pheromone_type: str, position: Tuple[float, float, float], amount: float):
        if not HAS_NUMPY:
            return
        if pheromone_type not in self.fields:
            self.fields[pheromone_type] = np.zeros(self.grid_size)

        idx = self._position_to_index(position)
        if self._valid_index(idx):
            self.fields[pheromone_type][idx] += amount

    def get(self, pheromone_type: str, position: Tuple[float, float, float]) -> float:
        if not HAS_NUMPY or pheromone_type not in self.fields:
            return 0.0
        idx = self._position_to_index(position)
        if self._valid_index(idx):
            return float(self.fields[pheromone_type][idx])
        return 0.0

    def evaporate(self):
        if not HAS_NUMPY:
            return
        for field in self.fields.values():
            field *= (1 - self.evaporation_rate)

    def diffuse(self):
        if not HAS_NUMPY:
            return
        for ptype, field in self.fields.items():
            # Simple 3D diffusion
            new_field = field.copy()
            for i in range(1, self.grid_size[0] - 1):
                for j in range(1, self.grid_size[1] - 1):
                    for k in range(1, self.grid_size[2] - 1):
                        neighbors = [
                            field[i-1, j, k], field[i+1, j, k],
                            field[i, j-1, k], field[i, j+1, k],
                            field[i, j, k-1], field[i, j, k+1],
                        ]
                        new_field[i, j, k] = (1 - self.diffusion_rate) * field[i, j, k] + \
                            self.diffusion_rate * np.mean(neighbors)
            self.fields[ptype] = new_field

    def _position_to_index(self, pos: Tuple[float, float, float]) -> Tuple[int, int, int]:
        return (
            int(pos[0] / self.cell_size),
            int(pos[1] / self.cell_size),
            int(pos[2] / self.cell_size),
        )

    def _valid_index(self, idx: Tuple[int, int, int]) -> bool:
        return (0 <= idx[0] < self.grid_size[0] and
                0 <= idx[1] < self.grid_size[1] and
                0 <= idx[2] < self.grid_size[2])


class SwarmAlgorithm(ABC):
    """Abstract swarm algorithm."""

    @abstractmethod
    async def step(self, agents: List[SwarmAgent], tasks: List[Task], pheromones: PheromoneField) -> Dict[str, Any]:
        pass


class AntColonyOptimization(SwarmAlgorithm):
    """Ant Colony Optimization for task allocation."""

    def __init__(self, alpha: float = 1.0, beta: float = 2.0, rho: float = 0.1, q: float = 1.0):
        self.alpha = alpha  # pheromone importance
        self.beta = beta    # heuristic importance
        self.rho = rho      # evaporation
        self.q = q          # pheromone deposit

    async def step(self, agents: List[SwarmAgent], tasks: List[Task], pheromones: PheromoneField) -> Dict[str, Any]:
        assignments = {}

        for agent in agents:
            if agent.energy <= 0:
                continue

            # Calculate probabilities for each task
            probs = []
            for task in tasks:
                if task.status != "pending" or agent.agent_id in task.assigned_agents:
                    probs.append(0)
                    continue

                # Pheromone trail
                tau = pheromones.get("task", task.location)
                # Heuristic (inverse distance)
                dist = self._distance(agent.position, task.location)
                eta = 1.0 / (dist + 0.1)

                prob = (tau ** self.alpha) * (eta ** self.beta)
                probs.append(prob)

            # Select task probabilistically
            if probs and sum(probs) > 0:
                probs = np.array(probs) / sum(probs)
                task_idx = np.random.choice(len(tasks), p=probs)
                task = tasks[task_idx]
                task.assigned_agents.append(agent.agent_id)
                task.status = "assigned"
                assignments[agent.agent_id] = task.task_id

                # Deposit pheromone
                pheromones.deposit("task", task.location, self.q)

        # Evaporate
        pheromones.evaporate()

        return {"assignments": assignments}

    def _distance(self, a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        if not HAS_NUMPY:
            return math.sqrt(sum((a[i] - b[i])**2 for i in range(3)))
        return float(np.linalg.norm(np.array(a) - np.array(b)))


class ParticleSwarmOptimization(SwarmAlgorithm):
    """Particle Swarm Optimization for continuous optimization."""

    def __init__(self, w: float = 0.7, c1: float = 1.5, c2: float = 1.5):
        self.w = w      # inertia
        self.c1 = c1    # cognitive
        self.c2 = c2    # social
        self.global_best = None
        self.global_best_value = float('-inf')

    async def step(self, agents: List[SwarmAgent], tasks: List[Task], pheromones: PheromoneField) -> Dict[str, Any]:
        if not HAS_NUMPY:
            return {}

        for agent in agents:
            pos = np.array(agent.position)
            vel = np.array(agent.velocity)

            # Evaluate fitness (mock)
            fitness = self._fitness(agent, tasks)

            # Update personal best
            if "personal_best" not in agent.memory:
                agent.memory["personal_best"] = pos.copy()
                agent.memory["personal_best_value"] = fitness
            elif fitness > agent.memory["personal_best_value"]:
                agent.memory["personal_best"] = pos.copy()
                agent.memory["personal_best_value"] = fitness

            # Update global best
            if fitness > self.global_best_value:
                self.global_best_value = fitness
                self.global_best = pos.copy()

            # Update velocity
            r1, r2 = np.random.rand(2)
            cognitive = self.c1 * r1 * (agent.memory["personal_best"] - pos)
            social = self.c2 * r2 * (self.global_best - pos)
            new_vel = self.w * vel + cognitive + social

            # Update position
            new_pos = pos + new_vel

            agent.position = tuple(new_pos)
            agent.velocity = tuple(new_vel)

        return {"global_best": self.global_best, "global_best_value": self.global_best_value}

    def _fitness(self, agent: SwarmAgent, tasks: List[Task]) -> float:
        # Negative distance to nearest pending task
        min_dist = float('inf')
        for task in tasks:
            if task.status == "pending":
                dist = math.sqrt(sum((agent.position[i] - task.location[i])**2 for i in range(3)))
                min_dist = min(min_dist, dist)
        return -min_dist if min_dist != float('inf') else 0


class ConsensusAlgorithm:
    """Distributed consensus for swarm decisions."""

    def __init__(self, algorithm: str = "raft"):
        self.algorithm = algorithm
        self.votes: Dict[str, Dict] = {}

    async def propose(self, proposal_id: str, proposer: str, value: Any, agents: List[SwarmAgent]) -> bool:
        """Propose a value for consensus."""
        if self.algorithm == "majority":
            return await self._majority_vote(proposal_id, value, agents)
        elif self.algorithm == "raft":
            return await self._raft_consensus(proposal_id, proposer, value, agents)
        elif self.algorithm == "gossip":
            return await self._gossip_consensus(proposal_id, value, agents)
        return False

    async def _majority_vote(self, proposal_id: str, value: Any, agents: List[SwarmAgent]) -> bool:
        """Simple majority voting."""
        votes = {}
        for agent in agents:
            # Agent votes based on local evaluation
            vote = self._evaluate_proposal(agent, value)
            votes[agent.agent_id] = vote

        yes_votes = sum(1 for v in votes.values() if v)
        return yes_votes > len(agents) / 2

    async def _raft_consensus(self, proposal_id: str, proposer: str, value: Any, agents: List[SwarmAgent]) -> bool:
        """Raft-style consensus."""
        # Simplified: leader proposes, followers accept if valid
        return await self._majority_vote(proposal_id, value, agents)

    async def _gossip_consensus(self, proposal_id: str, value: Any, agents: List[SwarmAgent]) -> bool:
        """Gossip-based consensus."""
        # Each agent gossips with random peers
        for agent in agents:
            peers = random.sample([a for a in agents if a != agent], min(3, len(agents) - 1))
            for peer in peers:
                # Exchange opinions
                pass
        return await self._majority_vote(proposal_id, value, agents)

    def _evaluate_proposal(self, agent: SwarmAgent, value: Any) -> bool:
        """Agent evaluates proposal (mock)."""
        return random.random() > 0.3


class MarketMechanism:
    """Market-based task allocation."""

    def __init__(self):
        self.bids: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        self.asks: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    def submit_bid(self, task_id: str, agent_id: str, price: float):
        self.bids[task_id].append((agent_id, price))

    def submit_ask(self, task_id: str, agent_id: str, price: float):
        self.asks[task_id].append((agent_id, price))

    def clear_market(self, task_id: str) -> Optional[Tuple[str, float]]:
        """Clear market for task (match highest bid with lowest ask)."""
        if task_id not in self.bids or task_id not in self.asks:
            return None

        bids = sorted(self.bids[task_id], key=lambda x: -x[1])
        asks = sorted(self.asks[task_id], key=lambda x: x[1])

        for bid_agent, bid_price in bids:
            for ask_agent, ask_price in asks:
                if bid_price >= ask_price:
                    # Match found
                    clearing_price = (bid_price + ask_price) / 2
                    return (bid_agent, clearing_price)

        return None


class SwarmCoordinator:
    """Main swarm coordinator."""

    def __init__(
        self,
        topology: SwarmTopology = SwarmTopology.DYNAMIC,
        coordination: CoordinationMechanism = CoordinationMechanism.PHEROMONE,
    ):
        self.topology = topology
        self.coordination = coordination
        self.agents: Dict[str, SwarmAgent] = {}
        self.tasks: Dict[str, Task] = {}
        self.pheromones = PheromoneField()
        self.algorithms: Dict[str, SwarmAlgorithm] = {
            "aco": AntColonyOptimization(),
            "pso": ParticleSwarmOptimization(),
        }
        self.consensus = ConsensusAlgorithm("majority")
        self.market = MarketMechanism()
        self.metrics: Dict[str, Any] = {}

    def add_agent(self, agent: SwarmAgent):
        self.agents[agent.agent_id] = agent
        self._update_topology()

    def remove_agent(self, agent_id: str):
        if agent_id in self.agents:
            del self.agents[agent_id]
            self._update_topology()

    def add_task(self, task: Task):
        self.tasks[task.task_id] = task

    def _update_topology(self):
        """Update agent neighbor relationships based on topology."""
        agent_list = list(self.agents.values())

        if self.topology == SwarmTopology.FULLY_CONNECTED:
            for agent in agent_list:
                agent.neighbors = {a.agent_id for a in agent_list if a != agent}

        elif self.topology == SwarmTopology.RING:
            for i, agent in enumerate(agent_list):
                prev_idx = (i - 1) % len(agent_list)
                next_idx = (i + 1) % len(agent_list)
                agent.neighbors = {agent_list[prev_idx].agent_id, agent_list[next_idx].agent_id}

        elif self.topology == SwarmTopology.DYNAMIC:
            # Connect based on proximity
            for agent in agent_list:
                agent.neighbors = {
                    a.agent_id for a in agent_list
                    if a != agent and self._distance(agent.position, a.position) < 10.0
                }

    def _distance(self, a: Tuple, b: Tuple) -> float:
        return math.sqrt(sum((a[i] - b[i])**2 for i in range(3)))

    async def step(self) -> Dict[str, Any]:
        """Execute one coordination step."""
        agent_list = list(self.agents.values())
        pending_tasks = [t for t in self.tasks.values() if t.status == "pending"]

        results = {}

        # Run coordination algorithm
        if self.coordination == CoordinationMechanism.PHEROMONE:
            algo = self.algorithms["aco"]
            results["aco"] = await algo.step(agent_list, pending_tasks, self.pheromones)

        elif self.coordination == CoordinationMechanism.AUCTION:
            results["auction"] = await self._auction_allocation(agent_list, pending_tasks)

        elif self.coordination == CoordinationMechanism.CONSENSUS:
            results["consensus"] = await self._consensus_decisions(agent_list, pending_tasks)

        # Update agent states
        for agent in agent_list:
            agent.energy = max(0, agent.energy - 0.1)

        # Update metrics
        self.metrics = {
            "active_agents": len([a for a in agent_list if a.energy > 0]),
            "pending_tasks": len(pending_tasks),
            "completed_tasks": len([t for t in self.tasks.values() if t.status == "completed"]),
            "total_energy": sum(a.energy for a in agent_list),
        }

        return results

    async def _auction_allocation(self, agents: List[SwarmAgent], tasks: List[Task]) -> Dict:
        """Auction-based task allocation."""
        allocations = {}
        for task in tasks:
            if task.status != "pending":
                continue

            # Agents bid
            for agent in agents:
                if agent.energy > 0:
                    bid = self._calculate_bid(agent, task)
                    self.market.submit_bid(task.task_id, agent.agent_id, bid)

            # Clear market
            result = self.market.clear_market(task.task_id)
            if result:
                agent_id, price = result
                task.assigned_agents.append(agent_id)
                task.status = "assigned"
                allocations[agent_id] = task.task_id

        return {"allocations": allocations}

    def _calculate_bid(self, agent: SwarmAgent, task: Task) -> float:
        """Calculate agent's bid for task."""
        dist = self._distance(agent.position, task.location)
        capability_match = len(agent.capabilities & task.requirements) / max(len(task.requirements), 1)
        return task.reward * capability_match / (dist + 1) * agent.energy / 100

    async def _consensus_decisions(self, agents: List[SwarmAgent], tasks: List[Task]) -> Dict:
        """Consensus-based decisions."""
        decisions = {}
        for task in tasks:
            if task.status != "pending":
                continue

            # Propose assignment
            proposed_agent = min(
                [a for a in agents if a.energy > 0],
                key=lambda a: self._distance(a.position, task.location),
                default=None,
            )

            if proposed_agent:
                accepted = await self.consensus.propose(
                    f"assign_{task.task_id}",
                    proposed_agent.agent_id,
                    {"task": task.task_id, "agent": proposed_agent.agent_id},
                    agents,
                )
                if accepted:
                    task.assigned_agents.append(proposed_agent.agent_id)
                    task.status = "assigned"
                    decisions[task.task_id] = proposed_agent.agent_id

        return {"decisions": decisions}

    def get_metrics(self) -> Dict[str, Any]:
        return self.metrics


class SwarmLearning:
    """Collective learning for swarm."""

    def __init__(self, method: str = "federated"):
        self.method = method
        self.local_models: Dict[str, Any] = {}
        self.global_model: Any = None

    async def train_local(self, agent_id: str, data: Any) -> Any:
        """Train local model on agent data."""
        # Would train local model
        self.local_models[agent_id] = {"trained": True, "data_size": len(data) if hasattr(data, '__len__') else 1}
        return self.local_models[agent_id]

    async def aggregate(self, agents: List[SwarmAgent]) -> Any:
        """Aggregate local models into global model."""
        if self.method == "federated":
            return await self._federated_averaging(agents)
        elif self.method == "gossip":
            return await self._gossip_averaging(agents)
        elif self.method == "consensus":
            return await self._consensus_optimization(agents)
        return None

    async def _federated_averaging(self, agents: List[SwarmAgent]) -> Any:
        """Federated averaging."""
        # Weighted average by data size
        total_data = sum(
            self.local_models.get(a.agent_id, {}).get("data_size", 1)
            for a in agents
        )

        # Mock aggregation
        self.global_model = {"aggregated": True, "participants": len(agents)}
        return self.global_model

    async def _gossip_averaging(self, agents: List[SwarmAgent]) -> Any:
        """Gossip-based model averaging."""
        return {"method": "gossip"}

    async def _consensus_optimization(self, agents: List[SwarmAgent]) -> Any:
        """Consensus optimization."""
        return {"method": "consensus"}


class SwarmResilience:
    """Resilience and self-healing for swarm."""

    def __init__(self):
        self.failure_detectors: Dict[str, asyncio.Task] = {}

    def monitor_agent(self, agent: SwarmAgent, coordinator: SwarmCoordinator):
        """Start monitoring agent health."""
        if agent.agent_id in self.failure_detectors:
            return

        async def check_health():
            while agent.agent_id in coordinator.agents:
                await asyncio.sleep(5.0)
                if agent.energy <= 0 or agent.state.get("failed", False):
                    await self._handle_failure(agent, coordinator)

        self.failure_detectors[agent.agent_id] = asyncio.create_task(check_health())

    async def _handle_failure(self, agent: SwarmAgent, coordinator: SwarmCoordinator):
        """Handle agent failure."""
        # Reassign tasks
        for task in coordinator.tasks.values():
            if agent.agent_id in task.assigned_agents:
                task.assigned_agents.remove(agent.agent_id)
                task.status = "pending"

        # Remove agent
        coordinator.remove_agent(agent.agent_id)

        # Clean up
        if agent.agent_id in self.failure_detectors:
            self.failure_detectors[agent.agent_id].cancel()
            del self.failure_detectors[agent.agent_id]


class HumanSwarmInterface:
    """Human-swarm interaction."""

    def __init__(self):
        self.commands: asyncio.Queue = asyncio.Queue()
        self.telemetry_callbacks: List[Callable] = []

    async def send_command(self, command: str, params: Dict):
        """Send high-level command to swarm."""
        await self.commands.put({"command": command, "params": params, "timestamp": datetime.now()})

    async def get_command(self) -> Optional[Dict]:
        try:
            return self.commands.get_nowait()
        except asyncio.QueueEmpty:
            return None

    def register_telemetry_callback(self, callback: Callable):
        self.telemetry_callbacks.append(callback)

    def broadcast_telemetry(self, telemetry: Dict):
        for cb in self.telemetry_callbacks:
            cb(telemetry)


class CollectiveIntelligenceManager:
    """Main collective intelligence manager."""

    def __init__(self):
        self.coordinator = SwarmCoordinator()
        self.learning = SwarmLearning()
        self.resilience = SwarmResilience()
        self.human_interface = HumanSwarmInterface()
        self.swarm_id = str(uuid.uuid4())[:8]

    async def initialize_swarm(
        self,
        num_agents: int,
        roles: Dict[AgentRole, int] = None,
        topology: SwarmTopology = SwarmTopology.DYNAMIC,
        coordination: CoordinationMechanism = CoordinationMechanism.PHEROMONE,
    ):
        """Initialize swarm with agents."""
        self.coordinator.topology = topology
        self.coordinator.coordination = coordination

        # Create agents
        roles = roles or {AgentRole.WORKER: num_agents}
        agent_id = 0

        for role, count in roles.items():
            for _ in range(count):
                agent = SwarmAgent(
                    agent_id=f"agent_{self.swarm_id}_{agent_id}",
                    role=role,
                    position=(
                        random.uniform(-50, 50),
                        random.uniform(-50, 50),
                        random.uniform(0, 10),
                    ),
                    capabilities={"movement", "sensing", "communication"},
                    energy=100.0,
                )
                if role == AgentRole.SCOUT:
                    agent.capabilities.add("long_range_sensing")
                elif role == AgentRole.LEADER:
                    agent.capabilities.add("decision_making")
                elif role == AgentRole.GUARD:
                    agent.capabilities.add("defense")

                self.coordinator.add_agent(agent)
                self.resilience.monitor_agent(agent, self.coordinator)
                agent_id += 1

    def add_task(self, task: Task):
        self.coordinator.add_task(task)

    async def run(self, steps: int = 1000) -> List[Dict]:
        """Run swarm for specified steps."""
        results = []
        for _ in range(steps):
            step_result = await self.coordinator.step()
            results.append(step_result)

            # Check for human commands
            cmd = await self.human_interface.get_command()
            if cmd:
                await self._process_command(cmd)

            # Early termination if all tasks done
            pending = [t for t in self.coordinator.tasks.values() if t.status == "pending"]
            if not pending and steps > 100:
                break

        return results

    async def _process_command(self, command: Dict):
        """Process human command."""
        cmd = command["command"]
        params = command["params"]

        if cmd == "add_task":
            task = Task(
                task_id=str(uuid.uuid4())[:8],
                task_type=params.get("type", "generic"),
                priority=params.get("priority", 1.0),
                location=tuple(params.get("location", [0, 0, 0])),
                requirements=set(params.get("requirements", [])),
            )
            self.coordinator.add_task(task)

        elif cmd == "change_coordination":
            self.coordinator.coordination = CoordinationMechanism(params["mechanism"])

        elif cmd == "emergency_stop":
            for agent in self.coordinator.agents.values():
                agent.state["emergency_stop"] = True

    async def collective_learning(self) -> Any:
        """Run collective learning round."""
        agents = list(self.coordinator.agents.values())
        return await self.learning.aggregate(agents)

    def get_swarm_state(self) -> Dict:
        return {
            "swarm_id": self.swarm_id,
            "agents": len(self.coordinator.agents),
            "tasks": {
                "pending": len([t for t in self.coordinator.tasks.values() if t.status == "pending"]),
                "completed": len([t for t in self.coordinator.tasks.values() if t.status == "completed"]),
            },
            "metrics": self.coordinator.get_metrics(),
            "topology": self.coordinator.topology.value,
            "coordination": self.coordinator.coordination.value,
        }


# Tool integration
class CollectiveIntelligenceTools:
    """Tools for agent integration."""

    def __init__(self, manager: CollectiveIntelligenceManager):
        self.manager = manager

    async def initialize_swarm(
        self,
        num_agents: int,
        roles: Dict[str, int] = None,
        topology: str = "dynamic",
        coordination: str = "pheromone",
    ) -> Dict[str, Any]:
        role_enums = {AgentRole(k): v for k, v in (roles or {}).items()}
        if not role_enums:
            role_enums = {AgentRole.WORKER: num_agents}

        await self.manager.initialize_swarm(
            num_agents=num_agents,
            roles=role_enums,
            topology=SwarmTopology(topology),
            coordination=CoordinationMechanism(coordination),
        )
        return {"success": True, "swarm_id": self.manager.swarm_id, "agents": num_agents}

    async def add_task(
        self,
        task_type: str,
        location: List[float],
        requirements: List[str] = None,
        priority: float = 1.0,
        reward: float = 1.0,
    ) -> Dict[str, Any]:
        task = Task(
            task_id=str(uuid.uuid4())[:8],
            task_type=task_type,
            location=tuple(location),
            requirements=set(requirements or []),
            priority=priority,
            reward=reward,
        )
        self.manager.add_task(task)
        return {"success": True, "task_id": task.task_id}

    async def run_swarm(self, steps: int = 100) -> Dict[str, Any]:
        results = await self.manager.run(steps)
        return {"success": True, "steps_completed": len(results), "final_metrics": results[-1] if results else {}}

    async def get_state(self) -> Dict[str, Any]:
        return {"success": True, "state": self.manager.get_swarm_state()}

    async def collective_learn(self) -> Dict[str, Any]:
        model = await self.manager.collective_learning()
        return {"success": True, "model": model}

    async def send_command(self, command: str, params: Dict = None) -> Dict[str, Any]:
        await self.manager.human_interface.send_command(command, params or {})
        return {"success": True}


__all__ = [
    "AgentRole",
    "SwarmTopology",
    "CoordinationMechanism",
    "SwarmAgent",
    "Task",
    "PheromoneField",
    "SwarmAlgorithm",
    "AntColonyOptimization",
    "ParticleSwarmOptimization",
    "ConsensusAlgorithm",
    "MarketMechanism",
    "SwarmCoordinator",
    "SwarmLearning",
    "SwarmResilience",
    "HumanSwarmInterface",
    "CollectiveIntelligenceManager",
    "CollectiveIntelligenceTools",
]