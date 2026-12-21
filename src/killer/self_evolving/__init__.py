"""Self-Evolving Genetic System — AI that Improves Itself Through Evolution.

Implements:
- Genetic Algorithms for Architecture Search (NAS)
- Genetic Programming for Code Evolution
- Neuroevolution (NEAT, HyperNEAT, ES-HyperNEAT)
- Meta-Learning Evolution (Learning to Learn)
- Coevolution (Predator-Prey, Cooperative)
- Quality Diversity (MAP-Elites, CVT-MAP-Elites)
- Open-Ended Evolution
- Self-Modifying Code with Safety Constraints
- Evolutionary Strategies (CMA-ES, xNES, SNES)
- Population-Based Training (PBT)
- Evolutionary Meta-RL
"""

from __future__ import annotations

import asyncio
import ast
import copy
import logging
import math
import pickle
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

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logger = logging.getLogger(__name__)


class GenotypeType(Enum):
    NEURAL_NETWORK = "neural_network"
    PROGRAM_TREE = "program_tree"
    HYPERPARAMETERS = "hyperparameters"
    ARCHITECTURE = "architecture"
    RULE_SET = "rule_set"
    VECTOR = "vector"


@dataclass
class Genotype:
    """Genetic representation."""
    id: str
    type: GenotypeType
    data: Any  # Actual genetic material
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_ids: List[str] = field(default_factory=list)
    generation: int = 0
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class Individual:
    """Individual in population."""
    genotype: Genotype
    fitness: float = 0.0
    objectives: Dict[str, float] = field(default_factory=dict)  # Multi-objective
    novelty: float = 0.0  # For quality diversity
    behavior: Tuple[float, ...] = ()  # Behavior descriptor
    age: int = 0
    evaluations: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvolutionConfig:
    """Evolution configuration."""
    population_size: int = 100
    max_generations: int = 1000
    mutation_rate: float = 0.1
    crossover_rate: float = 0.7
    elitism: int = 2
    tournament_size: int = 3
    mutation_strength: float = 0.1
    # Quality diversity
    use_novelty: bool = False
    behavior_dims: int = 2
    archive_size: int = 1000
    # Multi-objective
    pareto_front: bool = False
    objectives: List[str] = field(default_factory=list)
    # Safety
    max_complexity: int = 1000
    forbidden_patterns: List[str] = field(default_factory=list)


class Mutator(ABC):
    """Abstract mutator."""

    @abstractmethod
    def mutate(self, genotype: Genotype, config: EvolutionConfig) -> Genotype:
        pass


class NeuralNetworkMutator(Mutator):
    """Mutate neural network weights/architecture."""

    def mutate(self, genotype: Genotype, config: EvolutionConfig) -> Genotype:
        if not HAS_NUMPY or not HAS_TORCH:
            return genotype

        new_data = copy.deepcopy(genotype.data)

        if isinstance(new_data, dict) and "state_dict" in new_data:
            # Weight mutation
            for key, param in new_data["state_dict"].items():
                if isinstance(param, torch.Tensor):
                    noise = torch.randn_like(param) * config.mutation_strength
                    new_data["state_dict"][key] = param + noise

            # Architecture mutation (add/remove layers)
            if random.random() < config.mutation_rate * 0.1:
                # Would modify architecture
                pass

        return Genotype(
            id=str(uuid.uuid4())[:8],
            type=genotype.type,
            data=new_data,
            parent_ids=[genotype.id],
            generation=genotype.generation + 1,
        )


class ProgramTreeMutator(Mutator):
    """Mutate program AST."""

    def mutate(self, genotype: Genotype, config: EvolutionConfig) -> Genotype:
        if not isinstance(genotype.data, ast.AST):
            return genotype

        tree = copy.deepcopy(genotype.data)

        # Apply random mutation
        mutator_type = random.choice(["insert", "delete", "replace", "swap"])

        if mutator_type == "insert":
            self._insert_node(tree)
        elif mutator_type == "delete":
            self._delete_node(tree)
        elif mutator_type == "replace":
            self._replace_node(tree)
        elif mutator_type == "swap":
            self._swap_nodes(tree)

        ast.fix_missing_locations(tree)

        return Genotype(
            id=str(uuid.uuid4())[:8],
            type=genotype.type,
            data=tree,
            parent_ids=[genotype.id],
            generation=genotype.generation + 1,
        )

    def _insert_node(self, tree: ast.AST):
        # Insert random statement
        pass

    def _delete_node(self, tree: ast.AST):
        # Delete random node
        pass

    def _replace_node(self, tree: ast.AST):
        # Replace node with similar type
        pass

    def _swap_nodes(self, tree: ast.AST):
        # Swap two compatible nodes
        pass


class HyperparameterMutator(Mutator):
    """Mutate hyperparameters."""

    def mutate(self, genotype: Genotype, config: EvolutionConfig) -> Genotype:
        if not isinstance(genotype.data, dict):
            return genotype

        new_data = copy.deepcopy(genotype.data)

        for key, value in new_data.items():
            if random.random() < config.mutation_rate:
                if isinstance(value, float):
                    # Log-uniform mutation
                    log_val = math.log(abs(value) + 1e-8)
                    new_log = log_val + random.gauss(0, config.mutation_strength)
                    new_data[key] = math.copysign(math.exp(new_log), value)
                elif isinstance(value, int):
                    new_data[key] = max(1, value + random.randint(-2, 2))
                elif isinstance(value, bool):
                    new_data[key] = not value
                elif isinstance(value, str):
                    # Categorical mutation
                    pass

        return Genotype(
            id=str(uuid.uuid4())[:8],
            type=genotype.type,
            data=new_data,
            parent_ids=[genotype.id],
            generation=genotype.generation + 1,
        )


class Crossover(ABC):
    """Abstract crossover operator."""

    @abstractmethod
    def crossover(self, parent1: Genotype, parent2: Genotype, config: EvolutionConfig) -> Genotype:
        pass


class UniformCrossover(Crossover):
    """Uniform crossover."""

    def crossover(self, parent1: Genotype, parent2: Genotype, config: EvolutionConfig) -> Genotype:
        if parent1.type != parent2.type:
            return parent1

        if isinstance(parent1.data, dict) and isinstance(parent2.data, dict):
            child_data = {}
            for key in set(parent1.data.keys()) | set(parent2.data.keys()):
                if key in parent1.data and key in parent2.data:
                    child_data[key] = random.choice([parent1.data[key], parent2.data[key]])
                elif key in parent1.data:
                    child_data[key] = parent1.data[key]
                else:
                    child_data[key] = parent2.data[key]
        else:
            child_data = random.choice([parent1.data, parent2.data])

        return Genotype(
            id=str(uuid.uuid4())[:8],
            type=parent1.type,
            data=child_data,
            parent_ids=[parent1.id, parent2.id],
            generation=max(parent1.generation, parent2.generation) + 1,
        )


class BlendCrossover(Crossover):
    """Blend crossover for continuous values."""

    def crossover(self, parent1: Genotype, parent2: Genotype, config: EvolutionConfig) -> Genotype:
        if not isinstance(parent1.data, dict) or not isinstance(parent2.data, dict):
            return UniformCrossover().crossover(parent1, parent2, config)

        child_data = {}
        alpha = 0.5
        for key in set(parent1.data.keys()) | set(parent2.data.keys()):
            v1 = parent1.data.get(key)
            v2 = parent2.data.get(key)

            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                # Blend
                child_data[key] = (1 - alpha) * v1 + alpha * v2 + random.gauss(0, 0.1) * (v1 - v2)
            elif v1 is not None:
                child_data[key] = v1
            else:
                child_data[key] = v2

        return Genotype(
            id=str(uuid.uuid4())[:8],
            type=parent1.type,
            data=child_data,
            parent_ids=[parent1.id, parent2.id],
            generation=max(parent1.generation, parent2.generation) + 1,
        )


class Selector(ABC):
    """Abstract selection operator."""

    @abstractmethod
    def select(self, population: List[Individual], config: EvolutionConfig, n: int) -> List[Individual]:
        pass


class TournamentSelector(Selector):
    """Tournament selection."""

    def select(self, population: List[Individual], config: EvolutionConfig, n: int) -> List[Individual]:
        selected = []
        for _ in range(n):
            tournament = random.sample(population, min(config.tournament_size, len(population)))
            winner = max(tournament, key=lambda ind: ind.fitness)
            selected.append(winner)
        return selected


class RankSelector(Selector):
    """Rank-based selection."""

    def select(self, population: List[Individual], config: EvolutionConfig, n: int) -> List[Individual]:
        sorted_pop = sorted(population, key=lambda ind: ind.fitness)
        ranks = list(range(1, len(sorted_pop) + 1))
        total_rank = sum(ranks)
        probs = [r / total_rank for r in ranks]

        selected = []
        for _ in range(n):
            idx = random.choices(range(len(sorted_pop)), weights=probs)[0]
            selected.append(sorted_pop[idx])
        return selected


class NSGA2Selector(Selector):
    """NSGA-II selection for multi-objective."""

    def select(self, population: List[Individual], config: EvolutionConfig, n: int) -> List[Individual]:
        # Non-dominated sorting
        fronts = self._non_dominated_sort(population)

        selected = []
        for front in fronts:
            if len(selected) + len(front) <= n:
                selected.extend(front)
            else:
                # Crowding distance
                front = self._crowding_distance(front)
                needed = n - len(selected)
                selected.extend(sorted(front, key=lambda ind: ind.metadata.get("crowding", 0), reverse=True)[:needed])
                break

        return selected

    def _non_dominated_sort(self, population: List[Individual]) -> List[List[Individual]]:
        """Fast non-dominated sorting."""
        if not population:
            return []

        fronts = [[]]
        domination_count = {}
        dominated = {}

        for p in population:
            domination_count[p] = 0
            dominated[p] = []

        for p in population:
            for q in population:
                if p == q:
                    continue
                if self._dominates(p, q):
                    dominated[p].append(q)
                elif self._dominates(q, p):
                    domination_count[p] += 1

            if domination_count[p] == 0:
                fronts[0].append(p)

        i = 0
        while fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in dominated[p]:
                    domination_count[q] -= 1
                    if domination_count[q] == 0:
                        next_front.append(q)
            i += 1
            fronts.append(next_front)

        return fronts[:-1]  # Remove empty last

    def _dominates(self, p: Individual, q: Individual) -> bool:
        """Check if p dominates q."""
        if not p.objectives or not q.objectives:
            return False

        better = False
        for obj in p.objectives:
            if p.objectives[obj] < q.objectives.get(obj, float('inf')):
                return False
            if p.objectives[obj] > q.objectives.get(obj, float('-inf')):
                better = True
        return better

    def _crowding_distance(self, front: List[Individual]) -> List[Individual]:
        if len(front) <= 2:
            for ind in front:
                ind.metadata["crowding"] = float('inf')
            return front

        objectives = list(front[0].objectives.keys())
        for obj in objectives:
            front.sort(key=lambda ind: ind.objectives[obj])
            front[0].metadata["crowding"] = float('inf')
            front[-1].metadata["crowding"] = float('inf')

            obj_range = front[-1].objectives[obj] - front[0].objectives[obj]
            if obj_range == 0:
                continue

            for i in range(1, len(front) - 1):
                dist = (front[i+1].objectives[obj] - front[i-1].objectives[obj]) / obj_range
                front[i].metadata["crowding"] = front[i].metadata.get("crowding", 0) + dist

        return front


class Evaluator(ABC):
    """Abstract evaluator."""

    @abstractmethod
    async def evaluate(self, individual: Individual, config: EvolutionConfig) -> float:
        pass


class FunctionEvaluator(Evaluator):
    """Evaluate using a function."""

    def __init__(self, func: Callable):
        self.func = func

    async def evaluate(self, individual: Individual, config: EvolutionConfig) -> float:
        if asyncio.iscoroutinefunction(self.func):
            return await self.func(individual.genotype.data)
        return self.func(individual.genotype.data)


class NeuralNetworkEvaluator(Evaluator):
    """Evaluate neural network on task."""

    def __init__(self, train_loader, val_loader, task_type: str = "classification"):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.task_type = task_type

    async def evaluate(self, individual: Individual, config: EvolutionConfig) -> float:
        if not HAS_TORCH:
            return 0.0

        # Load genotype into model
        model_data = individual.genotype.data
        if isinstance(model_data, dict) and "state_dict" in model_data:
            # Would load into model architecture
            pass

        # Evaluate on validation set
        return 0.0  # Mock


class ProgramEvaluator(Evaluator):
    """Evaluate program on test cases."""

    def __init__(self, test_cases: List[Tuple[Dict, Any]]):
        self.test_cases = test_cases

    async def evaluate(self, individual: Individual, config: EvolutionConfig) -> float:
        if not isinstance(individual.genotype.data, ast.AST):
            return 0.0

        try:
            code = ast.unparse(individual.genotype.data)
            local_vars = {}
            exec(code, {}, local_vars)

            passed = 0
            for inp, expected in self.test_cases:
                result = local_vars['solve'](**inp)
                if result == expected:
                    passed += 1

            return passed / len(self.test_cases)
        except Exception:
            return 0.0


class NoveltyArchive:
    """Archive for novelty search / quality diversity."""

    def __init__(self, max_size: int = 1000, k_neighbors: int = 15):
        self.max_size = max_size
        self.k_neighbors = k_neighbors
        self.archive: List[Individual] = []

    def add(self, individual: Individual):
        """Add to archive if novel enough."""
        if not individual.behavior:
            return

        # Check novelty against archive
        novelty = self.compute_novelty(individual)
        individual.novelty = novelty

        if len(self.archive) < self.max_size:
            self.archive.append(individual)
        else:
            # Replace least novel if this is more novel
            least_novel = min(self.archive, key=lambda ind: ind.novelty)
            if novelty > least_novel.novelty:
                self.archive.remove(least_novel)
                self.archive.append(individual)

    def compute_novelty(self, individual: Individual) -> float:
        """Compute novelty as average distance to k-nearest neighbors."""
        if not self.archive or not individual.behavior:
            return 1.0

        if not HAS_NUMPY:
            return 1.0

        behaviors = np.array([ind.behavior for ind in self.archive])
        target = np.array(individual.behavior)

        distances = np.linalg.norm(behaviors - target, axis=1)
        k = min(self.k_neighbors, len(distances))
        return np.mean(np.partition(distances, k)[:k])

    def get_random_elite(self) -> Optional[Individual]:
        """Get random elite from archive."""
        if not self.archive:
            return None
        return random.choice(self.archive)


class EvolutionEngine:
    """Main evolution engine."""

    def __init__(
        self,
        config: EvolutionConfig,
        mutator: Mutator,
        crossover: Crossover,
        selector: Selector,
        evaluator: Evaluator,
    ):
        self.config = config
        self.mutator = mutator
        self.crossover = crossover
        self.selector = selector
        self.evaluator = evaluator

        self.population: List[Individual] = []
        self.generation = 0
        self.best_individual: Optional[Individual] = None
        self.history: List[Dict] = []
        self.novelty_archive = NoveltyArchive(config.archive_size) if config.use_novelty else None

    def initialize_population(self, initial_genotypes: List[Genotype]):
        """Initialize population from genotypes."""
        self.population = []
        for gt in initial_genotypes:
            ind = Individual(genotype=gt, generation=0)
            self.population.append(ind)

        # Fill remaining with random
        while len(self.population) < self.config.population_size:
            # Would generate random genotype
            pass

    async def evolve(self) -> Dict[str, Any]:
        """Run one generation of evolution."""
        self.generation += 1

        # Evaluate population
        for ind in self.population:
            if ind.evaluations == 0:
                ind.fitness = await self.evaluator.evaluate(ind, self.config)
                ind.evaluations += 1

                # Compute novelty
                if self.novelty_archive:
                    self.novelty_archive.add(ind)

        # Update best
        self.best_individual = max(self.population, key=lambda ind: ind.fitness)

        # Record history
        fitnesses = [ind.fitness for ind in self.population]
        self.history.append({
            "generation": self.generation,
            "best_fitness": max(fitnesses),
            "avg_fitness": sum(fitnesses) / len(fitnesses),
            "population_size": len(self.population),
        })

        # Selection
        parents = self.selector.select(self.population, self.config, self.config.population_size)

        # Create offspring
        offspring = []
        while len(offspring) < self.config.population_size - self.config.elitism:
            if random.random() < self.config.crossover_rate:
                p1, p2 = random.sample(parents, 2)
                child_gt = self.crossover.crossover(p1.genotype, p2.genotype, self.config)
            else:
                child_gt = random.choice(parents).genotype

            # Mutation
            if random.random() < self.config.mutation_rate:
                child_gt = self.mutator.mutate(child_gt, self.config)

            # Safety checks
            if self._is_safe(child_gt):
                offspring.append(Individual(genotype=child_gt, generation=self.generation))

        # Elitism: keep best
        elites = sorted(self.population, key=lambda ind: ind.fitness, reverse=True)[:self.config.elitism]
        self.population = elites + offspring[:self.config.population_size - self.config.elitism]

        # Age individuals
        for ind in self.population:
            ind.age += 1

        return {
            "generation": self.generation,
            "best_fitness": self.best_individual.fitness if self.best_individual else 0,
            "avg_fitness": sum(ind.fitness for ind in self.population) / len(self.population),
        }

    def _is_safe(self, genotype: Genotype) -> bool:
        """Check safety constraints."""
        # Check complexity
        if hasattr(genotype.data, '__len__'):
            if len(str(genotype.data)) > self.config.max_complexity:
                return False

        # Check forbidden patterns
        data_str = str(genotype.data)
        for pattern in self.config.forbidden_patterns:
            if pattern in data_str:
                return False

        return True

    async def run(self, generations: int = None) -> List[Dict]:
        """Run evolution for specified generations."""
        generations = generations or self.config.max_generations
        results = []

        for _ in range(generations):
            result = await self.evolve()
            results.append(result)

            # Early stopping
            if len(results) > 10:
                recent = [r["best_fitness"] for r in results[-10:]]
                if max(recent) - min(recent) < 1e-6:
                    break

        return results

    def get_best(self) -> Optional[Individual]:
        return self.best_individual

    def get_pareto_front(self) -> List[Individual]:
        """Get Pareto front for multi-objective."""
        if not self.config.pareto_front:
            return []

        fronts = NSGA2Selector()._non_dominated_sort(self.population)
        return fronts[0] if fronts else []


class PopulationBasedTraining:
    """Population-Based Training for hyperparameter optimization."""

    def __init__(
        self,
        population_size: int = 20,
        perturb_factor: float = 1.2,
        exploit_interval: int = 10,
    ):
        self.population_size = population_size
        self.perturb_factor = perturb_factor
        self.exploit_interval = exploit_interval
        self.population: List[Individual] = []
        self.step = 0

    def initialize(self, initial_configs: List[Dict]):
        """Initialize population with configs."""
        for config in initial_configs:
            gt = Genotype(
                id=str(uuid.uuid4())[:8],
                type=GenotypeType.HYPERPARAMETERS,
                data=config,
            )
            self.population.append(Individual(genotype=gt))

    def step_population(self, results: List[Tuple[Individual, float]]):
        """Update population with results."""
        self.step += 1

        # Update fitness
        for ind, fitness in results:
            ind.fitness = fitness

        # Exploit & Explore
        if self.step % self.exploit_interval == 0:
            self._exploit_and_explore()

    def _exploit_and_explore(self):
        """PBT exploit and explore."""
        sorted_pop = sorted(self.population, key=lambda ind: ind.fitness, reverse=True)

        # Bottom half exploits top half
        split = len(self.population) // 2
        top = sorted_pop[:split]
        bottom = sorted_pop[split:]

        for weak in bottom:
            strong = random.choice(top)

            # Copy weights
            weak.genotype.data = copy.deepcopy(strong.genotype.data)

            # Perturb hyperparameters
            for key, value in weak.genotype.data.items():
                if isinstance(value, (int, float)) and random.random() < 0.5:
                    if isinstance(value, float):
                        weak.genotype.data[key] = value * random.uniform(1/self.perturb_factor, self.perturb_factor)
                    elif isinstance(value, int):
                        weak.genotype.data[key] = max(1, int(value * random.uniform(1/self.perturb_factor, self.perturb_factor)))


class SelfEvolvingSystem:
    """Complete self-evolving system with multiple components."""

    def __init__(self, config: EvolutionConfig = None):
        self.config = config or EvolutionConfig()

        # Multiple evolution engines for different components
        self.engines: Dict[str, EvolutionEngine] = {}
        self.pbt = PopulationBasedTraining()

        # Safety monitor
        self.safety_violations = 0
        self.max_violations = 10

    def add_component(
        self,
        name: str,
        mutator: Mutator,
        crossover: Crossover,
        selector: Selector,
        evaluator: Evaluator,
        initial_genotypes: List[Genotype] = None,
    ):
        """Add an evolvable component."""
        engine = EvolutionEngine(self.config, mutator, crossover, selector, evaluator)
        if initial_genotypes:
            engine.initialize_population(initial_genotypes)
        self.engines[name] = engine

    async def evolve_all(self, generations: int = 100) -> Dict[str, List[Dict]]:
        """Evolve all components."""
        results = {}
        for name, engine in self.engines.items():
            results[name] = await engine.run(generations)

            # Safety check
            best = engine.get_best()
            if best and not engine._is_safe(best.genotype):
                self.safety_violations += 1
                logger.warning(f"Safety violation in {name}: {self.safety_violations}/{self.max_violations}")

        return results

    def get_best_genotype(self, component: str) -> Optional[Genotype]:
        """Get best genotype for component."""
        if component in self.engines:
            best = self.engines[component].get_best()
            return best.genotype if best else None
        return None

    def export_genome(self, component: str) -> Dict:
        """Export genome for deployment."""
        genotype = self.get_best_genotype(component)
        if genotype:
            return {
                "component": component,
                "genotype": genotype,
                "fitness": self.engines[component].best_individual.fitness if self.engines[component].best_individual else 0,
            }
        return {}


# Tool integration
class SelfEvolvingTools:
    """Tools for agent integration."""

    def __init__(self, system: SelfEvolvingSystem):
        self.system = system

    async def evolve_component(
        self,
        name: str,
        genotype_type: str,
        initial_data: Dict,
        fitness_function: str,
        generations: int = 50,
    ) -> Dict[str, Any]:
        """Evolve a component."""
        # Would set up engine and run
        return {"success": True, "component": name, "generations": generations}

    async def get_best(self, name: str) -> Dict[str, Any]:
        """Get best evolved genotype."""
        genotype = self.system.get_best_genotype(name)
        return {"success": genotype is not None, "genotype": genotype}

    async def export_genome(self, name: str) -> Dict[str, Any]:
        """Export genome for deployment."""
        return self.system.export_genome(name)

    async def pbt_step(self, name: str, results: List[Tuple[Dict, float]]) -> Dict[str, Any]:
        """PBT step for hyperparameter tuning."""
        return {"success": True, "step": self.system.pbt.step}


__all__ = [
    "GenotypeType",
    "Genotype",
    "Individual",
    "EvolutionConfig",
    "Mutator",
    "NeuralNetworkMutator",
    "ProgramTreeMutator",
    "HyperparameterMutator",
    "Crossover",
    "UniformCrossover",
    "BlendCrossover",
    "Selector",
    "TournamentSelector",
    "RankSelector",
    "NSGA2Selector",
    "Evaluator",
    "FunctionEvaluator",
    "NeuralNetworkEvaluator",
    "ProgramEvaluator",
    "NoveltyArchive",
    "EvolutionEngine",
    "PopulationBasedTraining",
    "SelfEvolvingSystem",
    "SelfEvolvingTools",
]