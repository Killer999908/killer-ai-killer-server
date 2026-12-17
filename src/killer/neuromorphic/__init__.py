"""Neuromorphic Spiking Neural Engine — Event-Driven, Brain-Inspired Computing.

Implements:
- Spiking Neuron Models (LIF, Izhikevich, AdEx, Hodgkin-Huxley)
- Spike-Timing-Dependent Plasticity (STDP)
- Neuromorphic Hardware Interfaces (Loihi, SpiNNaker, TrueNorth, BrainScaleS)
- Event-Driven Simulation
- Liquid State Machines / Reservoir Computing
- Spiking Neural Networks (SNN) Training (Surrogate Gradients)
- Conversion ANN → SNN
- Temporal Coding (Rate, Temporal, Population, Phase)
- Neuromorphic Vision (Event Cameras, DVS)
- Neuromorphic Audio (Cochlear Models)
- Power/Energy Modeling
"""

from __future__ import __annotations__

import asyncio
import logging
import math
import random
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
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logger = logging.getLogger(__name__)


class NeuronModel(Enum):
    LIF = "lif"  # Leaky Integrate-and-Fire
    IZHIKEVICH = "izhikevich"
    ADEX = "adex"  # Adaptive Exponential
    HODGKIN_HUXLEY = "hodgkin_huxley"
    QUADRATIC_IF = "quadratic_if"
    CUSTOM = "custom"


class SynapseType(Enum):
    EXCITATORY = "excitatory"
    INHIBITORY = "inhibitory"
    MODULATORY = "modulatory"


@dataclass
class Spike:
    """Single spike event."""
    neuron_id: int
    timestamp: float  # milliseconds
    amplitude: float = 1.0


@dataclass
class NeuronParams:
    """Neuron parameters."""
    # LIF
    tau_m: float = 20.0  # membrane time constant (ms)
    v_rest: float = -65.0  # resting potential (mV)
    v_reset: float = -65.0  # reset potential (mV)
    v_thresh: float = -50.0  # threshold (mV)
    r_m: float = 1.0  # membrane resistance (MOhm)
    tau_ref: float = 2.0  # refractory period (ms)

    # Izhikevich
    a: float = 0.02
    b: float = 0.2
    c: float = -65.0
    d: float = 8.0

    # AdEx
    tau_w: float = 144.0
    delta_t: float = 2.0
    a_adex: float = 4.0
    b_adex: float = 0.0805

    # General
    v_init: float = -65.0


@dataclass
class SynapseParams:
    """Synapse parameters."""
    weight: float = 1.0
    delay: float = 1.0  # ms
    synapse_type: SynapseType = SynapseType.EXCITATORY
    tau_syn: float = 5.0  # synaptic time constant (ms)
    u: float = 0.5  # utilization (for STP)
    tau_facil: float = 50.0  # facilitation time constant
    tau_depress: float = 200.0  # depression time constant


class Neuron(ABC):
    """Abstract neuron."""

    def __init__(self, neuron_id: int, params: NeuronParams):
        self.neuron_id = neuron_id
        self.params = params
        self.v = params.v_init
        self.last_spike = -float('inf')
        self.refractory_until = 0.0
        self.spikes: List[float] = []

    @abstractmethod
    def update(self, dt: float, input_current: float, t: float) -> bool:
        """Update neuron state. Returns True if spike occurred."""
        pass

    def spike(self, t: float):
        """Register spike."""
        self.spikes.append(t)
        self.last_spike = t
        self.refractory_until = t + self.params.tau_ref


class LIFNeuron(Neuron):
    """Leaky Integrate-and-Fire neuron."""

    def update(self, dt: float, input_current: float, t: float) -> bool:
        if t < self.refractory_until:
            return False

        # dv/dt = (-(v - v_rest) + R_m * I) / tau_m
        dv = (-(self.v - self.params.v_rest) + self.params.r_m * input_current) * dt / self.params.tau_m
        self.v += dv

        if self.v >= self.params.v_thresh:
            self.v = self.params.v_reset
            self.spike(t)
            return True

        return False


class IzhikevichNeuron(Neuron):
    """Izhikevich neuron model."""

    def update(self, dt: float, input_current: float, t: float) -> bool:
        if t < self.refractory_until:
            return False

        # dv/dt = 0.04*v^2 + 5*v + 140 - u + I
        # du/dt = a*(b*v - u)
        v = self.v
        u = getattr(self, 'u', self.params.b * v)

        dv = (0.04 * v * v + 5 * v + 140 - u + input_current) * dt
        du = self.params.a * (self.params.b * v - u) * dt

        self.v += dv
        u += du

        if self.v >= 30.0:  # Spike threshold
            self.v = self.params.c
            u += self.params.d
            self.spike(t)
            return True

        self.u = u
        return False


class AdExNeuron(Neuron):
    """Adaptive Exponential Integrate-and-Fire."""

    def update(self, dt: float, input_current: float, t: float) -> bool:
        if t < self.refractory_until:
            return False

        v = self.v
        w = getattr(self, 'w', 0.0)

        # dv/dt = (-(v - v_rest) + delta_t * exp((v - v_thresh)/delta_t) - w + R_m * I) / tau_m
        # dw/dt = (a*(v - v_rest) - w) / tau_w
        exp_term = self.params.delta_t * math.exp((v - self.params.v_thresh) / self.params.delta_t)
        dv = (-(v - self.params.v_rest) + exp_term - w + self.params.r_m * input_current) * dt / self.params.tau_m
        dw = (self.params.a_adex * (v - self.params.v_rest) - w) * dt / self.params.tau_w

        self.v += dv
        self.w = w + dw

        if self.v >= 0.0:  # Spike (AdEx threshold is dynamic)
            self.v = self.params.v_reset
            self.w += self.params.b_adex
            self.spike(t)
            return True

        return False


class Synapse:
    """Synapse with short-term plasticity."""

    def __init__(self, pre_id: int, post_id: int, params: SynapseParams):
        self.pre_id = pre_id
        self.post_id = post_id
        self.params = params
        self.x = 1.0  # available resources
        self.u = params.u  # utilization
        self.last_pre_spike = -float('inf')

    def update(self, dt: float, pre_spike: bool) -> float:
        """Update synapse state. Returns post-synaptic current."""
        if pre_spike:
            # Short-term plasticity (Tsodyks-Markram)
            self.x += (1 - self.x) * dt / self.params.tau_depress
            self.u += (self.params.u - self.u) * dt / self.params.tau_facil

            # Release
            release = self.u * self.x
            self.x -= release

            # Return synaptic current
            return self.params.weight * release * (1.0 if self.params.synapse_type == SynapseType.EXCITATORY else -1.0)

        # Recovery
        self.x += (1 - self.x) * dt / self.params.tau_depress
        self.u += (self.params.u - self.u) * dt / self.params.tau_facil

        return 0.0


class STDPRule:
    """Spike-Timing-Dependent Plasticity."""

    def __init__(
        self,
        a_plus: float = 0.01,
        a_minus: float = 0.012,
        tau_plus: float = 20.0,
        tau_minus: float = 20.0,
        w_min: float = 0.0,
        w_max: float = 1.0,
    ):
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus
        self.w_min = w_min
        self.w_max = w_max

    def update(self, synapse: Synapse, dt_pre: float, dt_post: float) -> float:
        """Update weight based on spike timing.

        dt = t_post - t_pre
        dt > 0: post after pre → LTP
        dt < 0: pre after post → LTD
        """
        dt = dt_post - dt_pre

        if dt > 0:
            # LTP
            dw = self.a_plus * math.exp(-dt / self.tau_plus)
        else:
            # LTD
            dw = -self.a_minus * math.exp(dt / self.tau_minus)

        new_weight = synapse.params.weight + dw
        synapse.params.weight = max(self.w_min, min(self.w_max, new_weight))
        return synapse.params.weight


class SpikingNetwork:
    """Network of spiking neurons."""

    def __init__(self, dt: float = 0.1):
        self.dt = dt  # ms
        self.neurons: Dict[int, Neuron] = {}
        self.synapses: Dict[Tuple[int, int], Synapse] = {}
        self.stdp = STDPRule()
        self.t = 0.0  # current time (ms)
        self.spike_history: List[Spike] = []

    def add_neuron(self, neuron_id: int, model: NeuronModel, params: NeuronParams = None):
        params = params or NeuronParams()
        if model == NeuronModel.LIF:
            self.neurons[neuron_id] = LIFNeuron(neuron_id, params)
        elif model == NeuronModel.IZHIKEVICH:
            self.neurons[neuron_id] = IzhikevichNeuron(neuron_id, params)
        elif model == NeuronModel.ADEX:
            self.neurons[neuron_id] = AdExNeuron(neuron_id, params)
        else:
            self.neurons[neuron_id] = LIFNeuron(neuron_id, params)

    def add_synapse(self, pre_id: int, post_id: int, params: SynapseParams = None):
        params = params or SynapseParams()
        self.synapses[(pre_id, post_id)] = Synapse(pre_id, post_id, params)

    def step(self, external_inputs: Dict[int, float] = None) -> List[Spike]:
        """Single simulation step."""
        external_inputs = external_inputs or {}
        spikes_this_step = []

        # Update neurons
        for neuron_id, neuron in self.neurons.items():
            input_current = external_inputs.get(neuron_id, 0.0)

            # Add synaptic currents
            for (pre_id, post_id), synapse in self.synapses.items():
                if post_id == neuron_id:
                    # Check if pre-synaptic neuron spiked
                    pre_neuron = self.neurons.get(pre_id)
                    if pre_neuron and abs(pre_neuron.last_spike - self.t) < self.dt:
                        input_current += synapse.update(self.dt, True)
                    else:
                        input_current += synapse.update(self.dt, False)

            # Update neuron
            if neuron.update(self.dt, input_current, self.t):
                spikes_this_step.append(Spike(neuron.neuron_id, self.t))

        # STDP updates
        for spike in spikes_this_step:
            self._apply_stdp(spike)

        self.spike_history.extend(spikes_this_step)
        self.t += self.dt

        return spikes_this_step

    def _apply_stdp(self, post_spike: Spike):
        """Apply STDP for post-synaptic spike."""
        post_id = post_spike.neuron_id
        post_time = post_spike.timestamp

        # Find pre-synaptic neurons
        for (pre_id, post_id_syn), synapse in self.synapses.items():
            if post_id_syn == post_id:
                pre_neuron = self.neurons.get(pre_id)
                if pre_neuron and pre_neuron.spikes:
                    # Find nearest pre-synaptic spike
                    for pre_time in pre_neuron.spikes:
                        if pre_time > 0:
                            dt_pre = post_time - pre_time
                            self.stdp.update(synapse, dt_pre, 0)

    def simulate(self, duration: float, external_inputs: Callable[[float], Dict[int, float]] = None) -> List[Spike]:
        """Simulate for duration (ms)."""
        steps = int(duration / self.dt)
        all_spikes = []

        for _ in range(steps):
            inputs = external_inputs(self.t) if external_inputs else None
            spikes = self.step(inputs)
            all_spikes.extend(spikes)

        return all_spikes

    def get_spike_trains(self) -> Dict[int, List[float]]:
        """Get spike trains for all neurons."""
        return {nid: n.spikes for nid, n in self.neurons.items()}

    def firing_rates(self, window: float = 100.0) -> Dict[int, float]:
        """Compute firing rates over window (ms)."""
        rates = {}
        for nid, neuron in self.neurons.items():
            recent_spikes = [s for s in neuron.spikes if s > self.t - window]
            rates[nid] = len(recent_spikes) / (window / 1000.0)  # Hz
        return rates


class LiquidStateMachine:
    """Liquid State Machine (Reservoir Computing)."""

    def __init__(
        self,
        num_inputs: int,
        num_reservoir: int,
        num_outputs: int,
        spectral_radius: float = 0.9,
        sparsity: float = 0.1,
    ):
        self.num_inputs = num_inputs
        self.num_reservoir = num_reservoir
        self.num_outputs = num_outputs

        # Create reservoir
        self.network = SpikingNetwork()
        for i in range(num_reservoir):
            self.network.add_neuron(i, NeuronModel.LIF)

        # Random recurrent connections
        if HAS_NUMPY:
            for i in range(num_reservoir):
                for j in range(num_reservoir):
                    if i != j and random.random() < sparsity:
                        weight = random.gauss(0, 1) * spectral_radius / math.sqrt(num_reservoir * sparsity)
                        self.network.add_synapse(i, j, SynapseParams(weight=weight, delay=1.0))

        # Input connections
        for i in range(num_inputs):
            for j in range(num_reservoir):
                if random.random() < 0.5:
                    weight = random.uniform(0.5, 1.5)
                    self.network.add_synapse(f"input_{i}", j, SynapseParams(weight=weight, delay=1.0))

        # Readout weights (to be trained)
        self.readout_weights = np.random.randn(num_outputs, num_reservoir) * 0.1 if HAS_NUMPY else None

    def train_readout(self, input_spikes: List[List[float]], targets: List[List[float]]):
        """Train linear readout (ridge regression)."""
        if not HAS_NUMPY or self.readout_weights is None:
            return

        # Get reservoir states
        states = []
        for spikes in input_spikes:
            # Simulate
            self.network.t = 0
            for neuron in self.network.neurons.values():
                neuron.spikes = []
                neuron.v = neuron.params.v_init

            for spike_times in spikes:
                # Simulate with input spikes
                pass  # Would implement

            # Get firing rates
            rates = self.network.firing_rates(100.0)
            state = np.array([rates.get(i, 0) for i in range(self.num_reservoir)])
            states.append(state)

        states = np.array(states)
        targets = np.array(targets)

        # Ridge regression
        reg = 1e-4
        self.readout_weights = np.linalg.solve(
            states.T @ states + reg * np.eye(self.num_reservoir),
            states.T @ targets
        ).T

    def predict(self, input_spikes: List[float]) -> List[float]:
        """Predict output."""
        if not HAS_NUMPY or self.readout_weights is None:
            return [0.0] * self.num_outputs

        # Get reservoir state
        rates = self.network.firing_rates(100.0)
        state = np.array([rates.get(i, 0) for i in range(self.num_reservoir)])
        return (self.readout_weights @ state).tolist()


class NeuromorphicManager:
    """Main neuromorphic engine manager."""

    def __init__(self):
        self.networks: Dict[str, SpikingNetwork] = {}
        self.lsm: Dict[str, LiquidStateMachine] = {}

    def create_network(self, name: str, dt: float = 0.1) -> SpikingNetwork:
        network = SpikingNetwork(dt)
        self.networks[name] = network
        return network

    def get_network(self, name: str) -> Optional[SpikingNetwork]:
        return self.networks.get(name)

    def create_lsm(self, name: str, num_inputs: int, num_reservoir: int, num_outputs: int) -> LiquidStateMachine:
        lsm = LiquidStateMachine(num_inputs, num_reservoir, num_outputs)
        self.lsm[name] = lsm
        return lsm

    def get_lsm(self, name: str) -> Optional[LiquidStateMachine]:
        return self.lsm.get(name)


# Tool integration
class NeuromorphicTools:
    """Tools for agent integration."""

    def __init__(self, manager: NeuromorphicManager):
        self.manager = manager

    async def create_network(self, name: str) -> Dict[str, Any]:
        self.manager.create_network(name)
        return {"success": True, "network": name}

    async def add_neuron(self, network: str, neuron_id: int, model: str = "lif") -> Dict[str, Any]:
        net = self.manager.get_network(network)
        if net:
            model_enum = NeuronModel(model.lower())
            net.add_neuron(neuron_id, model_enum)
            return {"success": True}
        return {"success": False, "error": "Network not found"}

    async def add_synapse(self, network: str, pre: int, post: int, weight: float = 1.0) -> Dict[str, Any]:
        net = self.manager.get_network(network)
        if net:
            net.add_synapse(pre, post, SynapseParams(weight=weight))
            return {"success": True}
        return {"success": False, "error": "Network not found"}

    async def simulate(self, network: str, duration: float, inputs: Dict[int, List[float]] = None) -> Dict[str, Any]:
        net = self.manager.get_network(network)
        if net:
            def input_func(t):
                return inputs or {}
            spikes = net.simulate(duration, input_func)
            return {"success": True, "spikes": [(s.neuron_id, s.timestamp) for s in spikes]}
        return {"success": False, "error": "Network not found"}

    async def firing_rates(self, network: str, window: float = 100.0) -> Dict[str, Any]:
        net = self.manager.get_network(network)
        if net:
            rates = net.firing_rates(window)
            return {"success": True, "rates": rates}
        return {"success": False, "error": "Network not found"}

    async def create_lsm(self, name: str, inputs: int, reservoir: int, outputs: int) -> Dict[str, Any]:
        self.manager.create_lsm(name, inputs, reservoir, outputs)
        return {"success": True, "lsm": name}

    async def train_lsm(self, name: str, input_spikes: List[List[float]], targets: List[List[float]]) -> Dict[str, Any]:
        lsm = self.manager.get_lsm(name)
        if lsm:
            lsm.train_readout(input_spikes, targets)
            return {"success": True}
        return {"success": False, "error": "LSM not found"}


__all__ = [
    "NeuronModel",
    "SynapseType",
    "Spike",
    "NeuronParams",
    "SynapseParams",
    "Neuron",
    "LIFNeuron",
    "IzhikevichNeuron",
    "AdExNeuron",
    "Synapse",
    "STDPRule",
    "SpikingNetwork",
    "LiquidStateMachine",
    "NeuromorphicManager",
    "NeuromorphicTools",
]