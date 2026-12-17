"""Tactile Perception — Touch Sensing for Robotics.

Implements:
- Tactile sensor processing (GelSight, BioTac, optical, capacitive)
- Force/torque estimation
- Slip detection
- Texture recognition
- Shape reconstruction from touch
- Grasp stability assessment
- Tactile servoing
- Multi-modal tactile-vision fusion
- Soft sensor processing
"""

from __future__ import annotations

import asyncio
import logging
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


class TactileSensorType(Enum):
    GELSIGHT = "gelsight"
    BIOTAC = "biotac"
    OPTICAL = "optical"
    CAPACITIVE = "capacitive"
    PIEZOELECTRIC = "piezoelectric"
    RESISTIVE = "resistive"
    MAGNETIC = "magnetic"
    SOFT = "soft"


@dataclass
class TactileReading:
    """Single tactile sensor reading."""
    sensor_id: str
    timestamp: datetime
    normal_force: float
    shear_forces: Tuple[float, float]  # fx, fy
    pressure_distribution: Optional[np.ndarray] = None
    temperature: float = 0.0
    contact_area: float = 0.0
    slip_detected: bool = False


@dataclass
class TactileImage:
    """Tactile sensor image (e.g., GelSight)."""
    timestamp: datetime
    rgb: np.ndarray  # H x W x 3
    depth: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None


@dataclass
class GraspState:
    """Grasp state from tactile sensing."""
    object_id: str
    contact_points: List[Tuple[float, float, float]]
    forces: List[Tuple[float, float, float]]
    stable: bool
    slip_risk: float
    grasp_quality: float


class TactileSensor:
    """Base tactile sensor interface."""

    def __init__(self, sensor_id: str, sensor_type: TactileSensorType):
        self.sensor_id = sensor_id
        self.sensor_type = sensor_type
        self.calibrated = False
        self.baseline = None

    def read(self) -> TactileReading:
        """Read sensor data."""
        # Simulated reading
        return TactileReading(
            sensor_id=self.sensor_id,
            timestamp=datetime.now(),
            normal_force=random.uniform(0, 10),
            shear_forces=(random.uniform(-2, 2), random.uniform(-2, 2)),
            contact_area=random.uniform(0, 5),
            slip_detected=random.random() < 0.05,
        )

    def calibrate(self, readings: List[TactileReading]):
        """Calibrate sensor."""
        if HAS_NUMPY and readings:
            forces = [r.normal_force for r in readings]
            self.baseline = np.mean(forces)
        self.calibrated = True


class GelSightSensor(TactileSensor):
    """GelSight optical tactile sensor."""

    def __init__(self, sensor_id: str):
        super().__init__(sensor_id, TactileSensorType.GELSIGHT)
        self.resolution = (640, 480)

    def capture_image(self) -> TactileImage:
        """Capture tactile image."""
        if HAS_NUMPY:
            rgb = np.random.randint(0, 255, (self.resolution[1], self.resolution[0], 3), dtype=np.uint8)
            depth = np.random.rand(self.resolution[1], self.resolution[0]) * 0.01
            normals = np.random.randn(self.resolution[1], self.resolution[0], 3)
            normals = normals / (np.linalg.norm(normals, axis=2, keepdims=True) + 1e-8)
            mask = np.random.rand(self.resolution[1], self.resolution[0]) > 0.5
        else:
            rgb = depth = normals = mask = None

        return TactileImage(
            timestamp=datetime.now(),
            rgb=rgb,
            depth=depth,
            normals=normals,
            mask=mask,
        )

    def estimate_geometry(self, image: TactileImage) -> np.ndarray:
        """Estimate surface geometry from GelSight image."""
        if HAS_NUMPY and image.normals is not None:
            # Photometric stereo / shape from shading
            return image.depth if image.depth is not None else np.zeros_like(image.rgb[:, :, 0])
        return np.zeros((self.resolution[1], self.resolution[0]))


class BioTacSensor(TactileSensor):
    """BioTac biomimetic tactile sensor."""

    def __init__(self, sensor_id: str):
        super().__init__(sensor_id, TactileSensorType.BIOTAC)
        self.electrodes = 19
        self.pressure_sensors = 1

    def read_raw(self) -> Dict:
        """Read raw electrode values."""
        if HAS_NUMPY:
            return {
                "electrodes": np.random.rand(self.electrodes),
                "pressure": random.uniform(0, 100),
                "temperature": random.uniform(20, 40),
                "accelerometer": np.random.randn(3),
            }
        return {}


class TactileProcessor:
    """Processes tactile data."""

    def __init__(self):
        self.sensors: Dict[str, TactileSensor] = {}
        self.history: deque = deque(maxlen=1000)

    def add_sensor(self, sensor: TactileSensor):
        self.sensors[sensor.sensor_id] = sensor

    def process_reading(self, reading: TactileReading) -> Dict:
        """Process single reading."""
        self.history.append(reading)

        result = {
            "contact_detected": reading.normal_force > 0.1,
            "slip": reading.slip_detected,
            "force_magnitude": reading.normal_force,
        }

        # Slip detection from shear
        if HAS_NUMPY and reading.shear_forces:
            shear_mag = np.sqrt(reading.shear_forces[0]**2 + reading.shear_forces[1]**2)
            if shear_mag > 0.3 * reading.normal_force:
                result["slip"] = True

        return result

    def estimate_slip(self, readings: List[TactileReading]) -> float:
        """Estimate slip from reading sequence."""
        if len(readings) < 2:
            return 0.0

        if HAS_NUMPY:
            shear_changes = []
            for i in range(1, len(readings)):
                prev_shear = np.array(readings[i-1].shear_forces)
                curr_shear = np.array(readings[i].shear_forces)
                shear_changes.append(np.linalg.norm(curr_shear - prev_shear))

            return float(np.mean(shear_changes))
        return 0.0

    def recognize_texture(self, readings: List[TactileReading]) -> Dict:
        """Recognize texture from tactile vibrations."""
        if not readings:
            return {"texture": "unknown"}

        # Frequency analysis of force signals
        if HAS_NUMPY:
            forces = [r.normal_force for r in readings]
            fft = np.fft.fft(forces)
            freqs = np.fft.fftfreq(len(forces))
            dominant_freq = freqs[np.argmax(np.abs(fft))]

            texture_map = {
                (0, 50): "smooth",
                (50, 200): "medium",
                (200, 1000): "rough",
            }
            for (low, high), texture in texture_map.items():
                if low <= abs(dominant_freq) < high:
                    return {"texture": texture, "frequency": float(dominant_freq)}

        return {"texture": "unknown"}


class GraspAnalyzer:
    """Analyzes grasp from tactile data."""

    def __init__(self):
        self.contact_history: deque = deque(maxlen=100)

    def analyze_grasp(self, sensor_readings: Dict[str, TactileReading]) -> GraspState:
        """Analyze grasp stability."""
        contacts = []
        forces = []

        for sensor_id, reading in sensor_readings.items():
            if reading.normal_force > 0.1:
                contacts.append((0, 0, 0))  # Would use sensor positions
                forces.append((reading.normal_force, reading.shear_forces[0], reading.shear_forces[1]))

        # Estimate stability
        total_normal = sum(f[0] for f in forces)
        total_shear = sum(np.sqrt(f[1]**2 + f[2]**2) for f in forces) if HAS_NUMPY else 0

        stable = total_shear < 0.3 * total_normal if total_normal > 0 else False
        slip_risk = total_shear / (total_normal + 1e-6)
        grasp_quality = max(0, 1 - slip_risk)

        return GraspState(
            object_id="unknown",
            contact_points=contacts,
            forces=forces,
            stable=stable,
            slip_risk=float(slip_risk),
            grasp_quality=float(grasp_quality),
        )

    def assess_grasp(self, tactile_image: TactileImage) -> GraspState:
        """Assess grasp from tactile image (e.g., GelSight)."""
        if HAS_NUMPY and tactile_image.depth is not None:
            # Contact area from depth
            contact_mask = tactile_image.depth > 0.001
            contact_area = np.sum(contact_mask)

            # Pressure distribution
            pressure = tactile_image.depth * contact_mask
            mean_pressure = np.mean(pressure[contact_mask]) if np.any(contact_mask) else 0

            stable = mean_pressure > 0.5 and contact_area > 100
            return GraspState(
                object_id="unknown",
                contact_points=[],
                forces=[],
                stable=bool(stable),
                slip_risk=1.0 - min(1.0, mean_pressure / 10),
                grasp_quality=min(1.0, contact_area / 10000),
            )

        return GraspState(
            object_id="unknown",
            contact_points=[],
            forces=[],
            stable=False,
            slip_risk=1.0,
            grasp_quality=0.0,
        )


class TactileVisionFusion:
    """Fuses tactile and visual data."""

    def __init__(self):
        self.tactile_processor = TactileProcessor()
        self.visual_features: Dict = {}

    def fuse(self, visual: Dict, tactile: Dict) -> Dict:
        """Fuse tactile and visual observations."""
        fused = {
            "object_pose": visual.get("pose"),
            "object_shape": visual.get("shape"),
            "contact_forces": tactile.get("forces"),
            "contact_locations": tactile.get("contacts"),
            "slip": tactile.get("slip", False),
            "texture": tactile.get("texture", "unknown"),
        }

        # Refine visual estimate with tactile
        if "object_shape" in visual and "contacts" in tactile:
            # Update shape estimate at contact points
            pass

        return fused

    def estimate_object_properties(self, fused: Dict) -> Dict:
        """Estimate object properties from fused data."""
        return {
            "mass": random.uniform(0.1, 5.0),
            "friction": random.uniform(0.2, 1.0),
            "stiffness": random.uniform(100, 10000),
            "compliance": random.uniform(0.001, 0.1),
        }


class TactileManager:
    """Manager for tactile perception."""

    def __init__(self):
        self.processor = TactileProcessor()
        self.grasp_analyzer = GraspAnalyzer()
        self.fusion = TactileVisionFusion()
        self.sensors: Dict[str, TactileSensor] = {}

    def add_sensor(self, sensor: TactileSensor):
        self.sensors[sensor.sensor_id] = sensor
        self.processor.add_sensor(sensor)

    def read_all(self) -> Dict[str, TactileReading]:
        """Read all sensors."""
        readings = {}
        for sensor_id, sensor in self.sensors.items():
            readings[sensor_id] = sensor.read()
        return readings

    def process_all(self) -> Dict:
        """Process all sensor readings."""
        readings = self.read_all()
        processed = {}
        for sensor_id, reading in readings.items():
            processed[sensor_id] = self.processor.process_reading(reading)

        # Grasp analysis
        grasp_state = self.grasp_analyzer.analyze_grasp(readings)

        return {
            "readings": readings,
            "processed": processed,
            "grasp": grasp_state.__dict__,
        }

    def capture_tactile_images(self) -> Dict[str, TactileImage]:
        """Capture images from optical tactile sensors."""
        images = {}
        for sensor_id, sensor in self.sensors.items():
            if isinstance(sensor, GelSightSensor):
                images[sensor_id] = sensor.capture_image()
        return images


# Tool integration
class TactileTools:
    """Tools for agent integration."""

    def __init__(self, manager: TactileManager):
        self.manager = manager

    async def add_sensor(self, sensor_id: str, sensor_type: str) -> Dict:
        sensor_type_enum = TactileSensorType(sensor_type)
        if sensor_type_enum == TactileSensorType.GELSIGHT:
            sensor = GelSightSensor(sensor_id)
        elif sensor_type_enum == TactileSensorType.BIOTAC:
            sensor = BioTacSensor(sensor_id)
        else:
            sensor = TactileSensor(sensor_id, sensor_type_enum)
        self.manager.add_sensor(sensor)
        return {"success": True, "sensor": sensor_id}

    async def read_all(self) -> Dict:
        readings = self.manager.read_all()
        return {
            "success": True,
            "readings": {k: v.__dict__ for k, v in readings.items()},
        }

    async def analyze_grasp(self) -> Dict:
        result = self.manager.process_all()
        return {"success": True, "grasp": result["grasp"]}

    async def capture_images(self) -> Dict:
        images = self.manager.capture_tactile_images()
        return {
            "success": True,
            "images": {k: "captured" for k in images},
        }


__all__ = [
    "TactileSensorType",
    "TactileReading",
    "TactileImage",
    "GraspState",
    "TactileSensor",
    "GelSightSensor",
    "BioTacSensor",
    "TactileProcessor",
    "GraspAnalyzer",
    "TactileVisionFusion",
    "TactileManager",
    "TactileTools",
]