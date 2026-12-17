"""Operators — persistent, scheduled autonomous agents."""

from killer.operators.loader import load_operator
from killer.operators.manager import OperatorManager
from killer.operators.types import OperatorManifest

__all__ = ["OperatorManifest", "OperatorManager", "load_operator"]
