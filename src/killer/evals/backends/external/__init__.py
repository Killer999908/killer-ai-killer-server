"""External-framework subprocess backends (Hermes Agent, OpenClaw)."""

from killer.evals.backends.external.hermes_agent import HermesBackend
from killer.evals.backends.external.openclaw import OpenClawBackend

__all__ = ["HermesBackend", "OpenClawBackend"]
