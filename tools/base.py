"""Base class for KILLER tool adapters."""
from abc import ABC, abstractmethod


class ToolAdapter(ABC):
    name = "base"
    description = ""

    def __init__(self, executor):
        self.executor = executor

    @abstractmethod
    def run(self, args: list[str], target: str | None, session) -> dict:
        """Return the Executor result dict."""
