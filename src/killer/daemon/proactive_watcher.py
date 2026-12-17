"""Proactive background watcher daemon — monitors system health and pending tasks."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

import psutil

logger = logging.getLogger(__name__)


class ProactiveWatcher:
    """Background daemon that monitors system telemetry and critical tasks."""

    def __init__(
        self,
        interval_seconds: float = 60.0,
        cpu_threshold: float = 92.0,
        mem_threshold: float = 90.0,
        disk_threshold: float = 92.0,
        on_alert: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.interval_seconds = max(5.0, interval_seconds)
        self.cpu_threshold = cpu_threshold
        self.mem_threshold = mem_threshold
        self.disk_threshold = disk_threshold
        self.on_alert = on_alert
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=50)

    def check_once(self) -> List[Dict[str, Any]]:
        """Run a single check pass and return any newly triggered alerts."""
        new_alerts: List[Dict[str, Any]] = []
        now = time.time()

        try:
            cpu = psutil.cpu_percent(interval=0.1)
            mem = psutil.virtual_memory().percent
            disk = psutil.disk_usage("/").percent

            if cpu >= self.cpu_threshold:
                new_alerts.append(
                    {"type": "system_cpu", "value": cpu, "message": f"High CPU usage: {cpu}%", "ts": now}
                )
            if mem >= self.mem_threshold:
                new_alerts.append(
                    {"type": "system_memory", "value": mem, "message": f"High memory usage: {mem}%", "ts": now}
                )
            if disk >= self.disk_threshold:
                new_alerts.append(
                    {"type": "system_disk", "value": disk, "message": f"Low disk space: {disk}% used", "ts": now}
                )
        except Exception as exc:
            logger.debug("ProactiveWatcher system check failed: %s", exc)

        for alert in new_alerts:
            self.alerts.append(alert)
            if self.on_alert:
                try:
                    self.on_alert(alert)
                except Exception:
                    pass
        return new_alerts

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="killer-proactive-watcher", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.check_once()
            self._stop.wait(self.interval_seconds)


_watcher: Optional[ProactiveWatcher] = None


def get_watcher() -> ProactiveWatcher:
    global _watcher
    if _watcher is None:
        _watcher = ProactiveWatcher()
    return _watcher


__all__ = ["ProactiveWatcher", "get_watcher"]
