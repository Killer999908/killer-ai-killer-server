"""Unit tests for the advanced Killer AI tools."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

import killer.tools.code_intel as _code_intel
import killer.tools.net_intel as _net_intel
import killer.tools.system_control as _system_control
import killer.tools.task_planner as _task_planner
import killer.tools.web_intel as _web_intel
from killer.core.registry import ToolRegistry


@pytest.fixture(autouse=True)
def _ensure_registered():
    for mod in (_system_control, _web_intel, _code_intel, _net_intel, _task_planner):
        importlib.reload(mod)


def test_system_monitor_and_process_manage():
    mon = ToolRegistry.create("system_monitor")
    res = mon.execute(top_processes=3)
    assert res.success
    data = json.loads(res.content)
    assert "cpu_percent" in data
    assert "memory" in data
    assert len(data["top_processes"]) <= 3

    pm = ToolRegistry.create("process_manage")
    plist = pm.execute(action="list", query="python", limit=5)
    assert plist.success
    assert "processes" in json.loads(plist.content)

    bad_kill = pm.execute(action="kill", pid=1)
    assert not bad_kill.success


def test_code_intel_tools(tmp_path: Path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        '"""Module doc."""\n\nclass Greeter:\n    def hello(self, name: str) -> str:\n        return f"hi {name}"\n',
        encoding="utf-8",
    )

    ff = ToolRegistry.create("file_find")
    res_ff = ff.execute(path=str(tmp_path), pattern="*.py")
    assert res_ff.success
    assert json.loads(res_ff.content)["count"] == 1

    cs = ToolRegistry.create("code_search")
    res_cs = cs.execute(path=str(tmp_path), pattern="Greeter")
    assert res_cs.success
    assert json.loads(res_cs.content)["count"] == 1

    co = ToolRegistry.create("code_outline")
    res_co = co.execute(file_path=str(sample))
    assert res_co.success
    symbols = json.loads(res_co.content)["symbols"]
    assert symbols[0]["name"] == "Greeter"
    assert symbols[0]["methods"][0]["name"] == "hello"


def test_plan_manage_crud(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    pm = ToolRegistry.create("plan_manage")

    created = pm.execute(action="create", title="Build Jarvis killer", priority="high")
    assert created.success
    task_id = json.loads(created.content)["created_id"]

    listed = pm.execute(action="list")
    assert listed.success
    assert any(t["id"] == task_id for t in json.loads(listed.content)["tasks"])

    updated = pm.execute(action="update", task_id=task_id, status="done")
    assert updated.success

    deleted = pm.execute(action="delete", task_id=task_id)
    assert deleted.success


def test_net_diag_dns_and_ip():
    nd = ToolRegistry.create("net_diag")
    res_dns = nd.execute(action="dns", target="localhost")
    assert res_dns.success
    assert "addresses" in json.loads(res_dns.content)


def test_youtube_id_extraction():
    from killer.tools.web_intel import _extract_youtube_id

    assert _extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert _extract_youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert _extract_youtube_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
