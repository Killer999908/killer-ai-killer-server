"""Unit tests for the advanced Killer AI tools."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

import killer.tools.code_intel as _code_intel
import killer.tools.multi_agent_solve as _multi_agent_solve
import killer.tools.net_intel as _net_intel
import killer.tools.system_control as _system_control
import killer.tools.task_planner as _task_planner
import killer.tools.web_intel as _web_intel
from killer.core.registry import ToolRegistry


@pytest.fixture(autouse=True)
def _ensure_registered():
    for mod in (
        _system_control,
        _web_intel,
        _code_intel,
        _net_intel,
        _task_planner,
        _multi_agent_solve,
    ):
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


def test_lesson_manage_and_proactive_watcher(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    lm = ToolRegistry.create("lesson_manage")
    rec = lm.execute(
        action="record",
        topic="ollama",
        lesson="Use /api/chat for tool calling instead of /api/generate",
    )
    assert rec.success

    recalled = lm.execute(action="recall", topic="ollama")
    assert recalled.success
    data = json.loads(recalled.content)
    assert data["count"] == 1
    assert "/api/chat" in data["lessons"][0]["lesson"]

    from killer.daemon.proactive_watcher import ProactiveWatcher

    watcher = ProactiveWatcher(cpu_threshold=0.0)
    alerts = watcher.check_once()
    assert any(a["type"] == "system_cpu" for a in alerts)


def test_voice_streaming_and_wake_word():
    import numpy as np
    from killer.killer_voice import energy_vad, matches_wake_word, split_sentences

    assert split_sentences("Hello sir. All systems nominal! Ready?") == [
        "Hello sir.",
        "All systems nominal!",
        "Ready?",
    ]
    matched, cmd = matches_wake_word("Hey Killer check system status")
    assert matched and cmd == "check system status"
    assert not energy_vad(np.zeros(100, dtype=np.float32))
    assert energy_vad(np.ones(100, dtype=np.float32) * 0.5)


def test_vision_and_multi_agent_registered():
    sa = ToolRegistry.create("screen_analyze")
    assert sa.spec.name == "screen_analyze"
    ma = ToolRegistry.create("multi_agent_solve")
    assert ma.spec.name == "multi_agent_solve"
    assert not ma.execute(prompt="").success


def test_permission_gated_shell_exec(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    import killer.tools.proactive_tools as pt
    from killer.server import killer_brain as kb
    from killer.tools.approval_store import ApprovalStore

    pt._store = ApprovalStore(tmp_path / "approvals.db")

    # 1. First call stages command for permission
    msg = kb._run_tool_raw("conv-test", "shell_exec", {"command": "echo killer_ok"})
    assert "awaiting user permission" in msg
    draft = kb._DRAFTS.pop("conv-test")
    assert draft["kind"] == "shell"

    # 2. User grants "always yes" -> runs and remembers
    out = kb._approved("conv-test", draft, "always yes")
    assert out is not None and "killer_ok" in out

    # 3. Second call runs directly without staging
    out2 = kb._run_tool_raw("conv-test", "shell_exec", {"command": "echo killer_fast"})
    assert "killer_fast" in out2
