"""Smart home / IoT bridge tool - real MQTT device control."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_MQTT_BROKER = os.environ.get("MQTT_BROKER", "localhost")
_MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
_MQTT_USER = os.environ.get("MQTT_USER", "")
_MQTT_PASS = os.environ.get("MQTT_PASS", "")

# Thread-safe device state cache
_device_states = {}
_states_lock = threading.Lock()


def _mqtt_available():
    try:
        import paho.mqtt.client
        return True
    except ImportError:
        return False


def _get_client():
    import paho.mqtt.client as mqtt
    client = mqtt.Client()
    if _MQTT_USER:
        client.username_pw_set(_MQTT_USER, _MQTT_PASS)
    return client


def _publish(topic, payload):
    if not _mqtt_available():
        return False, "paho-mqtt not installed"
    try:
        client = _get_client()
        client.connect(_MQTT_BROKER, _MQTT_PORT, 60)
        client.publish(topic, payload, qos=1)
        client.disconnect()
        return True, "published"
    except Exception as exc:
        return False, str(exc)


@ToolRegistry.register("smart_home_iot")
class SmartHomeIoTTool(BaseTool):
    tool_id = "smart_home_iot"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="smart_home_iot",
            description="Control smart home devices via MQTT: lights, thermostat, fans, switches, sensors.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "list | get_state | set_brightness | set_temp | set_mode | set_fan | publish | subscribe"},
                    "device": {"type": "string", "description": "Device name (lights, thermostat, fan, etc.)."},
                    "value": {"type": "string", "description": "Value to set (brightness 0-100, temp in C, mode, speed, raw payload)."},
                    "topic": {"type": "string", "description": "MQTT topic for publish/subscribe."},
                },
                "required": ["action"],
            },
            category="iot",
        )

    def execute(self, **params):
        action = params.get("action", "")
        device = params.get("device", "lights")
        value = params.get("value", None)
        topic = params.get("topic", "")

        if not _mqtt_available():
            return ToolResult(tool_name="smart_home_iot", success=False, content="paho-mqtt not installed. Run: pip install paho-mqtt")

        if action == "list":
            try:
                client = _get_client()
                client.connect(_MQTT_BROKER, _MQTT_PORT, 60)
                # Subscribe to common topics and wait for messages
                client.subscribe("#")
                collected = []
                def on_message(client, userdata, msg):
                    collected.append({"topic": msg.topic, "payload": msg.payload.decode(errors="replace")})
                client.on_message = on_message
                client.loop_start()
                time.sleep(2)
                client.loop_stop()
                client.disconnect()
                if collected:
                    return ToolResult(tool_name="smart_home_iot", success=True, content=json.dumps(collected, indent=2))
                return ToolResult(tool_name="smart_home_iot", success=True, content="No MQTT messages received in 2s")
            except Exception as exc:
                return ToolResult(tool_name="smart_home_iot", success=False, content="MQTT error: %s" % exc)

        if action == "get_state":
            with _states_lock:
                dev = _device_states.get(device, {"state": "unknown"})
            return ToolResult(tool_name="smart_home_iot", success=True, content=json.dumps(dev))

        if action == "set_brightness":
            if device != "lights" or value is None:
                return ToolResult(tool_name="smart_home_iot", success=False, content="set_brightness only for lights, value 0-100")
            try:
                v = int(value)
            except (ValueError, TypeError):
                return ToolResult(tool_name="smart_home_iot", success=False, content="brightness must be integer 0-100")
            if not (0 <= v <= 100):
                return ToolResult(tool_name="smart_home_iot", success=False, content="brightness must be 0-100")
            ok, msg = _publish("home/lights/brightness", str(v))
            if not ok:
                return ToolResult(tool_name="smart_home_iot", success=False, content="MQTT publish failed: %s" % msg)
            with _states_lock:
                _device_states["lights"] = {"brightness": v, "state": "on" if v > 0 else "off"}
            return ToolResult(tool_name="smart_home_iot", success=True, content="Lights set to %s%%" % v)

        if action == "set_temp":
            if device != "thermostat" or value is None:
                return ToolResult(tool_name="smart_home_iot", success=False, content="set_temp only for thermostat, value in C")
            try:
                v = float(value)
            except (ValueError, TypeError):
                return ToolResult(tool_name="smart_home_iot", success=False, content="temp must be number")
            ok, msg = _publish("home/thermostat/temp", str(v))
            if not ok:
                return ToolResult(tool_name="smart_home_iot", success=False, content="MQTT publish failed: %s" % msg)
            with _states_lock:
                _device_states["thermostat"] = _device_states.get("thermostat", {})
                _device_states["thermostat"]["temp"] = v
            return ToolResult(tool_name="smart_home_iot", success=True, content="Thermostat set to %sC" % v)

        if action == "set_mode":
            if device != "thermostat" or value is None:
                return ToolResult(tool_name="smart_home_iot", success=False, content="set_mode only for thermostat, mode: auto/heat/cool")
            if value not in ("auto", "heat", "cool"):
                return ToolResult(tool_name="smart_home_iot", success=False, content="mode must be auto/heat/cool")
            ok, msg = _publish("home/thermostat/mode", str(value))
            if not ok:
                return ToolResult(tool_name="smart_home_iot", success=False, content="MQTT publish failed: %s" % msg)
            with _states_lock:
                _device_states["thermostat"] = _device_states.get("thermostat", {})
                _device_states["thermostat"]["mode"] = value
            return ToolResult(tool_name="smart_home_iot", success=True, content="Thermostat mode set to %s" % value)

        if action == "set_fan":
            if device != "fan" or value is None:
                return ToolResult(tool_name="smart_home_iot", success=False, content="set_fan only for fan, speed: low/med/high")
            if value not in ("low", "med", "high"):
                return ToolResult(tool_name="smart_home_iot", success=False, content="speed must be low/med/high")
            ok, msg = _publish("home/fan/speed", str(value))
            if not ok:
                return ToolResult(tool_name="smart_home_iot", success=False, content="MQTT publish failed: %s" % msg)
            with _states_lock:
                _device_states["fan"] = {"speed": value, "state": "on"}
            return ToolResult(tool_name="smart_home_iot", success=True, content="Fan set to %s" % value)

        if action == "publish":
            if not topic or value is None:
                return ToolResult(tool_name="smart_home_iot", success=False, content="topic and value required for publish")
            ok, msg = _publish(topic, str(value))
            if not ok:
                return ToolResult(tool_name="smart_home_iot", success=False, content="MQTT publish failed: %s" % msg)
            return ToolResult(tool_name="smart_home_iot", success=True, content="Published to %s" % topic)

        if action == "subscribe":
            if not topic:
                return ToolResult(tool_name="smart_home_iot", success=False, content="topic required")
            try:
                client = _get_client()
                client.connect(_MQTT_BROKER, _MQTT_PORT, 60)
                client.subscribe(topic)
                collected = []
                def on_message(client, userdata, msg):
                    collected.append({"topic": msg.topic, "payload": msg.payload.decode(errors="replace")})
                client.on_message = on_message
                client.loop_start()
                time.sleep(2)
                client.loop_stop()
                client.disconnect()
                if collected:
                    return ToolResult(tool_name="smart_home_iot", success=True, content=json.dumps(collected, indent=2))
                return ToolResult(tool_name="smart_home_iot", success=True, content="No messages on %s in 2s" % topic)
            except Exception as exc:
                return ToolResult(tool_name="smart_home_iot", success=False, content="MQTT subscribe failed: %s" % exc)

        return ToolResult(tool_name="smart_home_iot", success=False, content="Unknown action: %s" % action)


__all__ = ["SmartHomeIoTTool"]
