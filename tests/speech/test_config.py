"""Tests for speech configuration."""

from killer.core.config import SpeechConfig, KillerConfig


def test_speech_config_defaults():
    cfg = SpeechConfig()
    assert cfg.backend == "auto"
    assert cfg.model == "base"
    assert cfg.language == ""
    assert cfg.device == "auto"
    assert cfg.compute_type == "float16"


def test_killer_config_has_speech():
    cfg = KillerConfig()
    assert hasattr(cfg, "speech")
    assert isinstance(cfg.speech, SpeechConfig)
    assert cfg.speech.backend == "auto"


def test_killer_system_has_speech_backend():
    """KillerSystem has a speech_backend attribute."""
    from killer.system import KillerSystem

    assert "speech_backend" in KillerSystem.__dataclass_fields__
