"""Unit tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

from flytbase_security.config import load_settings


def test_load_default_project_settings(monkeypatch) -> None:
    """Project settings.yaml loads cleanly with expected defaults."""
    monkeypatch.delenv("AEROGUARD_DB_PATH", raising=False)
    monkeypatch.delenv("AEROGUARD_CONFIG_PATH", raising=False)

    settings = load_settings(Path("config/settings.yaml"))

    assert settings.project_name == "AEROGUARD AI"
    assert settings.storage.db_path == Path("data/db/aeroguard.db")
    assert "perimeter-north-gate" in settings.zones.restricted_zones
    assert settings.ai.vlm_model is None


def test_env_db_path_override(tmp_path: Path, monkeypatch) -> None:
    """AEROGUARD_DB_PATH overrides the YAML database path."""
    custom_yaml = tmp_path / "settings.yaml"
    custom_yaml.write_text("project_name: Test Guard\n", encoding="utf-8")
    override_db = tmp_path / "override.db"
    monkeypatch.setenv("AEROGUARD_DB_PATH", str(override_db))

    settings = load_settings(custom_yaml)

    assert settings.project_name == "Test Guard"
    assert settings.storage.db_path == override_db
