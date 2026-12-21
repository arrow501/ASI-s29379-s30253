"""Lokalny setup sekretu bez zapisu w rzeczywistym repozytorium."""

import importlib.util

from dotenv import dotenv_values


def test_setup_preserves_settings_and_key(tmp_path, repo_root, capsys):
    script = repo_root / "scripts/setup_api_env.py"
    spec = importlib.util.spec_from_file_location("setup_api_env", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    template = tmp_path / ".env.example"
    template.write_text("PORT=8000\nAPI_KEY=\n", encoding="utf-8")
    module.setup(tmp_path)
    path = tmp_path / ".env"
    key = dotenv_values(path)["API_KEY"]
    assert len(key) >= 43
    assert f"API_KEY={key}\n" in path.read_text()
    output = capsys.readouterr().out
    assert key not in output
    assert "environment takes precedence" in output
    original = path.read_bytes()
    module.setup(tmp_path)
    assert path.read_bytes() == original
    path.write_text("# local\nPORT=9000\nWANDB_MODE=offline\nAPI_KEY=\n", encoding="utf-8")
    module.setup(tmp_path)
    assert dotenv_values(path)["PORT"] == "9000"
    assert dotenv_values(path)["WANDB_MODE"] == "offline"
    assert path.read_text().startswith("# local\n")
    assert dotenv_values(path)["API_KEY"] != key

    path.write_text(f"PORT=9000\nAPI_KEY='{key}'\n", encoding="utf-8")
    module.setup(tmp_path)
    assert path.read_text() == f"PORT=9000\nAPI_KEY={key}\n"


def test_setup_rejects_blank_environment_override(tmp_path, repo_root, monkeypatch):
    import pytest

    script = repo_root / "scripts/setup_api_env.py"
    spec = importlib.util.spec_from_file_location("setup_api_env", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / ".env"
    path.write_text("API_KEY=existing-key\n", encoding="utf-8")
    monkeypatch.setenv("API_KEY", "  ")
    with pytest.raises(ValueError, match="environment override"):
        module.setup(tmp_path)
    assert path.read_text() == "API_KEY=existing-key\n"
