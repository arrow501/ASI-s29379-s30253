"""Źródła konfiguracji API, walidacja, sekrety i port uruchomienia serwera."""

from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

import asi_project.api.app as api_module
from asi_project.api.app import create_app
from asi_project.api.settings import ApiSettings


@pytest.fixture
def api_cli():
    """Wczytuje launcher tylko dla jego testów, nie blokując testów samych ustawień."""
    return import_module("asi_project.api.__main__")


@pytest.fixture
def startup_package(make_api_package, monkeypatch):
    """Przygotowuje zgodny pakiet zastępczy bez treningu ani dostępu do sieci."""
    package_dir, _, metadata = make_api_package("team/project/model:v1")
    loader = Mock(return_value=(object(), metadata))
    monkeypatch.setattr(api_module, "load_model_package", loader)
    return package_dir, loader


def test_defaults_do_not_require_database(tmp_path):
    settings = ApiSettings(MODEL_PACKAGE_PATH=tmp_path / "package")
    assert settings.persistence_mode == "disabled"
    assert settings.port == 8000
    assert settings.api_key.get_secret_value() == "test-api-key"
    assert settings.database_url is None
    assert settings.model_package_path == (tmp_path / "package").resolve()


def test_dotenv_supplies_settings_and_accepts_other_project_variables(tmp_path, monkeypatch):
    monkeypatch.delenv("API_KEY")
    Path(".env").write_text(
        'MODEL_PACKAGE_PATH="modele żółw"\nPORT=9011\nPERSISTENCE_MODE=disabled\n'
        "API_KEY=private-test-key\nDATABASE_URL=\nWANDB_MODE=disabled\n",
        encoding="utf-8",
    )
    settings = ApiSettings()
    assert settings.model_package_path == (tmp_path / "modele żółw").resolve()
    assert settings.port == 9011
    assert settings.api_key.get_secret_value() == "private-test-key"
    assert settings.database_url is None


def test_environment_overrides_dotenv(monkeypatch, tmp_path):
    Path(".env").write_text(
        "MODEL_PACKAGE_PATH=from-dotenv\nPORT=9011\nAPI_KEY=dotenv-key\n", encoding="utf-8"
    )
    monkeypatch.setenv("MODEL_PACKAGE_PATH", "from-env")
    monkeypatch.setenv("PORT", "9012")
    monkeypatch.setenv("API_KEY", "env-key")
    settings = ApiSettings()
    assert settings.model_package_path == (tmp_path / "from-env").resolve()
    assert settings.port == 9012
    assert settings.api_key.get_secret_value() == "env-key"


def test_explicit_alias_values_override_environment_and_dotenv(monkeypatch, tmp_path):
    Path(".env").write_text("MODEL_PACKAGE_PATH=from-dotenv\nPORT=9011\n", encoding="utf-8")
    monkeypatch.setenv("MODEL_PACKAGE_PATH", "from-env")
    monkeypatch.setenv("PORT", "9012")
    settings = ApiSettings(MODEL_PACKAGE_PATH="from-argument", PORT=9013)
    assert settings.model_package_path == (tmp_path / "from-argument").resolve()
    assert settings.port == 9013


def test_python_field_names_can_also_override_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PACKAGE_PATH", "from-env")
    monkeypatch.setenv("PORT", "9012")
    settings = ApiSettings(model_package_path="from-argument", port=9013)
    assert settings.model_package_path == (tmp_path / "from-argument").resolve()
    assert settings.port == 9013


def test_env_file_can_be_disabled_explicitly(tmp_path):
    Path(".env").write_text("MODEL_PACKAGE_PATH=from-dotenv\nPORT=9011\n", encoding="utf-8")
    settings = ApiSettings(MODEL_PACKAGE_PATH=tmp_path / "package", _env_file=None)
    assert settings.port == 8000


def test_relative_paths_use_working_directory_not_dotenv_directory(tmp_path):
    config_dir = tmp_path / "configuration"
    config_dir.mkdir()
    env_file = config_dir / "api.env"
    env_file.write_text("MODEL_PACKAGE_PATH=relative-package\n", encoding="utf-8")
    settings = ApiSettings(_env_file=env_file)
    assert settings.model_package_path == (tmp_path / "relative-package").resolve()


def test_dotenv_is_not_implicitly_searched_in_parent_directory(tmp_path, monkeypatch):
    Path(".env").write_text("MODEL_PACKAGE_PATH=from-parent\nPORT=9011\n", encoding="utf-8")
    subdirectory = tmp_path / "subdirectory"
    subdirectory.mkdir()
    monkeypatch.chdir(subdirectory)
    settings = ApiSettings(MODEL_PACKAGE_PATH="package")
    assert settings.port == 8000
    assert settings.model_package_path == (subdirectory / "package").resolve()


@pytest.mark.parametrize("value", ["", "   ", None, True])
def test_invalid_model_paths_fail_validation(value):
    with pytest.raises(ValidationError, match="MODEL_PACKAGE_PATH"):
        ApiSettings(MODEL_PACKAGE_PATH=value)


def test_model_path_is_required():
    with pytest.raises(ValidationError, match="MODEL_PACKAGE_PATH"):
        ApiSettings()


@pytest.mark.parametrize("value", [0, -1, 65536, "abc", "", 8000.5, True])
def test_invalid_port_fails_validation(value):
    with pytest.raises(ValidationError, match="PORT"):
        ApiSettings(MODEL_PACKAGE_PATH="package", PORT=value)


@pytest.mark.parametrize("value", [1, 65535, "9014"])
def test_valid_ports_accept_environment_style_strings(value):
    assert ApiSettings(MODEL_PACKAGE_PATH="package", PORT=value).port == int(value)


@pytest.mark.parametrize("mode", ["memory", "DISABLED", "", None])
def test_invalid_persistence_mode_fails_validation(mode):
    with pytest.raises(ValidationError, match="PERSISTENCE_MODE"):
        ApiSettings(MODEL_PACKAGE_PATH="package", PERSISTENCE_MODE=mode)


@pytest.mark.parametrize("value", [None, ""])
def test_sql_requires_database_url(value):
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        ApiSettings(MODEL_PACKAGE_PATH="package", PERSISTENCE_MODE="sql", DATABASE_URL=value)


def test_sql_configuration_preserves_database_url():
    settings = ApiSettings(
        MODEL_PACKAGE_PATH="package", PERSISTENCE_MODE="sql", DATABASE_URL="sqlite:///db.sqlite"
    )
    assert settings.database_url.get_secret_value() == "sqlite:///db.sqlite"


def test_valid_sql_configuration_starts_application(startup_package):
    package_dir, loader = startup_package
    settings = ApiSettings(
        MODEL_PACKAGE_PATH=package_dir, PERSISTENCE_MODE="sql", DATABASE_URL="sqlite:///db.sqlite"
    )
    with TestClient(create_app(settings=settings)) as client:
        assert client.get("/healthz").json()["persistence"] == "sql"
    loader.assert_called_once()


@pytest.mark.parametrize("field", ["DATABASE_URL"])
def test_empty_optional_values_become_none(field):
    settings = ApiSettings(MODEL_PACKAGE_PATH="package", **{field: ""})
    assert getattr(settings, field.lower()) is None


@pytest.mark.parametrize("field", ["API_KEY", "DATABASE_URL"])
@pytest.mark.parametrize("value", ["   ", "\t", True])
def test_invalid_optional_secrets_fail_validation(field, value):
    with pytest.raises(ValidationError, match=field):
        ApiSettings(MODEL_PACKAGE_PATH="package", **{field: value})


def test_secrets_are_masked_in_repr_and_json():
    token = "private-api-value-9283"
    database_url = "postgresql://test:private-password-9283@localhost/db"
    settings = ApiSettings(MODEL_PACKAGE_PATH="package", API_KEY=token, DATABASE_URL=database_url)
    assert isinstance(settings.api_key, SecretStr)
    assert settings.api_key.get_secret_value() == token
    assert settings.database_url.get_secret_value() == database_url
    for representation in (repr(settings), settings.model_dump_json()):
        assert token not in representation
        assert database_url not in representation
        assert "private-password-9283" not in representation


def test_validation_error_does_not_print_other_secret_values():
    token = "private-api-value-9283"
    with pytest.raises(ValidationError) as error:
        ApiSettings(MODEL_PACKAGE_PATH="package", PERSISTENCE_MODE="sql", API_KEY=token)
    assert token not in str(error.value)
    assert "DATABASE_URL" in str(error.value)


def test_settings_are_immutable():
    settings = ApiSettings(MODEL_PACKAGE_PATH="package")
    with pytest.raises(ValidationError, match="frozen"):
        settings.port = 9000


def test_factory_does_not_validate_configuration_before_startup(monkeypatch):
    constructor = Mock(side_effect=AssertionError("Configuration read too early."))
    monkeypatch.setattr(api_module, "ApiSettings", constructor)
    application = create_app()
    assert application is not None
    constructor.assert_not_called()


def test_injected_settings_do_not_get_reloaded(startup_package, monkeypatch):
    package_dir, loader = startup_package
    settings = ApiSettings(MODEL_PACKAGE_PATH=package_dir, PORT=9013)
    monkeypatch.setattr(
        api_module, "ApiSettings", Mock(side_effect=AssertionError("Settings reloaded."))
    )
    application = create_app(settings=settings)
    with TestClient(application) as client:
        for _ in range(3):
            assert client.get("/healthz").status_code == 200
        assert application.state.settings is settings
    loader.assert_called_once()
    assert application.state.settings is None


@pytest.mark.parametrize("argument", ["path", "mode"])
def test_injected_settings_cannot_be_mixed_with_overrides(startup_package, argument):
    package_dir, _ = startup_package
    settings = ApiSettings(MODEL_PACKAGE_PATH=package_dir)
    overrides = (
        {"model_package_path": package_dir}
        if argument == "path"
        else {"persistence_mode": "disabled"}
    )
    with pytest.raises(ValueError, match="either settings"):
        create_app(settings=settings, **overrides)


def test_factory_reads_dotenv_once_for_its_lifespan(startup_package, monkeypatch):
    package_dir, loader = startup_package
    Path(".env").write_text(
        f'MODEL_PACKAGE_PATH="{package_dir.as_posix()}"\nPORT=9015\n', encoding="utf-8"
    )
    constructor = Mock(wraps=ApiSettings)
    monkeypatch.setattr(api_module, "ApiSettings", constructor)
    application = create_app()
    with TestClient(application) as client:
        assert client.get("/healthz").status_code == 200
        Path(".env").write_text("PORT=not-a-number\n", encoding="utf-8")
        assert client.get("/healthz").status_code == 200
        assert application.state.settings.port == 9015
    constructor.assert_called_once()
    loader.assert_called_once()


def test_launcher_uses_dotenv_port_and_shares_settings_with_application(
    startup_package, monkeypatch, api_cli
):
    package_dir, loader = startup_package
    Path(".env").write_text(
        f'MODEL_PACKAGE_PATH="{package_dir.as_posix()}"\nPORT=9016\n', encoding="utf-8"
    )
    calls = []

    def run_without_socket(application, *, host, port):
        calls.append((host, port))
        # Po wczytaniu ustawień w main nie wolno wczytywać ich ponownie w lifespan.
        monkeypatch.setenv("PORT", "not-a-number")
        with TestClient(application) as client:
            assert client.get("/healthz").status_code == 200
            assert application.state.settings.port == port

    monkeypatch.setattr(api_cli.uvicorn, "run", run_without_socket)
    api_cli.main()
    assert calls == [("0.0.0.0", 9016)]
    loader.assert_called_once()


def test_invalid_launcher_configuration_prevents_server_start(monkeypatch, api_cli):
    monkeypatch.setenv("MODEL_PACKAGE_PATH", "package")
    monkeypatch.setenv("PORT", "invalid")
    server = Mock()
    monkeypatch.setattr(api_cli.uvicorn, "run", server)
    with pytest.raises(ValidationError, match="PORT"):
        api_cli.main()
    server.assert_not_called()


@pytest.mark.parametrize("mode", ["sql", "disabled"])
@pytest.mark.parametrize(
    "key",
    [
        None,
        "",
        "  ",
        " leading",
        "trailing ",
        "two words",
        'quoted"',
        "żółw",
        "line\nbreak",
        "${SECRET}",
    ],
)
def test_key_required_before_startup(startup_package, monkeypatch, mode, key):
    package, loader = startup_package
    monkeypatch.delenv("API_KEY")
    if key is not None:
        monkeypatch.setenv("API_KEY", key)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///db.sqlite")
    with (
        pytest.raises(ValidationError, match="API_KEY"),
        TestClient(create_app(package, persistence_mode=mode)),
    ):
        pytest.fail("Missing key must prevent startup")
    loader.assert_not_called()
    assert not Path("db.sqlite").exists()


@pytest.mark.parametrize("token", ["token-123", "abc.DEF_123~+/=="])
def test_portable_key_matches_dotenv_and_environment(tmp_path, monkeypatch, token):
    monkeypatch.delenv("API_KEY")
    path = tmp_path / ".env"
    path.write_text(f"API_KEY={token}\n", encoding="utf-8")
    settings = ApiSettings(MODEL_PACKAGE_PATH="package", _env_file=path)
    assert settings.api_key.get_secret_value() == token
    monkeypatch.setenv("API_KEY", token)
    assert (
        ApiSettings(MODEL_PACKAGE_PATH="package", _env_file=path).api_key.get_secret_value()
        == token
    )
