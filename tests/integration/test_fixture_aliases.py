"""Tests for fixture aliases and development device setup."""

import asyncio
import importlib.util
from unittest.mock import AsyncMock, Mock

import pytest

from tests.system.scenarios import HERE, ROOT, load_fixture


def load_setup(monkeypatch):
    directory = ROOT / "dev/devices"
    if not directory.exists():
        directory = HERE / "devices"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("fixture_setup", directory / "setup_devices.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_fixture_types_have_localized_short_and_scoped_aliases(monkeypatch):
    module = load_setup(monkeypatch)
    for name, device in load_fixture().items():
        kind = name.removeprefix(device.area + " ")
        assert kind in module.METADATA["types"], name
        translated = module.METADATA["types"][kind][0]
        assert translated in device.aliases
        assert f"{translated} {module.METADATA['area_phrases'][device.area]}" in device.aliases


def mock_setup_connection(module, monkeypatch):
    connection = Mock()
    context = Mock(__aenter__=AsyncMock(return_value=connection), __aexit__=AsyncMock(return_value=False))
    connect = Mock(return_value=context)
    monkeypatch.setattr(module.websockets, "connect", connect)
    for method in ("authenticate", "create_areas", "create_floors", "configure_devices"):
        monkeypatch.setattr(module, method, AsyncMock())
    return connect, connection


@pytest.mark.parametrize("source", ["file", "environment", "cli"])
def test_setup_uses_repository_env_with_environment_and_url_overrides(monkeypatch, tmp_path, source):
    module = load_setup(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# Local settings\nHA_URL="https://file:8123/ha/" # comment\n'
        "export HA_TOKEN='literal-${VALUE}-#-token'\nHA_AGENT_ID=conversation.unused\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setattr(module, "DEFAULT_ENV_FILE", env_file)
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    if source != "file":
        monkeypatch.setenv("HA_URL", "http://environment:8123/")
        monkeypatch.setenv("HA_TOKEN", "environment-token")
    connect, connection = mock_setup_connection(module, monkeypatch)
    monkeypatch.setattr(module.getpass, "getpass", Mock(side_effect=AssertionError("Unexpected token prompt")))
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    arguments = []
    if source == "cli":
        arguments += ["--url", "ws://cli:8123/api/websocket/"]

    asyncio.run(module.main(arguments))

    urls = {"file": "wss://file:8123/ha/api/websocket", "environment": "ws://environment:8123/api/websocket", "cli": "ws://cli:8123/api/websocket"}
    connect.assert_called_once_with(urls[source])
    module.authenticate.assert_awaited_once_with(connection, "literal-${VALUE}-#-token" if source == "file" else "environment-token")
    for operation in (module.create_areas, module.create_floors, module.configure_devices):
        operation.assert_awaited_once_with(connection)


def test_setup_accepts_an_explicit_env_file(monkeypatch, tmp_path):
    module = load_setup(monkeypatch)
    env_file = tmp_path / "alternate.env"
    env_file.write_text("HA_URL=wss://alternate:8123/api/websocket\nHA_TOKEN=alternate-token\n", encoding="utf-8")
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    connect, connection = mock_setup_connection(module, monkeypatch)
    monkeypatch.setattr(module.getpass, "getpass", Mock(side_effect=AssertionError("Unexpected token prompt")))
    asyncio.run(module.main(["--env-file", str(env_file)]))
    connect.assert_called_once_with("wss://alternate:8123/api/websocket")
    module.authenticate.assert_awaited_once_with(connection, "alternate-token")


def test_setup_preserves_token_prompt_when_default_env_is_missing(monkeypatch, tmp_path):
    module = load_setup(monkeypatch)
    monkeypatch.setattr(module, "DEFAULT_ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    connect, connection = mock_setup_connection(module, monkeypatch)
    prompt = Mock(return_value="prompted-token")
    monkeypatch.setattr(module.getpass, "getpass", prompt)
    asyncio.run(module.main([]))
    prompt.assert_called_once()
    connect.assert_called_once_with(module.HA_URL)
    module.authenticate.assert_awaited_once_with(connection, "prompted-token")


@pytest.mark.parametrize("contents", [None, 'HA_TOKEN="secret-without-closing-quote'])
def test_setup_rejects_missing_or_invalid_explicit_env_before_connecting(monkeypatch, tmp_path, capsys, contents):
    module = load_setup(monkeypatch)
    env_file = tmp_path / "invalid.env"
    if contents is not None:
        env_file.write_text(contents, encoding="utf-8")
    connect, _connection = mock_setup_connection(module, monkeypatch)
    with pytest.raises(SystemExit) as error:
        asyncio.run(module.main(["--env-file", str(env_file)]))
    assert error.value.code == 2
    assert "secret-without-closing-quote" not in capsys.readouterr().err
    connect.assert_not_called()
