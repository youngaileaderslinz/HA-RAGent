import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from homeassistant.config_entries import SOURCE_RECONFIGURE, SOURCE_USER
from homeassistant.data_entry_flow import FlowResultType

from custom_components.ha_ragent import config_flow
from custom_components.ha_ragent.src.homeassistant import option_flow
from custom_components.ha_ragent.src.const import (
    BACKEND_LLM_TYPE_OPENAI_COMPATIBLE,
    BACKEND_SEARCH_TYPE_NONE,
    BACKEND_SEARCH_TYPE_SEARXNG,
    CONF_EMBEDDING_HOST,
    CONF_LLM_API_KEY,
    CONF_LLM_BACKEND_TYPE,
    CONF_LLM_HOST,
    CONF_LLM_PORT,
    CONF_LLM_SSL,
    CONF_SEARCH_BACKEND_TYPE,
    CONF_SEARCH_HOST,
    CONF_SEARCH_PORT,
    CONF_SEARCH_SSL,
    CONF_SELECTED_LANGUAGE,
    CONF_VECTOR_DB_NAME,
    DOMAIN,
)


def make_flow(monkeypatch, source):
    flow = config_flow.RagentConfigFlow()
    flow.handler = DOMAIN
    flow.flow_id = "test-flow"
    flow.context = {"source": source}
    flow.hass = SimpleNamespace(async_add_executor_job=AsyncMock(return_value=True))
    validate = AsyncMock(return_value=None)
    for mapper in ("vector_db_to_class", "embedding_backend_to_class", "llm_backend_to_class"):
        monkeypatch.setattr(config_flow, mapper, lambda _: SimpleNamespace(
            async_validate_connection=validate, get_name=lambda: "Example backend",
        ))
    return flow, validate


def test_new_setup_defaults_to_no_search_backend(monkeypatch):
    flow, validate = make_flow(monkeypatch, SOURCE_USER)

    async def run_setup():
        form = await flow.async_step_user()
        selections = form["data_schema"]({})
        assert selections[CONF_SEARCH_BACKEND_TYPE] == BACKEND_SEARCH_TYPE_NONE
        form = await flow.async_step_user(selections)
        assert form["step_id"] == "backend_connections"
        connections = form["data_schema"]({
            "vector_db": {},
            "embedding": {CONF_EMBEDDING_HOST: "embedding"},
            "llm": {CONF_LLM_HOST: "llm"},
        })
        assert "search" not in connections
        return await flow.async_step_backend_connections(connections)

    result = asyncio.run(run_setup())

    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_SEARCH_BACKEND_TYPE] == BACKEND_SEARCH_TYPE_NONE
    assert result["options"][CONF_EMBEDDING_HOST] == "embedding"
    assert result["options"][CONF_LLM_HOST] == "llm"
    assert not {"vector_db", "embedding", "llm", "search"}.intersection(result["options"])
    assert validate.await_count == 3


def test_new_setup_saves_search_connection_fields(monkeypatch):
    flow, _ = make_flow(monkeypatch, SOURCE_USER)
    validate_search = AsyncMock(return_value=None)
    monkeypatch.setattr(config_flow, "search_backend_to_class", lambda _: SimpleNamespace(
        async_validate_connection=validate_search,
    ))

    async def run_setup():
        form = await flow.async_step_user()
        form = await flow.async_step_user(form["data_schema"]({
            CONF_SEARCH_BACKEND_TYPE: BACKEND_SEARCH_TYPE_SEARXNG,
        }))
        connections = form["data_schema"]({
            "vector_db": {},
            "embedding": {CONF_EMBEDDING_HOST: "embedding"},
            "llm": {CONF_LLM_HOST: "llm"},
            "search": {CONF_SEARCH_HOST: "search.example.test", CONF_SEARCH_PORT: 443, CONF_SEARCH_SSL: True},
        })
        return await flow.async_step_backend_connections(connections)

    result = asyncio.run(run_setup())

    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_SEARCH_BACKEND_TYPE] == BACKEND_SEARCH_TYPE_SEARXNG
    assert result["options"][CONF_SEARCH_HOST] == "search.example.test"
    assert result["options"][CONF_SEARCH_PORT] == 443
    assert result["options"][CONF_SEARCH_SSL] is True
    validate_search.assert_awaited_once_with(flow.hass, result["options"])
    assert flow.hass.async_add_executor_job.await_args_list[-1].args[1] == "search.example.test"


def test_reconfigure_changes_backend_types_after_validating_connections(monkeypatch):
    flow, _ = make_flow(monkeypatch, SOURCE_RECONFIGURE)
    entry = SimpleNamespace(
        data={CONF_SELECTED_LANGUAGE: "de"}, options={
            CONF_EMBEDDING_HOST: "embedding", CONF_LLM_HOST: "old-llm", CONF_LLM_PORT: 11434,
            CONF_LLM_API_KEY: "old-key", CONF_VECTOR_DB_NAME: "existing-db",
        },
        update_listeners=[object()],
    )
    monkeypatch.setattr(flow, "_get_reconfigure_entry", lambda: entry)
    validate_search = AsyncMock(side_effect=["Enable JSON", None])
    monkeypatch.setattr(config_flow, "search_backend_to_class", lambda _: SimpleNamespace(
        async_validate_connection=validate_search,
    ))
    update = Mock(wraps=flow.async_update_and_abort)
    monkeypatch.setattr(flow, "async_update_and_abort", update)
    flow.hass.config_entries = SimpleNamespace(async_update_entry=Mock(return_value=True))

    async def run_reconfigure():
        form = await flow.async_step_reconfigure()
        assert form["step_id"] == "reconfigure"
        assert form["data_schema"]({})[CONF_SEARCH_BACKEND_TYPE] == BACKEND_SEARCH_TYPE_NONE
        assert CONF_SELECTED_LANGUAGE not in form["data_schema"]({})
        form = await flow.async_step_reconfigure(form["data_schema"]({
            CONF_LLM_BACKEND_TYPE: BACKEND_LLM_TYPE_OPENAI_COMPATIBLE,
            CONF_SEARCH_BACKEND_TYPE: BACKEND_SEARCH_TYPE_SEARXNG,
        }))
        connections = form["data_schema"]({
            "vector_db": {},
            "embedding": {},
            "llm": {CONF_LLM_HOST: "new-llm"},
            "search": {CONF_SEARCH_HOST: "searxng"},
        })
        assert connections["embedding"][CONF_EMBEDDING_HOST] == "embedding"
        assert connections["vector_db"][CONF_VECTOR_DB_NAME] == "existing-db"
        assert connections["llm"][CONF_LLM_PORT] == 443
        assert connections["llm"][CONF_LLM_SSL] is True
        assert connections["llm"][CONF_LLM_API_KEY] == ""
        assert connections["search"][CONF_SEARCH_PORT] == 8080
        assert connections["search"][CONF_SEARCH_SSL] is False
        failure = await flow.async_step_backend_connections(connections)
        assert failure["errors"] == {"base": "failed_to_connect"}
        assert failure["description_placeholders"]["exception"] == "Enable JSON"
        update.assert_not_called()
        retry = failure["data_schema"]({"vector_db": {}, "embedding": {}, "llm": {}, "search": {}})
        assert retry == connections
        return await flow.async_step_backend_connections(connections)

    result = asyncio.run(run_reconfigure())

    assert result["type"] == FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    update.assert_called_once()
    saved = flow.hass.config_entries.async_update_entry.call_args.kwargs
    assert saved["entry"] is entry
    assert saved["data"][CONF_SEARCH_BACKEND_TYPE] == BACKEND_SEARCH_TYPE_SEARXNG
    assert saved["data"][CONF_LLM_BACKEND_TYPE] == BACKEND_LLM_TYPE_OPENAI_COMPATIBLE
    assert saved["data"][CONF_SELECTED_LANGUAGE] == "de"
    assert saved["options"][CONF_SEARCH_HOST] == "searxng"
    assert saved["options"][CONF_SEARCH_PORT] == 8080
    assert saved["options"][CONF_SEARCH_SSL] is False
    assert saved["options"][CONF_LLM_HOST] == "new-llm"
    assert not {"vector_db", "embedding", "llm", "search"}.intersection(saved["options"])


def test_options_flattens_connection_sections_and_preserves_values_on_retry(monkeypatch):
    entry = SimpleNamespace(options={
        CONF_EMBEDDING_HOST: "embedding", CONF_LLM_HOST: "old-llm",
        CONF_VECTOR_DB_NAME: "existing-db", CONF_SEARCH_HOST: "searxng",
        CONF_SEARCH_PORT: 443, CONF_SEARCH_SSL: True,
        CONF_SEARCH_BACKEND_TYPE: BACKEND_SEARCH_TYPE_SEARXNG,
    })
    monkeypatch.setattr(option_flow.RagentOptionsFlow, "config_entry", property(lambda self: entry))
    flow = option_flow.RagentOptionsFlow()
    flow.handler = DOMAIN
    flow.flow_id = "options-flow"
    flow.hass = SimpleNamespace()
    validate = AsyncMock(side_effect=["Connection failed", None, None, None, None])
    for mapper in ("vector_db_to_class", "embedding_backend_to_class", "llm_backend_to_class", "search_backend_to_class"):
        monkeypatch.setattr(option_flow, mapper, lambda _: SimpleNamespace(async_validate_connection=validate))

    async def run_options():
        form = await flow.async_step_init()
        connections = form["data_schema"]({
            "vector_db": {}, "embedding": {}, "llm": {CONF_LLM_HOST: "new-llm"},
            "search": {CONF_SEARCH_HOST: "new-search", CONF_SEARCH_PORT: 8081, CONF_SEARCH_SSL: False},
        })
        failure = await flow.async_step_init(connections)
        assert failure["errors"] == {"base": "failed_to_connect"}
        retry = failure["data_schema"]({"vector_db": {}, "embedding": {}, "llm": {}, "search": {}})
        assert retry == connections
        return await flow.async_step_init(retry)

    result = asyncio.run(run_options())

    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_LLM_HOST] == "new-llm"
    assert result["data"][CONF_EMBEDDING_HOST] == "embedding"
    assert result["data"][CONF_VECTOR_DB_NAME] == "existing-db"
    assert result["data"][CONF_SEARCH_HOST] == "new-search"
    assert result["data"][CONF_SEARCH_PORT] == 8081
    assert result["data"][CONF_SEARCH_SSL] is False
    assert not {"vector_db", "embedding", "llm", "search"}.intersection(result["data"])
    assert validate.await_count == 5
