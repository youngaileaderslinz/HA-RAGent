import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm

from custom_components.ha_ragent.src.backends.search import searxng_backend
from custom_components.ha_ragent.src.backends.search.base_backend import SearchBackendError
from custom_components.ha_ragent.src.backends.search.searxng_backend import SearxngBackend
from custom_components.ha_ragent.src.const import (
    CONF_SEARCH_URL,
    DOMAIN,
    RAGENT_PREFIXED_TOOL_NAMES_BY_NAME,
    RAGENT_WEB_SEARCH_TOOL_NAME,
)
from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.homeassistant.ragent_api import RAGentAugmentedAPIInstance
from custom_components.ha_ragent.src.homeassistant.tools.web_search import RAGentWebSearchTool
from custom_components.ha_ragent.src.models.search.search_result import SearchResult
from custom_components.ha_ragent.src.translation import RAGentTranslations


def test_searxng_search_uses_the_configured_base_url_and_normalizes_results(monkeypatch):
    response = SimpleNamespace(status=200, json=AsyncMock(return_value={"results": [
        None,
        {"title": "Invalid scheme", "url": "file:///example"},
        *[{"title": "Test result", "url": f"https://example.test/{index}", "content": "x" * 1000}
          for index in range(6)],
    ]}))
    session = MagicMock()
    session.get.return_value.__aenter__.return_value = response
    monkeypatch.setattr(searxng_backend, "async_get_clientsession", lambda hass: session)
    backend = SearxngBackend(None, {CONF_SEARCH_URL: "https://example.test/metasearch/"})

    results = asyncio.run(backend.async_search("coffee & tea"))

    assert str(session.get.call_args.args[0]) == "https://example.test/metasearch/search"
    assert session.get.call_args.kwargs["params"] == {"q": "coffee & tea", "format": "json"}
    assert session.get.call_args.kwargs["allow_redirects"] is False
    assert len(results) == 5
    assert results[0] == SearchResult(title="Test result", url="https://example.test/0", snippet="x" * 500)
    assert SearchResult.from_dict(results[0].to_dict()) == results[0]


def test_searxng_validation_reports_disabled_json(monkeypatch):
    session = MagicMock()
    session.get.return_value.__aenter__.return_value.status = 403
    monkeypatch.setattr(searxng_backend, "async_get_clientsession", lambda hass: session)

    error = asyncio.run(SearxngBackend.async_validate_connection(None, {CONF_SEARCH_URL: "http://searxng:8080"}))

    assert "search.formats" in error


def test_web_search_is_exposed_and_dispatched_for_the_scoped_entry():
    backend = SimpleNamespace(async_search=AsyncMock(return_value=[SearchResult(
        title="Forecast", url="https://example.test/weather", snippet="Sunny",
    )]))
    translations = RAGentTranslations.default("en")
    hass = SimpleNamespace(data={DOMAIN: {
        "enabled": SimpleNamespace(search_backend=backend, translations=translations),
        "disabled": SimpleNamespace(translations=translations),
    }})
    context = SimpleNamespace(language="en", context=None, device_id=None)
    wrapped = SimpleNamespace(tools=[], async_call_tool=AsyncMock())
    api = RAGentAugmentedAPIInstance(hass, wrapped, "", "", context, "agent")
    name = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME]
    tool_input = llm.ToolInput(tool_name=name, tool_args={"query": " weather "})

    assert name not in [tool.name for tool in ConversationRetriever._required_tools(api)]
    api.set_search_scope("enabled", "agent")
    assert name in [tool.name for tool in ConversationRetriever._required_tools(api)]
    result = asyncio.run(api.async_call_tool(tool_input))
    assert getattr(result, "data", result) == {"success": True, "results": [
        {"title": "Forecast", "url": "https://example.test/weather", "snippet": "Sunny"},
    ]}
    backend.async_search.assert_awaited_once_with("weather")

    backend.async_search.side_effect = SearchBackendError
    result = asyncio.run(api.async_call_tool(tool_input))
    assert getattr(result, "data", result)["success"] is False
    assert getattr(result, "data", result)["status"] == "retrieval_error"
    assert getattr(result, "error", True) is True

    api.set_search_scope("disabled", "agent")
    assert name not in [tool.name for tool in api.tools]
    with pytest.raises(HomeAssistantError, match="Web search is not available"):
        asyncio.run(api.async_call_tool(tool_input))
    wrapped.async_call_tool.assert_not_awaited()


@pytest.mark.parametrize("arguments", [{}, {"query": 42}, {"query": " \t\n"}, {"query": "x" * 501}])
def test_web_search_returns_structured_schema_errors(arguments):
    backend = SimpleNamespace(async_search=AsyncMock())
    tool = RAGentWebSearchTool(backend, RAGentTranslations.default("en"))
    tool_input = llm.ToolInput(tool_name=tool.name, tool_args=arguments)

    result = asyncio.run(tool.async_call(None, tool_input, None))

    assert getattr(result, "data", result) == {
        "status": "validation_error",
        "error": "Supply a non-blank query string of at most 500 characters.",
    }
    assert getattr(result, "error", True) is True
    backend.async_search.assert_not_awaited()
