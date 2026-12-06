import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm

from custom_components.ha_ragent.src.backends.search import searxng_backend
from custom_components.ha_ragent.src.backends.search.base_backend import SearchBackendError
from custom_components.ha_ragent.src.backends.search.searxng_backend import SearxngBackend
from custom_components.ha_ragent.src.const import (
    CONF_SEARCH_HOST,
    CONF_SEARCH_PORT,
    CONF_SEARCH_SSL,
    DOMAIN,
    RAGENT_PREFIXED_TOOL_NAMES_BY_NAME,
    RAGENT_WEB_SEARCH_TOOL_NAME,
)
from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.homeassistant.ragent_api import RAGentAugmentedAPIInstance
from custom_components.ha_ragent.src.homeassistant.tools.web_search import RAGentWebSearchTool
from custom_components.ha_ragent.src.models.search.search_result import SearchResult
from custom_components.ha_ragent.src.translation import RAGentTranslations


@pytest.mark.parametrize("connection, endpoint", [
    ({CONF_SEARCH_HOST: "searxng"}, "http://searxng:8080/search"),
    ({CONF_SEARCH_HOST: "example.test", CONF_SEARCH_PORT: 443, CONF_SEARCH_SSL: True},
     "https://example.test/search"),
    ({CONF_SEARCH_HOST: "example.test", CONF_SEARCH_PORT: 8443, CONF_SEARCH_SSL: True},
     "https://example.test:8443/search"),
    ({CONF_SEARCH_HOST: "::1"}, "http://[::1]:8080/search"),
])
def test_searxng_search_uses_connection_fields_and_normalizes_results(monkeypatch, connection, endpoint):
    response = SimpleNamespace(status=200, json=AsyncMock(return_value={"results": [
        None,
        {"title": "Invalid scheme", "url": "file:///example"},
        *[{"title": "Test result", "url": f"https://example.test/{index}", "content": "x" * 1000}
          for index in range(6)],
    ]}))
    session = MagicMock()
    session.get.return_value.__aenter__.return_value = response
    monkeypatch.setattr(searxng_backend, "async_get_clientsession", lambda hass: session)
    backend = SearxngBackend(None, connection)

    results = asyncio.run(backend.async_search("coffee & tea"))

    assert str(session.get.call_args.args[0]) == endpoint
    assert session.get.call_args.kwargs["params"] == {"q": "coffee & tea", "format": "json"}
    assert session.get.call_args.kwargs["allow_redirects"] is False
    assert len(results) == 5
    assert results[0] == SearchResult(title="Test result", url="https://example.test/0", snippet="x" * 500)
    assert SearchResult.from_dict(results[0].to_dict()) == results[0]


def test_searxng_validation_reports_disabled_json(monkeypatch):
    session = MagicMock()
    session.get.return_value.__aenter__.return_value.status = 403
    monkeypatch.setattr(searxng_backend, "async_get_clientsession", lambda hass: session)

    error = asyncio.run(SearxngBackend.async_validate_connection(None, {CONF_SEARCH_HOST: "searxng"}))

    assert "search.formats" in error


@pytest.mark.parametrize("connection", [
    {CONF_SEARCH_HOST: ""},
    {CONF_SEARCH_HOST: "http://searxng:8080"},
    {CONF_SEARCH_HOST: "searxng/search"},
    {CONF_SEARCH_HOST: "searxng", CONF_SEARCH_PORT: 0},
    {CONF_SEARCH_HOST: "searxng", CONF_SEARCH_PORT: 65536},
])
def test_searxng_validation_reports_invalid_connection_fields(connection):
    error = asyncio.run(SearxngBackend.async_validate_connection(None, connection))

    assert error == "Enter a valid SearXNG hostname and port."


@pytest.mark.parametrize("filters", [
    {"category": "news", "time_range": "day"},
    {"category": "general"},
    {"time_range": "month"},
    {"time_range": "year"},
])
def test_web_search_passes_filters_and_publication_dates_to_the_provider(monkeypatch, filters):
    response = SimpleNamespace(status=200, json=AsyncMock(return_value={"results": [{
        "title": "Market update", "url": "https://example.test/news", "content": "Stocks rose.",
        "publishedDate": "2026-12-01T10:00:00+00:00",
    }]}))
    session = MagicMock()
    session.get.return_value.__aenter__.return_value = response
    monkeypatch.setattr(searxng_backend, "async_get_clientsession", lambda _: session)
    backend = SearxngBackend(None, {CONF_SEARCH_HOST: "searxng"})
    tool = RAGentWebSearchTool(backend, RAGentTranslations.default("en"))

    result = asyncio.run(tool.async_call(None, llm.ToolInput(
        tool_name=tool.name, tool_args={"query": " stock market news ", **filters},
    ), None))

    expected_params = {"q": "stock market news", "format": "json"}
    if "category" in filters:
        expected_params["categories"] = filters["category"]
    if "time_range" in filters:
        expected_params["time_range"] = filters["time_range"]
    assert session.get.call_args.kwargs["params"] == expected_params
    data = getattr(result, "data", result)
    assert data == {"success": True, "status": "ok", "query": "stock market news",
                    "requested_filters": filters, "applied_filters": filters, "results": [{
        "title": "Market update", "url": "https://example.test/news", "snippet": "Stocks rose.",
        "published_at": "2026-12-01T10:00:00+00:00",
    }]}
    assert SearchResult.from_dict(data["results"][0]).to_dict() == data["results"][0]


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
    assert getattr(result, "data", result) == {
        "success": True, "status": "ok", "query": "weather", "requested_filters": {}, "applied_filters": {}, "results": [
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


@pytest.mark.parametrize("success_at", [0, 1, 2, None])
def test_empty_web_search_retries_broader_filters_and_reports_actual_scope(success_at):
    article = SearchResult("Memory prices", "https://example.test/memory", "Example product: EUR 100.")
    filters = [{"category": "news", "time_range": "day"}, {"category": "news"}, {}]
    responses = [[] for _ in filters] if success_at is None else [
        *[[] for _ in range(success_at)], [article],
    ]
    backend = SimpleNamespace(async_search=AsyncMock(side_effect=responses))
    tool = RAGentWebSearchTool(backend, RAGentTranslations.default("en"))

    result = asyncio.run(tool.async_call(None, llm.ToolInput(
        tool_name=tool.name, tool_args={"query": "memory prices", **filters[0]},
    ), None))

    count = 3 if success_at is None else success_at + 1
    assert backend.async_search.await_args_list == [call("memory prices", **scope) for scope in filters[:count]]
    data = getattr(result, "data", result)
    assert data["requested_filters"] == filters[0]
    assert data["applied_filters"] == filters[count - 1]
    assert data["query"] == "memory prices"
    assert data["status"] == ("no_matches" if success_at is None else "ok")
    assert data["results"] == ([] if success_at is None else [article.to_dict()])


def test_unfiltered_empty_search_does_not_repeat_the_same_request():
    backend = SimpleNamespace(async_search=AsyncMock(return_value=[]))
    tool = RAGentWebSearchTool(backend, RAGentTranslations.default("en"))

    result = asyncio.run(tool.async_call(None, llm.ToolInput(
        tool_name=tool.name, tool_args={"query": "unfamiliar topic"},
    ), None))

    backend.async_search.assert_awaited_once_with("unfamiliar topic")
    assert getattr(result, "data", result)["status"] == "no_matches"


@pytest.mark.parametrize("arguments", [
    {}, {"query": 42}, {"query": " \t\n"}, {"query": "x" * 501},
    {"query": "stocks", "category": "invalid"},
    {"query": "stocks", "time_range": "invalid"},
])
def test_web_search_returns_structured_schema_errors(arguments):
    backend = SimpleNamespace(async_search=AsyncMock())
    tool = RAGentWebSearchTool(backend, RAGentTranslations.default("en"))
    tool_input = llm.ToolInput(tool_name=tool.name, tool_args=arguments)

    result = asyncio.run(tool.async_call(None, tool_input, None))

    assert getattr(result, "data", result) == {
        "status": "validation_error",
        "error": "Supply a non-blank query string of at most 500 characters. Optional category: general or news. Optional time_range: day, month or year.",
    }
    assert getattr(result, "error", True) is True
    backend.async_search.assert_not_awaited()
