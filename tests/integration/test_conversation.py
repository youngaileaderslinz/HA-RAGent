import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.util import dt as dt_util
from jinja2.sandbox import ImmutableSandboxedEnvironment

from custom_components.ha_ragent.src.const import (
    CONF_EXCLUDED_TOOLS,
    CONF_LLM_HASS_API,
    CONF_MAX_TOOL_CALL_ITERATIONS,
    CONF_MAX_DEVICES_TO_EXTRACT,
    CONF_MAX_MEMORIES_TO_EXTRACT,
    CONF_MAX_TOOLS_TO_EXTRACT,
    CONF_MIN_DEVICES_TO_EXTRACT,
    CONF_MIN_MEMORIES_TO_EXTRACT,
    CONF_MIN_TOOLS_TO_EXTRACT,
    CONF_RETRIEVAL_METHOD,
    DEFAULT_RULE_PROMPT,
    CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS,
    CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
    RETRIEVAL_METHOD_AUTOMATIC,
    RETRIEVAL_METHOD_LEXICAL,
    RETRIEVAL_METHOD_VECTOR,
    RAGENT_PREFIXED_SCHEDULED_REQUEST_PROHIBITED_TOOL_NAMES,
    RAGENT_PREFIXED_TOOL_NAMES_BY_NAME,
    RAGENT_WEB_SEARCH_TOOL_NAME,
)
from custom_components.ha_ragent.src.homeassistant import ragent as ragent_module
from custom_components.ha_ragent.src.homeassistant.helpers.history_manager import HistoryManager
from custom_components.ha_ragent.src.homeassistant.helpers.history_retriever import HistoryRetriever
from custom_components.ha_ragent.src.homeassistant.helpers.message_helper import MessageHelper
from custom_components.ha_ragent.src.homeassistant.helpers import tool_helper
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.embedding.tool_metadata import ToolMetadata
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
from custom_components.ha_ragent.src.translation import RAGentTranslations


def _tool_call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def test_scalar_target_validation_supports_multiple_corrected_calls_in_one_round():
    tool = LlmTool("Vendor", "Control", parameters={"properties": {"name": {"type": "string"}}})
    api = SimpleNamespace(async_call_tool=AsyncMock(return_value={"success": True}))
    targets = ["A1", "B2", "C3"]
    trace = []

    async def send(_config, messages, _tools):
        results = [message["content"] for message in messages if message["role"] == "tool"]
        if not results:
            yield _tool_call(tool.name, {"name": targets})
        elif len(results) == 1:
            assert "separate call" in str(results[0])
            api.async_call_tool.assert_not_awaited()
            for name in targets:
                yield _tool_call(tool.name, {"name": name})
        else:
            yield "Done."

    agent = SimpleNamespace(
        hass=SimpleNamespace(), subentry=SimpleNamespace(data={}), runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 2},
        entry=SimpleNamespace(llm_backend=SimpleNamespace(async_send_chat_request=send),
                              translations=RAGentTranslations.default("en")),
    )
    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, SimpleNamespace(agent_id="agent", language="en", conversation_id="turn"),
        [tool], SimpleNamespace(content=[]), HistoryManager({}), [], "A1 B2 C3", ContinuityContext(),
        execution_trace=trace,
    ))
    assert result.response.error_code is None
    assert trace[0]["outcome"] == "validation_error"
    assert [call.args[0].tool_args["name"] for call in api.async_call_tool.await_args_list] == targets


@pytest.mark.parametrize("combined_prompt", [False, True])
@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("include_web_prompt", [False, True])
def test_web_search_results_and_guidance_survive_follow_up_turns(combined_prompt, language, include_web_prompt):
    from custom_components.ha_ragent.src.homeassistant.extractors.tool_extractor import ToolExtractor
    from custom_components.ha_ragent.src.homeassistant.tools.web_search import RAGentWebSearchTool
    from custom_components.ha_ragent.src.models.search.search_result import SearchResult

    translations = RAGentTranslations.default(language)
    rule_template = "Saved custom rules"
    if include_web_prompt:
        rule_template += "\n" + ragent_module.RAGent.build_base_prompt_template(translations, DEFAULT_RULE_PROMPT)
    rules = ImmutableSandboxedEnvironment().from_string(rule_template).render(web_search_enabled=True, now=dt_util.now)
    backend = SimpleNamespace(async_search=AsyncMock(return_value=[SearchResult(
        title="Market update", url="https://example.test/news", snippet="Stocks rose after earnings.",
        published_at="2026-12-01T10:00:00+00:00",
    )]))
    web_tool = RAGentWebSearchTool(backend, translations)
    web_tool.name = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME]
    api = SimpleNamespace(tools=[web_tool], custom_serializer=None)
    api.async_call_tool = lambda call: web_tool.async_call(None, call, None)
    tools = ToolExtractor.tools_from_api(api, [web_tool.name])
    requests = []

    async def send(_config, messages, exposed):
        requests.append([dict(message) for message in messages])
        assert [tool.name for tool in exposed] == [web_tool.name]
        if len(requests) == 1:
            yield _tool_call(web_tool.name, {
                "query": "stock market news", "category": "news", "time_range": "day",
            })
        elif len(requests) == 2:
            for chunk in "1. [Market update](https://example.test/news): stocks rose. https://example.test/news":
                yield chunk
        else:
            yield "The first report says stocks rose after earnings."

    options = {
        CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS: 6,
        CONF_REMEMBER_CONVERSATION_TIME_MINUTES: 30,
        CONF_MAX_TOOL_CALL_ITERATIONS: 4,
    }
    agent = SimpleNamespace(
        hass=SimpleNamespace(), subentry=SimpleNamespace(data={}), runtime_options=options,
        entry=SimpleNamespace(translations=translations, llm_backend=SimpleNamespace(async_send_chat_request=send)),
    )
    chat_log = SimpleNamespace(content=[])
    streamed_deltas = []

    async def stream_content(agent_id, stream):
        async for delta in stream:
            streamed_deltas.append(delta)
            yield delta

    chat_log.async_add_delta_content_stream = stream_content
    state = 'Device candidates: {"name":"light.example_lamp","state":"on"}'
    for text in ("search for news regarding stocks", "tell me what the first one is telling me"):
        chat_log.content.append(ragent_module.conversation.UserContent(content=text))
        history = HistoryManager(options)
        contexts = history.structured_turn_contexts(chat_log)
        selected = HistoryRetriever.select_history_contexts(contexts, {}, [])
        continuity = HistoryRetriever.build_continuity_context(selected)
        user_input = SimpleNamespace(text=text, agent_id="agent", language=language, conversation_id="web-conversation")
        history.build_prompt_history(
            chat_log, user_input, rules, state,
            relevant_turn_keys=continuity.selected_turn_keys, combined_prompt=combined_prompt,
        )
        result = asyncio.run(ragent_module.RAGent._async_prompt_model(
            agent, api, user_input, tools, chat_log, history, [], text, continuity,
        ))
        assert result.response.error_code is None
        assert "https://" not in result.response.speech["plain"]["speech"]

    backend.async_search.assert_awaited_once_with("stock market news", category="news", time_range="day")
    assert len(requests) == 3
    web_rules = ImmutableSandboxedEnvironment().from_string(translations.prompt("WEB_SEARCH_PROMPT")).render(now=dt_util.now)
    for messages in requests:
        guidance = [message["content"] for message in messages if message["role"] == "system"
                    and web_rules in message["content"]]
        assert len(guidance) == int(include_web_prompt)
        if guidance:
            assert "{date}" not in guidance[0]
            assert "{{" not in guidance[0]
        assert messages[0]["content"].startswith("Saved custom rules")
    follow_up = requests[-1]
    assert follow_up[-1]["content"] == "tell me what the first one is telling me"
    state_position = next(index for index, message in enumerate(follow_up) if state in str(message.get("content", "")))
    previous_request_position = next(index for index, message in enumerate(follow_up)
                                     if message.get("content") == "search for news regarding stocks")
    assert state_position < previous_request_position
    tool_messages = [message for message in follow_up if message["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"]["results"][0] == {
        "title": "Market update", "url": "https://example.test/news", "snippet": "Stocks rose after earnings.",
        "published_at": "2026-12-01T10:00:00+00:00",
    }
    assert tool_messages[0]["tool_call_id"] == next(
        message["tool_calls"][0]["id"] for message in follow_up if message.get("tool_calls")
    )
    # Runtime instructions do not replace saved prompts or enter conversational history.
    assert not any(isinstance(message, ragent_module.conversation.SystemContent) for message in chat_log.content)
    assert len([message for message in chat_log.content
                if isinstance(message, ragent_module.conversation.ToolResultContent)]) == 1
    assistant_replies = [message.content for message in chat_log.content
                         if isinstance(message, ragent_module.conversation.AssistantContent) and message.content]
    assert assistant_replies == ["1. Market update: stocks rose.", "The first report says stocks rose after earnings."]
    assert "example.test" not in "".join(delta["content"] for delta in streamed_deltas)


@pytest.mark.parametrize("language", ["en", "de"])
def test_web_search_reports_repeated_evidence_without_disabling_tools(language):
    translations = RAGentTranslations.default(language)
    name = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME]
    first = {"title": "Company", "url": "https://example.test/", "snippet": "Company background"}
    second = {"title": "Drivers", "url": "https://example.test/drivers", "snippet": "Download drivers"}
    updated = {**first, "snippet": "New information about the robotics model"}
    results = [[first, second], [second, first], [first], [updated], [], [first, second]]
    api = SimpleNamespace(async_call_tool=AsyncMock(side_effect=[
        {"success": True, "status": "ok" if items else "no_matches", "results": items,
         "query": f"robotics query {index}", "requested_filters": {}, "applied_filters": {}}
        for index, items in enumerate(results)
    ]))
    requests = []

    async def send(_config, messages, tools):
        requests.append(messages[:])
        # Repeated evidence is feedback, never a reason to remove tools.
        assert [tool.name for tool in tools] == [name]
        if len(requests) in (6, 8):
            yield "I could not verify that version from the available sources."
        else:
            yield _tool_call(name, {
                "query": f"robotics query {len(requests)}",
                "category": "news" if len(requests) == 1 else "general",
            })

    agent = SimpleNamespace(
        hass=SimpleNamespace(), subentry=SimpleNamespace(data={}),
        runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 10},
        entry=SimpleNamespace(translations=translations, llm_backend=SimpleNamespace(async_send_chat_request=send)),
    )
    history = HistoryManager({})
    chat_log = SimpleNamespace(content=[])
    for text in ("Explain this robotics model", "Check for updated information"):
        history.append_message(ragent_module.conversation.UserContent(content=text))
        result = asyncio.run(ragent_module.RAGent._async_prompt_model(
            agent, api, SimpleNamespace(text=text, agent_id="agent", language=language, conversation_id="web"),
            [LlmTool(name, "Search the web", parameters={"type": "object"})],
            chat_log, history, [], text, ContinuityContext(),
        ))
        assert result.response.error_code is None

    outputs = [message["content"] for message in requests[-1] if message["role"] == "tool"]
    assert [output["new_result_count"] for output in outputs] == [2, 0, 0, 1, 0, 2]
    assert all("search_guidance" not in output for output in outputs)
    assert outputs[3]["results"] == [updated]
    assert outputs[4]["status"] == "no_matches"
    guidance = translations.prompt("WEB_SEARCH_NO_PROGRESS_PROMPT")
    assert [
        any(message["role"] == "system" and message["content"] == guidance for message in messages)
        for messages in requests
    ] == [False, False, True, True, False, True, False, False]
    assert not any(isinstance(message, ragent_module.conversation.SystemContent) for message in chat_log.content)
    assert api.async_call_tool.await_count == 6
    assert len(requests) == 8


@pytest.mark.parametrize("scenario,requests_expected,searches_expected,expect_guidance", [
    ("repeat", 4, 1, True),
    ("invalid", 4, 1, True),
    ("detail", 5, 2, True),
    ("detail_small_budget", 4, 2, True),
    ("equivalent", 4, 2, True),
    ("changed_query", 4, 2, False),
    ("changed_query_same_results", 4, 2, True),
    ("changing_queries", 4, 3, True),
    ("changing_failed_queries", 4, 3, True),
    ("changed_filter", 4, 2, False),
    ("after_action", 4, 2, False),
    ("final_tool_attempt", 5, 1, False),
    ("small_budget", 3, 1, False),
])
@pytest.mark.parametrize("streaming", [False, True])
def test_search_feedback_keeps_tools_available_for_the_model(
    compact_search, scenario, requests_expected, searches_expected, expect_guidance, streaming,
):
    from custom_components.ha_ragent.src.homeassistant.ragent_api import RAGentAugmentedAPIInstance

    search, _ = compact_search
    search.async_call = AsyncMock(wraps=search.async_call)
    if scenario == "changing_failed_queries":
        search._async_call = AsyncMock(return_value={"status": "retrieval_error", "error": "Source unavailable"})
    if scenario == "changing_queries":
        database = search.hass.data[ragent_module.DOMAIN][search.entry_id].vector_db_backend
        original = database.async_retrieve_scored_objects.side_effect

        async def reordered_results(*args):
            results = await original(*args)
            if search.async_call.await_count % 2 == 0:
                results.reverse()
            return [ScoredResult(item.item, item.score, index + 1) for index, item in enumerate(results)]

        database.async_retrieve_scored_objects.side_effect = reordered_results
    action_name = "VendorAction"

    async def action(_call):
        search.hass.states.get("light.office_0").state = "on"
        return {"success": True}

    api = RAGentAugmentedAPIInstance.__new__(RAGentAugmentedAPIInstance)
    api.hass = search.hass
    api.tools = [search]
    api.llm_context = None
    api._wrapped_api = SimpleNamespace(async_call_tool=AsyncMock(side_effect=action))
    requests = []
    completed_results = []
    deltas = []

    async def stream_content(agent_id, stream):
        async for delta in stream:
            deltas.append(delta)
            yield delta

    async def send(_config, messages, tools):
        requests.append(([tool.name for tool in tools], messages[:]))
        iteration = len(requests)
        results = [message["content"] for message in messages if message["role"] == "tool"]
        if scenario == "small_budget" and iteration == requests_expected:
            assert not tools
            assert messages[-1]["content"] == agent.entry.translations.prompt("TOOL_SUMMARY_PROMPT")
            yield _tool_call(action_name, {})
            return
        assert {tool.name for tool in tools} >= {search.name, action_name}
        if scenario == "final_tool_attempt" and iteration == 4:
            assert messages[-1]["content"] == agent.entry.translations.prompt("SEARCH_STALLED_PROMPT")
            yield _tool_call(action_name, {})
            return
        if iteration == requests_expected and scenario != "small_budget":
            completed_results.extend(results)
            yield "The office"
            if streaming:
                assert deltas == [], "A short answer started speaking before generation finished"
            yield " lights are off."
            return
        assert deltas == []
        arguments = {"search_queries": ["office lights"]}
        tool_name = search.name
        if scenario == "invalid":
            arguments["unknown_argument"] = True
        elif scenario in {"detail", "detail_small_budget"} and iteration > 1:
            arguments = {"operation": "detail", "scope": "devices", "result_id": next(iter(search._results))}
        elif scenario == "equivalent" and iteration > 1:
            arguments = {"operation": "search", "scope": "devices", "search_queries": ["  OFFICE lights  "]}
        elif scenario in {"changed_query", "changed_query_same_results"} and iteration == 3:
            arguments = {"search_queries": ["kitchen lights"]}
            if scenario == "changed_query":
                database = search.hass.data[ragent_module.DOMAIN][search.entry_id].vector_db_backend
                original = database.async_retrieve_scored_objects.side_effect

                async def different_results(*args):
                    return (await original(*args))[:1]

                database.async_retrieve_scored_objects.side_effect = different_results
        elif scenario in {"changing_queries", "changing_failed_queries"}:
            arguments = {"search_queries": [f"office lights query {iteration}"]}
        elif scenario == "changed_filter":
            arguments["filters"] = {"state": "on" if iteration == 3 else "off"}
        elif scenario == "after_action" and iteration == 2:
            tool_name, arguments = action_name, {}
        yield _tool_call(tool_name, arguments)

    history = HistoryManager({})
    history.append_message(ragent_module.conversation.UserContent(content="Check the office lights"))
    chat_log = SimpleNamespace(content=[])
    if streaming:
        chat_log.async_add_delta_content_stream = stream_content
    agent = SimpleNamespace(
        hass=search.hass,
        entry=SimpleNamespace(llm_backend=SimpleNamespace(async_send_chat_request=send),
                              translations=RAGentTranslations.default("en")),
        subentry=SimpleNamespace(data={}),
        runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: {"small_budget": 2, "detail_small_budget": 4}.get(scenario, 10)},
        _exclude_prohibited_scheduled_request_tools=ragent_module.RAGent._exclude_prohibited_scheduled_request_tools,
    )
    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, SimpleNamespace(agent_id="agent", language="en", conversation_id="turn"),
        [LlmTool(search.name, search.description, parameters={"type": "object"}),
         LlmTool(action_name, "Act", parameters={"type": "object"})],
        chat_log, history, [], "Check the office lights", ContinuityContext(),
    ))

    assert len(requests) == requests_expected
    assert search.async_call.await_count == searches_expected
    guidance = agent.entry.translations.prompt("SEARCH_STALLED_PROMPT")
    assert (requests[-1][1][-1]["content"] == guidance) is expect_guidance
    assert not any(isinstance(message, ragent_module.conversation.SystemContent) for message in chat_log.content)
    if scenario == "small_budget":
        assert result.response.error_code is not None
        assert deltas == []
    else:
        assert result.response.error_code is None
        if streaming:
            assert "".join(delta["content"] for delta in deltas) == "The office lights are off."
    assert api._wrapped_api.async_call_tool.await_count == int(scenario in {"after_action", "final_tool_attempt"})
    if scenario == "after_action":
        assert completed_results[-1]["status"] == "ok"
        device = next(item for item in completed_results[-1]["results"] if item["entity_id"] == "light.office_0")
        assert "on" in device["summary"]
    elif scenario == "changed_filter":
        assert completed_results[-1]["status"] == "no_matches"


@pytest.mark.parametrize("invalid_arguments", [
    None,
    {"area": "Other", "filters": {"area": "Office"}, "scope": "devices"},
    {"action": "turn_on", "scope": "devices"},
    {"scope": "tools", "filters": {"scope": "devices"}},
])
def test_device_search_recovers_argument_errors_without_detail(compact_search, invalid_arguments):
    from custom_components.ha_ragent.src.homeassistant.ragent_api import RAGentAugmentedAPIInstance

    search, _ = compact_search
    api = RAGentAugmentedAPIInstance.__new__(RAGentAugmentedAPIInstance)
    api.hass = search.hass
    api.tools = [search]
    api.llm_context = None
    api._wrapped_api = SimpleNamespace()
    api.async_call_tool = AsyncMock(wraps=api.async_call_tool)
    requests = []
    correcting = invalid_arguments is not None

    async def send(_config, messages, _tools):
        requests.append(messages[:])
        iteration = len(requests)
        if correcting and iteration == 1:
            arguments = invalid_arguments
        elif iteration == 1 + correcting:
            if correcting:
                error = [message["content"] for message in messages if message["role"] == "tool"][-1]
                assert error["status"] == "validation_error"
                assert "inside filters" in error["error"]
                assert "candidate_devices" not in error
            arguments = {
                "search_queries": ["office lights"], "scope": "devices", "filters": {"area": "Office"},
            }
        else:
            results = [message["content"] for message in messages if message["role"] == "tool"][-1]
            assert all(item["entity_id"].startswith("light.office_") for item in results["results"])
            assert all("off" in item["summary"] for item in results["results"])
            assert results["action_performed"] is False
            assert messages[-1]["content"] == agent.entry.translations.prompt("DEVICE_LOOKUP_PROMPT")
            yield "The office lights are off."
            return
        yield _tool_call(search.name, arguments)

    agent = SimpleNamespace(
        hass=search.hass,
        entry=SimpleNamespace(llm_backend=SimpleNamespace(async_send_chat_request=send),
                              translations=RAGentTranslations.default("en")),
        subentry=SimpleNamespace(data={}), runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 2 + correcting},
        _exclude_prohibited_scheduled_request_tools=ragent_module.RAGent._exclude_prohibited_scheduled_request_tools,
    )
    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, SimpleNamespace(agent_id="agent", language="en", conversation_id="turn"),
        [LlmTool(search.name, search.description, parameters={"type": "object"})],
        SimpleNamespace(content=[]), HistoryManager({}), [], "Are the office lights on?", ContinuityContext(),
    ))

    assert result.response.error_code is None
    assert len(requests) == 2 + correcting
    assert api.async_call_tool.await_count == 1 + correcting
    assert search._details == {}
    assert {candidate["name"] for candidate in search._candidate_context} == {
        f"light.office_{index}" for index in range(4)
    }


@pytest.mark.parametrize("available,scheduled,web_search", [
    (True, False, False), (False, False, False), (True, True, False), (True, False, True),
])
@pytest.mark.parametrize("discover_device", [False, True])
def test_compact_tool_search_exposes_live_schema_for_the_next_model_call(
    available, scheduled, web_search, discover_device, compact_search,
):
    from custom_components.ha_ragent.src.homeassistant.ragent_api import RAGentAugmentedAPIInstance
    search, actions = compact_search
    action = actions[0]
    if scheduled:
        action.name = RAGENT_PREFIXED_SCHEDULED_REQUEST_PROHIBITED_TOOL_NAMES[0]
    live_action = SimpleNamespace(name=action.name, description="Live action", parameters={
        "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
    })
    api = RAGentAugmentedAPIInstance.__new__(RAGentAugmentedAPIInstance)
    api.hass = search.hass
    api.tools = [search, *([live_action] if available else [])]
    api.custom_serializer = None
    api._wrapped_api = SimpleNamespace()
    exposed = []
    requests = []
    schemas = []
    web_search_name = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME]
    web_queries = []

    async def execute(call):
        if call.tool_name.endswith("HassSemanticSearch"):
            return await search._async_call(call)
        if call.tool_name == web_search_name:
            web_queries.append(call.tool_args["query"])
            return {"success": True, "results": []}
        exposed.append(call.tool_name)
        return {"success": True}

    api.async_call_tool = execute

    async def send(_config, messages, tools):
        requests.append(([t.name for t in tools], [dict(m) for m in messages]))
        schemas.append({t.name: t.parameters for t in tools})
        n = len(requests)
        if n == 1:
            if discover_device:
                yield _tool_call("ha_ragent__HassSemanticSearch", {
                    "search_queries": ["office lights"], "scope": "devices",
                })
            args = {"search_queries": ["office lights"], "scope": "tools"}
            name = "ha_ragent__HassSemanticSearch"
        elif n == 2 and available and not scheduled:
            args = {"name": "light.office_0"}
            name = action.name
        else:
            yield "Done."
            return
        yield _tool_call(name, args)
        if n == 1 and web_search:
            yield _tool_call(web_search_name, {"query": "office lighting"})

    agent = SimpleNamespace(
        hass=api.hass, entry=SimpleNamespace(llm_backend=SimpleNamespace(async_send_chat_request=send),
                                          translations=RAGentTranslations.default("en")),
        subentry=SimpleNamespace(data={}), runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 4},
        _exclude_prohibited_scheduled_request_tools=ragent_module.RAGent._exclude_prohibited_scheduled_request_tools)
    history = HistoryManager({})
    initial = [LlmTool("ha_ragent__HassSemanticSearch", "Search", parameters={"type": "object"})]
    if web_search:
        initial.append(LlmTool(web_search_name, "Search the web", parameters={"type": "object"}))
    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, SimpleNamespace(agent_id="agent", language="en", conversation_id="turn"), initial,
        SimpleNamespace(content=[]), history, [], "Control office lights", ContinuityContext(), scheduled_request=scheduled))
    assert result.response.error_code is None
    assert requests[0][0] == [tool.name for tool in initial]
    assert (action.name in requests[1][0]) == (available and not scheduled)
    assert len(requests) == (3 if available and not scheduled else 2)
    assert exposed == ([action.name] if available and not scheduled else [])
    assert web_queries == (["office lighting"] if web_search else [])
    assert "_candidate_entities" not in json.dumps([messages for _, messages in requests])
    if discover_device:
        from custom_components.ha_ragent.src.homeassistant.helpers.message_helper import MessageHelper
        stored_candidates = [MessageHelper.tool_result_data(message).get("_candidate_entities")
                             for message in history.message_history
                             if isinstance(message, ragent_module.conversation.ToolResultContent)]
        identities = next(mapping for mapping in stored_candidates if mapping)
        assert set(identities.values()) == {f"light.office_{n}" for n in range(4)}
    search_result = next(m["content"] for m in requests[1][1] if m["role"] == "tool"
                         and m["tool_name"] == search.name and m["content"].get("available_tools") is not None)
    assert "parameters" not in search_result["results"][0]
    if available and not scheduled:
        assert search_result["available_tools"] == [action.name]
        assert schemas[1][action.name] == live_action.parameters
    else:
        assert search_result["available_tools"] == []


@pytest.mark.parametrize("excluded,maximum", [(False, 1), (True, 1), (False, 0)])
def test_model_can_reissue_a_call_after_its_live_schema_is_exposed(excluded, maximum):
    from custom_components.ha_ragent.src.homeassistant.ragent_api import RAGentAugmentedAPIInstance

    live_tool = SimpleNamespace(name="vendor__Action", description="Run action", parameters={
        "type": "object", "properties": {"level": {"type": "integer"}}, "required": ["level"],
    })
    api = RAGentAugmentedAPIInstance.__new__(RAGentAugmentedAPIInstance)
    api.tools = [live_tool]
    api.custom_serializer = None
    api.translations = RAGentTranslations.default("en")
    api.async_call_tool = AsyncMock(return_value={"success": True})
    expected_recovery = bool(maximum) and not excluded
    rounds = []

    async def send(_config, messages, tools):
        rounds.append([tool.name for tool in tools])
        if len(rounds) == 1:
            yield _tool_call(live_tool.name, {"level": 3})
        elif len(rounds) == 2:
            api.async_call_tool.assert_not_awaited()
            assert ("schema for" in messages[-1]["content"]["error"]) == expected_recovery
            if expected_recovery:
                assert tools[0].parameters == live_tool.parameters
                yield _tool_call(live_tool.name, {"level": 3})
            else:
                yield "The action is unavailable."
        else:
            yield "Done."

    agent = SimpleNamespace(
        hass=SimpleNamespace(), subentry=SimpleNamespace(data={}),
        entry=SimpleNamespace(translations=RAGentTranslations.default("en"),
                              llm_backend=SimpleNamespace(async_send_chat_request=send)),
        runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 3, CONF_MAX_TOOLS_TO_EXTRACT: maximum,
                         CONF_EXCLUDED_TOOLS: ["Action"] if excluded else []},
    )
    user_input = SimpleNamespace(text="Run the action", agent_id="agent", language="en", conversation_id="turn")
    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, user_input, [], SimpleNamespace(content=[]), HistoryManager({}),
        [], user_input.text, ContinuityContext(),
    ))

    assert result.response.error_code is None
    assert rounds[:2] == [[], [live_tool.name] if expected_recovery else []]
    assert api.async_call_tool.await_count == int(expected_recovery)


@pytest.mark.parametrize("selected_api", ["none", None])
@pytest.mark.parametrize("context", [None, SimpleNamespace(user_id="user")])
@pytest.mark.parametrize("supports_context", [False, True])
def test_no_control_still_answers_without_loading_or_retrieving_tools(monkeypatch, selected_api, context, supports_context, retriever_double, caplog):
    caplog.set_level("DEBUG", logger=ragent_module._execution_logger.name)
    chat_log = SimpleNamespace(llm_api=None)
    history = Mock(message_history=[])
    get_api = AsyncMock(side_effect=AssertionError("No Control loaded an API"))
    retriever = retriever_double
    monkeypatch.setattr(ragent_module.llm, "async_get_api", get_api)
    get_chat_session = Mock(return_value=nullcontext(object()))
    monkeypatch.setattr(ragent_module.chat_session, "async_get_chat_session", get_chat_session)
    monkeypatch.setattr(ragent_module, "_CHAT_SESSION_SUPPORTS_CONTEXT", supports_context)
    monkeypatch.setattr(ragent_module.conversation, "async_get_chat_log", lambda *_: nullcontext(chat_log))
    monkeypatch.setattr(ragent_module, "HistoryManager", lambda **_: history)
    monkeypatch.setattr(ragent_module, "ConversationRetriever", lambda *_: retriever)
    result = SimpleNamespace(conversation_id="conversation")
    agent = SimpleNamespace(
        hass=SimpleNamespace(), entry=SimpleNamespace(), entry_id="entry", subentry_id="subentry",
        subentry=SimpleNamespace(), runtime_options={
            CONF_LLM_HASS_API: selected_api,
            CONF_RETRIEVAL_METHOD: RETRIEVAL_METHOD_LEXICAL,
            CONF_MAX_DEVICES_TO_EXTRACT: 0, CONF_MAX_MEMORIES_TO_EXTRACT: 0,
        },
        _get_current_device_location=lambda *_: (None, None),
        _async_build_continuity_context=AsyncMock(return_value=ContinuityContext()),
        _exclude_prohibited_scheduled_request_tools=lambda tools, _: tools,
        _candidate_context_from_devices=lambda *_: [],
        _async_render_prompts=AsyncMock(return_value=("rules", "state")),
        _async_prompt_model=AsyncMock(return_value=result),
    )
    user_input = SimpleNamespace(
        text="Hello", agent_id="agent", conversation_id="conversation", language="en",
        context=context,
        as_llm_context=lambda _: None,
    )

    assert asyncio.run(ragent_module.RAGent.async_process(agent, user_input)) is result
    expected_kwargs = {"context": context} if supports_context else {}
    get_chat_session.assert_called_once_with(agent.hass, user_input.conversation_id, **expected_kwargs)
    get_api.assert_not_awaited()
    retriever.async_retrieve_tools.assert_not_awaited()
    assert agent._async_prompt_model.await_args.args[0] is None
    assert agent._async_prompt_model.await_args.args[2] == []
    from tests.system.trace_report import attach_traces
    turn = {"text": "Hello", "response": {"conversation_id": "conversation"}, "errors": []}
    assert attach_traces({"results": [{"turns": [turn]}]}, caplog.messages) == 0
    assert turn["execution"]["status"] == "no_calls"


@pytest.mark.parametrize("mode", [
    RETRIEVAL_METHOD_AUTOMATIC, RETRIEVAL_METHOD_LEXICAL, RETRIEVAL_METHOD_VECTOR,
])
@pytest.mark.parametrize("minimum,maximum", [(3, 5), (5, 2), (3, 0), (2, 4), (None, None)])
def test_conversation_normalizes_all_exposure_ranges(monkeypatch, mode, minimum, maximum, retriever_double):
    device_options = {}
    if maximum is None:
        minimum, maximum = 2, 10
    else:
        device_options = {CONF_MIN_DEVICES_TO_EXTRACT: minimum, CONF_MAX_DEVICES_TO_EXTRACT: maximum}
    chat_log = SimpleNamespace(llm_api=None)
    retriever = retriever_double
    monkeypatch.setattr(ragent_module.llm, "async_get_api", AsyncMock(return_value=object()))
    monkeypatch.setattr(ragent_module.chat_session, "async_get_chat_session", lambda *_, **kwargs: nullcontext(object()))
    monkeypatch.setattr(ragent_module.conversation, "async_get_chat_log", lambda *_: nullcontext(chat_log))
    monkeypatch.setattr(ragent_module, "HistoryManager", lambda **_: Mock(message_history=[]))
    monkeypatch.setattr(ragent_module, "ConversationRetriever", lambda *_: retriever)
    result = object()
    agent = SimpleNamespace(
        hass=SimpleNamespace(), entry=SimpleNamespace(), entry_id="entry", subentry_id="subentry",
        subentry=SimpleNamespace(), runtime_options={
            CONF_LLM_HASS_API: "test_api", CONF_RETRIEVAL_METHOD: mode,
            **device_options,
            CONF_MIN_TOOLS_TO_EXTRACT: minimum, CONF_MAX_TOOLS_TO_EXTRACT: maximum,
            CONF_MIN_MEMORIES_TO_EXTRACT: minimum, CONF_MAX_MEMORIES_TO_EXTRACT: maximum,
        },
        _get_current_device_location=lambda *_: (None, None),
        _async_build_continuity_context=AsyncMock(return_value=ContinuityContext()),
        _exclude_prohibited_scheduled_request_tools=lambda tools, _: tools,
        _candidate_context_from_devices=lambda *_: [],
        _async_render_prompts=AsyncMock(return_value=("rules", "state")),
        _async_prompt_model=AsyncMock(return_value=result),
    )
    user_input = SimpleNamespace(
        text="Hello", agent_id="agent", conversation_id="conversation", language="en",
        context=SimpleNamespace(user_id="user"),
        as_llm_context=lambda _: None,
    )

    assert asyncio.run(ragent_module.RAGent.async_process(agent, user_input)) is result
    for retrieve in (retriever.async_retrieve_devices, retriever.async_retrieve_memories, retriever.async_retrieve_tools):
        if maximum == 0 and retrieve is not retriever.async_retrieve_tools:
            retrieve.assert_not_awaited()
        else:
            retrieve.assert_awaited_once()
            assert retrieve.await_args.kwargs["retrieval_method"] == mode
            assert (retrieve.await_args.args[0] is None) == (mode == RETRIEVAL_METHOD_LEXICAL)
            assert retrieve.await_args.kwargs["minimum"] == min(minimum, maximum)
            assert retrieve.await_args.kwargs["maximum"] == maximum


@pytest.mark.parametrize("available,scheduled", [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize("scope", ["devices", "tools"])
def test_corrective_search_exposes_tools_only_when_explicitly_requested(available, scheduled, scope):
    search_name = "ha_ragent__HassSemanticSearch"
    action_name = (
        RAGENT_PREFIXED_SCHEDULED_REQUEST_PROHIBITED_TOOL_NAMES[0]
        if scheduled else "VendorAction"
    )
    action = SimpleNamespace(
        name=action_name, description="Perform the action",
        parameters={
            "type": "object",
            "properties": {"level": {"type": "integer", "description": "Requested level"}},
            "required": ["level"],
            "additionalProperties": False,
        },
    )
    api = SimpleNamespace(
        tools=[action] if available else [], custom_serializer=None,
        async_call_tool=AsyncMock(side_effect=[
            {
                "candidate_tools": [{
                    "name": action_name, "description": "Cached candidate description",
                    "parameters": {"cached_schema": True}, "action": "cached_action",
                    "domains": ["cached_domain"],
                }],
                "candidate_devices": [{"name": "light.desk", "state": "on"}], "error": [],
            },
            {"success": True},
        ]),
    )
    requests = []
    tool_definitions = []
    request_messages = []
    should_add_tools = available and not scheduled and scope == "tools"

    async def send(_config, _messages, tools):
        requests.append([tool.name for tool in tools])
        tool_definitions.append([tool.to_tool_dict() for tool in tools])
        request_messages.append([dict(message) for message in _messages])
        if len(requests) == 1:
            tool_name, arguments = search_name, {"search_queries": ["perform the action"]}
            if scope is not None:
                arguments["scope"] = scope
        elif len(requests) == 2:
            tool_name, arguments = action_name, {"level": 1}
        else:
            yield "Done."
            return
        yield _tool_call(tool_name, arguments)

    agent = SimpleNamespace(
        hass=SimpleNamespace(),
        entry=SimpleNamespace(llm_backend=SimpleNamespace(async_send_chat_request=send),
                              translations=RAGentTranslations.default("en")),
        subentry=SimpleNamespace(data={}), runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 3},
        _exclude_prohibited_scheduled_request_tools=ragent_module.RAGent._exclude_prohibited_scheduled_request_tools,
    )
    user_input = SimpleNamespace(agent_id="agent", language="en", conversation_id="conversation")
    history = HistoryManager({})
    history.append_message(ragent_module.conversation.UserContent(content="Perform the action"))
    initial_tools = [
        LlmTool(search_name, "Search", parameters={"type": "object", "properties": {}}),
        LlmTool("ExistingAction", "Initially selected action", parameters={"type": "object", "properties": {}}),
    ]

    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, user_input, initial_tools, SimpleNamespace(content=[]), history,
        [], "Perform the action", ContinuityContext(), scheduled_request=scheduled,
    ))

    assert result.response.error_code is None
    assert requests[0] == [search_name, "ExistingAction"]
    assert requests[1] == [search_name, "ExistingAction", *([action_name] if should_add_tools else [])]
    assert api.async_call_tool.await_count == (2 if should_add_tools else 1)
    assert [tool.name for tool in initial_tools] == [search_name, "ExistingAction"]
    if should_add_tools:
        assert tool_definitions[1][-1]["function"]["parameters"] == action.parameters
        assert tool_definitions[1][-1]["function"]["description"] == action.description
    search_result = next(
        message["content"] for message in request_messages[1]
        if message["role"] == "tool" and message["tool_name"] == search_name
    )
    assert search_result["available_tools"] == ([action_name] if should_add_tools else [])
    assert search_result["candidate_devices"] == [{"name": "light.desk", "state": "on"}]
    assert "candidate_tools" not in search_result
    assert "Cached candidate description" not in json.dumps(search_result)
    assert "cached_schema" not in json.dumps(search_result)
    if scope == "tools" and not should_add_tools:
        assert search_result["tool_search_status"] == "no_tools_available"
        assert search_result["fallback_required"] is True


@pytest.mark.parametrize("exposed", [True, False])
@pytest.mark.parametrize("tool_rounds", [0, 1, 2, 6])
@pytest.mark.parametrize("commentary", ["before", "after", "both"])
@pytest.mark.parametrize("argument_words", [0, 30])
def test_streaming_only_speaks_short_final_response_and_stores_each_message_once(exposed, tool_rounds, commentary, argument_words):
    deltas = []
    tool_name = "VendorAction"
    api = SimpleNamespace(async_call_tool=AsyncMock(return_value={"success": True}))

    class StreamingChatLog:
        def __init__(self):
            self.content = [ragent_module.conversation.UserContent(content="Perform the action")]

        async def async_add_delta_content_stream(self, agent_id, stream):
            parts = []
            async for delta in stream:
                assert "tool_calls" not in delta
                deltas.append(delta)
                parts.append(delta["content"])
            if parts:
                message = ragent_module.conversation.AssistantContent(
                    agent_id=agent_id, content="".join(parts),
                )
                self.content.append(message)
                yield message

    requests = 0

    async def send(_config, _messages, _tools):
        nonlocal requests
        requests += 1
        assert deltas == [], "Intermediate model responses reached speech"
        if tool_rounds == 6:
            assert bool(_tools) == (exposed and requests <= 6)
            summary = agent.entry.translations.prompt("TOOL_SUMMARY_PROMPT")
            assert (_messages[-1]["content"] == summary) == (requests == 7)
        if requests <= tool_rounds:
            if commentary in {"before", "both"}:
                yield "I will perform the action.\n"
            arguments = {"note": "word " * argument_words} if argument_words else {}
            yield _tool_call("VendorAction", arguments)
            assert api.async_call_tool.await_count == (requests - 1) * int(exposed)
            if commentary in {"after", "both"}:
                yield "\nThe action is complete."
        else:
            yield "Done" if exposed else "Unavailable"
            assert deltas == [], "Speech started before checking the complete response for tools"
            yield "."

    agent = SimpleNamespace(
        hass=SimpleNamespace(),
        entry=SimpleNamespace(
            llm_backend=SimpleNamespace(async_send_chat_request=send),
            translations=RAGentTranslations.default("en"),
        ),
        subentry=SimpleNamespace(data={}), runtime_options={},
    )
    user_input = SimpleNamespace(
        text="Perform the action", agent_id="agent", language="en", conversation_id="conversation",
    )
    chat_log = StreamingChatLog()
    history = HistoryManager({})
    history.build_prompt_history(chat_log, user_input, "rules", "state")
    tools = [LlmTool(tool_name, "Perform the action", parameters={})] if exposed else []

    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, user_input, tools, chat_log, history,
        [], user_input.text, ContinuityContext(),
    ))

    assert result.response.error_code is None
    assert requests == tool_rounds + 1
    assert api.async_call_tool.await_count == tool_rounds * int(exposed)
    expected_speech = "Done." if exposed else "Unavailable."
    assert "".join(delta["content"] for delta in deltas) == expected_speech
    assert result.response.speech["plain"]["speech"] == expected_speech
    assert len(chat_log.content) == 2 * tool_rounds + 2
    assistants = [message for message in chat_log.content if message.role == "assistant"]
    assert len(assistants) == tool_rounds + 1
    assert all(message.tool_calls and message.content for message in assistants[:-1])
    assert chat_log.content[-1].content == ("Done." if exposed else "Unavailable.")


@pytest.mark.parametrize("word_limit,word_count", [(20, 19), (20, 20), (20, 21), (3, 3), (3, 4), (0, 1)])
@pytest.mark.parametrize("chunking", ["word", "character", "single"])
def test_streaming_starts_only_after_configured_word_limit(monkeypatch, word_limit, word_count, chunking):
    monkeypatch.setattr(ragent_module, "RAGENT_STREAMING_WORD_LIMIT", word_limit)
    expected = " ".join(f"word{index}" for index in range(word_count))
    if chunking == "word":
        chunks = [word + " " for word in expected.split()]
    elif chunking == "character":
        chunks = list(expected)
    else:
        chunks = [expected]
    deltas = []
    requests = 0

    async def stream_content(agent_id, stream):
        async for delta in stream:
            deltas.append(delta)
            yield delta

    async def send(_config, _messages, _tools):
        nonlocal requests
        requests += 1
        generated = ""
        for chunk in chunks:
            generated += chunk
            yield chunk
            assert bool(deltas) is (len(generated.split()) > word_limit)

    agent = SimpleNamespace(
        hass=SimpleNamespace(), subentry=SimpleNamespace(data={}),
        runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 1},
        entry=SimpleNamespace(translations=RAGentTranslations.default("en"),
                              llm_backend=SimpleNamespace(async_send_chat_request=send)),
    )
    user_input = SimpleNamespace(text="Explain", agent_id="agent", language="en", conversation_id="conversation")
    chat_log = SimpleNamespace(content=[], async_add_delta_content_stream=stream_content)
    history = HistoryManager({})
    history.build_prompt_history(chat_log, user_input, "rules", "state")
    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, None, user_input, [], chat_log, history, [], user_input.text, ContinuityContext(),
    ))

    assert result.response.error_code is None
    assert requests == 1
    assert result.response.speech["plain"]["speech"] == expected
    assert "".join(delta["content"] for delta in deltas) == expected
    assert deltas[0]["role"] == "assistant"
    assert all("role" not in delta for delta in deltas[1:])
    assert chat_log.content[-1].content == expected


@pytest.mark.parametrize("outcome", ["backend_error", "max_iterations", "empty"])
def test_streaming_does_not_speak_intermediate_text_when_no_final_answer(outcome):
    deltas = []
    requests = 0
    api = SimpleNamespace(async_call_tool=AsyncMock(return_value={"success": True}))

    async def stream_content(agent_id, stream):
        async for delta in stream:
            deltas.append(delta)
            yield delta

    async def send(_config, _messages, _tools):
        nonlocal requests
        requests += 1
        assert deltas == []
        if requests == 1:
            yield "I will perform the action.\n"
            yield _tool_call("VendorAction", {})
            yield "\nThe action is complete."
        elif outcome == "max_iterations":
            assert not _tools
            assert _messages[-2]["content"] == {"success": True}
            yield _tool_call("VendorAction", {})
        elif outcome == "backend_error":
            yield "Partial answer"
            raise ConnectionError("stream lost")
        else:
            yield "  \n"

    translations = RAGentTranslations.default("en")
    agent = SimpleNamespace(
        hass=SimpleNamespace(), subentry=SimpleNamespace(data={}),
        runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 1 if outcome == "max_iterations" else 2},
        entry=SimpleNamespace(
            translations=translations,
            llm_backend=SimpleNamespace(async_send_chat_request=send),
        ),
    )
    user_input = SimpleNamespace(
        text="Perform the action", agent_id="agent", language="en", conversation_id="conversation",
    )
    chat_log = SimpleNamespace(content=[], async_add_delta_content_stream=stream_content)
    history = HistoryManager({})
    history.build_prompt_history(chat_log, user_input, "rules", "state")

    result = asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, user_input, [LlmTool("VendorAction", "Perform the action", parameters={})],
        chat_log, history, [], user_input.text, ContinuityContext(),
    ))

    assert deltas == []
    api.async_call_tool.assert_awaited_once()
    assert requests == 2
    if outcome == "empty":
        assert result.response.error_code is None
        assert result.response.speech["plain"]["speech"] == translations.error("no_speech")
    else:
        assert result.response.error_code == ragent_module.intent.IntentResponseErrorCode.FAILED_TO_HANDLE


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("outcome", ["success", "empty", "backend_error", "cancelled"])
def test_long_answer_streams_after_word_limit_and_closes_on_failure(language, outcome):
    deltas = []
    requests = []
    final_closed = False
    translations = RAGentTranslations.default(language)
    api = SimpleNamespace(async_call_tool=AsyncMock(return_value={"success": True}))
    paragraphs = [f"Detail {index} explains the result. " for index in range(50)]
    expected = "The action is complete. " + "".join(paragraphs) + "Any questions?"

    async def stream_content(agent_id, stream):
        async for delta in stream:
            assert "tool_calls" not in delta
            deltas.append(delta)
            yield delta

    async def send(_config, messages, tools):
        nonlocal final_closed
        requests.append((messages, tools))
        assert deltas == []
        if len(requests) == 1:
            yield "I will perform the action.\n"
            yield _tool_call("VendorAction", {})
            yield "\nFinished the tool call."
        else:
            assert tools
            assert any(message["role"] == "tool" and message["content"]["success"] for message in messages)
            try:
                if outcome == "empty":
                    yield " \n"
                    return
                yield "The action is complete. "
                assert deltas == []
                for index, paragraph in enumerate(paragraphs):
                    yield paragraph
                    if index < 3:
                        assert deltas == [], "Speech started before exceeding 20 words"
                    else:
                        assert deltas, "Long-answer speech waited for generation to finish"
                if outcome == "backend_error":
                    raise ConnectionError("final stream lost")
                if outcome == "cancelled":
                    raise asyncio.CancelledError
                yield "Any questions?"
            finally:
                final_closed = True

    options = {CONF_MAX_TOOL_CALL_ITERATIONS: 2, ragent_module.CONF_ALLOW_QUESTIONS: True}
    agent = SimpleNamespace(
        hass=SimpleNamespace(), subentry=SimpleNamespace(data={}), runtime_options=options,
        entry=SimpleNamespace(translations=translations, llm_backend=SimpleNamespace(async_send_chat_request=send)),
    )
    user_input = SimpleNamespace(
        text="Perform the action and explain the result", agent_id="agent",
        language=language, conversation_id="conversation",
    )
    chat_log = SimpleNamespace(
        content=[ragent_module.conversation.UserContent(content=user_input.text)],
        async_add_delta_content_stream=stream_content,
    )
    history = HistoryManager(options)
    history.build_prompt_history(chat_log, user_input, "rules", "state")
    operation = ragent_module.RAGent._async_prompt_model(
        agent, api, user_input, [LlmTool("VendorAction", "Perform the action", parameters={})],
        chat_log, history, [], user_input.text, ContinuityContext(),
    )
    if outcome == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(operation)
    else:
        result = asyncio.run(operation)
        if outcome == "backend_error":
            assert result.response.error_code == ragent_module.intent.IntentResponseErrorCode.FAILED_TO_HANDLE
        else:
            assert result.response.error_code is None
            speech = expected if outcome == "success" else translations.error("no_speech")
            assert result.response.speech["plain"]["speech"] == speech
            assert result.continue_conversation is (outcome == "success")
    assert len(requests) == 2
    assert final_closed
    api.async_call_tool.assert_awaited_once()
    spoken = "".join(delta["content"] for delta in deltas)
    if outcome == "empty":
        assert spoken == ""
    else:
        assert spoken == (expected if outcome == "success" else expected.removesuffix("Any questions?").rstrip())
    assistants = [message for message in chat_log.content if message.role == "assistant"]
    assert len(assistants) == (2 if outcome in {"success", "empty"} else 1)
    if outcome == "success":
        assert assistants[-1].content == spoken


@pytest.mark.parametrize(("domain", "request_text"), [
    ("light", "Turn on the bedroom lights except the main light."),
    ("fan", "Schalte die Ventilatoren im Schlafzimmer in zwei Minuten ein."),
    ("fan", "Set fans in Bedroom 2 to 35 percent."),
])
@pytest.mark.parametrize("target_field", ["name", "entity_id"])
def test_model_call_is_not_rewritten_or_rejected_based_on_request_words(
    monkeypatch, domain, request_text, target_field,
):
    intent_type = type("IntentTool", (), {})
    monkeypatch.setattr(tool_helper.llm, "IntentTool", intent_type, raising=False)
    monkeypatch.setattr(tool_helper.entity_registry, "async_get", lambda hass: hass.entities, raising=False)
    tool = LlmTool(
        "intent__HassTurnOn" if target_field == "name" else "VendorAction", "Turn on devices",
        parameters={"properties": {target_field: {}, "area": {}, "domain": {}}},
        metadata=ToolMetadata(is_area_aware=True, is_domain_aware=True),
    )
    api = SimpleNamespace(
        tools=[SimpleNamespace(name=tool.name, tool=intent_type())] if target_field == "name" else [],
        async_call_tool=AsyncMock(return_value={"success": True}),
    )
    aliases = ["Main Light", "Hauptlicht"] if domain == "light" else [
        "Tower Fan", "Ventilador de torre", "Turmventilator",
    ]
    target_id = f"{domain}.bedroom_left"
    candidates = [
        {"name": target_id, "friendly_name": "Bedroom Left",
         "aliases": aliases, "area": "Bedroom", "domain": [domain]},
        {"name": f"{domain}.bedroom_right", "area": "Bedroom", "domain": [domain]},
        {"name": f"{domain}.guest_left", "aliases": aliases,
         "area": "Guest Room", "domain": [domain]},
    ]
    tool_args = {"area": "Bedroom", "domain": [domain]}
    model_requests = []

    async def send(_config, messages, _tools):
        model_requests.append(list(messages))
        if len(model_requests) == 1:
            yield _tool_call(tool.name, tool_args)
        else:
            yield "The result is uncertain."

    agent = SimpleNamespace(
        hass=SimpleNamespace(states={}, entities={}),
        entry=SimpleNamespace(llm_backend=SimpleNamespace(async_send_chat_request=send),
                              translations=RAGentTranslations.default("en")),
        subentry=SimpleNamespace(data={}), runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 3},
    )
    user_input = SimpleNamespace(
        text=request_text, agent_id="agent", language="en", conversation_id="conversation",
    )
    chat_log = SimpleNamespace(content=[])
    history = HistoryManager({})
    history.build_prompt_history(chat_log, user_input, "rules", "state")
    trace = []
    asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, user_input, [tool], chat_log, history, candidates, request_text,
        ContinuityContext(), execution_trace=trace,
    ))

    api.async_call_tool.assert_awaited_once()
    assert api.async_call_tool.await_args.args[0].tool_args == tool_args
    assert trace[0]["dispatched_arguments"] == tool_args
    assert trace[0]["outcome"] == "success"
    assert trace[0]["result"] == {"success": True}
    assert model_requests[0][-1]["content"] == request_text


@pytest.mark.parametrize("request_text", [
    "Turn off the Office Desk Lamp.",
    "Schalte die Schreibtischlampe im Büro aus.",
    "Turn off the Office lights except the Office Desk Lamp.",
])
def test_model_always_receives_the_full_native_schema(monkeypatch, request_text):
    intent_type = type("IntentTool", (), {})
    monkeypatch.setattr(tool_helper.llm, "IntentTool", intent_type, raising=False)
    tool = LlmTool(
        "intent__HassTurnOff", "Turn off devices",
        metadata=ToolMetadata(is_domain_aware=True, is_area_aware=True),
        parameters={"properties": {
            "name": {"type": "string"}, "area": {"type": "string"}, "floor": {"type": "string"},
        }},
    )
    api = ragent_module.RAGentAugmentedAPIInstance.__new__(ragent_module.RAGentAugmentedAPIInstance)
    native_tool = intent_type()
    native_tool.name = tool.name
    api.tools = [native_tool]
    candidates = [{
        "name": "light.office_desk", "friendly_name": "Office Desk Lamp Light",
        "area": "Office", "area_aliases": ["Büro"], "floor": "Ground Floor", "domain": ["light"],
        "aliases": ["Schreibtischlampe im Büro"],
    }]
    offered = []

    async def send(_config, _messages, tools):
        offered.extend(tools)
        yield "Done."

    agent = SimpleNamespace(
        hass=SimpleNamespace(),
        entry=SimpleNamespace(llm_backend=SimpleNamespace(async_send_chat_request=send),
                              translations=RAGentTranslations.default("en")),
        subentry=SimpleNamespace(data={}), runtime_options={CONF_MAX_TOOL_CALL_ITERATIONS: 1},
    )
    user_input = SimpleNamespace(text=request_text, agent_id="agent", language="en", conversation_id="conversation")
    chat_log = SimpleNamespace(content=[])
    history = HistoryManager({})
    history.build_prompt_history(chat_log, user_input, "rules", "state")
    asyncio.run(ragent_module.RAGent._async_prompt_model(
        agent, api, user_input, [tool], chat_log, history, candidates, request_text,
        ContinuityContext(),
    ))

    assert len(offered) == 1
    expected_fields = {"name", "area", "floor"}
    assert set(offered[0].parameters["properties"]) == expected_fields
    assert tool.parameters["properties"].keys() == {"name", "area", "floor"}
