import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import probatio
import pytest
from homeassistant.helpers import intent, llm

from custom_components.ha_ragent.src.const import (
    DOMAIN, RAGENT_LLM_API_ID, RAGENT_PREFIXED_REQUIRED_TOOL_NAMES, RAGENT_PREFIXED_TOOL_NAMES_BY_NAME,
)
from custom_components.ha_ragent.src.homeassistant.extractors.tool_extractor import ToolExtractor
from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.homeassistant.helpers.source_retriever import SourceRetriever
from custom_components.ha_ragent.src.homeassistant.ragent_api import RAGentAugmentedAPIInstance, RAGentLLMAPI
from custom_components.ha_ragent.src.homeassistant.tools.list_planned_actions import RAGentListPlannedActionsTool
from custom_components.ha_ragent.src.homeassistant.tools.remember_fact import RAGentRememberTool
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.translation import RAGentTranslations


@dataclass
class ToolResult:
    data: dict
    error: bool = False


@pytest.fixture(scope="module", autouse=True)
def load_default_tool_translations():
    RAGentTranslations.default("en")


def test_registered_ragent_api_can_be_loaded_through_home_assistant(monkeypatch):
    hass = Mock(data={})
    api = RAGentLLMAPI(hass)
    context = llm.LLMContext(
        platform=DOMAIN, context=None, language="en", assistant="conversation", device_id=None,
    )
    instance = object()
    get_instance = AsyncMock(return_value=instance)
    monkeypatch.setattr(api, "async_get_api_instance", get_instance)
    unregister = llm.async_register_api(hass, api)
    try:
        result = asyncio.run(llm.async_get_api(hass, RAGENT_LLM_API_ID, llm_context=context))
    finally:
        unregister()

    assert result is instance
    get_instance.assert_awaited_once_with(context)


def test_native_tool_call_returns_structured_result(monkeypatch):
    monkeypatch.setattr(llm, "ToolResult", ToolResult, raising=False)
    hass = SimpleNamespace(data={})
    tool = RAGentListPlannedActionsTool(hass, "subentry")
    tool_input = llm.ToolInput(tool_name=tool.name, tool_args={})

    result = asyncio.run(tool.async_call(hass, tool_input, None))

    assert result.data == {"success": True, "actions": [], "count": 0}
    assert result.error is False
    assert tool.integration == DOMAIN


def test_home_assistant_api_instance_can_dispatch_native_scoped_tool():
    hass = SimpleNamespace(data={})
    tool = RAGentListPlannedActionsTool(hass, "subentry")
    api = llm.APIInstance(
        api=SimpleNamespace(hass=hass), api_prompt="", llm_context=None, tools=[tool],
    )

    result = asyncio.run(api.async_call_tool(llm.ToolInput(tool_name=tool.name, tool_args={})))

    data = getattr(result, "data", result)
    assert data == {"success": True, "actions": [], "count": 0}


def test_native_tool_call_validates_before_side_effects():
    hass = SimpleNamespace()
    tool = RAGentRememberTool(hass, "entry", "subentry")
    tool._async_call = AsyncMock()
    tool_input = llm.ToolInput(tool_name=tool.name, tool_args={"memory": "x" * 1001})

    with pytest.raises(probatio.Invalid):
        asyncio.run(tool.async_call(hass, tool_input, None))
    tool._async_call.assert_not_awaited()


def test_native_tool_failure_sets_error_flag(monkeypatch):
    monkeypatch.setattr(llm, "ToolResult", ToolResult, raising=False)
    hass = SimpleNamespace()
    tool = RAGentRememberTool(hass, "entry", "subentry")
    tool_input = llm.ToolInput(tool_name=tool.name, tool_args={"memory": " "})

    result = asyncio.run(tool.async_call(hass, tool_input, None))

    assert result.error is True
    assert result.data["success"] is False


def test_scoped_api_dispatches_with_native_home_assistant_signature(monkeypatch):
    monkeypatch.setattr(llm, "ToolResult", ToolResult, raising=False)
    hass = SimpleNamespace(data={})
    context = SimpleNamespace(language="en", context=None, device_id=None)
    wrapped = SimpleNamespace(tools=[], async_call_tool=AsyncMock())
    api = RAGentAugmentedAPIInstance(hass, wrapped, "entry", "subentry", context, "agent")
    tool = next(item for item in api.tools if isinstance(item, RAGentListPlannedActionsTool))
    assert tool.name == RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGentListPlannedActionsTool.name]

    result = asyncio.run(api.async_call_tool(llm.ToolInput(tool_name=tool.name, tool_args={})))

    assert result.error is False
    assert result.data["count"] == 0
    wrapped.async_call_tool.assert_not_awaited()


@pytest.mark.parametrize("name", ["HassTurnOn", "HassScheduleAction", "VendorCalibration"])
def test_german_tool_selection_preserves_a_vendor_description(monkeypatch, name):
    translations = RAGentTranslations.default("de")
    context = SimpleNamespace(language="de", context=None, device_id=None)
    query = "Bewässerung kalibrieren"
    parameters = {"type": "object", "properties": {"profile_id": {"type": "string"}}}
    vendor = llm.NamespacedTool("vendor", SimpleNamespace(
        name=name, title=None, description=query, parameters=parameters,
        annotations=llm.ToolAnnotations(), integration="vendor",
    ))
    vendor.translations = object()
    vendor_translations = vendor.translations
    alternative = SimpleNamespace(name="VendorDiagnostics", description="Bewässerung prüfen", parameters={})
    catalog = [LlmTool(vendor.name, vendor.description, parameters=parameters),
               LlmTool(alternative.name, alternative.description)]
    monkeypatch.setattr(SourceRetriever, "async_retrieve_sources", AsyncMock(return_value=([], catalog)))
    entry = SimpleNamespace(options={}, vector_db_backend=None, translations=translations)
    hass = SimpleNamespace(data={DOMAIN: {"entry": entry}})
    wrapped = SimpleNamespace(tools=[vendor, alternative], async_call_tool=AsyncMock())
    api = RAGentAugmentedAPIInstance(hass, wrapped, "entry", "agent", context, "conversation.test")
    api.set_search_scope("entry", "agent")
    retriever = ConversationRetriever(hass, entry, "entry", "agent", SimpleNamespace(data={}))

    tools = asyncio.run(retriever.async_retrieve_tools(
        [], query, minimum=1, maximum=1, retrieval_method="automatic", llm_api=api,
    ))

    tool, = [tool for tool in tools if tool.name not in RAGENT_PREFIXED_REQUIRED_TOOL_NAMES]
    assert tool.name == vendor.name
    assert tool.description == query
    assert tool.parameters == parameters
    assert vendor.translations is vendor_translations
    call = llm.ToolInput(tool_name=tool.name, tool_args={"profile_id": "greenhouse"})
    asyncio.run(api.async_call_tool(call))
    wrapped.async_call_tool.assert_awaited_once_with(call)


@pytest.mark.parametrize("intent_type", [intent.INTENT_TURN_ON, intent.INTENT_TURN_OFF, "VendorCalibration"])
def test_native_intents_keep_their_declared_fields_and_dispatch_once(intent_type):
    handler = SimpleNamespace(intent_type=intent_type, description="Control",
                              slot_schema={probatio.Optional("name"): str, probatio.Optional("floor"): str})
    tool = llm.IntentTool(f"intent__{intent_type}", handler)
    context = SimpleNamespace(language="en", context=None, device_id=None, assistant="conversation")
    wrapped = SimpleNamespace(tools=[tool], async_call_tool=AsyncMock(return_value={"success": True}))
    api = RAGentAugmentedAPIInstance(SimpleNamespace(data={}), wrapped, "entry", "subentry", context, "agent")

    rendered, = ToolExtractor.tools_from_api(api, [tool.name])
    assert set(rendered.parameters["properties"]) == {"name", "floor"}
    assert rendered.metadata.expected_states == ()
    call = llm.ToolInput(tool_name=tool.name, tool_args={"floor": "Upper"})
    assert asyncio.run(api.async_call_tool(call)) == {"success": True}
    wrapped.async_call_tool.assert_awaited_once_with(call)
    assert call.tool_args == {"floor": "Upper"}
