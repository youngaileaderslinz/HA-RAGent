import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.config_entries import ConfigEntryState, SOURCE_RECONFIGURE, SOURCE_USER
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import config_validation as cv

from custom_components.ha_ragent.src.const import (
    BACKEND_LLM_TYPE_OLLAMA,
    BACKEND_LLM_TYPE_OPENAI_COMPATIBLE,
    CONF_ALLOW_QUESTIONS,
    CONF_CONTEXT_LENGTH,
    CONF_EMBEDDING_MODEL,
    CONF_EXCLUDED_TOOLS,
    CONF_LLM_BACKEND_TYPE,
    CONF_LLM_MODEL,
    CONF_MAX_DEVICES_TO_EXTRACT,
    CONF_MIN_DEVICES_TO_EXTRACT,
    CONF_MAX_MEMORIES_TO_EXTRACT,
    CONF_MAX_TOKENS,
    CONF_MAX_TOOL_CALL_ITERATIONS,
    CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS,
    CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
    CONF_RULE_PROMPT,
    CONF_STATE_PROMPT,
    CONF_TEMPERATURE,
)
from custom_components.ha_ragent.src.homeassistant import subentry_flow, ui_schemas
from custom_components.ha_ragent.src.translation import RAGentTranslations


@pytest.mark.parametrize("source,maximum", [
    (SOURCE_USER, None), (SOURCE_RECONFIGURE, None),
    (SOURCE_RECONFIGURE, 4), (SOURCE_RECONFIGURE, 0),
])
@pytest.mark.parametrize("backend", [BACKEND_LLM_TYPE_OLLAMA, BACKEND_LLM_TYPE_OPENAI_COMPATIBLE])
def test_model_parameter_sections_save_flat_settings(monkeypatch, tmp_path, source, maximum, backend):
    existing = {
        CONF_EMBEDDING_MODEL: "embed-model",
        CONF_LLM_MODEL: "chat-model",
        CONF_RULE_PROMPT: "Custom rules",
        CONF_STATE_PROMPT: "Custom state",
        CONF_CONTEXT_LENGTH: 4096,
        CONF_TEMPERATURE: 0.0,
        CONF_ALLOW_QUESTIONS: False,
        CONF_EXCLUDED_TOOLS: ["ExcludedTool"],
    }
    if maximum is not None:
        existing[CONF_MAX_DEVICES_TO_EXTRACT] = maximum
    subentry = SimpleNamespace(data=existing, title="Agent")
    entry = SimpleNamespace(
        state=ConfigEntryState.LOADED,
        data={CONF_LLM_BACKEND_TYPE: backend},
        translations=RAGentTranslations.default("en"),
        embedder_backend=SimpleNamespace(async_get_available_models=AsyncMock(return_value=["embed-model"])),
        llm_backend=SimpleNamespace(async_get_available_models=AsyncMock(return_value=["chat-model"])),
    )
    flow = subentry_flow.RagentSubentryFlowHandler()
    flow.handler = ("entry", "ragent")
    flow.flow_id = "subentry-flow"
    flow.context = {"source": source}
    update = Mock(return_value=True)
    monkeypatch.setattr(flow, "_get_entry", lambda: entry)
    monkeypatch.setattr(flow, "_get_reconfigure_subentry", lambda: subentry)
    monkeypatch.setattr(
        subentry_flow.ToolExtractor, "async_get_embeddable_tool_names",
        AsyncMock(return_value=["ExcludedTool"]),
    )
    monkeypatch.setattr(ui_schemas.llm, "async_get_apis", lambda _: [SimpleNamespace(id="assist", name="Assist")])

    async def run_flow():
        flow.hass = HomeAssistant(str(tmp_path))
        flow.hass.config_entries = SimpleNamespace(async_update_subentry=update)
        monkeypatch.setattr(cv, "_async_get_hass_or_none", lambda: flow.hass)
        if source == SOURCE_USER:
            form = await flow.async_step_user()
            form = await flow.async_step_pick_model(form["data_schema"]({}))
        else:
            form = await flow.async_step_reconfigure()
        assert form["step_id"] == "model_parameters"
        schema = form["data_schema"]
        sections = {str(key): value for key, value in schema.schema.items()}
        assert set(sections) == {"general", "prompts", "generation", "retrieval", "conversation", "memory"}

        # Every displayed field has a label in both supported languages.
        translation_directory = Path(ui_schemas.__file__).parents[2] / "translations"
        for language in ("en", "de"):
            translations = json.loads((translation_directory / f"{language}.json").read_text(encoding="utf-8"))
            labels = translations["config_subentries"]["ragent"]["step"]["model_parameters"]["sections"]
            for name, section in sections.items():
                assert {str(key) for key in section.schema.schema} <= labels[name]["data"].keys()

        values = schema({name: {} for name in sections})
        assert (CONF_CONTEXT_LENGTH in values["generation"]) == (backend == BACKEND_LLM_TYPE_OLLAMA)
        if source == SOURCE_RECONFIGURE:
            assert values["prompts"][CONF_RULE_PROMPT] == "Custom rules"
            assert values["prompts"][CONF_STATE_PROMPT] == "Custom state"
            assert values["generation"][CONF_TEMPERATURE] == 0.0
            assert values["general"][CONF_ALLOW_QUESTIONS] is False
            assert values["retrieval"][CONF_EXCLUDED_TOOLS] == ["ExcludedTool"]
        values["general"][CONF_MAX_TOOL_CALL_ITERATIONS] = 7.0
        values["generation"][CONF_MAX_TOKENS] = 1024.0
        values["conversation"][CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS] = 0.0
        values["conversation"][CONF_REMEMBER_CONVERSATION_TIME_MINUTES] = 0.0
        values["memory"][CONF_MAX_MEMORIES_TO_EXTRACT] = 0.0
        return await flow.async_step_model_parameters(values)

    result = asyncio.run(run_flow())
    if source == SOURCE_USER:
        assert result["type"] == FlowResultType.CREATE_ENTRY
        saved = result["data"]
        update.assert_not_called()
    else:
        assert result["type"] == FlowResultType.ABORT
        assert result["reason"] == "reconfigure_successful"
        update.assert_called_once()
        assert update.call_args.kwargs["entry"] is entry
        assert update.call_args.kwargs["subentry"] is subentry
        saved = update.call_args.kwargs["data"]
        assert saved[CONF_RULE_PROMPT] == "Custom rules"
        assert saved[CONF_EXCLUDED_TOOLS] == ["ExcludedTool"]
        assert saved[CONF_CONTEXT_LENGTH] == 4096

    assert saved[CONF_MIN_DEVICES_TO_EXTRACT] == 2
    assert saved[CONF_MAX_DEVICES_TO_EXTRACT] == (10 if maximum is None else maximum)
    assert saved[CONF_EMBEDDING_MODEL] == "embed-model"
    assert saved[CONF_LLM_MODEL] == "chat-model"
    assert saved[CONF_MAX_TOKENS] == 1024
    assert type(saved[CONF_MAX_TOKENS]) is int
    assert saved[CONF_MAX_TOOL_CALL_ITERATIONS] == 7
    assert type(saved[CONF_MAX_TOOL_CALL_ITERATIONS]) is int
    assert saved[CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS] == 0
    assert saved[CONF_REMEMBER_CONVERSATION_TIME_MINUTES] == 0
    assert saved[CONF_MAX_MEMORIES_TO_EXTRACT] == 0
    assert not {"general", "prompts", "generation", "retrieval", "conversation", "memory"}.intersection(saved)
