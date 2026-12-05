"""Keep the prompt snapshot fixed through tools and refresh on the next turn."""

import asyncio
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry

from custom_components.ha_ragent.src.const import (
    CONF_LLM_HASS_API, CONF_MAX_DEVICES_TO_EXTRACT, CONF_MAX_MEMORIES_TO_EXTRACT,
    CONF_MAX_TOOLS_TO_EXTRACT, CONF_MAX_TOOL_CALL_ITERATIONS, CONF_MIN_DEVICES_TO_EXTRACT,
    CONF_PROMPT_LAYOUT, CONF_RETRIEVAL_METHOD, CONF_RULE_PROMPT, CONF_STATE_PROMPT,
    PROMPT_LAYOUT_COMBINED, PROMPT_LAYOUT_SPLIT, RETRIEVAL_METHOD_LEXICAL,
)
from custom_components.ha_ragent.src.homeassistant import ragent as module
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.translation import RAGentTranslations


@pytest.mark.parametrize("layout", [PROMPT_LAYOUT_SPLIT, PROMPT_LAYOUT_COMBINED])
def test_state_snapshot_changes_only_on_the_next_user_request(monkeypatch, tmp_path, retriever_double, layout):
    async def run():
        hass = HomeAssistant(str(tmp_path))
        # This isolated state machine has no registered device metadata.
        monkeypatch.setattr(entity_registry, "async_get", lambda _: SimpleNamespace(async_get=lambda _: None))
        hass.states.async_set("light.desk", "off")
        device = Device("light.desk", "Desk light", "Office", "Ground", domain=["light"])
        action = LlmTool("ha_ragent__HassTurnOn", "Turn on a light", parameters={
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })
        retriever_double.async_retrieve_devices.return_value = [device]
        retriever_double.async_retrieve_tools.return_value = [action]
        monkeypatch.setattr(module, "ConversationRetriever", lambda *_: retriever_double)
        monkeypatch.setattr(module, "async_should_expose", lambda *_: True)
        requests = []

        async def send(_config, messages, _tools):
            requests.append(deepcopy(messages))
            if len(requests) == 1:
                yield "```homeassistant\n" + json.dumps({
                    "tool": action.name, "arguments": {"name": device.id},
                }) + "\n```"
            else:
                assert hass.states.get(device.id).state == "on"
                yield "The desk light is on."

        async def execute(call):
            assert call.tool_name == action.name
            hass.states.async_set(device.id, "on")
            return {"success": [device.id], "state": "on"}

        api = SimpleNamespace(async_call_tool=AsyncMock(side_effect=execute))
        monkeypatch.setattr(module.llm, "async_get_api", AsyncMock(return_value=api))
        monkeypatch.setattr(module.chat_session, "async_get_chat_session", lambda *_, **__: nullcontext(object()))
        chat_log = SimpleNamespace(content=[])

        def get_chat_log(_hass, _session, user_input):
            chat_log.content.append(module.conversation.UserContent(content=user_input.text))
            return nullcontext(chat_log)

        monkeypatch.setattr(module.conversation, "async_get_chat_log", get_chat_log)
        agent = SimpleNamespace(
            hass=hass, entry_id="entry", subentry_id="agent", subentry=SimpleNamespace(data={}),
            entry=SimpleNamespace(translations=RAGentTranslations.default("en"),
                                  llm_backend=SimpleNamespace(async_send_chat_request=send)),
            runtime_options={
                CONF_LLM_HASS_API: "assist", CONF_RETRIEVAL_METHOD: RETRIEVAL_METHOD_LEXICAL,
                CONF_MIN_DEVICES_TO_EXTRACT: 1, CONF_MAX_DEVICES_TO_EXTRACT: 1,
                CONF_MAX_MEMORIES_TO_EXTRACT: 0, CONF_MAX_TOOLS_TO_EXTRACT: 1,
                CONF_MAX_TOOL_CALL_ITERATIONS: 3, CONF_PROMPT_LAYOUT: layout,
                CONF_RULE_PROMPT: "Stable rules", CONF_STATE_PROMPT: "Snapshot: {{ device_list[0].state }}",
            },
            _get_current_device_location=lambda *_: (None, None),
            _async_build_continuity_context=AsyncMock(return_value=ContinuityContext()),
            _candidate_context_from_devices=module.RAGent._candidate_context_from_devices,
            _exclude_prohibited_scheduled_request_tools=module.RAGent._exclude_prohibited_scheduled_request_tools,
            build_base_prompt_template=module.RAGent.build_base_prompt_template,
        )
        render = AsyncMock(wraps=partial(module.RAGent._async_render_prompts, agent))
        agent._async_render_prompts = render
        agent._async_prompt_model = partial(module.RAGent._async_prompt_model, agent)

        async def process(text):
            return await module.RAGent.async_process(agent, SimpleNamespace(
                text=text, agent_id="agent", conversation_id="same-chat", language="en",
                context=SimpleNamespace(user_id="user"), as_llm_context=lambda _: None,
            ))

        first = await process("Turn on the desk light.")
        assert first.response.error_code is None
        assert len(requests) == 2
        render.assert_awaited_once()
        assert requests[1][:len(requests[0])] == requests[0]
        for request in requests:
            snapshot = "\n".join(message["content"] for message in request if message["role"] == "system")
            assert "Snapshot: off" in snapshot
            assert "Snapshot: on" not in snapshot
        result = next(message["content"] for message in requests[1] if message["role"] == "tool")
        assert result["state"] == "on"

        second = await process("Is it on now?")
        assert second.response.error_code is None
        assert len(requests) == 3
        assert render.await_count == 2
        snapshot = "\n".join(message["content"] for message in requests[2] if message["role"] == "system")
        assert "Snapshot: on" in snapshot
        assert "Snapshot: off" not in snapshot
        assert retriever_double.async_retrieve_devices.await_count == 2
        api.async_call_tool.assert_awaited_once()
        assert device.state is None  # The cached retrieval record was never mutated.

    asyncio.run(run())
