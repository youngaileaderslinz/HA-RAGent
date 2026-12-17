"""Keep the prompt snapshot fixed through tools and refresh on the next turn."""

import asyncio
import json
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry

from custom_components.ha_ragent.src.const import (
    CONF_LLM_HASS_API, CONF_MAX_DEVICES_TO_EXTRACT, CONF_MAX_MEMORIES_TO_EXTRACT,
    CONF_MAX_TOOLS_TO_EXTRACT, CONF_MAX_TOOL_CALL_ITERATIONS, CONF_MIN_DEVICES_TO_EXTRACT,
    CONF_PROMPT_LAYOUT, CONF_RETRIEVAL_METHOD, CONF_RULE_PROMPT, CONF_STATE_PROMPT,
    DEFAULT_STATE_PROMPT, PROMPT_LAYOUT_COMBINED, PROMPT_LAYOUT_SPLIT, RETRIEVAL_METHOD_LEXICAL,
)
from custom_components.ha_ragent.src.homeassistant import ragent as module
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.models.retrieval.target_group import TargetGroup
from custom_components.ha_ragent.src.translation import RAGentTranslations


def test_observations_are_evidence_even_when_a_call_reports_partial_failure(monkeypatch):
    monkeypatch.setattr(module, "async_should_expose", lambda hass, domain, name: name != "light.hidden")
    hass = SimpleNamespace(states={key: SimpleNamespace(state=value) for key, value in {
        "light.hidden": "on", "cover.door": "opening", "fan.desk": "unavailable",
    }.items()})
    result = {"success": ["cover.door", "light.hidden"], "failed": ["fan.desk", "light.missing"]}
    assert module.RAGent._reported_states(hass, result) == {"cover.door": "opening", "fan.desk": "unavailable"}
    assert module.RAGent._reported_states(hass, {"success": True}) == {}


def test_observation_failure_does_not_replace_the_tool_result(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("exposure registry unavailable")

    monkeypatch.setattr(module, "async_should_expose", unavailable)
    hass = SimpleNamespace(states={"light.desk": SimpleNamespace(state="on")})
    result = {"success": ["light.desk"]}
    assert module.RAGent._reported_states(hass, result) == {}
    assert result == {"success": ["light.desk"]}


def test_room_readings_require_exposed_current_measurements(monkeypatch):
    devices = [Device(f"sensor.{room}", room, room, "", unit_of_measurement="°C", state="99")
               for room in ("desk", "hidden", "offline", "changed")]
    monkeypatch.setattr(module, "async_should_expose", lambda hass, domain, name: name != "sensor.hidden")
    hass = SimpleNamespace(states={
        device.id: SimpleNamespace(state="unavailable" if device.area_name == "offline" else "21",
                                   attributes={"unit_of_measurement": "%" if device.area_name == "changed" else "°C"})
        for device in devices
    })
    assert module.RAGent._room_readings(hass, devices) == [
        {"area": "desk", "measurement": "desk", "value": "21", "unit": "°C"},
    ]


@pytest.mark.parametrize("layout", [PROMPT_LAYOUT_SPLIT, PROMPT_LAYOUT_COMBINED])
def test_state_snapshot_changes_only_on_the_next_user_request(monkeypatch, tmp_path, retriever_double, layout):
    async def run():
        hass = HomeAssistant(str(tmp_path))
        # This isolated state machine has no registered device metadata.
        monkeypatch.setattr(entity_registry, "async_get", lambda _: SimpleNamespace(async_get=lambda _: None))
        hass.states.async_set("light.desk", "off")
        device = Device("light.desk", "Desk light", "Office", "Ground", domain=["light"])
        other = Device("light.guest_desk", "Desk light", "Guest", "", domain=["light"])
        hass.states.async_set(other.id, "on")
        action = LlmTool("ha_ragent__HassTurnOn", "Turn on a light", parameters={
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })
        retriever_double.async_retrieve_devices.return_value = [device, other]
        retriever_double.async_retrieve_tools.return_value = [action]
        real_retriever = module.ConversationRetriever
        monkeypatch.setattr(module, "ConversationRetriever", lambda *_: retriever_double)
        monkeypatch.setattr(module, "async_should_expose", lambda *_: True)
        requests = []

        async def send(_config, messages, _tools):
            requests.append(deepcopy(messages))
            if len(requests) == 1:
                assert action.name in {tool.name for tool in _tools}
                yield {"function": {"name": action.name, "arguments": {"name": device.id}}}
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
                CONF_MIN_DEVICES_TO_EXTRACT: 1, CONF_MAX_DEVICES_TO_EXTRACT: 2,
                CONF_MAX_MEMORIES_TO_EXTRACT: 0, CONF_MAX_TOOLS_TO_EXTRACT: 1,
                CONF_MAX_TOOL_CALL_ITERATIONS: 1, CONF_PROMPT_LAYOUT: layout,
                CONF_RULE_PROMPT: "Stable rules", CONF_STATE_PROMPT: DEFAULT_STATE_PROMPT,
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

        first = await process("Turn on the office desk light.")
        assert first.response.error_code is None
        assert len(requests) == 2
        render.assert_awaited_once()
        assert requests[1][:len(requests[0])] == requests[0]
        assert requests[1][-1]["content"] == agent.entry.translations.prompt("TOOL_SUMMARY_PROMPT")
        for request in requests:
            snapshot = "\n".join(message["content"] for message in request if message["role"] == "system")
            records = [json.loads(line[2:]) for line in snapshot.splitlines() if line.startswith("- {")]
            assert records == [
                {"name": "light.desk", "label": "Desk light", "area": "Office", "floor": "Ground", "state": "off"},
                {"name": "light.guest_desk", "label": "Desk light", "area": "Guest", "state": "on"},
            ]
        result = next(message["content"] for message in requests[1] if message["role"] == "tool")
        assert result["state"] == "on"
        assert result["observed_states"] == {"light.desk": "on"}

        agent._async_build_continuity_context.return_value = ContinuityContext(
            latest_target_groups=(TargetGroup(entities=(device.id,), tool=action.name),),
        )
        thermostat = Device("climate.office", "Thermostat", "Office", "", domain=["climate"])
        hass.states.async_set(thermostat.id, "heat", {"current_temperature": 19, "temperature": 22})
        retriever_double.async_retrieve_devices.return_value = [device, thermostat]
        second = await process("Is it on now and how warm is the office?")
        assert second.response.error_code is None
        assert len(requests) == 3
        assert render.await_count == 2
        snapshot = "\n".join(message["content"] for message in requests[2] if message["role"] == "system")
        records = [json.loads(line[2:]) for line in snapshot.splitlines() if line.startswith("- {")]
        assert records[0]["name"] == device.id and records[0]["state"] == "on"
        assert records[1] == {
            "name": thermostat.id, "label": "Thermostat", "area": "Office", "state": "heat",
            "current_temperature": 19, "setpoint": 22, "unit": hass.config.units.temperature_unit,
        }
        assert '"state":"off"' not in snapshot
        hint = agent.entry.translations.prompt("SINGLE_ACTION_REFERENCE_PROMPT").format(target=device.id)
        assert hint and hint in snapshot
        assert all(hint not in str(request) for request in requests[:2])
        assert retriever_double.async_retrieve_devices.await_count == 2
        api.async_call_tool.assert_awaited_once()
        assert device.state is None  # The cached retrieval record was never mutated.

        readings = [Device(f"sensor.temp_{i}", "Temperature", room, "", domain=["sensor"])
                    for i, room in enumerate(("Office", "Guest"))]
        for i, sensor in enumerate(readings):
            hass.states.async_set(sensor.id, str(20 + i))
        retriever_double.async_retrieve_devices.return_value = readings
        retriever_double.reading_reference_devices = readings
        third = await process("Wo war es w\u00e4rmer?")
        assert third.response.error_code is None
        snapshot = "\n".join(message["content"] for message in requests[-1] if message["role"] == "system")
        references = agent.entry.translations.prompt("READING_REFERENCES_PROMPT").format(
            targets="sensor.temp_0, sensor.temp_1",
        )
        assert references in snapshot
        assert device.id not in snapshot

        # Exercise Automatic against the real catalog selection and HA state machine.
        monkeypatch.setattr(module, "ConversationRetriever", real_retriever)
        monkeypatch.setattr(module, "async_should_expose", lambda _, domain, name: name != "sensor.hidden")
        agent.runtime_options.update({
            CONF_RETRIEVAL_METHOD: "automatic", CONF_MIN_DEVICES_TO_EXTRACT: 2,
            CONF_MAX_DEVICES_TO_EXTRACT: 4, CONF_MAX_TOOLS_TO_EXTRACT: 0,
        })
        rooms = ["Hidden", "Offline", "Removed", "Hall", "Loft", "Study", "Kitchen", "Attic"]
        sensors = [Device(f"sensor.{room.lower()}", f"{room} Temperature", room, "",
                          domain=["sensor"], unit_of_measurement="C") for room in rooms]
        for sensor in sensors:
            if sensor.id != "sensor.removed":
                hass.states.async_set(sensor.id, "unavailable" if sensor.id == "sensor.offline" else "21",
                                      {"unit_of_measurement": "C"})
        agent.entry.options = {}
        agent.entry.vector_db_backend = SimpleNamespace(
            async_get_lexical_objects=AsyncMock(return_value=sensors),
            async_retrieve_scored_objects=AsyncMock(return_value=[]),
        )
        agent._async_embed_retrieval_text = AsyncMock(return_value=[1.0, 0.0])
        agent._async_build_continuity_context.return_value = ContinuityContext()
        fourth = await process("Temperature in " + ", ".join(rooms))
        assert fourth.response.error_code is None
        snapshot = "\n".join(message["content"] for message in requests[-1] if message["role"] == "system")
        records = [json.loads(line[2:]) for line in snapshot.splitlines() if line.startswith("- {")]
        shown = {record["name"] for record in records}
        assert len(records) == len(shown) == 4
        assert shown < {sensor.id for sensor in sensors[3:]}
        missing = next(sensor for sensor in sensors[3:] if sensor.id not in shown)
        assert agent.entry.translations.prompt("MISSING_AREAS_PROMPT").format(
            areas=missing.area_name.casefold()
        ) in snapshot

        loft = [Device(f"sensor.loft_{i}", "Loft Temperature", "Loft", "",
                       domain=["sensor"], unit_of_measurement="C") for i in range(5)]
        for sensor in loft:
            hass.states.async_set(sensor.id, "21", {"unit_of_measurement": "C"})
        agent.entry.vector_db_backend.async_get_lexical_objects.return_value = loft
        await process("All Loft temperature readings")
        snapshot = "\n".join(message["content"] for message in requests[-1] if message["role"] == "system")
        assert sum(sensor.id in snapshot for sensor in loft) == 4
        assert agent.entry.translations.prompt("MISSING_AREAS_PROMPT").format(areas="loft") in snapshot

        agent.runtime_options[CONF_MAX_DEVICES_TO_EXTRACT] = 2
        agent.entry.vector_db_backend.async_get_lexical_objects.return_value = sensors
        agent.entry.vector_db_backend.async_retrieve_scored_objects.return_value = [
            ScoredResult(sensor, 1 - i * 0.05, i + 1) for i, sensor in enumerate(sensors)
        ]
        for method in ("vector", "lexical"):
            agent.runtime_options[CONF_RETRIEVAL_METHOD] = method
            await process("Hidden and Offline Temperature")
            snapshot = "\n".join(message["content"] for message in requests[-1] if message["role"] == "system")
            records = [json.loads(line[2:]) for line in snapshot.splitlines() if line.startswith("- {")]
            assert len(records) == 2, method
            assert {record["name"] for record in records} <= {sensor.id for sensor in sensors[3:]}

    asyncio.run(run())
