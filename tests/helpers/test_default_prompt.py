import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from homeassistant.core import HomeAssistant
from jinja2.sandbox import ImmutableSandboxedEnvironment

from custom_components.ha_ragent.src.const import CONF_RULE_PROMPT, CONF_STATE_PROMPT, DEFAULT_RULE_PROMPT, DEFAULT_STATE_PROMPT
from custom_components.ha_ragent.src.homeassistant.ragent import RAGent
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.memory import Memory
from custom_components.ha_ragent.src.translation import RAGentTranslations


def render_state(devices, memories, template=DEFAULT_STATE_PROMPT):
    environment = ImmutableSandboxedEnvironment()
    return environment.from_string(template).render(
        device_list=devices, memory_list=memories,
    )


def test_default_state_prompt_renders_compact_device_and_memory_facts():
    device = Device("sensor.desk", "Desk", "", "", domain=["sensor"])
    device.state = "0"
    device.attributes = {"unit_of_measurement": "°C", "precision": 0}
    memory = Memory("1234", "The desk is in the office.", "2026-10-17")

    rendered = render_state([device], [memory])
    records = [json.loads(line[2:]) for line in rendered.splitlines() if line.startswith("- ")]

    assert records == [
        {"memory_id": "1234", "content": memory.content},
        {
            "name": "sensor.desk", "friendly_name": "Desk", "domain": ["sensor"],
            "state": "0", "unit_of_measurement": "°C",
        },
    ]
    assert "null" not in rendered
    assert "[]" not in rendered
    assert ": " not in rendered


@pytest.mark.parametrize(("language", "turn_boundary"), [
    ("en", "after the latest user message"),
    ("de", "nach der letzten Benutzernachricht"),
])
def test_default_rules_show_single_device_arguments_and_scope_confirmation(language, turn_boundary):
    translations = RAGentTranslations.default(language)
    template = RAGent.build_base_prompt_template(translations, DEFAULT_RULE_PROMPT)
    rules = ImmutableSandboxedEnvironment().from_string(template).render(web_search_enabled=False)

    assert '{"name":"light.desk"}' in rules
    assert turn_boundary in rules
    # Bound the always-present instructions independently of dynamic device context.
    assert len(rules.split()) <= 220


@pytest.mark.parametrize("language", ["en", "de"])
@pytest.mark.parametrize("saved_default", [False, True])
def test_optional_web_prompt_handles_backend_toggles_for_raw_and_saved_defaults(tmp_path, language, saved_default):
    translations = RAGentTranslations.default(language)
    template = RAGent.build_base_prompt_template(translations, DEFAULT_RULE_PROMPT) if saved_default else DEFAULT_RULE_PROMPT
    options = {CONF_RULE_PROMPT: template, CONF_STATE_PROMPT: "Custom state"}

    async def render():
        agent = SimpleNamespace(
            hass=HomeAssistant(str(tmp_path)), entry=SimpleNamespace(translations=translations),
            runtime_options=options, build_base_prompt_template=RAGent.build_base_prompt_template,
        )
        for enabled in (True, False, True):
            result = await RAGent._async_render_prompts(agent, [], [], None, None, web_search_enabled=enabled)
            assert result is not None
            rules, state = result
            assert ("ha_ragent__HassWebSearch" in rules) is enabled
            assert translations.prompt("INSTRUCTION_PROMPT") in rules
            assert rules.count("ha_ragent__HassWebSearch") == int(enabled)
            assert "{{" not in rules and "{%" not in rules
            assert "<web_search_prompt>" not in rules
            assert state == "Custom state"
            assert options[CONF_RULE_PROMPT] == template

    asyncio.run(render())


def test_disabled_web_prompt_is_removed_before_other_prompt_parts_are_substituted(tmp_path):
    builder = Mock(wraps=RAGent.build_base_prompt_template)

    async def render():
        agent = SimpleNamespace(
            hass=HomeAssistant(str(tmp_path)), entry=SimpleNamespace(translations=RAGentTranslations.default("en")),
            runtime_options={
                CONF_RULE_PROMPT: "<persona_prompt>\n<web_search_prompt>",
                CONF_STATE_PROMPT: "State\n<web_search_prompt>",
            },
            build_base_prompt_template=builder,
        )
        result = await RAGent._async_render_prompts(agent, [], [], None, None, web_search_enabled=False)
        assert result is not None
        assert "HassWebSearch" not in "".join(result)

    asyncio.run(render())
    assert builder.call_count == 2
    assert all("<web_search_prompt>" not in call.args[1] for call in builder.call_args_list)
    assert "<persona_prompt>" in builder.call_args_list[0].args[1]


@pytest.mark.parametrize("enabled", [False, True])
def test_custom_prompts_do_not_receive_implicit_web_instructions(tmp_path, enabled):
    async def render():
        agent = SimpleNamespace(
            hass=HomeAssistant(str(tmp_path)), entry=SimpleNamespace(translations=RAGentTranslations.default("en")),
            runtime_options={CONF_RULE_PROMPT: "Custom rules", CONF_STATE_PROMPT: "Custom state"},
            build_base_prompt_template=RAGent.build_base_prompt_template,
        )
        assert await RAGent._async_render_prompts(agent, [], [], None, None, web_search_enabled=enabled) == (
            "Custom rules", "Custom state",
        )

    asyncio.run(render())


def test_prompt_template_supports_custom_field_names():
    device = Device("light.desk", "Desk light", "Office", "")
    memory = Memory("1234", "The desk is in the office.", "2026-10-17")
    template = """{{ device_list[0].to_prompt_dict({'id': 'entity', 'area_name': 'room'}) }}
{{ memory_list[0].to_prompt_dict({'id': 'key', 'content': 'fact'}) }}"""

    records = [json.loads(line) for line in render_state([device], [memory], template).splitlines()]

    assert records == [
        {"entity": "light.desk", "room": "Office"},
        {"key": "1234", "fact": memory.content},
    ]


def test_default_state_prompt_omits_empty_context_sections():
    rendered = render_state([], [])

    assert "<memories_context_prompt>" not in rendered
    assert "<devices_prompt>" not in rendered


def test_default_state_prompt_omits_null_memory_fields_and_unselected_metadata():
    memory = Memory.from_dict({
        "id": "1234", "content": "The desk is in the office.",
        "created_at": None, "retrieval_count": 5,
    })

    rendered = render_state([], [memory])
    records = [json.loads(line[2:]) for line in rendered.splitlines() if line.startswith("- ")]

    assert records == [{"memory_id": "1234", "content": "The desk is in the office."}]
    assert "null" not in rendered
