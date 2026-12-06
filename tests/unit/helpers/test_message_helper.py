from dataclasses import dataclass
from types import SimpleNamespace

from custom_components.ha_ragent.src.const import TOOL_RESULT_MAX_ITEMS, TOOL_RESULT_MAX_TEXT

from custom_components.ha_ragent.src.homeassistant.helpers.message_helper import (
    MessageHelper,
    conversation,
)

ToolInput = SimpleNamespace

def test_create_tool_failure_message() -> None:
    message = MessageHelper.create_tool_failure_message(
        "agent", "call-1", "HassTurnOn", RuntimeError("failed"),
    )

    assert MessageHelper.tool_result_data(message) == {
        "success": False,
        "tool": "HassTurnOn",
        "error": "failed",
    }


def test_current_home_assistant_tool_result_format(monkeypatch) -> None:
    @dataclass
    class ToolResult:
        data: object
        error: bool = False

    @dataclass
    class ToolResultContent:
        agent_id: str
        tool_call_id: str
        tool_name: str
        result: ToolResult

    monkeypatch.setattr(conversation, "ToolResultContent", ToolResultContent)
    monkeypatch.setattr("custom_components.ha_ragent.src.homeassistant.helpers.message_helper.llm.ToolResult", ToolResult, raising=False)

    search = MessageHelper.create_tool_result_message(
        "agent", "call-1", "ha_ragent__HassSemanticSearch", {"devices": []},
    )
    assert search.result.data["result_type"] == "candidate_search"
    assert MessageHelper.message_to_chat_messages([search])[0]["content"] == search.result.data

    failure = MessageHelper.create_tool_failure_message(
        "agent", "call-2", "HassTurnOn", RuntimeError("failed"),
    )
    assert failure.result.error is True
    assert MessageHelper.tool_result_data(failure)["success"] is False

def test_compact_tool_result_value_labels_semantic_search_candidates(tool_result_content) -> None:
    search = tool_result_content(
        agent_id="agent", tool_call_id="call-1",
        tool_name="ha_ragent__HassSemanticSearch",
        tool_result={"devices": ["large"]},
    )
    other = tool_result_content(
        agent_id="agent", tool_call_id="call-2",
        tool_name="HassTurnOn", tool_result={"success": False},
    )

    compact_search = MessageHelper.compact_tool_result_value(
        search.tool_name, MessageHelper.tool_result_data(search),
    )

    assert compact_search["result_type"] == "candidate_search"
    assert compact_search["candidate_devices"] == ["large"]
    assert "no action has been performed" in compact_search["candidate_notice"]
    assert MessageHelper.compact_tool_result_value(
        other.tool_name, MessageHelper.tool_result_data(other),
    ) == {"success": False}

def test_message_to_chat_messages(tool_result_content) -> None:
    messages = MessageHelper.message_to_chat_messages([
        conversation.SystemContent(content="system"),
        conversation.UserContent(content="user"),
        conversation.AssistantContent(
            agent_id="agent", content="assistant",
            tool_calls=[ToolInput(id="call", tool_name="HassTurnOn", tool_args={"name": "light.x"})],
        ),
        tool_result_content(
            agent_id="agent", tool_call_id="call", tool_name="HassTurnOn",
            tool_result={"success": True},
        ),
    ])

    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["function"]["name"] == "HassTurnOn"
    assert messages[3]["tool_call_id"] == "call"

def test_compact_search_preserves_device_state_and_location() -> None:
    result = MessageHelper.compact_tool_result_value(
        "ha_ragent__HassSemanticSearch",
        {
            "candidate_devices": [{
                "name": "sensor.kitchen_temperature",
                "friendly_name": "Kitchen temperature",
                "state": "21.5",
                "unit_of_measurement": "°C",
                "area": "Kitchen",
                "floor": "Ground floor",
                "domain": ["sensor"],
                "aliases": ["kitchen thermometer"],
            }],
            "error": [],
        },
    )

    candidate = result["candidate_devices"][0]
    assert candidate == {
        "name": "sensor.kitchen_temperature",
        "friendly_name": "Kitchen temperature",
        "state": "21.5",
        "unit_of_measurement": "°C",
        "area": "Kitchen",
        "floor": "Ground floor",
        "domain": ["sensor"],
        "aliases": ["kitchen thermometer"],
    }
    assert "directly" in result["candidate_data_notice"]


def test_compact_search_preserves_zero_tool_fallback_signal() -> None:
    result = MessageHelper.compact_tool_result_value(
        "ha_ragent__HassSemanticSearch",
        {
            "candidate_devices": [{"name": "switch.bathroom_heater"}],
            "candidate_tools": [],
            "tool_search_status": "no_tools_found",
            "fallback_required": True,
            "tool_search_message": "Do not invent a tool name.",
            "error": [],
        },
    )

    assert result["tool_search_status"] == "no_tools_found"
    assert result["fallback_required"] is True
    assert result["tool_search_message"] == "Do not invent a tool name."


def test_compact_search_reports_available_names_without_tool_definitions() -> None:
    result = MessageHelper.compact_tool_result_value(
        "ha_ragent__HassSemanticSearch",
        {
            "candidate_tools": [{
                "name": "HassTurnOn",
                "description": "Turn on a device",
                "action": "on",
                "domains": ["light", "switch"],
                "retrieval_score": 6.25,
                "ranking_signals": {
                    "semantic_similarity": 0.8,
                    "action_intent": 1.0,
                    "domain": 0.35,
                },
                "parameters": {"omitted": True},
            }],
            "available_tools": ["HassTurnOn"],
            "tool_search_confidence": "high",
            "error": [],
        },
    )

    assert result["available_tools"] == ["HassTurnOn"]
    assert "candidate_tools" not in result
    assert result["tool_search_confidence"] == "high"
    assert MessageHelper.compact_tool_result_value("ha_ragent__HassSemanticSearch", result) == result


def test_compact_search_does_not_mark_unexposed_candidates_as_available() -> None:
    result = MessageHelper.compact_tool_result_value(
        "ha_ragent__HassSemanticSearch", {"candidate_tools": [{"name": "UnexposedAction"}]},
    )
    assert result["available_tools"] == []
    assert "candidate_tools" not in result


def test_compact_lookup_is_not_a_device_action_confirmation() -> None:
    result = MessageHelper.compact_tool_result_value(
        "ha_ragent__HassSemanticSearch", {
            "status": "ok", "results": [{"type": "device", "entity_id": "switch.desk", "summary": "switch; off"}],
        },
    )
    assert result["status"] == "ok"
    assert result["action_performed"] is False
    assert result["results"][0]["entity_id"] == "switch.desk"
    assert MessageHelper.compact_tool_result_value("ha_ragent__HassSemanticSearch", result) == result


def test_compact_search_preserves_explicit_failure_status() -> None:
    result = MessageHelper.compact_tool_result_value(
        "ha_ragent__HassSemanticSearch", {"success": False, "error": []},
    )
    assert result["success"] is False
    assert not MessageHelper.tool_result_succeeded(result)


def test_long_success_result_is_bounded() -> None:
    result = MessageHelper.compact_tool_result_value(
        "HassTurnOn",
        {"success": [f"light.room_{index}" for index in range(30)]},
    )

    assert len(result["success"]) == TOOL_RESULT_MAX_ITEMS


def test_tool_result_success_rejects_failed_and_error_results() -> None:
    assert MessageHelper.tool_result_succeeded({"success": ["light.kitchen"]})
    assert MessageHelper.tool_result_succeeded({"devices": [], "error": []})
    assert not MessageHelper.tool_result_succeeded({"success": False})
    assert not MessageHelper.tool_result_succeeded({"success": []})
    assert not MessageHelper.tool_result_succeeded({"failed": ["light.kitchen"]})
    assert not MessageHelper.tool_result_succeeded({"error": "unavailable"})


def test_custom_result_status_does_not_hide_payload_or_recovery_details():
    results = [
        {"success": True, "temperature": 21, "unit": "C"},
        {"success": True, "memory_id": "abc", "content": "Thermostat target is 21 C"},
        {"success": True, "minutes": 10, "execute_at": "2026-09-05T12:10:00"},
        {"success": False, "error": "invalid profile", "valid_profiles": ["quiet", "boost"]},
    ]
    for result in results:
        compact = MessageHelper.compact_tool_result_value("VendorTool", result)
        assert compact == result
        assert MessageHelper.compact_tool_result_value("VendorTool", compact) == compact


def test_custom_nested_result_is_bounded_and_keeps_status():
    result = {
        "rows": [{"text": "x" * 10000} for _ in range(100)],
        "details": {str(index): "x" * 10000 for index in range(100)},
        "deep": {"a": {"b": {"c": {"d": {"e": 1}}}}},
        "success": True,
    }
    compact = MessageHelper.compact_tool_result_value("VendorTool", result)
    assert compact["success"] is True
    assert len(compact["rows"]) == TOOL_RESULT_MAX_ITEMS
    assert len(compact["rows"][0]["text"]) == TOOL_RESULT_MAX_TEXT
    assert len(compact["details"]) == TOOL_RESULT_MAX_ITEMS
    assert compact["deep"]["a"]["b"]["c"]["d"] == "[truncated]"
