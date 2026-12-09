from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry, intent, llm

from custom_components.ha_ragent.src.homeassistant.helpers.message_helper import MessageHelper
from custom_components.ha_ragent.src.homeassistant.helpers.tool_helper import ToolHelper

EXCLUSION_FIELDS = ("exclude_areas", "exclude_entities")


def is_native_power_tool(tool: Any) -> bool:
    while isinstance(tool, getattr(llm, "NamespacedTool", ())):
        tool = tool.tool
    return isinstance(tool, getattr(llm, "IntentTool", ())) and tool.intent_type in (
        intent.INTENT_TURN_ON, intent.INTENT_TURN_OFF,
    )


async def async_call_power_tool(
    hass: Any, context: llm.LLMContext, call: llm.ToolInput,
    execute: Callable[[llm.ToolInput], Awaitable[Any]],
) -> Any:
    """Use the native intent for each included entity in the resolved group."""
    args = dict(call.tool_args)
    excluded_areas, excluded_entities = (args.pop(field, []) for field in EXCLUSION_FIELDS)
    for exclusions in (excluded_areas, excluded_entities):
        if not isinstance(exclusions, list) or not all(isinstance(item, str) and item.strip() for item in exclusions):
            raise HomeAssistantError("Exclusions must be lists of area names or exact entity IDs.")

    args = {key: value for key, value in args.items() if not intent.is_blank_slot_value(value)}
    name, area, floor = (args.get(field) for field in ("name", "area", "floor"))
    domain = args.get("domain")
    if not (area or floor or name) or (name == "all" and not (area or floor or domain)):
        raise HomeAssistantError("Supply an exact device name, area, or floor. For the entire home use name='all' and a domain.")
    if not (excluded_areas or excluded_entities):
        if args == call.tool_args:
            return await execute(call)
        return await execute(llm.ToolInput(id=call.id, tool_name=call.tool_name, tool_args=args, external=call.external))

    if name or not (area or floor) or not domain:
        raise HomeAssistantError("Exclusions require an area or floor and domain. Omit name for a group.")
    if args.keys() - {"area", "floor", "domain", "device_class"}:
        raise HomeAssistantError("Use only area, floor, domain, and device_class with exclusions.")

    def values(value: Any) -> list[str] | None:
        if value is None:
            return None
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
            raise HomeAssistantError("Domain and device_class must contain valid names.")
        return values

    if any(value is not None and not isinstance(value, str) for value in (area, floor)):
        raise HomeAssistantError("Area and floor must be registry names.")
    if area and floor and area.strip().casefold() == floor.strip().casefold():
        # A redundant floor name in the area field is harmless. Preserve an
        # actual area constraint when the two registry names happen to match.
        if not any(intent.find_areas(area, area_registry.async_get(hass))):
            area = None
    domains = values(domain)
    classes = values(args.get("device_class"))

    def match(area_name: str | None) -> set[str]:
        result = intent.async_match_targets(hass, intent.MatchTargetsConstraints(
            area_name=area_name, floor_name=floor, domains=domains,
            device_classes=classes, assistant=context.assistant,
        ))
        return {state.entity_id for state in result.states} if result.is_match else set()

    included = match(area)
    excluded = set(excluded_entities)
    if not included or not excluded <= included:
        raise HomeAssistantError("The group or one of its excluded entity IDs did not match exposed devices.")
    for area_name in excluded_areas:
        area_targets = match(area_name) & included
        if not area_targets:
            raise HomeAssistantError(f"Excluded area {area_name!r} did not match the group.")
        excluded.update(area_targets)
    targets = sorted(included - excluded)
    if not targets:
        raise HomeAssistantError("No devices remain after applying the exclusions.")

    # Keep HA's per-entity intent semantics and propagate partial failures.
    async def execute_target(entity_id: str) -> bool:
        try:
            result = ToolHelper.parse_tool_results(await execute(llm.ToolInput(
                tool_name=call.tool_name,
                tool_args={"name": entity_id, "domain": [entity_id.partition(".")[0]]},
                external=call.external,
            )))
        except HomeAssistantError:
            return False
        return MessageHelper.tool_result_succeeded(result) and result.get("response_type") != "error"

    completed = await asyncio.gather(*(execute_target(entity_id) for entity_id in targets))
    return {"success": [entity_id for entity_id, ok in zip(targets, completed) if ok],
            "failed": [entity_id for entity_id, ok in zip(targets, completed) if not ok]}
