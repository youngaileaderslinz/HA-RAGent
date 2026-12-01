import logging
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
import json
from typing import Any, Dict, List, Tuple

from homeassistant.core import HomeAssistant, JsonObjectType
from homeassistant.helpers.llm import ToolInput
from homeassistant.helpers import area_registry, device_registry, entity_registry, floor_registry, llm
from homeassistant.helpers.entity_registry import RegistryEntry as EntityEntry

from custom_components.ha_ragent.src.const import (
    RAGENT_SEMANTIC_SEARCH_TOOL_NAME,
    TOOL_REGEX_PATTERN,
    RAGENT_SCHEDULE_ACTION_TOOL_NAME,
    RAGENT_TOOL_NAME_ALIASES,
)
from custom_components.ha_ragent.src.models.retrieval.lexical_index import normalize as normalize_lexical_text
from custom_components.ha_ragent.src.models.retrieval.search_contract import normalized
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.embedding.tool_metadata import ToolMetadata

_logger = BaseLogger(__name__)

class ToolHelper:
    def __init__(self, hass: HomeAssistant, tools: list[LlmTool] | None = None) -> None:
        self._hass = hass
        self._tools_by_name = {
            tool.name: tool
            for tool in tools or []
        }
        self._tool_metadata_index = {
            name: tool.metadata
            for name, tool in self._tools_by_name.items()
            if isinstance(tool.metadata, ToolMetadata)
        }


    @staticmethod
    def _remove_null_values(value: Any) -> Any:
        """Remove null values from tool arguments before Home Assistant validation."""
        if isinstance(value, dict):
            return {
                key: ToolHelper._remove_null_values(item)
                for key, item in value.items()
                if item is not None
            }
        if isinstance(value, list):
            return [ToolHelper._remove_null_values(item) for item in value if item is not None]
        return value

    @staticmethod
    def _copy_tool_input(tool_call: ToolInput, tool_name: str, arguments: dict[str, Any]) -> ToolInput:
        """Copy a tool input across Home Assistant and lightweight test models."""
        if hasattr(tool_call, "id"):
            return ToolInput(id=tool_call.id, tool_name=tool_name, tool_args=arguments)
        return ToolInput(tool_name=tool_name, tool_args=arguments)

    def _save_json_load(self, json_string: str) -> dict | None:
        """Safely load a JSON string into a dictionary."""
        if not isinstance(json_string, str):
            return None

        json_string = json_string.strip()

        try:
            return json.loads(json_string)
        except json.JSONDecodeError as e:
            _logger.log_string(logging.DEBUG, f"Failed to parse JSON: {e}")
            return None

    def _tool_string_to_dict(self, tool_string: str) -> dict | None:
        """Convert a tool string to a dictionary."""
        if not isinstance(tool_string, str):
            return None

        tool_string = tool_string.strip()

        tool_json = None
        first_brace = tool_string.find('{')
        last_brace = tool_string.rfind('}')

        if first_brace >= 0 and last_brace > first_brace:
            json_str = tool_string[first_brace:last_brace + 1]
            tool_json = self._save_json_load(json_str)
                
        return tool_json

    def _parse_original_name(self, original_name: str | None, parameters: dict[str, Any]) -> str | None:
        """Parse the original name from parameters."""
        original_name = parameters.get("name", None)

        if "entity_id" in parameters:
            original_name = parameters.pop("entity_id")

        return original_name

    def _parse_domain(
        self,
        original_name: str | None,
        is_domain_aware: bool,
        parameters: dict[str, Any],
    ) -> List[str] | None:
        """Parse the domain from the parameters and set it in the parameters dictionary."""
        domain = parameters.get("domain", None)

        if not is_domain_aware:
            return None

        if domain:
            return domain if isinstance(domain, list) else [domain]

        if original_name and "." in original_name:
            domain = original_name.split(".", 1)[0]
            return [domain]

        return None

    def _parse_friendly_name_and_entity_entry(
        self,
        original_name: str | None,
        domain: List[str] | None,
    ) -> Tuple[str | None, EntityEntry | None]:
        """Parse the friendly name from the parameters and set it in the parameters dictionary."""
        friendly_name = original_name

        if isinstance(original_name, str) and "." not in original_name and domain:
            temp_name = f"{domain[0]}.{original_name}"
        else:
            temp_name = original_name

        state = self._hass.states.get(temp_name)
        if state:
            friendly_name = state.attributes.get("friendly_name", original_name)

        entity_reg = entity_registry.async_get(self._hass) if entity_registry else None
        entity_entry = entity_reg.async_get(temp_name) if entity_reg else None

        aliases = []
        if entity_entry:
            aliases = entity_registry.async_get_entity_aliases(self._hass, entity_entry)

        if aliases:
            friendly_name = aliases[0]

        return friendly_name, entity_entry

    def _parse_area_and_floor(
        self,
        entity_entry: EntityEntry | None,
        original_area: str | None,
        original_floor: str | None,
    ) -> Tuple[str | None, str | None]:
        """Parse area and floor from the parameters and set them in the parameters dictionary."""
        area = None
        floor = None
        area_id = entity_entry.area_id if entity_entry else None

        if not area_id and entity_entry and entity_entry.device_id and device_registry:
            device = device_registry.async_get(self._hass).async_get(entity_entry.device_id)
            area_id = device.area_id if device else None

        if area_id and area_registry:
            area = area_registry.async_get(self._hass).async_get_area(area_id)
            if area and area.floor_id and floor_registry:
                floor = floor_registry.async_get(self._hass).async_get_floor(area.floor_id)

        area_name = original_area if isinstance(original_area, str) and original_area else area.name if area and area.name else None
        floor_name = original_floor if isinstance(original_floor, str) and original_floor else floor.name if floor and floor.name else None
        return (area_name, floor_name)

    def _parse_parameters(self, parameters: dict[str, Any], tool_metadata: ToolMetadata | None) -> None:
        """Parse and normalize tool parameters."""
        if tool_metadata and not any((
            tool_metadata.is_domain_aware,
            tool_metadata.is_area_aware,
            tool_metadata.is_device_class_aware,
        )):
            return
        # Entity lists are explicit service targets and must reach validation intact.
        if "entity_id" in parameters and not isinstance(parameters["entity_id"], str):
            return
        
        is_domain_aware = tool_metadata.is_domain_aware if tool_metadata else False
        is_area_aware = tool_metadata.is_area_aware if tool_metadata else False

        original_name = self._parse_original_name(parameters.get("name"), parameters)
        domain = self._parse_domain(original_name, is_domain_aware, parameters)
        area = parameters.get("area", None)
        floor = parameters.get("floor", None)

        if not isinstance(original_name, str) or ("." not in original_name and not isinstance(domain, list)):
            return

        friendly_name, entity_entry = self._parse_friendly_name_and_entity_entry(original_name, domain)
        area_name, floor_name = self._parse_area_and_floor(entity_entry, area, floor)

        parameters["original_name"] = original_name
        parameters["friendly_name"] = friendly_name

        if is_domain_aware:
            parameters["domain"] = domain

        if is_area_aware:
            if area_name:
                parameters["area"] = area_name
            if floor_name:
                parameters["floor"] = floor_name

    def parse_tool_calls(self, llm_response: str) -> List[ToolInput]:
        """Parse tool calls from LLM response using indexed tool metadata."""
        parsed_calls = []
        
        for match in TOOL_REGEX_PATTERN.finditer(llm_response):
            tool_json = self._tool_string_to_dict(match.group(1))

            if tool_json is None:
                _logger.log_string(logging.DEBUG, f"Failed to parse tool call from LLM response: {match.group(1)}")
                continue

            tool_name = tool_json.get("tool")
            if not tool_name:
                _logger.log_string(logging.DEBUG, f"Tool name missing in tool call: {tool_json}")
                continue

            parameters = tool_json.get("arguments")
            if isinstance(parameters, str):
                parameters = self._save_json_load(parameters)

            if not isinstance(parameters, dict):
                _logger.log_string(logging.DEBUG, f"Empty tool arguments: {tool_json.get('arguments')}")
                continue

            self._parse_parameters(parameters, self._tool_metadata_index.get(tool_name))
            parsed_call = ToolInput(tool_name=tool_name, tool_args=parameters)
            parsed_calls.append(parsed_call)

        return parsed_calls

    @staticmethod
    def tool_call_signature(tool_call: ToolInput) -> str:
        """Return a stable signature for a tool name and its arguments."""
        arguments = tool_call.tool_args
        if ToolHelper.is_semantic_search_tool(tool_call.tool_name):
            arguments = dict(arguments)
            for key in ("search_query", "search_queries"):
                value = arguments.get(key)
                if isinstance(value, str):
                    arguments[key] = normalized(value)
                elif isinstance(value, list):
                    arguments[key] = [normalized(q) if isinstance(q, str) else q for q in value]
            if isinstance(arguments.get("scope"), str):
                arguments["scope"] = normalized(arguments["scope"])
        return json.dumps(
            {
                "tool": tool_call.tool_name,
                "arguments": arguments,
            },
            sort_keys=True
        )

    @staticmethod
    def search_result_signature(result: dict[str, Any]) -> str:
        """Compare search information independently of request and ranking metadata."""
        content = {
            key: value for key, value in result.items()
            if key not in {"search_id", "ignored_filters", "mode"}
        }
        if isinstance(content.get("results"), list):
            results = [
                {key: value for key, value in item.items() if key != "rationale"}
                if isinstance(item, dict) else item
                for item in content["results"]
            ]
            content["results"] = sorted(results, key=lambda item: json.dumps(item, sort_keys=True, default=str))
        return json.dumps(content, sort_keys=True, default=str)

    @staticmethod
    def is_scheduled_action_tool(tool_name: str) -> bool:
        """Return whether a name identifies the scheduled-action tool."""
        base_name = str(tool_name or "").rsplit("__", 1)[-1]
        return base_name in (
            RAGENT_SCHEDULE_ACTION_TOOL_NAME,
            *RAGENT_TOOL_NAME_ALIASES.get(RAGENT_SCHEDULE_ACTION_TOOL_NAME, ()),
        )

    @staticmethod
    def is_semantic_search_tool(tool_name: str) -> bool:
        """Return whether a name identifies the semantic-search tool."""
        return str(tool_name or "").rsplit("__", 1)[-1] == RAGENT_SEMANTIC_SEARCH_TOOL_NAME


    @staticmethod
    def merge_candidates(existing: list[dict[str, object]], discovered: list[dict[str, object]]) -> list[dict[str, object]]:
        """Retain earlier targets while refreshing newly retrieved candidates."""
        merged = {str(item.get("name")): item for item in existing}
        merged.update({str(item.get("name")): item for item in discovered})
        return list(merged.values())


    @staticmethod
    def resolve_exposed_tool_name(tool_name: str, exposed_names: set[str]) -> str | None:
        """Resolve harmless namespace variants without accepting invented tools."""
        requested = str(tool_name or "").casefold()
        requested_suffix = requested.rsplit("__", 1)[-1]
        matches = [
            exposed_name
            for exposed_name in exposed_names
            if exposed_name.casefold() == requested
            or exposed_name.casefold().rsplit("__", 1)[-1] == requested_suffix
        ]
        return matches[0] if len(matches) == 1 else None

    def normalize_exposed_tool_call(
        self,
        tool_call: ToolInput,
        exposed_names: set[str],
    ) -> ToolInput | None:
        """Return a call using an exposed name, or reject an invented name."""
        tool_name = ToolHelper.resolve_exposed_tool_name(tool_call.tool_name, exposed_names)
        if tool_name is None:
            return None
        if tool_name == tool_call.tool_name:
            return tool_call
        arguments = dict(tool_call.tool_args)
        self._parse_parameters(arguments, self._tool_metadata_index.get(tool_name))
        return self._copy_tool_input(tool_call, tool_name, arguments)

    @staticmethod
    def candidate_devices(result: object) -> list[dict[str, object]]:
        """Return candidate devices from a semantic-search result."""
        if not isinstance(result, dict):
            return []
        candidates = result.get("candidate_devices", result.get("devices", []))
        if not isinstance(candidates, list):
            return []
        return [candidate for candidate in candidates if isinstance(candidate, dict)]


    @staticmethod
    def parse_tool_results(tool_result: JsonObjectType) -> Dict[str, Any]:
        """Parse tool results from LLM response."""
        tool_result_type = getattr(llm, "ToolResult", None)
        if tool_result_type is not None and isinstance(tool_result, tool_result_type):
            parsed_result = ToolHelper.parse_tool_results(tool_result.data)
            if tool_result.error:
                return {**parsed_result, "success": False}
            return parsed_result
        if not isinstance(tool_result, dict):
            return {"result": tool_result}

        data = tool_result.get("data", {})
        if not isinstance(data, dict):
            return tool_result
        success = data.get("success", [])
        failed = data.get("failed", [])
        if not isinstance(success, list) or not isinstance(failed, list):
            return tool_result
        parsed_result: Dict[str, Any] = {}
        
        success_ids = [x["id"] for x in success if isinstance(x, dict) and x.get("type") == "entity" and "id" in x]
        if success_ids:
            parsed_result["success"] = success_ids

        failed_ids = [x["id"] for x in failed if isinstance(x, dict) and x.get("type") == "entity" and "id" in x]
        if failed_ids:
            parsed_result["failed"] = failed_ids

        if parsed_result:
            return parsed_result

        if tool_result.get("response_type") == "action_done":
            normalized_result = dict(tool_result)
            normalized_result.setdefault("success", True)
            return normalized_result

        return tool_result

    def to_home_assistant_tool_call(self, tool_call: ToolInput) -> ToolInput:
        """Create the Home Assistant call using the internally indexed tool schema."""
        tool = self._tools_by_name.get(tool_call.tool_name)
        metadata = self._tool_metadata_index.get(tool_call.tool_name)
        args = dict(tool_call.tool_args)
        if metadata and not any((
            metadata.is_domain_aware,
            metadata.is_area_aware,
            metadata.is_device_class_aware,
        )):
            return self._copy_tool_input(tool_call, tool_call.tool_name, args)
        original_name = args.pop("original_name", None)
        friendly_name = args.pop("friendly_name", None)
        # Some integrations (notably scripts) explicitly declare entity_id.
        # That is a service argument, not the Home Assistant intent's friendly
        # target name. Preserve the original entity ID so templates receive a
        # valid target rather than a display label such as "Media Player".
        properties = (tool.parameters or {}).get("properties", {}) if tool else {}
        if isinstance(properties, dict) and "entity_id" in properties and original_name:
            args.pop("name", None)
            args["entity_id"] = original_name
            return ToolHelper._copy_tool_input(tool_call, tool_call.tool_name, args)
        if friendly_name is not None:
            args["name"] = friendly_name
        return ToolHelper._copy_tool_input(tool_call, tool_call.tool_name, args)

    @staticmethod
    def _target_values(value: object) -> set[str]:
        values = value if isinstance(value, (list, tuple, set)) else (value,)
        return {normalized(item) for item in values if isinstance(item, str) and item.strip()}

    @classmethod
    def _matches_target_constraints(cls, args: dict, candidate: dict) -> bool:
        for field in ("area", "floor", "domain", "device_class"):
            requested = cls._target_values(args.get(field))
            candidates = cls._target_values(candidate.get(field))
            if field in ("area", "floor"):
                candidates.update(cls._target_values(candidate.get(f"{field}_aliases")))
            if requested and not requested.intersection(candidates):
                return False
        return True

    @classmethod
    def _mentioned_entity_ids(cls, request_text: str, candidates: list[dict[str, object]]) -> list[str]:
        """Find literal entity IDs, names and aliases mentioned in the request."""
        query = normalize_lexical_text(request_text)
        if not query:
            return []
        query = f" {query} "
        matches = set()
        for candidate in candidates:
            entity_id = candidate.get("name")
            if not isinstance(entity_id, str) or not entity_id:
                continue
            names = {
                normalize_lexical_text(value)
                for field in ("name", "friendly_name", "aliases")
                for value in cls._target_values(candidate.get(field))
            }
            if any(name and f" {name} " in query for name in names):
                matches.add(entity_id)
        return sorted(matches)

    def sanitize_tool_call(
        self,
        tool_call: ToolInput,
        candidates: list[dict[str, object]],
        *,
        request_text: str = "",
    ) -> ToolInput:
        """Build execution arguments using the internally indexed tool name."""
        tool = self._tools_by_name.get(tool_call.tool_name)
        metadata = self._tool_metadata_index.get(tool_call.tool_name)
        args = self._remove_null_values(dict(tool_call.tool_args))
        properties = (tool.parameters or {}).get("properties", {}) if tool else {}
        targets_entity_id = isinstance(properties, dict) and "entity_id" in properties
        is_target_aware = metadata and (
            metadata.is_domain_aware or metadata.is_area_aware or metadata.is_device_class_aware
        )
        if not targets_entity_id and not is_target_aware:
            return self._copy_tool_input(tool_call, tool_call.tool_name, args)
        requested = args.get("entity_id") or args.get("name")
        if not requested and (targets_entity_id or args.get("friendly_name")):
            requested = args.get("original_name")
        if not self._target_values(requested):
            mentioned = self._mentioned_entity_ids(request_text, candidates)
            if mentioned:
                raise ValueError(
                    f"The request mentions specific devices ({', '.join(mentioned)}). "
                    "Use exact entity IDs for the requested targets, or ask for clarification."
                )
            return self._copy_tool_input(tool_call, tool_call.tool_name, args)
        if not isinstance(requested, str):
            return self._copy_tool_input(tool_call, tool_call.tool_name, args)
        requested = normalized(requested)
        exact = [candidate for candidate in candidates if requested in self._target_values(candidate.get("name"))]
        matches = exact or [
            candidate for candidate in candidates
            if requested in self._target_values(candidate.get("friendly_name"))
            or requested in self._target_values(candidate.get("aliases"))
        ]
        matching = [candidate for candidate in matches if self._matches_target_constraints(args, candidate)]
        if len(matching) == 1:
            match = matching[0]
            if targets_entity_id:
                args.pop("name", None)
                if is_target_aware:
                    args.pop("original_name", None)
                    args.pop("friendly_name", None)
                args["entity_id"] = match["name"]
            else:
                args["name"] = match.get("friendly_name") or match["name"]
            if metadata and metadata.is_domain_aware and "domain" not in args:
                domains = match.get("domain") or []
                args["domain"] = list(domains) if isinstance(domains, (list, tuple)) else [domains]
            if metadata and metadata.is_area_aware:
                for key in ("area", "floor"):
                    if key not in args and match.get(key):
                        args[key] = match[key]
            if metadata and metadata.is_device_class_aware and "device_class" not in args:
                if match.get("device_class"):
                    args["device_class"] = match["device_class"]
        elif exact:
            raise ValueError("The requested entity and target constraints do not match")
        return self.to_home_assistant_tool_call(
            self._copy_tool_input(tool_call, tool_call.tool_name, args),
        )

    @staticmethod
    def to_history_tool_call(tool_call: ToolInput) -> ToolInput:
        """Create the history call with the original name restored."""
        args = dict(tool_call.tool_args)
        args.pop("friendly_name", None)
        original_name = args.pop("original_name", None)
        if original_name is not None:
            args["name"] = original_name
        return ToolHelper._copy_tool_input(tool_call, tool_call.tool_name, args)
