from __future__ import annotations
import asyncio
import logging

from custom_components.ha_ragent.src.homeassistant.helpers.tool_ranker import ToolRanker
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
import json
from typing import Any

import probatio

from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry, entity_registry, floor_registry, llm
from custom_components.ha_ragent.src.homeassistant.tools.base_tool import RAGentTool

from custom_components.ha_ragent.src.const import (
    CONF_MIN_DEVICES_TO_EXTRACT,
    CONF_MAX_DEVICES_TO_EXTRACT,
    CONF_MIN_TOOLS_TO_EXTRACT,
    CONF_MAX_TOOLS_TO_EXTRACT,
    DOMAIN,
    RAGENT_MAX_SEARCH_QUERY_CHARS,
    RAGENT_MAX_SEARCH_QUERIES,
    RAGENT_SEMANTIC_SEARCH_TOOL_NAME,
    RETRIEVAL_METHOD_AUTOMATIC,
    RETRIEVAL_METHOD_LEXICAL,
)
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.device_embedding import DeviceEmbedding
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.homeassistant.helpers.source_ranker import SourceRanker
from custom_components.ha_ragent.src.homeassistant.helpers.source_retriever import SourceRetriever
from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.homeassistant.helpers.device_ranker import DeviceRanker
from custom_components.ha_ragent.src.models.retrieval.query_embedding import QueryEmbedding
from custom_components.ha_ragent.src.models.retrieval.search_contract import SearchFilters, normalized, opaque_id
from custom_components.ha_ragent.src.translation import RAGentTranslations
from custom_components.ha_ragent.src.utils import get_setting_value

_logger = BaseLogger(__name__)


class RAGentSemanticSearchTool(RAGentTool):
    name = RAGENT_SEMANTIC_SEARCH_TOOL_NAME
    parameters = probatio.Schema(
        {
            probatio.Optional("operation", description="Default: search."): probatio.In(["search", "detail"]),
            probatio.Optional("result_id", description="Current result ID for detail."): str,
            probatio.Optional("filters", description=(
                "AND constraints; include only fields requested by the user. "
                "Put device names in search_queries, not in filters. There is no name filter."
            )): {
                probatio.Optional("area"): str,
                probatio.Optional("floor"): str,
                probatio.Optional("domain", description=(
                    "Exact Home Assistant entity domains. If inferred and no_matches, retry with the "
                    "same location and a device-name query without domain."
                )): probatio.Any(str, [str]),
                probatio.Optional("integration"): str,
                probatio.Optional("entity_type", description="Entity domain."): str,
                probatio.Optional("device_type", description="Device class."): str,
                probatio.Optional("state"): probatio.Any(str, {
                    probatio.Required("operator"): probatio.In(["eq", "ne", "gt", "gte", "lt", "lte"]),
                    probatio.Required("value"): probatio.Any(str, int, float),
                }),
            },
            probatio.Optional("search_queries", description=(
                "Only missing device names or tool capabilities, at most four per call. "
                "For scope=tools, use one query per action. "
                "Split longer lists across calls. Retry unreturned_queries in smaller batches. "
                "Capabilities align by position."
            )
            ): probatio.All([str], probatio.Length(min=1, max=RAGENT_MAX_SEARCH_QUERIES)),
            probatio.Optional("capabilities", description=(
                "One action and/or domain hint per query in order. Use {} for no hint. Without search_queries, one context hint."
            )
            ): probatio.All(
                [{
                    probatio.Optional("action", description="Stable canonical action ID."): str,
                    probatio.Optional("domain", description="HA domain(s)."): probatio.Any(str, [str]),
                }],
                probatio.Length(min=1, max=RAGENT_MAX_SEARCH_QUERIES),
            ),
            probatio.Optional("scope", default="devices", description="devices (default) or tools.",
            ): probatio.In(["devices", "tools"]),
        }
    )

    def __init__(self, hass: HomeAssistant, entry_id: str, subentry_id: str, language: str | None = None) -> None:
        self.hass = hass
        self.entry_id = entry_id
        self.subentry_id = subentry_id
        self.translations = RAGentTranslations(language or "en")
        self.description = self.translations.tool(RAGENT_SEMANTIC_SEARCH_TOOL_NAME)
        self._latest_request = ""
        self._current_floor = ""
        self._contextual_query = ""
        self._candidate_context: list[dict[str, object]] = []
        self._requested_capabilities: list[dict[str, object]] = []
        self.reset_turn()

    async def async_call(
        self, hass: HomeAssistant, tool_input: llm.ToolInput, llm_context: llm.LLMContext,
    ) -> llm.ToolResult | dict[str, object]:
        """Repair search input and distinguish invalid arguments from no matches."""
        arguments = tool_input.tool_args
        try:
            arguments = self._repair_arguments(tool_input.tool_args)
            repaired_input = llm.ToolInput(
                tool_name=tool_input.tool_name, tool_args=arguments,
                id=tool_input.id, external=tool_input.external,
            )
            return await super().async_call(hass, repaired_input, llm_context)
        except (probatio.Invalid, ValueError) as error:
            batch_hint = ""
            queries = arguments.get("search_queries") if isinstance(arguments, dict) else None
            if isinstance(queries, list) and RAGENT_MAX_SEARCH_QUERIES < len(queries) <= 2 * RAGENT_MAX_SEARCH_QUERIES:
                # Show executable corrections, without executing extra searches
                # or silently dropping requested targets or their constraints.
                calls = []
                try:
                    for start in range(0, len(queries), RAGENT_MAX_SEARCH_QUERIES):
                        call = {**arguments, "search_queries": queries[start:start + RAGENT_MAX_SEARCH_QUERIES]}
                        if "capabilities" in arguments:
                            call["capabilities"] = arguments["capabilities"][start:start + RAGENT_MAX_SEARCH_QUERIES]
                        self.parameters(call)
                        calls.append(call)
                except (probatio.Invalid, TypeError, ValueError):
                    calls = []
                if calls:
                    examples = json.dumps(calls, ensure_ascii=False, separators=(",", ":"))
                    if len(examples) <= RAGENT_MAX_SEARCH_QUERY_CHARS:
                        batch_hint = " Send these as separate calls: " + examples
            data = {
                "status": "validation_error",
                "error": (
                    f"Invalid search arguments: {error}. "
                    "scope is devices (default) or tools. Put area/floor strings and domain strings/lists "
                    "inside filters. Use operation, not action; omit operation for search. "
                    "search_queries belongs at the top level, with at most four entries per call. "
                    "Correct the arguments and retry. This is not a no_matches result." + batch_hint
                ),
            }
            return self._tool_result(data)

    @staticmethod
    def _repair_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
        """Repair misplaced search fields without guessing or discarding constraints."""
        repaired = dict(arguments)
        if repaired.get("action") in ("search", "detail"):
            action = repaired.pop("action")
            if "operation" in repaired and repaired["operation"] != action:
                raise ValueError("Conflicting action and operation")
            repaired["operation"] = action
        filters = repaired.get("filters", {})
        if not isinstance(filters, dict):
            return repaired
        filters = dict(filters)
        for field in ("scope", "search_queries", "search_query", "capabilities"):
            if field in filters:
                value = filters.pop(field)
                if field in repaired and repaired[field] != value:
                    raise ValueError(f"Conflicting {field} values")
                repaired[field] = value
        for field in SearchFilters.FIELDS:
            if field in repaired:
                value = repaired.pop(field)
                if field in filters and filters[field] != value:
                    raise ValueError(f"Conflicting {field} filters")
                filters[field] = value
        if filters or "filters" in repaired:
            repaired["filters"] = filters
        return repaired

    def reset_turn(self) -> None:
        """Invalidate cached searches and detail access at a turn/scope boundary."""
        self._searches: dict[str, dict] = {}
        self._results: dict[str, dict] = {}
        self._details: dict[str, str] = {}
        self._requested_capabilities = []

    def invalidate_results(self) -> None:
        """Allow fresh searches after actions while retaining scoped result IDs."""
        self._searches.clear()
        self._details.clear()

    @staticmethod
    def _clean(value: object) -> str:
        return " ".join(str(value or "").split())

    @classmethod
    def _candidate_summary(cls, candidate: dict[str, object]) -> str:
        """Return compact searchable text for a current device candidate."""
        domains = candidate.get("domain") or []
        if isinstance(domains, str):
            domains = [domains]
        values = (
            candidate.get("name"),
            candidate.get("friendly_name"),
            candidate.get("area"),
            candidate.get("floor"),
            *domains,
            candidate.get("device_class"),
            candidate.get("state"),
            candidate.get("unit_of_measurement"),
        )
        return " | ".join(cls._clean(value) for value in values if cls._clean(value))

    @classmethod
    def _build_search_query(
        cls,
        latest_request: str = "",
        area: str = "",
        floor: str = "",
        candidates: list[dict[str, object]] | None = None,
    ) -> str:
        """Build a bounded fallback query from user requests and trusted location."""
        sections: list[str] = []
        latest = cls._clean(latest_request)
        if latest:
            sections.append(latest)

        current_area = cls._clean(area)
        current_floor = cls._clean(floor)
        if current_area:
            sections.append(current_area)
        if current_floor:
            sections.append(current_floor)

        for candidate in candidates or []:
            summary = cls._candidate_summary(candidate)
            if summary:
                sections.append(summary)

        return "\n".join(sections)[:RAGENT_MAX_SEARCH_QUERY_CHARS].strip()

    def set_search_context(
        self,
        *,
        latest_request: str = "",
        area: str = "",
        floor: str = "",
        candidates: list[dict[str, object]] | None = None,
    ) -> None:
        """Bind trusted context for the current conversation turn."""
        self.reset_turn()
        self._latest_request = self._clean(latest_request)
        self._current_floor = self._clean(floor)
        self._contextual_query = self._build_search_query(
            latest_request=latest_request,
            area=area,
            floor=floor,
            candidates=candidates,
        )
        self._candidate_context = list(candidates or [])
        _logger.log_payload(
            "search.context_set", 
            entry_id=getattr(self, "entry_id", ""),
            subentry_id=getattr(self, "subentry_id", ""), 
            latest_request=self._latest_request,
            contextual_query=self._contextual_query,
            candidate_context=self._candidate_context,
        )

    @property
    def requested_capabilities(self) -> list[dict[str, object]]:
        """Return structured operations supplied during the latest search."""
        return list(self._requested_capabilities)

    def refresh_candidates(self, candidates: list[dict[str, object]]) -> None:
        """Replace candidate context after a corrective search."""
        self._candidate_context = list(candidates)
        _logger.log_payload(
            "search.context_refreshed", 
            candidates=candidates,
            candidate_context=self._candidate_context,
        )
    @staticmethod
    def _get_effective_ranges(entry: Any, subentry: Any) -> tuple[int, int, int, int]:
        """Return normalized minimum and maximum exposure limits."""
        entry_options = getattr(entry, "options", {}) or {}
        subentry_data = getattr(subentry, "data", {}) or {}
        runtime_options = {**entry_options, **subentry_data}
        requested_min_devices = max(0, int(get_setting_value(CONF_MIN_DEVICES_TO_EXTRACT, runtime_options)))
        requested_min_tools = max(0, int(get_setting_value(CONF_MIN_TOOLS_TO_EXTRACT, runtime_options)))
        max_devices = max(0, int(get_setting_value(CONF_MAX_DEVICES_TO_EXTRACT, runtime_options)))
        max_tools = max(0, int(get_setting_value(CONF_MAX_TOOLS_TO_EXTRACT, runtime_options)))
        if max_devices:
            requested_min_devices = min(requested_min_devices, max_devices)
        if max_tools:
            requested_min_tools = min(requested_min_tools, max_tools)
        return (
            requested_min_devices,
            max_devices,
            requested_min_tools,
            max_tools,
        )

    def _model_search_queries(self, tool_input: llm.ToolInput) -> list[str]:
        """Return the distinct focused search intents supplied by the model."""
        raw_queries = tool_input.tool_args.get("search_queries")
        if raw_queries is None:
            raw_queries = [tool_input.tool_args.get("search_query")]
        elif isinstance(raw_queries, str):
            raw_queries = [raw_queries]

        queries: list[str] = []
        seen: set[str] = set()
        for raw_query in raw_queries if isinstance(raw_queries, list) else []:
            query = self._clean(raw_query)
            normalized = query.casefold()
            if query and normalized not in seen:
                queries.append(query)
                seen.add(normalized)
        return queries

    async def _validate_queries(self, tool_input: llm.ToolInput) -> list[str]:
        """Use model search intents; fall back to turn context when absent."""
        queries = self._model_search_queries(tool_input)
        if queries:
            return [query[:RAGENT_MAX_SEARCH_QUERY_CHARS] for query in queries]
        return [self._contextual_query] if self._contextual_query else []

    @staticmethod
    def _merge_query_candidates(
        candidate_batches: list[list[dict[str, object]]],
        limit: int,
    ) -> list[dict[str, object]]:
        """Take each query's next unseen candidate in turn within the limit."""
        merged: list[dict[str, object]] = []
        seen_names: set[str] = set()
        batches = [iter(candidates) for candidates in candidate_batches]
        while len(merged) < limit:
            added = False
            for candidates in batches:
                for candidate in candidates:
                    name = str(candidate["name"])
                    if name in seen_names:
                        continue
                    merged.append(candidate)
                    seen_names.add(name)
                    added = True
                    break
                if len(merged) >= limit:
                    break
            if not added:
                break
        return merged

    def _iter_searchable_entries(self):
        """Yield only the active entry and subentry."""
        domain_data = self.hass.data.get(DOMAIN, {})
        entry = domain_data.get(self.entry_id)
        if not entry or not hasattr(entry, "subentries") or not hasattr(entry, "embedder_backend"):
            return
        subentry = entry.subentries.get(self.subentry_id)
        if not subentry or get_setting_value(CONF_LLM_HASS_API, subentry.data) == "none":
            return
        limits = self._get_effective_ranges(entry, subentry)
        yield entry, self.subentry_id, subentry, *limits

    async def _embed_query_for_subentry(self, entry: Any, subentry: Any, query: str) -> list[float]:
        """Embed a search query for a specific subentry."""
        try:
            return await entry.embedder_backend.async_embed_text(dict(subentry.data), query) or []
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Search embedding failed: {err}")
            return []

    def _shared_query_embedding(
        self,
        cache: dict[tuple[object, str, str], QueryEmbedding],
        entry: Any,
        subentry: Any,
        query: str,
    ) -> QueryEmbedding:
        """Reuse an identical configured embedding request within this turn."""
        configuration = json.dumps(getattr(subentry, "data", {}) or {}, sort_keys=True, default=str)
        key = (id(getattr(entry, "embedder_backend", None)), configuration, query)
        if key not in cache:
            cache[key] = QueryEmbedding(
                lambda: self._embed_query_for_subentry(entry, subentry, query)
            )
        return cache[key]

    def _batched_query_embeddings(
        self, entry: Any, subentry: Any, queries: list[str],
    ) -> dict[str, QueryEmbedding]:
        """Share one lazy embedding request across distinct unresolved queries."""
        texts = list(dict.fromkeys(queries))
        embed_batch = getattr(entry.embedder_backend, "async_embed_texts", None)
        if len(texts) < 2 or not callable(embed_batch):
            return {}
        config = dict(subentry.data)
        task: asyncio.Task[dict[str, list[float]]] | None = None

        async def batch() -> dict[str, list[float]]:
            try:
                vectors = await embed_batch(config, texts)
                return dict(zip(texts, vectors, strict=True))
            except Exception as error:
                _logger.log_string(logging.WARNING, f"Search embedding batch failed: {error}")
                return {}

        async def embed(query: str) -> list[float]:
            nonlocal task
            if task is None:
                task = asyncio.create_task(batch())
            vectors = await task
            return vectors.get(query) or await self._embed_query_for_subentry(entry, subentry, query)

        return {query: QueryEmbedding(lambda query=query: embed(query)) for query in texts}

    def _device_search_query(
        self, model_search_query: str, fallback_query: str,
    ) -> str:
        """Search the requested target, using context only as a fallback."""
        return (model_search_query or fallback_query)[:RAGENT_MAX_SEARCH_QUERY_CHARS]

    def _tool_search_query(
        self,
        model_search_query: str,
        devices: list[Device | dict[str, object]],
        requested_capability: object = None,
        fallback_query: str = "",
    ) -> str:
        """Search the requested operation with any declared capability."""
        return ToolRanker.build_tool_search_query(
            model_search_query or fallback_query,
            "",
            devices,
            requested_capability,
        )[:RAGENT_MAX_SEARCH_QUERY_CHARS]

    def _device_candidate(self, device: Device) -> dict[str, object]:
        """Return enough current device data to answer without another search."""
        state = self.hass.states.get(device.id)
        return {
            "name": device.id,
            "friendly_name": device.friendly_name,
            "area": device.area_name,
            "floor": device.floor_name,
            "area_aliases": device.area_aliases or [],
            "floor_aliases": device.floor_aliases or [],
            "domain": device.domain,
            "device_class": device.device_class,
            "aliases": device.aliases or [],
            "device_labels": device.device_labels or [],
            "services": device.services or [],
            "state": state.state if state else None,
            "attributes": Device.clean_attributes(device.domain, state.attributes) if state else {},
            "unit_of_measurement": (
                state.attributes.get("unit_of_measurement")
                if state
                else device.unit_of_measurement
            ),
        }

    def _result_id(self, kind: str, identity: str) -> str:
        return opaque_id(self.entry_id, self.subentry_id, kind, identity)

    def _resolve_location_filters(self, raw: object) -> tuple[SearchFilters, dict[str, str]]:
        """Resolve registry locations and report omitted discovery constraints."""
        if not isinstance(raw, dict):
            raise ValueError("filters must be an object")
        values = dict(raw)
        ignored: dict[str, str] = {}
        floors = None
        for field in ("floor", "area"):
            value = values.get(field)
            if not isinstance(value, str):
                continue
            if len(value) > 256:
                raise ValueError(f"{field} must be at most 256 characters")
            if field == "area":
                entries = area_registry.async_get(self.hass).async_list_areas()
                id_field = "id"
            else:
                floors = floor_registry.async_get(self.hass).async_list_floors()
                entries = floors
                id_field = "floor_id"
            key = normalized(value)
            exact = []
            aliases = []
            for entry in entries:
                if key in {normalized(entry.name), normalized(getattr(entry, id_field))}:
                    exact.append(entry)
                elif key in {normalized(alias) for alias in entry.aliases}:
                    aliases.append(entry)
            matches = exact or aliases
            short_name = SourceRanker.normalize(value)
            if field == "area" and not matches and short_name:
                if floors is None:
                    floors = floor_registry.async_get(self.hass).async_list_floors()
                floor_names = {floor.floor_id: floor.name for floor in floors}
                requested_floor = values.get("floor")
                preferred_floor = normalized(
                    requested_floor if isinstance(requested_floor, str) else self._current_floor
                )
                on_floor = []
                for entry in entries:
                    floor_name = floor_names.get(getattr(entry, "floor_id", None), "")
                    if SourceRanker.short_area_name(entry.name, floor_name) == short_name:
                        matches.append(entry)
                        if normalized(floor_name) == preferred_floor:
                            on_floor.append(entry)
                if len(matches) > 1:
                    if len(on_floor) == 1:
                        matches = on_floor
                    else:
                        names = ", ".join(sorted(entry.name for entry in matches))
                        raise ValueError(f"Multiple areas match {value!r}. Use an exact area name ({names}).")
            if len(matches) == 1:
                values[field] = matches[0].name
            else:
                ignored[field] = values.pop(field)
        return SearchFilters.parse(values), ignored

    def result_context(self, result: dict) -> tuple[list[dict], list[str]]:
        """Resolve search results to device context and callable tool names."""
        if result.get("status") not in ("ok", "same_as"):
            return [], []
        if "detail" in result:
            record = self._results.get(result["detail"].get("id"))
            if not record:
                return [], []
            if record["type"] == "device":
                return ([record["data"]], []) if self._device_is_exposed(record["data"]["name"]) else ([], [])
            return [], [record["data"]["name"]]
        devices = [self._results[result_id]["data"] for result_id in self.history_candidate_entities(result)]
        tool_names = []
        candidates = result.get("results", [])
        if not isinstance(candidates, list):
            return devices, tool_names
        for item in candidates:
            result_id = item.get("id") if isinstance(item, dict) else None
            if not isinstance(result_id, str):
                continue
            record = self._results.get(result_id)
            if record and record["type"] == "tool":
                name = record["data"]["name"]
                if result_id == self._result_id("tool", name):
                    tool_names.append(name)
        return devices, tool_names

    def history_candidate_entities(self, result: dict) -> dict[str, str]:
        """Resolve compact references to canonical device IDs for internal history."""
        if result.get("status") not in ("ok", "same_as"):
            return {}
        candidates = result.get("results", [])
        if not isinstance(candidates, list):
            return {}
        result_ids = [candidate.get("id") for candidate in candidates if isinstance(candidate, dict)]
        references = result.get("result_ids", [])
        if isinstance(references, list):
            result_ids.extend(references)
        return {result_id: record["data"]["name"] for result_id in result_ids
                if isinstance(result_id, str) and (record := self._results.get(result_id))
                and record["type"] == "device"
                and self._device_is_exposed(record["data"]["name"])
                and result_id == self._result_id("device", record["data"]["name"])}

    def _device_is_exposed(self, entity_id: str) -> bool:
        return async_should_expose(self.hass, "conversation", entity_id)

    def _device_filter(self, filters: SearchFilters, device: Device) -> bool:
        if not self._device_is_exposed(device.id):
            return False
        data = {
            "area": device.area_name, "floor": device.floor_name, "domain": device.domain,
            "entity_type": device.id.partition(".")[0], "device_type": device.device_class,
        }
        if "state" in filters.values:
            state = self.hass.states.get(device.id)
            data["state"] = state.state if state else None
        if "integration" in filters.values:
            entry = entity_registry.async_get(self.hass).async_get(device.id)
            data["integration"] = entry.platform if entry else None
        return filters.matches(data)

    def _exact_device_batches(
        self, queries: list[str], catalog: list[Device], filters: SearchFilters,
    ) -> list[list[Device] | None]:
        """Resolve each exact query. Use None for names that still need ranking."""
        batches = []
        for query in queries:
            name = normalized(query)
            matches = [device for device in catalog if DeviceRanker.matches_exact_name(name, device)]
            entity = next((device for device in matches if normalized(device.id) == name), None)
            if entity is not None:
                matches = [entity]
            allowed = [device for device in matches if self._device_filter(filters, device)]
            batches.append(allowed if matches and len(allowed) <= 1 else None)
        return batches

    async def _async_search_device_batches(
        self, retriever: ConversationRetriever, queries: list[str], filters: SearchFilters,
        minimum: int, maximum: int, mode: str, options: dict, failures: list[str],
    ) -> list[list[Device]]:
        """Combine local matches and ranked candidates within the configured range."""
        cache = {}
        predicate = (lambda device: self._device_filter(filters, device)) if filters.values else None

        exact: list[list[Device] | None] = [None] * len(queries)
        if mode == RETRIEVAL_METHOD_AUTOMATIC and len(queries) > 1:
            catalog = await SourceRetriever.async_retrieve_catalog(
                retriever.entry.vector_db_backend, DeviceEmbedding, options, f"devices_{retriever.subentry_id}",
            )
            exact = self._exact_device_batches(queries, catalog, filters)

        batched = {}
        if mode != RETRIEVAL_METHOD_LEXICAL:
            unresolved = [query for query, matches in zip(queries, exact) if matches is None]
            batched = self._batched_query_embeddings(retriever.entry, retriever.subentry, unresolved)

        async def rank(query: str) -> tuple[list[Device], list[str]]:
            embedding = batched.get(query) or self._shared_query_embedding(
                cache, retriever.entry, retriever.subentry, query,
            )
            query_failures: list[str] = []
            ranked = await retriever.async_retrieve_search_devices(
                embedding, query, minimum=minimum, maximum=maximum, retrieval_method=mode,
                predicate=predicate, failures=query_failures,
            )
            return [device for device in ranked if self._device_is_exposed(device.id)], query_failures

        async with asyncio.TaskGroup() as group:
            ranks = {
                index: group.create_task(rank(query))
                for index, (query, matches) in enumerate(zip(queries, exact)) if matches is None
            }
        batches: list[list[Device]] = []
        for index, matches in enumerate(exact):
            if matches is not None:
                batches.append(matches)
                continue
            ranked, query_failures = ranks[index].result()
            if query_failures:
                failures.extend(query_failures)
                return []
            batches.append(ranked)

        # A mixed batch can meet the minimum with its unresolved queries alone.
        # Expand already resolved names only when the combined result needs more candidates.
        found = {device.id for batch in batches for device in batch}
        for index, (query, matches) in enumerate(zip(queries, exact)):
            if len(found) >= minimum:
                break
            if not matches:
                continue
            ranked, query_failures = await rank(query)
            if query_failures:
                failures.extend(query_failures)
                return []
            extra = [device for device in ranked if device.id not in found][:minimum - len(found)]
            batches[index] = [*matches, *extra]
            found.update(device.id for device in extra)
        return batches

    @staticmethod
    def _tool_filter(filters: SearchFilters, tool: LlmTool, devices: list[Device]) -> bool:
        values = dict(filters.values)
        domains = tool.canonical_supported_domains
        # Location, live state and entity integration constrain targets, then
        # tool applicability; a tool itself has no room or live entity state.
        target_fields = {"area", "floor", "state", "integration", "device_type"}
        if target_fields & values.keys():
            if not devices:
                return False
            if domains and not any(set(d.domain or ()) & set(domains) for d in devices):
                return False
            for field in target_fields:
                values.pop(field, None)
        return SearchFilters(values).matches({"domain": domains, "entity_type": domains})

    def _compact_result(
        self, kind: str, data: dict, filters: SearchFilters, *,
        name_match: bool, capability_match: bool,
    ) -> dict:
        identity = data["name"]
        result_id = self._result_id(kind, identity)
        self._results[result_id] = {"type": kind, "data": data}
        if kind == "device":
            name = data.get("friendly_name") or identity
            domains = data.get("domain") or [identity.partition(".")[0]]
            summary = data.get("device_class") or "/".join(domains)
            if data.get("state") is not None:
                summary += "; " + str(data["state"])
                if data.get("unit_of_measurement"):
                    summary += " " + str(data["unit_of_measurement"])
            location = "/".join(str(data[key]) for key in ("floor", "area") if data.get(key))
        else:
            name = identity
            summary = data.get("action") or data.get("description") or identity
            if data.get("domains"):
                summary += "; " + "/".join(data["domains"])
            location = ""
        # Codes describe deterministic evidence; no free-form ranking payload.
        if name_match:
            rationale = "name_match"
        elif "state" in filters.values:
            rationale = "state_match"
        elif "area" in filters.values or "floor" in filters.values:
            rationale = "area_match"
        elif capability_match:
            rationale = "capability_match"
        else:
            rationale = None
        compact = {"id": result_id, "type": kind, "name": str(name)[:160], "summary": str(summary)[:160]}
        if kind == "device":
            compact["entity_id"] = identity
        if location:
            compact["location"] = location[:160]
        if rationale:
            compact["rationale"] = rationale
        return compact

    def _detail(self, arguments: dict) -> dict:
        result_id = arguments.get("result_id")
        if set(arguments) - {"operation", "result_id", "scope"} or not isinstance(result_id, str) or not result_id:
            return {"status": "detail_error", "error": "detail requires exactly one result_id"}
        record = self._results.get(result_id)
        if (record is None or arguments["scope"] != record["type"] + "s"
                or result_id != self._result_id(record["type"], record["data"]["name"])):
            return {"status": "detail_error", "error": "Unknown, stale or out-of-scope result_id"}
        data = dict(record["data"])
        if record["type"] == "device":
            state = self.hass.states.get(data["name"]) if self._device_is_exposed(data["name"]) else None
            if state is None:
                return {"status": "detail_error", "error": "Device is no longer available"}
            data["state"] = state.state
            data["attributes"] = Device.clean_attributes(data.get("domain"), state.attributes)
            data["unit_of_measurement"] = state.attributes.get("unit_of_measurement", data.get("unit_of_measurement"))
            data = {key: value for key, value in data.items() if value is not None and value != "" and value != [] and value != {}}
        signature = opaque_id(data)
        if self._details.get(result_id) == signature:
            return {"status": "same_as", "result_ids": [result_id]}
        self._details[result_id] = signature
        record["data"] = data
        return {"status": "ok", "detail": {"id": result_id, "type": record["type"], **data}}

    async def _async_call(self, tool_input, *args, **kwargs) -> dict[str, object]:
        arguments = tool_input.tool_args
        operation = arguments.get("operation", "search")
        scope = arguments.get("scope", "devices")
        if scope not in ("devices", "tools"):
            return {"status": "detail_error" if operation == "detail" else "validation_error",
                    "error": "scope must be devices or tools"}
        if operation == "detail":
            return self._detail(arguments)
        try:
            if operation != "search" or set(arguments) - {
                "operation", "search_queries", "search_query", "scope", "filters", "capabilities"
            }:
                raise ValueError("Invalid search operation or arguments")
            filters, ignored_filters = self._resolve_location_filters(arguments.get("filters", {}))
            raw_queries = arguments.get("search_queries", [arguments.get("search_query", "")])
            if not isinstance(raw_queries, list) or not 1 <= len(raw_queries) <= RAGENT_MAX_SEARCH_QUERIES:
                raise ValueError(f"Supply 1 to {RAGENT_MAX_SEARCH_QUERIES} search_queries")
            if not all(isinstance(q, str) and len(q) <= RAGENT_MAX_SEARCH_QUERY_CHARS for q in raw_queries):
                raise ValueError("Invalid search query")
            raw_capabilities = arguments.get("capabilities", [])
            if not isinstance(raw_capabilities, list):
                raise ValueError("capabilities must be a list of objects; omit it when no hints are needed")
            if raw_capabilities and len(raw_capabilities) != len(raw_queries):
                raise ValueError(
                    f"Received {len(raw_capabilities)} capabilities for {len(raw_queries)} search queries. "
                    "Supply one capability per query in the same order; use {} for queries without a hint, "
                    "or omit capabilities entirely"
                )
            if any(not isinstance(c, dict) or set(c) - {"action", "domain"}
                   or ("action" in c and not isinstance(c["action"], str))
                   or ("domain" in c and not (isinstance(c["domain"], str)
                       or isinstance(c["domain"], list) and all(isinstance(d, str) for d in c["domain"])))
                   for c in raw_capabilities):
                raise ValueError("Invalid capability")
            # Keep capability/query pairs aligned, including duplicate text.
            location = " ".join(filters.values.get(field, "") for field in ("area", "floor")).strip()
            pairs = []
            for index, query in enumerate(raw_queries):
                query = self._clean(query)
                capability = ToolRanker.normalize_requested_capability(raw_capabilities[index]) if raw_capabilities else {}
                fallback = self._contextual_query
                if location or (scope == "tools" and capability):
                    fallback = self._latest_request or location or fallback
                pair = ((query or fallback)[:RAGENT_MAX_SEARCH_QUERY_CHARS], capability)
                if not any(normalized(pair[0]) == normalized(q) and capability == c for q, c in pairs):
                    pairs.append(pair)
            if not pairs or any(not query for query, _ in pairs):
                raise ValueError("Search query must not be empty")
        except (ValueError, TypeError) as error:
            return {"status": "validation_error", "error": str(error)}

        metadata = {"ignored_filters": ignored_filters} if ignored_filters else {}
        searchable_entries = list(self._iter_searchable_entries())
        options = {}
        if searchable_entries:
            entry, _, subentry, *_ = searchable_entries[0]
            options = {
                **getattr(entry, "options", {}), **subentry.data,
            }
        mode = SourceRetriever.retrieval_method(options)

        self._requested_capabilities = [capability for _, capability in pairs]
        key = opaque_id(self.entry_id, self.subentry_id, scope, mode, filters.values,
                        [(normalized(query), capability) for query, capability in pairs])
        if key in self._searches:
            previous = self._searches[key]
            result_ids = [result["id"] for result in previous["results"]]
            if all(
                result_id in self._results and (
                    self._results[result_id]["type"] != "device"
                    or self._device_is_exposed(self._results[result_id]["data"]["name"])
                )
                for result_id in result_ids
            ):
                repeated = {"status": "same_as", "search_id": previous["search_id"], "result_ids": result_ids, **metadata}
                if "unreturned_queries" in previous:
                    repeated["unreturned_queries"] = previous["unreturned_queries"]
                return repeated
        device_batches, tool_batches = [], []
        device_queries = []
        device_name_matches: set[str] = set()
        tool_name_matches: set[str] = set()
        capability_matches: set[str] = set()
        device_limit = tool_limit = 0
        embedding_cache = {}
        failures: list[str] = []
        for entry, subentry_id, subentry, min_devices, max_devices, min_tools, max_tools in searchable_entries:
            retriever = ConversationRetriever(self.hass, entry, self.entry_id, subentry_id, subentry)
            device_limit, tool_limit = max_devices, max_tools
            if scope == "devices":
                if max_devices <= 0:
                    continue
                queries = [query for query, _ in pairs]
                batches = await self._async_search_device_batches(
                    retriever, queries, filters, min_devices, max_devices, mode, options, failures,
                )
                if failures:
                    return {"status": "retrieval_error", "error": failures[0], **metadata}
                for query, devices in zip(queries, batches):
                    exposed = [device for device in devices if self._device_is_exposed(device.id)]
                    device_batches.append([self._device_candidate(device) for device in exposed])
                    device_queries.append(query)
                    name = normalized(query)
                    device_name_matches.update(
                        device.id for device in exposed if DeviceRanker.matches_exact_name(name, device)
                    )
                continue

            if max_tools <= 0:
                continue
            targets = [candidate for candidate in self._candidate_context
                       if isinstance(candidate.get("name"), str) and self._device_is_exposed(candidate["name"])]
            target_filters = {"area", "floor", "state", "integration", "device_type"} & filters.values.keys()
            if target_filters:
                catalog = await SourceRetriever.async_retrieve_catalog(
                    entry.vector_db_backend, DeviceEmbedding,
                    {**getattr(entry, "options", {}), **subentry.data}, f"devices_{subentry_id}", failures)
                if failures:
                    return {"status": "retrieval_error", "error": failures[0], **metadata}
                targets = [device for device in catalog if self._device_filter(filters, device)]
            target_devices = [device for device in targets if isinstance(device, Device)]
            predicate = (lambda tool: self._tool_filter(filters, tool, target_devices)) if filters.values else None
            tool_queries = [self._tool_search_query(query, targets, capability) for query, capability in pairs]
            batched = self._batched_query_embeddings(entry, subentry, tool_queries) if mode != RETRIEVAL_METHOD_LEXICAL else {}
            for (query, capability), tool_query in zip(pairs, tool_queries, strict=True):
                tool_embedding = batched.get(tool_query) or self._shared_query_embedding(
                    embedding_cache, entry, subentry, tool_query,
                )
                tools, scored, evidence = await retriever.async_retrieve_search_tools(
                    tool_embedding, tool_query, devices=targets, maximum=max_tools,
                    requested_capability=capability, retrieval_method=mode,
                    predicate=predicate, failures=failures, identity_query=query,
                )
                if failures:
                    return {"status": "retrieval_error", "error": failures[0], **metadata}
                _logger.log_payload("search.ranking", query=tool_query, vector=scored, evidence=evidence)
                tool_name_matches.update(
                    tool.name for tool in tools if normalized(query) == normalized(tool.name)
                )
                if capability:
                    required_score = (1.0 if capability["action"] else 0.0) + (
                        0.5 if capability["domains"] else 0.0
                    )
                    capability_matches.update(
                        tool.name for tool in tools
                        if ToolRanker.tool_capability_compatibility(tool, capability) >= required_score
                    )
                tool_batches.append([{
                    "name": t.name, "description": t.description, "parameters": t.parameters or {},
                    "metadata": t.metadata.to_dict() if t.metadata else {},
                    "action": t.canonical_action, "domains": list(t.canonical_supported_domains),
                } for t in tools])
        devices = self._merge_query_candidates(device_batches, device_limit)
        tools = self._merge_query_candidates(tool_batches, tool_limit)
        results = [
            self._compact_result("device", data, filters,
                                 name_match=data["name"] in device_name_matches, capability_match=False)
            for data in devices
        ] + [
            self._compact_result("tool", data, filters, name_match=data["name"] in tool_name_matches,
                                 capability_match=data["name"] in capability_matches)
            for data in tools
        ]
        response = {"status": "ok" if results else "no_matches", "search_id": key, "mode": mode,
                    "results": results, **metadata}
        if devices and mode == RETRIEVAL_METHOD_AUTOMATIC:
            # Show only a literal user-supplied alias, keeping unrelated
            # registry aliases out of the model's compact search results.
            request = f" {SourceRanker.normalize(self._latest_request)} "
            for record, device in zip(results, devices):
                matched = max((
                    alias for alias in device.get("aliases", ())
                    if alias and f" {SourceRanker.normalize(alias)} " in request
                ), key=len, default="")
                if matched and normalized(matched) != normalized(record["name"]):
                    record["matched_alias"] = matched[:160]
        if devices and len(device_queries) > 1:
            returned = {device["name"] for device in devices}
            unreturned_queries = [
                query for query, batch in zip(device_queries, device_batches)
                if batch and not any(candidate["name"] in returned for candidate in batch)
            ]
            if unreturned_queries:
                response["unreturned_queries"] = unreturned_queries
        if not results and filters.values:
            response["filters"] = filters.values
        self._searches[key] = response
        return response
