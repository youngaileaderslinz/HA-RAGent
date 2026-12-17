from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import replace
from itertools import chain
from typing import Any

from custom_components.ha_ragent.src.const import (
    CONF_EXCLUDED_TOOLS,
    CONF_RETRIEVAL_METHOD,
    RETRIEVAL_METHOD_AUTOMATIC,
    RETRIEVAL_METHOD_LEXICAL,
    RAGENT_PREFIXED_REQUIRED_TOOL_NAMES,
    TOOL_SELECTION_ABSOLUTE_FLOOR,
    TOOL_SELECTION_GAP_THRESHOLD,
    TOOL_SELECTION_RELATIVE_FLOOR,
)
from custom_components.ha_ragent.src.homeassistant.helpers.device_ranker import DeviceRanker
from custom_components.ha_ragent.src.homeassistant.helpers.memory_manager import MemoryManager
from custom_components.ha_ragent.src.homeassistant.helpers.retrieval_confidence import RetrievalConfidence
from custom_components.ha_ragent.src.homeassistant.helpers.source_ranker import SourceRanker
from custom_components.ha_ragent.src.homeassistant.helpers.source_retriever import SourceRetriever
from custom_components.ha_ragent.src.homeassistant.helpers.tool_ranker import ToolRanker
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.device_embedding import DeviceEmbedding
from custom_components.ha_ragent.src.models.embedding.memory import Memory
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.embedding.tool_embedding import LlmToolEmbedding
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.models.retrieval.query_embedding import QueryEmbedding
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
from custom_components.ha_ragent.src.translation import RAGentTranslations
from custom_components.ha_ragent.src.utils import get_setting_value

_logger = BaseLogger(__name__)


class ConversationRetriever:
    def __init__(self, hass: Any, entry: Any, entry_id: str, subentry_id: str, subentry: Any) -> None:
        self.hass = hass
        self.entry = entry
        self.entry_id = entry_id
        self.subentry_id = subentry_id
        self.subentry = subentry
        self.missing_requested_areas: set[str] = set()
        self.follow_up_devices: list[Device] = []
        self.reading_reference_devices: list[Device] = []
        self.additional_readings: list[Device] = []

    def _options(self, retrieval_method: str) -> dict:
        """Make the mode explicit at the retrieval boundary."""
        return {
            **self.entry.options,
            **self.subentry.data,
            CONF_RETRIEVAL_METHOD: retrieval_method,
        }

    async def async_retrieve_devices(
        self, embedding: list[float] | QueryEmbedding | None, query: str, *,
        minimum: int, maximum: int, continuity: ContinuityContext,
        retrieval_method: str, current_area: str = "", current_floor: str = "",
        predicate: Callable[[Device], bool] | None = None,
    ) -> list[Device]:
        """Return device candidates in the supplied retrieval mode."""
        self.additional_readings = []
        self.missing_requested_areas = set()
        self.follow_up_devices = []
        self.reading_reference_devices = []
        try:
            minimum = max(0, int(minimum))
            maximum = max(0, int(maximum))
        except (TypeError, ValueError, OverflowError):
            return []
        minimum = min(minimum, maximum)
        limit = maximum
        if limit <= 0:
            return []
        options = self._options(retrieval_method)
        candidate_limit = SourceRanker.adaptive_candidate_limit(limit)
        try:
            scored, lexical = await SourceRetriever.async_retrieve_sources(
                self.entry.vector_db_backend, DeviceEmbedding, options,
                f"devices_{self.subentry_id}", embedding, candidate_limit, query=query,
            )
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Error retrieving devices from vector DB: {err}")
            return []

        # Filter after the parallel source reads so both routes share one
        # eligibility check per entity without serializing embedding and catalog I/O.
        if predicate is not None:
            candidates = {device.id: device for device in chain(lexical, (hit.item for hit in scored))}
            eligible = {key for key, device in candidates.items() if predicate(device)}
            lexical = [device for device in lexical if device.id in eligible]
            scored = [hit for hit in scored if hit.item.id in eligible]

        query_areas = DeviceRanker.requested_areas(
            query, [*lexical, *(result.item for result in scored)], current_floor,
        ) if retrieval_method == RETRIEVAL_METHOD_AUTOMATIC else set()
        catalog = [*lexical, *(result.item for result in scored)]
        # Widen internal ranking for compound requests without increasing the
        # configured number of device candidates in the model's context.
        room_budget = len(query_areas)
        if room_budget > limit:
            candidate_limit = SourceRanker.adaptive_candidate_limit(room_budget)
        analogues = DeviceRanker.room_followup_candidates(
            query, catalog, continuity.latest_target_groups, query_areas, continuity.requests,
        ) if retrieval_method == RETRIEVAL_METHOD_AUTOMATIC else []
        analogue_ids = {device.id for device in analogues}
        reading_references = DeviceRanker.recent_reading_candidates(
            query, catalog, continuity.related_requests,
        ) if retrieval_method == RETRIEVAL_METHOD_AUTOMATIC else []
        reading_reference_ids = {device.id for device in reading_references}
        history_areas = DeviceRanker.requested_areas(
            " ".join(continuity.requests), catalog, current_floor,
        ) if retrieval_method == RETRIEVAL_METHOD_AUTOMATIC else set()
        history_locations = ContinuityContext(areas={area: 1.0 for area in history_areas})

        def identity(device: Device) -> float:
            return 2.0 * DeviceRanker.device_target_score(query, device)

        def location(device: Device) -> float:
            if query_areas:
                return float((device.area_name or "").casefold() in query_areas)
            return DeviceRanker.trusted_location_score(device, current_area, current_floor)

        def continuity_score(device: Device) -> float:
            if query_areas and not location(device):
                return 0.0
            return (continuity.entity_score(device) + continuity.area_score(device)
                    + continuity.ambiguous_entity_score(device) + history_locations.area_score(device))

        def preserve_score(device: Device) -> float:
            if query_areas and not location(device):
                return 0.0
            if analogue_ids or reading_reference_ids:
                return float(device.id in analogue_ids or device.id in reading_reference_ids)
            return continuity.successful_target_score(device)

        evidence: dict[str, dict[str, float]] = {}
        ranked = await asyncio.to_thread(
            SourceRanker.rank_scored_candidates, scored, lexical, query,
            lambda device: device.id, DeviceRanker.text_parts,
            len(lexical) if retrieval_method == RETRIEVAL_METHOD_LEXICAL else candidate_limit,
            metadata_score=lambda device: identity(device) + 0.5 * location(device),
            continuity_score=continuity_score,
            preserve_score=preserve_score,
            trim_confident=False, ranking_evidence=evidence,
            retrieval_method=retrieval_method,
        )
        if retrieval_method != RETRIEVAL_METHOD_AUTOMATIC:
            if retrieval_method == RETRIEVAL_METHOD_LEXICAL:
                DeviceRanker.prefer_registered(query, ranked)
            return ranked[:limit]
        group = DeviceRanker.group_matches(query, catalog, query_areas)
        if group:
            # Recover group members displaced by misleading vector hits.
            missing = group.difference(device.id for device in ranked)
            for device in catalog:
                if len(group) - len(missing) >= limit or not missing:
                    break
                if device.id in missing:
                    ranked.append(device)
                    missing.remove(device.id)
        compound = DeviceRanker.compound_matches(query, ranked, query_areas)
        capable = DeviceRanker.capability_matches(query, ranked, query_areas)
        confidence = DeviceRanker.device_search_confidence(
            ranked, scored, query=query, key=lambda device: device.id,
            text_parts=DeviceRanker.text_parts,
            structured_scores={
                "identity_metadata": identity, "area_floor": location,
                "capability": lambda device: float(device.id in capable),
            },
            continuity_score=continuity_score,
            confirmed_score=preserve_score,
            ranking_evidence=evidence,
        )

        def select(ceiling: int) -> list[Device]:
            return DeviceRanker.select_device_candidates(
                query, ranked, minimum, ceiling, confidence, preferred_areas=query_areas,
                compound_matches=compound, group_matches=group, preserve_score=preserve_score,
            )

        selected = select(maximum)
        # A room match alone cannot establish that a requested device was found.
        words = set(SourceRanker.normalize(query).split())
        covered_ids = compound or (group | capable | analogue_ids | reading_reference_ids | {
            device.id for device in ranked
            if (device.area_name or "").casefold() in query_areas and DeviceRanker.matches_type(words, device)
        })
        self.missing_requested_areas = query_areas - {
            (device.area_name or "").casefold() for device in selected if device.id in covered_ids
        }
        remaining = maximum - len(selected)
        if not remaining and len(query_areas) == 1:
            # One room may have more requested readings than fit in the prompt.
            omitted = covered_ids - {device.id for device in selected}
            self.missing_requested_areas.update(
                device.area_name.casefold() for device in ranked
                if device.id in omitted and device.id.startswith("sensor.")
                and (device.area_name or "").casefold() in query_areas
            )
        if remaining > 0 and self.missing_requested_areas and room_budget > maximum:
            expanded = select(room_budget)
            self.additional_readings = [
                device for device in expanded
                if (device.area_name or "").casefold() in self.missing_requested_areas
                and device.id in covered_ids and device not in selected
                and device.unit_of_measurement and device.id.startswith("sensor.")
            ][:remaining]
        self.follow_up_devices = [device for device in selected if device.id in analogue_ids]
        self.reading_reference_devices = [device for device in selected if device.id in reading_reference_ids]
        return selected

    async def async_retrieve_search_devices(
        self, embedding: QueryEmbedding, query: str, *, minimum: int, maximum: int,
        retrieval_method: str, predicate=None, failures: list[str] | None = None,
    ) -> list[Device]:
        """Retrieve device candidates for the semantic-search tool."""
        candidate_limit = SourceRanker.adaptive_candidate_limit(maximum)
        options = self._options(retrieval_method)
        scored_devices, all_devices = await SourceRetriever.async_retrieve_sources(
            self.entry.vector_db_backend, DeviceEmbedding, options,
            f"devices_{self.subentry_id}", embedding, candidate_limit, query=query, predicate=predicate, failures=failures,
        )

        def identity_score(device: Device) -> float:
            return 2.0 * DeviceRanker.device_target_score(query, device)

        evidence: dict[str, dict[str, float]] = {}
        devices = await asyncio.to_thread(
            SourceRanker.rank_scored_candidates,
            scored_devices, all_devices, query, lambda device: device.id, DeviceRanker.text_parts,
            len(all_devices) if retrieval_method == RETRIEVAL_METHOD_LEXICAL else candidate_limit,
            metadata_score=identity_score, trim_confident=False,
            ranking_evidence=evidence, retrieval_method=retrieval_method,
        )
        if retrieval_method == RETRIEVAL_METHOD_LEXICAL:
            DeviceRanker.prefer_registered(query, devices)
        confidence = DeviceRanker.device_search_confidence(
            devices, scored_devices, query=query, key=lambda device: device.id,
            text_parts=DeviceRanker.text_parts, structured_scores={"identity_metadata": identity_score},
            ranking_evidence=evidence, retrieval_method=retrieval_method,
        )
        selected = DeviceRanker.select_device_candidates(
            query, devices, minimum, maximum, confidence, retrieval_method=retrieval_method,
        )
        return [device for device in selected if isinstance(device, Device)]

    async def async_retrieve_search_tools(
        self, embedding: list[float] | QueryEmbedding | None, query: str, *,
        devices: list[Device | dict[str, object]], maximum: int,
        requested_capability: object = None, retrieval_method: str,
        predicate=None, failures: list[str] | None = None, identity_query: str | None = None,
    ) -> tuple[list[LlmTool], list[ScoredResult[LlmTool]], dict[str, dict[str, float]]]:
        """Retrieve tool candidates and diagnostics for the semantic-search tool."""
        candidate_limit = SourceRanker.adaptive_candidate_limit(maximum)
        options = self._options(retrieval_method)
        scored_tools, all_tools = await SourceRetriever.async_retrieve_sources(
            self.entry.vector_db_backend, LlmToolEmbedding, options,
            f"tools_{self.subentry_id}", embedding, candidate_limit, query=query, predicate=predicate, failures=failures,
        )
        excluded = set(get_setting_value(CONF_EXCLUDED_TOOLS, options) or ())
        scored_tools = [result for result in scored_tools if self._is_optional_tool(result.item, excluded)]
        all_tools = [tool for tool in all_tools if self._is_optional_tool(tool, excluded)]
        ranking_evidence: dict[str, dict[str, float]] = {}
        tools = await asyncio.to_thread(
            ToolRanker.rank_tool_candidates,
            scored_tools, all_tools, query, devices,
            max(maximum, ToolRanker.expanded_tool_limit(maximum)),
            requested_capability=requested_capability,
            ranking_evidence=ranking_evidence, retrieval_method=retrieval_method,
        )
        selected = tools[:maximum]
        if retrieval_method == RETRIEVAL_METHOD_AUTOMATIC:
            exact = self._exact_tool(identity_query if identity_query is not None else query, all_tools, scored_tools)
            capability = ToolRanker.normalize_requested_capability(requested_capability)
            required_score = bool(capability.get("action")) + 0.5 * bool(capability.get("domains"))
            scores = ranking_evidence.get("capability", {})
            declared = next((
                tool for tool in chain(tools, all_tools, (result.item for result in scored_tools))
                if scores.get(tool.name, 0.0) >= required_score
            ), None) if required_score else None
            preferred = {tool.name: tool for tool in (exact, declared) if tool is not None}
            if preferred:
                selected = [*preferred.values(), *(tool for tool in tools if tool.name not in preferred)][:maximum]
            else:
                protected = {tool.name for tool in selected if ToolRanker.localized_match(query, tool)}
                selected = ToolRanker.preserve_semantic_winner(selected, scored_tools, maximum, protected)
        return selected, scored_tools, ranking_evidence

    @staticmethod
    def _is_optional_tool(tool: LlmTool, excluded: set[str]) -> bool:
        return (tool.name not in RAGENT_PREFIXED_REQUIRED_TOOL_NAMES and tool.name not in excluded
                and (not excluded or tool.name.rsplit("__", 1)[-1] not in excluded))

    @staticmethod
    def _exact_tool(query: str, lexical: list[LlmTool], scored: list[ScoredResult[LlmTool]]) -> LlmTool | None:
        name = query.strip().casefold()
        return next((tool for tool in chain(lexical, (result.item for result in scored))
                     if tool.name.casefold() == name), None)
    
    @staticmethod
    def _required_tools(llm_api: Any) -> list[LlmTool]:
        """Build required tools from the live API without embedding them."""
        # ToolExtractor imports the LLM API and search tool, so import it after module load.
        from custom_components.ha_ragent.src.homeassistant.extractors.tool_extractor import ToolExtractor

        return ToolExtractor.tools_from_api(llm_api, RAGENT_PREFIXED_REQUIRED_TOOL_NAMES)
    
    async def async_retrieve_tools(
        self,
        embedding: list[float] | QueryEmbedding | None,
        query: str,
        *,
        minimum: int,
        maximum: int,
        retrieval_method: str,
        llm_api: Any | None = None,
        continuity: ContinuityContext | None = None,
        device_task: asyncio.Task[list[Device]] | None = None,
    ) -> list[LlmTool]:
        """Fetch tools concurrently with devices and use confirmed names for ranking."""
        required_tools = self._required_tools(llm_api) if llm_api is not None else []
        try:
            minimum = max(0, int(minimum))
            maximum = max(0, int(maximum))
        except (TypeError, ValueError, OverflowError):
            return required_tools
        if maximum <= 0:
            return required_tools
        candidate_limit = SourceRanker.adaptive_candidate_limit(max(minimum, maximum))
        options = self._options(retrieval_method)
        try:
            scored, lexical = await SourceRetriever.async_retrieve_sources(
                self.entry.vector_db_backend,
                LlmToolEmbedding,
                options,
                f"tools_{self.subentry_id}",
                embedding,
                candidate_limit,
                query=query,
            )
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Error retrieving tools from vector DB: {err}")
            return required_tools

        excluded = set(get_setting_value(CONF_EXCLUDED_TOOLS, options) or ())
        scored = [result for result in scored if self._is_optional_tool(result.item, excluded)]
        lexical = [tool for tool in lexical if self._is_optional_tool(tool, excluded)]
        # Startup discovery can include tools (notably satellite timers) that
        # are unavailable to this conversation's live API. Never advertise them
        # merely because an old embedding exists.
        live_tools = getattr(llm_api, "tools", None) if llm_api is not None else None
        if isinstance(live_tools, (list, tuple)):
            live_names = {tool.name for tool in live_tools}
            scored = [result for result in scored if result.item.name in live_names]
            lexical = [tool for tool in lexical if tool.name in live_names]
        language = getattr(getattr(llm_api, "llm_context", None), "language", None)
        if lexical and language and retrieval_method == RETRIEVAL_METHOD_AUTOMATIC and isinstance(live_tools, (list, tuple)):
            translations = RAGentTranslations(language)
            if translations.language != "en":
                from custom_components.ha_ragent.src.homeassistant.ragent_api import tool_translation_key

                # The vector index stays shared. Use localized lexical evidence
                # when the live tool owns a bundled translation.
                descriptions = {
                    tool.name: translations.get("Tools", key)
                    for tool in live_tools
                    if (key := tool_translation_key(tool))
                }
                if descriptions:
                    lexical = [
                        replace(tool, description=description)
                        if (description := descriptions.get(tool.name)) and description != tool.description else tool
                        for tool in lexical
                    ]

        def live_selection(tools: list[LlmTool]) -> list[LlmTool]:
            if not isinstance(live_tools, (list, tuple)):
                return tools
            from custom_components.ha_ragent.src.homeassistant.extractors.tool_extractor import ToolExtractor

            return ToolExtractor.tools_from_api(llm_api, [tool.name for tool in tools])

        targets = []
        if device_task is not None and retrieval_method == RETRIEVAL_METHOD_AUTOMATIC:
            devices = await device_task
            targets = [device for device in devices if DeviceRanker.matches_scoped_target(query, device)]
            if not targets and continuity and not DeviceRanker.requested_areas(query, devices):
                targets = [device for device in devices if continuity.successful_target_score(device)]

        evidence: dict[str, dict[str, float]] = {}
        ranked = await asyncio.to_thread(
            ToolRanker.rank_tool_candidates,
            scored,
            lexical,
            query,
            targets,
            max(maximum, ToolRanker.expanded_tool_limit(maximum)),
            ranking_evidence=evidence,
            retrieval_method=retrieval_method,
        )
        if retrieval_method != RETRIEVAL_METHOD_AUTOMATIC:
            return [*required_tools, *live_selection(ranked[:maximum])]
        confidence = ToolRanker.tool_search_confidence_details(
            ranked,
            query,
            targets,
            vector_results=scored,
            ranking_evidence=evidence,
        )
        if confidence.level in {"low", "none"}:
            selected_names = {tool.name for tool in ranked[:maximum]}
        else:
            selected_names = set(RetrievalConfidence.prune_confidence_band(
                confidence,
                maximum,
                absolute_floor=TOOL_SELECTION_ABSOLUTE_FLOOR,
                relative_floor=TOOL_SELECTION_RELATIVE_FLOOR,
                gap_threshold=TOOL_SELECTION_GAP_THRESHOLD,
                preserve_signals=set(),
            ))
        # A joint embedding can favor the last operation in a compound request.
        # Reserve one slot per explicitly matched declared action before pruning;
        # this uses literal metadata, without language-specific command patterns.
        explicit_actions: dict[str, LlmTool] = {}
        for tool in ranked:
            action = tool.canonical_action
            if ToolRanker.localized_match(query, tool) or (
                action and SourceRanker.match_scores(query, [action])[0] >= 0.9
            ):
                explicit_actions.setdefault(action or tool.name, tool)
        exact = self._exact_tool(query, lexical, scored)
        preferred = [exact] if exact is not None else []
        preferred.extend(tool for tool in explicit_actions.values() if exact is None or tool.name != exact.name)
        selected = preferred[:maximum]
        if not preferred and continuity is not None:
            # A room-only continuation may have no action words to retrieve.
            # Keep one successful device capability inside the existing budget;
            # an explicit current action always takes precedence over history.
            candidates = {tool.name.casefold(): tool for tool in [*lexical, *(result.item for result in scored)]}
            if continuity.requests:
                # A room clarification can still refer to an unfulfilled user
                # request. Reserve at most one uniquely declared device action.
                requested: dict[str, LlmTool] = {}
                for tool in [*ranked, *candidates.values()]:
                    action = tool.canonical_action
                    if (action and tool.metadata and tool.metadata.is_domain_aware
                            and SourceRanker.match_scores(continuity.requests[-1], [action])[0] >= 0.9):
                        requested.setdefault(action, tool)
                if len(requested) == 1:
                    selected.append(next(iter(requested.values())))
            recent_groups = continuity.latest_target_groups or tuple(group for group, _weight in continuity.target_groups)
            for group in recent_groups:
                previous = candidates.get(group.tool.casefold())
                if group.entities and previous is not None and previous.metadata and previous.metadata.is_domain_aware:
                    if len(selected) < maximum and all(tool.name != previous.name for tool in selected):
                        selected.append(previous)
                    recent = [device for device in targets if device.id in group.entities]
                    if recent and len(selected) < maximum:
                        alternative = ToolRanker.complementary_tool(
                            previous, chain(ranked, candidates.values()), recent,
                        )
                        if alternative and all(tool.name != alternative.name for tool in selected):
                            selected.append(alternative)
                    break
        # A device's service names and a tool's declared action can agree
        # even when neither occurs literally in the user's wording. Reserve
        # at most half the slots and keep room for query-only matches.
        if targets and maximum >= 2 and exact is None:
            supported = {}
            for tool in chain(ranked, lexical, (result.item for result in scored)):
                action = tool.canonical_action
                if not action or action in supported or not tool.metadata or not tool.metadata.is_domain_aware:
                    continue
                domains = set(tool.canonical_supported_domains)
                if any(action in (device.services or ()) and (not domains or domains.intersection(device.domain or ()))
                       for device in targets):
                    supported[action] = tool
            for tool in list(supported.values())[:maximum // 2]:
                if len(selected) >= maximum - 1:
                    break
                if all(item.name != tool.name for item in selected):
                    selected.append(tool)
        selected_names_in_order = {tool.name for tool in selected}
        protected_names = selected_names_in_order.copy()
        for tool in ranked:
            if len(selected) >= maximum:
                break
            if tool.name in selected_names and tool.name not in selected_names_in_order:
                selected.append(tool)
                selected_names_in_order.add(tool.name)
        known = {tool.name for tool in selected}
        for tool in ranked:
            if len(selected) >= min(maximum, minimum):
                break
            if tool.name not in known:
                selected.append(tool)
                known.add(tool.name)
        if exact is None and len(explicit_actions) < 2:
            selected = ToolRanker.preserve_semantic_winner(selected, scored, maximum, protected_names)
        _logger.log_payload(
            "retrieval.tool_exposure",
            confidence=confidence.level,
            configured_minimum=minimum,
            configured_maximum=maximum,
            selected_tools=[tool.name for tool in selected],
        )
        return [*required_tools, *live_selection(selected)]
    
    async def async_retrieve_memories(
        self,
        embedding: list[float] | QueryEmbedding | None,
        *,
        query: str = "",
        retrieval_method: str | None = None,
        minimum: int,
        maximum: int,
    ) -> list[Memory]:
        """Recall persistent memory using confidence-adaptive exposure."""
        if maximum <= 0:
            return []
        try:
            return await MemoryManager(self.hass, self.entry_id, self.subentry_id).async_recall(
                embedding, minimum, maximum, query=query, retrieval_method=retrieval_method,
            )
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Error retrieving memories from vector DB: {err}")
            return []
