from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import aclosing
from dataclasses import replace
from inspect import signature
import json
import logging
from typing import Any, List, Tuple

from custom_components.ha_ragent.src.homeassistant.extractors.tool_extractor import ToolExtractor
from custom_components.ha_ragent.src.homeassistant.helpers.history_retriever import HistoryRetriever
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
from custom_components.ha_ragent.src.logging.timing_logger import TimingLogger
from homeassistant.components.conversation import ConversationInput, ConversationResult, ConversationEntity
from homeassistant.components.conversation.models import AbstractConversationAgent
from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import chat_session, intent, llm
from homeassistant.helpers.template import Template
from homeassistant.helpers.llm import LLMContext
from homeassistant.helpers import area_registry as ar, device_registry as dr, floor_registry as fr

from custom_components.ha_ragent.src.homeassistant.helpers.history_manager import HistoryManager
from custom_components.ha_ragent.src.homeassistant.helpers.assistant_stream import AssistantStream
from custom_components.ha_ragent.src.homeassistant.helpers.message_helper import MessageHelper
from custom_components.ha_ragent.src.homeassistant.helpers.power_targets import is_native_power_tool
from custom_components.ha_ragent.src.homeassistant.helpers.tool_helper import ToolHelper
from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.homeassistant.helpers.source_retriever import SourceRetriever
from custom_components.ha_ragent.src.models.retrieval.scheduled_context import ScheduledContext
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.chat.chat_message import ChatMessage
from custom_components.ha_ragent.src.models.embedding.memory import Memory
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.models.retrieval.query_embedding import QueryEmbedding
from custom_components.ha_ragent.src.models.retrieval.turn_context import TurnContext

from custom_components.ha_ragent.src.homeassistant.ragent_entity import RAGentEntity
from custom_components.ha_ragent.src.homeassistant.ragent_config_entry import RAGentConfigEntry
from custom_components.ha_ragent.src.homeassistant.ragent_api import (
    RAGentAugmentedAPIInstance,
    resolve_llm_api_id,
)
from custom_components.ha_ragent.src.models.embedding.device import Device

from custom_components.ha_ragent.src.translation import RAGentTranslations

from custom_components.ha_ragent.src.const import (
    CONF_MIN_DEVICES_TO_EXTRACT,
    CONF_EXCLUDED_TOOLS,
    CONF_MAX_DEVICES_TO_EXTRACT,
    CONF_MIN_TOOLS_TO_EXTRACT,
    CONF_MAX_TOOLS_TO_EXTRACT,
    CONF_MIN_MEMORIES_TO_EXTRACT,
    CONF_MAX_MEMORIES_TO_EXTRACT,
    CONF_EMBEDDING_MODEL,
    CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS,
    CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
    CONF_RULE_PROMPT,
    CONF_STATE_PROMPT,
    CONF_PROMPT_LAYOUT,
    PROMPT_LAYOUT_COMBINED,
    CONF_RETRIEVAL_METHOD,
    CONF_MAX_TOOL_CALL_ITERATIONS,
    DOMAIN,
    CONF_ALLOW_QUESTIONS,
    RAGENT_SCHEDULED_REQUEST_PREFIX,
    RAGENT_PREFIXED_SCHEDULED_REQUEST_PROHIBITED_TOOL_NAMES,
    RAGENT_PREFIXED_TOOL_NAMES_BY_NAME,
    RAGENT_PREFIXED_REQUIRED_TOOL_NAMES,
    RAGENT_WEB_SEARCH_TOOL_NAME,
    RETRIEVAL_METHOD_LEXICAL,
    TRACE,
    TRANSLATION_PROMPT_SCHEDULED_ACTION,
    TRANSLATION_PROMPT_SEARCH_STALLED,
    RAGENT_STREAMING_WORD_LIMIT,
    TRANSLATION_PROMPT_WEB_SEARCH,
    TRANSLATION_PROMPT_WEB_SEARCH_NO_PROGRESS,
    TRANSLATION_PROMPT_PERSONA,
    TRANSLATION_PROMPT_AREAS,
    TRANSLATION_PROMPT_DEVICES,
    TRANSLATION_PROMPT_MISSING_AREAS,
    TRANSLATION_PROMPT_RECENT_ACTIONS,
    TRANSLATION_PROMPT_FOLLOW_UP_DEVICES,
    TRANSLATION_PROMPT_READING_REFERENCES,
    TRANSLATION_PROMPT_MEMORIES,
    TRANSLATION_PROMPT_INSTRUCTIONS,
    TRANSLATION_ERROR_BACKEND,
    TRANSLATION_ERROR_MAX_RETRIES,
    TRANSLATION_ERROR_LLM_API,
    TRANSLATION_ERROR_NO_SPEECH,
    TRANSLATION_ERROR_TEMPLATE,
    TRANSLATION_ERROR_UNEXPECTED,
    TRANSLATION_ERROR_TOOL_NOT_EXPOSED,
    TRANSLATION_ERROR_TOOL_SCHEMA_AVAILABLE,
    TRANSLATION_ERROR_TOOL_CALL_PREVIOUSLY_FAILED,
    TRANSLATION_ERROR_TOOL_CALL_ALREADY_EXECUTED,
    TRANSLATION_ERROR_TOOL_CALLING_INACTIVE,
)

from custom_components.ha_ragent.src.utils import get_setting_value

_logger = BaseLogger(__name__)
_retrieval_summary_logger = BaseLogger(__name__ + ".retrieval_summary")

# Older supported Home Assistant releases do not accept a session context yet.
_CHAT_SESSION_SUPPORTS_CONTEXT = "context" in signature(chat_session.async_get_chat_session).parameters

class RAGent(ConversationEntity, AbstractConversationAgent, RAGentEntity):
    """RAG-based conversation agent for Home Assistant."""
    _attr_supports_streaming = True

    def __init__(self, hass: HomeAssistant, entry: RAGentConfigEntry, subentry: ConfigSubentry) -> None:
        super().__init__(hass, entry, subentry)
        self._history_embeddings: OrderedDict[tuple[str | None, str], list[float]] = OrderedDict()

    async def async_added_to_hass(self) -> None:
        """When entity is added to Home Assistant."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)

    async def async_will_remove_from_hass(self) -> None:
        """When entity will be removed from Home Assistant."""
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    @property
    def supported_languages(self) -> list[str]:
        """Return a list of supported languages."""
        return RAGentTranslations.supported_languages()

    async def _async_embed_retrieval_text(self, retrieval_text: str) -> list[float] | None:
        """Embed retrieval text and handle backend failures consistently."""
        try:
            embedding = await self.entry.embedder_backend.async_embed_text(dict(self.subentry.data), retrieval_text)
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Error embedding retrieval query: {err}")
            return None

        return embedding or None

    async def _async_build_continuity_context(
        self,
        history_manager: HistoryManager,
        chat_log: conversation.ChatLog,
        query_embedding: QueryEmbedding | None = None,
    ) -> ContinuityContext:
        """Retain bounded recent structured history with semantic signals."""
        contexts = history_manager.structured_turn_contexts(chat_log)
        remember_num = get_setting_value(CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS, self.runtime_options)
        remember_time = get_setting_value(CONF_REMEMBER_CONVERSATION_TIME_MINUTES, self.runtime_options)
        _logger.log_payload("continuity.raw_history", contexts=contexts,
            remember_interactions=remember_num, remember_minutes=remember_time,
        )
        if not remember_num and not remember_time:
            continuity = ContinuityContext()
            _logger.log_payload("continuity.disabled", continuity=continuity,
            )
            return continuity
        current_vector: list[float] = []
        vectors: dict[str, list[float]] = {}
        if contexts and SourceRetriever.retrieval_method(self.runtime_options) != RETRIEVAL_METHOD_LEXICAL:
            if query_embedding is not None:
                current_vector, vectors = await asyncio.gather(
                    query_embedding.get(), self._async_embed_history(contexts),
                )
            else:
                vectors = await self._async_embed_history(contexts)
        selected = HistoryRetriever.select_history_contexts(
            contexts, vectors, current_vector,
            max_age_seconds=remember_time * 60 if remember_time > 0 else float("inf"),
            limit=remember_num if remember_num > 0 else len(contexts),
        )
        continuity = HistoryRetriever.build_continuity_context(selected)
        # Reuse existing history vectors. Mere recency must not inject reading
        # references into unrelated questions or a device-action follow-up.
        related = {context.text for context, _weight in selected
                   if HistoryRetriever.cosine_similarity(current_vector, vectors.get(context.key, [])) >= 0.2}
        continuity.related_requests = tuple(request for request in continuity.requests if request in related)
        return continuity

    async def _async_embed_history(self, contexts: list[TurnContext]) -> dict[str, list[float]]:
        config = dict(self.subentry.data)
        model = get_setting_value(CONF_EMBEDDING_MODEL, config)
        keys = {
            context.key: (
                model,
                HistoryRetriever.build_retrieval_text(context.to_embedding_text(self.entry.translations)),
            )
            for context in contexts
        }
        cache = self._history_embeddings
        vectors = {}
        missing = []
        for key in dict.fromkeys(keys.values()):
            if key in cache:
                cache.move_to_end(key)
                vectors[key] = cache[key]
            else:
                missing.append(key)
        if missing:
            try:
                embedded = await self.entry.embedder_backend.async_embed_texts(config, [text for _, text in missing])
                if len(embedded) != len(missing):
                    raise ValueError("Embedding backend returned the wrong number of history vectors")
                for key, vector in zip(missing, embedded):
                    if vector:
                        cache[key] = vectors[key] = vector
                        cache.move_to_end(key)
                while len(cache) > 128:
                    cache.popitem(last=False)
            except Exception as err:
                _logger.log_string(logging.WARNING, f"Error embedding conversation history: {err}")
        return {turn_key: vectors[key] for turn_key, key in keys.items() if key in vectors}

    async def _async_render_prompts(
        self,
        devices: List[Device],
        memories: List[Memory],
        area_name: str | None,
        floor_name: str | None,
        is_scheduled_request: bool = False,
        scheduled_context: ScheduledContext | None = None,
        web_search_enabled: bool = False,
    ) -> tuple[str, str] | None:
        """Render stable rules and the current Home Assistant state separately."""
        try:
            rule_template = get_setting_value(CONF_RULE_PROMPT, self.runtime_options)
            state_template = get_setting_value(CONF_STATE_PROMPT, self.runtime_options)
            if not web_search_enabled:
                rule_template = rule_template.replace("<web_search_prompt>", "")
                state_template = state_template.replace("<web_search_prompt>", "")
            context = {
                "device_list": devices,
                "memory_list": memories,
                "area_list": sorted({device.area_name for device in devices if device.area_name}),
                "area_name": area_name,
                "floor_name": floor_name,
                "max_retries": get_setting_value(CONF_MAX_TOOL_CALL_ITERATIONS, self.runtime_options),
                "web_search_enabled": web_search_enabled,
            }
            rule_prompt = Template(
                self.build_base_prompt_template(self.entry.translations, rule_template), self.hass
            ).async_render(context)
            state_prompt = Template(
                self.build_base_prompt_template(self.entry.translations, state_template), self.hass
            ).async_render(context)

            if is_scheduled_request:
                state_prompt += "\n\n" + self.entry.translations.prompt(TRANSLATION_PROMPT_SCHEDULED_ACTION)

            if scheduled_context:
                state_prompt += scheduled_context.prompt_context()

            return rule_prompt, state_prompt
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Error rendering prompt: {err}")
            return None

    @staticmethod
    def _exclude_prohibited_scheduled_request_tools(tool_list: List[LlmTool], scheduled_request: bool) -> List[LlmTool]:
        """Exclude scheduling-management tools from due scheduled actions."""
        if not scheduled_request:
            return tool_list
        
        prohibited = set(RAGENT_PREFIXED_SCHEDULED_REQUEST_PROHIBITED_TOOL_NAMES)
        return [tool for tool in tool_list if tool.name not in prohibited]

    def _get_current_device_location(self, llm_context: LLMContext, scheduled_context: ScheduledContext | None) -> tuple[ar.AreaEntry | None, fr.FloorEntry | None]:
        area: ar.AreaEntry | None = None
        floor: fr.FloorEntry | None = None

        if llm_context.device_id and not scheduled_context:
            device_reg = dr.async_get(self.hass)
            device = device_reg.async_get(llm_context.device_id)

            if device:
                area_reg = ar.async_get(self.hass)
                if device.area_id and (area := area_reg.async_get_area(device.area_id)):
                    floor_reg = fr.async_get(self.hass)
                    if area.floor_id:
                        floor = floor_reg.async_get_floor(area.floor_id)
        elif scheduled_context:
            area_reg = ar.async_get(self.hass)
            floor_reg = fr.async_get(self.hass)
            if scheduled_context.area:
                area = area_reg.async_get_area_by_name(scheduled_context.area)
            if scheduled_context.floor:
                floor = floor_reg.async_get_floor_by_name(scheduled_context.floor)

        return area, floor

    @staticmethod
    def _candidate_context_from_devices(devices: list[Device]) -> list[dict[str, object]]:
        """Build trusted candidate context for this turn."""
        return [
            {
                "name": device.id,
                "friendly_name": device.friendly_name,
                "aliases": device.aliases,
                "area": device.area_name,
                "floor": device.floor_name,
                "area_aliases": device.area_aliases,
                "floor_aliases": device.floor_aliases,
                "domain": device.domain,
                "device_class": device.device_class,
                "state": device.state,
                "unit_of_measurement": (device.attributes or {}).get(
                    "unit_of_measurement",
                    device.unit_of_measurement,
                ),
            }
            for device in devices
        ]

    async def _async_prompt_model(
        self,
        llm_api: llm.APIInstance,
        user_input: ConversationInput,
        tool_list: List[LlmTool],
        chat_log: conversation.ChatLog,
        history_manager: HistoryManager,
        candidate_context: list[dict[str, object]],
        request_query: str,
        continuity: ContinuityContext,
        *,
        scheduled_request: bool = False,
    ) -> ConversationResult:
        """Process a prompt through the RAGent."""
        timing_logger = TimingLogger(__name__ + ".prompt_model")
        max_tool_call_iterations = get_setting_value(CONF_MAX_TOOL_CALL_ITERATIONS, self.runtime_options)
        tool_helper = ToolHelper(self.hass, tool_list)
        exposed_tool_names = {tool.name for tool in tool_list}
        recoverable_tool_names: set[str] = set()
        recovery_budget = 0
        if isinstance(llm_api, RAGentAugmentedAPIInstance):
            recovery_budget = int(get_setting_value(CONF_MAX_TOOLS_TO_EXTRACT, self.runtime_options))
            excluded = set(get_setting_value(CONF_EXCLUDED_TOOLS, self.runtime_options) or ()) | {"GetLiveContext"}
            if scheduled_request:
                excluded.update(RAGENT_PREFIXED_SCHEDULED_REQUEST_PROHIBITED_TOOL_NAMES)
            recoverable_tool_names = {
                tool.name for tool in llm_api.tools
                if tool.name not in excluded and tool.name.rsplit("__", 1)[-1] not in excluded
            }
        web_search_available = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME] in exposed_tool_names
        supports_speech_stream = hasattr(chat_log, "async_add_delta_content_stream")

        formatted_index = 0
        formatted_messages: list[ChatMessage] = []
                
        failed_signatures: set[str] = set()
        completed_search_signatures: set[str] = set()
        seen_search_results: set[str] = set()
        seen_web_results: set[str] = set()
        web_search_guidance = ""
        stalled_search_iterations = 0
        final_response_only = False
        tool_calls_overall: List[Tuple[llm.ToolInput, Any]] = []

        final_model_speech = ""
        active_candidate_context = list(candidate_context)
        
        for idx in range(max_tool_call_iterations):
            formatted_messages.extend(
                MessageHelper.message_to_chat_messages(
                    history_manager.message_history[formatted_index:]
                )
            )
            formatted_index = len(history_manager.message_history)

            if idx == 0 and web_search_available:
                previous_users = [index for index, message in enumerate(formatted_messages[:-1])
                                  if message["role"] == "user"]
                if previous_users:
                    previous_turn = previous_users[-1]
                    if any(
                        message["role"] == "tool"
                        and message.get("tool_name") == RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME]
                        for message in formatted_messages[previous_turn:-1]
                    ):
                        # Keep the latest web exchange after the state snapshot.
                        # Otherwise a backend's user-context block can make
                        # "the first one" refer to a device instead of a source.
                        for index in range(len(formatted_messages) - 2, previous_turn, -1):
                            if formatted_messages[index]["role"] == "system":
                                formatted_messages.insert(previous_turn, formatted_messages.pop(index))

            tool_calls_in_iteration = []
            executed_signatures_in_iteration: set[str] = set()
            pending_tools: dict[str, LlmTool] = {}
            search_loop_blocked = False
            iteration_progress = False
            try:
                request_tools = [] if final_response_only else tool_list
                request_messages = formatted_messages
                if web_search_guidance:
                    request_messages = [*request_messages, ChatMessage(role="system", content=web_search_guidance)]
                if final_response_only:
                    request_messages = [*request_messages, ChatMessage(
                        role="system", content=self.entry.translations.prompt(TRANSLATION_PROMPT_SEARCH_STALLED),
                    )]
                _logger.log_payload(
                    "conversation.llm_request",
                    level=logging.DEBUG,
                    iteration=idx + 1,
                    messages=request_messages,
                    tools=[tool.to_tool_dict() for tool in request_tools],
                )

                timing_logger.reset_timing()
                response_stream = AssistantStream(self.entry.llm_backend.async_send_chat_request(
                    dict(self.subentry.data),
                    request_messages,
                    request_tools,
                ), omit_links=web_search_available)
                buffered_deltas: list[dict[str, str]] = []
                speech_stream_started = False

                async def speech_deltas():
                    """Buffer short responses; assume longer responses are final."""
                    nonlocal speech_stream_started
                    async with aclosing(response_stream.async_deltas()) as deltas:
                        async for delta in deltas:
                            if speech_stream_started:
                                yield delta
                                continue
                            buffered_deltas.append(delta)
                            if len(response_stream.content.split()) > RAGENT_STREAMING_WORD_LIMIT:
                                speech_stream_started = True
                                for buffered_delta in buffered_deltas:
                                    yield buffered_delta
                                buffered_deltas.clear()

                async with aclosing(speech_deltas()) as deltas:
                    if supports_speech_stream:
                        async for _ in chat_log.async_add_delta_content_stream(user_input.agent_id, deltas):
                            pass
                    else:
                        async for _ in deltas:
                            pass

                assistant_content = response_stream.response
                timing_logger.log_timed_string(logging.DEBUG, f"LLM iteration {idx + 1} completed")

                tool_calls_in_iteration = (
                    [] if final_response_only else tool_helper.parse_tool_calls(response_stream.tool_calls)
                )
                tool_calls_in_iteration = [
                    tool_helper.normalize_exposed_tool_call(call, exposed_tool_names) or call
                    for call in tool_calls_in_iteration
                ]
                timing_logger.log_timed_string(logging.DEBUG, "Parsed tool calls from LLM response")
                _logger.log_payload("conversation.llm_response",
                    iteration=idx + 1, raw_response=assistant_content,
                    parsed_tool_calls=tool_calls_in_iteration,
                    exposed_tool_names=sorted(exposed_tool_names),
                )

                message_content = response_stream.content
                timing_logger.log_timed_string(logging.DEBUG, "Cleaned assistant content from LLM response")

                if not tool_calls_in_iteration and not speech_stream_started and supports_speech_stream:
                    async def final_deltas():
                        for delta in buffered_deltas:
                            yield delta

                    async with aclosing(final_deltas()) as deltas:
                        async for _ in chat_log.async_add_delta_content_stream(user_input.agent_id, deltas):
                            pass

                history_tool_calls = [tool_helper.to_history_tool_call(call) for call in tool_calls_in_iteration]
                timing_logger.log_timed_string(logging.DEBUG, "Converted tool calls to history format")

                message = conversation.AssistantContent(agent_id=user_input.agent_id, content=message_content, tool_calls=history_tool_calls)
                history_manager.append_message(message)
                
                for tool_call in tool_calls_in_iteration:
                    tool_name = tool_call.tool_name
                    is_search_tool = tool_helper.is_semantic_search_tool(tool_name)
                    is_web_search = tool_name == RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME]
                    call_signature = tool_helper.tool_call_signature(tool_call)
                    timing_logger.log_timed_string(logging.DEBUG, f"Processing tool call: {call_signature}")

                    if tool_name not in exposed_tool_names:
                        # The model identified a live tool. Advertise its schema
                        # for the next round and require a fresh, validated call.
                        pending_name = None
                        if recovery_budget > 0 and idx + 1 < max_tool_call_iterations:
                            pending_name = ToolHelper.resolve_exposed_tool_name(tool_name, recoverable_tool_names)
                            if pending_name and pending_name not in pending_tools:
                                recovered = ToolExtractor.tools_from_api(llm_api, [pending_name])
                                if recovered:
                                    pending_tools[pending_name] = recovered[0]
                                    recovery_budget -= 1
                        if pending_name in pending_tools:
                            history_manager.append_message(MessageHelper.create_tool_failure_message(
                                agent_id=user_input.agent_id,
                                tool_call_id=tool_call.id,
                                tool_name=tool_name,
                                error=ValueError(self.entry.translations.error(
                                    TRANSLATION_ERROR_TOOL_SCHEMA_AVAILABLE, tool_name=pending_name,
                                )),
                            ))
                            continue
                        search_loop_blocked = search_loop_blocked or (
                            is_search_tool and call_signature in failed_signatures
                        )
                        history_manager.append_message(
                            MessageHelper.create_tool_failure_message(
                                agent_id=user_input.agent_id,
                                tool_call_id=tool_call.id,
                                tool_name=tool_name,
                                error=ValueError(self.entry.translations.error(TRANSLATION_ERROR_TOOL_NOT_EXPOSED, tool_name=tool_name))
                            )
                        )
                        failed_signatures.add(call_signature)
                        continue

                    if call_signature in failed_signatures:
                        search_loop_blocked = search_loop_blocked or is_search_tool
                        history_manager.append_message(
                            MessageHelper.create_tool_failure_message(
                                agent_id=user_input.agent_id,
                                tool_call_id=tool_call.id,
                                tool_name=tool_name,
                                error=ValueError(self.entry.translations.error(TRANSLATION_ERROR_TOOL_CALL_PREVIOUSLY_FAILED))
                            )
                        )
                        continue

                    if (
                        call_signature in executed_signatures_in_iteration
                        or is_search_tool and call_signature in completed_search_signatures
                    ):
                        search_loop_blocked = search_loop_blocked or is_search_tool
                        history_manager.append_message(
                            MessageHelper.create_tool_failure_message(
                                agent_id=user_input.agent_id,
                                tool_call_id=tool_call.id,
                                tool_name=tool_name,
                                error=ValueError(self.entry.translations.error(TRANSLATION_ERROR_TOOL_CALL_ALREADY_EXECUTED))
                            )
                        )
                        continue

                    executed_signatures_in_iteration.add(call_signature)

                    if not llm_api:
                        _logger.log_string(logging.INFO, f"LLM API not available, skipping tool execution for tool: {tool_name}")
                        history_manager.append_message(
                            MessageHelper.create_tool_failure_message(
                                agent_id=user_input.agent_id,
                                tool_call_id=tool_call.id,
                                tool_name=tool_name,
                                error=ValueError(self.entry.translations.error(TRANSLATION_ERROR_TOOL_CALLING_INACTIVE))
                            )
                        )
                    else:
                        try:
                            is_custom_api = isinstance(llm_api, RAGentAugmentedAPIInstance)
                            is_custom_search_tool = tool_helper.is_scheduled_action_tool(tool_name)
                            sanitized_tool_call = tool_helper.sanitize_tool_call(
                                tool_call, active_candidate_context,
                                request_text=getattr(user_input, "text", request_query),
                            )
                            
                            if is_custom_api and is_custom_search_tool:
                                llm_api.set_scheduling_context(request_query, formatted_messages, active_candidate_context, continuity)

                            tool_result = await llm_api.async_call_tool(sanitized_tool_call)
                            parsed_tool_result = tool_helper.parse_tool_results(tool_result)
                            tool_succeeded = MessageHelper.tool_result_succeeded(parsed_tool_result)
                            if is_web_search and tool_succeeded:
                                # Compare evidence, not query wording or ranking. Keep
                                # tools available so the model can change strategy.
                                web_results = {
                                    json.dumps(result, sort_keys=True, default=str)
                                    for result in parsed_tool_result.get("results", [])
                                }
                                new_result_count = len(web_results - seen_web_results)
                                seen_web_results.update(web_results)
                                parsed_tool_result = {**parsed_tool_result, "new_result_count": new_result_count}
                                web_search_guidance = "" if new_result_count else self.entry.translations.prompt(
                                    TRANSLATION_PROMPT_WEB_SEARCH_NO_PROGRESS,
                                )
                            history_candidates = None
                            if is_search_tool:
                                if not tool_succeeded:
                                    failed_signatures.add(call_signature)
                                else:
                                    completed_search_signatures.add(call_signature)
                                result_signature = tool_helper.search_result_signature(parsed_tool_result)
                                if parsed_tool_result.get("status") == "same_as" or result_signature in seen_search_results:
                                    search_loop_blocked = True
                                else:
                                    seen_search_results.add(result_signature)
                                    iteration_progress = True
                            elif tool_succeeded:
                                iteration_progress = True
                                if not is_web_search:
                                    completed_search_signatures.clear()
                                    seen_search_results.clear()

                            if tool_succeeded and is_search_tool:
                                compact_search = "status" in parsed_tool_result
                                if compact_search and is_custom_api:
                                    history_candidates = llm_api.search_history_candidates(parsed_tool_result)
                                    selected_devices, selected_names = llm_api.search_result_context(parsed_tool_result)
                                    added_tools = self._exclude_prohibited_scheduled_request_tools(
                                        ToolExtractor.tools_from_api(llm_api, [
                                            name for name in selected_names if name not in exposed_tool_names
                                        ]), scheduled_request,
                                    )
                                    if added_tools:
                                        tool_list = [*tool_list, *added_tools]
                                        exposed_tool_names.update(tool.name for tool in added_tools)
                                        tool_helper = ToolHelper(self.hass, tool_list)
                                    if selected_names:
                                        available_tools = [name for name in selected_names if name in exposed_tool_names]
                                        if "detail" not in parsed_tool_result:
                                            parsed_tool_result = {**parsed_tool_result, "available_tools": available_tools}
                                        elif not available_tools:
                                            parsed_tool_result = {"status": "detail_error", "error": "Selected tool is not callable for this request"}
                                        else:
                                            # The live schema is already in the tool list.
                                            # Keep one copy, and never trust cached schemas.
                                            detail = parsed_tool_result["detail"]
                                            parsed_tool_result = {**parsed_tool_result, "detail": {
                                                key: value for key, value in detail.items()
                                                if key not in {"parameters", "metadata", "description"}
                                            }}
                                    if selected_devices:
                                        active_candidate_context = tool_helper.merge_candidates(active_candidate_context, selected_devices)
                                        llm_api.refresh_search_candidates(active_candidate_context)
                                if not compact_search:
                                    discovered_tools = parsed_tool_result.get("candidate_tools", [])
                                    discovered_names = list(dict.fromkeys([
                                        candidate["name"] for candidate in discovered_tools
                                        if isinstance(candidate, dict)
                                        and isinstance(candidate.get("name"), str)
                                    ])) if isinstance(discovered_tools, list) else []
                                    requested_tool_search = tool_call.tool_args.get("scope") == "tools"
                                    if requested_tool_search:
                                        missing_names = [
                                            name for name in discovered_names if name not in exposed_tool_names
                                        ]
                                        added_tools = self._exclude_prohibited_scheduled_request_tools(
                                            ToolExtractor.tools_from_api(llm_api, missing_names),
                                            scheduled_request,
                                        )
                                        if added_tools:
                                            tool_list = [*tool_list, *added_tools]
                                            exposed_tool_names.update(tool.name for tool in added_tools)
                                            tool_helper = ToolHelper(self.hass, tool_list)
                                    available_tools = [name for name in discovered_names if name in exposed_tool_names]
                                    parsed_tool_result = {**parsed_tool_result, "available_tools": available_tools}
                                    if requested_tool_search and discovered_names and not available_tools:
                                        parsed_tool_result.update({
                                            "tool_search_status": "no_tools_available",
                                            "fallback_required": True,
                                            "tool_search_message": "No retrieved tools are callable for this request.",
                                        })
                                    discovered_candidates = tool_helper.candidate_devices(parsed_tool_result)
                                    if discovered_candidates:
                                        active_candidate_context = tool_helper.merge_candidates(active_candidate_context, discovered_candidates)
                                        if is_custom_api:
                                            llm_api.refresh_search_candidates(active_candidate_context)
                            elif tool_succeeded and not is_web_search:
                                if is_custom_api:
                                    llm_api.refresh_search_candidates(active_candidate_context, invalidate_results=True)
                                tool_calls_overall.append((tool_call, parsed_tool_result))

                            history_manager.append_message(
                                MessageHelper.create_tool_result_message(
                                    agent_id=user_input.agent_id,
                                    tool_call_id=tool_call.id,
                                    tool_name=tool_name,
                                    result=parsed_tool_result,
                                    candidate_entities=history_candidates,
                                )
                            )
                        except Exception as tool_err:
                            _logger.log_string(logging.ERROR, f"Error executing tool {tool_name}: {MessageHelper.exception_error_text(tool_err)}")
                            tool_result_msg = MessageHelper.create_tool_failure_message(
                                agent_id=user_input.agent_id,
                                tool_call_id=tool_call.id,
                                tool_name=tool_name,
                                error=tool_err,
                            )
                            history_manager.append_message(tool_result_msg)
                            failed_signatures.add(call_signature)
                        finally:
                            timing_logger.log_timed_string(logging.DEBUG, f"Tool call {tool_name} completed")

            except Exception as err:
                _logger.log_string(logging.ERROR, f"There was a problem talking to the backend: {err}")
                intent_response = intent.IntentResponse(language=user_input.language)
                intent_response.async_set_error(intent.IntentResponseErrorCode.FAILED_TO_HANDLE, self.entry.translations.error(TRANSLATION_ERROR_BACKEND))
                return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id)

            if pending_tools:
                added = [tool for name, tool in pending_tools.items() if name not in exposed_tool_names]
                tool_list = [*tool_list, *added]
                exposed_tool_names.update(pending_tools)
                tool_helper = ToolHelper(self.hass, tool_list)
                iteration_progress = True

            history_manager.persist_chat_history(chat_log)

            if not tool_calls_in_iteration:
                final_model_speech = message_content.strip()
                break

            if search_loop_blocked and not iteration_progress:
                stalled_search_iterations += 1
                # Allow one round to revise the search before disabling tools.
                final_response_only = (
                    stalled_search_iterations >= 2 or idx + 2 == max_tool_call_iterations
                )
            else:
                stalled_search_iterations = 0

            if idx + 1 == max_tool_call_iterations:
                intent_response = intent.IntentResponse(language=user_input.language)
                intent_response.async_set_error(intent.IntentResponseErrorCode.FAILED_TO_HANDLE, self.entry.translations.error(TRANSLATION_ERROR_MAX_RETRIES))
                return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id)
            
        intent_response = intent.IntentResponse(language=user_input.language)

        continue_conversation = False
        if final_model_speech:
            intent_response.async_set_speech(final_model_speech)
            has_question = final_model_speech.endswith(("?", "\uff1f"))
            continue_conversation = get_setting_value(CONF_ALLOW_QUESTIONS, self.runtime_options) and has_question
        else:
            intent_response.async_set_speech(self.entry.translations.error(TRANSLATION_ERROR_NO_SPEECH))

        _logger.log_payload("conversation.final_result",
            conversation_id=user_input.conversation_id,
            final_model_speech=final_model_speech,
            tool_calls=tool_calls_overall,
            continue_conversation=continue_conversation,
        )
        return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id, continue_conversation=continue_conversation)
        

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Process the user request"""
        timing_logger = TimingLogger(__name__)

        is_scheduled_request = user_input.text.startswith(RAGENT_SCHEDULED_REQUEST_PREFIX)
        if is_scheduled_request:
            user_input.text = user_input.text.removeprefix(RAGENT_SCHEDULED_REQUEST_PREFIX)

        try:
            scheduled_context = None
            if is_scheduled_request:
                user_input.text, scheduled_context = ScheduledContext.restore(self.hass, self.subentry_id, user_input.agent_id, user_input.text)
            llm_context = user_input.as_llm_context(DOMAIN)
            timing_logger.log_timed_string(level=logging.DEBUG, message="Context prepared")

            session_kwargs = {"context": user_input.context} if _CHAT_SESSION_SUPPORTS_CONTEXT else {}
            with (
                chat_session.async_get_chat_session(
                    self.hass, user_input.conversation_id, **session_kwargs
                ) as session,
                conversation.async_get_chat_log(self.hass, session, user_input) as chat_log,
            ):
                llm_api: llm.APIInstance | None = None

                try:
                    selected_api = get_setting_value(CONF_LLM_HASS_API, self.runtime_options)
                    if selected_api and selected_api != "none":
                        llm_api = await llm.async_get_api(self.hass, resolve_llm_api_id(selected_api), llm_context=llm_context)
                    if isinstance(llm_api, RAGentAugmentedAPIInstance):
                        llm_api.set_conversation_agent_id(user_input.agent_id)
                        llm_api.set_search_scope(self.entry_id,self.subentry_id)
                except HomeAssistantError as err:
                    _logger.log_string(logging.ERROR, f"Error getting LLM API: {err}")
                    intent_response = intent.IntentResponse(language=user_input.language)
                    intent_response.async_set_error(intent.IntentResponseErrorCode.UNKNOWN, self.entry.translations.error(TRANSLATION_ERROR_LLM_API))
                    return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id)

                timing_logger.log_timed_string(level=logging.DEBUG, message="LLM API setup")
                    
                chat_log.llm_api = llm_api
                history_manager = HistoryManager(runtime_options=self.runtime_options)

                retrieval_method = get_setting_value(CONF_RETRIEVAL_METHOD, self.runtime_options)
                min_memories = get_setting_value(CONF_MIN_MEMORIES_TO_EXTRACT, self.runtime_options)
                max_memories = get_setting_value(CONF_MAX_MEMORIES_TO_EXTRACT, self.runtime_options)
                min_devices = get_setting_value(CONF_MIN_DEVICES_TO_EXTRACT, self.runtime_options)
                max_devices = get_setting_value(CONF_MAX_DEVICES_TO_EXTRACT, self.runtime_options)
                min_tools = get_setting_value(CONF_MIN_TOOLS_TO_EXTRACT, self.runtime_options)
                max_tools = get_setting_value(CONF_MAX_TOOLS_TO_EXTRACT, self.runtime_options)
                # A saved minimum must never raise the maximum exposure limit.
                min_memories = min(min_memories, max_memories)
                min_devices = min(min_devices, max_devices)
                min_tools = min(min_tools, max_tools)

                requires_embedding = retrieval_method != RETRIEVAL_METHOD_LEXICAL or max_memories > 0
                current_area, current_floor = self._get_current_device_location(llm_context, scheduled_context)
                current_area_name = current_area.name if current_area else ""
                current_floor_name = current_floor.name if current_floor else ""

                retriever = ConversationRetriever(self.hass, self.entry, self.entry_id, self.subentry_id, self.subentry)
                retrieval_query = scheduled_context.retrieval_query(user_input.text) if scheduled_context else user_input.text

                query_embedding: QueryEmbedding | None = None
                if requires_embedding:
                    query_embedding = QueryEmbedding(
                        lambda: self._async_embed_retrieval_text(
                            HistoryRetriever.build_retrieval_text(retrieval_query)
                        )
                    )

                continuity = scheduled_context.retrieval_continuity() if scheduled_context else ContinuityContext()
                if not is_scheduled_request:
                    continuity = await self._async_build_continuity_context(history_manager, chat_log, query_embedding)

                _logger.log_payload(
                    event="conversation.retrieval_request",
                    conversation_id=user_input.conversation_id, 
                    user_text=user_input.text, 
                    retrieval_query=retrieval_query, 
                    retrieval_method=retrieval_method, 
                    configured_device_range=(
                        get_setting_value(CONF_MIN_DEVICES_TO_EXTRACT, self.runtime_options),
                        get_setting_value(CONF_MAX_DEVICES_TO_EXTRACT, self.runtime_options)
                    ),
                    configured_tool_range=(
                        get_setting_value(CONF_MIN_TOOLS_TO_EXTRACT, self.runtime_options),
                        get_setting_value(CONF_MAX_TOOLS_TO_EXTRACT, self.runtime_options)
                    ),
                    configured_memory_range=(min_memories, max_memories),
                    current_area_name=current_area_name, 
                    current_floor_name=current_floor_name,
                    is_scheduled_request=is_scheduled_request, 
                    continuity=continuity
                )

                async with asyncio.TaskGroup() as retrieval_tasks:
                    memory_task = retrieval_tasks.create_task(
                        retriever.async_retrieve_memories(
                            query_embedding,
                            minimum=min_memories,
                            maximum=max_memories,
                        )
                    ) if max_memories > 0 else None

                    device_task = retrieval_tasks.create_task(
                            retriever.async_retrieve_devices(
                                query_embedding,
                                retrieval_query,
                                minimum=min_devices,
                                maximum=max_devices,
                                continuity=continuity,
                                retrieval_method=retrieval_method,
                                current_area=current_area_name,
                                current_floor=current_floor_name,
                            )
                    ) if max_devices > 0 else None

                    tool_task = retrieval_tasks.create_task(
                        retriever.async_retrieve_tools(
                            query_embedding,
                            retrieval_query,
                            minimum=min_tools,
                            maximum=max_tools,
                            retrieval_method=retrieval_method,
                            llm_api=llm_api,
                            continuity=continuity,
                        )
                    ) if llm_api else None
                
                retrieved_memories = memory_task.result() if memory_task else []
                retrieved_devices = device_task.result() if device_task else []
                retrieved_tools = tool_task.result() if tool_task else []
                if (isinstance(llm_api, RAGentAugmentedAPIInstance) and max_tools >= 2
                        and retriever.follow_up_devices and not continuity.latest_target_groups):
                    # A room-only reply can identify a target without restating
                    # the action. Keep both power directions available for it.
                    domains = {domain for device in retriever.follow_up_devices for domain in device.domain or ()}
                    if any(self.hass.services.has_service(domain, "turn_on")
                           or self.hass.services.has_service(domain, "turn_off") for domain in domains):
                        excluded = set(get_setting_value(CONF_EXCLUDED_TOOLS, self.runtime_options) or ())
                        power = ToolExtractor.tools_from_api(llm_api, [
                            tool.name for tool in llm_api.tools if is_native_power_tool(tool)
                            and tool.name not in excluded and tool.name.rsplit("__", 1)[-1] not in excluded
                        ])
                        required = [tool for tool in retrieved_tools if tool.name in RAGENT_PREFIXED_REQUIRED_TOOL_NAMES]
                        optional = {tool.name: tool for tool in [*power, *retrieved_tools]
                                    if tool.name not in RAGENT_PREFIXED_REQUIRED_TOOL_NAMES}
                        retrieved_tools = [*required, *list(optional.values())[:int(max_tools)]]
                retrieved_tools = self._exclude_prohibited_scheduled_request_tools(retrieved_tools, is_scheduled_request)

                timing_logger.log_timed_string(level=logging.DEBUG, message="Retrieval completed")
                _logger.log_payload(
                    event="conversation.retrieval_result",
                    conversation_id=user_input.conversation_id,
                    retrieval_query=retrieval_query,
                    devices=retrieved_devices, tools=retrieved_tools,
                    memories=retrieved_memories, continuity=continuity,
                )

                device_list = []
                for device in retrieved_devices:
                    if not async_should_expose(self.hass, "conversation", device.id):
                        continue
                    st = self.hass.states.get(device.id)
                    if st is None:
                        continue

                    device_list.append(replace(
                        device, state=st.state,
                        attributes=Device.clean_attributes(device.domain, st.attributes),
                    ))

                candidate_context = self._candidate_context_from_devices(device_list)
                _logger.log_payload("conversation.prompt_context",
                    conversation_id=user_input.conversation_id,
                    devices=device_list, memories=retrieved_memories,
                    continuity=continuity, candidate_context=candidate_context,
                )
                if isinstance(llm_api, RAGentAugmentedAPIInstance):
                    llm_api.set_search_context(
                        latest_request=retrieval_query,
                        area=current_area_name,
                        floor=current_floor_name,
                        candidates=candidate_context,
                    )

                rendered_prompts = await self._async_render_prompts(
                    device_list,
                    retrieved_memories,
                    area_name=current_area_name,
                    floor_name=current_floor_name,
                    is_scheduled_request=is_scheduled_request,
                    scheduled_context=scheduled_context,
                    web_search_enabled=any(
                        tool.name == RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGENT_WEB_SEARCH_TOOL_NAME]
                        for tool in retrieved_tools
                    ),
                )
                timing_logger.log_timed_string(level=logging.DEBUG, message="Rule and state prompt rendering")

                if rendered_prompts is None:
                    intent_response = intent.IntentResponse(language=user_input.language)
                    intent_response.async_set_error(intent.IntentResponseErrorCode.UNKNOWN, self.entry.translations.error(TRANSLATION_ERROR_TEMPLATE))
                    return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id)

                rule_prompt_content, state_prompt_content = rendered_prompts
                follow_up_ids = {device.id for device in retriever.follow_up_devices}
                follow_up_targets = [device.id for device in device_list if device.id in follow_up_ids]
                reading_ids = {device.id for device in retriever.reading_reference_devices}
                reading_targets = [device.id for device in device_list if device.id in reading_ids]
                if reading_targets:
                    state_prompt_content += "\n\n" + self.entry.translations.prompt(
                        TRANSLATION_PROMPT_READING_REFERENCES,
                    ).format(targets=", ".join(reading_targets))
                if follow_up_targets:
                    state_prompt_content += "\n\n" + self.entry.translations.prompt(
                        TRANSLATION_PROMPT_FOLLOW_UP_DEVICES,
                    ).format(targets=", ".join(follow_up_targets))
                if retriever.missing_requested_areas:
                    state_prompt_content += "\n\n" + self.entry.translations.prompt(
                        TRANSLATION_PROMPT_MISSING_AREAS,
                    ).format(areas=", ".join(sorted(retriever.missing_requested_areas)))
                if continuity.latest_target_groups:
                    recent_actions = [{
                        "tool": group.tool,
                        "entities": group.entities[:4],
                        **({"other_entities": len(group.entities) - 4} if len(group.entities) > 4 else {}),
                        **{field: getattr(group, field)[:4] for field in ("areas", "floors", "domains") if getattr(group, field)},
                    } for group in continuity.latest_target_groups[:4]]
                    state_prompt_content += "\n\n" + self.entry.translations.prompt(
                        TRANSLATION_PROMPT_RECENT_ACTIONS,
                    ).format(actions=json.dumps(recent_actions, ensure_ascii=False, separators=(",", ":")))
                if _retrieval_summary_logger.is_enabled_for(logging.DEBUG):
                    _retrieval_summary_logger.log_payload(
                        "retrieval.summary", level=logging.DEBUG,
                        conversation_id=user_input.conversation_id,
                        request=user_input.text,
                        devices=[device.id for device in device_list],
                        follow_up_targets=follow_up_targets,
                        reading_reference_targets=reading_targets,
                        tools=[tool.name for tool in retrieved_tools],
                        tool_schema_characters=sum(len(json.dumps(tool.to_tool_dict(), ensure_ascii=False)) for tool in retrieved_tools),
                        rule_characters=len(rule_prompt_content), state_characters=len(state_prompt_content),
                    )
                history_manager.build_prompt_history(
                    chat_log,
                    user_input,
                    rule_prompt_content,
                    state_prompt_content,
                    relevant_turn_keys=continuity.selected_turn_keys,
                    combined_prompt=get_setting_value(CONF_PROMPT_LAYOUT, self.runtime_options) == PROMPT_LAYOUT_COMBINED,
                )

                if _logger.is_enabled_for(TRACE):
                    _logger.log_payload(
                        event="conversation.size_breakdown",
                        data={
                            "rule_prompt": len(rule_prompt_content),
                            "state_prompt": len(state_prompt_content),
                            "devices": len(json.dumps(
                                [device.to_dict() for device in device_list],
                                ensure_ascii=False,
                                default=str,
                            )),
                            "memories": len(json.dumps(
                                [memory.to_dict() for memory in retrieved_memories],
                                ensure_ascii=False,
                                default=str,
                            )),
                            "continuity_turns": len(continuity.selected_turn_keys),
                            "history": sum(
                                len(str(getattr(message, "content", "") or ""))
                                for message in history_manager.message_history[
                                    1:-1 if get_setting_value(CONF_PROMPT_LAYOUT, self.runtime_options) == PROMPT_LAYOUT_COMBINED else -2
                                ]
                            ),
                        },
                    )

                timing_logger.log_timed_string(level=logging.DEBUG, message="Prompt history prepared")

                result = await self._async_prompt_model(
                    llm_api,
                    user_input,
                    retrieved_tools,
                    chat_log,
                    history_manager,
                    candidate_context,
                    retrieval_query,
                    continuity,
                    scheduled_request=is_scheduled_request,
                )
                timing_logger.log_timed_string(level=logging.DEBUG, message="Model and tool processing")
                return result
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Unexpected error in async_process: {err}")
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(intent.IntentResponseErrorCode.FAILED_TO_HANDLE, self.entry.translations.error(TRANSLATION_ERROR_UNEXPECTED))
            return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id)

    @staticmethod
    def build_base_prompt_template(translations: RAGentTranslations, prompt_template: str) -> str:
        """Build a prompt template from the selected translation file."""
        prompt_template = prompt_template.replace("<persona_prompt>", translations.prompt(TRANSLATION_PROMPT_PERSONA))
        prompt_template = prompt_template.replace("<area_prompt>", translations.prompt(TRANSLATION_PROMPT_AREAS))
        prompt_template = prompt_template.replace("<devices_prompt>", translations.prompt(TRANSLATION_PROMPT_DEVICES))
        prompt_template = prompt_template.replace("<memories_context_prompt>", translations.prompt(TRANSLATION_PROMPT_MEMORIES))
        prompt_template = prompt_template.replace("<instruction_prompt>", translations.prompt(TRANSLATION_PROMPT_INSTRUCTIONS))
        prompt_template = prompt_template.replace("<web_search_prompt>", translations.prompt(TRANSLATION_PROMPT_WEB_SEARCH))
        return prompt_template
