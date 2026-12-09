from __future__ import annotations

from typing import Any, List

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm

from custom_components.ha_ragent.src.const import (
    DOMAIN,
    RAGENT_LLM_API_ID,
    RAGENT_LLM_API_NAME,
    RAGENT_PREFIXED_TOOL_NAMES_BY_NAME,
    RAGENT_TOOL_NAMES_BY_PREFIXED_NAME,
    RAGENT_TOOL_NAME_ALIASES,
)
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.translation import RAGentTranslations
from custom_components.ha_ragent.src.homeassistant.tools.base_tool import RAGentTool

from custom_components.ha_ragent.src.homeassistant.tools.planned_action import RAGentPlannedActionTool
from custom_components.ha_ragent.src.homeassistant.tools.cancel_all_planned_actions import RAGentCancelAllPlannedActionsTool
from custom_components.ha_ragent.src.homeassistant.tools.list_planned_actions import RAGentListPlannedActionsTool
from custom_components.ha_ragent.src.homeassistant.tools.search_tools import RAGentSemanticSearchTool
from custom_components.ha_ragent.src.homeassistant.tools.forget_fact import RAGentForgetTool
from custom_components.ha_ragent.src.homeassistant.tools.remember_fact import RAGentRememberTool
from custom_components.ha_ragent.src.homeassistant.tools.web_search import RAGentWebSearchTool
from custom_components.ha_ragent.src.homeassistant.helpers.power_targets import async_call_power_tool, is_native_power_tool


def resolve_llm_api_id(api_id: str) -> str:
    """Route the built-in Assist selection through the HA-RAGent API."""
    assist_api_id = getattr(llm, "LLM_API_ASSIST", "assist")
    return RAGENT_LLM_API_ID if api_id == assist_api_id else api_id


def tool_translation_key(tool: Any) -> str:
    """Use bundled descriptions only for tools that own those translations."""
    while isinstance(tool, getattr(llm, "NamespacedTool", ())):
        tool = tool.tool
    if isinstance(tool, RAGentTool):
        return RAGENT_TOOL_NAMES_BY_PREFIXED_NAME.get(tool.name, tool.name)
    if isinstance(tool, getattr(llm, "IntentTool", ())):
        return tool.intent_type
    return ""


class RAGentAugmentedAPIInstance(llm.APIInstance):
    def __init__(
        self,
        hass: HomeAssistant,
        wrapped_api: llm.APIInstance,
        entry_id: str,
        subentry_id: str,
        llm_context: llm.LLMContext,
        agent_id: str
    ) -> None:
        self.hass = hass
        self.llm_context = llm_context
        entry = hass.data.get(DOMAIN, {}).get(entry_id)
        translations = getattr(entry, "translations", None)
        translations = translations or RAGentTranslations(llm_context.language or "en")
        self.translations = translations
        self._scheduling_area = ""
        self._scheduling_floor = ""
        self._wrapped_api = wrapped_api
        self.prompt = getattr(wrapped_api, "prompt", "")
        self.custom_serializer = getattr(wrapped_api, "custom_serializer", None)
        wrapped_tools = list(getattr(wrapped_api, "tools", []) or [])
        scoped_search_tool = RAGentSemanticSearchTool(hass, entry_id, subentry_id, llm_context.language)
        planned_action_tool = RAGentPlannedActionTool(
            hass,
            subentry_id=subentry_id,
            agent_id=agent_id,
            context=llm_context.context,
            language=llm_context.language,
            device_id=llm_context.device_id
        )
        cancel_all_planned_actions_tool = RAGentCancelAllPlannedActionsTool(hass, subentry_id, llm_context.language)
        list_planned_actions_tool = RAGentListPlannedActionsTool(hass, subentry_id, llm_context.language)
        remember_tool = RAGentRememberTool(hass, entry_id, subentry_id, llm_context.language)
        forget_tool = RAGentForgetTool(hass, entry_id, subentry_id, llm_context.language)
        self.tools = []
        for tool in wrapped_tools:
            tool_name = getattr(tool, "name", None)
            if tool_name == RAGentSemanticSearchTool.name:
                self.tools.append(scoped_search_tool)
            elif self._is_tool_name(tool_name, RAGentPlannedActionTool.name):
                self.tools.append(planned_action_tool)
            elif self._is_tool_name(tool_name, RAGentCancelAllPlannedActionsTool.name):
                self.tools.append(cancel_all_planned_actions_tool)
            elif self._is_tool_name(tool_name, RAGentListPlannedActionsTool.name):
                self.tools.append(list_planned_actions_tool)
            elif tool_name == RAGentRememberTool.name:
                self.tools.append(remember_tool)
            elif tool_name == RAGentForgetTool.name:
                self.tools.append(forget_tool)
            else:
                if (key := tool_translation_key(tool)) and translations.has_tool(key):
                    tool.description = translations.tool(key)
                self.tools.append(tool)

        if RAGentAugmentedAPIInstance._check_if_tool_exists(RAGentSemanticSearchTool.name, wrapped_tools):
            self.tools.append(scoped_search_tool)
        if RAGentAugmentedAPIInstance._check_if_tool_exists(RAGentPlannedActionTool.name, wrapped_tools):
            self.tools.append(planned_action_tool)
        if RAGentAugmentedAPIInstance._check_if_tool_exists(RAGentCancelAllPlannedActionsTool.name, wrapped_tools):
            self.tools.append(cancel_all_planned_actions_tool)
        if RAGentAugmentedAPIInstance._check_if_tool_exists(RAGentListPlannedActionsTool.name, wrapped_tools):
            self.tools.append(list_planned_actions_tool)
        if RAGentAugmentedAPIInstance._check_if_tool_exists(RAGentRememberTool.name, wrapped_tools):
            self.tools.append(remember_tool)
        if RAGentAugmentedAPIInstance._check_if_tool_exists(RAGentForgetTool.name, wrapped_tools):
            self.tools.append(forget_tool)

        for tool in self.tools:
            if isinstance(
                tool,
                (
                    RAGentSemanticSearchTool,
                    RAGentPlannedActionTool,
                    RAGentCancelAllPlannedActionsTool,
                    RAGentListPlannedActionsTool,
                    RAGentRememberTool,
                    RAGentForgetTool,
                ),
            ):
                tool.name = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[tool.name]
        self._set_web_search_tool(entry, translations)

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attributes to the wrapped API instance."""
        return getattr(self._wrapped_api, name)

    @staticmethod
    def _is_tool_name(actual_name: str | None, canonical_name: str) -> bool:
        actual_base_name = str(actual_name or "").removeprefix(f"{DOMAIN}__")
        return actual_base_name in (
            canonical_name,
            *RAGENT_TOOL_NAME_ALIASES.get(canonical_name, ()),
        )

    @staticmethod
    def _check_if_tool_exists(tool_name: str, tool_list: List) -> bool:
        return not any(
            RAGentAugmentedAPIInstance._is_tool_name(getattr(tool, "name", None), tool_name)
            for tool in tool_list
        )

    def set_conversation_agent_id(self, agent_id: str) -> None:
        """Bind delayed actions to the conversation entity handling this turn."""
        for tool in self.tools:
            if isinstance(tool, RAGentPlannedActionTool):
                tool.agent_id = agent_id

    def set_search_scope(self, entry_id: str, subentry_id: str) -> None:
        """Bind scoped custom tools to the RAGent configuration handling this turn."""
        entry = self.hass.data.get(DOMAIN, {}).get(entry_id)
        translations = getattr(entry, "translations", None)
        if translations is not None:
            self.translations = translations
        for tool in self.tools:
            if translations is not None and isinstance(tool, RAGentTool):
                tool.translations = translations
                tool.description = translations.tool(tool_translation_key(tool))
            if isinstance(tool, RAGentSemanticSearchTool):
                tool.entry_id = entry_id
                tool.subentry_id = subentry_id
                tool.reset_turn()
            elif isinstance(tool, (RAGentRememberTool, RAGentForgetTool)):
                tool.entry_id = entry_id
                tool.subentry_id = subentry_id
            elif isinstance(tool, (RAGentPlannedActionTool, RAGentListPlannedActionsTool, RAGentCancelAllPlannedActionsTool)):
                tool.subentry_id = subentry_id
        self._set_web_search_tool(entry, translations or RAGentTranslations(self.llm_context.language or "en"))

    def _set_web_search_tool(self, entry: Any, translations: RAGentTranslations) -> None:
        """Expose web search for the currently scoped integration entry."""
        tool_name = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGentWebSearchTool.name]
        self.tools[:] = [tool for tool in self.tools if tool.name != tool_name]
        if (backend := getattr(entry, "search_backend", None)) is not None:
            tool = RAGentWebSearchTool(backend, translations)
            tool.name = tool_name
            self.tools.append(tool)

    def set_search_context(
        self,
        *,
        latest_request: str = "",
        area: str = "",
        floor: str = "",
        candidates: list[dict[str, object]] | None = None,
    ) -> None:
        """Bind trusted request context to semantic-search tools."""
        self._scheduling_area = area
        self._scheduling_floor = floor
        for tool in self.tools:
            if isinstance(tool, RAGentSemanticSearchTool):
                tool.set_search_context(
                    latest_request=latest_request,
                    area=area,
                    floor=floor,
                    candidates=candidates,
                )


    def set_scheduling_context(self, request: str, messages: list[dict], candidates: list[dict], continuity: ContinuityContext) -> None:
        """Supply runtime context directly; the model only specifies the action."""
        for tool in self.tools:
            if isinstance(tool, RAGentPlannedActionTool):
                tool.set_scheduling_context(
                    request=request, messages=messages, candidates=candidates,
                    area=self._scheduling_area, floor=self._scheduling_floor,
                    continuity=continuity,
                )

    def refresh_search_candidates(
        self, candidates: list[dict[str, object]], *, invalidate_results: bool = False,
    ) -> None:
        """Replace semantic-search candidates for the active turn."""
        for tool in self.tools:
            if isinstance(tool, RAGentSemanticSearchTool):
                if invalidate_results:
                    tool.invalidate_results()
                tool.refresh_candidates(candidates)


    def requested_capabilities(self) -> list[dict[str, object]]:
        """Return structured operations from the latest semantic search."""
        for tool in self.tools:
            if isinstance(tool, RAGentSemanticSearchTool):
                if tool.requested_capabilities:
                    return tool.requested_capabilities
        return []

    def search_result_context(self, result: dict) -> tuple[list[dict], list[str]]:
        """Resolve device matches and selected tool schemas for execution."""
        for tool in self.tools:
            if isinstance(tool, RAGentSemanticSearchTool):
                return tool.result_context(result)
        return [], []

    def search_history_candidates(self, result: dict) -> dict[str, str]:
        """Resolve search candidate identities for history, without exposing details."""
        for tool in self.tools:
            if isinstance(tool, RAGentSemanticSearchTool):
                return tool.history_candidate_entities(result)
        return {}

    async def async_call_tool(self, tool_input: llm.ToolInput) -> Any:
        """Intercept calls to RAGent tools and delegate to the appropriate tool instance."""
        custom_tool_names = set(RAGENT_TOOL_NAMES_BY_PREFIXED_NAME)
        if tool_input.tool_name in custom_tool_names:
            for tool in self.tools:
                if tool.name == tool_input.tool_name:
                    return await tool.async_call(
                        self.hass,
                        llm.ToolInput(
                            tool_name=RAGENT_TOOL_NAMES_BY_PREFIXED_NAME[tool_input.tool_name],
                            tool_args=tool_input.tool_args,
                            id=tool_input.id,
                            external=tool_input.external,
                        ),
                        self.llm_context,
                    )
            if tool_input.tool_name == RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[RAGentWebSearchTool.name]:
                raise HomeAssistantError("Web search is not available for this agent.")

        tool = next((tool for tool in self.tools if tool.name == tool_input.tool_name), None)
        if is_native_power_tool(tool):
            return await async_call_power_tool(self.hass, self.llm_context, tool_input, self._wrapped_api.async_call_tool)
        return await self._wrapped_api.async_call_tool(tool_input)

class RAGentLLMAPI(llm.API):
    def __init__(self, hass: HomeAssistant) -> None:
        super().__init__(hass=hass, id=RAGENT_LLM_API_ID, name=RAGENT_LLM_API_NAME)

    async def async_get_api_instance(self, llm_context: llm.LLMContext, *args: Any, **kwargs: Any) -> llm.APIInstance:
        await RAGentTranslations.async_create(self.hass, llm_context.language or "en")
        assist_api = await llm.async_get_api(self.hass, getattr(llm, "LLM_API_ASSIST", "assist"), llm_context=llm_context)
        return RAGentAugmentedAPIInstance(
            self.hass,
            assist_api,
            entry_id="",
            subentry_id="",
            llm_context=llm_context,
            agent_id=None
        )
