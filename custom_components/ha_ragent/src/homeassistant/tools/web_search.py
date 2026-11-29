from __future__ import annotations

import probatio
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm

from custom_components.ha_ragent.src.backends.search.base_backend import ABaseSearchBackend, SearchBackendError
from custom_components.ha_ragent.src.const import (
    RAGENT_WEB_SEARCH_TOOL_NAME,
    TRANSLATION_ERROR_WEB_SEARCH,
    TRANSLATION_ERROR_WEB_SEARCH_QUERY,
)
from custom_components.ha_ragent.src.homeassistant.tools.base_tool import RAGentTool
from custom_components.ha_ragent.src.translation import RAGentTranslations


class RAGentWebSearchTool(RAGentTool):
    """Find public web sources through the configured search backend."""

    name = RAGENT_WEB_SEARCH_TOOL_NAME
    _max_query_chars = 500
    parameters = probatio.Schema({
        probatio.Required("query", description="Search terms for the public web."): probatio.All(
            str, probatio.Length(min=1, max=_max_query_chars), probatio.Match(r"^\s*\S"),
        ),
    })

    def __init__(self, backend: ABaseSearchBackend, translations: RAGentTranslations) -> None:
        self.backend = backend
        self.translations = translations
        self.description = translations.tool(self.name)

    async def async_call(
        self, hass: HomeAssistant, tool_input: llm.ToolInput, llm_context: llm.LLMContext,
    ) -> llm.ToolResult | dict[str, object]:
        try:
            return await super().async_call(hass, tool_input, llm_context)
        except probatio.Invalid:
            return self._tool_result({
                "status": "validation_error",
                "error": self.translations.error(TRANSLATION_ERROR_WEB_SEARCH_QUERY, max_chars=self._max_query_chars),
            })

    async def _async_call(self, tool_input: llm.ToolInput) -> dict[str, object]:
        query = tool_input.tool_args["query"].strip()
        try:
            results = await self.backend.async_search(query)
        except SearchBackendError:
            return {
                "success": False,
                "status": "retrieval_error",
                "error": self.translations.error(TRANSLATION_ERROR_WEB_SEARCH),
            }
        return {"success": True, "results": [result.to_dict() for result in results]}
