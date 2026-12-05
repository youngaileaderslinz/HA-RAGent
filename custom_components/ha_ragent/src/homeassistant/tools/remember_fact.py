from __future__ import annotations

import probatio
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
from custom_components.ha_ragent.src.homeassistant.tools.base_tool import RAGentTool
from custom_components.ha_ragent.src.const import RAGENT_REMEMBER_TOOL_NAME, TRANSLATION_ERROR_MEMORY_EMPTY, TRANSLATION_ERROR_MEMORY_TOO_LONG, TRANSLATION_ERROR_MEMORY_STORE
from custom_components.ha_ragent.src.homeassistant.helpers.memory_manager import MemoryManager
from custom_components.ha_ragent.src.translation import RAGentTranslations
from custom_components.ha_ragent.src.models.embedding.tool_metadata import ToolMetadata


class RAGentRememberTool(RAGentTool):
    name = RAGENT_REMEMBER_TOOL_NAME
    metadata = ToolMetadata(canonical_action="remember")
    parameters = probatio.Schema({probatio.Required("memory"): probatio.All(str, probatio.Length(min=1, max=1000))})

    def __init__(self, hass: HomeAssistant, entry_id: str, subentry_id: str, language: str | None = None) -> None:
        self.hass, self.entry_id, self.subentry_id = hass, entry_id, subentry_id
        self.translations = RAGentTranslations(language or "en")
        self.description = self.translations.tool(RAGENT_REMEMBER_TOOL_NAME)

    async def _async_call(self, tool_input: llm.ToolInput, *args, **kwargs) -> dict[str, object]:
        content = MemoryManager.normalize_content(str(tool_input.tool_args.get("memory", "")))
        if not content:
            return {"success": False, "error": self.translations.error(TRANSLATION_ERROR_MEMORY_EMPTY)}

        if len(content) > 1000:
            return {"success": False, "error": self.translations.error(TRANSLATION_ERROR_MEMORY_TOO_LONG)}

        memory = await MemoryManager(self.hass, self.entry_id, self.subentry_id).async_remember(content)
        if memory is None:
            return {"success": False, "error": self.translations.error(TRANSLATION_ERROR_MEMORY_STORE)}
        return {"success": True, "memory_id": memory.id, "memory": memory.content}
