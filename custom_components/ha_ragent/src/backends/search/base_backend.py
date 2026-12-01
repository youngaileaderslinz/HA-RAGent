from abc import ABC, abstractmethod
from typing import Any

from homeassistant.core import HomeAssistant

from custom_components.ha_ragent.src.models.search.search_result import SearchResult


class SearchBackendError(Exception):
    """The search provider could not complete the request."""


class ABaseSearchBackend(ABC):
    """Interface for web search providers."""

    def __init__(self, hass: HomeAssistant, client_options: dict[str, Any]) -> None:
        self._hass = hass

    @classmethod
    @abstractmethod
    async def async_validate_connection(
        cls, hass: HomeAssistant, client_options: dict[str, Any],
    ) -> str | None:
        """Return an error message if the configured provider is unavailable."""

    @abstractmethod
    async def async_search(
        self, query: str, *, category: str | None = None, time_range: str | None = None,
    ) -> list[SearchResult]:
        """Return search results or raise SearchBackendError."""
