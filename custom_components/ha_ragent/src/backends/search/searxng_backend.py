from typing import Any

from aiohttp import ClientError, ClientTimeout
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from yarl import URL

from custom_components.ha_ragent.src.backends.search.base_backend import (
    ABaseSearchBackend,
    SearchBackendError,
)
from custom_components.ha_ragent.src.const import (
    CONF_SEARCH_HOST,
    CONF_SEARCH_PORT,
    CONF_SEARCH_SSL,
    TOOL_RESULT_MAX_TEXT,
)
from custom_components.ha_ragent.src.models.search.search_result import SearchResult
from custom_components.ha_ragent.src.utils import get_setting_value


class SearxngBackend(ABaseSearchBackend):
    """Search a configured SearXNG instance using its JSON API."""

    _timeout = ClientTimeout(total=10)
    _max_results = 5

    def __init__(self, hass: HomeAssistant, client_options: dict[str, Any]) -> None:
        super().__init__(hass, client_options)
        host = get_setting_value(CONF_SEARCH_HOST, client_options) or ""
        port = get_setting_value(CONF_SEARCH_PORT, client_options)
        try:
            host = host.strip()
            if (
                not host or any(character in host for character in "/?#@")
                or type(port) is not int or not 1 <= port <= 65535
            ):
                raise ValueError
            base_url = URL.build(
                scheme="https" if get_setting_value(CONF_SEARCH_SSL, client_options) else "http",
                host=host, port=port,
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise SearchBackendError("Enter a valid SearXNG hostname and port.") from error
        self._search_url = base_url / "search"

    @classmethod
    async def async_validate_connection(
        cls, hass: HomeAssistant, client_options: dict[str, Any],
    ) -> str | None:
        try:
            await cls(hass, client_options).async_search("searxng")
        except SearchBackendError as error:
            return str(error)
        return None

    async def async_search(
        self, query: str, *, category: str | None = None, time_range: str | None = None,
    ) -> list[SearchResult]:
        session = async_get_clientsession(self._hass)
        params = {"q": query, "format": "json"}
        if category is not None:
            params["categories"] = category
        if time_range is not None:
            params["time_range"] = time_range
        try:
            async with session.get(
                self._search_url,
                params=params,
                timeout=self._timeout,
                allow_redirects=False,
            ) as response:
                if response.status == 403:
                    raise SearchBackendError(
                        "SearXNG returned HTTP 403. Check access and enable JSON in search.formats."
                    )
                if response.status != 200:
                    raise SearchBackendError(f"SearXNG returned HTTP {response.status}.")
                payload = await response.json()
        except (ClientError, TimeoutError, ValueError) as error:
            raise SearchBackendError("Could not get a JSON response from SearXNG.") from error

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise SearchBackendError("SearXNG returned an invalid search response.")

        results: list[SearchResult] = []
        for item in payload["results"]:
            if not isinstance(item, dict):
                continue
            url, title, snippet = item.get("url"), item.get("title"), item.get("content")
            if (
                not isinstance(url, str)
                or not url.startswith(("https://", "http://"))
                or len(url) > TOOL_RESULT_MAX_TEXT
                or not isinstance(title, str)
            ):
                continue
            results.append(SearchResult(
                title=title[:200],
                url=url,
                snippet=snippet[:500] if isinstance(snippet, str) else "",
                published_at=(
                    item["publishedDate"][:80] if isinstance(item.get("publishedDate"), str) else None
                ),
            ))
            if len(results) == self._max_results:
                break
        return results
