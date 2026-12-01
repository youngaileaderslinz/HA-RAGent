from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from custom_components.ha_ragent.src.models.base.serializeable_model import SerializableModel


@dataclass(frozen=True)
class SearchResult(SerializableModel):
    """A web search result in the format shared by search providers."""

    title: str
    url: str
    snippet: str
    published_at: str | None = None

    def to_dict(self) -> dict[str, str]:
        result = {"title": self.title, "url": self.url, "snippet": self.snippet}
        if self.published_at is not None:
            result["published_at"] = self.published_at
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchResult:
        return cls(
            title=data["title"], url=data["url"], snippet=data["snippet"],
            published_at=data.get("published_at"),
        )
