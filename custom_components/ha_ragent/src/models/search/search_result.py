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

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "snippet": self.snippet}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchResult:
        return cls(title=data["title"], url=data["url"], snippet=data["snippet"])
