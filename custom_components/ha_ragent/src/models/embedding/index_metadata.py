from dataclasses import dataclass, field
import json
from typing import TypedDict


class SearchTranslation(TypedDict, total=False):
    name: str
    area: str
    floor: str
    action: str
    description: str
    aliases: list[str]
    examples: list[str]


@dataclass(kw_only=True)
class IndexMetadata:
    source_hash: str = ""
    language: str = ""
    config_revision: str = ""
    translation: SearchTranslation = field(default_factory=SearchTranslation)
    translation_pending: bool = False

    def index_fields(self) -> dict:
        if not self.source_hash and not self.translation:
            return {}
        return {
            "source_hash": self.source_hash,
            "language": self.language,
            "config_revision": self.config_revision,
            "translation": json.dumps(self.translation, ensure_ascii=False),
            "translation_pending": self.translation_pending,
        }

    @staticmethod
    def read_index_fields(data: dict) -> dict:
        return {
            "source_hash": data.get("source_hash", ""),
            "language": data.get("language", ""),
            "config_revision": data.get("config_revision", ""),
            "translation": json.loads(data.get("translation") or "{}"),
            "translation_pending": bool(data.get("translation_pending")),
        }

    @property
    def search_terms(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            term for value in self.translation.values()
            for term in (value if isinstance(value, list) else [value]) if term
        ))
