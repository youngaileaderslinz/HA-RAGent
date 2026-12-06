"""Registered names for bilingual development fixtures, never retrieval rules."""

import json
from pathlib import Path


METADATA = json.loads(Path(__file__).with_name("aliases.json").read_text(encoding="utf-8"))


def entity_aliases(name: str, area: str) -> list[str]:
    """Keep the English type and German short/scoped names for every fixture."""
    kind = name.removeprefix(f"{area} ")
    translated = METADATA["types"].get(kind, ())
    rooms = METADATA["areas"].get(area, ())
    return list(dict.fromkeys([
        kind, *translated,
        *(f"{label} {METADATA['area_phrases'][area]}" for label in translated if area in METADATA["area_phrases"]),
        *(f"{room} {label}" for room in rooms for label in translated),
        *(f"{label} {room}" for room in rooms for label in translated),
    ]))
