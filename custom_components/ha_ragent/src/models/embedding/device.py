import json
from typing import List, Dict, Any
from dataclasses import dataclass

from custom_components.ha_ragent.src.const import DEVICE_ATTRIBUTES_MAX_JSON_LENGTH, DEVICE_ATTRIBUTES_TO_EXCLUDE
from custom_components.ha_ragent.src.models.base.serializeable_model import SerializableModel
from custom_components.ha_ragent.src.models.base.embeddable_model import EmbeddableModel
from .index_metadata import IndexMetadata
from custom_components.ha_ragent.src.translation import RAGentTranslations

@dataclass
class Device(IndexMetadata, SerializableModel, EmbeddableModel):
    id: str
    friendly_name: str
    area_name: str
    floor_name: str
    domain: List[str] = None
    device_labels: List[str] = None
    services: List[str] = None
    aliases: List[str] = None
    unit_of_measurement: str = None
    device_class: str = None

    # Loaded from current state not used for embedding
    state: str = None
    attributes: Dict[str, Any] = None
    area_aliases: List[str] = None
    floor_aliases: List[str] = None

    @property
    def index_id(self) -> str:
        return self.id

    def _prompt_data(self) -> dict[str, Any]:
        """Keep current device facts without duplicate attributes."""
        attributes = self._exclude_null_values(self.attributes or {})
        unit = attributes.pop("unit_of_measurement", self.unit_of_measurement)
        device_class = attributes.pop("device_class", self.device_class)
        attributes.pop("friendly_name", None)
        return {
            "id": self.id,
            "friendly_name": self.friendly_name,
            "aliases": self.aliases,
            "domain": self.domain,
            "device_class": device_class,
            "floor_name": self.floor_name,
            "area_name": self.area_name,
            "area_aliases": self.area_aliases,
            "floor_aliases": self.floor_aliases,
            "state": self.state,
            "unit_of_measurement": unit,
            "current_temperature": attributes.get("current_temperature"),
            "setpoint": attributes.get("temperature") if self.id.startswith("climate.") else None,
            "attributes": attributes,
            "device_labels": self.device_labels,
            "services": self.services
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the device."""
        return {
            **self.index_fields(),
            "device_id": self.id,
            "friendly_name": self.friendly_name,
            "area_name": self.area_name,
            "floor_name": self.floor_name,
            "area_aliases": self.area_aliases,
            "floor_aliases": self.floor_aliases,
            "domain": self.domain,
            "device_labels": self.device_labels,
            "services": self.services,
            "aliases": self.aliases,
            "unit_of_measurement": self.unit_of_measurement,
            "device_class": self.device_class
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'Device':
        """Create a Device instance from a dictionary."""
        return cls(
            **cls.read_index_fields(data),
            id=data.get("device_id", ""),
            friendly_name=data.get("friendly_name", ""),
            area_name=data.get("area_name", ""),
            floor_name=data.get("floor_name", ""),
            area_aliases=data.get("area_aliases"),
            floor_aliases=data.get("floor_aliases"),
            domain=data.get("domain", None),
            device_labels=data.get("device_labels", None),
            services=data.get("services", None),
            aliases=data.get("aliases", None),
            unit_of_measurement=data.get("unit_of_measurement", None),
            device_class=data.get("device_class", None)
        )

    def to_embedding_text(self, translations: RAGentTranslations | None = None) -> str:
        """Return a string representation of the device for embedding purposes."""
        translations = self._translations(translations)
        parts = []

        self.append_if_exists(parts, translations.embedding("device_name", value="{}"), self.friendly_name)
        self.append_if_exists(parts, translations.embedding("device_aliases", value="{}"), self.aliases)

        self.append_if_exists(parts, translations.embedding("device_area", value="{}"), self.area_name)
        self.append_if_exists(parts, translations.embedding("device_area_aliases", value="{}"), self.area_aliases)

        self.append_if_exists(parts, translations.embedding("device_floor", value="{}"), self.floor_name)
        self.append_if_exists(parts, translations.embedding("device_floor_aliases", value="{}"), self.floor_aliases)

        self.append_if_exists(parts, translations.embedding("device_domain", value="{}"), self.domain)
        self.append_if_exists(parts, translations.embedding("device_class", value="{}"), self.device_class)

        self.append_if_exists(parts, translations.embedding("device_labels", value="{}"), self.device_labels)
        self.append_if_exists(parts, translations.embedding("device_unit", value="{}"), self.unit_of_measurement)

        return " ".join([*parts, *self.search_terms])

    @staticmethod
    def clean_attributes(domain: List[str] | None, attributes: dict[str, Any]) -> dict[str, Any]:
        """Cleans the device attributes by removing excluded keys and those with large JSON representations."""
        cleaned_attributes = attributes.copy()
        for key, value in attributes.items():
            if key in DEVICE_ATTRIBUTES_TO_EXCLUDE:
                cleaned_attributes.pop(key, None)
                continue

            try:
                json_value = json.dumps(value)
                if len(json_value) > DEVICE_ATTRIBUTES_MAX_JSON_LENGTH:
                    cleaned_attributes.pop(key, None)
            except (TypeError, OverflowError):
                cleaned_attributes.pop(key, None)

        if "light" in (domain or []):
            brightness = cleaned_attributes.pop("brightness", None)
            if isinstance(brightness, (int, float)) and not isinstance(brightness, bool):
                cleaned_attributes["brightness_percent"] = round(max(0.0, min(255.0, float(brightness))) / 255.0 * 100)

        return cleaned_attributes
