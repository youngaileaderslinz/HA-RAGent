"""Device identity, location, confidence, and candidate selection."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
import re
from typing import Any, TypeVar

from custom_components.ha_ragent.src.const import (
    DEVICE_CONFIDENCE_NEAR_TIE_MARGIN,
    DEVICE_CONTINUITY_MAX_BOOST,
    DEVICE_SELECTION_ABSOLUTE_FLOOR,
    DEVICE_SELECTION_GAP_THRESHOLD,
    DEVICE_SELECTION_RELATIVE_FLOOR,
    RETRIEVAL_METHOD_AUTOMATIC,
)
from custom_components.ha_ragent.src.homeassistant.helpers.retrieval_confidence import RetrievalConfidence
from custom_components.ha_ragent.src.homeassistant.helpers.source_ranker import SourceRanker
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
from custom_components.ha_ragent.src.models.retrieval.confidence_assessment import ConfidenceAssessment
from custom_components.ha_ragent.src.models.retrieval.lexical_index import lexical_index
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
from custom_components.ha_ragent.src.models.retrieval.search_contract import normalized

T = TypeVar("T")

_logger = BaseLogger(__name__)


class DeviceRanker:
    """Device identity, location, confidence, and candidate selection."""

    @staticmethod
    def translated_names(device: Any) -> tuple[str, ...]:
        data = SourceRanker.candidate_value(device, "translation", {}) or {}
        return tuple(filter(None, (data.get("name"), *data.get("aliases", ()))))

    @staticmethod
    def location_aliases(device: Any, field: str) -> tuple[str, ...]:
        aliases = SourceRanker.candidate_value(device, field + "_aliases", ()) or ()
        translated = (SourceRanker.candidate_value(device, "translation", {}) or {}).get(field)
        return (*aliases, translated) if translated else tuple(aliases)

    @staticmethod
    def prefer_registered(query: str, ranked: list[Any]) -> None:
        """Break lexical collisions in favor of a user-configured name."""
        if not any(getattr(device, "translation", None) for device in ranked):
            return
        text = f" {SourceRanker.normalize(query)} "

        def literal(value):
            name = SourceRanker.normalize(value or "")
            return name and f" {name} " in text

        collisions = {
            SourceRanker.normalize(name) for device in ranked
            for name in DeviceRanker.translated_names(device) if literal(name)
        }

        def priority(device):
            if literal(device.id):
                return 0
            registered = (device.friendly_name, *(device.aliases or ()))
            if any(SourceRanker.normalize(name) in collisions for name in registered if name):
                return 1
            return 2

        ranked.sort(key=priority)

    @staticmethod
    def matches_exact_name(query: str, device: Any) -> bool:
        """Match one complete query to an entity ID, friendly name or alias."""
        aliases = device.aliases or ()
        if isinstance(aliases, str):
            aliases = (aliases,)
        name = normalized(device.friendly_name or "")
        domain = " " + device.id.partition(".")[0]
        base_name = name.removesuffix(domain)
        return query in (normalized(device.id), name, base_name) or any(
            query == normalized(alias) for alias in aliases if alias
        )

    @staticmethod
    def text_parts(device: Any) -> tuple[object, ...]:
        """Return the device fields shared by initial and corrective retrieval."""
        return (
            device.id, device.friendly_name, *(device.aliases or []),
            device.area_name, device.floor_name, *(device.area_aliases or []),
            *(device.floor_aliases or []), *(device.domain or []),
            device.device_class, *(device.device_labels or []), *getattr(device, "search_terms", ()),
        )

    @staticmethod
    def requested_areas(query: str, devices: Iterable[Any], current_floor: str = "") -> set[str]:
        """Find whole area names, aliases and floor-qualified room names in a request."""
        query_text = f" {SourceRanker.normalize(query)} "
        floor = SourceRanker.normalize(current_floor)
        direct_matches: dict[str, dict[str, set[str]]] = {}
        short_matches: dict[str, dict[str, set[str]]] = {}
        directly_named_shorts: set[str] = set()
        for device in devices:
            if not device.area_name:
                continue
            area = device.area_name.casefold()
            shorthand = SourceRanker.short_area_name(device.area_name, device.floor_name)
            floors = {SourceRanker.normalize(name) for name in (device.floor_name, *DeviceRanker.location_aliases(device, "floor")) if name}
            names = (device.area_name, *DeviceRanker.location_aliases(device, "area"))
            for name in names:
                normalized = SourceRanker.normalize(name)
                if normalized and f" {normalized} " in query_text:
                    direct_matches.setdefault(normalized, {}).setdefault(area, set()).update(floors)
                    directly_named_shorts.add(shorthand)
            if shorthand and f" {shorthand} " in query_text:
                short_matches.setdefault(shorthand, {}).setdefault(area, set()).update(floors)

        def qualified(matches: dict[str, set[str]]) -> Iterable[str]:
            on_named_floors = [area for area, names in matches.items()
                               if any(f" {name} " in query_text for name in names)]
            on_current_floor = [area for area, names in matches.items() if floor and floor in names]
            preferred = on_current_floor if len(on_current_floor) == 1 else matches
            return on_named_floors or preferred

        result = {area for matches in direct_matches.values() for area in qualified(matches)}
        for shorthand, matches in short_matches.items():
            if shorthand in directly_named_shorts:
                continue
            result.update(qualified(matches))
        return result

    @staticmethod
    def locationless_names(device: Any, names: Iterable[str] | None = None) -> set[frozenset[str]]:
        """Describe a named device type without removing words like 'floor lamp'."""
        value = lambda key, default=None: SourceRanker.candidate_value(device, key, default)
        aliases = value("aliases", ()) or ()
        if isinstance(aliases, str):
            aliases = (aliases,)
        locations = (
            value("area_name", "") or value("area", ""), value("floor_name", "") or value("floor", ""),
            *DeviceRanker.location_aliases(device, "area"), *DeviceRanker.location_aliases(device, "floor"),
        )
        result = set()
        domains = value("domain", ()) or ()
        if isinstance(domains, str):
            domains = (domains,)
        for name in names if names is not None else (value("friendly_name", ""), *aliases, *DeviceRanker.translated_names(device)):
            text = f" {SourceRanker.normalize(name or '')} "
            for location in sorted((SourceRanker.normalize(value) for value in locations if value), key=len, reverse=True):
                text = text.replace(f" {location} ", " ")
            if text.strip():
                normalized = text.strip()
                result.add(frozenset(normalized.split()))
                # Integrations may append the platform to a friendly name.
                # Preserve the full type too: 'ceiling light' is meaningful.
                for domain in domains:
                    suffix = " " + SourceRanker.normalize(domain)
                    if normalized.endswith(suffix):
                        base = normalized[:-len(suffix)].strip()
                        if base:
                            result.add(frozenset(base.split()))
        return result

    @staticmethod
    def _matched_type_words(words: set[str], signatures: Iterable[frozenset[str]], *, fuzzy: bool = True) -> set[str]:
        """Match metadata type words without making short connectors identities."""
        signatures = tuple(signatures)
        vocabulary = {word for signature in signatures for word in signature}
        short_types = {next(iter(signature)) for signature in signatures if len(signature) == 1}
        return {word for word in vocabulary if (
            word in words and (len(word) >= 3 or word in short_types)
        ) or (
            fuzzy and len(word) >= 3 and not SourceRanker.has_numeric_token(word)
            and any(len(part) >= 3 and not SourceRanker.has_numeric_token(part)
                    and SourceRanker.match_scores(part, [word])[1] >= 0.6 for part in words)
        )}

    @classmethod
    def room_followup_candidates(
        cls, query: str, devices: Iterable[T], groups: Iterable[Any], areas: set[str], requests: Iterable[str] = (),
    ) -> list[T]:
        """Resolve unique same-type candidates using names, aliases and domains only."""
        if not areas:
            return []
        catalog = {device.id: device for device in devices}
        previous = {entity for group in groups for entity in group.entities}
        templates = [catalog[entity] for entity in previous if entity in catalog]
        requests = tuple(requests)
        if not templates and not requests:
            return []
        query_text = f" {SourceRanker.normalize(query)} "
        locations = {value for device in catalog.values() for value in (
            device.area_name, device.floor_name, *DeviceRanker.location_aliases(device, "area"), *DeviceRanker.location_aliases(device, "floor"),
        ) if value}
        for location in sorted((SourceRanker.normalize(value) for value in locations), key=len, reverse=True):
            query_text = query_text.replace(f" {location} ", " ")
        query_words = set(query_text.split())
        signatures = {device.id: cls.locationless_names(device) for device in catalog.values()}
        # A new named type takes precedence, including types absent from the
        # requested room. Never replace an explicit sensor/fan request with a lamp.
        # Close word forms also suppress extrapolation: a request for all
        # "lights" must not inherit an individual lamp from the previous room.
        all_signatures = [signature for values in signatures.values() for signature in values]
        if cls._matched_type_words(query_words, all_signatures):
            return []
        # A newer explicit type can supersede an older successful action.
        # Walk newest first; ambiguity in that type must not revive an old one.
        for request in reversed(requests):
            requested_areas = cls.requested_areas(request, catalog.values())
            if not templates and len(requested_areas) > 1:
                # The answer to a clarification can narrow a prior room alias
                # shared by several areas, including areas without this device.
                clarified_areas = requested_areas & areas
                if len(clarified_areas) == 1:
                    requested_areas = clarified_areas
            text = f" {SourceRanker.normalize(request)} "
            for location in sorted((SourceRanker.normalize(value) for value in locations), key=len, reverse=True):
                text = text.replace(f" {location} ", " ")
            words = cls._matched_type_words(set(text.split()), all_signatures)
            if not words:
                continue
            if not requested_areas:
                scores = [(max((len(words & value) for value in signatures[device.id]), default=0), device)
                          for device in catalog.values()]
                best = max((score for score, _device in scores), default=0)
                matches = [device for score, device in scores if score == best and score > 0]
                if matches:
                    common = set(signatures[matches[0].id])
                    for device in matches[1:]:
                        common.intersection_update(signatures[device.id])
                    if common and all(set(device.domain or ()) == set(matches[0].domain or ()) for device in matches):
                        templates = matches
                        break
                return []
            resolved = []
            for area in requested_areas:
                scores = [(max((len(words & value) for value in signatures[device.id]), default=0), device)
                          for device in catalog.values() if (device.area_name or "").casefold() == area]
                best = max((score for score, _device in scores), default=0)
                matches = [device for score, device in scores if score == best and score > 0]
                if len(matches) != 1:
                    return []
                resolved.append(matches[0])
            else:
                if resolved:
                    # Do not narrow a confirmed multi-device group merely
                    # because only one of its names contains 'light'.
                    if not (len(templates) > 1 and len(resolved) < len(templates)
                            and {device.id for device in resolved} & previous):
                        templates = resolved
                    break
        if not templates:
            return []
        matches: dict[str, T] = {}
        for area in sorted(areas):
            resolved = []
            for template in templates:
                candidates = [device for device in catalog.values()
                              if (device.area_name or "").casefold() == area
                              and set(device.domain or ()) & set(template.domain or ())
                              and signatures[device.id] & signatures[template.id]]
                if len(candidates) != 1:
                    break
                resolved.append(candidates[0])
            else:
                matches.update((device.id, device) for device in resolved)
        return list(matches.values())

    @staticmethod
    def recent_reading_candidates(query: str, devices: Iterable[T], requests: Iterable[str]) -> list[T]:
        """Retain uniquely named readings from the latest two compatible requests.

        These are read-only references, never successful action targets. Current
        locations and device types take precedence, and ambiguous matches add
        no context. No model or embedding request is needed.
        """
        catalog = {device.id: device for device in devices}
        if DeviceRanker.requested_areas(query, catalog.values()) or any(
            DeviceRanker.device_target_score(query, device) >= 0.9 for device in catalog.values()
        ):
            return []
        query_words = set(SourceRanker.normalize(query).split())
        if DeviceRanker._matched_type_words(query_words, (
            signature for device in catalog.values() for signature in DeviceRanker.locationless_names(device)
        ), fuzzy=False):
            return []
        readings = [device for device in catalog.values() if set(device.domain or ()) & {"sensor", "binary_sensor"}]
        signatures = {device.id: DeviceRanker.locationless_names(device) for device in readings}
        all_signatures = [signature for values in signatures.values() for signature in values]
        references: dict[str, T] = {}
        shared_types: set[frozenset[str]] | None = None
        batches = 0
        for request in reversed(tuple(requests)):
            areas = DeviceRanker.requested_areas(request, catalog.values())
            words = set(SourceRanker.normalize(request).split())
            matched_words = DeviceRanker._matched_type_words(words, all_signatures)
            matches = []
            for area in sorted(areas):
                # Whole-name/type tokens establish a unique reading in each
                # explicitly requested room; room words alone are insufficient.
                scores = [(max((len(matched_words & value) for value in signatures[device.id]), default=0), device)
                          for device in readings if (device.area_name or "").casefold() == area]
                best = max((score for score, _device in scores), default=0)
                winners = [device for score, device in scores if score == best and score > 0]
                if len(winners) != 1:
                    break
                matches.extend(winners)
            else:
                if not matches:
                    continue
                common = set(signatures[matches[0].id])
                for device in matches[1:]:
                    common.intersection_update(signatures[device.id])
                if shared_types is not None:
                    common.intersection_update(shared_types)
                if not common:
                    break
                shared_types = common
                references.update((device.id, device) for device in matches)
                batches += 1
                if batches == 2:
                    break
        return list(references.values())

    @staticmethod
    def service_names(device: T) -> Iterable[str]:
        for service in device.services or ():
            yield SourceRanker.normalize(service.split(".")[-1].replace("_", " "))

    @staticmethod
    def compound_matches(query: str, devices: list[T], areas: set[str]) -> set[str]:
        """Bind alternating room and device mentions in either word order."""
        if len(areas) < 2:
            return set()
        text = SourceRanker.normalize(query)
        words = text.split()
        vocabulary = set(words)
        room_positions = {}
        unmatched = set()
        owners: dict[int, set[str]] = {}
        actions: dict[int, set[str]] = {}
        action_words = set()

        def occurrences(label: str):
            if label:
                for match in re.finditer(rf"(?<!\S){re.escape(label)}(?!\S)", text):
                    yield len(text[:match.start()].split())

        for device in devices:
            area = (device.area_name or "").casefold()
            if area not in areas:
                continue
            for name in (device.area_name, *DeviceRanker.location_aliases(device, "area")):
                for start in occurrences(SourceRanker.normalize(name)):
                    room_positions[start] = area
            for action in DeviceRanker.service_names(device):
                for start in occurrences(action):
                    actions.setdefault(start, set()).add(device.id)
                    action_words.update(range(start, start + len(action.split())))
            for signature in DeviceRanker.type_signatures(device):
                if signature and signature <= vocabulary:
                    for i, word in enumerate(words):
                        if word in signature and signature == set(words[i:i + len(signature)]):
                            owners.setdefault(i, set()).add(device.id)
                elif len(signature) == 1:
                    unmatched.add(signature)

        if set(room_positions.values()) != areas or len(room_positions) != len(areas):
            return set()
        # A service phrase can include a device name. Count the phrase once.
        for position in action_words:
            owners.pop(position, None)
        owners.update(actions)
        positions = sorted(owners)
        rooms = sorted(room_positions)
        if len(positions) == 1:
            # A second, inflected name can signal multiple measurements.
            if DeviceRanker._matched_type_words(vocabulary - {words[positions[0]]}, unmatched):
                return set()
            return owners[positions[0]]
        if len(positions) != len(rooms):
            return set()
        # A list of types followed by a list of rooms is ambiguous.
        order = sorted(positions + rooms)
        if positions not in (order[::2], order[1::2]):
            return set()
        targets = {room_positions[i]: owners[j] for i, j in zip(rooms, positions, strict=True)}
        return {device.id for device in devices
                if device.id in targets.get((device.area_name or "").casefold(), ())}

    @staticmethod
    def type_signatures(device: T) -> set[frozenset[str]]:
        types = DeviceRanker.locationless_names(device)
        if device.device_class:
            types.add(frozenset(SourceRanker.normalize(device.device_class).split()))
        return types

    @staticmethod
    def mentioned(label: str, words: set[str]) -> bool:
        # Allow a short inflection on a registered category.
        return label in words or (len(label) >= 4 and any(
            word.startswith(label) and len(word) <= len(label) + 2 for word in words
        ))

    @staticmethod
    def matches_type(words: set[str], device: T) -> bool:
        return any(
            signature and all(DeviceRanker.mentioned(label, words) for label in signature)
            for signature in DeviceRanker.type_signatures(device)
        )

    @staticmethod
    def group_matches(query: str, devices: Iterable[T], areas: set[str]) -> set[str]:
        """Match a requested device category within a named room."""
        if len(areas) > 1:
            return set()
        words = set(SourceRanker.normalize(query).split())

        # Numbered rooms can be addressed collectively by their common
        # stem. Explicit room numbers take precedence over a family match.
        if not areas and any(word.isdecimal() for word in words):
            return set()
        matches = set()
        for device in devices:
            area = device.area_name or ""
            if areas:
                if area.casefold() not in areas:
                    continue
            else:
                stem, _, number = area.rpartition(" ")
                if not number.isdecimal() or not DeviceRanker.mentioned(SourceRanker.normalize(stem), words):
                    continue
            if (not areas and device.device_class and DeviceRanker.mentioned(device.device_class, words)
                    or any(DeviceRanker.mentioned(domain, words) for domain in device.domain or ())):
                matches.add(device.id)
        return matches

    @staticmethod
    def capability_matches(query: str, devices: list[T], areas: set[str]) -> set[str]:
        """Prefer named services or matching readings within a single location."""
        if len(areas) > 1:
            return set()
        text = f" {SourceRanker.normalize(query)} "
        words = set(text.split())
        actions = set()
        matches = set()
        for device in devices:
            if areas and (device.area_name or "").casefold() not in areas:
                continue
            for action in DeviceRanker.service_names(device):
                if action and f" {action} " in text:
                    actions.add(device.id)
            if not device.id.startswith("sensor.") or not (device.device_class or device.unit_of_measurement):
                continue
            kind = SourceRanker.normalize(device.device_class or "")
            if (kind and set(kind.split()) <= words) or any(
                name <= words for name in DeviceRanker.locationless_names(device)
            ):
                matches.add(device.id)
        return actions or matches

    @staticmethod
    def device_search_confidence(
        devices: Iterable[T],
        vector_results: Iterable[ScoredResult[T]] = (),
        *,
        query: str = "",
        key: Callable[[T], str] = lambda item: str(getattr(item, "id", "")),
        text_parts: Callable[[T], Iterable[object]] | None = None,
        metadata_score: Callable[[T], float] | None = None,
        structured_scores: dict[str, Callable[[T], float]] | None = None,
        continuity_score: Callable[[T], float] | None = None,
        confirmed_score: Callable[[T], float] | None = None,
        ranking_evidence: dict[str, dict[str, float]] | None = None,
        retrieval_method: str = RETRIEVAL_METHOD_AUTOMATIC,
    ) -> ConfidenceAssessment:
        """Measure per-target confidence from its local candidate distribution."""
        devices = list(devices)
        keys = [key(device) for device in devices]
        if retrieval_method != RETRIEVAL_METHOD_AUTOMATIC:
            evidence = ranking_evidence if ranking_evidence is not None else {}
            if retrieval_method not in evidence:
                SourceRanker.rank(
                    vector_results, devices, query, key, text_parts or (lambda item: ()),
                    len(devices), retrieval_method, evidence,
                )
            return SourceRanker.confidence(
                keys, retrieval_method, evidence, DEVICE_CONFIDENCE_NEAR_TIE_MARGIN, "device",
            )
        vector = {key(result.item): result.score for result in vector_results}
        signals: dict[str, dict[str, float]] = {"vector": vector}
        if metadata_score:
            signals["metadata"] = {
                key(device): metadata_score(device) for device in devices
            }
        for name, score in (structured_scores or {}).items():
            signals[name] = {key(device): score(device) for device in devices}
        # Current-request evidence establishes confidence and eligibility.
        # Historical context is applied afterwards as a capped prior so it
        # cannot make an old target outrank a stronger current match.
        continuity_raw = {
            key(device): continuity_score(device) for device in devices
        } if continuity_score else {}
        if confirmed_score:
            for device in devices:
                item_key = key(device)
                continuity_raw[item_key] = max(
                    continuity_raw.get(item_key, 0.0), confirmed_score(device),
                )
        if ranking_evidence and "lexical" in ranking_evidence:
            signals["lexical"] = {
                item_key: ranking_evidence["lexical"].get(item_key, 0.0)
                for item_key in keys
            }
        elif text_parts:
            # Match device confidence to the lexical TF-IDF signal used by
            # device ranking; field matching remains an identity feature,
            # not an independent confidence distribution.
            documents = tuple(
                tuple(str(value) for value in text_parts(device) if value)
                for device in devices
            )
            signals["lexical"] = dict(zip(
                keys, lexical_index(documents).scores(query),
            ))
        assessment = RetrievalConfidence.assess_distribution_confidence(
            keys,
            signals,
            near_tie_margin=DEVICE_CONFIDENCE_NEAR_TIE_MARGIN,
            weak_signals={"lexical"},
            kind="device",
        )
        # Keep raw fusion strictly as an ordering diagnostic.  Eligibility is
        # based on the calibrated, locally normalized confidence values above;
        # RRF scores are normally around 0.01--0.05 and are not thresholds.
        if ranking_evidence and "fused" in ranking_evidence:
            fused_scores = ranking_evidence["fused"]
            fused_order = sorted(
                keys, key=lambda item_key: (-fused_scores.get(item_key, 0.0), item_key),
            )
            assessment = replace(
                assessment,
                final_candidate_scores=tuple(
                    (item_key, fused_scores.get(item_key, 0.0))
                    for item_key in fused_order
                ),
            )
        current_scores = dict(assessment.candidate_scores)
        continuity_boosts = {
            item_key: min(
                DEVICE_CONTINUITY_MAX_BOOST,
                max(0.0, float(raw_score)),
            )
            for item_key, raw_score in continuity_raw.items()
        }
        final_scores = {
            item_key: current_scores.get(item_key, 0.0)
            + continuity_boosts.get(item_key, 0.0)
            for item_key in current_scores
        }
        original_positions = {
            item_key: index for index, (item_key, _score)
            in enumerate(assessment.final_candidate_scores or assessment.candidate_scores)
        }
        final_order = sorted(
            final_scores,
            key=lambda item_key: (-final_scores[item_key], original_positions[item_key]),
        )
        assessment = replace(
            assessment,
            final_candidate_scores=tuple(
                (item_key, round(final_scores[item_key], 6))
                for item_key in final_order
            ),
            continuity_boosts=tuple(
                (item_key, round(continuity_boosts.get(item_key, 0.0), 6))
                for item_key in final_order
            ),
        )
        _logger.log_payload(
            "retrieval.device_confidence", assessment=assessment,
            vector_scores=vector, signals=signals,
        )
        return assessment

    @staticmethod
    def _numbered_siblings(
        query: str, devices: Iterable[T],
    ) -> set[str]:
        """Find sibling rooms in a list following a registered name or alias."""
        types_by_area: dict[str, set[frozenset[str]]] = {}
        labels: dict[str, set[str]] = {}
        for device in devices:
            area = str(SourceRanker.candidate_value(device, "area_name", "")
                       or SourceRanker.candidate_value(device, "area", "") or "").casefold()
            if not area.rpartition(" ")[2].isdecimal():
                continue
            types_by_area.setdefault(area, set()).update(DeviceRanker.locationless_names(device))
            aliases = DeviceRanker.location_aliases(device, "area")
            labels.setdefault(area, {area}).update(aliases)

        siblings = set()
        for area, names in labels.items():
            prefix, _, number = area.rpartition(" ")
            for name in names:
                if not name.endswith(f" {number}"):
                    continue
                # Allow a short inflection on the registered stem only
                # when a second number identifies a compatible sibling.
                stem = name.rpartition(" ")[0]
                suffix = r"[^\W\d_]{0,2}" if len(stem) >= 5 else ""
                match = re.search(rf"\b{re.escape(stem)}{suffix}\s+{number}\b", query, re.IGNORECASE)
                if not match:
                    continue
                tail = query[match.end():]
                while item := re.match(r"(?:\s*,\s*|\s+)(?:[^\W\d_]+\s+)?(\d+)\b(?![.,]\d|\s*%)", tail):
                    sibling = f"{prefix} {item[1]}"
                    if not types_by_area[area].intersection(types_by_area.get(sibling, ())):
                        break
                    siblings.update((area, sibling))
                    tail = tail[item.end():]
        return siblings

    @staticmethod
    def select_device_candidates(
        query: str,
        devices: Iterable[T],
        min_limit: int,
        max_limit: int | None = None,
        confidence: ConfidenceAssessment | str | None = None,
        preferred_domains: Iterable[str] = (),
        preferred_areas: Iterable[str] = (),
        preserve_score: Callable[[T], float] | None = None,
        retrieval_method: str = RETRIEVAL_METHOD_AUTOMATIC,
        compound_matches: set[str] | None = None,
        group_matches: set[str] | None = None,
    ) -> list[T]:
        """Expose the plausible ambiguity cluster within the configured ceiling."""
        if min_limit <= 0 and (max_limit is None or max_limit <= 0):
            return []
        devices = list(devices)
        min_limit = max(0, min_limit)
        ceiling = min_limit if max_limit is None else max(0, int(max_limit))
        if ceiling <= 0 or not devices:
            return []
        if retrieval_method != RETRIEVAL_METHOD_AUTOMATIC:
            return devices[:ceiling]
        if not isinstance(confidence, ConfidenceAssessment) or not confidence.candidate_scores:
            # Runtime retrieval supplies score diagnostics. Keep third-party
            # compatibility callers precise when those diagnostics are absent.
            return devices[:min(ceiling, max(1, min_limit))]

        # Confidence thresholds use current-turn evidence. Final ordering may
        # include a small, bounded continuity boost, but that prior must never
        # set the relevance baseline for the current request.
        scores = dict(confidence.candidate_scores)
        final_scores = dict(confidence.final_candidate_scores) or dict(scores)
        support = dict(confidence.candidate_support)
        top_score = max(scores.values())
        devices_by_key = {
            str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            ): device
            for device in devices
        }
        ordered_keys = [key for key in final_scores if key in devices_by_key]
        ordered_keys.extend(key for key in devices_by_key if key not in final_scores)
        current_order = sorted(ordered_keys, key=lambda key: scores.get(key, 0.0), reverse=True)
        near_tie_threshold = DEVICE_CONFIDENCE_NEAR_TIE_MARGIN
        preferred_domains = {
            str(domain).casefold() for domain in preferred_domains if domain
        }
        preferred_areas = {
            str(area).casefold() for area in preferred_areas if area
        }
        identities = {key: DeviceRanker._device_identity(query, device) for key, device in devices_by_key.items()}
        scoped_keys = {key for key, (_, scoped) in identities.items() if scoped}
        # A numbered list may share a registered area prefix. Scope this
        # hint to the shortlist and require a matching device type as well.
        if len(re.findall(r"\b\d+\b", query)) > 1:
            matching = (device for key, device in devices_by_key.items() if identities[key][0] > 0)
            preferred_areas.update(DeviceRanker._numbered_siblings(query, matching))
        domains_by_key = {}
        for key, device in devices_by_key.items():
            values = SourceRanker.candidate_value(device, "domain", ()) or ()
            if isinstance(values, str):
                values = (values,)
            domains_by_key[key] = {str(value).casefold() for value in values}
        preferred_domain_candidates = {
            key for key, domains in domains_by_key.items() if domains & preferred_domains
        }
        preferred_area_candidates: dict[str, str] = {}
        for candidate_key, device in devices_by_key.items():
            area = str(
                SourceRanker.candidate_value(device, "area_name", "")
                or SourceRanker.candidate_value(device, "area", "")
                or ""
            ).casefold()
            if area in preferred_areas:
                preferred_area_candidates[candidate_key] = area
        # ``minimum`` is a safety setting, not a desired exposure count. Prune
        # using the final hybrid confidence distribution, retaining explicit
        # identity evidence even when its vector score is weak.
        absolute_floor = DEVICE_SELECTION_ABSOLUTE_FLOOR
        relative_floor = DEVICE_SELECTION_RELATIVE_FLOOR
        gap_threshold = DEVICE_SELECTION_GAP_THRESHOLD
        explicit_identity_keys = {
            candidate_key
            for candidate_key, _score in confidence.candidate_scores
            if "identity_metadata" in support.get(candidate_key, ())
        }
        eligible_keys: set[str] = set()
        previous_score = top_score
        for index, candidate_key in enumerate(current_order):
            score = scores.get(candidate_key, 0.0)
            supporting_signals = support.get(candidate_key, ())
            explicit_identity = candidate_key in explicit_identity_keys
            if not explicit_identity and (
                score < absolute_floor or score < top_score * relative_floor
            ):
                continue
            if index and previous_score - score >= gap_threshold and not explicit_identity:
                continue
            eligible_keys.add(candidate_key)
            previous_score = score
        # Local normalization can make an entire vector-only distribution
        # look plausible. Without corroboration, keep the configured minimum.
        query_words = set(SourceRanker.normalize(query).split())
        if (support and all(set(signals) <= {"vector"} for signals in support.values())
                and not any(domains & query_words for domains in domains_by_key.values())):
            eligible_keys.intersection_update(current_order[:max(1, min_limit)])
        if not eligible_keys:
            eligible_keys.add(ordered_keys[0])
        selected: list[str] = []
        decisions: list[dict[str, object]] = []
        previous_score = top_score
        # A direct, exact identity mention is stronger current-turn evidence
        # than continuity. Preserve historical targets for ambiguous language,
        # including false-high distributions, but never replace an explicitly
        # requested new target such as "Current lamp".
        has_explicit_current_target = any(score >= 0.9 for score, _ in identities.values())
        preserved_keys = {
            candidate_key
            for candidate_key, device in devices_by_key.items()
            if (
                preserve_score is not None
                and not has_explicit_current_target
                and preserve_score(device) > 0
            )
        }
        # Successful historical targets are continuity evidence, not current
        # identity evidence. Carry them through this final gate independently
        # of the current score thresholds.
        candidate_keys = eligible_keys | preserved_keys
        area_keys: set[str] = set()
        measurement_group = False
        if compound_matches:
            best_by_area = {}
            for key in ordered_keys:
                if key in compound_matches:
                    best_by_area.setdefault(preferred_area_candidates[key], key)
            area_keys = set(best_by_area.values())
            ordered_keys.sort(key=lambda key: key not in area_keys)
            candidate_keys = compound_matches | scoped_keys
        elif len(preferred_areas) > 1:
            # Give each requested room a slot before filling from the shared
            # confidence band, where one room can have much stronger scores.
            best_by_area: dict[str, str] = {}
            for candidate_key, area in sorted(
                preferred_area_candidates.items(),
                key=lambda item: final_scores.get(item[0], 0.0),
                reverse=True,
            ):
                if not preferred_domain_candidates or candidate_key in preferred_domain_candidates:
                    best_by_area.setdefault(area, candidate_key)
            # Use a common domain only when it is competitive in every
            # room. A clearly different winner keeps its own slot.
            shared = set()
            if 1 < len(best_by_area) < ceiling and not preferred_domains and not scoped_keys:
                near_domains = {area: set() for area in best_by_area}
                for key, area in preferred_area_candidates.items():
                    if area in best_by_area and (
                        final_scores.get(best_by_area[area], 0.0) - final_scores.get(key, 0.0) <= near_tie_threshold
                    ):
                        near_domains[area].update(domains_by_key[key])
                shared = set.intersection(*near_domains.values())
                if len(shared) != 1:
                    shared.clear()
                if shared:
                    for area in best_by_area:
                        best_by_area[area] = next(
                            key for key in ordered_keys
                            if preferred_area_candidates.get(key) == area and shared & domains_by_key[key]
                        )
            area_keys = set(best_by_area.values())
            candidate_keys |= area_keys
            # Matching measurements in each requested room are sufficient for
            # a comparison. Retain independent type matches and named devices.
            units = {SourceRanker.candidate_value(devices_by_key[key], "unit_of_measurement") for key in area_keys}
            measurement_group = (len(area_keys) == len(preferred_areas)
                                 and len(units) == 1 and all(units))
            # When independent room winners agree, break close ties in favor
            # of that domain. Keep mixed requests and clear score gaps intact.
            remaining = [key for key in ordered_keys if key not in area_keys]
            if shared:
                # A gap between rooms need not split a close group within one.
                floor = max(absolute_floor, top_score * relative_floor,
                            min(scores.get(key, 0.0) for key in area_keys) - gap_threshold)
                candidate_keys.update(
                    key for key in preferred_area_candidates
                    if shared & domains_by_key[key] and scores.get(key, 0.0) >= floor
                )

                def room_gap(key: str) -> float:
                    area = preferred_area_candidates.get(key)
                    if area not in best_by_area:
                        return float("inf")
                    gap = final_scores.get(best_by_area[area], 0.0) - final_scores.get(key, 0.0)
                    return gap - gap_threshold if domains_by_key[key] & shared else gap

                remaining.sort(key=room_gap)
            ordered_keys = [*best_by_area.values(), *remaining]
        if measurement_group:
            candidate_keys.intersection_update(area_keys | scoped_keys | preserved_keys | {
                key for key, (score, _) in identities.items() if score >= 0.9
            })
        # A joint embedding must not replace a literally named target with a
        # related device. Resolve overlapping names on whole tokens.
        query_text = f" {SourceRanker.normalize(query)} "
        alias_owners: dict[str, set[str]] = {}
        for candidate_key, device in devices_by_key.items():
            aliases = SourceRanker.candidate_value(device, "aliases", ()) or ()
            if isinstance(aliases, str):
                aliases = (aliases,)
            for alias in aliases:
                normalized = SourceRanker.normalize(alias)
                if (normalized and f" {normalized} " in query_text
                        and DeviceRanker.locationless_names(device, (alias,))):
                    alias_owners.setdefault(normalized, set()).add(candidate_key)
        # A registered nickname may uniquely name a target without containing
        # a room, e.g. 'Garagentor'. Shared type aliases remain ambiguous.
        for alias, owners in alias_owners.items():
            if any(alias != other and f" {alias} " in f" {other} " for other in alias_owners):
                continue
            if len(owners) == 1 or not preferred_areas:
                scoped_keys.update(owners)
            elif len(preferred_areas) == 1:
                scoped_keys.update(owners.intersection(preferred_area_candidates))
        if group_matches and not scoped_keys:
            candidate_keys = group_matches
        if scoped_keys.intersection(explicit_identity_keys) and not preferred_areas:
            candidate_keys = scoped_keys | preserved_keys
        if preserved_keys:
            # For implicit references, fill only to the configured minimum
            # after covering the resolved targets.
            if not (preferred_areas or scoped_keys or group_matches
                    or any("capability" in signals for signals in support.values())):
                candidate_keys = preserved_keys
            ordered_keys.sort(key=lambda key: key not in preserved_keys)

        for index, candidate_key in enumerate(ordered_keys):
            current_score = scores.get(candidate_key, 0.0)
            score = final_scores.get(candidate_key, current_score)
            candidate_margin = max(0.0, top_score - current_score)
            supporting_signals = support.get(candidate_key, ())
            preferred = candidate_key in preferred_domain_candidates
            plausible = candidate_key in candidate_keys
            preserved = candidate_key in preserved_keys
            if preferred_domain_candidates and not preferred and not preserved:
                plausible = False
            if preferred_area_candidates and candidate_key not in preferred_area_candidates and not preserved:
                plausible = False
            include = plausible and len(selected) < ceiling
            reason = (
                "preserved successful target"
                if preserved else
                "highest-ranked candidate in a requested area"
                if include and candidate_key in area_keys else
                "top-ranked candidate anchors recall"
                if index == 0 else
                "included from the confidence band"
                if include else
                "excluded as non-plausible or beyond configured recall budget"
            )
            if include:
                selected.append(candidate_key)
            decisions.append({
                "candidate": candidate_key,
                "included": include,
                "reason": reason,
                "score": round(score, 6),
                "current_score": round(current_score, 6),
                "continuity_boost": round(score - current_score, 6),
                "top_margin": round(candidate_margin, 6),
                "step_drop": round(max(0.0, previous_score - score), 6),
                "supporting_signals": supporting_signals,
                "preserved_successful_target": preserved,
            })
            previous_score = score

        # A partial area match can miss a coordinated room name. Backfill
        # only with independent identity evidence and respect domain filters.
        if (preferred_area_candidates and not compound_matches and not scoped_keys
                and not explicit_identity_keys.intersection(preferred_area_candidates)
                and not measurement_group and len(selected) < ceiling):
            for key, decision in zip(ordered_keys, decisions, strict=True):
                if decision["included"] or key not in explicit_identity_keys or key not in eligible_keys:
                    continue
                if preferred_domain_candidates and key not in preferred_domain_candidates:
                    continue
                selected.append(key)
                decision.update(included=True, reason="independent identity match outside recognized areas")
                if len(selected) >= ceiling:
                    break

        # Only the configured minimum can require unrelated candidates.
        safety_target = min(ceiling, min_limit)
        if len(selected) < safety_target:
            fillers = sorted(zip(ordered_keys, decisions, strict=True),
                             key=lambda pair: pair[0] not in preferred_area_candidates)
            for key, decision in fillers:
                if not decision["included"]:
                    selected.append(key)
                    decision.update(included=True, reason="included to satisfy configured safety minimum")
                if len(selected) >= safety_target:
                    break

        # Promote literal matches among plausible candidates. A weak alias
        # recovered solely to prevent a miss should not demote another target.
        selected.sort(key=lambda key: key not in scoped_keys)
        if 0 < len(scoped_keys) <= ceiling and not scoped_keys.issubset(selected):
            for key in ordered_keys:
                if key not in scoped_keys or key in selected:
                    continue
                if len(selected) < ceiling:
                    selected.append(key)
                else:
                    index = next(i for i in reversed(range(len(selected))) if selected[i] not in scoped_keys)
                    selected[index] = key
            for decision in decisions:
                included = decision["candidate"] in selected
                if included != decision["included"]:
                    decision.update(included=included, reason="selection adjusted to retain explicitly named targets")


        _logger.log_payload("retrieval.device_ambiguity_cluster",
            confidence=confidence.level,
            confidence_reason=confidence.reason,
            top_score=confidence.top_score,
            second_score=confidence.second_score,
            margin=confidence.margin,
            ratio=confidence.ratio,
            configured_minimum=min_limit,
            configured_maximum=ceiling,
            near_tie_margin_threshold=near_tie_threshold,
            absolute_floor=absolute_floor,
            relative_floor=relative_floor,
            gap_threshold=gap_threshold,
            continuity_max_boost=DEVICE_CONTINUITY_MAX_BOOST,
            explicit_identity_candidates=sorted(explicit_identity_keys),
            scoped_identity_candidates=sorted(scoped_keys),
            normal_confidence_candidates=sorted(eligible_keys),
            preferred_domains=sorted(preferred_domains),
            preferred_areas=sorted(preferred_areas),
            selected_candidate_count=len(selected),
            selected_candidates=selected,
            candidate_decisions=decisions,
        )
        return [devices_by_key[key] for key in selected]

    @staticmethod
    def matches_scoped_target(query: str, device: Any) -> bool:
        """Check for a literal ID or full device name including its location."""
        return DeviceRanker._device_identity(query, device)[1]

    @staticmethod
    def device_target_score(query: str, device: Any) -> float:
        """Prefer scoped names over type aliases; room overlap is not identity."""
        return DeviceRanker._device_identity(query, device)[0]

    @staticmethod
    def _device_identity(query: str, device: Any) -> tuple[float, bool]:
        """Return ranking evidence and whether a scoped name/ID is literal."""
        aliases = SourceRanker.candidate_value(device, "aliases", []) or []
        if isinstance(aliases, str):
            aliases = [aliases]
        query_text = f" {SourceRanker.normalize(query)} "
        entity_id = SourceRanker.candidate_value(device, "id", "") or SourceRanker.candidate_value(device, "name", "")
        friendly_name = SourceRanker.candidate_value(device, "friendly_name", "")

        def literal(value: object) -> bool:
            value = SourceRanker.normalize(str(value or ""))
            return bool(value and f" {value} " in query_text)

        if literal(entity_id) or (literal(friendly_name) and DeviceRanker.locationless_names(device, (friendly_name,))):
            return 2.0, True
        domains = SourceRanker.candidate_value(device, "domain", ()) or ()
        if isinstance(domains, str):
            domains = (domains,)
        # Some integrations append the platform to a friendly name, e.g.
        # 'Bathroom Humidity Sensor'. Accept the scoped base name as well.
        scoped_name = SourceRanker.normalize(str(friendly_name or ""))
        for domain in domains:
            suffix = " " + SourceRanker.normalize(str(domain))
            if scoped_name.endswith(suffix) and len(scoped_name) > len(suffix):
                scoped_name = scoped_name[:-len(suffix)]
        if DeviceRanker.locationless_names(device, (scoped_name,)) and literal(scoped_name):
            return 1.5, True
        for alias in aliases:
            types = DeviceRanker.locationless_names(device, (alias,))
            if not literal(alias) or not types:
                continue
            locations = (
                SourceRanker.candidate_value(device, "area_name", "") or SourceRanker.candidate_value(device, "area", ""),
                *DeviceRanker.location_aliases(device, "area"),
            )
            alias_text = f" {SourceRanker.normalize(alias)} "
            if any(location and f" {SourceRanker.normalize(location)} " in alias_text for location in locations):
                # A literal translated alias containing its registered room
                # has the same scope as a literal English friendly name.
                return 2.0, True
        if any(literal(alias) and DeviceRanker.locationless_names(device, (alias,)) for alias in aliases):
            return 1.0, False
        if any(literal(alias) for alias in DeviceRanker.translated_names(device)):
            return 0.95, False
        # Area/floor names already have a separate ranking signal. Counting
        # them again favored a short 'Bedroom 1 Fan' over a requested sensor.
        names = DeviceRanker.locationless_names(device)
        exact, fuzzy = SourceRanker.match_scores(query, [" ".join(sorted(words)) for words in names])
        # Numeric fragments are not stable identity evidence: a requested
        # value such as 5 can be a substring or typo-match for 50. Preserve
        # exact lexical identity, but do not let fuzzy numeric overlap boost
        # the identity signal.
        return exact + (0.5 * fuzzy if not SourceRanker.has_numeric_token(query) else 0.0), False

    @staticmethod
    def trusted_location_score(device: Any, area: str = "", floor: str = "") -> float:
        """Prefer the requesting device's location as a bounded ranking signal."""
        device_area = str(getattr(device, "area_name", "") or "").casefold()
        device_floor = str(getattr(device, "floor_name", "") or "").casefold()
        score = 0.0
        if area and device_area == area.casefold():
            score += 1.0
        if floor and device_floor == floor.casefold():
            score += 0.5
        return score

    @staticmethod
    def device_domains(devices: Iterable[Any]) -> set[str]:
        domains: set[str] = set()
        for device in devices:
            values = SourceRanker.candidate_value(device, "domain", []) or []
            if isinstance(values, str):
                values = [values]
            domains.update(str(value).casefold() for value in values)
        return domains

    @staticmethod
    def device_classes(devices: Iterable[Any]) -> set[str]:
        return {
            str(value).casefold()
            for device in devices
            if (value := SourceRanker.candidate_value(device, "device_class"))
        }
