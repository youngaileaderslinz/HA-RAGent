"""Device identity, location, confidence, and candidate selection."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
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
            device.device_class, *(device.device_labels or []),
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
            floors = {SourceRanker.normalize(name) for name in (device.floor_name, *(device.floor_aliases or ())) if name}
            names = (device.area_name, *(device.area_aliases or ()))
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
            *(value("area_aliases", ()) or ()), *(value("floor_aliases", ()) or ()),
        )
        result = set()
        domains = value("domain", ()) or ()
        if isinstance(domains, str):
            domains = (domains,)
        for name in names if names is not None else (value("friendly_name", ""), *aliases):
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
            device.area_name, device.floor_name, *(device.area_aliases or ()), *(device.floor_aliases or ()),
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
        top_key, top_score = max(scores.items(), key=lambda item: item[1])
        devices_by_key = {
            str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            ): device
            for device in devices
        }
        scored_devices = [
            devices_by_key[candidate_key]
            for candidate_key, _score in (
                confidence.final_candidate_scores or confidence.candidate_scores
            )
            if candidate_key in devices_by_key
        ]
        scored_keys = {
            str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            )
            for device in scored_devices
        }
        scored_devices.extend(
            device
            for device in devices
            if str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            ) not in scored_keys
        )
        current_scored_devices = sorted(
            scored_devices,
            key=lambda device: scores.get(
                str(
                    SourceRanker.candidate_value(device, "id", "")
                    or SourceRanker.candidate_value(device, "name", "")
                ),
                0.0,
            ),
            reverse=True,
        )
        near_tie_threshold = DEVICE_CONFIDENCE_NEAR_TIE_MARGIN
        preferred_domains = {
            str(domain).casefold() for domain in preferred_domains if domain
        }
        preferred_areas = {
            str(area).casefold() for area in preferred_areas if area
        }
        preferred_domain_candidates = {
            str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            )
            for device in scored_devices
            if (
                {
                    str(value).casefold()
                    for value in (
                        ([SourceRanker.candidate_value(device, "domain", "")]
                         if isinstance(SourceRanker.candidate_value(device, "domain", ""), str)
                         else SourceRanker.candidate_value(device, "domain", ()) or ())
                    )
                }
                & preferred_domains
            )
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
        for index, device in enumerate(current_scored_devices):
            candidate_key = str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            )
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
        if not eligible_keys and scored_devices:
            # Weak/flat distributions retain one uncertain candidate; semantic
            # search remains available to recover a missed target.
            eligible_keys.add(str(
                SourceRanker.candidate_value(scored_devices[0], "id", "")
                or SourceRanker.candidate_value(scored_devices[0], "name", "")
            ))
        selected: list[T] = []
        decisions: list[dict[str, object]] = []
        selected_keys: set[str] = set()
        previous_score = top_score
        # A direct, exact identity mention is stronger current-turn evidence
        # than continuity. Preserve historical targets for ambiguous language,
        # including false-high distributions, but never replace an explicitly
        # requested new target such as "Current lamp".
        has_explicit_current_target = any(
            DeviceRanker.device_target_score(query, device) >= 0.9
            for device in devices
        )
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
        if len(preferred_areas) > 1:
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
            area_keys = set(best_by_area.values())
            candidate_keys |= area_keys
            scored_devices = [devices_by_key[key] for key in best_by_area.values()] + [
                device for device in scored_devices
                if str(
                    SourceRanker.candidate_value(device, "id", "")
                    or SourceRanker.candidate_value(device, "name", "")
                ) not in area_keys
            ]
        if preserved_keys:
            # Membership alone is insufficient: a preserved target at rank five
            # used to lose its slot to four weak current matches. Reserve slots
            # before filling the budget, without overriding an explicit new target.
            scored_devices.sort(key=lambda device: (
                str(SourceRanker.candidate_value(device, "id", "")
                    or SourceRanker.candidate_value(device, "name", "")) not in preserved_keys,
            ))
        target_count = min(ceiling, len(candidate_keys))

        for index, device in enumerate(scored_devices):
            candidate_key = str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            )
            current_score = scores.get(candidate_key, 0.0)
            score = final_scores.get(candidate_key, current_score)
            candidate_margin = max(0.0, top_score - current_score)
            supporting_signals = support.get(candidate_key, ())
            raw_candidate_domains = SourceRanker.candidate_value(device, "domain", ()) or ()
            if isinstance(raw_candidate_domains, str):
                raw_candidate_domains = (raw_candidate_domains,)
            candidate_domains = {
                str(value).casefold() for value in raw_candidate_domains
            }
            preferred = bool(preferred_domains & candidate_domains)
            plausible = candidate_key in candidate_keys
            preserved = candidate_key in preserved_keys
            if preferred_domain_candidates and not preferred and not preserved:
                plausible = False
            if preferred_area_candidates and candidate_key not in preferred_area_candidates and not preserved:
                plausible = False
            include = (
                plausible
                and len(selected) < ceiling
                and (preserved or len(selected) < target_count)
            )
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
                selected.append(device)
                selected_keys.add(candidate_key)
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

        # A tight ceiling can otherwise fill before a preserved target is
        # reached in the current-score ordering. Replace the weakest selected
        # item so successful target continuity survives the final gate.
        missing_preserved = [
            device for device in scored_devices
            if str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            ) in preserved_keys and str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            ) not in selected_keys
        ]
        for device in missing_preserved:
            if len(selected) < ceiling:
                selected.append(device)
                selected_keys.add(str(
                    SourceRanker.candidate_value(device, "id", "")
                    or SourceRanker.candidate_value(device, "name", "")
                ))
                continue
            if not selected:
                break
            replaced = selected.pop()
            replaced_key = str(
                SourceRanker.candidate_value(replaced, "id", "")
                or SourceRanker.candidate_value(replaced, "name", "")
            )
            selected_keys.discard(replaced_key)
            selected.append(device)
            selected_keys.add(str(
                SourceRanker.candidate_value(device, "id", "")
                or SourceRanker.candidate_value(device, "name", "")
            ))

        # Fill only from the confidence band if ordering or area filtering
        # left the initial pass short.
        if len(selected) < target_count:
            for device in scored_devices:
                candidate_key = str(
                    SourceRanker.candidate_value(device, "id", "")
                    or SourceRanker.candidate_value(device, "name", "")
                )
                if candidate_key in selected_keys or candidate_key not in candidate_keys:
                    continue
                selected.append(device)
                selected_keys.add(candidate_key)
                decision = next(
                    (item for item in decisions if item["candidate"] == candidate_key),
                    None,
                )
                if decision is None:
                    decisions.append({
                        "candidate": candidate_key,
                        "included": True,
                        "reason": "included from the confidence band",
                        "score": round(scores.get(candidate_key, 0.0), 6),
                        "supporting_signals": support.get(candidate_key, ()),
                    })
                else:
                    decision["included"] = True
                    decision["reason"] = "included from the confidence band"
                if len(selected) >= target_count:
                    break

        # The configured minimum is a safety floor after confidence pruning,
        # never a desired count. Preserve the highest-ranked remaining items
        # only when the confidence band is smaller than that floor.
        safety_target = min(ceiling, min_limit, len(scored_devices))
        if len(selected) < safety_target:
            for device in scored_devices:
                candidate_key = str(
                    SourceRanker.candidate_value(device, "id", "")
                    or SourceRanker.candidate_value(device, "name", "")
                )
                if candidate_key in selected_keys:
                    continue
                selected.append(device)
                selected_keys.add(candidate_key)
                decision = next(
                    (item for item in decisions if item["candidate"] == candidate_key),
                    None,
                )
                if decision is None:
                    decisions.append({
                        "candidate": candidate_key,
                        "included": True,
                        "reason": "included to satisfy configured safety minimum",
                        "score": round(scores.get(candidate_key, 0.0), 6),
                        "supporting_signals": support.get(candidate_key, ()),
                    })
                else:
                    decision["included"] = True
                    decision["reason"] = "included to satisfy configured safety minimum"
                if len(selected) >= safety_target:
                    break

        # A joint embedding must not replace a literally named target with a
        # related device. Change only selections missing scoped identities;
        # preserve the ordinary ranking when all named targets are present.
        scoped_keys = {key for key, device in devices_by_key.items() if DeviceRanker._device_identity(query, device)[1]}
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
        scoped_keys.update(next(iter(owners)) for owners in alias_owners.values() if len(owners) == 1)
        if 0 < len(scoped_keys) <= ceiling and not scoped_keys <= selected_keys:
            for candidate_key, device in devices_by_key.items():
                if candidate_key not in scoped_keys or candidate_key in selected_keys:
                    continue
                replace_index = next((index for index in range(len(selected) - 1, -1, -1)
                                      if str(SourceRanker.candidate_value(selected[index], "id", "")
                                             or SourceRanker.candidate_value(selected[index], "name", "")) not in scoped_keys), None)
                if replace_index is not None:
                    replaced = selected[replace_index]
                    selected_keys.discard(str(SourceRanker.candidate_value(replaced, "id", "")
                                              or SourceRanker.candidate_value(replaced, "name", "")))
                    selected[replace_index] = device
                elif len(selected) < ceiling:
                    selected.append(device)
                selected_keys.add(candidate_key)
            for decision in decisions:
                included = decision["candidate"] in selected_keys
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
            selected_candidates=[
                str(SourceRanker.candidate_value(device, "id", ""))
                for device in selected
            ],
            candidate_decisions=decisions,
        )
        return selected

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
                *(SourceRanker.candidate_value(device, "area_aliases", ()) or ()),
            )
            alias_text = f" {SourceRanker.normalize(alias)} "
            if any(location and f" {SourceRanker.normalize(location)} " in alias_text for location in locations):
                # A literal translated alias containing its registered room
                # has the same scope as a literal English friendly name.
                return 2.0, True
        if any(literal(alias) and DeviceRanker.locationless_names(device, (alias,)) for alias in aliases):
            return 1.0, False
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
