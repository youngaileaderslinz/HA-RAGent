"""Metadata-only room continuations must preserve type and essential ambiguity."""

from types import SimpleNamespace

import pytest

from custom_components.ha_ragent.src.homeassistant.helpers.device_ranker import DeviceRanker
from custom_components.ha_ragent.src.models.retrieval.target_group import TargetGroup
from custom_components.ha_ragent.src.models.retrieval.confidence_assessment import ConfidenceAssessment


def device(entity_id, name, area, domain="light", aliases=(), area_aliases=()):
    return SimpleNamespace(
        id=entity_id, friendly_name=name, area_name=area, floor_name="Ground Floor",
        domain=[domain], aliases=list(aliases), area_aliases=list(area_aliases), floor_aliases=[],
    )


def test_room_continuation_keeps_bedside_type_over_other_lights_and_fans():
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1")
    target = device("light.second", "Bedroom 2 Bedside Lamp", "Bedroom 2")
    other = device("light.ceiling", "Bedroom 2 Ceiling Light", "Bedroom 2")
    fan = device("fan.second", "Bedroom 2 Fan", "Bedroom 2", "fan")
    assert DeviceRanker.room_followup_candidates(
        "Do the same in Bedroom 2", [previous, target, other, fan],
        [TargetGroup(entities=(previous.id,))], {"bedroom 2"},
    ) == [target]


def test_new_explicit_type_does_not_inherit_the_previous_lamp():
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1")
    target = device("light.second", "Bedroom 2 Bedside Lamp", "Bedroom 2")
    fan = device("fan.second", "Bedroom 2 Fan", "Bedroom 2", "fan")
    assert DeviceRanker.room_followup_candidates(
        "Turn on the fan in Bedroom 2", [previous, target, fan],
        [TargetGroup(entities=(previous.id,))], {"bedroom 2"},
    ) == []


def test_explicit_type_absent_from_the_room_still_overrides_history():
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1")
    target = device("light.second", "Bedroom 2 Bedside Lamp", "Bedroom 2")
    sensor = device("sensor.first", "Bedroom 1 Temperature Sensor", "Bedroom 1", "sensor")
    assert DeviceRanker.room_followup_candidates(
        "What is the temperature in Bedroom 2", [previous, target, sensor],
        [TargetGroup(entities=(previous.id,))], {"bedroom 2"},
    ) == []


def test_whole_room_lights_do_not_inherit_a_single_bedside_lamp():
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1")
    bedside = device("light.second", "Bedroom 2 Bedside Lamp", "Bedroom 2")
    ceiling = device("light.ceiling", "Bedroom 2 Ceiling Light", "Bedroom 2")
    assert DeviceRanker.room_followup_candidates(
        "Turn on all lights in Bedroom 2", [previous, bedside, ceiling],
        [TargetGroup(entities=(previous.id,))], {"bedroom 2"},
    ) == []


def test_duplicate_named_types_remain_ambiguous():
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1")
    duplicates = [device(f"light.second_{index}", "Bedroom 2 Bedside Lamp", "Bedroom 2") for index in range(2)]
    assert DeviceRanker.room_followup_candidates(
        "And in Bedroom 2", [previous, *duplicates],
        [TargetGroup(entities=(previous.id,))], {"bedroom 2"},
    ) == []


def test_removing_location_keeps_floor_in_floor_lamp():
    lamp = device("light.floor", "Living Room Floor Lamp", "Living Room")
    assert DeviceRanker.locationless_names(lamp) == {frozenset({"floor", "lamp"})}


def test_reading_type_can_continue_without_any_action_tool_call():
    previous = device("sensor.first", "Bathroom Humidity Sensor", "Bathroom", "sensor")
    target = device("sensor.second", "Bedroom 2 Humidity Sensor", "Bedroom 2", "sensor")
    light = device("light.second", "Bedroom 2 Ceiling Light", "Bedroom 2")
    assert DeviceRanker.room_followup_candidates(
        "And in Bedroom 2", [previous, target, light], [], {"bedroom 2"},
        ["What is the humidity in the Bathroom?"],
    ) == [target]


def test_room_clarification_resolves_a_previously_named_type_without_an_action():
    first = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1")
    target = device("light.third", "Bedroom 3 Bedside Lamp", "Bedroom 3")
    other = device("light.ceiling", "Bedroom 3 Ceiling Light", "Bedroom 3")
    assert DeviceRanker.room_followup_candidates(
        "Bedroom 3", [first, target, other], [], {"bedroom 3"},
        ["Turn on the Bedside Lamp"],
    ) == [target]


def test_room_clarification_narrows_a_shared_area_alias():
    first = device("fan.first", "Bedroom 1 Fan", "Bedroom 1", "fan", area_aliases=("bedroom",))
    second = device("fan.second", "Bedroom 2 Fan", "Bedroom 2", "fan", area_aliases=("bedroom",))
    third = device("light.third", "Bedroom 3 Ceiling Light", "Bedroom 3", area_aliases=("bedroom",))
    assert DeviceRanker.room_followup_candidates(
        "Bedroom 2", [first, second, third], [], {"bedroom 2"},
        ["Start a fan in a bedroom. Ask which room first."],
    ) == [second]


def test_room_overlap_does_not_make_a_fan_an_explicit_temperature_target():
    fan = device("fan.first", "Bedroom 1 Fan", "Bedroom 1", "fan", aliases=("Fan",))
    assert DeviceRanker.device_target_score(
        "Compare the temperatures in Bedroom 1, Bedroom 3 and the Office", fan,
    ) == 0
    assert DeviceRanker.device_target_score("Bedroom 1", fan) == 0


def test_scoped_sensor_name_beats_a_type_alias_from_another_clause():
    sensor = device("sensor.humidity", "Bathroom Humidity Sensor", "Bathroom", "sensor", aliases=("Humidity Sensor",))
    fan = device("fan.bathroom", "Bathroom Fan", "Bathroom", "fan", aliases=("Fan",))
    query = "Turn on the Kitchen Extractor Fan and tell me the Bathroom Humidity"
    assert DeviceRanker.device_target_score(query, sensor) > DeviceRanker.device_target_score(query, fan)


def test_dictionary_candidates_do_not_treat_location_as_identity():
    fan = {"name": "fan.first", "friendly_name": "Bedroom 1 Fan", "area": "Bedroom 1", "domain": ["fan"], "aliases": ["Fan"]}
    assert DeviceRanker.device_target_score("Temperature in Bedroom 1", fan) == 0


def test_a_room_only_friendly_name_is_not_a_specific_sensor_match():
    generic = device("sensor.room", "Bathroom", "Bathroom", "sensor")
    sensor = device("sensor.humidity", "Bathroom Humidity Sensor", "Bathroom", "sensor")
    query = "Tell me the Bathroom Humidity"
    assert DeviceRanker.device_target_score(query, generic) == 0
    assert DeviceRanker.device_target_score(query, sensor) > 0


def test_numeric_settings_do_not_fuzzily_select_another_numbered_device():
    lamp = device("light.lamp_50", "Bedroom 1 Lamp 50", "Bedroom 1", aliases=("Lamp 50",))
    assert DeviceRanker.device_target_score("Set the lamp to 5 percent", lamp) < 0.9


@pytest.mark.parametrize("query", ["Set lamps in Zone 1 to 3%", "Set lamps in Zone 1 to 3.5"])
def test_numeric_settings_do_not_extend_the_room_list(query):
    lamps = [device(f"light.zone_{n}", f"Zone {n} Lamp", f"Zone {n}", aliases=("Lamp",)) for n in (1, 3)]
    confidence = ConfidenceAssessment("low", candidate_scores=tuple((lamp.id, 0.9) for lamp in lamps))
    selected = DeviceRanker.select_device_candidates(query, lamps, 1, 2, confidence, preferred_areas={"zone 1"})
    assert selected == lamps[:1]


def test_numbered_area_list_survives_another_fully_named_device():
    records = [
        device("fan.bath", "Bathroom Fan", "Bathroom", "fan", aliases=("Fan",)),
        device("sensor.bath", "Bathroom Temperature", "Bathroom", "sensor"),
        device("fan.a", "Bedroom 1 Fan", "Bedroom 1", "fan", aliases=("Fan",)),
        device("fan.b", "Bedroom 2 Fan", "Bedroom 2", "fan", aliases=("Fan",)),
    ]
    confidence = ConfidenceAssessment("low", candidate_scores=tuple(
        (record.id, score) for record, score in zip(records, (0.98, 0.9, 0.62, 0.6), strict=True)
    ))
    selected = DeviceRanker.select_device_candidates(
        "Start the fans in bedrooms 1 and 2. Keep the bathroom fan off.",
        records, 1, 3, confidence, preferred_areas={"bathroom"},
    )
    assert [item.id for item in selected] == ["fan.bath", "fan.a", "fan.b"]


def test_scoped_cover_survives_a_higher_semantic_score_for_a_sensor():
    records = [
        device("fan.kitchen", "Kitchen Extractor Fan", "Kitchen", "fan"),
        device("light.office", "Office Desk Lamp", "Office"),
        device("sensor.humidity", "Bathroom Humidity Sensor", "Bathroom", "sensor"),
        device("sensor.garage", "Garage Temperature Sensor", "Garage", "sensor"),
        device("cover.garage", "Garage Door Cover", "Garage", "cover"),
    ]
    confidence = ConfidenceAssessment("high", candidate_scores=tuple((d.id, 0.9 if i < 4 else 0.1) for i, d in enumerate(records)))
    selected = DeviceRanker.select_device_candidates(
        "Turn on the Kitchen Extractor Fan and Office Desk Lamp, open the Garage Door, and read the Bathroom Humidity",
        records, 2, 4, confidence,
    )
    assert len(selected) == 4
    assert records[4] in selected and records[3] not in selected


def test_reading_comparison_retains_the_two_requested_temperature_sensors():
    garage = device("sensor.garage", "Garage Temperature Sensor", "Garage", "sensor")
    office = device("sensor.office", "Office Temperature Sensor", "Office", "sensor")
    irrelevant = device("sensor.living", "Living Room Temperature Sensor", "Living Room", "sensor")
    assert set(d.id for d in DeviceRanker.recent_reading_candidates(
        "Which of those rooms is warmer?", [garage, office, irrelevant],
        ["What are the temperatures in the Garage and Office?"],
    )) == {garage.id, office.id}


def test_new_explicit_sensor_type_overrides_prior_readings():
    temperature = device("sensor.temperature", "Office Temperature Sensor", "Office", "sensor")
    humidity = device("sensor.humidity", "Bathroom Humidity Sensor", "Bathroom", "sensor")
    assert DeviceRanker.recent_reading_candidates(
        "What is the humidity?", [temperature, humidity], ["What is the temperature in the Office?"],
    ) == []


def test_reading_references_do_not_guess_between_duplicate_sensors():
    sensors = [device(f"sensor.office_{i}", "Office Temperature Sensor", "Office", "sensor") for i in range(2)]
    assert DeviceRanker.recent_reading_candidates(
        "Which is warmer?", sensors, ["What is the temperature in the Office?"],
    ) == []


@pytest.mark.parametrize("query", ["And in the Office?", "Und im Büro?", "Und im Bu\u0308ro?"])
def test_room_continuation_ignores_connectors_in_registered_aliases(query):
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1", aliases=("Nachttischlampe im Schlafzimmer 1",), area_aliases=("Schlafzimmer 1",))
    target = device("light.office", "Office Bedside Lamp", "Office", aliases=("Nachttischlampe im Büro",), area_aliases=("Büro",))
    other = device("light.desk", "Office Desk Lamp", "Office", aliases=("Schreibtischlampe im Büro",), area_aliases=("Büro",))
    records = [previous, target, other]
    areas = DeviceRanker.requested_areas(query, records)
    assert areas == {"office"}
    assert DeviceRanker.room_followup_candidates(query, records, [TargetGroup(entities=(previous.id,))], areas) == [target]


@pytest.mark.parametrize("prior_request,query", [
    ("What are the temperatures in Bedroom 1?", "And in Bedroom 2?"),
    ("Wie hoch sind die Temperaturen in Schlafzimmer 1?", "Und in Schlafzimmer 2?"),
])
def test_reading_room_continuation_handles_word_forms_and_platform_suffixes(prior_request, query):
    previous = device("sensor.first", "Bedroom 1 Temperature Sensor", "Bedroom 1", "sensor", aliases=("Temperatur",), area_aliases=("Schlafzimmer 1",))
    target = device("sensor.second", "Bedroom 2 Temperature", "Bedroom 2", "sensor", aliases=("Temperatur",), area_aliases=("Schlafzimmer 2",))
    light = device("light.second", "Bedroom 2 Ceiling Light", "Bedroom 2", area_aliases=("Schlafzimmer 2",))
    assert DeviceRanker.room_followup_candidates(query, [previous, target, light], [], {"bedroom 2"}, [prior_request]) == [target]


@pytest.mark.parametrize("prior_request", ["Turn on the Ceiling Light", "Schalte das Deckenlicht ein"])
def test_newer_pending_type_overrides_an_older_successful_target(prior_request):
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1", aliases=("Nachttischlampe",))
    bedside = device("light.second", "Bedroom 2 Bedside Lamp", "Bedroom 2", aliases=("Nachttischlampe",))
    ceiling = device("light.ceiling", "Bedroom 2 Ceiling Light", "Bedroom 2", aliases=("Deckenlicht",))
    assert DeviceRanker.room_followup_candidates(
        "Bedroom 2", [previous, bedside, ceiling], [TargetGroup(entities=(previous.id,))], {"bedroom 2"},
        ["Turn on the Bedroom 1 Bedside Lamp", prior_request],
    ) == [ceiling]


def test_ambiguous_newer_type_does_not_fall_back_to_an_older_lamp():
    previous = device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1")
    bedside = device("light.second", "Bedroom 2 Bedside Lamp", "Bedroom 2")
    fans = [device(f"fan.second_{i}", "Bedroom 2 Fan", "Bedroom 2", "fan") for i in range(2)]
    assert DeviceRanker.room_followup_candidates(
        "Bedroom 2", [previous, bedside, *fans], [TargetGroup(entities=(previous.id,))], {"bedroom 2"},
        ["Turn on the Bedroom 1 Bedside Lamp", "Turn on the Fan"],
    ) == []


@pytest.mark.parametrize("query", ["Which is warmer?", "Welcher Raum ist wärmer?"])
def test_reading_references_share_types_across_platform_suffixes(query):
    garage = device("sensor.garage", "Garage Temperature", "Garage", "sensor")
    office = device("sensor.office", "Office Temperature Sensor", "Office", "sensor")
    irrelevant = device("sensor.living", "Living Room Temperature", "Living Room", "sensor")
    assert {d.id for d in DeviceRanker.recent_reading_candidates(
        query, [garage, office, irrelevant], ["What is the temperature in the Garage?", "What is the temperature in the Office?"],
    )} == {garage.id, office.id}


def test_localized_scoped_aliases_survive_a_full_candidate_batch():
    target = device("light.office", "Office Desk Lamp", "Office", aliases=("Büro Schreibtischlampe",), area_aliases=("Büro",))
    distractors = [device(f"light.other_{i}", f"Room {i} Desk Lamp", f"Room {i}", aliases=("Schreibtischlampe",)) for i in range(4)]
    records = [*distractors, target]
    confidence = ConfidenceAssessment("high", candidate_scores=tuple((d.id, 0.95 if d is not target else 0.01) for d in records))
    selected = DeviceRanker.select_device_candidates("Schalte die Büro Schreibtischlampe ein", records, 2, 4, confidence)
    assert target in selected
    assert len(selected) == 4


def test_unscoped_type_alias_does_not_become_scoped_by_platform_suffix_removal():
    lamp = device("light.first", "Bedroom 1 Ceiling Light", "Bedroom 1", aliases=("Ceiling Light",))
    assert DeviceRanker._device_identity("Turn on the Ceiling Light", lamp) == (1.0, False)


def test_room_continuation_keeps_all_types_in_a_confirmed_group():
    first = device("light.first", "Living Room Ceiling Light", "Living Room")
    second = device("light.second", "Living Room Floor Lamp", "Living Room")
    target_first = device("light.third", "Office Ceiling Light", "Office")
    target_second = device("light.fourth", "Office Floor Lamp", "Office")
    result = DeviceRanker.room_followup_candidates(
        "And in the Office", [first, second, target_first, target_second],
        [TargetGroup(entities=(first.id, second.id))], {"office"}, ["Turn on all lights in the Living Room"],
    )
    assert {record.id for record in result} == {target_first.id, target_second.id}


@pytest.mark.parametrize("query,current_floor,expected", [
    ("Büro im Obergeschoss", "", {"upper office"}),
    ("Office upstairs", "", {"upper office"}),
    ("Büro", "Ground", {"ground office"}),
    ("Büro", "", {"ground office", "upper office"}),
    ("Ground Office", "Upper", {"ground office"}),
])
def test_floor_qualifiers_disambiguate_shared_room_aliases(query, current_floor, expected):
    lower = device("light.lower", "Ground Office Desk Lamp", "Ground Office", area_aliases=("Büro",))
    upper = device("light.upper", "Upper Office Desk Lamp", "Upper Office", area_aliases=("Büro",))
    lower.floor_name, lower.floor_aliases = "Ground", ["Erdgeschoss"]
    upper.floor_name, upper.floor_aliases = "Upper", ["Obergeschoss", "upstairs"]
    assert DeviceRanker.requested_areas(query, [lower, upper], current_floor) == expected


def test_unique_registered_nickname_is_retained_without_a_literal_room_name():
    door = device("cover.garage", "Garage Door Cover", "Garage", "cover", aliases=("Garagentor",))
    distractors = [device(f"sensor.other_{i}", f"Room {i} Temperature Sensor", f"Room {i}", "sensor") for i in range(4)]
    records = [*distractors, door]
    confidence = ConfidenceAssessment("high", candidate_scores=tuple((d.id, 0.9 if d is not door else 0.01) for d in records))
    selected = DeviceRanker.select_device_candidates("Öffne das Garagentor", records, 2, 4, confidence)
    assert door in selected
    assert len(selected) == 4


@pytest.mark.parametrize("other_score, expected", [(0.86, "relay.b2"), (0.72, "meter.a")])
def test_room_winners_break_close_domain_ties_only(other_score, expected):
    records = [
        device("relay.a", "Alpha East", "Alpha", "relay"),
        device("relay.b", "Beta East", "Beta", "relay"),
        device("meter.a", "Alpha Meter", "Alpha", "meter"),
        device("relay.b2", "Beta West", "Beta", "relay"),
    ]
    confidence = ConfidenceAssessment("low", candidate_scores=tuple(
        (record.id, score) for record, score in zip(records, (0.96, 0.94, 0.91, other_score), strict=True)
    ))
    selected = DeviceRanker.select_device_candidates(
        "Alpha Beta", records, 1, 3, confidence, preferred_areas={"alpha", "beta"},
    )
    assert [record.id for record in selected] == ["relay.a", "relay.b", expected]


def test_matching_measurements_do_not_pull_in_unrelated_room_controls():
    records = [
        device("sensor.a", "Alpha Temperature", "Alpha", "sensor"),
        device("sensor.b", "Beta Temperature", "Beta", "sensor"),
        device("relay.b", "Beta Relay", "Beta", "relay"),
    ]
    for measurement in records[:2]:
        measurement.unit_of_measurement = "°C"
    confidence = ConfidenceAssessment("low", candidate_scores=tuple(
        (record.id, score) for record, score in zip(records, (0.95, 0.94, 0.91), strict=True)
    ))
    selected = DeviceRanker.select_device_candidates(
        "Temperature in Alpha + Beta", records, 1, 3, confidence, preferred_areas={"alpha", "beta"},
    )
    assert selected == records[:2]


def test_confidence_backfill_respects_area_and_domain():
    records = [
        device("relay.a", "Alpha East", "Alpha", "relay"),
        device("meter.a", "Alpha Meter", "Alpha", "meter"),
        device("relay.b", "Beta East", "Beta", "relay"),
    ]
    confidence = ConfidenceAssessment("low", candidate_scores=tuple((item.id, 0.9) for item in records))
    selected = DeviceRanker.select_device_candidates(
        "Alpha", records, 1, 3, confidence, preferred_areas={"alpha"}, preferred_domains={"relay"},
    )
    assert selected == records[:1]


def test_shared_domain_can_resolve_a_room_tie_but_not_a_clear_mixed_request():
    records = [
        device("relay.a", "Alpha East", "Alpha", "relay"),
        device("relay.a2", "Alpha West", "Alpha", "relay"),
        device("meter.b", "Beta Meter", "Beta", "meter"),
        device("relay.b", "Beta East", "Beta", "relay"),
    ]
    for score, expected in [(0.87, "relay.b"), (0.78, "meter.b")]:
        confidence = ConfidenceAssessment("low", candidate_scores=tuple(
            (record.id, value) for record, value in zip(records, (0.98, 0.94, 0.89, score), strict=True)
        ))
        selected = DeviceRanker.select_device_candidates(
            "Alpha Beta", records, 1, 3, confidence, preferred_areas={"alpha", "beta"},
        )
        assert [record.id for record in selected] == ["relay.a", expected, "relay.a2"]


def test_unique_alias_uses_free_slot_before_displacing_another_target():
    first = device("relay.a", "Alpha East", "Alpha", "relay")
    second = device("relay.b", "Beta West", "Beta", "relay", aliases=("Nova",))
    confidence = ConfidenceAssessment("high", candidate_scores=((first.id, 0.95), (second.id, 0.01)))
    assert DeviceRanker.select_device_candidates("Alpha + Nova", [first, second], 1, 2, confidence) == [first, second]


def test_shared_type_alias_does_not_override_the_normal_confidence_order():
    first = device("fan.first", "Bedroom 1 Fan", "Bedroom 1", "fan", aliases=("Ventilator",))
    second = device("fan.second", "Bedroom 2 Fan", "Bedroom 2", "fan", aliases=("Ventilator",))
    confidence = ConfidenceAssessment("high", candidate_scores=((first.id, 0.95), (second.id, 0.01)))
    assert DeviceRanker.select_device_candidates("Ventilator einschalten", [first, second], 1, 1, confidence) == [first]
