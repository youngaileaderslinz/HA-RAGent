"""Exercise multilingual target selection through the full retrieval pipeline."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.models.retrieval.target_group import TargetGroup


def retrieve(query, devices, continuity=None, minimum=1, maximum=4, predicate=None, method="automatic"):
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=devices),
        async_retrieve_scored_objects=AsyncMock(return_value=[]),
    )
    entry = SimpleNamespace(options={}, vector_db_backend=backend)
    retriever = ConversationRetriever(None, entry, "entry", "agent", SimpleNamespace(data={}, title="Test"))
    selected = asyncio.run(retriever.async_retrieve_devices(
        [1.0, 0.0], query, minimum=minimum, maximum=maximum,
        continuity=continuity or ContinuityContext(), retrieval_method=method, predicate=predicate,
    ))
    return retriever, selected


@pytest.mark.parametrize("query", [
    "Give me the temperatures in the Living Room, Office, Bedroom 1, Bedroom 3 and Garage.",
    "Nenne die Temperaturen in Wohnzimmer, Büro, Schlafzimmer 1, Schlafzimmer 3 und Garage.",
])
def test_five_readings_leave_one_room_missing_with_four_slots(query):
    rooms = [("Living Room", "Wohnzimmer"), ("Office", "Büro"), ("Bedroom 1", "Schlafzimmer 1"),
             ("Bedroom 3", "Schlafzimmer 3"), ("Garage", "Garage"), ("Kitchen", "Küche")]
    devices = [Device(f"sensor.temp_{i}", f"{room} Temperature Sensor", room, "Ground",
                      domain=["sensor"], aliases=["Temperatur"], area_aliases=[alias],
                      unit_of_measurement="°C") for i, (room, alias) in enumerate(rooms)]
    retriever, selected = retrieve(query, devices, maximum=4)
    assert len(selected) == 4
    assert not retriever.additional_readings
    assert {d.id for d in selected} < {d.id for d in devices[:5]}
    assert retriever.missing_requested_areas == {
        d.area_name.casefold() for d in devices[:5] if d not in selected
    }


def test_mixed_measurements_share_one_ceiling():
    rooms = [f"Zone {i}" for i in range(1, 15)]
    devices = [Device(f"sensor.room_{i}", f"{room} {kind}", room, "Ground",
                      domain=["sensor"], unit_of_measurement=unit)
               for i, room in enumerate(rooms)
               for kind, unit in [("Humidity", "%") if i % 2 else ("Temperature", "°C")]]
    query = "Give the temperatures and humidity readings in " + ", ".join(rooms)
    retriever, selected = retrieve(query, devices, maximum=4)
    assert len(selected) == 4
    assert not retriever.additional_readings
    assert len(retriever.missing_requested_areas) == 10


@pytest.mark.parametrize("query", [
    "Read the humidity in Zone 1 and 3.",
    "Wie hoch ist die Luftfeuchtigkeit in Bereich 1 und 3?",
])
def test_numbered_area_list_keeps_the_requested_measurement(query):
    sensors = [
        Device(f"sensor.zone_{n}", f"Zone {n} Humidity", f"Zone {n}", "Ground",
               domain=["sensor"], aliases=["Humidity", "Luftfeuchtigkeit"], area_aliases=[f"Bereich {n}"])
        for n in (1, 2, 3)
    ]
    other = Device("fan.zone_1", "Zone 1 Fan", "Zone 1", "Ground", domain=["fan"], area_aliases=["Bereich 1"])
    _, selected = retrieve(query, [other, *sensors])
    assert {item.id for item in selected} == {sensors[0].id, sensors[2].id}


@pytest.mark.parametrize("query", [
    "Turn on the Office Desk Lamp.",
    "Schalte die Schreibtischlampe im Büro ein.",
    "Schalte die Schreibtischlampe im Bu\u0308ro ein.",
])
def test_scoped_device_names_override_distractors_in_both_languages(query):
    target = Device("light.office", "Office Desk Lamp", "Office", "Ground", domain=["light"],
                    aliases=["Schreibtischlampe im Büro"], area_aliases=["Büro"])
    others = [Device(f"light.other_{i}", f"Room {i} Desk Lamp", f"Room {i}", "Ground",
                     domain=["light"], aliases=["Schreibtischlampe"]) for i in range(3)]
    _, selected = retrieve(query, [*others, target])
    assert target in selected
    assert len(selected) <= 2


@pytest.mark.parametrize("query,history", [
    ("And in Bedroom 2?", ("Turn on the Bedroom 1 Bedside Lamp", "Turn on the Ceiling Light")),
    ("Und in Schlafzimmer 2?", ("Schalte die Nachttischlampe in Schlafzimmer 1 ein", "Schalte das Deckenlicht ein")),
])
def test_pending_new_type_resolves_after_an_older_successful_action(query, history):
    previous = Device("light.first", "Bedroom 1 Bedside Lamp", "Bedroom 1", "Upper", domain=["light"],
                      aliases=["Nachttischlampe"], area_aliases=["Schlafzimmer 1"])
    bedside = Device("light.second", "Bedroom 2 Bedside Lamp", "Bedroom 2", "Upper", domain=["light"],
                     aliases=["Nachttischlampe"], area_aliases=["Schlafzimmer 2"])
    ceiling = Device("light.ceiling", "Bedroom 2 Ceiling Light", "Bedroom 2", "Upper", domain=["light"],
                     aliases=["Deckenlicht"], area_aliases=["Schlafzimmer 2"])
    group = TargetGroup(entities=(previous.id,))
    continuity = ContinuityContext(requests=history, latest_target_groups=(group,), target_groups=[(group, 1)])
    retriever, selected = retrieve(query, [previous, bedside, ceiling], continuity, maximum=1)
    assert selected == [ceiling]
    assert retriever.follow_up_devices == [ceiling]
    assert retriever.reading_reference_devices == []


@pytest.mark.parametrize("query,history", [
    ("Which of those rooms is warmer?", ("What is the temperature in the Garage?", "What is the temperature in the Office?")),
    ("Welcher dieser Räume ist wärmer?", ("Wie hoch ist die Temperatur in der Garage?", "Wie hoch ist die Temperatur im Büro?")),
])
def test_reading_comparisons_retain_only_recent_sensors_across_platform_suffixes(query, history):
    garage = Device("sensor.garage", "Garage Temperature", "Garage", "Ground", domain=["sensor"], aliases=["Temperatur"])
    office = Device("sensor.office", "Office Temperature Sensor", "Office", "Ground", domain=["sensor"],
                    aliases=["Temperatur"], area_aliases=["Büro"])
    irrelevant = Device("sensor.living", "Living Room Temperature", "Living Room", "Ground", domain=["sensor"])
    retriever, selected = retrieve(query, [irrelevant, office, garage], ContinuityContext(related_requests=history))
    assert {device.id for device in selected} == {garage.id, office.id}
    assert {device.id for device in retriever.reading_reference_devices} == {garage.id, office.id}
    assert retriever.follow_up_devices == []


@pytest.mark.parametrize("query", [
    "Turn on the Kitchen Extractor Fan and Office Desk Lamp, open the Garage Door, and read the Bathroom Humidity.",
    "Schalte den Dunstabzug in der Küche und die Schreibtischlampe im Büro ein, öffne das Garagentor und lies die Luftfeuchtigkeit im Bad.",
])
def test_compound_request_retains_scoped_names_and_a_unique_nickname_together(query):
    targets = [
        Device("fan.kitchen", "Kitchen Extractor Fan", "Kitchen", "Ground", domain=["fan"],
               aliases=["Dunstabzug in der Küche"], area_aliases=["Küche"]),
        Device("light.office", "Office Desk Lamp", "Office", "Ground", domain=["light"],
               aliases=["Schreibtischlampe im Büro"], area_aliases=["Büro"]),
        Device("cover.garage", "Garage Door Cover", "Garage", "Ground", domain=["cover"], aliases=["Garagentor"]),
        Device("sensor.bathroom", "Bathroom Humidity Sensor", "Bathroom", "Ground", domain=["sensor"],
               aliases=["Luftfeuchtigkeit im Bad"], area_aliases=["Bad"]),
    ]
    distractors = [Device(f"sensor.other_{i}", f"Room {i} Temperature Sensor", f"Room {i}", "Ground",
                          domain=["sensor"]) for i in range(3)]
    _, selected = retrieve(query, [*distractors, *targets], maximum=4)
    assert {device.id for device in selected} == {device.id for device in targets}


@pytest.mark.parametrize(("minimum", "maximum", "available", "count"), [
    (2, 10, 4, 2), (2, 10, 1, 1), (3, 1, 4, 1), (2, 0, 4, 0),
])
def test_weak_matches_fill_only_distinct_eligible_slots(minimum, maximum, available, count):
    devices = [Device(f"light.item_{i}", f"Fixture {i}", None, None, domain=["light"])
               for i in range(6)]
    allowed = devices[-available:]
    retriever, selected = retrieve(
        "Zyxwvu", devices + devices, minimum=minimum, maximum=maximum,
        predicate=lambda device: device in allowed,
    )
    assert len(selected) == len({device.id for device in selected}) == count
    assert all(device in allowed for device in selected)
    assert not retriever.additional_readings
    if maximum == 0:
        results = asyncio.run(retriever.async_retrieve_search_devices(
            [1.0, 0.0], "Zyxwvu", minimum=3, maximum=3, retrieval_method="automatic",
        ))
        assert len({device.id for device in results}) == 3


@pytest.mark.parametrize("query", ["Make it brighter", "Mach sie heller", "Sube el brillo"])
def test_brightness_keeps_latest_lamp_without_expanding_for_older_actions(query):
    lamps = [Device(f"light.lamp_{i}", f"Lamp {i}", None, None, domain=["light"]) for i in range(6)]
    latest = TargetGroup(entities=(lamps[-1].id,))
    old = TargetGroup(entities=(lamps[0].id,))
    context = ContinuityContext(latest_target_groups=(latest,), target_groups=[(latest, 1), (old, 0.4)],
                                entities={lamps[-1].id: 1, lamps[0].id: 0.4})
    _, selected = retrieve(query, lamps, context, maximum=10)
    assert selected == [lamps[-1]]


@pytest.mark.parametrize("query", ["Which was warmer?", "Wo war es wärmer?"])
def test_comparison_outlasts_intervening_action(query):
    lamp = Device("light.desk", "Desk Lamp", "Office", "", domain=["light"])
    sensors = [Device(f"sensor.temp_{i}", f"{room} Temperature", room, "", domain=["sensor"])
               for i, room in enumerate(("Office", "Kitchen"))]
    group = TargetGroup(entities=(lamp.id,))
    history = ("Office temperature?", "Kitchen temperature?", "Turn on Desk Lamp")
    context = ContinuityContext(requests=history, related_requests=history[:2], entities={lamp.id: 1},
                                latest_target_groups=(group,), target_groups=[(group, 1)])
    retriever, selected = retrieve(query, [lamp, *sensors], context)
    assert {d.id for d in selected} == {d.id for d in sensors}
    assert retriever.reading_reference_devices == selected
    assert retriever.follow_up_devices == []


@pytest.mark.parametrize("query", ["Humidity?", "Luftfeuchtigkeit?"])
def test_explicit_measurement_overrides_previous_lamp(query):
    lamp = Device("light.desk", "Desk Lamp", "Office", "", domain=["light"])
    sensor = Device("sensor.moisture", "Office Humidity", "Office", "", domain=["sensor"],
                    aliases=["Luftfeuchtigkeit"], device_class="humidity")
    group = TargetGroup(entities=(lamp.id,))
    context = ContinuityContext(latest_target_groups=(group,), target_groups=[(group, 1)], entities={lamp.id: 1})
    _, selected = retrieve(query, [lamp, sensor], context, maximum=1)
    assert selected == [sensor]


def test_independent_service_and_measurement_in_different_rooms():
    office, kitchen = [Device(f"sensor.{room.lower()}", f"{room} Humidity", room, "",
                             domain=["sensor"], device_class="humidity") for room in ("Office", "Kitchen")]
    cover = Device("cover.kitchen", "Kitchen Unit", "Kitchen", "", domain=["cover"],
                   services=["cover.open_cover"])
    _, selected = retrieve("Humidity in Office and open cover in Kitchen", [kitchen, office, cover])
    assert {d.id for d in selected} == {office.id, cover.id}


def test_generated_name_uses_translated_room_and_floor_without_overriding_registered_aliases():
    first = Device("light.a", "Desk Lamp", "Office", "Ground",
                   translation={"name": "Schreibtischlampe", "area": "Büro", "floor": "Erdgeschoss"})
    other = Device("light.b", "Desk Lamp", "Study", "Upper",
                   translation={"name": "Schreibtischlampe", "area": "Büro", "floor": "Obergeschoss"})
    _, selected = retrieve("Schreibtischlampe im Büro im Obergeschoss", [first, other], maximum=1)
    assert selected == [other]
    other.aliases = ["Schreibtischlampe"]
    _, selected = retrieve("Schreibtischlampe", [first, other], maximum=1)
    assert selected == [other]


@pytest.mark.parametrize("method", ["automatic", "lexical"])
def test_registered_alias_wins_over_generated_name_inside_command(method):
    generated = Device("light.a", "Lamp", "", "", translation={"name": "Lampe"})
    registered = Device("light.b", "Lamp", "", "", aliases=["Lampe"])
    _, selected = retrieve("Schalte Lampe ein", [generated, registered], maximum=1, method=method)
    assert selected == [registered]
