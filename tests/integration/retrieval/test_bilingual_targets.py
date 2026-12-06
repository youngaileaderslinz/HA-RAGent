"""Exercise multilingual target selection through the full retrieval pipeline."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
from custom_components.ha_ragent.src.models.retrieval.target_group import TargetGroup


def retrieve(query, devices, continuity=None, maximum=2):
    # Deliberately misleading semantic evidence: metadata must repair it.
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=devices),
        async_retrieve_scored_objects=AsyncMock(return_value=[
            ScoredResult(device, 0.99 - index * 0.2, index + 1)
            for index, device in enumerate(devices)
        ]),
    )
    retriever = ConversationRetriever(None, SimpleNamespace(options={}, vector_db_backend=backend),
                                       "entry", "agent", SimpleNamespace(data={}))
    selected = asyncio.run(retriever.async_retrieve_devices(
        [1.0, 0.0], query, minimum=1, maximum=maximum,
        continuity=continuity or ContinuityContext(), retrieval_method="automatic",
    ))
    return retriever, selected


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
