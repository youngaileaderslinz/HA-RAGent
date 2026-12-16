"""Exercise scoped device searches across names, retrieval modes and limits."""

import asyncio
from types import SimpleNamespace
import unicodedata
from unittest.mock import AsyncMock

import pytest
from homeassistant.helpers import llm

from custom_components.ha_ragent.src import const
from custom_components.ha_ragent.src.homeassistant.tools import search_tools
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
from custom_components.ha_ragent.src.translation import RAGentTranslations


@pytest.fixture
def search_environment(monkeypatch):
    devices = [
        Device("light.atelier", "Atelier Ceiling Light", "Atelier", "Upper", domain=["light"],
               aliases=["Éclairage de l’atelier"]),
        Device("fan.studio", "Studio Tower Fan", "Studio", "Upper", domain=["fan"],
               aliases=["Ventilateur du studio"]),
        Device("sensor.orchard", "Orchard Humidity", "Orchard", "Ground", domain=["sensor"],
               aliases=["Humedad del huerto"]),
        Device("switch.library", "Library Reading Outlet", "Library", "Ground", domain=["switch"],
               aliases=["Tomada da biblioteca"]),
    ]
    states = {
        device.id: SimpleNamespace(state=value, attributes={})
        for device, value in zip(devices, ("on", "off", "62", "off"), strict=True)
    }
    visibility = set(states)
    descriptions = [
        "what lights the atelier", "cool the studio with its tower fan",
        "humidity reading in the orchard", "power outlet for reading in the library",
    ]
    query_variants = {
        "ids": [device.id for device in devices],
        "names": [device.friendly_name for device in devices],
        "aliases": [unicodedata.normalize("NFD", device.aliases[0].upper()) for device in devices],
        "descriptions": descriptions,
    }
    query_positions = {query: index for queries in query_variants.values() for index, query in enumerate(queries)}

    async def embed(_config, query):
        return [float(query_positions[query])]

    async def embed_many(config, queries):
        return [await embed(config, query) for query in queries]

    async def retrieve(_object_type, _options, _collection, embedding, _limit):
        target = devices[int(embedding[0])]
        return [ScoredResult(target, 1.0, 1), *[
            ScoredResult(device, 0.1, rank)
            for rank, device in enumerate((device for device in devices if device != target), 2)
        ]]

    settings = {const.CONF_MIN_DEVICES_TO_EXTRACT: 2}
    embedder = SimpleNamespace(async_embed_text=AsyncMock(side_effect=embed),
                               async_embed_texts=AsyncMock(side_effect=embed_many))
    entry = SimpleNamespace(
        options={}, subentries={"agent": SimpleNamespace(data=settings)}, embedder_backend=embedder,
        vector_db_backend=SimpleNamespace(async_get_lexical_objects=AsyncMock(return_value=devices),
                                          async_retrieve_scored_objects=AsyncMock(side_effect=retrieve)),
    )
    hass = SimpleNamespace(data={const.DOMAIN: {"entry": entry}}, states=SimpleNamespace(get=states.get))
    monkeypatch.setattr(search_tools, "async_should_expose", lambda _hass, _scope, entity: entity in visibility)
    RAGentTranslations.default("en")
    tool = search_tools.RAGentSemanticSearchTool(hass, "entry", "agent")
    return tool, settings, devices, states, visibility, query_variants, embedder


@pytest.mark.parametrize("form", ("ids", "names", "aliases", "descriptions"))
@pytest.mark.parametrize("mode", (const.RETRIEVAL_METHOD_AUTOMATIC, const.RETRIEVAL_METHOD_LEXICAL,
                                  const.RETRIEVAL_METHOD_VECTOR))
@pytest.mark.parametrize("limit", (1, 2, 4, 10))
@pytest.mark.parametrize("scope", ("all", "hidden_entity", "state_filter"))
def test_search_matrix(search_environment, form, mode, limit, scope):
    tool, settings, devices, states, visibility, variants, embedder = search_environment
    settings[const.CONF_RETRIEVAL_METHOD] = mode
    settings[const.CONF_MAX_DEVICES_TO_EXTRACT] = limit
    args = {"search_queries": variants[form]}
    if scope == "hidden_entity":
        visibility.remove(devices[0].id)
    elif scope == "state_filter":
        args["filters"] = {"state": "off"}

    result = asyncio.run(tool.async_call(tool.hass, llm.ToolInput(tool_name=tool.name, tool_args=args), None))
    data = getattr(result, "data", result)
    names = [item["entity_id"] for item in data["results"]]
    eligible = [device.id for device in devices if device.id in visibility
                and (scope != "state_filter" or states[device.id].state == "off")]

    assert data["status"] == "ok"
    assert set(names) <= set(eligible)
    assert len(names) == len(set(names)) == min(limit, len(eligible))
    direct = mode == const.RETRIEVAL_METHOD_AUTOMATIC and form != "descriptions"
    if direct:
        assert names == eligible[:limit]
        omitted = [query for device, query in zip(devices, variants[form], strict=True) if device.id in eligible[limit:]]
        assert data.get("unreturned_queries", []) == omitted
    if direct or mode == const.RETRIEVAL_METHOD_LEXICAL:
        embedder.async_embed_texts.assert_not_awaited()
    else:
        embedder.async_embed_texts.assert_awaited_once_with(settings, variants[form])
    embedder.async_embed_text.assert_not_awaited()


@pytest.mark.parametrize("response", ("exception", "short", "missing_vector"))
def test_embedding_batch_recovers_without_reordering_targets(search_environment, response):
    tool, settings, devices, _, _, variants, embedder = search_environment
    settings[const.CONF_RETRIEVAL_METHOD] = const.RETRIEVAL_METHOD_VECTOR
    settings[const.CONF_MAX_DEVICES_TO_EXTRACT] = 4
    queries = list(reversed(variants["descriptions"]))
    if response == "exception":
        embedder.async_embed_texts.side_effect = TimeoutError("batch unavailable")
    else:
        embedder.async_embed_texts.side_effect = None
        embedder.async_embed_texts.return_value = [[3.0]] if response == "short" else [[3.0], [], [1.0], [0.0]]

    result = asyncio.run(tool.async_call(tool.hass, llm.ToolInput(tool_name=tool.name, tool_args={
        "search_queries": queries,
    }), None))
    data = getattr(result, "data", result)

    assert [item["entity_id"] for item in data["results"]] == [device.id for device in reversed(devices)]
    embedder.async_embed_texts.assert_awaited_once_with(settings, queries)
    assert [call.args[1] for call in embedder.async_embed_text.await_args_list] == (
        [queries[1]] if response == "missing_vector" else queries
    )
