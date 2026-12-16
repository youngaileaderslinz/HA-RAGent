import asyncio
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_components.ha_ragent.src.const import (
    CONF_EXCLUDED_TOOLS,
    CONF_RETRIEVAL_METHOD,
    DOMAIN,
    CONF_EMBEDDING_MODEL,
    RETRIEVAL_METHOD_AUTOMATIC,
    RETRIEVAL_METHOD_LEXICAL,
    RETRIEVAL_METHOD_VECTOR,
    RAGENT_PREFIXED_REQUIRED_TOOL_NAMES,
)
from custom_components.ha_ragent.src.homeassistant.helpers import device_ranker, tool_ranker, source_ranker
from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever
from custom_components.ha_ragent.src.homeassistant.helpers.source_retriever import SourceRetriever
from custom_components.ha_ragent.src.homeassistant.ragent import RAGent
from custom_components.ha_ragent.src.homeassistant.tools.search_tools import RAGentSemanticSearchTool
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.memory import Memory
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.embedding.tool_metadata import ToolMetadata
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.models.retrieval.query_embedding import QueryEmbedding
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
from custom_components.ha_ragent.src.models.retrieval.target_group import TargetGroup
from custom_components.ha_ragent.src.models.retrieval.turn_context import TurnContext


@pytest.mark.parametrize("workflow", ["initial", "corrective"])
@pytest.mark.parametrize("scope", ["devices", "tools"])
@pytest.mark.parametrize("mode", [
    RETRIEVAL_METHOD_AUTOMATIC, RETRIEVAL_METHOD_LEXICAL, RETRIEVAL_METHOD_VECTOR,
])
@pytest.mark.parametrize("source_state", ["results", "empty", "failure"])
def test_retrieval_mode_controls_sources_and_final_order(workflow, scope, mode, source_state, monkeypatch):
    query = "Turbo ventilation"
    if scope == "devices":
        vector_winner = Device("fan.vector", "Opaque appliance", "", "")
        lexical_winner = Device("fan.lexical", query, "", "")
    else:
        vector_winner = LlmTool("VendorVector", "Opaque appliance")
        lexical_winner = LlmTool("VendorLexical", query)
    vector_results = [ScoredResult(vector_winner, 0.99, 1), ScoredResult(lexical_winner, 0.4, 2)]
    database = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(
            return_value=[] if source_state == "empty" else [lexical_winner],
        ),
        async_retrieve_scored_objects=AsyncMock(
            return_value=[] if source_state == "empty" else vector_results,
            side_effect=RuntimeError("vector backend unavailable") if source_state == "failure" else None,
        ),
    )
    embed = AsyncMock(return_value=[1.0, 0.0])
    entry = SimpleNamespace(
        options={CONF_RETRIEVAL_METHOD: mode},
        vector_db_backend=database,
        embedder_backend=SimpleNamespace(async_embed_text=embed),
    )
    subentry = SimpleNamespace(data={}, title="Test")
    if mode == RETRIEVAL_METHOD_VECTOR:
        def forbidden_lexical_scoring(*_args, **_kwargs):
            pytest.fail("Vector mode evaluated lexical evidence")
        monkeypatch.setattr(device_ranker, "lexical_index", forbidden_lexical_scoring)
        monkeypatch.setattr(tool_ranker, "lexical_index", forbidden_lexical_scoring)
        monkeypatch.setattr(source_ranker, "lexical_index", forbidden_lexical_scoring)

    if workflow == "initial":
        retriever = ConversationRetriever(None, entry, "entry", "agent", subentry)
        embedding = QueryEmbedding(lambda: embed({}, query))
        if scope == "devices":
            result = asyncio.run(retriever.async_retrieve_devices(
                embedding, query, minimum=1, maximum=1,
                continuity=ContinuityContext(), retrieval_method=mode,
            ))
            names = [device.id for device in result]
        else:
            result = asyncio.run(retriever.async_retrieve_tools(
                embedding,
                query,
                minimum=1,
                maximum=1,
                retrieval_method=mode,
            ))
            names = [tool.name for tool in result]
    else:
        search = RAGentSemanticSearchTool.__new__(RAGentSemanticSearchTool)
        search.entry_id = "entry"
        search.subentry_id = "agent"
        search.hass = Mock()
        search.hass.states.get.return_value = None
        search._iter_searchable_entries = lambda: iter([(entry, "agent", subentry, 1, 1, 1, 1)])
        search.set_search_context(latest_request=query)
        arguments = {"search_queries": [query], "scope": scope}
        result = asyncio.run(search._async_call(SimpleNamespace(tool_args=arguments)))
        assert result["status"] in {"ok", "no_matches"}
        assert result["mode"] == mode
        names = [search._results[candidate["id"]]["data"]["name"] for candidate in result["results"]]

    if source_state == "empty" or (source_state == "failure" and mode == RETRIEVAL_METHOD_VECTOR):
        assert names == []
    else:
        vector_wins = mode == RETRIEVAL_METHOD_VECTOR or (
            mode == RETRIEVAL_METHOD_AUTOMATIC and scope == "tools" and source_state == "results"
        )
        winner = vector_winner if vector_wins else lexical_winner
        assert names == [winner.id if scope == "devices" else winner.name]
    if mode == RETRIEVAL_METHOD_VECTOR:
        database.async_get_lexical_objects.assert_not_awaited()
    else:
        database.async_get_lexical_objects.assert_awaited_once()
    if mode == RETRIEVAL_METHOD_LEXICAL:
        database.async_retrieve_scored_objects.assert_not_awaited()
        embed.assert_not_awaited()
    else:
        database.async_retrieve_scored_objects.assert_awaited_once()
        embed.assert_awaited_once()


@pytest.mark.parametrize("mode,expected", [
    (RETRIEVAL_METHOD_LEXICAL, ["literal"]),
    (RETRIEVAL_METHOD_VECTOR, ["semantic"]),
    (RETRIEVAL_METHOD_AUTOMATIC, ["literal", "semantic"]),
])
def test_memory_recall_uses_selected_sources_and_counts_only_returned_facts(mode, expected):
    literal = Memory("literal", "Zorax 42", "")
    semantic = Memory("semantic", "Pevin", "")
    embed = AsyncMock(return_value=[1.0])
    database = SimpleNamespace(
        async_collection_has_objects=AsyncMock(return_value=True),
        async_get_lexical_objects=AsyncMock(return_value=[semantic, literal]),
        async_retrieve_scored_objects=AsyncMock(return_value=[ScoredResult(semantic, 0.95, 1)]),
        async_increment_memory_retrieval_counts=AsyncMock(),
    )
    subentry = SimpleNamespace(data={})
    entry = SimpleNamespace(subentries={"agent": subentry}, vector_db_backend=database)
    hass = SimpleNamespace(data={DOMAIN: {"entry": entry}})
    retriever = ConversationRetriever(hass, entry, "entry", "agent", subentry)
    result = asyncio.run(retriever.async_retrieve_memories(
        QueryEmbedding(embed), query=literal.content, retrieval_method=mode, minimum=0, maximum=2,
    ))
    assert [memory.id for memory in result] == expected
    assert database.async_get_lexical_objects.await_count == int(mode != RETRIEVAL_METHOD_VECTOR)
    assert database.async_retrieve_scored_objects.await_count == int(mode != RETRIEVAL_METHOD_LEXICAL)
    assert embed.await_count == int(mode != RETRIEVAL_METHOD_LEXICAL)
    database.async_increment_memory_retrieval_counts.assert_awaited_once_with({}, "memories_agent", expected)


def test_lexical_continuity_keeps_recent_context_without_embeddings():
    context = TurnContext(key="recent", text="previous request", entities=("fan.previous",))
    manager = Mock()
    manager.structured_turn_contexts.return_value = [context]
    embed = AsyncMock(side_effect=AssertionError("Lexical history used an embedding"))
    agent = SimpleNamespace(
        runtime_options={CONF_RETRIEVAL_METHOD: RETRIEVAL_METHOD_LEXICAL},
        _async_embed_retrieval_text=embed,
    )
    continuity = asyncio.run(RAGent._async_build_continuity_context(
        agent, manager, Mock(), QueryEmbedding(lambda: embed("current request")),
    ))
    assert context.key in continuity.selected_turn_keys
    assert "fan.previous" in continuity.entities
    embed.assert_not_awaited()


def test_continuity_batches_history_and_reuses_vectors_until_model_changes():
    past = [TurnContext(str(turn), f"prior turn {turn}") for turn in range(6)]
    embed = AsyncMock(return_value=[[1.0, 0.0]] * len(past))
    agent = SimpleNamespace(
        subentry=SimpleNamespace(data={CONF_EMBEDDING_MODEL: "a"}),
        entry=SimpleNamespace(embedder_backend=SimpleNamespace(async_embed_texts=embed), translations=None),
        _history_embeddings=OrderedDict(),
    )

    async def run():
        first = await RAGent._async_embed_history(agent, past)
        assert first == await RAGent._async_embed_history(agent, past)
        assert embed.await_count == 1
        assert embed.await_args.args[1] == [turn.text for turn in past]
        agent.subentry.data[CONF_EMBEDDING_MODEL] = "b"
        await RAGent._async_embed_history(agent, past)
        assert embed.await_count == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    "room_names,floor_names,light_names,requests",
    [
        pytest.param(
            ("Bedroom", "Hallway", "Bath", "Bathroom"),
            ("1st Floor", "2nd Floor"),
            ("Ceiling light", "Mirror light"),
            (
                "Turn on the light in the bathroom and the light in the hallway",
                "Turn on the light in the bathroom and the light in the hallway on the 2nd Floor",
            ),
            id="english",
        ),
        pytest.param(
            ("Schlafzimmer", "Flur", "Bad", "Badezimmer"),
            ("1. Obergeschoss", "2. Obergeschoss"),
            ("Deckenlicht", "Spiegelleuchte"),
            (
                "Schalte das Licht im Badezimmer und im Flur ein",
                "Schalte das Licht im Badezimmer und im Flur im 2. Obergeschoss ein",
            ),
            id="german",
        ),
    ],
)
@pytest.mark.parametrize("explicit_floor", [False, True], ids=["current-floor", "requested-floor"])
def test_automatic_retrieval_prefers_both_named_rooms_over_the_current_room(
    room_names, floor_names, light_names, requests, explicit_floor,
):
    bedroom_name, hallway_name, bathroom_name, bathroom_alias = room_names
    lower_floor, upper_floor = floor_names
    ceiling_light, mirror_light = light_names
    bedroom = Device("light.bedroom", ceiling_light, bedroom_name, upper_floor, domain=["light"])
    downstairs = Device(
        "light.downstairs", ceiling_light, f"{hallway_name} {lower_floor}", lower_floor, domain=["light"],
    )
    hallway = Device(
        "light.hallway", ceiling_light, f"{hallway_name} {upper_floor}", upper_floor, domain=["light"],
    )
    bathroom = Device(
        "light.bathroom", mirror_light, f"{bathroom_name} {upper_floor}", upper_floor,
        domain=["light"], area_aliases=[bathroom_alias],
    )
    devices = [bedroom, downstairs, hallway, bathroom]
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=devices),
        async_retrieve_scored_objects=AsyncMock(return_value=[
            ScoredResult(device, score, rank)
            for rank, (device, score) in enumerate(zip(devices, (0.99, 0.98, 0.76, 0.74)), 1)
        ]),
    )
    entry = SimpleNamespace(options={}, vector_db_backend=backend)
    retriever = ConversationRetriever(None, entry, "entry", "agent", SimpleNamespace(data={}))

    implicit_request, explicit_request = requests
    result = asyncio.run(retriever.async_retrieve_devices(
        [1.0, 0.0], explicit_request if explicit_floor else implicit_request,
        minimum=1, maximum=2, continuity=ContinuityContext(),
        retrieval_method=RETRIEVAL_METHOD_AUTOMATIC,
        current_area=bedroom_name, current_floor=lower_floor if explicit_floor else upper_floor,
    ))

    assert {device.id for device in result} == {hallway.id, bathroom.id}


def test_filtered_vector_fallback_starts_with_shortlist_and_can_expand():
    items = list(range(40))
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=items),
        async_retrieve_scored_objects=AsyncMock(
            side_effect=lambda *args: [ScoredResult(i, 1.0, i + 1) for i in items[:args[-1]]],
        ),
    )
    options = {CONF_RETRIEVAL_METHOD: RETRIEVAL_METHOD_VECTOR}

    def search(predicate):
        return asyncio.run(SourceRetriever.async_retrieve_sources(
            backend, int, options, "devices", [1.0], 4, predicate=predicate,
        ))[0]

    assert [item.item for item in search(lambda i: i < 8)] == [0, 1, 2, 3]
    backend.async_retrieve_scored_objects.assert_awaited_once()
    assert [item.item for item in search(lambda i: 12 <= i <= 15)] == [12, 13, 14, 15]
    assert [call.args[-1] for call in backend.async_retrieve_scored_objects.await_args_list] == [4, 4, 8, 16]
    assert search(lambda i: i > 50) == []
    backend.async_get_lexical_objects.assert_not_awaited()


def test_zero_optional_tool_limit_keeps_required_tool_without_source_queries(monkeypatch):
    required = LlmTool("ha_ragent__semantic_search", "Search")
    monkeypatch.setattr(
        ConversationRetriever, "_required_tools", staticmethod(lambda llm_api: [required]),
    )
    database = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(side_effect=AssertionError("Lexical source queried")),
        async_retrieve_scored_objects=AsyncMock(side_effect=AssertionError("Vector source queried")),
    )
    retriever = ConversationRetriever(
        None,
        SimpleNamespace(options={}, vector_db_backend=database),
        "entry", "agent", SimpleNamespace(data={}),
    )

    result = asyncio.run(retriever.async_retrieve_tools(
        None, "fan", minimum=0, maximum=0,
        retrieval_method=RETRIEVAL_METHOD_VECTOR, llm_api=object(),
    ))

    assert result == [required]
    database.async_get_lexical_objects.assert_not_awaited()
    database.async_retrieve_scored_objects.assert_not_awaited()


@pytest.mark.parametrize("workflow", ["initial", "corrective"])
@pytest.mark.parametrize("winner_score,excluded,expected", [
    (0.90, [], True),
    (0.81, [], False),
    (0.90, ["Z2"], False),
])
def test_automatic_selection_keeps_only_an_eligible_clear_vector_winner(workflow, winner_score, excluded, expected):
    query = "Get the grit off the rooftop solar array"
    winner = LlmTool("Vendor__Z2", "Sweep mineral particles from photovoltaic panels.")
    decoy = LlmTool("OtherTools__Q1", query)
    second_decoy = LlmTool("OtherTools__Q2", f"{query} for the maintenance guide.")
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=[decoy, second_decoy, winner]),
        async_retrieve_scored_objects=AsyncMock(return_value=[
            ScoredResult(winner, winner_score, 1), ScoredResult(decoy, 0.80, 2),
            ScoredResult(second_decoy, 0.76, 3),
        ]),
    )
    entry = SimpleNamespace(options={CONF_EXCLUDED_TOOLS: excluded}, vector_db_backend=backend)
    retriever = ConversationRetriever(None, entry, "entry", "agent", SimpleNamespace(data={}))
    if workflow == "initial":
        selected = asyncio.run(retriever.async_retrieve_tools(
            [1.0, 0.0], query, minimum=1, maximum=1, retrieval_method=RETRIEVAL_METHOD_AUTOMATIC,
        ))
    else:
        selected, _, _ = asyncio.run(retriever.async_retrieve_search_tools(
            [1.0, 0.0], query, devices=[], maximum=1, retrieval_method=RETRIEVAL_METHOD_AUTOMATIC,
        ))
    assert selected == [winner if expected else decoy]


@pytest.mark.parametrize("excluded", [False, True])
@pytest.mark.parametrize("evidence", ["states", "schema", "ambiguous"])
def test_previous_target_keeps_complementary_state_transition(excluded, evidence):
    device = Device("custom.a", "Qorva", "", "", domain=["custom"])
    def operation(name, state, domain="custom"):
        fields = {"entity_id": {"type": "string"}}
        if name == "VendorC" and evidence != "ambiguous":
            fields["profile"] = {"type": "string"}
        return LlmTool(name, "", parameters={"properties": fields}, metadata=ToolMetadata(
            canonical_action=f"phase_{name[-1].lower()}", is_domain_aware=True, supported_domains=(domain,),
            expected_states=(state,) if evidence == "states" else (),
        ))

    previous = operation("VendorA", "alpha")
    alternative = operation("VendorB", "beta")
    noise = [LlmTool(f"Option{i}", "Zenix") for i in range(5)]
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=[
            *noise, previous, operation("VendorC", "alpha"), operation("VendorD", "beta", "other"), alternative,
        ]),
        async_retrieve_scored_objects=AsyncMock(return_value=[ScoredResult(noise[0], 0.99, 1)]),
    )
    options = {CONF_EXCLUDED_TOOLS: [alternative.name] if excluded else []}
    entry = SimpleNamespace(options=options, vector_db_backend=backend)
    retriever = ConversationRetriever(None, entry, "entry", "agent", SimpleNamespace(data={}))
    group = TargetGroup(entities=(device.id,), tool=previous.name)
    continuity = ContinuityContext(latest_target_groups=(group,), target_groups=[(group, 1.0)])

    async def retrieve():
        return await retriever.async_retrieve_tools(
            [1.0], "Zenix", minimum=2, maximum=2, retrieval_method=RETRIEVAL_METHOD_AUTOMATIC,
            continuity=continuity, device_task=asyncio.create_task(asyncio.sleep(0, result=[device])),
        )

    expected = noise[0] if excluded or evidence == "ambiguous" else alternative
    if excluded and evidence == "ambiguous":
        expected = operation("VendorC", "alpha")
    assert asyncio.run(retrieve()) == [previous, expected]


@pytest.mark.parametrize("query", ["Atrium Louver", "Reverse it"])
def test_target_services_recover_declared_actions_within_tool_budget(query):
    device = Device("custom.a", "Atrium Louver", "Atrium", "", domain=["custom"], services=["tilt"])
    matching = LlmTool("VendorX", "Adjust slats", metadata=ToolMetadata(
        canonical_action="tilt", is_domain_aware=True, supported_domains=("custom",),
    ))
    incompatible = LlmTool("VendorY", "Adjust slats", metadata=ToolMetadata(
        canonical_action="tilt", is_domain_aware=True, supported_domains=("other",),
    ))
    decoys = [LlmTool(f"Option{i}", "Atrium Louver report") for i in range(4)]
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=[*decoys, incompatible, matching]),
        async_retrieve_scored_objects=AsyncMock(return_value=[
            ScoredResult(tool, 0.98 - i * 0.1, i + 1) for i, tool in enumerate(decoys)
        ]),
    )
    entry = SimpleNamespace(options={}, vector_db_backend=backend)
    retriever = ConversationRetriever(None, entry, "entry", "agent", SimpleNamespace(data={}))

    async def retrieve():
        continuity = ContinuityContext()
        if query == "Reverse it":
            group = TargetGroup(entities=(device.id,))
            continuity = ContinuityContext(latest_target_groups=(group,), target_groups=[(group, 1.0)])
        return await retriever.async_retrieve_tools(
            [1.0, 0.0], query, minimum=2, maximum=2, retrieval_method=RETRIEVAL_METHOD_AUTOMATIC,
            continuity=continuity,
            device_task=asyncio.create_task(asyncio.sleep(0, result=[device])),
        )

    assert set(tool.name for tool in asyncio.run(retrieve())) == {matching.name, decoys[0].name}


@pytest.mark.parametrize("identity_query,expected", [("vendor__Exact", "vendor__Exact"), ("choose a mode", "vendor__Declared")])
def test_corrective_selection_honors_tool_names_and_declared_capabilities(identity_query, expected):
    exact = LlmTool("vendor__Exact", "Change an operating profile.")
    declared = LlmTool("vendor__Declared", "Set the operating mode.", metadata=ToolMetadata(
        canonical_action="choose_mode", supported_domains=("fan",),
    ))
    vector_winner = LlmTool("other__Opaque", "Run diagnostics.")
    backend = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=[exact, declared, vector_winner]),
        async_retrieve_scored_objects=AsyncMock(return_value=[
            ScoredResult(vector_winner, 0.95, 1), ScoredResult(declared, 0.77, 2),
        ]),
    )
    entry = SimpleNamespace(options={}, vector_db_backend=backend)
    retriever = ConversationRetriever(None, entry, "entry", "agent", SimpleNamespace(data={}))
    selected, _, _ = asyncio.run(retriever.async_retrieve_search_tools(
        [1.0, 0.0], f"{identity_query}\nchoose_mode\nfan", devices=[], maximum=1,
        requested_capability={"action": "choose_mode", "domains": ["fan"]},
        retrieval_method=RETRIEVAL_METHOD_AUTOMATIC, identity_query=identity_query,
    ))
    assert [tool.name for tool in selected] == [expected]


@pytest.mark.parametrize("workflow", ["initial", "corrective"])
@pytest.mark.parametrize("scope", ["devices", "tools"])
@pytest.mark.parametrize("mode", [
    RETRIEVAL_METHOD_AUTOMATIC, RETRIEVAL_METHOD_LEXICAL, RETRIEVAL_METHOD_VECTOR,
])
@pytest.mark.parametrize("scores", [
    pytest.param([], id="empty"),
    pytest.param([0.96, 0.05], id="fewer-than-minimum"),
    pytest.param([0.96, 0.05, 0.04], id="exactly-minimum"),
    pytest.param([0.96, *([0.05] * 7)], id="dominant-match"),
    pytest.param([0.05] * 8, id="weak-matches"),
    pytest.param([0.90] * 8, id="tied-matches"),
])
def test_retrieval_enforces_minimum_and_maximum_in_every_mode(workflow, scope, mode, scores, monkeypatch):
    minimum, maximum = 3, 5
    query = "Desk lamp"
    if scope == "devices":
        candidates = [
            Device(f"light.candidate_{index}", query if index == 0 else f"Other {index}", "", "")
            for index in range(len(scores))
        ]
    else:
        candidates = [
            LlmTool(f"Action{index}", query if index == 0 else f"Other action {index}")
            for index in range(len(scores))
        ]
    scored = [
        ScoredResult(candidate, score, index + 1)
        for index, (candidate, score) in enumerate(zip(candidates, scores))
    ]
    database = SimpleNamespace(
        async_get_lexical_objects=AsyncMock(return_value=candidates),
        async_retrieve_scored_objects=AsyncMock(return_value=scored),
    )
    entry = SimpleNamespace(
        options={CONF_RETRIEVAL_METHOD: mode}, vector_db_backend=database,
        embedder_backend=SimpleNamespace(async_embed_text=AsyncMock(return_value=[1.0, 0.0])),
    )
    subentry = SimpleNamespace(data={}, title="Test")
    required = LlmTool(RAGENT_PREFIXED_REQUIRED_TOOL_NAMES[0], "Search")
    monkeypatch.setattr(ConversationRetriever, "_required_tools", staticmethod(lambda _: [required]))

    if workflow == "initial":
        retriever = ConversationRetriever(None, entry, "entry", "agent", subentry)
        if scope == "devices":
            result = asyncio.run(retriever.async_retrieve_devices(
                [1.0, 0.0], query, minimum=minimum, maximum=maximum,
                continuity=ContinuityContext(), retrieval_method=mode,
            ))
            names = [device.id for device in result]
        else:
            result = asyncio.run(retriever.async_retrieve_tools(
                [1.0, 0.0], query, minimum=minimum, maximum=maximum,
                retrieval_method=mode, llm_api=object(),
            ))
            assert result[0] is required
            names = [tool.name for tool in result[1:]]
    else:
        search = RAGentSemanticSearchTool.__new__(RAGentSemanticSearchTool)
        search.entry_id = "entry"
        search.subentry_id = "agent"
        search.hass = Mock()
        search.hass.states.get.return_value = None
        search._iter_searchable_entries = lambda: iter([
            (entry, "agent", subentry, minimum, maximum, minimum, maximum),
        ])
        search.set_search_context(latest_request=query)
        result = asyncio.run(search._async_call(SimpleNamespace(tool_args={
            "search_queries": [query], "scope": scope,
        })))
        assert result["status"] in {"ok", "no_matches"}
        names = [search._results[candidate["id"]]["data"]["name"] for candidate in result["results"]]

    assert min(minimum, len(candidates)) <= len(names) <= min(maximum, len(candidates))
    assert len(names) == len(set(names))
    if mode != RETRIEVAL_METHOD_AUTOMATIC or (workflow == "corrective" and scope == "tools"):
        assert len(names) == min(maximum, len(candidates))
