"""Regression checks for compound requests, run inside Home Assistant."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import probatio

from custom_components.ha_ragent.src.homeassistant.helpers.tool_ranker import ToolRanker
from custom_components.ha_ragent.src.const import RAGENT_MAX_SEARCH_QUERIES
from custom_components.ha_ragent.src.homeassistant.tools.search_tools import RAGentSemanticSearchTool
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.embedding.tool_metadata import ToolMetadata
from custom_components.ha_ragent.src.translation import RAGentTranslations


def test_action_compatibility_uses_metadata_not_word_order():
    tool = LlmTool(
        "intent__OpaqueName",
        "Control equipment",
        metadata=ToolMetadata(canonical_action="stop", supported_domains=("media_player",)),
    )
    capability = {"action": "stop", "domain": "media_player"}
    first = ToolRanker.tool_ranking_signals(
        tool, "stop the player", requested_capability=capability,
    )
    reordered = ToolRanker.tool_ranking_signals(
        tool, "player the stop", requested_capability=capability,
    )
    assert first["capability"] == reordered["capability"] == 1.5


def test_semantic_rank_is_not_added_to_tool_score():
    signals = {
        "semantic_rank": 1.0,
        "semantic_similarity": 0.8,
    }

    assert ToolRanker.tool_signal_score(signals) == pytest.approx(0.8)


def test_merge_advances_past_duplicates_to_preserve_each_query():
    batches = [
        [{"name": "shared"}, {"name": "first-only"}],
        [{"name": "shared"}, {"name": "second-only"}],
    ]
    assert RAGentSemanticSearchTool._merge_query_candidates(batches, 2) == [
        {"name": "shared"}, {"name": "second-only"},
    ]


def test_query_limit_is_enforced_before_any_retrieval():
    tool = RAGentSemanticSearchTool.__new__(RAGentSemanticSearchTool)
    tool.translations = RAGentTranslations.__new__(RAGentTranslations)
    tool.translations._data = RAGentTranslations._load("en")
    tool._iter_searchable_entries = Mock(side_effect=AssertionError("Must not retrieve"))
    queries = ["repeated"] * (RAGENT_MAX_SEARCH_QUERIES + 1)
    result = asyncio.run(tool._async_call(SimpleNamespace(tool_args={"search_queries": queries, "scope": "tools"})))
    assert str(RAGENT_MAX_SEARCH_QUERIES) in result["error"]
    tool._iter_searchable_entries.assert_not_called()
    with pytest.raises(probatio.Invalid):
        tool.parameters({"search_queries": queries, "scope": "tools"})
    valid_queries = queries[:RAGENT_MAX_SEARCH_QUERIES]
    assert tool.parameters({
        "search_queries": valid_queries,
        "scope": "tools",
        "capabilities": [
            {"action": f"operation_{index}"}
            for index, _query in enumerate(valid_queries)
        ],
    })


def test_misplaced_queries_preserve_filters_and_original_input():
    arguments = {"filters": {"area": "Bathroom", "domain": "sensor", "search_queries": ["humidity"]}}
    repaired = RAGentSemanticSearchTool._repair_arguments(arguments)
    assert repaired == {"search_queries": ["humidity"], "filters": {"area": "Bathroom", "domain": "sensor"}}
    assert arguments["filters"]["search_queries"] == ["humidity"]


def test_conflicting_nested_queries_are_rejected():
    with pytest.raises(ValueError, match="Conflicting search_queries"):
        RAGentSemanticSearchTool._repair_arguments({
            "search_queries": ["temperature"],
            "filters": {"area": "Bathroom", "search_queries": ["humidity"]},
        })
