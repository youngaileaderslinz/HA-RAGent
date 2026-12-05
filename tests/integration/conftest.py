"""Reuse the mock fixtures needed by integration flow and tool tests."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.unit.conftest import (  # noqa: F401
    compact_search,
    expose_devices_for_hass_doubles,
)


@pytest.fixture
def retriever_double():
    """Keep the real retriever's context fields while replacing backend work."""
    from custom_components.ha_ragent.src.homeassistant.helpers.conversation_retriever import ConversationRetriever

    retriever = ConversationRetriever(None, SimpleNamespace(options={}), "entry", "subentry", SimpleNamespace(data={}))
    for method in ("async_retrieve_devices", "async_retrieve_tools", "async_retrieve_memories"):
        setattr(retriever, method, AsyncMock(return_value=[]))
    return retriever
