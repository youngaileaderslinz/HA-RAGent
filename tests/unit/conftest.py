from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import importlib.util

import pytest

# Home Assistant must initialize its HTTP-library aliases before test modules
# import SDKs such as OpenAI. The API runner's offline tests also work without HA.
if importlib.util.find_spec("homeassistant") is not None:
    import homeassistant  # noqa: F401


@pytest.fixture
def tool_result_content():
    """Build raw tool-result content for the installed Home Assistant version."""
    from homeassistant.components import conversation
    from homeassistant.helpers import llm

    def create(*, agent_id, tool_call_id, tool_name, tool_result):
        fields = {
            "agent_id": agent_id,
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
        }
        if "result" in conversation.ToolResultContent.__dataclass_fields__:
            fields["result"] = llm.ToolResult(data=tool_result)
        else:
            fields["tool_result"] = tool_result
        return conversation.ToolResultContent(**fields)

    return create


@pytest.fixture(autouse=True)
def expose_devices_for_hass_doubles(monkeypatch):
    """Model the Assist exposure setting for unit tests with fake registries."""
    if importlib.util.find_spec("homeassistant") is None:
        return
    from custom_components.ha_ragent.src.homeassistant.tools import search_tools

    should_expose = search_tools.async_should_expose

    def is_exposed(hass, assistant, entity_id):
        if isinstance(hass, (SimpleNamespace, Mock)):
            return True
        return should_expose(hass, assistant, entity_id)

    monkeypatch.setattr(search_tools, "async_should_expose", is_exposed)


@pytest.fixture
def compact_search(monkeypatch):
    """Provide four office lights and one action through an in-memory backend."""
    from homeassistant.helpers import area_registry, floor_registry
    from custom_components.ha_ragent.src.const import (
        CONF_MAX_DEVICES_TO_EXTRACT, CONF_MAX_TOOLS_TO_EXTRACT,
        CONF_MIN_DEVICES_TO_EXTRACT, CONF_RETRIEVAL_METHOD, DOMAIN,
        RAGENT_PREFIXED_TOOL_NAMES_BY_NAME, RETRIEVAL_METHOD_VECTOR,
    )
    from custom_components.ha_ragent.src.homeassistant.tools.search_tools import RAGentSemanticSearchTool
    from custom_components.ha_ragent.src.models.embedding.device import Device
    from custom_components.ha_ragent.src.models.embedding.device_embedding import DeviceEmbedding
    from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
    from custom_components.ha_ragent.src.models.embedding.tool_embedding import LlmToolEmbedding
    from custom_components.ha_ragent.src.models.embedding.tool_metadata import ToolMetadata
    from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult
    from custom_components.ha_ragent.src.translation import RAGentTranslations

    devices = [
        Device(f"light.office_{index}", f"Office light {index}", "Office", "Ground", domain=["light"])
        for index in range(4)
    ]
    actions = [LlmTool(
        "VendorOfficeLights", "Control office lights",
        metadata=ToolMetadata(canonical_action="turn_on", supported_domains=("light",)),
        parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    )]
    catalog = {DeviceEmbedding: devices, LlmToolEmbedding: actions}

    async def list_objects(object_type, *_args):
        return list(catalog[object_type])

    async def retrieve_objects(object_type, *_args):
        return [ScoredResult(item, 1.0, index + 1) for index, item in enumerate(catalog[object_type])]

    subentry = SimpleNamespace(data={
        CONF_RETRIEVAL_METHOD: RETRIEVAL_METHOD_VECTOR,
        CONF_MIN_DEVICES_TO_EXTRACT: 4,
        CONF_MAX_DEVICES_TO_EXTRACT: 4,
        CONF_MAX_TOOLS_TO_EXTRACT: 1,
    })
    entry = SimpleNamespace(
        options={}, subentries={"agent": subentry},
        embedder_backend=SimpleNamespace(async_embed_text=AsyncMock(return_value=[1.0, 0.0])),
        vector_db_backend=SimpleNamespace(
            async_get_lexical_objects=AsyncMock(side_effect=list_objects),
            async_retrieve_scored_objects=AsyncMock(side_effect=retrieve_objects),
        ),
    )
    states = {device.id: SimpleNamespace(state="off", attributes={}) for device in devices}
    hass = SimpleNamespace(data={DOMAIN: {"entry": entry}}, states=SimpleNamespace(get=states.get))
    areas = [
        SimpleNamespace(id="office_area", name="Office", aliases={"Workroom", "Büro"}),
        SimpleNamespace(id="kitchen_area", name="Kitchen", aliases={"Küche"}),
    ]
    floors = [
        SimpleNamespace(floor_id="ground_floor", name="Ground", aliases={"Downstairs", "Erdgeschoss"}),
        SimpleNamespace(floor_id="upper_floor", name="Upper", aliases={"Upstairs"}),
    ]
    area_reg = SimpleNamespace(async_list_areas=lambda: areas)
    floor_reg = SimpleNamespace(async_list_floors=lambda: floors)
    monkeypatch.setattr(area_registry, "async_get", lambda _hass: area_reg)
    monkeypatch.setattr(floor_registry, "async_get", lambda _hass: floor_reg)
    RAGentTranslations.default("en")
    search = RAGentSemanticSearchTool(hass, "entry", "agent", "en")
    search.name = RAGENT_PREFIXED_TOOL_NAMES_BY_NAME[search.name]
    return search, actions
