import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from custom_components.ha_ragent.src.homeassistant.extractors.device_extractor import DeviceExtractor
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.device_embedding import DeviceEmbedding
from custom_components.ha_ragent.src.translation import RAGentTranslations


def test_partial_translation_failure_retries_only_pending_devices(monkeypatch):
    async def scenario():
        calls = []

        async def chat(config, messages, tools, **kwargs):
            calls.append(list(json.loads(messages[-1]["content"])))
            assert not tools
            if len(calls) == 1:
                yield '{"light.a":{"name":"Schreibtischlampe","area":"Büro"}}'
            elif len(calls) <= 3:
                yield "bad output"
            else:
                yield '{"light.b":{"name":"Deckenlampe"}}'

        db = SimpleNamespace(
            index_locks={}, async_list_objects=AsyncMock(return_value=[]), async_replace_collection=AsyncMock(),
            async_upsert_objects=AsyncMock(), cache_collection_objects=Mock(),
        )
        embed = AsyncMock(side_effect=lambda config, items, translations: [DeviceEmbedding(d, [1.]) for d in items])
        entry = SimpleNamespace(
            subentries={"sub": SimpleNamespace(data={})}, vector_db_backend=db,
            embedder_backend=SimpleNamespace(async_embed_object=embed),
            llm_backend=SimpleNamespace(async_send_chat_request=chat),
            translations=RAGentTranslations.default("de"),
        )
        extractor = DeviceExtractor(SimpleNamespace(), entry)
        monkeypatch.setattr(extractor, "_discover", AsyncMock(side_effect=lambda _: [
            Device("light.a", "Desk lamp", "Office", ""), Device("light.b", "Ceiling lamp", "", ""),
        ]))
        await extractor.async_embed_exposed_devices("sub")
        assert calls == [["light.a", "light.b"], ["light.b"], ["light.b"]]
        records = db.async_replace_collection.await_args.args[2]
        a, b = [Device.from_dict(r.to_dict()) for r in records]
        assert "Schreibtischlampe" in a.to_embedding_text()
        assert "Schreibtischlampe" not in a.to_prompt_dict({"friendly_name": "name", "aliases": "aliases"})
        assert not a.translation_pending and b.translation_pending
        db.async_list_objects.return_value = [a, b]
        await extractor.async_embed_exposed_devices("sub")
        assert calls[-1] == ["light.b"]
        updated, = db.async_upsert_objects.await_args.args[-1]
        assert not updated.embedded_object.translation_pending
        db.async_list_objects.return_value = [a, updated.embedded_object]
        entry.modified_at = "new configuration"
        await extractor.async_embed_exposed_devices("sub")
        assert len(calls) == 4 and len(embed.await_args.args[1]) == 2

    asyncio.run(scenario())


def test_assist_exposure_bursts_schedule_one_refresh_and_unsubscribe(monkeypatch):
    from custom_components import ha_ragent

    async def scenario():
        listeners = []
        tasks = []
        unload = []
        hass = SimpleNamespace(data={}, config_entries=SimpleNamespace(async_forward_entry_setups=AsyncMock()))
        entry = SimpleNamespace(
            entry_id="test", subentries={"sub": SimpleNamespace(data={})},
            async_on_unload=unload.append,
            async_create_background_task=lambda hass, coro, name: tasks.append(asyncio.create_task(coro)) or tasks[-1],
        )

        def listen(hass, assistant, callback):
            assert assistant == "conversation"
            listeners.append(callback)
            return listeners.clear

        monkeypatch.setattr(ha_ragent, "async_listen_entity_updates", listen)
        devices = AsyncMock()
        tools = AsyncMock()
        monkeypatch.setattr(ha_ragent.DeviceExtractor, "async_embed_exposed_devices", devices)
        monkeypatch.setattr(ha_ragent.ToolExtractor, "async_embed_exposed_tools", tools)

        async def change_during_startup(_subentry):
            if devices.await_count == 1:
                listeners[0]()
                assert not tasks

        devices.side_effect = change_during_startup
        await ha_ragent._async_forward_platforms_after_embeddings(hass, entry)
        assert devices.await_count == tools.await_count == 2
        devices.reset_mock(side_effect=True)
        tools.reset_mock()
        listeners[0]()
        listeners[0]()
        await asyncio.gather(*tasks)
        devices.assert_awaited_once_with("sub")
        tools.assert_awaited_once_with("sub")
        unload[0]()
        assert not listeners

    asyncio.run(scenario())

def test_setup_generates_tool_phrases_and_keeps_native_action(monkeypatch):
    from custom_components.ha_ragent.src.homeassistant.extractors import translation
    from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
    from custom_components.ha_ragent.src.models.embedding.tool_metadata import ToolMetadata

    async def scenario():
        requests = []

        async def chat(config, messages, tools, **kwargs):
            requests.append(list(json.loads(messages[-1]["content"])))
            yield json.dumps({
                "HassTurnOn": {"action": "Anschalten", "aliases": ["schalte ein", "mach an"]},
                "HassStartTimer": {"action": "Timer starten", "aliases": ["starte timer"],
                                   "description": "Startet einen Timer"},
            })

        entry = SimpleNamespace(
            translations=RAGentTranslations.default("de"),
            vector_db_backend=SimpleNamespace(hass=object()),
            llm_backend=SimpleNamespace(async_send_chat_request=chat),
        )
        native = SimpleNamespace(translation_key="power", platform="meter", domain="sensor",
                                 name=None, original_name="Power")
        registry = SimpleNamespace(async_get=lambda _: native)
        monkeypatch.setattr(translation.entity_registry, "async_get", lambda _: registry)
        monkeypatch.setattr(translation, "async_get_translations", AsyncMock(return_value={
            "component.light.services.turn_on.name": "Einschalten",
            "component.meter.entity.sensor.power.name": "Leistung",
        }))
        sensor = Device("sensor.test", "Power", "", "")
        await translation.translate(entry, {}, [sensor])
        assert sensor.translation == {"name": "Leistung"}
        light = LlmTool("HassTurnOn", "Turn on", ToolMetadata(canonical_action="turn_on", supported_domains=("light",)))
        timer = LlmTool("HassStartTimer", "Start timer")
        await translation.translate(entry, {}, [light, timer])
        assert requests == [["HassTurnOn", "HassStartTimer"]]
        assert light.translation["action"] == "Einschalten"
        assert "schalte ein" in light.localized_actions
        assert timer.translation["description"] == "Startet einen Timer"
        assert timer.translation["action"] == "Timer starten"
        assert timer.to_tool_dict()["function"]["description"] == "Start timer"

    asyncio.run(scenario())


def test_count_based_batches_retry_only_failed_chunk_and_serialize_requests(monkeypatch):
    from custom_components.ha_ragent.src.const import CONF_CONTEXT_LENGTH, CONF_MAX_TOKENS
    from custom_components.ha_ragent.src.homeassistant.extractors.translation import translate

    monkeypatch.setattr("custom_components.ha_ragent.src.homeassistant.extractors.translation.TRANSLATION_BATCH_SIZE", 2)

    async def scenario():
        calls = []
        active = False

        async def chat(config, messages, tools, **kwargs):
            nonlocal active
            assert not active
            active = True
            await asyncio.sleep(0)
            payload = messages[-1]["content"]
            keys = list(json.loads(payload))
            calls.append(keys)
            active = False
            if "light.2" in keys:
                yield "invalid"
            else:
                yield json.dumps({key: {"name": "Lampe"} for key in keys})

        entry = SimpleNamespace(
            translations=RAGentTranslations.default("de"),
            llm_backend=SimpleNamespace(async_send_chat_request=chat),
        )
        config = {CONF_CONTEXT_LENGTH: 1024, CONF_MAX_TOKENS: 256}
        lights = [Device(f"light.{i}", "Lamp", "", "") for i in range(5)]
        lights[0].aliases = ["alias" * 1000]
        other = Device("switch.a", "Switch", "", "")
        await asyncio.gather(translate(entry, config, lights), translate(entry, config, [other]))
        assert [batch for batch in calls if batch[0].startswith("light.")] == [
            ["light.0", "light.1"], *(3 * [["light.2", "light.3"]]), ["light.4"],
        ]
        assert calls.count(["switch.a"]) == 1
        assert [item.id for item in lights if item.translation_pending] == ["light.2", "light.3"]
        assert not other.translation_pending

    asyncio.run(scenario())
