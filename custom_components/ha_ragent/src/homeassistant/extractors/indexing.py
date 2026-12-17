import asyncio
import hashlib
import json
import logging

from ...models.embedding.device import Device
from ...models.embedding.device_embedding import DeviceEmbedding
from ...models.embedding.tool import LlmTool
from .translation import translate

_LOGGER = logging.getLogger(__name__)


def source_hash(item: Device | LlmTool, language: str) -> str:
    fields = item.to_dict()
    for key in item.index_fields():
        fields.pop(key, None)
    if isinstance(item, LlmTool):
        if language != "en":
            # Refresh legacy tool rows whose phrases came from bundled JSON.
            fields["action_phrase_source"] = "setup"
        for key in ("metadata", "parameters"):
            fields[key] = json.loads(fields[key]) if fields[key] else None
    else:
        for key, value in fields.items():
            if isinstance(value, (list, tuple, set)):
                fields[key] = sorted(value)
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


async def refresh(entry, subentry_id, record_type, discover, force):
    """Serialize discovery and writes, including concurrent manual refreshes."""
    if not (subentry := entry.subentries.get(subentry_id)):
        return
    devices = record_type is DeviceEmbedding
    collection = f"{'devices' if devices else 'tools'}_{subentry_id}"
    db = entry.vector_db_backend
    async with db.index_locks.setdefault(collection, asyncio.Lock()):
        try:
            items = await discover(subentry)
            await reconcile(entry, dict(subentry.data), collection, record_type, items, force)
        except Exception:
            _LOGGER.exception("Failed to refresh %s", collection)


async def reconcile(entry, config, collection, record_type, items, force):
    db = entry.vector_db_backend
    if not items:
        await db.async_cleanup_collection(config, collection)
        db.cache_collection_objects(collection, [])
        return

    field = "device_id" if record_type is DeviceEmbedding else "name"

    translations = getattr(entry, "translations", None)
    language = getattr(translations, "language", "en")
    revision = str(getattr(entry, "modified_at", ""))
    existing = [] if force else await db.async_list_objects(record_type, config, collection)
    previous = {item.index_id: item for item in existing}
    # Legacy Chroma rows have random IDs. Replace them before keyed upserts.
    rebuild = not existing or any(
        not item.source_hash or item.config_revision != revision or item.language != language
        for item in existing
    )
    changed = []
    untranslated = []
    for item in items:
        item.source_hash = source_hash(item, language)
        item.language = language
        item.config_revision = revision
        old = previous.pop(item.index_id, None)
        if old and old.source_hash == item.source_hash and old.language == language and not old.translation_pending:
            item.translation = old.translation
            if not rebuild:
                continue
        elif language != "en":
            untranslated.append(item)
        changed.append(item)

    if changed:
        if untranslated:
            await translate(entry, config, untranslated)
        records = await entry.embedder_backend.async_embed_object(config, changed, translations)
        if not records or len(records) != len(changed):
            raise ValueError("Incomplete embedding batch")
        if rebuild:
            await db.async_replace_collection(config, collection, records, id_field=field)
        else:
            await db.async_upsert_objects(config, collection, field, records)
    if previous and not rebuild:
        await db.async_delete_objects(config, collection, field, list(previous))
    db.cache_collection_objects(collection, items)
    _LOGGER.info("Updated %d of %d items in %s", len(changed), len(items), collection)
