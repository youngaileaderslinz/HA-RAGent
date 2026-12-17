import logging
import math
from threading import RLock
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
from typing import Any, Dict, List, Optional
from uuid import uuid4

from homeassistant.core import HomeAssistant

from chromadb import Client
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from custom_components.ha_ragent.src.backends.database.base_backend import ABaseDbBackend, invalidates_cache
from custom_components.ha_ragent.src.models.embedding.device import Device
from custom_components.ha_ragent.src.models.embedding.device_embedding import DeviceEmbedding
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.embedding.tool_embedding import LlmToolEmbedding
from custom_components.ha_ragent.src.models.embedding.memory import Memory
from custom_components.ha_ragent.src.models.embedding.memory_embedding import MemoryEmbedding
from custom_components.ha_ragent.src.models.retrieval.scored_result import ScoredResult

from custom_components.ha_ragent.src.utils import get_setting_value
from custom_components.ha_ragent.src.const import (
    CONF_VECTOR_DB_HOST,
    CONF_VECTOR_DB_PORT,
    CONF_VECTOR_DB_SSL,
)

_logger = BaseLogger(__name__)

class ChromaDbBackend(ABaseDbBackend):
    def __init__(self, hass: HomeAssistant, client_options: dict[str, Any]):
        super().__init__(hass, client_options)
        self._settings = Settings(
                chroma_api_impl="chromadb.api.fastapi.FastAPI",
                chroma_server_host=get_setting_value(CONF_VECTOR_DB_HOST, self.client_options),
                chroma_server_http_port=get_setting_value(CONF_VECTOR_DB_PORT, self.client_options),
                chroma_server_ssl_enabled=get_setting_value(CONF_VECTOR_DB_SSL, self.client_options),
            )
            
        self._client = None
        self._collection_lock = RLock()

    @staticmethod
    def get_name() -> str:
        return f"{ABaseDbBackend.get_name()}: ChromaDB"

    @staticmethod
    def _validate_connection(client_options: dict[str, Any]) -> Optional[str]:
        host = get_setting_value(CONF_VECTOR_DB_HOST, client_options)
        port = get_setting_value(CONF_VECTOR_DB_PORT, client_options)
        ssl = get_setting_value(CONF_VECTOR_DB_SSL, client_options)
        settings = Settings(
            chroma_api_impl="chromadb.api.fastapi.FastAPI",
            chroma_server_host=host,
            chroma_server_http_port=port,
            chroma_server_ssl_enabled=ssl,
        )
        client = Client(settings=settings)
        client.list_collections()
        return None

    @staticmethod
    async def async_validate_connection(hass: HomeAssistant, user_input: Dict[str, Any]) -> str | None:
        try:
            return await hass.async_add_executor_job(ChromaDbBackend._validate_connection, user_input)
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error validating ChromaDB connection: {e}")
            return str(e)

    def _get_client(self) -> Client:
        if self._client is None:
            self._client = Client(settings=self._settings)

        return self._client
    
    @staticmethod
    def _find_collection(client: Client, name: str):
        try:
            return client.get_collection(name=name)
        except NotFoundError:
            return None

    def _get_collection(self, name: str, *, create: bool = False):
        with self._collection_lock:
            client = self._get_client()
            collection = self._find_collection(client, name)
            if collection is None:
                # Restore the previous generation if publication stopped between renames.
                collection = self._find_collection(client, f"{name}_previous")
                if collection is not None:
                    collection.modify(name=name)
            if collection is None and create:
                collection = self._create_collection(client, name)
            return collection

    @staticmethod
    def _create_collection(client: Client, name: str):
        return client.get_or_create_collection(
            name=name,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"ha_ragent_cosine": True},
        )

    def _collection_has_objects(self, collection_name: str) -> bool:
        with self._collection_lock:
            collection = self._get_collection(collection_name)
            return collection is not None and collection.count() > 0

    async def _async_collection_has_objects(self, config_subentry: dict, collection_name: str) -> bool:
        return await self.hass.async_add_executor_job(self._collection_has_objects, collection_name)

    @staticmethod
    def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        """Remove values that are invalid or redundant in Chroma metadata."""
        return {
            key: value
            for key, value in metadata.items()
            if key != "vector_embedding"
            and value is not None
            and not (isinstance(value, list) and not value)
        }
    
    def _save_device_embeddings(self, collection_name: str, device_embeddings: List[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding]):
        with self._collection_lock:
            collection = self._get_collection(collection_name, create=True)
            self._write_embeddings(collection, device_embeddings)
        _logger.log_string(logging.INFO, f"Saved {len(device_embeddings)} embeddings to collection {collection_name}")

    def _write_embeddings(self, collection, records, id_field: str | None = None):
        metadatas = [
            self._sanitize_metadata(embedding.to_dict())
            for embedding in records
        ]
        ids = [str(item[id_field]) if id_field else str(uuid4()) for item in metadatas]
        vectors = [record.vector_embedding for record in records]
        collection.upsert(ids=ids, metadatas=metadatas, embeddings=vectors)

    def _query_scored_devices(self, collection_name: str, query_embedding: List[float], top_k: int, where=None):
        with self._collection_lock:
            collection = self._get_collection(collection_name)
            if collection is None:
                return {}
            object_count = collection.count()
            if not object_count:
                return {}
            cosine = (collection.metadata or {}).get("ha_ragent_cosine")
            return collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, object_count),
                include=["metadatas", "distances"] if cosine else ["metadatas", "embeddings"],
                where=where,
            )

    def _reset_collection(self, collection_name: str):
        self._replace_collection(collection_name, [])

    def _replace_collection(self, name: str, records, id_field: str | None = None):
        with self._collection_lock:
            client = self._get_client()
            previous = self._get_collection(name)
            backup_name = f"{name}_previous"
            staging_name = f"{name}_replacement"
            for obsolete_name in (backup_name, staging_name):
                if self._find_collection(client, obsolete_name) is not None:
                    client.delete_collection(name=obsolete_name)
            staging = self._create_collection(client, staging_name)
            try:
                if records:
                    self._write_embeddings(staging, records, id_field)
                    if staging.count() != len(records):
                        raise RuntimeError(f"Incomplete replacement for Chroma collection {name}")
                if previous is not None:
                    previous.modify(name=backup_name)
                staging.modify(name=name)
            except Exception:
                try:
                    self._get_collection(name)
                    if self._find_collection(client, staging_name) is not None:
                        client.delete_collection(name=staging_name)
                except Exception as err:
                    _logger.log_string(logging.WARNING, f"Could not recover Chroma collection {name}: {err}")
                raise
            if previous is not None:
                try:
                    client.delete_collection(name=backup_name)
                except Exception as err:
                    _logger.log_string(logging.WARNING, f"Could not remove previous Chroma collection {name}: {err}")

    def _ensure_collection(self, collection_name: str):
        self._get_collection(collection_name, create=True)

    def _delete_objects(self, collection_name: str, id_field: str, object_ids: List[str]) -> int:
        collection = self._get_collection(collection_name) if object_ids else None
        if collection is None:
            return 0

        where = {id_field: object_ids[0]} if len(object_ids) == 1 else {id_field: {"$in": object_ids}}
        matching_ids = collection.get(where=where, include=[]).get("ids", [])
        if matching_ids:
            collection.delete(ids=matching_ids)

        return len(matching_ids)

    def _upsert_object_embeddings(self, collection_name: str, id_field: str, object_embeddings: List[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding]):
        if not object_embeddings:
            return

        with self._collection_lock:
            collection = self._get_collection(collection_name, create=True)
            self._write_embeddings(collection, object_embeddings, id_field)
    
    def _cleanup_collection(self, collection_name: str):
        with self._collection_lock:
            client = self._get_client()
            for name in (f"{collection_name}_replacement", f"{collection_name}_previous", collection_name):
                if self._find_collection(client, name) is not None:
                    client.delete_collection(name=name)

    def _list_objects(self, object_type, collection_name: str):
        with self._collection_lock:
            collection = self._get_collection(collection_name)
            if collection is None:
                return []
            metadata = collection.get(include=["metadatas"]).get("metadatas") or []
        return [object_type.parse_object(item) for item in metadata if item]

    def _increment_memory_retrieval_counts(self, collection_name: str, memory_ids: List[str]):
        collection = self._get_collection(collection_name) if memory_ids else None
        if collection is None:
            return
        
        result = collection.get(ids=memory_ids, include=["metadatas"])
        ids = result.get("ids", [])
        metadatas = result.get("metadatas", [])
        updated = []
        for metadata in metadatas:
            metadata = dict(metadata or {})
            metadata["retrieval_count"] = int(metadata.get("retrieval_count", 0) or 0) + 1
            updated.append(self._sanitize_metadata(metadata))

        if ids:
            collection.update(ids=ids, metadatas=updated)
    
    def _cleanup_database(self):
        try:
            for col in self._get_client().list_collections():
                self._get_client().delete_collection(col.name)

            _logger.log_string(logging.INFO, f"Database cleanup for {self._get_client()} successful.")
        except Exception as e:
             _logger.log_string(logging.ERROR, f"Error cleaning up database: {e}")

    @invalidates_cache
    async def async_cleanup_database(self) -> None:
        try:
            await self.hass.async_add_executor_job(self._cleanup_database)
        except Exception as e:
             _logger.log_string(logging.ERROR, f"Error cleaning up database: {e}")

    @invalidates_cache
    async def async_replace_collection(self, config_subentry, collection_name, embeddings, *, id_field=None) -> None:
        await self.hass.async_add_executor_job(self._replace_collection, collection_name, embeddings, id_field)

    @invalidates_cache
    async def async_reset_collection(self, config_subentry: dict, collection_name: str, embedding_length: int) -> None:
        try:
            await self.hass.async_add_executor_job(self._reset_collection, collection_name)
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error resetting collection: {e}")

    async def async_ensure_collection_exists(self, config_subentry: dict, collection_name: str, embedding_length: int) -> None:
        try:
            await self.hass.async_add_executor_job(self._ensure_collection, collection_name)
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error ensuring collection: {e}")
            raise

    @invalidates_cache
    async def async_cleanup_collection(self, config_subentry: dict, collection_name: str) -> None:
        try:
            await self.hass.async_add_executor_job(self._cleanup_collection, collection_name)
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error cleaning up collection: {e}")

    @invalidates_cache
    async def async_save_objects(self, config_subentry: dict, collection_name: str, device_embeddings: List[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding]) -> None:
        try:
            await self.hass.async_add_executor_job(self._save_device_embeddings, collection_name, device_embeddings)
        except Exception as e:
             _logger.log_string(logging.ERROR, f"Error saving device embeddings: {e}")
             raise

    @invalidates_cache
    async def async_upsert_objects(self, config_subentry: dict, collection_name: str, id_field: str, object_embeddings: List[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding]) -> None:
        try:
            await self.hass.async_add_executor_job(
                self._upsert_object_embeddings,
                collection_name,
                id_field,
                object_embeddings,
            )
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error upserting objects: {e}")
            raise

    async def async_retrieve_scored_objects(self, object_type: type[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding], config_subentry: dict, collection_name: str, query_embedding: List[float], top_k: int = 10) -> List[ScoredResult[Device | LlmTool | Memory]]:
        return await self._async_retrieve_scored(object_type, collection_name, query_embedding, top_k)

    async def async_retrieve_filtered_objects(
        self, object_type, config_subentry, collection_name, query_embedding, top_k, candidates,
    ) -> list[ScoredResult] | None:
        if object_type is DeviceEmbedding:
            field, values = "device_id", [item.id for item in candidates]
        elif object_type is LlmToolEmbedding:
            field, values = "name", [item.name for item in candidates]
        else:
            return None
        if not values:
            return []
        where = {field: {"$in": values}}
        return await self._async_retrieve_scored(object_type, collection_name, query_embedding, top_k, where)

    async def _async_retrieve_scored(self, object_type, collection_name, query_embedding, top_k, where=None):
        try:
            result = await self.hass.async_add_executor_job(self._query_scored_devices, collection_name, query_embedding, top_k, where)
            metadata_rows = result.get("metadatas") or []
            distance_rows = result.get("distances") or []
            vectors = result.get("embeddings")
            metadatas = metadata_rows[0] if metadata_rows else []
            if distance_rows:
                scores = [min(1.0, max(0.0, 1.0 - float(distance) / 2.0)) for distance in distance_rows[0]]
            elif vectors is not None and len(vectors):
                # Existing L2 collections keep working until their next rebuild.
                scores = [self._cosine_score(query_embedding, vector) for vector in vectors[0]]
            else:
                scores = []
            return self.sort_scored_results([
                ScoredResult(object_type.parse_object(metadata), score, rank)
                for rank, (metadata, score) in enumerate(zip(metadatas, scores), start=1)
            ], top_k)
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Error retrieving scored objects: {err}")
            return []

    @staticmethod
    def _cosine_score(query, vector) -> float:
        norm = math.hypot(*query) * math.hypot(*vector)
        similarity = sum(a * b for a, b in zip(query, vector)) / norm if norm else 0.0
        return min(1.0, max(0.0, (1.0 + similarity) / 2.0))

    async def async_list_objects(self, object_type: type[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding], config_subentry: dict, collection_name: str) -> List[Device | LlmTool | Memory]:
        try:
            return await self.hass.async_add_executor_job(self._list_objects, object_type, collection_name)
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error listing objects: {e}")
            raise

    async def async_increment_memory_retrieval_counts(self, config_subentry: dict, collection_name: str, memory_ids: List[str]) -> None:
        try:
            await self.hass.async_add_executor_job(self._increment_memory_retrieval_counts, collection_name, memory_ids)
        finally:
            self.invalidate_collection_cache(collection_name, contents_changed=False)

    @invalidates_cache
    async def async_delete_objects(self, config_subentry: dict, collection_name: str, id_field: str, object_ids: List[str]) -> int:
        try:
            return await self.hass.async_add_executor_job(self._delete_objects, collection_name, id_field, object_ids)
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error deleting objects: {e}")
            raise

