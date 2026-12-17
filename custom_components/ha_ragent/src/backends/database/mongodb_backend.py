import asyncio
import logging
from collections import defaultdict
from typing import Any, Dict, List
from urllib.parse import quote_plus
from bson import ObjectId
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
from pymongo import AsyncMongoClient
from pymongo.errors import OperationFailure
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.asynchronous.collection import AsyncCollection

from homeassistant.core import HomeAssistant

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
    CONF_VECTOR_DB_NAME,
    CONF_VECTOR_DB_HOST,
    CONF_VECTOR_DB_PORT,
    CONF_VECTOR_DB_SSL,
    CONF_VECTOR_DB_USERNAME,
    CONF_VECTOR_DB_PASSWORD
)

_logger = BaseLogger(__name__)

class MongoDbBackend(ABaseDbBackend):
    def __init__(self, hass: HomeAssistant, client_options: dict[str, Any]):
        super().__init__(hass, client_options)
        self._replacement_locks = defaultdict(asyncio.Lock)
        self.db_name = get_setting_value(CONF_VECTOR_DB_NAME, self.client_options)
        self.url = MongoDbBackend._format_url(
            username=get_setting_value(CONF_VECTOR_DB_USERNAME, self.client_options),
            password=get_setting_value(CONF_VECTOR_DB_PASSWORD, self.client_options),
            hostname=get_setting_value(CONF_VECTOR_DB_HOST, self.client_options),
            port=get_setting_value(CONF_VECTOR_DB_PORT, self.client_options),
            ssl=get_setting_value(CONF_VECTOR_DB_SSL, self.client_options),
        )
    
    @staticmethod
    def get_name() -> str:
        return f"{ABaseDbBackend.get_name()}: MongoDB"

    @staticmethod
    def _format_url(username: str, password: str, hostname: str, port: str, ssl: bool) -> str:
        credentials = f"{quote_plus(username)}:{quote_plus(password or '')}@" if username else ""
        return f"mongodb://{credentials}{hostname}:{port}/?ssl={'true' if ssl else 'false'}&directConnection=true"
    
    def _get_connection(self) -> AsyncMongoClient:
        return AsyncMongoClient(self.url)

    async def _async_collection_has_objects(self, config_subentry: dict, collection_name: str) -> bool:
        conn = self._get_connection()
        try:
            return await self._get_collection(conn, collection_name).find_one({}, {"_id": 1}) is not None
        finally:
            await conn.close()
        
    def _get_database(self, connection: AsyncMongoClient) -> AsyncDatabase:
        return connection[self.db_name]
    
    def _get_collection(self, connection: AsyncMongoClient, collection_name: str) -> AsyncCollection:
        database = self._get_database(connection)
        return database[collection_name]

    async def _async_execute_and_verify(self, database: AsyncDatabase, command: Dict) -> bool:
        result = await database.command(command)
        return result.get("ok") == 1.0

    
    async def _async_collection_exists(self, connection: AsyncMongoClient, collection_name: str) -> bool:
        database = self._get_database(connection)
        collection_names = await database.list_collection_names()
        return collection_name in collection_names

    async def _async_vector_index_exists(self, database: AsyncDatabase, collection_name: str, index_name: str) -> bool:
        try:
            result = await database.command({
                "listSearchIndexes": collection_name,
                "name": index_name,
            })
            indexes = result.get("cursor", {}).get("firstBatch", [])
            return any(index.get("name") == index_name for index in indexes)
        except OperationFailure as err:
            if err.code == 125:
                _logger.log_string(logging.WARNING, f"Search Index Management service unavailable while listing indexes for {collection_name}; skipping vector index initialization for now.")
                return True
            raise
    
    async def _async_init_database(self, conn: AsyncMongoClient, database: AsyncDatabase, collection_name: str, embedding_length: int) -> None:
        if not await self._async_collection_exists(conn, collection_name):
            await database.create_collection(collection_name)

        if not await self._async_vector_index_exists(database, collection_name, "vector_search_index"):
            try:
                result = await self._async_execute_and_verify(database, {
                    "createSearchIndexes": collection_name,
                    "indexes": [
                        {
                            "name": "vector_search_index",
                            "type": "vectorSearch",
                            "definition": {
                                "fields": [
                                    {
                                        "path": "vector_embedding",
                                        "type": "vector",
                                        "numDimensions": embedding_length,
                                        "similarity": "cosine"
                                    }
                                ]
                            }
                        }
                    ]
                })
                if not result:
                    _logger.log_string(logging.WARNING, f"Vector search index creation failed for collection {collection_name}")
            except OperationFailure as err:
                if err.code == 125:
                    _logger.log_string(logging.WARNING, f"Search Index Management service unavailable while creating vector index for {collection_name}; continuing without resetting the index.")
                else:
                    raise

    @staticmethod
    async def async_validate_connection(hass: HomeAssistant, user_input: Dict[str, Any]) -> str | None:
        connection = None
        try:
            url = MongoDbBackend._format_url(
                username=get_setting_value(CONF_VECTOR_DB_USERNAME, user_input),
                password=get_setting_value(CONF_VECTOR_DB_PASSWORD, user_input),
                hostname=get_setting_value(CONF_VECTOR_DB_HOST, user_input),
                port=get_setting_value(CONF_VECTOR_DB_PORT, user_input),
                ssl=get_setting_value(CONF_VECTOR_DB_SSL, user_input),
            )
            connection = AsyncMongoClient(url)
            result = await connection.admin.command("ping")
            return None if result.get("ok") == 1.0 else "Failed to connect to MongoDB."
        except Exception as ex:
            return str(ex)
        finally:
            if connection:
                await connection.close()

    @invalidates_cache
    async def async_cleanup_database(self) -> None:
        conn = None
        try:
            conn = self._get_connection()
            await conn.drop_database(self.db_name)
            _logger.log_string(logging.INFO, f"Database cleanup for {self.db_name} successful.")
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error cleaning up database: {e}")
        finally:
            if conn:
                await conn.close()
    
    @invalidates_cache
    async def async_replace_collection(self, config_subentry, collection_name, embeddings, *, id_field=None) -> None:
        async with self._replacement_locks[collection_name]:
            conn = self._get_connection()
            try:
                database = self._get_database(conn)
                await self._async_init_database(conn, database, collection_name, len(embeddings[0].vector_embedding))
                collection = database[collection_name]
                previous_ids = [document["_id"] async for document in collection.find({}, {"_id": 1})]
                documents = [{**record.to_dict(), "_id": ObjectId()} for record in embeddings]
                try:
                    await collection.insert_many(documents)
                except Exception:
                    try:
                        await collection.delete_many({"_id": {"$in": [document["_id"] for document in documents]}})
                    except Exception as err:
                        _logger.log_string(logging.WARNING, f"Could not remove incomplete MongoDB replacement: {err}")
                    raise
                if previous_ids:
                    await collection.delete_many({"_id": {"$in": previous_ids}})
            finally:
                await conn.close()

    @invalidates_cache
    async def async_reset_collection(self, config_subentry: dict, collection_name: str, embedding_length: int) -> None:
        conn = None
        try:
            conn = self._get_connection()
            database = self._get_database(conn)

            await self._async_init_database(conn, database, collection_name, embedding_length)
            await database[collection_name].delete_many({})
            _logger.log_string(logging.INFO, f"Collection {collection_name} reset successfully")
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error resetting database: {e}")
        finally:
            if conn:
                await conn.close()

    async def async_ensure_collection_exists(self, config_subentry: dict, collection_name: str, embedding_length: int) -> None:
        conn = None
        try:
            conn = self._get_connection()
            database = self._get_database(conn)
            await self._async_init_database(conn, database, collection_name, embedding_length)
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error ensuring collection: {e}")
            raise
        finally:
            if conn:
                await conn.close()
            
    @invalidates_cache
    async def async_cleanup_collection(self, config_subentry: dict, collection_name: str) -> None:
        conn = None
        try:
            conn = self._get_connection()
            database = self._get_database(conn)

            if await self._async_collection_exists(conn, collection_name):
                await database.drop_collection(collection_name)
                _logger.log_string(logging.INFO, f"Collection {collection_name} deleted successfully")
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error cleaning up collection: {e}")
        finally:
            if conn:
                await conn.close()

    @invalidates_cache
    async def async_save_objects(self, config_subentry: dict, collection_name: str, device_embeddings: List[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding]) -> None:
        conn = None
        try:
            conn = self._get_connection()
            collection = self._get_collection(conn, collection_name)
            await collection.insert_many([embedding.to_dict() for embedding in device_embeddings], ordered=False)
            _logger.log_string(logging.INFO, f"Saved {len(device_embeddings)} device embeddings to collection {collection_name}")
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error saving device embeddings: {e}")
            raise
        finally:
            if conn:
                await conn.close()

    @invalidates_cache
    async def async_upsert_objects(self, config_subentry: dict, collection_name: str, id_field: str, object_embeddings: List[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding]) -> None:
        conn = None
        try:
            if not object_embeddings:
                return
            conn = self._get_connection()
            collection = self._get_collection(conn, collection_name)
            for embedding in object_embeddings:
                document = embedding.to_dict()
                await collection.replace_one(
                    {id_field: document[id_field]},
                    document,
                    upsert=True,
                )
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error upserting objects: {e}")
            raise
        finally:
            if conn:
                await conn.close()

    async def async_retrieve_scored_objects(self, object_type: type[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding], config_subentry: dict, collection_name: str, query_embedding: List[float], top_k: int = 10) -> List[ScoredResult[Device | LlmTool | Memory]]:
        conn = None
        try:
            conn = self._get_connection()
            if not await self._async_collection_exists(conn, collection_name):
                return []
            collection = self._get_collection(conn, collection_name)
            projection = {"_id": 0, "vector_embedding": 0}
            pipeline = [
                {"$vectorSearch": {
                    "index": "vector_search_index",
                    "path": "vector_embedding",
                    "queryVector": query_embedding,
                    "numCandidates": top_k * 10,
                    "limit": top_k,
                }},
                {"$project": {**projection, "vector_score": {"$meta": "vectorSearchScore"}}},
            ]
            cursor = await collection.aggregate(pipeline)
            results = await cursor.to_list(length=top_k)
            return self.sort_scored_results([
                ScoredResult(
                    object_type.parse_object(document),
                    min(1.0, max(0.0, float(document.get("vector_score", 0.0)))),
                    rank,
                )
                for rank, document in enumerate(results, start=1)
            ], top_k)
        except Exception as err:
            _logger.log_string(logging.ERROR, f"Error retrieving scored objects: {err}")
            return []
        finally:
            if conn:
                await conn.close()

    async def async_list_objects(self, object_type: type[DeviceEmbedding | LlmToolEmbedding | MemoryEmbedding], config_subentry: dict, collection_name: str) -> List[Device | LlmTool | Memory]:
        conn = None
        try:
            conn = self._get_connection()
            if not await self._async_collection_exists(conn, collection_name):
                return []
            collection = self._get_collection(conn, collection_name)
            projection = {"_id": 0, "vector_embedding": 0}
            cursor = collection.find({}, projection)
            results = await cursor.to_list(length=None)
            return [object_type.parse_object(doc) for doc in results]
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error listing objects: {e}")
            raise
        finally:
            if conn:
                await conn.close()

    async def async_increment_memory_retrieval_counts(self, config_subentry: dict, collection_name: str, memory_ids: List[str]) -> None:
        if not memory_ids:
            return
        conn = None
        try:
            conn = self._get_connection()
            if await self._async_collection_exists(conn, collection_name):
                collection = self._get_collection(conn, collection_name)
                await collection.update_many(
                    {"id": {"$in": memory_ids}},
                    {"$inc": {"retrieval_count": 1}},
                )
        finally:
            self.invalidate_collection_cache(collection_name, contents_changed=False)
            if conn:
                await conn.close()

    @invalidates_cache
    async def async_delete_objects(self, config_subentry: dict, collection_name: str, id_field: str, object_ids: List[str]) -> int:
        conn = None
        try:
            if not object_ids:
                return 0
            conn = self._get_connection()
            if not await self._async_collection_exists(conn, collection_name):
                return 0
            collection = self._get_collection(conn, collection_name)
            result = await collection.delete_many({id_field: {"$in": object_ids}})
            return result.deleted_count
        except Exception as e:
            _logger.log_string(logging.ERROR, f"Error deleting objects: {e}")
            raise
        finally:
            if conn:
                await conn.close()
