from __future__ import annotations

import asyncio
from typing import Any

from homeassistant.config_entries import (
    SOURCE_RECONFIGURE,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    OptionsFlow,
)

from custom_components.ha_ragent.src.backends.backends import (
    embedding_backend_to_class,
    llm_backend_to_class,
    search_backend_to_class,
    vector_db_to_class,
)
from custom_components.ha_ragent.src.const import (
    BACKEND_VECTOR_DB_TYPE_FAISS,
    CONF_EMBEDDING_API_KEY,
    CONF_EMBEDDING_BACKEND_TYPE,
    CONF_EMBEDDING_HOST,
    CONF_EMBEDDING_PORT,
    CONF_EMBEDDING_SSL,
    CONF_LLM_API_KEY,
    CONF_LLM_BACKEND_TYPE,
    CONF_LLM_HOST,
    CONF_LLM_PORT,
    CONF_LLM_SSL,
    CONF_SEARCH_BACKEND_TYPE,
    CONF_SEARCH_HOST,
    CONF_SEARCH_PORT,
    CONF_SEARCH_SSL,
    CONF_SELECTED_LANGUAGE,
    CONF_VECTOR_DB_BACKEND_TYPE,
    CONF_VECTOR_DB_HOST,
    CONF_VECTOR_DB_NAME,
    CONF_VECTOR_DB_PASSWORD,
    CONF_VECTOR_DB_PORT,
    CONF_VECTOR_DB_SSL,
    CONF_VECTOR_DB_USERNAME,
    CONFIG_FLOW_VERSION,
    DOMAIN,
)
from custom_components.ha_ragent.src.homeassistant.option_flow import RagentOptionsFlow
from custom_components.ha_ragent.src.homeassistant.ragent_config_entry import RAGentConfigEntry
from custom_components.ha_ragent.src.homeassistant.subentry_flow import RagentSubentryFlowHandler
from custom_components.ha_ragent.src.homeassistant.ui_schemas import (
    flatten_backend_connections,
    ui_schema_backend_connections,
    ui_schema_pick_backends,
)
from custom_components.ha_ragent.src.utils import get_setting_value, is_valid_host


_BACKEND_CONNECTION_FIELDS = {
    CONF_VECTOR_DB_BACKEND_TYPE: (
        CONF_VECTOR_DB_HOST, CONF_VECTOR_DB_PORT, CONF_VECTOR_DB_SSL,
        CONF_VECTOR_DB_USERNAME, CONF_VECTOR_DB_PASSWORD,
    ),
    CONF_EMBEDDING_BACKEND_TYPE: (
        CONF_EMBEDDING_HOST, CONF_EMBEDDING_PORT, CONF_EMBEDDING_SSL, CONF_EMBEDDING_API_KEY,
    ),
    CONF_LLM_BACKEND_TYPE: (CONF_LLM_HOST, CONF_LLM_PORT, CONF_LLM_SSL, CONF_LLM_API_KEY),
    CONF_SEARCH_BACKEND_TYPE: (CONF_SEARCH_HOST, CONF_SEARCH_PORT, CONF_SEARCH_SSL),
}
_BACKEND_SELECTION_FIELDS = (*_BACKEND_CONNECTION_FIELDS, CONF_SELECTED_LANGUAGE)


class RagentConfigFlow(ConfigFlow, domain=DOMAIN):
    VERSION = CONFIG_FLOW_VERSION

    def __init__(self) -> None:
        super().__init__()
        self.client_config: dict[str, Any] = {}

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        return await self._async_pick_backends("user", user_input)

    async def async_step_reconfigure(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        if user_input is None:
            entry = self._get_reconfigure_entry()
            self.client_config = dict(entry.options)
            self.client_config.update({key: get_setting_value(key, entry.data) for key in _BACKEND_SELECTION_FIELDS})
        return await self._async_pick_backends("reconfigure", user_input)

    async def _async_pick_backends(self, step_id: str, user_input: dict[str, Any] | None) -> ConfigFlowResult:
        if user_input is None:
            return self.async_show_form(
                step_id=step_id,
                data_schema=ui_schema_pick_backends(options=self.client_config, include_language=step_id == "user"),
                last_step=False,
            )

        for setting, fields in _BACKEND_CONNECTION_FIELDS.items():
            if setting in user_input and user_input[setting] != get_setting_value(setting, self.client_config):
                for field in fields:
                    self.client_config.pop(field, None)
        self.client_config.update(user_input)
        return await self.async_step_backend_connections()

    async def async_step_backend_connections(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        errors = {}
        description_placeholders = {}
        settings = self.client_config
        vector_db_type = get_setting_value(CONF_VECTOR_DB_BACKEND_TYPE, settings)
        embedding_type = get_setting_value(CONF_EMBEDDING_BACKEND_TYPE, settings)
        llm_type = get_setting_value(CONF_LLM_BACKEND_TYPE, settings)
        search_type = get_setting_value(CONF_SEARCH_BACKEND_TYPE, settings)

        if user_input is not None:
            settings.update(flatten_backend_connections(user_input))
            host_keys = [CONF_EMBEDDING_HOST, CONF_LLM_HOST]
            if vector_db_type != BACKEND_VECTOR_DB_TYPE_FAISS:
                host_keys.append(CONF_VECTOR_DB_HOST)
            if search_backend_to_class(search_type) is not None:
                host_keys.append(CONF_SEARCH_HOST)
            valid_hosts = await asyncio.gather(*(
                self.hass.async_add_executor_job(is_valid_host, settings[key]) for key in host_keys
            ))

            if not all(valid_hosts):
                errors["base"] = "invalid_hostname"
            else:
                for backend in (
                    vector_db_to_class(vector_db_type),
                    embedding_backend_to_class(embedding_type),
                    llm_backend_to_class(llm_type),
                    search_backend_to_class(search_type),
                ):
                    if backend is None:
                        continue
                    if error := await backend.async_validate_connection(self.hass, settings):
                        errors["base"] = "failed_to_connect"
                        description_placeholders["exception"] = str(error)
                        break
                else:
                    return self._finish_setup()

        return self.async_show_form(
            step_id="backend_connections",
            data_schema=ui_schema_backend_connections(
                vector_db_backend_type=vector_db_type,
                embedding_backend_type=embedding_type,
                llm_backend_type=llm_type,
                search_backend_type=search_type,
                vector_db_username=settings.get(CONF_VECTOR_DB_USERNAME),
                vector_db_password=settings.get(CONF_VECTOR_DB_PASSWORD),
                vector_db_host=settings.get(CONF_VECTOR_DB_HOST),
                vector_db_port=settings.get(CONF_VECTOR_DB_PORT),
                vector_db_ssl=settings.get(CONF_VECTOR_DB_SSL),
                vector_db_name=settings.get(CONF_VECTOR_DB_NAME),
                embedding_host=settings.get(CONF_EMBEDDING_HOST),
                embedding_port=settings.get(CONF_EMBEDDING_PORT),
                embedding_ssl=settings.get(CONF_EMBEDDING_SSL),
                embedding_api_key=settings.get(CONF_EMBEDDING_API_KEY),
                llm_host=settings.get(CONF_LLM_HOST),
                llm_port=settings.get(CONF_LLM_PORT),
                llm_ssl=settings.get(CONF_LLM_SSL),
                llm_api_key=settings.get(CONF_LLM_API_KEY),
                search_host=settings.get(CONF_SEARCH_HOST),
                search_port=settings.get(CONF_SEARCH_PORT),
                search_ssl=settings.get(CONF_SEARCH_SSL),
            ),
            errors=errors,
            description_placeholders=description_placeholders,
            last_step=True,
        )

    def _finish_setup(self) -> ConfigFlowResult:
        data = {
            key: get_setting_value(key, self.client_config)
            for key in _BACKEND_SELECTION_FIELDS
        }
        if self.source == SOURCE_RECONFIGURE:
            entry = self._get_reconfigure_entry()
            if entry.update_listeners:
                return self.async_update_and_abort(entry, data_updates=data, options=self.client_config)
            return self.async_update_reload_and_abort(entry, data_updates=data, options=self.client_config)

        title = " | ".join((
            vector_db_to_class(data[CONF_VECTOR_DB_BACKEND_TYPE]).get_name(),
            embedding_backend_to_class(data[CONF_EMBEDDING_BACKEND_TYPE]).get_name(),
            llm_backend_to_class(data[CONF_LLM_BACKEND_TYPE]).get_name(),
            f"Language: {data[CONF_SELECTED_LANGUAGE]}",
        ))
        return self.async_create_entry(
            title=title,
            description="A local RAG agent.",
            data=data,
            options=self.client_config,
        )

    @classmethod
    def async_supports_options_flow(cls, config_entry: RAGentConfigEntry) -> bool:
        return True

    @staticmethod
    def async_get_options_flow(config_entry: RAGentConfigEntry) -> OptionsFlow:
        return RagentOptionsFlow()

    @classmethod
    def async_get_supported_subentry_types(cls, config_entry: RAGentConfigEntry) -> dict[str, type[ConfigSubentryFlow]]:
        return {"ragent": RagentSubentryFlowHandler}
