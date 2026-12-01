import logging
from custom_components.ha_ragent.src.logging.base_logger import BaseLogger
from typing import Any
import probatio
from uuid import uuid4

from homeassistant.core import HomeAssistant
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.data_entry_flow import AbortFlow, section
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    TemplateSelector,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    BooleanSelector,
    BooleanSelectorConfig,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from custom_components.ha_ragent.src.const import (
    BACKEND_VECTOR_DB_TYPE_FAISS,
    BACKEND_VECTOR_DB_TYPE_OPTIONS,
    CONF_MIN_TOOLS_TO_EXTRACT,
    CONF_MAX_TOOLS_TO_EXTRACT,
    CONF_MIN_MEMORIES_TO_EXTRACT,
    CONF_MAX_MEMORIES_TO_EXTRACT,
    CONF_MAX_MEMORY_ENTRIES,
    CONF_EXCLUDED_TOOLS,
    CONF_VECTOR_DB_BACKEND_TYPE,
    CONF_VECTOR_DB_USERNAME,
    CONF_VECTOR_DB_PASSWORD,
    CONF_VECTOR_DB_NAME,
    BACKEND_EMBEDDING_TYPE_OPTIONS,
    CONF_EMBEDDING_BACKEND_TYPE,
    CONF_EMBEDDING_MODEL,
    BACKEND_LLM_TYPE_OPTIONS,
    BACKEND_SEARCH_TYPE_OPTIONS,
    BACKEND_SEARCH_TYPE_SEARXNG,
    CONF_LLM_BACKEND_TYPE,
    CONF_LLM_MODEL,
    CONF_SEARCH_BACKEND_TYPE,
    CONF_SEARCH_HOST,
    CONF_SEARCH_PORT,
    CONF_SEARCH_SSL,
    CONF_CONTEXT_LENGTH,
    RAGENT_LLM_API_ID,
    CONF_MAX_TOKENS,
    CONF_MAX_TOOL_CALL_ITERATIONS,
    CONF_RULE_PROMPT,
    CONF_STATE_PROMPT,
    CONF_PROMPT_LAYOUT,
    PROMPT_LAYOUT_OPTIONS,
    RETRIEVAL_METHOD_OPTIONS,
    CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
    CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS,
    CONF_SELECTED_LANGUAGE,
    CONF_ENABLE_MODEL_THINKING,
    CONF_ALLOW_AUTO_EMBEDDING,
    CONF_ALLOW_QUESTIONS,
    CONF_TEMPERATURE,
    CONF_MIN_DEVICES_TO_EXTRACT,
    CONF_MAX_DEVICES_TO_EXTRACT,
    
    CONF_VECTOR_DB_PORT,
    CONF_VECTOR_DB_SSL,
    CONF_LLM_PORT,
    CONF_LLM_SSL,
    CONF_EMBEDDING_PORT,
    CONF_EMBEDDING_SSL,
    CONF_EMBEDDING_API_KEY,
    CONF_VECTOR_DB_HOST,
    CONF_LLM_HOST,
    CONF_EMBEDDING_HOST,
    CONF_LLM_API_KEY,
    CONF_RETRIEVAL_METHOD,

    
    BACKEND_VECTOR_DB_TYPE_MONGODB,
    BACKEND_VECTOR_DB_TYPE_CHROMA,
    BACKEND_EMBEDDING_TYPE_OPENAI_COMPATIBLE,
    BACKEND_LLM_TYPE_OPENAI_COMPATIBLE,
    EMBEDDING_BACKENDS_WITH_API_KEY,
    LLM_BACKENDS_WITH_API_KEY,

    SELECTED_LANGUAGE_OPTIONS,
)

from custom_components.ha_ragent.src.utils import get_value, get_setting_value

from custom_components.ha_ragent.src.homeassistant.ragent import RAGent

_logger = BaseLogger(__name__)


def _backend_connection_defaults(backend_type: str, *, ollama_port: int, openai_port: int) -> tuple[int, bool]:
    if backend_type in (BACKEND_EMBEDDING_TYPE_OPENAI_COMPATIBLE, BACKEND_LLM_TYPE_OPENAI_COMPATIBLE):
        return openai_port, True

    return ollama_port, False

def ui_schema_pick_backends(
        ventor_db_backend_type=None,
        embedding_backend_type=None,
        llm_backend_type=None,
        selected_language=None,
        options: dict[str, Any] | None = None,
        *,
        include_language: bool = True,
) -> probatio.Schema:
    """Build backend selection schema using supplied values or integration defaults."""
    options = options or {}
    fields = {
        probatio.Required(
            CONF_VECTOR_DB_BACKEND_TYPE,
            default=get_value(ventor_db_backend_type, get_setting_value(CONF_VECTOR_DB_BACKEND_TYPE, options))
        ): SelectSelector(SelectSelectorConfig(
            options=BACKEND_VECTOR_DB_TYPE_OPTIONS,
            translation_key=CONF_VECTOR_DB_BACKEND_TYPE,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        )),
        probatio.Required(
            CONF_EMBEDDING_BACKEND_TYPE,
            default=get_value(embedding_backend_type, get_setting_value(CONF_EMBEDDING_BACKEND_TYPE, options))
        ): SelectSelector(SelectSelectorConfig(
            options=BACKEND_EMBEDDING_TYPE_OPTIONS,
            translation_key=CONF_EMBEDDING_BACKEND_TYPE,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        )),
        probatio.Required(
            CONF_LLM_BACKEND_TYPE,
            default=get_value(llm_backend_type, get_setting_value(CONF_LLM_BACKEND_TYPE, options))
        ): SelectSelector(SelectSelectorConfig(
            options=BACKEND_LLM_TYPE_OPTIONS,
            translation_key=CONF_LLM_BACKEND_TYPE,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        )),
        probatio.Required(
            CONF_SEARCH_BACKEND_TYPE,
            default=get_setting_value(CONF_SEARCH_BACKEND_TYPE, options),
        ): SelectSelector(SelectSelectorConfig(
            options=BACKEND_SEARCH_TYPE_OPTIONS,
            translation_key=CONF_SEARCH_BACKEND_TYPE,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        )),
    }
    if include_language:
        fields[probatio.Required(
            CONF_SELECTED_LANGUAGE,
            default=get_value(selected_language, options.get(CONF_SELECTED_LANGUAGE, "en")),
        )] = SelectSelector(SelectSelectorConfig(
            options=SELECTED_LANGUAGE_OPTIONS,
            translation_key=CONF_SELECTED_LANGUAGE,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        ))
    return probatio.Schema(fields)

def flatten_backend_connections(user_input: dict[str, Any]) -> dict[str, Any]:
    """Convert sectioned connection input to the flat settings used by backends."""
    return {
        key: value
        for backend_settings in user_input.values()
        for key, value in backend_settings.items()
    }


def ui_schema_backend_connections(
        vector_db_backend_type: str,
        embedding_backend_type: str, 
        llm_backend_type: str,
        vector_db_username=None,
        vector_db_password=None, 
        vector_db_host=None,
        vector_db_port=None,
        vector_db_ssl=None,
        vector_db_name=None,
        embedding_host=None, 
        embedding_port=None, 
        embedding_ssl=None,
        embedding_api_key=None,
        llm_host=None,
        llm_port=None,
        llm_ssl=None,
        llm_api_key=None,
        *,
        search_backend_type: str | None = None,
        search_host: str | None = None,
        search_port: int | None = None,
        search_ssl: bool | None = None,
) -> probatio.Schema:
    if vector_db_backend_type not in BACKEND_VECTOR_DB_TYPE_OPTIONS:
        raise AbortFlow(reason="unknown_vector_db_backend_type")
    
    if embedding_backend_type not in BACKEND_EMBEDDING_TYPE_OPTIONS:
        raise AbortFlow(reason="unknown_embedding_backend_type")

    if llm_backend_type not in BACKEND_LLM_TYPE_OPTIONS:
        raise AbortFlow(reason="unknown_llm_backend_type")
    
    default_port_mongodb = 27017
    default_port_chroma = 8000
    default_port_ollama = 11434
    default_port_openai = 443

    if vector_db_backend_type == BACKEND_VECTOR_DB_TYPE_MONGODB:
        vector_default_port = default_port_mongodb
    elif vector_db_backend_type == BACKEND_VECTOR_DB_TYPE_CHROMA:
        vector_default_port = default_port_chroma

    vector_db_schema = {}
    
    if vector_db_backend_type == BACKEND_VECTOR_DB_TYPE_MONGODB:
        vector_db_schema.update({
            probatio.Optional(CONF_VECTOR_DB_USERNAME, default=vector_db_username if vector_db_username else ""): str,
            probatio.Optional(CONF_VECTOR_DB_PASSWORD, default=vector_db_password if vector_db_password else ""): TextSelector(
                TextSelectorConfig(type=TextSelectorType.PASSWORD)
            ),
        })
        
    if not vector_db_backend_type == BACKEND_VECTOR_DB_TYPE_FAISS:
        vector_db_schema.update({
            probatio.Required(CONF_VECTOR_DB_HOST, default=vector_db_host if vector_db_host else ""): str,
            probatio.Optional(CONF_VECTOR_DB_PORT, default=vector_db_port if vector_db_port else vector_default_port): int,
            probatio.Required(CONF_VECTOR_DB_SSL, default=vector_db_ssl if vector_db_ssl else False): bool,
        })

    embedding_default_port, embedding_default_ssl = _backend_connection_defaults(
        embedding_backend_type,
        ollama_port=default_port_ollama,
        openai_port=default_port_openai,
    )
    llm_default_port, llm_default_ssl = _backend_connection_defaults(
        llm_backend_type,
        ollama_port=default_port_ollama,
        openai_port=default_port_openai,
    )
    
    vector_db_schema.update({
        probatio.Required(CONF_VECTOR_DB_NAME, default=vector_db_name if vector_db_name else f"ha_ragent_db_{uuid4()}"): str,
    })

    embedding_schema = {
        probatio.Required(CONF_EMBEDDING_HOST, default=embedding_host if embedding_host else ""): str,
        probatio.Optional(CONF_EMBEDDING_PORT, default=embedding_port if embedding_port else embedding_default_port): int,
    }

    if embedding_backend_type in EMBEDDING_BACKENDS_WITH_API_KEY:
        embedding_schema[probatio.Optional(CONF_EMBEDDING_API_KEY, default=embedding_api_key if embedding_api_key else "")] = TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        )
    embedding_schema[probatio.Required(CONF_EMBEDDING_SSL, default=embedding_ssl if embedding_ssl is not None else embedding_default_ssl)] = bool

    llm_schema = {
        probatio.Required(CONF_LLM_HOST, default=llm_host if llm_host else ""): str,
        probatio.Optional(CONF_LLM_PORT, default=llm_port if llm_port else llm_default_port): int,
    }

    if llm_backend_type in LLM_BACKENDS_WITH_API_KEY:
        llm_schema[probatio.Optional(CONF_LLM_API_KEY, default=llm_api_key if llm_api_key else "")] = TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        )
    llm_schema[probatio.Required(CONF_LLM_SSL, default=llm_ssl if llm_ssl is not None else llm_default_ssl)] = bool

    schema = {
        probatio.Required("vector_db"): section(probatio.Schema(vector_db_schema), {"collapsed": False}),
        probatio.Required("embedding"): section(probatio.Schema(embedding_schema), {"collapsed": False}),
        probatio.Required("llm"): section(probatio.Schema(llm_schema), {"collapsed": False}),
    }

    if search_backend_type == BACKEND_SEARCH_TYPE_SEARXNG:
        schema[probatio.Required("search")] = section(
            probatio.Schema({
                probatio.Required(CONF_SEARCH_HOST, default=search_host or ""): str,
                probatio.Optional(CONF_SEARCH_PORT, default=search_port if search_port is not None else 8080): probatio.All(int, probatio.Range(min=1, max=65535)),
                probatio.Required(CONF_SEARCH_SSL, default=search_ssl if search_ssl is not None else False): bool,
            }),
            {"collapsed": False},
        )

    return probatio.Schema(schema)

def ui_schema_pick_models(
    embedding_models: list[str],
    llm_models: list[str],
    embedding_model: str | None = None,
    llm_model: str | None = None,
) -> probatio.Schema:
    if len(embedding_models) == 0:
        embedding_models = [ "" ]
    if len(llm_models) == 0:
        llm_models = [ "" ]
    
    return probatio.Schema(
        {
            probatio.Required(CONF_EMBEDDING_MODEL, default=embedding_model if embedding_model else embedding_models[0]): SelectSelector(SelectSelectorConfig(
                options=embedding_models,
                custom_value=False,
                multiple=False,
                mode=SelectSelectorMode.DROPDOWN,
            )),

            probatio.Required(CONF_LLM_MODEL, default=llm_model if llm_model else llm_models[0]): SelectSelector(SelectSelectorConfig(
                options=llm_models,
                custom_value=False,
                multiple=False,
                mode=SelectSelectorMode.DROPDOWN,
            )),
        }
    )


def ui_schema_config_options(
    hass: HomeAssistant,
    options: dict[str, Any],
    llm_backend_type: str,
    translations: Any,
    excluded_tool_options: list[str] | None = None,
) -> probatio.Schema:
    default_rule_prompt = RAGent.build_base_prompt_template(
        translations, get_setting_value(CONF_RULE_PROMPT, options)
    )
    default_state_prompt = RAGent.build_base_prompt_template(
        translations, get_setting_value(CONF_STATE_PROMPT, options)
    )
    default_llm_api = getattr(llm, "LLM_API_ASSIST", "assist")
    selected_llm_api = get_setting_value(CONF_LLM_HASS_API, options) or default_llm_api

    llm_api_options = [SelectOptionDict(value="none", label="No Control")]
    try:
        for api in llm.async_get_apis(hass):
            if api.id == RAGENT_LLM_API_ID:
                continue
            api_label = getattr(api, "name", None) or api.id
            llm_api_options.append(SelectOptionDict(value=api.id, label=str(api_label)))
    except Exception as err:
        _logger.log_string(logging.WARNING, f"Failed to load LLM APIs: {err}")

    result: dict = {
        probatio.Required(
            CONF_LLM_HASS_API,
            description={"suggested_value": selected_llm_api},
            default=selected_llm_api,
        ): SelectSelector(SelectSelectorConfig(
            options=llm_api_options,
            custom_value=False,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        )),
        probatio.Required(
            CONF_PROMPT_LAYOUT,
            default=get_setting_value(CONF_PROMPT_LAYOUT, options),
        ): SelectSelector(SelectSelectorConfig(
            options=PROMPT_LAYOUT_OPTIONS,
            translation_key=CONF_PROMPT_LAYOUT,
            custom_value=False,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        )),
        probatio.Required(
            CONF_RULE_PROMPT,
            default=default_rule_prompt,
        ): TemplateSelector(),
        probatio.Required(
            CONF_STATE_PROMPT,
            default=default_state_prompt,
        ): TemplateSelector(),
        probatio.Required(
            CONF_RETRIEVAL_METHOD,
            description={"suggested_value": get_setting_value(CONF_RETRIEVAL_METHOD, options)},
            default=get_setting_value(CONF_RETRIEVAL_METHOD, options),
        ): SelectSelector(SelectSelectorConfig(
            options=list(RETRIEVAL_METHOD_OPTIONS),
            translation_key=CONF_RETRIEVAL_METHOD,
            custom_value=False,
            multiple=False,
            mode=SelectSelectorMode.DROPDOWN,
        )),
        probatio.Required(
            CONF_ALLOW_AUTO_EMBEDDING,
            description={"suggested_value": get_setting_value(CONF_ALLOW_AUTO_EMBEDDING, options)},
            default=get_setting_value(CONF_ALLOW_AUTO_EMBEDDING, options),
        ): BooleanSelector(BooleanSelectorConfig()),
        probatio.Required(
            CONF_ALLOW_QUESTIONS,
            description={"suggested_value": get_setting_value(CONF_ALLOW_QUESTIONS, options)},
            default=get_setting_value(CONF_ALLOW_QUESTIONS, options),
        ): BooleanSelector(BooleanSelectorConfig()),
        probatio.Required(
            CONF_TEMPERATURE,
            description={"suggested_value": get_setting_value(CONF_TEMPERATURE, options)},
            default=get_setting_value(CONF_TEMPERATURE, options),
        ): NumberSelector(NumberSelectorConfig(min=0.0, max=2.0, step=0.05, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MAX_TOKENS,
            description={"suggested_value": get_setting_value(CONF_MAX_TOKENS, options)},
            default=get_setting_value(CONF_MAX_TOKENS, options),
        ): NumberSelector(NumberSelectorConfig(min=1, max=8192, step=1)),
        probatio.Required(
            CONF_CONTEXT_LENGTH,
            description={"suggested_value": get_setting_value(CONF_CONTEXT_LENGTH, options)},
            default=get_setting_value(CONF_CONTEXT_LENGTH, options),
        ): NumberSelector(NumberSelectorConfig(min=512, max=1_048_576, step=512)),
        probatio.Required(
            CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS,
            description={"suggested_value": get_setting_value(CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS, options)},
            default=get_setting_value(CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=100, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
            description={"suggested_value": get_setting_value(CONF_REMEMBER_CONVERSATION_TIME_MINUTES, options)},
            default=get_setting_value(CONF_REMEMBER_CONVERSATION_TIME_MINUTES, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=1440, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MAX_TOOL_CALL_ITERATIONS,
            description={"suggested_value": get_setting_value(CONF_MAX_TOOL_CALL_ITERATIONS, options)},
            default=get_setting_value(CONF_MAX_TOOL_CALL_ITERATIONS, options),
        ): int,
        probatio.Required(
            CONF_ENABLE_MODEL_THINKING,
            description={"suggested_value": get_setting_value(CONF_ENABLE_MODEL_THINKING, options)},
            default=get_setting_value(CONF_ENABLE_MODEL_THINKING, options),
        ): BooleanSelector(BooleanSelectorConfig()),
        probatio.Required(
            CONF_MIN_DEVICES_TO_EXTRACT,
            description={"suggested_value": get_setting_value(CONF_MIN_DEVICES_TO_EXTRACT, options)},
            default=get_setting_value(CONF_MIN_DEVICES_TO_EXTRACT, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=50, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MAX_DEVICES_TO_EXTRACT,
            description={"suggested_value": get_setting_value(CONF_MAX_DEVICES_TO_EXTRACT, options)},
            default=get_setting_value(CONF_MAX_DEVICES_TO_EXTRACT, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=50, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MIN_TOOLS_TO_EXTRACT,
            description={"suggested_value": get_setting_value(CONF_MIN_TOOLS_TO_EXTRACT, options)},
            default=get_setting_value(CONF_MIN_TOOLS_TO_EXTRACT, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=50, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MAX_TOOLS_TO_EXTRACT,
            description={"suggested_value": get_setting_value(CONF_MAX_TOOLS_TO_EXTRACT, options)},
            default=get_setting_value(CONF_MAX_TOOLS_TO_EXTRACT, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=50, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MIN_MEMORIES_TO_EXTRACT,
            description={"suggested_value": get_setting_value(CONF_MIN_MEMORIES_TO_EXTRACT, options)},
            default=get_setting_value(CONF_MIN_MEMORIES_TO_EXTRACT, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=20, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MAX_MEMORIES_TO_EXTRACT,
            description={"suggested_value": get_setting_value(CONF_MAX_MEMORIES_TO_EXTRACT, options)},
            default=get_setting_value(CONF_MAX_MEMORIES_TO_EXTRACT, options),
        ): NumberSelector(NumberSelectorConfig(min=0, max=20, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_MAX_MEMORY_ENTRIES,
            description={"suggested_value": get_setting_value(CONF_MAX_MEMORY_ENTRIES, options)},
            default=get_setting_value(CONF_MAX_MEMORY_ENTRIES, options),
        ): NumberSelector(NumberSelectorConfig(min=1, max=10000, mode=NumberSelectorMode.BOX)),
        probatio.Required(
            CONF_EXCLUDED_TOOLS,
            default=(get_setting_value(CONF_EXCLUDED_TOOLS, options) or []),
        ): SelectSelector(SelectSelectorConfig(
            options=[SelectOptionDict(value=name, label=name) for name in sorted(excluded_tool_options or [])],
            custom_value=True,
            multiple=True,
            mode=SelectSelectorMode.DROPDOWN,
        )),
    }

    if llm_backend_type == BACKEND_LLM_TYPE_OPENAI_COMPATIBLE:
        result.pop(CONF_CONTEXT_LENGTH, None)

    sections = {
        "general": (
            CONF_LLM_HASS_API,
            CONF_ALLOW_QUESTIONS,
            CONF_MAX_TOOL_CALL_ITERATIONS,
        ),
        "prompts": (
            CONF_PROMPT_LAYOUT,
            CONF_RULE_PROMPT,
            CONF_STATE_PROMPT,
        ),
        "generation": (
            CONF_ENABLE_MODEL_THINKING,
            CONF_CONTEXT_LENGTH,
            CONF_MAX_TOKENS,
            CONF_TEMPERATURE,
        ),
        "retrieval": (
            CONF_ALLOW_AUTO_EMBEDDING,
            CONF_RETRIEVAL_METHOD,
            CONF_EXCLUDED_TOOLS,
            CONF_MIN_DEVICES_TO_EXTRACT,
            CONF_MAX_DEVICES_TO_EXTRACT,
            CONF_MIN_TOOLS_TO_EXTRACT,
            CONF_MAX_TOOLS_TO_EXTRACT,
        ),
        "conversation": (
            CONF_REMEMBER_CONVERSATION_NUM_INTERACTIONS,
            CONF_REMEMBER_CONVERSATION_TIME_MINUTES,
        ),
        "memory": (
            CONF_MIN_MEMORIES_TO_EXTRACT,
            CONF_MAX_MEMORIES_TO_EXTRACT,
            CONF_MAX_MEMORY_ENTRIES,
        ),
    }
    fields = {str(key): (key, value) for key, value in result.items()}
    return probatio.Schema({
        probatio.Required(name): section(
            probatio.Schema(dict(fields[key] for key in keys if key in fields)),
            {"collapsed": False},
        )
        for name, keys in sections.items()
    })
