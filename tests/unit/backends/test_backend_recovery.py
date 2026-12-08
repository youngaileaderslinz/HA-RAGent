import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import httpx
from openai import AsyncOpenAI, APIConnectionError
import probatio
import pytest

from custom_components.ha_ragent.src import const
from custom_components.ha_ragent.src.backends.llm import ollama_backend as ollama_llm
from custom_components.ha_ragent.src.backends.embedder import ollama_backend as ollama_embedder
from custom_components.ha_ragent.src.backends.llm.openai_backend import OpenAiLlmBackend
from custom_components.ha_ragent.src.backends.embedder.openai_backend import OpenAiEmbedder
from custom_components.ha_ragent.src.homeassistant.extractors.tool_extractor import ToolExtractor
from custom_components.ha_ragent.src.homeassistant.helpers.history_manager import HistoryManager
from custom_components.ha_ragent.src.homeassistant import ragent as ragent_module
from custom_components.ha_ragent.src.models.embedding.tool import LlmTool
from custom_components.ha_ragent.src.models.retrieval.continuity_context import ContinuityContext
from custom_components.ha_ragent.src.translation import RAGentTranslations


CONFIG = {
    const.CONF_LLM_MODEL: "test", const.CONF_EMBEDDING_MODEL: "test",
    const.CONF_ENABLE_MODEL_THINKING: False, const.CONF_TEMPERATURE: 0.1,
    const.CONF_MAX_TOKENS: 100, const.CONF_CONTEXT_LENGTH: 4096,
}
MESSAGES = [{"role": "user", "content": "turn on the light"}]


class Response:
    def __init__(self, data=None, lines=(), error=None):
        self.data = data
        self.lines = lines
        self.error = error
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.closed = True

    def raise_for_status(self):
        if self.error:
            raise self.error

    async def json(self):
        if isinstance(self.data, BaseException):
            raise self.data
        return self.data

    @property
    def content(self):
        async def chunks():
            for line in self.lines:
                if isinstance(line, BaseException):
                    raise line
                yield json.dumps(line).encode() + b"\n"
        return chunks()


class Session:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, deepcopy(kwargs)))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)


@pytest.fixture
def backoff(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(ollama_llm.asyncio, "sleep", sleep)
    return sleep


def ollama_backend(monkeypatch, session, embedding=False):
    module = ollama_embedder if embedding else ollama_llm
    monkeypatch.setattr(module, "async_get_clientsession", lambda _hass: session)
    cls = module.OllamaEmbedder if embedding else module.OllamaLlmBackend
    return cls(SimpleNamespace(), {})


async def chat(backend):
    return [chunk async for chunk in backend.async_send_chat_request(CONFIG, MESSAGES, [])]


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_native_tool_schemas_reach_both_backends_unchanged(monkeypatch, provider):
    native = SimpleNamespace(
        name="NativeAction", description="Perform an action",
        parameters=probatio.Schema({
            probatio.Required("name"): str,
            probatio.Optional("minutes"): int,
            probatio.Optional("target"): probatio.Any(str, [str]),
        }),
    )
    alternatives = {
        "type": "object",
        "properties": {
            "hours": {"type": "integer", "minimum": 1, "default": 1},
            "minutes": {"type": "integer", "minimum": 1},
            "label": {"type": ["string", "null"]},
        },
        "anyOf": [{"required": ["hours"]}, {"required": ["minutes"]}],
        "additionalProperties": True,
    }
    raw_tools = [
        native,
        SimpleNamespace(name="TimerAction", description="Set a timer", parameters=alternatives),
    ]
    expected_schemas = [
        probatio.to_openapi(native.parameters, openapi_version="3.1.0"),
        deepcopy(alternatives),
    ]
    expected = [
        {"type": "function", "function": {
            "name": raw.name, "description": raw.description, "parameters": schema,
        }}
        for raw, schema in zip(raw_tools, expected_schemas, strict=True)
    ]
    tools = ToolExtractor.tools_from_api(
        SimpleNamespace(tools=raw_tools, custom_serializer=None), [tool.name for tool in raw_tools],
    )
    requests = []

    async def send(backend):
        return [chunk async for chunk in backend.async_send_chat_request(CONFIG, MESSAGES, tools)]

    if provider == "ollama":
        session = Session(Response(lines=[{"message": {"content": "done"}, "done": True}]))
        assert asyncio.run(send(ollama_backend(monkeypatch, session))) == ["done"]
        requests.append(session.requests[0][2]["json"])
    else:
        def handler(request):
            requests.append(json.loads(request.content))
            chunk = {
                "id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                "choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}],
            }
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
            )

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                async with AsyncOpenAI(api_key="test", http_client=transport, max_retries=0) as client:
                    backend = OpenAiLlmBackend(SimpleNamespace(), {})
                    backend._client = client
                    return await send(backend)

        assert asyncio.run(run()) == ["done"]

    assert len(requests) == 1
    assert requests[0]["tools"] == expected
    if provider == "openai":
        assert requests[0]["parallel_tool_calls"] is True
    else:
        assert "parallel_tool_calls" not in requests[0]
    assert tools[0].parameters["properties"]["minutes"] == {"type": "integer"}
    assert alternatives == expected_schemas[1]


@pytest.mark.parametrize("provider", ["openai", "ollama_batch", "ollama_stream"])
@pytest.mark.parametrize("middle_fails", [False, True])
def test_parallel_tool_calls_execute_once_and_return_all_results(monkeypatch, provider, middle_fails):
    """Exercise provider streams through execution and the next model request."""
    name = "HassShoppingListAddItem"
    items = ["1.5 kg flour", "6 eggs", "500 ml milk (label: ```)"]
    calls = [{"function": {"name": name, "arguments": {"item": item}}} for item in items]
    requests = []

    async def execute(call):
        item = call.tool_args["item"]
        if middle_fails and item == items[1]:
            raise ValueError("Shopping list rejected eggs")
        return {"success": True, "item": item}

    api = SimpleNamespace(async_call_tool=AsyncMock(side_effect=execute))

    async def run(backend):
        agent = SimpleNamespace(
            hass=SimpleNamespace(), subentry=SimpleNamespace(data=CONFIG),
            runtime_options={const.CONF_MAX_TOOL_CALL_ITERATIONS: 2},
            entry=SimpleNamespace(llm_backend=backend, translations=RAGentTranslations.default("en")),
        )
        user_input = SimpleNamespace(
            text="Add flour, eggs and milk to my shopping list", agent_id="agent",
            language="en", conversation_id="shopping-list",
        )
        history = HistoryManager({})
        history.append_message(ragent_module.conversation.UserContent(content=user_input.text))
        tool = LlmTool(name, "Add an item", parameters={
            "type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"],
        })
        return await ragent_module.RAGent._async_prompt_model(
            agent, api, user_input, [tool], SimpleNamespace(content=[]), history,
            [], user_input.text, ContinuityContext(),
        )

    if provider.startswith("ollama"):
        messages = [calls] if provider == "ollama_batch" else [[call] for call in calls]
        session = Session(
            Response(lines=[*({"message": {"tool_calls": batch}} for batch in messages), {"done": True}]),
            Response(lines=[{"message": {"content": "Shopping list updated."}, "done": True}]),
        )
        result = asyncio.run(run(ollama_backend(monkeypatch, session)))
        requests = [request[2]["json"] for request in session.requests]
    else:
        # Calls arrive interleaved, with fragmented names and JSON arguments.
        # Index, rather than first arrival, defines the model's call order.
        deltas = []
        for index in (2, 0, 1):
            arguments = json.dumps(calls[index]["function"]["arguments"])
            deltas.append({"tool_calls": [{
                "index": index, "id": f"provider_{index}", "type": "function",
                "function": {"name": name[:8], "arguments": arguments[:10]},
            }]})
        for index in (1, 2, 0):
            arguments = json.dumps(calls[index]["function"]["arguments"])
            deltas.append({"tool_calls": [{
                "index": index, "function": {"name": name[8:], "arguments": arguments[10:]},
            }]})

        def handler(request):
            requests.append(json.loads(request.content))
            response_deltas = deltas if len(requests) == 1 else [{"content": "Shopping list updated."}]
            chunks = [{
                "id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            } for delta in response_deltas]
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
            )

        async def openai_run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                async with AsyncOpenAI(api_key="test", http_client=transport, max_retries=0) as client:
                    backend = OpenAiLlmBackend(SimpleNamespace(), {})
                    backend._client = client
                    return await run(backend)

        result = asyncio.run(openai_run())
        assert all(request["parallel_tool_calls"] is True for request in requests)

    assert result.response.error_code is None
    assert result.response.speech["plain"]["speech"] == "Shopping list updated."
    assert len(requests) == 2, "All three additions must fit in one tool-call round"
    executed = [call.args[0] for call in api.async_call_tool.await_args_list]
    assert [call.tool_name for call in executed] == [name] * 3
    assert [call.tool_args for call in executed] == [{"item": item} for item in items]
    follow_up = requests[1]["messages"]
    history_calls = next(message["tool_calls"] for message in follow_up if message.get("tool_calls"))
    history_args = [call["function"]["arguments"] for call in history_calls]
    assert [json.loads(args) if isinstance(args, str) else args for args in history_args] == [
        {"item": item} for item in items
    ]
    results = [message for message in follow_up if message["role"] == "tool"]
    assert len(results) == 3
    if provider == "openai":
        provider_ids = [f"provider_{index}" for index in range(len(items))]
        assert [call.id for call in executed] == provider_ids
        assert [call["id"] for call in history_calls] == provider_ids
        assert [message["tool_call_id"] for message in results] == provider_ids
    else:
        assert [message["tool_name"] for message in results] == [name] * 3
    payloads = [json.loads(message["content"]) for message in results]
    assert [payload["success"] for payload in payloads] == [True, not middle_fails, True]
    assert payloads[0]["item"] == items[0]
    assert payloads[2]["item"] == items[2]
    if middle_fails:
        assert "Shopping list rejected eggs" in payloads[1]["error"]


@pytest.mark.parametrize("error", [aiohttp.ClientConnectionError(), TimeoutError(),
                                   aiohttp.ClientPayloadError()])
def test_ollama_reconnects_before_output_without_truncating_or_enabling_thinking(monkeypatch, backoff, error):
    failed = Response(lines=[error])
    success = Response(lines=[{"message": {"content": "done"}, "done": True}])
    session = Session(failed, success)
    backend = ollama_backend(monkeypatch, session)

    assert asyncio.run(chat(backend)) == ["done"]
    assert len(session.requests) == 2
    assert session.requests[0] == session.requests[1]
    assert session.requests[1][2]["json"]["think"] is False
    assert session.requests[1][2]["json"]["messages"] == MESSAGES
    assert failed.closed and success.closed
    backoff.assert_awaited_once_with(0.5)


@pytest.mark.parametrize("message", [
    {"content": "partial answer"},
    {"tool_calls": [{"function": {"name": "HassTurnOn", "arguments": {"name": "light"}}}]},
])
def test_ollama_does_not_replay_partial_text_or_tool_calls(monkeypatch, backoff, message):
    response = Response(lines=[{"message": message}, aiohttp.ClientConnectionError()])
    session = Session(response)
    backend = ollama_backend(monkeypatch, session)
    emitted = []

    async def run():
        with pytest.raises(aiohttp.ClientConnectionError):
            async for chunk in backend.async_send_chat_request(CONFIG, MESSAGES, []):
                emitted.append(chunk)

    asyncio.run(run())
    assert len(emitted) == 1
    assert len(session.requests) == 1
    assert response.closed
    backoff.assert_not_awaited()


def test_ollama_connection_retries_are_bounded(monkeypatch, backoff):
    attempts = const.CONNECTION_RETRIES + 1
    session = Session(*(aiohttp.ClientConnectionError() for _ in range(attempts)))
    backend = ollama_backend(monkeypatch, session)

    with pytest.raises(aiohttp.ClientConnectionError):
        asyncio.run(chat(backend))

    assert len(session.requests) == attempts
    assert [call.args[0] for call in backoff.await_args_list] == [
        const.RETRY_BACKOFF_BASE_SECONDS
        * (const.RETRY_BACKOFF_MULTIPLIER**attempt)
        for attempt in range(const.CONNECTION_RETRIES)
    ]


@pytest.mark.parametrize("status,retries", [(400, 0), (401, 0), (403, 0), (404, 0),
                                          (429, 1), (503, 1)])
def test_ollama_retries_only_transient_http_statuses(monkeypatch, backoff, status, retries):
    error = aiohttp.ClientResponseError(SimpleNamespace(real_url="http://test"), (), status=status)
    session = Session(Response(error=error), Response(lines=[{"message": {"content": "ok"}}]))
    backend = ollama_backend(monkeypatch, session)

    if retries:
        assert asyncio.run(chat(backend)) == ["ok"]
    else:
        with pytest.raises(aiohttp.ClientResponseError):
            asyncio.run(chat(backend))
    assert len(session.requests) == 1 + retries
    assert backoff.await_count == retries


def test_ollama_cancellation_propagates_without_retry(monkeypatch, backoff):
    response = Response(lines=[asyncio.CancelledError()])
    session = Session(response)
    backend = ollama_backend(monkeypatch, session)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(chat(backend))
    assert response.closed
    assert len(session.requests) == 1
    backoff.assert_not_awaited()


def test_ollama_closes_connection_when_consumer_stops(monkeypatch, backoff):
    response = Response(lines=[{"message": {"content": "partial"}}, aiohttp.ClientConnectionError()])
    backend = ollama_backend(monkeypatch, Session(response))

    async def run():
        stream = backend.async_send_chat_request(CONFIG, MESSAGES, [])
        assert await anext(stream) == "partial"
        await stream.aclose()
        assert response.closed

    asyncio.run(run())
    backoff.assert_not_awaited()


def test_embedding_retries_whole_batch_after_truncated_response(monkeypatch, backoff):
    failed = Response(data=aiohttp.ClientPayloadError())
    session = Session(failed, Response(data={"embeddings": [[1.0], [2.0]]}))
    backend = ollama_backend(monkeypatch, session, embedding=True)

    assert asyncio.run(backend._async_embed_batch(CONFIG, ["first", "second"])) == [[1.0], [2.0]]
    assert session.requests[0] == session.requests[1]
    assert session.requests[0][2]["json"]["input"] == ["first", "second"]
    assert session.requests[0][2]["timeout"].sock_read == const.STREAM_READ_TIMEOUT
    assert failed.closed


@pytest.mark.parametrize("embedding", [False, True])
def test_model_discovery_recovers_connection_failure(monkeypatch, backoff, embedding):
    session = Session(aiohttp.ClientConnectionError(), Response(data={"models": [{"name": "test"}]}),
                      Response(data={"capabilities": ["tools", "embedding"]}))
    backend = ollama_backend(monkeypatch, session, embedding=embedding)

    assert asyncio.run(backend.async_get_available_models()) == ["test"]
    assert len(session.requests) == 3
    backoff.assert_awaited_once_with(0.5)


@pytest.mark.parametrize("embedding", [False, True])
def test_openai_sdk_recovers_connection_failure_with_original_payload(backoff, embedding):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            raise httpx.ConnectError("disconnected", request=request)
        if embedding:
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
        chunk = {"id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                 "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                              headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            async with AsyncOpenAI(api_key="test", http_client=transport,
                                   max_retries=const.CONNECTION_RETRIES) as client:
                cls = OpenAiEmbedder if embedding else OpenAiLlmBackend
                backend = cls(SimpleNamespace(), {})
                backend._client = client
                return await backend.async_embed_text(CONFIG, "test") if embedding else await chat(backend)

    assert asyncio.run(run()) == ([1.0] if embedding else ["ok"])
    assert len(requests) == 2
    assert requests[0] == requests[1]
    if not embedding:
        assert requests[1]["chat_template_kwargs"]["enable_thinking"] is False
        assert "parallel_tool_calls" not in requests[1]


def test_openai_sdk_connection_retries_are_not_multiplied(backoff):
    attempts = []

    def handler(request):
        attempts.append(request)
        raise httpx.ConnectError("offline", request=request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            async with AsyncOpenAI(api_key="test", http_client=transport,
                                   max_retries=const.CONNECTION_RETRIES) as client:
                backend = OpenAiLlmBackend(SimpleNamespace(), {})
                backend._client = client
                with pytest.raises(APIConnectionError):
                    await chat(backend)

    asyncio.run(run())
    assert len(attempts) == const.CONNECTION_RETRIES + 1


def test_openai_does_not_replay_and_closes_failed_stream(backoff):
    attempts = []

    class BrokenStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            chunk = {"id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                     "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            raise httpx.ReadError("connection lost")

        async def aclose(self):
            self.closed = True

    response_stream = BrokenStream()

    def handler(request):
        attempts.append(request)
        return httpx.Response(200, stream=response_stream, headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            async with AsyncOpenAI(api_key="test", http_client=transport,
                                   max_retries=const.CONNECTION_RETRIES) as client:
                backend = OpenAiLlmBackend(SimpleNamespace(), {})
                backend._client = client
                emitted = []
                # SDK versions may wrap the transport error in APIConnectionError.
                with pytest.raises((httpx.ReadError, APIConnectionError)) as failure:
                    async for chunk in backend.async_send_chat_request(CONFIG, MESSAGES, []):
                        emitted.append(chunk)
                if isinstance(failure.value, APIConnectionError):
                    assert isinstance(failure.value.__cause__, httpx.ReadError)
                assert emitted == ["partial"]
                assert response_stream.closed

    asyncio.run(run())
    assert len(attempts) == 1
    backoff.assert_not_awaited()


@pytest.mark.parametrize("prefix", [[], [{"message": {"content": "partial"}}]])
def test_ollama_stream_errors_fail_without_replay(monkeypatch, backoff, prefix):
    response = Response(lines=[*prefix, {"error": "model runner stopped"}])
    session = Session(response)
    backend = ollama_backend(monkeypatch, session)

    async def run():
        emitted = []
        with pytest.raises(RuntimeError, match="model runner stopped"):
            async for chunk in backend.async_send_chat_request(CONFIG, MESSAGES, []):
                emitted.append(chunk)
        assert emitted == (["partial"] if prefix else [])

    asyncio.run(run())
    assert len(session.requests) == 1
    assert response.closed
    backoff.assert_not_awaited()


@pytest.mark.parametrize("status,error", [
    (400, {"code": "context_length_exceeded", "message": "Input is too long"}),
    (500, {"message": "Please increase the physical batch size"}),
])
def test_openai_embedding_context_retries_shrink_input(status, error):
    lengths = []

    def handler(request):
        lengths.append(len(json.loads(request.content)["input"][0]))
        if len(lengths) < 3:
            return httpx.Response(status, json={"error": error})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            async with AsyncOpenAI(api_key="test", http_client=transport, max_retries=0) as client:
                backend = OpenAiEmbedder(SimpleNamespace(), {})
                backend._client = client
                return await backend.async_embed_text(CONFIG, "x" * 10000)

    assert asyncio.run(run()) == [1.0]
    limit = const.RAGENT_EMBEDDING_TRUNCATE_MAX_CHARS
    assert lengths == [limit, limit // 2, limit // 4]


def test_openai_chat_recovers_standard_context_length_error():
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        chunk = {"id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                 "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                              headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            async with AsyncOpenAI(api_key="test", http_client=transport, max_retries=0) as client:
                backend = OpenAiLlmBackend(SimpleNamespace(), {})
                backend._client = client
                return [chunk async for chunk in backend.async_send_chat_request(
                    CONFIG, [{"role": "user", "content": "x" * 20000}], [],
                )]

    assert asyncio.run(run()) == ["ok"]
    assert len(requests) == 2
    assert len(requests[1]["messages"][0]["content"]) < len(requests[0]["messages"][0]["content"])
