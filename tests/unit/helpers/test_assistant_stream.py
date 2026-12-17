import asyncio

import pytest

from custom_components.ha_ragent.src.homeassistant.helpers.assistant_stream import AssistantStream


TOOL_CALL = {"function": {"name": "HassTurnOn", "arguments": {"name": "light.desk"}}}
FENCED_TEXT = '```homeassistant\n{"tool":"HassTurnOn","arguments":{"name":"light.desk"}}\n```'


async def collect(chunks, *, omit_links=False, device_names=None):
    async def source():
        for chunk in chunks:
            yield chunk

    stream = AssistantStream(source(), omit_links=omit_links, device_names=device_names)
    deltas = [delta async for delta in stream.async_deltas()]
    assert stream.content == "".join(delta["content"] for delta in deltas)
    assert stream.tool_calls == [chunk for chunk in chunks if not isinstance(chunk, str)]
    return stream.response, deltas


@pytest.mark.parametrize("omit_links", [True, False])
def test_spoken_ids_use_known_names_across_chunk_boundaries(omit_links):
    text = "Desk (light.desk), light.desk_2, 20.5."
    raw, deltas = asyncio.run(collect(
        [*text, TOOL_CALL], omit_links=omit_links, device_names={"light.desk": "Desk lamp"},
    ))
    assert raw == text
    assert "".join(delta["content"] for delta in deltas) == "Desk (Desk lamp), light.desk_2, 20.5."


def test_structured_tool_call_is_collected_without_becoming_speech():
    response, deltas = asyncio.run(collect([
        "  Please wait.\n", TOOL_CALL, "\nDone.  ",
    ]))

    assert response == "  Please wait.\n\nDone.  "
    assert "".join(delta["content"] for delta in deltas) == "Please wait.\n\nDone."
    assert deltas[0]["role"] == "assistant"
    assert all(set(delta) == {"content"} for delta in deltas[1:])
    assert all("tool_calls" not in delta for delta in deltas)


@pytest.mark.parametrize("chunks,expected", [
    (["The light", " is on."], "The light is on."),
    (list("  A word at a time.  "), "A word at a time."),
    ([TOOL_CALL], ""),
    ([TOOL_CALL, TOOL_CALL, "Done."], "Done."),
    (["  \n", " \t"], ""),
    (["Use `", "name", "`"], "Use `name`"),
    (["```json\n", '{"name":"light.desk"}', "\n```"], '```json\n{"name":"light.desk"}\n```'),
    (list(FENCED_TEXT), FENCED_TEXT),
])
def test_stream_keeps_speech_and_ordinary_markdown(chunks, expected):
    response, deltas = asyncio.run(collect(chunks))

    assert response == "".join(chunk for chunk in chunks if isinstance(chunk, str))
    assert "".join(delta["content"] for delta in deltas) == expected


def test_first_delta_arrives_before_generation_finishes():
    async def check():
        closed = False

        async def source():
            nonlocal closed
            try:
                yield "The light"
                yield " is on."
            finally:
                closed = True

        stream = AssistantStream(source())
        deltas = stream.async_deltas()
        assert await anext(deltas) == {"role": "assistant", "content": "The light"}
        assert stream.response == "The light"
        assert not closed
        await deltas.aclose()
        assert closed

    asyncio.run(check())


def test_stream_failure_propagates_without_exposing_tool_arguments():
    async def check():
        async def source():
            yield TOOL_CALL
            raise ConnectionError("stream lost")

        stream = AssistantStream(source())
        deltas = []
        with pytest.raises(ConnectionError, match="stream lost"):
            async for delta in stream.async_deltas():
                deltas.append(delta)
        assert deltas == []
        assert stream.response == ""
        assert stream.tool_calls == [TOOL_CALL]

    asyncio.run(check())


WEB_REPLY = "32GB: €125.50 from [Retailer](https://shop.example/32gb). https://shop.example/64gb"


@pytest.mark.parametrize("split", range(len(WEB_REPLY) + 1))
def test_web_links_never_reach_streamed_speech_even_when_split_across_chunks(split):
    response, deltas = asyncio.run(collect([WEB_REPLY[:split], WEB_REPLY[split:]], omit_links=True))

    assert response == WEB_REPLY
    assert "".join(delta["content"] for delta in deltas) == "32GB: €125.50 from Retailer."
    assert all("shop.example" not in delta["content"] for delta in deltas)
    assert deltas[0]["role"] == "assistant"


@pytest.mark.parametrize("text,expected", [
    ("32GB: €125.50; 64GB: €240.00.", "32GB: €125.50; 64GB: €240.00."),
    ("[Retailer](https://shop.example/ram(32))", "Retailer"),
    ("[https://shop.example](https://shop.example)", ""),
    ("[shop.example](https://shop.example)", ""),
    ("<https://shop.example/ram>", ""),
    ("www.shop.example/ram", ""),
    ("[Retailer](https://shop.example/ram", "Retailer"),
    ("Use [32GB] with DDR5.", "Use [32GB] with DDR5."),
    ("32GB: €125.50\nhttps://shop.example/32gb\n64GB: €240.00", "32GB: €125.50\n\n64GB: €240.00"),
])
def test_link_filter_handles_character_streams_without_changing_prices_or_tool_data(text, expected):
    response, deltas = asyncio.run(collect(list(text), omit_links=True))

    assert response == text
    assert "".join(delta["content"] for delta in deltas) == expected


def test_links_are_preserved_when_omission_is_disabled():
    _, deltas = asyncio.run(collect(list(WEB_REPLY)))

    assert "".join(delta["content"] for delta in deltas) == WEB_REPLY


def test_web_speech_starts_before_generation_finishes():
    async def check():
        async def source():
            yield "32GB: €125.50 "
            raise AssertionError("Speech waited for the entire answer")

        stream = AssistantStream(source(), omit_links=True)
        deltas = stream.async_deltas()
        assert await anext(deltas) == {"role": "assistant", "content": "32GB: €125.50"}
        await deltas.aclose()

    asyncio.run(check())
