from __future__ import annotations

import re
from collections.abc import AsyncGenerator
from contextlib import aclosing

from custom_components.ha_ragent.src.homeassistant.helpers.link_filter import LinkFilter
from custom_components.ha_ragent.src.models.chat.chat_message import ChatStreamChunk, ChatToolCall


class AssistantStream:
    def __init__(
        self, stream: AsyncGenerator[ChatStreamChunk, None], *, omit_links: bool = False,
        device_names: dict[str, str] | None = None,
    ) -> None:
        self._stream = stream
        self._chunks: list[str] = []
        self._content_chunks: list[str] = []
        self.tool_calls: list[ChatToolCall] = []
        self._link_filter = LinkFilter() if omit_links else None
        self._device_names = device_names or {}
        self._pending_word = ""

    def _display_names(self, text: str, *, final: bool = False) -> str:
        """Replace only known entity IDs in speech, including split tokens."""
        if not self._device_names:
            return text
        text = self._pending_word + text
        self._pending_word = ""
        if not final and (tail := re.search(r"(?<![\w.])[\w.]+\Z", text)):
            self._pending_word = tail.group()
            text = text[:tail.start()]
        return re.sub(
            r"\b\w+\.\w+\b",
            lambda match: self._device_names.get(match.group().casefold(), match.group()),
            text,
        )

    @property
    def response(self) -> str:
        """Return the original assistant text."""
        return "".join(self._chunks)

    @property
    def content(self) -> str:
        """Return exactly the text delivered to Home Assistant."""
        return "".join(self._content_chunks)

    async def async_deltas(self) -> AsyncGenerator[dict[str, str], None]:
        """Yield text-only HA deltas; tool execution stays with RAGent."""
        started = False
        whitespace = ""
        async with aclosing(self._stream):
            async for chunk in self._stream:
                if not isinstance(chunk, str):
                    self.tool_calls.append(chunk)
                    continue
                self._chunks.append(chunk)
                visible = self._link_filter.feed(chunk) if self._link_filter is not None else chunk
                text = whitespace + self._display_names(visible)
                if not started:
                    text = text.lstrip()
                content = text.rstrip()
                whitespace = text[len(content):]
                if content:
                    self._content_chunks.append(content)
                    delta = {"content": content}
                    if not started:
                        delta["role"] = "assistant"
                        started = True
                    yield delta

        tail = self._link_filter.feed("", final=True) if self._link_filter is not None else ""
        tail = self._display_names(tail, final=True)
        if tail:
            content = (whitespace + tail).rstrip()
            if not started:
                content = content.lstrip()
            if content:
                self._content_chunks.append(content)
                delta = {"content": content}
                if not started:
                    delta["role"] = "assistant"
                yield delta
