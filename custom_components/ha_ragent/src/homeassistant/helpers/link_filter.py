"""Remove links from streamed speech without changing tool-call data."""

import re


_DIRECT_LINK = re.compile(r"[<(]?(?:https?://|www\.)[^\s<>]*>?", re.IGNORECASE)
_DOMAIN_LABEL = re.compile(r"(?:[\w-]+\.)+[a-z]{2,63}(?:[/:?#][^\s]*)?", re.IGNORECASE)


class LinkFilter:
    def __init__(self) -> None:
        self._pending = ""

    @staticmethod
    def _plain(text: str) -> str:
        return _DIRECT_LINK.sub("", text)

    @classmethod
    def _label(cls, text: str) -> str:
        if _DIRECT_LINK.search(text) or _DOMAIN_LABEL.fullmatch(text.strip()):
            return ""
        return text

    def feed(self, text: str, *, final: bool = False) -> str:
        """Hold incomplete words and Markdown links until they can be filtered."""
        self._pending += text
        visible: list[str] = []
        while self._pending:
            whitespace = re.match(r"\s+", self._pending)
            if whitespace:
                visible.append(whitespace.group())
                self._pending = self._pending[whitespace.end():]
                continue

            boundary = re.search(r"\s", self._pending)
            word_end = boundary.start() if boundary else len(self._pending)
            bracket = self._pending.find("[")
            direct_link = _DIRECT_LINK.search(self._pending[:word_end])
            if 0 <= bracket < word_end and not (direct_link and direct_link.start() < bracket):
                if bracket:
                    visible.append(self._plain(self._pending[:bracket]))
                    self._pending = self._pending[bracket:]
                    continue

                close_label = self._pending.find("]")
                if close_label == -1 or close_label + 1 == len(self._pending):
                    if final:
                        visible.append(self._plain(self._pending))
                        self._pending = ""
                    break
                if self._pending[close_label + 1] != "(":
                    visible.append(self._plain(self._pending[:close_label + 1]))
                    self._pending = self._pending[close_label + 1:]
                    continue

                depth = 1
                end = close_label + 2
                while end < len(self._pending) and depth:
                    if self._pending[end] == "(":
                        depth += 1
                    elif self._pending[end] == ")":
                        depth -= 1
                    end += 1
                if depth and not final:
                    break
                visible.append(self._label(self._pending[1:close_label]))
                self._pending = self._pending[end:]
                continue

            if boundary is None and not final:
                break
            visible.append(self._plain(self._pending[:word_end]))
            self._pending = self._pending[word_end:]
        return "".join(visible)
