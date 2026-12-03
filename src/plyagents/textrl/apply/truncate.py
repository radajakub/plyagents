from __future__ import annotations

from typing import Any

from plyagents.textrl.apply.base import Apply, Shortened
from plyagents.textrl.utils.calls import Calls


class TruncateApply(Apply):
    # no LLM: keeps the last `keep` characters of the old entry, the most recent lessons, cut wherever that falls
    async def shorten(self, old: str, keep: int, calls: Calls, role: str, about: dict[str, Any] | None = None) -> Shortened:
        # cutting the old entry is the operation itself, not a failure, so it is not flagged; an entry that fits its share is kept whole (a slice from
        # len(old) - keep, negative then, would keep only its last keep - len(old) characters)
        return Shortened(old if len(old) <= keep else old[len(old) - keep :], False)

    def describe(self) -> str:
        return "truncate: keeps the most recent (1 - alpha) B characters of the entry, then appends the lesson (no LLM)"
