from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from plybench.common.enums import GameResults
from plybench.utils.enums import ExtendedEnum
from plyllm import LLMMessage


@dataclass(frozen=True)
class Turn:
    # one move: what the model was shown and what it answered, and its reasoning when the run keeps it ("" otherwise)
    user: str
    assistant: str
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"user": self.user, "assistant": self.assistant, **({"reasoning": self.reasoning} if self.reasoning else {})}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Turn:
        return cls(data["user"], data["assistant"], data.get("reasoning", ""))


@dataclass(frozen=True)
class Game:
    # the moves of one game and what the model is told when it is over (its result), shown in front of the next game's first move
    turns: tuple[Turn, ...]
    ending: str

    def to_dict(self) -> dict[str, Any]:
        return {"turns": [turn.to_dict() for turn in self.turns], "ending": self.ending}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Game:
        return cls(tuple(Turn.from_dict(turn) for turn in data["turns"]), data["ending"])


@dataclass(frozen=True)
class Unit:
    # a request and its answer as the conversation holds them; before is the ending of the game that came before, in front of the request. The answer is None for the
    # request to answer now
    before: str
    user: str
    assistant: str | None
    reasoning: str = ""

    def text(self) -> str:
        return "".join((self.before, self.user, self.reasoning, self.assistant or ""))


def units(games: Sequence[Game], current: Sequence[Turn], observation: str) -> list[Unit]:
    # the whole buffer, oldest first: the games of the run, the moves of this game so far, and the observation to answer now
    out: list[Unit] = []
    before = ""
    for game in games:
        for turn in game.turns:
            out.append(Unit(before, turn.user, turn.assistant, turn.reasoning))
            before = ""
        before = game.ending
    for turn in current:
        out.append(Unit(before, turn.user, turn.assistant, turn.reasoning))
        before = ""
    out.append(Unit(before, observation, None))
    return out


def estimate(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token)


# the refusal of a prompt that is too long, as the vLLM server words it: the context, the answer asked for and the prompt's size in the server's tokens
_OVERFLOW = re.compile(r"maximum context length is (\d+) tokens\. However, you requested (\d+) output tokens and your prompt contains at least (\d+) input tokens")


def overflow(message: str) -> tuple[int, int] | None:
    # (the largest prompt the server accepts, the real size of the prompt in tokens) from such a refusal; None for any other error
    match = _OVERFLOW.search(message)
    if match is None:
        return None
    context, output, real = (int(group) for group in match.groups())
    return context - output, real


def shrunk(limit: int, estimated: int, accepted: int, real: int) -> int:
    # the limit that makes the estimate of the prompt fit what the server accepts: the estimate scaled by its real size, and always below the limit that was refused
    return min(limit - 1, accepted * estimated // real)


class Cut(ExtendedEnum):
    # how the start of the history is cut when the prompt would exceed the limit
    # at every move, only as much as overflows: the newest moves that fit
    FIT = "fit"
    # at an overflow, the oldest half of the history; the next cut comes when the prompt overflows again
    HALF = "half"
    # always the last N moves, whatever the limit allows (the limit only stops a window that does not fit)
    WINDOW = "window"


def start_of(buffer: Sequence[Unit], fixed: str, limit: int, chars_per_token: float, cut: Cut = Cut.FIT, window: int | None = None, tell: bool = True) -> int:
    # the index of the first unit the prompt shows (0: nothing is cut). It depends only on the buffer, the limit and the policy, so a replayed game, and an evaluation game that
    # goes on from a checkpoint, land on the cut the conversation had. The last unit (the observation to answer) is never cut; if it does not fit, the limit is too small for the
    # game and the run stops. With a cut comes the notice to the model, counted in the limit
    costs = [estimate(unit.text(), chars_per_token) for unit in buffer]
    # a unit as the last of a prompt is only its request: its answer comes after
    requests = [estimate(unit.before + unit.user, chars_per_token) for unit in buffer]
    base = estimate(fixed, chars_per_token)

    def fits(start: int, end: int) -> bool:
        # the prompt of the move at unit end - 1 that shows the units from start
        extra = estimate(f"\n\n{notice(start, end - 1)}", chars_per_token) if tell and start > 0 else 0
        return base + extra + sum(costs[start : end - 1]) + requests[end - 1] <= limit

    def too_small(end: int) -> ValueError:
        return ValueError(
            f"The prompt does not fit in limit={limit} tokens: the instructions, the notice of a cut and the observation to answer take about {base + requests[end - 1]}"
        )

    end = len(buffer)
    match cut:
        case Cut.FIT:
            for start in range(end):
                if fits(start, end):
                    return start
            raise too_small(end)
        case Cut.WINDOW:
            if window is None or window < 1:
                raise ValueError("cut=window needs window=N, at least 1")
            start = max(0, end - 1 - window)
            if not fits(start, end):
                raise ValueError(f"The last {window} moves do not fit in limit={limit} tokens")
            return start
        case Cut.HALF:
            start = 0
            for now in range(1, end + 1):
                while not fits(start, now):
                    history = now - 1 - start
                    if history <= 0:
                        raise too_small(now)
                    start += (history + 1) // 2
            return start


class System(ExtendedEnum):
    # the system prompt: llm, the game's own (plybench's LLM player, as learn-6 ran); online and eval, the TextRL actor's frame of that name (textrl/actors/prompt.py
    # FRAMES), so a comparison with the TextRL actor differs in the memory and not in the system prompt
    LLM = "llm"
    ONLINE = "online"
    EVAL = "eval"


def ending(result: GameResults) -> str:
    # what the model is told when a game is over, in front of the next game's first move: its result as plybench names it (a failed move is "my fail")
    return f"Result of your previous game: {result.name.lower().replace('_', ' ')}."


# what the model is told about the conversation, in the instructions: what it holds and that its start is cut when it is too long
FRAME = (
    "You play this game many times in a row. This conversation holds your earlier games: each request is followed by your answer, and before each new game you are told the "
    "result of the game before it. If the conversation grows beyond its limit, its oldest part is cut and you are told how much."
)


def notice(dropped: int, earlier: int) -> str:
    # what the model is told when the start of the conversation was cut: how much of it is gone and how much it still sees
    return (
        f"Note: the conversation was cut at its start to fit its limit. Your first {dropped} of {earlier} earlier moves are not shown; "
        f"the {earlier - dropped} most recent ones follow."
    )


def with_reasoning(reasoning: str, answer: str) -> str:
    # the reasoning of an answer as text in front of it, for a history that keeps it in the message and not in the client's reasoning field
    return f"Reasoning:\n{reasoning}\n\n{answer.strip()}"


def messages(kept: Sequence[Unit], instructions: str, cut: str, reasoning_text: bool = False) -> list[LLMMessage]:
    # the units as chat messages; the instructions and the notice of a cut in front of the first request, so they stay whatever was cut, and every ending in front of its next
    # game's first move
    out: list[LLMMessage] = []
    for index, unit in enumerate(kept):
        parts = (instructions, cut) if index == 0 else ()
        out.append(LLMMessage.user("\n\n".join(part for part in (*parts, unit.before, unit.user) if part)))
        if unit.assistant is not None:
            if unit.reasoning and reasoning_text:
                out.append(LLMMessage.assistant(with_reasoning(unit.reasoning, unit.assistant)))
            else:
                out.append(LLMMessage.assistant(unit.assistant, (), {"reasoning": unit.reasoning} if unit.reasoning else None))
    return out
