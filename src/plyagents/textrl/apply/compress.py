from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from plyagents.textrl.apply.base import Apply, Shortened
from plyagents.textrl.configs.components import ComponentParams
from plyagents.textrl.configs.model import ModelSpec
from plyagents.textrl.enums import ApplyPrompt, ReduceType
from plyagents.textrl.model.memory import MemoryWrite
from plyagents.textrl.utils.calls import Calls
from plyagents.textrl.utils.options import read_options

# no hint on how to shorten or combine (keep every point, counts, no merging): the model finds its own form within the share (decided 2026-11-18)
SYSTEM = "You shorten the notes an agent keeps about one situation in a game. Answer with the shortened notes only."
# prompt=purpose (mem-6c, Jakub 2026-12-05): what the notes are and what they are for, and to keep what helps; still no rule on how to shorten
PURPOSE = (
    "The notes are lessons the agent wrote after games in which it was in this situation, one lesson per game. The agent reads the notes before it"
    " chooses its move in this situation, to play better than in the earlier games. Keep what will help the agent choose its move."
)
# prompt=counts (the mem-6c ablation, Jakub 2026-12-05): the purpose and an explicit method, to see whether the model keeps the statistics when told how
COUNTS = "For each move the lessons name, keep how many lessons recommended it and how many warned against it, and update these numbers with every new lesson."
# prompt=strength (mem-10, Jakub 2026-12-08): the purpose and what an update means, with no method and no form: repeated agreement strengthens the advice,
# contradiction weakens it; how the strength is kept is left to the model
STRENGTH = (
    "Each new lesson is evidence from one more game: a lesson that agrees with the notes should make that advice stronger, and one that contradicts"
    " them should make it weaker, not replace it. Keep how strongly each piece of advice is supported, so that the agent can tell well-supported advice"
    " from a one-off lesson."
)
# prompt=order (mem-12, Jakub 2026-12-09): strength and that the order of the games carries no evidence, against the recency wording of mem-10 and
# mem-11 ("though 9 recent games now contradict this"); a meaning, still no method or form
ORDER = "The order of the games does not matter: a recent lesson is no stronger evidence than an earlier one."
# prompt=support (mem-18, Jakub 2026-12-28): the order prompt and what the strength of advice means for moves not yet played, with no method or form
SUPPORT = (
    "Advice is only as strong as the evidence behind it: results with one move say nothing about the moves not yet played, so the notes should not"
    " present a move as the best one before the others are known."
)
SYSTEMS = {
    ApplyPrompt.PLAIN: SYSTEM,
    ApplyPrompt.PURPOSE: f"You shorten the notes an agent keeps about one situation in a game. {PURPOSE} Answer with the shortened notes only.",
    ApplyPrompt.COUNTS: f"You shorten the notes an agent keeps about one situation in a game. {PURPOSE} {COUNTS} Answer with the shortened notes only.",
    ApplyPrompt.STRENGTH: f"You shorten the notes an agent keeps about one situation in a game. {PURPOSE} {STRENGTH} Answer with the shortened notes only.",
    ApplyPrompt.ORDER: f"You shorten the notes an agent keeps about one situation in a game. {PURPOSE} {STRENGTH} {ORDER} Answer with the shortened notes only.",
    ApplyPrompt.SUPPORT: f"You shorten the notes an agent keeps about one situation in a game. {PURPOSE} {STRENGTH} {ORDER} {SUPPORT} Answer with the shortened notes only.",
}
PROMPT = """Shorten these notes to at most {keep} characters.

Notes:
{notes}"""
# reduce=mean: the lessons of one key in a batch combined into one, with the old entry shortened in the same call when it must be
SYSTEM_REDUCE = "You keep the notes an agent has about one situation in a game, and combine new lessons about it into one."
COMBINE = """Combine these {count} lessons about the same situation into one text{limit}. Answer with the combined text only.

Lessons:
{lessons}"""
COMBINE_AND_SHORTEN = """First shorten the notes to at most {keep} characters. Then combine the {count} new lessons about the same situation into one text{limit}.

Notes:
{notes}

New lessons:
{lessons}"""


class _Combined(BaseModel):
    kept: str
    combined: str


@dataclass(frozen=True, eq=True)
class CompressParams(ComponentParams):
    model: ModelSpec | None = None
    # what a write makes of several gradients of a key: join them (their sum), or combine them into their mean in one call
    reduce: ReduceType = ReduceType.JOIN
    # what the system message of the shortening call says about the notes (reduce=mean keeps its own prompts, so only plain goes with it)
    prompt: ApplyPrompt = ApplyPrompt.PLAIN

    @classmethod
    def from_string(cls, params_string: str) -> CompressParams:
        options = read_options(params_string, {"model", "reduce", "prompt"}, "compress")
        reduce = ReduceType.from_value(options.get("reduce", cls.reduce.value))
        if reduce is None:
            raise ValueError(f"Invalid compress reduce {options['reduce']!r}; choose from {ReduceType.values()}")
        prompt = ApplyPrompt.from_value(options.get("prompt", cls.prompt.value))
        if prompt is None:
            raise ValueError(f"Invalid compress prompt {options['prompt']!r}; choose from {ApplyPrompt.values()}")
        if reduce is ReduceType.MEAN and prompt is not ApplyPrompt.PLAIN:
            raise ValueError(f"compress prompt={prompt.value} is not written for reduce=mean: {params_string!r}")
        return cls(ModelSpec.from_string(options["model"]) if "model" in options else None, reduce, prompt)


def _numbered(parts: tuple[str, ...]) -> str:
    return "\n".join(f"{number}. {part}" for number, part in enumerate(parts, start=1))


class CompressApply(Apply):
    # an LLM shortens the old entry to its share, every point in proportion (one call); an answer over the share is cut. With reduce=mean the
    # gradients of a key are combined in that same call (one call when the entry needs shortening, else one call to combine)
    def __init__(self, model: ModelSpec, reduce: ReduceType = ReduceType.JOIN, prompt: ApplyPrompt = ApplyPrompt.PLAIN) -> None:
        self.model = model
        self.reduce_type = reduce
        self.prompt = prompt
        self.system = SYSTEMS[prompt]

    async def shorten(self, old: str, keep: int, calls: Calls, role: str, about: dict[str, Any] | None = None) -> Shortened:
        if len(old) <= keep:
            return Shortened(old, False)
        if keep == 0:
            return Shortened("", False)
        answer = await calls.text(role, self.model.config, self.system, PROMPT.format(keep=keep, notes=old), about)
        text = answer.output.strip()
        return Shortened(text[:keep], len(text) > keep, answer.index)

    async def reduce(self, parts: tuple[str, ...], share: int | None, calls: Calls, role: str, about: dict[str, Any]) -> tuple[str, int | None]:
        if self.reduce_type is ReduceType.JOIN:
            return await super().reduce(parts, share, calls, role, about)
        limit = f" of at most {share} characters" if share is not None else ""
        answer = await calls.text(role, self.model.config, SYSTEM_REDUCE, COMBINE.format(count=len(parts), limit=limit, lessons=_numbered(parts)), about)
        return answer.output.strip(), answer.index

    async def merge(
        self, key: str, old: str, parts: tuple[str, ...], alpha: float, budget: int | None, calls: Calls, role: str, steps: tuple[int, ...], writes_before: int
    ) -> MemoryWrite:
        keep = int((1 - alpha) * budget) if budget is not None else None
        # one call for both only when there are gradients to combine and the entry must be shortened by an LLM; otherwise as every Apply
        if self.reduce_type is ReduceType.JOIN or len(parts) == 1 or keep is None or keep == 0 or len(old) <= keep:
            return await super().merge(key, old, parts, alpha, budget, calls, role, steps, writes_before)
        share = budget - keep if budget is not None else None
        prompt = COMBINE_AND_SHORTEN.format(keep=keep, count=len(parts), limit=f" of at most {share} characters" if share is not None else "", notes=old, lessons=_numbered(parts))
        about = {"key": key, "steps": list(steps)}
        answer = await calls.structured(role, self.model.config, SYSTEM_REDUCE, prompt, _Combined, about)
        kept = answer.output.kept.strip()
        shortened = Shortened(kept[:keep], len(kept) > keep, answer.index)
        return self.assemble(key, old, parts, alpha, budget, keep, shortened, answer.output.combined.strip(), steps, writes_before)

    def describe(self) -> str:
        reduce = "; the lessons of a key are combined into their mean" if self.reduce_type is ReduceType.MEAN else ""
        reduce += {
            ApplyPrompt.PLAIN: "",
            ApplyPrompt.PURPOSE: "; told what the notes are for",
            ApplyPrompt.COUNTS: "; told what the notes are for and to count",
            ApplyPrompt.STRENGTH: "; told what the notes are for and that agreement strengthens and contradiction weakens the advice",
            ApplyPrompt.ORDER: "; told what the notes are for, that agreement strengthens and contradiction weakens the advice, and that order does not matter",
            ApplyPrompt.SUPPORT: "; told what the notes are for, that agreement strengthens and contradiction weakens the advice, that order does not matter, and that results with one move say nothing of the others",
        }[self.prompt]
        return f"compress: {self.model.to_string()} shortens the entry to (1 - alpha) B characters, then the lesson is appended{reduce}"
