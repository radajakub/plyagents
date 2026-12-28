from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from plyagents.textrl.apply.base import Apply, Shortened, changed
from plyagents.textrl.apply.compress import COUNTS, ORDER, PURPOSE, STRENGTH, SUPPORT
from plyagents.textrl.configs.components import ComponentParams
from plyagents.textrl.configs.model import ModelSpec
from plyagents.textrl.enums import ApplyPrompt
from plyagents.textrl.model.memory import MemoryWrite
from plyagents.textrl.utils.calls import Calls
from plyagents.textrl.utils.options import read_options

SYSTEM = "You keep the notes an agent has about one situation in a game, and rewrite them with new lessons. Answer with the new notes only."
# prompt=purpose and prompt=counts (mem-6c), prompt=strength (mem-10), prompt=order (mem-12): the same text about the notes as compress's, between the
# role and the answer format
SYSTEMS = {
    ApplyPrompt.PLAIN: SYSTEM,
    ApplyPrompt.PURPOSE: f"You keep the notes an agent has about one situation in a game, and rewrite them with new lessons. {PURPOSE} Answer with the new notes only.",
    ApplyPrompt.COUNTS: f"You keep the notes an agent has about one situation in a game, and rewrite them with new lessons. {PURPOSE} {COUNTS} Answer with the new notes only.",
    ApplyPrompt.STRENGTH: f"You keep the notes an agent has about one situation in a game, and rewrite them with new lessons. {PURPOSE} {STRENGTH} Answer with the new notes only.",
    ApplyPrompt.ORDER: f"You keep the notes an agent has about one situation in a game, and rewrite them with new lessons. {PURPOSE} {STRENGTH} {ORDER} Answer with the new notes only.",
    ApplyPrompt.SUPPORT: f"You keep the notes an agent has about one situation in a game, and rewrite them with new lessons. {PURPOSE} {STRENGTH} {ORDER} {SUPPORT} Answer with the new notes only.",
}
# no hint on the form of the notes (counts, rules, how to merge): the model finds its own representation within the budget (decided 2026-11-18)
PROMPT = """Rewrite these notes so that they take in the new {lessons_word}. Change about {percent}% of the notes and keep the rest as it is{limit}.

Notes:
{notes}

New {lessons_word}:
{lessons}"""
# with prompt=purpose or counts: without "take in" and without the step (tuning version 4, mem-6c), so that the two prompts differ only in the method
NEUTRAL = """Rewrite these notes with the new {lessons_word}{limit}.

Notes:
{notes}

New {lessons_word}:
{lessons}"""


@dataclass(frozen=True, eq=True)
class RewriteParams(ComponentParams):
    model: ModelSpec | None = None
    # what the system message says about the notes
    prompt: ApplyPrompt = ApplyPrompt.PLAIN

    @classmethod
    def from_string(cls, params_string: str) -> RewriteParams:
        options = read_options(params_string, {"model", "prompt"}, "rewrite")
        prompt = ApplyPrompt.from_value(options.get("prompt", cls.prompt.value))
        if prompt is None:
            raise ValueError(f"Invalid rewrite prompt {options['prompt']!r}; choose from {ApplyPrompt.values()}")
        return cls(ModelSpec.from_string(options["model"]) if "model" in options else None, prompt)


class RewriteApply(Apply):
    # the free write: an LLM rewrites the whole entry with the gradients of the key, told the step alpha as the share of the entry to change and the
    # budget B; nothing enforces the step, so the write records the realised one (changed). An empty entry with one gradient takes it unchanged, no call
    def __init__(self, model: ModelSpec, prompt: ApplyPrompt = ApplyPrompt.PLAIN) -> None:
        self.model = model
        self.prompt = prompt
        self.system = SYSTEMS[prompt]
        self.template = PROMPT if prompt is ApplyPrompt.PLAIN else NEUTRAL

    async def shorten(self, old: str, keep: int, calls: Calls, role: str, about: dict[str, Any] | None = None) -> Shortened:
        # not used: merge rewrites the entry in one call
        return Shortened(old, False)

    async def merge(
        self, key: str, old: str, parts: tuple[str, ...], alpha: float, budget: int | None, calls: Calls, role: str, steps: tuple[int, ...], writes_before: int
    ) -> MemoryWrite:
        lesson = "\n".join(parts)
        if not old and len(parts) == 1:
            new, call = parts[0], None
        else:
            prompt = self.template.format(
                lessons_word="lessons" if len(parts) > 1 else "lesson",
                percent=round(100 * alpha),
                limit=f", in at most {budget} characters" if budget is not None else "",
                notes=old or "(none yet)",
                lessons="\n".join(f"{number}. {part}" for number, part in enumerate(parts, start=1)),
            )
            answer = await calls.text(role, self.model.config, self.system, prompt, {"key": key, "steps": list(steps)})
            new, call = answer.output.strip(), answer.index
        over = budget is not None and len(new) > budget
        new = new[:budget] if over else new
        return MemoryWrite(key, old, lesson, alpha, "", new, over, steps, writes_before, budget, None, call, False, over, parts, changed(old, new))

    def describe(self) -> str:
        return (
            f"rewrite: {self.model.to_string()} rewrites the entry with the lessons, told to change about alpha of it (the realised step is recorded)"
            + {
                ApplyPrompt.PLAIN: "",
                ApplyPrompt.PURPOSE: "; told what the notes are for, not the step",
                ApplyPrompt.COUNTS: "; told what the notes are for and to count, not the step",
                ApplyPrompt.STRENGTH: "; told what the notes are for and that agreement strengthens and contradiction weakens the advice, not the step",
                ApplyPrompt.ORDER: "; told what the notes are for, that agreement strengthens and contradiction weakens the advice, and that order does not matter, not the step",
                ApplyPrompt.SUPPORT: "; told what the notes are for, that agreement strengthens and contradiction weakens the advice, that order does not matter, and that results with one move say nothing of the others, not the step",
            }[self.prompt]
        )
