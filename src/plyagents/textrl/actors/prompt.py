from __future__ import annotations

from dataclasses import dataclass

from plyagents.textrl.enums import CountsLevel, ExploreLevel, FrameLevel
from plyagents.textrl.model.counts import KeyCounts
from plyagents.textrl.model.step import Situation

# The LLM actor's own prompt (plans/plyagents-actor-prompt-modes.md): every text it adds, and when. plybench's prompt adapter builds the messages (the
# rules, the state, a context, the legal moves, the output format); the actor gives it the system prompt and the context built here.

# the frames (the system prompt): the option's frame in training, the eval frame in evaluation
FRAMES = {
    FrameLevel.ONLINE: "You play this game many times. Every game counts: win as many games as possible in total. Answer with one of the legal moves given in the message.",
    FrameLevel.TRAIN: (
        "You are learning to play this game, with many attempts. Wins while learning do not count; what counts is how well you play after learning ends. "
        "Answer with one of the legal moves given in the message."
    ),
    FrameLevel.EVAL: "Choose the move that gives the best outcome in this game. Answer with one of the legal moves given in the message.",
}
# the experience block (between the state and the legal moves): its label and its text where nothing shown says the key was visited
EXPERIENCE = "From your earlier experience in this situation:"
FIRST_TIME = "You have not been in this situation before."
# the optional lines after the experience block: explore and change in training, the number in training and evaluation
EXPLORE = {ExploreLevel.GENERIC: "Trying a move you are unsure about can teach you more than playing the one that looks best."}
CHANGE = "The game may change over time."
NUMBER = "A number drawn uniformly at random from [0, 1], if you need one: {number:.3f}."


def _times(n: int) -> str:
    return "once" if n == 1 else f"{n} times"


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def results_text(actions: list[str], counts: KeyCounts) -> str:
    # the legal actions in their order: the games each was played here by result, with the share won; "not tried" for the others
    parts = []
    for action in actions:
        visits = counts[action].visits if action in counts else 0
        if not visits:
            parts.append(f"{action} — not tried")
            continue
        results = counts[action].results
        wins, losses, draws = results.get("win", 0), results.get("loss", 0), results.get("draw", 0)
        draw = f", {_count(draws, 'draw', 'draws')}" if draws else ""
        parts.append(f"{action} — {_times(visits)}, {_count(wins, 'win', 'wins')}, {_count(losses, 'loss', 'losses')}{draw} ({wins / visits:.2f} won)")
    return "; ".join(parts) + "."


def values_text(actions: list[str], values: dict[str, tuple[float, int]]) -> str:
    # the critic's estimate of each legal action, on the outcome scale (-1 a loss, +1 a win), with the number of updates; "not tried" for the others
    parts = [f"{action} {values[action][0]:+.2f} ({_times(values[action][1])})" if action in values else f"{action} not tried" for action in actions]
    return f"Estimated value of each move here (from -1 to +1, higher is better): {', '.join(parts)}."


@dataclass(frozen=True)
class BuiltPrompt:
    # one move's prompt: the system prompt, the experience block and the optional lines by name (None where a line is not shown)
    system: str
    experience: str | None
    lines: dict[str, str | None]

    @property
    def guidance(self) -> str | None:
        # the lines shown, in order; never part of the memory
        return "\n".join(line for line in self.lines.values() if line) or None

    @property
    def context(self) -> str | None:
        # what plybench's adapter puts between the state and the legal moves
        return "\n\n".join(part for part in (self.experience, self.guidance) if part) or None


@dataclass
class ActorPrompt:
    # the options of the actor's prompt (the actor's spec) and the hooks a script sets that are not options of the spec (their text would need quoting
    # there; sample_actor.py, the actor checks): a free instruction line in training, a system prompt in place of the frame's, the results label
    frame: FrameLevel = FrameLevel.TRAIN
    explore: ExploreLevel = ExploreLevel.OFF
    counts: CountsLevel = CountsLevel.OFF
    values: bool = False
    change: bool = False
    number: bool = False
    instruction: str | None = None
    system: str | None = None
    results_label: str = "Results"

    def system_prompt(self, training: bool) -> str:
        return self.system if self.system is not None else FRAMES[self.frame if training else FrameLevel.EVAL]

    def experience(self, situation: Situation, entry: str) -> str | None:
        # the experience of the key as one block: the critic's values, the results, then the notes (the entry read from the memory, "" for none); in
        # training and evaluation alike (the knowledge that carries from learning to execution). Only what is shown decides: the counts and values not
        # shown never reach the prompt. "Not been here" where the values or results shown are empty and there are no notes; an empty entry alone says
        # nothing (a key can be visited without a note), so with only the memory on and no entry there is no block
        results = self.counts is CountsLevel.RESULTS
        lines = [values_text(situation.actions, situation.values)] if self.values else []
        lines += [f"{self.results_label}: {results_text(situation.actions, situation.counts)}"] if results else []
        lines += [entry] if entry else []
        visited = (results and any(counts.visits for counts in situation.counts.values())) or (self.values and situation.values) or entry
        if (self.values or results) and not visited:
            return f"{EXPERIENCE}\n{FIRST_TIME}"
        return f"{EXPERIENCE}\n" + "\n".join(lines) if lines else None

    def lines(self, situation: Situation, number: float | None) -> dict[str, str | None]:
        # each line after the experience block, None where it is not shown: explore and change in training only, the random number (drawn by the actor,
        # None when off) in training and evaluation (a stochastic policy needs it when executed); the free instruction (training only) only when set
        parts = {
            "explore": EXPLORE[self.explore] if situation.training and self.explore is not ExploreLevel.OFF else None,
            "change": CHANGE if situation.training and self.change else None,
            "number": NUMBER.format(number=number) if number is not None else None,
        }
        return parts | ({"instruction": self.instruction if situation.training else None} if self.instruction is not None else {})

    def build(self, situation: Situation, entry: str, number: float | None) -> BuiltPrompt:
        return BuiltPrompt(self.system_prompt(situation.training), self.experience(situation, entry), self.lines(situation, number))

    def describe(self) -> str:
        # the frame and the options switched on
        shown = [f"{name} {value}" for name, value in (("explore", self.explore.value), ("counts", self.counts.value)) if value != "off"]
        shown += [name for name in ("values", "change", "number") if getattr(self, name)]
        return f"frame {self.frame.value}" + (f", {', '.join(shown)}" if shown else "")

    def shows_anything(self) -> bool:
        # whether any option adds to the user message (the experience block or a line), apart from the notes
        return self.explore is not ExploreLevel.OFF or self.counts is not CountsLevel.OFF or self.values or self.change or self.number
