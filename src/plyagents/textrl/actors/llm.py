from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from plybench.common.enums import ObservationType, OutputStrategies
from plybench.common.paths import BasePathBuilder
from plybench.core.game import TurnBasedGame
from plybench.core.output_strategy import OutputStrategy
from plybench.core.prompt_adapter import PromptAdapter
from plybench.player.llm_player import LLMPlayer
from plybench.player.player import PlayerOutput
from plybench.utils.seed import SEED_LIMIT, derive_seed
from plybench.utils.text import to_bool
from plyllm import LLM

from plyagents.textrl.actors.base import Actor
from plyagents.textrl.actors.prompt import EXPERIENCE, ActorPrompt
from plyagents.textrl.apply.base import Apply
from plyagents.textrl.apply.build import APPLIES
from plyagents.textrl.backward.base import Backward
from plyagents.textrl.backward.build import BACKWARDS
from plyagents.textrl.block import MemoryBlock
from plyagents.textrl.configs.components import ComponentConfig, ComponentParams
from plyagents.textrl.configs.model import ModelSpec
from plyagents.textrl.enums import ApplyType, BackwardType, CountsLevel, ExploreLevel, FrameLevel, SchedulerType
from plyagents.textrl.model.assessment import Assessment
from plyagents.textrl.model.feedback import StepFeedback
from plyagents.textrl.model.flow import Tape
from plyagents.textrl.model.memory import MemoryUpdate
from plyagents.textrl.model.step import Situation, TextRLStep
from plyagents.textrl.schedulers.base import Scheduler
from plyagents.textrl.schedulers.build import SCHEDULERS
from plyagents.textrl.selectors.base import Selector
from plyagents.textrl.utils.calls import Calls
from plyagents.textrl.utils.options import read_options


@dataclass(frozen=True, eq=True)
class LLMActorParams(ComponentParams):
    model: ModelSpec | None = None
    # what the LLM is shown, independent of the key
    observation: ObservationType = ObservationType.ACTIONS
    strategy: OutputStrategies = OutputStrategies.TEXT
    # off: reads and writes nothing, the prior
    memory: bool = True
    # the entry budget B in characters; None: lessons are only appended
    budget: int | None = None
    scheduler: ComponentConfig[SchedulerType] = SCHEDULERS.config("constant[beta=0.25]")
    apply: ComponentConfig[ApplyType] = APPLIES.default(ApplyType.TRUNCATE)
    # the explore line in training
    explore: ExploreLevel = ExploreLevel.OFF
    # the reference counts at the key by result, in the experience block
    counts: CountsLevel = CountsLevel.OFF
    # the backward pass: turns the lessons of the loss into the text written to the memory
    backward: ComponentConfig[BackwardType] = BACKWARDS.default(BackwardType.IDENTITY)
    # the frame of the prompt in training (the system prompt); the critic's action values in the experience block, in training a line that the game
    # may change, and in training and evaluation a uniform random number (from the move's seed)
    frame: FrameLevel = FrameLevel.TRAIN
    values: bool = False
    change: bool = False
    number: bool = False

    @classmethod
    def from_string(cls, params_string: str) -> LLMActorParams:
        names = {"model", "observation", "strategy", "memory", "budget", "scheduler", "apply", "explore", "counts", "backward", "frame", "values", "change", "number"}
        options = read_options(params_string, names, "llm actor")
        observation = ObservationType.from_value(options.get("observation", cls.observation.value))
        strategy = OutputStrategies.from_value(options.get("strategy", cls.strategy.value))
        if observation is None or strategy is None:
            raise ValueError(f"Invalid observation or strategy in llm actor params {params_string!r}")
        explore = ExploreLevel.from_value(options.get("explore", cls.explore.value))
        counts = CountsLevel.from_value(options.get("counts", cls.counts.value))
        if explore is None or counts is None:
            raise ValueError(f"Invalid explore or counts in llm actor params {params_string!r}; choose from {ExploreLevel.values()} and {CountsLevel.values()}")
        frame = FrameLevel.from_value(options.get("frame", cls.frame.value))
        if frame is None:
            raise ValueError(f"Invalid frame in llm actor params {params_string!r}; choose from {FrameLevel.values()}")
        lines = {name: to_bool(options.get(name, False)) for name in ("values", "change", "number")}
        return cls(
            ModelSpec.from_string(options["model"]) if "model" in options else None,
            observation,
            strategy,
            to_bool(options.get("memory", True)),
            int(options["budget"]) if "budget" in options else None,
            SCHEDULERS.config(options["scheduler"]) if "scheduler" in options else cls.scheduler,
            APPLIES.config(options["apply"]) if "apply" in options else cls.apply,
            explore,
            counts,
            BACKWARDS.config(options["backward"]) if "backward" in options else cls.backward,
            frame,
            lines["values"],
            lines["change"],
            lines["number"],
        )


class LLMActor(MemoryBlock, Actor[MemoryUpdate]):
    # the TextRL actor: the llm player's move with the memory entry of the key as context (the forward pass); learns its lessons as a MemoryBlock. With
    # memory off it is the prior: it reads and writes nothing
    kind = "actor"
    backward_role = "backward"
    apply_role = "apply"

    def __init__(
        self,
        llm: LLM,
        model: ModelSpec,
        observation: ObservationType,
        output_strategy: OutputStrategy,
        memory: bool,
        budget: int | None,
        scheduler: Scheduler,
        apply: Apply,
        explore: ExploreLevel = ExploreLevel.OFF,
        counts: CountsLevel = CountsLevel.OFF,
        backward: Backward | None = None,
        frame: FrameLevel = FrameLevel.TRAIN,
        values: bool = False,
        change: bool = False,
        number: bool = False,
    ) -> None:
        super().__init__(budget, scheduler, apply, backward)
        self.llm = llm
        self.model = model
        self.observation = observation
        self.output_strategy = output_strategy
        self.reads_memory = memory
        # the prompt's texts and options (actors/prompt.py)
        self.prompt = ActorPrompt(frame, explore, counts, values, change, number)
        self._adapter: PromptAdapter | None = None
        self._block_log = BasePathBuilder().llm_blocks_log()

    def initialize(self, game: TurnBasedGame, adapter_template: PromptAdapter) -> None:
        self._adapter = adapter_template.for_observation_type(self.observation)

    def read(self, key: str) -> list[dict[str, Any]] | None:
        # what the move read from the memory, for the step record: the entry of the key as it was (its text, visits, actions and writes) and whether
        # it existed; score is a retriever's similarity, None for the read by equality. None when the memory is off
        return [self.memory.read(key, "actor")] if self.reads_memory else None

    def random_number(self, situation: Situation, seed: int | None, rng: np.random.Generator) -> float | None:
        # the uniform number of the move, in training and evaluation with the option on: from the move's seed (no draw from the player's stream, so the
        # LLM seeds of a run stay as without it); an unseeded game draws it from the stream
        if not self.prompt.number:
            return None
        source = np.random.default_rng(derive_seed(seed, "number")) if seed is not None else rng
        return round(float(source.random()), 3)

    async def act(self, situation: Situation, selector: Selector, rng: np.random.Generator) -> PlayerOutput:
        # the selector is ignored on purpose: the LLM chooses the move itself, no external selector is injected (train_selector has no effect here)
        assert self._adapter is not None, "initialize must be called before the actor moves"
        # one seed per move from the player's stream, as the llm player draws it; an unseeded game sends none
        seed = int(rng.integers(SEED_LIMIT)) if situation.seeded else None
        number = self.random_number(situation, seed, rng)
        prompt = self.prompt.build(situation, self.memory.get(situation.key).text if self.reads_memory else "", number)
        self._adapter.update_system_prompt(prompt.system)
        output = await LLMPlayer.move(
            self.llm,
            self.model.config,
            self._adapter,
            self.output_strategy,
            situation.observation,
            situation.legal,
            label="textrl llm actor",
            context=prompt.context,
            seed=seed,
            block_log=self._block_log,
        )
        # the step keeps the experience block as its context, as the feedback is shown it; the guidance beside it, for the analysis; and which entry
        # was read in which version, and the guidance by its parts
        if prompt.experience is not None:
            output.data = {**(output.data or {}), "context": prompt.experience}
        if prompt.guidance is not None:
            output.data = {**(output.data or {}), "guidance": prompt.guidance}
        output.data = {**(output.data or {}), "read": self.read(situation.key), "guidance_parts": prompt.lines}
        if number is not None:
            output.data["number"] = number
        return output

    def tape(self, step: TextRLStep, assessment: Assessment, limit: int | None) -> Tape:
        # what the actor read (the entry, without its label), thought and played
        read = step.context.removeprefix(f"{EXPERIENCE}\n") if step.context else None
        return Tape("actor", step.key, read, step.action or "no valid move", step.reasoning, limit)

    async def propose(self, steps: list[TextRLStep], assessments: list[Assessment], outcome: float, feedback: list[StepFeedback], calls: Calls) -> MemoryUpdate | None:
        return await super().propose(steps, assessments, outcome, feedback, calls) if self.reads_memory else None

    def describe(self) -> str:
        guidance = f"; {self.prompt.describe()}"
        if not self.reads_memory:
            prior = "the prior with the guidance" if self.prompt.shows_anything() else "the prior"
            return f"{self.model.to_string()} plays the game ({self.observation.value}, {self.output_strategy.__class__.__name__}), no memory: {prior}{guidance}"
        budget = f"budget {self.budget} characters" if self.budget is not None else "no budget"
        return f"{self.model.to_string()} plays with its notes as context ({self.observation.value}); lessons written by {self.apply.describe()}; alpha: {self.scheduler.describe()}; {budget}{guidance}"
