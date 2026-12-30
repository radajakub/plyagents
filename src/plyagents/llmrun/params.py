from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from plybench.common.enums import ObservationType
from plybench.configs.player_params import CheckpointedParams
from plybench.utils.text import to_bool
from plyllm import ModelConfig, Provider

from plyagents.llmrun.history import Cut, System
from plyagents.textrl.configs.model import ModelSpec
from plyagents.textrl.utils.options import read_options

_OPTIONS = {"model", "limit", "cut", "window", "tell", "reasoning", "reasoning_text", "trace", "chars_per_token", "observation", "system", "checkpoint"}
# the providers whose client sends the reasoning of an earlier answer back
_REASONING_PROVIDERS = (Provider.VLLM, Provider.OLLAMA)
CHARS_PER_TOKEN = 3.0


@dataclass(frozen=True, eq=True)
class RunHistoryParams(CheckpointedParams):
    # one LLM that keeps every game of the run in one conversation: no memory, no losses, nothing but the buffer of what it saw and answered
    model: ModelSpec
    # the largest prompt in tokens (the system prompt, the instructions, the history and the observation to answer); the oldest history is dropped to fit it. Set it below the
    # model's context by what the answer needs (the model's max_tokens), since the answer is not part of it
    limit: int
    # how the start of the history is cut when the prompt would exceed the limit (history.Cut): fit (only what overflows, at every move), half (the oldest half at an overflow),
    # window (always the last `window` moves)
    cut: Cut = Cut.FIT
    window: int | None = None
    # whether the model is told when the start was cut (a notice in front of its first request); off only to separate a cut from the telling of it
    tell: bool = True
    # whether the reasoning of every earlier answer is kept in the history (an ablation); only where the client sends it back (vLLM, Ollama)
    reasoning: bool = False
    # with the reasoning kept: whether it goes into the text of the assistant message ("Reasoning: ..." in front of the answer) instead of the reasoning field the client sends back
    # (which vLLM hands to the chat template as an earlier <think> block); the second form made Qwen cut its answers (tac learn-6 block B)
    reasoning_text: bool = False
    # whether every move's step data holds the messages it was sent (a diagnostic: the history is otherwise not stored with the games, and it is large)
    trace: bool = False
    # how the tokens of a text are estimated: its characters over this (plyllm has no tokenizer); the real input tokens of each call are recorded to check it
    chars_per_token: float = CHARS_PER_TOKEN
    # what the LLM is shown of the state
    observation: ObservationType = ObservationType.ACTIONS
    checkpoint_path: Path | None = None
    # the system prompt (history.System): llm, the game's own, as learn-6 ran; online or eval, the TextRL actor's frame of that name
    system: System = System.LLM

    @classmethod
    def from_string(cls, params_string: str) -> RunHistoryParams:
        # format: model=vllm:qwen-3.8-27b-fp8[thinking_enabled=True,max_tokens=32768],limit=32768[,cut=fit|half|window][,window=N][,tell=true][,reasoning=false][,reasoning_text=false][,trace=false][,chars_per_token=3.0][,observation=actions][,system=llm|online|eval][,checkpoint=<path>]
        options = read_options(params_string, _OPTIONS, "llmrun params")
        for required in ("model", "limit"):
            if required not in options:
                raise ValueError(f"llmrun params need {required}=: {params_string!r}")
        limit = int(options["limit"])
        if limit < 1:
            raise ValueError(f"Invalid llmrun limit {options['limit']!r}: a number of tokens, at least 1")
        cut = Cut.from_value(options.get("cut", cls.cut.value))
        if cut is None:
            raise ValueError(f"Invalid llmrun cut {options['cut']!r}; choose from {Cut.values()}")
        window = int(options["window"]) if "window" in options else None
        if (cut is Cut.WINDOW) != (window is not None) or (window is not None and window < 1):
            raise ValueError(f"llmrun cut=window needs window=N, at least 1, and window= is only for it: {params_string!r}")
        reasoning = to_bool(options.get("reasoning", cls.reasoning))
        model = ModelSpec.from_string(options["model"])
        if reasoning and model.config.provider not in _REASONING_PROVIDERS:
            raise ValueError(
                f"llmrun reasoning=true is only for {', '.join(provider.value for provider in _REASONING_PROVIDERS)}: {model.config.provider.value} does not take the reasoning back"
            )
        reasoning_text = to_bool(options.get("reasoning_text", cls.reasoning_text))
        if reasoning_text and not reasoning:
            raise ValueError(f"llmrun reasoning_text=true needs reasoning=true: {params_string!r}")
        chars_per_token = float(options.get("chars_per_token", CHARS_PER_TOKEN))
        if chars_per_token <= 0:
            raise ValueError(f"Invalid llmrun chars_per_token {options['chars_per_token']!r}: above 0")
        observation = ObservationType.from_value(options.get("observation", cls.observation.value))
        if observation is None:
            raise ValueError(f"Invalid llmrun observation {options['observation']!r}; choose from {ObservationType.values()}")
        system = System.from_value(options.get("system", cls.system.value))
        if system is None:
            raise ValueError(f"Invalid llmrun system {options['system']!r}; choose from {System.values()}")
        checkpoint = options.get("checkpoint")
        trace = to_bool(options.get("trace", cls.trace))
        return cls(
            model,
            limit,
            cut,
            window,
            to_bool(options.get("tell", cls.tell)),
            reasoning,
            reasoning_text,
            trace,
            chars_per_token,
            observation,
            Path(checkpoint) if checkpoint else None,
            system,
        )

    def _options(self) -> list[tuple[str, str]]:
        # the model and the limit, and every other option that differs from its default, so a new option leaves existing specs and paths unchanged
        options = [("model", self.model.to_string()), ("limit", str(self.limit))]
        if self.cut is not RunHistoryParams.cut:
            options.append(("cut", self.cut.value))
        if self.window is not None:
            options.append(("window", str(self.window)))
        if self.tell is not RunHistoryParams.tell:
            options.append(("tell", str(self.tell)))
        if self.reasoning is not RunHistoryParams.reasoning:
            options.append(("reasoning", str(self.reasoning)))
        if self.reasoning_text is not RunHistoryParams.reasoning_text:
            options.append(("reasoning_text", str(self.reasoning_text)))
        if self.trace is not RunHistoryParams.trace:
            options.append(("trace", str(self.trace)))
        if self.chars_per_token != CHARS_PER_TOKEN:
            options.append(("chars_per_token", str(self.chars_per_token)))
        if self.observation is not RunHistoryParams.observation:
            options.append(("observation", self.observation.value))
        if self.system is not RunHistoryParams.system:
            options.append(("system", self.system.value))
        return options

    def to_string(self) -> str:
        options = [f"{name}={value}" for name, value in self._options()]
        if self.checkpoint_path is not None:
            options.append(f"checkpoint={self.checkpoint_path}")
        return ",".join(options)

    def display_name(self) -> str | None:
        return f"LLM with the run as one conversation ({self.model.config.model_name}, limit {self.limit})"

    def models(self) -> list[ModelConfig]:
        return [self.model.config]

    @property
    def path_suffix(self) -> str:
        # no "=", "," or brackets: the checkpoint path is built from this suffix
        return "_".join(f"{name}-{self.model.path_suffix if name == 'model' else value}" for name, value in self._options())

    @property
    def checkpoint(self) -> Path | None:
        return self.checkpoint_path

    def with_checkpoint(self, checkpoint: Path) -> RunHistoryParams:
        return replace(self, checkpoint_path=checkpoint)
