from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from plybench.common.enums import OutputStrategies
from plybench.configs.player_config import PlayerConfig
from plybench.core.game import TurnBasedGame
from plybench.core.interface import InterfaceAction, InterfaceObservation
from plybench.core.output_strategy import OutputStrategy
from plybench.core.prompt_adapter import PromptAdapter
from plybench.player.learnable import LearnablePlayer
from plybench.player.llm_player import _MODEL_FAILURES, LLMPlayer
from plybench.player.output_strategies import build_output_strategy
from plybench.player.player import PlayerIdentifier, PlayerOutput
from plybench.trackers.game_tracker import GameTracker
from plybench.trackers.player_tracker import PlayerTracker
from plybench.trackers.step_data import StepData
from plybench.utils.seed import SEED_LIMIT
from plyllm import LLM, FailureKind, LLMCallError, LLMMessage

from plyagents.llmrun.history import FRAME, Game, System, Turn, ending, estimate, messages, notice, overflow, shrunk, start_of, units
from plyagents.llmrun.params import RunHistoryParams
from plyagents.textrl.actors.prompt import FRAMES
from plyagents.textrl.enums import FrameLevel

STATE_FILE = "state.json"
UPDATE_FILE = "update.json"


def _rendered(system: LLMMessage, sent: list[LLMMessage]) -> str:
    # the prompt as one text: each message under its role, the reasoning of an answer in front of it between <think> tags, as the history carries it
    parts = [
        f"[{message.role}]\n" + (f"<think>\n{reasoning}\n</think>\n" if (reasoning := (message.raw or {}).get("reasoning")) else "") + message.content
        for message in (system, *sent)
    ]
    return "\n\n".join(parts)


@dataclass(frozen=True)
class RunUpdate:
    # what one training game adds to the buffer
    game: Game


class RunHistoryPlayer(LearnablePlayer[RunUpdate]):
    # one LLM and the buffer of everything it has seen: every training game of the run is appended to it, and every move is asked with as much of it as the limit allows,
    # the oldest cut first. No memory, no loss, no other component. An evaluation game starts from the checkpoint's buffer and adds nothing to it
    def __init__(self, player_config: PlayerConfig, llm: LLM, identifier: PlayerIdentifier) -> None:
        super().__init__(player_config, identifier)
        self._config = cast(RunHistoryParams, player_config.params)
        self._llm = llm
        # reads the move as LLMPlayer does, so the two players accept the same answers
        self._strategy: OutputStrategy = build_output_strategy(OutputStrategies.TEXT)
        self._adapter: PromptAdapter | None = None
        # the games of the run so far, and the moves of the game under way
        self._games: list[Game] = []
        self._current: list[Turn] = []

    def _initialize_policy(self, game: TurnBasedGame, prompt_adapter_template: PromptAdapter) -> None:
        self._adapter = prompt_adapter_template.for_observation_type(self._config.observation)
        self._current = []

    async def __call__(self, game: TurnBasedGame, observation: InterfaceObservation, legal_moves: list[InterfaceAction]) -> PlayerOutput:
        adapter = self._adapter
        assert adapter is not None, "Prompt adapter not initialized; call initialize_policy first"
        # every request ends with how to answer, as in LLMPlayer's prompt: given once at the top, a model drops the "button:" of its answer and plays an illegal move (the first pilot)
        request = (
            f"{adapter.observation_prompt(adapter.format_observation(observation))}\n\n{adapter.legal_moves_prompt(adapter.format_legal_actions(legal_moves))}"
            f"\n\n{self._strategy.output_prompt(adapter.action_format())}"
        )
        # the rules stay in front of whatever history is kept; the request of this move is shown alone in the record, the history it was asked with is not copied
        instructions = f"{adapter.head_prompt}\n\n{FRAME}"
        config = self._config
        # the game's own system prompt (llm), or the TextRL actor's frame of that name
        system = LLMMessage.system(adapter.system_prompt if config.system is System.LLM else FRAMES[FrameLevel(config.system.value)])
        buffer = units(self._games, self._current, request)
        # one seed per move from the player's stream; an unseeded game sends none
        seed = int(self.rng.integers(SEED_LIMIT)) if self.seeded else None
        model = self._config.model.config
        # the cut is the estimate's; when the server refuses the prompt as longer than its context, the move is cut again with the limit scaled by the real size the server names, and
        # asked again (the refusal costs no answer), until it fits. Every refusal is recorded. Without a refusal this is one pass
        limit = config.limit
        refused: list[dict[str, int]] = []
        while True:
            start = start_of(buffer, f"{system.content}\n\n{instructions}", limit, config.chars_per_token, config.cut, config.window, config.tell)
            kept = buffer[start:]
            # the notice to the model, when the start was cut and the run tells it
            cut = notice(start, len(buffer) - 1) if config.tell and start > 0 else ""
            sent = messages(kept, instructions, cut, config.reasoning_text)
            estimated = estimate("\n\n".join((system.content, *(message.content for message in sent))), config.chars_per_token)
            # the record shows the request alone; a traced run shows the whole prompt as sent (every message with its role and the reasoning of the answers), so a trace of the game prints it
            shown = [LLMMessage.user(_rendered(system, sent) if config.trace else request)]
            try:
                response = await self._llm.generate(model, system, sent, output_schema=self._strategy.get_output_schema(), seed=seed)
            except LLMCallError as error:
                if (too_long := overflow(str(error))) is not None:
                    refused.append({"limit": limit, "estimated_tokens": estimated, "real_tokens": too_long[1]})
                    limit = shrunk(limit, estimated, *too_long)
                    continue
                # an answer that cannot be played is the model's move, recorded as a failure as LLMPlayer records it; transport failures raise
                failure = _MODEL_FAILURES.get(error.kind)
                if failure is None or error.response is None:
                    raise
                detail = error.response.output_text if error.kind is FailureKind.UNPARSEABLE else str(error)
                output = LLMPlayer._player_output(error.response, model, None, failure, detail, system, shown, None, [])
                answer, reasoning = error.response.output_text, error.response.reasoning
            else:
                output = LLMPlayer._process_response(adapter, self._strategy, response, model, legal_moves, system, shown, [])
                answer, reasoning = response.output_text, response.reasoning
            break

        # the reasoning is kept only where the run keeps it; its estimate is part of the history it makes
        turn = Turn(request, answer, "\n".join(reasoning) if config.reasoning else "")
        output.data = {
            "turn": turn.to_dict(),
            # how much of the buffer this move was asked with, and the estimate of the prompt next to the real input tokens, to check it
            "history": {
                "units": len(buffer),
                "sent": len(kept),
                "dropped": start,
                "notice": cut or None,
                "cut": config.cut.value,
                "limit": self._config.limit,
                "estimated_tokens": estimated,
                # the prompts the server refused as too long before this one fitted: the limit it was cut with, its estimate and its real size
                **({"refused": refused} if refused else {}),
                # the messages as the client gets them (the reasoning of an answer is in its raw), only when the run asks for it
                **(
                    {"messages": [{"role": message.role, "content": message.content, "reasoning": (message.raw or {}).get("reasoning")} for message in (system, *sent)]}
                    if config.trace
                    else {}
                ),
            },
        }
        self._current.append(turn)
        return output

    async def propose(self, game: GameTracker) -> RunUpdate | None:
        # the game just played, from its record: its moves and the result, as the player is told it
        turns = tuple(Turn.from_dict((step.data or {})["turn"]) for step in game.steps_of(self.player_config))
        if not turns:
            return None
        return RunUpdate(Game(turns, ending(game.get_result(self.player_config))))

    def commit(self, update: RunUpdate) -> None:
        self._games.append(update.game)

    def save_update(self, update: RunUpdate) -> dict[str, Any]:
        return {UPDATE_FILE: update.game.to_dict()}

    def load_update(self, records: dict[str, Any]) -> RunUpdate:
        return RunUpdate(Game.from_dict(records[UPDATE_FILE]))

    def save_checkpoint(self) -> dict[str, Any]:
        return {STATE_FILE: {"games": [game.to_dict() for game in self._games]}}

    def load_checkpoint(self, records: dict[str, Any]) -> None:
        self._games = [Game.from_dict(game) for game in records[STATE_FILE]["games"]]

    def format_llm_output(self, player_output: PlayerOutput) -> str:
        return player_output.reasoning_trace


class RunHistoryTracker(PlayerTracker):
    # the step data: an LLM move's prompt, reasoning and output (plybench's StepData) and the turn and the history it was asked with
    def record(self, player_output: PlayerOutput) -> dict[str, Any]:
        return StepData.from_output(player_output, **(player_output.data or {})).to_dict()
