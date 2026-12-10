from __future__ import annotations

from plybench.player.spec import PlayerSpec
from plybench.registry import Registry
from plyllm import LLM

from plyagents.llmrun.params import RunHistoryParams
from plyagents.llmrun.player import RunHistoryPlayer, RunHistoryTracker


def register_players(registry: Registry, llm: LLM) -> None:
    # the plybench.players entry point (pyproject.toml): the LLM with the whole run in one conversation, as llmrun:
    registry.register_player(
        PlayerSpec("llmrun", RunHistoryParams, lambda game, player_config, identifier: RunHistoryPlayer(player_config, llm, identifier), tracker=RunHistoryTracker())
    )
