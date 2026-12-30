from __future__ import annotations

from plybench.utils.enums import ExtendedEnum

# the type of each TextRL component, as its config string names it


class ActorType(ExtendedEnum):
    ORACLE = "oracle"
    TABULAR = "tabular"
    LLM = "llm"


class CriticType(ExtendedEnum):
    NONE = "none"
    ORACLE = "oracle"
    TABULAR = "tabular"
    # the LLM critics, named by what they assess: the situation (V) or each legal move (Q)
    LLM_V = "llm_v"
    LLM_Q = "llm_q"


class SelectorType(ExtendedEnum):
    GREEDY = "greedy"
    EPS_GREEDY = "eps_greedy"
    UCB = "ucb"


class TargetType(ExtendedEnum):
    MC = "mc"
    CRITIC = "critic"
    # the llm critic loss only: the mean outcome of the move's record (the earlier games and this one), the sample average
    RECORD = "record"


class SchedulerType(ExtendedEnum):
    CONSTANT = "constant"
    HARMONIC = "harmonic"


class ApplyType(ExtendedEnum):
    TRUNCATE = "truncate"
    COMPRESS = "compress"
    REWRITE = "rewrite"


class ReduceType(ExtendedEnum):
    # what one write makes of several gradients of a key: joined in step order (their sum), or combined by an LLM into one (their mean)
    JOIN = "join"
    MEAN = "mean"


class ApplyPrompt(ExtendedEnum):
    # what an LLM Apply's system message says about the notes: nothing (plain); what they are and what they are for, with no rule on how to shorten
    # or combine them (purpose, mem-6c); or that and an explicit method, a count per move (counts, the mem-6c ablation); or that and what an update
    # means, agreeing lessons strengthen and contradicting ones weaken the advice, with no method or form (strength, mem-10); or that and that the
    # order of the games carries no evidence (order, mem-12); or that and that results with one move say nothing of the moves not yet played (support,
    # mem-18); a new wording is a new value
    PLAIN = "plain"
    PURPOSE = "purpose"
    COUNTS = "counts"
    STRENGTH = "strength"
    ORDER = "order"
    SUPPORT = "support"


class ExploreLevel(ExtendedEnum):
    # the exploration line in the LLM actor's prompt in training: none, or a generic reason to try a move it is unsure about; a new wording is a new value
    OFF = "off"
    GENERIC = "generic"


class CountsLevel(ExtendedEnum):
    # what the LLM actor is shown of the reference counts at its key: nothing, or the games of each move by result in the experience block
    # ("<button:red> — 12 times, 9 wins, 3 losses (0.75 won)"), in training and evaluation
    OFF = "off"
    RESULTS = "results"


class FrameLevel(ExtendedEnum):
    # the frame of the LLM actor's prompt (its system prompt): online (every game counts), train (only the play after learning counts) or eval (the
    # best outcome in this game). The option sets the frame in training; evaluation always uses eval (so frame=eval learns without being told it learns)
    ONLINE = "online"
    TRAIN = "train"
    EVAL = "eval"


class JointLossType(ExtendedEnum):
    # the joint loss (the feedback model F), configured by the TextRL option `feedback`
    NONE = "none"
    ORACLE = "oracle"
    LLM = "llm"
    LOG = "log"


class ReferenceType(ExtendedEnum):
    # what the player's reference record holds besides the counts: SOLVED adds V* and Q* when the game is solvable
    SOLVED = "solved"
    COUNTS = "counts"


class RewardType(ExtendedEnum):
    RESULT = "result"
    LENGTH_PENALTY = "length_penalty"


class BackwardType(ExtendedEnum):
    # a block's backward pass: turns the feedback it receives into the local gradient of the entries it read
    IDENTITY = "identity"
    LLM = "llm"


class SweepType(ExtendedEnum):
    # the order in which the losses are taken over the steps of a game
    EPISODE = "episode"
    PARALLEL = "parallel"
    BACKWARD = "backward"


class ActorLossType(ExtendedEnum):
    # the actor's own loss F_pi, configured by the TextRL option `actor_loss`
    NONE = "none"
    ORACLE = "oracle"
    LLM = "llm"


class ActorLossPrompt(ExtendedEnum):
    # how the LLM actor loss frames its lessons: default (judges moves against alternatives and writes actionable advice, or no lesson);
    # factual (records the move played and the outcome it led to in this game, without strategy advice or guessing prior game counts); unknown (as
    # default, and that a good result does not make a move better than moves whose results are not known, mem-18); results (as default, and that only
    # results are evidence, not what is known of the game, mem-19); scope (results' sentence and unknown's, in that order: a comparison holds only for
    # the moves tried, mem-20; no new wording)
    DEFAULT = "default"
    FACTUAL = "factual"
    UNKNOWN = "unknown"
    RESULTS = "results"
    SCOPE = "scope"


class CriticLossType(ExtendedEnum):
    # the critic's own loss F_Q (or F_V), configured by the TextRL option `critic_loss`
    NONE = "none"
    ORACLE = "oracle"
    LLM = "llm"


class ShareRule(ExtendedEnum):
    # the step of one write of n gradients to an entry (scheduler option `per`): one step per write (the mean gradient), or the share the n gradients
    # would keep if applied one after another
    WRITE = "write"
    SAMPLE = "sample"


class BatchType(ExtendedEnum):
    # the games one update of the memories learns from (TextRL option `batch`): each game, every training game of an epoch, or the batches the harness
    # hands over every update_every games (TrainingConfig.update_every)
    GAME = "game"
    EPOCH = "epoch"
    EVERY = "every"


class Capability(ExtendedEnum):
    # what a component gives the components of other roles (ComponentSpec.gives, needs), checked when the player is built: a critic's assessment of
    # the steps, its value of the situation and of every legal move as numbers, values a tabular target may learn toward (not an LLM's diagnostic
    # numbers); a sweep that shows the losses the whole game at once
    ASSESSMENT = "assessment"
    VALUE = "value"
    ACTION_VALUES = "action_values"
    TARGET = "target"
    WHOLE_GAME = "whole_game"
