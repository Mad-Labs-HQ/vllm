# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""/v1/systemone read setups for models that score label tokens
(NextTokenStrategy), ported from SGLang's System One reads
(``entrypoints/systemone/calibration.py`` and ``serving.py``).

A question is answered from one or more reads: prompts that show its options in
some order and score some label tokens per option. A read setup (a request's
``x_read_setup``, else the server's ``--decision-reads-config`` default) chooses
them: orders of choice options (cyclic rotations or the rows of a Williams
square), yes and no in both orders, and case or option-name variants of the
labels. The raw setup is the single read /v1/systemone has always made. Reads
are combined by geometric mean.

The read planning and combining functions are kept identical to SGLang's, so
both servers compute the same numbers from the same label logprobs.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Any, Literal

import msgspec

from vllm.entrypoints.generate.label_reads import LabelRead
from vllm.entrypoints.openai.decisions.question_types import (
    Question,
    StructuredDecisionError,
    label_softmax,
)

from .protocol import QuestionDiagnostics

if TYPE_CHECKING:
    from vllm.entrypoints.openai.decisions.strategies import NextTokenStrategy

# Probability floor of an option within one read, so one read that gives an
# option no mass cannot veto it in the geometric mean. Arbitrary, well below
# any probability an answer reports.
LOG_FLOOR = math.log(1e-12)

# Orders a choice question may be read in when no reads config sets a cap; the
# most the SGLang benchmarks measured on large option lists.
BUILTIN_MAX_CHOICE_ORDERS = 8

ChoiceOrders = Literal["rotations", "williams"]
# A number of orders, or "all": one per option, the whole rotation cycle or
# Williams square.
MaxOrders = Annotated[int, msgspec.Meta(ge=1)] | Literal["all"]


class ReadSetup(msgspec.Struct, forbid_unknown_fields=True, frozen=True):
    # How choice options are reordered across reads, the request order first.
    choice_orders: ChoiceOrders
    # How many orders a choice question is read in, at most its option count.
    choice_max_orders: MaxOrders
    # Also score each choice option by the first token of its name.
    choice_name_variants: bool
    # 1 reads yes then no, 2 also reads no then yes.
    noul_orders: Annotated[int, msgspec.Meta(ge=1, le=2)]
    # Also score Yes, YES, No, and NO where they are single tokens.
    noul_case_variants: bool


# The single read of a request without x_read_setup on a server without config.
RAW_READS = ReadSetup(
    choice_orders="rotations",
    choice_max_orders=1,
    choice_name_variants=False,
    noul_orders=1,
    noul_case_variants=False,
)


class ReadsConfig(msgspec.Struct, forbid_unknown_fields=True, frozen=True):
    # Reads of requests that do not send x_read_setup, such as SDK clients.
    default_reads: ReadSetup
    # The most orders any choice question may be read in.
    max_choice_orders: Annotated[int, msgspec.Meta(ge=1)]


# The reads of a server launched without --decision-reads-config.
BUILTIN_READS_CONFIG = ReadsConfig(
    default_reads=RAW_READS, max_choice_orders=BUILTIN_MAX_CHOICE_ORDERS
)


def decode_config(data: bytes) -> ReadsConfig:
    """Parse a reads config, checking what the types cannot."""
    config = msgspec.json.decode(data, type=ReadsConfig)
    # A number within the cap, so clients that cannot choose reads are never refused.
    default_max = config.default_reads.choice_max_orders
    if default_max == "all" or default_max > config.max_choice_orders:
        raise ValueError(
            "default_reads.choice_max_orders must be a number no larger than "
            "max_choice_orders"
        )
    return config


def load_config(path: str | None) -> ReadsConfig:
    """The reads config at path, or the built-in one when no path is set."""
    if path is None:
        return BUILTIN_READS_CONFIG
    with open(path, "rb") as f:
        return decode_config(f.read())


def choice_order_count(setup: ReadSetup, options: int) -> int:
    """How many orders a choice question with this many options is read in."""
    if setup.choice_max_orders == "all":
        return options
    return min(options, setup.choice_max_orders)


class Read(msgspec.Struct, frozen=True):
    """One prompt of a question: its options in display order and its labels."""

    # Option index shown at each display position.
    order: tuple[int, ...]
    # Label text shown at each display position.
    labels: tuple[str, ...]


def identity_read(labels: Sequence[str]) -> Read:
    """The raw read: options in request order, labeled in order."""
    return Read(order=tuple(range(len(labels))), labels=tuple(labels))


def plan_reads(kind: str, labels: Sequence[str], setup: ReadSetup) -> list[Read]:
    """Reads of a question whose options carry these labels, identity first."""
    n = len(labels)
    if kind == "choice":
        # Options move between reads; the labels stay with their positions.
        return [
            Read(order=order, labels=tuple(labels))
            for order in choice_orders(
                setup.choice_orders, n, choice_order_count(setup, n)
            )
        ]
    if kind == "yes_no" and setup.noul_orders == 2:
        # Yes and no keep their labels, only the order they are shown in changes.
        return [
            identity_read(labels),
            Read(order=(1, 0), labels=(labels[1], labels[0])),
        ]
    # Levels are ordinal, so they are always shown in order.
    return [identity_read(labels)]


@lru_cache(maxsize=1024)
def choice_orders(scheme: str, n: int, count: int) -> tuple[tuple[int, ...], ...]:
    """count orders of n options, the request order first: every row of the
    scheme when count is n, else the most discordant subset, grown greedily so
    smaller counts are prefixes of larger ones.

    Both schemes are cyclic families, row s being row 0 shifted by s, so the
    Kendall distance between two rows depends only on their shift difference.
    """
    first = williams_row(n) if scheme == "williams" else list(range(n))
    rows = [[(v + shift) % n for v in first] for shift in range(n)]
    # Relabel so the first row reads in request order; distances are unchanged.
    relabel = {v: i for i, v in enumerate(first)}
    orders = [tuple(relabel[v] for v in row) for row in rows]
    if count >= n:
        return tuple(orders)
    by_shift = [kendall_distance(rows[0], rows[d]) for d in range(n)]
    chosen = [0]
    while len(chosen) < count:
        # The row farthest from its nearest chosen row, then from all of them.
        best = max(
            (s for s in range(n) if s not in chosen),
            key=lambda s: (
                min(by_shift[(s - c) % n] for c in chosen),
                sum(by_shift[(s - c) % n] for c in chosen),
                -s,
            ),
        )
        chosen.append(best)
    return tuple(orders[s] for s in chosen)


def williams_row(n: int) -> list[int]:
    """First row of a Williams square, 0, 1, n-1, 2, n-2, ... Its cyclic shifts
    put every option in every position once and, for even n, every ordered pair
    of options next to each other once."""
    row, low, high = [0], 1, n - 1
    while len(row) < n:
        row.append(low)
        low += 1
        if len(row) < n:
            row.append(high)
            high -= 1
    return row


def kendall_distance(a: Sequence[int], b: Sequence[int]) -> int:
    """Pairs of items that two orders of the same items put the other way round,
    counted as the inversions of a's items at their positions in b, by merge sort."""
    position = {v: i for i, v in enumerate(b)}
    items = [position[v] for v in a]
    count, width = 0, 1
    while width < len(items):
        merged = []
        for start in range(0, len(items), 2 * width):
            left = items[start : start + width]
            right = items[start + width : start + 2 * width]
            i = j = 0
            while i < len(left) and j < len(right):
                if left[i] <= right[j]:
                    merged.append(left[i])
                    i += 1
                else:
                    merged.append(right[j])
                    count += len(left) - i
                    j += 1
            merged.extend(left[i:])
            merged.extend(right[j:])
        items = merged
        width *= 2
    return count


def label_variants(kind: str, label: str, name: str, setup: ReadSetup) -> list[str]:
    """Texts other than the label whose first token also counts for an option."""
    if kind == "yes_no" and setup.noul_case_variants:
        return _distinct([label.capitalize(), label.upper()], exclude=label)
    if kind == "choice" and setup.choice_name_variants:
        return _distinct([name, name[:1].upper() + name[1:]], exclude=label)
    return []


def _distinct(texts: list[str], exclude: str) -> list[str]:
    return [text for text in dict.fromkeys(texts) if text and text != exclude]


def logsumexp(values: Sequence[float]) -> float:
    top = max(values)
    if top == -math.inf:
        return -math.inf
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


def log_normalize(values: Sequence[float]) -> list[float]:
    total = logsumexp(values)
    return [v - total for v in values]


def read_log_probabilities(
    option_token_logprobs: Sequence[Sequence[float]],
) -> list[float]:
    """Log probability of each option within one read, from its tokens' logprobs."""
    return log_normalize([logsumexp(lps) for lps in option_token_logprobs])


def combine_reads(reads: Sequence[Sequence[float]]) -> list[float]:
    """Geometric mean over reads of per-option log probabilities, renormalized."""
    n = len(reads[0])
    mean = [
        math.fsum(max(read[i], LOG_FLOOR) for read in reads) / len(reads)
        for i in range(n)
    ]
    return log_normalize(mean)


# The read path of /v1/systemone (SGLang serving.py: _validate_reads,
# _encode_read, _variant_tokens and _answer_question).

#: SGLang's names for the question types in read plans.
KINDS = {"noul": "yes_no", "choice": "choice", "score": "score"}


@dataclass(frozen=True, slots=True)
class EncodedRead:
    """A read as scored: the question as it shows, and which tokens count for
    each option."""

    read: Read
    #: The question with its options in display order and the read's labels.
    shown: Question
    #: The labels' tokens in display order, then any variant tokens.
    token_ids: list[int]
    #: Per option index, positions in token_ids of its tokens and their texts.
    groups: list[list[int]]
    texts: list[list[str]]


@dataclass(slots=True)
class QuestionPlan:
    """A question and its reads."""

    question: Question
    kind: str
    #: Option names: option names, yes and no, or level indices.
    names: list[str]
    reads: list[EncodedRead]


def question_kind(question: Question) -> str:
    return KINDS[question.type.name]


def option_names(question: Question) -> list[str]:
    if question.type.name == "score":
        return [str(level) for level in range(len(question.options))]
    return [option.name for option in question.options]


def validate_reads(
    questions: list[Question], setup: ReadSetup, max_choice_orders: int
) -> None:
    """Refuse questions read in more orders than the server allows, with
    SGLang's message."""
    for question in questions:
        if question_kind(question) != "choice":
            continue
        options = len(question.options)
        count = choice_order_count(setup, options)
        if count > max_choice_orders:
            raise StructuredDecisionError(
                f"question {question.id!r}: x_read_setup reads its "
                f"{options} options in {count} orders, but this "
                f"server allows at most {max_choice_orders}; send a "
                f"choice_max_orders of at most {max_choice_orders}"
            )


def plan_question(
    strategy: "NextTokenStrategy", question: Question, setup: ReadSetup
) -> QuestionPlan:
    kind = question_kind(question)
    plan = QuestionPlan(
        question=question, kind=kind, names=option_names(question), reads=[]
    )
    for read in plan_reads(kind, question.labels, setup):
        plan.reads.append(encode_read(strategy, plan, read, setup))
    return plan


def encode_read(
    strategy: "NextTokenStrategy", plan: QuestionPlan, read: Read, setup: ReadSetup
) -> EncodedRead:
    """A read's question as shown, its label tokens followed by any variant
    tokens, and which of them count for each option."""
    question = plan.question
    shown = replace(
        question,
        options=tuple(question.options[i] for i in read.order),
        labels=read.labels,
    )
    try:
        label_ids = [strategy.label_ids[label] for label in read.labels]
    except KeyError as e:
        raise StructuredDecisionError(
            f"question {question.id!r}: the answer label {e.args[0]!r} is not "
            "one token after this model's chat prompt"
        ) from None
    groups: list[list[int]] = [[] for _ in read.order]
    texts: list[list[str]] = [[] for _ in read.order]
    for position, option in enumerate(read.order):
        groups[option].append(position)
        texts[option].append(read.labels[position])
    token_ids = list(label_ids)
    for option, variant, token_id in variant_tokens(
        strategy, plan, read, setup, label_ids
    ):
        groups[option].append(len(token_ids))
        texts[option].append(variant)
        token_ids.append(token_id)
    return EncodedRead(
        read=read, shown=shown, token_ids=token_ids, groups=groups, texts=texts
    )


def variant_tokens(
    strategy: "NextTokenStrategy",
    plan: QuestionPlan,
    read: Read,
    setup: ReadSetup,
    label_ids: list[int],
) -> list[tuple[int, str, int]]:
    """(option, text, token) of each variant whose token no other option or
    label has."""
    variants = [
        (option, variant)
        for position, option in enumerate(read.order)
        for variant in label_variants(
            plan.kind, read.labels[position], plan.names[option], setup
        )
    ]
    if not variants:
        return []
    # Case variants must be whole labels, name variants only need to start one.
    whole = plan.kind == "yes_no"
    claims: dict[int, dict[int, str]] = {}
    for option, variant in variants:
        token_id = strategy.variant_token_id(variant, whole=whole)
        if token_id is not None and token_id not in label_ids:
            claims.setdefault(token_id, {}).setdefault(option, variant)
    return [
        (option, variant, token_id)
        for token_id, owners in claims.items()
        if len(owners) == 1
        for option, variant in owners.items()
    ]


@dataclass(slots=True)
class PlannedAnswer:
    answer: dict[str, Any]
    diagnostics: QuestionDiagnostics


def answer_question(plan: QuestionPlan, reads: list[LabelRead]) -> PlannedAnswer:
    """The answer of one question from the label logprobs of its reads, in the
    question type's answer fields."""
    question = plan.question
    token_logprobs = [read.logprobs for read in reads]
    single = len(plan.reads) == 1 and all(len(g) == 1 for g in plan.reads[0].groups)
    if single:
        # A single read of the labels alone answers exactly as /v1/systemone
        # always has: the softmax of the label logprobs, in option order.
        probabilities = label_softmax(token_logprobs[0])
    else:
        log_q = combine_reads(
            [
                read_log_probabilities(
                    [[logprobs[k] for k in group] for group in read.groups]
                )
                for read, logprobs in zip(plan.reads, token_logprobs)
            ]
        )
        probabilities = [math.exp(v) for v in log_q]
    # As SGLang's x_label_mass: the full-vocabulary probability of every token
    # scored in the first read, which shows the options in request order.
    label_mass = math.fsum(math.exp(logprob) for logprob in token_logprobs[0])
    if not all(math.isfinite(value) for value in [*probabilities, label_mass]):
        # A server fault, reported as 500 rather than as a client error.
        raise RuntimeError(f"question {question.id!r} scored non-finite values")
    output_ids = reads[0].result.outputs[0].token_ids
    diagnostics = QuestionDiagnostics(
        label_mass=label_mass,
        argmax_is_label=bool(output_ids) and output_ids[0] in plan.reads[0].token_ids,
    )
    return PlannedAnswer(
        answer=question.type.answer(question, probabilities, label_mass),
        diagnostics=diagnostics,
    )
