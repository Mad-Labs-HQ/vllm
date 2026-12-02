# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""/v1/systemone read setups (SGLang's System One x_read_setup) on a
label-reading model (NextTokenStrategy), with a stubbed engine. Mirrors
SGLang's TestSystemOne where the behavior is shared."""

import hashlib
import json
import math
from argparse import Namespace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.datastructures import State

from vllm.config import ModelConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.structured_decisions.api_router import (
    init_structured_decisions_state,
    register_structured_decisions_api_router,
)
from vllm.entrypoints.generate.structured_decisions.protocol import (
    StructuredDecisionRequest,
    StructuredDecisionResponse,
)
from vllm.entrypoints.generate.structured_decisions.reads import (
    RAW_READS,
    ReadsConfig,
    ReadSetup,
    combine_reads,
    read_log_probabilities,
)
from vllm.entrypoints.generate.structured_decisions.serving import (
    ServingStructuredDecisions,
    parse_questions,
)
from vllm.entrypoints.openai.decisions.strategies import (
    NextTokenStrategy,
    ReadContext,
)
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.exception_handling.register import (
    init_exception_handler,
)
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

# The Qwen3.5 tokenizer and chat template, the family ThinkingCap serves:
# thinking off ends the generation prompt in "<think>\n\n</think>\n\n".
TOKENIZER = "Qwen/Qwen3.5-35B-A3B"

LABEL_FREE = dict(
    choice_orders="rotations",
    choice_max_orders=3,
    choice_name_variants=True,
    noul_orders=2,
    noul_case_variants=True,
)
RAW = dict(
    choice_orders="rotations",
    choice_max_orders=1,
    choice_name_variants=False,
    noul_orders=1,
    noul_case_variants=False,
)
NOUL = {"type": "noul", "instructions": "x"}
THREE = {
    "urgent": {"type": "noul", "instructions": "Needs an answer today"},
    "team": {
        "type": "choice",
        "criteria": {"billing": None, "technical": "Bugs", "sales": None},
    },
    "mood": {"type": "score", "criteria": ["Calm", "Civil", "Angry"]},
}


def fake_logprob(prompt_ids: list[int], token_id: int, n: int = 1) -> float:
    """A full-vocabulary logprob that depends on the prompt and the token, so
    reads in different orders score differently. Below 1/n, so the n scored
    tokens hold less than all the mass."""
    digest = hashlib.sha256(f"{prompt_ids}|{token_id}".encode()).digest()
    return -math.log(n) - 0.05 - 9.0 * int.from_bytes(digest[:4], "big") / 2**32


class Engine:
    """Records every read and answers it with fake_logprob."""

    def __init__(self, tokenizer, nan: bool = False):
        self.tokenizer = tokenizer
        self.nan = nan
        self.calls: list[tuple[list[int], list[int], str]] = []

    def generate(self, prompt, params, request_id, **kwargs):
        # Recorded when the read is sent, so calls keep the reads' order.
        prompt_ids = list(prompt["prompt_token_ids"])
        label_ids = list(params.logprob_token_ids or [0])
        self.calls.append((prompt_ids, label_ids, request_id))
        return self._output(prompt_ids, label_ids, request_id)

    def logprobs(self, call: int) -> list[float]:
        prompt_ids, label_ids, _ = self.calls[call]
        return [fake_logprob(prompt_ids, t, len(label_ids)) for t in label_ids]

    async def _output(self, prompt_ids, label_ids, request_id):
        n = len(label_ids)
        logprobs = {
            t: Logprob(math.nan if self.nan else fake_logprob(prompt_ids, t, n))
            for t in label_ids
        }
        top = max(label_ids, key=lambda t: logprobs[t].logprob)
        yield RequestOutput(
            request_id=request_id,
            prompt=None,
            prompt_token_ids=prompt_ids,
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="",
                    token_ids=[top],
                    cumulative_logprob=None,
                    logprobs=[logprobs],
                    finish_reason="length",
                )
            ],
            finished=True,
        )

    def prompts(self) -> list[str]:
        return [self.tokenizer.decode(ids) for ids, _, _ in self.calls]


@pytest.fixture(scope="module")
def model_config():
    # Text only: the cached snapshot has the tokenizer, not the image processor.
    return ModelConfig(model=TOKENIZER, dtype="float32", language_model_only=True)


@pytest.fixture
def built(model_config):
    """A serving factory over one renderer and engine stub."""
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(TOKENIZER)
    renderer = HfRenderer(
        SimpleNamespace(
            model_config=model_config,
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        tokenizer,
    )
    online_renderer = OnlineRenderer(
        model_config,
        renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        trust_request_chat_template=False,
    )

    def make(reads_config: ReadsConfig | None = None, nan: bool = False):
        stub = Engine(tokenizer, nan=nan)
        engine = MagicMock(spec=EngineClient)
        engine.errored = False
        engine.model_config = model_config
        engine.renderer = renderer
        engine.input_processor = MagicMock()
        engine.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=False)
        )
        engine.generate.side_effect = stub.generate
        strategy = NextTokenStrategy(
            ReadContext(engine, online_renderer, None, "auto", {})
        )
        name = model_config.model
        models = OpenAIServingModels(
            engine, [BaseModelPath(name=name, model_path=name)]
        )
        kwargs = {} if reads_config is None else {"reads_config": reads_config}
        serving = ServingStructuredDecisions(models, strategy, **kwargs)
        return serving, stub, engine

    yield make, tokenizer
    renderer.shutdown()


def label_free(**setup) -> ReadsConfig:
    return ReadsConfig(
        default_reads=ReadSetup(**{**LABEL_FREE, **setup}), max_choice_orders=4
    )


def request(questions: dict[str, Any], **kwargs) -> StructuredDecisionRequest:
    return StructuredDecisionRequest(
        state="The integration keeps failing.", questions=questions, **kwargs
    )


async def answer(serving, questions, **kwargs) -> dict[str, Any]:
    response = await serving.create_decision(request(questions, **kwargs))
    assert isinstance(response, StructuredDecisionResponse), response
    return response.model_dump()


async def refusal(serving, questions, **kwargs) -> str:
    response = await serving.create_decision(request(questions, **kwargs))
    assert isinstance(response, ErrorResponse), response
    assert response.error.code == 400
    return response.error.message


def plans(serving, questions, setup: dict[str, Any]):
    """The read plans the server makes for these questions and setup."""
    parsed = parse_questions(request(questions), serving.limits)
    return serving._plan(parsed, ReadSetup(**setup))


def served(answer: dict[str, Any]) -> list[float]:
    """An answer's option probabilities, in option order."""
    return list(answer["probabilities"].values())


@pytest.mark.asyncio
async def test_raw_reads_answer_as_before(built):
    make, _ = built
    serving, engine, _ = make()
    body = await answer(serving, THREE)
    # One read per question, as before read setups.
    assert len(engine.calls) == 3
    # /v1/decisions still reads through NextTokenStrategy.read: the same
    # prompts and label tokens give the same probabilities, bit for bit.
    old = await serving.strategy.read(
        parse_questions(request(THREE), serving.limits),
        None,
        serving.strategy.render_state(request(THREE).state),
        request_id="old",
        chat_template_kwargs=None,
        lora_request=None,
        priority=0,
    )
    assert [c[:2] for c in engine.calls[3:]] == [c[:2] for c in engine.calls[:3]]
    for (qid, a), read in zip(body["answers"].items(), old):
        # No SGLang answer extensions: the reads land in vLLM's own fields.
        assert not [key for key in a if key.startswith("x_")]
        assert served(a) == read.probs
        assert math.fsum(served(a)) == pytest.approx(1.0)
        mass = body["diagnostics"][qid]["label_mass"]
        # SGLang's x_label_mass: a math.fsum of the same sum.
        assert mass == pytest.approx(read.label_mass, rel=1e-12)
        assert a["confidence"] == max(read.probs) * mass
        assert body["diagnostics"][qid]["argmax_is_label"]
    assert body["answers"]["urgent"]["noul"] == old[0].probs[0]
    assert body["usage"]["input_tokens"] == sum(len(c[0]) for c in engine.calls[:3])
    assert body["usage"]["output_tokens"] == 3
    assert "Answer with yes or no only." in engine.prompts()[0]
    # The default raw read is the read of a request that sends RAW.
    explicit = await answer(serving, THREE, x_read_setup=RAW)
    assert explicit["answers"] == body["answers"]
    assert explicit["diagnostics"] == body["diagnostics"]


@pytest.mark.asyncio
async def test_label_free_answers_combine_their_reads(built):
    make, tokenizer = built
    serving, engine, mock = make(label_free())
    body = await answer(serving, THREE)
    # Two noul orders, three rotations, one score read, admitted together.
    assert len(engine.calls) == 6
    mock.check_admission.assert_called_once_with(6)
    assert len({request_id for _, _, request_id in engine.calls}) == 6
    assert body["usage"]["output_tokens"] == 6
    planned = plans(serving, THREE, LABEL_FREE)
    call = 0
    for plan in planned:
        a = body["answers"][plan.question.id]
        reads = []
        for read in plan.reads:
            _, token_ids, _ = engine.calls[call]
            assert token_ids == read.token_ids
            logprobs = engine.logprobs(call)
            reads.append(
                read_log_probabilities([[logprobs[k] for k in g] for g in read.groups])
            )
            if read is plan.reads[0]:
                mass = math.fsum(math.exp(lp) for lp in logprobs)
            call += 1
        # Combined exactly as SGLang combines reads.
        expected = [math.exp(v) for v in combine_reads(reads)]
        assert served(a) == pytest.approx(expected, abs=1e-15)
        assert math.fsum(served(a)) == pytest.approx(1.0)
        # Label mass and confidence come from the first read, in request order.
        assert body["diagnostics"][plan.question.id]["label_mass"] == mass
        assert a["confidence"] == max(served(a)) * mass
    urgent, team, mood = planned
    assert [r.read.order for r in urgent.reads] == [(0, 1), (1, 0)]
    assert [r.read.labels for r in urgent.reads] == [("yes", "no"), ("no", "yes")]
    assert urgent.reads[0].texts == [["yes", "Yes", "YES"], ["no", "No", "NO"]]
    # The reversed read scores the same tokens for each option.
    assert urgent.reads[1].texts == [["yes", "Yes", "YES"], ["no", "No", "NO"]]
    yes = [
        tokenizer.encode(f"\n\n{t}", add_special_tokens=False)[-1]
        for t in ("yes", "Yes", "YES")
    ]
    assert [urgent.reads[0].token_ids[k] for k in urgent.reads[0].groups[0]] == yes
    assert [r.read.order for r in team.reads] == [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    assert team.reads[0].texts[0] == ["A", "billing", "Billing"]
    assert team.reads[1].texts[0][0] == "C"
    assert mood.reads[0].texts == [["0"], ["1"], ["2"]]
    # The reversed noul read asks for no before yes; options move between
    # rotations while their labels stay in place.
    prompts = engine.prompts()
    assert "Answer with yes or no only." in prompts[0]
    assert "no\nyes\nAnswer with no or yes only." in prompts[1]
    assert "A: billing\nB: technical - Bugs\nC: sales" in prompts[2]
    assert "A: technical - Bugs\nB: sales\nC: billing" in prompts[3]
    assert "A: sales\nB: billing\nC: technical - Bugs" in prompts[4]


@pytest.mark.asyncio
async def test_all_rotations_answer_whatever_the_option_order(built):
    make, _ = built
    serving, engine, _ = make()
    criteria = {"billing": None, "technical": "Bugs", "sales": None}
    shifted = dict(list(criteria.items())[1:] + list(criteria.items())[:1])
    setup = {**RAW, "choice_max_orders": "all"}
    bodies = [
        await answer(
            serving, {"q": {"type": "choice", "criteria": c}}, x_read_setup=setup
        )
        for c in (criteria, shifted)
    ]
    # A 3-option choice read in all rotations is read 3 times.
    assert len(engine.calls) == 6
    assert [b["usage"]["output_tokens"] for b in bodies] == [3, 3]
    # A cyclic shift of the options asks the same three prompts.
    assert sorted(engine.prompts()[:3]) == sorted(engine.prompts()[3:])
    first, second = (b["answers"]["q"]["probabilities"] for b in bodies)
    assert first == {name: second[name] for name in first}
    # A single read depends on the order.
    raw = [
        await answer(serving, {"q": {"type": "choice", "criteria": c}})
        for c in (criteria, shifted)
    ]
    one, other = (b["answers"]["q"]["probabilities"] for b in raw)
    assert one != {name: other[name] for name in one}


@pytest.mark.asyncio
async def test_variants_count_only_for_the_one_option_that_owns_them(built):
    make, tokenizer = built
    serving, engine, _ = make()

    def first_token(text):
        return tokenizer.encode(f"\n\n{text}", add_special_tokens=False)[1]

    # Facts of this tokenizer the cases below rely on.
    assert first_token("salesforce") == first_token("sales")
    assert first_token("Salesforce") == first_token("Sales")
    assert first_token("B") != first_token("b")
    question = {
        "type": "choice",
        "criteria": {"A": None, "sales": None, "salesforce": None, "b": None},
    }
    setup = {**RAW, "choice_name_variants": True}
    (plan,) = plans(serving, {"q": question}, setup)
    assert plan.reads[0].texts == [
        # A name equal to its label adds nothing.
        ["A"],
        # sales and salesforce both start with the same tokens, so neither
        # option scores them.
        ["B"],
        ["C"],
        # "B", the capitalized name, is the label of another option.
        ["D", "b"],
    ]
    await answer(serving, {"q": question}, x_read_setup=setup)
    _, token_ids, _ = engine.calls[0]
    assert token_ids == plan.reads[0].token_ids
    assert token_ids[4:] == [first_token("b")]
    assert len(token_ids) == len(set(token_ids))


@pytest.mark.asyncio
async def test_requests_choose_their_reads_within_the_cap(built):
    make, _ = built
    questions = {"q": {"type": "choice", "criteria": {"a": None, "b": None, "c": None}}}
    # Raw reads on a label-free server answer exactly as a server without config.
    plain, _, _ = make()
    configured, _, _ = make(label_free())
    bodies = [
        await answer(plain, questions),
        await answer(configured, questions, x_read_setup=RAW),
    ]
    assert bodies[0]["answers"] == bodies[1]["answers"]
    serving, engine, _ = make()
    await answer(
        serving,
        questions,
        x_read_setup={**RAW, "choice_orders": "williams", "choice_max_orders": "all"},
    )
    assert len(engine.calls) == 3
    # The cap is on the orders a question gets: a max above the option count
    # reads each option once per order, and only larger questions are refused.
    many = {"q": {"type": "choice", "criteria": {f"o{i}": None for i in range(6)}}}
    for qs, max_orders, ok in (
        (questions, 20, True),
        (many, "all", False),
        (many, 4, True),
    ):
        serving, engine, _ = make(label_free())
        setup = {**RAW, "choice_max_orders": max_orders}
        if ok:
            await answer(serving, qs, x_read_setup=setup)
        else:
            message = await refusal(serving, qs, x_read_setup=setup)
            assert message == (
                "question 'q': x_read_setup reads its 6 options in 6 orders, but "
                "this server allows at most 4; send a choice_max_orders of at "
                "most 4"
            )
            assert engine.calls == []
    # A read setup names every field.
    with pytest.raises(ValidationError):
        request(questions, x_read_setup={"choice_max_orders": 2})


@pytest.mark.asyncio
async def test_non_finite_scores_are_a_server_error(built):
    make, _ = built
    serving, _, _ = make(nan=True)
    with pytest.raises(RuntimeError, match="question 'q' scored non-finite values"):
        await serving.create_decision(request({"q": NOUL}))


def test_unknown_x_fields_are_refused_over_http(built):
    make, _ = built
    serving, engine, _ = make()
    app = FastAPI()
    app.state.args = SimpleNamespace(log_error_stack=False)
    app.state.serving_structured_decisions = serving
    init_exception_handler(app)
    register_structured_decisions_api_router(app)
    body = {"state": "s", "questions": {"q": NOUL}}
    calibration = {"type": "temperature", "temperature": 2}
    # (body, the field the refusal names)
    refused = {
        "x_calibration": (
            {**body, "questions": {"q": {**NOUL, "x_calibration": calibration}}},
            "x_calibration",
        ),
        "x_return_reads": ({**body, "x_return_reads": True}, "x_return_reads"),
        "unknown top-level x_ field": ({**body, "x_future": True}, "x_future"),
        "unknown x_ field in a question": (
            {**body, "questions": {"q": {**NOUL, "x_future": 1}}},
            "x_future",
        ),
        "unknown field in x_read_setup": (
            {**body, "x_read_setup": {**RAW, "x_future": 1}},
            "x_future",
        ),
        "partial x_read_setup": (
            {**body, "x_read_setup": {"noul_orders": 2}},
            "choice_orders",
        ),
        "noul_orders 3": (
            {**body, "x_read_setup": {**RAW, "noul_orders": 3}},
            "noul_orders",
        ),
        "choice_max_orders 0": (
            {**body, "x_read_setup": {**RAW, "choice_max_orders": 0}},
            "choice_max_orders",
        ),
        "unknown order scheme": (
            {**body, "x_read_setup": {**RAW, "choice_orders": "random"}},
            "choice_orders",
        ),
    }
    with TestClient(app, raise_server_exceptions=False) as client:
        for case, (payload, field) in refused.items():
            response = client.post("/v1/systemone", json=payload)
            assert response.status_code == 400, (case, response.text)
            assert field in response.json()["error"]["message"], case
        assert engine.calls == []
        ok = client.post(
            "/v1/systemone",
            json={**body, "x_read_setup": {**RAW, "noul_orders": 2}},
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["usage"]["output_tokens"] == 2
        # A non-finite score is a server fault.
        nan_serving, _, _ = make(nan=True)
        app.state.serving_structured_decisions = nan_serving
        assert client.post("/v1/systemone", json=body).status_code == 500


@pytest.mark.asyncio
async def test_models_without_label_reads_refuse_read_setups(built):
    make, _ = built
    serving, engine, _ = make()
    assert serving.strategy.label_reads
    serving.strategy.label_reads = False  # as LiquidStrategy, SlotLM, joint heads
    message = await refusal(serving, {"q": NOUL}, x_read_setup=RAW)
    assert message.startswith("x_read_setup needs a model scored with answer label")
    assert engine.calls == []
    # Without one it answers through the strategy's own read.
    body = await answer(serving, {"q": NOUL})
    assert body["answers"]["q"]["type"] == "noul"


def test_reads_config_is_read_at_startup(built, tmp_path):
    make, _ = built
    serving, _, engine = make()
    state = State()
    state.online_renderer = serving.strategy.context.online_renderer
    state.openai_serving_models = serving.models
    good = tmp_path / "reads.json"
    good.write_text(
        json.dumps(
            {
                "default_reads": {**LABEL_FREE, "choice_max_orders": 2},
                "max_choice_orders": 6,
            }
        )
    )

    def init(path):
        args = Namespace(
            chat_template=None,
            chat_template_content_format="auto",
            decision_reads_config=path,
        )
        init_structured_decisions_state(engine, state, args, None, ("generate",), {})
        return state.serving_structured_decisions

    assert init(None).reads_config.default_reads == RAW_READS
    configured = init(str(good))
    assert configured.reads_config.max_choice_orders == 6
    assert configured.reads_config.default_reads.noul_orders == 2
    bad = tmp_path / "bad.json"
    # Default reads of 3 orders above a cap of 2.
    bad.write_text(json.dumps({"default_reads": LABEL_FREE, "max_choice_orders": 2}))
    with pytest.raises(ValueError, match="--decision-reads-config"):
        init(str(bad))
    with pytest.raises(ValueError, match="--decision-reads-config"):
        init(str(tmp_path / "missing.json"))
