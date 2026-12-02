# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from typing import Any

from fastapi import Request

from vllm.entrypoints.openai.decisions.question_types import (
    Question,
    StructuredDecisionError,
    build_question,
)
from vllm.entrypoints.openai.decisions.serving import BaseServingDecisions
from vllm.entrypoints.openai.decisions.strategies import (
    DecisionLimits,
    ReadStrategy,
)
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.lora.request import LoRARequest

from . import reads as label_reads
from .protocol import (
    DecisionUsage,
    JointCanvas,
    JointDiagnostics,
    QuestionDiagnostics,
    StructuredDecisionRequest,
    StructuredDecisionResponse,
)
from .reads import BUILTIN_READS_CONFIG, ReadsConfig, ReadSetup


def parse_questions(
    request: StructuredDecisionRequest,
    limits: DecisionLimits,
) -> list[Question]:
    if not request.questions:
        raise StructuredDecisionError("questions: needs at least one question")
    if len(request.questions) > limits.max_questions:
        raise StructuredDecisionError(
            f"questions: at most {limits.max_questions} for this model"
        )
    questions = []
    for qid, spec in request.questions.items():
        if spec.model_extra:
            raise StructuredDecisionError(
                f"question {qid!r}: unknown field(s) {sorted(spec.model_extra)}"
            )
        questions.append(
            build_question(
                qid,
                spec.type,
                spec.instructions,
                spec.criteria,
                limits.max_options,
                labeled=limits.labeled,
            )
        )
    return questions


class ServingStructuredDecisions(BaseServingDecisions):
    def __init__(
        self,
        models: OpenAIServingModels,
        strategy: ReadStrategy,
        *,
        request_logger: RequestLogger | None = None,
        reads_config: ReadsConfig = BUILTIN_READS_CONFIG,
    ) -> None:
        super().__init__(models, strategy, request_logger=request_logger)
        #: The reads of requests without x_read_setup, and the most orders a
        #: choice question may be read in (--decision-reads-config).
        self.reads_config = reads_config

    def _read_setup(self, request: StructuredDecisionRequest) -> ReadSetup | None:
        """How every question is read, or None for a model whose reads score
        no answer label tokens, which takes no x_read_setup."""
        if not self.strategy.label_reads:
            if request.x_read_setup is not None:
                raise StructuredDecisionError(
                    "x_read_setup needs a model scored with answer label "
                    "tokens, and /v1/systemone reads this model with its own "
                    "trained answer codes or head"
                )
            return None
        if request.x_read_setup is None:
            return self.reads_config.default_reads
        return ReadSetup(**request.x_read_setup.model_dump())

    def _plan(
        self, questions: list[Question], setup: ReadSetup
    ) -> list[label_reads.QuestionPlan]:
        """Each question's reads, after refusing reads beyond the server's cap."""
        label_reads.validate_reads(
            questions, setup, self.reads_config.max_choice_orders
        )
        return [
            label_reads.plan_question(self.strategy, q, setup)  # type: ignore[arg-type]
            for q in questions
        ]

    def _media(self, request: StructuredDecisionRequest) -> dict[str, list[str]]:
        urls = {
            "image": request.images,
            "audio": request.audio,
            "video": request.videos,
        }
        media = {modality: items for modality, items in urls.items() if items}
        if unsupported := media.keys() - self.strategy.modalities:
            names = ", ".join(sorted(unsupported))
            raise StructuredDecisionError(f"this model does not take {names} inputs")
        return media

    async def create_decision(
        self,
        request: StructuredDecisionRequest,
        raw_request: Request | None = None,
    ) -> StructuredDecisionResponse | ErrorResponse:
        if (error := await self._check_model(request)) is not None:  # type: ignore[arg-type]
            return error
        renderer = self.strategy.context.online_renderer
        if (
            error := renderer.validate_chat_template(
                request_chat_template=None,
                chat_template_kwargs=request.chat_template_kwargs,
                trust_request_chat_template=renderer.trust_request_chat_template,
            )
        ) is not None:
            return error
        engine_client = self.strategy.context.engine_client
        if engine_client.errored:
            raise engine_client.dead_error

        base_id = self._base_request_id(raw_request, default=request.request_id)
        request_id = f"decision-{base_id}"
        try:
            questions = parse_questions(request, self.limits)
            media = self._media(request)
            lora_request = self._maybe_get_adapters(request)  # type: ignore[arg-type]
            setup = self._read_setup(request)
            plans = None
            if setup is None:
                joint = self._admit(questions, request.joint)
            else:
                plans = self._plan(questions, setup)
                joint = self._admit(
                    questions,
                    request.joint,
                    num_requests=sum(len(plan.reads) for plan in plans),
                )
            trace_headers = (
                None
                if raw_request is None
                else await self._get_trace_headers(raw_request.headers)
            )
            if plans is not None:
                return await self._answer_plans(
                    request,
                    plans,
                    request_id=request_id,
                    lora_request=lora_request,
                    trace_headers=trace_headers,
                    media=media,
                )
            read_fn = self.strategy.read_joint if joint else self.strategy.read
            reads = await read_fn(
                questions,
                request.instructions,
                self.strategy.render_state(request.state),
                request_id=request_id,
                chat_template_kwargs=request.chat_template_kwargs,
                lora_request=lora_request,
                priority=request.priority,
                cache_salt=request.cache_salt,
                trace_headers=trace_headers,
                media=media,
            )
        except StructuredDecisionError as e:
            return self.create_error_response(e)
        except asyncio.CancelledError:
            return self.create_error_response("Client disconnected")

        answers: dict[str, dict[str, Any]] = {}
        diagnostics: dict[str, QuestionDiagnostics] = {}
        canvases: list[JointCanvas] = []
        for q, read in zip(questions, reads):
            answers[q.id] = q.type.answer(q, read.probs, read.label_mass)
            diagnostics[q.id] = QuestionDiagnostics(
                label_mass=read.label_mass, argmax_is_label=read.argmax_is_label
            )
            if (slot := read.slot) is not None:
                if slot.canvas == len(canvases):
                    canvases.append(
                        JointCanvas(questions=[], width=slot.width, slots=[])
                    )
                canvases[-1].questions.append(q.id)
                canvases[-1].slots.append(slot.position)
        return StructuredDecisionResponse(
            id=request_id,
            model=self.models.model_name(lora_request),
            answers=answers,
            usage=DecisionUsage(
                input_tokens=sum(r.input_tokens for r in reads),
                output_tokens=sum(r.output_tokens for r in reads),
            ),
            diagnostics=diagnostics,
            joint=JointDiagnostics(canvases=canvases) if joint else None,
        )

    async def _answer_plans(
        self,
        request: StructuredDecisionRequest,
        plans: list[label_reads.QuestionPlan],
        *,
        request_id: str,
        lora_request: LoRARequest | None,
        trace_headers: Any,
        media: dict[str, list[str]],
    ) -> StructuredDecisionResponse:
        """Every read of every question in one batch of engine requests, then
        each question answered from its reads."""
        shown = [read for plan in plans for read in plan.reads]
        results = await self.strategy.read_tokens(  # type: ignore[attr-defined]
            [read.shown for read in shown],
            [read.token_ids for read in shown],
            request.instructions,
            self.strategy.render_state(request.state),
            request_id=request_id,
            chat_template_kwargs=request.chat_template_kwargs,
            lora_request=lora_request,
            priority=request.priority,
            cache_salt=request.cache_salt,
            trace_headers=trace_headers,
            media=media,
        )
        answers: dict[str, dict[str, Any]] = {}
        diagnostics: dict[str, QuestionDiagnostics] = {}
        start = 0
        for plan in plans:
            end = start + len(plan.reads)
            planned = label_reads.answer_question(plan, results[start:end])
            answers[plan.question.id] = planned.answer
            diagnostics[plan.question.id] = planned.diagnostics
            start = end
        return StructuredDecisionResponse(
            id=request_id,
            model=self.models.model_name(lora_request),
            answers=answers,
            usage=DecisionUsage(
                input_tokens=sum(len(r.result.prompt_token_ids or ()) for r in results),
                output_tokens=sum(len(r.result.outputs[0].token_ids) for r in results),
            ),
            diagnostics=diagnostics,
        )
