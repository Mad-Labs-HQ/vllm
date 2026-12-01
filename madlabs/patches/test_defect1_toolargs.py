# Verification for the truncated-tool-call patches on vLLM 0.34.0:
#   D1 (01-tool-args-partial-flush, REBASED): a call cut off by max_tokens
#      keeps its salvageable arguments instead of collapsing to "{}".
#   D2 (02-finish-reason-length, RETIRED upstream by #46303 + #59324): such a
#      call reports finish_reason="length", not "tool_calls".
# CPU-only; no engine, no GPU. Runs against whichever vllm is importable:
#   vllm-env-0.34/bin/python patches-0.34/test_defect1_toolargs.py
#
# Section 3 drives the real OpenAIServingChat streaming and non-streaming
# generators exactly as `vllm serve --reasoning-parser qwen3
# --tool-call-parser qwen3_coder --enable-auto-tool-choice` builds them
# (ParserManager -> DelegatingParser -> Qwen3 engine adapters ->
# ChatStreamProcessor / Parser.parse -> resolve_finish_reason), fed with
# token-by-token RequestOutputs from a real tokenizer so the engine runs in
# token-id mode like production. Tokenizers are taken from DEFECT1_TOKENIZERS
# (os.pathsep-separated), defaulting to the local LFM3 and Qwen3.8 ones;
# missing paths are skipped (reported, not counted as failures).
import asyncio
import glob
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import vllm
from vllm.parser.qwen3 import Qwen3Parser, _qwen3_arg_converter

FAILURES = []
PASSES = 0


def check(name, cond, detail=""):
    global PASSES
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if cond:
        PASSES += 1
    else:
        FAILURES.append(name)


def loads_or_none(s):
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return None


print(f"vllm {vllm.__version__} from {os.path.dirname(vllm.__file__)}")

print("== 1. _qwen3_arg_converter contract ==")
COMPLETE = "\n<parameter=body>echo hello</parameter>\n"
TRUNC_VALUE = "\n<parameter=body>#!/bin/bash\necho start\n# script cut off he"
TRUNC_NAME = "\n<parameter=bo"
NO_PARAM = "\n"
TWO_PARAMS_2ND_TRUNC = (
    "\n<parameter=path>/tmp/x.sh</parameter>\n<parameter=body>echo partial scr"
)

# Well-formed input: partial=True must equal partial=False (no spurious keys).
check(
    "complete: partial=True == partial=False",
    _qwen3_arg_converter(COMPLETE, True)
    == _qwen3_arg_converter(COMPLETE, False)
    == '{"body": "echo hello"}',
    f"T={_qwen3_arg_converter(COMPLETE, True)!r} "
    f"F={_qwen3_arg_converter(COMPLETE, False)!r}",
)
# Truncated mid-value: partial=True salvages the body.
got = json.loads(_qwen3_arg_converter(TRUNC_VALUE, True))
check(
    "truncated value: salvaged under partial=True",
    got.get("body", "").startswith("#!/bin/bash") and "cut off he" in got["body"],
    repr(got),
)
# Truncated mid-parameter-name: no spurious keys either way.
check(
    "truncated name: no spurious args",
    json.loads(_qwen3_arg_converter(TRUNC_NAME, True)) == {},
)
check("no params: empty", json.loads(_qwen3_arg_converter(NO_PARAM, True)) == {})
got = json.loads(_qwen3_arg_converter(TWO_PARAMS_2ND_TRUNC, True))
check(
    "two params, 2nd truncated: first kept + second salvaged",
    got.get("path") == "/tmp/x.sh" and got.get("body", "").startswith("echo partial"),
    repr(got),
)

print("== 2. Engine-level Qwen3Parser (text mode, stub tokenizer) ==")
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest


class StubTokenizer:
    """Vocab-only stub; an empty vocab keeps the engine in text-mode
    scanning, so this section runs on hosts without any model files."""

    def get_vocab(self):
        return {}


stub_tok = StubTokenizer()
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "script",
            "description": "run a script",
            "parameters": {
                "type": "object",
                "properties": {"body": {"type": "string"}},
                "required": ["body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "write a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["path", "body"],
            },
        },
    },
]
req = ChatCompletionRequest(
    model="m", messages=[{"role": "user", "content": "x"}], tools=TOOLS
)


def extract(model_output):
    parser = Qwen3Parser(stub_tok, tools=req.tools)
    return parser.extract_tool_calls(model_output, req)


# Case A: complete, well-formed call — must be unchanged by the patch.
complete_out = (
    "I'll run it.\n<tool_call>\n<function=script>\n"
    "<parameter=body>echo hello</parameter>\n</function>\n</tool_call>"
)
info = extract(complete_out)
check(
    "complete call: parsed with full args",
    info.tools_called
    and len(info.tool_calls) == 1
    and json.loads(info.tool_calls[0].function.arguments) == {"body": "echo hello"},
    f"{info.tool_calls!r}",
)

# Case B: truncated mid-body (the production failure) — args must be salvaged.
truncated_out = (
    "Let me write the script.\n<tool_call>\n<function=script>\n"
    "<parameter=body>#!/bin/bash\nset -euo pipefail\n"
    "for i in $(seq 1 100); do\n  echo step $i\n# GENERATION CUT OFF HERE"
)
info = extract(truncated_out)
args = json.loads(info.tool_calls[0].function.arguments) if info.tool_calls else {}
check(
    "truncated call: name parsed",
    info.tools_called and info.tool_calls[0].function.name == "script",
)
check(
    "truncated call: partial body SALVAGED (was {} before patch)",
    args.get("body", "").startswith("#!/bin/bash")
    and "GENERATION CUT OFF" in args["body"],
    repr(args)[:120],
)

# Case C: truncated before any parameter — name only, empty args, no crash.
early_trunc = "Working on it.\n<tool_call>\n<function=script>\n<param"
info = extract(early_trunc)
check(
    "pre-parameter truncation: no spurious args",
    (not info.tool_calls)
    or json.loads(info.tool_calls[0].function.arguments or "{}") == {},
)

# Case D: the truncation flag itself — set only for genuinely cut-off calls.
# This is what protects converters whose partial mode is not purely additive
# (gemma4): complete calls must keep strict partial=False parsing.
for label, text, expected in (
    ("complete call: slot NOT marked truncated", complete_out, False),
    ("truncated call: slot marked truncated", truncated_out, True),
):
    p = Qwen3Parser(stub_tok, tools=req.tools)
    p._reset()
    p._streaming_initialized = True
    p.extract_tool_calls_streaming("", text, text, [], [], [], req)
    p.finish_streaming()
    flag = getattr(p._tool_slots[0], "truncated", "<missing>")
    check(label, flag is expected, f"slot.truncated={flag!r}")

print("== 3. Real serving path: OpenAIServingChat, qwen3 + qwen3_coder ==")
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

from vllm.config import MultiModalConfig
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.models.serving import BaseModelPath, OpenAIServingModels
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.engine.async_llm import AsyncLLM


def default_tokenizers():
    paths = ["/nfs/models/Liquid/LFM3-1.7B-NVFP4"]
    paths += sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*"
            )
        )
    )[:1]
    return paths


TOKENIZERS = (
    os.environ["DEFECT1_TOKENIZERS"].split(os.pathsep)
    if os.environ.get("DEFECT1_TOKENIZERS")
    else default_tokenizers()
)


def build_serving_chat(tok_path):
    @dataclass
    class MockHFConfig:
        model_type: str = "any"

    @dataclass
    class MockModelConfig:
        task = "generate"
        runner_type = "generate"
        model = tok_path
        served_model_name = tok_path
        tokenizer = tok_path
        trust_remote_code = False
        tokenizer_mode = "auto"
        max_model_len = 131072
        revision = None
        code_revision = None
        tokenizer_revision = None
        multimodal_config = MultiModalConfig()
        hf_config = MockHFConfig()
        hf_text_config = MockHFConfig()
        logits_processors = None
        diff_sampling_param = None
        allowed_local_media_path: str = ""
        allowed_media_domains = None
        encoder_config = None
        generation_config: str = "auto"
        override_generation_config: dict = field(default_factory=dict)
        media_io_kwargs: dict = field(default_factory=dict)
        skip_tokenizer_init: bool = False
        is_encoder_decoder: bool = False
        is_multimodal_model: bool = False
        supports_multimodal_inputs: bool = False
        renderer_num_workers: int = 1
        enable_prompt_embeds: bool = False

        def get_diff_sampling_param(self):
            return self.diff_sampling_param or {}

    @dataclass
    class MockParallelConfig:
        _api_process_rank: int = 0

    @dataclass
    class MockVllmConfig:
        model_config: Any
        parallel_config: Any

    mc = MockModelConfig()
    engine = MagicMock(spec=AsyncLLM)
    engine.errored = False
    engine.model_config = mc
    engine.input_processor = MagicMock()
    tokenizer = cached_tokenizer_from_config(mc)
    engine.renderer = HfRenderer(MockVllmConfig(mc, MockParallelConfig()), tokenizer)
    models = OpenAIServingModels(
        engine_client=engine, base_model_paths=[BaseModelPath(name="m", model_path=tok_path)]
    )
    online = OnlineRenderer(
        model_config=mc,
        renderer=engine.renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
    )
    serving = OpenAIServingChat(
        engine,
        models,
        response_role="assistant",
        online_renderer=online,
        chat_template=None,
        chat_template_content_format="auto",
        request_logger=None,
        reasoning_parser="qwen3",
        tool_parser="qwen3_coder",
        enable_auto_tools=True,
    )
    return serving, tokenizer


# Generated text only (the prompt pre-opens <think>, as both chat templates do).
REASONING = "The user wants a script. I will call the tool.\n</think>\n\n"
GEN_COMPLETE = (
    REASONING + "I'll run it.\n<tool_call>\n<function=script>\n"
    "<parameter=body>\necho hello\n</parameter>\n</function>\n</tool_call>"
)
GEN_TRUNCATED = (
    REASONING + "Let me write the script.\n<tool_call>\n<function=script>\n"
    "<parameter=body>\n#!/bin/bash\nset -euo pipefail\n"
    'for i in $(seq 1 100); do\n  echo "step $i"\n# GENERATION CUT OFF HERE'
)
GEN_TWO_PARAMS_TRUNC = (
    REASONING + "<tool_call>\n<function=write_file>\n"
    "<parameter=path>\n/tmp/x.sh\n</parameter>\n"
    "<parameter=body>\necho partial scr"
)
PROMPT = "<|im_start|>user\nwrite a script<|im_end|>\n<|im_start|>assistant\n<think>"


def make_request(stream):
    return ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "write a script"}],
        tools=TOOLS,
        stream=stream,
        max_tokens=4096,
    )


def token_steps(tokenizer, text):
    """Per-token (delta_text, token_id) pairs whose deltas rebuild ``text``."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    steps, prev = [], ""
    for i, tid in enumerate(ids):
        cur = tokenizer.decode(ids[: i + 1], skip_special_tokens=False)
        steps.append((cur[len(prev) :], tid))
        prev = cur
    assert prev == text, (prev[-80:], text[-80:])
    return ids, steps


async def run_full(serving, tokenizer, text, finish_reason):
    request = make_request(stream=False)
    request = serving._make_parser(
        request, tokenizer, serving._effective_chat_template_kwargs(request)
    ).adjust_request(request)
    parser = serving._make_parser(
        request, tokenizer, serving._effective_chat_template_kwargs(request)
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    prompt_ids = tokenizer.encode(PROMPT, add_special_tokens=False)

    async def gen():
        yield RequestOutput(
            request_id="r",
            prompt=PROMPT,
            prompt_token_ids=prompt_ids,
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=text,
                    token_ids=ids,
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=finish_reason,
                )
            ],
            finished=True,
        )

    resp = await serving.chat_completion_full_generator(
        request=request,
        result_generator=gen(),
        request_id="r",
        model_name="m",
        conversation=[],
        tokenizer=tokenizer,
        request_metadata=RequestResponseMetadata(request_id="r", model_name="m"),
        parser=parser,
    )
    choice = resp.choices[0]
    calls = [
        (tc.function.name, tc.function.arguments)
        for tc in (choice.message.tool_calls or [])
    ]
    return calls, choice.message.content, choice.finish_reason


async def run_stream(serving, tokenizer, text, finish_reason, tokens_per_step=1):
    """Stream ``text`` through the real SSE generator, ``tokens_per_step``
    tokens per engine step (>1 mimics MTP / speculative-decoding steps)."""
    request = make_request(stream=True)
    request = serving._make_parser(
        request, tokenizer, serving._effective_chat_template_kwargs(request)
    ).adjust_request(request)
    _, per_token = token_steps(tokenizer, text)
    steps = [
        (
            "".join(d for d, _ in per_token[i : i + tokens_per_step]),
            [t for _, t in per_token[i : i + tokens_per_step]],
        )
        for i in range(0, len(per_token), tokens_per_step)
    ]
    prompt_ids = tokenizer.encode(PROMPT, add_special_tokens=False)

    async def gen():
        for i, (delta, tids) in enumerate(steps):
            last = i == len(steps) - 1
            yield RequestOutput(
                request_id="r",
                prompt=PROMPT,
                prompt_token_ids=prompt_ids,
                prompt_logprobs=None,
                outputs=[
                    CompletionOutput(
                        index=0,
                        text=delta,
                        token_ids=tids,
                        cumulative_logprob=None,
                        logprobs=None,
                        finish_reason=finish_reason if last else None,
                    )
                ],
                finished=last,
            )

    calls, content, finish = {}, "", None
    async for frame in serving.chat_completion_stream_generator(
        request,
        gen(),
        "r",
        "m",
        conversation=[],
        tokenizer=tokenizer,
        request_metadata=RequestResponseMetadata(request_id="r", model_name="m"),
        chat_template_kwargs=serving._effective_chat_template_kwargs(request),
    ):
        payload = frame.strip().removeprefix("data: ")
        if payload == "[DONE]" or not payload:
            continue
        chunk = json.loads(payload)
        assert "error" not in chunk, chunk
        for ch in chunk.get("choices", []):
            delta = ch.get("delta") or {}
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc["index"], ["", ""])
                fn = tc.get("function") or {}
                slot[0] += fn.get("name") or ""
                slot[1] += fn.get("arguments") or ""
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    return [tuple(v) for _, v in sorted(calls.items())], content, finish


def check_case(mode, tag, calls, content, finish, *, name, expect_args, expect_finish):
    pre = f"[{tag}] {mode}"
    args = loads_or_none(calls[0][1]) if calls else None
    check(f"{pre}: one call named {name!r}", len(calls) == 1 and calls[0][0] == name,
          repr(calls)[:160])
    check(f"{pre}: arguments are valid JSON", isinstance(args, dict),
          repr(calls[0][1] if calls else None)[:160])
    check(f"{pre}: arguments {expect_args.__doc__}",
          isinstance(args, dict) and expect_args(args), repr(args)[:160])
    check(f"{pre}: no raw tool markup in content",
          "<tool_call>" not in (content or "") and "<parameter=" not in (content or ""),
          repr(content)[:160])
    check(f"{pre}: finish_reason == {expect_finish!r}", finish == expect_finish,
          repr(finish))


def args_complete(a):
    """== {'body': 'echo hello'}"""
    return a == {"body": "echo hello"}


def args_salvaged(a):
    """keep the truncated body"""
    body = a.get("body", "")
    return body.startswith("#!/bin/bash") and "GENERATION CUT OFF HERE" in body


def args_two_params(a):
    """keep closed 'path' and salvage truncated 'body'"""
    return a.get("path") == "/tmp/x.sh" and a.get("body", "").startswith("echo partial")


CASES = [
    ("complete", GEN_COMPLETE, "stop", "script", args_complete, "tool_calls"),
    ("truncated", GEN_TRUNCATED, "length", "script", args_salvaged, "length"),
    ("2-param trunc", GEN_TWO_PARAMS_TRUNC, "length", "write_file", args_two_params,
     "length"),
]

SKIPPED = []
for tok_path in TOKENIZERS:
    if not os.path.exists(os.path.join(tok_path, "tokenizer.json")):
        SKIPPED.append(tok_path)
        print(f"  [SKIP] tokenizer not found: {tok_path}")
        continue
    serving, tokenizer = build_serving_chat(tok_path)
    short = os.path.basename(tok_path.rstrip("/"))
    if "snapshots" in tok_path:
        short = tok_path.split("models--")[1].split("/")[0]
    vocab = tokenizer.get_vocab()
    print(f"  -- tokenizer {short}: parser={serving.parser_cls.__mro__[1].__name__}"
          f"(tool={serving.parser_cls.tool_parser_cls.__name__}, "
          f"reasoning={serving.parser_cls.reasoning_parser_cls.__name__}); "
          f"<tool_call> is token {vocab.get('<tool_call>')}")
    for tag, text, engine_finish, name, expect_args, expect_finish in CASES:
        for mode, runner, kw in (
            ("non-stream", run_full, {}),
            ("stream", run_stream, {}),
            ("stream x5 tok/step", run_stream, {"tokens_per_step": 5}),
        ):
            calls, content, finish = asyncio.run(
                runner(serving, tokenizer, text, engine_finish, **kw)
            )
            check_case(mode, f"{short}/{tag}", calls, content, finish, name=name,
                       expect_args=expect_args, expect_finish=expect_finish)

print("== 4. finish_reason mapping (02 retired upstream: resolve_finish_reason) ==")
from vllm.entrypoints.serve.utils.tool_calls_utils import resolve_finish_reason

named = {"type": "function", "function": {"name": "script"}}
for choice, engine_fr, made, expected in (
    ("auto", "stop", True, "tool_calls"),
    ("auto", None, True, "tool_calls"),
    ("auto", "length", True, "length"),
    ("auto", "abort", True, "abort"),
    ("required", "length", True, "length"),
    (named, "stop", True, "stop"),
    ("auto", "stop", False, "stop"),
):
    r = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "x"}], tools=TOOLS,
        tool_choice=choice,
    )
    got = resolve_finish_reason(engine_fr, r, made)
    label = choice if isinstance(choice, str) else "named"
    check(f"resolve_finish_reason({engine_fr!r}, {label}, calls={made}) == {expected!r}",
          got == expected, repr(got))

print()
print(f"{PASSES} passed, {len(FAILURES)} failed"
      + (f", {len(SKIPPED)} tokenizer(s) skipped" if SKIPPED else ""))
if FAILURES:
    print(f"FAILED: {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
