# Verification for the truncated-tool-call patches (01 flush partial=True,
# 02 finish_reason guard). Runs CPU-only against the importable vllm
# (an installed wheel + madlabs patches, or a source tree on PYTHONPATH).
#   <venv>/bin/python madlabs/patches/test_defect1_toolargs.py
# Stock v0.32.0 fails the salvage check (args "{}") and has no
# ToolCallSlot.truncated; madlabs/main passes all checks.
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from vllm.parser.qwen3 import Qwen3Parser, _qwen3_arg_converter

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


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
    f"T={_qwen3_arg_converter(COMPLETE, True)!r} F={_qwen3_arg_converter(COMPLETE, False)!r}",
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

print("== 2. Engine-level extract_tool_calls (the patched flush path) ==")
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest


class StubTokenizer:
    """Vocab-only stub; an empty vocab keeps the engine in text-mode
    scanning, so this test runs on hosts without any HF model cache."""

    def get_vocab(self):
        return {}


tok = StubTokenizer()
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
    }
]
req = ChatCompletionRequest(
    model="m", messages=[{"role": "user", "content": "x"}], tools=TOOLS
)


def extract(model_output):
    parser = Qwen3Parser(tok, tools=req.tools)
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
p = Qwen3Parser(tok, tools=req.tools)
p._reset()
p._streaming_initialized = True
p.extract_tool_calls_streaming("", complete_out, complete_out, [], [], [], req)
p.finish_streaming()
check("complete call: slot NOT marked truncated", not p._tool_slots[0].truncated)
p = Qwen3Parser(tok, tools=req.tools)
p._reset()
p._streaming_initialized = True
p.extract_tool_calls_streaming("", truncated_out, truncated_out, [], [], [], req)
p.finish_streaming()
check("truncated call: slot marked truncated", p._tool_slots[0].truncated)

print("== 3. finish_reason guard (source-level assertion) ==")
import vllm.entrypoints.openai.chat_completion.serving as serving_mod
import inspect

src = inspect.getsource(serving_mod)
check(
    "non-streaming guard present",
    'auto_tools_called and output.finish_reason in (None, "stop")' in src,
)
# The streaming rewrite is guarded upstream since v0.32.0 (#46303, which
# requires `output.finish_reason == "stop"`); patch 02 now carries only the
# non-streaming guard. Assert the streaming guard is present in either form.
check(
    "streaming guard present",
    any(
        'output.finish_reason == "stop"' in chunk[:200]
        or 'output.finish_reason in (None, "stop")' in chunk[:200]
        for chunk in src.split("tools_streamed[i]\n")[1:]
    ),
)

print()
if FAILURES:
    print(f"FAILED: {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
