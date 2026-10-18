# Mad Labs vLLM trunk: v0.32.0 + 8 patches

Branch `madlabs/main` is upstream tag **`v0.32.0`** (`5df63a7203`) plus one
commit per patch, in `madlabs/patches/series` order. Every commit touches
`.py` files only, so the branch installs on top of the v0.32.0 compiled
artifacts (see Install).

Earlier branches it replaces: `madlabs/v0.27.1-prod` (patches 01-07) and
`madlabs/14-gdn-state-index-bounds` (patch 14). The other source was the
0.25 bundle in mad-llm-deploy `deploy/patches/`.

## Carried patches

| id | files | defect it fixes | upstream status at v0.32.0 | needed by |
|---|---|---|---|---|
| 01-tool-args-partial-flush | parser/engine/{parser_engine,streaming_parser_engine}.py | tool call cut off by `max_tokens` returned arguments `"{}"` instead of the partial body | issue #47903 open; flush still uses the strict converter | Qwen3.8 tool-calling serving (qwen3 parser) |
| 02-finish-reason-length | entrypoints/openai/chat_completion/serving.py | truncated tool call reported `finish_reason="tool_calls"`, hiding `"length"` | streaming half upstream (#46303); **non-streaming `auto` half still unguarded**, only that half is carried | same |
| 03-thinking-budget-mtp-forcing | v1/sample/thinking_budget_state.py | under MTP the forced end-of-thinking sequence was mangled; stale budget state survived row moves | SWAP half of the move bug fixed (#49613); forcing bug and one-way-move bug still there | Qwen3.8 with `thinking_token_budget` + MTP, **V1 runner only** |
| 05-spec-decode-index-hardening | mamba/ops/causal_conv1d.py, fla/ops/{fused_recurrent,fused_sigmoid_gating}.py, v1/spec_decode/utils.py | `num_accepted-1` underflow walks GDN state pointers out of the row; the async accepted-count corrector races on an aliased tensor inside torch.compile | unchanged upstream | Qwen3.8 GDN + MTP/DFlash. Kernel clamps cover both runners; the corrector change is V1 only |
| 06-async-proposer-sync | v1/worker/gpu_model_runner.py | next batch mutates block tables while the drafter still reads them (PR #40610) | #40610 closed unmerged | async scheduling + spec decode, **V1 runner only** |
| 07-topk-topp-underflow | v1/sample/ops/topk_topp_triton.py | unsigned underflow in `num_keep` silently corrupts top-k/top-p on extreme logit rows | unchanged in the monolithic kernel; new split top-p path (#54651) already safe | every sampled Qwen deploy, both runners |
| 14-gdn-state-index-bounds | fla/ops/{fused_recurrent,fused_sigmoid_gating}.py | out-of-pool GDN state index → Xid 31 FAULT_PDE engine kill (device_asserts are compiled out) | unchanged upstream | Qwen3.8 GDN + spec decode at high KV pressure; depends on 05 |
| 15-logprob-token-ids-512 | sampling_params.py | a structured read whose question has more than 128 label token ids is rejected (`MAX_LOGPROB_TOKEN_IDS` = 128) | unchanged upstream (128 in v0.32.0) | DiffusionGemma decision study (many-option reads, e.g. CLINC150's 151 intents); both runners |

Commit bodies give the full defect, fix and port notes for each patch.

## Dropped patches

| patch | why |
|---|---|
| 04-gdn-spec-gate-alignment | upstream: it was a backport of #51812, which is in v0.32.0 (`5af7c8dad7`) |
| 48375-mamba-drop-eagle-block (0.25 bundle) | obsolete: `mamba_cache_mode="all"` was removed (#58997). GDN models run `align` whenever prefix caching is on. Align mode places checkpoints at the Eagle replay boundary (`drop_eagle_checkpoint_block`, #58368) and #51113 gates state publishing. PR #48375 itself is still open against code that no longer exists. The 0.27 bundle had already retired it |
| 48516-reasoning-boundary-double-brace (0.25 bundle) + its test | superseded: #48200 (`e6960af33b`) replaced `should_advance` with `accept_tokens(request, new_token_ids)`. That advances the grammar same-step from the actual accepted tokens, for every structured type. PR #48516 was closed with "Already fixed". The test targets the removed `should_advance` API. Upstream now covers the case in `tests/v1/structured_output/test_structured_output_manager.py` |

## Model Runner V1 vs V2

In v0.32.0, Model Runner V2 (`vllm/v1/worker/gpu/`) is the default for any
config without a V2-unsupported feature, and MTP is not one of those.
Patches 03, 06 and the corrector part of 05 live in V1 code. They are
inert under V2. V2 has its own thinking-budget implementation
(`gpu/sample/thinking_budget.py`): it forces per token position from the
committed + draft tail and has no move-state dictionary, so it is not
exposed to 03's two bugs in the same form. Nobody has audited V2 for 06's
race. Run with `VLLM_USE_V2_MODEL_RUNNER=0` to get the V1 protections.

## Install

Branch, Python-only on top of the release's compiled bits:

    VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_LOCATION=<vllm-0.32.0 release wheel URL or path> \
    uv pip install -e .

Set `VLLM_PRECOMPILED_WHEEL_LOCATION`. Without it, setup.py looks for a
wheel at the merge-base with upstream main (`fe341a53dd`), because the
v0.32.0 tag is on a release branch. That wheel matches v0.32.0's C++/CUDA
exactly; only the Rust frontend differs, by the macOS-only fix #62177.

Released wheel + diffs: `patch -p1 -d <site-packages> < madlabs/patches/<p>`
for each entry in `series`, in order. Applying the series to a v0.32.0
tree reproduces this branch's `vllm/` byte for byte, and reversing it in
reverse order restores the original. 05 and 14 overlap, so an "already
applied?" check must reverse-test in reverse series order (or test 14 only).

## Tests

CPU-only acceptance suites. They need an importable vLLM (installed, or
this tree on `PYTHONPATH` with vLLM's `requirements/common.txt` + CPU torch):

    python madlabs/patches/test_defect1_toolargs.py         # 13 checks (01, 02)
    python madlabs/patches/test_defect3_thinking_budget.py  # 53 checks (03)

On this branch both pass. On stock v0.32.0, defect1 fails the salvage check
and crashes on the missing `ToolCallSlot.truncated`; defect3 fails 32 checks.
Patches 05, 06, 07 and 14 are Triton/CUDA-path changes with no CPU test.
They need a GPU canary (for 05/14, a `TRITON_DEBUG=1` leg names the guard
sites).
