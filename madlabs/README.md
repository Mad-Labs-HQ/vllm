# Mad Labs vLLM trunk: upstream main 56d157506 + 15 patches

Branch `madlabs/main` is upstream vllm-project/vllm **main at `56d1575063`**
(2026-12-01, `0.34.1rc1.dev464+g56d157506`) plus one commit per patch, in
`madlabs/patches/series` order. Every commit touches `.py` files only, so
the branch installs on top of that commit's precompiled wheel (see Install).

The base is upstream main, not a release tag: the deploys on this box
already run main builds (Inkling-2-Mini needs code after the 0.34.0 cut),
and main is the newest commit with a published cu132 wheel. The two main
commits after it (`7aef521c65`, `02e6ff8bfc`, docs and CPU-only) had no
wheel yet on 2026-12-01.

This line replaces three earlier sources:

- `madlabs/main` at `b8e275372` (Dulloor, 2026-10-18): v0.32.0 + 01, 02,
  03, 05, 06, 07, 14, 15. A merge of that tip with `-s ours` follows the
  patch commits, so `madlabs/main` moves here by fast-forward (see "How
  madlabs/main moves").
- `madlabs/v0.34.0-prod` (local, never pushed): v0.34.0 + 01, 05+14, 07, 12.
- mad-llm-deploy `deploy/patches-nightly/` (the Inkling-2-Mini nightly pin
  `4043b93faf`): 01, 05-14, 07, 15-systemone-inkling2.

## Carried patches

| id | files | defect it fixes | upstream status at 56d157506 | needed by |
|---|---|---|---|---|
| 01-tool-args-partial-flush | parser/engine/{parser_engine,streaming_parser_engine}.py | a tool call cut off by `max_tokens` returns arguments `"{}"` (or silently drops the unclosed parameter) non-streaming, and unterminated JSON when streamed | issue #47903 open; the final flush is still strict | every tool-calling deploy on the engine parsers (qwen3_coder, LFM3) |
| 05-spec-decode-index-hardening | mamba/ops/causal_conv1d.py, fla/ops/{fused_recurrent,fused_sigmoid_gating,kda}.py | `num_accepted-1` underflow walks GDN conv/recurrent state pointers before the row; TRITON_DEBUG asserts on the pool extent | unchanged | Qwen3.5/3.8 GDN + MTP/DFlash |
| 07-topk-topp-underflow | v1/sample/ops/topk_topp_triton.py | unsigned wraps in the monolithic top-k/top-p kernel's num_keep / cumsum math (sanitizer trips on every call under TRITON_DEBUG; masks unchanged in practice) | unchanged | hardening; required for any TRITON_DEBUG=1 canary |
| 12-qwen3_5-quantized-embeddings | models/qwen3_5/nvidia/{model,mtp}.py, model_executor/models/qwen3_5{,_mtp}.py | a checkpoint that quantizes `embed_tokens` (INT6 AutoRound) fails to load | unchanged | Qwen3.8-27B INT6 experiments |
| 14-gdn-state-index-bounds | fla/ops/{fused_recurrent,fused_sigmoid_gating}.py | out-of-pool GDN state index → Xid 31 FAULT_PDE engine kill (05's asserts compile out) | unchanged | Qwen3.8 GDN + spec decode at high KV pressure; depends on 05 |
| 15-logprob-token-ids-512 | sampling_params.py | a structured read with more label token ids than the cap is rejected | cap raised 128 → 256 upstream (#63114); 512 still ours | DiffusionGemma decision study (many-option reads) |
| 16-systemone-inkling2 | entrypoints/openai/decisions/strategies.py | `/v1/systemone` and `/v1/decisions` answer 501 for Inkling-2-Mini (not in READ_STRATEGIES); reads at effort "none" | no Inkling strategy upstream | Inkling-2-Mini System One traffic |
| 17-engram-disk-offload-file | config/engram.py, models/qwen4_exp/nvidia/ngram_embedding.py | engram `disk_offload` reads PLE rows from whatever file backs the checkpoint, i.e. NFS for our Flash-Next/ThinkingCap checkpoints; `disk_offload_file` serves them from a raw row-major table on local NVMe (the SSD-Stream overlay's `ple/layer-0.bin`, shared with SGLang) | no equivalent upstream | ThinkingCap/Flash-Next on vLLM with the PLE table off GPU and host memory |
| 18-nixl-file-kv-tier | v1/kv_offload/tiering/{factory.py,nixl_file/} | no NIXL-to-file secondary tier for the OffloadingConnector (NIXL only for P/D, p2p, obj); `nixl_file` writes CPU-tier chunks to NVMe through a NIXL POSIX (io_uring) or GDS_MT agent, fs-tier file naming, LRU under `max_bytes` with lookup pinning | no NIXL file tier upstream | ThinkingCap disk KV tier (/mnt/nixl-l3/vllm-kv) |
| 19-moe-deterministic-finalize | envs.py, fused_moe/experts/flashinfer_cutlass_moe.py | FlashInfer CUTLASS MoE fuses the top-k finalize into GEMM2 with float atomics, so identical requests score differently every run (0.47 nats at 68 tokens on Qwen4Exp); `VLLM_FLASHINFER_MOE_FUSED_FINALIZE` defaults off, as SGLang | upstream passes no flag (fused) | any deterministic scoring: System One, NLL evals |
| 20-kv-offload-model-identity | v1/kv_offload/{config,file_mapper}.py, offloading/config.py | persisted KV namespaces ignored hf_overrides, quantization and the checkpoint's files, so a rope override (YaRN) or in-place weight swap restored KV computed under the old model | unchanged | every fs/nixl_file tier deploy |
| 21-systemone-qwen4exp | entrypoints/openai/decisions/strategies.py | `/v1/systemone` and `/v1/decisions` answer 501 for Qwen4Exp (Flash-Next, ThinkingCap); NextTokenStrategy with thinking off | no Qwen4Exp strategy upstream | ThinkingCap System One traffic on vLLM |
| 22-systemone-read-setup | entrypoints/generate/structured_decisions/{reads,protocol,serving,api_router}.py, openai/decisions/{strategies,serving,question_types}.py, common/cli_args.py | vLLM's /v1/systemone has no x_read_setup (choice rotations / Williams orders, name and case variants, noul orders) and silently ignores unknown fields such as x_calibration; port of our sglang read setup + --decision-reads-config, unknown fields refused | not upstream (madlabs System One) | System One clients moving from sglang; calibration stays client-side |
| 23-engram-io-uring-reader | config/engram.py, models/qwen4_exp/nvidia/ngram_embedding.py | disk_offload reads each PLE row with one Python os.preadv (65K rows: 3.9 s cold / 84 ms cached); sglang-ssd-stream's io_uring PageReader (280 / 65 ms) | not upstream | ThinkingCap with the PLE table on NVMe |
| 24-ple-host-ngram-ids | models/qwen4_exp/nvidia/{model_state,ngram_embedding,host_staged_embedding}.py, envs.py | host-staged PLE synced the whole stream every step before reading rows, idling the GPU for the read (~22% of prefill on real text); prompt tokens are hashed and read on the host before the sync | not upstream | ThinkingCap prefill throughput (+20-33%) |

Commit bodies give the full defect, fix and port notes for each patch.
Numbering keeps the ids patches had before; 16 was `15-systemone-inkling2`
in mad-llm-deploy and was renumbered because madlabs/main had already
published 15.

## Dropped patches

| patch | why |
|---|---|
| 02-finish-reason-length | upstream: #46303 (streaming half) and #59324 (`80dd705c1`, one `resolve_finish_reason` helper for both paths). All 25 finish_reason checks in `test_defect1_toolargs.py` pass on stock 56d157506 |
| 03-thinking-budget-mtp-forcing | N/A: its file went with Model Runner V1 (#63373). The V2 thinking budget (`v1/worker/gpu/sample/thinking_budget.py`) forces per row from committed + draft tokens and has no move state; `test_defect3_thinking_budget.py` passes 133/133 on stock |
| 05, corrector half (`v1/spec_decode/utils.py`) | N/A: Model Runner V1 removed. V2 stores `num_accepted` per persistent slot as `max(num_sampled, 1)` |
| 06-async-proposer-sync | N/A: V1 removed; #40610 closed unmerged. V2 block tables live in device memory and drafters read them on the main stream (mad-llm-deploy `deploy/patches-0.34/audit/04-14-report.md`) |
| 04-gdn-spec-gate-alignment | upstream #51812, already dropped at v0.32.0 |
| 08, 11, 13 (0.27 bundle) | upstream #52816, flashinfer #3890, #57934 (0.34 audit, `08-13-report.md`) |
| 48375, 48516 (0.25 bundle) | see the v0.32.0 README: obsolete / superseded |

Related upstream fixes on this base that we used to work around: the Inkling
streamed tool-argument stall (#69267) is fixed by #69297 (merged
2026-11-26), and the non-streaming end-of-request parse by #69500 + #69636.

## Known gap: the CUDA GDN spec-decode kernel

With spec decode on CUDA, `VLLM_GDN_DECODE_KERNEL=cuda` (the default) sends
pure spec-decode steps to the compiled `fused_gdn_decode_post_conv_mtp`
(`csrc/gdn/fused_gdn_decode_kernel.cu`), not to the Triton kernels 05/14
patch. That kernel bounds `accepted` to `[1, W]` itself but not the slot
index's high side, and a `.py` patch cannot reach it. Options (none
applied): `VLLM_GDN_DECODE_KERNEL=triton` (costs speed), sanitize the
indices in Python before the op, or patch the `.cu` and build the wheel.

## Install

Python-only on top of the base commit's compiled bits. Either install the
per-commit wheel and apply the series to site-packages:

    uv pip install "vllm==0.34.1rc1.dev464+g56d157506" \
        --extra-index-url https://wheels.vllm.ai/56d15750634df2cc163c1b1171584bec37393b60/cu132 \
        --torch-backend=cu132 --index-strategy unsafe-best-match
    for p in $(cat madlabs/patches/series); do
        patch -p1 -d <site-packages> < madlabs/patches/$p
    done

or install this branch editable:

    VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_COMMIT=56d15750634df2cc163c1b1171584bec37393b60 \
    VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
    uv pip install -e .

The wheel is `vllm-0.34.1rc1.dev464+g56d157506-cp38-abi3-manylinux_2_28_x86_64.whl`
(CUDA 13.2, torch 2.14.0). Its 3,743 `.py` files are byte-identical to the
base commit's.

Applying the series in order to the pristine base (git tree or wheel)
reproduces this branch's `vllm/` byte for byte, and reversing it in
reverse order restores the original. 05 and 14 overlap: once both are
applied, a reverse dry-run of 05 alone fails (14 rewrites its context),
so an installer's "already applied?" check must reverse-test in reverse
series order, test 14 only, or use a folded 05+14 diff as mad-llm-deploy
does.

## Tests

CPU-only acceptance suites. They need an importable vLLM: the base wheel's
package with the series applied (or this tree's `.py` files over it) on
`PYTHONPATH`, and its dependencies.

    python madlabs/patches/test_defect1_toolargs.py         # 108 checks (01; 02 is upstream)
    python madlabs/patches/test_defect3_thinking_budget.py  # 133 checks (03 is N/A; guards V2)
    python madlabs/patches/test_gdn_index_guards.py         # 36 checks (05, 14)

Results on 2026-12-01:

| suite | stock 56d157506 | branch |
|---|---|---|
| test_defect1_toolargs | 85 passed, 23 failed (every truncation check) | 108 / 0 |
| test_defect3_thinking_budget | 133 / 0 | 133 / 0 |
| test_gdn_index_guards | 20 passed, 16 failed (05 alone: 24 / 12) | 36 / 0 |

`test_defect1_toolargs.py` drives the real chat serving path (mocked engine)
with the LFM3-1.7B-NVFP4 and Qwen3.8-27B-FP8 tokenizers; set
`DEFECT1_TOKENIZERS` to override their paths. `test_gdn_index_guards.py` runs
the real fused_recurrent, fused_sigmoid_gating and packed-decode kernels
under the Triton interpreter against a float64 reference, with every state
pool and index tensor a view into a larger arena, so a stock kernel's
out-of-range read or write lands on canaries instead of faulting.

Upstream suites, stock vs branch (CPU, HF offline): `tests/parser/engine`,
`tests/tool_parsers/test_qwen3coder_tool_parser.py` and
`tests/parser/test_{streaming,parse,abstract_parser}.py` give 7,167 passed,
113 errors on both (the errors are uncached HF tokenizer fixtures);
`tests/test_sampling_params.py` and the structured-decisions strategy tests
give 80 passed, 2 failed, 87 errors on both (offline model configs).

07, 12, 15 and 16 have no CPU test that exercises them: the Triton
interpreter cannot run the top-k/top-p kernel (`tl.range` yields Python
ints), 12 needs the INT6 checkpoint, and 16 needs a running engine. They
need a GPU canary.

## How madlabs/main moves

As on the SGLang fork: only by fast-forward. A move onto a newer upstream
rewrites every patch commit, so the rebased line merges the old
`madlabs/main` tip with `-s ours`: the old tip becomes an ancestor, and the
tree stays the rebased tree. Because of that merge, `git branch --contains`
and `git log madlabs/main -- <path>` report the old v0.32.0 patch commits as
part of this line; ask "is patch X here" with `git cherry` or by reading
`madlabs/patches/series`, not with reachability.
