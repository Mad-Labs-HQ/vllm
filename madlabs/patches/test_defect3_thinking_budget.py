# CPU-only test: thinking-budget end-sequence forcing under MTP / spec decode
# (Defect 3), ported to vLLM 0.34 Model Runner V2.
#
# 0.34 removed Model Runner V1 (#63373) and with it
# vllm/v1/sample/thinking_budget_state.py, the stateful ThinkingBudgetStateHolder
# this suite drove on 0.25/0.27 (sync_batch / update_state / two
# apply_to_logits calls, one for the bonus row and one for the draft rows).
# MRV2 enforces the budget in vllm/v1/worker/gpu/sample/thinking_budget.py:
# ThinkingBudgetState.apply() runs two Triton kernels over ALL K+1 logits rows
# of a request at once. For each row it rebuilds the effective sequence
# (committed tokens from req_states.all_token_ids/total_len, plus the draft
# prefix taken from input_ids), decides whether that row is over budget, and
# picks the forced end token from the longest end-sequence prefix at the
# effective tail. State is keyed by the persistent req_state_idx (slot), so
# nothing moves when batch rows move.
#
# This suite drives the REAL 0.34 kernels on CPU through the Triton interpreter
# (TRITON_INTERPRET=1, CUDA_VISIBLE_DEVICES="": no GPU is touched), following
# the production per-step sequence:
#   (1) Sampler.apply_sampling_params -> ThinkingBudgetState.apply(logits, ctx)
#       with ctx.input_ids = input token of each logits row
#       ([last committed, d1..dK], what gather_draft_sampled produces)
#   (2) greedy strict rejection (rejection_sample): emitted token at row i is
#       the target argmax; the first draft mismatch stops the step; the bonus
#       row is appended only when every draft is accepted
#   (3) post_update: the emitted tokens go into all_token_ids and
#       total_len += num_sampled
#
# Scenarios A-H mirror the 0.27 suite. Each one now also checks that exactly
# `budget` reasoning tokens precede the forced end sequence, and that tokens
# after the end sequence are natural (forcing switched off). Group I replaces
# the sync_batch swap/move checks: MRV2 has no move semantics, so it covers
# the churn hazards MRV2 does have: slot reuse, batch-row reorder,
# preemption/resume. Group J adds deeper draft windows (K=4, K=8).
#
#   PYTHONPATH=<dir containing vllm/> <venv>/bin/python test_defect3_thinking_budget.py
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, always
os.environ["TRITON_INTERPRET"] = "1"  # must be set before any @triton.jit import

import random  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import vllm.v1.worker.gpu.sample.thinking_budget as tb  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext  # noqa: E402

print(f"vllm under test: {tb.__file__}")


# UvaBackedTensor = pinned host numpy view + device view, synced by
# copy_to_uva(). Keep the two copies separate so staged-write ordering stays
# real (the kernel only sees what was copied).
class _HostBackedTensor:
    def __init__(self, size, dtype):
        np_dtype = {torch.int32: np.int32, torch.int64: np.int64}[dtype]
        self.np = np.zeros(size, dtype=np_dtype)
        self.gpu = torch.zeros(size, dtype=dtype)

    def copy_to_uva(self):
        self.gpu.copy_(torch.from_numpy(self.np))


tb.UvaBackedTensor = _HostBackedTensor
# async_tensor_h2d pins memory (CUDA-only); a plain CPU tensor is equivalent.
tb.async_tensor_h2d = lambda data, dtype, device, **kw: torch.tensor(
    data, dtype=dtype, device=device
)

VOCAB = 512
NAT = 7  # what the target model "wants" to emit (keep thinking)
THINK = 100  # reasoning_start_token_ids = [THINK]
E = [201, 202, 203, 204, 205]  # reasoning_end_str token sequence (forced)
PROMPT = [1, 2, 3, THINK]  # chat template opens the think block
K = 2  # num_spec_tokens (default; group J varies it)
MAX_LEN = 1024

FAILURES = []
NUM_CHECKS = 0


class Engine:
    """Minimal MRV2 harness around the real ThinkingBudgetState."""

    def __init__(self, end_ids, natural_end_ids=None, max_reqs=4):
        natural_end_ids = end_ids if natural_end_ids is None else natural_end_ids
        self.req_states = SimpleNamespace(
            max_num_reqs=max_reqs,
            device=torch.device("cpu"),
            all_token_ids=SimpleNamespace(
                gpu=torch.zeros(max_reqs, MAX_LEN, dtype=torch.int32)
            ),
            total_len=SimpleNamespace(gpu=torch.zeros(max_reqs, dtype=torch.int32)),
        )
        rc = SimpleNamespace(
            reasoning_start_token_ids=[THINK],
            reasoning_end_token_ids=list(end_ids),
            natural_reasoning_end_token_ids=list(natural_end_ids),
        )
        self.tb = tb.ThinkingBudgetState(self.req_states, rc)
        assert self.tb.enabled
        self.tokens = {}  # slot -> prompt + committed outputs

    def add(self, slot, prefill, budget):
        """RequestState.add_request + Sampler.add_request + apply_staged_writes
        (model_runner.add_requests order)."""
        self.tokens[slot] = list(prefill)
        self.req_states.all_token_ids.gpu[slot, : len(prefill)] = torch.tensor(prefill)
        self.req_states.total_len.gpu[slot] = len(prefill)
        self.tb.add_request(slot, SamplingParams(thinking_token_budget=budget))
        self.tb.apply_staged_writes()

    def remove(self, slot):
        # MRV2 has no thinking-budget remove hook: the slot is just freed.
        self.tokens.pop(slot, None)

    def step(self, batch):
        """batch: list of (slot, drafts) in batch-row order. Returns
        ({slot: emitted tokens}, {slot: per-row argmax})."""
        exp_idx, local_pos, input_ids = [], [], []
        for slot, drafts in batch:
            for j, tok in enumerate([self.tokens[slot][-1]] + list(drafts)):
                exp_idx.append(slot)
                local_pos.append(j)
                input_ids.append(tok)
        n = len(exp_idx)
        logits = torch.zeros(n, VOCAB)
        logits[:, NAT] = 5.0
        idx_np = np.array([s for s, _ in batch], dtype=np.int32)
        ctx = LogitsContext(
            expanded_idx_mapping=torch.tensor(exp_idx, dtype=torch.int32),
            idx_mapping=torch.from_numpy(idx_np.copy()),
            idx_mapping_np=idx_np,
            expanded_local_pos=torch.tensor(local_pos, dtype=torch.int32),
            input_ids=torch.tensor(input_ids, dtype=torch.int32),
            pos=torch.zeros(n, dtype=torch.int64),
            seq_lens_upper_bound_np=np.zeros(len(batch), dtype=np.int32),
        )
        self.tb.apply(logits, ctx)
        argmax = logits.argmax(dim=-1).tolist()
        emitted, row_argmax, r = {}, {}, 0
        for slot, drafts in batch:
            rows = argmax[r : r + len(drafts) + 1]
            r += len(drafts) + 1
            out = []
            for i, d in enumerate(drafts):
                out.append(rows[i])
                if rows[i] != d:
                    break
            else:
                out.append(rows[len(drafts)])  # bonus
            # post_update
            start = len(self.tokens[slot])
            self.tokens[slot].extend(out)
            self.req_states.all_token_ids.gpu[slot, start : start + len(out)] = (
                torch.tensor(out)
            )
            self.req_states.total_len.gpu[slot] = start + len(out)
            emitted[slot], row_argmax[slot] = out, rows
        return emitted, row_argmax


def seq_complete(out, end_ids):
    return any(
        out[i : i + len(end_ids)] == end_ids for i in range(len(out) - len(end_ids) + 1)
    )


def next_expected(toks, end_ids):
    for n in range(len(end_ids), 0, -1):
        if toks[-n:] == end_ids[:n]:
            return n
    return 0


def record(name, ok, detail=""):
    global NUM_CHECKS
    NUM_CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f" — {detail}"))
    if not ok:
        FAILURES.append(name)


def verify(out, budget, end_ids):
    """(ok, detail) for one request's outputs (prompt stripped)."""
    if end_ids[0] not in out:
        return False, f"end sequence never started: {out}"
    i = out.index(end_ids[0])
    got = out[i : i + len(end_ids)]
    if got != end_ids:
        return False, f"corrupted: expected {end_ids} got {got} (full {out})"
    if i != budget:
        return False, f"{i} reasoning tokens before the end sequence, budget {budget}: {out}"
    tail = out[i + len(end_ids) :]
    if not tail or any(t != NAT for t in tail):
        return False, f"forcing not released after the end sequence: tail {tail} (full {out})"
    return True, ""


def drive(budget, policy, end_ids, natural=None, k=K, gate=True, max_steps=80):
    """gate=True: drafts follow `policy` only once over budget (A-F);
    gate=False: drafts follow `policy` from the first step (G/H/J)."""
    eng = Engine(end_ids, natural)
    eng.add(0, PROMPT, budget)
    for _ in range(max_steps):
        out = eng.tokens[0][len(PROMPT) :]
        over = len(out) >= budget and not seq_complete(out, end_ids)
        drafts = policy(eng.tokens[0], k, end_ids) if (over or not gate) else [NAT] * k
        eng.step([(0, drafts)])
        if seq_complete(eng.tokens[0][len(PROMPT) :], end_ids):
            eng.step([(0, [NAT] * k)])  # confirm forcing stays off
            break
    return eng.tokens[0][len(PROMPT) :]


def check(name, budget, policy, end_ids=E, natural=None, k=K, gate=True):
    out = drive(budget, policy, end_ids, natural, k, gate)
    record(name, *verify(out, budget, end_ids))


def policy_continue(toks, k, end_ids):  # drafts continue the end sequence
    n = next_expected(toks, end_ids)
    return [end_ids[n + j] if n + j < len(end_ids) else NAT for j in range(k)]


def policy_never(toks, k, end_ids):  # drafts never match
    return [NAT] * k


def policy_mismatch_at_1(toks, k, end_ids):  # first matches, rest don't
    n = next_expected(toks, end_ids)
    return [end_ids[n] if n < len(end_ids) else NAT] + [NAT] * (k - 1)


def policy_random(toks, k, end_ids):
    return [random.choice([NAT] + list(end_ids)) for _ in range(k)]


for cfg_name, natural in [("natural==forced", None), ("natural=suffix[205]", [205])]:
    print(f"== thinking-budget end-sequence forcing under MTP ({cfg_name}) ==")
    for name, budget, pol in [
        ("A_drafts_continue", 4, policy_continue),
        ("B_mismatch_at_0", 4, policy_never),
        ("C_mismatch_at_1", 4, policy_mismatch_at_1),
        ("D_bonus_transition", 5, policy_never),
    ]:
        check(f"{name} [{cfg_name}]", budget, pol, natural=natural)

    random.seed(0)
    for trial in range(20):
        check(f"E_random_{trial:02d} [{cfg_name}]", 4, policy_random, natural=natural)

    # G/H: drafts propose the end sequence from the first step, i.e. also at
    # the TRANSITION step, where within-budget rows stay natural and the
    # over-budget rows must be forced.
    for budget in (0, 1, 3, 4, 5, 6, 7):
        check(
            f"G_transition_drafts_budget{budget} [{cfg_name}]",
            budget, policy_continue, natural=natural, gate=False,
        )

    random.seed(1)
    for trial in range(20):
        budget = random.choice((3, 4, 5, 6))
        check(
            f"H_transition_random_{trial:02d}_b{budget} [{cfg_name}]",
            budget, policy_random, natural=natural, gate=False,
        )

E1 = [201]
check("F_single_token_end", 4, policy_never, end_ids=E1)
check("F_single_token_end_drafts_continue", 4, policy_continue, end_ids=E1, gate=False)

print("== J. deeper draft windows ==")
random.seed(2)
for k in (4, 8):
    check(f"J_k{k}_drafts_continue", 5, policy_continue, k=k, gate=False)
    for trial in range(10):
        budget = random.choice((0, 2, 3, 5, 9))
        check(f"J_k{k}_random_{trial:02d}_b{budget}", budget, policy_random, k=k, gate=False)

print("== I. MRV2 batch churn (slot reuse, row reorder, preemption) ==")


def run_to_completion(eng, slot, budget, prompt_len, max_steps=60, k=K):
    for _ in range(max_steps):
        out = eng.tokens[slot][prompt_len:]
        if seq_complete(out, E):
            eng.step([(slot, [NAT] * k)])
            break
        eng.step([(slot, policy_mismatch_at_1(eng.tokens[slot], k, E)
                   if len(out) >= budget else [NAT] * k)])
    return eng.tokens[slot][prompt_len:]


def advance_into_forcing(eng, slot, budget, n_end):
    """Step `slot` until exactly E[:n_end] is committed at the tail."""
    for _ in range(40):
        if next_expected(eng.tokens[slot], E) == n_end:
            return True
        eng.step([(slot, [NAT])])
    return False


# a) slot reuse: a budgeted request is dropped mid-forcing; a request WITHOUT
#    a budget reuses the slot. It must never be forced.
eng = Engine(E)
eng.add(1, PROMPT, 3)
ok = advance_into_forcing(eng, 1, 3, 2)
eng.remove(1)
eng.add(1, PROMPT + [NAT] * 6, None)
forced = []
for _ in range(10):
    _, rows = eng.step([(1, [NAT, NAT])])
    forced += [t for t in rows[1] if t != NAT]
record("I_a slot reuse by a no-budget request: never forced",
       ok and not forced, f"setup_ok={ok} forced={forced}")

# b) slot reuse by a budgeted request whose prompt has NO think block and is
#    longer than the previous occupant's progress (so the kernel's
#    scan_pos > total_len self-heal does not trigger). Only add_request's
#    cache reset protects it: stale cached_last_start would make the kernel
#    think a think block is open and force end tokens into a non-thinking
#    response.
eng = Engine(E)
eng.add(1, PROMPT, 3)
ok = advance_into_forcing(eng, 1, 3, 2)
prev_len = len(eng.tokens[1])
eng.remove(1)
no_think_prompt = [9] * (prev_len + 8)
eng.add(1, no_think_prompt, 3)
forced = []
for _ in range(10):
    _, rows = eng.step([(1, [NAT, NAT])])
    forced += [t for t in rows[1] if t != NAT]
record("I_b slot reuse by a budgeted no-think request: never forced",
       ok and not forced, f"setup_ok={ok} forced={forced}")

# c) slot reuse by a budgeted thinking request: exact enforcement from its own
#    tokens (no carry-over of the previous occupant's count or end_count).
eng = Engine(E)
eng.add(1, PROMPT, 3)
ok = advance_into_forcing(eng, 1, 3, 2)
eng.remove(1)
eng.add(1, PROMPT, 6)
out = run_to_completion(eng, 1, 6, len(PROMPT))
good, detail = verify(out, 6, E)
record("I_c slot reuse by a budgeted request: exact enforcement",
       ok and good, f"setup_ok={ok} {detail}")


# d) two requests, batch-row order flips every step (MRV2 rebuilds
#    idx_mapping each step; the analog of the old swap/move churn). The
#    budgeted one must be exact, the no-budget neighbor never forced.
eng = Engine(E)
eng.add(0, PROMPT, 4)
eng.add(2, PROMPT, None)
neighbor_forced, err = [], None
for step_i in range(60):
    out = eng.tokens[0][len(PROMPT):]
    if seq_complete(out, E):
        eng.step([(0, [NAT, NAT]), (2, [NAT, NAT])])
        break
    d0 = policy_never(eng.tokens[0], K, E) if len(out) >= 4 else [NAT, NAT]
    batch = [(0, d0), (2, [NAT, NAT])]
    if step_i % 2:
        batch.reverse()
    _, rows = eng.step(batch)
    neighbor_forced += [t for t in rows[2] if t != NAT]
good, detail = verify(eng.tokens[0][len(PROMPT):], 4, E)
record("I_d row reorder every step: exact at the budgeted request",
       good, detail)
record("I_d row reorder every step: neighbor never forced",
       not neighbor_forced, f"neighbor rows forced to {neighbor_forced}")

# e) preemption mid-forcing: E[:2] committed, request preempted, resumed in a
#    DIFFERENT slot with prefill = prompt + all outputs so far. Forcing must
#    resume at E[2] (no restart, no duplicate, no extra reasoning tokens).
eng = Engine(E)
eng.add(0, PROMPT, 4)
ok = advance_into_forcing(eng, 0, 4, 2)
prefill = list(eng.tokens[0])
eng.remove(0)
eng.add(3, prefill, 4)
out = run_to_completion(eng, 3, 4, len(PROMPT))
good, detail = verify(out, 4, E)
record("I_e preempt mid-forcing, resume in another slot: E intact",
       ok and good, f"setup_ok={ok} {detail}")

# f) resume mid-thinking: the prefill already holds 3 reasoning tokens
#    (preempted request / multi-turn continuation); budget 4 -> exactly one
#    more natural token, then the end sequence.
eng = Engine(E)
eng.add(0, PROMPT + [NAT] * 3, 4)
out = run_to_completion(eng, 0, 4, len(PROMPT))
good, detail = verify(out, 4, E)
record("I_f resume mid-thinking: prefill reasoning counts against budget",
       good, detail)

print()
if FAILURES:
    print(f"FAILED {len(FAILURES)}/{NUM_CHECKS}: {FAILURES}")
    sys.exit(1)
print(f"ALL {NUM_CHECKS} CHECKS PASSED")
