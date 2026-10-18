# CPU-only test: MTP thinking-budget end-sequence forcing (Defect 3 patch).
#
# Simulates the per-step call sequence exactly as production does:
#   (1) bonus call  -> holder.update_state(...) + apply_to_logits(bonus=True)
#       (vllm/v1/sample/sampler.py — 0.27 through 0.32 pass COMMITTED
#        outputs only; spec drafts travel separately in spec_token_ids)
#   (2) target call -> apply_to_logits(bonus=False)
#       (vllm/v1/sample/rejection_sampler.py)
#   (3) greedy rejection: emitted token at draft row i = target argmax;
#       first draft mismatch stops the step; bonus appended only on full accept.
#
# Exercises the V1 ThinkingBudgetStateHolder only; Model Runner V2 has its
# own implementation (vllm/v1/worker/gpu/sample/thinking_budget.py).
# Fails 32 checks on stock vLLM v0.32.0 (34 on 0.27.1); passes with patch 03.
#   <venv>/bin/python madlabs/patches/test_defect3_thinking_budget.py
import os
import random
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch

import vllm.v1.sample.thinking_budget_state as tbs
from vllm.v1.sample.thinking_budget_state import ThinkingBudgetStateHolder

# async_tensor_h2d pins memory (CUDA-only); plain tensors suffice on CPU.
tbs.async_tensor_h2d = lambda data, dtype, device, **kw: torch.tensor(
    data, dtype=dtype, device=device
)

VOCAB = 512
NAT = 7  # what the target model "wants" to emit (keep thinking)
THINK_START = [100]
E = [201, 202, 203, 204, 205]  # the reasoning_end_str token sequence
K = 2  # num_spec_tokens

FAILURES = []


def make_holder(budget, end_ids):
    rc = SimpleNamespace(
        reasoning_start_token_ids=THINK_START, reasoning_end_token_ids=end_ids
    )
    h = ThinkingBudgetStateHolder(
        rc,
        max_num_seqs=4,
        num_spec_tokens=K,
        device=torch.device("cpu"),
        is_pin_memory=False,
    )
    bu = SimpleNamespace(
        removed=[],
        moved=[],
        added=[(0, SimpleNamespace(thinking_token_budget=budget), [1, 2, 3], [])],
    )
    h.sync_batch(bu)
    return h


def run_step(h, committed, drafts):
    spec_lists = [list(drafts)]
    rows = [list(committed)]  # 0.27 sampler passes committed outputs only
    h.update_state(rows, spec_lists, repeat_indices=None)  # bonus call
    bonus = torch.zeros(1, VOCAB)
    bonus[:, NAT] = 5.0
    bonus = h.apply_to_logits(bonus, True, spec_lists)
    tgt = torch.zeros(max(len(drafts), 1), VOCAB)
    tgt[:, NAT] = 5.0
    tgt = h.apply_to_logits(tgt, False, spec_lists)  # target call
    step, all_ok = [], True
    for i, d in enumerate(drafts):
        t = int(tgt[i].argmax())
        step.append(t)
        if t != d:
            all_ok = False
            break
    if all_ok:
        step.append(int(bonus[0].argmax()))
    committed.extend(step)
    return step


def seq_complete(committed, end_ids):
    return any(
        committed[i : i + len(end_ids)] == end_ids
        for i in range(len(committed) - len(end_ids) + 1)
    )


def drive(budget, draft_policy, end_ids, max_steps=60):
    h = make_holder(budget, end_ids)
    committed = [THINK_START[0]]
    for _ in range(max_steps):
        in_end = h._state[0].get("in_end", False)
        drafts = draft_policy(committed) if in_end else [NAT, NAT]
        run_step(h, committed, drafts)
        if seq_complete(committed, end_ids) and not h._state[0].get("in_end", False):
            run_step(h, committed, [NAT, NAT])  # confirm forcing stays off
            break
    return h, committed


def check(name, committed, h, end_ids):
    ok = True
    if end_ids[0] not in committed:
        ok = False
        detail = f"end sequence never started: {committed}"
    else:
        i = committed.index(end_ids[0])
        got = committed[i : i + len(end_ids)]
        if got != end_ids:
            ok = False
            detail = f"corrupted: expected {end_ids} got {got} (full {committed})"
        elif h._state[0].get("in_end", False):
            ok = False
            detail = "holder did not reset"
        else:
            detail = f"...{committed[max(0, i - 2) : i + len(end_ids) + 2]}"
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f" — {detail}"))
    if not ok:
        FAILURES.append(name)


def next_expected(committed, end_ids):
    for n in range(len(end_ids), 0, -1):
        if committed[-n:] == end_ids[:n]:
            return n
    return 0


def policy_continue(c):  # drafts continue the end sequence correctly
    n = next_expected(c, E)
    return [E[n] if n < len(E) else NAT, E[n + 1] if n + 1 < len(E) else NAT]


def policy_never(c):  # drafts never match
    return [NAT, NAT]


def policy_mismatch_at_1(c):  # first matches, second doesn't
    n = next_expected(c, E)
    return [E[n] if n < len(E) else NAT, NAT]


print("== thinking-budget end-sequence forcing under MTP ==")
for name, budget, pol in [
    ("A_drafts_continue", 4, policy_continue),
    ("B_mismatch_at_0", 4, policy_never),
    ("C_mismatch_at_1", 4, policy_mismatch_at_1),
    ("D_bonus_transition", 5, policy_never),
]:
    h, committed = drive(budget, pol, E)
    check(name, committed, h, E)

random.seed(0)


def policy_random(c):
    cand = [NAT] + list(E)
    return [random.choice(cand), random.choice(cand)]


for trial in range(20):
    h, committed = drive(4, policy_random, E)
    check(f"E_random_{trial:02d}", committed, h, E)

E1 = [201]
h, committed = drive(4, lambda c: [NAT, NAT], E1)
check("F_single_token_end", committed, h, E1)


# G/H: drafts that ALREADY propose the end sequence at the TRANSITION step
# (before in_end is set). Unforced within-budget rows can accept a matching
# draft and leave the next row to the natural argmax — the transition-step
# analog of the matched-draft gap. Exercised across several budgets so the
# transition lands at different remaining-budget offsets (start_row 0..K).
def drive_always(budget, draft_policy, end_ids, max_steps=80):
    h = make_holder(budget, end_ids)
    committed = [THINK_START[0]]
    for _ in range(max_steps):
        run_step(h, committed, draft_policy(committed))
        if seq_complete(committed, end_ids) and not h._state[0].get("in_end", False):
            run_step(h, committed, [NAT, NAT])
            break
    return h, committed


def policy_continue_always(c):
    n = next_expected(c, E)
    return [E[n] if n < len(E) else NAT, E[n + 1] if n + 1 < len(E) else NAT]


for budget in (3, 4, 5, 6, 7):
    h, committed = drive_always(budget, policy_continue_always, E)
    check(f"G_transition_drafts_budget{budget}", committed, h, E)

random.seed(1)
for trial in range(20):
    budget = random.choice((3, 4, 5, 6))
    h, committed = drive_always(budget, policy_random, E)
    check(f"H_transition_random_{trial:02d}_b{budget}", committed, h, E)

print("== I. sync_batch churn: canonical replace semantics ==")
from vllm.v1.sample.logits_processor.interface import MoveDirectionality


def bupdate(removed=(), added=(), moved=()):
    return SimpleNamespace(removed=list(removed), added=list(added), moved=list(moved))


def icheck(name, cond, detail=""):
    print(
        f"  [{'PASS' if cond else 'FAIL'}] {name}"
        + (f" — {detail}" if detail and not cond else "")
    )
    if not cond:
        FAILURES.append(name)


UNI = [d for d in MoveDirectionality if d != MoveDirectionality.SWAP][0]

# a) one-sided swap: state must MOVE, not duplicate.
h = make_holder(4, E)  # budget state at index 0
h.sync_batch(bupdate(moved=[(0, 1, MoveDirectionality.SWAP)]))
icheck(
    "one-sided swap: no duplicate left behind",
    1 in h._state and 0 not in h._state,
    f"keys={sorted(h._state)}",
)

# b) unidirectional move onto an index holding stale state must REPLACE it.
h.sync_batch(bupdate(moved=[(2, 1, UNI)]))  # 2 has no state -> 1 must clear
icheck(
    "unidirectional move replaces destination state",
    1 not in h._state,
    f"keys={sorted(h._state)}",
)


# c) end-to-end: budgeted request at index 1 with a non-budget neighbor at 0,
#    then swapped to index 0 mid-run — enforcement must stay exact and the
#    neighbor must never be forced.
def drive_two_requests(budget, end_ids, swap_after=3, max_steps=60):
    h = ThinkingBudgetStateHolder(
        SimpleNamespace(
            reasoning_start_token_ids=THINK_START, reasoning_end_token_ids=end_ids
        ),
        max_num_seqs=4,
        num_spec_tokens=K,
        device=torch.device("cpu"),
        is_pin_memory=False,
    )
    h.sync_batch(
        bupdate(
            added=[(1, SimpleNamespace(thinking_token_budget=budget), [1, 2, 3], [])]
        )
    )
    idx = 1
    neighbor = [50]
    committed = [THINK_START[0]]
    for step in range(max_steps):
        if step == swap_after:
            h.sync_batch(bupdate(moved=[(1, 0, MoveDirectionality.SWAP)]))
            idx = 0
        in_end = h._state.get(idx, {}).get("in_end", False)
        drafts = policy_never(committed) if in_end else [NAT, NAT]
        nd = [NAT, NAT]  # neighbor drafts
        rows = [None, None]
        rows[idx] = list(committed)  # committed outputs only (0.27 sampler)
        rows[1 - idx] = list(neighbor)
        specs = [None, None]
        specs[idx] = list(drafts)
        specs[1 - idx] = list(nd)
        h.update_state(rows, specs, repeat_indices=None)
        bonus = torch.zeros(2, VOCAB)
        bonus[:, NAT] = 5.0
        bonus = h.apply_to_logits(bonus, True, specs)
        tgt = torch.zeros(4, VOCAB)
        tgt[:, NAT] = 5.0  # 2 draft rows per request
        tgt = h.apply_to_logits(tgt, False, specs)
        # the non-budget neighbor's rows must never be forced
        for r in range(2):
            if int(tgt[(1 - idx) * 2 + r].argmax()) != NAT:
                return h, committed, "neighbor draft row was forced"
        if int(bonus[1 - idx].argmax()) != NAT:
            return h, committed, "neighbor bonus row was forced"
        my = tgt[idx * 2 : idx * 2 + 2]
        step_toks, all_ok = [], True
        for i, d in enumerate(drafts):
            t = int(my[i].argmax())
            step_toks.append(t)
            if t != d:
                all_ok = False
                break
        if all_ok:
            step_toks.append(int(bonus[idx].argmax()))
        committed.extend(step_toks)
        neighbor.extend([NAT] * len(step_toks))
        if seq_complete(committed, end_ids) and not h._state.get(idx, {}).get(
            "in_end", False
        ):
            return h, committed, None
    return h, committed, "did not complete"


h2, committed2, err = drive_two_requests(4, E)
if err:
    icheck(
        "two-request churn: enforcement exact at moved index",
        False,
        f"{err}: {committed2}",
    )
else:
    i = committed2.index(E[0])
    icheck(
        "two-request churn: enforcement exact at moved index",
        committed2[i : i + len(E)] == E,
        f"got {committed2[i : i + len(E)]}",
    )

print()
if FAILURES:
    print(f"FAILED ({len(FAILURES)}): {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
