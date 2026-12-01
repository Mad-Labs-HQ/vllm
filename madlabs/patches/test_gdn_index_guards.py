#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU acceptance test for madlabs patches 05 + 14 (GDN state-index guards).

Runs the real Triton kernels under the Triton interpreter (TRITON_INTERPRET=1,
CPU tensors, no GPU):

  * fused_recurrent_gated_delta_rule_fwd           (spec decode, in place)
  * fused_sigmoid_gating_delta_rule_update         (spec decode, in place)
  * fused_recurrent_gated_delta_rule_packed_decode (one token per request)

against a float64 torch reference of the gated delta rule.

Every state pool and index tensor is a VIEW into a larger "arena" whose extra
slots / rows hold canaries, so an out-of-range access in a stock kernel lands
in memory the test owns (no segfault) and is detected:

  A  valid indices                     -> outputs and pool match the reference
                                          (the guards are inert)
  B  num_accepted = 0                  -> patch 05: read the row's own column 0,
                                          not the previous row's last index
  C  num_accepted > row width          -> patch 14: clamp to the row's last
                                          column, not the next row's indices
  D  a per-token store slot >= pool    -> patch 14: skip that store; the canary
                                          slot beyond the pool is untouched
  E  the initial-state slot >= pool    -> patch 14: skip the request entirely
                                          (no read of, no write to, any slot)
  P  packed decode, slot >= pool       -> patch 14: zero output, no store

Stock (unpatched) vLLM fails B-E and P; with patches 05 and 14 every check
passes. Usage:  PYTHONPATH=<vllm package root> python test_gdn_index_guards.py
"""

import os

os.environ["TRITON_INTERPRET"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import sys  # noqa: E402

import torch  # noqa: E402

from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (  # noqa: E402
    fused_recurrent_gated_delta_rule_fwd,
    fused_recurrent_gated_delta_rule_packed_decode,
)
from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (  # noqa: E402
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.triton_utils import tl  # noqa: E402

# fused_recurrent.py binds `exp = tl.exp` from ops/op.py at import time. The
# interpreter swaps triton.language's builtins only while a kernel runs, so
# that early-bound alias would still be the compiler builtin ("did you forget
# @triton.jit?"). Re-bind it to a late lookup; the math is unchanged.
import vllm.third_party.flash_linear_attention.ops.fused_recurrent as _fr  # noqa: E402

_fr.exp = lambda x: tl.exp(x)

torch.manual_seed(0)
H, HV, K, V = 1, 2, 16, 16
P = 8  # state pool slots 0..7 (0 = NULL_BLOCK_ID)
CANARY = 2  # arena slots P, P+1 live just past the pool
W = 3  # row width = num_spec + 1
SENTINEL = P + 1  # index value the arena rows around the real rows hold
TOL = 1e-4

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {name}"
        + (f" -- {detail}" if detail and not ok else "")
    )


def make_pool():
    arena = torch.randn(P + CANARY, HV, V, K, dtype=torch.float32) * 0.1
    return arena, arena[:P]


def make_indices(rows):
    """[N, W] int32 view with a sentinel row before and after it."""
    n = len(rows)
    arena = torch.full((n + 2, W), SENTINEL, dtype=torch.int32)
    arena[1 : n + 1] = torch.tensor(rows, dtype=torch.int32)
    return arena, arena[1 : n + 1]


def gdn_reference(pool_in, rows, acc, q, k, v, g, beta, scale, clamp=True):
    """float64 gated delta rule over each request's W tokens.

    Returns (o [T, HV, V], pool_out) with the patched semantics: the initial
    slot is rows[n][clamp(acc-1, 0, W-1)], a request whose initial slot is
    outside [1, P) is skipped, and per-token stores to slots outside [1, P)
    are dropped."""
    pool = pool_in.clone().double()
    o = torch.full((q.shape[0], HV, V), float("nan"), dtype=torch.float64)
    for n, row in enumerate(rows):
        i_t = min(max(acc[n] - 1, 0), W - 1)
        s0 = row[i_t]
        if s0 <= 0 or s0 >= P:
            continue
        for hv in range(HV):
            h = pool_in[s0, hv].double().clone()  # [V, K]
            for t in range(W):
                tok = n * W + t
                qq = q[tok, hv // (HV // H)].double() * scale
                kk = k[tok, hv // (HV // H)].double()
                h = h * torch.exp(g[tok, hv].double())
                vv = (v[tok, hv].double() - h @ kk) * beta[tok, hv].double()
                h = h + torch.outer(vv, kk)
                o[tok, hv] = h @ qq
                st = row[t]
                if 0 < st < P:
                    pool[st, hv] = h
    return o, pool


def spec_inputs():
    T = 2 * W
    q = torch.randn(T, H, K) * 0.3
    k = torch.nn.functional.normalize(torch.randn(T, H, K), dim=-1)
    v = torch.randn(T, HV, V) * 0.3
    a = torch.randn(T, HV)
    b = torch.randn(T, HV)
    A_log = torch.randn(HV) * 0.1
    dt_bias = torch.randn(HV) * 0.1
    g = -torch.exp(A_log) * torch.nn.functional.softplus(a + dt_bias)
    beta = torch.sigmoid(b)
    return q, k, v, a, b, A_log, dt_bias, g, beta


def run_kernel(kind, rows, acc, inp):
    q, k, v, a, b, A_log, dt_bias, g, beta = inp
    pool_arena, pool = make_pool()
    before = pool_arena.clone()
    _, idx = make_indices(rows)
    cu = torch.tensor([0, W, 2 * W], dtype=torch.int32)
    nacc = torch.tensor(acc, dtype=torch.int32)
    scale = K**-0.5
    if kind == "fused_recurrent":
        o, _ = fused_recurrent_gated_delta_rule_fwd(
            q=q[None].contiguous(),
            k=k[None].contiguous(),
            v=v[None].contiguous(),
            g=g[None].contiguous(),
            beta=beta[None].contiguous(),
            scale=scale,
            initial_state=pool,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=idx,
            num_accepted_tokens=nacc,
        )
    else:
        o, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            a=a[None].contiguous(),
            b=b[None].contiguous(),
            dt_bias=dt_bias,
            q=q[None].contiguous(),
            k=k[None].contiguous(),
            v=v[None].contiguous(),
            scale=scale,
            initial_state=pool,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=idx,
            num_accepted_tokens=nacc,
        )
    o = o.reshape(2 * W, HV, V)
    ref_o, ref_pool = gdn_reference(before[:P], rows, acc, q, k, v, g, beta, scale)
    return o, pool_arena, before, ref_o, ref_pool


def compare(tag, rows, acc, o, arena, before, ref_o, ref_pool, live_reqs):
    ok_o = True
    for n in live_reqs:
        sl = slice(n * W, n * W + W)
        if not torch.allclose(o[sl].double(), ref_o[sl], atol=TOL, rtol=TOL):
            ok_o = False
    check(f"{tag}: outputs of live requests match the reference", ok_o)
    pool_ok = torch.allclose(arena[:P].double(), ref_pool, atol=TOL, rtol=TOL)
    check(
        f"{tag}: state pool matches the reference (stores only to valid slots)", pool_ok
    )
    canary_ok = torch.equal(arena[P:], before[P:])
    check(f"{tag}: canary slots past the pool untouched", canary_ok)


SCENARIOS = [
    # tag, rows, num_accepted, requests whose outputs are defined
    ("A valid", [[1, 2, 3], [4, 5, 6]], [2, 3], [0, 1]),
    ("B num_accepted=0", [[1, 2, 3], [4, 5, 6]], [2, 0], [0, 1]),
    ("C num_accepted>W", [[1, 2, 3], [4, 5, 6]], [2, 4], [0, 1]),
    ("D store slot>=pool", [[1, 2, 3], [4, P + 1, 6]], [2, 1], [0, 1]),
    ("E init slot>=pool", [[1, 2, 3], [P + 1, 5, 6]], [2, 1], [0]),
]


def spec_suite(kind):
    print(f"== {kind}")
    inp = spec_inputs()
    for tag, rows, acc, live in SCENARIOS:
        try:
            o, arena, before, ref_o, ref_pool = run_kernel(kind, rows, acc, inp)
        except Exception as e:  # noqa: BLE001
            check(f"{kind}/{tag}: kernel ran", False, f"{type(e).__name__}: {e}")
            continue
        compare(f"{kind}/{tag}", rows, acc, o, arena, before, ref_o, ref_pool, live)


def packed_suite():
    print("== packed_decode")
    B = 3
    q = torch.randn(B, H, K) * 0.3
    k = torch.nn.functional.normalize(torch.randn(B, H, K), dim=-1)
    v = torch.randn(B, HV, V) * 0.3
    mixed = torch.cat([q.reshape(B, -1), k.reshape(B, -1), v.reshape(B, -1)], 1)
    a = torch.randn(B, HV)
    b = torch.randn(B, HV)
    A_log = torch.randn(HV) * 0.1
    dt_bias = torch.randn(HV) * 0.1
    g = -torch.exp(A_log) * torch.nn.functional.softplus(a + dt_bias)
    beta = torch.sigmoid(b)
    for tag, slots in (("A valid", [1, 2, 3]), ("P slot>=pool", [1, P + 1, 3])):
        pool_arena, pool = make_pool()
        before = pool_arena.clone()
        idx = torch.tensor(slots, dtype=torch.int32)
        out = torch.full((B, 1, HV, V), float("nan"))
        try:
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed.contiguous(),
                a=a.contiguous(),
                b=b.contiguous(),
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=pool,
                out=out,
                ssm_state_indices=idx,
            )
        except Exception as e:  # noqa: BLE001
            check(f"packed/{tag}: kernel ran", False, f"{type(e).__name__}: {e}")
            continue
        ref_pool = before[:P].double().clone()
        ok_o = True
        for n, s in enumerate(slots):
            if not 0 < s < P:
                if not torch.all(out[n] == 0):
                    ok_o = False
                continue
            for hv in range(HV):
                h = before[s, hv].double() * torch.exp(g[n, hv].double())
                kk = k[n, hv // (HV // H)].double()
                vv = (v[n, hv].double() - h @ kk) * beta[n, hv].double()
                h = h + torch.outer(vv, kk)
                ref = h @ (q[n, hv // (HV // H)].double() * K**-0.5)
                ref_pool[s, hv] = h
                if not torch.allclose(out[n, 0, hv].double(), ref, atol=TOL, rtol=TOL):
                    ok_o = False
        check(f"packed/{tag}: outputs match (zero for an invalid slot)", ok_o)
        check(
            f"packed/{tag}: state pool matches the reference",
            torch.allclose(pool_arena[:P].double(), ref_pool, atol=TOL, rtol=TOL),
        )
        check(
            f"packed/{tag}: canary slots past the pool untouched",
            torch.equal(pool_arena[P:], before[P:]),
        )


def main() -> int:
    spec_suite("fused_recurrent")
    spec_suite("fused_sigmoid_gating")
    packed_suite()
    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    if failed:
        print("FAILED:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
