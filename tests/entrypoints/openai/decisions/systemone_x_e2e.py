# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end check of /v1/systemone's x_read_setup (SGLang's System One read
setups) against a live vLLM server.

    python3 systemone_x_e2e.py http://127.0.0.1:12350

Standard library only. Sends about 25 small requests, the largest reading one
question in 4 orders. Exits non-zero if any check fails. Assumes the server
runs with the built-in reads config (no --decision-reads-config): a single raw
read by default and at most 8 orders per question.

Every read is one engine request that generates one token, so a response's
usage.output_tokens is the number of reads it made.
"""

import json
import math
import sys
import traceback
import urllib.error
import urllib.request

# Probabilities of two separate requests are compared with this much slack:
# a request's reads reach the engine as separate calls and may run in one
# step or several, and the kernels' numerics depend on the batch they run in
# (autotuned GEMM tactics by size, MoE expert grouping). On ThinkingCap,
# repeats of one request moved by up to 0.065 between groupings (2026-12-02),
# with or without host-hashed PLE ids.
TOLERANCE = 0.1

RAW = {
    "choice_orders": "rotations",
    "choice_max_orders": 1,
    "choice_name_variants": False,
    "noul_orders": 1,
    "noul_case_variants": False,
}
LABEL_FREE = {
    "choice_orders": "williams",
    "choice_max_orders": 3,
    "choice_name_variants": True,
    "noul_orders": 2,
    "noul_case_variants": True,
}
STATE = {
    "ticket": "I was charged twice for my subscription this month and the "
    "app keeps crashing when I open the billing page. Please fix this today.",
    "customer": {"tier": "gold", "language": "English"},
}
QUESTIONS = {
    "urgent": {
        "type": "noul",
        "instructions": "Does the customer need an answer today?",
        "criteria": {"true": "they ask for a fix today", "false": "no deadline"},
    },
    "team": {
        "type": "choice",
        "instructions": "Which team should handle the ticket?",
        "criteria": {
            "billing": "payments and charges",
            "technical": "bugs and crashes",
            "sales": None,
            "shipping": "deliveries",
        },
    },
    "mood": {
        "type": "score",
        "instructions": "How upset is the customer?",
        "criteria": ["calm", "annoyed", "angry"],
    },
}
THREE_TEAMS = {
    "type": "choice",
    "instructions": "Which team should handle the ticket?",
    "criteria": {
        "billing": "payments and charges",
        "technical": "bugs and crashes",
        "sales": "new plans and upgrades",
    },
}


class CheckFailed(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


class Server:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        with urllib.request.urlopen(self.base + "/v1/models", timeout=60) as r:
            self.model = json.loads(r.read())["data"][0]["id"]

    def post(self, body: dict) -> tuple[int, dict]:
        request = urllib.request.Request(
            self.base + "/v1/systemone",
            data=json.dumps({"model": self.model, **body}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def ok(self, questions: dict, **extra) -> dict:
        status, body = self.post({"state": STATE, "questions": questions, **extra})
        check(status == 200, f"expected 200, got {status}: {body}")
        check_answers(body, questions)
        return body

    def refused(self, questions: dict, **extra) -> str:
        status, body = self.post({"state": STATE, "questions": questions, **extra})
        check(status == 400, f"expected 400, got {status}: {body}")
        return str(body.get("error", {}).get("message", body))


def expected_reads(question: dict, setup: dict) -> int:
    if question["type"] == "noul":
        return setup["noul_orders"]
    if question["type"] == "choice":
        options = len(question["criteria"])
        most = setup["choice_max_orders"]
        return options if most == "all" else min(options, most)
    return 1


def check_answers(body: dict, questions: dict) -> None:
    """Invariants of every answer, whatever its reads."""
    check(list(body["answers"]) == list(questions), "answers keep request order")
    for qid, answer in body["answers"].items():
        question = questions[qid]
        check(answer["type"] == question["type"], f"{qid}: type")
        check(
            not [key for key in answer if key.startswith("x_")],
            f"{qid}: answers carry no x_ fields: {sorted(answer)}",
        )
        p = answer["probabilities"]
        check(
            abs(math.fsum(p.values()) - 1.0) <= 1e-9,
            f"{qid}: probabilities sum to {math.fsum(p.values())}",
        )
        check(all(0.0 <= v <= 1.0 for v in p.values()), f"{qid}: probability range")
        mass = body["diagnostics"][qid]["label_mass"]
        check(0.0 < mass <= 1.0 + 1e-9, f"{qid}: label_mass {mass}")
        check(
            abs(answer["confidence"] - max(p.values()) * mass) <= 1e-12,
            f"{qid}: confidence is the top probability times the label mass",
        )
        if question["type"] == "noul":
            check(answer["noul"] == p["yes"], f"{qid}: noul is P(yes)")
        if question["type"] == "choice":
            check(list(p) == list(question["criteria"]), f"{qid}: option names")
            check(answer["choice"] == max(p, key=p.get), f"{qid}: choice is argmax")
        if question["type"] == "score":
            score = math.fsum(int(k) * v for k, v in p.items())
            check(abs(answer["score"] - score) <= 1e-12, f"{qid}: expected level")


def max_difference(a: dict, b: dict) -> float:
    """The largest probability difference between two answers' options."""
    p, q = a["probabilities"], b["probabilities"]
    return max(abs(p[name] - q[name]) for name in p)


def test_default_is_the_raw_read(server: Server) -> None:
    default = server.ok(QUESTIONS)
    raw = server.ok(QUESTIONS, x_read_setup=RAW)
    for body in (default, raw):
        check(
            body["usage"]["output_tokens"] == len(QUESTIONS),
            f"one read per question: {body['usage']}",
        )
    check(
        default["usage"]["input_tokens"] == raw["usage"]["input_tokens"],
        "the default and RAW read the same prompts",
    )
    for qid in QUESTIONS:
        gap = max_difference(default["answers"][qid], raw["answers"][qid])
        print(f"  {qid}: default vs x_read_setup RAW differ by {gap:.2e}")
        check(gap <= TOLERANCE, f"{qid}: default read differs from RAW by {gap}")


def test_read_counts_follow_the_setup(server: Server) -> None:
    for setup in (
        LABEL_FREE,
        {**LABEL_FREE, "choice_orders": "rotations"},
        {**LABEL_FREE, "choice_max_orders": "all", "noul_orders": 1},
        {**RAW, "noul_orders": 2},
    ):
        body = server.ok(QUESTIONS, x_read_setup=setup)
        reads = sum(expected_reads(q, setup) for q in QUESTIONS.values())
        check(
            body["usage"]["output_tokens"] == reads,
            f"{reads} reads for {setup}, usage {body['usage']}",
        )


def test_all_rotations_are_invariant_to_a_cyclic_shift(server: Server) -> None:
    criteria = list(THREE_TEAMS["criteria"].items())
    shifted = {**THREE_TEAMS, "criteria": dict(criteria[1:] + criteria[:1])}
    setup = {**RAW, "choice_max_orders": "all"}
    bodies = [server.ok({"q": q}, x_read_setup=setup) for q in (THREE_TEAMS, shifted)]
    for body in bodies:
        # A 3-option choice read in every rotation is read 3 times.
        check(body["usage"]["output_tokens"] == 3, f"3 reads: {body['usage']}")
    gap = max_difference(bodies[0]["answers"]["q"], bodies[1]["answers"]["q"])
    print(f"  all rotations, shifted option order: differ by {gap:.2e}")
    check(gap <= TOLERANCE, f"all rotations depend on the option order by {gap}")
    check(
        bodies[0]["answers"]["q"]["choice"] == bodies[1]["answers"]["q"]["choice"],
        "the same choice",
    )
    # For contrast: a single read sees the options in one order only.
    raw = [server.ok({"q": q}) for q in (THREE_TEAMS, shifted)]
    single = max_difference(raw[0]["answers"]["q"], raw[1]["answers"]["q"])
    print(f"  single read, shifted option order: differ by {single:.2e}")


def test_cap_refusal(server: Server) -> None:
    many = {
        "type": "choice",
        "instructions": "Which option?",
        "criteria": {f"option {i}": None for i in range(12)},
    }
    message = server.refused(
        {"q": many}, x_read_setup={**RAW, "choice_max_orders": "all"}
    )
    check(
        message.startswith(
            "question 'q': x_read_setup reads its 12 options in 12 orders, "
            "but this server allows at most 8"
        ),
        f"cap refusal: {message}",
    )
    body = server.ok({"q": many}, x_read_setup={**RAW, "choice_max_orders": 4})
    check(body["usage"]["output_tokens"] == 4, "4 of 12 orders read")


def test_refusals(server: Server) -> None:
    noul = QUESTIONS["urgent"]
    calibration = {"type": "temperature", "temperature": 2.0}
    cases = {
        # SGLang extensions this server does not take: refused, not ignored.
        "x_calibration": ({"q": {**noul, "x_calibration": calibration}}, {}),
        "x_return_reads": ({"q": noul}, {"x_return_reads": True}),
        "x_future": ({"q": noul}, {"x_future": True}),
        "x_question_future": ({"q": {**noul, "x_question_future": 1}}, {}),
        "x_setup_future": ({"q": noul}, {"x_read_setup": {**RAW, "x_setup_future": 1}}),
        # Read setups must be complete and valid.
        "choice_orders": ({"q": noul}, {"x_read_setup": {"noul_orders": 2}}),
        "noul_orders": ({"q": noul}, {"x_read_setup": {**RAW, "noul_orders": 3}}),
        "choice_max_orders": (
            {"q": noul},
            {"x_read_setup": {**RAW, "choice_max_orders": 0}},
        ),
    }
    for field, (questions, extra) in cases.items():
        message = server.refused(questions, **extra)
        check(field in message, f"the refusal names {field}: {message}")


def main() -> int:
    server = Server(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:12350")
    print(f"{server.base}: model {server.model}")
    failed = 0
    for test in (
        test_default_is_the_raw_read,
        test_read_counts_follow_the_setup,
        test_all_rotations_are_invariant_to_a_cyclic_shift,
        test_cap_refusal,
        test_refusals,
    ):
        try:
            test(server)
        except CheckFailed as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e}")
        except Exception:
            failed += 1
            print(f"ERROR {test.__name__}:")
            traceback.print_exc()
        else:
            print(f"PASS {test.__name__}")
    print("all passed" if not failed else f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
