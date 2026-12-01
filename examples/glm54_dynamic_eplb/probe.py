# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Drive an existing vLLM service; compare precision and migration evidence separately.

Use fresh OFF and ON server processes with identical weights and decoding settings.
Capture OFF first. Run traffic on ON, check its fresh rank-0 worker log, then
capture ON. The client cannot toggle or discover server EPLB via the HTTP API.
Exit 0: selected check passed; 1: mismatch/insufficient migration evidence;
2: invalid input, HTTP failure, or unusable artifact. The client requires the regex package.
"""

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import regex as re

PROMPTS = (
    "The first four prime numbers are",
    "Complete the sequence: January, February, March,",
    "请用一句话说明为什么会有昼夜交替：",
    "def square(x):\n    return",
)
CAPTURE_TOKENS = 8
COMMIT = "Ascend async EPLB cycle committed: model="
# Exact baseline formats (patch_eplb._wrap_async_worker). A planner or HIXL
# timing line is never a commit. Do not infer rank transfers from changed layers.
COMMIT_FIELDS = re.compile(
    # A model path may contain spaces; never swallow a malformed key=value statistic as part of it.
    r"(?P<model>\S+(?: +(?!\w+=)\S+)*)"
    r"(?: mean=\S+ p95=\S+ changed_layers=(?P<layers>\d+))?"
    r"(?: rank_transfers=(?P<ranks>\d+))?(?: cross_node_transfers=(?P<nodes>\d+))?"
)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def generate(args, prompt, *, capture=False):
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": CAPTURE_TOKENS if capture else args.max_tokens,
        "temperature": 0,
        "seed": 0,
        "ignore_eos": True,
    }
    if capture:
        payload.update(logprobs=1, return_token_ids=True)
    request = Request(
        args.base_url.rstrip("/") + "/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=args.timeout) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}: {exc.read(1024).decode(errors='replace')}") from exc
    if data["model"] != args.model or len(data["choices"]) != 1:
        raise ValueError("unexpected model or choice count")
    choice = data["choices"][0]
    count = data["usage"]["completion_tokens"]
    if type(count) is not int or count <= 0 or choice["finish_reason"] not in ("length", "stop"):
        raise ValueError(f"invalid completion: {count=} finish_reason={choice['finish_reason']!r}")
    if not capture:
        return count
    sample = {
        "prompt": prompt,
        "token_ids": choice["token_ids"],
        "logprobs": choice["logprobs"]["token_logprobs"],
    }
    if count != CAPTURE_TOKENS:
        raise ValueError(f"expected {CAPTURE_TOKENS} generated tokens, got {count}")
    validate_sample(sample, prompt)
    return sample


def validate_sample(sample, prompt):
    ids, scores = sample["token_ids"], sample["logprobs"]
    if sample["prompt"] != prompt:
        raise ValueError("fixed prompt or order mismatch")
    if not isinstance(ids, list) or len(ids) != CAPTURE_TOKENS or not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError("missing or invalid generated token IDs")
    if (
        not isinstance(scores, list)
        or len(scores) != len(ids)
        or not all(type(v) in (float, int) and math.isfinite(v) and v <= 0 for v in scores)
    ):
        raise ValueError("missing or invalid selected-token logprobs")


def capture(args):
    if args.output.exists():
        raise ValueError(f"refusing to overwrite {args.output}; choose a fresh artifact")
    started = utc_now()
    samples = [generate(args, prompt, capture=True) for prompt in PROMPTS]
    report = {
        "schema": 1,
        "mode": args.mode,
        "model": args.model,
        "base_url": args.base_url,
        "started_utc": started,
        "finished_utc": utc_now(),
        "samples": samples,
    }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")
    return {"passed": True, "capture": str(args.output), "mode": args.mode, "samples": len(samples)}


def traffic(args):
    # Repeated domain-biased requests aim for skew. Vary the first tokens so
    # prefix caching cannot eliminate the entire prefill. Long decodes give
    # the async worker foreground steps to consume changed layers.
    def one(index):
        prompt = f"Exercise {index}: " + ("1, 2, 3, 4, 5; " * 24) + "continue the sequence:"
        return generate(args, prompt)

    started = utc_now()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        tokens = sum(pool.map(one, range(args.requests)))
    return {
        "passed": True,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "completion_tokens": tokens,
        "started_utc": started,
        "finished_utc": utc_now(),
        "note": "traffic completion does not prove migration",
    }


def load_capture(path, mode):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["schema"] != 1 or report["mode"] != mode or not report["model"]:
        raise ValueError(f"invalid {mode} capture header: {path}")
    samples = report["samples"]
    if not isinstance(samples, list) or len(samples) != len(PROMPTS):
        raise ValueError(f"incomplete {mode} capture: {path}")
    for sample, prompt in zip(samples, PROMPTS):
        validate_sample(sample, prompt)
    return report


def compare(args):
    off = load_capture(args.off, "off")
    on = load_capture(args.on, "on")
    if off["model"] != on["model"]:
        raise ValueError("OFF/ON served model mismatch")
    failures = []
    max_delta = 0.0
    compared = 0
    for idx, (left, right) in enumerate(zip(off["samples"], on["samples"])):
        for pos, (a, b) in enumerate(zip(left["token_ids"], right["token_ids"])):
            if a != b:
                failures.append({"sample": idx, "position": pos, "off_id": a, "on_id": b})
                break  # Subsequent logprobs would be conditioned on different prefixes.
            delta = abs(left["logprobs"][pos] - right["logprobs"][pos])
            max_delta = max(max_delta, delta)
            compared += 1
            if delta > args.atol:
                failures.append({"sample": idx, "position": pos, "abs_delta": delta})
    return {
        "passed": not failures,
        "model": off["model"],
        "compared_logprobs": compared,
        "atol": args.atol,
        "max_abs_delta": max_delta if compared else None,
        "failures": failures,
    }


def classify_line(line, log_model):
    if line.startswith("{"):
        try:
            line = json.loads(line).get("message")
        except json.JSONDecodeError:
            return None, None
        if not isinstance(line, str) or len(line.splitlines()) != 1:
            return None, None
        line = ANSI.sub("", line).strip()
    prefix, marker, fields = line.partition(COMMIT)
    if marker:
        match = COMMIT_FIELDS.fullmatch(fields)
        if not match or not (not prefix.strip() or prefix.rstrip().endswith(("]", "INFO"))):
            return "unrecognized_commit_line", None
        if log_model and match["model"] != log_model:
            return "other_model", None
        # There are only three baseline formats: model only; model + ranks;
        # or the full layer/rank/node triplet (never combine different lines).
        if (match["layers"] is None) != (match["nodes"] is None) or (match["layers"] and not match["ranks"]):
            return "unrecognized_commit_line", None
        ranks, nodes = int(match["ranks"] or 0), int(match["nodes"] or 0)
        if nodes > ranks or (match["layers"] is not None and int(match["layers"]) == 0):
            return "invalid_counts", match["model"]
        if nodes:
            return "committed_cross_node", match["model"]
        if ranks:
            return "committed_cross_rank", match["model"]
        return "committed_no_rank_transfer_proof", match["model"]
    if "eplb" in line.lower() or "stair" in line.lower():
        # Hints only; baseline's unchanged-map branch can be silent.
        if re.search(r"\b(skip\w*|unchanged|no change)\b", line, re.I):
            return "skip_hint", None
        if re.search(r"\b(plan\w*|candidate)\b", line, re.I):
            return "plan_hint", None
    return None, None


def group_evidence(logs, log_model, require_cross_node):
    counts = Counter()
    examples = {}
    models = set()
    for path in logs:
        with path.open(encoding="utf-8", errors="replace") as lines:
            for number, raw in enumerate(lines, 1):
                line = ANSI.sub("", raw).strip()
                kind, model = classify_line(line, log_model)
                if kind is None:
                    continue
                if model is not None:
                    models.add(model)
                counts[kind] += 1
                examples.setdefault(kind, {"file": str(path), "line": number, "message": line[:1000]})
    verified = counts["committed_cross_node"] or (not require_cross_node and counts["committed_cross_rank"])
    return {
        "passed": bool(verified) and len(models) == 1,
        "logs": [str(path) for path in logs],
        "require_cross_node": require_cross_node,
        "models": sorted(models),
        "matched_lines": dict(counts),
        "first_example": examples,
        "criterion": "Fresh ON worker log: one model, acknowledged commit and positive rank transfers; "
        "cross-node checks additionally require positive cross_node_transfers on the same line.",
    }


def evidence(args):
    if args.logs and not (args.producer_log or args.consumer_log):
        return {"scope": "single_group", **group_evidence(args.logs, args.log_model, args.require_cross_node)}
    if args.logs or not (args.producer_log and args.consumer_log):
        raise ValueError(
            "use positional logs for ONE group, or both --producer-log and --consumer-log without positionals"
        )
    if any(p.samefile(d) for p in args.producer_log for d in args.consumer_log):
        raise ValueError("producer and consumer must not share a log file")
    roles = {
        role: group_evidence(logs, args.log_model, args.require_cross_node)
        for role, logs in (("producer", args.producer_log), ("consumer", args.consumer_log))
    }
    return {"scope": "producer_consumer", "passed": all(group["passed"] for group in roles.values()), "roles": roles}


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    cap = subs.add_parser("capture", help="capture fixed greedy completions into a new JSON file")
    load = subs.add_parser("traffic", help="drive real prefill/decode, not a migration verdict")
    for sub in (cap, load):
        sub.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI API base ending in /v1")
        sub.add_argument("--model", default="glm54", help="served model name (same for OFF and ON)")
        sub.add_argument("--timeout", type=positive_int, default=300, help="per request in seconds")
    cap.add_argument("--mode", choices=("off", "on"), required=True, help="label, not a server config switch")
    cap.add_argument("--output", type=Path, required=True)
    load.add_argument("--requests", type=positive_int, default=32)
    load.add_argument("--concurrency", type=positive_int, default=2)
    load.add_argument("--max-tokens", type=positive_int, default=128)
    cmp = subs.add_parser("compare", help="require identical token IDs and bounded selected-token logprob error")
    cmp.add_argument("--off", type=Path, required=True)
    cmp.add_argument("--on", type=Path, required=True)
    cmp.add_argument("--atol", type=float, required=True, help="pre-agreed absolute logprob tolerance")
    ev = subs.add_parser("evidence", help="check THIS ON run's worker logs, never old or concatenated runs")
    ev.add_argument("logs", type=Path, nargs="*", help="single instance group only; not proof for both P and D")
    for role in ("producer", "consumer"):
        ev.add_argument(
            f"--{role}-log",
            type=Path,
            nargs="+",
            action="extend",
            metavar="LOG",
            help=f"fresh {role}-only logs; supply both role options for P/D evidence",
        )
    ev.add_argument("--require-cross-node", action="store_true")
    ev.add_argument("--log-model", help="exact logged model= value (not necessarily the HTTP alias)")
    args = parser.parse_args(argv)
    if args.action == "compare" and (not math.isfinite(args.atol) or args.atol < 0):
        parser.error("--atol must be finite and nonnegative")
    try:
        if args.action in ("capture", "traffic"):
            url = urlsplit(args.base_url)
            if url.scheme not in ("http", "https") or not url.netloc or not url.path.rstrip("/").endswith("/v1"):
                raise ValueError("--base-url must be an HTTP(S) URL ending in /v1")
        result = {"capture": capture, "traffic": traffic, "compare": compare, "evidence": evidence}[args.action](args)
    except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"{args.action} failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
