# SPDX-License-Identifier: Apache-2.0
"""Admission estimates for one synchronized decode group in the D-first proxy."""

import json
import math
import time
from bisect import bisect_left
from dataclasses import dataclass

from prometheus_client.parser import text_string_to_metric_families

METRICS_INTERVAL = 2.0
METRICS_TTL = 3 * METRICS_INTERVAL
KV_USAGE = "vllm:kv_cache_usage_perc"
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
BYTES_PER_TOKEN = 4


def _text_length(text: str) -> int:
    # Avoid a tokenizer RPC on admission. This is only a hint for text/chat.
    return max(1, math.ceil(len(text.encode("utf-8")) / BYTES_PER_TOKEN))


@dataclass(frozen=True)
class DecodeLoad:
    sequences: int
    pages: int
    squared_pages: int
    reserved: int


def estimate_load(body: dict, block_size: int) -> DecodeLoad:
    """Round each sequence separately. Never use JSON sizes for token IDs."""
    prompt = body.get("prompt")
    if "messages" in body:
        text = json.dumps([body["messages"], body.get("tools")], ensure_ascii=False)
        lengths = [_text_length(text)]
    elif isinstance(prompt, list) and prompt and isinstance(prompt[0], (list, str)):
        lengths = [len(p) if isinstance(p, list) else _text_length(str(p)) for p in prompt]
    elif isinstance(prompt, list):
        lengths = [len(prompt)]
    else:
        lengths = [_text_length(str(prompt))]

    n = body.get("n")
    copies = n if type(n) is int and n > 0 else 1
    output = body.get("max_completion_tokens")
    if output is None:
        output = body.get("max_tokens")
    if type(output) is not int or output < 0:
        output = block_size

    def pages(tokens):
        return (tokens + block_size - 1) // block_size

    sizes = [pages(length) for length in lengths]
    return DecodeLoad(
        len(lengths) * copies,
        sum(sizes) * copies,
        sum(size * size for size in sizes) * copies,
        sum(pages(length + output) for length in lengths) * copies,
    )


def parse_metrics(text: str) -> dict:
    """Extract only the three scheduler gauges off the proxy event loop."""
    rows = {}
    lines = (line for line in text.splitlines() if line.startswith((KV_USAGE, RUNNING + "{", WAITING + "{")))
    for family in text_string_to_metric_families("\n".join(lines)):
        for sample in family.samples:
            if sample.name not in (KV_USAGE, RUNNING, WAITING):
                continue
            engine = sample.labels.get("engine")
            value = sample.value
            if not math.isfinite(value) or value < 0 or (sample.name == KV_USAGE and value > 1):
                continue
            rows.setdefault(engine, {})[sample.name] = value
    return rows


@dataclass
class RankState:
    sequences: int = 0
    pages: int = 0
    squared_pages: int = 0
    reserved: int = 0
    other_sequences: int = 0
    other_pages: int = 0
    expires: float = 0.0

    def update(self, load: DecodeLoad, sign: int):
        self.sequences += sign * load.sequences
        self.pages += sign * load.pages
        self.squared_pages += sign * load.squared_pages
        self.reserved += sign * load.reserved


class DecodeRouter:
    """Single event loop. Selection and reservation must never yield."""

    def __init__(self, ranks, buckets, capacity, block_size, headroom=0):
        if not buckets or buckets[0] <= 0 or sorted(set(buckets)) != list(buckets):
            raise ValueError("Decode graph buckets must be strictly increasing positive sequence counts")
        if ranks < 1 or block_size < 1 or headroom < 0 or capacity - headroom < block_size:
            raise ValueError("Invalid decode ranks, block size or KV budget")
        self.ranks = [RankState() for _ in range(ranks)]
        self.buckets = buckets
        self.block_size = block_size
        self.capacity = capacity
        self.budget = (capacity - headroom) // block_size

    def reserve(self, load: DecodeLoad) -> int:
        now = time.monotonic()
        for rank in self.ranks:
            if rank.expires <= now:
                rank.other_sequences = rank.other_pages = 0
        group_peak = max(rank.sequences + rank.other_sequences for rank in self.ranks)

        def cost(index):
            rank = self.ranks[index]
            sequences = rank.sequences + rank.other_sequences + load.sequences
            reserved = rank.reserved + rank.other_pages + load.reserved
            # A uniform MTP width multiplies every rank equally. Work in
            # sequences so the same comparison applies to MTP3, MTP5, etc.
            bucket = bisect_left(self.buckets, max(group_peak, sequences))
            # Sum estimates page traffic. L2 norm penalizes concentration
            # in a few long rows even when two ranks have equal totals.
            work = rank.pages + rank.other_pages + load.pages + math.isqrt(rank.squared_pages + load.squared_pages)
            return (
                max(0, reserved - self.budget),
                max(0, sequences - self.buckets[-1]),
                bucket,
                work,
                reserved,
                sequences,
            )

        chosen = min(range(len(self.ranks)), key=cost)
        self.ranks[chosen].update(load, 1)
        return chosen

    def release(self, index: int, load: DecodeLoad):
        self.ranks[index].update(load, -1)

    def observe(self, rows: dict, endpoint: int | None):
        """Map /metrics by engine on a shared endpoint, or by port on external DP."""
        if endpoint is not None and len(rows) != 1:
            raise ValueError("Expected one engine per external decode endpoint")
        updated = False
        for engine, row in rows.items():
            if endpoint is None and (not engine or not engine.isdecimal() or int(engine) >= len(self.ranks)):
                continue
            rank = self.ranks[endpoint if endpoint is not None else int(engine)]
            if KV_USAGE not in row:
                continue
            used = math.ceil(row[KV_USAGE] * self.capacity / self.block_size)
            active = int(row.get(RUNNING, 0)) + int(row.get(WAITING, 0))
            # Count only the excess over proxy-owned prompts. Keep the
            # output reservation and charge new arrivals between scrapes.
            rank.other_pages = max(0, used - rank.pages)
            rank.other_sequences = max(0, active - rank.sequences)
            rank.expires = time.monotonic() + METRICS_TTL
            updated = True
        if not updated:
            raise ValueError("Missing per-engine KV usage")
