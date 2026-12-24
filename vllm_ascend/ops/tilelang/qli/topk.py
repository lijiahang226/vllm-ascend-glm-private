# SPDX-License-Identifier: Apache-2.0

"""Plan and launch exact TopK selection independently of QLI scoring."""

from dataclasses import dataclass

TOPK = 2048
DIRECT_PARTITION = 4096
SORT_PARTITION = 16384
DIRECT_MAX_LENGTH = 32768
PIVOT_MIN_LENGTH = 49152
PIVOT_MAX_LENGTH = 4194304
PIVOT_LONG_LENGTH = 262144
PIVOT_MIN_TOKENS = 128
PIVOT_WORKSPACE_FLOATS = 32 + 4096 + 16384 * 2 + 256


@dataclass(frozen=True)
class SelectionPlan:
    strategy: str
    capacity: int
    rows: int
    candidate_words: int


def selection_plan(length: int, tokens: int, workspace_bytes: int) -> SelectionPlan:
    """Bound temporary storage by chunking query rows, independently of batch size."""
    if length <= DIRECT_MAX_LENGTH:
        strategy, partition = "direct", DIRECT_PARTITION
    elif PIVOT_MIN_LENGTH < length <= PIVOT_MAX_LENGTH and (length >= PIVOT_LONG_LENGTH or tokens >= PIVOT_MIN_TOKENS):
        strategy, partition = "pivot", SORT_PARTITION
    else:
        strategy, partition = "partition", SORT_PARTITION
    capacity = max(partition, (length + partition - 1) // partition * partition)
    if strategy == "direct":
        candidate_words = TOPK * 2
    elif strategy == "pivot":
        candidate_words = PIVOT_WORKSPACE_FLOATS
    else:
        candidate_words = capacity // partition * TOPK * 2
    row_bytes = (capacity + candidate_words) * 4
    rows = min(max(tokens, 1), max(1, workspace_bytes // row_bytes))
    return SelectionPlan(strategy, capacity, rows, candidate_words)


class TopK:
    """Prepared selection for a query chunk, sharing its caller's scratch storage."""

    def __init__(self, scores, workspace, strategy: str):
        self.scores = scores
        self.strategy = strategy
        # Import only the selected implementation; importing Indexer needs no NPU compiler.
        if strategy == "pivot":
            from .topk_pivot import PivotSelection

            self.select = PivotSelection(scores, workspace)
        else:
            self.candidates = workspace[: scores.shape[0]].view(scores.shape[0], -1, TOPK * 2)
            if strategy == "direct":
                from .topk_direct import compile_direct_select

                self.select = compile_direct_select()
            else:
                from .topk_partition import compile_merge_topk, compile_partition_topk

                self.select = compile_partition_topk()
                self.merge = compile_merge_topk()

    def __call__(self, query_start_loc, seq_lens, output, offset):
        if self.strategy == "direct":
            self.select(self.scores, self.candidates, query_start_loc, seq_lens, output, offset)
        elif self.strategy == "pivot":
            self.select(output, offset)
        else:
            self.select(self.scores, self.candidates)
            self.merge(self.candidates, output, offset)
