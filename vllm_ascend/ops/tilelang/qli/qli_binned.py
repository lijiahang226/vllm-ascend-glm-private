# SPDX-License-Identifier: Apache-2.0
"""Batch small, heterogeneous 16K decode requests into at most four launches of the score kernel."""

import torch


class BinnedQueries:
    @classmethod
    def for_groups(cls, groups, rows, capacity, device):
        if rows > capacity or len(groups) < 6:
            return None
        bins = {}
        padded_rows = 0
        for tokens, requests, starts in groups:
            width = next(size for size in (1, 4, 8, 15) if size >= tokens)
            bins.setdefault(width, []).extend(zip(requests, starts, [tokens] * len(requests)))
            padded_rows += width * len(requests)
        if padded_rows > capacity or 2 * padded_rows > 3 * rows or len(groups) - len(bins) < 3:
            return None
        return cls(bins, rows, device)

    def __init__(self, bins, rows, device):
        requests, inputs, outputs = [], [], [0] * rows
        self.runs = []
        for width, members in sorted(bins.items()):
            first_request, first_row = len(requests), len(inputs)
            for request, start, tokens in sorted(members):
                requests.append(request)
                # Left padding preserves the kernel's causal cutoff for every live row.
                inputs.extend([start] * (width - tokens))
                outputs[start : start + tokens] = range(len(inputs), len(inputs) + tokens)
                inputs.extend(range(start, start + tokens))
            self.runs.append((width, slice(first_request, len(requests)), slice(first_row, len(inputs))))
        self.request_ids = None
        if requests != list(range(len(requests))):
            self.request_ids = torch.tensor(requests, device=device, dtype=torch.long)
        self.input_ids = torch.tensor(inputs, device=device, dtype=torch.long)
        self.output_ids = torch.tensor(outputs, device=device, dtype=torch.long)
        self.packed = torch.empty((len(inputs), 2048), dtype=torch.int32, device=device)
        self.score_rows = max(rows.stop - rows.start for _, _, rows in self.runs)

    def run(self, indexer, q, k, qs, w, ks, table, output):
        if self.request_ids is not None:
            table = table.index_select(0, self.request_ids)
        query = q.view(torch.uint8).index_select(0, self.input_ids).view(q.dtype)
        weights = w.index_select(0, self.input_ids)
        scales = qs.index_select(0, self.input_ids)
        for width, requests, rows in self.runs:
            indexer._score_select(
                query[rows], k, scales[rows], weights[rows], ks, table[requests], width, self.packed[rows]
            )
        torch.index_select(self.packed, 0, self.output_ids, out=output)
        return output.view(-1, 1, 2048)
