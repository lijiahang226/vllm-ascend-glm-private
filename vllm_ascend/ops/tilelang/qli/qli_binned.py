# SPDX-License-Identifier: Apache-2.0
"""Pack heterogeneous 16K decode requests into a bounded number of score launches."""

import torch


class BinnedQueries:
    @classmethod
    def for_groups(cls, groups, rows, capacity, device):
        if rows > 2 * capacity or len(groups) < 6:
            return None
        # For small groups, fewer launches outweigh modest left padding. Keep
        # the finer bins as a fallback for workloads dominated by short requests.
        layouts = [(1, 4, 8, 15)]
        if rows <= capacity:
            coarse = (8, 15) if rows <= 128 else (4, 10, 15)
            layouts.insert(0, coarse)
        for widths in layouts:
            bins = {}
            padded_rows = 0
            for tokens, requests, starts in groups:
                width = next(size for size in widths if size >= tokens)
                bins.setdefault(width, []).extend(zip(requests, starts, [tokens] * len(requests)))
                padded_rows += width * len(requests)
            if max(bins) > capacity or 2 * padded_rows > 3 * rows or (rows <= capacity and padded_rows > capacity):
                continue
            launches = sum((len(group) - 1) // (capacity // width) + 1 for width, group in bins.items())
            if len(groups) - launches >= 3:
                return cls(bins, rows, device, capacity)
        return None

    def __init__(self, bins, rows, device, capacity):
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
            # Split at request boundaries to preserve causal positions and the
            # existing score-workspace bound, even with a larger packed input.
            per_launch = capacity // width
            for start in range(first_request, len(requests), per_launch):
                stop = min(start + per_launch, len(requests))
                row = first_row + (start - first_request) * width
                self.runs.append((width, slice(start, stop), slice(row, row + (stop - start) * width)))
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
