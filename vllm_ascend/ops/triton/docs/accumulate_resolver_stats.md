# accumulate_resolver_stats

On arch22, each HiSparse resolver writes eight contiguous int32 fields per row.
This kernel adds the sums of columns 1 and 2 to the existing two int64 counters.
One program processes the rows in tiles of 256 and masks the last tile. The
caller orders all updates to a counter on the same stream. There is no atomic
update across streams. The reduction uses int64 before summation and stores
directly to the counters to avoid a temporary on each copy stream.

The single-card test in test_hisparse.py checks repeated accumulation against
PyTorch, including partial tiles, multiple tiles and totals above 32 bits.
