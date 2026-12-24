"""CATLASS DSL kernel and shared helper modules for quant_lightning_indexer.

Layering (bottom-up):
  - kv_prefetch.py        PA128 K/scale prefetch, L0B loading, DCP visible clipping
  - score_grouped.py      Grouped 6Q/12Q score kernel + shared Fixpipe helpers
  - score_4q.py           4Q BF16 decode score kernel
  - fused_score_topk.py   Fused score + on-chip radix TopK kernel
  - topk_radix.py         Standalone radix TopK kernel + shared TopK helpers
  - topk_stream.py        Shared streaming SIMD TopK with optional DCP score output
"""
