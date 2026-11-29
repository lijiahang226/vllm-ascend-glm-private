# SPDX-License-Identifier: Apache-2.0

import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "op,batch,tokens,kv,backend,valid",
    [
        ("qli", 9, "mixed", 9, "tilelang", False),
        ("qli", 9, "mixed", 9, "ascend-c-v1", True),
        ("qli", 33, "31", 512, "tilelang", True),
        ("qli", 33, "32", 512, "tilelang", False),
        ("qli", 33, "32", 512, "ascend-c-v2", True),
        ("qli", 257, "mixed", 15, "tilelang", True),
        ("qli", 10000, "1", 2047, "tilelang", True),
        ("qli", 10001, "mixed", 15, "tilelang", False),
        ("qli", 33, "mixed", 14, "ascend-c-v1", False),
        ("qli", 33, "2", 2048, "tilelang", False),
        ("qsfa", 33, "mixed", 512, "tilelang", False),
    ],
)
def test_short_prefill_benchmark_arguments(tmp_path, op, batch, tokens, kv, backend, valid):
    script = Path(__file__).resolve().parents[3] / "benchmarks" / "benchmark_tilelang_sparse_decode.py"
    parse_args = runpy.run_path(str(script))["parse_args"]
    argv = [
        op,
        str(batch),
        tokens,
        str(kv),
        str(tmp_path / "run"),
        "--phase",
        "prefill",
        "--backend",
        backend,
        "--weight-dtype",
        "bfloat16",
    ]
    if valid:
        args = parse_args(argv)
        assert (args.batch, args.tokens, args.kv) == (batch, tokens, kv)
    else:
        with pytest.raises(SystemExit) as exc:
            parse_args(argv)
        assert exc.value.code == 2
