# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from vllm_ascend.attention import indexer as indexer_module
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.device.device_op import BaseDeviceAdaptor

BASE_TOPK = 2048
MAX_ELIGIBLE_BATCH = 32
MAX_ELIGIBLE_S2 = 0x7FFFF800
NUM_CORES = 24
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _is_host_eligible(b_size: int, max_blocks: int, block_size: int = 128) -> bool:
    return 1 <= b_size <= MAX_ELIGIBLE_BATCH and block_size == 128 and 0 < max_blocks <= MAX_ELIGIBLE_S2 // block_size


def _classify_mid_seed(
    seq_lens_k: list[int],
    seq_lens_q: list[int] | None = None,
    s2_size: int = MAX_ELIGIBLE_S2,
) -> tuple[str, list[int] | None]:
    """Mirror QLI_ARCH22_Q_B8_MID_SEED_SELECTOR dispatch in quant_lightning_indexer.cpp."""
    if seq_lens_q is None:
        seq_lens_q = [6 * (i + 1) for i in range(len(seq_lens_k))]
    windows = 0
    long_rows = True
    known = True
    for i, raw_k in enumerate(seq_lens_k):
        if raw_k < 0 or raw_k > s2_size or seq_lens_q[i] != 6 * (i + 1):
            known = False
            long_rows = False
            break
        windows += (raw_k + 2047) // 2048
        known = known and (raw_k == 0 or raw_k >= 6)
        long_rows = long_rows and raw_k >= 32768
    if long_rows and windows >= 48:
        return "seed_six", None
    if known:
        offsets = [0]
        for n in seq_lens_k:
            # Four queries cover K-2 visible keys; the remaining two cover K.
            offsets.append(offsets[-1] + (n + 2045) // 2048)
            offsets.append(offsets[-1] + (n + 2047) // 2048)
        return "known", offsets
    return "seed_four", None


def _grid_setup(n: int, block_num: int = NUM_CORES) -> tuple[int, int, int]:
    size = n // block_num
    extra = n % block_num
    return size, extra, extra * (size + 1)


def _grid_id(grid: tuple[int, int, int], x: int) -> int:
    size, extra, end = grid
    return x // (size + 1) if x < end else extra + (x - end) // size


def _grid_start(grid: tuple[int, int, int], core: int) -> int:
    size, extra, _ = grid
    return size * core + (core if core < extra else extra)


def _verify_split_known(seq_lens_k: list[int], block_num: int = NUM_CORES) -> None:
    """Validate SplitKnown prefix-sum tiling and Process() LD merge bounds."""
    route, offsets = _classify_mid_seed(seq_lens_k)
    assert route == "known"
    assert offsets is not None
    b_size = len(seq_lens_k)
    tiles = offsets[2 * b_size]
    grid = _grid_setup(tiles, block_num)
    used_cores = min(block_num, tiles)

    # Every tile in [0, tiles) is owned by exactly one active core with valid coordinates.
    covered: list[int] = []
    for core in range(used_cores):
        first = _grid_start(grid, core)
        last = _grid_start(grid, core + 1) - 1
        assert first <= last < tiles
        group = 0
        while offsets[group + 1] <= first:
            group += 1
        start = (group // 2, group % 2, first - offsets[group])
        while offsets[group + 1] <= last:
            group += 1
        end = (group // 2, group % 2, last - offsets[group])
        assert start <= end
        assert 0 <= start[2] < offsets[2 * start[0] + start[1] + 1] - offsets[2 * start[0] + start[1]]
        assert 0 <= end[2] < offsets[2 * end[0] + end[1] + 1] - offsets[2 * end[0] + end[1]]
        for tile in range(first, last + 1):
            assert _grid_id(grid, tile) == core
        covered.extend(range(first, last + 1))
    assert covered == list(range(tiles))

    # Every request row satisfies either the empty-output owner or valid causal window bounds.
    for b, n in enumerate(seq_lens_k):
        is_empty = offsets[2 * b] == offsets[2 * b + 2]
        assert is_empty == (n == 0)
        if n <= BASE_TOPK:
            continue
        for row in range(6):
            group = 2 * b + int(row >= 4)
            begin = offsets[group]
            group_count = offsets[group + 1] - offsets[group]
            count = _ceil_div(n + row - 5, BASE_TOPK)
            assert 1 <= count <= group_count
            assert begin + count <= tiles
            first_core = _grid_id(grid, begin)
            last_core = _grid_id(grid, begin + count - 1)
            assert 0 <= first_core <= last_core < used_cores


def _make_dispatch_args(batch: int, tokens: int, seq_q: list[int] | None = None):
    shape = (tokens, 32, 128)
    query = torch.zeros(shape, dtype=torch.int8)
    weights = torch.ones((tokens, 32), dtype=torch.bfloat16)
    query_scale = torch.ones((tokens, 32), dtype=torch.float16)
    key = torch.empty((2, 128, 1, 128), dtype=torch.int8)
    key_scale = torch.ones((2, 128, 1, 1), dtype=torch.float16)
    block_table = torch.zeros((batch, 2), dtype=torch.int32)
    q_lens = torch.tensor(seq_q if seq_q is not None else [tokens] * batch, dtype=torch.int32)
    k_lens = torch.full((batch,), 256, dtype=torch.int32)
    return (
        query,
        query_scale,
        shape,
        weights,
        (key, key_scale),
        0,
        1,
        SimpleNamespace(block_table=block_table),
        q_lens,
        k_lens,
        True,
        False,
        True,
    )


@pytest.mark.parametrize(
    ("batch", "tokens", "seq_q", "expect_custom"),
    [
        (1, 1, [1], False),
        (2, 2, [1, 2], False),
        (2, 2, [0, 2], False),
        (2, 12, [6, 12], True),
        (1, 6, [6], True),
        (1, 2, [2], True),
        (1, 512, [512], True),
        (1, 1024, [1024], True),
    ],
)
@patch("vllm_ascend.device.device_op.torch_npu.npu_quant_lightning_indexer", create=True)
@patch.object(torch.ops._C_ascend, "glm54_quant_lightning_indexer", create=True)
def test_device_op_glm54_qli_dispatch_gate(custom, native, batch, tokens, seq_q, expect_custom):
    args = _make_dispatch_args(batch, tokens, seq_q)
    out = BaseDeviceAdaptor.indexer_select_post_process(*args, use_glm54_qli=True)
    if expect_custom:
        assert out is custom.return_value
        custom.assert_called_once()
        native.assert_not_called()
    else:
        assert out is native.return_value
        native.assert_called_once()
        custom.assert_not_called()


@patch("vllm_ascend.device.device_op.torch_npu.npu_quant_lightning_indexer", create=True)
@patch.object(torch.ops._C_ascend, "glm54_quant_lightning_indexer", create=True)
def test_device_op_glm54_qli_fallback_on_flag_and_layout(custom, native):
    args = _make_dispatch_args(1, 6, [6])

    # enable_custom_int8_qli=False disables use_glm54_qli.
    assert BaseDeviceAdaptor.indexer_select_post_process(*args, use_glm54_qli=False) is native.return_value
    assert BaseDeviceAdaptor.indexer_select_post_process(*args, topk=1024, use_glm54_qli=True) is native.return_value

    # Unsupported query dtype, head count, and non-contiguous query_scale.
    bad_q_dtype = (args[0].to(torch.float16), *args[1:])
    assert BaseDeviceAdaptor.indexer_select_post_process(*bad_q_dtype, use_glm54_qli=True) is native.return_value

    bad_q_heads = (
        torch.zeros((6, 16, 128), dtype=torch.int8),
        torch.ones((6, 16), dtype=torch.float16),
        (6, 16, 128),
        torch.ones((6, 16), dtype=torch.bfloat16),
        *args[4:],
    )
    assert BaseDeviceAdaptor.indexer_select_post_process(*bad_q_heads, use_glm54_qli=True) is native.return_value

    non_contig_args = (args[0], torch.ones((6, 64), dtype=torch.float16)[:, ::2], *args[2:])
    assert BaseDeviceAdaptor.indexer_select_post_process(*non_contig_args, use_glm54_qli=True) is native.return_value

    # Unsupported key dtype, inner key stride, inner key_scale stride, and batch mismatch.
    key, key_scale = args[4]
    bad_k_dtype = (*args[:4], (key.to(torch.float16), key_scale), *args[5:])
    assert BaseDeviceAdaptor.indexer_select_post_process(*bad_k_dtype, use_glm54_qli=True) is native.return_value

    bad_k_stride = torch.as_strided(
        torch.zeros((2, 256, 128), dtype=torch.int8),
        (2, 128, 1, 128),
        (256 * 128, 256, 128, 1),
    )
    bad_k_stride_args = (*args[:4], (bad_k_stride, key_scale), *args[5:])
    assert BaseDeviceAdaptor.indexer_select_post_process(*bad_k_stride_args, use_glm54_qli=True) is native.return_value

    bad_ks_stride = torch.as_strided(torch.ones((2, 256), dtype=torch.float16), (2, 128, 1, 1), (256, 2, 1, 1))
    bad_ks_args = (*args[:4], (key, bad_ks_stride), *args[5:])
    assert BaseDeviceAdaptor.indexer_select_post_process(*bad_ks_args, use_glm54_qli=True) is native.return_value

    bad_bt = SimpleNamespace(block_table=torch.zeros((2, 2), dtype=torch.int32))
    bad_bt_args = (*args[:7], bad_bt, *args[8:])
    assert BaseDeviceAdaptor.indexer_select_post_process(*bad_bt_args, use_glm54_qli=True) is native.return_value
    custom.assert_not_called()


@pytest.mark.parametrize(("flag", "expected"), [(True, True), (False, False), (None, False)])
def test_indexer_forwards_use_glm54_qli(monkeypatch, flag, expected):
    select_mock = Mock(return_value=torch.zeros((6, 1, BASE_TOPK), dtype=torch.int32))
    monkeypatch.setattr(indexer_module.DeviceOperator, "indexer_select_post_process", select_mock)

    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    indexer.use_pcp = False
    indexer._sharded_dcp = False
    indexer._sort_native_topk = False
    indexer.enable_sparse_li_c4 = False
    indexer.enable_sparse_li_mxfp8 = False
    indexer.enable_sparse_li_c8 = True
    indexer.use_torch_npu_lightning_indexer = True
    if flag is not None:
        indexer.use_glm54_qli = flag
    indexer.topk_tokens = BASE_TOPK
    indexer.k_cache = SimpleNamespace(kv_cache=(MagicMock(), MagicMock()))
    indexer.wk_weights_proj = MagicMock()
    indexer.wq_b = MagicMock()
    indexer._select_execution_paths = Mock(return_value=(None, False, False))
    indexer._gather_cache_inputs = Mock(side_effect=lambda k, s, m: (k, s, m.slot_mapping))
    weights = torch.ones((6, 32), dtype=torch.bfloat16)
    indexer.forward_k = Mock(return_value=(MagicMock(), MagicMock(), weights))
    indexer.write_cache = Mock()
    q = torch.zeros((6, 32, 128), dtype=torch.int8)
    q_scale = torch.ones((6, 32), dtype=torch.float16)
    indexer._forward_q = Mock(return_value=(q, q_scale, q.shape))

    lengths = torch.tensor([6], dtype=torch.int32)
    metadata = SimpleNamespace(
        cos=None,
        sin=None,
        slot_mapping=None,
        cache_scatter_indices=None,
        kv_gather_block_ids=None,
        num_actual_tokens=6,
        actual_seq_lengths_query=lengths,
        actual_seq_lengths_key=lengths,
        catlass_qli_requested=False,
        catlass_qli_pa128_graph=False,
        use_catlass_qli=False,
        catlass_qli_host_lengths=None,
        tilelang_qli_kv_length=None,
        build_native_qli_inputs=None,
    )
    hidden = torch.zeros((6, 16), dtype=torch.bfloat16)
    out = indexer.forward(hidden, hidden, hidden, metadata)
    assert out is select_mock.return_value
    assert select_mock.call_args.kwargs["use_glm54_qli"] is expected


def test_split_known_boundaries_and_negative_rejection():
    # n in 1..5 is rejected from known (falls back to seed_four); n in {0, 6} is accepted.
    for n in range(1, 6):
        route, offsets = _classify_mid_seed([n, 4096])
        assert (route, offsets) == ("seed_four", None)
    assert _classify_mid_seed([0, 0])[0] == "known"
    assert _classify_mid_seed([0, 6])[0] == "known"

    # Negative signed K (including INT32_MIN) must reject without unsigned wraparound.
    for bad_k in (-1, -6, INT32_MIN):
        route, offsets = _classify_mid_seed([4096, bad_k])
        assert (route, offsets) == ("seed_four", None)
    assert _classify_mid_seed([4096, 8192], s2_size=8191) == ("seed_four", None)
    assert _classify_mid_seed([4096, 8192], seq_lens_q=[6, 11]) == ("seed_four", None)

    # Host batch and s2Size overflow caps.
    assert _is_host_eligible(32, 64)
    assert not _is_host_eligible(33, 64)
    assert _is_host_eligible(2, 16_777_200)
    assert not _is_host_eligible(2, 16_777_201)
    assert MAX_ELIGIBLE_S2 == 16_777_200 * 128
    assert MAX_ELIGIBLE_S2 + BASE_TOPK - 1 == INT32_MAX
    assert _ceil_div(MAX_ELIGIBLE_S2, BASE_TOPK) * BASE_TOPK <= INT32_MAX
    assert _ceil_div(16_777_201 * 128, BASE_TOPK) * BASE_TOPK > INT32_MAX
    assert not _is_host_eligible(2, (INT32_MAX + 2) // 128)

    # Verify prefix-sum offsets around 2048 and 16384 causal window boundaries.
    for n in (*range(2048, 2052), *range(16384, 16390)):
        _verify_split_known([n, n])
        _verify_split_known([0, n])
        _verify_split_known([n, 0])

    # Leading, trailing, and interleaved zeros plus mixed lengths and max batch 32.
    _verify_split_known([0, 0])
    _verify_split_known([0, 0, 2049, 0, 16387, 0])
    _verify_split_known([0, 16384])
    _verify_split_known([16384, 65536])
    _verify_split_known([2048, 2049, 2050, 2051, 16384, 16386, 16387, 16389])
    _verify_split_known([6 if i % 3 == 0 else (0 if i % 3 == 1 else 2049 + i) for i in range(32)])


def _has_real_npu_qli() -> bool:
    try:
        import torch_npu

        if isinstance(torch_npu, Mock) or not getattr(torch_npu, "__file__", None):
            return False
        if isinstance(torch_npu.npu, Mock) or torch_npu.npu.is_available() is not True:
            return False

        from vllm_ascend.utils import enable_custom_op

        enable_custom_op()
        return hasattr(torch.ops._C_ascend, "glm54_quant_lightning_indexer")
    except (ImportError, AttributeError, RuntimeError, OSError):
        return False


@pytest.mark.skipif(not _has_real_npu_qli(), reason="Requires Atlas NPU with glm54_quant_lightning_indexer op")
@pytest.mark.parametrize(
    ("seq_q", "seq_k"),
    [
        ([1], [8192]),
        ([1, 1], [4096, 2048]),
        ([6, 6, 6, 6], [0, 4096, 0, 8192]),
        ([6, 6], [0, 16384]),
        ([6, 6], [16384, 65536]),
        ([6, 6, 6, 6, 6], [2049, 2050, 2051, 2052, 2053]),
        ([6, 6], [1, 5]),
        ([6, 6], [0, 0]),
        ([6] * 3, [32768] * 3),  # 48 windows select SeedSix.
        ([6, 1018], [4096, 4096]),
        *[([q], [8237]) for q in (512, 513, 514, 515, 8234, 8237)],
        *[([1024], [k]) for k in (512, 8193, 8237, 16493, 65719)],
        ([2051], [4100]),
        ([8191], [8192]),
        ([6, 16378], [16499, 16378]),
        ([6, 6, 8237], [500, 8250, 8237]),
        ([6, 996], [65725, 65719]),
        ([6, 8237], [0, 8237]),
        ([512], [16384]),
        ([512], [8192]),
        ([513], [8192]),
        ([607], [8192]),
        ([6] * 24, [4096 + (i % 4) * 2048 for i in range(24)]),
        ([6] * 32, [4096] * 32),
        ([6] * 33, [4096] * 33),
    ],
)
def test_npu_glm54_qli_matches_native(seq_q, seq_k):
    _check_npu_qli(seq_q, seq_k)


@pytest.mark.skipif(not _has_real_npu_qli(), reason="Requires Atlas NPU with glm54_quant_lightning_indexer op")
@pytest.mark.parametrize("poison", [float("nan"), float("inf")])
def test_npu_glm54_qli_poisoned_tail(poison):
    _check_npu_qli([1024], [8237], poison)


def _check_npu_qli(seq_q, seq_k, poison=None):
    import torch_npu

    torch.manual_seed(0)
    tokens = sum(seq_q)
    pages = [_ceil_div(k, 128) for k in seq_k]
    blocks = max(1, sum(pages))
    table = torch.zeros((len(seq_q), max(1, max(pages))), dtype=torch.int32)
    for b, end in enumerate(accumulate(pages)):
        table[b, : pages[b]] = torch.arange(end - pages[b], end, dtype=torch.int32)
    query = torch.randint(-64, 64, (tokens, 32, 128), dtype=torch.int8, device="npu")
    key = torch.randint(-64, 64, (blocks, 128, 1, 128), dtype=torch.int8, device="npu")
    weights = torch.randn((tokens, 32), dtype=torch.float16, device="npu")
    query_scale = torch.ones((tokens, 32), dtype=torch.float16, device="npu")
    key_scale = torch.ones((blocks, 128, 1), dtype=torch.float16, device="npu")
    if poison is not None:
        for k, end in zip(seq_k, accumulate(pages)):
            if k % 128:
                key[end - 1, k % 128 :] = 127
                key_scale[end - 1, k % 128 :] = poison
    cu_q = torch.tensor(list(accumulate(seq_q)), dtype=torch.int32, device="npu")
    kv_len = torch.tensor(seq_k, dtype=torch.int32, device="npu")
    block_table = table.to("npu")

    custom = torch.ops._C_ascend.glm54_quant_lightning_indexer(
        query, key, weights, query_scale, key_scale, cu_q, kv_len, block_table
    )
    if not any(seq_k):
        # Native can leave the output unwritten for an entirely empty batch on A3.
        assert (custom.cpu() == -1).all()
        return

    native = torch_npu.npu_quant_lightning_indexer(
        query=query,
        key=key,
        weights=weights,
        query_dequant_scale=query_scale,
        key_dequant_scale=key_scale,
        actual_seq_lengths_query=cu_q,
        actual_seq_lengths_key=kv_len,
        block_table=block_table,
        query_quant_mode=0,
        key_quant_mode=0,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=BASE_TOPK,
        sparse_mode=3,
        pre_tokens=torch.iinfo(torch.int64).max,
        next_tokens=torch.iinfo(torch.int64).max,
    )
    custom, native = custom.cpu(), native.cpu()
    start = 0
    for q, k in zip(seq_q, seq_k):
        end = start + q
        if k == 0:
            assert (custom[start:end] == -1).all()
            assert (native[start:end] == -1).all()
        # ShortKv writes ascending indices when effective_k = k + row - (q - 1) fits in top-k.
        split = start + min(q, max(0, q + BASE_TOPK - k))
        assert torch.equal(custom[start:split].sort(dim=-1).values, native[start:split].sort(dim=-1).values)
        assert torch.equal(custom[split:end], native[split:end])
        start = end
