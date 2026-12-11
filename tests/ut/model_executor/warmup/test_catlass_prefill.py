# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from vllm_ascend.ascend_config import AscendWarmupConfig
from vllm_ascend.model_executor.warmup.catlass_prefill import warmup_catlass_prefill


def test_default_does_not_require_an_attention_backend():
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            ascend_config=SimpleNamespace(
                ascend_warmup_config=AscendWarmupConfig(),
                ascend_fusion_config=SimpleNamespace(
                    fusion_ops_catlass_qli=False, fusion_ops_catlass_qsfa=False, fusion_ops_catlass_qsmla_csa=False
                ),
            )
        )
    )
    # In particular this must work with enable_jit_warmup=False, without
    # examining model/cache/parallel configuration or importing CATLASS.
    warmup_catlass_prefill(worker)


@pytest.mark.parametrize("shapes", [[[]], [[0]], [[-1, 1024]]])
def test_rejects_invalid_query_lengths(shapes):
    with pytest.raises(ValueError, match="positive query lengths"):
        AscendWarmupConfig(catlass_prefill_warmup_shapes=shapes)


def test_keeps_mirrored_spans_and_independent_defaults():
    config = AscendWarmupConfig(catlass_prefill_warmup_shapes=[[1024, 1024]])
    assert config.catlass_prefill_warmup_shapes == [[1024, 1024]]
    config.catlass_prefill_warmup_shapes.append([128])
    assert AscendWarmupConfig().catlass_prefill_warmup_shapes == []
