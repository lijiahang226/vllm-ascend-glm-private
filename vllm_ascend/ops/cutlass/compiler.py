# SPDX-License-Identifier: Apache-2.0
"""Serialize CATLASS DSL compilation in a shared on-disk cache."""

import catlass.tla as tla
from catlass.execution import compile_option_for_launch, compile_option_from_kwargs
from filelock import FileLock


def compile_with_cache_lock(kernel, *args, **kwargs):
    # CATLASS writes lowering and compiler intermediates in the artifact cache.
    # Workers sharing the cache must finish those writes before another compiles.
    options = compile_option_for_launch(compile_option_from_kwargs(dict(kwargs)))
    options.cache_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(options.cache_dir / "vllm-ascend-catlass.lock")):
        return tla.compile(kernel, *args, **kwargs)
