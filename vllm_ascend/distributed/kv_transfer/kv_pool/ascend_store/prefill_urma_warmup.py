"""Exercise the GLM54 layerwise KV transfer path before the P API is ready."""

import asyncio
import time
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send
from vllm.inputs import TokensPrompt
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

logger = init_logger(__name__)

PROMPT_TOKENS = 128 * 1024
WARMUP_TIMEOUT_SECONDS = 300


async def _generate(engine, data_parallel_rank: int, token_ids: list[int]) -> None:
    cache_salt = uuid4().hex
    prompt = TokensPrompt(prompt_token_ids=token_ids, cache_salt=cache_salt)
    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=0,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    output = None
    async for output in engine.generate(
        prompt,
        sampling_params,
        request_id=f"prefill-urma-warmup-{cache_salt}",
        data_parallel_rank=data_parallel_rank,
    ):
        pass
    if (
        output is None
        or not output.finished
        or len(output.outputs) != 1
        or len(output.outputs[0].token_ids) != 1
        or output.num_cached_tokens != 0
    ):
        raise RuntimeError("Expected one output token from a cold prefill")


async def _warmup(engine) -> None:
    tokenizer = engine.get_tokenizer()
    seed = tokenizer.encode("GLM prefill startup warmup. ", add_special_tokens=False)
    if not seed:
        raise RuntimeError("Could not tokenize the prefill warmup prompt")
    token_ids = (seed * ((PROMPT_TOKENS + len(seed) - 1) // len(seed)))[:PROMPT_TOKENS]
    for rank in range(engine.vllm_config.parallel_config.data_parallel_size):
        started = time.monotonic()
        logger.info(
            "Starting URMA prefill warmup: DP rank %d, %d prompt tokens",
            rank,
            len(token_ids),
        )
        try:
            await asyncio.wait_for(
                _generate(engine, rank, token_ids), WARMUP_TIMEOUT_SECONDS
            )
        except Exception:
            logger.exception("URMA prefill warmup failed on DP rank %d", rank)
        else:
            logger.info(
                "URMA prefill warmup completed on DP rank %d in %.1f s",
                rank,
                time.monotonic() - started,
            )


class PrefillUrmaWarmup:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "lifespan":
            await self.app(scope, receive, send)
            return

        async def send_when_warm(message: Message) -> None:
            if message["type"] == "lifespan.startup.complete":
                try:
                    await _warmup(scope["app"].state.engine_client)
                except Exception:
                    logger.exception("Could not start URMA prefill warmup")
            await send(message)

        await self.app(scope, receive, send_when_warm)
