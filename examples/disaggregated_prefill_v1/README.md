# Load balance proxy session affinity

The `load_balance_proxy_server_example.py` proxy can keep a multi-turn
conversation on the same prefill endpoint to reuse its prefix cache. Enable
this optional policy with `--enable-prefill-affinity`:

```bash
python load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 9000 --workers 2 \
  --prefiller-hosts 127.0.0.1 127.0.0.1 \
  --prefiller-ports 8100 8101 \
  --decoder-hosts 127.0.0.1 127.0.0.1 \
  --decoder-ports 8200 8201 \
  --enable-prefill-affinity
```

Without the flag, the existing load-based scheduling policy remains unchanged.
Decode scheduling remains load based with either policy.

## Conversation identity

When affinity is enabled, the proxy identifies the conversation in this order:

1. The `X-Session-Id` HTTP header, if nonempty. It overrides the forwarded
   request body's `user` field.
2. A nonempty string in the OpenAI-compatible `user` field.
3. The first `user` message and any preceding `system` or `developer` messages.

The model name is included in every identity. The fallback uses canonical JSON,
including structured message content; later messages and sampling parameters
do not affect it. Requests without an identity use load-based scheduling.
For `/v1/completions`, provide an explicit session ID to enable affinity.

Agent clients should send a stable ID for each task, agent branch and sample:

```bash
curl http://localhost:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: run-123:task-456:agent-0:sample-0' \
  -d '{"model":"your-model","messages":[{"role":"user","content":"Fix this bug"}]}'
```

Keep the ID unchanged across tool calls, subsequent turns and request retries.
Use a different ID for independent tasks, branches or samples. Prefer explicit
IDs if the agent compacts history or rewrites its initial instructions. Do not
use one shared `user` value for every conversation: it would pin them all to
one endpoint. Without explicit IDs, identical initial messages and instructions
share an affinity key.

## Routing behavior and limits

The proxy uses SHA256 rendezvous hashing over the conversation key and each
registered prefill `host:port`, selecting the highest score. Register individual
DP rank endpoints to obtain rank-level affinity; a load balancer hiding multiple
ranks behind one endpoint cannot provide this guarantee. Selection is stable
across proxy workers and restarts while the endpoint set is unchanged. Removing
an endpoint remaps only its conversations; adding one may attract conversations
from existing endpoints. Endpoints marked for removal are excluded immediately.
If no eligible prefill endpoints remain, assignment fails.

Affinity does not move a conversation away from a busy prefill endpoint, so it
can trade load balance for cache reuse. It does not reserve cache space or
guarantee hits after eviction, service restart or prompt-prefix changes. Decode
requests still use the existing KV-transfer flow and load-based scheduler.

## DP routing for the D-first layerwise proxy

The layerwise proxy can choose a decode rank **before** Mooncake binds KV.
Use one proxy process per synchronized DP group. Enable the policy by setting
both `--decode-kv-capacity` and `--decode-graph-buckets`. With neither option,
the proxy keeps its existing request-byte policy and does not poll metrics.

For one HTTP port per rank, supply distinct decoder endpoints in rank order.
This example uses two ranks and illustrative KV and graph settings.

```bash
python load_balance_proxy_layerwise_server_example.py \
  --host 127.0.0.1 --port 9000 \
  --prefiller-hosts 127.0.0.1 --prefiller-ports 8100 \
  --decoder-hosts 127.0.0.1 127.0.0.1 --decoder-ports 8200 8201 \
  --decode-kv-capacity 192276 --decode-kv-headroom 4096 --decode-block-size 128 \
  --decode-graph-buckets 1 2 3 4 5 6 7 8 9 10 11 12 14 15 16
```

For one vLLM frontend managing all ranks, replace the decoder host and port
arguments with `--decoder-hosts 127.0.0.1 --decoder-ports 8200 --decode-dp-size 2`.
The proxy sends `X-Data-Parallel-Rank` only to that frontend. Use this mode only
if it honors rank selection. Direct requests to fixed rank ports bypass the
proxy. Retries stay on the original endpoint and rank.

- Enter nominal KV tokens per rank from engine startup. Use the smallest
  capacity in the group and leave room for speculative slots and transient
  allocations with `--decode-kv-headroom` (default 0). Match the engine's
  `--block-size` with `--decode-block-size` (default 128).
- Supply the full list of captured uniform decode batch sizes in **sequences**,
  increasing through the largest supported batch. For example, a batch of 12
  corresponds to 48 query rows for MTP3 or 72 for MTP5. All ranks must use
  the same speculative width and capture settings.
- The proxy counts token IDs directly, estimates text and serialized chat
  content at four UTF-8 bytes per token, and reserves output using
  `max_completion_tokens`, then `max_tokens`, then one block. Supply token IDs
  and an explicit output limit for reliable accounting. Each prompt and
  parallel sample is rounded up to a whole KV block. A batch stays together.
- The proxy polls each decoder's `/metrics` every two seconds for engine KV
  utilization and running and waiting counts. Excess over local prompt load
  supplements in-flight reservations. This can count generated tokens
  conservatively. After six seconds without a valid sample, only local
  reservations remain. Sampling does not block request admission.
- The proxy first minimizes KV budget overflow and excess over the largest
  batch, then the predicted group-wide graph bucket. Within the same bucket
  it balances page traffic and length concentration using the sum and L2
  norm of prompt page counts. The estimates do not model prefix sharing or
  actual scheduler timing. If all ranks are full, the proxy selects the
  smallest estimated overflow and leaves queuing to vLLM.
