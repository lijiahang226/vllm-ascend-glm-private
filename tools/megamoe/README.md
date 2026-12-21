# A3 W8A8 MegaMoe shared experts

With `enable_fused_mc2=3`, one CANN MegaMoe call computes both routed and
shared experts. Only the routed probabilities receive the routing scale.
Some R195 images accept the shared tensors in Python but omit them from
the A3 kernel initialization. A successful call alone cannot detect this.

## Check the active kernel

Source the same CANN environment as the workers. On an idle A3 node with
16 logical devices, configure HCCL and run from the vLLM Ascend repository.

```bash
torchrun --standalone --nproc-per-node=16 tests/e2e/nightly/single_node/ops/test_mega_moe_shared_a3.py
```

The test checks routed output, the shared contribution with zero routing
probabilities, and their sum with a 2.5 routing scale against an analytic
reference. It also checks the expert counts and repeats the routed control.
If this passes, use the installed operator.

## Build the A3 operator for an older image

Use a CANN development environment and a checkout of
[ops-transformer](https://gitcode.com/cann/ops-transformer)
containing commit `45165b5291971d543af86bed63d4f16963a32c01`.
The script exports that revision to a new directory, builds only MegaMoe for
`ascend910_93`, and installs it under the output directory. An optional third
argument points to the prepared CANN third-party source directory.

```bash
bash tools/megamoe/build_a3.sh /path/to/ops-transformer /opt/megamoe-a3
source /opt/megamoe-a3/opp/vendors/megamoe_transformer/bin/set_env.bash
```

Repeat the numerical check in a fresh process. Activate the same vendor
before starting any worker on each node. The image must also provide a
`cann_ops_transformer` binding with both shared weights and scales.
