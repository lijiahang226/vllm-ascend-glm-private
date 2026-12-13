# Environment Variables

vllm-ascend uses the following environment variables to configure the system:

For `ASCEND_RT_VISIBLE_DEVICES` and its interaction with `--device-ids`, see
[NPU Device Selection](device_selection.md). The visibility variable is a runtime
setting and remains supported alongside explicit device selection.

For the bundled Ascend 950 DeepInfer W8A8 MegaMoE kernel,
`VLLM_ASCEND_DEEPINFER_NUM_AICORES` defaults to `auto` and reads the bound
worker's Cube count and native limits. A positive integer can limit the local
core count. Values above the detected limit fail before weight conversion.
The EP group uses its lowest local count when registering the symmetric buffer.
This setting does not select a backend. Restart workers after changing it.
See the [DeepInfer guide](../../../../examples/deepinfer_megamoe/README.md).

**Note:** Some environment variables are being migrated to `--additional-config` options. These environment variables are still supported during the migration period, and it is recommended to use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}
