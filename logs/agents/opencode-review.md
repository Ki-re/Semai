# Hotexperts Patch Review

## Blocking Issues

### 1. `expert_skip` Undefined in Vulkan Shaders
The patch modifies `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp` and `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp` to use `expert_skip` inside `#ifdef MUL_MAT_ID` blocks (e.g., line 92 of `mul_mat_vec.comp`). However, `expert_skip` is not defined as a uniform or constant in the shader, which will cause a compilation error.

## Checked
- Expert ID remapping around `mul_mat_id`: The use of `ggml_get_rows` to remap `hot_ids` and `cold_ids` appears correct.
- Join and residual ordering: The addition `cur = ggml_add(ctx0, gpu_ffn, cold_out);` correctly combines branches.
- Buffer lifetimes: The use of `hot_ctx` and `cold_ctx` tensors ensures correct lifetimes.
- Per-layer overhead: The added context nodes and buffer allocations are performed once and do not impose a per-token overhead exceeding the limits.
