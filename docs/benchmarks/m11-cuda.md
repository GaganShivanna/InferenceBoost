# M11: custom CUDA

Status: **custom `.cu` dropped; CUDA-graph decode shipped in PyTorch.**

[m7-profile.md](m7-profile.md) still says a *kernel* is built only if the
profile shows the cost it removes. The candidates that would have been a
kernel were CUDA graphs for decode, avoiding the per-step KV gather, and a
paged-attention backend.

CUDA graphs are now an engine knob (`optim.cuda_graphs`, contiguous KV,
CUDA only) implemented with `torch.cuda.CUDAGraph` around the existing HF
forward + slot cache, not a handwritten kernel. T4 tokens/s vs the eager
PyTorch baseline come from `m8_optim_colab` (`torch-cuda-graphs` column).
The profiler continues to measure the eager path so the two are comparable.

A paged-attention kernel and a fused KV gather stay dropped until a later
`decode_heavy` profile shows `ib.cache_gather` / `aten::index_select` above
15% of decode device time, or GPU idle above 0.3 with hundreds of launches
per step *after* graphs are on. Cite the scenario and field, the way M7
already requires.
