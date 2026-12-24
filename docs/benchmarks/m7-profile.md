# M7 profile: where a step's time goes

Status: **protocol fixed; Colab T4 uses [`m7_profile_colab.yaml`](../../configs/experiment/m7_profile_colab.yaml)
(decode_heavy at 8 in-flight, 16 recorded steps, HF contrast, no Chrome
trace). The full `m7_profile` spec still OOMs on a free T4 (exit 137 /
SIGKILL) when prefill_heavy and a second HF copy of the model share the
profiler process.**

M8 is a list of optimisations that each sound plausible. This milestone
decides which of them get built, by profiling the engine before touching it.
Every M8 item must point at a number in the profile below that it will
move; an item with no such number is dropped, however standard it is.

As with [M1](m1-baseline.md), the protocol and the decision rules are fixed
before the numbers exist, so the numbers cannot renegotiate them.

## What is profiled

[`configs/experiment/m7_profile.yaml`](../../configs/experiment/m7_profile.yaml),
on `Qwen/Qwen2.5-0.5B-Instruct`, fp16 (`dtype: auto` on a T4), with
`torch.profiler` (CPU + CUDA activities; `record_shapes` and `profile_memory`
off so a 16 GB T4 survives the window).

| Scenario | Engine | Workload | In flight | Recorded steps |
| --- | --- | --- | --- | --- |
| `decode_heavy` | torch engine | `short_colab`: 128 in / 128 out | 16 | 40 (after 4 unrecorded + 3 warmup) |
| `prefill_heavy` | torch engine | `long`: 1024 in / 32 out | 8 | 40 (after 4 + 3) |
| `hf_contrast` | stock HF `generate()` | `short_colab` | 1 | 1 request (after 1 warmup) |

The engine is held at 16 in-flight requests: after every step finished
requests are replaced from the workload, so the recorded window is a full
decode batch plus the prefills that refill it, as under saturating load.
`decode_heavy` is the M5 serving shape; `prefill_heavy` exceeds
`max_num_batched_tokens` (8192) with 16 x 1024-token prompts, so prefills are
spread over several steps and the window covers more than one
admit/decode/finish cycle. The model is warmed up before step 0.

Timings are only valid on CUDA. The same harness runs on CPU in the test
suite with the tiny random model, purely to check that it produces valid
artefacts; such a run marks itself `measurement_valid: false`.

## How phases are instrumented

No engine file carries profiling code. `inferboost.profiling.phases.ProfiledLLMEngine`
subclasses `LLMEngine` and, right after construction, swaps the scheduler,
runner and sampler for thin subclasses (and gives the runner a forwarding
proxy of the KV cache) whose methods run inside a
`torch.profiler.record_function` range, and inside an NVTX range as well when
running under Nsight Systems. An unprofiled run executes exactly the code it
always did. Each range costs a few microseconds of host time, which the
profile then includes; the per-layer cache ranges are the densest.

| Range | Covers | Per |
| --- | --- | --- |
| `ib.step` | one `LLMEngine.step()` | step |
| `ib.schedule` | `Scheduler.schedule()` | step |
| `ib.prefill` | `ModelRunner.prefill` (one sequence) | admitted sequence |
| `ib.decode` | `ModelRunner.decode` (whole batch) | step with decodes |
| `ib.forward` | the HF model call, inside prefill/decode | forward |
| `ib.cache_write` | KV scatter into the slot buffers | layer x forward |
| `ib.cache_gather` | KV history gather (`index_select`) for attention | layer x decode |
| `ib.sample` | `Sampler.__call__`, including its `tolist()` | step |
| `ib.postprocess` | detokenise, stop checks, finish | emitted token |
| `ib.hf_generate` | one `generate()` call (HF contrast only) | request |

`schedule`, `prefill`, `decode`, `sample` and `postprocess` are disjoint
children of `ib.step`; `forward`, `cache_write` and `cache_gather` nest
inside prefill/decode. `prefill` or `decode` minus `forward` is host-side
input preparation (tensor construction, mask building).

**Host time is not device time.** CUDA kernels are queued asynchronously, so
host time in `ib.decode` is mostly Python and kernel-launch overhead. The
device work it queued is waited for in `ib.sample`, whose `tolist()` is the
step's only intended sync point. So a large `ib.sample` share on CUDA
usually means "waiting for the GPU", not "sampling is slow". Use `gpu_span_us`
(the range projected onto the GPU timeline) and the GPU idle fraction to tell
the two apart.

## Outputs and how to read them

`results/<run_id>/` gets a `manifest.json` (config, git SHA, GPU, package
versions) and `profiles/`:

- `profile_summary.json` (committed): every scenario, machine-readable.
- `<scenario>/key_averages_self_cuda.txt`, `key_averages_self_cpu.txt`,
  `key_averages_by_shape.txt` (committed): the `key_averages()` tables sorted
  by self CUDA time, by self CPU time, and grouped by input shape.
- `<scenario>/trace.json` (not committed; open in `chrome://tracing` or
  <https://ui.perfetto.dev>) and `profile_report.md` (rendered into this file).

Fields of each scenario in `profile_summary.json`:

| Field | Meaning |
| --- | --- |
| `phases.<name>` | `count`, `cpu_total_us`, `cpu_avg_us`, `gpu_span_us`, `fraction_of_step` (host time over `ib.step` host time), `parent` |
| `step_breakdown` | mean step time; `covered_fraction` of step time in the named top-level phases; `other_fraction` = the rest (engine glue) |
| `top_ops.by_self_device` / `by_self_cpu` | top-N operators (`name`, `count`, self/total CPU and device us), annotations excluded |
| `sync_points` | `device_syncs` (`cudaStreamSynchronize`/`cudaDeviceSynchronize`/`cudaEventSynchronize`/sync `cudaMemcpy`), `host_scalar_reads` (`aten::_local_scalar_dense`, every `.item()`), `data_dependent_ops` (`nonzero`), `total`, `per_step`, `by_name` |
| `kernel_launches` | `cudaLaunchKernel` calls: `total`, `per_step` |
| `memcpy` | device copies from the trace: `HtoD`/`DtoH`/`DtoD` `count`, `bytes`, `time_us`; `runtime_calls` = `cudaMemcpyAsync` count |
| `memory` | `peak_allocated_bytes` per device from profiler memory events; plus `cuda_max_allocated_bytes` / `cuda_max_reserved_bytes` (allocator high-water mark over the window, weights and KV cache included) |
| `gpu` | `kernel_time_us`, `busy_time_us` (union of kernel/memcpy/memset intervals within the window), `wall_time_us`, `idle_fraction` = 1 - busy/wall |
| `workload_stats` | what the recorded steps did: prefills, prefill tokens, `mean_decode_batch`, tokens emitted, preemptions |

## How to produce it

Colab (the only source of reported numbers): open
[`deploy/colab/inferboost_colab.ipynb`](../../deploy/colab/inferboost_colab.ipynb)
on a T4 and **Run all**. The M7 cell runs the profile, and a later cell
inserts `profile_report.md` below and pushes the summary and tables to a
`colab-results/<run_id>` branch.

Elsewhere, with the GPU otherwise idle:

```bash
inferboost profile --experiment m7_profile            # all scenarios
inferboost profile -e m7_profile -s decode_heavy --steps 64
inferboost profile -c base -c torch -w short_colab --concurrency 16 --steps 40 --out results
python -m inferboost.profiling.torch_profiler -e m7_profile   # same, without the CLI
```

**Nsight Systems** (optional, for launch gaps at driver resolution):
`python -m inferboost.profiling.nsys -e m7_profile -s decode_heavy` wraps the
harness in `nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi`;
the harness runs in `--mode nvtx` (NVTX ranges with the same phase names, and
`cudaProfilerStart/Stop` around the recorded steps only). Without `nsys` it
prints how to install it and exits cleanly. Colab does not ship it; the
command prints an apt recipe for NVIDIA's devtools repository (best effort).
On CARC it is a module (`module spider nsight`).

## Results (Colab T4)

_Pending: filled in by the Colab notebook from `profiles/profile_report.md`._

## Decision for M8

Rules, fixed now:

1. A candidate is **built** only if the profile shows the cost it removes,
   at the size given in its "justified if" column.
2. A candidate whose evidence is absent, below threshold, or contradicted is
   **dropped** from M8, not deferred. "Standard practice" is not evidence.
3. Each verdict cites the scenario and field it rests on.

| Candidate | Justified if (decode_heavy unless noted) | Rejected if | Evidence | Verdict |
| --- | --- | --- | --- | --- |
| fp16 on T4 | already the default (`dtype: auto` resolves to float16 on sm_75; no bf16) | summary `dtype` is not float16 | `dtype` in `profile_summary.json` | no action; confirm |
| CUDA graphs for decode | GPU `idle_fraction` > 0.3 **and** `kernel_launches.per_step` in the hundreds, i.e. the GPU waits on launches | `idle_fraction` < 0.15 (device-bound; graphs remove nothing) | `gpu.idle_fraction`, `kernel_launches.per_step`, `ib.decode` host vs `gpu_span_us` | **built, opt-in** (`optim.cuda_graphs`, contiguous CUDA only). T4 delta still from `m8_optim_colab`. |
| `torch.compile` (fusion) | many small elementwise kernels (norm, rotary, add/mul) together > 25% of self device time, or launches/step high as above | device time dominated by GEMM and attention | `top_ops.by_self_device`, `key_averages_by_shape.txt` | **built** (`m8_compile.yaml`); off the default Colab Run-all |
| Avoid per-step KV history gather/copy | `ib.cache_gather` + `aten::index_select` > 15% of decode device time, or DtoD bytes/step comparable to the KV live size | gather < 5% of decode device time | `phases.ib.cache_gather`, `top_ops` (`index_select`), `memcpy.DtoD` | **dropped as a custom kernel**; contiguous `index_select` stays. Revisit if a later profile clears 15%. |
| Paged KV cache | concurrency is capped by cache memory: slot clamp warning, `preempted` > 0, or `cuda_max_reserved_bytes` near device memory at the configured `max_num_seqs` | memory headroom at 32 slots (the contiguous cache is ~768 MiB at 2048 tokens x 32 slots for this model) and no preemption | `memory`, `workload_stats.preempted` | **built** (`cache.kind: paged`); measure memory vs contiguous on T4 |
| Batched prefill | `prefill_heavy`: `ib.prefill` > 40% of step time **with** GPU idle > 0.3 during prefill-heavy steps (per-sequence prefills leave the GPU underfed) | prefill is device-bound (idle low): batching adds padding, not throughput | `prefill_heavy` `phases.ib.prefill`, `gpu.idle_fraction` | **built** (`optim.batched_prefill`) |
| INT8/INT4 weight PTQ | decode is device-bound (`idle_fraction` < 0.2) and weight GEMMs (`aten::mm`/`addmm`/`linear`) > 50% of self device time: bandwidth-bound on weights | GPU idle high (host-bound): smaller weights do not help a starved GPU | `gpu.idle_fraction`, `top_ops.by_self_device` | **built**; INT8 now scales GEMM output instead of materialising a full fp weight |
| Attention backend | attention kernels > 20% of decode device time, or the SDPA math fallback (`bmm` + `softmax`) appears instead of the mem-efficient kernel (T4 has no FlashAttention-2) | attention < 10% of device time | `top_ops.by_self_device`, `key_averages_by_shape.txt` | **dropped** (T4: SDPA mem-efficient, no FA2) |
| Fewer host syncs | `sync_points.per_step` > 1 on the engine path (more than the sampler's one `tolist()`), or `host_scalar_reads` in the step | exactly one device sync per step | `sync_points` | _pending profile tables_ |
| Incremental detokenisation | `ib.postprocess` > 10% of step time (full-text decode per token is O(n^2) in output length) | < 3% of step time | `phases.ib.postprocess` | **built** (lookback decode; full decode fallback) |

The last two rows come from the instrumentation itself rather than the M8
plan; they follow the same rule.
