# Profile: m9_kv_profile_rehearsal

Run `m9_kv_profile_rehearsal-20261225-034948-23c19b` on `Tesla T4` (cuda, float16).

### `gather`

engine=torch-engine, backend=torch, workload=short_colab, concurrency=32, wait_steps=20, warmup_steps=3, active_steps=16

steps=16, prefill_seqs=0, prefill_tokens=0, decode_seqs=512, mean_decode_batch=32.0, tokens_emitted=512, preempted=0

| Phase | Calls | Host total | Host avg | GPU span | Share of step |
| --- | --- | --- | --- | --- | --- |

- Step time outside the named top-level phases: -
- GPU idle fraction (1 - busy/wall): - (no CUDA kernels in this profile)
- Sync points: 65 (0.0/step; device syncs 65, scalar reads 0)
- Kernel launches: 20624 (0.0/step)
- Memcpy HtoD: 0 (0 B), DtoH: 0 (0 B), DtoD: 0 (0 B)
- Peak allocated: -

Top ops by self device time:

| Op | Calls | Self CPU | Self device |
| --- | --- | --- | --- |
| `aten::mm` | 1552 | 73.02 ms | 102.29 ms |
| `turing_fp16_s1688gemm_fp16_128x64_sliced1x2_ldg8_f2f_tn` | 784 | 0.0 us | 70.49 ms |
| `turing_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn` | 384 | 0.0 us | 23.82 ms |
| `aten::gather` | 784 | 19.33 ms | 18.63 ms |
| `void at::native::_scatter_gather_elementwise_kernel<128, 8, at::native::_cuda_scatter_gather_internal_kernel<false, at::native::OpaqueType<2>, long>::operator()<at::native::TensorAssign>(at::TensorIterator&, long, long, long, at::native::TensorAssign const&)::{lambda(int)#1}>(int, at::native::_cuda_scatter_gather_internal_kernel<false, at::native::OpaqueType<2>, long>::operator()<at::native::TensorAssign>(at::TensorIterator&, long, long, long, at::native::TensorAssign const&)::{lambda(int)#1})` | 768 | 0.0 us | 18.58 ms |
| `void cutlass::Kernel2<cutlass_75_wmma_tensorop_f16_s161616gemm_f16_32x32_128x2_tn_align8>(cutlass_75_wmma_tensorop_f16_s161616gemm_f16_32x32_128x2_tn_align8::Params)` | 1536 | 0.0 us | 16.34 ms |
| `aten::_efficient_attention_forward` | 384 | 9.97 ms | 15.60 ms |
| `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTorchMemEffAttention::AttentionKernel<cutlass::half_t, cutlass::arch::Sm75, true, 64, 64, 64, true, true>::Params)` | 384 | 0.0 us | 15.60 ms |
| `aten::mul` | 3536 | 68.96 ms | 15.28 ms |
| `aten::addmm` | 1152 | 59.12 ms | 13.87 ms |

Top ops by self CPU time:

| Op | Calls | Self CPU | Self device |
| --- | --- | --- | --- |
| `cudaLaunchKernel` | 17936 | 211.09 ms | 0.0 us |
| `aten::mm` | 1552 | 73.02 ms | 102.29 ms |
| `aten::mul` | 3536 | 68.96 ms | 15.28 ms |
| `aten::addmm` | 1152 | 59.12 ms | 13.87 ms |
| `aten::add` | 2320 | 42.85 ms | 5.87 ms |
| `aten::empty` | 4256 | 36.93 ms | 0.0 us |
| `aten::copy_` | 2416 | 35.02 ms | 12.26 ms |
| `aten::linear` | 2704 | 20.97 ms | 0.0 us |
| `cudaMemcpyAsync` | 80 | 20.51 ms | 0.0 us |
| `aten::_index_put_impl_` | 768 | 20.38 ms | 7.35 ms |

### `inplace`

engine=torch-inplace-kv, backend=torch, workload=short_colab, concurrency=32, wait_steps=20, warmup_steps=3, active_steps=16

steps=16, prefill_seqs=0, prefill_tokens=0, decode_seqs=512, mean_decode_batch=32.0, tokens_emitted=512, preempted=0

| Phase | Calls | Host total | Host avg | GPU span | Share of step |
| --- | --- | --- | --- | --- | --- |

- Step time outside the named top-level phases: -
- GPU idle fraction (1 - busy/wall): - (no CUDA kernels in this profile)
- Sync points: 65 (0.0/step; device syncs 65, scalar reads 0)
- Kernel launches: 19888 (0.0/step)
- Memcpy HtoD: 0 (0 B), DtoH: 0 (0 B), DtoD: 0 (0 B)
- Peak allocated: -

Top ops by self device time:

| Op | Calls | Self CPU | Self device |
| --- | --- | --- | --- |
| `aten::mm` | 1552 | 50.77 ms | 101.08 ms |
| `turing_fp16_s1688gemm_fp16_128x64_sliced1x2_ldg8_f2f_tn` | 784 | 0.0 us | 68.69 ms |
| `turing_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn` | 384 | 0.0 us | 24.08 ms |
| `void cutlass::Kernel2<cutlass_75_wmma_tensorop_f16_s161616gemm_f16_32x32_128x2_tn_align8>(cutlass_75_wmma_tensorop_f16_s161616gemm_f16_32x32_128x2_tn_align8::Params)` | 1536 | 0.0 us | 16.94 ms |
| `aten::_efficient_attention_forward` | 384 | 6.39 ms | 16.76 ms |
| `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTorchMemEffAttention::AttentionKernel<cutlass::half_t, cutlass::arch::Sm75, true, 64, 64, 64, true, true>::Params)` | 384 | 0.0 us | 16.76 ms |
| `aten::mul` | 3536 | 45.31 ms | 16.08 ms |
| `aten::addmm` | 1152 | 40.27 ms | 14.40 ms |
| `aten::copy_` | 2416 | 23.74 ms | 12.82 ms |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::MulFunctor<float> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::MulFunctor<float> > const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::MulFunctor<float> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::MulFunctor<float> > const&)::{lambda(int)#1})` | 2320 | 0.0 us | 11.28 ms |

Top ops by self CPU time:

| Op | Calls | Self CPU | Self device |
| --- | --- | --- | --- |
| `cudaLaunchKernel` | 17200 | 139.25 ms | 0.0 us |
| `aten::mm` | 1552 | 50.77 ms | 101.08 ms |
| `aten::mul` | 3536 | 45.31 ms | 16.08 ms |
| `aten::addmm` | 1152 | 40.27 ms | 14.40 ms |
| `aten::add` | 2320 | 29.87 ms | 6.14 ms |
| `aten::copy_` | 2416 | 23.74 ms | 12.82 ms |
| `cudaStreamSynchronize` | 64 | 20.57 ms | 0.0 us |
| `aten::empty` | 3504 | 18.66 ms | 0.0 us |
| `aten::_index_put_impl_` | 768 | 14.39 ms | 7.68 ms |
| `aten::mean` | 784 | 13.97 ms | 7.62 ms |
