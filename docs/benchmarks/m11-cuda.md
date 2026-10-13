# M11: custom CUDA

Status: **dropped pending an M7 number.**

[m7-profile.md](m7-profile.md) says a kernel is built only if the profile
shows the cost it removes, at the size in its "justified if" column. The
candidates that would have been a kernel are CUDA graphs for decode, avoiding
the per-step KV gather, and a paged-attention backend.

M7's Colab cell has not written those numbers yet. Shipping a kernel without
them would violate the rule this repository was built on. Completing M11 is
recording that drop, not inventing a `.cu` file.

If a later Colab profile shows `ib.cache_gather` / `aten::index_select` above
15% of decode device time, or GPU idle above 0.3 with hundreds of launches
per step, this file is the place the reversal is written — with the scenario
and field cited, the way M7 already requires.
