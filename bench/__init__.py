"""Benchmark harness.

Lives outside the ``inferboost`` package because it is a client of the
inference service, not part of it. That separation is deliberate: when the
HTTP API arrives in M6, the harness measures the real network path rather
than a privileged in-process shortcut.

The subsystems:

* :mod:`bench.workloads` - reproducible request sets with exact token lengths
* :mod:`bench.loadgen`   - open- and closed-loop request generation
* :mod:`bench.metrics`   - TTFT/TPOT/percentile aggregation
* :mod:`bench.runner`    - executes a configuration matrix
* :mod:`bench.report`    - markdown tables and plots
"""
