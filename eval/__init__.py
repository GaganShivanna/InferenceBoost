"""Quality evaluation.

The counterpart to :mod:`bench`. Benchmarks answer "how fast", these answer
"did it still work", and an optimisation is only accepted when both are
reported together.

Sits outside the ``inferboost`` package for the same reason the harness does:
it is a consumer of the engine, not a part of it.
"""
