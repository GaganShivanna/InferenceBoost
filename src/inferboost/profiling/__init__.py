"""Where does a step's time go? (M7)

Profiling is measurement, so it follows the benchmark rules: numbers come
from a CUDA device (Colab T4), every profile run writes a manifest, and only
the small structured outputs are committed. Nothing here changes the engine;
phases are annotated by :mod:`inferboost.profiling.phases` from the outside.
"""
