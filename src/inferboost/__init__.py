"""InferenceBoost: a production-oriented PyTorch LLM inference engine.

The package is organised around a few independent subsystems:

* :mod:`inferboost.config`   - layered configuration (defaults -> YAML -> env)
* :mod:`inferboost.device`   - device and dtype capability detection
* :mod:`inferboost.manifest` - run provenance, so every benchmark number is traceable
* :mod:`inferboost.engine`   - the scheduler, KV cache and model runner
* :mod:`inferboost.backends` - pluggable inference backends behind one protocol
"""

from inferboost import config, device, manifest

__version__ = "0.1.0"

__all__ = ["__version__", "config", "device", "manifest"]
