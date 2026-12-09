"""P156 Raman analysis package.

PyTorch is imported first when it is installed: on some macOS/conda setups,
loading scikit-learn/SciPy before torch makes torch crash (two OpenMP runtimes).
"""
try:  # noqa: SIM105
    import torch  # noqa: F401
except ImportError:
    pass
