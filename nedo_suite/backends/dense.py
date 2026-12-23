"""Optional Linux CPU acceleration for Blender's BLAS-free NumPy build.

Only the isolated worker looks for OpenBLAS. Restrict lookup to the system
library directory, and require a working single-precision CBLAS interface.
"""
import ctypes as ct
import sys
import sysconfig
from pathlib import Path

import numpy as np


def system_sgemm():
    if not sys.platform.startswith("linux"):
        return None
    target = sysconfig.get_config_var("MULTIARCH")
    if target not in {"x86_64-linux-gnu", "aarch64-linux-gnu"}:
        return None
    path = Path("/usr/lib") / target / "libopenblas.so.0"
    if not path.is_file():
        return None
    try:
        lib = ct.CDLL(str(path))
        multiply = lib.cblas_sgemm
        i, f = ct.c_int, ct.c_float
        buffer = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
        multiply.argtypes = [i, i, i, i, i, i, f, buffer, i, buffer, i, f, buffer, i]
        multiply.restype = None
    except (OSError, AttributeError):
        return None

    def product(x, weights):
        m, k = x.shape
        n, width = weights.shape
        if k != width or max(m, n, k) >= 2**31:
            raise ValueError("Invalid dense layer dimensions")
        y = np.empty((m, n), dtype='f')
        # Row-major C = A @ B.T
        multiply(101, 111, 112, m, n, k, 1., np.ascontiguousarray(x, dtype='f'), k,
                 weights, k, 0., y, n)
        return y

    a = np.arange(6, dtype='f').reshape(2, 3)
    b = np.arange(12, dtype='f').reshape(4, 3)
    return product if np.array_equal(product(a, b), a @ b.T) else None
