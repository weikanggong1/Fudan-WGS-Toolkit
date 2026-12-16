"""Optional LP64 OpenBLAS DSYEVD on the LAPACK already linked by SciPy.

Only use a verified C interface. In particular, never guess a Fortran calling
convention or bind to an arbitrary BLAS found on the dynamic loader's path.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import numpy as np
from scipy.linalg import eigvalsh


def _call(function, matrix):
    n = matrix.shape[0]
    values = np.empty(n, dtype=np.float64)
    # LAPACK_COL_MAJOR, eigenvalues only, lower triangle. CDLL releases
    # the GIL. Keep both arrays alive until the synchronous call finishes.
    info = function(102, b"N", b"L", n, matrix.ctypes.data, n, values.ctypes.data)
    if info:
        raise np.linalg.LinAlgError(f"LAPACKE_dsyevd returned info={info}")
    return values


def _bind(library):
    for prefix in ("scipy_", ""):
        try:
            solve = getattr(library, prefix + "LAPACKE_dsyevd")
            config = getattr(library, prefix + "openblas_get_config")
        except AttributeError:
            continue
        config.argtypes, config.restype = [], ct.c_char_p
        description = config() or b""
        if not description.startswith(b"OpenBLAS ") or b"USE64BITINT" in description:
            continue
        solve.argtypes = [ct.c_int, ct.c_char, ct.c_char, ct.c_int,
                          ct.c_void_p, ct.c_int, ct.c_void_p]
        solve.restype = ct.c_int
        # Probe the exact symbols before enabling the fast path. A failed
        # solve on actual user data is always propagated, never retried on a
        # buffer that LAPACK may already have overwritten.
        sample = np.array([[2., 0.], [1., 2.]], order="F")
        try:
            check = _call(solve, sample)
        except np.linalg.LinAlgError:
            continue
        if np.allclose(check, [1., 3.], rtol=1e-13, atol=0.):
            return solve
    return None


@lru_cache(maxsize=1)
def _native():
    try:
        from scipy.linalg import _flapack
        library = ct.CDLL(_flapack.__file__)
    except (ImportError, AttributeError, TypeError, OSError):
        return None
    return _bind(library)


def backend():
    """Return the selected symbol, or the portable SciPy solver name."""
    solve = _native()
    return solve.__name__ if solve is not None else "scipy.linalg.eigvalsh"


def symmetric_eigenvalues(a):
    """Compute all eigenvalues from the lower triangle, destroying `a`.

    The caller owns a writable, aligned, native float64 Fortran array with
    finite entries. The column-major layout allows LAPACK to use it directly.
    """
    if (not isinstance(a, np.ndarray) or a.ndim != 2 or a.shape[0] != a.shape[1]
            or not 0 < a.shape[0] < 2**31 or a.dtype != np.float64
            or not a.flags.f_contiguous or not a.flags.writeable or not a.flags.aligned):
        raise ValueError("expected writable aligned square float64 array in Fortran order")
    solve = _native()
    if solve is None:
        return eigvalsh(a, lower=True, overwrite_a=True, check_finite=False, driver="evd")
    return _call(solve, a)
