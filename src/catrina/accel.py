"""Optional GPU acceleration of the dense matrix products of the density evaluation.

The heaviest operation of every QTAIM stage after the SCF is the product of the basis-function
values at a block of points (p × n) with the occupied-spinor coefficients (n × k), repeated for
the value and up to ten derivatives.  With CuPy and a CUDA graphics card these products run on the
card; everything else (and every result) is unchanged.

Safety rules, in this order:
  * ``mode='off'`` (or no CuPy, or no CUDA device): plain NumPy, nothing else is touched.
  * ``mode='auto'``: the card is used only if (1) a double-precision self-test agrees with NumPy to
    a relative 1e-12 and (2) a benchmark of a representative product is at least 1.3 times faster
    on the card, transfers included (gaming cards are slow in double precision, so this is not a
    given); otherwise NumPy.
  * any error on the card (out of memory, driver reset) falls back to NumPy for that product; after
    three errors the card is not used again in this run.
Results agree with NumPy to the rounding of double precision (≈1e-15 relative); the order of the
floating-point additions differs, as it does between two BLAS libraries.
"""
from __future__ import annotations

import time

import numpy as np

_STATE = {"backend": "cpu", "reason": "not configured", "cp": None, "errors": 0, "min_flops": 2.0e8,
          "cache": {}, "device": None, "calls": 0, "gpu_calls": 0}


def backend() -> str:
    return _STATE["backend"]


def status() -> str:
    s = _STATE
    return f"{s['backend']} ({s['reason']}; {s['gpu_calls']} of {s['calls']} products on the GPU)"


def configure(mode: str = "auto", log=None, cupy_module=None) -> str:
    """Choose the backend; returns a one-line description (also sent to ``log``)."""
    log = log or (lambda *a, **k: None)
    _STATE.update(backend="cpu", cp=None, errors=0, cache={})
    mode = str(mode or "auto").lower()
    if mode == "off":
        _STATE["reason"] = "GPU disabled (--gpu off)"
        return _STATE["reason"]
    cp = cupy_module
    if cp is None:
        try:
            import cupy as cp                       # noqa: F811
        except Exception as exc:
            _STATE["reason"] = f"CuPy not installed ({type(exc).__name__}); CPU only"
            return _STATE["reason"]
    try:
        ndev = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        _STATE["reason"] = f"no usable CUDA device ({type(exc).__name__}: {exc})"
        return _STATE["reason"]
    if ndev < 1:
        _STATE["reason"] = "no CUDA device"
        return _STATE["reason"]
    try:
        name = cp.cuda.runtime.getDeviceProperties(0).get("name", b"GPU")
        name = name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        name = "CUDA device 0"
    # 1) correctness in double precision
    rng = np.random.default_rng(12345)
    a = rng.standard_normal((1536, 384)); b = rng.standard_normal((384, 96))
    try:
        ref = a @ b
        got = cp.asnumpy(cp.asarray(a) @ cp.asarray(b))
        rel = float(np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1e-300))
    except Exception as exc:
        _STATE["reason"] = f"{name}: self-test failed ({type(exc).__name__}: {exc}); CPU only"
        log(_STATE["reason"], "WARN")
        return _STATE["reason"]
    if not (rel <= 1e-12):
        _STATE["reason"] = f"{name}: double-precision self-test differs by {rel:.1e} > 1e-12; CPU only"
        log(_STATE["reason"], "WARN")
        return _STATE["reason"]
    # 2) is it faster, transfers included?
    a = rng.standard_normal((8192, 512)); b = rng.standard_normal((512, 256))
    try:
        t0 = time.perf_counter(); c = a @ b; t_cpu = time.perf_counter() - t0
        t0 = time.perf_counter(); c = a @ b; t_cpu = min(t_cpu, time.perf_counter() - t0)
        cp.asnumpy(cp.asarray(a) @ cp.asarray(b))              # warm-up (kernel load)
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter(); g = cp.asnumpy(cp.asarray(a) @ cp.asarray(b)); t_gpu = time.perf_counter() - t0
        del c, g
    except Exception as exc:
        _STATE["reason"] = f"{name}: benchmark failed ({type(exc).__name__}); CPU only"
        return _STATE["reason"]
    speed = t_cpu / max(t_gpu, 1e-9)
    if mode == "auto" and speed < 1.3:
        _STATE["reason"] = (f"{name}: correct (rel. {rel:.0e}) but not faster than the CPU here "
                            f"(×{speed:.2f}); CPU used")
        return _STATE["reason"]
    _STATE.update(backend="gpu", cp=cp, device=name,
                  reason=f"{name}: self-test rel. {rel:.0e}, ×{speed:.1f} faster than the CPU for the density products")
    log("GPU acceleration ON: " + _STATE["reason"], "SYSTEM")
    return _STATE["reason"]


def _device_copy(b):
    """The coefficient block on the card, re-sent only when its content changes (compared exactly)."""
    c = _STATE["cache"].get("C")
    if c is not None and c[0].shape == b.shape and np.array_equal(c[0], b):
        return c[1]
    d = _STATE["cp"].asarray(b)
    _STATE["cache"]["C"] = (b.copy(), d)
    return d


def matmul_slots(ao: np.ndarray, slots, C: np.ndarray, out: np.ndarray) -> None:
    """out[k] = ao[slots[k]] @ C for every k (ao: (s, p, n) float64; C: (n, q); out: (len(slots), p, q))."""
    _STATE["calls"] += 1
    p, n = ao.shape[1], ao.shape[2]
    q = C.shape[1]
    if (_STATE["backend"] == "gpu" and _STATE["errors"] < 3
            and 2.0 * p * n * q * len(slots) >= _STATE["min_flops"]):
        cp = _STATE["cp"]
        try:
            Cd = _device_copy(np.ascontiguousarray(C))
            A = cp.asarray(np.ascontiguousarray(ao[list(slots)]))
            R = cp.matmul(A, Cd)
            out[...] = cp.asnumpy(R)
            del A, R
            _STATE["gpu_calls"] += 1
            return
        except Exception as exc:                 # out of memory, driver problem: CPU for this product
            _STATE["errors"] += 1
            _STATE["cache"] = {}
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
            if _STATE["errors"] >= 3:
                _STATE["backend"] = "cpu"
                _STATE["reason"] = f"GPU disabled after repeated errors ({type(exc).__name__})"
    for k, s in enumerate(slots):
        np.matmul(ao[s], C, out=out[k])
