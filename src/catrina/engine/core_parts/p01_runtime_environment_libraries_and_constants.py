# CATRINA engine, part p01_runtime_environment_libraries_and_constants: runtime environment, libraries and constants
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 234-737 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_available_logical_cpus(environ=None, os_module=None) -> int:
    """Return the effective logical-CPU budget, respecting affinity and scheduler grants.

    Scheduler variables are upper bounds, not additive counts. Invalid or non-integer
    values are ignored so portable desktop runs retain the affinity/CPU-count fallback.
    ``environ`` and ``os_module`` are injectable to make this policy independently testable.
    """
    _os = os if os_module is None else os_module
    _env = _os.environ if environ is None else environ
    try:
        available = max(1, len(_os.sched_getaffinity(0)))
    except Exception:
        available = max(1, int(_os.cpu_count() or 1))
    scheduler_limits = []
    for key in ("CATRINA_NPROCS", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "LSB_DJOB_NUMPROC", "PBS_NP", "NSLOTS"):
        raw = str(_env.get(key, "")).strip()
        if raw.isdigit():
            value = int(raw)
            if value > 0:
                scheduler_limits.append(value)
    return max(1, min([available, *scheduler_limits])) if scheduler_limits else available


def _qtaim_configure_native_thread_environment(thread_budget, environ=None):
    """Fill unset native-thread limits without overriding an explicit user choice."""
    env = os.environ if environ is None else environ
    budget = max(1, int(thread_budget))
    defaults_applied = []
    preserved = []
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if not str(env.get(key, "")).strip():
            env[key] = str(budget)
            defaults_applied.append(key)
        else:
            preserved.append(key)
    return {
        "thread_budget": budget,
        "defaults_applied": defaults_applied,
        "explicit_values_preserved": preserved,
        "policy": "SET_DEFAULT_ONLY",
    }

def _qtaim_usable_qtaim_cpu_slots(args=None) -> int:
    """Return the global QTAIM CPU-slot budget from process affinity.

    The budget is logical-CPU based by design. A small explicit reserve is kept
    for the operating system/desktop/monitoring. Process affinity and recognized
    scheduler allocation variables are both reflected by _qtaim_available_logical_cpus().
    """
    logical = int(_qtaim_available_logical_cpus())
    reserve = 2 if args is None else max(0, int(getattr(args, "qtaim_cpu_reserve_logical", 2)))
    return max(1, logical - min(reserve, max(0, logical - 1)))

_PYSCF_AUTO_THREADS = _qtaim_usable_qtaim_cpu_slots(None)
_QTAIM_THREAD_ENV_POLICY = _qtaim_configure_native_thread_environment(_PYSCF_AUTO_THREADS)
import numpy as np
from catrina.engine.defaults import make_defaults as _make_defaults
import psutil


# Memory seen by this process.  psutil reports the memory of the whole machine, but a
# batch scheduler (SLURM, PBS, containers) confines a job to a control group with its
# own limit; when that limit is reached the kernel kills the job (exit code 137) while
# psutil still shows free memory.  Every memory decision of the program therefore uses
# the tighter of the two (cgroup v2 memory.max/memory.current, or v1
# memory.limit_in_bytes/usage minus reclaimable page cache).
class _QTAIMVirtualMemory:
    """_qtaim_virtual_memory()-like record restricted by the cgroup memory limit."""
    __slots__ = ("total", "available", "percent", "used", "cgroup_limited")

    def __init__(self, total, available, cgroup_limited):
        self.total = int(total)
        self.available = int(max(0, available))
        self.used = int(max(0, self.total - self.available))
        self.percent = float(100.0 * self.used / max(1, self.total))
        self.cgroup_limited = bool(cgroup_limited)


_QTAIM_CGROUP_MEMORY_FILES = None


def _qtaim_cgroup_memory_files():
    """(version, [(limit_file, usage_file, stat_file), ...]) for this process and its parents."""
    global _QTAIM_CGROUP_MEMORY_FILES
    if _QTAIM_CGROUP_MEMORY_FILES is not None:
        return _QTAIM_CGROUP_MEMORY_FILES
    found = []
    try:
        lines = open("/proc/self/cgroup").read().splitlines()
        for ln in lines:
            parts = ln.split(":", 2)
            if len(parts) != 3:
                continue
            ctrl, path = parts[1], parts[2]
            if "memory" in ctrl.split(","):
                base = os.path.join("/sys/fs/cgroup/memory", path.lstrip("/"))
                while True:
                    lf = os.path.join(base, "memory.limit_in_bytes")
                    if os.path.exists(lf):
                        found.append((lf, os.path.join(base, "memory.usage_in_bytes"), os.path.join(base, "memory.stat")))
                    if base.rstrip("/") == "/sys/fs/cgroup/memory":
                        break
                    base = os.path.dirname(base.rstrip("/"))
            elif ctrl == "" and parts[0] == "0" and os.path.exists("/sys/fs/cgroup/cgroup.controllers"):
                base = os.path.join("/sys/fs/cgroup", path.lstrip("/"))
                while True:
                    lf = os.path.join(base, "memory.max")
                    if os.path.exists(lf):
                        found.append((lf, os.path.join(base, "memory.current"), os.path.join(base, "memory.stat")))
                    if base.rstrip("/") == "/sys/fs/cgroup":
                        break
                    base = os.path.dirname(base.rstrip("/"))
    except Exception:
        found = []
    _QTAIM_CGROUP_MEMORY_FILES = found
    return found


def _qtaim_virtual_memory():
    """Machine memory (psutil) restricted by every enclosing cgroup memory limit."""
    vm = psutil.virtual_memory()
    total = int(vm.total); avail = int(vm.available); limited = False
    for lf, uf, sf in _qtaim_cgroup_memory_files():
        try:
            raw = open(lf).read().strip()
            if raw == "max":
                continue
            lim = int(raw)
            if lim <= 0 or lim >= total:
                continue
            use = int(open(uf).read().strip())
            try:
                for row in open(sf):
                    k, v = row.split()[:2]
                    if k in ("total_inactive_file", "inactive_file"):
                        use = max(0, use - int(v))
                        break
            except Exception:
                pass
            total = lim; avail = min(avail, lim - use); limited = True
        except Exception:
            continue
    # --memory / CATRINA_MEMORY_MB (or a scheduler grant exported by catrina.resources) caps the budget
    try:
        _cap = float(os.environ.get("CATRINA_MEMORY_MB", "") or 0) * 2**20
        if _cap > 0 and _cap < total:
            _used = max(0, int(vm.total) - int(vm.available))
            _self = 0
            try:
                _self = int(psutil.Process().memory_info().rss)
            except Exception:
                pass
            total = int(_cap); avail = int(max(0, min(avail, _cap - _self))); limited = True
    except Exception:
        pass
    return _QTAIMVirtualMemory(total, avail, limited)
try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
    _QTAIM_THREADPOOLCTL_BACKEND = "threadpoolctl"
except Exception:  # pragma: no cover
    _threadpool_limits = None
    _QTAIM_THREADPOOLCTL_BACKEND = None


# native BLAS thread control WITHOUT threadpoolctl.  PySCF/numpy/scipy do not
# depend on threadpoolctl, so on many installations it is absent and every
# ``threadpool_limits(limits=1)`` used to be a silent no-op: the main process and each
# forked QTAIM worker then kept OPENBLAS_NUM_THREADS=30 (set at import), i.e. 13 workers x
# 30 BLAS threads on 32 logical CPUs.  That oversubscription (plus OpenBLAS spin-waiting)
# made a 480x480 eigh take ~35 s and the property kernel ~10x slower per worker.  The
# fallback below calls the BLAS runtimes' own thread setters through ctypes, exactly what
# threadpoolctl does internally, and restores the previous values on exit.
import ctypes as _qtaim_ctypes

_QTAIM_BLAS_SETTER_NAMES = tuple(
    f"{pre}openblas_set_num_threads{suf}"
    for pre in ("", "scipy_") for suf in ("", "64_", "_64_", "_")
) + ("MKL_Set_Num_Threads", "mkl_set_num_threads", "bli_thread_set_num_threads", "flexiblas_set_num_threads")
_QTAIM_BLAS_GETTER_FOR = {
    **{f"{pre}openblas_set_num_threads{suf}": f"{pre}openblas_get_num_threads{suf}"
       for pre in ("", "scipy_") for suf in ("", "64_", "_64_", "_")},
    "MKL_Set_Num_Threads": "MKL_Get_Max_Threads",
    "mkl_set_num_threads": "mkl_get_max_threads",
    "bli_thread_set_num_threads": "bli_thread_get_num_threads",
    "flexiblas_set_num_threads": "flexiblas_get_num_threads",
}
_QTAIM_BLAS_LIB_PATTERN = re.compile(r"(openblas|mkl_rt|libmkl_|libblis|flexiblas)", re.IGNORECASE)


def _qtaim_loaded_blas_runtimes():
    """Return [(path, setter, getter)] for every BLAS runtime loaded in this process."""
    out = []
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as fh:
            paths = sorted({ln.split()[-1] for ln in fh if "/" in ln and _QTAIM_BLAS_LIB_PATTERN.search(ln.split()[-1] or "")})
    except Exception:
        return out
    for path in paths:
        try:
            handle = _qtaim_ctypes.CDLL(path, mode=getattr(os, "RTLD_NOLOAD", 0) | getattr(os, "RTLD_GLOBAL", 0))
        except Exception:
            continue
        for name in _QTAIM_BLAS_SETTER_NAMES:
            setter = getattr(handle, name, None)
            if setter is None:
                continue
            getter = getattr(handle, _QTAIM_BLAS_GETTER_FOR.get(name, ""), None) if _QTAIM_BLAS_GETTER_FOR.get(name) else None
            out.append((path, setter, getter))
            break
    return out


def _qtaim_blas_thread_state():
    """[(library basename, current thread count or None)] of the loaded BLAS runtimes."""
    state = []
    for path, _setter, getter in _qtaim_loaded_blas_runtimes():
        n = None
        if getter is not None:
            try:
                getter.restype = _qtaim_ctypes.c_int
                n = int(getter())
            except Exception:
                n = None
        state.append((os.path.basename(path), n))
    return state


class _QtaimCtypesThreadpoolLimits:
    """Minimal threadpoolctl.threadpool_limits replacement (limits=int only).

    Applies the limit on construction, restores on ``__exit__`` or
    ``restore_original_limits()``; usable as a context manager or a held object.
    """

    def __init__(self, limits=None, user_api=None):
        """Set every loaded BLAS runtime to ``limits`` threads, remembering the old values."""
        self._restore = []
        if limits is None:
            return
        n = max(1, int(limits))
        for _path, setter, getter in _qtaim_loaded_blas_runtimes():
            prev = None
            if getter is not None:
                try:
                    getter.restype = _qtaim_ctypes.c_int
                    prev = int(getter())
                except Exception:
                    prev = None
            try:
                setter.argtypes = [_qtaim_ctypes.c_int]
                setter(n)
                if prev is not None and prev != n:
                    self._restore.append((setter, prev))
            except Exception:
                continue

    def __enter__(self):
        """Context-manager entry (the limit is already active)."""
        return self

    def __exit__(self, *exc):
        """Context-manager exit: restore the previous thread counts."""
        self.restore_original_limits()
        return False

    def restore_original_limits(self):
        """Restore the thread counts recorded at construction (reverse order)."""
        for setter, prev in reversed(self._restore):
            try:
                setter(int(prev))
            except Exception:
                pass
        self._restore = []

    unregister = restore_original_limits


class _QtaimCombinedThreadpoolLimits:
    """Thread limit applied through threadpoolctl (when installed) AND through ctypes.

    threadpoolctl only recognises BLAS libraries by their canonical file names
    (libopenblas*, libmkl_rt*, ...).  A conda environment that links MKL as
    ``libmkl_intel_lp64`` + ``libmkl_core`` is invisible to it, so its MKL kept 16
    threads in the main process.  The ctypes pass covers every loaded runtime that
    exports a standard thread setter, so both mechanisms together leave no BLAS
    runtime above the requested limit.  Restoration happens in reverse order.
    """

    def __init__(self, limits=None, user_api=None):
        """Apply the limit through threadpoolctl (if installed) and through ctypes."""
        self._tpc = None
        if _QTAIM_THREADPOOLCTL_CLASS is not None and limits is not None:
            try:
                self._tpc = _QTAIM_THREADPOOLCTL_CLASS(limits=limits)
            except Exception:
                self._tpc = None
        self._ct = _QtaimCtypesThreadpoolLimits(limits=limits)

    def __enter__(self):
        """Context-manager entry (the limit is already active)."""
        return self

    def __exit__(self, *exc):
        """Context-manager exit: restore the previous thread counts."""
        self.restore_original_limits()
        return False

    def restore_original_limits(self):
        """Undo the ctypes limit first, then the threadpoolctl limit."""
        try:
            self._ct.restore_original_limits()
        finally:
            if self._tpc is not None:
                try:
                    self._tpc.restore_original_limits()
                except Exception:
                    pass
                self._tpc = None

    unregister = restore_original_limits


# The single thread-limit entry point used everywhere in the program.
_QTAIM_THREADPOOLCTL_CLASS = _threadpool_limits
_threadpool_limits = _QtaimCombinedThreadpoolLimits
_QTAIM_THREADPOOLCTL_BACKEND = ("threadpoolctl+ctypes" if _QTAIM_THREADPOOLCTL_CLASS is not None
                                else "ctypes")
try:
    import h5py
except Exception:
    h5py = None
try:
    import orjson as _orjson
except Exception:
    _orjson = None

try:
    import scipy
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as _SciPyRotation
except Exception as exc:  # pragma: no cover
    raise RuntimeError("SciPy >= 1.10 is required for the rigorous workflow.") from exc

try:
    import bson as _bson_module
except Exception:
    _bson_module = None

try:
    import pyscf
    from pyscf import gto, scf, dft, lib
    from pyscf.scf import addons as scf_addons
    from pyscf.scf import chkfile as scf_chkfile
    from pyscf.scf import dhf as dhf_mod
    from pyscf.scf import hf as scf_hf
    from pyscf.x2c.x2c import x2c1e_ghf
    from pyscf.dft.gen_grid import MakeAngularGrid, LEBEDEV_NGRID
    from pyscf.tools import molden as pyscf_molden
except Exception as exc:  # pragma: no cover
    raise RuntimeError("A current PySCF release is required.") from exc

# PySCF checkpoint API contract: DHF init_guess_by_chkfile() consumes the
# SCF checkpoint schema implemented in pyscf.scf.chkfile, not pyscf.lib.chkfile.
if (not hasattr(dhf_mod, "time_reversal_matrix") or
        not hasattr(scf_hf, "kernel") or
        not hasattr(scf_chkfile, "dump_scf") or not hasattr(scf_chkfile, "load_scf")):
    raise RuntimeError(
        "This PySCF installation does not provide the documented pyscf.scf.chkfile "
        "dump_scf/load_scf API required for projected DHF guesses."
    )

SCRIPT_VERSION = "118.2.2"          # engine revision: provenance and cache identities
PROGRAM_NAME = "CATRINA"
PROGRAM_VERSION = "1.0.0"
PROGRAM_MEANING = "Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis"
PROGRAM_TAGLINE = "Relativistic quantum chemistry, elegantly drawn"
# Continuation-only capacity.  Ordinary IAS refinement keeps the historical 32768-vertex
# default; explicit finite continuation may need substantially more radial rings while
# preserving the already certified angular spacing.  The current benzene continuation
# requires at most ~4e5 vertices per family at the observed 400--496 angular paths.
QTAIM_IAS_CONTINUATION_MAX_VERTICES = 524288
QTAIM_IAS_TAIL_ALGORITHM_REVISION = "qtaim-ias-tail-v11-r29-fixed-reference-finite-pair-domain-sampling-contract"
# Bounded production telemetry: every continuation family reports its execution state,
# exact gate failures, and final state partition without logging every accepted lane.
QTAIM_IAS_TAIL_LOGIC_TRACE = True
QTAIM_QTAIM_CONCURRENCY_POLICY_REVISION = "qtaim-concurrency-v2-single-native-thread-workers-fork-barrier"
QTAIM_PRODUCTION_STARTUP_ADMISSION_REVISION = "qtaim-production-admission-v3-portable-single-source-cli-interface-only"
QTAIM_PROAIM_OBSERVABLE_MAX_SPACING_FACTOR = 1.10  # AIMAll manual: max spacing is target + 10%
IAS_GEOMETRY_CONTRACT_REVISION="qtaim-ias-geometry-v39.13-no-path-injection-dp54-free-step-spline-resampling-bcp-ring-0p0025-rcp-targeted-spacing-continuation-radius"
QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION = "qtaim-ias-adaptive-proaim-v13-nonrcp-targeted-max-spacing-gate"
QTAIM_DENSITY_CONTRACT_REVISION = "physical-4c-charge-density-v1"
QTAIM_STATE_SCIENTIFIC_CONTRACT_REVISION = "qtaim-scientific-state-v2"
QTAIM_CACHE_COMPATIBILITY_POLICY = "scientific-contract+fingerprint+artifact-validation"
QTAIM_PROPERTY_CONTRACT_REVISION = "qtaim-property-kernel-v2-beta-sphere-gauss-laplacian-aom-completeness"
# IAS domain-policy revision is part of the cache contract because it changes the
# meaning of path termination even though it does not change the density.
QTAIM_IAS_DOMAIN_POLICY_REVISION = "qtaim-auto-proaim-natural-envelope-v26-evidence-driven-staged-domain-no-one-pass-closure"
QTAIM_RAY_OPEN_DOMAIN_POLICY_REVISION = "qtaim-natural-open-ray-v11-witness-applicability-angular-manifest"
# radial shells beyond the natural IAS envelope classify zero-crossing rays
# as open and carry an explicit, integrated misassignment bound (see
# _qtaim_extend_basin_outer_shell).  Part of the shell-cache payload metadata.
QTAIM_SHELL_ENVELOPE_POLICY_REVISION = "qtaim-shell-natural-envelope-open-ray-v1-integrated-mass-bound"
QTAIM_RAY_STAGE_EVIDENCE_CACHE_REVISION = "qtaim-ray-stage-evidence-v2-hard-ray-diagnostic-only-state-bound"
QTAIM_IAS_BOUNDARY_ROLE_REVISION = "qtaim-ias-boundary-role-v1"

# Trust-sphere screening is geometry/state dependent but independent of radial
# quadrature order. Namespace clones are created for each convergence stage, so
# retain one process-local memo keyed by the full scientific state fingerprint.
_QTAIM_TRUST_SPHERE_MEMO = {}
# Exact-repair transition memoization. This cache stores only the deterministic 1-D
# endpoint-transition result; IAS geometry, ownership, and the final mesh-dependent
# forensic scan remain authoritative and are never cached here. The state fingerprint
# is part of the key so density/state changes cannot reuse an old transition.
_QTAIM_OPEN_GAP_TRANSITION_CACHE = OrderedDict()
_QTAIM_OPEN_GAP_TRANSITION_CACHE_LOCK = threading.RLock()
_QTAIM_OPEN_GAP_TRANSITION_CACHE_MAX = 2048
# Cold exact-repair transition brackets may be produced in one batched RK45 pass per
# atom. The cache key remains ray-specific and state-specific; no ownership result is cached.
# Nucleus-seeded NACP roots are determined solely by the scientific state, molecular geometry,
# and CP-Newton acceptance controls. Reuse them across primary/recovery searches to avoid
# repeating an identical vectorized Newton solve.
_QTAIM_NUCLEAR_ATTRACTOR_MEMO = {}
_QTAIM_NUCLEAR_ATTRACTOR_MEMO_MAX = 64
# QTAIM MOTOR ONLY: the IAS ray backend is geometry-only and is invariant across
# radial convergence stages (and across any stage reusing the same IAS mesh/angular
# geometry). Cache the immutable per-atom triangle inventory/boundary inventory/BVH
# by scientific state + IAS fingerprint so the ray engine does not rebuild O(N_tri)
# geometry infrastructure at every radial stage.
_QTAIM_RAY_BACKEND_MEMO = {}
_QTAIM_RAY_BACKEND_MEMO_MAX = 64
# The memo is also bounded in bytes: each backend holds three float64 vertex arrays per
# incident triangle plus its BVH, ~0.1 GB for a carbon of cubane (4 IAS, 6.8e5
# triangles).  Under memory pressure the ray stage runs serially in the parent, where an
# unbounded memo kept every atom's backend: cubane def2-SVP grew from 2.2 to 4.0 GB in
# the ray-geometry precompute and was OOM-killed on an 8 GB machine.  A backend that is
# evicted is rebuilt on demand (the BVH has its own memo), so only time is at stake.
_QTAIM_RAY_BACKEND_MEMO_BYTES = {}
_QTAIM_RAY_BACKEND_MEMO_MAX_BYTES = 1 << 30
_QTAIM_RAY_BACKEND_MEMO_AVAILABLE_FRACTION = 0.25
# Immutable angular quadrature cache: direction/weight construction is independent of
# the density and can be reused across radial convergence and domain-shell stages.
_QTAIM_ANGULAR_GRID_MEMO = {}
_QTAIM_ANGULAR_GRID_MEMO_MAX = 32
_QTAIM_FIELD_WITNESS_MEMO = {}
_QTAIM_FIELD_WITNESS_MEMO_MAX = 16
_QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO = {}
_QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO_MAX = 256
# IAS intersection geometry is invariant for a fixed certified mesh/state. Memoize the O(N_tri) certificate across radial/angular stages without coupling it to R_work.
_QTAIM_IAS_INTERSECTION_CERT_MEMO = {}
_QTAIM_IAS_INTERSECTION_CERT_MEMO_MAX = 32
# IAS endpoint continuation is shared across adaptive refinement namespaces within one
# process. Stage-local argparse namespaces are intentionally reconstructed during refinement,
# so storing this registry only on args defeats continuation even though the endpoint states
# themselves are valid. The key remains the full fail-closed family identity, so this is a
# transport/cache change, not a scientific acceptance rule.
_QTAIM_IAS_PATH_RESUME_MEMO = {}
_QTAIM_IAS_PATH_RESUME_MEMO_MAX = 256
# Exact transient handoff emitted by geometric-RK2 immediately after path-family
# integration. This process-global transport prevents a stage namespace boundary from
# dropping a freshly generated resume family before it is registered.
_QTAIM_IAS_PATH_RESUME_HANDOFF = None
_QTAIM_QTAIM_PARALLEL_EXECUTION_LOCK = threading.RLock()
_QTAIM_PARALLEL_EXECUTION_TLS = threading.local()
# SCIENTIFIC HARDENING: discrete-ascent seed cache must execute before recovery;
# the implementation is intentionally outside _recovery_wavefront_rescue.

RELEASE_REVISION = "qtaim-soc-118.2.2-dcb-mmfx2c-positive-energy-4c-qtaim"
_QTAIM_RUNTIME_SMALL_CONTRACTS = (
)


class QTAIMFieldContractError(RuntimeError):
    """Hard failure of the point-major QTAIM field evaluator contract.

    A field evaluator is a scientific boundary, not an optimization detail: for an
    input block of N Cartesian points it must return exactly N density values and an
    N-by-3 gradient.  A cardinality mismatch is therefore never converted into a
    dropped lane, broadcast, or NaN-filled continuation.
    """


def _qtaim_field_contract_raise(context, coords, rho=None, grad=None, extra=None):
    """Raise QTAIMFieldContractError with a compact description of the shape mismatch.

    Used when a field evaluator returns arrays whose length does not match the number
    of input points; the payload records all shapes for the failure artifact.
    """
    arr=np.asarray(coords,float)
    rshape=None if rho is None else tuple(np.asarray(rho).shape)
    gshape=None if grad is None else tuple(np.asarray(grad).shape)
    payload={
        "schema":"qtaim-field-contract-failure-v2",
        "context":str(context),
        "expected_points":int(len(arr)) if arr.ndim==2 else None,
        "coords_shape":tuple(arr.shape),
        "rho_shape":rshape,
        "gradient_shape":gshape,
        "coords_finite":bool(np.all(np.isfinite(arr))) if arr.size else True,
    }
    if extra: payload.update(dict(extra))
    raise QTAIMFieldContractError(str(payload))
