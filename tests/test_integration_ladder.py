"""AIMAll-style integration ladder (--qtaim-integration), low-order gradient paths and the correlated-method
preflight (automatic active space, methods that cannot run are reported before the SCF)."""
import types

import numpy as np
import pytest

from catrina.engine import core


class TwoCenterField:
    """rho = exp(-2|r-A|) + 0.8 exp(-2|r-B|): two attractors, the surface between them is a smooth sheet."""

    def __init__(self, A, B, wb=0.8):
        self.A = np.asarray(A, float); self.B = np.asarray(B, float); self.wb = wb

    def gradient_values(self, X):
        X = np.asarray(X, float)
        rho = np.zeros(len(X)); g = np.zeros((len(X), 3))
        for C, w in ((self.A, 1.0), (self.B, self.wb)):
            d = X - C; r = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
            e = w * np.exp(-2.0 * r)
            rho += e; g += (-2.0 * e / r)[:, None] * d
        return rho, g


def _args():
    return types.SimpleNamespace(strict=False, basin_max_arclength=60.0, qtaim_euler_hmax=0.25, qtaim_euler_h0=0.05)


@pytest.mark.parametrize("order", [1, 2])
def test_low_order_paths_reach_the_right_attractor(order):
    A, B = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 2.0])
    f = TwoCenterField(A, B)
    rng = np.random.default_rng(1)
    P = rng.uniform(-3, 3, size=(300, 3)) + np.array([0, 0, 1.0])
    res = core._trace_euler_batch(f, P, np.vstack([A, B]), _args(), attractor_radius=np.array([0.2, 0.2]),
                                  order=order)
    lab = np.array([r["atom"] for r in res])
    # exact label: the attractor whose basin contains the point; away from the surface the larger term wins
    rA = np.linalg.norm(P - A, axis=1); rB = np.linalg.norm(P - B, axis=1)
    margin = np.abs((rA - rB) - np.log(1 / 0.8) / 2.0)   # surface where exp(-2rA) = 0.8 exp(-2rB) on the axis
    far = margin > 0.3
    assert np.all(lab[far] >= 0)
    exact = np.where(rA - rB < np.log(1 / 0.8) / 2.0, 0, 1)
    assert np.mean(lab[far] == exact[far]) > 0.98
    assert all(r["integrator"].startswith("HEUN" if order == 2 else "EULER") for r in res)


def test_tracer_choice_bulk_and_surface():
    assert core._qtaim_label_tracer_for("auto", True) == "rk2"
    assert core._qtaim_label_tracer_for("auto", False) == "dp45"
    assert core._qtaim_label_tracer_for("euler", True) == "euler"
    assert core._qtaim_label_tracer_for("euler", False) == "dp45"      # bisection midpoints: always fifth order
    assert core._qtaim_label_tracer_for("dp45", True) == "dp45"


@pytest.mark.parametrize("mode,backend,tracer", [("proaim", "ias_auto", "dp45"), ("promega1", "label_proaim", "euler"),
                                                 ("promega5", "label_proaim", "dp45"), ("auto", "ias_auto", "auto")])
def test_integration_ladder_mapping(mode, backend, tracer):
    a = types.SimpleNamespace(qtaim_integration=mode, qtaim_primary_basin_backend="ias_auto",
                              qtaim_nna_basin_backend="label_proaim", qtaim_label_tracer="auto")
    core._qtaim_apply_integration_ladder(a)
    assert a.qtaim_primary_basin_backend == backend
    assert a.qtaim_label_tracer == tracer
    if mode == "proaim":
        assert a.qtaim_nna_basin_backend == "ias_auto"


def test_integration_ladder_keeps_explicit_backend():
    a = types.SimpleNamespace(qtaim_integration="promega5", qtaim_primary_basin_backend="grid",
                              qtaim_nna_basin_backend="label_proaim", qtaim_label_tracer="auto")
    core._qtaim_apply_integration_ladder(a)
    assert a.qtaim_primary_basin_backend == "grid"


def test_default_active_space():
    assert core._default_cas(2, 20, 0) == (2, 4)          # closed shell: HOMO/LUMO Kramers pairs
    assert core._default_cas(39, 108, 1) == (3, 6)        # doublet (Al3)
    assert core._default_cas(8, 40, 2) == (4, 8)          # triplet
    assert core._default_cas(1, 4, 1) == (1, 4)           # one electron: kept inside what exists
    assert core._default_cas(2, 3, 0) == (2, 3)


def _h2_args(**kw):
    a = types.SimpleNamespace(**{k: v for k, v in core.DEFAULTS.items()})
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _h2():
    from pyscf import gto
    return gto.M(atom="H 0 0 0; H 0 0 0.74", basis="cc-pvdz", verbose=0)


def test_preflight_chooses_active_space_and_keeps_methods():
    a = _h2_args(post_hf="casci,mrcisd,gccsd", post_hf_cas="")
    core._post_hf_preflight(a, _h2())
    assert a.post_hf_cas == "2,4" and a._post_hf_cas_auto
    assert a.post_hf == "casci,mrcisd,gccsd"


def test_preflight_skips_methods_that_cannot_run():
    a = _h2_args(post_hf="fci,gmp2", post_hf_max_determinants=10)
    core._post_hf_preflight(a, _h2())
    assert a.post_hf == "gmp2"
    assert "fci" in a._post_hf_skipped and "determinants" in a._post_hf_skipped["fci"]


def test_preflight_strict_stops_at_startup():
    a = _h2_args(post_hf="fci", post_hf_max_determinants=10, post_hf_strict=True)
    with pytest.raises(RuntimeError, match="cannot run"):
        core._post_hf_preflight(a, _h2())


def test_preflight_rejects_unknown_method():
    a = _h2_args(post_hf="ccsdtq")
    with pytest.raises(RuntimeError, match="Unknown --post-hf method"):
        core._post_hf_preflight(a, _h2())


def test_preflight_rejects_impossible_active_space():
    a = _h2_args(post_hf="casci", post_hf_cas="2,400")
    with pytest.raises(RuntimeError):
        core._post_hf_preflight(a, _h2())
