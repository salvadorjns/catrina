"""Real-time TDHF/TDDFT (catrina.rt_tddft): conservation laws, the linear-response limit and the energy balance
of a resonant pulse."""
import numpy as np
import pytest

from catrina import rt_tddft as R

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def water_hf():
    from pyscf import gto
    mol = gto.M(atom=WATER, basis="sto-3g", verbose=0)
    return R.ground_state(mol, "rhf", None)


def test_kick_spectrum_equals_linear_response_tdhf(water_hf):
    """A weak kick is the linear regime: the peaks of the real-time spectrum are the TDHF (RPA) excitation energies
    with a z transition dipole; the energy, the trace and the idempotency of D are conserved after the kick."""
    from pyscf import tdscf
    rt = R.RealTime(water_hf)
    F, E0 = rt.fock(water_hf.make_rdm1().astype(complex))
    assert E0 == pytest.approx(water_hf.e_tot, abs=1e-10)
    rec = rt.run(dt=0.2, steps=2500, kick=1e-4, axis="z", log=None)
    assert np.ptp(rec["energy"][1:]) < 1e-8
    assert np.ptp(rec["trace"]) < 1e-9 and max(rec["idempotency"]) < 1e-9
    w, S = R.spectrum(rec, wmax=2.0)
    pk = R.peaks(w, S)
    td = tdscf.TDHF(water_hf)
    td.nstates = 10
    td.kernel()
    bright = [e for e, d in zip(td.e, td.transition_dipole()) if d[2] ** 2 > 1e-2 and e < 2.0]
    assert len(pk) == len(bright) == 3
    rec2 = rt.run(dt=0.1, steps=5000, kick=1e-4, axis="z", log=None)
    pk2 = R.peaks(*R.spectrum(rec2, wmax=2.0))
    for p, p2, e in zip(pk, pk2, bright):
        assert abs(p2 - e) < 2.5e-3                      # dt = 0.1 au
        assert abs(p2 - e) < abs(p - e) / 2.5 + 3e-4     # second-order (Magnus) convergence in dt


def test_resonant_pulse_absorbs_energy_and_populates_virtuals(water_hf):
    """A sin^2 pulse at the first z-bright excitation absorbs about 2000 times more than an off-resonant one, and
    the absorbed energy equals the electrons promoted times the excitation energy."""
    rt = R.RealTime(water_hf)
    res = {}
    for w0 in (0.6123, 0.30):
        T = 2 * np.pi / w0 * 6
        rec = rt.run(dt=0.2, steps=int(T / 0.2) + 200, axis="z",
                     field=lambda t: 0.01 * np.sin(w0 * t) * np.sin(np.pi * min(t, T) / T) ** 2, log=None)
        occ = np.array(rec["occupations"][-1])
        res[w0] = (rec["energy"][-1] - rec["energy"][0], occ[5:].sum())
        assert np.ptp(rec["trace"]) < 1e-9
    dE, nv = res[0.6123]
    assert dE > 1000 * res[0.30][0]
    assert dE == pytest.approx(nv * 0.6123, rel=0.05)


def test_hybrid_functional_conserves_energy():
    """RT-TDDFT with a hybrid (the imaginary exchange term of a complex density): E(t = 0) is the SCF energy and the
    energy is conserved after the kick."""
    from pyscf import gto
    mol = gto.M(atom=WATER, basis="sto-3g", verbose=0)
    mf = R.ground_state(mol, "rks", "b3lyp")
    rt = R.RealTime(mf)
    assert rt.fock(mf.make_rdm1().astype(complex))[1] == pytest.approx(mf.e_tot, abs=1e-9)
    rec = rt.run(dt=0.2, steps=15, kick=1e-3, axis="z", log=None)
    assert np.ptp(rec["energy"][1:]) < 1e-8
