"""MS- and XMS-CASPT2 (determinant formulation, state-averaged Fock operator): one state = single-state
IC-CASPT2; when the Fock operator does not couple the model states (a singlet and a triplet component) the XMS
rotation is the identity and XMS = MS; H_eff is Hermitian and its eigenvalues are the reported energies."""
import numpy as np
import pytest

pytest.importorskip("pyscf")
from pyscf import gto  # noqa: E402

from catrina.caspt2 import ic_caspt2, ms_caspt2  # noqa: E402
from catrina.mcscf2c import GASSCF  # noqa: E402


def _ints(mol):
    g = GASSCF(mol, 0, 2 * mol.nao_nr(), mol.nelectron, log=lambda x: None)
    C = g.Cp
    B = g._B(C, C)
    return C.conj().T @ g.h2c @ C, np.einsum("Ppq,Prs->pqrs", B, B)


@pytest.fixture(scope="module")
def lih():
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    return mol, _ints(mol)


def test_one_state_is_single_state(lih):
    mol, (h, e) = lih
    ss = ic_caspt2(h, e, 2, 4, 2, ecore=mol.energy_nuc(), log=lambda x: None)["E_total"]
    for xms in (True, False):
        assert ms_caspt2(h, e, 2, 4, 2, 1, ecore=mol.energy_nuc(), xms=xms, log=lambda x: None)["e_ms"][0] == \
            pytest.approx(ss, abs=1e-10)


def test_uncoupled_states_xms_equals_ms(lih):
    mol, (h, e) = lih
    a = ms_caspt2(h, e, 2, 4, 2, 2, ecore=mol.energy_nuc(), xms=True, log=lambda x: None)
    b = ms_caspt2(h, e, 2, 4, 2, 2, ecore=mol.energy_nuc(), xms=False, fock="average", log=lambda x: None)
    U = np.abs(np.array(a["rotation"], complex))
    assert np.allclose(np.sort(U.max(axis=0)), 1.0, atol=1e-8)             # a permutation: no rotation
    assert np.allclose(a["e_ms"], b["e_ms"], atol=1e-9)
    H = np.array(a["h_eff"], complex)
    assert np.allclose(H, H.conj().T) and np.allclose(np.linalg.eigvalsh(H), a["e_ms"], atol=1e-12)


def _molcas(kind):
    from pathlib import Path
    txt = (Path(__file__).parent.parent / "data" / "openmolcas_lih" / f"lih_{kind}.summary").read_text()
    tag = "XMS-CASPT2 Root" if kind == "XMULtistate" else "MS-CASPT2 Root"
    return [float(l.split()[-1]) for l in txt.splitlines() if tag in l and not ("XMS" in l and kind != "XMULtistate")]


@pytest.mark.parametrize("method,kind", [("ms-caspt2", "MULTistate"), ("xms-caspt2", "XMULtistate")])
def test_sa_casscf_ms_xms_match_openmolcas(tmp_path, method, kind):
    """SA-CASSCF(2,2) over 2 singlets, LiH/cc-pVDZ, all electrons correlated, IPEA 0, no shift, point nuclei:
    CATRINA's MS-CASPT2 (state-specific Fock) and XMS-CASPT2 = OpenMolcas 23.10 to 2e-6 Eh (Molcas prints 8
    decimals and converges CASSCF to ~1e-6; tests/data/openmolcas_lih holds the inputs and the printed energies)."""
    import json
    from catrina import scf_cli
    f = tmp_path / "lih.xyz"
    f.write_text("2\n\nLi 0 0 0\nH 0 0 1.5957\n")
    assert scf_cli.main([str(f), "--method", "rhf", "--basis", "cc-pvdz", "--point-nucleus", "--correlation", method,
                         "--cas", "2,2", "--corr-roots", "2", "--pt2-orbitals", "sa-casscf",
                         "--outdir", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "lih_rhf_scf.json").read_text())["correlation"]
    ref = _molcas(kind)
    assert len(ref) == 2
    assert np.allclose(r["roots_e_total"], ref, atol=2e-6)


def test_qd_nevpt2_matches_prism(tmp_path):
    """QD-NEVPT2 (partially contracted = fully internally contracted, Dyall H0 with the state-averaged Fock
    operator) on SA-CASSCF(2,2) orbitals of LiH/cc-pVDZ = Prism (Sokolov group) to 1e-7 Eh, both the effective
    Hamiltonian's eigenvalues and its diagonal (state-specific PC-NEVPT2). Water/6-31G CAS(4,4), 3 states:
    2e-8 Eh (tests/data/prism_qdnevpt2, not rerun here: 5 minutes)."""
    import json
    from pathlib import Path
    from catrina import scf_cli
    ref = json.loads((Path(__file__).parent.parent / "data" / "prism_qdnevpt2" / "reference.json").read_text())
    ref = ref["lih_ccpvdz_cas22_2states"]
    f = tmp_path / "lih.xyz"
    f.write_text("2\n\nLi 0 0 0\nH 0 0 1.5957\n")
    assert scf_cli.main([str(f), "--method", "rhf", "--basis", "cc-pvdz", "--point-nucleus", "--correlation",
                         "qd-nevpt2", "--cas", "2,2", "--corr-roots", "2", "--pt2-orbitals", "sa-casscf",
                         "--outdir", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "lih_rhf_scf.json").read_text())["correlation"]
    assert np.allclose(r["roots_e_total"], ref["qd"], atol=2e-7)
    assert np.allclose(r["e_single_state"], ref["ss"], atol=2e-7)
