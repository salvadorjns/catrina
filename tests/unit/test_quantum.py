"""Qubit Hamiltonian (Jordan-Wigner), VQE-UCCSD and phase estimation (catrina.quantum)."""
import json

import numpy as np
import pytest

from catrina import quantum as Q


def test_h2_qubit_hamiltonian_vqe_and_qpe(tmp_path):
    """H2/STO-3G at 0.735 A: 4 qubits, 15 Pauli strings; the lowest N=2, Sz=0 eigenvalue is PySCF's full CI;
    VQE-UCCSD reaches it (UCCSD is exact for two electrons); phase estimation lands within its resolution."""
    from pyscf import fci, gto, scf
    (tmp_path / "h2.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.735\n")
    assert Q.main([str(tmp_path / "h2.xyz"), "--vqe", "--qpe", "10", "--pauli", str(tmp_path / "p.txt"),
                   "--json", str(tmp_path / "q.json")]) == 0
    r = json.loads((tmp_path / "q.json").read_text())
    from catrina.methods_extra import build_mol                  # the same BSE basis as catrina-quantum
    mf = scf.RHF(build_mol(str(tmp_path / "h2.xyz"), "sto-3g")).run(conv_tol=1e-12)
    efci = fci.FCI(mf).kernel()[0]
    assert r["qubits"] == 4 and r["pauli_terms"] == 15
    assert r["e_hf"] == pytest.approx(mf.e_tot, abs=1e-10)
    assert r["e_exact_sector"] == pytest.approx(efci, abs=1e-10)
    assert abs(r["e_vqe"] - efci) < 1e-8
    assert abs(r["e_qpe"] - efci) <= r["qpe_resolution"]


def test_lih_active_space_vqe_equals_casci(tmp_path):
    from pyscf import gto, mcscf, scf
    (tmp_path / "lih.xyz").write_text("2\n\nLi 0 0 0\nH 0 0 1.595\n")
    assert Q.main([str(tmp_path / "lih.xyz"), "--cas", "2,4", "--vqe", "--json", str(tmp_path / "q.json")]) == 0
    r = json.loads((tmp_path / "q.json").read_text())
    from catrina.methods_extra import build_mol
    mf = scf.RHF(build_mol(str(tmp_path / "lih.xyz"), "sto-3g")).run(conv_tol=1e-12)
    cas = mcscf.CASCI(mf, 4, 2)
    cas.verbose = 0
    e = cas.kernel()[0]
    assert r["e_exact_sector"] == pytest.approx(e, abs=1e-9) and abs(r["e_vqe"] - e) < 1e-7
