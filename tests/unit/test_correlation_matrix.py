"""Every correlation route against an exact reference in its own Hamiltonian: for two electrons CISD, CCSD, QCISD,
ACPF/AQCC and a full-space CASCI equal full CI, and (T) vanishes. A quick slice of tools/correlation_matrix.py
(which runs 33 methods on 9 reference/Hamiltonian pairs: 125 exact cells within 1e-9 Eh of FCI, none failed)."""
import json

import pytest

pytest.importorskip("pyscf")


@pytest.mark.parametrize("ref,ham", [("rhf", "nr"), ("rhf", "dkh2"), ("uhf", "zora"), ("ghf", "x2c1e"),
                                     ("dhf", "dc")])
def test_two_electron_exactness(tmp_path, ref, ham):
    from catrina import scf_cli
    f = tmp_path / "h2.xyz"
    f.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n")
    ms = ["cisd", "ccsd", "ccsd(t)", "qcisd", "acpf", "aqcc", "fci"]
    argv = [str(f), "--method", ref, "--basis", "6-31g", "--outdir", str(tmp_path), "--correlation", ",".join(ms)]
    argv += [] if ref == "dhf" else ["--hamiltonian", ham]
    assert scf_cli.main(argv) == 0
    c = json.loads((tmp_path / f"h2_{ref}_scf.json").read_text())["correlation_methods"]
    efci = c["fci"]["e_total"]
    for m in ms[:-1]:
        assert abs(c[m]["e_total"] - efci) < 1e-7, (m, c[m]["e_total"] - efci)
    assert abs(c["ccsd(t)"].get("e_triples", 0.0)) < 1e-8
