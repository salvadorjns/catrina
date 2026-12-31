"""Localization-delocalization matrices (catrina.ldm): sum rules, superatoms, distances, the state-folder reader and
the CLI on a real engine run."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from catrina.ldm import LDM, path_table


def _water(tmp_path, li_o=8.6427, di_oh=0.6126, di_hh=0.0065, name="qtaim_x"):
    d = tmp_path / name
    d.mkdir()
    li_h = 0.0628
    N = [li_o + di_oh, li_h + (di_oh + di_hh) / 2, li_h + (di_oh + di_hh) / 2]
    rows = ["atom_index,element,label,population_e,LI"] + [f"{i},{e},{e}{i + 1},{n},{l}" for i, (e, n, l)
                                                           in enumerate(zip("OHH", N, (li_o, li_h, li_h)))]
    (d / "atomic_properties.csv").write_text("\n".join(rows) + "\n")
    (d / "delocalization_pairs.csv").write_text(f"atom_i,atom_j,DI,DI_2rdm\n0,1,{di_oh},{di_oh}\n0,2,{di_oh},{di_oh}\n"
                                                f"1,2,{di_hh},{di_hh}\n")
    return d


def test_sum_rules_and_split(tmp_path):
    L = LDM.from_state(_water(tmp_path))
    assert np.allclose(L.zeta, L.zeta.T)
    assert np.abs(L.closure()).max() < 1e-12
    assert L.zeta.sum() == pytest.approx(L.N_atoms.sum())
    assert L.localized() + L.delocalized() == pytest.approx(L.zeta.sum())
    assert L.delocalized() == pytest.approx(2 * 0.6126 + 0.0065)
    w, v = L.eig()
    assert np.allclose(v @ np.diag(w) @ v.T, L.zeta) and w.sum() == pytest.approx(L.localized())


def test_superatoms_keep_the_sum_rules(tmp_path):
    L = LDM.from_state(_water(tmp_path))
    S = L.coarse([[1, 2]])
    assert S.labels == ["H2+H3", "O1"] and S.zeta.sum() == pytest.approx(L.zeta.sum())
    assert np.abs(S.closure()).max() < 1e-12
    assert S.zeta[0, 0] == pytest.approx(2 * 0.0628 + 0.0065)       # LI(H2) + LI(H3) + DI(H2,H3)


def test_distances_and_permutation(tmp_path):
    a = LDM.from_state(_water(tmp_path))
    b = LDM.from_state(_water(tmp_path, di_oh=0.60, name="q2"))
    p = [0, 2, 1]
    c = LDM(a.zeta[np.ix_(p, p)], [a.labels[i] for i in p], [a.elements[i] for i in p])
    assert a.distance(a) == 0 and a.distance(c, "best") < 1e-12 and a.spectrum_distance(c) < 1e-12
    assert a.distance(b) == pytest.approx(np.linalg.norm(a.zeta - b.zeta))
    t = path_table([a, b, a])
    assert t[1]["d_first"] == pytest.approx(t[1]["d_previous"]) and t[2]["d_first"] == pytest.approx(0)
    with pytest.raises(ValueError):
        LDM(np.array([[1.0, 2.0], [0.0, 1.0]]), ["A", "B"])


def test_other_di_column(tmp_path):
    L = LDM.from_state(_water(tmp_path), "DI_2rdm")
    assert L.di_column == "DI_2rdm"
    with pytest.raises(KeyError):
        LDM.from_state(_water(tmp_path, name="q3"), "DI_muller")


@pytest.mark.slow
def test_engine_water_ldm_cli(tmp_path):
    """A real catrina-engine QTAIM run (water, cc-pVDZ): closure below 1e-4 e, N = 10, CLI writes JSON/CSV/PNG."""
    if shutil.which("catrina-engine") is None:
        pytest.skip("catrina-engine not on PATH")
    (tmp_path / "h2o.xyz").write_text("3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n")
    subprocess.run(["catrina-engine", "h2o.xyz", "--basis", "cc-pVDZ"], cwd=tmp_path, check=True,
                   capture_output=True, timeout=3000)
    art = next(tmp_path.glob("*_artifacts"))
    L = LDM.from_state(art)
    assert L.n == 3 and np.abs(L.closure()).max() < 1e-4 and L.zeta.sum() == pytest.approx(10.0, abs=1e-3)
    assert 0.5 < 2 * L.zeta[0, 1] < 0.8 and L.zeta[0, 0] > 8.0
    subprocess.run(["catrina-ldm", str(art), "-o", str(tmp_path / "w")], check=True, capture_output=True)
    d = json.loads((tmp_path / "w.json").read_text())
    assert d["ldm"][0]["closure_error_max"] < 1e-4 and (tmp_path / "w.png").exists()
