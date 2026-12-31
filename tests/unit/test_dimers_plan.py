"""The Miztli dimers campaign promises in its README only what its job generator builds (an independent audit
found a four-component current plane announced but never generated), and its reports flag a reference geometry
that was not optimized."""
import json
import sys
from pathlib import Path

LIB = Path(__file__).resolve().parents[2] / "tools" / "dimers" / "lib"


def _cp():
    sys.path.insert(0, str(LIB))
    import campaign as CP
    import systems as SY
    return CP, SY


def test_current_steps_only_where_catrina_has_a_current_density():
    """Scalar current for NR/sfX2C/DKH; the 4c current for closed-shell Dirac-Coulomb levels; nothing else."""
    CP, SY = _cp()
    st = CP.settings(str(LIB.parent))
    for s in SY.systems():
        for lid, fam, par in CP.levels():
            names = [n for n, _ in CP.level_steps(s, fam, par, "BASIS", st)]
            if fam == "scalar" and par != "zora":
                assert "current" in names, lid
            else:
                assert "current" not in names, lid        # the scalar-current step: no 2c/ZORA current exists
            # the four-component current: closed-shell Dirac-Coulomb only (no Gaunt/Breit or open-shell response)
            assert ("current-4c" in names) == (fam == "4c" and par == "coulomb" and s["mult"] == 1), lid
    readme = (LIB.parent / "README.md").read_text()
    row4c = next(l for l in readme.splitlines() if l.startswith("| 4c-coulomb"))
    assert "current-4c" in row4c and "No current with Gaunt or Breit" in row4c


def test_fallback_reference_geometry_is_flagged(tmp_path):
    CP, SY = _cp()
    import analyze as AN
    d = tmp_path / "C2H6" / "C2H6-opt" / "optimization"
    d.mkdir(parents=True)
    (d / "reference.json").write_text(json.dumps({"fallback": True, "note": "reference geometry = starting value "
                                                  "from NIST CCCBDB", "q": {"rCC": 1.53}}))
    t = AN.reference_status(str(tmp_path), "C2H6")
    assert t.startswith("NOT OPTIMIZED") and "CCCBDB" in t
    (d / "reference.json").write_text(json.dumps({"fallback": False, "level": "4c Dirac-Coulomb CCSD(T)",
                                                  "basis": "dyall-v3z", "q": {"rCC": 1.52}}))
    assert AN.reference_status(str(tmp_path), "C2H6").startswith("optimized: 4c")
