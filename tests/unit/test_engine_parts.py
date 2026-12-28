"""engine/core.py as master of ceremonies: its parts, its stages, and the cache identities kept unchanged."""
import pickle

import catrina.engine.core as core

# The persistent 4c SCF cache and the X2C density cache are keyed by the source text of these functions. The
# values below are those of the single-file engine before the split: a change here invalidates every cached
# 4c SCF solution of every user and must be deliberate.
SCF_CLOSED = "41fe568ef0b7bcaa2bfbe5841351dd33ed517f2a4fe7ed7b714d0d8dc055ead6"
SCF_OPEN = "bd1b77b73ec5450279e7653c5923a4a7f9833cbe2d1839a11f68064bb7126b5f"
X2C_DENSITY = "97d8be306c393e29d089935dce70caa70bf76851d760d59585cd99b69baf0634"


def test_cache_identities_unchanged():
    crit = core._qtaim_scf_critical_functions()
    assert core._qtaim_normalized_scf_source_signature(crit) == SCF_CLOSED
    assert core._qtaim_normalized_scf_source_signature(
        tuple(crit) + ("_run_dhf_stage_open_shell", "_dhf_no_pair_stability", "_dhf_open_shell_orientation_check",
                       "_dhf_spin_rotated_guess")) == SCF_OPEN
    assert core._qtaim_source_signature(
        ("project_dhf_density_to_x2c", "reconstruct_x2c_transformation", "reconstruct_x2c_density",
         "transform_dhf_density_to_spinorbital_basis", "PhysicalDensity4C")) == X2C_DENSITY


def test_parts_loaded_and_pickle():
    assert len(core.ENGINE_PARTS) >= 40
    names = set()
    for p in core.ENGINE_PARTS:
        assert not (set(p["defines"]) & names - {"annotations"}), p["name"]     # every name defined once
        names |= set(p["defines"])
    assert "main_workflow" in core.where("main_workflow") and "core_parts" in core.where("main_workflow")
    assert core.where("build_dhf").split(":")[1].strip().endswith("core.py")
    assert pickle.loads(pickle.dumps(core.find_cps)) is core.find_cps
    assert core.SourceOrbitals.__module__ == "catrina.engine.core"


def test_stage_clock_records():
    n0 = len(core.STAGE_RECORD)
    with core._stage_clock("scf", "unit_test_stage"):
        pass
    try:
        with core._stage_clock("scf", "unit_test_stage"):
            raise ValueError("probe")
    except ValueError:
        pass
    rec = [r for r in core.STAGE_RECORD if r["function"] == "unit_test_stage"][0]
    assert rec["calls"] == 2 and rec["raised"] == 1 and "probe" in rec["error"]
    assert any("unit_test_stage" in ln for ln in core.stage_report_lines())
    core.STAGE_RECORD[:] = core.STAGE_RECORD[:n0]
