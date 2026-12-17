#!/usr/bin/env python3
"""Evaluate the qtaim_soc validation suite and write validation_report.md / .json.

usage: python3 check_suite.py SUITE_DIR

For every job directory the checker reads the run's own result files
(atomic_properties.json, critical_point_properties.json, molecular_graph.json,
qtaim_x2c_decoupled_density_contract.json, the execution log) and, when present, the
AIMAll summary <name>.sum of the ORCA wavefunction.  It applies the acceptance
criteria of suite.CRITERIA:

  A  run completed with FINAL SCIENTIFIC STATUS: PASS_INTERNAL_QC
  B  electron closure |sum N(A) - N|                        <= 5e-4 (target 1e-4)
  C  atomic Laplacian integrals max |L(A)|                   <= 1e-3 au
  D  critical-point counts as expected, Poincare-Hopf = 1
  E  symmetry-equivalent atoms: |q(A) - q(B)|               <= 2e-4
  F  LI/DI sum rule |N(A) - LI(A) - 1/2 sum DI|             <= max(1e-5, 2 |closure error|)
     (per-atom quantity: atomic integration errors do not cancel as in the closure)
  G  density provenance: positive-energy density, SOC present (spin-flip ratio > 0)
  H  rotation invariance (variants *_rot): |dq| <= 2e-4, |d rho_BCP| <= 1e-6
  I  light molecules vs AIMAll on the ORCA HF wavefunction (if .sum present):
     |dq| <= 2e-3, |d rho_BCP| <= 5e-4 (relativistic effects are ~1e-4 here)
  J  Breit effect (hi vs hi_dc): reported, expected small (|dq| < 1e-2)
"""
import json, re, sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite import MOLECULES, VARIANTS, CRITERIA, LIGHT


def load_run(d, name):
    """Collect the result files of one job directory (None if the run did not finish)."""
    arts = sorted(glob.glob(str(d / f"{name}_qtaim_v*_artifacts")))
    out = {"dir": str(d), "finished": False}
    logtxt = ""
    for f in [d / "qtaim.out"] + ([Path(arts[-1]) / f"{name}_execution.log"] if arts else []):
        if f.exists():
            logtxt += f.read_text(errors="replace")
    out["status"] = (re.findall(r"FINAL SCIENTIFIC STATUS: (\w+)", logtxt) or ["NOT_FINISHED"])[-1]
    fatal = re.findall(r"FATAL: (.*)", logtxt)
    out["fatal"] = fatal[-1][:300] if fatal else None
    if not arts:
        return out
    q = Path(arts[-1]) / "qtaim_x2c_projected_dhf"
    try:
        ap = json.loads((q / "atomic_properties.json").read_text())
        cps = json.loads((q / "critical_point_properties.json").read_text())["records"]
        mg = json.loads((q / "molecular_graph.json").read_text())
    except Exception:
        return out
    prov = {}
    pf = Path(arts[-1]) / "qtaim_x2c_decoupled_density_contract.json"
    if pf.exists():
        prov = json.loads(pf.read_text())
    out.update(finished=True, atoms=ap["atoms"], pairs=ap["pairs"], cps=cps, counts=mg["counts"],
               ph=mg["poincare_hopf"]["n-b+r-c"], provenance=prov)
    return out


def read_aimall_sum(path):
    """Atomic charges and BCP densities from an AIMAll .sum file (tolerant parser)."""
    txt = Path(path).read_text(errors="replace")
    q = {}
    m = re.search(r"Atom\s+q\(A\)\s+L\(A\).*?\n-+\n(.*?)\n-+", txt, re.S)
    if m:
        for line in m.group(1).splitlines():
            t = line.split()
            if len(t) >= 2 and re.match(r"[A-Z][a-z]?\d+", t[0]):
                q[int(re.sub(r"\D", "", t[0]))] = float(t[1].replace("D", "E"))
    bcp = []
    for blk in re.split(r"\n\s*CP#\s*", txt)[1:]:
        if "(3,-1)" in blk:
            r = re.search(r"\bRho\s*=\s*([-+0-9.EeDd]+)", blk)
            if r:
                bcp.append(float(r.group(1).replace("D", "E")))
    return q, sorted(bcp)


def check_molecule(mol, run):
    res = {"name": mol["name"], "purpose": mol["purpose"], "status": run["status"], "checks": {}}
    c = res["checks"]
    c["A_completed"] = {"pass": run["status"] == "PASS_INTERNAL_QC", "value": run["status"], "detail": run.get("fatal")}
    if not run.get("finished"):
        return res
    atoms = run["atoms"]
    N = sum(a["population_e"] for a in atoms)                       # sum_A N(A)
    nuclear = round(sum(a["population_e"] + a["charge_e"] for a in atoms))   # sum_A Z_A  (q = Z - N)
    err = abs(N - (nuclear - mol["charge"]))
    c["B_closure"] = {"pass": err <= CRITERIA["electron_closure_abs"], "value": err,
                      "target_met": err <= CRITERIA["electron_closure_target"]}
    lmax = max(abs(a["L_A"]) for a in atoms)
    c["C_laplacian"] = {"pass": lmax <= CRITERIA["laplacian_abs"], "value": lmax}
    if mol["cps"] is not None:
        # a molecule close to a topological catastrophe may list alternative CP sets
        # (cps_alternatives), e.g. B2H6 with or without the Hb-Hb bond path
        sets = [mol["cps"]] + list(mol.get("cps_alternatives", []))
        ok = any(all(run["counts"].get(k, 0) == v for k, v in cs.items()) for cs in sets) and run["ph"] == 1
    else:
        ok = run["ph"] == 1
    c["D_topology"] = {"pass": ok, "value": run["counts"], "poincare_hopf": run["ph"]}
    dev = 0.0
    for grp in mol["equivalent"]:
        qs = [atoms[i - 1]["charge_e"] for i in grp]
        dev = max(dev, max(qs) - min(qs))
    c["E_equivalence"] = {"pass": dev <= CRITERIA["equivalent_atoms_charge"], "value": dev}
    sr = max(abs(a.get("LI_DI_closure_error", 0.0)) for a in atoms)
    c["F_LI_DI_sum_rule"] = {"pass": sr <= max(CRITERIA["li_di_sum_rule"], 2 * err), "value": sr}
    p = run.get("provenance", {})
    flip = p.get("soc_spin_flip_ratio_large_component")
    c["G_provenance"] = {"pass": bool(p.get("status") == "PASS" and p.get("field_holds_exact_representation_density")
                                       and (flip or 0) > 0),
                         "value": {"P+_defect": p.get("positive_energy_retention_defect_metric"),
                                   "N_small": p.get("electron_number_small_component"), "spin_flip_ratio": flip}}
    return res


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "suite")
    runs = {m["name"]: load_run(root / m["name"], m["name"]) for m in MOLECULES}
    runs.update({v["name"]: load_run(root / v["name"], v["name"]) for v in VARIANTS})
    report = {"molecules": [], "variants": []}
    for m in MOLECULES:
        r = check_molecule(m, runs[m["name"]])
        sumf = root / m["name"] / f"{m['name']}.sum"
        if m["name"] in LIGHT and sumf.exists() and runs[m["name"]].get("finished"):
            qa, ba = read_aimall_sum(sumf)
            dq = max((abs(a["charge_e"] - qa[a["atom_index"] + 1]) for a in runs[m["name"]]["atoms"]
                      if a["atom_index"] + 1 in qa), default=float("nan"))
            bq = sorted(cp["rho"] for cp in runs[m["name"]]["cps"] if cp["type"] == "BCP")
            db = max((abs(x - y) for x, y in zip(bq, ba)), default=float("nan"))
            r["checks"]["I_aimall"] = {"pass": dq <= CRITERIA["aimall_light_charge"] and db <= CRITERIA["aimall_light_rho_bcp"],
                                       "value": {"max_dq": dq, "max_drho_bcp": db}}
        report["molecules"].append(r)
    for v in VARIANTS:
        a, b = runs[v["base"]], runs[v["name"]]
        rec = {"name": v["name"], "purpose": v["purpose"], "status": b["status"]}
        if a.get("finished") and b.get("finished"):
            dq = max(abs(x["charge_e"] - y["charge_e"]) for x, y in zip(a["atoms"], b["atoms"]))
            ra = sorted(cp["rho"] for cp in a["cps"] if cp["type"] == "BCP")
            rb = sorted(cp["rho"] for cp in b["cps"] if cp["type"] == "BCP")
            drho = max((abs(x - y) for x, y in zip(ra, rb)), default=0.0)
            if v["rotate"]:
                rec["H_rotation"] = {"pass": dq <= CRITERIA["rotation_charge"] and drho <= CRITERIA["rotation_rho_bcp"],
                                     "max_dq": dq, "max_drho_bcp": drho}
            else:
                rec["J_breit_effect"] = {"pass": dq < 1e-2, "max_dq": dq, "max_drho_bcp": drho}
        report["variants"].append(rec)
    (root / "validation_report.json").write_text(json.dumps(report, indent=2, default=str))
    lines = ["# qtaim_soc validation report", "",
             "| molecule | status | closure | max abs L(A) | topology | equivalence | sum rule | provenance | AIMAll |",
             "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda ck, key="value": ("–" if ck is None else ("PASS " if ck["pass"] else "FAIL ") +
                                   (f"{ck[key]:.1e}" if isinstance(ck.get(key), float) else ""))
    for r in report["molecules"]:
        ck = r["checks"]
        lines.append(f"| {r['name']} | {r['status']} | {fmt(ck.get('B_closure'))} | {fmt(ck.get('C_laplacian'))} | "
                     f"{fmt(ck.get('D_topology'), 'poincare_hopf')} | {fmt(ck.get('E_equivalence'))} | "
                     f"{fmt(ck.get('F_LI_DI_sum_rule'))} | {'PASS' if ck.get('G_provenance', {}).get('pass') else 'FAIL'} | "
                     f"{'PASS' if ck.get('I_aimall', {}).get('pass') else ('–' if 'I_aimall' not in ck else 'FAIL')} |")
    lines += ["", "| variant | status | result |", "|---|---|---|"]
    for v in report["variants"]:
        k = "H_rotation" if "H_rotation" in v else "J_breit_effect"
        res = v.get(k)
        lines.append(f"| {v['name']} | {v['status']} | " + ("–" if res is None else
                     f"{'PASS' if res['pass'] else 'FAIL'} max dq={res['max_dq']:.1e} max d rho_BCP={res['max_drho_bcp']:.1e}") + " |")
    (root / "validation_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
