#!/usr/bin/env python3
"""Print the plan of the campaign: systems, levels, steps and the number of jobs.  Python >= 3.6, stdlib only."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign as CP  # noqa: E402
import systems as SY  # noqa: E402

root = os.path.dirname(HERE)
st = CP.settings(root)
sy = SY.systems()
print("Systems (%d):" % len(sy))
for s in sy:
    k = "R" if "R" in s["q0"] else "rCC"
    print("  %-7s 2S+1=%d  start %s=%.4f A  CAS(%d,%d)  bond order %-28s %s" % (
        s["name"], s["mult"], k, s["q0"][k], s["cas"][0], s["cas"][1], s["bond_order"], s["source"]))
print()
print("Reference optimization: 4c Dirac-Coulomb CCSD(T), levels in order: " +
      ", ".join("%s%s" % (b, " + virtual cutoff %g Eh" % st["virtual_cutoff"] if v == "vc" else "") for b, v in st["opt_levels"]))
print("Points: " + ", ".join(CP.point_label(d) for d in st["stretches"]) + " (A added to the reference bond; frozen)")
print("Bases: " + ", ".join("%s=%s" % kv for kv in sorted(st["bases"].items())))
print()
print("Levels of every point and basis:")
s0 = sy[0]
for lid, fam, par in CP.levels():
    steps = CP.level_steps(s0, fam, par, "BASIS", st)
    print("  %-16s %s" % (lid, " ".join(n for n, _ in steps)))
nj = len(sy) * len(st["stretches"]) * len(st["bases"]) * len(CP.levels())
print()
print("Jobs: %d optimizations + %d point jobs (%d systems x %d points x %d bases x %d levels)" % (
    len(sy), nj, len(sy), len(st["stretches"]), len(st["bases"]), len(CP.levels())))
