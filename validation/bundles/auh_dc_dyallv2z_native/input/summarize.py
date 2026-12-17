"""Internal-consistency comparisons of the AuH QTAIM run (evidence level E1: conservation laws of the partition)."""
import csv
import json

rows = [r for r in csv.DictReader(open("artifacts/auh_qtaim_properties.csv")) if r["Atom"] != "Total"]   # skip the summary row
N = {r["Atom"]: float(r["N(A)"]) for r in rows}
q = {r["Atom"]: float(r["q(A)"]) for r in rows}
li = {r["Atom"]: float(r["LI(A)"]) for r in rows}
di = float(rows[0]["DI(A,A')/2"]) * 2
comps = [
    {"name": "sum of basin populations", "value": sum(N.values()), "reference": 80.0, "tol": 1e-3, "unit": "e"},
    {"name": "sum of atomic charges", "value": sum(q.values()), "reference": 0.0, "tol": 1e-3, "unit": "e"},
    {"name": "N(Au) - LI(Au) - DI/2", "value": N["Au1"] - li["Au1"] - di / 2, "reference": 0.0, "tol": 1e-3, "unit": "e"},
    {"name": "N(H) - LI(H) - DI/2", "value": N["H2"] - li["H2"] - di / 2, "reference": 0.0, "tol": 1e-3, "unit": "e"},
]
print("@@BUNDLE " + json.dumps({
    "system": "AuH, r from input/auh.xyz, Dirac-Coulomb 4c, dyall-v2z, Gaussian nucleus, native set-up",
    "observable": "QTAIM charges, localization and delocalization indices",
    "results": {"N": N, "q": q, "LI": li, "DI": di},
    "oracle": {"values": {"electrons": 80, "charge": 0},
               "source": "conservation laws of the QTAIM partition (sum rules), no external program",
               "independence": "E1: internal consistency only; no independent 4c QTAIM reference is available "
                               "in this environment (DIRAC/ReSpect not installed)"},
    "comparisons": comps}))
