"""Compatibility matrix: method x Hamiltonian x charge x multiplicity smoke runs of catrina-scf.

Each cell runs one small job (closed shells, cations, anions, radicals, a triplet) and records the status, the
energy and the time; a cell passes when the run ends with status 0 and prints a final energy, or ends with a
clear refusal (status 1/2 with a "not implemented"/"needs" message) for a combination CATRINA does not offer.
Results: validation/compat/compat_matrix.json and .md.

python tools/compat_matrix.py [--out validation/compat] [--only NAME,...]
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time

SPECIES = {
    # name: (xyz body, charge, multiplicity)
    "H2O": ("O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467", 0, 1),
    "H2O+": ("O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467", 1, 2),
    "OH-": ("O 0 0 0\nH 0 0 0.97", -1, 1),
    "NO": ("N 0 0 0\nO 0 0 1.15", 0, 2),
    "O2": ("O 0 0 0\nO 0 0 1.21", 0, 3),
    "CH2": ("C 0 0 0.1\nH 0 0.99 -0.3\nH 0 -0.99 -0.3", 0, 3),
    "HeH+": ("He 0 0 0\nH 0 0 0.774", 1, 1),
    "Li-": ("Li 0 0 0", -1, 1),
    "HBr": ("H 0 0 0\nBr 0 0 1.41", 0, 1),
}

# name: (args, species it applies to, needs closed shell)
METHODS = [
    ("R(O)HF", "--method rhf", False),
    ("R(O)KS-B3LYP", "--method rks --xc b3lyp", False),
    ("UHF", "--method uhf", False),
    ("R(O)HF-MP2", "--method rhf --correlation mp2", False),
    ("R(O)HF-CCSD(T)", "--method rhf --correlation ccsd(t)", False),
    ("UKS-PBE0", "--method uks --xc pbe0", False),
    ("UHF-CCSD(T)", "--method uhf --correlation ccsd(t)", False),
    ("RHF-CASSCF(4,4)", "--method rhf --correlation casscf --cas 4,4", False),
    ("sfX2C-UHF-MP2", "--method uhf --hamiltonian sfx2c1e --correlation mp2", False),
    ("X2C-GHF", "--method ghf --hamiltonian x2c1e", False),
    ("DKH2-UKS", "--method uks --xc pbe --hamiltonian dkh2", False),
    ("DHF", "--method dhf", False),
]

ENERGY = re.compile(r"E\(total\) = (-\d+\.\d{6,})|^E = (-\d+\.\d{6,}) Eh", re.M)


def run(cell, xyz, charge, mult, args, work, timeout):
    f = os.path.join(work, f"{cell}.xyz")
    nat = len(xyz.splitlines())
    with open(f, "w") as h:
        h.write(f"{nat}\n\n{xyz}\n")
    basis = "cc-pvdz" if "Br" not in xyz else "dyall-v2z" if "dhf" in args else "cc-pvdz-dk"
    cmd = (["catrina-scf", f, "--basis", basis, "--charge", str(charge), "--multiplicity", str(mult)]
           + args.split())
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=work,
                           env=dict(os.environ, OMP_NUM_THREADS="2"))
        status, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        status, out = "timeout", ""
    dt = time.time() - t0
    found = ENERGY.findall(out)
    tot = [a for a, b in found if a]
    es = tot or [b for a, b in found if b]
    tail = [ln for ln in out.splitlines() if ln.strip()][-3:]
    refused = status in (1, 2) and "Traceback" not in out and "CATRINA failed" not in out and re.search(r"not implemented|needs|must be|but the molecule has|cannot|NotImplemented|requires", out)
    ok = (status == 0 and bool(es)) or bool(refused)
    return {"cell": cell, "status": status, "seconds": round(dt, 1), "energy": float(es[-1]) if es else None,
            "refused": bool(refused), "ok": ok, "tail": tail, "command": " ".join(cmd[1:])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validation/compat")
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args(argv)
    only = set(filter(None, a.only.split(",")))
    work = tempfile.mkdtemp(prefix="catrina_compat_")
    rows = []
    for mname, margs, closed_only in METHODS:
        if only and mname not in only:
            continue
        for sname, (xyz, q, m) in SPECIES.items():
            if closed_only and m != 1:
                continue
            args = margs
            r = run(re.sub(r"[^A-Za-z0-9_]", "", f"{mname}_{sname}".replace("+", "p").replace("-", "m")),
                    xyz, q, m, args, work, a.timeout)
            r.update(method=mname, species=sname, charge=q, multiplicity=m)
            rows.append(r)
            print(f"{mname:16s} {sname:6s} q={q:+d} 2S+1={m}: status {r['status']}, "
                  f"{'refused' if r['refused'] else r['energy']}, {r['seconds']} s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "compat_matrix.json"), "w") as f:
        json.dump(rows, f, indent=1)
    meth = [m for m, _, _ in METHODS if not only or m in only]
    lines = ["| method | " + " | ".join(SPECIES) + " |", "|---" * (len(SPECIES) + 1) + "|"]
    for mname in meth:
        cells = []
        for s in SPECIES:
            r = next((x for x in rows if x["method"] == mname and x["species"] == s), None)
            cells.append("—" if r is None else ("ok" if r["ok"] and not r["refused"] else
                                                 "refused" if r["refused"] else f"FAIL ({r['status']})"))
        lines.append(f"| {mname} | " + " | ".join(cells) + " |")
    with open(os.path.join(a.out, "compat_matrix.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
