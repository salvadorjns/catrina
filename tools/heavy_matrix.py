"""Heavy-element generality matrix: every relativistic route of CATRINA on lanthanide, actinide and 6th-row
molecules, run as a user would (the command line), with a wall-time limit, on the machine at hand (the target is
2 cores and 8 GB).

Each cell records: status (ok / refused / failed / timeout), wall time, peak memory of the child, the last lines
of the output. "refused" is a clear refusal (memory admission, not implemented); "failed" a crash.

python tools/heavy_matrix.py [--out validation/heavy] [--only SPECIES,...] [--routes NAME,...] [--timeout 600]
"""
import argparse
import json
import os
import resource
import subprocess
import tempfile
import time

SPECIES = {
    # name: (xyz body, charge, multiplicity, basis)
    "AuH": ("Au 0 0 0\nH 0 0 1.524", 0, 1, "x2c-svpall"),
    "YbF": ("Yb 0 0 0\nF 0 0 2.016", 0, 2, "x2c-svpall"),
    "UO2++": ("U 0 0 0\nO 0 0 1.70\nO 0 0 -1.70", 2, 1, "sarc-dkh2"),
    "Se2": ("Se 0 0 0\nSe 0 0 2.166", 0, 3, "x2c-svpall"),
}

ROUTES = {
    # name: (program, args, applies to open shells, applies to closed shells)
    "sfX2C-HF": ("catrina-scf", "--method {hf} --hamiltonian sfx2c1e", True, True),
    "X2C-1e spinor HF": ("catrina-scf", "--method ghf --hamiltonian x2c1e", True, True),
    "eamfX2C spinor HF": ("catrina-scf", "--method ghf --hamiltonian x2c1e --amfx2c eamf", True, True),
    "DHF (4c)": ("catrina-scf", "--method dhf", True, True),
    "X2C-1e MP2": ("catrina-scf", "--method ghf --hamiltonian x2c1e --correlation mp2", True, True),
    "EFG X2C": ("catrina-scf", "--method ghf --hamiltonian x2c1e --efg", True, True),
    "NMR 4c DHF": ("catrina-scf", "--method dhf --nmr", False, True),
    "NMR X2C finite field": ("catrina-methods", "nmr-x2c --nmr-atoms 2", True, True),
    "NMR X2C eamf": ("catrina-methods", "nmr-x2c --nmr-atoms 2 --nmr-amf eamf", True, True),
    "ZFS X2C CASCI": ("catrina-methods", "zfs", True, False),
    "NMR London 4c (native)": ("catrina-methods", "nmr-london --atom 2 --four-component", True, True),
    "NMR London NR": ("catrina-methods", "nmr-london --atom 2", True, True),
    "EPR g 4c": ("catrina-scf", "--method dhf --gtensor", True, False),
    "EPR A 4c": ("catrina-scf", "--method dhf --hyperfine 2", True, False),
}


def run(cmd, timeout, cwd):
    t = time.time()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    import signal
    logf = os.path.join(cwd, "cell.log")
    with open(logf, "w") as fh:
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2")))
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)          # the whole group: the shell and the program under it
            p.wait()
            code = "timeout"
    out = open(logf, errors="replace").read().strip().splitlines()
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    txt = "\n".join(out[-12:])
    if code == "timeout":
        status = "timeout"
    elif code == 0:
        status = "ok"
    elif any(k in txt.lower() for k in ("estimated", "not implemented", "needs", "only", "refus", "budget")):
        status = "refused"
    else:
        status = "failed"
    return {"status": status, "seconds": round(time.time() - t, 1), "peak_rss_mb_upper": round(max(peak, before) / 1024, 1),
            "tail": txt[-1500:], "command": cmd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validation/heavy")
    ap.add_argument("--only", default="")
    ap.add_argument("--routes", default="")
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "heavy_matrix.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    sp = [s for s in SPECIES if not a.only or s in a.only.split(",")]
    rt = [r for r in ROUTES if not a.routes or r in a.routes.split(",")]
    for s in sp:
        body, q, mult, basis = SPECIES[s]
        d = tempfile.mkdtemp(prefix="heavy_")
        xyz = os.path.join(d, "m.xyz")
        open(xyz, "w").write(f"{len(body.splitlines())}\n{s}\n{body}\n")
        for r in rt:
            prog, args, op, cl = ROUTES[r]
            if (mult > 1 and not op) or (mult == 1 and not cl):
                continue
            key = f"{s} | {r}"
            if key in res:
                continue
            args = args.format(hf="uhf" if mult > 1 else "rhf")
            if prog == "catrina-methods":
                task, _, rest = args.partition(" ")
                cmd = f"{prog} {task} m.xyz {rest} --basis {basis} --charge {q} --multiplicity {mult}"
            else:
                cmd = f"{prog} m.xyz {args} --basis {basis} --charge {q} --multiplicity {mult}"
            res[key] = run(cmd, a.timeout, d)
            print(f"{key:55s} {res[key]['status']:8s} {res[key]['seconds']:8.1f} s", flush=True)
            json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
