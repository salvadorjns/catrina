"""Memory and cost estimate of a calculation before it runs (as ORCA prints the memory of every step and
Gaussian checks %Mem): the largest arrays of each stage, the algorithm CATRINA will choose for it, and a
warning for every stage that does not fit the memory budget (CATRINA_MEMORY_MB / scheduler grant / 40 % of the
free memory). Sizes are counted from the array dimensions the code allocates; times are rough operation counts
divided by a measured matrix-multiply rate, so they are order-of-magnitude guides, not predictions."""

from __future__ import annotations

import time

import numpy as np

MB = 2.0 ** 20


def _budget_mb():
    from catrina.resources import memory_cap_mb
    cap = memory_cap_mb()
    if cap:
        return float(cap), "memory limit"
    try:
        import psutil
        return 0.4 * psutil.virtual_memory().available / MB, "40 % of the free memory"
    except Exception:
        return 2000.0, "default"


def gemm_rate(n=600):
    """Measured double-precision matrix-multiply rate (flop/s) with the threads in use."""
    a = np.random.default_rng(0).random((n, n))
    a @ a
    t = time.perf_counter()
    for _ in range(3):
        a @ a
    dt = (time.perf_counter() - t) / 3
    return 2.0 * n ** 3 / max(dt, 1e-6)


def estimate(mol, method="rhf", hamiltonian="nr", eri="exact", correlation=(), nfrozen=0, fno=0.0, rate=None):
    """List of stages: dict(stage, arrays_mb, algorithm, flops, fits)."""
    method = method.lower()
    corr = [c.strip().lower() for c in (correlation or []) if c.strip()]
    n = mol.nao_nr()
    four = method in ("dhf", "dks")
    gen = method in ("ghf", "gks") or four or hamiltonian in ("x2c1e", "x2c1e-snso", "zora-so")
    budget, source = _budget_mb()
    rate = rate or gemm_rate()
    out = []

    def add(stage, mb, algo, flops):
        out.append({"stage": stage, "memory_mb": round(mb, 1), "algorithm": algo, "flops": float(flops),
                    "seconds_rough": round(flops / rate, 1), "fits": mb <= budget})

    # ---------------------------------------------------------------- SCF
    if four and (eri == "df" or (eri == "auto" and mol.nao_2c() > 150)):
        nao = n
        naux = 4 * nao
        r = mol.nelectron
        mb = 5 * naux * nao * (nao + 1) // 2 * 8 / MB
        add("SCF (Dirac-Coulomb, density fitting: real spin-structured three-index integrals)",
            min(mb, 0.6 * budget) + 12 * (4 * nao) ** 2 * 16 / MB,
            "fitted J/K, exchange from the occupied factor; " + ("in memory" if mb < 0.6 * budget else
                                                                 "%.1f GB on scratch disk" % (mb / 1e3)),
            30 * naux * (2 * nao) ** 2 * r * 8)
    elif four:
        ns = mol.nao_2c()                                   # large-component spinors (small: same count, RKB)
        nb = 2 * ns
        dense = (ns ** 4) * 3 * 16 / MB / 8               # LL, SL, SS classes, 8-fold-ish symmetry, complex
        add("SCF (Dirac-Coulomb, integral-direct with screening)", 12 * nb * nb * 16 / MB,
            "direct J/K over libcint spinor integrals; incremental Fock" + ("" if dense > budget else
                                                                          "; in-core would need %.0f MB" % dense),
            30.0 * (2 * ns) ** 4 / 8 * 25)
    else:
        npair = n * (n + 1) // 2
        incore = npair * (npair + 1) // 2 * 8 / MB
        nd = 8 if gen else (2 if method in ("uhf", "uks") else 1)
        mats = (40 + 4 * nd) * n * n * 8 / MB * (2 if gen else 1)
        if eri == "exact":
            alg = "conventional (in-core)" if incore <= 0.5 * budget else "integral-direct (Schwarz screening)"
            add("SCF", (incore if incore <= 0.5 * budget else 0) + mats, alg + "; %d densities per J/K pass" % nd,
                20 * (incore / 8 * MB * 4 if incore <= 0.5 * budget else 30.0 * n ** 4 / 8))
        else:
            naux = 6 * n if eri == "cd" else 4 * n
            add("SCF", naux * n * n * 8 / MB + mats, {"cd": "Cholesky vectors", "df": "density fitting",
                                                      "sgx": "DF Coulomb + seminumerical exchange"}[eri],
                20 * 2.0 * naux * n * n * max(1, mol.nelectron // 2))
    # ---------------------------------------------------------------- correlation
    if corr:
        if four:
            nmo = mol.nao_2c()                              # positive-energy spinors
        elif gen:
            nmo = 2 * n
        else:
            nmo = n
        nocc = mol.nelectron if (gen or four) else mol.nelectron // 2
        no = max(nocc - nfrozen, 1)
        nv = max(nmo - nocc, 1)
        if fno:
            nv = max(int(0.5 * nv), 1)                     # typical FNO truncation at 1e-4..1e-5 (rough)
        item = 16 if (gen or four) else 8
        tag = "spinor" if (gen or four) else "spatial"
        for c in corr:
            if c.startswith("mp2"):
                add("MP2", (no * nv) ** 2 * item / MB + n * n * max(no, nv) * item / MB,
                    "(ov|ov) by AO-to-MO transformation", 2.0 * n ** 4 * no)
            elif c.startswith("ccsd") or c in ("cc", "ccsdt"):
                if gen or four:
                    mem = (nv ** 4 + 4 * no * nv ** 3 + 6 * (no * nv) ** 2) * item / MB
                    fl = 30 * 2.0 * no ** 2 * nv ** 4
                else:
                    mem = (nv ** 4 / 2 + 2 * no * nv ** 3 + 8 * (no * nv) ** 2) * item / MB
                    fl = 30 * 2.0 * no ** 2 * nv ** 4
                add("CCSD (%s, %d occupied, %d virtual)" % (tag, no, nv), mem,
                    "MO integrals in memory (vvvv dominates)", fl)
                if "(t)" in c:
                    add("(T) energy", (no * nv) ** 2 * item * 3 / MB + nv ** 3 * item * 8 / MB,
                        "triples batched over occupied triplets", 2.0 * no ** 3 * nv ** 4)
                    add("(T) response densities (analysis only)", no ** 3 * nv ** 3 * item * 3 / MB,
                        "full o^3 v^3 tensor; skipped automatically if it does not fit (CCSD densities used)",
                        2.0 * no ** 3 * nv ** 4)
            elif c in ("casscf", "nevpt2", "caspt2", "dmrg", "fci"):
                add(c.upper(), n ** 4 * 8 / 8 / MB, "active-space integrals; see --cas", 0.0)
    for r in out:
        r["budget_mb"] = round(budget, 1)
        r["budget_source"] = source
    return out


def report(rows):
    lines = ["Memory and cost estimate (array sizes from the dimensions; times = operation count / measured GEMM rate: a "
             "lower bound, real runs add integral evaluation and Python overhead)",
             "  budget: %.0f MB (%s)" % (rows[0]["budget_mb"], rows[0]["budget_source"]) if rows else ""]
    for r in rows:
        lines.append("  %-58s %10.1f MB  >=%7.1f s  %s%s" % (r["stage"], r["memory_mb"], r["seconds_rough"],
                                                            r["algorithm"], "" if r["fits"] else
                                                            "   ** does NOT fit the budget **"))
    big = [r for r in rows if not r["fits"]]
    if big:
        from catrina.memguard import suggest_mb
        need = max(r["memory_mb"] for r in big)
        lines.append(f"  suggestion: --memory {suggest_mb(need) / 1024:.0f}GB for the in-memory algorithm of "
                     f"{', '.join(r['stage'].split(' (')[0] for r in big)}; with less, PySCF stages switch to their "
                     f"out-of-core / direct algorithms where they have one, and stages without one stop with the "
                     f"estimate unless --force-memory is given")
    return "\n".join(lines)
