"""Exact quantum rate numerator K(T) = integral N(E) exp(-beta E) dE for the curved-valley model of catrina.crp
against CATRINA's approximate methods: TST, CVT/ZCT, CVT/SCT, the ring-polymer instanton and RPMD (2D).
Writes validation/tunnelling/curved_2d.json.   python tools/curved_2d_reference.py [--quick]"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from catrina import crp, rpmd as R, vtst as VT

AM = VT.AMU_ME
KB = R.KB_AU
quick = "--quick" in sys.argv
TS = [150.0, 200.0, 300.0]
out = {"model": "V = V0 sech^2(x/a) + k/2 (y - c b^2 tanh^2(x/b))^2, V0 0.02, a 0.6, k 0.6, b 1.0 (au), mass 1 amu",
       "temperatures": TS, "cases": []}
for c in (0.0, 0.3, 0.6):
    t0 = time.time()
    Vg, Vq, Gq, Hq = crp.curved_channel_model(c)
    x = np.linspace(-9, 9, 901 if quick else 1801)
    y = np.linspace(-2.4, 2.4 + c, 40 if quick else 48)
    ex = crp.CRP2D(Vg, AM, x, y)
    K_ex, E, Nv = ex.thermal_numerator(TS, emax=0.09, ne=200 if quick else 500)
    pts = crp.mep_points(Vq, Gq, Hq, AM)
    tk = VT.tunnelling_kappa(pts, TS)
    s = np.array([p["s"] for p in pts]); Vs = np.array([p["V"] for p in pts]); om = np.array([p["omega_au"][0] for p in pts])
    case = {"c": c, "K_exact": K_ex, "rows": []}
    w_ts = math.sqrt(np.linalg.eigvalsh(Hq([0, 0]))[1] / AM)
    for T in TS:
        b = 1 / (KB * T)
        K_tst = math.exp(-b * 0.02) / b / (2 * math.sinh(b * w_ts / 2))
        Kcvt = min(math.exp(-b * (v + o / 2)) / b / (1 - math.exp(-b * o)) for v, o in zip(Vs, om))
        K_zct, K_sct = tk["kappa_ZCT"][T] * Kcvt, tk["kappa_SCT"][T] * Kcvt
        N = 32 if T >= 300 else 48 if T >= 200 else 64
        inst = R.instanton(lambda q: float(Vq(q)), lambda q: Gq(q), Hq, [0, 0], [1, 0], [AM, AM], T, N)
        K_inst = 2 * math.pi * math.exp(R.instanton_rate(inst, [AM, AM], T, 0.0))
        # RPMD only where the bead number is converged for the stiff transverse mode, n >= 3 beta hbar omega_max
        # (64 beads at 300 K, 96 at 200 K); 150 K would need ~128 and is not computed
        nb = int(math.ceil(3 * w_ts / (KB * T) / 16.0)) * 16
        row = {"T": T, "K_exact": K_ex[T], "TST": K_tst, "CVT": Kcvt, "CVT/ZCT": K_zct, "CVT/SCT": K_sct,
               "instanton": K_inst, "instanton_beads": N}
        if T >= 200 and not quick:
            rp = R.rpmd_rate_nd(Vq, Gq, [0, 0], [1, 0], [AM, AM], T, nb, hess_ts=Hq([0, 0]), samples=160000,
                                ntraj=1000, seed=11)
            row.update(RPMD=rp["K"], RPMD_static_rel_error=rp["static_rel_error"], RPMD_recrossing=rp["recrossing"],
                       RPMD_beads=nb)
        else:
            row["RPMD"] = None
            row["RPMD_note"] = (f"not computed: {nb} beads needed for the transverse mode (beta hbar omega = "
                                f"{w_ts / (KB * T):.0f}); the window-following sampler is verified at 300 K only")
        row["ratio_to_exact"] = {k: (row[k] / K_ex[T] if row.get(k) is not None else None)
                                 for k in ("TST", "CVT", "CVT/ZCT", "CVT/SCT", "instanton", "RPMD")}
        case["rows"].append(row)
        print(f"c {c} T {T}: " + "  ".join(f"{k} {v:.3f}" if v is not None else f"{k} -"
                                           for k, v in row["ratio_to_exact"].items()), flush=True)
    case["seconds"] = time.time() - t0
    out["cases"].append(case)
if not quick:
    Path(__file__).resolve().parents[1].joinpath("validation", "tunnelling", "curved_2d.json").write_text(json.dumps(out, indent=1))
