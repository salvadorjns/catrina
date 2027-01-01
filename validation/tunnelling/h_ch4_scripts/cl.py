import json, sys, math, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina import rpmd as R
from scipy.optimize import minimize
S = RR.ReducedSurface(json.load(open("hch4_grids.json")))
r1ref, tilt, T = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
t = time.time()
r = RR.rpmd_rate_4d(S, T, 1, (1.69, 2.72), None, seed=5, r1_ref=r1ref, tilt=tilt, replicas=2, npts=31, chains=48, sweeps=1200, burn=300, ntraj=300, lowT=True)
n = np.array(r["plane_normal"]); q_ts = np.array(r["saddle"]); xs = r["xi_star"]
beta = 1 / (R.KB_AU * T); mu = S.mu
Qf, _ = np.linalg.qr(np.column_stack([n, np.eye(4)])); E = Qf[:, 1:]
f = lambda u: float(S.V(q_ts + xs * n + E @ u))
u0 = minimize(f, np.zeros(3), method="BFGS").x
h = 1e-3
H = np.array([[(f(u0 + h*(a+b)) - f(u0 + h*(a-b)) - f(u0 - h*(a-b)) + f(u0 - h*(a+b)))/(4*h*h) for b in np.eye(3)] for a in np.eye(3)])
w, U = np.linalg.eigh(H)
L = 6 / np.sqrt(beta * np.maximum(w, 1e-4))
g = [np.linspace(-l, l, 41) for l in L]
A, B, C = np.meshgrid(*g, indexing="ij")
pts = q_ts + xs * n + (E @ (u0[:, None] + U @ np.stack([A.ravel(), B.ravel(), C.ravel()])) ).T
Vv = S.V(pts)
I = np.exp(-beta * (Vv - Vv.min())).sum() * np.prod([x[1] - x[0] for x in g]) * math.exp(-beta * Vv.min())
rho = (mu / (2 * math.pi * beta)) ** 2 * I
Kq = 2 * math.pi * rho / math.sqrt(2 * math.pi * beta * mu)
out = {"r1_ref": r1ref, "tilt": tilt, "T": T, "K_static_rpmd1": r["K_static"] * r["anharmonic_reactant_ratio"], "err": r["static_rel_error"], "K_static_quadrature": Kq, "xi_star": xs, "s": time.time() - t}
print(json.dumps(out), flush=True)
