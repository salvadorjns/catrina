"""catrina-network: kinetics of reaction networks - the deterministic rate equations, the master equation of
first-order networks (exact, by the matrix exponential), kinetic Monte Carlo (Gillespie), equilibrium constants and
the time scales of the network.

A network file (YAML or JSON):

    temperature: 298.15
    species: {A: 1.0, B: 0.0, C: 0.0}          # initial concentrations (mol/L) or populations
    reactions:
      - {from: [A], to: [B], k: 2.0e-3}          # s^-1 (first order) or L mol^-1 s^-1 (second order)
      - {from: [B], to: [A], k: 5.0e-4}
      - {from: [B], to: [C], rate: hcn_rate.json, at: 500}      # k from catrina-rate (the Eckart value)
    times: [0, 10, 100, 1000, 10000]

    catrina-network net.yaml [--kmc 2000 --molecules 1000] [--plot net.png]

Equilibrium constants from thermochemistry (catrina-scf --frequencies JSON files) at the network temperature:
    catrina-network --equilibrium --reactants a.json --products b.json [--temperature 298.15]
K = exp(-dG/RT) with the standard state 1 bar (K_p) and, for dn != 0, K_c = K_p (c RT/p)^(-dn) with c = 1 mol/L.
Gillespie, J. Phys. Chem. 81, 2340 (1977); van Kampen, Stochastic Processes in Physics and Chemistry (1992).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

R = 8.314462618          # J/(mol K)
KB = 1.380649e-23
EH_J_MOL = 2625499.639479
P0 = 1.0e5


def load(path):
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() == ".json":
        net = json.loads(text)
    else:
        import yaml
        net = yaml.safe_load(text)
    species = list(net["species"])
    reactions = []
    for r in net["reactions"]:
        k = r.get("k")
        if k is None and r.get("rate"):
            res = json.loads((p.parent / r["rate"]).read_text())
            T = float(r.get("at", net.get("temperature", 298.15)))
            row = min(res["rows"], key=lambda x: abs(x["T"] - T))
            k = row.get(r.get("which", "k_eckart")) or row["k_tst"]
        reactions.append({"from": list(r["from"]), "to": list(r["to"]), "k": float(k)})
    for r in reactions:
        for s in r["from"] + r["to"]:
            if s not in species:
                raise SystemExit(f"species '{s}' of a reaction is not in 'species'")
    return {"species": species, "x0": np.array([float(net["species"][s]) for s in species]),
            "reactions": reactions, "times": np.array(net.get("times", [0, 1, 10, 100, 1000]), float),
            "temperature": float(net.get("temperature", 298.15))}


def stoichiometry(net):
    S = np.zeros((len(net["species"]), len(net["reactions"])))
    idx = {s: i for i, s in enumerate(net["species"])}
    for j, r in enumerate(net["reactions"]):
        for s in r["from"]:
            S[idx[s], j] -= 1
        for s in r["to"]:
            S[idx[s], j] += 1
    return S


def rates(net, x):
    idx = {s: i for i, s in enumerate(net["species"])}
    return np.array([r["k"] * np.prod([x[idx[s]] for s in r["from"]]) for r in net["reactions"]])


def first_order(net):
    return all(len(r["from"]) == 1 for r in net["reactions"])


def rate_matrix(net):
    """K with dx/dt = K x for a first-order network (columns sum to zero for conserving reactions)."""
    n = len(net["species"])
    idx = {s: i for i, s in enumerate(net["species"])}
    K = np.zeros((n, n))
    for r in net["reactions"]:
        a = idx[r["from"][0]]
        K[a, a] -= r["k"]
        for s in r["to"]:
            K[idx[s], a] += r["k"]
    return K


def solve(net, times=None):
    """x(t): exact matrix exponential for first-order networks, otherwise the stiff integrator (LSODA/BDF)."""
    t = net["times"] if times is None else np.asarray(times, float)
    if first_order(net):
        from scipy.linalg import expm
        K = rate_matrix(net)
        return t, np.array([expm(K * ti) @ net["x0"] for ti in t]), "master equation (exact matrix exponential)"
    from scipy.integrate import solve_ivp
    S = stoichiometry(net)
    sol = solve_ivp(lambda _t, x: S @ rates(net, x), (t[0], t[-1]), net["x0"], t_eval=t, method="LSODA",
                    rtol=1e-10, atol=1e-14)
    return t, sol.y.T, "rate equations (LSODA)"


def time_scales(net):
    """Relaxation times 1/|lambda| of the nonzero eigenvalues of the rate matrix (first-order networks)."""
    if not first_order(net):
        return None
    w = np.linalg.eigvals(rate_matrix(net))
    w = np.sort(np.abs(w.real[np.abs(w) > 1e-14 * max(1.0, np.abs(w).max())]))
    return (1 / w).tolist()


def gillespie(net, molecules=1000, runs=200, seed=1, times=None):
    """Kinetic Monte Carlo (Gillespie's direct method) with N molecules (first- and second-order steps: the second
    order constants are scaled by the volume N/x0_total); returns the mean and standard deviation of the
    populations (in the units of x0) at the requested times."""
    rng = np.random.default_rng(seed)
    t_out = net["times"] if times is None else np.asarray(times, float)
    S = stoichiometry(net).astype(int)
    scale = molecules / max(net["x0"].sum(), 1e-300)
    n0 = np.round(net["x0"] * scale).astype(int)
    idx = {s: i for i, s in enumerate(net["species"])}
    order = [len(r["from"]) for r in net["reactions"]]
    out = np.zeros((runs, len(t_out), len(n0)))
    for run in range(runs):
        n, t, k = n0.copy(), 0.0, 0
        while k < len(t_out):
            a = np.empty(len(order))
            for j, r in enumerate(net["reactions"]):
                if order[j] == 1:
                    a[j] = r["k"] * n[idx[r["from"][0]]]
                else:
                    u, v = idx[r["from"][0]], idx[r["from"][1]]
                    a[j] = r["k"] / scale * n[u] * (n[v] - (1 if u == v else 0))
            a0 = a.sum()
            dt = rng.exponential(1 / a0) if a0 > 0 else np.inf
            while k < len(t_out) and t + dt > t_out[k]:
                out[run, k] = n
                k += 1
            if k >= len(t_out):
                break
            t += dt
            j = int(np.searchsorted(np.cumsum(a), rng.random() * a0))
            n = n + S[:, j]
    return t_out, out.mean(0) / scale, out.std(0) / scale / math.sqrt(runs)


def equilibrium_constant(dG_j_mol, T, dn=0):
    """K_p (standard state 1 bar) and K_c (1 mol/L) from the standard reaction Gibbs energy."""
    Kp = math.exp(-dG_j_mol / (R * T))
    c_ratio = (1000 * R * T / P0)            # c RT / p with c = 1 mol/L = 1000 mol/m^3
    return {"K_p": Kp, "K_c": Kp * c_ratio ** (-dn), "dG_kJ_mol": dG_j_mol / 1000, "dn": dn}


def gibbs_of(path, T):
    from catrina import kinetics
    st = kinetics.load_state(path)
    return kinetics.thermo_of(st, T)["gibbs_free_energy"]


def plot(t, x, species, path, kmc=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#9B1B30", "#1F7A9C", "#2E7D57", "#B8860B", "#6A3D6E", "#C2571A"]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, s in enumerate(species):
        ax.plot(t, x[:, i], color=cols[i % 6], lw=1.8, label=s)
        if kmc is not None:
            ax.errorbar(kmc[0], kmc[1][:, i], yerr=3 * kmc[2][:, i], fmt="o", ms=3, color=cols[i % 6])
    ax.set_xscale("symlog", linthresh=max(t[1] if len(t) > 1 else 1, 1e-12))
    ax.set_xlabel("t / s")
    ax.set_ylabel("concentration")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-network", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("network", nargs="?")
    ap.add_argument("--kmc", type=int, default=0, help="kinetic Monte Carlo runs (0 = none)")
    ap.add_argument("--molecules", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plot", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--equilibrium", action="store_true")
    ap.add_argument("--reactants", nargs="*", default=[])
    ap.add_argument("--products", nargs="*", default=[])
    ap.add_argument("--temperature", type=float, default=298.15)
    a = ap.parse_args(argv)
    from catrina import log_beauty as LB
    if a.equilibrium:
        T = a.temperature
        G = sum(gibbs_of(p, T) for p in a.products) - sum(gibbs_of(p, T) for p in a.reactants)
        res = equilibrium_constant(G * EH_J_MOL, T, len(a.products) - len(a.reactants))
        print("\n".join(LB.section("Equilibrium constant")))
        print(f"  T = {T} K   dG = {res['dG_kJ_mol']:.4f} kJ/mol   K_p = {res['K_p']:.6e}   K_c = {res['K_c']:.6e}")
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
        return 0
    if not a.network:
        ap.error("give a network file, or --equilibrium")
    net = load(a.network)
    t, x, how = solve(net)
    res = {"species": net["species"], "times": t.tolist(), "x": x.tolist(), "solver": how,
           "time_scales_s": time_scales(net)}
    print("\n".join(LB.section("Reaction network")))
    print(f"  {len(net['species'])} species, {len(net['reactions'])} reactions; {how}")
    if res["time_scales_s"]:
        print("  relaxation times (s): " + ", ".join(f"{v:.4g}" for v in res["time_scales_s"]))
    rows = [[f"{ti:.4g}"] + [f"{v:.6g}" for v in xi] for ti, xi in zip(t, x)]
    kmc = None
    if a.kmc:
        kmc = gillespie(net, a.molecules, a.kmc, a.seed)
        res["kmc"] = {"mean": kmc[1].tolist(), "stderr": kmc[2].tolist(), "runs": a.kmc, "molecules": a.molecules}
        dev = np.abs(kmc[1] - x) / np.maximum(kmc[2], 1e-12)
        res["kmc"]["max_deviation_in_stderr"] = float(dev.max())
        for r, m in zip(rows, kmc[1]):
            r += [" ".join(f"{v:.4g}" for v in m)]
    print("\n".join(LB.table(["t / s"] + net["species"] + (["KMC mean"] if a.kmc else []), rows)))
    stem = Path(a.network).with_suffix("")
    Path(a.json or f"{stem}_kinetics.json").write_text(json.dumps(res, indent=1))
    if a.plot:
        dense = np.unique(np.concatenate([np.geomspace(max(t[1], 1e-12) / 10, t[-1], 200), t]))
        td, xd, _ = solve(net, dense)
        print(f"  figure: {plot(td, xd, net['species'], a.plot, kmc)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
