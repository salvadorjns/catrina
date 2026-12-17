"""Born-Oppenheimer molecular dynamics on the potential energy surface of any CATRINA state (every method and
Hamiltonian of catrina.electronic_state, incl. X2C, DKH, ZORA, four-component, Fermi/Uehling nuclei and external
fields), with forces from catrina.geometry.Surface (central finite differences) and the velocity Verlet
integrator (Swope, Andersen, Berens & Wilson, J. Chem. Phys. 76, 637 (1982)):

    x(t+dt) = x(t) + v(t) dt + a(t) dt^2/2,     v(t+dt) = v(t) + [a(t) + a(t+dt)] dt/2,     a = -grad E / m.

Atomic units throughout (time unit 2.4188843e-17 s); masses from catrina.geometry.masses (isotopes allowed).
Thermostats (velocity rescaling after each step, coupling time tau):
  * "bussi" - canonical sampling through velocity rescaling (Bussi, Donadio & Parrinello, J. Chem. Phys. 126,
    014101 (2007)): the kinetic energy follows the exact stochastic dynamics whose stationary distribution is the
    canonical one, so positions and momenta sample the NVT ensemble;
  * "berendsen" - weak coupling (Berendsen et al., J. Chem. Phys. 81, 3684 (1984)): drives the temperature to the
    target but suppresses its fluctuations; it does NOT sample the canonical ensemble (use it for equilibration).
Initial velocities: Maxwell-Boltzmann at a temperature (seeded), centre-of-mass motion removed.
"""
from __future__ import annotations

import numpy as np

from catrina.geometry import AMU_ME, Surface, masses

KB_EH = 3.166811563e-6           # Boltzmann constant in Eh/K
AU_TIME_FS = 2.4188843265857e-2


def maxwell_boltzmann(m_au, T, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((len(m_au), 3)) * np.sqrt(KB_EH * T / m_au)[:, None]
    p = (m_au[:, None] * v).sum(0)
    return v - p / m_au.sum()


def kinetic_energy(m_au, v):
    return 0.5 * float(np.sum(m_au[:, None] * v * v))


def temperature(m_au, v, ndof=None):
    ndof = ndof if ndof is not None else 3 * len(m_au) - 3
    return 2 * kinetic_energy(m_au, v) / (ndof * KB_EH)


def bussi_factor(K, K_target, ndof, dt_over_tau, rng):
    """Velocity scaling factor of the Bussi-Donadio-Parrinello thermostat (exact propagation of the kinetic energy
    over one step; K_target = ndof kT/2)."""
    c = np.exp(-dt_over_tau)
    r1 = rng.standard_normal()
    s = 2.0 * rng.standard_gamma(0.5 * (ndof - 1)) if ndof > 1 else 0.0      # sum of ndof-1 squared normals
    K_new = K + (1 - c) * (K_target * (r1 * r1 + s) / ndof - K) + 2 * r1 * np.sqrt(c * (1 - c) * K_target * K / ndof)
    return np.sqrt(max(K_new, 0.0) / max(K, 1e-300))


def run_bomd(mol, spec, steps=10, dt=10.0, veloc=None, T0=None, seed=0, mass_numbers=None, thermostat_T=None,
             tau=100.0, surface=None, log=print, thermostat="bussi", ndof=None):
    """Velocity Verlet trajectory; returns a dict with coordinates (bohr), velocities, potential, kinetic and
    total energies and temperatures for every frame (frame 0 = initial). ``thermostat_T`` switches on the
    thermostat ``thermostat`` ("bussi", canonical; or "berendsen", not canonical) with coupling time ``tau``
    (atomic time units); ``ndof`` defaults to 3N - 3 (centre-of-mass motion removed)."""
    if thermostat not in ("bussi", "berendsen"):
        raise ValueError(f"thermostat {thermostat!r}: bussi or berendsen")
    rng = np.random.default_rng(seed + 1)
    surf = surface or Surface(mol, spec)
    m = masses(mol, mass_numbers) * AMU_ME
    x = mol.atom_coords().copy()
    v = np.zeros_like(x) if veloc is None else np.asarray(veloc, float).copy()
    if veloc is None and T0:
        v = maxwell_boltzmann(m, T0, seed)
    e = surf.energy(x.reshape(-1))
    a = -surf.gradient(x.reshape(-1)).reshape(-1, 3) / m[:, None]
    out = {"coords": [x.copy()], "veloc": [v.copy()], "epot": [e], "ekin": [kinetic_energy(m, v)]}
    for k in range(1, steps + 1):
        x = x + dt * v + 0.5 * dt * dt * a
        e = surf.energy(x.reshape(-1))
        a_new = -surf.gradient(x.reshape(-1)).reshape(-1, 3) / m[:, None]
        v = v + 0.5 * dt * (a + a_new)
        a = a_new
        if thermostat_T:
            nd = ndof if ndof is not None else 3 * len(m) - 3
            if thermostat == "berendsen":
                T = temperature(m, v, nd)
                v *= np.sqrt(1 + dt / tau * (thermostat_T / max(T, 1e-12) - 1))
            else:
                v *= bussi_factor(kinetic_energy(m, v), 0.5 * nd * KB_EH * thermostat_T, nd, dt / tau, rng)
        out["coords"].append(x.copy()); out["veloc"].append(v.copy())
        out["epot"].append(e); out["ekin"].append(kinetic_energy(m, v))
        log(f"BOMD step {k}: t = {k * dt * AU_TIME_FS:.3f} fs  Epot = {e:.10f}  Ekin = {out['ekin'][-1]:.10f}  "
            f"Etot = {e + out['ekin'][-1]:.10f}")
    out["etot"] = list(np.array(out["epot"]) + np.array(out["ekin"]))
    out["temperature"] = [temperature(m, vv, ndof) for vv in out["veloc"]]
    out["masses_au"] = m
    return out


def write_xyz(mol, traj, path):
    from pyscf.data.nist import BOHR
    with open(path, "w") as fh:
        for k, x in enumerate(traj["coords"]):
            fh.write(f"{mol.natm}\nframe {k} Epot = {traj['epot'][k]:.10f} Eh\n")
            for i in range(mol.natm):
                fh.write(f"{mol.atom_pure_symbol(i)} {x[i, 0] * BOHR:.10f} {x[i, 1] * BOHR:.10f} {x[i, 2] * BOHR:.10f}\n")
