"""Thermochemistry from harmonic frequencies (ideal gas, rigid rotor, harmonic oscillator), as printed by ORCA
and Gaussian: zero-point energy, thermal energy, enthalpy, entropy (translational, rotational, vibrational,
electronic) and Gibbs free energy at a temperature and pressure."""
from __future__ import annotations

import math
import re

import numpy as np

KB = 1.380649e-23            # J/K
H = 6.62607015e-34           # J s
C_CM = 2.99792458e10         # cm/s
NA = 6.02214076e23
AMU = 1.66053906660e-27      # kg
BOHR = 0.529177210903e-10    # m
HARTREE_J = 4.3597447222071e-18
ATM = 101325.0               # Pa
R_HARTREE = KB / HARTREE_J   # Eh/K per molecule
EH_KCAL = 627.509474
EH_KJ = 2625.499639


def symmetry_number(point_group: str) -> int:
    """Rotational symmetry number of a point group (Schoenflies, as PySCF names it: Dooh, Coov, D3h, ...)."""
    pg = (point_group or "C1").strip()
    low = pg.lower()
    if low in ("c1", "ci", "cs", "coov", "c*v", "cinfv"):
        return 1
    if low in ("dooh", "d*h", "dinfh"):
        return 2
    if low in ("t", "td", "th"):
        return 12
    if low in ("o", "oh"):
        return 24
    if low in ("i", "ih"):
        return 60
    m = re.match(r"([cds])(\d+)", low)
    if not m:
        return 1
    n = int(m.group(2))
    if m.group(1) == "c":
        return n
    if m.group(1) == "d":
        return 2 * n
    return max(n // 2, 1)                                     # S2n -> n


def thermochemistry(frequencies_cm1, masses_u, coords_bohr, e_electronic, multiplicity=1, point_group="C1",
                    temperature=298.15, pressure_atm=1.0, symmetry=None):
    """Everything in hartree (per molecule) unless the key says otherwise."""
    T = float(temperature)
    m = np.asarray(masses_u, float)
    X = np.asarray(coords_bohr, float).reshape(-1, 3)
    nat = len(m)
    freqs = np.asarray(frequencies_cm1, float)
    imag = [float(f) for f in freqs if f < 0]
    real = np.array([f for f in freqs if f > 0])
    sigma = int(symmetry) if symmetry else symmetry_number(point_group)
    kT = R_HARTREE * T
    # translation
    M = m.sum() * AMU
    qt = (2 * math.pi * M * KB * T / H ** 2) ** 1.5 * KB * T / (pressure_atm * ATM)
    S_tr = R_HARTREE * (math.log(qt) + 2.5)
    E_tr = 1.5 * kT
    # rotation
    com = (m[:, None] * X).sum(0) / m.sum()
    Xc = X - com
    I = sum(mi * ((x @ x) * np.eye(3) - np.outer(x, x)) for mi, x in zip(m, Xc)) if nat > 1 else np.zeros((3, 3))
    mom = np.linalg.eigvalsh(I) * AMU * BOHR ** 2                 # kg m^2
    big = mom.max() if nat > 1 else 0.0
    linear = nat == 2 or (nat > 1 and mom[0] < 1e-6 * big)
    theta = [H ** 2 / (8 * math.pi ** 2 * i * KB) for i in mom if i > 1e-8 * max(big, 1e-60)]
    if nat == 1:
        E_rot, S_rot, rotor = 0.0, 0.0, "atom"
    elif linear:
        th = H ** 2 / (8 * math.pi ** 2 * big * KB)
        E_rot = kT
        S_rot = R_HARTREE * (math.log(T / (sigma * th)) + 1.0)
        rotor, theta = "linear", [th]
    else:
        E_rot = 1.5 * kT
        S_rot = R_HARTREE * (math.log(math.sqrt(math.pi) * T ** 1.5 / (sigma * math.sqrt(np.prod(theta)))) + 1.5)
        rotor = "nonlinear"
    # vibration (real modes only; imaginary ones are reported and left out)
    hv = H * C_CM * real / HARTREE_J                              # Eh
    zpe = 0.5 * float(hv.sum())
    x = hv / kT if T > 0 else np.full_like(hv, np.inf)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        e_vib_th = float(np.sum(np.where(np.isfinite(np.exp(x)), hv / np.expm1(x), 0.0))) if T > 0 else 0.0
        S_vib = float(R_HARTREE * np.sum(np.where(x < 700, x / np.expm1(x) - np.log1p(-np.exp(-x)), 0.0))) if T > 0 else 0.0
    S_el = R_HARTREE * math.log(max(int(multiplicity), 1))
    E_thermal_corr = E_tr + E_rot + zpe + e_vib_th
    H_corr = E_thermal_corr + kT
    S_tot = S_tr + S_rot + S_vib + S_el
    G_corr = H_corr - T * S_tot
    E0 = float(e_electronic)
    return {
        "temperature_K": T, "pressure_atm": float(pressure_atm), "symmetry_number": sigma,
        "point_group": point_group, "rotor": rotor, "rotational_temperatures_K": [float(t) for t in theta],
        "multiplicity": int(multiplicity), "imaginary_frequencies_cm1": imag, "n_real_modes": int(len(real)),
        "e_electronic": E0, "zpe": zpe, "e_translational": E_tr, "e_rotational": E_rot,
        "e_vibrational_thermal": e_vib_th, "thermal_energy_correction": E_thermal_corr,
        "enthalpy_correction": H_corr, "kT": kT,
        "s_translational": S_tr, "s_rotational": S_rot, "s_vibrational": S_vib, "s_electronic": S_el, "s_total": S_tot,
        "ts_total": T * S_tot, "gibbs_correction": G_corr,
        "e_zpe": E0 + zpe, "e_thermal": E0 + E_thermal_corr, "enthalpy": E0 + H_corr, "gibbs_free_energy": E0 + G_corr,
    }


def report_lines(t: dict) -> list[str]:
    """ORCA-like THERMOCHEMISTRY block."""
    def row(label, v, unit="Eh"):
        return f"  {label:<44s}{v:20.10f} {unit}   {v * EH_KCAL:12.4f} kcal/mol"
    L = ["", "-" * 78, f"THERMOCHEMISTRY AT {t['temperature_K']:.2f} K AND {t['pressure_atm']:.5f} atm".center(78), "-" * 78,
         f"  ideal gas, rigid rotor ({t['rotor']}), harmonic oscillator;  point group {t['point_group']}, "
         f"symmetry number {t['symmetry_number']}, multiplicity {t['multiplicity']}",
         "  rotational temperatures (K): " + ", ".join(f"{x:.4f}" for x in t["rotational_temperatures_K"])]
    if t["imaginary_frequencies_cm1"]:
        L.append("  WARNING: imaginary frequencies left out of the vibrational terms: "
                 + ", ".join(f"{abs(f):.1f}i" for f in t["imaginary_frequencies_cm1"]) + " cm-1")
    L += ["", "  INNER ENERGY",
          row("Electronic energy", t["e_electronic"]),
          row("Zero point energy", t["zpe"]),
          row("Thermal vibrational correction", t["e_vibrational_thermal"]),
          row("Thermal rotational correction", t["e_rotational"]),
          row("Thermal translational correction", t["e_translational"]),
          row("Total thermal correction", t["thermal_energy_correction"]),
          row("Total thermal energy (E0 + ZPE + thermal)", t["e_thermal"]),
          row("E0 + ZPE", t["e_zpe"]),
          "", "  ENTHALPY",
          row("Thermal enthalpy correction (kT)", t["kT"]),
          row("Total enthalpy correction", t["enthalpy_correction"]),
          row("Total enthalpy H", t["enthalpy"]),
          "", f"  ENTROPY (T*S at {t['temperature_K']:.2f} K)",
          row("Electronic entropy  T*S_el", t["temperature_K"] * t["s_electronic"]),
          row("Vibrational entropy T*S_vib", t["temperature_K"] * t["s_vibrational"]),
          row("Rotational entropy  T*S_rot", t["temperature_K"] * t["s_rotational"]),
          row("Translational entropy T*S_trans", t["temperature_K"] * t["s_translational"]),
          row("Total entropy correction T*S", t["ts_total"]),
          f"  {'Total entropy S':<44s}{t['s_total'] * EH_KCAL * 1000:20.4f} cal/(mol K)",
          "", "  GIBBS FREE ENERGY",
          row("G - E(el) (thermal correction to G)", t["gibbs_correction"]),
          row("Final Gibbs free energy G = H - T*S", t["gibbs_free_energy"]),
          "-" * 78]
    return L


def frontier(method: str, nelectron: int, spin: int, orbital_energies):
    """HOMO and LUMO energies (Eh) from the orbital energies of a CATRINA SCF; for Dirac-Hartree-Fock the
    positive-energy branch.  Returns a dict with homo, lumo, gap_ev and the spin channel of each, or None."""
    if orbital_energies is None:
        return None
    m = (method or "").lower()
    try:
        if m in ("uhf", "uks"):
            ea, eb = (np.sort(np.asarray(v, float).ravel()) for v in orbital_energies)
            na, nb = (nelectron + spin) // 2, (nelectron - spin) // 2
            occ = [("alpha", ea[na - 1])] + ([("beta", eb[nb - 1])] if nb > 0 else [])
            vir = ([("alpha", ea[na])] if na < len(ea) else []) + ([("beta", eb[nb])] if nb < len(eb) else [])
            h = max(occ, key=lambda t: t[1])
            l = min(vir, key=lambda t: t[1]) if vir else (None, None)
            res = {"homo": float(h[1]), "homo_spin": h[0], "lumo": None if l[1] is None else float(l[1]),
                   "lumo_spin": l[0], "nocc": [na, nb]}
        else:
            e = np.sort(np.asarray(orbital_energies, float).ravel())
            if m in ("dhf", "dks"):
                e = e[e > -2.0 * 137.035999 ** 2 * 0.5]           # drop the negative-energy (positronic) branch
                nocc = nelectron
            elif m in ("rhf", "rks", "rohf", "roks"):
                nocc = (nelectron + 1) // 2
            else:
                nocc = nelectron                                    # spin orbitals / spinors (ghf, gks, 2c)
            res = {"homo": float(e[nocc - 1]), "lumo": float(e[nocc]) if nocc < len(e) else None, "nocc": nocc}
    except Exception:
        return None
    res["gap_ev"] = None if res["lumo"] is None else (res["lumo"] - res["homo"]) * 27.211386245988
    return res


def frontier_lines(f) -> list[str]:
    if not f:
        return []
    ev = 27.211386245988
    L = [f"  HOMO {f['homo']:18.10f} Eh {f['homo'] * ev:14.6f} eV" + (f"   ({f['homo_spin']})" if f.get("homo_spin") else "")]
    if f.get("lumo") is not None:
        L.append(f"  LUMO {f['lumo']:18.10f} Eh {f['lumo'] * ev:14.6f} eV" + (f"   ({f['lumo_spin']})" if f.get("lumo_spin") else ""))
        L.append(f"  HOMO-LUMO gap {f['gap_ev']:.6f} eV   ({f['gap_ev'] / ev:.10f} Eh)")
    return L
