"""Elements beyond oganesson (119 <= Z <= 172) for CATRINA.

What this module provides
-------------------------
* IUPAC systematic symbols and names (Uue = 119, Ubn = 120, ..., Usb = 172; IUPAC 1979 recommendations), entered in
  PySCF's element tables at import time (``extend_pyscf_elements``), so that a molecule like ``Ubn2`` can be
  built, pickled and checkpointed like any other.
* Mass numbers.  No isotope of these elements is known.  CATRINA continues the convention used for Z <= 118 (the
  longest-lived known isotope; Og 294) along the same A/Z ratio, A = round(294 Z / 118); the nuclear radius then
  follows the Visscher-Dyall formula r_rms = 0.836 A^(1/3) + 0.570 fm of ``catrina.nuclear``.  Any other value can
  be given with ``--nuclear-mass-numbers`` (or %nucleus masses ...).  A finite nucleus is mandatory: for a point
  nucleus the 1s1/2 Dirac level does not exist above Z = 137, and with a finite nucleus the 1s1/2 level reaches the
  negative-energy continuum near Z ~ 170 (supercritical charge; e.g. Pyykko, Phys. Chem. Chem. Phys. 13, 161 (2011);
  Indelicato, Bieron & Jonsson, Theor. Chem. Acc. 129, 495 (2011)).  CATRINA refuses Z > 172.
* Basis sets.  No published Gaussian basis set covers Z > 118 (Dyall's 2z/3z/4z sets end at Og).  CATRINA
  generates uncontracted sets by scaling the Og exponents of dyall-v2z / v3z / v4z with (Z/118)^2 (the tight,
  core-dominated exponents of a hydrogen-like ion scale as Z^2) for the inner functions and keeping the valence
  exponents, with a smooth switch between both; for Z >= 121, where 5g spinors become occupied (Pyykko 2011: shell
  order 8s < 5g <= 8p1/2 < 6f < 7d < 9s < 9p1/2 < 8p3/2), a well-tempered g set spanning the 5f/6f region is
  added.  These sets are NOT energy-optimized: they are reported as 'CATRINA-generated' in the provenance, and
  results with them must be checked for basis-set convergence (compare the 2z/3z/4z levels).
"""
from __future__ import annotations

import math

import numpy as np

ZMAX = 172
_ROOTS = ["n", "u", "b", "t", "q", "p", "h", "s", "o", "e"]
_NAMES = ["nil", "un", "bi", "tri", "quad", "pent", "hex", "sept", "oct", "enn"]


def systematic_symbol(z: int) -> str:
    s = "".join(_ROOTS[int(d)] for d in str(int(z)))
    return s[0].upper() + s[1:]


def systematic_name(z: int) -> str:
    parts = [_NAMES[int(d)] for d in str(int(z))]
    name = "".join(parts) + "ium"
    name = name.replace("biium", "bium").replace("triium", "trium").replace("ennn", "enn")
    return name[0].upper() + name[1:]


def mass_number(z: int) -> int:
    """Default mass number for 119 <= Z <= 172 (see module docstring)."""
    return int(round(294.0 * z / 118.0))


def _configuration(z):
    """Approximate [s, p, d, f] electron counts (PySCF CONFIGURATION layout) beyond the Og core [14, 36, 40, 28]:
    only used by PySCF for frozen-core and atomic-shell bookkeeping; 5g electrons are counted with f because the
    layout has no g entry."""
    s, p, d, f = 14, 36, 40, 28
    extra = z - 118
    for shell, cap in (("s", 2), ("g", 18), ("p", 2), ("f", 14), ("d", 10), ("s", 2), ("p", 2), ("p", 4)):
        k = min(extra, cap)
        extra -= k
        if shell == "s":
            s += k
        elif shell == "p":
            p += k
        elif shell == "d":
            d += k
        else:
            f += k
        if extra <= 0:
            break
    return [s, p, d, f]


_DONE = False


def extend_pyscf_elements():
    """Add Z = 119 ... 172 to PySCF's element tables (idempotent)."""
    global _DONE
    if _DONE:
        return
    from pyscf.data import elements as E
    for z in range(len(E.ELEMENTS), ZMAX + 1):
        sym = systematic_symbol(z)
        A = mass_number(z)
        E.ELEMENTS.append(sym)
        E.ATOMIC_NAMES.append(systematic_name(z))
        E.MASSES.append(float(A))
        E.COMMON_ISOTOPE_MASSES.append(float(A))
        E.ISOTOPE_MAIN.append(A)
        conf = _configuration(z)
        for tab in ("CONFIGURATION", "NRSRHF_CONFIGURATION", "NRSRHFS_CONFIGURATION"):
            getattr(E, tab).append(list(conf))
        E.N_CORE_SHELLS.append(E.N_CORE_SHELLS[118])
        E.N_CORE_VALENCE_SHELLS.append(E.N_CORE_VALENCE_SHELLS[118])
        if hasattr(E, "chemcore_atm"):
            E.chemcore_atm.append(E.chemcore_atm[118])
        for d in (E.ELEMENTS_PROTON, E.NUC):
            d[sym] = z
            d[sym.upper()] = z
        E._ELEMENTS_UPPER[sym.upper()] = sym
    try:                                            # atomic radii for DFT grids / Becke partition
        from pyscf.data import radii
        last = radii.BRAGG[-1]
        need = ZMAX + 1 - len(radii.BRAGG)
        if need > 0:
            radii.BRAGG = np.concatenate([radii.BRAGG, np.full(need, last)])
        for tab in ("COVALENT", "VDW", "UFF", "MM3"):
            arr = getattr(radii, tab, None)
            if arr is not None and len(arr) < ZMAX + 1:
                setattr(radii, tab, np.concatenate([arr, np.full(ZMAX + 1 - len(arr), arr[-1])]))
    except Exception:
        pass
    _DONE = True


# ------------------------------------------------------------------------------------------------ basis sets
LEVELS = {"2z": "dyall-v2z", "3z": "dyall-v3z", "4z": "dyall-v4z"}


def _og_exponents(level):
    import basis_set_exchange as bse
    data = bse.get_basis(LEVELS[level], elements=[118], uncontract_general=True, uncontract_segmented=True)
    out = {}
    for sh in data["elements"]["118"]["electron_shells"]:
        for l in sh["angular_momentum"]:
            out.setdefault(l, set()).update(float(e) for e in sh["exponents"])
    return {l: np.array(sorted(v, reverse=True)) for l, v in out.items()}


def generated_basis(z: int, level: str = "3z"):
    """Uncontracted basis (PySCF shell list) for 119 <= Z <= 172 from the Og exponents of dyall-v{2,3,4}z.

    Exponent a of Og is mapped to a * s(a), s(a) = (Z/118)^2 for core-like exponents (a >= a_c) and 1 for valence
    exponents (a <= a_v), log-linear in between (a_c = 50, a_v = 1 bohr^-2): the core contracts with Z^2 like a
    hydrogen-like ion, the valence region does not.  Two diffuse s, two p and one d function (geometric continuation)
  describe the 8s/8p/7d shells.  For Z >= 121 a well-tempered g set (exponents of the f set of
    Og between 0.3 and 30 bohr^-2, as in Dyall's correlating sets) describes the 5g shell."""
    if not 119 <= z <= ZMAX:
        raise ValueError(f"generated basis sets cover 119 <= Z <= {ZMAX}")
    level = level.lower()
    if level not in LEVELS:
        raise ValueError("level must be 2z, 3z or 4z")
    ex = _og_exponents(level)
    k = (z / 118.0) ** 2
    ac, av = 50.0, 1.0

    def scale(a):
        if a >= ac:
            return a * k
        if a <= av:
            return a
        w = math.log(a / av) / math.log(ac / av)
        return a * k ** w

    shells = []
    for l in sorted(ex):
        for a in ex[l]:
            shells.append([int(l), [float(scale(a)), 1.0]])
        # the 8s / 8p (and 7d) shells of Z > 118 are more diffuse than anything occupied in Og: extend the set
        # geometrically with the ratio of its two most diffuse exponents (2 s, 2 p, 1 d functions)
        ndiff = {0: 2, 1: 2, 2: 1}.get(int(l), 0)
        if ndiff and len(ex[l]) >= 2:
            r = ex[l][-1] / ex[l][-2]
            for k in range(1, ndiff + 1):
                shells.append([int(l), [float(ex[l][-1] * r ** k), 1.0]])
    if z >= 121:
        fset = ex.get(3, np.array([]))
        g = [a for a in fset if 0.3 <= a <= 30.0]
        if len(g) < 3:
            g = list(np.geomspace(0.3, 30.0, 4))
        have = {round(s[1][0], 10) for s in shells if s[0] == 4}
        for a in g:
            if round(a, 10) not in have:
                shells.append([4, [float(a), 1.0]])
    return sorted(shells, key=lambda s: (s[0], -s[1][0]))


def basis_level(name: str):
    """'dyall-v3z' -> '3z', 'catrina-sh-4z' -> '4z', 'unc-dyall-cv2z' -> '2z'; None if not a known family."""
    low = name.lower()
    for lev in ("2z", "3z", "4z"):
        if low.endswith(lev) and ("dyall" in low or "catrina-sh" in low):
            return lev
    return None
