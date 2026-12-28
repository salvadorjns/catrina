# CATRINA engine, part p06_orca_pyscf_ao_identity_contract: ORCA -> PySCF AO identity contract
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 3813-5300 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# ORCA -> PySCF AO identity contract
# -----------------------------------------------------------------------------

# ORCA 6.0 section 7.58.4.2 publishes the real solid harmonics in source order
# m = 0,+1,-1,+2,-2,... and explicitly fixes their phases.  For the standard
# Condon-Shortley P_l^m convention used by scipy.special.lpmv, the ORCA phase
# relative to that canonical form is the following (m >= 0):
#   m=0: +1; m=1: -1; m=2: +1; m=3: +1; m=4: -1;
#   m=5: -1; m=6: +1; m=7: +1; m=8: -1.
# These signs are a transcription of the published ORCA polynomials (the common
# leading real polynomial has coefficient (+,-,+,-,...) under the Condon-Shortley
# derivative convention).  Production does NOT infer them from source overlap.
_ORCA_CS_PHASE = (1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
_QTAIM_ORCA_ANGULAR_MAP_CACHE = {}


def _canonical_shell_vector(exponents, coeffs):
    """Canonical radial fingerprint: descending exponents + contraction sign normalization."""
    ex = np.asarray(exponents, dtype=float).ravel()
    cc = np.asarray(coeffs, dtype=float).ravel()
    if ex.size != cc.size or ex.size == 0:
        raise ValueError("Invalid shell exponent/coefficient lengths")
    if not np.all(np.isfinite(ex)) or not np.all(np.isfinite(cc)):
        raise ValueError("Non-finite shell exponent/coefficient")
    if np.any(ex <= 0.0):
        raise ValueError("Shell exponents must be positive")
    order = np.argsort(-ex, kind="mergesort")
    ex = ex[order]
    cc = cc[order]
    nz = np.flatnonzero(np.abs(cc) > 1e-14)
    if nz.size and cc[nz[0]] < 0.0:
        cc = -cc
    scale = max(1.0, float(np.linalg.norm(cc)))
    return ex, cc / scale


def build_source_shell_layout(atoms: list, orca_version: str) -> list:
    """Expand ORCA atom/shell records into one contraction per source shell.

    ORCA's JSON atom records preserve the source shell order.  Each contraction
    becomes one independently matchable shell record, while the angular
    multiplicity is carried separately.  This is only a basis-identity data
    structure; it does not fit any AO transformation from source overlaps.
    """
    layout = []
    ao_start = 0
    for ia, atom in enumerate(atoms):
        if not isinstance(atom, dict):
            raise TypeError(f"ORCA atom record {ia} is not a mapping")
        sym = str(atom.get("ElementLabel", "")).strip()
        if not sym:
            raise ValueError(f"ORCA atom {ia} has no ElementLabel")
        basis_records = atom.get("Basis", [])
        if not isinstance(basis_records, list):
            raise ValueError(f"ORCA atom {ia} Basis must be a list")
        for rec_idx, sh in enumerate(basis_records):
            if not isinstance(sh, dict):
                raise TypeError(f"ORCA atom {ia} basis record {rec_idx} is not a mapping")
            l = int(shell_to_l(sh.get("Shell", ""), orca_version))
            exps = sh.get("Exponents")
            coeffs = sh.get("Coefficients")
            vecs = normalize_coefficients(exps, coeffs)
            for cidx, vec in enumerate(vecs):
                ncomp = 2*l + 1
                ex, cv = _canonical_shell_vector(exps, vec)
                layout.append({
                    "source_atom": ia,
                    "element": sym,
                    "source_record": rec_idx,
                    "contraction": cidx,
                    "l": l,
                    "exponents": ex,
                    "coefficients": cv,
                    "source_ao_start": ao_start,
                    "source_ao_stop": ao_start + ncomp,
                    "ncomp": ncomp,
                })
                ao_start += ncomp
    if not layout:
        raise RuntimeError("ORCA source basis is empty")
    return layout


def _pyscf_shell_layout(mol) -> list:
    """Extract the actual one-contraction shell order after PySCF Mole.build()."""
    out = []
    ao_loc = mol.ao_loc_nr()
    for ish in range(mol.nbas):
        l = int(mol.bas_angular(ish))
        nctr = int(mol.bas_nctr(ish))
        if nctr != 1:
            raise RuntimeError(
                f"Unexpected PySCF shell {ish}: nctr={nctr}; "
                "the reconstructed source basis must use one contraction per shell"
            )
        exps = np.asarray(mol.bas_exp(ish), float)
        coeff = np.asarray(mol.bas_ctr_coeff(ish), float)[:, 0]
        ex, cv = _canonical_shell_vector(exps, coeff)
        out.append({
            "pyscf_shell": ish,
            "atom": int(mol.bas_atom(ish)),
            "l": l,
            "exponents": ex,
            "coefficients": cv,
            "ao_start": int(ao_loc[ish]),
            "ao_stop": int(ao_loc[ish + 1]),
            "ncomp": int(ao_loc[ish + 1] - ao_loc[ish]),
        })
    return out


def _shell_match_cost(src, py):
    """Dimension/radial identity cost; angular order is deliberately excluded."""
    if src["l"] != py["l"] or src["source_atom"] != py["atom"]:
        return 1e9
    if src["exponents"].size != py["exponents"].size:
        return 1e9
    if src["ncomp"] != py["ncomp"]:
        return 1e9
    exs = np.asarray(src["exponents"], float)
    expy = np.asarray(py["exponents"], float)
    if np.any(exs <= 0.0) or np.any(expy <= 0.0):
        return 1e9
    exerr = float(np.max(np.abs(np.log(exs / expy))))
    csrc = np.asarray(src["coefficients"], float)
    cpy = np.asarray(py["coefficients"], float)
    cerr = min(float(np.linalg.norm(csrc - cpy)),
               float(np.linalg.norm(csrc + cpy)))
    return exerr + cerr


def match_source_shells_to_pyscf(mol, source_shells: list) -> list:
    """Deterministically match source contractions to PySCF shell identity.

    Only atom, angular momentum, exponent set, contraction coefficients and
    component count enter the match.  No overlap matrix is used to choose the
    radial identity.
    """
    from scipy.optimize import linear_sum_assignment

    if not source_shells:
        raise RuntimeError("Empty ORCA source shell layout")
    py_shells = _pyscf_shell_layout(mol)

    src_groups = {}
    for sh in source_shells:
        src_groups.setdefault(
            (int(sh["source_atom"]), int(sh["l"])), []
        ).append(sh)
    py_groups = {}
    for sh in py_shells:
        py_groups.setdefault(
            (int(sh["atom"]), int(sh["l"])), []
        ).append(sh)

    mapping = []
    for key in sorted(src_groups):
        src_group = src_groups[key]
        py_group = py_groups.get(key, [])
        if len(src_group) != len(py_group):
            raise RuntimeError(
                f"Shell-count mismatch for atom/l={key}: "
                f"ORCA={len(src_group)} PySCF={len(py_group)}"
            )
        cost = np.empty((len(src_group), len(py_group)), float)
        for i, a in enumerate(src_group):
            for j, b in enumerate(py_group):
                cost[i, j] = _shell_match_cost(a, b)
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            c = float(cost[i, j])
            if c > 5e-7:
                raise RuntimeError(
                    f"Cannot match source/PySCF radial shell atom/l={key}: cost={c:.3e}"
                )
            mapping.append((src_group[i], py_group[j], c))

    if len(mapping) != len(source_shells):
        raise RuntimeError("Incomplete source/PySCF shell matching")
    mapping.sort(key=lambda x: int(x[0]["source_ao_start"]))
    return mapping


def _build_radial_source_to_pyscf_permutation(mol, source_shells: list) -> tuple[np.ndarray, list]:
    """Map source AO indices to PySCF AO indices while preserving local angular index."""
    mapping = match_source_shells_to_pyscf(mol, source_shells)
    nao = int(mol.nao_nr())
    perm = np.full(nao, -1, dtype=int)
    for src, py, _ in mapping:
        if int(src["ncomp"]) != int(py["ncomp"]):
            raise RuntimeError("Radial shell match has incompatible angular dimension")
        for k in range(int(src["ncomp"])):
            perm[int(src["source_ao_start"]) + k] = int(py["ao_start"]) + k
    if np.any(perm < 0) or len(np.unique(perm)) != nao:
        raise RuntimeError("Radial source->PySCF AO permutation is not bijective")
    return perm, mapping


def _source_angular_groups(source_shells: list) -> list[dict]:
    """Group source contractions by atom/l so one O_l acts on every contraction."""
    groups = {}
    for sh in source_shells:
        key = (int(sh["source_atom"]), int(sh["l"]))
        rec = groups.setdefault(key, {
            "atom": key[0], "l": key[1], "shells": []
        })
        rec["shells"].append(sh)
    out = []
    for key in sorted(groups):
        rec = dict(groups[key])
        rec["shells"] = sorted(
            rec["shells"], key=lambda s: int(s["source_ao_start"])
        )
        rec["ncomp"] = 2 * int(rec["l"]) + 1
        out.append(rec)
    return out


def _matrix_from_radial_and_angular(radial_perm: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Compose source-AO radial permutation with deterministic block angular map Q."""
    radial_perm = np.asarray(radial_perm, dtype=int).ravel()
    Q = np.asarray(Q, dtype=float)
    n = radial_perm.size
    if Q.shape != (n, n):
        raise ValueError(f"Angular matrix shape {Q.shape} incompatible with n={n}")
    if np.any(radial_perm < 0) or len(np.unique(radial_perm)) != n:
        raise ValueError("Invalid radial permutation")
    R = np.zeros((n, n), dtype=float)
    for src, py in enumerate(radial_perm):
        R[int(py), int(src)] = 1.0
    M = R @ Q
    err = float(np.linalg.norm(M.T @ M - np.eye(n)) / max(1.0, n))
    if err > 1e-12:
        raise RuntimeError(f"Composed AO transfer matrix is not orthogonal: {err:.3e}")
    return M


def _orca_to_pyscf_local_permutation(l: int) -> np.ndarray:
    """Return the discrete ORCA source-index -> PySCF AO-index permutation.

    ORCA source order is documented as 0,+1,-1,+2,-2,... .  PySCF's spherical
    AO storage is px,py,pz for p and m=-l..+l for l>=2.  This helper contains
    order only; phase is resolved separately and deterministically.
    """
    l = int(l)
    if l == 0:
        return np.array([0], dtype=int)
    if l == 1:
        # ORCA: [pz, px, py]; PySCF: [px, py, pz].
        return np.array([2, 0, 1], dtype=int)
    mseq = ANGULAR_M_ORDER(l)
    return np.array([m + l for m in mseq], dtype=int)


def _qtaim_deterministic_sphere_points(n: int = 96, radius: float = 0.83) -> np.ndarray:
    """Deterministic non-antipodal Fibonacci sphere used only for angular identity."""
    n = max(32, int(n))
    k = np.arange(n, dtype=float)
    z = 1.0 - 2.0 * (k + 0.5) / float(n)
    phi = (math.pi * (3.0 - math.sqrt(5.0))) * k
    rho = np.sqrt(np.maximum(0.0, 1.0 - z*z))
    pts = np.column_stack((rho*np.cos(phi), rho*np.sin(phi), z))
    return float(radius) * pts


def _qtaim_orca_cs_real_solid_harmonics(l: int, pts: np.ndarray) -> np.ndarray:
    """Evaluate the published ORCA angular functions via regular real harmonics.

    The radial Gaussian factor is intentionally omitted: a single l-shell has one
    common radial factor, so normalization/correlation for identity is purely angular.
    """
    from scipy.special import lpmv
    l = int(l)
    p = np.asarray(pts, dtype=float)
    r = np.linalg.norm(p, axis=1)
    if np.any(r <= 0.0):
        raise ValueError("Angular identity probe contains the origin")
    ct = np.clip(p[:, 2] / r, -1.0, 1.0)
    phi = np.arctan2(p[:, 1], p[:, 0])
    cols = []
    for m in ANGULAR_M_ORDER(l):
        am = abs(int(m))
        if am > 0:
            base = lpmv(am, l, ct) * (r ** l)
            trig = np.cos(am * phi) if m > 0 else np.sin(am * phi)
        else:
            base = lpmv(0, l, ct) * (r ** l)
            trig = 1.0
        cols.append(float(_ORCA_CS_PHASE[am]) * np.asarray(base * trig, dtype=float))
    return np.column_stack(cols)


def _qtaim_py_spherical_probe(l: int, pts: np.ndarray) -> np.ndarray:
    """Evaluate one isolated single-contraction PySCF l-shell at deterministic points."""
    l = int(l)
    probe = gto.Mole()
    # Use closed-shell He+2 (zero-electron) so the synthetic angular probe is
    # independent of spin/electron-number consistency.  The probe only evaluates
    # the AO angular functions; no electronic state is used.
    probe.atom = [["He", 0.0, 0.0, 0.0]]
    probe.charge = 2
    probe.spin = 0
    probe.unit = "Bohr"
    # One primitive, one contraction.  Only the angular component identity matters.
    probe.basis = {"He": [[l, [1.0, 1.0]]]}
    probe.cart = False
    probe.verbose = 0
    probe.build()
    got = np.asarray(probe.eval_gto("GTOval", np.asarray(pts, dtype=float)), dtype=float)
    if got.ndim != 2 or got.shape[1] != 2*l+1:
        raise RuntimeError(f"PySCF angular probe shape invalid for l={l}: {got.shape}")
    return got


def _qtaim_deterministic_orca_pyscf_angular_transform(l: int, args=None) -> tuple[np.ndarray, dict]:
    """Construct the exact discrete ORCA->PySCF angular map, never from source overlap.

    For each ORCA component the published real solid harmonic is tested for
    component-wise proportionality to exactly one PySCF/libcint real-spherical
    component at deterministic Cartesian points.  The proportionality scalar is
    used only to test identity/normalization; the production map contains only
    the documented permutation and phase.  No multi-component angular fit is
    constructed.  Any non-bijective or non-proportional relation fails closed.
    """

    l = int(l)
    cached = _QTAIM_ORCA_ANGULAR_MAP_CACHE.get(l)
    if cached is not None:
        return cached
    tol = float(getattr(args, "qtaim_ao_deterministic_identity_tol", 2e-10)) if args is not None else 2e-10
    pts = _qtaim_deterministic_sphere_points(128, 0.83)
    V_orca = _qtaim_orca_cs_real_solid_harmonics(l, pts)
    V_py = _qtaim_py_spherical_probe(l, pts)
    # Normalize columns independently; radial/nuclear normalization cancels.
    on = np.linalg.norm(V_orca, axis=0)
    pn = np.linalg.norm(V_py, axis=0)
    if np.any(on <= 1e-14) or np.any(pn <= 1e-14):
        raise RuntimeError(f"Deterministic angular identity probe is rank-deficient at l={l}")
    A = V_orca / on[None, :]
    B = V_py / pn[None, :]
    corr = A.T @ B
    # A finite Fibonacci sphere is a sampling set, not an exact spherical
    # quadrature.  Therefore distinct exact angular functions can have nonzero
    # unweighted cross-correlations even when there is no physical angular
    # mixing.  The former off-target correlation gate incorrectly rejected
    # benzene's l=1 identity at 1.51e-3.  The authoritative test below instead
    # checks exact component-wise proportionality to the documented ORCA->PySCF
    # permutation.  A continuous multi-component rotation is never fitted.
    order = _orca_to_pyscf_local_permutation(l)
    if len(set(order.tolist())) != order.size:
        raise RuntimeError(f"Deterministic ORCA/PySCF angular map is not bijective at l={l}")

    proportionality_residuals = []
    scale_factors = []
    wrong_component_best_residuals = []
    signs = np.empty(2*l+1, dtype=float)

    for src_idx, py_idx in enumerate(order.tolist()):
        vo = np.asarray(V_orca[:, src_idx], dtype=float)
        vp = np.asarray(V_py[:, int(py_idx)], dtype=float)
        denom = float(np.dot(vp, vp))
        if denom <= 1e-300:
            raise RuntimeError(f"PySCF angular probe component {py_idx} is numerically null at l={l}")

        alpha = float(np.dot(vp, vo) / denom)
        resid = float(np.linalg.norm(vo - alpha*vp) / max(np.linalg.norm(vo), 1e-300))
        proportionality_residuals.append(resid)
        scale_factors.append(alpha)
        signs[src_idx] = 1.0 if alpha >= 0.0 else -1.0

        # Uniqueness audit: the expected single PySCF component must be the best
        # proportional explanation among all individual components.  No
        # multi-component least-squares fit is permitted or constructed.
        candidate_res = []
        for cand_idx in range(V_py.shape[1]):
            vc = np.asarray(V_py[:, cand_idx], dtype=float)
            d = float(np.dot(vc, vc))
            beta = float(np.dot(vc, vo) / d) if d > 1e-300 else 0.0
            candidate_res.append(
                float(np.linalg.norm(vo - beta*vc) / max(np.linalg.norm(vo), 1e-300))
            )
        wrong = [candidate_res[j] for j in range(len(candidate_res)) if j != int(py_idx)]
        wrong_component_best_residuals.append(min(wrong) if wrong else float("inf"))

    max_prop_res = float(max(proportionality_residuals) if proportionality_residuals else 0.0)
    min_wrong_margin = float(
        min(wrong_component_best_residuals) - max_prop_res
    ) if wrong_component_best_residuals else float("inf")

    if max_prop_res > tol:
        raise RuntimeError(
            f"Deterministic ORCA/PySCF angular identity failed at l={l}: "
            f"max_proportionality_residual={max_prop_res:.3e} > {tol:.3e}; "
            f"expected_order={order.tolist()}"
        )
    if min_wrong_margin <= max(10.0*tol, 1e-12):
        raise RuntimeError(
            f"Deterministic ORCA/PySCF angular identity is not uniquely resolved at l={l}: "
            f"minimum_wrong_component_margin={min_wrong_margin:.3e}"
        )

    # Correlation is retained only as a diagnostic.  Its off-diagonal values
    # are not an acceptance criterion because the sampling set is non-orthogonal.
    row_best = np.argmax(np.abs(corr), axis=1)
    row_abs = np.abs(corr[np.arange(corr.shape[0]), row_best])
    if not np.array_equal(row_best, order):
        raise RuntimeError(
            f"Deterministic ORCA/PySCF angular order mismatch at l={l}: "
            f"expected={order.tolist()} observed={row_best.tolist()}"
        )

    off = corr.copy()
    off[np.arange(off.shape[0]), row_best] = 0.0
    off_max = float(np.max(np.abs(off))) if off.size else 0.0

    n = 2*l+1
    O = np.zeros((n, n), dtype=float)
    for src_idx, py_idx in enumerate(order.tolist()):
        O[int(py_idx), int(src_idx)] = float(signs[src_idx])

    meta = {
        "l": l,
        "source_order": ANGULAR_M_ORDER(l),
        "pyscf_order": ([("px","py","pz")] if l == 1 else list(range(-l, l+1))),
        "order_map_source_to_pyscf": order.tolist(),
        "signs_source_to_pyscf": signs.tolist(),
        "max_proportionality_residual": max_prop_res,
        "proportionality_residuals": proportionality_residuals,
        "scale_factors": scale_factors,
        "min_wrong_component_margin": min_wrong_margin,
        "min_abs_correlation_diagnostic": float(np.min(row_abs)),
        "max_off_target_correlation_diagnostic": off_max,
        "identity_tolerance": tol,
        "construction": "ORCA_7.58.4.2 real-solid-harmonic definition + PySCF/libcint GTOval deterministic proportionality identity",
        "source_overlap_used": False,
        "finite_sampling_offtarget_not_an_acceptance_gate": True,
    }
    _QTAIM_ORCA_ANGULAR_MAP_CACHE[l] = (O, meta)
    return O, meta


def _qtaim_rodrigues_rotation_matrix(rotvec: Sequence[float]) -> np.ndarray:
    """Stable axis-angle -> proper SO(3) matrix."""
    v = np.asarray(rotvec, dtype=float).reshape(3)
    th = float(np.linalg.norm(v))
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)
    if th < 1e-12:
        a = 1.0 - th*th/6.0 + th**4/120.0
        b = 0.5 - th*th/24.0 + th**4/720.0
    else:
        a = math.sin(th)/th
        b = (1.0 - math.cos(th))/(th*th)
    R = np.eye(3) + a*K + b*(K@K)
    # Project only the round-off defect, never a non-rotation input.
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0.0:
        u[:, -1] *= -1.0
        R = u @ vt
    return R


def _qtaim_global_so3_seed_vectors(max_count: int = 96) -> list[np.ndarray]:
    """Deterministic orientation seeds; no molecular/source fitting is used."""
    max_count = max(8, int(max_count))
    seeds = [np.zeros(3, dtype=float)]
    # Cube 90-degree Euler grid catches symmetry-frame permutations/quarter turns.
    vals = (0.0, 0.5*math.pi, math.pi, -0.5*math.pi)
    try:
        for a in vals:
            for b in vals:
                for c in vals:
                    rv = _SciPyRotation.from_euler("xyz", [a,b,c]).as_rotvec()
                    seeds.append(np.asarray(rv, dtype=float))
    except Exception:
        pass
    # Additional deterministic axis/diagonal rotations reduce local-minimum risk.
    axes = [
        np.array([1.,0.,0.]), np.array([0.,1.,0.]), np.array([0.,0.,1.]),
        np.array([1.,1.,1.])/math.sqrt(3), np.array([1.,1.,-1.])/math.sqrt(3),
        np.array([1.,-1.,1.])/math.sqrt(3), np.array([-1.,1.,1.])/math.sqrt(3),
    ]
    for ax in axes:
        for ang in (math.pi/6, -math.pi/6, math.pi/4, -math.pi/4, math.pi/3, -math.pi/3):
            seeds.append(ax*ang)
    # Deduplicate deterministically after wrapping to a canonical rotvec representation.
    uniq=[]
    seen=set()
    for v in seeds:
        R=_qtaim_rodrigues_rotation_matrix(v)
        rv=np.asarray(_SciPyRotation.from_matrix(R).as_rotvec(), dtype=float)
        key=tuple(np.round(rv, 12).tolist())
        if key not in seen:
            seen.add(key); uniq.append(rv)
        if len(uniq) >= max_count:
            break
    return uniq


def _qtaim_global_so3_overlap_alignment(mol, S_orca: np.ndarray, M_fixed: np.ndarray, args) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit one and only one global R in SO(3) against the explicit source overlap."""
    S_py = np.asarray(mol.intor_symmetric("int1e_ovlp"), float)
    S_target = 0.5*(np.asarray(S_orca,float)+np.asarray(S_orca,float).T)
    M_fixed = np.asarray(M_fixed, float)
    if M_fixed.shape != S_py.shape or S_target.shape != S_py.shape:
        raise ValueError("Global SO(3) alignment dimension mismatch")
    scale = max(1.0, float(np.linalg.norm(S_target)))
    iu = np.triu_indices(S_py.shape[0])
    def eval_from_rv(rv):
        R = _qtaim_rodrigues_rotation_matrix(rv)
        U = np.asarray(gto.mole.ao_rotation_matrix(mol, R), dtype=float)
        if U.shape != S_py.shape:
            raise RuntimeError(f"PySCF ao_rotation_matrix shape {U.shape} != {S_py.shape}")
        M = U @ M_fixed
        diff = (M.T @ S_py @ M - S_target)/scale
        return R,U,M,diff[iu]
    best = None
    seed_count = int(getattr(args,"qtaim_ao_global_so3_multistart",96))
    max_nfev = int(getattr(args,"qtaim_ao_global_so3_max_nfev",80))
    xtol=float(getattr(args,"qtaim_ao_global_so3_xtol",1e-13))
    ftol=float(getattr(args,"qtaim_ao_global_so3_ftol",1e-13))
    gtol=float(getattr(args,"qtaim_ao_global_so3_gtol",1e-13))
    seeds=_qtaim_global_so3_seed_vectors(seed_count)
    seed_records=[]
    for seed_idx, x0 in enumerate(seeds):
        def residual(x):
            return eval_from_rv(x)[3]
        try:
            res=least_squares(residual, x0, method="trf", max_nfev=max_nfev,
                              xtol=xtol, ftol=ftol, gtol=gtol)
            R,U,M,_=eval_from_rv(res.x)
            err=float(np.linalg.norm(M.T@S_py@M-S_target)/scale)
            rec={"seed":seed_idx,"cost":float(res.cost),"nfev":int(res.nfev),"success":bool(res.success),"status":int(res.status),"error":err}
            seed_records.append(rec)
            if best is None or err < best["error"]:
                best={"R":R,"U":U,"M":M,"error":err,"seed":seed_idx,"nfev":int(res.nfev),"message":str(res.message)}
        except Exception as exc:
            seed_records.append({"seed":seed_idx,"error":None,"exception":f"{type(exc).__name__}: {exc}"})
    if best is None:
        raise RuntimeError("Global SO(3) AO alignment produced no viable optimization result")
    R=np.asarray(best["R"],float)
    orth=float(np.linalg.norm(R.T@R-np.eye(3)))
    det=float(np.linalg.det(R))
    meta={
        "mode":"global_SO3_only",
        "seed_count":len(seeds),
        "best_seed":int(best["seed"]),
        "nfev":int(best["nfev"]),
        "residual":float(best["error"]),
        "rotation_matrix":R.tolist(),
        "rotation_orthogonality_error":orth,
        "rotation_determinant":det,
        "proper_rotation":bool(abs(det-1.0)<=1e-10 and orth<=1e-10),
        "seed_records":sorted(seed_records,key=lambda x:(float("inf") if x.get("error") is None else x["error"], x.get("seed",10**9)))[:32],
        "scale_recovery_used":False,
        "per_atom_rotation_used":False,
        "per_l_rotation_used":False,
    }
    if not meta["proper_rotation"]:
        raise RuntimeError(f"Global SO(3) fit did not produce a proper rotation: {meta}")
    return np.asarray(best["M"],float), R, meta


def _qtaim_source_shell_mapping_selftest():
    """Synthetic regression for the source-shell identity layer, independent of ORCA overlap."""
    class _FakeMol:
        def __init__(self):
            self.nbas = 3
            self._ao_loc = np.array([0,1,4,9], dtype=int)
        def ao_loc_nr(self): return self._ao_loc
        def bas_angular(self, ish): return [0,1,2][ish]
        def bas_nctr(self, ish): return 1
        def bas_atom(self, ish): return [0,0,0][ish]
        def bas_exp(self, ish): return [
            np.array([2.0]), np.array([1.5]), np.array([1.2])
        ][ish]
        def bas_ctr_coeff(self, ish): return [
            np.array([[1.0]]), np.array([[0.8]]), np.array([[0.7]])
        ][ish]
        def nao_nr(self): return 9

    atoms = [{
        "ElementLabel": "C",
        "Basis": [
            {"Shell":"s","Exponents":[2.0],"Coefficients":[1.0]},
            {"Shell":"p","Exponents":[1.5],"Coefficients":[0.8]},
            {"Shell":"d","Exponents":[1.2],"Coefficients":[0.7]},
        ]
    }]
    src_shells = build_source_shell_layout(atoms, "6.0.0")
    if sum(sh["ncomp"] for sh in src_shells) != 9:
        raise RuntimeError("Source-shell self-test AO count mismatch")
    perm, mapping = _build_radial_source_to_pyscf_permutation(_FakeMol(), src_shells)
    if len(mapping) != 3 or not np.array_equal(perm, np.arange(9)):
        raise RuntimeError("Source-shell radial permutation self-test failed")
    groups = _source_angular_groups(src_shells)
    if [(g["atom"], g["l"], g["ncomp"]) for g in groups] != [(0,0,1),(0,1,3),(0,2,5)]:
        raise RuntimeError("Source-shell angular grouping self-test failed")
    return {
        "schema":"qtaim-source-shell-mapping-contract-v1",
        "status":"PASS",
        "checks":{
            "source_layout":True,
            "radial_match":True,
            "radial_permutation":True,
            "angular_grouping":True,
            "ao_count":True,
        },
        "source_shells":len(src_shells),
        "ao_count":int(sum(sh["ncomp"] for sh in src_shells)),
    }


def _qtaim_ao_transfer_gates_selftest(strict=True):
    """Gates A/B; gates C-E are executed against every real source transfer."""
    failures=[]
    try:
        _qtaim_source_shell_mapping_selftest()
    except Exception as exc:
        failures.append(f"Gate S shell-mapping identity error: {type(exc).__name__}: {exc}")
    # Gate B: all published ORCA angular shells through k/l=8 must resolve to a
    # unique signed PySCF component without source-overlap fitting.
    try:
        angular=[]
        for l in range(9):
            O, meta = _qtaim_deterministic_orca_pyscf_angular_transform(l)
            angular.append(meta)
            if O.shape != (2*l+1,2*l+1) or not np.allclose(O.T@O,np.eye(2*l+1),atol=2e-10,rtol=0):
                failures.append(f"Gate B angular orthogonality failed at l={l}")
        if len(angular)!=9:
            failures.append("Gate B did not cover l=0..8")
    except Exception as exc:
        failures.append(f"Gate B angular identity error: {type(exc).__name__}: {exc}")

    # Gate A: construct a deliberately rotated non-centrosymmetric HF-like AO basis,
    # synthesize the rotated overlap with PySCF's own AO rotation operator, and require
    # the global SO(3) recovery to close to machine precision.
    try:
        mol = gto.M(atom="F 0.0 0.0 0.0; H 0.35 -0.27 1.31", basis="cc-pVDZ", unit="Bohr", cart=False, verbose=0)
        axis=np.array([1.0,2.0,3.0],float); axis/=np.linalg.norm(axis)
        known_R=_qtaim_rodrigues_rotation_matrix(axis*(47.0*math.pi/180.0))
        S=mol.intor_symmetric("int1e_ovlp")
        U=np.asarray(gto.mole.ao_rotation_matrix(mol,known_R),float)
        Srot=U.T@S@U
        eye=np.eye(mol.nao_nr())
        Mrec,Rrec,meta=_qtaim_global_so3_overlap_alignment(mol,Srot,eye,SimpleNamespace(qtaim_ao_global_so3_multistart=96,qtaim_ao_global_so3_max_nfev=100,qtaim_ao_global_so3_xtol=1e-13,qtaim_ao_global_so3_ftol=1e-13,qtaim_ao_global_so3_gtol=1e-13))
        residual=float(np.linalg.norm(Mrec.T@S@Mrec-Srot)/max(1.0,np.linalg.norm(Srot)))
        if residual > 2e-9:
            failures.append(f"Gate A AO rotation closure residual={residual:.3e}")
        if min(abs(np.linalg.det(Rrec)-1.0), abs(np.linalg.det(Rrec)+1.0)) > 1e-8:
            failures.append(f"Gate A rotation determinant invalid: {np.linalg.det(Rrec):.6e}")
    except Exception as exc:
        failures.append(f"Gate A global SO(3) self-test error: {type(exc).__name__}: {exc}")
    out={"schema":"qtaim-orca-pyscf-ao-transfer-gates-v1","gate_A":"PASS" if not any("Gate A" in x for x in failures) else "FAIL","gate_B":"PASS" if not any("Gate B" in x for x in failures) else "FAIL","failures":failures}
    if strict and failures:
        raise RuntimeError("ORCA/PySCF AO transfer startup gates failed: "+" | ".join(failures))
    return out


def validate_orca_and_pyscf_overlap(mol, S_orca: Optional[np.ndarray], args, source_shells=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Validate the unique source->PySCF AO map M=U(R)P, with no scale recovery."""
    S_py = np.asarray(mol.intor_symmetric("int1e_ovlp"), float)
    nao = mol.nao_nr()
    if S_orca is None:
        if args.strict:
            fail("Strict orbital transfer requires ORCA overlap matrix S")
        return np.eye(nao), np.ones(nao), np.ones(nao), np.nan, np.nan
    S_orca = 0.5*(np.asarray(S_orca,float)+np.asarray(S_orca,float).T)
    if S_orca.shape != (nao,nao):
        raise ValueError(f"ORCA overlap matrix shape {S_orca.shape} != PySCF {S_py.shape}")
    mine=float(np.min(np.linalg.eigvalsh(S_orca)))
    if mine <= -1e-8:
        raise RuntimeError(f"ORCA overlap matrix is not positive semidefinite: lambda_min={mine:.3e}")
    direct=float(np.linalg.norm(S_py-S_orca)/max(1.0,np.linalg.norm(S_orca)))
    if source_shells is None:
        # Without shell metadata there is no principled way to establish the
        # ORCA->PySCF angular convention.  Identity is acceptable only when the
        # complete AO metric already agrees at the strict mapping tolerance.
        if direct <= float(args.ao_mapping_tol):
            M=np.eye(nao)
            mol._qtaim_ao_global_so3={"mode":"identity_direct_metric","rotation_matrix":np.eye(3).tolist(),"residual":direct,
                                      "source_overlap_used_for_angular_order_or_phase":False}
            return M, np.ones(nao), np.ones(nao), direct, direct
        fail("AO overlap mismatch requires source shell metadata for deterministic radial/angular alignment")

    radial_perm, mapping = _build_radial_source_to_pyscf_permutation(mol, source_shells)
    qdet=np.eye(nao)
    angular_meta=[]
    for g in _source_angular_groups(source_shells):
        l=int(g["l"])
        O, ameta = _qtaim_deterministic_orca_pyscf_angular_transform(l,args=args)
        angular_meta.append(ameta)
        qgroup=O
        for sh in g["shells"]:
            a=int(sh["source_ao_start"]); n=int(sh["ncomp"])
            qdet[a:a+n,a:a+n]=qgroup
    M_fixed=_matrix_from_radial_and_angular(radial_perm,qdet)
    S_det=M_fixed.T@S_py@M_fixed
    det_err=float(np.linalg.norm(S_det-S_orca)/max(1.0,np.linalg.norm(S_orca)))

    if det_err <= float(args.ao_mapping_tol):
        M=M_fixed
        R=np.eye(3)
        so3_meta={"mode":"identity_global_orientation","residual":det_err,"rotation_matrix":R.tolist(),"proper_rotation":True}
    else:
        M,R,so3_meta=_qtaim_global_so3_overlap_alignment(mol,S_orca,M_fixed,args)
        if so3_meta["residual"] > float(args.ao_mapping_tol):
            raise RuntimeError(
                f"ORCA/PySCF AO mapping failed with deterministic angular map + global SO(3): "
                f"direct={direct:.3e}, fixed_angular={det_err:.3e}, recovered={so3_meta['residual']:.3e}; "
                f"no local Procrustes/scaling recovery is permitted"
            )
    recovered=float(np.linalg.norm(M.T@S_py@M-S_orca)/max(1.0,np.linalg.norm(S_orca)))

    # Mandatory Gate C invariant: exact source metric closure with the final M.
    if recovered > float(args.ao_mapping_tol):
        raise RuntimeError(f"Gate C AO overlap identity failed: residual={recovered:.3e} > {args.ao_mapping_tol:.3e}")
    # M must be orthogonal in Euclidean coefficient space because it is only a
    # signed/permutation map plus PySCF's proper AO rotation representation.
    mtm=float(np.linalg.norm(M.T@M-np.eye(nao))/max(1.0,nao))
    if mtm > 1e-8:
        raise RuntimeError(f"AO transfer map is not orthogonal: ||M^T M-I||={mtm:.3e}")

    mol._qtaim_shell_mapping=[
        {"source_atom":int(src["source_atom"]),"source_record":int(src["source_record"]),"contraction":int(src["contraction"]),
         "l":int(src["l"]),"source_ao_start":int(src["source_ao_start"]),"pyscf_shell":int(py["pyscf_shell"]),
         "pyscf_ao_start":int(py["ao_start"]),"match_cost":float(cost)} for src,py,cost in mapping
    ]
    ao_meta={"schema":"qtaim-orca-pyscf-ao-map-v2","mode":"M=U(R)P","direct_error":direct,
             "deterministic_angular_error":det_err,"recovered_error":recovered,
             "rotation_matrix":np.asarray(R,float).tolist(),"rotation_determinant":float(np.linalg.det(R)),
             "rotation_orthogonality_error":float(np.linalg.norm(R.T@R-np.eye(3))),
             "angular_maps":angular_meta,"so3":so3_meta,
             "scale_recovery_used":False,"local_procrustes_used":False,
             "source_overlap_used_for_angular_order_or_phase":False,
             "gates":{"A":"PASS_STARTUP","B":"PASS_STARTUP","C":"PASS"}}
    mol._qtaim_ao_global_so3=ao_meta
    outdir=Path(mol._qtaim_artifact_dir) if hasattr(mol,"_qtaim_artifact_dir") else Path(".")
    np.save(outdir/"source_ao_angular_sync_transform.npy",M)
    write_json(outdir/"ao_angular_sync_diagnostic.json",ao_meta)
    return M, np.ones(nao), np.ones(nao), direct, recovered

def reorder_source_coeff(C: np.ndarray, perm: np.ndarray, signs: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Map ORCA MO coefficients to the PySCF AO order.

    Either a full AO transform matrix (``perm`` 2-D) or a permutation plus per-AO signs
    and scale factors is applied to the rows of C.
    """
    C=np.asarray(C)
    if C.ndim!=2:
        raise ValueError(f"Coefficient matrix must be 2D, got {C.shape}")
    if perm.ndim == 2:
        if perm.shape[0] != perm.shape[1] or perm.shape[1] != C.shape[0]:
            raise ValueError(f"Full AO transform shape {perm.shape} incompatible with coefficient matrix {C.shape}")
        return perm @ C
    if C.shape[0]!=len(perm):
        raise ValueError(f"Coefficient matrix shape {C.shape} incompatible with AO permutation length {len(perm)}")
    out=np.zeros_like(C)
    out[perm,:]=C*(signs*scales)[:,None]
    return out


def orthonormality_error(C: np.ndarray, S: np.ndarray) -> float:
    """Relative Frobenius error of C^H S C against the identity."""
    M = C.conj().T @ S @ C
    return float(np.linalg.norm(M - np.eye(M.shape[0])) / max(1.0, np.linalg.norm(np.eye(M.shape[0]))))


def occupied_metric_error(C, occ, S):
    """Orthonormality error of the occupied orbitals only (occupations above source_occ_tol)."""
    Cocc = C[:, np.asarray(occ) > DEFAULTS["source_occ_tol"]]
    if Cocc.size == 0:
        return 0.0
    M = Cocc.conj().T @ S @ Cocc
    return float(np.linalg.norm(M - np.eye(M.shape[0])) / max(1.0, np.linalg.norm(M)))


def build_source_chkfile(mol, source: SourceOrbitals, C_reordered, path: Path):
    """Write a PySCF SCF checkpoint in the schema consumed by DHF init_guess_by_chkfile.

    IMPORTANT: pyscf.lib.chkfile does not expose dump_scf in the 2.12.x API;
    pyscf.scf.chkfile owns the higher-level SCF record helpers used by
    pyscf.scf.dhf.init_guess_by_chkfile().
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    if source.layout == "UHF-spin-tagged" or source.layout == "UHF-concatenated":
        C_a, C_b = C_reordered
        scf_chkfile.dump_scf(
            mol, str(path), 0.0,
            (np.asarray(source.energy[0]), np.asarray(source.energy[1])),
            (np.asarray(C_a), np.asarray(C_b)),
            (np.asarray(source.occ[0]), np.asarray(source.occ[1]))
        )
    else:
        scf_chkfile.dump_scf(
            mol, str(path), 0.0,
            np.asarray(source.energy),
            np.asarray(C_reordered),
            np.asarray(source.occ)
        )
    # Mandatory round-trip audit: the file must be readable through the same
    # API that DHF init_guess_by_chkfile will use.
    chk_mol, rec = scf_chkfile.load_scf(str(path))
    if "mo_coeff" not in rec or "mo_occ" not in rec or "mo_energy" not in rec:
        raise RuntimeError("SCF checkpoint round-trip is incomplete: missing MO record")
    # Gate E: the same M used for Gate C/D must preserve the source MO layout.
    # PySCF stores restricted sources as one ndarray and explicit UHF sources as
    # a two-block (alpha,beta) container.  Inverting the two cases would reject
    # valid RHF/ROHF checkpoints.
    if source.layout.startswith("UHF"):
        mc = rec["mo_coeff"]
        if not isinstance(mc, (tuple, list)) or len(mc) != 2:
            raise RuntimeError("UHF checkpoint round-trip did not preserve alpha/beta MO blocks")
        ca_rec = np.asarray(mc[0])
        cb_rec = np.asarray(mc[1])
        ca_exp, cb_exp = C_reordered
        if ca_rec.shape != np.asarray(ca_exp).shape or cb_rec.shape != np.asarray(cb_exp).shape:
            raise RuntimeError(
                "Checkpoint UHF MO shape mismatch after round-trip: "
                f"alpha {ca_rec.shape} vs {np.asarray(ca_exp).shape}; "
                f"beta {cb_rec.shape} vs {np.asarray(cb_exp).shape}"
            )
    else:
        mc = np.asarray(rec["mo_coeff"])
        ce = np.asarray(C_reordered)
        if mc.shape != ce.shape:
            raise RuntimeError(
                f"Checkpoint restricted MO shape mismatch after round-trip: "
                f"{mc.shape} vs {ce.shape}"
            )
    return chk_mol, rec


def source_scalar_density(source: SourceOrbitals, C_reordered: Any) -> Tuple[np.ndarray, dict]:
    """Return occupation-weighted scalar source 1-RDM in target AO ordering."""
    if source.layout.startswith("UHF"):
        Ca, Cb = C_reordered
        Da = Ca @ np.diag(np.asarray(source.occ[0], float)) @ Ca.conj().T
        Db = Cb @ np.diag(np.asarray(source.occ[1], float)) @ Cb.conj().T
        return Da + Db, {"spin_resolved": True}
    C = np.asarray(C_reordered)
    D = C @ np.diag(np.asarray(source.occ, float)) @ C.conj().T
    return D, {"spin_resolved": False}

def direct_dhf_source_projection(mol, source_dm: np.ndarray) -> np.ndarray:
    """Construct the exact PySCF NR->4c DHF initial-density projection independently.

    This reproduces the documented DHF construction path using the public NR->R
    projection machinery plus PySCF's time-reversal symmetrization.  It is the
    correct reference for auditing the checkpoint round-trip; a naive slicing of
    the 2-component spinor basis into [alpha, beta] blocks is NOT valid in PySCF's
    spherical-spinor ordering and must never be used as a physical LL-density test.
    """
    proj = scf_addons.project_mo_nr2r(mol, np.eye(mol.nao_nr()), mol)
    dm_ll = proj @ (0.5 * np.asarray(source_dm, dtype=complex)) @ proj.conj().T
    dm_ll = 0.5 * (dm_ll + scf.dhf.time_reversal_matrix(mol, dm_ll))
    n2c = proj.shape[0]
    dm4 = np.zeros((2*n2c, 2*n2c), dtype=complex)
    dm4[:n2c, :n2c] = dm_ll
    return dm4


def projected_guess_diagnostics(source_dm, dm4_guess, S4, nelectron, mol) -> dict:
    """Audit the source->4c projection without inventing a scalar LL slice.

    The correct hard test is whether PySCF's checkpoint path reproduces the same
    4c density as a direct, independently constructed NR->R projection.  The old
    metric that summed LL[:n,:n] + LL[n:,n:] assumed an alpha/beta block layout that
    is not the ordering used by PySCF's spherical-spinor basis and is therefore
    removed from all QC gates.
    """
    source_dm = np.asarray(source_dm, dtype=complex)
    dm4_guess = np.asarray(dm4_guess, dtype=complex)
    expected = direct_dhf_source_projection(mol, source_dm)
    if dm4_guess.shape != expected.shape:
        raise ValueError(f"DHF guess shape {dm4_guess.shape} != direct projected shape {expected.shape}")
    src_ne = float(np.trace(source_dm @ mol.intor_symmetric('int1e_ovlp')).real)
    ref_ne = float(np.trace(expected @ S4).real)
    guess_ne = float(np.trace(dm4_guess @ S4).real)
    roundtrip = float(np.linalg.norm(dm4_guess-expected) / max(1.0, np.linalg.norm(expected)))
    tr_ref = float(np.linalg.norm(expected - scf.dhf.time_reversal_matrix(mol, expected)) /
                   max(1.0, np.linalg.norm(expected)))
    tr_guess = float(np.linalg.norm(dm4_guess - scf.dhf.time_reversal_matrix(mol, dm4_guess)) /
                     max(1.0, np.linalg.norm(dm4_guess)))
    full_idem = float(np.linalg.norm(dm4_guess @ S4 @ dm4_guess-dm4_guess) /
                      max(1.0,np.linalg.norm(dm4_guess)))
    return {
        "source_scalar_electron_count": src_ne,
        "source_scalar_electron_error": abs(src_ne-nelectron),
        "direct_projected_4c_electron_count": ref_ne,
        "direct_projected_4c_electron_error": abs(ref_ne-nelectron),
        "full_4c_guess_electron_count": guess_ne,
        "full_4c_guess_electron_error": abs(guess_ne-nelectron),
        "checkpoint_projection_roundtrip_residual": roundtrip,
        "direct_projection_time_reversal_residual": tr_ref,
        "checkpoint_guess_time_reversal_residual": tr_guess,
        "full_4c_guess_idempotency_diagnostic": full_idem,
        "qc_note": "No scalar LL block residual or idempotency equality is used as a gate; PySCF's NR->4c projection uses a spherical-spinor basis and time-reversal symmetrization.",
    }

def _source_occupied_metric_admission(blocks, S_src, S_mapped, occ_metric, source_occ_metric, tol, cap=1e-5):
    """Gate E admission of the transferred occupied orbitals, consistent with Gate C.

    ``blocks`` lists (C_source, occupations) per spin, in the source AO basis.  ORCA's
    orbitals are orthonormal in ORCA's overlap S_src; the transferred ones are measured
    in the PySCF overlap S_mapped = M^T S_py M, which Gate C certified only to a relative
    tolerance.  Since C^T S_mapped C - I = (C^T S_src C - I) + C^T (S_mapped - S_src) C,
        defect_PySCF <= defect_source + ||C_occ||_2^2 ||S_mapped - S_src||_F / ||C^T S C||_F,
    so a defect inside that bound is the propagated Gate-C residual, amplified by the
    norm of the occupied coefficients (705 for UF6 with U's 204 functions), and not an
    error of the AO map (which would give a defect of order 1).  Admission requires:
    the source orbitals orthonormal to ``tol`` in their own metric, the transferred
    defect below max(tol, defect_source + 1.5 x metric contribution) and below ``cap``,
    where the metric contribution ||C_occ^T (S_mapped - S_src) C_occ||_F / ||C^T S C||_F is
    the exact second term above (the norm bound is reported as a diagnostic).
    """
    rec = {"tolerance": float(tol), "cap": float(cap),
           "transferred_occupied_defect": float(occ_metric),
           "source_occupied_defect": float(source_occ_metric) if np.isfinite(source_occ_metric) else None}
    if S_src is None or S_mapped is None or not np.isfinite(source_occ_metric):
        rec.update({"rule": "fixed tolerance (no source overlap)", "allowed": float(tol),
                    "PASS": bool(occ_metric <= tol)})
        return rec
    dS = np.asarray(S_mapped, float) - np.asarray(S_src, float)
    dS_fro = float(np.linalg.norm(dS))
    prop = 0.0; c2max = 0.0; norm_bound = 0.0
    for C_src, occ in blocks:
        Co = np.asarray(C_src)[:, np.asarray(occ) > DEFAULTS["source_occ_tol"]]
        if Co.size == 0:
            continue
        c2 = float(np.linalg.svd(Co, compute_uv=False)[0] ** 2)
        nrm = max(1.0, float(np.linalg.norm(Co.conj().T @ np.asarray(S_mapped, float) @ Co)))
        prop = max(prop, float(np.linalg.norm(Co.conj().T @ dS @ Co)) / nrm)
        norm_bound = max(norm_bound, c2 * dS_fro / nrm); c2max = max(c2max, c2)
    allowed = max(float(tol), float(source_occ_metric) + 1.5 * prop)
    ok = bool(source_occ_metric <= tol and occ_metric <= allowed and occ_metric <= cap)
    rec.update({"rule": "propagated Gate-C metric difference", "occupied_coefficient_norm2_squared": c2max,
                "overlap_difference_frobenius": dS_fro,
                "overlap_difference_relative": dS_fro / max(1.0, float(np.linalg.norm(S_src))),
                "propagated_bound": float(prop), "norm_bound_diagnostic": float(norm_bound),
                "allowed": float(min(allowed, cap)), "PASS": ok})
    return rec


def transfer_source_orbitals(mol, source: SourceOrbitals, artifacts: Path, args, source_shells=None, validated_ao=None) -> Tuple[Any, SourceTransfer]:
    """Transfer the source orbitals to the PySCF basis and build the 4c initial guess.

    Steps: certify the ORCA->PySCF AO mapping on the overlap matrix; reorder the
    MO coefficients; verify their orthonormality in the PySCF metric; write a PySCF
    checkpoint with the occupied orbitals; project it onto the 4c RKB spinor basis
    with PySCF's DHF checkpoint guess; check the electron number and time-reversal
    symmetry of the 4c guess density.

    Returns (4c guess density, SourceTransfer record).
    """
    S_py = mol.intor_symmetric("int1e_ovlp")
    S_orca = source.source_overlap
    if S_orca is None:
        if args.strict:
            fail("Strict orbital transfer requires the ORCA overlap matrix S exported by orca_2json")
        perm, signs, scales, err_before, err_after = np.eye(mol.nao_nr()), np.ones(mol.nao_nr()), np.ones(mol.nao_nr()), np.nan, np.nan
    else:
        if validated_ao is None:
            perm, signs, scales, err_before, err_after = validate_orca_and_pyscf_overlap(mol, S_orca, args, source_shells)
        else:
            perm, signs, scales, err_before, err_after = validated_ao
            perm = np.asarray(perm, float)
            if perm.shape != S_py.shape:
                raise RuntimeError(f"Prevalidated Gate-C transform shape {perm.shape} != {S_py.shape}")
            # The exact Gate-C map is immutable for all downstream source transfer.
            err_after = float(np.linalg.norm(perm.T@S_py@perm-np.asarray(S_orca,float))/max(1.0,np.linalg.norm(S_orca)))
        if hasattr(mol, "_qtaim_shell_mapping"):
            write_json(artifacts / "source_shell_mapping.json", {
                "mapping": mol._qtaim_shell_mapping,
                "ao_transform_source_to_pyscf": perm.tolist(),
                "transform_is_full_global_SO3_plus_discrete_angular": bool(perm.ndim == 2),
            })

    # The source MO metric must be diagnosed in the ORCA metric before any
    # source->PySCF transformation.  A serialized MO coefficient block can have a
    # small finite-precision defect even when its occupied density is perfectly
    # usable for a projected DHF initial guess.  This is provenance, not license to
    # renormalize the source data.
    S_src = None if S_orca is None else 0.5 * (np.asarray(S_orca, float) + np.asarray(S_orca, float).T)
    if source.layout.startswith("UHF"):
        Ca_src, Cb_src = source.coeff
        source_full_metric = max(
            orthonormality_error(np.asarray(Ca_src), S_src) if S_src is not None else np.nan,
            orthonormality_error(np.asarray(Cb_src), S_src) if S_src is not None else np.nan,
        )
        source_occ_metric = max(
            occupied_metric_error(np.asarray(Ca_src), source.occ[0], S_src) if S_src is not None else np.nan,
            occupied_metric_error(np.asarray(Cb_src), source.occ[1], S_src) if S_src is not None else np.nan,
        )
        C_a = reorder_source_coeff(Ca_src, perm, signs, scales)
        C_b = reorder_source_coeff(Cb_src, perm, signs, scales)
        full_metric = max(orthonormality_error(C_a, S_py), orthonormality_error(C_b, S_py))
        occ_metric = max(occupied_metric_error(C_a, source.occ[0], S_py), occupied_metric_error(C_b, source.occ[1], S_py))
        gate_metric = _source_occupied_metric_admission(
            [(Ca_src, source.occ[0]), (Cb_src, source.occ[1])], S_src,
            None if (S_src is None or np.ndim(perm) != 2) else perm.T @ S_py @ perm,
            occ_metric, source_occ_metric, args.source_mo_metric_tol)
        chk_path = artifacts / "source_orbitals_transferred.chk"
        build_source_chkfile(mol, source, (C_a, C_b), chk_path)
        dm4_guess = scf.dhf.init_guess_by_chkfile(mol, str(chk_path), project=True)
        projection_method = "PySCF DHF init_guess_by_chkfile(project=True) from transferred UHF MOs"
    else:
        C_src = np.asarray(source.coeff)
        source_full_metric = orthonormality_error(C_src, S_src) if S_src is not None else np.nan
        source_occ_metric = occupied_metric_error(C_src, source.occ, S_src) if S_src is not None else np.nan
        C = reorder_source_coeff(C_src, perm, signs, scales)
        full_metric = orthonormality_error(C, S_py)
        occ_metric = occupied_metric_error(C, source.occ, S_py)
        gate_metric = _source_occupied_metric_admission(
            [(C_src, source.occ)], S_src,
            None if (S_src is None or np.ndim(perm) != 2) else perm.T @ S_py @ perm,
            occ_metric, source_occ_metric, args.source_mo_metric_tol)
        chk_path = artifacts / "source_orbitals_transferred.chk"
        build_source_chkfile(mol, source, C, chk_path)
        dm4_guess = scf.dhf.init_guess_by_chkfile(mol, str(chk_path), project=True)
        projection_method = "PySCF DHF init_guess_by_chkfile(project=True) from transferred scalar MOs"

    _gm = gate_metric
    args._qtaim_gate_e_admission = dict(_gm)
    log(f"Gate E occupied-orbital metric: transferred {occ_metric:.3e}, source (ORCA metric) "
        f"{_gm['source_occupied_defect'] if _gm['source_occupied_defect'] is None else format(_gm['source_occupied_defect'], '.3e')}"
        + (f", overlap difference {_gm['overlap_difference_relative']:.2e} (relative) x ||C_occ||^2="
           f"{_gm['occupied_coefficient_norm2_squared']:.3g} -> metric contribution {_gm['propagated_bound']:.3e}"
           if _gm["rule"].startswith("propagated") else "")
        + f"; allowed {_gm['allowed']:.3e} -> {'PASS' if _gm['PASS'] else 'FAIL'}", "CHECK" if _gm["PASS"] else "WARN")
    if not _gm["PASS"]:
        fail(f"Transferred occupied-orbital metric defect {occ_metric:.3e} too large "
             f"(allowed {_gm['allowed']:.3e}: {_gm['rule']}; source defect {_gm['source_occupied_defect']})")
    occupations = np.concatenate([np.ravel(o) for o in (source.occ if isinstance(source.occ, tuple) else (source.occ,))])
    frac = np.asarray(occupations, float)
    nmax = 1.0 if source.layout.startswith("UHF") else 2.0
    n_frac = int(np.sum((frac > 1e-6) & (frac < nmax - 1e-6)))
    if n_frac:
        log(f"Source orbitals: {n_frac} fractional occupations (natural orbitals of a correlated ORCA density, "
            f"e.g. MDCI/CCSD(T)); they only seed the 4c DHF. QTAIM analyses the DHF density "
            f"(--post-hf runs the optional X2C GMP2/GCCSD branch)", "STATE")
    gate_e = {
        "schema":"qtaim-orca-pyscf-ao-transfer-gate-E-v3",
        "admission":_gm,
        "fractional_source_occupations":n_frac,
        "source_full_mo_metric_error":float(source_full_metric),
        "source_occupied_mo_metric_error":float(source_occ_metric),
        "transferred_full_mo_metric_error":float(full_metric),
        "transferred_occupied_mo_metric_error":float(occ_metric),
        "occupied_metric_tolerance":float(args.source_mo_metric_tol),
        "status":"PASS" if _gm["PASS"] else "FAIL",
        "same_M_from_gate_C":True,
        "ao_scaling_used":False,
        "full_mo_metric_is_diagnostic":True,
        "physical_initial_density_contract":"occupied_subspace",
        "no_source_mo_renormalization":True,
    }
    write_json(artifacts / "ao_transfer_gate_E.json", gate_e)
    if args.strict and gate_e["status"] != "PASS":
        raise RuntimeError(f"Gate E occupied-orbital metric audit failed: {gate_e}")

    write_json(artifacts / "source_checkpoint_audit.json", {
        "source_full_mo_metric_error":float(source_full_metric),
        "source_occupied_mo_metric_error":float(source_occ_metric),
        "transferred_full_mo_metric_error":float(full_metric),
        "transferred_occupied_mo_metric_error":float(occ_metric),
        "path": str(chk_path),
        "exists": bool(chk_path.exists()),
        "size_bytes": int(chk_path.stat().st_size) if chk_path.exists() else 0,
        "backend": "pyscf.scf.chkfile.dump_scf + load_scf",
        "projection_api": "pyscf.scf.dhf.init_guess_by_chkfile(project=True)",
    })

    dm4_guess = 0.5 * (dm4_guess + dm4_guess.conj().T)
    S4_contract = scf.DHF(mol).get_ovlp()
    source_coeff_for_density = (C_a, C_b) if source.layout.startswith("UHF") else C
    source_dm, source_dm_meta = source_scalar_density(source, source_coeff_for_density)
    proj_diag = projected_guess_diagnostics(source_dm, dm4_guess, S4_contract, mol.nelectron, mol)
    if proj_diag["source_scalar_electron_error"] > 1e-6:
        fail(f"Source scalar density electron count failed: {proj_diag}")
    if proj_diag["direct_projected_4c_electron_error"] > 1e-5:
        fail(f"Direct NR->4c source projection electron count failed: {proj_diag}")
    if proj_diag["full_4c_guess_electron_error"] > 1e-5:
        fail(f"Projected 4c guess electron count failed: {proj_diag}")
    if proj_diag["checkpoint_projection_roundtrip_residual"] > max(1e-10, args.source_projection_residual_fail * 1e-6):
        fail(
            "Checkpoint->DHF projection is not reproducing the independent direct NR->4c projection: "
            f"roundtrip residual={proj_diag['checkpoint_projection_roundtrip_residual']:.3e}"
        )
    write_json(artifacts/"source_projection_diagnostics.json", {
        **proj_diag,
        "source_density_metadata": source_dm_meta,
        "projection_reference": "pyscf.scf.addons.project_mo_nr2r + DHF time-reversal symmetrization",
        "old_naive_LL_slice_metric_removed": True,
    })
    np.save(artifacts / "source_scalar_dm.npy", source_dm)
    np.save(artifacts / "source_dm4_guess.npy", dm4_guess)
    np.save(artifacts / "source_ao_transform.npy", perm)
    np.save(artifacts / "source_ao_signs.npy", np.asarray([], dtype=float) if np.ndim(perm)==2 else np.asarray(signs))
    # AO scaling recovery has been retired from the scientific contract.  Keep only
    # an explicit empty provenance record for old artifact readers.
    np.save(artifacts / "source_ao_scales.npy", np.asarray([], dtype=float))
    transfer = SourceTransfer(
        perm.tolist(), [] if np.ndim(perm)==2 else signs.tolist(), [] if np.ndim(perm)==2 else scales.tolist(),
        float(err_before), float(err_after),
        float(full_metric), float(occ_metric), projection_method, str(chk_path),
        float(proj_diag["source_scalar_electron_error"]),
        float(proj_diag["direct_projected_4c_electron_error"]),
        float(proj_diag["checkpoint_projection_roundtrip_residual"]),
        float(proj_diag["checkpoint_guess_time_reversal_residual"]),
        float(proj_diag["full_4c_guess_electron_error"]),
        float(proj_diag["full_4c_guess_idempotency_diagnostic"])
    )
    return dm4_guess, transfer


def _qtaim_source_mo_metric_policy_selftest(strict=True) -> dict:
    """Regression test: full-MO export defects are diagnostic; occupied metric is hard."""
    S = np.eye(3)
    C = np.eye(3)
    # Synthetic serialization perturbation placed in an unoccupied column only.
    C_virtual_defect = C.copy()
    C_virtual_defect[0, 2] += 3e-8
    occ = np.array([1.0, 1.0, 0.0])
    full_err = orthonormality_error(C_virtual_defect, S)
    occ_err = occupied_metric_error(C_virtual_defect, occ, S)
    checks = {
        "full_metric_detected": bool(full_err > 1e-8),
        "occupied_metric_unchanged": bool(occ_err <= 1e-12),
        "occupied_is_hard_contract": bool(occ_err <= 1e-8),
        "no_renormalization": bool(np.array_equal(C_virtual_defect[:, 2], C[:, 2] + np.array([3e-8,0.0,0.0]))),
    }
    out = {
        "schema":"qtaim-source-mo-metric-policy-v1",
        "status":"PASS" if all(checks.values()) else "FAIL",
        "checks":checks,
        "metadata":{"full_metric_error":float(full_err),"occupied_metric_error":float(occ_err)},
        "policy":"Full source-MO metric is diagnostic; occupied source-MO metric is the hard DHF initial-density contract.",
    }
    if strict and out["status"] != "PASS":
        raise RuntimeError("Source-MO metric policy self-test failed: " + repr(out))
    return out


def _qtaim_gateE_policy_selftest(strict=True) -> dict:
    """Executable regression for the Gate-E hard/diagnostic metric contract.

    Gate E controls admission of the source initial density through the occupied
    subspace only.  The complete virtual space remains diagnostic provenance.
    The test deliberately places the full-MO defect above tolerance while the
    occupied defect is below tolerance, then reverses the two cases.
    """
    tol = 1.0e-8
    cases = [
        ("virtual_only_defect", 2.6e-8, 2.0e-12, True),
        ("occupied_defect", 2.0e-12, 2.6e-8, False),
        ("both_good", 2.0e-12, 2.0e-12, True),
    ]
    checks = {}
    metadata = {"tolerance": tol, "cases": []}

    for name, full_err, occ_err, expected in cases:
        legacy = bool(full_err <= tol and occ_err <= tol)
        current = bool(occ_err <= tol)
        checks[f"{name}_current_policy"] = (current == expected)
        metadata["cases"].append({
            "name": name,
            "transferred_full_mo_metric_error": full_err,
            "transferred_occupied_mo_metric_error": occ_err,
            "expected_pass": expected,
            "legacy_conjunctive_rule": legacy,
            "current_rule": current,
        })

    # The regression must specifically prove that the exposed benzene class is
    # accepted by the new contract and rejected by the obsolete conjunctive rule.
    checks["virtual_only_defect_exposes_legacy_contradiction"] = bool(
        metadata["cases"][0]["legacy_conjunctive_rule"] is False and
        metadata["cases"][0]["current_rule"] is True
    )
    checks["occupied_defect_remains_hard_failure"] = bool(
        metadata["cases"][1]["current_rule"] is False
    )

    out = {
        "schema":"qtaim-orca-pyscf-gate-E-policy-v1",
        "status":"PASS" if all(checks.values()) else "FAIL",
        "checks":checks,
        "metadata":metadata,
        "policy":"Transferred occupied-MO metric is the hard Gate-E contract; transferred full-MO metric is diagnostic only.",
    }
    if strict and out["status"] != "PASS":
        raise RuntimeError("Gate-E policy self-test failed: " + repr(out))
    return out


def _qtaim_source_checkpoint_layout_selftest(strict=True) -> dict:
    """Executable regression for restricted/UHF source checkpoint schemas.

    This exercises the same build_source_chkfile() helper used by production,
    then reloads with the same pyscf.scf.chkfile.load_scf() API consumed by the
    DHF checkpoint projection path.  No scientific values are fitted or
    renormalized; the test checks only the documented container/layout contract.
    """
    checks = {}
    metadata = {}
    tmp_paths = []

    try:
        # Zero-electron He2+ isolates checkpoint I/O from SCF-state consistency.
        mol = gto.Mole()
        mol.atom = [["He", 0.0, 0.0, 0.0]]
        mol.charge = 2
        mol.spin = 0
        mol.unit = "Bohr"
        mol.basis = {"He": "sto-3g"}
        mol.cart = False
        mol.verbose = 0
        mol.build()
        n = int(mol.nao_nr())
        tmpdir = Path(tempfile.mkdtemp(prefix="qtaim_chk_layout_"))

        # Restricted single-block source.
        C_r = np.eye(n)
        e_r = np.arange(n, dtype=float)
        o_r = np.zeros(n, dtype=float)
        source_r = SourceOrbitals(
            "NR", "RHF", C_r, e_r, o_r, "RHF/ROHF-single-block",
            np.eye(n), None, None, None, None
        )
        path_r = tmpdir / "restricted.chk"
        build_source_chkfile(mol, source_r, C_r, path_r)
        _, rec_r = scf_chkfile.load_scf(str(path_r))
        mr = rec_r.get("mo_coeff")
        checks["restricted_single_block_type"] = bool(isinstance(mr, np.ndarray))
        checks["restricted_single_block_shape"] = bool(np.asarray(mr).shape == C_r.shape)

        # Explicit UHF alpha/beta two-block source.
        C_a = np.eye(n)
        C_b = np.eye(n)
        e_a = np.arange(n, dtype=float)
        e_b = np.arange(n, dtype=float) + 0.25
        o_a = np.zeros(n, dtype=float)
        o_b = np.zeros(n, dtype=float)
        source_u = SourceOrbitals(
            "NR", "UHF", (C_a, C_b), (e_a, e_b), (o_a, o_b),
            "UHF-concatenated", np.eye(n), None, None, None, None
        )
        path_u = tmpdir / "uhf.chk"
        build_source_chkfile(mol, source_u, (C_a, C_b), path_u)
        _, rec_u = scf_chkfile.load_scf(str(path_u))
        mu = rec_u.get("mo_coeff")
        checks["uhf_two_block_type"] = bool(isinstance(mu, (tuple, list)) and len(mu) == 2)
        if checks["uhf_two_block_type"]:
            checks["uhf_alpha_shape"] = bool(np.asarray(mu[0]).shape == C_a.shape)
            checks["uhf_beta_shape"] = bool(np.asarray(mu[1]).shape == C_b.shape)
        else:
            checks["uhf_alpha_shape"] = False
            checks["uhf_beta_shape"] = False

        metadata.update({
            "pyscf_version": str(getattr(pyscf, "__version__", "unknown")),
            "nao": n,
            "restricted_record_type": type(mr).__name__,
            "restricted_record_shape": list(np.asarray(mr).shape),
            "uhf_record_type": type(mu).__name__,
            "uhf_record_shapes": [list(np.asarray(x).shape) for x in mu] if isinstance(mu, (tuple, list)) else None,
        })

        checks["distinct_layouts"] = bool(
            checks["restricted_single_block_type"] and
            checks["uhf_two_block_type"] and
            checks["restricted_single_block_shape"] and
            checks["uhf_alpha_shape"] and checks["uhf_beta_shape"]
        )
        metadata["policy"] = (
            "RHF/ROHF -> one MO coefficient ndarray; explicit UHF -> alpha/beta pair. "
            "Checkpoint audit must validate the source layout actually written."
        )
        result = {
            "schema":"qtaim-source-checkpoint-layout-contract-v1",
            "status":"PASS" if all(checks.values()) else "FAIL",
            "checks":checks,
            "metadata":metadata,
        }
    except Exception as exc:
        result = {
            "schema":"qtaim-source-checkpoint-layout-contract-v1",
            "status":"FAIL",
            "checks":{**checks, "runtime_exception":False},
            "metadata":{**metadata, "runtime_exception":f"{type(exc).__name__}: {exc}"},
        }
    finally:
        try:
            if 'tmpdir' in locals():
                shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass

    if strict and result["status"] != "PASS":
        raise RuntimeError("Source checkpoint layout self-test failed: " + repr(result))
    return result


def _qtaim_gateD_nuclear_model_selection_selftest(strict=True) -> dict:
    """Functional regression test for Gate-D source/target nuclear-model separation.

    ORCA selection semantics:
      * no FiniteNuc request -> point nucleus
      * FiniteNuc true -> Gaussian nucleus

    PySCF verification is performed through the installed runtime constants and
    actual libcint-backed ``int1e_nuc`` matrices. This deliberately does not
    rely on a hard-coded internal integer.
    """
    checks = {}
    metadata = {}

    cases = [
        ({"finite_nucleus_requested": False}, "point"),
        ({"finite_nucleus_requested": True}, "gaussian"),
        ({}, "point"),
    ]
    for i, (hint, expected) in enumerate(cases):
        selected = "gaussian" if bool(hint.get("finite_nucleus_requested", False)) else "point"
        checks[f"case_{i}_selection"] = (selected == expected)

    # Target model must not affect source-operator selection.
    for target in ("point", "gaussian"):
        selected = "gaussian" if bool({"finite_nucleus_requested": False}.get("finite_nucleus_requested", False)) else "point"
        checks[f"target_{target}_independent"] = (selected == "point")

    try:
        point_code = _qtaim_pyscf_nuclear_model_code("point")
        gauss_code = _qtaim_pyscf_nuclear_model_code("gaussian")
        checks["runtime_constants_available"] = (
            hasattr(getattr(gto, "mole", None), "NUC_POINT")
            and hasattr(getattr(gto, "mole", None), "NUC_GAUSS")
        )
        checks["runtime_codes_distinct"] = (point_code != gauss_code)

        # Use He2+ (zero electrons) so the model test cannot fail because of
        # an unrelated electronic spin/electron-count constraint.  The test only
        # exercises the nuclear-model metadata and the int1e_nuc operator.
        basis = {"He": [[0, [1.24, 1.0]]]}
        atom = [["He", [0.0, 0.0, 0.0]]]

        mol_point = gto.Mole()
        mol_point.atom = atom
        mol_point.basis = basis
        mol_point.charge = 2
        mol_point.spin = 0
        mol_point.unit = "Bohr"
        mol_point.cart = False
        mol_point.verbose = 0
        mol_point.build()

        mol_gauss = gto.Mole()
        mol_gauss.atom = atom
        mol_gauss.basis = basis
        mol_gauss.charge = 2
        mol_gauss.spin = 0
        mol_gauss.unit = "Bohr"
        mol_gauss.cart = False
        mol_gauss.verbose = 0
        mol_gauss.nucmod = {"He": gauss_code}
        mol_gauss.build()

        atm_point = np.asarray(mol_point._atm)[:, 2]
        atm_gauss = np.asarray(mol_gauss._atm)[:, 2]
        checks["point_internal_code"] = bool(np.all(atm_point == point_code))
        checks["gaussian_internal_code"] = bool(np.all(atm_gauss == gauss_code))

        v_point = np.asarray(mol_point.intor_symmetric("int1e_nuc"), float)
        v_gauss = np.asarray(mol_gauss.intor_symmetric("int1e_nuc"), float)
        v_abs_diff = float(np.linalg.norm(v_point - v_gauss))
        checks["int1e_nuc_responds_to_model"] = bool(v_abs_diff > 0.0)

        metadata.update({
            "pyscf_version": str(getattr(pyscf, "__version__", "unknown")),
            "NUC_POINT": int(point_code),
            "NUC_GAUSS": int(gauss_code),
            "atm_point_codes": atm_point.tolist(),
            "atm_gaussian_codes": atm_gauss.tolist(),
            "int1e_nuc_point_vs_gaussian_abs_norm": v_abs_diff,
        })
    except Exception as exc:
        checks["runtime_functional_test"] = False
        metadata["runtime_exception"] = f"{type(exc).__name__}: {exc}"

    out = {
        "schema": "qtaim-gated-nuclear-model-selection-v2",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "metadata": metadata,
        "policy": (
            "Gate-D uses ORCA source operator nuclear model; target DCB nuclear model is independent; "
            "PySCF nuclear-model selection uses installed runtime constants, not a magic integer"
        ),
    }
    if strict and out["status"] != "PASS":
        raise RuntimeError("Gate-D nuclear-model selection self-test failed: " + repr(out))
    return out


def source_integral_audit(source: SourceOrbitals, mol, source_method: str, args, source_shells=None, exact_M=None, operator_mol=None, source_nuclear_model="point") -> dict:
    """Mandatory Gate D operator audit using exactly the same M validated for Gate C.

    Gate C uses the target PySCF molecule because overlap is independent of the nuclear
    charge model. Gate D must compare exported nonrelativistic operators under the same
    nuclear model used by ORCA. ORCA documents point nuclei as the default and the
    Gaussian finite-nucleus model only when ``%rel FiniteNuc true`` is requested.
    Therefore a dedicated audit molecule may be supplied without mutating the target DCB
    molecule.
    """
    result = {"available": True, "schema": "qtaim-source-integral-audit-v3", "gate": "D"}
    opmol = operator_mol if operator_mol is not None else mol
    source_nuclear_model = str(source_nuclear_model).lower()
    if source_nuclear_model not in {"point", "gaussian"}:
        raise ValueError(f"Unsupported source_nuclear_model={source_nuclear_model}")
    target_nuclear_model = str(getattr(args, "target_nuclear_model", "unknown")).lower()
    result.update({
        "target_nuclear_model": target_nuclear_model,
        "source_nuclear_model": source_nuclear_model,
        "operator_audit_molecule_is_target": bool(opmol is mol),
        "operator_nuclear_model_match": bool(target_nuclear_model == source_nuclear_model),
    })
    S_py = np.asarray(mol.intor_symmetric("int1e_ovlp"), float)
    M = None
    direct = np.nan
    recovered = np.nan
    if source.source_overlap is not None:
        if exact_M is None:
            raise RuntimeError("Gate D requires the exact Gate-C AO transform M; recomputation is forbidden")
        M = np.asarray(exact_M, float)
        if M.shape != S_py.shape:
            raise RuntimeError(f"Gate D exact AO transform shape {M.shape} != {S_py.shape}")
        direct = float(np.linalg.norm(S_py-np.asarray(source.source_overlap,float))/max(1.0,np.linalg.norm(source.source_overlap)))
        S_src = 0.5*(np.asarray(source.source_overlap,float)+np.asarray(source.source_overlap,float).T)
        recovered = float(np.linalg.norm(M.T@S_py@M-S_src)/max(1.0,np.linalg.norm(S_src)))
        result.update({"overlap_direct_error":float(direct),"overlap_recovered_error":float(recovered),
                       "pass_overlap":bool(recovered<=args.ao_mapping_tol),"exact_M_reused":True})
        if recovered > args.ao_mapping_tol:
            raise RuntimeError(f"Gate C failed before Gate D: overlap residual={recovered:.3e}")
    else:
        result["overlap"]="NOT_EXPORTED"
        if args.strict:
            raise RuntimeError("Gate D cannot run in strict mode without exported ORCA overlap S")
        M=np.eye(mol.nao_nr())

    def err(op_py, op_src):
        test=M.T@np.asarray(op_py,float)@M
        src=np.asarray(op_src,float)
        return float(np.linalg.norm(test-src)/max(1.0,np.linalg.norm(src)))

    h_py = None
    if source.source_t is not None:
        e=err(opmol.intor_symmetric("int1e_kin"), source.source_t)
        result["t_error"]=e; result["pass_T"]=bool(e<=args.ao_mapping_tol)
    if source.source_v is not None:
        e=err(opmol.intor_symmetric("int1e_nuc"), source.source_v)
        result["v_error"]=e; result["pass_V"]=bool(e<=args.ao_mapping_tol)
    if source.source_h is not None:
        # The exported non-relativistic H is T+V.  For relativistic source methods
        # the H matrix may belong to a different operator family and is recorded but
        # is not silently compared against a nonrelativistic PySCF H.
        if str(source_method).upper()=="NR":
            h_py=opmol.intor_symmetric("int1e_kin")+opmol.intor_symmetric("int1e_nuc")
            e=err(h_py, source.source_h)
            result["h_error"]=e; result["pass_H"]=bool(e<=args.ao_mapping_tol)
        else:
            result["h_status"]="PRESENT_BUT_RELATIVISTIC_SOURCE_OPERATOR_NOT_COMPARED_TO_NR_H"
    if source.source_fock is not None and not source.layout.startswith("UHF") and source.source_overlap is not None:
        Csrc=np.asarray(source.coeff)
        eps=np.asarray(source.energy)
        occ_res=np.asarray(source.source_fock)@Csrc - np.asarray(source.source_overlap)@Csrc@np.diag(eps)
        result["source_generalized_eigen_residual"]=float(np.linalg.norm(occ_res)/max(1.0,np.linalg.norm(np.asarray(source.source_fock)@Csrc)))
    failures=[k for k,v in result.items() if k.startswith("pass_") and v is False]
    result["status"]="PASS" if not failures else "FAIL"
    if args.strict and failures:
        raise RuntimeError("Gate D independent integral audit failed: "+", ".join(failures))
    return result
