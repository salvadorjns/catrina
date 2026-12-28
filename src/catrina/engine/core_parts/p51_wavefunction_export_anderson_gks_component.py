# CATRINA engine, part p51_wavefunction_export_anderson_gks_component: WAVEFUNCTION EXPORT (Anderson GKS-component convention, 4c positive-energy spinors)
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 78515-80054 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# =============================================================================
# WAVEFUNCTION EXPORT (Anderson GKS-component convention, 4c positive-energy spinors)
# =============================================================================
#
# J. S. M. Anderson's GKS-Molden convention writes every complex two-component spinor
# as four REAL scalar orbitals (Re alpha, Im alpha, Re beta, Im beta).  Each part p of
# spinor i, with AO norm w_ip = p^T S p, is written normalized (p / sqrt(w_ip)) with
# occupation n_i w_ip, so that
#     sum_p n_i w_ip |p(r)/sqrt(w_ip)|^2 = n_i (|psi_alpha|^2 + |psi_beta|^2)
# pointwise: any program that reads real orbitals with occupations (Molden, WFX)
# rebuilds the exact density, and the Alpha/Beta labels give the spin density m_z.
# Here the spinors are the occupied positive-energy 4c spinors of the DHF/DCB state that
# qtaim_soc partitions, psi = (L_alpha, L_beta, S_alpha, S_beta): eight real parts.  The
# small component S = (sigma.p) L-basis / (2c) is a combination of first derivatives of
# the scalar AOs; d/dx of a Gaussian of angular momentum l is a combination of Gaussians
# of l-1 and l+1 with the same exponents, so it is represented exactly in Cartesian
# shells (l-1, contraction d_p) and (l+1, contraction d_p alpha_p) on the same centre.

_WFX_PRIMITIVE_POWERS = [(0, 0, 0),
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1),
    (3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 0), (2, 0, 1), (0, 2, 1), (1, 2, 0), (1, 0, 2), (0, 1, 2), (1, 1, 1),
    (4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1), (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3),
    (2, 2, 0), (2, 0, 2), (0, 2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2),
    (0, 0, 5), (0, 1, 4), (0, 2, 3), (0, 3, 2), (0, 4, 1), (0, 5, 0), (1, 0, 4), (1, 1, 3), (1, 2, 2),
    (1, 3, 1), (1, 4, 0), (2, 0, 3), (2, 1, 2), (2, 2, 1), (2, 3, 0), (3, 0, 2), (3, 1, 1), (3, 2, 0),
    (4, 0, 1), (4, 1, 0), (5, 0, 0)]
# AIMAll WFN/WFX primitive types 1-56 (s ... h) in the order documented by AIMAll, as
# implemented in IOData 1.0 (iodata/formats/wfn.py: CONVENTIONS, PRIMITIVE_NAMES).
_WFX_TYPE_INDEX = {p: i + 1 for i, p in enumerate(_WFX_PRIMITIVE_POWERS)}


def _wfn_cart_powers(l):
    """PySCF Cartesian component order of an l shell."""
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _wfn_export_basis(mol):
    """Cartesian export basis and the exact maps of the scalar AOs and their gradients.

    For every shell (and contraction) of ``mol`` three Cartesian shells are placed on the
    same atom: l (the AO itself), l+1 and l-1 (its first derivatives).  Returns a dict
    with the export molecule ``emol`` (cart=True), its overlap ``S``, and real matrices
    ``L`` (nE x n, AO_j = sum_e L[e,j] E_e) and ``D`` (3 x nE x n, d_k AO_j =
    sum_e D[k,e,j] E_e), each obtained from the overlap equations of its own source shell.
    ``residual`` is the largest relative norm of what a block leaves unrepresented
    (zero up to round-off, since the representation is exact).
    """
    n = int(mol.nao_nr())
    ao_loc = mol.ao_loc_nr()
    labels = [f"{mol.atom_pure_symbol(a)}{a + 1}" for a in range(mol.natm)]
    per_atom = {a: [] for a in range(mol.natm)}
    blocks = []                       # (atom, ao0, nao, [(kind, l), ...]) in emol shell order per atom
    for ib in range(mol.nbas):
        l = int(mol.bas_angular(ib)); ia = int(mol.bas_atom(ib))
        ex = np.asarray(mol.bas_exp(ib), float)
        cs = np.asarray(mol._libcint_ctr_coeff(ib), float)
        for ic in range(cs.shape[1]):
            r = cs[:, ic]
            sh = [("L", l, ex, r / gto.gto_norm(l, ex)), ("D+", l + 1, ex, r * ex / gto.gto_norm(l + 1, ex))]
            if l >= 1:
                sh.append(("D-", l - 1, ex, r / gto.gto_norm(l - 1, ex)))
            per_atom[ia].append(sh)
            blocks.append((ia, int(ao_loc[ib]) + ic * (2 * l + 1), 2 * l + 1, [(k, le) for k, le, _, _ in sh]))
    basis = {labels[a]: [[int(le)] + [[float(e), float(c)] for e, c in zip(ex, co)]
                         for sh in per_atom[a] for _k, le, ex, co in sh] for a in range(mol.natm)}
    emol = gto.M(atom=[[labels[a], tuple(mol.atom_coord(a))] for a in range(mol.natm)], unit="Bohr",
                 basis=basis, cart=True, charge=int(mol.charge), spin=int(mol.spin), verbose=0)
    # PySCF may reorder the shells of an atom (by angular momentum); find every
    # constructed shell in emol by atom, l, exponents and contraction pattern.
    eloc = emol.ao_loc_nr()
    shell_rows = {}
    used = set()
    for a in range(mol.natm):
        cand = [ib for ib in range(emol.nbas) if int(emol.bas_atom(ib)) == a]
        for sh in per_atom[a]:
            for _k, le, ex, co in sh:
                hit = None
                for ib in cand:
                    if ib in used or int(emol.bas_angular(ib)) != le or emol.bas_nprim(ib) != len(ex):
                        continue
                    ee = np.asarray(emol.bas_exp(ib), float)
                    if not np.allclose(ee, ex, rtol=1e-13, atol=0.0):
                        continue
                    cc = np.asarray(emol._libcint_ctr_coeff(ib), float)[:, 0] / gto.gto_norm(le, ee)
                    ref = np.asarray(co, float)
                    k0 = int(np.argmax(np.abs(ref)))
                    if np.allclose(cc * (ref[k0] / cc[k0]), ref, rtol=1e-10, atol=1e-14 * float(np.max(np.abs(ref)))):
                        hit = ib; break
                if hit is None:
                    raise RuntimeError("export basis shell not found after construction")
                used.add(hit)
                shell_rows.setdefault(a, []).append(np.arange(eloc[hit], eloc[hit + 1]))
    S = emol.intor_symmetric("int1e_ovlp")
    molc = mol.copy(); molc.cart = True; molc.build(False, False)
    c2s = mol.cart2sph_coeff()
    B0 = gto.intor_cross("int1e_ovlp", emol, molc) @ c2s                  # <E|AO>
    B1 = -np.einsum("kej,js->kes", gto.intor_cross("int1e_ipovlp", emol, molc), c2s)   # <E|d_k AO>
    nE = int(emol.nao_nr())
    L = np.zeros((nE, n)); D = np.zeros((3, nE, n))
    S_ao = mol.intor_symmetric("int1e_ovlp")
    G_ao = mol.intor("int1e_ipovlpip").reshape(3, 3, n, n)            # <d_i AO|d_j AO>
    resid = 0.0
    cursor = {a: 0 for a in range(mol.natm)}
    for ia, ao0, na, kinds in blocks:
        rows = []
        for _ in kinds:
            rows.append(shell_rows[ia][cursor[ia]]); cursor[ia] += 1
        J = np.arange(ao0, ao0 + na)
        r0 = rows[0]; rd = np.concatenate(rows[1:])
        X = np.linalg.solve(S[np.ix_(r0, r0)], B0[np.ix_(r0, J)])
        L[np.ix_(r0, J)] = X
        nrm = np.diag(S_ao)[J]
        resid = max(resid, float(np.max(np.abs(nrm - np.einsum("ej,ej->j", B0[np.ix_(r0, J)], X)) / nrm)))
        Gd = S[np.ix_(rd, rd)]
        for k in range(3):
            Y = np.linalg.solve(Gd, B1[k][np.ix_(rd, J)])
            D[k][np.ix_(rd, J)] = Y
            nk = np.diag(G_ao[k, k])[J]
            resid = max(resid, float(np.max(np.abs(nk - np.einsum("ej,ej->j", B1[k][np.ix_(rd, J)], Y)) / nk)))
    return {"emol": emol, "S": S, "L": L, "D": D, "residual": resid, "nE": nE}


def _wfn_spinor_components(Csc, n, c):
    """Export-basis-independent component coefficients of 4c spinors.

    ``Csc`` (4n x m) holds spinors in the scalar layout [L_alpha, L_beta, S_alpha, S_beta]
    of PhysicalDensity4C: the small-component columns multiply the kinetically balanced
    functions -i/(2c) sigma.grad (chi alpha) and -i/(2c) sigma.grad (chi beta).  Returns the
    large components (n x m each) and the gradient coefficients of the small components:
    S_alpha = sum_j sum_k a[k][j] d_k chi_j, S_beta likewise with b.
    """
    fac = -1j / (2.0 * float(c))
    La, Lb = Csc[:n], Csc[n:2 * n]
    sa, sb = Csc[2 * n:3 * n], Csc[3 * n:4 * n]
    a = (fac * sb, -1j * fac * sb, fac * sa)          # S_alpha = fac (d_z chi sa + (d_x - i d_y) chi sb)
    b = (fac * sa, 1j * fac * sa, -fac * sb)          # S_beta  = fac ((d_x + i d_y) chi sa - d_z chi sb)
    return La, Lb, a, b


def _wfn_records(parts, occ, energies, S, norm_tol=1e-30):
    """Anderson records from complex component vectors in one real basis with overlap S.

    ``parts``: list of (spin, tag, complex array basis x m).  Every real and imaginary part
    of every spinor with norm w > norm_tol becomes a record (normalized coefficients,
    occupation n w, the spinor energy).  Records are ordered as in the Anderson script:
    all Alpha parts (spinor by spinor), then all Beta parts.
    """
    recs = {"Alpha": [], "Beta": []}
    m = len(occ)
    norms = {}
    for spin, tag, V in parts:
        for kind, R in (("Re", np.real(V)), ("Im", np.imag(V))):
            w = np.sum(R * (S @ R), axis=0)
            norms[f"{kind}{tag}"] = w
            for i in range(m):
                if w[i] > norm_tol:
                    recs[spin].append((i, f"{kind}{tag}", float(occ[i] * w[i]), float(energies[i]),
                                       R[:, i] / math.sqrt(w[i])))
    order = []
    for spin in ("Alpha", "Beta"):
        lst = sorted(recs[spin], key=lambda r: r[0])        # stable: keeps the part order per spinor
        order += [(spin,) + r for r in lst]
    return order, norms


def _wfn_write_molden_records(path, mol, records, title=""):
    """Molden file with the Anderson records of ``mol``'s basis (spherical or Cartesian).

    Coefficients are written for PySCF's normalized AOs; for a Cartesian basis they are
    scaled by sqrt(diag S) as PySCF's own Molden writer does, and occupations are written
    with 13 significant digits (the components of small parts are ~1e-6).
    """
    from pyscf.tools import molden as _molden
    scale = (np.sqrt(mol.intor("int1e_ovlp").diagonal()) if mol.cart else np.ones(mol.nao_nr()))
    aoidx = _molden.order_ao_index(mol)
    with open(path, "w", encoding="utf-8") as fh:
        _molden.header(mol, fh, ignore_h=False)
        fh.write("[MO]\n")
        for spin, i, tag, occ, ene, coef in records:
            v = coef * scale
            fh.write(f" Sym= {tag}{i + 1}\n Ene= {ene: .12E}\n Spin= {spin}\n Occup= {occ: .13E}\n")
            fh.write("".join(f" {k + 1:4d}  {v[j]: .14E}\n" for k, j in enumerate(aoidx)))


def _wfn_primitive_table(emol):
    """Unnormalized Cartesian primitives of every export AO: AO_e = sum P[e,q] prim_q.

    prim_q = (x-X)^a (y-Y)^b (z-Z)^c exp(-alpha r^2) on atom A; identical primitives of
    different AOs are merged.  The l-dependent factor of PySCF's Cartesian functions is
    fixed numerically against eval_gto on sample points.
    """
    keys = {}; centers = []; types = []; exps = []
    rows = []
    for ib in range(emol.nbas):
        l = int(emol.bas_angular(ib)); ia = int(emol.bas_atom(ib))
        if l > 5:
            raise NotImplementedError("WFX primitives are defined up to h (l=5)")
        ex = np.asarray(emol.bas_exp(ib), float); cc = np.asarray(emol._libcint_ctr_coeff(ib), float)
        for ic in range(cc.shape[1]):
            for pw in _wfn_cart_powers(l):
                terms = []
                for e, cval in zip(ex, cc[:, ic]):
                    k = (ia, pw, float(e))
                    if k not in keys:
                        keys[k] = len(centers); centers.append(ia + 1); types.append(_WFX_TYPE_INDEX[pw]); exps.append(float(e))
                    terms.append((keys[k], float(cval)))
                rows.append(terms)
    nE = int(emol.nao_nr())
    if len(rows) != nE:
        raise RuntimeError("primitive table does not cover the export basis")
    P = np.zeros((nE, len(centers)))
    for e, terms in enumerate(rows):
        for q, cval in terms:
            P[e, q] += cval
    # fix PySCF's Cartesian normalization factor per AO against eval_gto
    rng = np.random.default_rng(13)
    R = emol.atom_coords()
    X = np.vstack([R + rng.normal(scale=s, size=R.shape) for s in (1e-4, 1e-3, 1e-2, 0.05, 0.15, 0.4, 0.9)] * 3)
    ref = emol.eval_gto("GTOval_cart", X)
    prim = _wfn_eval_primitives(X, R, np.asarray(centers) - 1, np.asarray(types), np.asarray(exps))
    raw = prim @ P.T
    for e in range(nE):
        m = np.abs(raw[:, e]) > 1e-10 * max(1e-300, float(np.max(np.abs(raw[:, e]))))
        if not np.any(m):
            raise RuntimeError("export AO vanishes on every probe point")
        P[e] *= float(np.median(ref[m, e] / raw[m, e]))
    chk = prim @ P.T
    err = float(np.max(np.abs(chk - ref)) / max(1e-300, float(np.max(np.abs(ref)))))
    return {"centers": np.asarray(centers), "types": np.asarray(types), "exps": np.asarray(exps), "P": P,
            "ao_reproduction_error": err}


def _wfn_eval_primitives(X, R, centers0, types, exps):
    """Values of WFX primitives at points X (npts x nprim)."""
    pw = np.asarray([_WFX_PRIMITIVE_POWERS[t - 1] for t in types])
    d = X[:, None, :] - R[centers0][None, :, :]
    r2 = np.sum(d * d, axis=2)
    return (d[:, :, 0] ** pw[:, 0] * d[:, :, 1] ** pw[:, 1] * d[:, :, 2] ** pw[:, 2]) * np.exp(-exps[None, :] * r2)


def _wfn_write_wfx(path, mol, prim, records, energy, title):
    """AIMAll WFX file of the Anderson records (real orbitals over unnormalized primitives)."""
    nat = mol.natm; Rn = mol.atom_coords(); Z = [int(round(mol.atom_charge(i))) for i in range(nat)]
    occ = np.asarray([r[3] for r in records], float)
    nel = int(round(float(np.sum(occ))))
    na = int(round(float(sum(r[3] for r in records if r[0] == "Alpha"))))
    nb = nel - na
    C = np.asarray([r[5] for r in records], float) @ prim["P"]

    def blk(vals, per, f):
        vals = list(vals)
        return "\n".join(" ".join(f.format(v) for v in vals[i:i + per]) for i in range(0, len(vals), per))
    with open(path, "w", encoding="utf-8") as fh:
        def tag(t, body):
            fh.write(f"<{t}>\n{body}\n</{t}>\n")
        tag("Title", title)
        tag("Keywords", "GTO")
        tag("Number of Nuclei", str(nat))
        tag("Number of Occupied Molecular Orbitals", str(len(records)))
        tag("Number of Perturbations", "0")
        tag("Nuclear Names", "\n".join(f"{mol.atom_pure_symbol(i)}{i + 1}" for i in range(nat)))
        tag("Atomic Numbers", "\n".join(str(z) for z in Z))
        tag("Nuclear Charges", "\n".join(f"{float(mol.atom_charge(i)): .14E}" for i in range(nat)))
        tag("Nuclear Cartesian Coordinates", "\n".join(" ".join(f"{x: .14E}" for x in r) for r in Rn))
        tag("Net Charge", str(int(sum(Z) - nel)))
        tag("Number of Electrons", str(nel))
        tag("Number of Alpha Electrons", str(na))
        tag("Number of Beta Electrons", str(nb))
        tag("Electronic Spin Multiplicity", str(int(mol.spin) + 1))
        tag("Number of Core Electrons", "0")
        tag("Number of Primitives", str(len(prim["centers"])))
        tag("Primitive Centers", blk(prim["centers"], 10, "{:d}"))
        tag("Primitive Types", blk(prim["types"], 10, "{:d}"))
        tag("Primitive Exponents", blk(prim["exps"], 5, "{: .14E}"))
        tag("Molecular Orbital Occupation Numbers", "\n".join(f"{o: .14E}" for o in occ))
        tag("Molecular Orbital Energies", "\n".join(f"{r[4]: .14E}" for r in records))
        tag("Molecular Orbital Spin Types", "\n".join(r[0] for r in records))
        fh.write("<Molecular Orbital Primitive Coefficients>\n")
        for i in range(len(records)):
            fh.write(f"<MO Number>\n{i + 1}\n</MO Number>\n{blk(C[i], 5, '{: .14E}')}\n")
        fh.write("</Molecular Orbital Primitive Coefficients>\n")
        tag("Energy", f"{float(energy): .14E}")
        # the 4c state has no nonrelativistic virial ratio; 2 keeps AIMAll's atomic
        # energies proportional to the (nonrelativistic) kinetic energies of the basins
        tag("Virial Ratio (-V/T)", f"{2.0: .14E}")
    return {"electrons": nel, "alpha": na, "beta": nb, "primitives": int(len(prim["centers"]))}


def _wfn_wfx_density(path, X):
    """Density of a WFX file at points X (independent re-reading for the audit)."""
    s = Path(path).read_text(encoding="utf-8")

    def sec(t):
        i = s.index(f"<{t}>") + len(t) + 2; j = s.index(f"</{t}>")
        return s[i:j].split()
    R = np.asarray(list(map(float, sec("Nuclear Cartesian Coordinates"))), float).reshape(-1, 3)
    cen = np.asarray(list(map(int, sec("Primitive Centers")))) - 1
    typ = np.asarray(list(map(int, sec("Primitive Types"))))
    ex = np.asarray(list(map(float, sec("Primitive Exponents"))))
    occ = np.asarray(list(map(float, sec("Molecular Orbital Occupation Numbers"))))
    body = s[s.index("<Molecular Orbital Primitive Coefficients>"):s.index("</Molecular Orbital Primitive Coefficients>")]
    chunks = body.split("</MO Number>")[1:]
    C = np.asarray([list(map(float, ch.split("<MO Number>")[0].split())) for ch in chunks], float)
    phi = _wfn_eval_primitives(np.asarray(X, float), R, cen, typ, ex) @ C.T
    return np.einsum("m,pm->p", occ, phi ** 2)


def _qtaim_wavefunction_spinors(mol, dhf, rep, args):
    """Occupied 4c spinors in the scalar layout [L_a, L_b, S_a, S_b], occupations, energies.

    Canonical DHF spinors (with orbital energies) are used when their density equals the
    QTAIM density rep.dm4; otherwise the natural spinors of rep.dm4 (energies 0).
    """
    D4 = np.asarray(rep.dm4, complex)
    scale = max(1e-300, float(np.max(np.abs(D4))))
    try:
        C = np.asarray(dhf.mo_coeff, complex); occ = np.asarray(dhf.mo_occ, float).ravel()
        e = np.asarray(dhf.mo_energy, float).ravel()
        ca, cb = mol.sph2spinor_coeff()
        Tl = np.vstack([ca, cb]); n2c = Tl.shape[1]
        if C.shape[0] != 2 * n2c or occ.size != C.shape[1]:
            raise ValueError("DHF spinor layout")
        sel = occ > 1e-12
        Csc = np.vstack([Tl @ C[:n2c, sel], Tl @ C[n2c:, sel]])
        Dc = (Csc * occ[sel]) @ Csc.conj().T
        dev = float(np.max(np.abs(Dc - D4))) / scale
        if dev <= 1e-7:
            return Csc, occ[sel], e[sel], {"source": "canonical occupied DHF spinors", "density_deviation": dev}
        why = f"canonical DHF density differs from the QTAIM density by {dev:.2e} (relative)"
    except Exception as exc:
        why = f"{type(exc).__name__}: {exc}"
    S4 = np.asarray(rep.overlap4, complex)
    w, V = np.linalg.eigh(S4)
    Sh = (V * np.sqrt(w)) @ V.conj().T; Smh = (V / np.sqrt(w)) @ V.conj().T
    nocc, W = np.linalg.eigh(Sh @ D4 @ Sh)
    keep = np.abs(nocc) > 1e-10          # correlated (response) densities may have slightly negative occupations
    order = np.argsort(-nocc[keep])
    Csc = (Smh @ W[:, keep])[:, order]
    return Csc, nocc[keep][order], np.zeros(int(keep.sum())), {
        "source": "natural spinors of the QTAIM density (no orbital energies)", "reason": why}


def _qtaim_export_wavefunction(mol, dhf, rep, field, args, out_dir, title=""):
    """Write the wavefunction folder (Anderson GKS-component convention).

    Files: <base>_4c.wfx (complete positive-energy 4c density; AIMAll, Multiwfn),
    <base>_4c.molden (the same, when the basis stops at f), <base>_large.molden (the large
    components in the original spherical basis: the two-component layout of the
    Anderson script), <base>_monorm.txt (norms of the parts), <base>_overlap.txt (AO
    overlap), <base>_spinors.npz (exact complex spinors) and wavefunction_manifest.json.
    Every file that carries the complete density is checked pointwise against the
    QTAIM density field.
    """
    t0 = time.perf_counter()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    base = Path(str(getattr(args, "input", "") or "molecule")).stem
    n = int(mol.nao_nr()); c = float(getattr(field, "c", lib.param.LIGHT_SPEED))
    Csc, occ, ene, src = _qtaim_wavefunction_spinors(mol, dhf, rep, args)
    m = Csc.shape[1]
    key = _qtaim_array_sha256(np.ascontiguousarray(np.asarray(rep.dm4, complex)))
    man_path = out / "wavefunction_manifest.json"
    if man_path.exists():
        try:
            old = json.loads(man_path.read_text(encoding="utf-8"))
            if old.get("density_sha256") == key and all((out / f).exists() for f in old.get("files", [])):
                log(f"Wavefunction folder up to date: {out}", "CACHE")
                return old
        except Exception:
            pass
    La, Lb, a, b = _wfn_spinor_components(Csc, n, c)
    S_ao = mol.intor_symmetric("int1e_ovlp")
    # (1) large components in the original basis: Anderson's two-component layout
    large_recs, large_norms = _wfn_records([("Alpha", "LargeAlpha", La), ("Beta", "LargeBeta", Lb)], occ, ene, S_ao)
    files = []
    f_large = out / f"{base}_large.molden"
    try:
        _wfn_write_molden_records(f_large, mol, large_recs)
        files.append(f_large.name)
    except Exception as exc:          # Molden defines spherical shells up to g
        log(f"Large-component Molden file not written: {type(exc).__name__}: {exc}", "WARN")
    # (2) complete 4c spinors in the Cartesian export basis
    xb = _wfn_export_basis(mol)
    E_L = xb["L"]; E_D = xb["D"]
    to_E = lambda V: E_L @ V
    toS = lambda g: E_D[0] @ g[0] + E_D[1] @ g[1] + E_D[2] @ g[2]
    parts = [("Alpha", "LargeAlpha", to_E(La)), ("Alpha", "SmallAlpha", toS(a)),
             ("Beta", "LargeBeta", to_E(Lb)), ("Beta", "SmallBeta", toS(b))]
    recs, norms = _wfn_records(parts, occ, ene, xb["S"])
    # pointwise audit against the QTAIM density
    rng = np.random.default_rng(int(getattr(args, "x2c_density_audit_seed", 1103)) + 4)
    Rn = np.asarray(mol.atom_coords(), float)
    pts = np.vstack([Rn + rng.normal(scale=s, size=Rn.shape) for s in (0.01, 0.05, 0.2, 0.6, 1.5)] * 4)
    rho_ref = np.asarray(_qtaim_eval_scalar(field, pts), float).ravel()
    ao_E = xb["emol"].eval_gto("GTOval_cart", pts)
    Cr = np.asarray([r[5] for r in recs], float).T
    oc = np.asarray([r[3] for r in recs], float)
    rho_exp = np.einsum("m,pm->p", oc, (ao_E @ Cr) ** 2)
    big = rho_ref > 1e-8
    rel_err = float(np.max(np.abs(rho_exp - rho_ref)[big] / rho_ref[big])) if np.any(big) else 0.0
    audit = {"points": int(len(pts)), "max_relative_error": rel_err,
             "basis_representation_residual": float(xb["residual"]), "PASS": bool(rel_err <= 1e-8)}
    if not audit["PASS"]:
        raise RuntimeError(f"wavefunction export does not reproduce the QTAIM density: {audit}")
    lmax_e = int(max(xb["emol"].bas_angular(i) for i in range(xb["emol"].nbas)))
    wfx_meta = None
    if lmax_e <= 5:
        prim = _wfn_primitive_table(xb["emol"])
        f_wfx = out / f"{base}_4c.wfx"
        energy = float(getattr(dhf, "e_tot", 0.0) or 0.0)
        wfx_meta = _wfn_write_wfx(f_wfx, mol, prim, recs, energy,
                                  title or f"{base}: positive-energy 4c spinors (Anderson GKS components), {PROGRAM_NAME} {PROGRAM_VERSION} (engine {SCRIPT_VERSION})")
        rho_wfx = _wfn_wfx_density(f_wfx, pts[:200])
        wfx_err = float(np.max(np.abs(rho_wfx - rho_ref[:200])[big[:200]] / rho_ref[:200][big[:200]]))
        wfx_meta.update({"reread_max_relative_error": wfx_err, "ao_reproduction_error": prim["ao_reproduction_error"]})
        if wfx_err > 1e-8:
            raise RuntimeError(f"WFX file does not reproduce the QTAIM density on re-reading: {wfx_err:.2e}")
        files.append(f_wfx.name)
    molden_4c = None
    if lmax_e <= 4:
        f_m4 = out / f"{base}_4c.molden"
        _wfn_write_molden_records(f_m4, xb["emol"], recs)
        files.append(f_m4.name)
        molden_4c = f_m4.name
    # (3) Anderson's normalization report and overlap listing
    with open(out / f"{base}_monorm.txt", "w", encoding="utf-8") as fh:
        for i in range(m):
            g = lambda k: float(norms[k][i])
            aL = g("ReLargeAlpha") + g("ImLargeAlpha"); bL = g("ReLargeBeta") + g("ImLargeBeta")
            aS = g("ReSmallAlpha") + g("ImSmallAlpha"); bS = g("ReSmallBeta") + g("ImSmallBeta")
            for lab, val in (("a ", aL), ("b ", bL), ("f ", aL + bL), ("ar", g("ReLargeAlpha")), ("br", g("ReLargeBeta")),
                             ("ai", g("ImLargeAlpha")), ("bi", g("ImLargeBeta")), ("ff", aL + bL),
                             ("aS", aS), ("bS", bS), ("arS", g("ReSmallAlpha")), ("brS", g("ReSmallBeta")),
                             ("aiS", g("ImSmallAlpha")), ("biS", g("ImSmallBeta")), ("F ", aL + bL + aS + bS)):
                fh.write(f"{lab} {i} {val:.16e}\n")
            fh.write(" \n")
    files.append(f"{base}_monorm.txt")
    with open(out / f"{base}_overlap.txt", "w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write("".join(f"{i} {j} {S_ao[i, j]:.16e}\n" for j in range(n)))
    files.append(f"{base}_overlap.txt")
    np.savez_compressed(out / f"{base}_spinors.npz", spinors_scalar_layout=Csc, occupations=occ, energies=ene,
                        layout=np.array("rows: [L_alpha(n), L_beta(n), S_alpha(n), S_beta(n)] over PySCF spherical AOs; "
                                        "S columns multiply -i/(2c) sigma.grad(chi alpha), -i/(2c) sigma.grad(chi beta)"),
                        speed_of_light=c, atom_coords_bohr=Rn, atomic_numbers=np.asarray(mol.atom_charges()))
    files.append(f"{base}_spinors.npz")
    nL = float(sum(np.sum(occ * (norms[k])) for k in ("ReLargeAlpha", "ImLargeAlpha", "ReLargeBeta", "ImLargeBeta")))
    nS = float(sum(np.sum(occ * (norms[k])) for k in ("ReSmallAlpha", "ImSmallAlpha", "ReSmallBeta", "ImSmallBeta")))
    readme = (
        f"Wavefunction of {base} written by {PROGRAM_NAME} {PROGRAM_VERSION} (engine {SCRIPT_VERSION})\n\n"
        "Spinors: " + src["source"] + f" ({m} occupied 4c spinors; layout L_alpha, L_beta, S_alpha, S_beta).\n"
        "Convention (J. S. M. Anderson, GKS Molden script): each complex component is split into its real and\n"
        "imaginary parts; every part is written normalized, with occupation = spinor occupation x part norm,\n"
        "so that sum(occupation * orbital^2) is the exact density.  Alpha/Beta labels: upper/lower spinor rows.\n\n"
        f"  {base}_4c.wfx      complete positive-energy 4c density (large + small components); AIMAll, Multiwfn.\n"
        f"                      Primitives up to h; checked against the QTAIM density (max rel. error "
        f"{(wfx_meta or {}).get('reread_max_relative_error', float('nan')):.1e}).\n"
        + (f"  {base}_4c.molden   the same records in Molden format (Cartesian basis).\n" if molden_4c else
           f"  ({base}_4c.molden not written: the small component needs l={lmax_e} shells, which Molden does not define.)\n")
        + f"  {base}_large.molden   large components only, original spherical basis (Anderson's 2c layout).\n"
        f"                      It carries N_large = {nL:.8f} of the {nL + nS:.8f} electrons; the small component\n"
        f"                      ({nS:.3e} e, concentrated at the nuclei) is only in the 4c files.\n"
        f"  {base}_monorm.txt  per spinor: a, b, f, ar, br, ai, bi, ff (large component, Anderson's labels),\n"
        "                      aS, bS, arS, brS, aiS, biS (small component) and F (total norm, = 1).\n"
        f"  {base}_overlap.txt AO overlap matrix of the spherical basis: i j S_ij (0-based, PySCF order).\n"
        f"  {base}_spinors.npz exact complex spinors, occupations, energies.\n\n"
        "Orbital energies are the DHF spinor energies (hartree) when the canonical spinors are used.  Only the\n"
        "density and quantities derived from it are meaningful in programs that read these files: LI/DI or\n"
        "energies computed from the real parts are not those of the 4c state (CATRINA computes LI/DI from the\n"
        "spinor overlap matrices).\n")
    (out / "README.txt").write_text(readme, encoding="utf-8")
    files.append("README.txt")
    manifest = {"schema": "qtaim-wavefunction-export-v1", "program": f"{PROGRAM_NAME} {PROGRAM_VERSION} (engine {SCRIPT_VERSION})",
                "density_sha256": key, "spinors": src, "n_spinors": int(m), "records": len(recs),
                "export_basis_functions": int(xb["nE"]), "export_lmax": lmax_e,
                "N_large": nL, "N_small": nS, "density_audit": audit, "wfx": wfx_meta,
                "molden_4c": molden_4c, "files": files, "wall_seconds": time.perf_counter() - t0}
    _atomic_write_json(man_path, manifest)
    log(f"WAVEFUNCTION folder: {out} ({', '.join(files[:4])}, ...); {m} spinors -> {len(recs)} real parts; "
        f"N_large={nL:.6f} N_small={nS:.3e}; density check max rel. error {rel_err:.1e}; "
        f"{time.perf_counter() - t0:.1f}s", "QTAIM")
    return manifest


def _export_james_gks_components_molden(
        mol, mo_coeff_2c, mo_occ, artifacts, args,
        label="x2c_natural_orbitals_gks_components",
        mo_energy=None):
    """Export complex 2c GKS/natural spinors in the James S. M. Anderson 4-component Molden convention.

    Scientific/format contract
    --------------------------
    A 2c GKS spinor is
        psi_i(r) = phi_alpha,i(r) |alpha> + phi_beta,i(r) |beta>,
    where phi_alpha and phi_beta are complex AO expansions.  Standard Molden MO
    records contain real scalar AO coefficients and are therefore not a lossless
    container for a mixed-spin complex GKS orbital.  Following the supplied
    Anderson reference script, each spinor is decomposed into four real scalar
    components:
        Re(alpha), Im(alpha), Re(beta), Im(beta).
    For a component c with AO norm n = c^H S c, the exported coefficient vector
    is c/sqrt(n) and the exported occupation is occ_i*n.  Hence

        sum_component occ_component |chi_component(r)|^2
        = occ_i (|phi_alpha,i(r)|^2 + |phi_beta,i(r)|^2)

    pointwise in real space.  This is an exact scalar-density decomposition, not a
    reconstruction of the full 2c spin-density matrix.

    The exporter is deliberately a companion visualization artifact.  It NEVER
    replaces the authoritative physical 4c density used by QTAIM.
    """
    if artifacts is None or not bool(getattr(args, "export_natural_orbitals_molden", False)):
        return {"status": "SKIPPED", "reason": "export_disabled_or_no_artifact_dir"}

    if pyscf_molden is None:
        raise RuntimeError("PySCF Molden support is unavailable; cannot create James-style GKS Molden export.")

    C = np.asarray(mo_coeff_2c, complex)
    occ = np.asarray(mo_occ, float).ravel()
    nao = int(mol.nao_nr())
    if C.ndim != 2 or C.shape[0] != 2 * nao:
        raise RuntimeError(f"James GKS Molden export requires shape (2*nao,nmo); got {C.shape}, nao={nao}")
    nmo = C.shape[1]
    if occ.size != nmo:
        raise RuntimeError(f"James GKS Molden occupation mismatch: nmo={nmo}, occ={occ.size}")
    if not np.all(np.isfinite(C)) or not np.all(np.isfinite(occ)):
        raise RuntimeError("James GKS Molden export received non-finite coefficients or occupations.")

    S = np.asarray(mol.intor_symmetric("int1e_ovlp"), float)
    if S.shape != (nao, nao):
        raise RuntimeError(f"James GKS Molden overlap shape mismatch: {S.shape} vs {(nao, nao)}")
    Sm2 = scipy.linalg.block_diag(S, S).astype(complex)

    # The input natural spinors are expected to be S-orthonormal.  Do not silently
    # repair a defective density representation before export.
    metric_res = float(
        np.linalg.norm(C.conj().T @ Sm2 @ C - np.eye(nmo)) /
        max(1.0, nmo)
    )
    metric_tol = float(getattr(args, "natural_occupation_molden_metric_tol", 1e-8))
    if metric_res > metric_tol:
        raise RuntimeError(
            f"James GKS Molden source spinor metric defect={metric_res:.3e} > {metric_tol:.3e}"
        )

    norm_tol = float(getattr(args, "natural_orbital_molden_component_norm_tol", 1e-14))
    if norm_tol <= 0:
        raise RuntimeError("natural_orbital_molden_component_norm_tol must be positive.")

    out_molden = Path(artifacts) / f"{label}.molden"
    audit_csv = Path(artifacts) / f"{label}_components.csv"
    audit_json = Path(artifacts) / f"{label}.json"

    # Preserve the scientific AO ordering in the Molden writer exactly as PySCF does.
    aoidx = list(pyscf_molden.order_ao_index(mol))
    ignore_h = bool(getattr(args, "natural_orbital_molden_ignore_high_l", False))
    if ignore_h:
        raise RuntimeError(
            "James GKS Molden export is intentionally fail-closed with "
            "--natural-orbital-molden-ignore-high-l: dropping high-l functions would "
            "make the component coefficients non-lossless. Keep the default preserve-basis policy."
        )
    # PySCF's Molden writer rescales Cartesian GTO coefficients because Molden's
    # Cartesian normalization convention differs from PySCF's internal convention.
    # Apply the same factor here, without changing the internal AO-metric audit.
    output_cart_scale = (
        np.sqrt(np.asarray(np.real(np.diag(S)), float))
        if bool(getattr(mol, "cart", False))
        else np.ones(nao, float)
    )

    # Component records are kept in canonical (alpha-block/beta-block) AO order for
    # the algebraic audit, then mapped to Molden AO order only when serialized.
    records = []
    point_audit = None

    # Build all component records.  We retain zero-occupation natural orbitals when a
    # component has a numerically representable norm; components below norm_tol are
    # omitted rather than filled with arbitrary coefficients.
    for i in range(nmo):
        ai = C[:nao, i]
        bi = C[nao:, i]
        pieces = [
            ("ReAlpha", "Alpha", np.real(ai)),
            ("ImAlpha", "Alpha", np.imag(ai)),
            ("ReBeta", "Beta", np.real(bi)),
            ("ImBeta", "Beta", np.imag(bi)),
        ]
        comp_sum = 0.0
        for tag, spin, vec_real in pieces:
            nrm = float(np.real(vec_real @ S @ vec_real))
            nrm = max(0.0, nrm)
            comp_sum += nrm
            if nrm <= norm_tol:
                continue
            coeff_norm = np.asarray(vec_real, float) / math.sqrt(nrm)
            comp_occ = float(occ[i] * nrm)
            records.append({
                "parent_index": i + 1,
                "component": tag,
                "spin": spin,
                "norm": nrm,
                "occupation": comp_occ,
                "coeff": coeff_norm,
            })
        if abs(comp_sum - float(np.real(C[:, i].conj() @ Sm2 @ C[:, i]))) > 5e-10:
            raise RuntimeError(
                f"James GKS component norm partition failed for natural spinor {i+1}: "
                f"component_sum={comp_sum:.16e}"
            )

    # Pointwise scalar-density preservation test.
    if bool(getattr(args, "natural_orbital_molden_density_audit", True)):
        nsamp = max(16, int(getattr(args, "natural_orbital_molden_density_audit_samples", 96)))
        rng = np.random.default_rng(int(getattr(args, "x2c_density_audit_seed", 1103)) + 2901)
        nuclei = np.asarray(mol.atom_coords(), float)
        pts = []
        for R in nuclei:
            for r in (0.17, 0.35, 0.75, 1.5, 3.0):
                dirs = np.array([
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [-1.0, -1.0, -1.0],
                ], float)
                dirs /= np.linalg.norm(dirs, axis=1)[:, None]
                pts.extend((R + r * dirs).tolist())
        pad = 2.5
        if len(pts) < nsamp:
            lo = np.min(nuclei, axis=0) - pad
            hi = np.max(nuclei, axis=0) + pad
            pts.extend(rng.uniform(lo, hi, size=(nsamp - len(pts), 3)).tolist())
        pts = np.asarray(pts[:nsamp], float)

        try:
            B = np.asarray(mol.eval_gto("GTOval", pts), float)
        except Exception as exc:
            raise RuntimeError(f"James GKS Molden density audit AO evaluation failed: {exc}") from exc

        Ca = C[:nao, :]
        Cb = C[nao:, :]
        A = B @ Ca
        Bb = B @ Cb
        rho_ref = np.sum((np.abs(A) ** 2 + np.abs(Bb) ** 2) * occ[None, :], axis=1).real

        rho_james = np.zeros(len(pts), float)
        for rec in records:
            vec = rec["coeff"]
            if rec["component"] == "ReAlpha":
                vals = B @ vec
            elif rec["component"] == "ImAlpha":
                vals = B @ vec
            elif rec["component"] == "ReBeta":
                vals = B @ vec
            elif rec["component"] == "ImBeta":
                vals = B @ vec
            else:
                raise RuntimeError(f"Unknown James GKS component {rec['component']}")
            rho_james += rec["occupation"] * (vals.real ** 2)

        diff = rho_james - rho_ref
        max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
        ref_scale = float(np.max(np.abs(rho_ref))) if rho_ref.size else 1.0
        max_rel = max_abs / max(1e-30, ref_scale)
        at = float(getattr(args, "natural_orbital_molden_density_audit_abs_tol", 2e-12))
        rt = float(getattr(args, "natural_orbital_molden_density_audit_rel_tol", 2e-10))
        point_audit = {
            "status": "PASS" if max_abs <= at or max_rel <= rt else "FAIL",
            "samples": int(len(pts)),
            "max_abs_difference": max_abs,
            "max_relative_to_max_reference_density": max_rel,
            "abs_tol": at,
            "rel_tol": rt,
            "PASS": bool(max_abs <= at or max_rel <= rt),
        }
        if not point_audit["PASS"]:
            raise RuntimeError(f"James GKS Molden pointwise density-preservation audit failed: {point_audit}")

    # Serialize a standard Molden header plus the four-real-component MO stream.
    # We use PySCF's official header/AO ordering, but write the GKS components ourselves
    # because PySCF's generic parser intentionally does not represent mixed-spin GKS MOs
    # in a single standard MO section.
    with out_molden.open("w", encoding="utf-8") as fh:
        pyscf_molden.header(mol, fh, ignore_h=ignore_h)
        fh.write("[MO]\n")
        for rec_idx, rec in enumerate(records, 1):
            tag = rec["component"]
            spin = rec["spin"]
            fh.write(" Sym= A\n")
            # Natural orbitals do not possess canonical orbital energies.  A zero value
            # is emitted solely because the Molden MO grammar expects an Ene field in
            # most consumers; provenance explicitly marks it as a placeholder.
            fh.write(" Ene=  0.0000000000\n")
            fh.write(f" Spin= {spin}\n")
            fh.write(f" Occup= {rec['occupation']: .13E}\n")
            for j, ao in enumerate(aoidx, 1):
                fh.write(f" {j:3d}    {rec['coeff'][ao] * output_cart_scale[ao]: .14E}\n")

    # Component audit table and machine-readable provenance.
    with audit_csv.open("w", encoding="utf-8") as fh:
        fh.write("component_index,parent_spinor_index,component,spin,norm,occupation\n")
        for k, rec in enumerate(records, 1):
            fh.write(
                f"{k},{rec['parent_index']},{rec['component']},{rec['spin']},"
                f"{rec['norm']:.17g},{rec['occupation']:.17g}\n"
            )

    total_component_occupation = float(sum(r["occupation"] for r in records))
    total_parent_occupation = float(np.sum(occ))
    occupation_error = abs(total_component_occupation - total_parent_occupation)
    comp_counts = {
        "ReAlpha": sum(r["component"] == "ReAlpha" for r in records),
        "ImAlpha": sum(r["component"] == "ImAlpha" for r in records),
        "ReBeta": sum(r["component"] == "ReBeta" for r in records),
        "ImBeta": sum(r["component"] == "ImBeta" for r in records),
    }

    meta = {
        "schema": "qtaim-james-gks-molden-export-v1",
        "source_method": "supplied_Anderson_GKS_Molden_reference",
        "source_file_role": "GKS_mixed_spin_complex_to_four_real_scalar_Molden_components",
        "representation": "2c_GKS_or_2c_natural_spinor",
        "parent_density": "positive-energy_X2C_2c_density_derived_from_DCB_parent",
        "qtaim_authoritative_density_unchanged": True,
        "authoritative_qtaim_field": "PhysicalDensity4C(reconstructed_positive_energy_state)",
        "decomposition": ["ReAlpha", "ImAlpha", "ReBeta", "ImBeta"],
        "component_normalization": "c_component / sqrt(c_component^T S c_component)",
        "component_occupation": "parent_occupation * component_norm",
        "pointwise_scalar_density_identity": point_audit,
        "source_metric_orthonormality_error": metric_res,
        "component_count": len(records),
        "component_counts": comp_counts,
        "parent_orbital_count": nmo,
        "parent_electron_number": total_parent_occupation,
        "exported_component_occupation_sum": total_component_occupation,
        "occupation_partition_error": occupation_error,
        "molden_file": out_molden.name,
        "high_l_policy": "preserve" if not ignore_h else "PySCF_remove_high_l",
        "energy_field": "0.0_placeholder_for_natural_orbitals",
        "lossless_authority": "physical_4c_natural_spinors.npz/.npy",
        "scientific_status": "PASS_EXPORT_DENSITY_PRESERVATION" if (point_audit is None or point_audit["PASS"]) else "FAIL",
        "note": (
            "This James-style Molden is a scalar-density visualization decomposition. "
            "It preserves the total spatial charge density of the complex 2c spinor "
            "pointwise, but it does not encode alpha-beta coherence or the full 2c density matrix."
        ),
    }
    write_json(audit_json, meta)

    return meta

def _qtaim_physical_spinor_density_certification(
    rep, field, fourc_occ, fourc_coeff, twoc_occ, twoc_coeff, mol, args, outdir
):
    """Cheap, independent certificate of the scalar density actually injected into QTAIM.

    Three identities are checked without altering the production field:
      1) the PhysicalDensity4C contraction equals an explicit positive-energy 4c
         natural-spinor sum of squared moduli;
      2) arbitrary per-spinor complex phases leave that scalar density invariant;
      3) the companion 2c complex spinors obey the Anderson/J-Molden identity
         |alpha|^2+|beta|^2 = Re(alpha)^2+Im(alpha)^2+Re(beta)^2+Im(beta)^2.

    A fourth diagnostic compares the correct full-complex contraction against the
    intentionally wrong Re(D4) shortcut. It is NEVER used to modify the field.
    """
    root=Path(outdir); root.mkdir(parents=True,exist_ok=True)
    if not bool(getattr(args,"qtaim_physical_spinor_density_certification",True)):
        meta={"schema":"qtaim-physical-spinor-density-certification-v1","status":"DISABLED","PASS":True,"samples":0}
        write_json(root/"physical_spinor_density_certification.json",meta)
        return meta

    pts=_independent_density_audit_points(mol,args)
    nsamp=max(8,int(getattr(args,"qtaim_physical_spinor_density_certification_samples",24)))
    pts=np.asarray(pts[:nsamp],float)
    if len(pts)==0:
        meta={"schema":"qtaim-physical-spinor-density-certification-v1","status":"FAIL","PASS":False,"samples":0,"reason":"NO_SAMPLES"}
        write_json(root/"physical_spinor_density_certification.json",meta)
        if bool(getattr(args,"qtaim_physical_spinor_density_certification_strict",True)):
            fail(str(meta))
        return meta

    F=np.asarray(field.basis_values(pts),complex)
    D=np.asarray(rep.dm4,complex)
    C4=np.asarray(fourc_coeff,complex)
    o4=np.asarray(fourc_occ,float)
    # PhysicalDensity4C.basis_values() returns the full four-component spinor basis
    # directly: (points, 4, nao_4c).  The previous certificate incorrectly expected
    # a two-component (alpha/beta) layout here, even though the production field is
    # explicitly 4c.  The contraction below already consumes all four Dirac
    # components, including the kinetic-balance small components.
    if F.ndim!=3 or F.shape[1] != 4 or F.shape[2] != D.shape[0]:
        raise QTAIMFieldContractError(f"4c density certificate basis shape invalid: expected (N,4,{D.shape[0]}), got F={F.shape} D={D.shape}")
    if C4.ndim!=2 or C4.shape[0]!=D.shape[0] or o4.ndim!=1 or C4.shape[1]!=o4.size:
        raise QTAIMFieldContractError(f"4c spinor certificate dimensions invalid: C4={C4.shape} occ={o4.shape} D={D.shape}")

    raw=np.einsum("pab,bc,pac->p",F,D,F.conj(),optimize=True)
    rho_prod=np.asarray(field.scalar_value(pts),float)
    psi4=np.einsum("pab,bi->pai",F,C4,optimize=True)
    rho_spinor=np.einsum("pai,i->p",np.abs(psi4)**2,o4,optimize=True).real

    # Complex per-spinor phases must not alter the scalar charge density.
    rng=np.random.default_rng(int(getattr(args,"qtaim_physical_spinor_density_phase_seed",29012026)))
    phase=np.exp(1j*rng.uniform(-np.pi,np.pi,size=C4.shape[1]))
    psi4_phase=np.einsum("pab,bi,i->pai",F,C4,phase,optimize=True)
    rho_phase=np.einsum("pai,i->p",np.abs(psi4_phase)**2,o4,optimize=True).real

    def err(a,b):
        d=np.asarray(a)-np.asarray(b)
        aa=float(np.max(np.abs(d),initial=0.0))
        rr=aa/max(float(np.max(np.abs(b),initial=0.0)),1e-300)
        return aa,rr
    spin_abs,spin_rel=err(rho_spinor,rho_prod)
    phase_abs,phase_rel=err(rho_phase,rho_prod)
    raw_real_abs,raw_real_rel=err(np.real(raw),rho_prod)
    imag_abs=float(np.max(np.abs(np.imag(raw)),initial=0.0))

    # Intentionally wrong matrix projection: useful as a proof that the production
    # code does not replace D4 by Re(D4) before contraction.
    rho_wrong=np.real(np.einsum("pab,bc,pac->p",F,np.real(D),F.conj(),optimize=True))
    wrong_abs,wrong_rel=err(rho_wrong,rho_prod)

    # Companion Anderson/J-Molden check in the 2c spin-orbital representation.
    C2=np.asarray(twoc_coeff,complex); o2=np.asarray(twoc_occ,float)
    B=np.asarray(field._ao(pts,deriv=0),float)
    if B.ndim!=2 or B.shape[1]*2!=C2.shape[0]:
        raise QTAIMFieldContractError(f"2c James certificate AO shape invalid: B={B.shape} C2={C2.shape}")
    n=B.shape[1]
    alpha=B@C2[:n,:]
    beta=B@C2[n:,:]
    rho2=np.einsum("pi,i->p",np.abs(alpha)**2,o2,optimize=True)+np.einsum("pi,i->p",np.abs(beta)**2,o2,optimize=True)
    james=np.einsum("pi,i->p",np.real(alpha)**2+np.imag(alpha)**2,o2,optimize=True)+np.einsum("pi,i->p",np.real(beta)**2+np.imag(beta)**2,o2,optimize=True)
    james_abs,james_rel=err(james,rho2)

    rho_scale=max(float(np.max(np.abs(rho_prod),initial=0.0)),1e-300)
    wrong_material=bool(wrong_abs > max(100.0*float(getattr(args,"qtaim_physical_spinor_density_abs_tol",2e-11)),
                                      100.0*rho_scale*np.finfo(float).eps))
    tol_a=float(getattr(args,"qtaim_physical_spinor_density_abs_tol",2e-11))
    tol_r=float(getattr(args,"qtaim_physical_spinor_density_rel_tol",2e-10))
    james_tol=float(getattr(args,"qtaim_physical_spinor_james_abs_tol",2e-12))
    phase_tol=float(getattr(args,"qtaim_physical_spinor_phase_abs_tol",2e-11))
    # Rounding errors of the two contractions scale with the density: the absolute
    # tolerances apply up to rho ~ 0.1 au, above that the relative one (a Br core with
    # its s and p shells decontracted for kinetic balance: max rho 77 au at the sample
    # points, difference 4.1e-11, relative 5e-13; the deliberately wrong Re(D4) route
    # differs by 1.2e-3).
    # The spinor route goes through natural spinors, whose accuracy is limited by eps times
    # the condition number of the (diagonally scaled) 4c metric: with the Hg s, p, d sets
    # decontracted for kinetic balance (HgH) the two routes differ by 2.9e-10 relative,
    # while the wrong Re(D4) route differs by 4.7e-5.
    try:
        _S4c=np.asarray(rep.overlap4,complex); _dc=1.0/np.sqrt(np.real(np.diag(_S4c)))
        _wc=np.linalg.eigvalsh(0.5*((_S4c*_dc[:,None])*_dc[None,:]+((_S4c*_dc[:,None])*_dc[None,:]).conj().T))
        s4_scaled_cond=float(np.max(_wc)/max(float(np.min(_wc)),1e-300))
    except Exception:
        s4_scaled_cond=1.0
    tol_r_eff=max(tol_r,10.0*np.finfo(float).eps*s4_scaled_cond)
    tol_a_eff=max(tol_a,tol_r_eff*rho_scale); phase_tol_eff=max(phase_tol,tol_r_eff*rho_scale)
    passed=bool(
        spin_abs<=tol_a_eff and spin_rel<=tol_r_eff and
        raw_real_abs<=tol_a_eff and raw_real_rel<=tol_r_eff and
        phase_abs<=phase_tol_eff and
        james_abs<=james_tol and james_rel<=max(1e-10,10.0*james_tol) and
        np.all(np.isfinite(rho_prod)) and np.all(rho_prod>=-tol_a) and
        np.isfinite(imag_abs)
    )
    meta={
        "schema":"qtaim-physical-spinor-density-certification-v1",
        "status":"PASS" if passed else "FAIL","PASS":passed,"samples":int(len(pts)),
        "authoritative_field_class":field.__class__.__name__,
        "authoritative_density_definition":"Re(full complex F D4 F^H); complex D4 is retained intact",
        "fourc_spinor_route":"sum_i occ_i * sum_component |Psi_plus_i(component,r)|^2",
        "fourc_spinor_density_max_abs_error":spin_abs,"fourc_spinor_density_relative_error":spin_rel,
        "full_complex_real_projection_max_abs_error":raw_real_abs,"full_complex_real_projection_relative_error":raw_real_rel,
        "raw_complex_imag_max_abs":imag_abs,
        "phase_invariance_max_abs_error":phase_abs,"phase_invariance_relative_error":phase_rel,
        "james_reim_2c_density_max_abs_error":james_abs,"james_reim_2c_density_relative_error":james_rel,
        "wrong_preprojected_ReD4_max_abs_difference":wrong_abs,
        "wrong_preprojected_ReD4_relative_difference":wrong_rel,
        "wrong_ReD4_materially_distinguishable":wrong_material,
        "soc_is_encoded_in_complex_4c_state_not_in_a_designated_imaginary_channel":True,
        "small_component_kinetic_balance":"-i/(2c) sigma.grad retained in PhysicalDensity4C basis",
        "two_c_james_components":["ReAlpha","ImAlpha","ReBeta","ImBeta"],
        "tolerances":{"density_abs":tol_a,"density_rel":tol_r,"james_abs":james_tol,"phase_abs":phase_tol},
        "scientific_scope":"Cheap algebraic certificate; heavy finite-difference/operator audits remain forensic-only.",
        "PASS_full_complex_contraction":raw_real_abs<=tol_a and raw_real_rel<=tol_r,
        "PASS_4c_spinor_reconstruction":spin_abs<=tol_a_eff and spin_rel<=tol_r_eff,
        "PASS_phase_invariance":phase_abs<=phase_tol_eff,
        "density_scale":rho_scale,"effective_abs_tolerance":tol_a_eff,
        "effective_rel_tolerance":tol_r_eff,"scaled_s4_condition_number":s4_scaled_cond,
        "PASS_james_decomposition":james_abs<=james_tol and james_rel<=max(1e-10,10.0*james_tol),
        "no_density_renormalization":True,
    }
    write_json(root/"physical_spinor_density_certification.json",meta)
    if bool(getattr(args,"qtaim_physical_spinor_density_certification_strict",True)) and not passed:
        fail(f"Physical 4c spinor density certification failed: {meta}")
    return meta


def _fourc_physical_natural_spinors(dm4, S4, mol, artifacts, args, label="positive_energy_4c"):
    """Natural spinors of the authoritative reconstructed positive-energy 4c density.

    The density convention is the same AO 1-RDM used by PhysicalDensity4C:
        N = Tr(D S),  D = C n C^dagger,  C^dagger S C = I.
    Natural spinors are obtained from the Hermitian orthogonal representation
        D_orth = X^-1 D X^-H,  X = Ds (Ds S Ds)^(-1/2),  Ds = diag(S)^(-1/2)
    and transformed back with C = X U (X^H S X = I; X = S^(-1/2) times a unitary).  This routine is representation-agnostic:
    it works for an idempotent DHF determinant (occupations ~0/1) and for a future
    correlated 1-RDM with fractional occupations.

    The output is explicitly 4c/complex and therefore losslessly serialized to NPZ/NPY;
    no ordinary Molden file is emitted because the standard Molden MO record is not a
    validated container for complex 4c spinors.
    """
    S=0.5*(np.asarray(S4,complex)+np.asarray(S4,complex).conj().T)
    D=0.5*(np.asarray(dm4,complex)+np.asarray(dm4,complex).conj().T)
    if S.shape != D.shape or S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise RuntimeError(f"4c natural-spinor dimension mismatch: S={S.shape}, D={D.shape}")
    # Orthogonalizer X = Ds St^(-1/2) with Ds = diag(S)^(-1/2) and St = Ds S Ds (X^H S X = I).
    # It differs from S^(-1/2) by a unitary factor only, so the occupations are the same, but
    # the diagonal scaling removes the disparity between the LL block (diagonal 1) and the SS
    # block T/2c^2 (diagonal up to ~600 for the primitives of a heavy atom): AuH with Au s, p,
    # d decontracted, S4 cond 2.5e11 -> 1.8e7, metric error of the spinors 7e-8 -> round-off.
    dsc=1.0/np.sqrt(np.real(np.diag(S)))
    St=(S*dsc[:,None])*dsc[None,:]
    se,sv=np.linalg.eigh(0.5*(St+St.conj().T))
    if np.min(se) <= 1e-12:
        raise RuntimeError(f"4c natural-spinor metric is singular/non-positive: min={np.min(se):.3e}")
    St_sqrt=(sv*np.sqrt(se))@sv.conj().T
    St_inv_sqrt=(sv/np.sqrt(se))@sv.conj().T
    Dt=(D/dsc[:,None])/dsc[None,:]
    D_orth=St_sqrt@Dt@St_sqrt
    D_orth=0.5*(D_orth+D_orth.conj().T)
    occ,U_no=np.linalg.eigh(D_orth)
    idx=np.argsort(np.real(occ))[::-1]
    occ=np.real(occ[idx]); U_no=np.asarray(U_no[:,idx],complex)
    C_no=dsc[:,None]*(St_inv_sqrt@U_no)

    # Deterministic phase gauge for reproducible exported spinors.  A complex phase
    # does not alter density or natural occupation; fixing the largest component to
    # positive real removes arbitrary LAPACK eigenvector phases without changing the
    # physical state.
    for j in range(C_no.shape[1]):
        col=C_no[:,j]
        k=int(np.argmax(np.abs(col)))
        amp=col[k]
        if abs(amp)>1e-30:
            C_no[:,j]*=np.conj(amp)/abs(amp)

    metric_error=float(np.linalg.norm(C_no.conj().T@S@C_no-np.eye(len(occ)))/max(1.0,len(occ)))
    eig_res=float(np.linalg.norm(D@S@C_no-C_no*occ[None,:])/max(1.0,np.linalg.norm(D@S)))
    orth_eig_res=float(np.linalg.norm(D_orth@U_no-U_no*occ[None,:])/max(1.0,np.linalg.norm(D_orth)))
    ne=float(np.trace(D@S).real)
    reconstruction=float(np.linalg.norm(D-C_no@np.diag(occ)@C_no.conj().T)/max(1.0,np.linalg.norm(D)))
    idem=float(np.linalg.norm(D@S@D-D)/max(1.0,np.linalg.norm(D)))
    occ_tol=float(getattr(args,"natural_occupation_tol",1e-8))
    lo_violation=float(max(0.0,-np.min(occ))) if occ.size else 0.0
    hi_violation=float(max(0.0,np.max(occ)-1.0)) if occ.size else 0.0
    # gated in the orthonormal representation (see _x2c_natural_orbitals); the AO residual
    # eig_res is forensic
    passed=bool(metric_error<=1e-10 and orth_eig_res<=1e-10 and
                reconstruction<=1e-8 and abs(ne-mol.nelectron)<=args.charge_tol and
                lo_violation<=occ_tol and hi_violation<=occ_tol)
    meta={
        "schema":"qtaim-4c-physical-natural-spinors-v1",
        "representation":"positive_energy_physical_4c",
        "density_definition":"Re(Psi_plus^dagger D4 Psi_plus); corresponding AO 1-RDM D",
        "parent_state":"converged_4c_DHF_positive_energy_projection",
        "parent_interaction":str(getattr(args,"dhf_interaction","unknown")),
        "soc_retained_in_parent_density":True,
        "two_electron_relativistic_parent_retained":str(getattr(args,"dhf_interaction","unknown")) in {"gaunt","breit"},
        "natural_spinor_equation":"D S C = C n (equivalently X^-1 D X^-H U = U n, X = diag(S)^-1/2 (diag(S)^-1/2 S diag(S)^-1/2)^-1/2)",
        "basis":"4c_Gaussian_spin_orbital_AO",
        "complex_coefficients":"retained_losslessly",
        "metric_orthonormality_error":metric_error,
        "generalized_eigen_residual":eig_res,
        "orthogonalized_eigen_residual":orth_eig_res,
        "density_reconstruction_residual":reconstruction,
        "idempotency_error":idem,
        "electron_number_trace_DS":ne,
        "occupation_min":float(np.min(occ)) if occ.size else 0.0,
        "occupation_max":float(np.max(occ)) if occ.size else 0.0,
        "occupation_lower_violation":lo_violation,
        "occupation_upper_violation":hi_violation,
        "fractional_occupation_count":int(np.count_nonzero(np.minimum(np.abs(occ),np.abs(occ-1.0))>occ_tol)),
        "phase_gauge":"largest-magnitude coefficient made positive real; physical density invariant",
        "lossless_files":[f"{label}_occupations.npy",f"{label}_coefficients.npy",f"{label}.npz",f"{label}.json"],
        "PASS":passed,
        "note":"For a single DCB determinant these natural-spinor occupations should be numerically idempotent (approximately 1/0). Fractional occupations require a correlated 1-RDM and are not fabricated from SCF data."
    }
    if artifacts is not None and bool(getattr(args,"export_natural_orbitals",True)):
        np.save(artifacts/f"{label}_occupations.npy",occ)
        np.save(artifacts/f"{label}_coefficients.npy",C_no)
        np.savez(artifacts/f"{label}.npz",occupations=occ,coefficients=C_no,overlap=S,density=D)
        write_json(artifacts/f"{label}.json",meta)
        with (artifacts/f"{label}_occupations.csv").open("w",encoding="utf-8") as fh:
            fh.write("spinor_index,occupation\n")
            for i,val in enumerate(occ): fh.write(f"{i+1},{float(val):.17g}\n")
    if args.strict and not passed:
        fail(f"4c physical natural-spinor QC failed: {meta}")
    return occ,C_no,meta

def _qtaim_array_sha256(arr) -> str:
    """Stable byte-level fingerprint for a scientific ndarray checkpoint."""
    a=np.ascontiguousarray(np.asarray(arr))
    h=hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(tuple(a.shape)).encode())
    h.update(a.view(np.uint8).tobytes())
    return h.hexdigest()

def _qtaim_file_sha256(path) -> str:
    """SHA256 of an external source file used for cache compatibility."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except Exception:
        return "UNAVAILABLE"


def _qtaim_ray_boundary_capture_segment(field, origin, direction, r0, r1, start_label, mol, args, *, pair=None):
    """Capture one missing basin transition on a bounded post-IAS ray segment.

    Unlike _qtaim_ray_boundary_capture(), this helper does not assume that the
    interval starts at the nuclear beta sphere. It is therefore suitable for a
    compact/open-ray where a finite IAS contains known crossings but the far
    radial work domain may continue beyond the last represented IAS frontier.
    """
    origin=np.asarray(origin,float); direction=np.asarray(direction,float)
    lo=float(r0); hi=float(r1); start=int(start_label)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi>lo):
        return None,{"status":"INVALID_SEGMENT"}
    lab_lo,tr_lo=_qtaim_ray_trace_label(field,origin+lo*direction,mol,args)
    lab_hi,tr_hi=_qtaim_ray_trace_label(field,origin+hi*direction,mol,args)
    if lab_lo<0 or lab_hi<0:
        return None,{"status":"SEGMENT_ENDPOINT_UNRESOLVED",
                      "start_label":start,"lab_lo":int(lab_lo),"lab_hi":int(lab_hi),
                      "trace_lo":tr_lo,"trace_hi":tr_hi}
    if lab_lo!=start or lab_hi==start:
        return None,{"status":"SEGMENT_ENDPOINT_NOT_A_SINGLE_TRANSITION",
                      "start_label":start,"lab_lo":int(lab_lo),"lab_hi":int(lab_hi),
                      "trace_lo":tr_lo,"trace_hi":tr_hi}
    # The requested capture tolerance is authoritative.  A fixed number of bisections
    # is not itself a tolerance guarantee because width_after = width_before / 2**n.
    tol=float(getattr(args,"qtaim_ray_boundary_bisection_tol",1e-7))
    configured_niter=max(8,int(getattr(args,"qtaim_ray_boundary_bisection_steps",18)))
    if not np.isfinite(tol) or tol<=0.0:
        return None,{"status":"SEGMENT_CAPTURE_INVALID_TOLERANCE","tolerance":tol}
    initial_width=max(float(hi-lo),np.finfo(float).tiny)
    required_niter=max(
        0,
        int(math.ceil(math.log2(initial_width/tol)))
    )
    safety_iter=max(2,min(8,configured_niter//8+1))
    niter=max(configured_niter,required_niter+safety_iter)
    niter=min(niter,64)
    predicted_width=initial_width/(2.0**niter)
    if predicted_width>tol:
        return None,{
            "status":"SEGMENT_CAPTURE_TOLERANCE_UNACHIEVABLE",
            "bracket_lo":lo,
            "bracket_hi":hi,
            "initial_width":initial_width,
            "tolerance":tol,
            "iterations":niter,
            "predicted_width":predicted_width,
        }
    for _ in range(niter):
        _qtaim_label_oracle_speculate_bisection(field,origin,direction,lo,hi)
        mid=0.5*(lo+hi)
        lab,tr=_qtaim_ray_trace_label(field,origin+mid*direction,mol,args)
        if lab<0:
            return None,{"status":"SEGMENT_CAPTURE_UNRESOLVED",
                          "start_label":start,"lab_lo":int(lab_lo),"lab_mid":int(lab),"lab_hi":int(lab_hi),
                          "bracket_lo":lo,"bracket_hi":hi,"trace_mid":tr}
        if lab==start:
            lo=mid; lab_lo=lab
        else:
            hi=mid; lab_hi=lab
    width=hi-lo
    if width>tol:
        return None,{"status":"SEGMENT_CAPTURE_BRACKET_TOO_WIDE",
                      "start_label":start,"end_label":int(lab_hi),
                      "bracket_lo":lo,"bracket_hi":hi,"width":width}
    # Recheck the two bracket sides so a narrow trace ambiguity cannot become
    # an authoritative basin transition.
    lab_lo2,tr_lo2=_qtaim_ray_trace_label(field,origin+lo*direction,mol,args)
    lab_hi2,tr_hi2=_qtaim_ray_trace_label(field,origin+hi*direction,mol,args)
    if lab_lo2!=start or lab_hi2<0 or lab_hi2==start:
        return None,{"status":"SEGMENT_CAPTURE_RECHECK_FAILED",
                      "start_label":start,"lab_lo":int(lab_lo2),"lab_hi":int(lab_hi2),
                      "bracket_lo":lo,"bracket_hi":hi,
                      "trace_lo":tr_lo2,"trace_hi":tr_hi2}
    pair_ok=True
    if pair is not None and len(pair)==2:
        pair_ok={int(lab_lo2),int(lab_hi2)}=={int(pair[0]),int(pair[1])} and int(lab_lo2)!=int(lab_hi2)
    if not pair_ok:
        return None,{"status":"SEGMENT_CAPTURE_PAIR_MISMATCH",
                      "start_label":start,"lab_lo":int(lab_lo2),"lab_hi":int(lab_hi2),
                      "pair":list(map(int,pair)) if pair is not None else None,
                      "bracket_lo":lo,"bracket_hi":hi}
    return 0.5*(lo+hi),{
        "status":"CAPTURED_POST_IAS_FRONTIER",
        "method":"1d_topological_post_ias_boundary_capture",
        "start_label":start,
        "end_label":int(lab_hi2),
        "bracket_lo":float(lo),"bracket_hi":float(hi),
        "bracket_width":float(width),
        "pair_certified":bool(pair_ok),
    }

def _reconstruct_mmf_positive_energy_transform_from_4c_fock(mol, dhf_mf, dm4_dhf, args, artifacts=None):
    """Construct the positive-energy molecular-mean-field decoupling from the converged 4c Fock.

    This is deliberately a *post-SCF representation transformation*: the parent operator is
    the converged molecular 4c DHF Fock matrix, including the selected Coulomb/Gaunt/Breit
    mean-field interaction.  The highest-energy half of the generalized 4c eigenproblem spans
    the electronic positive-energy subspace.  The resulting embedding U satisfies

        U^dagger S4 U = S2

    and therefore provides the metric-consistent positive-energy 2c representation used only
    to reconstruct the physical 4c density for QTAIM.  No independent 2c SCF is substituted.
    """
    dm4=np.asarray(dm4_dhf, complex)
    n4=dm4.shape[0]
    if dm4.ndim != 2 or dm4.shape[1] != n4 or n4 % 2:
        raise RuntimeError(f"MMF-X2C requires a square even-dimensional 4c density; got {dm4.shape}")
    n2=n4//2

    S4=np.asarray(dhf_mf.get_ovlp(), complex)
    F4=None
    _reuse_fock=bool(getattr(args,"qtaim_mmf_reuse_converged_fock",True))
    if _reuse_fock:
        _cached_fock=getattr(dhf_mf,"_qtaim_converged_fock",None)
        _cached_hash=getattr(dhf_mf,"_qtaim_converged_fock_dm_hash",None)
        if _cached_fock is not None and _cached_hash==_qtaim_array_sha256(dm4):
            F4=np.asarray(_cached_fock,complex)
            log("MMF-X2C: reusing exact converged 4c SCF Fock transported from final DHF kernel; no duplicate DCB get_fock", "X2C")
        else:
            log("MMF-X2C: converged-Fock transport unavailable or density hash mismatch; recomputing 4c Fock", "WARN")
    if F4 is None:
        F4=np.asarray(dhf_mf.get_fock(dm=dm4), complex)
    if S4.shape != (n4,n4) or F4.shape != (n4,n4):
        raise RuntimeError(f"4c MMF-X2C dimension mismatch: F4={F4.shape}, S4={S4.shape}, dm4={dm4.shape}")
    # The physical 4c Fock should be Hermitian in the ordinary AO representation up to
    # floating-point noise. Do not silently repair a real defect.
    f_ah=float(np.linalg.norm(F4-F4.conj().T)/max(1.0,np.linalg.norm(F4)))
    if f_ah>float(getattr(args,"x2c_mmf_fock_hermiticity_tol",1e-9)):
        raise RuntimeError(f"4c DCB Fock is not Hermitian enough for MMF-X2C decoupling: residual={f_ah:.3e}")
    Fh=0.5*(F4+F4.conj().T)
    Sh=0.5*(S4+S4.conj().T)
    # Diagonal (Jacobi) scaling before the generalized eigensolve.  The SS block of S4 is
    # T/2c^2, whose diagonal reaches ~600 for the tight primitives of a heavy atom (its s, p,
    # d sets are decontracted for kinetic balance), against 1 in the LL block: AuH x2c-SVPall
    # S4 cond 2.5e11, scaled 1.8e7 (the near-linear dependence of two Au s primitives 1.7 %
    # apart).  Eigenvalues and the spanned spaces are unchanged; the round-off is smaller
    # (projector idempotency defect 1.0e-10 -> 3.9e-11).
    _dsc=1.0/np.sqrt(np.real(np.diag(Sh)))
    _Ss=(Sh*_dsc[:,None])*_dsc[None,:]; _Fs=(Fh*_dsc[:,None])*_dsc[None,:]
    try:
        eps,C=scipy.linalg.eigh(_Fs,_Ss,check_finite=True,driver="gvd")
    except Exception as exc:
        raise RuntimeError(f"4c molecular-mean-field X2C generalized eigensolve failed: {type(exc).__name__}: {exc}") from exc
    C=np.asarray(C,complex)*_dsc[:,None]
    _ws=np.linalg.eigvalsh(_Ss); s4_scaled_cond=float(np.max(_ws)/max(float(np.min(_ws)),1e-300))
    order=np.argsort(np.real(eps))
    eps=np.real(eps[order]); C=np.asarray(C[:,order],complex)
    Cplus=C[:,-n2:]
    eps_minus=eps[:n2]
    eps_plus=eps[-n2:]
    if not (np.all(np.isfinite(eps_minus)) and np.all(np.isfinite(eps_plus))):
        raise RuntimeError("MMF-X2C 4c spectrum contains non-finite eigenvalues")
    # The positive/negative energy partition is a hard structural condition.
    gap=float(np.min(eps_plus)-np.max(eps_minus))
    gap_tol=float(getattr(args,"x2c_mmf_positive_negative_gap_tol",1e-8))
    if gap<=gap_tol:
        raise RuntimeError(f"MMF-X2C positive/negative spectral separation is unresolved: gap={gap:.6e}")
    # Cplus is Sh-normalized by scipy.linalg.eigh. Build the nonorthogonal 2c embedding
    # U = Cplus S2^(1/2), which exactly gives U^dagger S4 U = S2.
    S2_nr=np.asarray(mol.intor_symmetric("int1e_ovlp"),float)
    S2=scipy.linalg.block_diag(S2_nr,S2_nr).astype(complex)
    se,sv=np.linalg.eigh(0.5*(S2+S2.conj().T));
    if np.min(se)<=1e-12:
        raise RuntimeError(f"MMF-X2C 2c metric is singular/non-positive: min={np.min(se):.3e}")
    S2sqrt=(sv*np.sqrt(se))@sv.conj().T
    U=Cplus@S2sqrt
    metric_err=float(np.linalg.norm(U.conj().T@Sh@U-S2)/max(1.0,np.linalg.norm(S2)))
    if metric_err>float(getattr(args,"metric_tol",1e-10)):
        raise RuntimeError(f"MMF-X2C embedding metric defect={metric_err:.3e}")
    # X = C_S C_L^{-1}; R = C_L S2^(1/2), with Cplus = [I;X] C_L.
    Cl=Cplus[:n2,:]
    Cs=Cplus[n2:,:]
    if np.linalg.cond(Cl)>float(getattr(args,"x2c_mmf_large_component_cond_max",1e12)):
        raise RuntimeError(f"MMF-X2C large-component coefficient block is ill-conditioned: cond={np.linalg.cond(Cl):.3e}")
    X=np.linalg.solve(Cl.T, Cs.T).T
    R=Cl@S2sqrt
    # Positive-energy projector and density retention certificate.
    B=U@np.linalg.inv(S2sqrt)
    Pplus=B@B.conj().T@Sh
    proj_idem=float(np.linalg.norm(Pplus@Pplus-Pplus)/max(1.0,np.linalg.norm(Pplus)))
    proj_adj=float(np.linalg.norm(Pplus.conj().T@Sh-Sh@Pplus)/max(1.0,np.linalg.norm(Sh)))
    dm4_plus=Pplus@dm4@Pplus.conj().T
    # the AO-coefficient Frobenius norm ||D-D+|| is NOT a physical measure in a
    # non-orthogonal 4c spinor basis.  Near-linear dependencies of S4 (cond ~1e8-1e9 for
    # diffuse/polarized C,H bases) amplify SCF round-off along directions that carry no
    # charge in real space (pir/C4H4: AO defect 6.5e-8 while the metric-weighted defect is
    # 1.3e-11 and the negative-energy occupation is 1e-19).  The physical, basis-invariant
    # quantities are (i) the Hilbert-space (S^{1/2}-weighted) Frobenius defect of the
    # density operator and (ii) the electron number occupying the negative-energy branch,
    # Tr(C_-^H S D S C_-).  Both are gated; the AO number is reported as forensic data.
    discarded_ao=float(np.linalg.norm(dm4-dm4_plus)/max(1.0,np.linalg.norm(dm4)))
    _se4,_sv4=np.linalg.eigh(Sh)
    if float(np.min(_se4))<=0.0:
        raise RuntimeError(f"MMF-X2C 4c metric is not positive definite: min={float(np.min(_se4)):.3e}")
    _S4half=(_sv4*np.sqrt(_se4))@_sv4.conj().T
    _Dt=_S4half@dm4@_S4half
    _dDt=_S4half@(dm4-dm4_plus)@_S4half
    discarded=float(np.linalg.norm(_dDt)/max(1.0,np.linalg.norm(_Dt)))
    Cminus=np.asarray(C[:,:n2],complex)
    _SDS=Sh@dm4@Sh
    negative_energy_occupation=float(abs(np.trace(Cminus.conj().T@_SDS@Cminus).real))
    s4_cond=float(np.max(_se4)/np.min(_se4))
    density_tol=float(getattr(args,"x2c_mmf_density_retention_tol",2e-8))
    # The orthonormality of generalized eigenvectors, and with it the projector invariants,
    # is limited by eps*cond of the (scaled) metric; the gate is 1e-10 or ten times that
    # bound, whichever is larger.  A structural error (wrong metric, mixed bases) gives O(1).
    proj_tol=max(1e-10,10.0*np.finfo(float).eps*s4_scaled_cond)
    if proj_idem>proj_tol or proj_adj>proj_tol:
        raise RuntimeError(f"MMF-X2C positive-energy projector invariant failed: idem={proj_idem:.3e}, metric-adjoint={proj_adj:.3e} "
                           f"(tolerance {proj_tol:.1e}, scaled S4 cond {s4_scaled_cond:.2e})")
    log(f"MMF-X2C positive-energy retention: metric_defect={discarded:.3e} negative_energy_electrons={negative_energy_occupation:.3e} "
        f"ao_coefficient_defect={discarded_ao:.3e} (forensic; S4 cond={s4_cond:.3e}) tol={density_tol:.1e}", "X2C")
    if discarded>density_tol or negative_energy_occupation>density_tol:
        raise RuntimeError(f"MMF-X2C positive-energy retention defect: metric={discarded:.3e}, negative-energy electrons={negative_energy_occupation:.3e} exceed {density_tol:.3e}; refusing to alter QTAIM density")
    meta={
        "fock_transport_reused":bool(_reuse_fock and _cached_fock is not None and _cached_hash==_qtaim_array_sha256(dm4)),
        "schema":"qtaim-mmf-x2c-dcb-parent-v1",
        "parent_operator":"converged_4c_DHF_Fock",
        "parent_interaction":str(getattr(args,"dhf_interaction","breit")),
        "decoupling_type":"molecular_mean_field_positive_energy",
        "positive_energy_count":int(n2),
        "negative_energy_count":int(n2),
        "positive_negative_gap":gap,
        "fock_hermiticity_residual":f_ah,
        "metric_error":metric_err,
        "projector_idempotency":proj_idem,
        "projector_invariant_tolerance":proj_tol,
        "scaled_s4_condition_number":s4_scaled_cond,
        "projector_metric_adjoint_residual":proj_adj,
        "discarded_4c_density_fraction":discarded,
        "discarded_4c_density_fraction_measure":"S4^(1/2)-weighted Frobenius (Hilbert-space operator norm)",
        "discarded_4c_density_fraction_ao_coefficient_forensic":discarded_ao,
        "negative_energy_electron_occupation":negative_energy_occupation,
        "s4_condition_number":s4_cond,
        "density_retention_gate_pass":bool(discarded<=density_tol and negative_energy_occupation<=density_tol),
        "includes_parent_mean_field_relativistic_interaction":True,
        "note":"The decoupling is built from the converged molecular 4c Fock, so the selected DC/DCG/DCB mean-field interaction is present in the parent operator. QTAIM uses the reconstructed physical 4c charge density, not a naive scalar 2c density."
    }
    if artifacts is not None:
        np.save(artifacts/"x2c_mmf_positive_energy_U.npy",U)
        np.save(artifacts/"x2c_mmf_parent_fock_4c.npy",F4)
        np.save(artifacts/"x2c_mmf_parent_spectrum.npy",eps)
        write_json(artifacts/"x2c_mmf_decoupling.json",meta)
    return U,X,R,S2,Sh,float(metric_err),meta

def _relativistic_density_completeness_gate(mol, args, dhf_mf, artifacts=None, phase="pre_qtaim"):
    """Fail-closed contract for the authoritative relativistic QTAIM density.

    The production target is the converged 4c Dirac-Coulomb-Breit (DCB) state.  ORCA
    source orbitals are an initial guess only.  Within the frequency-independent,
    no-pair DCB model this gate requires all terms exposed by the 4c backend that are
    needed for the electronic state: one-electron Dirac scalar/SOC physics, Coulomb,
    Gaunt and Breit gauge/retardation, including the SSSS channel.  Genuine QED
    radiative and virtual-pair corrections are explicitly tracked as *outside* DCB and
    cannot be silently claimed as present.
    """
    interaction=str(getattr(args,"dhf_interaction","breit")).lower()
    converged=bool(getattr(dhf_mf,"converged",False))
    with_gaunt=bool(getattr(dhf_mf,"with_gaunt",False))
    with_breit=bool(getattr(dhf_mf,"with_breit",False))
    with_ssss=bool(getattr(dhf_mf,"with_ssss",False))
    if interaction=="breit" and converged:
        _dm_audit=np.asarray(dhf_mf.make_rdm1(),complex)
        # This audit belongs to the persistent DCB/SFC product, not to a
        # versioned QTAIM run. Reusing a converged DCB state must not trigger
        # four fresh get_veff() operator-family evaluations merely because the
        # QTAIM motor version changed.
        _persistent_scf_artifacts = getattr(args, "_qtaim_scf_artifacts", None)
        if _persistent_scf_artifacts:
            _cache_path = Path(_persistent_scf_artifacts) / "dcb_operator_activation_audit.json"
        else:
            _cache_path = (Path(artifacts)/"dcb_operator_activation_audit.json") if artifacts is not None else None
        _cache_ok=False
        if _cache_path is not None and bool(getattr(args,"qtaim_dcb_activation_audit_cache",True)) and _cache_path.exists():
            try:
                _cached=json.loads(_cache_path.read_text(encoding="utf-8"))
                _source_sha=_qtaim_file_sha256(getattr(dhf_mod,"__file__",None))
                _scf_identity=_qtaim_scf_cache_identity(mol,args)
                _cache_ok=bool(_cached.get("status")=="PASS" and
                    _cached.get("density_hash")==_qtaim_array_sha256(_dm_audit) and
                    _cached.get("pyscf_dhf_source_sha256")==_source_sha and
                    _cached.get("scf_engine_source_signature")==_scf_identity.get("scf_engine_source_signature") and
                    _cached.get("molecule_fingerprint")==_scf_identity.get("molecule_fingerprint") and
                    _cached.get("model")==_scf_identity.get("model") and
                    str(_cached.get("phase"))==str(phase) and
                    str(_cached.get("requested_interaction"))=="breit")
                if _cache_ok:
                    activation_audit=_cached
                    activation_audit["cache_reused"]=True
                    log(f"DCB operator activation audit: exact-compatible artifact reused ({_cache_path.name})","CHECKPOINT")
            except Exception:
                _cache_ok=False
        if not _cache_ok:
            activation_audit=_dcb_operator_activation_audit(
                mol,args,dhf_mf,_dm_audit,
                _persistent_scf_artifacts if _persistent_scf_artifacts else artifacts,
                phase=phase
            )
            activation_audit["cache_reused"]=False
            try:
                _scf_identity=_qtaim_scf_cache_identity(mol,args)
                activation_audit["scf_cache_schema"]=SCF_CACHE_SCHEMA
                activation_audit["scf_engine_source_signature"]=_scf_identity.get("scf_engine_source_signature")
                activation_audit["molecule_fingerprint"]=_scf_identity.get("molecule_fingerprint")
                activation_audit["model"]=_scf_identity.get("model")
            except Exception as _scf_id_exc:
                log(f"DCB activation audit persistent identity unavailable: {type(_scf_id_exc).__name__}: {_scf_id_exc}","WARN")
    else:
        activation_audit={
            "schema":"qtaim-dcb-operator-activation-audit-v1",
            "phase":str(phase),
            "status":"NOT_RUN",
            "reason":"requires converged DCB production target",
        }
        if artifacts is not None:
            write_json(Path(artifacts)/"dcb_operator_activation_audit.json",activation_audit)
    report={
        "schema":"qtaim-relativistic-density-completeness-v1",
        "phase":str(phase),
        "production_target":"Dirac-Coulomb-Breit_4c_no_pair_frequency_independent",
        "status_scope":"COMPLETE_WITHIN_DCB_NO_PAIR_NONRADIATIVE_SCOPE",
        "source_orca_role":"initial_guess_only",
        "fresh_4c_scf_required":not bool(getattr(dhf_mf,"_qtaim_from_persistent_cache",False)),
        "fresh_4c_scf_converged":converged,
        "validated_4c_scf_converged":converged,
        "persistent_cache_reused":bool(getattr(dhf_mf,"_qtaim_from_persistent_cache",False)),
        "dhf_interaction_requested":interaction,
        "dhf_backend_class":type(dhf_mf).__name__,
        "with_gaunt":with_gaunt,
        "with_breit":with_breit,
        "with_ssss":with_ssss,
        "one_electron_dirac_scalar_relativistic":True,
        "one_electron_soc":True,
        "two_electron_coulomb":True,
        "two_electron_breit_transverse":bool(with_breit),
        "two_electron_gaunt_magnetic":bool(with_gaunt),
        "two_electron_retardation_gauge":bool(with_breit),
        "two_electron_spin_spin":bool(with_gaunt or with_breit),
        "two_electron_spin_same_orbit":bool(with_gaunt or with_breit),
        "two_electron_spin_other_orbit":bool(with_gaunt or with_breit),
        "two_electron_orbit_orbit":bool(with_gaunt or with_breit),
        "two_electron_soc_representation":"contained_in_4c_DCB_parent_mean_field",
        "explicit_2e_picture_change_operator_in_authoritative_density":False,
        "positive_energy_decoupling_required":True,
        "physical_4c_charge_reconstruction_required":True,
        "qed_radiative_self_energy":False,
        "qed_vacuum_polarization":False,
        "qed_virtual_pair_effects":False,
        "frequency_dependent_beyond_breit_photon_exchange":False,
        "finite_nucleus_model":str(getattr(args,"target_nuclear_model","unknown")),
        "double_counting_protection":"No post-hoc 2e-SOC/PCE term is added to a DCB-parent physical 4c charge density.",
        "operator_activation_audit":activation_audit,
        "operator_activation_audit_status":str(activation_audit.get("status","UNKNOWN")),
    }
    # DCB is the production completeness target.  DC/DCG are retained for controlled
    # sensitivity studies but are not allowed to pass the production completeness gate.
    report["dcb_complete_gate_pass"]=bool(
        interaction=="breit" and converged and with_breit and with_gaunt and with_ssss
        and str(activation_audit.get("status","NOT_RUN")) == "PASS"
    )
    report["qed_status"]="OUTSIDE_DCB_SCOPE"
    write_json(Path(artifacts)/"relativistic_density_completeness.json",report) if artifacts is not None else None
    # Keep a small run-local pointer/provenance record, while the expensive
    # activation audit itself remains persistent under SCF/DCB.
    if artifacts is not None:
        try:
            persistent_ptr = Path(getattr(args, "_qtaim_scf_artifacts", "")) / "dcb_operator_activation_audit.json"
            if persistent_ptr.exists():
                _atomic_write_json(
                    Path(artifacts) / "dcb_operator_activation_audit_pointer.json",
                    {"persistent_path": str(persistent_ptr.resolve()),
                     "cache_reused": bool(activation_audit.get("cache_reused", False)),
                     "density_hash": activation_audit.get("density_hash"),
                     "status": activation_audit.get("status")}
                )
        except Exception as _ptr_exc:
            log(f"DCB activation audit pointer unavailable: {type(_ptr_exc).__name__}: {_ptr_exc}", "WARN")
    # An explicitly requested Dirac-Coulomb or Dirac-Coulomb-Gaunt reference is a
    # deliberate sensitivity study (e.g. the Breit contribution, or a cheaper test of a
    # large open shell): it is allowed, labelled as such in the log and in
    # relativistic_density_completeness.json, and never reported as the DCB result.
    report["sensitivity_model"]=bool(interaction in {"coulomb","gaunt"} and converged)
    if report["sensitivity_model"]:
        log(f"QTAIM reference is the explicitly requested DIRAC-{interaction.upper()} sensitivity model "
            "(not the production DCB reference); all properties refer to this model","WARN")
    if bool(getattr(args,"strict",False)) and not report["dcb_complete_gate_pass"] and not report["sensitivity_model"]:
        fail(
            "Authoritative relativistic QTAIM density completeness gate failed: "
            f"requested={interaction}, converged={converged}, with_gaunt={with_gaunt}, "
            f"with_breit={with_breit}, with_ssss={with_ssss}. "
            "Production QTAIM requires a validated converged 4c DCB reference; a compatible persistent cache is valid and avoids rerunning SCF. "
            "DC/DCG remain sensitivity models, not the complete production reference."
        )
    return report


def _qtaim_ias_integrated_geometry_forensics_selftest(strict=True):
    """Hermetic suite for integrated IAS geometry diagnosis."""
    try:
        ntheta=4; nlev=2
        V=np.asarray([
            [0.,0.,0.],
            [1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.],
            [2.,0.,0.],[-1.,2.,0.],[-2.,0.,0.],[0.,-2.,0.],
        ],float)
        # Construct the exact fan+strip layout and then inject a side-quad degeneracy.
        T=_ias_build_bcp_triangle_connectivity(ntheta,nlev,True,None)
        before=T.copy()
        # Force the first side quad to contain collinear [a,b,c].
        Tbad=T.copy()
        # Quad 0 uses vertices (1,2,6,5): make a,b,c collinear by moving c.
        Vbad=V.copy()
        Vbad[6]=[-1.,2.,0.]
        for p in (Vbad[1],Vbad[2],Vbad[6]):
            pass
        forensic_before=_qtaim_ias_mesh_degeneracy_forensics(Vbad,Tbad,ntheta,nlev,True,None,1e-14)
        repaired,repair_diag=_qtaim_repair_degenerate_side_quad_diagonals(
            Vbad,Tbad,ntheta,nlev,True,None,1e-14
        )
        forensic_after=_qtaim_ias_mesh_degeneracy_forensics(Vbad,repaired,ntheta,nlev,True,None,1e-14)

        # Separate fan-degeneracy fixture: collapse one fan vertex onto the BCP center.
        Vfan=V.copy(); Vfan[1]=[0.,0.,0.]
        forensic_fan=_qtaim_ias_mesh_degeneracy_forensics(Vfan,before,ntheta,nlev,True,None,1e-14)

        class A: pass
        a=A(); a.qtaim_mesh_zero_area_tol=1e-14
        mesh={
            "vertices":repaired.tolist(),
            "triangles":repaired.tolist(),  # deliberately not used for cardinality assertions below
            "angular_points":4,
            "radial_levels":2,
            "periodic_closed":True,
            "proaim_initial_trajectories":4,
            "proaim_inserted_trajectories":0,
            "proaim_observed_total_trajectory_records":4,
            "proaim_rcp_special_seed_count":0,
            "proaim_rcp_conditioned":False,
        }
        # Preflight should see the malformed placeholder as a topology input failure;
        # its role here is contract exercise, not scientific acceptance.
        checks={
            "before_has_side_degeneracy": int(forensic_before.get("side_zero_area_triangles",0))>=1,
            "repair_candidate_visible": int(repair_diag.get("candidates",0))>=1,
            "repair_unresolved_is_explicit": "unresolved_records" in repair_diag,
            "after_no_side_degeneracy": int(forensic_after.get("side_zero_area_triangles",0))==0,
            "fan_degeneracy_distinguished": int(forensic_fan.get("fan_zero_area_triangles",0))>=1,
            "fan_and_side_are_distinct": (
                forensic_before.get("fan_zero_area_triangles",0) < forensic_before.get("zero_area_triangles",0)
                or forensic_fan.get("fan_zero_area_triangles",0)>0
            ),
            "endpoint_gap_is_diagnostic_only": "outer_endpoint_gap" in forensic_after,
        }
        failures=[k for k,v in checks.items() if not v]
        out={
            "schema":"qtaim-ias-integrated-geometry-forensics-v1",
            "status":"PASS" if not failures else "FAIL",
            "checks":checks,
            "before":forensic_before,
            "repair":repair_diag,
            "after":forensic_after,
            "fan_fixture":forensic_fan,
            "failures":failures,
        }
    except Exception as exc:
        out={"schema":"qtaim-ias-integrated-geometry-forensics-v1","status":"FAIL",
             "checks":{},"failures":[f"{type(exc).__name__}:{exc}"]}
    if strict and out["status"]!="PASS":
        raise RuntimeError(f"QTAIM IAS integrated geometry forensics selftest failed: {out}")
    return out


def _qtaim_bcp_nested_event_single_pass_selftest(strict=True):
    """Numerical proof that nested BCP event radii share one trajectory per lane."""
    class _CountingGaussianField:
        def __init__(self):
            self.calls=0
            self.points=0
        def gradient_values(self,p):
            self.calls+=1
            p=np.asarray(p,float)
            self.points+=len(p)
            r=np.sum(p*p,axis=1)
            rho=np.exp(-r)
            return rho,-2.0*p*rho[:,None]
    class _Args:
        qtaim_bcp_path_max_steps=4000
        qtaim_bcp_path_max_arclength=20.0
        qtaim_bcp_path_atol=1e-8
        qtaim_bcp_path_rtol=1e-6
        qtaim_bcp_path_h0=0.08
        qtaim_bcp_path_hmin=5e-5
        qtaim_bcp_path_hmax=0.25
        gradient_floor=1e-12
    field=_CountingGaussianField()
    X=np.array([[0.8,0.12,0.0],[0.8,-0.12,0.0],[0.8,0.0,0.12],[0.8,0.0,-0.12]],float)
    A=np.array([[0.0,0.0,0.0]],float)
    radii=[0.16,0.08,0.04,0.02]
    results,attempts=_trace_bcp_event_batch(field,X,A,_Args(),radii)
    checks={
        "all_certified": all(bool(r.get("event_certified",False)) for r in results),
        "same_canonical_atom": all(int(r.get("atom",-1))==0 for r in results),
        "nested_single_pass_marker": all(bool(r.get("nested_event_single_pass",False)) for r in results),
        "all_four_event_radii_present": all(len(a)==4 for a in attempts),
        "density_monotonicity": all(all(bool(e.get("monotonic_density",False)) for e in a) for a in attempts),
        "sphere_crossings_bracketed": all(all(bool(e.get("sphere_crossing_bracketed",False)) for e in a) for a in attempts),
        "bounded_field_work": field.calls <= 24,
    }
    out={"schema":"qtaim-bcp-nested-event-single-pass-v1",
         "status":"PASS" if all(checks.values()) else "FAIL",
         "checks":checks,"failures":[k for k,v in checks.items() if not v],
         "lanes":int(len(X)),"event_radii":radii,
         "field_calls":int(field.calls),"field_points":int(field.points),
         "max_steps":[int(r.get("steps",0) or 0) for r in results],
         "event_counts":[int(r.get("event_convergence_count",0) or 0) for r in results]}
    if strict and out["status"]!="PASS": raise RuntimeError(str(out))
    return out
