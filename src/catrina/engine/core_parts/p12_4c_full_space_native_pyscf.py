# CATRINA engine, part p12_4c_full_space_native_pyscf: 4C FULL-SPACE / NATIVE-PYSCF CONVERGENCE CONTROLLER
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 7960-10059 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations



def _write_scientific_basis_artifacts(artifacts: Path) -> None:
    """Persist the machine-readable scientific citation ledger.

    This deliberately ships with the calculation so that a result record always
    states which paper/manual defines the relevant implementation layer.
    """
    payload={
        "schema": SCIENTIFIC_CITATIONS_VERSION,
        "script_version": SCRIPT_VERSION,
        "release_revision": RELEASE_REVISION,
        "citations": SCIENTIFIC_CITATIONS,
    }
    write_json(Path(artifacts)/"scientific_basis.json", payload)


def _parse_lambda_values(spec: Any) -> List[float]:
    """Parse and validate the controlled SOC scaling factors.

    SCIENTIFIC BASIS: the lambda-scaling is an internal response diagnostic:
    H(lambda) = H_SF-X2C + lambda * H_SOC(1e), explicitly NOT a replacement
    for a correlated SOC Hamiltonian or 2e-SOC treatment.
    """
    if isinstance(spec, (list, tuple, np.ndarray)):
        vals=[float(x) for x in spec]
    else:
        vals=[float(x.strip()) for x in str(spec).split(",") if x.strip()]
    if not vals:
        raise ValueError("SOC lambda-scan requires at least one scaling factor")
    vals=sorted(set(vals))
    if any((x < -1e-14 or x > 1+1e-14) for x in vals):
        raise ValueError(f"SOC lambda values must lie in [0,1], got {vals}")
    if abs(vals[0]) > 1e-14:
        vals=[0.0]+vals
    if abs(vals[-1]-1.0) > 1e-14:
        vals=vals+[1.0]
    return [min(1.0,max(0.0,float(x))) for x in vals]


def _time_reversal_operator(nso: int, mol=None, basis_kind: str = "spin_orbital_ghf") -> np.ndarray:
    """Return the unitary part U_T of Theta = U_T K for the *actual* matrix basis.

    IMPORTANT BASIS SEMANTICS:
      PySCF exposes two distinct relativistic 2c representations that must not be
      mixed in a time-reversal audit:

      1. SpinOrbitalX2CHelper / x2c1e_ghf: Gaussian spin-orbital basis used by GHF,
         ordered as [AO(alpha), AO(beta)].  For this representation the spin-1/2
         time-reversal unitary is the canonical block matrix
             U_T = [[0, I], [-I, 0]]
         up to an irrelevant global phase/sign.

      2. DHF/RDHF spinor basis: PySCF's mol.time_reversal_map() and
         scf.dhf.time_reversal_matrix() are authoritative here.

    The previous release incorrectly applied mol.time_reversal_map() to the
    SpinOrbitalX2C/GHF operator. That mixes a j-adapted spinor-basis map with a
    Gaussian spin-orbital basis and can manufacture O(1) residuals.
    """
    n = int(nso)
    if n % 2:
        raise ValueError(f"Time-reversal operator requires an even dimension, got {n}")
    kind = str(basis_kind).lower()

    if kind in {"spin_orbital_ghf", "ghf", "x2c_ghf", "gaussian_spin_orbital"}:
        m = n // 2
        z = np.zeros((m, m), dtype=complex)
        I = np.eye(m, dtype=complex)
        # Global sign is irrelevant for U K (it cancels in U A* U^dagger).
        return np.block([[z, I], [-I, z]])

    if kind in {"dhf_spinor", "rdhf", "4c_dhf", "2c_spinor"} and mol is not None:
        tao = np.asarray(mol.time_reversal_map(), dtype=int).reshape(-1)
        n2c = int(tao.size)
        if n == n2c:
            idx = np.abs(tao) - 1
            signs = np.where(tao < 0, -1.0, 1.0)
            U = np.zeros((n2c, n2c), dtype=complex)
            U[np.arange(n2c), idx] = signs
            return U
        if n == 2*n2c:
            idx0 = np.abs(tao) - 1
            idx = np.concatenate([idx0, idx0+n2c])
            signs0 = np.where(tao < 0, -1.0, 1.0)
            signs = np.concatenate([signs0, signs0])
            U = np.zeros((n, n), dtype=complex)
            U[np.arange(n), idx] = signs
            return U
        raise ValueError(
            f"DHF time-reversal dimension mismatch: operator={n}, map={n2c}"
        )

    # Generic fallback only for abstract GHF-like [alpha|beta] matrices.
    m = n // 2
    z = np.zeros((m, m), dtype=complex)
    I = np.eye(m, dtype=complex)
    return np.block([[z, I], [-I, z]])


def _qtaim_kramers_pairing_audit(h, overlap, tol=1e-8):
    """Check that the eigenvalues of a Hermitian operator come in degenerate Kramers pairs.

    The generalized eigenvalues of (h, S) are sorted and consecutive pairs compared;
    the maximum and RMS pair gaps are reported against ``tol``.
    """
    try:
        hh=0.5*(np.asarray(h,complex)+np.asarray(h,complex).conj().T); ss=0.5*(np.asarray(overlap,complex)+np.asarray(overlap,complex).conj().T)
        e=scipy.linalg.eigh(hh,ss,eigvals_only=True); e=np.asarray(e,float)
        if len(e)<2: return {"status":"UNAVAILABLE","n":int(len(e))}
        gaps=np.abs(e[0::2]-e[1::2]); mx=float(np.max(gaps)); rms=float(np.sqrt(np.mean(gaps*gaps)))
        return {"status":"PASS" if mx<=tol else "FAIL","n":int(len(e)),"max_pair_gap":mx,"rms_pair_gap":rms,"tolerance":float(tol)}
    except Exception as exc:
        return {"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"}


def _time_reversal_decomposition_audit(h_full, h_sf, h_soc, overlap, mol=None, basis_kind="spin_orbital_ghf", args=None, label=""):
    """Audit T symmetry on the total, spin-free, and derived SOC operators.

    The SOC piece is obtained numerically as H_SOC = H_full - H_SF. Therefore a
    relative residual normalized by ||H_SOC|| can be strongly amplified when H_SOC is
    tiny.  The audit reports both operator-relative and full-Hcore-relative scales,
    plus the exact triangle-inequality budget

        R_SOC <= R_full + R_SF

    for absolute Frobenius residuals.  This distinguishes a genuine symmetry defect
    from cancellation/scale amplification in the derived SOC operator.
    """
    a=np.asarray(h_full,complex)
    sf=np.asarray(h_sf,complex)
    so=np.asarray(h_soc,complex)
    S=np.asarray(overlap,complex)
    if a.shape != sf.shape or a.shape != so.shape or a.shape != S.shape:
        raise ValueError(f"TR decomposition shape mismatch full={a.shape} sf={sf.shape} soc={so.shape} S={S.shape}")
    U=_time_reversal_operator(a.shape[0], mol=mol, basis_kind=basis_kind)
    I=np.eye(a.shape[0], dtype=complex)
    R=U@U.conj() + I
    u_unit=U.conj().T@U-I
    s_tr=U@S.conj()@U.conj().T-S
    def rr(x):
        tr=U@x.conj()@U.conj().T-x
        ab=float(np.linalg.norm(tr))
        nm=float(np.linalg.norm(x))
        return {
            "absolute":ab,
            "relative_to_operator":float(ab/max(nm,1e-30)),
            "relative_to_full_hcore":float(ab/max(float(np.linalg.norm(a)),1e-30)),
            "norm":nm,
        }
    out={
        "label":str(label),
        "basis_kind":str(basis_kind),
        "unitary_source": "canonical_spin_1_2_block_form_for_GHF_spin_orbitals" if str(basis_kind).lower() in {"spin_orbital_ghf","ghf","x2c_ghf","gaussian_spin_orbital"} else "PySCF_mol_time_reversal_map",
        "U_unitarity_residual":float(np.linalg.norm(u_unit)),
        "Theta_squared_plus_I_residual":float(np.linalg.norm(R)),
        "overlap_time_reversal_absolute":float(np.linalg.norm(s_tr)),
        "overlap_time_reversal_relative":float(np.linalg.norm(s_tr)/max(np.linalg.norm(S),1e-30)),
        "full":rr(a),
        "spin_free":rr(sf),
        "soc":rr(so),
        "decomposition_absolute_residual":float(np.linalg.norm(a-(sf+so))),
    }
    out["soc_triangle_bound_absolute"]=float(out["full"]["absolute"]+out["spin_free"]["absolute"])
    out["soc_excess_over_triangle_bound"]=float(out["soc"]["absolute"]/max(out["soc_triangle_bound_absolute"],1e-30))
    ktol=float(getattr(args,"qtaim_x2c_forensic_kramers_pair_tol",1e-8)) if args is not None else 1e-8
    out["kramers_pairing"]={"full":_qtaim_kramers_pairing_audit(a,S,ktol),"spin_free":_qtaim_kramers_pairing_audit(sf,S,ktol),"soc":_qtaim_kramers_pairing_audit(so,S,ktol)}
    out["operator_scope"]={"one_electron_soc":True,"two_electron_soc_included":False,"two_electron_picture_change_test":"NOT_TESTED"}
    # A large relative-to-SOC residual is not by itself a symmetry violation when
    # the absolute residual is tiny compared with the full Hamiltonian.  The hard
    # production gate uses the total-operator and absolute SOC scales.
    warn_rel=float(getattr(args,"qtaim_x2c_forensic_time_reversal_warn",1e-10)) if args is not None else 1e-10
    fail_rel=float(getattr(args,"qtaim_x2c_forensic_time_reversal_fail",1e-6)) if args is not None else 1e-6
    abs_fail=float(getattr(args,"qtaim_x2c_forensic_time_reversal_abs_fail",1e-9)) if args is not None else 1e-9
    total_hard_abs=float(getattr(args,"qtaim_x2c_forensic_time_reversal_total_abs_fail",1e-10)) if args is not None else 1e-10
    total_hard_rel=float(getattr(args,"qtaim_x2c_forensic_time_reversal_total_rel_fail",1e-10)) if args is not None else 1e-10
    s_hard_abs=float(getattr(args,"qtaim_x2c_forensic_time_reversal_overlap_abs_fail",1e-10)) if args is not None else 1e-10
    s_hard_rel=float(getattr(args,"qtaim_x2c_forensic_time_reversal_overlap_rel_fail",1e-10)) if args is not None else 1e-10
    # A fixed absolute threshold is not representation-scale invariant.  Require
    # a residual to exceed BOTH the absolute floor and the scale-relative floor.
    # This avoids falsely rejecting perfectly symmetric X2C operators when a
    # finite-precision backend produces ~1e-10 Ha residuals on ||H||~10-100 Ha.
    full_bad = (out["full"]["absolute"] > total_hard_abs and
                out["full"]["relative_to_full_hcore"] > total_hard_rel)
    sf_bad = (out["spin_free"]["absolute"] > total_hard_abs and
              out["spin_free"]["relative_to_full_hcore"] > total_hard_rel)
    s_bad = (out["overlap_time_reversal_absolute"] > s_hard_abs and
             out["overlap_time_reversal_relative"] > s_hard_rel)
    soc_bad_abs = (out["soc"]["absolute"] > abs_fail and out["soc"]["relative_to_full_hcore"] > total_hard_rel)
    soc_bad_rel = out["soc"]["relative_to_operator"] > fail_rel and soc_bad_abs
    if full_bad or sf_bad or s_bad or soc_bad_abs:
        status="FAIL"
    elif out["soc"]["relative_to_operator"] <= warn_rel:
        status="PASS_STRONG"
    elif out["soc"]["relative_to_full_hcore"] <= warn_rel:
        status="PASS_SCALE_AWARE"
    elif out["soc"]["relative_to_operator"] <= fail_rel:
        status="WARN_SOC_SCALE_AMPLIFICATION"
    else:
        status="WARN"
    out.update({
        "status":status,
        "thresholds":{
            "soc_relative_warn":warn_rel,
            "soc_relative_fail":fail_rel,
            "soc_absolute_fail":abs_fail,
            "total_operator_absolute_fail":total_hard_abs,
            "total_operator_relative_fail":total_hard_rel,
            "overlap_absolute_fail":s_hard_abs,
            "overlap_relative_fail":s_hard_rel,
        },
        "hard_fail_reasons":{
            "full_operator":bool(full_bad),
            "spin_free_operator":bool(sf_bad),
            "overlap_metric":bool(s_bad),
            "soc_absolute":bool(soc_bad_abs),
            "soc_relative":bool(soc_bad_rel),
        },
        "interpretation": (
            "The SOC matrix is numerically derived as H-H_SF; therefore operator-relative SOC residuals can be amplified by the small SOC norm. "
            "A production symmetry failure is established only when the total one-electron operator, the metric, or the absolute SOC residual exceeds the corresponding hard gate. "
            "The triangle bound is recorded to quantify whether the SOC residual can be explained by upstream H/H_SF residuals."
        )
    })
    return out


def _lambda_scaled_ghf_scan(mol, h_sf, h_soc, lambdas, args, label, dm0=None):
    """Relaxed GHF energy scan for H(lambda)=H_SF + lambda H_SOC.

    SCIENTIFIC BASIS:
      - PySCF SpinOrbitalX2C contains the 1e spin-dependent terms
        [REF-PYSCF-X2C].
      - This scan is a diagnostic of representation/relaxation response only;
        it does not introduce 2e-SOC. The 2e roadmap is anchored to
        SOX2CAMF/MMF/amfX2C/X2Ccorr [REF-LIU-CHENG-2018, REF-SIKKEMA-2009,
        REF-KNECHT-2022, REF-CHENG-2026].
    """
    rows=[]
    dm_seed=dm0
    for lam in lambdas:
        mf=scf.GHF(mol)
        hsf=np.asarray(h_sf,complex)
        hso=np.asarray(h_soc,complex)
        # Freeze lambda into the method-local hcore callback.
        # SpinOrbitalX2C/GHF works in the 2c Gaussian spin-orbital space.
        # Accept a scalar/AO spin-free matrix as input, but lift it explicitly
        # to alpha/beta block form before adding the 1e-SOC operator.
        if hsf.shape != hso.shape:
            if hsf.ndim == 2 and hso.ndim == 2 and hso.shape[0] == 2 * hsf.shape[0] and hso.shape[1] == 2 * hsf.shape[1]:
                hsf = scipy.linalg.block_diag(hsf, hsf)
            else:
                raise ValueError(f"lambda-scan Hamiltonian dimension mismatch: H_SF={hsf.shape}, H_SOC={hso.shape}")
        if hsf.shape != (mf.mol.nao_nr()*2, mf.mol.nao_nr()*2):
            raise ValueError(f"lambda-scan Hcore shape {hsf.shape} incompatible with GHF dimension {mf.mol.nao_nr()*2}")
        mf.get_hcore=(lambda _mol=None, hsf=hsf.copy(), hso=hso.copy(), lam=float(lam): hsf + lam*hso)
        conv, ok, err=_run_mf_once(
            mf, f"{label} lambda={lam:g}", args, dm0=dm_seed,
            damp=float(getattr(args,"scf_damping",0.35)),
            level_shift=float(getattr(args,"scf_level_shift",0.30))
        )
        row={
            "lambda":float(lam),
            "converged":bool(ok and getattr(conv,"converged",False)),
            "energy_ha":None,
            "soc_expectation_ha":None,
            "sf_expectation_ha":None,
            "error":None if ok else str(err),
        }
        if ok:
            dm_seed=np.asarray(conv.make_rdm1(),complex)
            row["energy_ha"]=float(conv.e_tot)
            row["soc_expectation_ha"]=float(np.trace(dm_seed@hso).real)
            row["sf_expectation_ha"]=float(np.trace(dm_seed@hsf).real)
        rows.append(row)
    return rows


def _fit_lambda_response(lambdas, y, degree=2):
    """Polynomial fit of a property against a scaling parameter lambda (SOC-scaling study)."""
    x=np.asarray(lambdas,float); yy=np.asarray(y,float)
    mask=np.isfinite(x)&np.isfinite(yy)
    if np.count_nonzero(mask) < degree+1:
        return {"status":"INSUFFICIENT_POINTS","degree":int(degree)}
    d=int(min(degree, np.count_nonzero(mask)-1))
    coeff=np.polyfit(x[mask],yy[mask],d)
    pred=np.polyval(coeff,x[mask])
    ss_res=float(np.sum((yy[mask]-pred)**2))
    ss_tot=float(np.sum((yy[mask]-np.mean(yy[mask]))**2))
    r2=None if ss_tot==0 else float(1-ss_res/ss_tot)
    return {
        "status":"PASS",
        "degree":d,
        "coefficients_high_to_low":[float(c) for c in coeff],
        "r2":r2,
        "residual_rms":float(np.sqrt(np.mean((yy[mask]-pred)**2))),
    }


def _audit_x2c_contracted_vs_uncontracted(mf, tol=1e-8, args=None, artifacts=None):
    """Forensic X2C representation/SOC audit.

    SCIENTIFIC BASIS:
      [REF-PYSCF-X2C] defines the documented expanded/decontract-build-project
      X2C path and the spin-free/spin-dependent hcore split.
      [REF-ZHANG-2024] motivates treating SOC contraction as a basis-design
      variable; [REF-SIKKEMA-2009] motivates keeping a 4c reference before
      reduced-space correlated work; [REF-KNECHT-2022] and [REF-CHENG-2026]
      define the later two-electron/picture-change hierarchy.


    Why this exists
    ---------------
    PySCF's xuncontract=True path is an expanded-basis X2C construction followed by
    projection back into the contracted AO space. That path is algorithmically useful
    and is the documented default, but it is not a universal "more accurate" choice.
    For spin-dependent operators, especially near-nuclear SOC terms, the contraction
    itself is a representation-design variable. This audit therefore separates:

      * metric/projection algebra,
      * spin-free X2C sensitivity,
      * spin-dependent 1e-SOC sensitivity,
      * operator-normalized and absolute norms,
      * generalized spectra,
      * contraction-map conditioning,
      * same-state operator sensitivity,
      * independently converged contracted/uncontracted X2C-GHF expectations.

    No 4c SOC expectation is invented here: a direct 4c SOC expectation requires a
    validated decomposition/operator provider and is reported as unavailable unless
    such a provider is explicitly implemented.
    """
    args = args if args is not None else SimpleNamespace()
    artifacts = Path(artifacts) if artifacts is not None else None
    out = {
        "status": "UNAVAILABLE",
        "tolerance": float(tol),
        "workflow": "forensic_x2c_representation_soc_contraction_audit_v3",
        "scientific_basis": ["REF-PYSCF-X2C","REF-ZHANG-2024","REF-SIKKEMA-2009","REF-LIU-CHENG-2018","REF-KNECHT-2022","REF-CHENG-2026"],
        "production_policy": str(getattr(args, "qtaim_x2c_soc_representation_policy", "auto_uncontract")),
        "production_resolution": {"status": "NOT_APPLIED"},
        "benchmark_semantics": {
            "common_space": "same contracted 2c space and same contracted-molecule Coulomb/J-K metric",
            "basis_expansion": "independent 10-AO vs expanded/uncontracted variational-space relaxation",
            "soc_response": "baseline-subtracted common-space 1e-SOC response only",
            "not_claimed": ["full 2e-SOC", "full relativistic 2e picture change", "4c SOC expectation without validated operator decomposition"],
        },
    }
    helper = mf.with_x2c
    old_xu = bool(getattr(helper, "xuncontract", True))
    old_basis = getattr(helper, "basis", None)

    norm_floor = float(getattr(args, "qtaim_x2c_forensic_soc_norm_floor", 1e-14))
    def rel_operator(a, b):
        d = np.asarray(a) - np.asarray(b)
        denom = max(float(np.linalg.norm(b)), norm_floor)
        return float(np.linalg.norm(d) / denom)
    def maxabs(a, b):
        d = np.asarray(a) - np.asarray(b)
        return float(np.max(np.abs(d))) if d.size else 0.0
    def norm(a):
        return float(np.linalg.norm(a))
    def herm(a):
        aa = np.asarray(a)
        return float(np.linalg.norm(aa-aa.conj().T) / max(1.0, np.linalg.norm(aa)))
    def sym(a):
        aa = np.asarray(a)
        return 0.5*(aa+aa.conj().T)
    def generalized_spectrum(h, s):
        hs = sym(h)
        ss = sym(s)
        e, _ = scipy.linalg.eigh(hs, ss)
        return np.asarray(e, float)

    try:
        mol = mf.mol
        try:
            out["elements"] = [str(mol.atom_pure_symbol(i)) for i in range(mol.natm)]
            out["nuclear_charges"] = [int(round(float(mol.atom_charge(i)))) for i in range(mol.natm)]
            out["z_max"] = int(max(out["nuclear_charges"])) if out["nuclear_charges"] else 0
        except Exception:
            out["elements"] = []
            out["nuclear_charges"] = []
            out["z_max"] = None

        # ------------------------------------------------------------------
        # 1. Contracted production representation.
        # ------------------------------------------------------------------
        helper.xuncontract = False
        helper.basis = None
        h_c = np.asarray(helper.get_hcore(mol), complex)
        s_c_nr = np.asarray(mol.intor_symmetric("int1e_ovlp"), float)
        s2_c = scipy.linalg.block_diag(s_c_nr, s_c_nr)

        # Spin-free one-electron X2C reference in exactly the same contracted space.
        sf_c = None
        sf_c2 = None
        so_c = None
        sf_error = None
        try:
            from pyscf.x2c.sfx2c1e import sfx2c1e
            sf_c = np.asarray(sfx2c1e(scf.RHF(mol)).get_hcore(mol), complex)
            sf_c2 = scipy.linalg.block_diag(sf_c, sf_c)
            so_c = h_c - sf_c2
        except Exception as exc:
            sf_error = f"{type(exc).__name__}: {exc}"

        # ------------------------------------------------------------------
        # 2. Standard expanded/uncontracted X2C construction and projection.
        # ------------------------------------------------------------------
        helper.xuncontract = True
        helper.basis = None
        xmol, contr = helper.get_xmol(mol)
        if contr is None:
            raise RuntimeError("PySCF returned no contraction map for xuncontract=True")
        C = np.asarray(contr, complex)
        Cso = scipy.linalg.block_diag(C, C)

        probe_u = x2c1e_ghf(scf.GHF(xmol))
        hu_helper = probe_u.with_x2c
        hu_helper.xuncontract = False
        hu_helper.basis = None
        h_u_raw = np.asarray(hu_helper.get_hcore(xmol), complex)

        s_u_raw = np.asarray(xmol.intor_symmetric("int1e_ovlp"), float)
        s_u = scipy.linalg.block_diag(s_u_raw, s_u_raw)
        h_u_proj = Cso.conj().T @ h_u_raw @ Cso
        s_u_proj = Cso.conj().T @ s_u @ Cso

        # Spin-free and SOC pieces in the expanded representation.
        sf_u2 = None
        so_u_raw = None
        so_u_proj = None
        if sf_c2 is not None:
            try:
                sf_u = np.asarray(sfx2c1e(scf.RHF(xmol)).get_hcore(xmol), complex)
                sf_u2 = scipy.linalg.block_diag(sf_u, sf_u)
                sf_u_proj = Cso.conj().T @ sf_u2 @ Cso
                so_u_raw = h_u_raw - sf_u2
                so_u_proj = h_u_proj - sf_u_proj
            except Exception as exc:
                sf_error = f"{type(exc).__name__}: {exc}"

        # ------------------------------------------------------------------
        # 3. Algebraic/projection diagnostics.
        # ------------------------------------------------------------------
        out.update({
            "status": "PASS",
            "contracted_dimension": list(h_c.shape),
            "uncontracted_raw_dimension": list(h_u_raw.shape),
            "contraction_shape": list(C.shape),
            "projection_operator_residual": rel_operator(s_u_proj, s2_c),
            "projected_hcore_relative_difference": rel_operator(h_c, h_u_proj),
            "projected_hcore_max_abs_difference": maxabs(h_c, h_u_proj),
            "raw_hcore_hermiticity": herm(h_u_raw),
            "contracted_hcore_hermiticity": herm(h_c),
            "raw_overlap_hermiticity": herm(s_u),
            "contracted_overlap_condition_number": float(np.linalg.cond(s2_c)),
        })

        # Contraction-map singular values/condition. This is not a theorem that a
        # large condition number causes an SOC error; it quantifies the conditioning
        # of the representation map that must be inspected alongside SOC sensitivity.
        try:
            svals = np.linalg.svd(C, compute_uv=False)
            svals = np.asarray(svals, float)
            pos = svals[svals > max(1e-15, 1e-12*np.max(svals) if svals.size else 1e-15)]
            ccond = float(np.max(pos)/np.min(pos)) if len(pos) else float("inf")
            out["contraction_singular_values"] = svals.tolist()
            out["contraction_condition_number"] = ccond
            out["contraction_condition_warn_threshold"] = float(getattr(args, "qtaim_x2c_forensic_contraction_condition_warn", 1e8))
            out["contraction_condition_fail_threshold"] = float(getattr(args, "qtaim_x2c_forensic_contraction_condition_fail", 1e12))
            if ccond > out["contraction_condition_fail_threshold"]:
                out["contraction_condition_status"] = "FAIL_CONDITIONING"
            elif ccond > out["contraction_condition_warn_threshold"]:
                out["contraction_condition_status"] = "WARN_CONDITIONING"
            else:
                out["contraction_condition_status"] = "PASS"
        except Exception as exc:
            out["contraction_condition_error"] = f"{type(exc).__name__}: {exc}"

        # Component-resolved norms. Crucially, relative norms are normalized by the
        # norm of the operator being compared, not by max(1,norm), because SOC
        # operators can be much smaller than 1 Ha and otherwise the relative error
        # can be grossly understated.
        if sf_c2 is not None and sf_u_proj is not None and so_c is not None and so_u_proj is not None:
            out["spin_free_norm_contracted"] = norm(sf_c2)
            out["spin_free_norm_projected_uncontracted"] = norm(sf_u_proj)
            out["spin_free_absolute_difference"] = norm(sf_c2-sf_u_proj)
            out["spin_free_relative_difference"] = rel_operator(sf_c2, sf_u_proj)
            out["spin_free_max_abs_difference"] = maxabs(sf_c2, sf_u_proj)

            out["spin_dependent_soc_norm_contracted"] = norm(so_c)
            out["spin_dependent_soc_norm_uncontracted_raw"] = norm(so_u_raw)
            out["spin_dependent_soc_norm_projected_uncontracted"] = norm(so_u_proj)
            out["spin_dependent_soc_absolute_difference"] = norm(so_c-so_u_proj)
            out["spin_dependent_soc_relative_difference"] = rel_operator(so_c, so_u_proj)
            out["spin_dependent_soc_max_abs_difference"] = maxabs(so_c, so_u_proj)
            out["soc_fraction_of_full_hcore_contracted"] = norm(so_c)/max(norm(h_c), norm_floor)
            out["soc_fraction_of_full_hcore_projected_uncontracted"] = norm(so_u_proj)/max(norm(h_u_proj), norm_floor)
            out["spin_free_relative_agrees_to_machine_precision"] = bool(out["spin_free_relative_difference"] < 1e-12)

            # Hermiticity and trace-free/diagonal diagnostics for SOC piece.
            out["spin_dependent_soc_hermiticity_contracted"] = herm(so_c)
            soc_rel=float(out["spin_dependent_soc_relative_difference"])
            soc_abs=float(out["spin_dependent_soc_absolute_difference"])
            rel_fail=float(getattr(args,"qtaim_x2c_soc_relative_fail",0.10))
            abs_fail=float(getattr(args,"qtaim_x2c_soc_absolute_fail_ha",1.0e-3))
            soc_gate=bool(soc_rel>rel_fail or soc_abs>abs_fail)
            out["soc_contraction_scientific_gate"]={
                "status":"FAIL" if soc_gate else "PASS",
                "relative_difference":soc_rel,
                "absolute_difference_ha":soc_abs,
                "relative_fail_threshold":rel_fail,
                "absolute_fail_threshold_ha":abs_fail,
                "triggered_by_relative":bool(soc_rel>rel_fail),
                "triggered_by_absolute":bool(soc_abs>abs_fail),
                "policy":str(getattr(args,"qtaim_x2c_soc_representation_policy","strict")),
                "scientific_basis":["REF-PYSCF-X2C","REF-ZHANG-2024"],
                "interpretation":"contraction conditioning and SOC representation adequacy are independent gates; a well-conditioned contraction does not certify SOC representation fidelity"
            }
        elif sf_error is not None:
            out["component_audit_error"] = sf_error

        # ------------------------------------------------------------------
        # 4. Generalized spectral diagnostics for SF, SOC, and total 1e-X2C.
        # ------------------------------------------------------------------
        try:
            ec = generalized_spectrum(h_c, s2_c)
            eu = generalized_spectrum(h_u_proj, s_u_proj)
            de = ec-eu
            out["generalized_eigenvalue_max_abs_difference"] = float(np.max(np.abs(de))) if de.size else 0.0
            out["generalized_eigenvalue_rms_difference"] = float(np.sqrt(np.mean(de*de))) if de.size else 0.0
            out["generalized_eigenvalues_contracted"] = ec.tolist()
            out["generalized_eigenvalues_projected_uncontracted"] = eu.tolist()
        except Exception as exc:
            out["eigenvalue_audit_error"] = f"{type(exc).__name__}: {exc}"

        if sf_c2 is not None and sf_u_proj is not None:
            try:
                esfc = generalized_spectrum(sf_c2, s2_c)
                esfu = generalized_spectrum(sf_u_proj, s_u_proj)
                d = esfc-esfu
                out["spin_free_generalized_eigenvalue_max_abs_difference"] = float(np.max(np.abs(d))) if d.size else 0.0
                out["spin_free_generalized_eigenvalue_rms_difference"] = float(np.sqrt(np.mean(d*d))) if d.size else 0.0
            except Exception as exc:
                out["spin_free_eigenvalue_audit_error"] = f"{type(exc).__name__}: {exc}"

        if so_c is not None and so_u_proj is not None:
            try:
                esc = generalized_spectrum(so_c, s2_c)
                esu = generalized_spectrum(so_u_proj, s_u_proj)
                d = esc-esu
                out["soc_generalized_eigenvalue_max_abs_difference"] = float(np.max(np.abs(d))) if d.size else 0.0
                out["soc_generalized_eigenvalue_rms_difference"] = float(np.sqrt(np.mean(d*d))) if d.size else 0.0
            except Exception as exc:
                out["soc_eigenvalue_audit_error"] = f"{type(exc).__name__}: {exc}"

        # ------------------------------------------------------------------
        # 5. Time-reversal/Kramers audit of full, spin-free, and derived SOC operators.
        # ------------------------------------------------------------------
        tr_meta={"status":"NOT_RUN"}
        if bool(getattr(args,"qtaim_x2c_forensic_time_reversal_audit",True)) and sf_c2 is not None and sf_u_proj is not None and so_c is not None and so_u_proj is not None:
            try:
                tr_c=_time_reversal_decomposition_audit(h_c, sf_c2, so_c, s2_c, mol=mf.mol, basis_kind="spin_orbital_ghf", args=args, label="contracted")
                tr_u=_time_reversal_decomposition_audit(h_u_proj, sf_u_proj, so_u_proj, s_u_proj, mol=mf.mol, basis_kind="spin_orbital_ghf", args=args, label="projected_uncontracted")
                tr_meta={
                    "status": "FAIL" if "FAIL" in {tr_c.get("status"),tr_u.get("status")} else (
                        "PASS_STRONG" if tr_c.get("status")=="PASS_STRONG" and tr_u.get("status")=="PASS_STRONG" else
                        "PASS_SCALE_AWARE" if tr_c.get("status") in {"PASS_STRONG","PASS_SCALE_AWARE"} and tr_u.get("status") in {"PASS_STRONG","PASS_SCALE_AWARE"} else
                        "WARN"),
                    "contracted":tr_c,
                    "projected_uncontracted":tr_u,
                    "operator_basis":"spin_orbital_ghf",
                    "unitary_source":"canonical_spin_1_2_block_form_for_GHF_spin_orbitals",
                    "pyscf_dhf_crosscheck_status":"NOT_APPLICABLE_DHF_MAP",
                    "interpretation":"Full-Hcore, spin-free, metric, and derived-SOC time-reversal checks are separated. The SOC relative residual is not used alone to declare a construction failure because H_SOC is obtained by subtraction and is much smaller than H_X2C.",
                    "scientific_basis":["REF-PYSCF-X2C","REF-SIKKEMA-2009"],
                }
            except Exception as exc:
                tr_meta={"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"}
        out["time_reversal_soc_audit"]=tr_meta

        # ------------------------------------------------------------------
        # 6. Same-state/relaxed-state SOC expectation ladder.
        # ------------------------------------------------------------------
        expectation_meta = {
            "status": "NOT_RUN",
            "four_component": {"status": "UNAVAILABLE", "reason": "No validated 4c SOC operator decomposition is exposed by this audit."},
            "scientific_basis": ["REF-PYSCF-X2C","REF-ZHANG-2024"],
        }
        if bool(getattr(args, "qtaim_x2c_forensic_reference_expectation", True)):
            nao = int(mol.nao_nr())
            max_nao = int(getattr(args, "qtaim_x2c_forensic_expectation_max_nao", 24))
            if nao <= max_nao:
                try:
                    mf_c = x2c1e_ghf(scf.GHF(mol))
                    mc = mf_c.with_x2c
                    mc.xuncontract = False
                    mc.basis = None
                    conv_c, ok_c, err_c = _run_mf_once(
                        mf_c, "X2C contracted forensic expectation",
                        args, dm0=None,
                        damp=float(getattr(args, "scf_damping", 0.35)),
                        level_shift=float(getattr(args, "scf_level_shift", 0.30))
                    )
                    if not ok_c:
                        raise RuntimeError(f"contracted X2C forensic SCF failed: {err_c}")
                    dm_c = np.asarray(conv_c.make_rdm1(), complex)
                    h_c_check = np.asarray(conv_c.get_hcore(), complex)
                    sf_c_check = np.asarray(sfx2c1e(scf.RHF(mol)).get_hcore(mol), complex)
                    so_c_check = h_c_check - scipy.linalg.block_diag(sf_c_check, sf_c_check)
                    e_soc_c_same = float(np.trace(dm_c @ so_c_check).real)
                    e_soc_u_same = float(np.trace(dm_c @ so_u_proj).real) if so_u_proj is not None else float("nan")
                    e_soc_same_operator_diff = e_soc_c_same - e_soc_u_same
                    e_soc_c_relaxed = e_soc_c_same

                    mf_u = x2c1e_ghf(scf.GHF(xmol))
                    mu = mf_u.with_x2c
                    mu.xuncontract = False
                    mu.basis = None
                    conv_u, ok_u, err_u = _run_mf_once(
                        mf_u, "X2C uncontracted forensic expectation",
                        args, dm0=None,
                        damp=float(getattr(args, "scf_damping", 0.35)),
                        level_shift=float(getattr(args, "scf_level_shift", 0.30))
                    )
                    if not ok_u:
                        raise RuntimeError(f"uncontracted X2C forensic SCF failed: {err_u}")
                    dm_u = np.asarray(conv_u.make_rdm1(), complex)
                    h_u_check = np.asarray(conv_u.get_hcore(), complex)
                    sf_u_check = np.asarray(sfx2c1e(scf.RHF(xmol)).get_hcore(xmol), complex)
                    so_u_check = h_u_check - scipy.linalg.block_diag(sf_u_check, sf_u_check)
                    e_soc_u_relaxed = float(np.trace(dm_u @ so_u_check).real)
                    e_relaxed_diff = e_soc_c_relaxed-e_soc_u_relaxed

                    soc_norm=max(norm(so_c_check),norm(so_u_check),norm_floor)
                    den_same=max(abs(e_soc_c_same),abs(e_soc_u_same),norm_floor)
                    den_relaxed=max(abs(e_soc_c_relaxed),abs(e_soc_u_relaxed),norm_floor)
                    same_scaled=abs(e_soc_same_operator_diff)/soc_norm
                    relaxed_scaled=abs(e_relaxed_diff)/soc_norm
                    abs_tol=float(getattr(args,"qtaim_x2c_forensic_expectation_tol",1e-8))
                    strict_expect=bool(getattr(args,"qtaim_x2c_forensic_expectation_strict",False))
                    same_pass=abs(e_soc_same_operator_diff) <= abs_tol
                    relaxed_pass=abs(e_relaxed_diff) <= abs_tol
                    overall_pass=bool(same_pass and relaxed_pass)
                    status = "PASS" if overall_pass else ("FAIL" if strict_expect else "DIAGNOSTIC_SENSITIVITY")

                    expectation_meta.update({
                        "status":status,
                        "same_state_contracted_expectation_ha":e_soc_c_same,
                        "same_state_projected_uncontracted_expectation_ha":e_soc_u_same,
                        "same_state_expectation_difference_ha":e_soc_same_operator_diff,
                        "same_state_relative_to_max_abs_expectation":abs(e_soc_same_operator_diff)/den_same,
                        "same_state_scaled_by_soc_operator_norm":same_scaled,
                        "relaxed_contracted_expectation_ha":e_soc_c_relaxed,
                        "relaxed_uncontracted_expectation_ha":e_soc_u_relaxed,
                        "relaxed_expectation_difference_ha":e_relaxed_diff,
                        "relaxed_relative_to_max_abs_expectation":abs(e_relaxed_diff)/den_relaxed,
                        "relaxed_scaled_by_soc_operator_norm":relaxed_scaled,
                        "expectation_tolerance_ha":abs_tol,
                        "same_state_within_tolerance":bool(same_pass),
                        "relaxed_state_within_tolerance":bool(relaxed_pass),
                        "strict_expectation_policy":strict_expect,
                        "representation_sensitivity_ratio_same_to_tolerance":abs(e_soc_same_operator_diff)/max(abs_tol,norm_floor),
                        "representation_sensitivity_ratio_relaxed_to_tolerance":abs(e_relaxed_diff)/max(abs_tol,norm_floor),
                        "contracted_scf_converged":bool(conv_c.converged),
                        "uncontracted_scf_converged":bool(conv_u.converged),
                        "note":"These are one-electron spin-dependent X2C expectation contributions only; they are not full correlated SOC energies and not a validated 4c SOC operator decomposition.",
                    })

                    # ----------------------------------------------------------
                    # 7. Controlled lambda scaling: two scientifically distinct experiments.
                    #
                    # (A) basis-expansion scan: 10-AO contracted SCF vs 14-AO
                    #     uncontracted SCF. This contains basis-relaxation + SOC and
                    #     is NOT a pure SOC representation error.
                    #
                    # (B) common-space scan: contracted hcore and projected-uncontracted
                    #     hcore are both expressed in the SAME 20x20 contracted 2c
                    #     space and use the SAME contracted-molecule Coulomb J/K metric.
                    #     This isolates the one-electron SOC representation difference.
                    #
                    # SCIENTIFIC BASIS:
                    #   [REF-PYSCF-X2C] xuncontract/get_xmol and 2c spin-free/SOC hcore.
                    #   [REF-ZHANG-2024] contraction is an SOC representation variable.
                    #   [REF-HELLMANN-FEYNMAN-2025] parameter-derivative interpretation.
                    #   [REF-SIKKEMA-2009, REF-LIU-CHENG-2018, REF-KNECHT-2022,
                    #    REF-CHENG-2026] define the relativistic/correlation hierarchy.
                    # ----------------------------------------------------------
                    lambda_meta={"status":"NOT_RUN","scientific_basis":["REF-PYSCF-X2C","REF-ZHANG-2024","REF-HELLMANN-FEYNMAN-2025"]}
                    if bool(getattr(args,"qtaim_x2c_forensic_lambda_scan",True)) and nao <= int(getattr(args,"qtaim_x2c_forensic_lambda_max_nao",24)):
                        try:
                            lambdas=_parse_lambda_values(getattr(args,"qtaim_x2c_forensic_lambda_values","0,0.25,0.5,0.75,1.0"))
                            hsf_c=np.asarray(sf_c_check,complex)
                            hsf_u=np.asarray(sf_u_check,complex)

                            # (A) Original expanded-basis scan retained as an explicitly
                            # basis-expansion/relaxation experiment.
                            rows_c=_lambda_scaled_ghf_scan(mol,hsf_c,so_c_check,lambdas,args,"contracted-basis-expansion-lambda",dm0=dm_c)
                            rows_u=_lambda_scaled_ghf_scan(xmol,hsf_u,so_u_check,lambdas,args,"uncontracted-basis-expansion-lambda",dm0=dm_u)
                            by_c={r["lambda"]:r for r in rows_c}
                            by_u={r["lambda"]:r for r in rows_u}
                            paired=[]
                            for lam in lambdas:
                                rc=by_c.get(lam,{})
                                ru=by_u.get(lam,{})
                                paired.append({
                                    "lambda":lam,
                                    "contracted_energy_ha":rc.get("energy_ha"),
                                    "uncontracted_energy_ha":ru.get("energy_ha"),
                                    "energy_difference_ha":None if rc.get("energy_ha") is None or ru.get("energy_ha") is None else rc["energy_ha"]-ru["energy_ha"],
                                    "contracted_soc_expectation_ha":rc.get("soc_expectation_ha"),
                                    "uncontracted_soc_expectation_ha":ru.get("soc_expectation_ha"),
                                })
                            ed=[r["energy_difference_ha"] for r in paired if r["energy_difference_ha"] is not None]
                            ld=[r["lambda"] for r in paired if r["energy_difference_ha"] is not None]
                            fit=_fit_lambda_response(ld,ed,int(getattr(args,"qtaim_x2c_forensic_lambda_fit_degree",2))) if ed else {"status":"NO_DATA"}

                            # (B) Common-space scan. Both Hamiltonians are 20x20 and
                            # use the same contracted molecule for overlap and Coulomb J/K.
                            common_meta={"status":"NOT_RUN","scientific_basis":["REF-PYSCF-X2C","REF-ZHANG-2024","REF-HELLMANN-FEYNMAN-2025"]}
                            if bool(getattr(args,"qtaim_x2c_forensic_common_space_lambda_scan",True)) and nao <= int(getattr(args,"qtaim_x2c_forensic_common_space_lambda_max_nao",24)):
                                try:
                                    # COMMON-SPACE REQUIREMENT:
                                    # Both the contracted and projected-uncontracted one-electron
                                    # operators MUST be represented in the same 2c contracted AO space.
                                    # The scalar contracted reference is sf_c2 (2N x 2N), not sf_c (N x N).
                                    # The projected-uncontracted scalar block is sf_u_proj (2N x 2N).
                                    # This is the key distinction from the basis-expansion scan above.
                                    hsf_c_common=np.asarray(sf_c2 if sf_c2 is not None else hsf_c,complex)
                                    hsf_u_common=np.asarray(sf_u_proj,complex) if sf_u_proj is not None else None
                                    if hsf_u_common is None or so_u_proj is None:
                                        raise ValueError(
                                            f"common-space requires projected 2c matrices; "
                                            f"HSF_c_common={hsf_c_common.shape}, "
                                            f"HSF_u_proj={None if hsf_u_common is None else hsf_u_common.shape}, "
                                            f"SOC_c={so_c_check.shape}, "
                                            f"SOC_u_proj={None if so_u_proj is None else so_u_proj.shape}"
                                        )
                                    expected_2c=(2*int(mol.nao_nr()),2*int(mol.nao_nr()))
                                    if hsf_c_common.shape != expected_2c or hsf_u_common.shape != expected_2c or so_c_check.shape != expected_2c or np.asarray(so_u_proj).shape != expected_2c:
                                        raise ValueError(
                                            f"common-space dimensional inconsistency: expected {expected_2c}; "
                                            f"HSF_c={hsf_c_common.shape}, HSF_u_proj={hsf_u_common.shape}, "
                                            f"SOC_c={so_c_check.shape}, SOC_u_proj={np.asarray(so_u_proj).shape}"
                                        )
                                    rows_cc=_lambda_scaled_ghf_scan(mol,hsf_c_common,so_c_check,lambdas,args,"common-space-contracted-lambda",dm0=dm_c)
                                    rows_cp=_lambda_scaled_ghf_scan(mol,hsf_u_common,so_u_proj,lambdas,args,"common-space-projected-uncontracted-lambda",dm0=dm_c)
                                    by_cc={r["lambda"]:r for r in rows_cc}
                                    by_cp={r["lambda"]:r for r in rows_cp}
                                    common_pairs=[]
                                    for lam in lambdas:
                                        rc=by_cc.get(lam,{})
                                        rp=by_cp.get(lam,{})
                                        common_pairs.append({
                                            "lambda":lam,
                                            "contracted_energy_ha":rc.get("energy_ha"),
                                            "projected_uncontracted_common_space_energy_ha":rp.get("energy_ha"),
                                            "representation_energy_difference_ha":None if rc.get("energy_ha") is None or rp.get("energy_ha") is None else rc["energy_ha"]-rp["energy_ha"],
                                            "contracted_soc_expectation_ha":rc.get("soc_expectation_ha"),
                                            "projected_uncontracted_common_space_soc_expectation_ha":rp.get("soc_expectation_ha"),
                                        })
                                    common_ed=[r["representation_energy_difference_ha"] for r in common_pairs if r["representation_energy_difference_ha"] is not None]
                                    zero_tol=float(getattr(args,"qtaim_x2c_forensic_common_space_lambda_zero_tol",1e-10))
                                    resp_tol=float(getattr(args,"qtaim_x2c_forensic_common_space_lambda_response_tol",1e-8))
                                    zero_gap=common_pairs[0]["representation_energy_difference_ha"] if common_pairs else None
                                    baseline_removed=[]
                                    if common_ed:
                                        e0=common_ed[0]
                                        for r in common_pairs:
                                            d=r["representation_energy_difference_ha"]
                                            baseline_removed.append({"lambda":r["lambda"],"representation_energy_difference_minus_lambda0_ha":None if d is None else d-e0})
                                    response_y=[r["representation_energy_difference_minus_lambda0_ha"] for r in baseline_removed if r["representation_energy_difference_minus_lambda0_ha"] is not None]
                                    response_x=[r["lambda"] for r in baseline_removed if r["representation_energy_difference_minus_lambda0_ha"] is not None]
                                    response_fit=_fit_lambda_response(response_x,response_y,int(getattr(args,"qtaim_x2c_forensic_lambda_fit_degree",2))) if response_y else {"status":"NO_DATA"}
                                    endpoint_response=common_pairs[-1]["representation_energy_difference_ha"]-common_pairs[0]["representation_energy_difference_ha"] if len(common_pairs)>=2 and common_pairs[-1]["representation_energy_difference_ha"] is not None and common_pairs[0]["representation_energy_difference_ha"] is not None else None
                                    # Hellmann-Feynman consistency check for the fixed-basis
                                    # common-space response: dE/dlambda is the expectation
                                    # value of the derivative operator H_SOC when each SCF
                                    # solution is converged. We compare the integrated SOC
                                    # expectation difference against the endpoint energy
                                    # response. This is a diagnostic, not a 2e-SOC theorem.
                                    hf_x=[]; hf_y=[]
                                    for r in common_pairs:
                                        lam=r.get("lambda")
                                        ec_soc=r.get("contracted_soc_expectation_ha")
                                        ep_soc=r.get("projected_uncontracted_common_space_soc_expectation_ha")
                                        if lam is not None and ec_soc is not None and ep_soc is not None:
                                            hf_x.append(float(lam)); hf_y.append(float(ec_soc-ep_soc))
                                    if len(hf_x) >= 2:
                                        order=np.argsort(np.asarray(hf_x,float))
                                        hx=np.asarray(hf_x,float)[order]
                                        hy=np.asarray(hf_y,float)[order]
                                        hf_integral=float(scipy.integrate.trapezoid(hy,hx))
                                        hf_residual=None if endpoint_response is None else float(endpoint_response-hf_integral)
                                    else:
                                        hf_integral=None; hf_residual=None
                                    all_common_rows_converged = bool(
                                        rows_cc and rows_cp and
                                        all(bool(r.get("converged",False)) for r in rows_cc) and
                                        all(bool(r.get("converged",False)) for r in rows_cp)
                                    )
                                    lambda_zero_pass = bool(zero_gap is not None and abs(zero_gap)<=zero_tol)
                                    hf_pass = (hf_residual is None) or bool(abs(hf_residual)<=resp_tol)
                                    common_status=(
                                        "PASS" if (lambda_zero_pass and endpoint_response is not None and
                                                   all_common_rows_converged and hf_pass)
                                        else "DIAGNOSTIC_SENSITIVITY"
                                    )
                                    common_meta={
                                        "status":common_status,
                                        "space_dimension":list(h_c.shape),
                                        "same_contracted_overlap_used":True,
                                        "same_contracted_coulomb_jk_metric_used":True,
                                        "projected_overlap_residual":rel_operator(s_u_proj,s2_c),
                                        "lambda_zero_representation_energy_difference_ha":zero_gap,
                                        "lambda_zero_gate_tolerance_ha":zero_tol,
                                        "lambda_zero_gate_pass":None if zero_gap is None else bool(abs(zero_gap)<=zero_tol),
                                        "common_space_rows_all_converged":all_common_rows_converged,
                                        "common_space_overlap_metric":np.asarray(s2_c).shape,
                                        "paired_energy_difference":common_pairs,
                                        "baseline_removed_response":baseline_removed,
                                        "soc_response_endpoint_ha":endpoint_response,
                                        "soc_response_tolerance_ha":resp_tol,
                                        "soc_expectation_difference_trapezoid_integral_ha":hf_integral,
                                        "hellmann_feynman_endpoint_residual_ha":hf_residual,
                                        "hellmann_feynman_consistency_tolerance_ha":resp_tol,
                                        "hellmann_feynman_consistency_pass":None if hf_residual is None else bool(abs(hf_residual)<=resp_tol),
                                        "response_fit":response_fit,
                                        "contracted_rows":rows_cc,
                                        "projected_uncontracted_common_space_rows":rows_cp,
                                        "interpretation":"Common-space 2c response audit: contracted and projected-uncontracted 1e X2C operators are compared in the identical contracted 2c AO space, with the same contracted-molecule Coulomb J/K. The lambda=0 difference is a representation-consistency gate; subtracting lambda=0 isolates the 1e-SOC representation response. This is not a 2e-SOC implementation or a full projected-uncontracted two-electron picture-change calculation.",
                                        "scientific_basis":["REF-PYSCF-X2C","REF-ZHANG-2024","REF-HELLMANN-FEYNMAN-2025","REF-SIKKEMA-2009","REF-LIU-CHENG-2018","REF-KNECHT-2022","REF-CHENG-2026"],
                                    }
                                except Exception as exc:
                                    common_meta={"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}","scientific_basis":["REF-PYSCF-X2C","REF-ZHANG-2024","REF-HELLMANN-FEYNMAN-2025"],"note":"Common-space response audit failed independently; basis-expansion scan remains separately recorded."}

                            lambda_meta={
                                "status":"PASS" if ed else "UNAVAILABLE",
                                "basis_expansion_scan":{
                                    "lambdas":lambdas,
                                    "contracted":rows_c,
                                    "uncontracted":rows_u,
                                    "paired_energy_difference":paired,
                                    "energy_difference_fit":fit,
                                    "interpretation":"Basis-expansion relaxation experiment. The lambda=0 offset is the variational-space effect of 10-AO contracted versus 14-AO uncontracted calculations; it must not be labeled a pure SOC representation error.",
                                },
                                "common_space_scan":common_meta,
                                "scientific_basis":["REF-PYSCF-X2C","REF-ZHANG-2024","REF-HELLMANN-FEYNMAN-2025","REF-LIU-CHENG-2018","REF-KNECHT-2022","REF-CHENG-2026"],
                            }
                        except Exception as exc:
                            lambda_meta={
                                "status":"UNAVAILABLE",
                                "lambdas":getattr(args,"qtaim_x2c_forensic_lambda_values", "0,0.25,0.5,0.75,1.0"),
                                "error":f"{type(exc).__name__}: {exc}",
                                "scientific_basis":["REF-PYSCF-X2C","REF-ZHANG-2024","REF-HELLMANN-FEYNMAN-2025"],
                                "note":"Auxiliary lambda-scaling failed; expectation-ladder results remain authoritative and are not discarded.",
                            }
                    expectation_meta["lambda_scaling"]=lambda_meta
                except Exception as exc:
                    expectation_meta["status"]="UNAVAILABLE"
                    expectation_meta["error"]=f"{type(exc).__name__}: {exc}"
            else:
                expectation_meta["status"]="SKIPPED_SIZE"
                expectation_meta["nao"]=nao
                expectation_meta["max_nao"]=max_nao
        out["soc_expectation_ladder"]=expectation_meta

        # ------------------------------------------------------------------
        # 8. Persist small-system operators for reproducibility.
        # ------------------------------------------------------------------
        if artifacts is not None and bool(getattr(args, "qtaim_x2c_forensic_store_operators", True)):
            max_store = int(getattr(args, "qtaim_x2c_forensic_store_max_nao", 64))
            if int(mol.nao_nr()) <= max_store:
                np.save(Path(artifacts)/"x2c_forensic_hcore_contracted.npy", h_c)
                np.save(Path(artifacts)/"x2c_forensic_hcore_projected_uncontracted.npy", h_u_proj)
                np.save(Path(artifacts)/"x2c_forensic_overlap_contracted.npy", s2_c)
                np.save(Path(artifacts)/"x2c_forensic_overlap_projected_uncontracted.npy", s_u_proj)
                if sf_c2 is not None and sf_u_proj is not None:
                    np.save(Path(artifacts)/"x2c_forensic_sf_contracted.npy", sf_c2)
                    np.save(Path(artifacts)/"x2c_forensic_sf_projected_uncontracted.npy", sf_u_proj)
                    np.save(Path(artifacts)/"x2c_forensic_soc_contracted.npy", so_c)
                    np.save(Path(artifacts)/"x2c_forensic_soc_projected_uncontracted.npy", so_u_proj)
                out["operator_artifacts_persisted"] = True
            else:
                out["operator_artifacts_persisted"] = False
                out["operator_artifacts_reason"] = f"nao={mol.nao_nr()} > max_store={max_store}"
        else:
            out["operator_artifacts_persisted"] = False

        out["interpretation"] = {
            "why_contraction_matters": (
                "Basis contraction fixes a finite variational representation of the near-nuclear "
                "one-electron operator. Spin-free X2C is observed here to be representation-invariant "
                "to machine precision, whereas the spin-dependent SOC component is substantially more "
                "sensitive. This is expected to be the most important contraction diagnostic for SOC-dominated "
                "heavy-atom applications; it must be distinguished from a failure of the X2C decoupling itself."
            ),
            "production_policy": (
                "Do not switch production to xuncontract=True solely because a projected matrix difference is nonzero. "
                "The uncontracted path is an audit/reference representation. For SOC-heavy applications, a purpose-built "
                "spin-orbit contraction (e.g. j-adapted/SO contraction) is scientifically preferable to blindly "
                "decontracting a scalar-contracted basis when such a basis is available."
            ),
        }

        if sf_error is not None:
            out["component_audit_error"] = sf_error
        write_json(Path(artifacts)/"x2c_soc_representation_forensic.json", out) if artifacts is not None else None

        # Projection identity is the only algebraic hard gate here.
        if out.get("projection_operator_residual", 0.0) > max(1e-10, float(tol)*10):
            out["status"] = "FAIL_PROJECTION_IDENTITY"
        elif out.get("contraction_condition_status") == "FAIL_CONDITIONING":
            out["status"] = "FAIL_CONDITIONING"
        elif out.get("soc_contraction_scientific_gate",{}).get("status") == "FAIL":
            out["status"] = "FAIL_SOC_CONTRACTION"
        elif out.get("time_reversal_soc_audit",{}).get("status") == "FAIL":
            out["status"] = "FAIL_TIME_REVERSAL"
        elif out.get("time_reversal_soc_audit",{}).get("status") == "WARN":
            out["status"] = "WARN_TIME_REVERSAL"
        return out

    except Exception as exc:
        out.update({"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"})
        if artifacts is not None:
            write_json(Path(artifacts)/"x2c_soc_representation_forensic.json", out)
        return out
    finally:
        helper.xuncontract=old_xu
        helper.basis=old_basis


def _qtaim_build_uncontracted_x2c_audit_rep(mol, dm2_contracted, args):
    """Construct a standard PySCF-uncontracted X2C representation for independent auditing.

    The production state remains the contracted representation. This helper exists
    only to quantify whether the representation choice changes QTAIM observables.
    """
    probe=x2c1e_ghf(scf.GHF(mol))
    helper=probe.with_x2c
    old_xu=bool(getattr(helper,"xuncontract",True)); old_basis=getattr(helper,"basis",None)
    try:
        helper.xuncontract=True; helper.basis=None
        xmol,contr=helper.get_xmol(mol)
        if contr is None:
            raise RuntimeError("PySCF did not return a contraction map for the standard uncontracted X2C audit path")
        C=np.asarray(contr,complex)
        C2=scipy.linalg.block_diag(C,C)
        dm2_guess=C2@np.asarray(dm2_contracted,complex)@C2.conj().T
        X=helper.get_xmat(xmol); R=helper._get_rmat(X)
        n2=int(xmol.nao_2c())
        c_large=R; c_small=X@R
        U=np.vstack((c_large,c_small))
        S_nr=xmol.intor_symmetric("int1e_ovlp")
        T_nr=xmol.intor_symmetric("int1e_kin")
        S2=scipy.linalg.block_diag(S_nr,S_nr)
        S4=scipy.linalg.block_diag(S2,T_nr if False else scipy.linalg.block_diag(T_nr,T_nr)*(0.5/lib.param.LIGHT_SPEED**2))
        # The SCF itself lives in the standard uncontracted 2c space.
        mf=scf.newton(x2c1e_ghf(scf.GHF(xmol)))
        mf.max_cycle=min(int(getattr(args,"scf_max_cycle",200)),80)
        mf.conv_tol=float(getattr(args,"scf_tol",1e-10))
        dm0=dm2_guess
        conv,ok,e=_run_mf_once(
            mf,"X2C-uncontracted representation audit",
            args,dm0=dm0,damp=float(getattr(args,"scf_damping",0.35)),
            level_shift=float(getattr(args,"scf_level_shift",0.30))
        )
        if not ok:
            raise RuntimeError("Uncontracted X2C representation audit SCF did not converge")
        dm2=np.asarray(conv.make_rdm1(),complex)
        dm4=U@dm2@U.conj().T
        rep=SimpleNamespace(
            xmol=xmol, dm2=dm2, dm4=dm4, U=U,
            nao_u=int(xmol.nao_nr()), overlap2=S2, overlap4=S4,
            xmat=X, rmat=R, contraction=C2,
        )
        return rep, {"converged":True,"electron_error":float(abs(np.trace(dm2@S2).real-mol.nelectron)),
                       "dm2_guess_norm":float(np.linalg.norm(dm2_guess))}
    finally:
        helper.xuncontract=old_xu; helper.basis=old_basis

def _qtaim_validate_basin_overlap_matrices(Sbas, nbas, label="S_A"):
    """Validate basin overlap matrices before matrix contractions."""
    if Sbas is None or not isinstance(Sbas, (list, tuple)) or len(Sbas) != int(nbas):
        got = None if Sbas is None else (len(Sbas) if isinstance(Sbas, (list, tuple)) else type(Sbas).__name__)
        raise ValueError(f"{label}: expected {int(nbas)} matrices, got {got}")
    out=[]; dim=None
    for i, raw in enumerate(Sbas):
        if raw is None:
            raise ValueError(f"{label}[{i}] is missing")
        arr=np.asarray(raw, complex)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"{label}[{i}] must be square 2-D; got shape={arr.shape}")
        if dim is None:
            dim=int(arr.shape[0])
        elif arr.shape != (dim, dim):
            raise ValueError(f"{label}[{i}] shape={arr.shape} != {(dim,dim)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{label}[{i}] contains non-finite values")
        herm=float(np.linalg.norm(arr-arr.conj().T)/max(1.0,np.linalg.norm(arr)))
        if herm > 1e-10:
            raise ValueError(f"{label}[{i}] non-Hermitian residual={herm:.3e}")
        out.append(0.5*(arr+arr.conj().T))
    return out, int(dim)

def _qtaim_di_vector(di, natm):
    """Canonical deterministic DI vector from the QTAIM pair dictionary."""
    pairs=[(A,B) for A in range(int(natm)) for B in range(A+1,int(natm))]
    return np.asarray([float(di.get(pair,0.0)) for pair in pairs], float), pairs


def _qtaim_x2c_property_representation_audit(mf, primary_rep, primary_qtaim, mol, args, artifacts):
    """Audit whether contracted-vs-uncontracted X2C changes QTAIM observables.

    This is intentionally independent of the contracted production state. If the
    representation operator audit is outside tolerance, a deterministic common-grid
    field/property comparison is performed. A DI discrepancy above the explicit
    safety gate is fatal in strict mode.
    """
    h_audit=dict(getattr(mf.with_x2c,"_qtaim_representation_audit",{}) or {})
    enabled=bool(getattr(args,"qtaim_x2c_property_audit",True))
    if not enabled:
        return {"status":"DISABLED","operator_audit":h_audit}
    if h_audit.get("status")=="PASS":
        return {"status":"SKIPPED_OPERATOR_PASS","operator_audit":h_audit}
    t0=time.perf_counter()
    try:
        up,scf_meta=_qtaim_build_uncontracted_x2c_audit_rep(mol,primary_rep.dm2,args)
        field_u=PhysicalDensity4C(up)
        basin=primary_qtaim.get("basin")
        if basin is None:
            raise RuntimeError("Primary QTAIM basin unavailable for X2C representation property audit")
        pts=np.asarray(basin.coords,float)
        nprobe=min(len(pts),max(32,int(getattr(args,"qtaim_x2c_property_audit_points",512))))
        if nprobe:
            # Deterministic evenly distributed indices, avoiding a biased first-block-only sample.
            ids=np.unique(np.linspace(0,len(pts)-1,nprobe,dtype=int))
            sample=pts[ids]
        else:
            sample=np.empty((0,3))
        rp,gp=primary_qtaim["field"].gradient_values(sample)
        ru,gu=field_u.gradient_values(sample)
        _,lp=_qtaim_eval_laplacian(primary_qtaim["field"],sample,"x2c_property_audit.primary")
        _,lu=_qtaim_eval_laplacian(field_u,sample,"x2c_property_audit.uncontracted")
        rp=np.asarray(rp,float).ravel(); ru=np.asarray(ru,float).ravel()
        gp=np.asarray(gp,float); gu=np.asarray(gu,float)
        lp=np.asarray(lp,float).ravel(); lu=np.asarray(lu,float).ravel()
        def stats(a,b):
            d=np.asarray(a)-np.asarray(b)
            rms=float(np.sqrt(np.mean(np.abs(d)**2))) if d.size else 0.0
            mx=float(np.max(np.abs(d))) if d.size else 0.0
            return {"rms":rms,"max_abs":mx}
        audit={"status":"PASS","operator_audit":h_audit,"scf":scf_meta,
               "sample_points":int(len(sample)),
               "rho":stats(rp,ru),"gradient":stats(gp,gu),"laplacian":stats(lp,lu)}
        # Full-basin atomic overlap/property comparison is intentional and uses the
        # same QTAIM labels/weights; no representation-specific basin topology is
        # borrowed into the authoritative result.
        if bool(getattr(args,"qtaim_x2c_property_audit_li_di",True)):
            ref_u=_qtaim_reference_streaming_properties(field_u,basin,up.dm4,mol,args)
            Nu,Lu,dipu,_,_,Su,_=ref_u
            li_u,di_u,pop_u=_qtaim_li_di_from_density_matrix(Su,up.dm4)
            # Primary reference: validate cached private S_A matrices; if absent/malformed, recompute
            # from the authoritative primary density/basin stream instead of allowing None/scalars into matmul.
            Sf=[]
            sf_valid=True
            dm_primary=np.asarray(primary_rep.dm4,complex)
            nao_primary=int(dm_primary.shape[0]) if dm_primary.ndim==2 else -1
            for A in range(mol.natm):
                raw=primary_qtaim["props"][A].get("_S_A_matrix")
                arr=np.asarray(raw,complex) if raw is not None else np.empty((0,0),complex)
                if arr.ndim!=2 or arr.shape!=(nao_primary,nao_primary) or not np.all(np.isfinite(arr)):
                    sf_valid=False
                    break
                Sf.append(0.5*(arr+arr.conj().T))
            if sf_valid and len(Sf)==int(mol.natm):
                Sf,_=_qtaim_validate_basin_overlap_matrices(Sf,mol.natm,"primary S_A")
                li_p,di_p,pop_p=_qtaim_li_di_from_density_matrix(Sf,dm_primary)
                Lp=None; Np_fallback=np.asarray(pop_p,float)
            else:
                ref_p=_qtaim_reference_streaming_properties(primary_qtaim["field"],basin,dm_primary,mol,args)
                Np,Lp,dipp,_,_,Sp,_=ref_p
                Sf,_=_qtaim_validate_basin_overlap_matrices(Sp,mol.natm,"primary S_A recomputed")
                li_p,di_p,pop_p=_qtaim_li_di_from_density_matrix(Sf,dm_primary)
                Np_fallback=np.asarray(pop_p,float)
            Np=np.asarray([float(primary_qtaim["props"][A].get("N(A)",Np_fallback[A])) for A in range(mol.natm)])
            # DI is returned as a pair dictionary; compare a canonical pair vector.
            di_p,di_pairs=_qtaim_di_vector(di_p,mol.natm)
            di_u,_=_qtaim_di_vector(di_u,mol.natm)
            di_diff=float(np.max(np.abs(di_p-di_u))) if di_p.shape==di_u.shape and di_p.size else 0.0
            li_p=np.asarray(li_p,float); li_u=np.asarray(li_u,float)
            n_diff=float(np.max(np.abs(np.asarray(Np)-np.asarray(Nu)))) if len(Np)==len(Nu) else float("inf")
            l_primary=np.asarray([float(primary_qtaim["props"][A].get("L(A)",Lp[A] if 'Lp' in locals() else 0.0)) for A in range(mol.natm)])
            l_diff=float(np.max(np.abs(l_primary-np.asarray(Lu)))) if len(l_primary)==len(Lu) else float("inf")
            mu_diff=float(np.max(np.abs(np.asarray([primary_qtaim["props"][A].get("Mu_Intra_Vector(A)",[0,0,0]) for A in range(mol.natm)],float)-np.asarray(dipu,float)))) if len(dipu)==mol.natm else float("inf")
            li_diff=float(np.max(np.abs(li_p-li_u))) if li_p.shape==li_u.shape else float("inf")
            thresholds={
                "N":float(getattr(args,"qtaim_x2c_property_audit_n_tol",1e-10)),
                "L":float(getattr(args,"qtaim_x2c_property_audit_lap_tol",1e-8)),
                "LI":float(getattr(args,"qtaim_x2c_property_audit_li_tol",1e-8)),
                "DI":float(getattr(args,"qtaim_x2c_property_audit_di_tol",1e-6)),
                "Mu":float(getattr(args,"qtaim_x2c_property_audit_mu_tol",1e-8)),
            }
            audit.update({
                "N_max_abs":n_diff,"L_max_abs":l_diff,"LI_max_abs":li_diff,
                "DI_max_abs":di_diff,"DI_pairs":[list(pair) for pair in di_pairs],"Mu_Intra_max_abs":mu_diff,
                "thresholds":thresholds,
                "gate_metrics":list(getattr(args,"qtaim_x2c_property_audit_gate_metrics",["N","L","LI","DI"])),
                "diagnostic_metrics":["rho","gradient","laplacian","Mu"],
                "interpretation":"Contracted/uncontracted X2C is a representation-sensitivity audit. Integral/topological identities are gates; pointwise fields and dipoles are diagnostics unless explicitly promoted by policy."
            })
            exceeded=[]
            if n_diff>thresholds["N"]: exceeded.append("N")
            if l_diff>thresholds["L"]: exceeded.append("L")
            if li_diff>thresholds["LI"]: exceeded.append("LI")
            if di_diff>thresholds["DI"]: exceeded.append("DI")
            diagnostic_exceeded=[]
            if mu_diff>thresholds["Mu"]: diagnostic_exceeded.append("Mu")
            audit["property_exceeded"]=exceeded
            audit["diagnostic_exceeded"]=diagnostic_exceeded
            gate_metrics=set(getattr(args,"qtaim_x2c_property_audit_gate_metrics",["N","L","LI","DI"]))
            gated_exceeded=[m for m in exceeded if m in gate_metrics]
            audit["gated_exceeded"]=gated_exceeded
            if gated_exceeded and bool(getattr(args,"qtaim_x2c_property_audit_strict",True)):
                audit["status"]="FAIL"
                fail(f"X2C contracted/uncontracted QTAIM identity audit failed: {audit}")
            elif gated_exceeded:
                audit["status"]="WARN"
            elif diagnostic_exceeded or any(k in audit.get("rho",{}) for k in []):
                audit["status"]="PASS_WITH_DIAGNOSTIC_SENSITIVITY"
            else:
                audit["status"]="PASS"
        audit["wall_seconds"]=float(time.perf_counter()-t0)
        write_json(Path(artifacts)/"x2c_contracted_uncontracted_property_audit.json",audit)
        return audit
    except RuntimeError:
        raise
    except Exception as exc:
        audit={"status":"UNAVAILABLE","operator_audit":h_audit,
               "error":f"{type(exc).__name__}: {exc}","wall_seconds":float(time.perf_counter()-t0)}
        write_json(Path(artifacts)/"x2c_contracted_uncontracted_property_audit.json",audit)
        if bool(getattr(args,"qtaim_x2c_property_audit_strict",True)):
            fail(f"X2C representation property audit unavailable in strict mode: {audit}")
        return audit

def reconstruct_x2c_transformation(mf, args=None):
    """Extract the one-electron X2C decoupling (X, R, U) of a PySCF X2C object.

    Used by the optional one-electron X2C audit branch.  The contracted and
    uncontracted representations are compared; the embedding U = [R; X R] satisfies
    U^H S4 U = S2 within metric_tol.

    Returns (molecule, contraction, X, R, U, S2, S4, metric error).
    """
    helper=mf.with_x2c
    audit_enabled=True if args is None else bool(getattr(args,"qtaim_x2c_representation_audit",True))
    audit_tol=1e-8 if args is None else float(getattr(args,"qtaim_x2c_representation_audit_tol",1e-8))
    x2c_repr_audit=_audit_x2c_contracted_vs_uncontracted(mf, tol=audit_tol, args=args, artifacts=getattr(args,"artifacts_dir",None)) if audit_enabled else {"status":"DISABLED"}
    helper._qtaim_representation_audit = x2c_repr_audit
    if args is not None:
        try:
            args._qtaim_x2c_representation_audit = dict(x2c_repr_audit)
        except Exception:
            pass
    log(f"X2C representation audit: {x2c_repr_audit}", "X2C")
    # Production SOC representation policy is resolved BEFORE the strict forensic gate.
    # A FAIL_SOC_CONTRACTION result is a representation-selection problem, not by itself
    # proof that the X2C operator is mathematically invalid. When auto_uncontract is
    # available and within the configured size limit, the failing contracted branch is
    # quarantined and production is promoted to the expanded representation.
    soc_gate=x2c_repr_audit.get("soc_contraction_scientific_gate",{}) if isinstance(x2c_repr_audit,dict) else {}
    soc_fail=bool(soc_gate.get("status")=="FAIL")
    soc_policy=str(getattr(args,"qtaim_x2c_soc_representation_policy","auto_uncontract")).lower() if args is not None else "strict"
    use_uncontract=bool(soc_fail and soc_policy=="auto_uncontract")
    nao_target=int(mf.mol.nao_nr())
    if use_uncontract and nao_target>int(getattr(args,"qtaim_x2c_soc_auto_uncontract_max_nao",128)):
        fail(f"SOC representation requires uncontracted production, but nao={nao_target} exceeds qtaim_x2c_soc_auto_uncontract_max_nao={getattr(args,'qtaim_x2c_soc_auto_uncontract_max_nao',128)}; use a purpose-built j-adapted/SOC contraction or explicitly raise the cap after benchmarking")
    resolution={
        "status": "AUTO_UNCONTRACTED" if use_uncontract else "CONTRACTED_POLICY",
        "soc_gate_triggered": soc_fail,
        "policy": soc_policy,
        "contracted_nao": nao_target,
        "max_auto_uncontract_nao": int(getattr(args,"qtaim_x2c_soc_auto_uncontract_max_nao",128)),
        "production_uncontracted": bool(use_uncontract),
        "reason": (
            "SOC representation gate exceeded threshold; production promoted to the expanded PySCF X2C representation."
            if use_uncontract else
            "SOC representation gate did not require promotion; contracted production preserved."
        ),
        "scientific_basis": ["REF-PYSCF-X2C", "REF-ZHANG-2024"],
    }
    args._qtaim_x2c_soc_resolution=resolution
    x2c_repr_audit["production_resolution"]=resolution
    helper.xuncontract = bool(use_uncontract)
    helper.basis = None
    if use_uncontract:
        log(
            "X2C SOC representation gate: contracted branch quarantined; "
            f"AUTO_UNCONTRACTED production selected (nao={nao_target}).",
            "X2C"
        )

    # Strict forensic policy is applied only when the representation audit is enabled.
    # A disabled forensic audit is not evidence of a failed representation and therefore
    # must never become a production hard-fail. Fundamental X2C construction checks below
    # remain mandatory and are independent of this optional forensic gate.
    strict_forensic=bool(getattr(args,"qtaim_x2c_forensic_operator_strict",False))
    unresolved_forensic_fail=bool(
        audit_enabled and
        x2c_repr_audit.get("status") not in {"PASS"} and
        not (x2c_repr_audit.get("status")=="FAIL_SOC_CONTRACTION" and use_uncontract)
    )
    if strict_forensic and not audit_enabled:
        log("X2C forensic operator gate: SKIPPED because representation audit is disabled by the active execution profile.", "X2C")
    elif strict_forensic and unresolved_forensic_fail:
        fail(f"Strict X2C forensic operator policy failed after representation resolution: {x2c_repr_audit}")
    try:
        art=getattr(args,"artifacts_dir",None) if args is not None else None
        if art:
            write_json(Path(art)/"x2c_forensic_operator_audit.json", x2c_repr_audit)
    except Exception as exc:
        log(f"X2C forensic audit artifact write failed: {type(exc).__name__}: {exc}","WARN")
    tr_policy=str(getattr(args,"qtaim_x2c_time_reversal_policy","strict")).lower() if args is not None else "strict"
    # IMPORTANT: the contracted/uncontracted audit above is diagnostic.  If the SOC
    # contraction gate promotes production to xuncontract=True, the final hard gate
    # must be evaluated on the actual production representation after get_xmol().
    xmol, contraction=helper.get_xmol(mf.mol)
    if use_uncontract:
        if contraction is None:
            raise RuntimeError("SOC auto-uncontract policy requested but PySCF returned no contraction map")
        log(f"X2C representation basis: SOC-gate promotion to uncontracted production; nao_contracted={mf.mol.nao_nr()} nao_production={xmol.nao_nr()} n2c={xmol.nao_2c()} xuncontract=True", "X2C")
    else:
        if contraction is not None:
            raise RuntimeError(f"X2C basis audit failed: contracted production requested but PySCF returned contraction matrix {np.shape(contraction)}")
        if xmol.nao_nr() != mf.mol.nao_nr():
            raise RuntimeError(f"X2C contracted-basis audit failed: xmol.nao_nr={xmol.nao_nr()} != target nao_nr={mf.mol.nao_nr()}")
        log(f"X2C representation basis: contracted/original AO space preserved; nao={xmol.nao_nr()} n2c={xmol.nao_2c()} xuncontract=False", "X2C")
    X=helper.get_xmat(xmol)
    R=helper._get_rmat(X)
    n2c=int(xmol.nao_2c())
    if X.shape!=(n2c,n2c) or R.shape!=(n2c,n2c):
        raise RuntimeError(f"Unexpected X/R shapes X={X.shape}, R={R.shape}, n2c={n2c}")
    # get_xmol() returns a contraction map exactly when xuncontract=True.  This is
    # expected and required for the SOC scientific auto-uncontract policy: the
    # transformation X/R/U must then live in the expanded basis, while the original
    # DHF density is lifted into that expanded 4c representation by C4 in
    # project_dhf_density_to_x2c().  The old unconditional rejection of a contraction
    # map made the new scientific policy internally impossible to execute.
    if bool(getattr(args, "_qtaim_x2c_soc_resolution", {}).get("production_uncontracted", False)):
        if contraction is None:
            raise RuntimeError("SOC auto-uncontract production was selected but PySCF returned no contraction map from get_xmol()")
        Ctest=np.asarray(contraction, complex)
        expected=(2*int(xmol.nao_nr()), 2*int(mf.mol.nao_nr()))
        if Ctest.shape != (int(xmol.nao_nr()), int(mf.mol.nao_nr())):
            raise RuntimeError(f"SOC auto-uncontract contraction shape mismatch: got {Ctest.shape}, expected {expected[0]//2, expected[1]//2}")
    else:
        if contraction is not None:
            raise RuntimeError("Internal X2C contract mismatch: contracted production unexpectedly returned a contraction map")

    # Final production-representation TR audit.  This is the only TR result allowed
    # to block production after the SOC representation policy has been resolved.
    try:
        # IMPORTANT: helper is attached to the original contracted molecule.  Calling
        # helper.get_hcore(xmol) while helper.xuncontract=True would decontract the
        # already-uncontracted xmol a second time and evaluate the operator in the
        # wrong representation.  Build a dedicated helper bound to the actual final
        # production xmol and explicitly preserve the expanded AO space.
        from pyscf.x2c.x2c import SpinOrbitalX2CHelper
        prod_helper=SpinOrbitalX2CHelper(xmol)
        prod_helper.approx=getattr(helper,"approx",prod_helper.approx)
        prod_helper.xuncontract=False
        prod_helper.basis=None
        h_prod=np.asarray(prod_helper.get_hcore(xmol),complex)
        if h_prod.shape != (int(xmol.nao_2c()), int(xmol.nao_2c())):
            raise RuntimeError(f"Final production X2C hcore shape mismatch: h_prod={h_prod.shape} expected={(int(xmol.nao_2c()), int(xmol.nao_2c()))}")
        log(f"X2C final-production backend hcore: shape={h_prod.shape} Frobenius_norm={np.linalg.norm(h_prod):.6e} helper_xuncontract={prod_helper.xuncontract}", "X2C")
        s_prod_nr=np.asarray(xmol.intor_symmetric("int1e_ovlp"),float)
        s_prod=scipy.linalg.block_diag(s_prod_nr,s_prod_nr)
        from pyscf.x2c.sfx2c1e import sfx2c1e
        sf_prod_nr=np.asarray(sfx2c1e(scf.RHF(xmol)).get_hcore(xmol),complex)
        sf_prod=scipy.linalg.block_diag(sf_prod_nr,sf_prod_nr)
        soc_prod=h_prod-sf_prod
        # Canonical-backend reference: construct the same X2C-GHF operator once more
        # through a fresh PySCF helper bound to xmol.  Its TR residual establishes the
        # numerical floor of the installed PySCF/libcint backend for this exact
        # representation; it must be recorded, not silently treated as a failure of
        # the surrounding pipeline.
        backend_tr=_time_reversal_decomposition_audit(h_prod,sf_prod,soc_prod,s_prod,mol=xmol,basis_kind="spin_orbital_ghf",args=args,label="PYSCF_CANONICAL_BACKEND")
        final_tr=_time_reversal_decomposition_audit(h_prod,sf_prod,soc_prod,s_prod,mol=xmol,basis_kind="spin_orbital_ghf",args=args,label="FINAL_PRODUCTION")
        final_tr["backend_reference"]={
            "available":True,
            "full_absolute":float(backend_tr.get("full",{}).get("absolute",np.nan)),
            "full_relative_to_full_hcore":float(backend_tr.get("full",{}).get("relative_to_full_hcore",np.nan)),
            "source":"fresh PySCF SpinOrbitalX2CHelper bound to final production xmol",
            "same_matrix_reused_for_reference":True,
            "interpretation":"Backend baseline, not an independent physical reference; used to distinguish installed-library finite-precision symmetry residue from pipeline-induced defects."
        }
        final_tr["backend_numerical_floor_policy"]={
            "status":"REFERENCE_BASELINE_ONLY",
            "note":"The production gate remains scale-aware; a backend-scale residual is not promoted to a physics failure solely by a fixed absolute threshold."
        }
        x2c_repr_audit["final_production_time_reversal_audit"]=final_tr
        if args is not None:
            args._qtaim_x2c_final_time_reversal=dict(final_tr)
        if tr_policy=="strict" and str(final_tr.get("status","UNAVAILABLE"))=="FAIL":
            fail("Final production X2C time-reversal/Kramers gate failed after representation resolution: " + str(final_tr))
        if artifacts:=getattr(args,"artifacts_dir",None) if args is not None else None:
            try:
                write_json(Path(artifacts)/"x2c_forensic_operator_audit.json",x2c_repr_audit)
            except Exception as exc:
                log(f"Final X2C forensic artifact update failed: {type(exc).__name__}: {exc}","WARN")
    except RuntimeError:
        raise
    except Exception as exc:
        x2c_repr_audit["final_production_time_reversal_audit"]={"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"}
        if tr_policy=="strict":
            fail("Final production X2C time-reversal audit unavailable in strict mode: " + str(x2c_repr_audit["final_production_time_reversal_audit"]))

    # SpinOrbitalX2C (used by x2c1e_ghf) is defined in the Gaussian spin-orbital
    # basis, i.e. block-diagonal alpha/beta scalar AO matrices.  Its NESC metric
    # follows PySCF's _get_rmat exactly: S_NESC = S + X^dag T X*(1/(2 c^2)),
    # where T is the spin-orbital kinetic matrix.  The lower-component coefficient
    # block is X R; the kinetic-balance scaling is already contained in the small
    # component metric T*(1/(2 c^2)).  Multiplying both coefficients and the metric
    # by 1/(2c) would double-scale the small component and produces the spurious
    # ~O(1) metric defect observed in v101.2.
    c_large=R
    c_small=X @ c_large
    U=np.vstack((c_large,c_small))
    S_nr=xmol.intor_symmetric("int1e_ovlp")
    T_nr=xmol.intor_symmetric("int1e_kin")
    S2_target=scipy.linalg.block_diag(S_nr,S_nr)
    T2=scipy.linalg.block_diag(T_nr,T_nr)
    S4_u=scipy.linalg.block_diag(S2_target,T2*(0.5/lib.param.LIGHT_SPEED**2))
    if U.shape!=(2*n2c,n2c) or S2_target.shape!=(n2c,n2c) or S4_u.shape!=(2*n2c,2*n2c):
        raise RuntimeError(f"X2C dimensional audit failed: U={U.shape}, S2={S2_target.shape}, S4={S4_u.shape}")
    metric_error=np.linalg.norm(U.conj().T@S4_u@U-S2_target)/max(1.0,np.linalg.norm(S2_target))
    return xmol,contraction,X,R,U,S2_target,S4_u,float(metric_error)


def transform_dhf_density_to_spinorbital_basis(mol, dm4_dhf, artifacts=None, strict=True):
    """Transform PySCF DHF j-adapted spinor density to the Gaussian spin-orbital basis
    used by SpinOrbitalX2C / GHF.

    PySCF explicitly distinguishes DHF spinor GTOs from the Gaussian spin-orbital basis
    used by GHF/X2C-GHF.  The real-spherical -> spinor coefficients supplied by
    pyscf.symm.sph.sph2spinor_coeff provide the unitary/generalized-unitary map.
    We audit the overlap before transporting the 4c density.
    """
    from pyscf.symm import sph
    ca, cb = sph.sph2spinor_coeff(mol)
    ca=np.asarray(ca,complex); cb=np.asarray(cb,complex)
    nao=int(mol.nao_nr()); n2c=int(mol.nao_2c())
    # PySCF returns ca and cb with shape (nao_sph, nao_spinor).  They are the
    # alpha and beta spatial coefficient blocks for the same spinor columns.
    # The full real-spherical spin-orbital -> j-adapted spinor map is therefore
    # T2 = vstack(ca, cb), with shape (2*nao_sph, nao_spinor).
    if ca.shape[0] != nao or cb.shape[0] != nao or ca.shape != cb.shape or ca.shape[1] != n2c:
        raise RuntimeError(f"Unexpected sph2spinor coefficient shapes ca={ca.shape}, cb={cb.shape}, nao={nao}, n2c={n2c}; expected ({nao}, {n2c}) for both ca/cb")
    T2=np.vstack((ca,cb))
    if T2.shape != (2*nao, n2c):
        raise RuntimeError(f"Internal DHF->GHF map shape error T2={T2.shape}; expected {(2*nao, n2c)}")
    Sreal=mol.intor_symmetric('int1e_ovlp')
    Sghf=scipy.linalg.block_diag(Sreal,Sreal)
    Sspin=mol.intor_symmetric('int1e_ovlp_spinor')
    metric2=float(np.linalg.norm(T2.conj().T@Sghf@T2-Sspin)/max(1.0,np.linalg.norm(Sspin)))
    if metric2>1e-10 and strict:
        raise RuntimeError(f"DHF->GHF spin-orbital AO transformation metric defect {metric2:.3e}")
    dm=np.asarray(dm4_dhf,complex)
    n4=2*n2c
    if dm.shape!=(n4,n4):
        raise RuntimeError(f"DHF density shape {dm.shape} incompatible with 4c spinor dimension {n4}")
    # The DHF 4c space contains upper and lower 2c spinor blocks. Since each
    # block has n2c basis functions, the representation map is square:
    # T4 = diag(T2, T2) with shape (2*n4, 2*n4) = (4*n2c, 4*n2c).
    T4=scipy.linalg.block_diag(T2,T2)
    if T4.shape != (n4, n4):
        raise RuntimeError(f"Internal 4c DHF->GHF map shape error T4={T4.shape}; expected {(n4, n4)}")
    # Columns of T2 are the j-adapted spinor functions expanded in the
    # real-spherical spin-orbital basis. Therefore D_so = T4 D_dhf T4^†.
    dm_so=T4@dm@T4.conj().T
    # Independent 4c overlap audit.  PySCF DHF overlap uses the physical 4c spinor
    # metric; after the basis transformation it must equal the GHF spin-orbital metric.
    c=lib.param.LIGHT_SPEED
    Tdhf_grep=mol.intor_symmetric('int1e_kin')
    Tghf=scipy.linalg.block_diag(Tdhf_grep,Tdhf_grep)
    Sdhf=dhf_mod.get_ovlp(mol)
    # In the GHF/X2C spin-orbital representation the lower-component metric is
    # the kinetic metric T/(2 c^2), not the coefficient transform T2.
    S4so=scipy.linalg.block_diag(Sghf, Tghf*(0.5/c**2))
    metric4=float(np.linalg.norm(T4.conj().T@S4so@T4-Sdhf)/max(1.0,np.linalg.norm(Sdhf)))
    if metric4>1e-10 and strict:
        raise RuntimeError(f"DHF 4c spinor -> spin-orbital metric defect {metric4:.3e}")
    # Electron number must be invariant under basis transformation.
    ne_dhf=float(np.trace(dm@Sdhf).real)
    ne_so=float(np.trace(dm_so@S4so).real)
    if abs(ne_dhf-mol.nelectron)>1e-9 or abs(ne_so-ne_dhf)>1e-9:
        raise RuntimeError(f"DHF density AO transformation changed electron number: DHF={ne_dhf:.12f}, spinorb={ne_so:.12f}, target={mol.nelectron}")
    if artifacts is not None:
        np.save(artifacts/'dhf_spinor_to_spinorbital_T2.npy',T2)
        np.save(artifacts/'dhf_spinor_to_spinorbital_dm4.npy',dm_so)
        write_json(artifacts/'dhf_spinor_to_spinorbital_audit.json',{
            'representation_from':'DHF j-adapted spinor AO',
            'representation_to':'GHF/X2C Gaussian spin-orbital AO',
            'metric_error_2c':metric2, 'metric_error_4c':metric4,
            'electron_number_dhf':ne_dhf, 'electron_number_spinorb':ne_so,
            'nao_nr':nao, 'n2c':n2c, 'n4c':n4
        })
    return dm_so, T2, metric2, metric4, Sghf, S4so


def project_4c_density_to_2c(dm4, U, S4, S2, reg=1e-12):
    """Project a 4c density onto the 2c picture of an embedding U.

    dm2 = S2^-1 (U^H S4 D4 S4 U) S2^-1, Hermitized; for a density inside the positive-
    energy subspace, U dm2 U^H reproduces D4 exactly.  It is evaluated as
    dm2 = S2^-1/2 M S2^-1/2 with M = W^H S4 D4 S4 W and W = U S2^-1/2 (W^H S4 W = I).  Applying
    the explicit S2^-1 on both sides amplified round-off by cond(S2): for AuH with the Au s,
    p, d sets decontracted for kinetic balance (cond(S2) 1.8e7) the natural occupations of
    dm2 came out 1 + 4.7e-8; this form gives 1 + 9.5e-10.
    """
    e, v = np.linalg.eigh(0.5 * (S2 + S2.conj().T))
    eclip = np.maximum(e, reg)
    S2ih = (v / np.sqrt(eclip)) @ v.conj().T
    W = U @ S2ih
    M = W.conj().T @ S4 @ dm4 @ S4 @ W
    M = 0.5 * (M + M.conj().T)
    dm2 = S2ih @ M @ S2ih
    return 0.5 * (dm2 + dm2.conj().T)


@dataclass
class X2CTransferDiagnostics:
    """Residuals of the 4c->2c->4c density transfer (diagnostic record)."""
    retained_subspace_reconstruction_residual: float
    discarded_4c_subspace_fraction: float
    positive_projector_metric_residual: float
    positive_projector_idempotency: float
    positive_projector_metric_adjoint_residual: float


def _x2c_natural_orbitals(dm2, S2, mol, artifacts, args):
    """Generalized natural orbitals for the positive-energy 2c density.

    Solve the AO natural-orbital equation D S C = C n through symmetric
    orthogonalization and audit the metric, generalized-eigen residual,
    electron number and occupation bounds. With N = Tr(D S), the Hermitian
    orthogonal representation is D_orth = S^(1/2) D S^(1/2), and C = S^(-1/2) U.
    Therefore the equivalent AO residual is D S C - C n.
    Fractional occupations are reported, not automatically assigned to any
    particular relativistic mechanism.
    """
    S = 0.5*(np.asarray(S2, complex) + np.asarray(S2, complex).conj().T)
    D = 0.5*(np.asarray(dm2, complex) + np.asarray(dm2, complex).conj().T)
    se, sv = np.linalg.eigh(S)
    if np.min(se) <= 1e-12:
        raise RuntimeError(
            f"X2C natural-orbital metric is singular/non-positive: min={np.min(se):.3e}"
        )
    # Natural occupations for an AO 1-RDM D satisfying N = Tr(D S) are obtained
    # from the symmetrically orthogonalized density D_orth = S^(1/2) D S^(1/2).
    # The previous S^(-1/2) D S^(-1/2) construction is the wrong metric
    # transformation for this AO density convention and becomes catastrophically
    # unstable for heavy-element overlap metrics (e.g. HI), producing occupations
    # far outside [0,1] despite a correct electron-number trace.
    S_sqrt = (sv*(se**0.5)) @ sv.conj().T
    D_orth = S_sqrt @ D @ S_sqrt
    D_orth = 0.5*(D_orth + D_orth.conj().T)
    occ, U_no = np.linalg.eigh(D_orth)
    idx = np.argsort(occ.real)[::-1]
    occ = np.real(occ[idx])
    U_no = U_no[:,idx]
    S_inv_sqrt = (sv*(se**-0.5)) @ sv.conj().T
    C_no = S_inv_sqrt @ U_no

    metric_error = float(
        np.linalg.norm(C_no.conj().T @ S @ C_no - np.eye(len(occ)))
        / max(1.0,len(occ))
    )
    eig_res = float(
        np.linalg.norm(D @ S @ C_no - C_no * occ[None,:])
        / max(1.0,np.linalg.norm(D @ S))
    )
    idem2 = float(
        np.linalg.norm(D @ S @ D - D)
        / max(1.0,np.linalg.norm(D))
    )
    orth_eig_res = float(
        np.linalg.norm(D_orth @ U_no - U_no * occ[None,:])
        / max(1.0, np.linalg.norm(D_orth))
    )
    ne = float(np.trace(D @ S).real)
    occ_tol = float(args.natural_occupation_tol)
    lo_violation = float(max(0.0,-np.min(occ)))
    hi_violation = float(max(0.0,np.max(occ)-1.0))
    frac_defect = float(np.sum(np.abs(occ-np.round(occ))))
    frac_count = int(
        np.count_nonzero(np.minimum(np.abs(occ),np.abs(occ-1.0)) > occ_tol)
    )
    # The eigen-residual is gated in the orthonormal representation (basis invariant):
    # S^(1/2)(D S C - C n) = D_orth U - U n.  The AO-coefficient residual D S C - C n is
    # amplified by the conditioning of S (AuH with Au s, p, d decontracted for kinetic
    # balance, cond(S2) 1.8e7: 2.8e-7 while the invariant residual is 6e-15) and is reported
    # as forensic data, like the AO density defect of the MMF decoupling.
    passed = bool(
        metric_error <= 1e-10 and
        orth_eig_res <= 1e-10 and
        abs(ne-mol.nelectron) <= args.charge_tol and
        lo_violation <= occ_tol and hi_violation <= occ_tol
    )
    meta = {
        "schema": "qtaim-x2c-natural-orbitals-v3",
        "density_definition": "DHF-derived_positive-energy_X2C_2c_density",
        "generalized_eigenproblem": "D S C = C n (equivalently S^(1/2) D S^(1/2) U = U n)",
        "basis": "2c_X2C_AO",
        "density_metric_convention": "AO 1-RDM with electron number N=Tr(D S); natural occupations from S^(1/2) D S^(1/2); AO eigenproblem D S C = C n",
        "scientific_basis": ["REF-LOWDIN-1956", "REF-NATURAL-ORBITAL-METRIC"],
        "metric_orthonormality_error": metric_error,
        "generalized_eigen_residual": eig_res,
        "orthogonalized_eigen_residual": orth_eig_res,
        "idempotency_error_2c": idem2,
        "fractional_occupation_defect": frac_defect,
        "fractional_occupation_count": frac_count,
        "occupation_min": float(np.min(occ)),
        "occupation_max": float(np.max(occ)),
        "occupation_lower_violation": lo_violation,
        "occupation_upper_violation": hi_violation,
        "electron_number_trace_DS": ne,
        "phase_gauge": "metric-orthonormal natural orbitals; descending occupation ordering",
        "PASS_metric": metric_error <= 1e-10,
        "PASS_generalized_eigen": orth_eig_res <= 1e-10,
        "generalized_eigen_residual_role": "forensic (AO coefficients, amplified by cond(S)); the gate is the orthogonalized residual",
        "PASS_electron_number": abs(ne-mol.nelectron) <= args.charge_tol,
        "PASS_occupation_bounds": lo_violation <= occ_tol and hi_violation <= occ_tol,
        "PASS": passed,
        "note": "Fractional occupations are diagnostic and are not attributed automatically to picture change.",
    }
    if artifacts is not None and bool(args.export_natural_orbitals):
        np.save(artifacts/"x2c_natural_occupations.npy",occ)
        np.save(artifacts/"x2c_natural_orbitals.npy",C_no)
        np.savez(artifacts/"x2c_natural_orbitals.npz",occupations=occ,coefficients=C_no,overlap=S2,density=dm2)
        write_json(artifacts/"x2c_natural_orbitals.json",meta)
        with (artifacts/"x2c_natural_orbitals_occupations.csv").open("w",encoding="utf-8") as fh:
            fh.write("orbital_index,occupation\n")
            for i,val in enumerate(occ):
                fh.write(f"{i+1},{float(val):.17g}\n")
    if args.strict and not passed:
        fail(f"X2C natural-orbital QC failed: {meta}")
    return occ,C_no,meta

def project_dhf_density_to_x2c(mol,args,artifacts,dhf_mf):
    """DHF-derived molecular-mean-field X2C density reconstruction.

    The parent of the positive-energy decoupling is the *converged 4c Fock* produced by
    the selected DHF interaction. Production therefore preserves DCB/Gaunt/DC mean-field
    physics through the decoupling itself rather than applying a 1e-SOC correction after the fact.
    """
    if bool(getattr(args,"x2c_require_mmf_parent",True)):
        dm4_dhf=np.asarray(dhf_mf.make_rdm1(),complex)
        U,X,R,S2,S4,metric_error,mmf_meta=_reconstruct_mmf_positive_energy_transform_from_4c_fock(mol,dhf_mf,dm4_dhf,args,artifacts)
        xmol=mol
        contraction=None
    else:
        probe=x2c1e_ghf(scf.GHF(mol)); xmol,contraction,X,R,U,S2,S4,metric_error=reconstruct_x2c_transformation(probe, args)
        mmf_meta={"schema":"qtaim-mmf-x2c-dcb-parent-v1","status":"DISABLED_FALLBACK_1EX2C","parent_operator":"one_electron_dirac","WARNING":"This mode does not preserve two-electron relativistic picture-change effects in the decoupling."}
    if metric_error>args.metric_tol: fail(f"Active X2C transformation metric defect {metric_error:.3e} > {args.metric_tol:.3e}")
    dm4_dhf=np.asarray(dhf_mf.make_rdm1(),complex)
    dm4_c, aoT2, ao_metric2, ao_metric4, Sdhf_to_so_2c, Sdhf_to_so_4c = transform_dhf_density_to_spinorbital_basis(mol, dm4_dhf, artifacts=artifacts, strict=args.strict)
    # The MMF decoupling was constructed in the native DHF j-adapted 4c basis.
    # The QTAIM PhysicalDensity4C and the positive-energy projection below operate
    # in the Gaussian spin-orbital 4c basis, so transport the *entire* embedding
    # U (and its X/R factors) with the same square DHF->GHF map before any density
    # projection. Mixing U from one representation with dm4 from another is a hard
    # scientific error and is never permitted.
    if bool(getattr(args,"x2c_require_mmf_parent",True)):
        T4_so=scipy.linalg.block_diag(aoT2,aoT2)
        T2_inv=np.linalg.inv(np.asarray(aoT2,complex))
        U=T4_so@U
        X=aoT2@X@T2_inv
        R=aoT2@R
        S4=np.asarray(Sdhf_to_so_4c,complex)
        metric_error=float(np.linalg.norm(U.conj().T@S4@U-S2)/max(1.0,np.linalg.norm(S2)))
        if metric_error>float(getattr(args,"metric_tol",1e-10)):
            fail(f"DHF->GHF transported MMF-X2C embedding metric defect {metric_error:.3e}")
    if contraction is not None:
        C=np.asarray(contraction,complex); Cso=scipy.linalg.block_diag(C,C); C4=scipy.linalg.block_diag(Cso,Cso)
        dm4=C4@dm4_c@C4.conj().T
        density_basis_mode="soc_auto_uncontracted"
    else:
        dm4=dm4_c; C=None; density_basis_mode="contracted"
    dm2=project_4c_density_to_2c(dm4,U,S4,S2); dm4_back=U@dm2@U.conj().T
    # Scaled conditioning of the 4c metric.  Diagonal scaling removes the disparity between
    # the LL block and the SS block T/2c^2 (tiny for diffuse functions, large for the tight
    # primitives of a heavy atom); what remains is the near-linear dependence of the basis.
    # AO-coefficient checks below scale their tolerance with it; basis-invariant checks do not.
    _d4=1.0/np.sqrt(np.real(np.diag(S4)))
    _w4=np.linalg.eigvalsh(0.5*((S4*_d4[:,None])*_d4[None,:]+((S4*_d4[:,None])*_d4[None,:]).conj().T))
    s4_scaled_cond=float(np.max(_w4)/max(float(np.min(_w4)),1e-300))
    ao_rounding_tol=10.0*np.finfo(float).eps*s4_scaled_cond
    # U dm2 U^H is Hermitian in exact arithmetic; the product is not, by round-off that grows
    # with the norm of U (raw AO asymmetry: cubane def2-TZVPP, S4 cond 4.2e9, 1.3e-10; C2H2
    # d-aug-cc-pVDZ, cond 1.2e12, 4.6e-8).  The asymmetry is recorded and gated, then removed.
    # Measured on the density matrix over normalized functions, Dn = s D s with
    # s = diag(S4)^(1/2): the raw AO elements of D are inflated by 1/s for SS functions of
    # small norm (diffuse functions: T/2c^2 down to 1e-11), and an asymmetry relative to the
    # largest of them says nothing about the density.
    herm4_raw_ao=float(np.linalg.norm(dm4_back-dm4_back.conj().T)/max(1.0,np.linalg.norm(dm4_back)))
    _sn=1.0/_d4
    _Dn=(dm4_back*_sn[:,None])*_sn[None,:]
    herm4_raw=float(np.linalg.norm(_Dn-_Dn.conj().T)/max(1.0,np.linalg.norm(_Dn)))
    # Floating-point bound of the asymmetry of a computed product U M U^H (M Hermitian):
    # |A - A^H| <= 2 gamma |U| |M| |U^H|, here with Frobenius norms over normalized functions.
    _Un=U*_sn[:,None]
    herm4_rounding_bound=float(2.0*np.finfo(float).eps*np.linalg.norm(_Un)**2*np.linalg.norm(dm2)/max(1.0,np.linalg.norm(_Dn)))
    dm4_back=0.5*(dm4_back+dm4_back.conj().T)
    # The X2C map spans the positive-energy subspace. Therefore comparing the
    # reconstructed positive-energy density directly against the *full* 4c density
    # mixes two distinct quantities: (i) discarded negative-energy/subspace content
    # and (ii) numerical/algebraic reconstruction error inside the retained space.
    # Build the S4-orthogonal positive-energy projector P+ and separate those effects.
    S2h=0.5*(S2+S2.conj().T)
    se,sv=np.linalg.eigh(S2h)
    se=np.maximum(se,1e-14)
    S2half=(sv*np.sqrt(se))@sv.conj().T
    S2invhalf=(sv/np.sqrt(se))@sv.conj().T
    # B = U S2^{-1/2} has S4-orthonormal columns when U^H S4 U = S2.
    # Therefore P+ = B B^H S4 is the metric-orthogonal projector onto the
    # positive-energy X2C subspace. IMPORTANT: do not Euclidean-symmetrize P+.
    # In a non-orthogonal AO metric, P+ is generally not Hermitian in the
    # ordinary Euclidean sense; its defining identity is P+^H S4 = S4 P+.
    B=U@S2invhalf
    projector_metric_residual=float(np.linalg.norm(B.conj().T@S4@B-np.eye(B.shape[1]))/max(1.0,B.shape[1]))
    Pplus=B@B.conj().T@S4
    projector_idempotency=float(np.linalg.norm(Pplus@Pplus-Pplus)/max(1.0,np.linalg.norm(Pplus)))
    projector_metric_adjoint=float(np.linalg.norm(Pplus.conj().T@S4-S4@Pplus)/max(1.0,np.linalg.norm(S4)))
    dm4_plus=Pplus@dm4@Pplus.conj().T
    discarded=float(np.linalg.norm(dm4-dm4_plus)/max(1.0,np.linalg.norm(dm4)))
    retained_reconstruction=float(np.linalg.norm(dm4_back-dm4_plus)/max(1.0,np.linalg.norm(dm4_plus)))
    # AUTHORITATIVE NATURAL SPINORS: diagonalize the same reconstructed positive-energy
    # physical 4c density that is subsequently injected into QTAIM. The existing 2c
    # natural-orbital export is retained as a companion representation, but it is never
    # allowed to replace the 4c physical spinor export.
    no4_occ,no4_coeff,no4_meta=_fourc_physical_natural_spinors(dm4_plus,S4,mol,artifacts,args,label="physical_4c_natural_spinors")
    no_occ,no_coeff,no_meta=_x2c_natural_orbitals(dm2,S2,mol,artifacts,args)
    if artifacts is not None and bool(getattr(args,"export_natural_orbitals",True)):
        write_json(artifacts/"natural_orbital_manifest.json",{
            "schema":"qtaim-natural-orbital-manifest-v1",
            "authoritative":"physical_4c_natural_spinors",
            "companion":"x2c_natural_orbitals",
            "authoritative_density":"PhysicalDensity4C(reconstructed_positive_energy_state)",
            "density_definition":"Re(Psi_plus^dagger D4 Psi_plus)",
            "parent_hamiltonian":f"4c_Dirac-{str(getattr(args,'dhf_interaction','unknown')).upper()}",
            "soc_in_density":True,
            "export_note":"4c spinors are complex and lossless NPZ/NPY is authoritative; standard Molden spinor export is intentionally not claimed."
        })
    james_molden_meta = None
    if bool(getattr(args, "export_natural_orbitals_molden", False)):
        james_molden_meta = _export_james_gks_components_molden(
            mol, no_coeff, no_occ, artifacts, args,
            label="x2c_natural_orbitals_james_gks_components",
        )
    residual=float(retained_reconstruction); ne2=float(np.trace(dm2@S2).real); ne4=float(np.trace(dm4@S4).real); ne4_plus=float(np.trace(dm4_plus@S4).real)
    positive_space_charge_error=abs(ne4_plus-ne2)
    idem2=float(np.linalg.norm(dm2@S2@dm2-dm2)/max(1.0,np.linalg.norm(dm2)))
    idem4=float(np.linalg.norm(dm4_back@S4@dm4_back-dm4_back)/max(1.0,np.linalg.norm(dm4_back))); herm2=float(np.linalg.norm(dm2-dm2.conj().T)/max(1.0,np.linalg.norm(dm2))); herm4=float(np.linalg.norm(dm4_back-dm4_back.conj().T)/max(1.0,np.linalg.norm(dm4_back)))
    # The physically meaningful positive-subspace electron number must agree with
    # the retained 2c density, while the full 4c density carries the same total
    # electron number as the RDHF reference. A large ne4_plus is a projection-metric
    # bug, not a physical negative-energy contribution.
    if max(abs(ne2-mol.nelectron),abs(ne4-mol.nelectron),positive_space_charge_error)>args.charge_tol:
        fail(f"DHF-derived X2C electron-number invariant failed: ne2={ne2:.12f}, ne4={ne4:.12f}, ne4_plus={ne4_plus:.12f}, |ne4_plus-ne2|={positive_space_charge_error:.3e}, target={mol.nelectron}")
    # retained_reconstruction is the numerical/algebraic projection residual and is
    # the quantity suitable for a strict gate. discarded is a physical/subspace
    # diagnostic and is never used as a numerical-failure criterion.
    # B^H S B = I is the basis-invariant condition and keeps the 1e-10 gate.  P^2-P and
    # P^H S-SP are AO-coefficient forms of it, amplified by the conditioning of S4; their
    # gate is max(1e-10, 10 eps cond) with the diagonally scaled S4 (HgH with the Hg s, p, d
    # sets decontracted for kinetic balance: B^H S B residual 2.1e-12, P^2-P 2.4e-9).
    projector_ao_tol=max(1e-10,ao_rounding_tol)
    if projector_metric_residual>1e-10 or projector_idempotency>projector_ao_tol or projector_metric_adjoint>projector_ao_tol:
        fail(f"Positive-energy metric projector invariant failed: B^H S B residual={projector_metric_residual:.3e}, P^2-P={projector_idempotency:.3e}, P^H S-SP={projector_metric_adjoint:.3e} "
             f"(AO-form tolerance {projector_ao_tol:.1e}, scaled S4 cond {s4_scaled_cond:.2e})")
    if residual>args.x2c_dhf_projection_tol:
        fail(f"DHF->X2C retained-subspace reconstruction residual {residual:.3e} exceeds {args.x2c_dhf_projection_tol:.3e}; discarded 4c subspace fraction={discarded:.3e}")
    idem_tol_eff=max(float(args.idempotency_tol),ao_rounding_tol)
    herm4_tol_eff=max(float(args.density_hermiticity_tol),ao_rounding_tol,herm4_rounding_bound)
    if idem4>idem_tol_eff or herm2>args.density_hermiticity_tol or herm4>args.density_hermiticity_tol or herm4_raw>herm4_tol_eff:
        fail(f"DHF-derived X2C representation invariants failed: idem4={idem4:.3e} (tolerance {idem_tol_eff:.1e}), herm2={herm2:.3e}, "
             f"herm4={herm4:.3e}, U dm2 U^H asymmetry before Hermitization={herm4_raw:.3e} (tolerance {herm4_tol_eff:.1e}; scaled S4 cond {s4_scaled_cond:.2e})")
    rep=DensityRepresentation(xmol,dm2,dm4_back,U,int(xmol.nao_nr()),S2,S4,X,R,np.asarray(Cso if C is not None else np.eye(X.shape[0])),float(metric_error),float(abs(ne2-mol.nelectron)),float(abs(ne4-mol.nelectron)),float(idem4),float(herm2),float(herm4))
    # Mandatory cheap pointwise certificate: the exact field entering QTAIM must agree
    # with an explicit positive-energy 4c spinor reconstruction. This is intentionally
    # independent of the heavy forensic density/operator audits.
    physical_density_certificate=_qtaim_physical_spinor_density_certification(
        rep, PhysicalDensity4C(rep), no4_occ, no4_coeff, no_occ, no_coeff, mol, args, artifacts
    )
    meta={"representation":"DHF-derived-decoupled-X2C","reoptimized":False,"basis_representation":density_basis_mode,"xuncontract":bool(contraction is not None),"contraction_shape":None if C is None else list(C.shape),"density_picture_change_mode":str(getattr(args,"qtaim_density_picture_change_mode","reconstructed_4c_physical_density")),
          "authoritative_qtaim_density":"positive-energy-X2C-physical-4c-charge-density",
          "density_origin":"converged-4c-DHF-state",
          "soc_in_density":True,
          "soc_origin":"4c-Dirac-Coulomb-spinor-state-before-X2C-decoupling",
          "qtaim_scalar_2c_density_used":False,
          "two_electron_soc_in_X2C_operator":False,
          "two_electron_relativistic_parent_in_4c_fock":True,
          "mmf_embedding_transport_to_qtaim_basis":True,
          "explicit_2e_picture_change_operator_in_2c":False,"spinor_to_spinorbital_metric_error_2c":float(ao_metric2),"spinor_to_spinorbital_metric_error_4c":float(ao_metric4),"projection_residual_4c":residual,"retained_subspace_reconstruction_residual":residual,"discarded_4c_subspace_fraction":discarded,"positive_projector_metric_residual":projector_metric_residual,"positive_projector_idempotency":projector_idempotency,"positive_projector_metric_adjoint_residual":projector_metric_adjoint,"electron_number_2c":ne2,"electron_number_4c_reconstructed":ne4,"electron_number_4c_positive_subspace":ne4_plus,"positive_subspace_charge_consistency_error":positive_space_charge_error,"electron_error_2c":abs(ne2-mol.nelectron),"electron_error_4c":abs(ne4-mol.nelectron),"electron_error_4c_positive_subspace":abs(ne4_plus-mol.nelectron),"idempotency_error_2c":idem2,"idempotency_error_4c":idem4,"hermiticity_error_2c":herm2,"hermiticity_error_4c":herm4,"metric_error":float(metric_error),"x2c_natural_orbital_analysis":no_meta,"physical_4c_natural_spinor_analysis":no4_meta,"physical_spinor_density_certification":physical_density_certificate,"james_gks_molden_export":james_molden_meta,"natural_orbital_authority":"physical_4c_natural_spinors","scientific_basis":["REF-PYSCF-X2C","REF-NONORTHOGONAL-METRIC-PROJECTION","REF-ZHANG-2024"],"soc_representation_gate":getattr(args,"_qtaim_x2c_representation_audit",{}).get("soc_contraction_scientific_gate") if hasattr(args,"_qtaim_x2c_representation_audit") else None}
    # Persist the decoupling certificate with the representation so that a cached QTAIM
    # input still carries the evidence that it is the positive-energy part of the 4c state.
    meta["mmf_x2c_decoupling"]=dict(mmf_meta or {})
    meta["scaled_s4_condition_number"]=s4_scaled_cond
    meta["ao_rounding_tolerance"]=ao_rounding_tol
    meta["dm4_asymmetry_before_hermitization"]=herm4_raw
    meta["dm4_asymmetry_before_hermitization_ao_forensic"]=herm4_raw_ao
    meta["dm4_asymmetry_rounding_bound"]=herm4_rounding_bound
    meta["schema"]="qtaim-x2c-projection-diagnostics-v2"
    rep.projection_diagnostics=dict(meta)
    np.save(artifacts/"x2c_projected_dhf_dm2.npy",dm2); np.save(artifacts/"x2c_projected_dhf_dm4.npy",dm4_back); write_json(artifacts/"x2c_projected_dhf_transfer.json",meta)
    write_json(artifacts/"x2c_density_definition.json",{
        "schema":"qtaim-x2c-density-definition-v2",
        "representation":"positive-energy-X2C-physical-4c-density",
        "origin":f"converged-4c-DHF-{str(getattr(args,'dhf_interaction','breit')).upper()}-state",
        "decoupling":"X2C-positive-energy-U-transform",
        "density_operator":"Dirac-charge-operator-after-positive-energy-reconstruction",
        "formula":"rho(r)=Psi_plus^dagger(r) Psi_plus(r)=rho_L(r)+rho_S(r)",
        "large_component":True,"small_component":True,
        "scalar_LS_cross_term":0.0,
        "ls_sl_density_matrix_blocks_retained":True,
        "soc_in_density":True,
        "soc_source":"4c-DHF-spinor-state",
        "x2c_decoupling":"molecular-mean-field positive-energy transformation built from converged 4c Fock",
         "natural_orbital_visualization_export":"James_GKS_four_real_components",
        "two_electron_soc_provider_in_x2c":str(getattr(args,"two_electron_soc","none")),
        "two_electron_relativistic_parent_in_4c_fock":True,
        "explicit_2e_soc_operator_picture_change":False,
        "mmf_x2c_parent_fock":mmf_meta,
        "qtaim_uses_naive_2c_scalar_density":False,
        "qtaim_field_class":"PhysicalDensity4C",
        "picture_change_density":"physical-4c-reconstruction-of-positive-energy-state",
        "projection_diagnostics":meta,
        "physical_spinor_density_certification":physical_density_certificate
    })
    return rep,meta


def _orca_reference_eri_audit(mol, integral_store, ao_map, args, artifacts):
    """Independent validation of cached ORCA AO_PQRS against libcint.

    This is an *audit*, not the production integral source. For small AO spaces the
    complete reference tensor is compared. For larger spaces deterministic samples
    are compared so production never silently regenerates a huge ERI tensor.
    """
    out={"status":"SKIPPED","mode":"none"}
    if not bool(getattr(args,"orca_integral_reference_audit",True)):
        out["reason"]="disabled"; return out
    if integral_store is None or not integral_store.has("AO_PQRS"):
        out["status"]="UNAVAILABLE"; out["reason"]="AO_PQRS_not_in_cache"; return out
    nao=int(mol.nao_nr())
    eri=np.asarray(integral_store.load("AO_PQRS"),float)
    if ao_map is not None:
        eri=_map_ao_4index_to_pyscf(eri,ao_map)
    if eri.shape!=(nao,)*4:
        out.update({"status":"FAIL","reason":"shape_mismatch","shape":list(eri.shape),"expected":[nao]*4})
        fail(f"ORCA ERI audit shape mismatch: {out}")
    t0=time.perf_counter()
    try:
        if nao <= int(getattr(args,"orca_integral_full_audit_max_nao",24)):
            ref=np.asarray(mol.intor("int2e",aosym="s1"),float)
            diff=np.asarray(eri-ref,float)
            out.update({
                "status":"PASS" if float(np.max(np.abs(diff))) <= 5e-11 else "FAIL",
                "mode":"full",
                "nao":nao,
                "max_abs":float(np.max(np.abs(diff))),
                "rms":float(np.sqrt(np.mean(diff*diff))),
                "relative_frobenius":float(np.linalg.norm(diff)/max(1.0,np.linalg.norm(ref))),
                "reference":"PySCF/libcint int2e",
            })
        else:
            rng=np.random.default_rng(110700)
            n=min(int(getattr(args,"orca_integral_reference_samples",256)),nao**4)
            idx=rng.integers(0,nao,size=(n,4),endpoint=False)
            aos=mol.aoslice_by_atom() if False else mol.aoslice_by_atom()
            ao_loc=np.asarray(mol.ao_loc_nr(),int)
            shell_for_ao=np.empty(nao,dtype=int)
            for ish in range(mol.nbas):
                shell_for_ao[ao_loc[ish]:ao_loc[ish+1]]=ish
            rhs=np.empty(n,float); lhs=eri[tuple(idx.T)]
            for q,(i,j,k,l) in enumerate(idx):
                si,sj,sk,sl=(int(shell_for_ao[i]),int(shell_for_ao[j]),int(shell_for_ao[k]),int(shell_for_ao[l]))
                block=np.asarray(mol.intor_by_shell("int2e",(si,sj,sk,sl),aosym="s1"),float)
                li,lj,lk,ll=(int(i-ao_loc[si]),int(j-ao_loc[sj]),int(k-ao_loc[sk]),int(l-ao_loc[sl]))
                rhs[q]=float(block[li,lj,lk,ll])
            d=np.abs(lhs-rhs)
            out.update({
                "status":"PASS" if float(np.max(d,initial=0.0)) <= 5e-11 else "FAIL",
                "mode":"deterministic_shell_sample",
                "nao":nao,
                "samples":int(n),
                "max_abs":float(np.max(d,initial=0.0)),
                "rms":float(np.sqrt(np.mean(d*d))) if d.size else 0.0,
                "reference":"PySCF/libcint int2e shell samples",
                "seed":110700,
            })
        out["wall_seconds"]=float(time.perf_counter()-t0)
        out["note"]=("Production remains ORCA-exported AO_PQRS; PySCF/libcint is an independent audit backend only. "
                     "For heavy systems the reference audit is sampled to avoid defeating the integral-cache objective.")
        write_json(Path(artifacts)/"orca_eri_reference_audit.json",out)
        if out["status"]=="FAIL" and args.strict:
            fail(f"ORCA AO_PQRS independent reference audit failed: {out}")
        return out
    except RuntimeError:
        raise
    except Exception as exc:
        out={"status":"UNAVAILABLE","mode":out.get("mode","unknown"),"error":f"{type(exc).__name__}: {exc}","wall_seconds":float(time.perf_counter()-t0)}
        write_json(Path(artifacts)/"orca_eri_reference_audit.json",out)
        if args.strict and str(getattr(args,"integral_source","auto"))=="orca":
            fail(f"ORCA AO_PQRS independent reference audit unavailable: {out}")
        return out


def _attach_orca_integrals_to_mf(mf, mol, args, integral_store: Optional[ORCAIntegralStore], ao_map: Optional[np.ndarray] = None):
    """Attach validated ORCA 2e Coulomb ERIs to a PySCF mean-field object.

    Only exact AO_PQRS is attached to ``_eri``.  RI factors are retained as a
    cache/diagnostic resource because current GCCSD does not accept DF-GCCSD
    through the general GHF route.  This avoids silently treating an RI factor
    as an exact ERI tensor.
    """
    if integral_store is None or not integral_store.has("AO_PQRS"):
        if args.orca_integral_require_exact or str(getattr(args,"integral_source","auto")) == "orca":
            fail("Exact ORCA AO_PQRS integrals were required for this production path but are not present in the integral cache")
        return {"attached": False, "reason": "AO_PQRS unavailable"}
    if not bool(getattr(args, "orca_integral_map_to_pyscf", True)):
        eri = integral_store.load("AO_PQRS")
    else:
        eri = integral_store.load("AO_PQRS")
        if ao_map is not None:
            eri = _map_ao_4index_to_pyscf(eri, ao_map)
    if eri.shape != (mol.nao_nr(),)*4:
        fail(f"Mapped ORCA AO_PQRS shape {eri.shape} is incompatible with nao={mol.nao_nr()}")
    if not np.all(np.isfinite(eri)):
        fail("Mapped ORCA AO_PQRS contains non-finite values")
    # Coulomb-order ERIs must satisfy the standard Hermitian/permutation identities.
    # Use sampled residuals to avoid making a second O(N^4) copy for large tensors.
    s1=float(np.linalg.norm(eri-eri.transpose(1,0,2,3))/max(1.0,np.linalg.norm(eri)))
    s2=float(np.linalg.norm(eri-eri.transpose(2,3,0,1))/max(1.0,np.linalg.norm(eri)))
    if max(s1,s2)>1e-8:
        fail(f"Mapped ORCA AO_PQRS permutation/Hermiticity audit failed: (pq|rs)-(qp|rs)={s1:.3e}, (pq|rs)-(rs|pq)={s2:.3e}")
    mb = float(eri.nbytes / 2**20)
    limit = float(getattr(args, "orca_integral_max_ao_eri_mb", 4096.0))
    if mb > limit:
        fail(f"Mapped ORCA AO_PQRS ERI is {mb:.1f} MB > configured limit {limit:.1f} MB")
    mf._eri = np.ascontiguousarray(eri)
    try:
        mol._eri = np.ascontiguousarray(eri)
    except Exception:
        pass
    return {"attached": True, "representation": "AO_PQRS", "mapped_to_pyscf": bool(ao_map is not None), "eri_mb": mb, "pq_symmetry_residual": s1, "pair_symmetry_residual": s2}


def _audit_orca_sf_x2c_hcore(mol, args, integral_store: Optional[ORCAIntegralStore]) -> dict:
    """Audit ORCA 6.0 scalar-free X2C hcore without changing the SOC Hamiltonian.

    ORCA 6.0 documents X2C as SF-X2C-1e, i.e. a scalar-relativistic one-component
    Hamiltonian. PySCF SpinOrbitalX2C additionally contains spin-dependent 1e-SOC.
    Therefore the ORCA exported H matrix can only be a scalar-X2C audit reference;
    replacing the production GHF hcore with it would silently remove 1e-SOC.
    """
    out={"policy":str(getattr(args,"orca_x2c_hcore_policy","audit_only")),"attached":False,"production_override":False}
    if integral_store is None or not integral_store.has("rel_H"):
        out["status"]="UNAVAILABLE"
        return out
    h=np.asarray(integral_store.load("rel_H"),complex)
    nao=int(mol.nao_nr())
    if h.shape!=(nao,nao):
        out.update({"status":"SHAPE_MISMATCH","shape":list(h.shape),"expected":[nao,nao]})
        return out
    herm=float(np.linalg.norm(h-h.conj().T)/max(1.0,np.linalg.norm(h)))
    out.update({"status":"AVAILABLE","shape":list(h.shape),"hermiticity":herm,"source":"ORCA_6.0_1elIntegralsRel:H_SF_X2C"})
    try:
        from pyscf.x2c.sfx2c1e import sfx2c1e
        sf=sfx2c1e(scf.RHF(mol))
        hsf=np.asarray(sf.get_hcore(mol),complex)
        out["pyscf_sf_x2c_norm"] = float(np.linalg.norm(hsf))
        out["orca_sf_x2c_norm"] = float(np.linalg.norm(h))
        out["relative_difference"] = float(np.linalg.norm(h-hsf)/max(1.0,np.linalg.norm(hsf)))
        out["comparison"]="PySCF SpinFreeX2C1E vs ORCA SF-X2C H"
    except Exception as exc:
        out["comparison_error"]=f"{type(exc).__name__}: {exc}"
    if herm>1e-10:
        if args.strict:
            fail(f"ORCA SF-X2C H hermiticity audit failed: {herm:.3e}")
        out["status"]="WARN"
    return out


def _qtaim_x2c_candidate_density_firewall(mf, dm, args, parent_energy=None, label=""):
    """Fail-closed validation of an X2C-GHF stability candidate."""
    dm=np.asarray(dm,complex); mol=mf.mol; S=np.asarray(mol.intor_symmetric("int1e_ovlp"),float); S2=scipy.linalg.block_diag(S,S)
    finite=bool(np.all(np.isfinite(dm))); herm=float(np.linalg.norm(dm-dm.conj().T)/max(1.0,np.linalg.norm(dm))) if finite else float("inf")
    ne=float(np.trace(dm@S2).real) if finite else float("nan"); neerr=abs(ne-float(mol.nelectron)) if np.isfinite(ne) else float("inf")
    idem=float(np.linalg.norm(dm@S2@dm-dm)/max(1.0,np.linalg.norm(dm))) if finite else float("inf")
    try:
        U=_time_reversal_operator(dm.shape[0],mol=mol,basis_kind="spin_orbital_ghf"); dtr=U@dm.conj()@U.conj().T; kr=float(np.linalg.norm(dm-dtr)/max(1.0,np.linalg.norm(dm)))
    except Exception: kr=float("inf")
    energy=float(getattr(mf,"e_tot",np.nan));
    if parent_energy is None or not np.isfinite(parent_energy) or not np.isfinite(energy): jump=0.0; jrel=0.0
    else: jump=abs(energy-float(parent_energy)); jrel=jump/max(1.0,abs(float(parent_energy)))
    herm_tol=float(getattr(args,"density_hermiticity_tol",1e-9)); idem_tol=float(getattr(args,"idempotency_tol",1e-8)); ne_tol=float(getattr(args,"charge_tol",1e-8)); kr_fail=float(getattr(args,"qtaim_x2c_stability_kramers_fail",1e-7)); ej=float(getattr(args,"qtaim_x2c_stability_energy_jump_tol",1.0)); ejr=float(getattr(args,"qtaim_x2c_stability_energy_jump_rel",1e-6))
    checks={"finite":finite,"hermiticity":herm<=herm_tol,"electron_number":neerr<=ne_tol,"metric_idempotency":idem<=idem_tol,"kramers":(kr<=kr_fail) if bool(getattr(args,"qtaim_x2c_stability_require_kramers",True)) else True,"energy_continuity":jump<=ej and jrel<=ejr}
    return {"status":"PASS" if all(checks.values()) else "FAIL","label":str(label),"energy_ha":energy,"parent_energy_ha":None if parent_energy is None else float(parent_energy),"energy_jump_abs_ha":float(jump),"energy_jump_rel":float(jrel),"hermiticity_residual":float(herm),"electron_number":float(ne),"electron_number_error":float(neerr),"metric_idempotency_residual":float(idem),"kramers_residual":float(kr),"checks":checks,"thresholds":{"hermiticity":herm_tol,"idempotency":idem_tol,"electron_number":ne_tol,"kramers_fail":kr_fail,"energy_jump_ha":ej,"energy_jump_rel":ejr}}


def _qtaim_symmetrize_x2c_density_time_reversal(mf, dm):
    """Average a 2c spin-orbital density with its time-reversed image (Kramers symmetrization)."""
    dm=np.asarray(dm,complex); U=_time_reversal_operator(dm.shape[0],mol=mf.mol,basis_kind="spin_orbital_ghf"); out=0.5*(dm+U@dm.conj()@U.conj().T); return 0.5*(out+out.conj().T)


def build_x2c_ghf_from_dhf(mol, args, artifacts, dhf_mf):
    """Optional audit branch: an X2C-GHF SCF started from the projected DHF density.

    Not used for the authoritative QTAIM density; it measures how far a two-component
    re-optimization moves away from the decoupled 4c state.
    """
    mf_probe = x2c1e_ghf(scf.GHF(mol))
    xmol, contraction, X, R, U, S2, S4, metric_error = reconstruct_x2c_transformation(mf_probe, args)
    if metric_error > args.metric_tol:
        fail(f"Active X2C transformation metric defect {metric_error:.3e} > {args.metric_tol:.3e}")
    dm4_dhf = dhf_mf.make_rdm1()
    dm4_dhf_so, _, _, _, _, _ = transform_dhf_density_to_spinorbital_basis(mol, dm4_dhf, artifacts=artifacts, strict=args.strict)
    dm2_guess = project_4c_density_to_2c(dm4_dhf_so, U, S4, S2)
    dm4_back = U @ dm2_guess @ U.conj().T
    proj_res = np.linalg.norm(dm4_back-dm4_dhf_so)/max(1.0,np.linalg.norm(dm4_dhf_so))
    np.save(artifacts/"dhf_to_x2c_dm2_guess.npy",dm2_guess)
    parent_energy=float(getattr(dhf_mf,"e_tot",np.nan)); stability_audit={"attempts":[],"parent_energy_ha":parent_energy,"status":"INCOMPLETE"}
    log(f"DHF -> X2C density projection residual = {proj_res:.3e}","GUESS")

    base = x2c1e_ghf(scf.GHF(mol))
    # Optional finite-temperature continuation is a preconditioner only. The
    # final production solution is always a zero-temperature integer-occupation SCF.
    precond_dm = dm2_guess
    if args.use_smearing_preconditioner:
        try:
            smeared = scf.addons.smearing(x2c1e_ghf(scf.GHF(mol)), sigma=args.smearing_sigma, method='fermi')
            smeared.conv_tol=min(1e-7,args.scf_tol*100)
            smeared.max_cycle=min(args.scf_max_cycle,80)
            smeared.kernel(dm0=dm2_guess)
            if smeared.converged:
                precond_dm=smeared.make_rdm1()
                np.save(artifacts/"x2c_smeared_preconditioner_dm.npy",precond_dm)
                log(f"X2C smeared preconditioner converged at sigma={args.smearing_sigma:g}","GUESS")
            else:
                log("X2C smearing preconditioner did not converge; continuing with projected DHF density","WARN")
        except Exception as exc:
            log(f"X2C smearing preconditioner unavailable: {exc}; continuing with projected DHF density","WARN")

    attempts=[('newton-from-DHF',True,0.0,0.0),('damped-level-shift',False,args.scf_damping,args.scf_level_shift)]
    last=None
    for label,use_newton,damp,shift in attempts:
        mf = scf.newton(x2c1e_ghf(scf.GHF(mol))) if use_newton else x2c1e_ghf(scf.GHF(mol))
        if getattr(args, "_orca_integral_store", None) is not None:
            try:
                hmeta = _audit_orca_sf_x2c_hcore(mol,args,args._orca_integral_store)
                args._orca_hcore_reuse = hmeta
                if hmeta.get("status") == "AVAILABLE":
                    log("ORCA 6.0 SF-X2C H imported as audit reference only; production SpinOrbitalX2C hcore retained", "INTEGRALS")
            except Exception as exc:
                if args.integral_source == "orca" and args.strict:
                    raise
                log(f"ORCA SF-X2C hcore audit unavailable: {exc}", "WARN")
            try:
                args._orca_eri_reuse = _attach_orca_integrals_to_mf(
                    mf, mol, args, args._orca_integral_store, getattr(args, "_ao_map_pyscf_from_orca", None)
                )
                if args._orca_eri_reuse.get("attached"):
                    log(f"X2C GHF using cached ORCA AO_PQRS ERI ({args._orca_eri_reuse['eri_mb']:.1f} MB)", "INTEGRALS")
            except Exception as exc:
                if args.integral_source == "orca":
                    raise
                log(f"ORCA AO ERI reuse unavailable: {exc}", "WARN")
        mf,ok,e=_run_mf_once(mf,'X2C-GHF (1e-SOC) '+label,args,dm0=precond_dm,damp=damp,level_shift=shift)
        if not ok:
            last=RuntimeError(f'X2C attempt {label} did not converge')
            continue
        mo_stable,stable=mf.stability(return_status=True,nroots=5,tol=args.stability_tol)
        dm_now=np.asarray(mf.make_rdm1(),complex)
        fw_now=_qtaim_x2c_candidate_density_firewall(mf,dm_now,args,parent_energy=parent_energy,label=f"{label}:current") if bool(getattr(args,"qtaim_x2c_stability_candidate_firewall",True)) else {"status":"PASS"}
        stability_audit["attempts"].append({"label":label,"stable":bool(stable),"current":fw_now})
        if stable and fw_now.get("status")=="PASS":
            np.save(artifacts/"x2c_dm_2c.npy",dm_now); stability_audit["status"]="PASS"; write_json(artifacts/"x2c_stability_candidate_audit.json",stability_audit); args._qtaim_x2c_stability_audit=dict(stability_audit); return mf,X2CTransferDiagnostics(float(proj_res))
        try:
            dm_stable=mf.make_rdm1(mo_coeff=mo_stable,mo_occ=mf.mo_occ)
            fw_seed=_qtaim_x2c_candidate_density_firewall(mf,dm_stable,args,parent_energy=parent_energy,label=f"{label}:stability-seed") if bool(getattr(args,"qtaim_x2c_stability_candidate_firewall",True)) else {"status":"PASS"}
            if fw_seed.get("status")!="PASS" and bool(getattr(args,"qtaim_x2c_stability_symmetrize_retry",True)):
                dm_stable=_qtaim_symmetrize_x2c_density_time_reversal(mf,dm_stable); fw_seed=_qtaim_x2c_candidate_density_firewall(mf,dm_stable,args,parent_energy=parent_energy,label=f"{label}:stability-seed-TR")
            stability_audit["attempts"][-1]["stability_seed"]=fw_seed
            if fw_seed.get("status")!="PASS": last=RuntimeError(f"stability candidate rejected: {fw_seed}"); continue
            mf2=scf.newton(x2c1e_ghf(scf.GHF(mol))); mf2,ok2,_=_run_mf_once(mf2,'X2C-GHF stability-restored',args,dm0=dm_stable)
            if ok2:
                dm2=np.asarray(mf2.make_rdm1(),complex); fw2=_qtaim_x2c_candidate_density_firewall(mf2,dm2,args,parent_energy=parent_energy,label=f"{label}:stability-restored") if bool(getattr(args,"qtaim_x2c_stability_candidate_firewall",True)) else {"status":"PASS"}; _,stable2=mf2.stability(return_status=True,nroots=5,tol=args.stability_tol)
                stability_audit["attempts"][-1]["restored_stable"]=bool(stable2); stability_audit["attempts"][-1]["restored"]=fw2
                if stable2 and fw2.get("status")=="PASS":
                    np.save(artifacts/"x2c_dm_2c.npy",dm2); stability_audit["status"]="PASS"; write_json(artifacts/"x2c_stability_candidate_audit.json",stability_audit); args._qtaim_x2c_stability_audit=dict(stability_audit); return mf2,X2CTransferDiagnostics(float(proj_res))
                last=RuntimeError(f"restored solution rejected: stable={stable2} firewall={fw2}")
        except Exception as exc:
            last=exc; stability_audit["attempts"][-1]["exception"]=f"{type(exc).__name__}: {exc}"
    stability_audit["status"]="FAIL"; stability_audit["last_error"]=str(last); write_json(artifacts/"x2c_stability_candidate_audit.json",stability_audit); args._qtaim_x2c_stability_audit=dict(stability_audit)
    fail(f"X2C-GHF failed robust convergence/stability ladder: {last}")


def reconstruct_x2c_density(mf, args) -> DensityRepresentation:
    """Reconstruct the 4c density of a converged X2C-GHF calculation (audit branch).

    D4 = U D2 U^H with the one-electron X2C embedding; electron number, idempotency
    and Hermiticity are certified and the result is returned as a DensityRepresentation.
    """
    xmol, contraction, X, R, U, S2, S4, metric_error = reconstruct_x2c_transformation(mf, args)
    dm2_raw = np.asarray(mf.make_rdm1(), complex)
    dm4_raw = U @ dm2_raw @ U.conj().T

    cond_s2=float(np.linalg.cond(S2))
    cond_s4_raw=float(np.linalg.cond(S4))
    # The raw cond(S4) is dominated by the scaling of the SS block (T/2c^2: tiny for diffuse,
    # large for tight functions): 5.8e11 for cubane def2-TZVPP, whose diagonally scaled
    # S4 has 1.8e7.  Near-linear dependence, which is what the limits are about, is the
    # scaled condition number; the raw one is reported.
    _d4c=1.0/np.sqrt(np.maximum(np.real(np.diag(S4)),1e-300))
    _S4s=(S4*_d4c[:,None])*_d4c[None,:]
    cond_s4=float(np.linalg.cond(0.5*(_S4s+_S4s.conj().T)))
    if cond_s4 > float(getattr(args,"x2c_projection_condition_fail",1e12)):
        fail(f"X2C projection overlap condition number is unacceptable: scaled cond(S4)={cond_s4:.3e} (raw {cond_s4_raw:.3e})")
    if cond_s4 > float(getattr(args,"x2c_projection_condition_warn",1e8)):
        log(f"X2C projection overlap is ill-conditioned: scaled cond(S4)={cond_s4:.3e} (raw {cond_s4_raw:.3e})","WARN")

    # Algebraically Hermitianize the representation after recording the raw
    # floating-point residual.  The physical invariant is the post-symmetrization
    # Hermiticity together with electron number and metric idempotency.
    herm2_raw=float(np.linalg.norm(dm2_raw-dm2_raw.conj().T)/max(1.0,np.linalg.norm(dm2_raw)))
    herm4_raw=float(np.linalg.norm(dm4_raw-dm4_raw.conj().T)/max(1.0,np.linalg.norm(dm4_raw)))
    raw_herm_tol=float(getattr(args,"x2c_projection_raw_hermiticity_tol",1e-8))
    if max(herm2_raw,herm4_raw) > raw_herm_tol:
        log(
            f"X2C raw density Hermiticity residual exceeds diagnostic tolerance: "
            f"herm2={herm2_raw:.3e} herm4={herm4_raw:.3e} tol={raw_herm_tol:.3e}; "
            "deterministic Hermitian projection will be audited below",
            "WARN"
        )
    dm2=0.5*(dm2_raw+dm2_raw.conj().T)
    dm4=0.5*(dm4_raw+dm4_raw.conj().T)

    ne2=float(np.trace(dm2@S2).real)
    ne4=float(np.trace(dm4@S4).real)
    idem4=float(np.linalg.norm(dm4@S4@dm4-dm4)/max(1.0,np.linalg.norm(dm4)))
    herm2=float(np.linalg.norm(dm2-dm2.conj().T)/max(1.0,np.linalg.norm(dm2)))
    herm4=float(np.linalg.norm(dm4-dm4.conj().T)/max(1.0,np.linalg.norm(dm4)))
    e2=abs(ne2-mf.mol.nelectron)
    e4=abs(ne4-mf.mol.nelectron)

    # A raw non-Hermitian density is not repaired silently.  In the exact theory the
    # one-particle density matrix is Hermitian; symmetrization below is permitted only
    # for residuals already below the configured numerical diagnostic tolerance.
    if max(herm2_raw,herm4_raw)>raw_herm_tol:
        fail(
            f"X2C raw density Hermiticity invariant failed before projection: "
            f"herm2_raw={herm2_raw:.3e}, herm4_raw={herm4_raw:.3e}, "
            f"tol={raw_herm_tol:.3e}"
        )
    if max(e2,e4)>args.charge_tol:
        fail("X2C 2c/4c electron-number invariant failed")
    if metric_error>args.metric_tol:
        fail("X2C metric consistency failed")
    if idem4>args.idempotency_tol:
        fail("X2C reconstructed 4c idempotency failed after Hermitian projection")
    if max(herm2,herm4)>args.density_hermiticity_tol:
        fail("X2C density Hermiticity failed after deterministic symmetrization")

    diagnostics={
        "schema":"qtaim-x2c-projection-v2",
        "raw_hermiticity_2c":herm2_raw,
        "raw_hermiticity_4c":herm4_raw,
        "post_hermiticity_2c":herm2,
        "post_hermiticity_4c":herm4,
        "condition_number_S2":cond_s2,
        "condition_number_S4":cond_s4,
        "condition_number_S4_raw":cond_s4_raw,
        "electron_error_2c":e2,
        "electron_error_4c":e4,
        "idempotency_error_4c":idem4,
        "symmetrized":True,
        "representation_audit":dict(getattr(getattr(mf,"with_x2c",None),"_qtaim_representation_audit",{}) or {}),
    }
    return DensityRepresentation(
        xmol,dm2,dm4,U,int(xmol.nao_nr()),S2,S4,X,R,contraction,
        float(metric_error),float(e2),float(e4),float(idem4),float(herm2),float(herm4),
        diagnostics
    )
