# CATRINA engine, part p05_kinetic_balance_of_the_4c: Kinetic balance of the 4c basis
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 3374-3651 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Kinetic balance of the 4c basis
# -----------------------------------------------------------------------------
# Restricted kinetic balance (RKB) takes the small-component functions as
# (-i/2c) sigma.p chi of the large-component functions chi.  With a contracted basis
# the small-component space is sigma.p of the *contracted* functions only.  Near a heavy
# nucleus, where |V| >> 2c^2, the exact small component is not -(1/2c) d(chi)/dr of any
# fixed contraction, and that space cannot follow it.  The Dirac energy is a minimax
# (minimum over the large component, maximum over the small one), so too small a
# small-component space gives energies BELOW the exact ones.  Visscher, Aerts, Visser
# and Nieuwpoort, Int. J. Quantum Chem. 40 (S25), 131-139 (1991), showed that kinetic
# balance fails in heavily contracted basis sets.  Sun et al., J. Chem. Theory Comput.
# 17, 3388-3402 (2021), state that the RKB condition applies to uncontracted functions
# and that standard contracted sets are not recommended in 4c DHF.
# Measured with this program's own matrices (bare-nucleus one-electron ions, Gaussian
# nucleus), lowest level in hartree:
#   Hg  x2c-SVPall  contracted  -4805.5
#   Hg  x2c-SVPall  primitives  -3530.0
#   Hg  exact Dirac 1s (point nucleus)  -3532.2
# With the contracted basis, the HgH DCB energy came out about 2800 hartree too low, and
# the Hg core density had a spurious small-component shell at 2e-4 bohr, 8 times the
# large-component density there (reported earlier as a "core dip").
# The test below measures the kinetic-balance error of every contracted shell set
# exactly, then replaces the failing sets by their primitives for the 4c stage.

def _dhf_shell_rows(shell):
    """Primitive rows [exponent, c1, c2, ...] of a PySCF shell (with or without kappa)."""
    rows=shell[1:]
    if rows and isinstance(rows[0],(int,np.integer)):
        rows=rows[1:]
    return [list(map(float,r)) for r in rows]


def _dhf_primitive_shells(shells):
    """One primitive shell per distinct exponent of a list of shells of one l.

    Exponents shared by the contractions of a general contraction are merged.  Their order
    is descending.  The primitives span every contracted function of the list exactly."""
    ls={int(sh[0]) for sh in shells}
    if len(ls)!=1:
        raise ValueError(f"shells of several angular momenta {sorted(ls)}")
    l=ls.pop(); exps=[]
    for sh in shells:
        for row in _dhf_shell_rows(sh):
            a=float(row[0])
            if not any(abs(a-b)<=1e-12*max(a,b) for b in exps):
                exps.append(a)
    return [[l,[a,1.0]] for a in sorted(exps,reverse=True)]


def _dhf_shells_are_primitive(shells):
    """True when every function of the list is a single primitive (nothing to decontract)."""
    rows=[_dhf_shell_rows(sh) for sh in shells]
    if any(len(r)!=1 or len(r[0])!=2 for r in rows):
        return False
    return len(_dhf_primitive_shells(shells))==len(shells)


def _dhf_one_electron_ion(mol, ia, shells):
    """Bare-nucleus one-electron ion of atom ia of ``mol`` in the basis ``shells``.

    It has the same nuclear charge and the same nuclear model (Gaussian exponent copied)
    as the target molecule."""
    pure=mol.atom_pure_symbol(ia); Z=int(round(mol.atom_charge(ia)))
    nucmod=int(mol._atm[ia,gto.NUC_MOD_OF])
    m=gto.Mole()
    m.atom=[[pure,(0.0,0.0,0.0)]]; m.basis={pure:shells}; m.unit="Bohr"; m.cart=False
    m.charge=Z-1; m.spin=1; m.verbose=0
    if nucmod!=gto.NUC_POINT:
        m.nucmod={pure:nucmod}
    m.build()
    if nucmod!=gto.NUC_POINT:
        m._atm[0,gto.NUC_MOD_OF]=nucmod
        m._env[m._atm[0,gto.PTR_ZETA]]=float(mol._env[mol._atm[ia,gto.PTR_ZETA]])
    return m


def _dhf_lowest_electronic_level(h, s):
    """Lowest eigenvalue of the electronic branch (above -c^2) of a 4c one-electron matrix.

    Canonical orthogonalization drops overlap eigenvalues below 1e-13 of the largest."""
    w,v=np.linalg.eigh(s)
    keep=w>1e-13*float(np.max(w))
    X=v[:,keep]/np.sqrt(w[keep])
    e=np.linalg.eigvalsh(X.conj().T@h@X)
    c2=float(lib.param.LIGHT_SPEED)**2
    pos=e[e>-c2]
    return float(pos[0]) if pos.size else float("nan")


def _dhf_basis_embedding_2c(mol_big, mol_small):
    """Spinor embedding T with chi_small = chi_big T (n2c_big x n2c_small).

    It is exact when every function of ``mol_small`` lies in the span of ``mol_big``.  The
    test is the metric: T^H S_big T must reproduce S_small.  Returns (T, max metric
    defect).  Kinetic balance is linear, so blockdiag(T, T) embeds the 4c RKB basis."""
    Sbb=np.asarray(mol_big.intor("int1e_ovlp_spinor"),complex)
    Sbs=np.asarray(gto.intor_cross("int1e_ovlp_spinor",mol_big,mol_small),complex)
    T=scipy.linalg.solve(Sbb,Sbs,assume_a="her")
    Sss=np.asarray(mol_small.intor("int1e_ovlp_spinor"),complex)
    defect=float(np.max(np.abs(T.conj().T@Sbb@T-Sss))/max(1.0,float(np.max(np.abs(Sss)))))
    return T,defect


def _dhf_kinetic_balance_levels(mol, ia, shells):
    """Kinetic-balance error of one set of same-l shells of atom ia.

    For the bare-nucleus one-electron ion three 4c matrices are built from the
    primitive-basis matrices of PySCF's DHF (RKB) operator:
      E_c      contracted large and small component (the contracted RKB basis);
      E_mixed  contracted large component, small component from every primitive;
      E_u      primitives for both.
    The basis contains only these shells, so the lowest electronic level is the lowest
    level of that l.  By the minimax property E_mixed >= E_c: enlarging the
    small-component space can only raise the level.  E_mixed - E_c is therefore exactly
    the error caused by the restricted small-component space.  E_mixed - E_u is the
    ordinary contraction error of the large component."""
    prim=_dhf_primitive_shells(shells)
    mc=_dhf_one_electron_ion(mol,ia,shells); mu=_dhf_one_electron_ion(mol,ia,prim)
    fu=dhf_mod.DHF(mu); Hu=np.asarray(fu.get_hcore(),complex); Su=np.asarray(fu.get_ovlp(),complex)
    T,defect=_dhf_basis_embedding_2c(mu,mc)
    nu,nc=mu.nao_2c(),mc.nao_2c()
    Tc=scipy.linalg.block_diag(T,T)
    Tm=np.zeros((2*nu,nc+nu),complex); Tm[:nu,:nc]=T; Tm[nu:,nc:]=np.eye(nu)
    Ec=_dhf_lowest_electronic_level(Tc.conj().T@Hu@Tc,Tc.conj().T@Su@Tc)
    Em=_dhf_lowest_electronic_level(Tm.conj().T@Hu@Tm,Tm.conj().T@Su@Tm)
    Eu=_dhf_lowest_electronic_level(Hu,Su)
    return {"E_contracted":Ec,"E_mixed":Em,"E_primitive":Eu,"embedding_metric_defect":defect,
            "n_contracted":int(mc.nao_nr()),"n_primitive":int(mu.nao_nr())}


def _dhf_kinetic_balance_plan(mol, args):
    """Kinetic-balance audit of the 4c basis, and the shells to be replaced by primitives.

    For every atom-basis label and every angular momentum l with contracted functions,
    the relative kinetic-balance error is
        delta_l = (E_mixed - E_c) / |E_u|
    (see _dhf_kinetic_balance_levels).  The set of l is replaced by its primitives when
    either holds:
      * delta_l > --dhf-kinetic-balance-tol (default 1e-4);
      * E_c < E_u (the contracted level lies below the primitive one, so the variational
        order is violated).
    For the lowest level of each l, delta_l also measured the charge the restriction
    displaces within about 0.01 bohr of the nucleus, per electron of that level:
      Hg d   delta 2.4e-4   2.2e-4 e
      S  s   delta 4.0e-5   3.1e-5 e
      Hg f   delta 7.6e-6   1.1e-5 e
    Typical values of delta_l:
      Au, Hg  s 0.1-0.4, p 1e-2, d 2-3e-4, f 7e-6
      Br      s 8e-4, p 4e-4
      S       s 2-5e-5
      O, F, Ne  below 5e-6
    Why 1e-4 and not lower: replacing a set by its primitives also enlarges the valence
    flexibility of the basis, and that changes QTAIM properties by basis-set effects that are
    not a kinetic-balance correction.  SF6 x2c-SVPall with the S s set decontracted (delta 4e-5):
      N(S) changed by -1.9e-2 e;
      the non-relativistic HF energy changed by -0.16 hartree (Mulliken q(S) by -0.05),
    while the kinetic-balance error displaces about 3e-5 e per 1s electron inside 0.01 bohr.
    The default therefore changes the user's basis only where kinetic balance requires it.
    Policy (--dhf-kinetic-balance):
      auto       replace the failing sets;
      uncontract replace every contracted set;
      off        keep the contracted basis (a sensitivity study: failing sets are logged
                 as such and the result is labelled)."""
    policy=str(getattr(args,"dhf_kinetic_balance","auto")).lower()
    tol=float(getattr(args,"dhf_kinetic_balance_tol",1e-4))
    rows=[]; plan={}; memo={}
    for ia in range(mol.natm):
        label=mol.atom_symbol(ia)
        shells=mol._basis.get(label, mol._basis.get(mol.atom_pure_symbol(ia)))
        if shells is None:
            raise RuntimeError(f"no basis for atom label {label}")
        key=json.dumps([mol.atom_pure_symbol(ia),int(mol._atm[ia,gto.NUC_MOD_OF]),
                        float(mol._env[mol._atm[ia,gto.PTR_ZETA]]),shells],default=float)
        if label in plan or any(r["label"]==label for r in rows):
            continue
        for l in sorted({int(sh[0]) for sh in shells}):
            sub=[sh for sh in shells if int(sh[0])==l]
            row={"label":label,"atom":int(ia),"Z":int(round(mol.atom_charge(ia))),"l":int(l)}
            if _dhf_shells_are_primitive(sub):
                row.update({"status":"PRIMITIVE","decontract":False,"n_contracted":len(sub),
                            "n_primitive":len(sub)})
                rows.append(row); continue
            mk=(key,l)
            if mk not in memo:
                memo[mk]=_dhf_kinetic_balance_levels(mol,ia,sub)
            lev=memo[mk]
            Ec,Em,Eu=lev["E_contracted"],lev["E_mixed"],lev["E_primitive"]
            delta=(Em-Ec)/max(abs(Eu),1e-300)
            below=Ec<Eu-1e-9*abs(Eu)
            fails=bool(delta>tol or below)
            decon=bool(policy=="uncontract" or (policy=="auto" and fails))
            row.update(lev)
            row.update({"kinetic_balance_error_ha":Em-Ec,"relative_error":delta,
                        "contracted_below_primitive":bool(below),"fails":fails,"decontract":decon,
                        "minimax_order_ok":bool(Em>=Ec-1e-9*abs(Eu) and Em>=Eu-1e-9*abs(Eu)),
                        "status":"DECONTRACT" if decon else ("FAIL_KEPT" if fails else "PASS")})
            rows.append(row)
            if decon:
                plan.setdefault(label,[]).append(int(l))
    failing=[r for r in rows if r.get("fails")]
    report={"schema":"qtaim-dhf-kinetic-balance-v1","policy":policy,"tolerance":tol,
            "speed_of_light":float(lib.param.LIGHT_SPEED),"rows":rows,"plan":plan,
            "n_failing_sets":len(failing),
            "nao_contracted":int(mol.nao_nr()),
            "references":["L. Visscher, P. J. C. Aerts, O. Visser, W. C. Nieuwpoort, Int. J. Quantum Chem. 40 (S25), 131-139 (1991), doi:10.1002/qua.560400816",
                          "S. Sun, T. F. Stetina, T. Zhang, H. Hu, E. F. Valeev, Q. Sun, X. Li, J. Chem. Theory Comput. 17, 3388-3402 (2021), doi:10.1021/acs.jctc.1c00137"]}
    bad_order=[r for r in rows if r.get("minimax_order_ok") is False]
    if bad_order:
        report["minimax_order_warning"]=[(r["label"],r["l"]) for r in bad_order]
    return report


def _dhf_kinetic_balance_basis(mol, plan):
    """Basis dictionary of ``mol`` with the shells of ``plan`` ({label: [l, ...]}) replaced
    by their primitives.  Every other shell is unchanged."""
    out={}
    for label,shells in mol._basis.items():
        ls=set(int(l) for l in plan.get(label,[]))
        if not ls:
            out[label]=shells; continue
        new=[]
        for l in sorted({int(sh[0]) for sh in shells}):
            sub=[sh for sh in shells if int(sh[0])==l]
            new.extend(_dhf_primitive_shells(sub) if l in ls else sub)
        out[label]=new
    return out


def _dhf_open_shell_magnetization_report(mol, dm4, field, args=None):
    """Spin magnetization of a Kramers-unrestricted 4c state and, for a linear molecule, the
    axial symmetry of its charge density.

    M = Tr(D_LL Sigma_LL) + Tr(D_SS Sigma_SS), with Sigma_LL = <chi|sigma|chi> and
    Sigma_SS = <sigma.p chi|sigma|sigma.p chi>/(4c^2) (PySCF's RKB small-component scaling).
    For an exact Kramers doublet the charge density does not depend on the direction of M.
    A Kramers-unrestricted determinant spin-polarizes the other spinors along M, and through
    spin-orbit coupling that changes rho at second order; for HgH the QTAIM population of H
    differs by 9.8e-4 e between M along and perpendicular to the axis.  The direction is not fixed by the
    method: the SCF settles on one of a family of nearly degenerate solutions.  HgH
    (x2c-SVPall, Hg s, p, d decontracted, Dirac-Coulomb):
      transferred guess with M along the axis: SCF ended with M perpendicular to it;
      the charge density then deviated from axial symmetry by 5.6e-4 (relative).
    For a linear molecule the report gives the angle between M and the axis, and the largest
    relative change of rho under rotations about the axis."""
    n2=int(mol.nao_2c()); c=float(lib.param.LIGHT_SPEED)
    D=np.asarray(dm4,complex)
    sL=mol.intor("int1e_sigma_spinor"); sS=mol.intor("int1e_spsigmasp_spinor")*(0.5/c)**2
    M=np.array([float(np.real(np.trace(sL[k]@D[:n2,:n2])+np.trace(sS[k]@D[n2:,n2:]))) for k in range(3)])
    R=np.asarray(mol.atom_coords(),float)
    rep={"schema":"qtaim-open-shell-magnetization-v1","magnetization":M.tolist(),"magnitude":float(np.linalg.norm(M)),
         "linear":False}
    if mol.natm>=2:
        axis=R[-1]-R[0]; L=float(np.linalg.norm(axis))
        if L>1e-8:
            axis=axis/L
            off=[float(np.linalg.norm((R[i]-R[0])-np.dot(R[i]-R[0],axis)*axis)) for i in range(mol.natm)]
            if max(off)<1e-6:
                rep["linear"]=True; rep["axis"]=axis.tolist()
                mn=float(np.linalg.norm(M))
                rep["angle_to_axis_deg"]=float(np.degrees(np.arccos(min(1.0,abs(float(M@axis))/mn)))) if mn>1e-12 else None
                if field is not None:
                    rng=np.random.default_rng(11)
                    e1=np.cross(axis,[1.0,0.0,0.0]); e1=e1 if np.linalg.norm(e1)>1e-3 else np.cross(axis,[0.0,1.0,0.0])
                    e1/=np.linalg.norm(e1); e2=np.cross(axis,e1)
                    t=rng.uniform(np.dot(R[0],axis)-2.0,np.dot(R[-1],axis)+2.0,40)
                    rr=rng.uniform(0.2,2.5,40)
                    base=np.outer(t,axis)
                    P0=base+rr[:,None]*e1[None,:]
                    ref=np.asarray(_qtaim_eval_scalar(field,P0),float); dev=0.0
                    for ang in rng.uniform(0.0,2.0*np.pi,6):
                        Q=base+rr[:,None]*(np.cos(ang)*e1[None,:]+np.sin(ang)*e2[None,:])
                        rq=np.asarray(_qtaim_eval_scalar(field,Q),float)
                        dev=max(dev,float(np.max(np.abs(rq-ref)/np.maximum(np.abs(ref),1e-12))))
                    rep["axial_symmetry_max_relative_deviation"]=dev
    return rep
