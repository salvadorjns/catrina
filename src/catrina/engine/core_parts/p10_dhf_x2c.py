# CATRINA engine, part p10_dhf_x2c: DHF / X2C
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 5935-7583 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations



def _dhf_install_progress_monitor(mf, label, artifacts, args):
    """Log every Fock build of the 4c SCF and keep the latest density as a restart point.

    PySCF prints nothing at the default verbosity, so a heavy-element SCF whose Fock
    builds take minutes to hours looks frozen.  Each build is logged with its wall time,
    the active Hamiltonian level and the change of the density; the density is written
    to SCF/DCB/dhf_progress_dm.npy (atomically, with the molecule identity), from which
    an interrupted run restarts (--dhf-checkpoint-restart).
    """
    base=mf.get_veff
    st={"n":0,"last":None,"t_total":0.0}
    ident={"natm":int(mf.mol.natm),"charge":int(mf.mol.charge),"spin":int(mf.mol.spin),
           "n4":int(2*mf.mol.nao_2c()),
           "coords":[float(x) for x in np.asarray(mf.mol.atom_coords()).ravel()],
           "Z":[int(mf.mol.atom_charge(i)) for i in range(mf.mol.natm)]}
    st["since_full"]=0
    every=int(getattr(args,"dhf_full_fock_every",15))
    def get_veff(mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        t0=time.perf_counter()
        # PySCF's kernel builds the two-electron potential incrementally from the density
        # change, with integral screening on that change; the screening error accumulates
        # in the carried potential.  It is rebuilt from the full density every
        # --dhf-full-fock-every incremental builds (ORCA DirectResetFreq, default 15;
        # Psi4 INCFOCK_FULL_FOCK_EVERY) and on request of the convergence monitor.
        force=int(mf.__dict__.get("_qtaim_force_full_veff",0) or 0)
        full=dm_last is None or vhf_last is None
        if not full and (force>0 or (every>0 and st["since_full"]>=every)):
            full=True
            if force>0:
                mf._qtaim_force_full_veff=force-1
            v=base(mol,dm,None,None,hermi)
        else:
            v=base(mol,dm,dm_last,vhf_last,hermi)
        st["since_full"]=0 if full else st["since_full"]+1
        mf._qtaim_veff_full_last=bool(full)
        dt=time.perf_counter()-t0; st["n"]+=1; st["t_total"]+=dt
        try:
            d=np.asarray(dm)
            ch=float(np.max(np.abs(d-st["last"]))) if st["last"] is not None and st["last"].shape==d.shape else float("nan")
            st["last"]=d.copy()
            lvl=str(getattr(mf,"_coulomb_level","?"))
            terms=("+Gaunt" if getattr(mf,"with_gaunt",False) else "")+("+Breit" if getattr(mf,"with_breit",False) else "")
            if lvl.upper()!="SSSS":
                terms=""
            # inside an SCF cycle the convergence monitor logs the cycle (with this build
            # time); the progress line is kept for the first build of a stage
            mon=mf.__dict__.get("check_convergence")
            if isinstance(mon,_DHFConvergenceMonitor) and dm_last is not None:
                mon.last_build=(st["n"],dt,st["t_total"],f"{lvl}{terms}",bool(full))
            elif bool(getattr(args,"dhf_progress_log",True)):
                log(f"{label} Fock build {st['n']} [{lvl}{terms}]: {dt:.1f}s (total {st['t_total']/60:.1f} min) "
                    +(f"max|dD|={ch:.2e}" if np.isfinite(ch) else "first build"),"SCF")
            if artifacts is not None and d.ndim==2 and bool(getattr(args,"dhf_checkpoint_restart",True)):
                tmp=Path(artifacts)/"dhf_progress_dm.tmp.npy"
                np.save(tmp,d); os.replace(tmp,Path(artifacts)/"dhf_progress_dm.npy")
                _atomic_write_json(Path(artifacts)/"dhf_progress_dm.json",dict(ident,level=lvl,label=label,build=st["n"]))
        except Exception:
            pass
        return v
    mf.get_veff=get_veff
    return mf


def _dhf_transverse_veff(mf, dm):
    """Gaunt (+ Breit gauge) part of the DCB mean field, V_T(D), for one density."""
    mol=mf.mol
    if getattr(mf,"direct_scf",False) and mf._opt.get(None) is None:
        mf._opt[None]=mf.init_direct_scf(mol)
    opt=mf._opt.get(None)
    og=(opt[3],opt[4]) if (opt is not None and not (getattr(mf,"screening",True) is False)) else None
    vj,vk=dhf_mod._call_veff_gaunt_breit(mol,np.asarray(dm),1,og,bool(getattr(mf,"with_breit",False)))
    return np.asarray(vj-vk)


class _DHFConvergenceMonitor:
    """Per-cycle convergence record and test of a 4c SCF (installed as mf.check_convergence).

    PySCF's kernel calls ``mf.check_convergence(locals())`` once per cycle.  The monitor
    logs E, dE, the orbital gradient |g| split into its electronic block (occupied ->
    positive-energy virtuals, the variational degrees of freedom) and its e-p block
    (occupied -> negative-energy spinors), and max|dD|, and returns PySCF's own test
    (|dE| < conv_tol and |g| < conv_tol_grad).

    Numerical floor (final stages only, conv_tol <= 1e-8).  In a large 4c basis the SCF
    can reach the state to the precision the arithmetic allows while the energy change
    of one cycle still fluctuates above a 1e-10 threshold.  The state is then accepted
    only when, over the last ``window`` cycles: the orbital gradient stays below
    conv_tol_grad in every cycle, the energy stays inside a band of ``band`` hartree
    without a downward trend, and max|dD| stays below ``max_dd``.  The defaults follow
    ORCA's VeryTightSCF energy (1e-9) and TightSCF density (TolMaxP 1e-7) thresholds;
    Gaussian tests the density alone and DIRAC the electronic gradient alone.  The
    acceptance is recorded and logged as such.
    """
    def __init__(self, mf, label, conv_tol, conv_tol_grad, args):
        self.label=str(label); self.tol=float(conv_tol); self.tgrad=float(conv_tol_grad)
        self.c=float(lib.param.LIGHT_SPEED)
        self.floor_enabled=bool(getattr(args,"dhf_noise_floor_acceptance",True)) and self.tol<=1e-8
        self.window=max(4,int(getattr(args,"dhf_noise_floor_window",6)))
        self.band=float(getattr(args,"dhf_noise_floor_energy_band",1e-9))
        self.max_dd=float(getattr(args,"dhf_noise_floor_max_ddm",1e-7))
        self.min_cycles=max(self.window,int(getattr(args,"dhf_noise_floor_min_cycles",8)))
        self.log_cycles=bool(getattr(args,"dhf_progress_log",True))
        self.max_full_requests=max(0,int(getattr(args,"dhf_full_fock_confirmations",4)))
        self.rows=[]; self.accepted=None

    def __call__(self, env):
        e=float(np.real(env["e_tot"])); de=e-float(np.real(env["last_hf_e"]))
        g=float(env.get("norm_gorb",np.nan))
        g_el=g_ep=float("nan")
        try:
            mo=np.asarray(env["mo_coeff"]); occ=np.asarray(env["mo_occ"]); eps=np.asarray(env["mo_energy"])
            if mo.ndim==2 and eps.ndim==1:
                o=occ>0; v=~o
                G=mo[:,v].conj().T@np.asarray(env["fock"])@mo[:,o]
                el=eps[v]>-self.c*self.c
                g_el=float(np.linalg.norm(G[el])); g_ep=float(np.linalg.norm(G[~el]))
        except Exception:
            pass
        try:
            dd=float(np.max(np.abs(np.asarray(env["dm"])-np.asarray(env["dm_last"]))))
        except Exception:
            dd=float("nan")
        cyc=int(env.get("cycle",len(self.rows)))+1
        self.rows.append({"cycle":cyc,"E":e,"dE":de,"g":g,"g_el":g_el,"g_ep":g_ep,"max_ddm":dd})
        std=bool(abs(de)<self.tol and g<self.tgrad)
        full=bool(getattr(mf_,"_qtaim_veff_full_last",False)) if (mf_:=env.get("mf")) is not None else False
        self.rows[-1]["full_fock"]=full
        if self.log_cycles:
            b=getattr(self,"last_build",None)
            bt=(f" [{'full' if full else 'incremental'} Fock build {b[0]} {b[3]}: {b[1]:.1f}s, total {b[2]/60:.1f} min]" if b else "")
            log(f"{self.label} cycle {cyc}{bt}: E={e:.12f} dE={de:+.2e} |g|={g:.2e} "
                f"(electronic {g_el:.2e}, e-p {g_ep:.2e}) max|dD|={dd:.2e}","SCF")
        pair_full=bool(full and len(self.rows)>=2 and self.rows[-2].get("full_fock",False)
                       and self.rows[-2].get("cycle")==cyc-1)
        if std:
            self.accepted="STANDARD_FULL_FOCK" if pair_full else "STANDARD"
            if pair_full:
                log(f"{self.label}: converged on two full Fock builds: dE={de:+.2e} (threshold {self.tol:.0e}), "
                    f"|g|={g:.2e}","OK")
            return True
        # Energy test on two consecutive full Fock builds.  With incremental builds the
        # energy of a cycle carries the accumulated screening error of the carried
        # potential: bicyclo[1.1.1]pentane (Dirac-Coulomb, 267 functions) after one
        # incremental build E_inc - E_full = -3.0e-10 hartree, after six -1.55e-9, while
        # the full-build energy changed by 8e-13.  When the gradient test is met and the
        # energy test is not, the next two potentials are built from the full density and
        # their energy change decides (ORCA: "Thresh cannot be larger than TolE").
        if mf_ is not None and g<self.tgrad:
            if pair_full:
                self.full_checks=getattr(self,"full_checks",0)+1
            if (int(mf_.__dict__.get("_qtaim_force_full_veff",0) or 0)==0
                    and getattr(self,"full_requests",0)<int(getattr(self,"max_full_requests",4))
                    and cyc-getattr(self,"last_full_request",-99)>=3):
                mf_._qtaim_force_full_veff=1 if full else 2
                self.full_requests=getattr(self,"full_requests",0)+1
                self.last_full_request=cyc
        if self.floor_enabled and len(self.rows)>=self.min_cycles:
            w=self.rows[-self.window:]
            es=np.array([r["E"] for r in w]); gs=np.array([r["g"] for r in w]); ds=np.array([r["max_ddm"] for r in w])
            band=float(np.max(es)-np.min(es)); trend=float(es[-1]-es[0])
            if (np.all(np.isfinite(gs)) and np.all(gs<self.tgrad) and band<=self.band
                    and trend>=-self.band and np.all(np.isfinite(ds)) and np.all(ds<=self.max_dd)):
                self.accepted="NUMERICAL_FLOOR"
                self.floor={"window_cycles":len(w),"energy_band_ha":band,"energy_trend_ha":trend,
                            "max_gradient":float(np.max(gs)),"max_ddm":float(np.max(ds)),
                            "energy_threshold":self.tol,"gradient_threshold":self.tgrad,
                            "band_limit":self.band,"ddm_limit":self.max_dd}
                log(f"{self.label}: converged at the numerical floor: over the last {len(w)} cycles "
                    f"|g| <= {np.max(gs):.2e} (threshold {self.tgrad:.1e}), energy band {band:.1e} Ha "
                    f"(limit {self.band:.0e}, trend {trend:+.1e}), max|dD| <= {np.max(ds):.1e}; "
                    f"the per-cycle energy change stays above {self.tol:.0e} by round-off","OK")
                return True
        return False

    def record(self):
        tail=self.rows[-20:]
        es=[r["E"] for r in tail]; gs=[r["g"] for r in tail if np.isfinite(r["g"])]
        return {"label":self.label,"acceptance":self.accepted,"cycles":len(self.rows),
                "floor":getattr(self,"floor",None),"last":self.rows[-1] if self.rows else None,
                "energy_band_last20":(float(max(es)-min(es)) if len(es)>=2 else None),
                "gradient_min_last20":(float(min(gs)) if gs else None),
                "gradient_max_last20":(float(max(gs)) if gs else None)}


def _catrina_correlated_rdm_selftest(strict=True):
    """Correlated reduced density matrices and pair-density sharing indices (catrina.engine.correlated).

    Generalized HF water (STO-3G) with complex (phase-rotated) spinors:
      * every method: Tr gamma = N, Tr Gamma = N(N-1), sum_r Gamma_pq,rr = (N-1) gamma_qp, Hermiticity;
      * CISD, CCSD, CASCI: the energy of the RDMs equals the correlated energy;
      * MP2: the 1-RDM equals PySCF's unrelaxed MP2 density;
      * CCSD(T): the contraction correction restores the partial trace;
      * frozen core: RDMs embedded with a frozen Kramers pair stay consistent;
      * sharing indices: for a complete partition (sum_A M^A = 1) N_A = lambda + 1/2 sum delta exactly, and for
        the determinant 2-RDM the pair-density indices equal the single-determinant (1-RDM) formulas."""
    from catrina.engine import correlated as _corr
    from pyscf import gto as _gto, scf as _scf, mp as _mp
    out={"schema":"catrina-correlated-rdm-selftest-v1","checks":{}}
    mol=_gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",basis="sto-3g",verbose=0)
    mf=_scf.GHF(mol); mf.conv_tol=1e-11; mf.kernel()
    rng=np.random.default_rng(7)
    C=np.asarray(mf.mo_coeff,complex)*np.exp(1j*rng.uniform(0,2*np.pi,mf.mo_coeff.shape[1]))[None,:]
    nao=mol.nao; Ca,Cb=C[:nao],C[nao:]
    ao=mol.intor("int2e")
    eri=sum(np.einsum("ijkl,ip,jq,kr,ls->pqrs",ao,X.conj(),X,Y.conj(),Y,optimize=True) for X in (Ca,Cb) for Y in (Ca,Cb))
    eps=np.asarray(mf.mo_energy,float); N=int(mol.nelectron); e0=float(mf.e_tot)
    ok=True
    for m in ("gmp2","gcisd","gccsd","gccsd_t","casci"):
        r=_corr.correlate(m,eps,eri,N,e0,cas=(4,6))
        d=_corr.rdm_diagnostics(r["dm1"],r["dm2"],N)
        good=(d["electron_error"]<1e-10 and abs(d["trace_2rdm"]-N*(N-1))<1e-8 and d["partial_trace_error"]<1e-9
              and d["hermiticity_max_abs"]<1e-10)
        if m in ("gcisd","gccsd","casci"):
            good=good and abs(r["e_corr_from_rdms"]-r["e_corr"])<1e-6
        if m=="gmp2":
            good=good and r["mp2_1rdm_check"]<1e-10
        out["checks"][m]={"pass":bool(good),"e_corr":r["e_corr"],"e_corr_from_rdms":r["e_corr_from_rdms"],
                          "partial_trace_error":d["partial_trace_error"]}
        ok=ok and good
        if m=="gccsd":
            g1,g2=r["dm1"],r["dm2"]
    # frozen core (one Kramers pair)
    rf=_corr.correlate("gccsd",eps[2:],eri[2:,2:,2:,2:],N-2,e0)
    f1,f2=_corr.embed(rf["dm1"],rf["dm2"],2,len(eps))
    df=_corr.rdm_diagnostics(f1,f2,N)
    efz=_corr._energy_from_rdms(eps,eri,N,e0,f1,f2)-e0
    good=df["partial_trace_error"]<1e-9 and abs(efz-rf["e_corr"])<1e-6
    out["checks"]["frozen_core"]={"pass":bool(good),"partial_trace_error":df["partial_trace_error"]}; ok=ok and good
    # complete partition into three random positive "basins"
    n=len(eps)
    P=[]
    for _ in range(3):
        X=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); P.append(X@X.conj().T)
    w,v=np.linalg.eigh(sum(P)); Sih=(v/np.sqrt(w))@v.conj().T
    M=[Sih@Pa@Sih for Pa in P]
    ex=_corr.sharing_indices_2rdm(M,g1,g2)
    good=float(np.max(np.abs(ex["closure"])))<1e-10 and abs(float(np.sum(ex["N"]))-N)<1e-10
    out["checks"]["sum_rule_complete_partition"]={"pass":bool(good),"closure":float(np.max(np.abs(ex["closure"])))}; ok=ok and good
    g0=np.zeros((n,n),complex); g0[np.diag_indices(N)]=1.0
    d0=_corr.sharing_indices_2rdm(M,g0,_corr.determinant_2rdm(g0)); s0=_corr.sharing_indices_1rdm(M,g0)
    dev=max(float(np.max(np.abs(d0["LI"]-s0["LI"]))),max(abs(d0["DI"][k]-s0["DI"][k]) for k in d0["DI"]))
    good=dev<1e-10
    out["checks"]["determinant_limit"]={"pass":bool(good),"max_deviation":dev}; ok=ok and good
    out["status"]="PASS" if ok else "FAIL"
    log("CATRINA correlated RDM self-test: "+out["status"]+" "+str({k:v["pass"] for k,v in out["checks"].items()}),
        "OK" if ok else "FATAL")
    if strict and not ok:
        raise RuntimeError("correlated RDM self-test failed: "+str(out))
    return out


def _catrina_own_ccsd_selftest(strict=True):
    """CATRINA's own spinor CCSD (engine/ccsd.py) against PySCF GCCSD on water (STO-3G, GHF spin orbitals
    rotated by random complex unitaries inside the occupied and virtual spaces, then semicanonicalized):
    correlation energy, natural occupations of the Lambda 1-RDM, energy from the RDMs, partial trace."""
    from pyscf import gto as _gto, scf as _scf, cc as _cc
    from catrina.engine.ccsd import CCSD as _CC, antisym as _as, fock as _fk
    out={"schema":"catrina-own-ccsd-selftest-v1","checks":{}}; ok=True
    mol=_gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",basis="sto-3g",verbose=0)
    mf=_scf.GHF(mol); mf.conv_tol=1e-12; mf.kernel()
    C=mf.mo_coeff.astype(complex); no=mol.nelectron; nao=mol.nao; nmo=C.shape[1]
    rng=np.random.default_rng(11)
    for sl in (slice(0,no),slice(no,nmo)):
        n=sl.stop-sl.start; q,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))); C[:,sl]=C[:,sl]@q
    Ca,Cb=C[:nao],C[nao:]
    hc=mol.intor("int1e_kin")+mol.intor("int1e_nuc"); h=Ca.conj().T@hc@Ca+Cb.conj().T@hc@Cb
    g=mol.intor("int2e")
    tr=lambda A,B,X,Y: np.einsum("pqrs,pi,qj,rk,sl->ijkl",g,A.conj(),B,X.conj(),Y,optimize=True)
    eri=tr(Ca,Ca,Ca,Ca)+tr(Cb,Cb,Cb,Cb)+tr(Ca,Ca,Cb,Cb)+tr(Cb,Cb,Ca,Ca)
    f=_fk(h,_as(eri),no); R=np.zeros_like(f)
    R[:no,:no]=np.linalg.eigh(f[:no,:no])[1]; R[no:,no:]=np.linalg.eigh(f[no:,no:])[1]
    h=R.conj().T@h@R; eri=np.einsum("pqrs,pi,qj,rk,sl->ijkl",eri,R.conj(),R,R.conj(),R,optimize=True)
    m=_CC(h,eri,no,mol.energy_nuc(),log=lambda s_:None); m.kernel(); m.solve_lambda(); d1,d2=m.make_rdms()
    ref=_cc.GCCSD(mf); ref.conv_tol=1e-11; ref.kernel(); ref.solve_lambda(); r1=ref.make_rdm1()
    good=abs(m.e_corr-ref.e_corr)<1e-9 and abs(m.e_corr_imag)<1e-12
    out["checks"]["energy_vs_pyscf"]={"pass":bool(good),"diff":m.e_corr-ref.e_corr}; ok&=good
    occ=np.sort(np.linalg.eigvalsh(0.5*(d1+d1.conj().T))); occ_ref=np.sort(np.linalg.eigvalsh(r1))
    good=float(np.max(np.abs(occ-occ_ref)))<1e-7
    out["checks"]["natural_occupations_vs_pyscf"]={"pass":bool(good)}; ok&=good
    c=m.certify(d1,d2)
    good=c["energy_difference"]<1e-9 and c["partial_trace_error"]<1e-10
    out["checks"]["density_certificate"]={"pass":bool(good),**c}; ok&=good
    from catrina.engine.ccsd import triples_correction as _tc, eom_ee as _eom
    from pyscf.cc import eom_gccsd as _eg
    et=_tc(m.t1,m.t2,m.f,m.V,m.nocc); et_ref=ref.ccsd_t()
    good=abs(et.real-et_ref)<1e-10 and abs(et.imag)<1e-12
    out["checks"]["triples_vs_pyscf"]={"pass":bool(good),"diff":float(et.real-et_ref)}; ok&=good
    w,_v,wim=_eom(m,nroots=3,log=lambda s_:None); wr,_=_eg.EOMEE(ref).kernel(nroots=3)
    d=float(np.max(np.abs(np.sort(w)-np.sort(np.real(wr)))))
    good=d<1e-7 and wim<1e-8
    out["checks"]["eom_ccsd_vs_pyscf"]={"pass":bool(good),"max_diff":d}; ok&=good
    out["status"]="PASS" if ok else "FAIL"
    log("CATRINA own CCSD self-test: "+out["status"]+" "+str({k:v["pass"] for k,v in out["checks"].items()}),"OK" if ok else "FATAL")
    if strict and not ok:
        raise RuntimeError("own CCSD self-test failed: "+str(out))
    return out


def _catrina_own_scf_selftest(strict=True):
    """CATRINA's own SCF drivers (scf_native, scf_dirac) and low-rank integrals against PySCF on water
    (6-31G): RHF, UKS/B3LYP (cation doublet), X2C-1e GHF, 4c DHF, Cholesky error bound, density fitting."""
    from pyscf import scf as _scf, dft as _dft
    from catrina.scf_native import NativeSCF as _N
    from catrina.scf_dirac import DiracSCF as _D
    from catrina import integrals_lowrank as _lr
    out = {"schema": "catrina-own-scf-selftest-v1", "checks": {}}
    w = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    mol = gto.M(atom=w, basis="6-31g", verbose=0)
    cat = gto.M(atom=w, basis="6-31g", charge=1, spin=1, verbose=0)

    def ref(m):
        m.conv_tol = 1e-12
        return m.kernel()
    c = out["checks"]
    c["rhf"] = abs(_N(mol, "rhf").kernel().e_tot - ref(_scf.RHF(mol))) < 1e-9
    c["uks_b3lyp"] = abs(_N(cat, "uks", xc="b3lyp").kernel().e_tot - ref(_dft.UKS(cat, xc="b3lyp"))) < 1e-9
    _g = _scf.GHF(mol).x2c1e()            # decontracted decoupling (PySCF's default), as CATRINA's X2C
    c["x2c1e_ghf"] = abs(_N(mol, "ghf", "x2c1e").kernel().e_tot - ref(_g)) < 1e-9
    c["dirac_hf_4c"] = abs(_D(mol).kernel() - ref(_scf.DHF(mol))) < 1e-9
    L, _i = _lr.cholesky_eri(mol, 1e-6)
    c["cholesky_bound"] = float(np.abs(_lr.eri_from_vectors(L) - mol.intor("int2e")).max()) <= 1e-6 * (1 + 1e-9)
    _d = _scf.RHF(mol).density_fit(auxbasis="weigend")
    c["df_rhf"] = abs(_N(mol, "rhf", two_electron="df", auxbasis="weigend").kernel().e_tot - ref(_d)) < 1e-9
    c = {k: bool(v) for k, v in c.items()}
    out["checks"] = c
    ok = all(c.values())
    out["status"] = "PASS" if ok else "FAIL"
    log("CATRINA own SCF self-test: " + out["status"] + " " + str(c), "OK" if ok else "FATAL")
    if strict and not ok:
        raise RuntimeError("own SCF self-test failed: " + str(out))
    return out


def _catrina_native_and_nucleus_selftest(strict=True):
    """Native set-up and finite-nucleus contracts (catrina.native, catrina.nuclear, catrina.basis_registry):
      * Gaussian nuclear exponent identical to PySCF for Z = 1-109; explicit mass numbers for Z = 110-118
        (PySCF's table gives those nuclei r_rms = 0.57 fm);
      * Og117+ 1s1/2 energy in the dyall-v2z basis with the corrected nucleus within 2e-2 Eh of the
        independent numerical radial Dirac solution (catrina.validation_radial_dirac), which itself
        reproduces the analytic first-order finite-size shift of hydrogen;
      * native container of H2O (XYZ -> Basis Set Exchange cc-pVDZ -> in-process RHF): reference energy and
        MO orthonormality in the container AO order."""
    import math, tempfile
    from pyscf import gto as _gto, scf as _scf, lib as _lib
    from pyscf.data import elements as _el
    from catrina import nuclear as _nuc, native as _nat, basis_registry as _br
    from catrina import validation_radial_dirac as _rd
    out={"schema":"catrina-native-nucleus-selftest-v1","checks":{}}; ok=True
    worst=0.0
    for z in range(1,110):
        sym=_el.ELEMENTS[z]
        m=_gto.M(atom=f"{sym} 0 0 0",basis={sym:[[0,[1.0,1.0]]]},spin=None,nucmod={sym:"G"},verbose=0)
        worst=max(worst,abs(m._env[m._atm[0,_gto.PTR_ZETA]]/_nuc.gaussian_zeta(_nuc.mass_number(z))-1.0))
    good=worst<1e-12
    out["checks"]["zeta_equals_pyscf_z1_109"]={"pass":bool(good),"max_rel_diff":worst}; ok&=good
    radii=[_nuc.rms_radius_fm(_nuc.mass_number(z)) for z in range(110,119)]
    good=all(5.5<r<6.5 for r in radii)
    out["checks"]["superheavy_radii"]={"pass":bool(good),"r_rms_fm":radii}; ok&=good
    b,_p=_br.assign(["Og"],"dyall-v2z")
    m=_gto.M(atom="Og 0 0 0",basis=b,charge=117,spin=1,nucmod={"Og":"G"},verbose=0)
    _nuc.apply_to_mole(m)
    zeta=m._env[m._atm[0,_gto.PTR_ZETA]]
    e_basis=_dhf_lowest_electronic_level(_scf.dhf.get_hcore(m),_scf.dhf.get_ovlp(m))
    e_ref=_rd.finite_nucleus_energy(118,zeta,c=_lib.param.LIGHT_SPEED)
    good=abs(e_basis-e_ref)<2e-2
    out["checks"]["og117_1s_vs_radial_dirac"]={"pass":bool(good),"e_basis":e_basis,"e_radial":e_ref,"diff":e_basis-e_ref}; ok&=good
    with tempfile.TemporaryDirectory() as td:
        x=Path(td)/"w.xyz"; x.write_text("3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n")
        pth=_nat.prepare(str(x),"cc-pVDZ",log=lambda m_:None)
        d=json.loads(pth.read_text())
        S=np.array(d["Molecule"]["S-Matrix"]); C=np.array([mo["MOCoefficients"] for mo in d["Molecule"]["MolecularOrbitals"]["MOs"]]).T
        e=d["CATRINANativeSource"]["reference_scf"]["energy_hartree"]
        good=abs(e+76.0267720534)<1e-7 and float(np.max(np.abs(C.T@S@C-np.eye(C.shape[1]))))<1e-9
        out["checks"]["native_container_h2o"]={"pass":bool(good),"e_rhf":e}; ok&=good
    out["status"]="PASS" if ok else "FAIL"
    log("CATRINA native set-up / finite-nucleus self-test: "+out["status"]+" "+str({k:v["pass"] for k,v in out["checks"].items()}),
        "OK" if ok else "FATAL")
    if strict and not ok:
        raise RuntimeError("native/nucleus self-test failed: "+str(out))
    return out


def _catrina_multireference_selftest(strict=True):
    """GAS-CI, CASSCF, DMRG and the atomic mean-field 2c Hamiltonians (engine modules gasci, mcscf4c, dmrg4c,
    amfx2c) on small systems with exact references:
      * GAS-CI full CI = pyscf.fci.fci_dhf_slow (three roots), GAS-CI CISD = PySCF CISD (energy and RDMs);
      * CASSCF: analytic orbital gradient (electronic and electron-positron rotations) = finite differences;
        CASSCF with all spinors active = full CI;
      * DMRG (when block2 is installed) = GAS-CI in the same active space;
      * amfX2C and eamfX2C reproduce the 4c DHF energy of a closed-shell atom (He)."""
    import scipy.linalg as _sl
    from catrina.engine import correlated as _corr, gasci as _gas, mcscf4c as _mc, dmrg4c as _dm, amfx2c as _amf
    from pyscf import gto as _gto, scf as _scf
    from pyscf.fci import fci_dhf_slow as _fds
    out={"schema":"catrina-multireference-selftest-v1","checks":{}}; ok=True
    mol=_gto.M(atom="H 0 0 0; H 0 0 1.6",unit="Angstrom",basis="6-31g",verbose=0)
    mf=_scf.DHF(mol); mf.with_gaunt=True; mf.with_breit=True; mf.conv_tol=1e-12; mf.verbose=0; mf.kernel()
    n2c=mol.nao_2c(); C=np.asarray(mf.mo_coeff,complex); e=np.asarray(mf.mo_energy)
    Cp=C[:,n2c:]; c=float(lib.param.LIGHT_SPEED)
    h=Cp.conj().T@dhf_mod.get_hcore(mol)@Cp; eri=_corr.dcb_eri(mol,Cp,c,"breit")
    H=_corr.SpinorHamiltonian(h,eri,2,mol.energy_nuc())
    good=abs(H.reference_energy()-mf.e_tot)<1e-9
    out["checks"]["dcb_reference_energy"]={"pass":bool(good),"diff":H.reference_energy()-mf.e_tot}; ok&=good
    g=_gas.GASCI(H.h,H.eri,2,[(H.n,2,2)],ecore=H.ecore); eg,_=g.kernel(3)
    ef,_=_fds.kernel(H.h,H.eri,H.n,2,ecore=H.ecore,nroots=3,verbose=0)
    good=float(np.max(np.abs(np.sort(eg)-np.sort(ef))))<1e-9
    out["checks"]["gasci_fci"]={"pass":bool(good),"max_diff":float(np.max(np.abs(np.sort(eg)-np.sort(ef))))}; ok&=good
    r=_corr.single_reference("gcisd",H); st=_corr.ci_states("cisd_ci",H,nroots=1,log=lambda m:None)[0]
    good=abs(r["e_total"]-st["e_total"])<1e-8 and float(np.max(np.abs(r["dm1"]-st["dm1"])))<1e-5
    out["checks"]["gasci_cisd"]={"pass":bool(good)}; ok&=good
    m=_mc.CASSCF4c(mol,Cp,e[n2c:],C[:,:n2c],e[:n2c],2,0,0,4,2,interaction="breit",c=c,log=lambda x:None)
    res=m.evaluate(m.Cp,m.Cn); el,epp=m._pairs(); pairs=el+epp; gv=m._grad_vec(res["G"],pairs)
    rng=np.random.default_rng(5); worst=0.0
    for k in list(rng.choice(2*len(el),3,replace=False))+list(2*len(el)+rng.choice(2*len(epp),2,replace=False)):
        x=np.zeros(len(gv)); x[k]=1e-5; Es=[]
        for sg in (1,-1):
            U=_sl.expm(m._kappa(sg*x,pairs,m.Cp.shape[1]+m.Cn.shape[1])); Ca=np.hstack([m.Cp,m.Cn])@U
            Es.append(m.evaluate(Ca[:,:n2c],Ca[:,n2c:],gradient=False)["E"])
        worst=max(worst,abs(gv[k]-(Es[0]-Es[1])/2e-5))
    good=worst<1e-7
    out["checks"]["casscf_gradient_fd"]={"pass":bool(good),"max_abs_diff":worst}; ok&=good
    mfull=_mc.CASSCF4c(mol,Cp,e[n2c:],C[:,:n2c],e[:n2c],2,0,0,H.n,2,interaction="breit",c=c,ep_rotations=False,log=lambda x:None)
    rr=mfull.evaluate(mfull.Cp,mfull.Cn,gradient=False)
    good=abs(rr["E"]-float(np.min(ef)))<1e-9
    out["checks"]["casscf_all_active_equals_fci"]={"pass":bool(good)}; ok&=good
    if _dm.available():
        Ha=_corr.SpinorHamiltonian(H.h[:6,:6],H.eri[:6,:6,:6,:6],2,H.ecore)
        ref=_corr.ci_states("fci",Ha,nroots=1,log=lambda m:None)[0]
        d=_dm.dmrg_states(Ha.h,Ha.eri,2,Ha.ecore,nroots=1,bond_dim=60,n_sweeps=16,log=lambda m:None)[0]
        good=abs(d["e_total"]-ref["e_total"])<1e-8 and float(np.max(np.abs(d["dm1"]-ref["dm1"])))<1e-5
        out["checks"]["dmrg_vs_gasci"]={"pass":bool(good),"energy_diff":d["e_total"]-ref["e_total"]}; ok&=good
    else:
        out["checks"]["dmrg_vs_gasci"]={"pass":True,"status":"SKIPPED (block2 not installed)"}
    he=_gto.M(atom="He 0 0 0",basis="cc-pvdz",verbose=0)
    dh=_scf.DHF(he); dh.with_gaunt=True; dh.with_breit=True; dh.conv_tol=1e-12; dh.verbose=0; dh.kernel()
    rep_,_s=_amf.compare_with_4c(he,dh,("amfx2c","eamfx2c"),"breit",log=lambda x:None)
    dev=max(abs(v["delta_e_total"]) for v in rep_.values())
    good=dev<1e-8
    out["checks"]["amfx2c_atom_exact"]={"pass":bool(good),"max_abs_energy_diff":dev}; ok&=good
    out["status"]="PASS" if ok else "FAIL"
    log("CATRINA multireference / 2c-Hamiltonian self-test: "+out["status"]+" "+str({k:v["pass"] for k,v in out["checks"].items()}),
        "OK" if ok else "FATAL")
    if strict and not ok:
        raise RuntimeError("multireference self-test failed: "+str(out))
    return out


def _qtaim_laplacian_map_selftest(strict=True):
    """Plane parser (atoms, points, vectors), map grid against an analytic Laplacian, plot."""
    import tempfile
    checks = {}
    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47", basis="sto-3g", verbose=0)
    alpha = 0.7
    X = np.asarray(mol.atom_coords(), float)

    class _Gauss:                    # rho = sum_A exp(-alpha |r - R_A|^2), exact lap rho
        def laplacian_values(self, P, non0tab=None):
            P = np.asarray(P, float)
            r2 = np.sum((P[:, None, :] - X[None, :, :]) ** 2, axis=2)
            g = np.exp(-alpha * r2)
            return g.sum(axis=1), np.sum(g * (4 * alpha ** 2 * r2 - 6 * alpha), axis=1)
        scalar_value = lambda self, P: self.laplacian_values(P)[0]
    recs = [{"cp_id": "BCP_0001", "type": "BCP", "position_bohr": (0.5 * (X[0] + X[1])).tolist(), "laplacian": -0.5, "rho": 0.3}]
    args = QTAIMRuntimeNamespace.from_namespace(parser().parse_args([]))
    pa = _qtaim_plane_from_spec("atoms:O1,H2,H3", mol, recs, args)
    pb = _qtaim_plane_from_spec("1,2,3", mol, recs, args)
    xyz = ";".join(",".join(f"{v * CODATA2018_BOHR_IN_ANGSTROM:.12f}" for v in X[i]) for i in range(3))
    pc = _qtaim_plane_from_spec("points:" + xyz, mol, recs, args)
    pd = _qtaim_plane_from_spec("vectors:O1;0,1,0;0,0,1", mol, recs, args)
    pe_ = _qtaim_plane_from_spec("atoms:BCP_0001,H2,H3", mol, recs, args)
    nrm = lambda p: abs(abs(float(np.dot(p["normal"], [1.0, 0, 0]))) - 1.0) < 1e-10
    checks["three_atom_forms_agree"] = bool(nrm(pa) and nrm(pb) and nrm(pc) and np.allclose(pa["origin"], pc["origin"], atol=1e-9))
    checks["vectors_form"] = bool(nrm(pd) and np.allclose(pd["origin"], X[0]))
    checks["cp_reference"] = bool(nrm(pe_))
    pf = _qtaim_plane_from_spec("atoms:O1,H2", mol, recs, args)          # axis plane -> molecular plane
    dim = gto.M(atom="N 0 0 0; N 0 0 1.10", basis="sto-3g", verbose=0)
    pg = _qtaim_plane_from_spec("atoms:N1,N2", dim, [], args)             # linear: contains the axis
    checks["two_point_axis_plane"] = bool(nrm(pf) and abs(float(pg["normal"][2])) < 1e-12
                                          and np.allclose(pg["origin"], 0.5 * dim.atom_coords().sum(axis=0)))
    try:
        _qtaim_plane_from_spec("atoms:O1,O1,H2", mol, recs, args); checks["degenerate_rejected"] = False
    except ValueError:
        checks["degenerate_rejected"] = True
    data = _qtaim_laplacian_map_compute(_Gauss(), mol, recs, pa, args, extent="2.0", ngrid=60)
    GX, GY = np.meshgrid(data["x_bohr"], data["y_bohr"])
    P = pa["origin"] + GX[..., None] * pa["u"] + GY[..., None] * pa["v"]
    ref = _Gauss().laplacian_values(P.reshape(-1, 3))[1].reshape(GX.shape)
    checks["grid_matches_analytic"] = bool(np.max(np.abs(ref - data["lap"])) < 1e-12)
    ann = _qtaim_laplacian_map_annotations(mol, recs, {}, data)
    checks["annotations"] = bool(len(ann["cps"]) == 1 and sum(a["in_plane"] for a in ann["atoms"]) == 3)
    with tempfile.TemporaryDirectory() as td:
        files = _qtaim_laplacian_map_plot(data, ann, Path(td) / "m", title="selftest", formats=("png",), dpi=60)
        meta = _qtaim_laplacian_map_save(data, ann, Path(td) / "m", {"files": [f.name for f in files]})
        checks["figure_written"] = bool(files and files[0].stat().st_size > 1000)
        g = np.frombuffer(base64.b64decode(meta["grid_e_per_A5"]["b64"]), np.float32)
        checks["viewer_grid"] = bool(g.size == meta["grid_e_per_A5"]["nx"] * meta["grid_e_per_A5"]["ny"])
    out = {"schema": "qtaim-laplacian-map-selftest-v1", "status": "PASS" if all(checks.values()) else "FAIL",
           "checks": checks}
    if strict and out["status"] != "PASS":
        raise RuntimeError("Laplacian map self-test failed: " + repr(out))
    return out


def _catrina_analysis_selftest(strict=True):
    """CATRINA analysis functions on an RHF/6-31G* water density (PySCF, about 1 s).

    Checks: property values (rho, grad, lap rho against PySCF; K, V, H identities; ELF in
    [0, 1]); plane grid with the in-plane gradient components; cube file round trip;
    atomic Laplacian CPs of O (two symmetric nonbonded CCs in the valence shell, every CP a
    zero of grad L by an independent finite-difference check, Hessian signature = type); and
    the merging of a degenerate ring of L into one record."""
    import tempfile
    from pyscf import scf as _scf
    from pyscf.dft import numint as _ni
    checks = {}
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g*", verbose=0)
    dm = _scf.RHF(mol).run(conv_tol=1e-10).make_rdm1()

    class _Field:                                   # rho and derivatives of the RHF density
        nao = mol.nao_nr()

        def _r(self, P, deriv):
            P = np.asarray(P, float)
            ao = _ni.eval_ao(mol, P, deriv=deriv)
            xc = {0: "LDA", 1: "GGA", 2: "MGGA"}[deriv]
            return _ni.eval_rho(mol, ao, dm, xctype=xc, with_lapl=True) if deriv == 2 else _ni.eval_rho(mol, ao, dm, xctype=xc)

        def scalar_value(self, P):
            return self._r(P, 0)

        def gradient_values(self, P):
            r = self._r(P, 1)
            return r[0], r[1:4].T

        def laplacian_values(self, P, non0tab=None):
            r = self._r(P, 2)
            return r[0], r[4]

        def kinetic_density_values(self, P):
            return self._r(P, 2)[5][:, None]

        def derivatives(self, P):
            P = np.asarray(P, float)
            ao = _ni.eval_ao(mol, P, deriv=2)
            r = self._r(P, 1)
            H = np.zeros((len(P), 3, 3))
            for (i, j), k in {(0, 0): 4, (0, 1): 5, (0, 2): 6, (1, 1): 7, (1, 2): 8, (2, 2): 9}.items():
                H[:, i, j] = H[:, j, i] = (2 * np.einsum("pm,mn,pn->p", ao[k], dm, ao[0])
                                           + 2 * np.einsum("pm,mn,pn->p", ao[1 + i], dm, ao[1 + j]))
            return r[0], r[1:4].T, H, np.trace(H, axis1=1, axis2=2)

        def electrostatic_potential(self, P):
            from catrina.engine.density_descriptors import electrostatic_potential as _esp
            return _esp(mol, P, dm=dm)

    _Field.mol = mol
    f = _Field()
    rng = np.random.default_rng(7)
    P = rng.normal(scale=1.2, size=(200, 3))
    ref = f._r(P, 2)
    props = list(_CATRINA_PROPERTIES)
    v = _catrina_property_values(f, P, props, block=64)
    checks["property_values"] = bool(np.allclose(v["rho"], ref[0], rtol=1e-12, atol=1e-14)
                                     and np.allclose(v["laplacian"], ref[4], rtol=1e-12, atol=1e-12)
                                     and np.allclose(v["grad_norm"], np.linalg.norm(ref[1:4], axis=0), rtol=1e-12)
                                     and np.allclose(v["G"], ref[5], rtol=1e-12))
    checks["energy_density_identities"] = bool(np.allclose(v["K"], v["G"] - 0.25 * v["laplacian"])
                                               and np.allclose(v["V"], 0.25 * v["laplacian"] - 2 * v["G"])
                                               and np.allclose(v["H"], v["G"] + v["V"])
                                               and np.allclose(v["neg_laplacian"], -v["laplacian"]))
    checks["elf_range"] = bool(np.all((v["ELF"] >= 0) & (v["ELF"] <= 1)))
    _pt = np.array([0.3, 0.2, -0.5])
    with mol.with_rinv_origin(_pt):
        _el = float(np.einsum("ij,ji", mol.intor("int1e_rinv"), dm))
    _nuc = sum(mol.atom_charge(i) / np.linalg.norm(_pt - mol.atom_coord(i)) for i in range(mol.natm))
    checks["nci_lol_iri_esp"] = bool(np.all((v["LOL"] >= 0) & (v["LOL"] < 1))
                                     and np.allclose(np.abs(v["sign_lambda2_rho"]), v["rho"])
                                     and np.allclose(v["RDG"], v["grad_norm"] / (2 * (3 * np.pi ** 2) ** (1 / 3) * v["rho"] ** (4 / 3)))
                                     and np.all(v["IGMH"] >= -1e-12)
                                     and abs(_catrina_property_values(f, _pt[None], ["ESP"])["ESP"][0] - (_nuc - _el)) < 1e-10)
    args = QTAIMRuntimeNamespace.from_namespace(parser().parse_args([]))
    pg = _catrina_plane_grid(f, mol, [], {}, "atoms:O1,H2,H3", ["rho", "grad_vec", "laplacian"], args,
                             extent="1.5", ngrid=30)
    dec = lambda g: np.frombuffer(base64.b64decode(g["b64"]), np.float32).reshape(g["shape"]).astype(float)
    GX, GY = np.meshgrid(pg["x_bohr"], pg["y_bohr"])
    o, u, w = (np.asarray(pg[k], float) for k in ("origin_bohr", "u", "v"))
    Q = o + GX.reshape(-1, 1) * u + GY.reshape(-1, 1) * w
    rq = f._r(Q, 1)
    gu_ref = (rq[1:4].T @ u).reshape(GX.shape)
    gv_ref = (rq[1:4].T @ w).reshape(GX.shape)
    scale = float(np.abs(rq[1:4]).max())
    checks["plane_gradient_components"] = bool(
        np.abs(dec(pg["grids"]["grad_u"]) - gu_ref).max() < 1e-6 * scale
        and np.abs(dec(pg["grids"]["grad_v"]) - gv_ref).max() < 1e-6 * scale
        and np.abs(dec(pg["grids"]["rho"]) - rq[0].reshape(GX.shape)).max() < 1e-6 * float(rq[0].max()))
    with tempfile.TemporaryDirectory() as td:
        meta = _catrina_write_cube(f, mol, "rho", Path(td) / "w.cube", spacing=0.5, padding=2.0)
        org, axes, vals, atoms = _catrina_read_cube(Path(td) / "w.cube")
        nx, ny, nz = vals.shape
        I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        C = org + I[..., None] * axes[0] + J[..., None] * axes[1] + K[..., None] * axes[2]
        cref = f.scalar_value(C.reshape(-1, 3)).reshape(vals.shape)
        checks["cube_round_trip"] = bool(len(atoms) == 3 and np.allclose(org, meta["origin_bohr"])
                                         and np.allclose(vals, cref, rtol=2e-5, atol=1e-12))
    res = _catrina_laplacian_cps(f, mol, [], [0], args)
    cps = res["atoms"]["O1"]["cps"]
    cc = [c for c in cps if c["type"] == "CC" and c["bonding"] == "nonbonded"]
    pair = len(cc) >= 2 and any(
        np.allclose(np.asarray(a["position_bohr"]) * [-1, 1, 1], b["position_bohr"], atol=2e-3)
        for a in cc for b in cc if a is not b)
    checks["oxygen_lone_pair_ccs"] = bool(pair and all(0.45 < c["r_bohr"] < 0.85 for c in cc))
    ok_cp = True
    sig = {"CC": (-1, -1, -1), "CD": (1, 1, 1), "saddle(3,-1)": (-1, -1, 1), "saddle(3,+1)": (-1, 1, 1)}
    for c in cps:
        # independent check with another finite-difference step: the Newton correction dx =
        # H^-1 grad L (the distance to the critical point) must be below 1e-3 bohr and the
        # change of L it implies, |grad L . dx|, below 1e-6 |L| (soft directions of a flat L
        # fix the position less sharply than the value)
        x = np.asarray(c["position_bohr"], float)[None, :]
        L0, g, H = _catrina_L_derivatives(f, x, np.array([1e-3]))
        w_, V_ = np.linalg.eigh(0.5 * (H[0] + H[0].T))
        big = np.abs(w_) > 1e-6 * np.abs(w_).max()
        dx = V_ @ np.where(big, (V_.T @ g[0]) / np.where(big, w_, 1.0), 0.0)
        if float(np.linalg.norm(dx)) > 1e-3 or abs(float(g[0] @ dx)) > 1e-6 * max(1.0, abs(float(L0[0]))):
            ok_cp = False
        if c["type"] in sig and tuple(np.sign(w_)) != sig[c["type"]]:
            ok_cp = False
    checks["laplacian_cps_are_critical"] = bool(cps and ok_cp)
    t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = [{"type": "CC", "r_bohr": 1.0, "L_au": 2.0, "position_bohr": [np.cos(a), np.sin(a), 0.5],
             "hessian_L_eigenvalues": [-1.0, -0.5, 1e-7]} for a in t]
    single = {"type": "CD", "r_bohr": 1.2, "L_au": -0.3, "position_bohr": [0, 0, 1.2],
              "hessian_L_eigenvalues": [0.5, 0.6, 0.9]}
    merged = _catrina_collapse_degenerate_lcps(ring + [single])
    rings = [c for c in merged if c.get("degenerate")]
    checks["degenerate_ring_merged"] = bool(len(merged) == 2 and len(rings) == 1 and rings[0]["type"] == "CC ring"
                                            and abs(rings[0]["ring_radius_bohr"] - 1.0) < 1e-9
                                            and rings[0]["points_found"] == 12)
    out = {"schema": "catrina-analysis-selftest-v1", "status": "PASS" if all(checks.values()) else "FAIL",
           "checks": checks}
    if strict and out["status"] != "PASS":
        raise RuntimeError("CATRINA analysis self-test failed: " + repr(out))
    return out


def _qtaim_axial_critical_rings_selftest(strict=True):
    """Critical rings of an analytic cylindrically symmetric density (no SCF).

    rho = three Gaussians on the z axis (two 'nuclei' and a central maximum standing for the
    non-nuclear attractor of C2) + two smooth tori w exp(-b_r (x^2+y^2-R^2)^2/(4R^2) - b_z (z-z_t)^2)
    between them, which lift the axial minima off the axis: the axial points between the maxima
    become (3,+3) and the saddles become rings, as in C2.
    Checks: every ring found is a 2D critical point (|grad| < 1e-9) with the curvature along the
    circle zero; the same off-axis CPs are found by a brute-force sign-change scan of a fine
    grid; the saddle rings link a nucleus to the central maximum; a bent molecule and a density
    that breaks the axial symmetry are reported as not applicable."""
    out = {"schema": "qtaim-axial-critical-rings-selftest-v1"}
    try:
        cen = [(-1.2, 1.0, 4.0), (0.0, 1.0, 4.0), (1.2, 1.0, 4.0)]        # (z, weight, alpha)
        tori = [(-0.6, 0.2, 0.3, 40.0, 0.3), (0.6, 0.2, 0.3, 40.0, 0.3)]          # (z, weight, R, beta_r, beta_z)

        class _Axial:
            def __init__(self, eps=0.0):
                self.eps = eps

            def derivatives(self, P):
                P = np.atleast_2d(np.asarray(P, float)); n = len(P)
                rho = np.zeros(n); g = np.zeros((n, 3)); H = np.zeros((n, 3, 3)); I3 = np.eye(3)
                for z0, w, al in cen:
                    d = P - np.array([0.0, 0.0, z0]); G = w * np.exp(-al * np.sum(d * d, 1))
                    rho += G; g += -2 * al * d * G[:, None]
                    H += (4 * al * al * d[:, :, None] * d[:, None, :] - 2 * al * I3[None]) * G[:, None, None]
                x, y, z = P.T; S = x * x + y * y
                for z0, w, R, be, bz in tori:
                    R2 = R * R; dz = z - z0
                    T = w * np.exp(-be * (S - R2) ** 2 / (4 * R2) - bz * dz * dz) * (1.0 + self.eps * x)
                    gf = np.column_stack([-be * (S - R2) * x / R2, -be * (S - R2) * y / R2, -2 * bz * dz])
                    Hf = np.zeros((n, 3, 3)); xy = np.column_stack([x, y])
                    for i in range(2):
                        for j in range(2):
                            Hf[:, i, j] = -be / R2 * (2 * xy[:, i] * xy[:, j] + (S - R2) * (i == j))
                    Hf[:, 2, 2] = -2 * bz
                    rho += T; g += T[:, None] * gf; H += T[:, None, None] * (gf[:, :, None] * gf[:, None, :] + Hf)
                return rho, g, H, np.trace(H, axis1=1, axis2=2)

            def scalar_value(self, P):
                return self.derivatives(P)[0]

            def gradient_values(self, P):
                r, g, _, _ = self.derivatives(P)
                return r, g
        mol = gto.M(atom="He 0 0 -1.2; He 0 0 0; He 0 0 1.2", unit="Bohr", basis="sto-3g", verbose=0)
        args = SimpleNamespace(**{k: v for k, v in DEFAULTS.items()})
        res = _qtaim_axial_critical_rings(_Axial(), mol, args)
        rings = res.get("rings", [])
        f = _Axial()
        rg = np.linspace(0.001, 2.5, 420); zg = np.linspace(-3.2, 3.2, 1100)
        RG, ZG = np.meshgrid(rg, zg)
        _, gg, _, _ = f.derivatives(np.column_stack([RG.ravel(), 0 * RG.ravel(), ZG.ravel()]))
        gr = gg[:, 0].reshape(RG.shape); gz = gg[:, 2].reshape(RG.shape)

        def change(a):
            s = np.sign(a)
            return (np.minimum(np.minimum(s[:-1, :-1], s[1:, :-1]), np.minimum(s[:-1, 1:], s[1:, 1:]))
                    < np.maximum(np.maximum(s[:-1, :-1], s[1:, :-1]), np.maximum(s[:-1, 1:], s[1:, 1:])))
        iz, ir = np.nonzero(change(gr) & change(gz))
        brute = []
        for a, b in zip(iz, ir):                        # one entry per CP (adjacent cells merged)
            if RG[a, b] > 0.03 and not any(np.hypot(RG[a, b] - r, ZG[a, b] - z) < 0.03 for r, z in brute):
                brute.append((RG[a, b], ZG[a, b]))
        matched = all(any(np.hypot(q["radius_bohr"] - r, q["z_bohr"] - z) < 0.02 for q in rings) for r, z in brute)
        saddles = [q for q in rings if q["kind"] == "saddle ring"]
        bent = gto.M(atom="He 0 0 -1.2; He 0 0 0; He 0 0.4 1.2", unit="Bohr", basis="sto-3g", verbose=0)
        checks = {
            "applicable": res.get("status") == "PASS",
            "rings_found": len(rings) >= 2,
            "critical": all(q["gradient_norm"] < 1e-9 * max(1.0, q["rho"]) and abs(q["tangential_curvature"]) < 1e-6
                            for q in rings),
            "matches_brute_force_scan": bool(brute) and matched and len(rings) == len(brute),
            "saddle_rings_link_nucleus_and_centre": len(saddles) == 2 and
                sorted(sorted(map(str, q["links"])) for q in saddles) == [["He1", "He2"], ["He2", "He3"]],
            "symmetry_breaking_rejected": _qtaim_axial_critical_rings(_Axial(eps=0.05), mol, args)["status"] != "PASS",
            "bent_molecule_rejected": _qtaim_axial_critical_rings(_Axial(), bent, args)["status"] != "PASS",
        }
        out.update({"checks": checks, "rings": [(q["kind"], q["radius_bohr"], q["z_bohr"], q["links"]) for q in rings],
                    "brute_force": [list(map(float, b)) for b in brute],
                    "status": "PASS" if all(checks.values()) else "FAIL"})
    except Exception as exc:
        out.update({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})
    if strict and out.get("status") != "PASS":
        raise RuntimeError(f"Axial critical-ring self-test failed: {out}")
    return out


def _qtaim_wavefunction_export_selftest(strict=True):
    """Anderson-convention export of a 4c DHF state reproduces its density (WFX, Molden)."""
    import tempfile
    from pyscf.dft import r_numint
    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47", basis="sto-3g", verbose=0)
    mf = scf.DHF(mol); mf.with_ssss = False; mf.conv_tol = 1e-9; mf.kernel()
    ca, cb = mol.sph2spinor_coeff(); Tl = np.vstack([ca, cb])
    T4 = scipy.linalg.block_diag(Tl, Tl)
    dm_p = (mf.mo_coeff * mf.mo_occ) @ mf.mo_coeff.conj().T
    S_p = mf.get_ovlp()
    D4 = T4 @ dm_p @ T4.conj().T
    S4 = np.linalg.pinv(T4.conj().T) @ S_p @ np.linalg.pinv(T4)         # scalar-layout metric on the spinor span

    class _Rep:
        dm4 = D4; overlap4 = S4

    class _Field:
        c = float(lib.param.LIGHT_SPEED)
        def scalar_value(self, P):
            ao = r_numint.eval_ao(mol, np.asarray(P, float), deriv=0, with_s=True)
            return np.asarray(r_numint.eval_rho(mol, ao, dm_p, xctype="LDA", hermi=1)).real.reshape(-1)[:len(P)]
    args = QTAIMRuntimeNamespace.from_namespace(parser().parse_args([]))
    args.input = "selftest.gbw"
    checks = {}
    with tempfile.TemporaryDirectory() as td:
        man = _qtaim_export_wavefunction(mol, mf, _Rep(), _Field(), args, td)
        checks["canonical_spinors"] = man["spinors"]["source"].startswith("canonical")
        checks["density_audit"] = bool(man["density_audit"]["PASS"])
        checks["wfx_reread"] = bool(man["wfx"] and man["wfx"]["reread_max_relative_error"] < 1e-9)
        checks["electrons"] = bool(abs(man["N_large"] + man["N_small"] - mol.nelectron) < 1e-9)
        from pyscf.tools import molden as _molden
        m2, _e, C, occ, _i, _s = _molden.load(str(Path(td) / "selftest_4c.molden"))[:6]
        R = mol.atom_coords(); rng = np.random.default_rng(5)
        X = np.vstack([R + rng.normal(scale=s, size=R.shape) for s in (0.05, 0.4, 1.0)] * 4)
        ao = m2.eval_gto("GTOval_cart" if m2.cart else "GTOval", X)
        C = np.asarray(C); occ = np.asarray(occ)
        rho = sum(np.einsum("m,pm->p", occ[k], (ao @ C[k]) ** 2) for k in range(2)) if C.ndim == 3 else \
            np.einsum("m,pm->p", occ, (ao @ C) ** 2)
        ref = _Field().scalar_value(X)
        checks["molden_reread_by_pyscf"] = bool(np.max(np.abs(rho - ref) / ref) < 1e-9)
    out = {"schema": "qtaim-wavefunction-export-selftest-v1", "status": "PASS" if all(checks.values()) else "FAIL",
           "checks": checks}
    if strict and out["status"] != "PASS":
        raise RuntimeError("Wavefunction export self-test failed: " + repr(out))
    return out


def _qtaim_orca_geometry_convention_selftest(strict=True):
    """ORCA angstrom->bohr factor, legacy-cache geometry choice and Gate-E admission."""
    import tempfile
    checks = {}
    bohr = np.array([[0.0, 0.0, 0.2215], [0.0, 1.4304, -0.8861], [0.0, -1.4304, -0.8861]])
    molecule = {"CoordinateUnits": "Angs"}
    atoms = [{"ElementLabel": el, "Coords": list(x * ORCA_BOHR_IN_ANGSTROM)} for el, x in zip(("O", "H", "H"), bohr)]
    a_orca, _, _ = coordinates_to_bohr(molecule, atoms, "auto", "orca")
    a_leg, _, _ = coordinates_to_bohr(molecule, atoms, "auto", "codata2018")
    x_orca = np.array([a[1] for a in a_orca]); x_leg = np.array([a[1] for a in a_leg])
    checks["orca_factor_restores_bohr"] = bool(np.max(np.abs(x_orca - bohr)) < 1e-14)
    checks["legacy_factor_scales_4.9e-9"] = bool(abs(np.max(np.abs(x_leg - bohr)) / np.max(np.abs(bohr)) - 4.92e-9) < 2e-11)
    mk = lambda at: gto.M(atom=[[f"{a[0]}", a[1]] for a in at], unit="Bohr", basis="sto-3g", verbose=0)
    m_orca, m_leg = mk(a_orca), mk(a_leg)
    from pyscf.lib import chkfile as _chk
    with tempfile.TemporaryDirectory() as td:
        conv0 = _qtaim_cached_geometry_convention(td, m_orca, lambda: m_leg)[0]
        Path(td, "manifest.json").write_text("{}")
        _chk.save_mol(m_leg, str(Path(td, "rdhf.chk")))
        conv1 = _qtaim_cached_geometry_convention(td, m_orca, lambda: m_leg)[0]
        Path(td, "rdhf.chk").unlink()
        _chk.save_mol(m_orca, str(Path(td, "rdhf.chk")))
        conv2 = _qtaim_cached_geometry_convention(td, m_orca, lambda: m_leg)[0]
    checks["no_cache_no_choice"] = conv0 is None
    checks["legacy_cache_keeps_legacy_geometry"] = conv1 == "codata2018"
    checks["new_cache_keeps_orca_geometry"] = conv2 == "orca"
    # Gate E: orbitals orthonormal in S_src; S_mapped differs by a Gate-C-compatible 6e-10.
    rng = np.random.default_rng(7)
    A = rng.standard_normal((40, 40)); S_src = A @ A.T / 40 + 0.05 * np.eye(40)
    w, U = np.linalg.eigh(S_src); C = U @ np.diag(w ** -0.5) @ U.T @ np.linalg.qr(rng.standard_normal((40, 40)))[0]
    occ = np.r_[np.full(12, 2.0), np.zeros(28)]
    E = rng.standard_normal((40, 40)); E = 0.5 * (E + E.T); E *= 6e-10 * np.linalg.norm(S_src) / np.linalg.norm(E)
    S_map = S_src + E
    d_src = occupied_metric_error(C, occ, S_src); d_map = occupied_metric_error(C, occ, S_map)
    g_ok = _source_occupied_metric_admission([(C, occ)], S_src, S_map, d_map, d_src, 1e-12)
    checks["metric_difference_admitted"] = bool(d_map > 1e-12 and g_ok["PASS"])
    P = np.eye(40)[:, rng.permutation(40)]            # a wrong AO map applied to C only
    d_wrong = occupied_metric_error(P @ C, occ, S_map)
    g_wrong = _source_occupied_metric_admission([(C, occ)], S_src, S_map, d_wrong, d_src, 1e-12)
    checks["wrong_map_rejected"] = bool(d_wrong > 1e-3 and not g_wrong["PASS"])
    g_src = _source_occupied_metric_admission([(C, occ)], S_src, S_src, 2.6e-8, 2.6e-8, 1e-8)
    checks["source_defect_stays_hard"] = not g_src["PASS"]
    out = {"schema": "qtaim-orca-geometry-convention-selftest-v1",
           "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
           "metadata": {"admitted_defect": d_map, "allowed": g_ok["allowed"], "wrong_map_defect": d_wrong}}
    if strict and out["status"] != "PASS":
        raise RuntimeError("ORCA geometry convention self-test failed: " + repr(out))
    return out


def _dhf_convergence_monitor_selftest(strict=True):
    """The numerical-floor acceptance takes a stationary state and rejects a drifting one.

    Synthetic cycle records (no SCF): (a) energy alternating by +-3e-10 around a fixed value
    with |g| = 1e-8 and max|dD| = 1e-9 is accepted as NUMERICAL_FLOOR after the window;
    (b) the same with a steady drift of -4e-10 hartree per cycle (the signature of the
    inconsistent lagged micro functional) is never accepted; (c) |g| above the threshold
    is never accepted; (d) a standard pass is reported as STANDARD; (e) an incremental-build
    energy error of -3e-10 per cycle is resolved by two full builds (STANDARD_FULL_FOCK)."""
    out={"schema":"qtaim-dhf-convergence-monitor-selftest-v1"}
    try:
        a=SimpleNamespace(**{k:v for k,v in DEFAULTS.items()}); a.dhf_progress_log=False
        def run(energies, g, dd=1e-9):
            mon=_DHFConvergenceMonitor(None,"selftest",1e-10,1e-5,a)
            last=energies[0]+1.0
            for i,e in enumerate(energies):
                env={"e_tot":e,"last_hf_e":last,"norm_gorb":g,"cycle":i,"dm":np.full((2,2),dd),
                     "dm_last":np.zeros((2,2)),"mo_coeff":None,"mo_occ":None,"mo_energy":None,"fock":None}
                last=e
                if mon(env):
                    return mon.accepted,i+1
            return None,len(energies)
        e0=-194.0329853
        jit=[e0+3e-10*(-1)**i for i in range(20)]
        drift=[e0-4e-10*i for i in range(40)]
        ra=run(jit,1e-8); rb=run(drift,1e-8); rc=run(jit,2e-5)
        rd=run([e0,e0-1e-6,e0-1e-6-5e-11],1e-8)
        # (e) incremental-build energy noise: the monitor asks for two full builds and decides
        # on their energy change.  A stand-in solver object honours the request the way the
        # progress wrapper does (full build while _qtaim_force_full_veff > 0).
        fake=SimpleNamespace(_qtaim_force_full_veff=0,_qtaim_veff_full_last=False)
        mon=_DHFConvergenceMonitor(None,"selftest",1e-10,1e-5,a); mon.floor_enabled=False
        e=e0; acc=None; nfull=0; ninc=0
        for i in range(12):
            full=int(fake.__dict__.get("_qtaim_force_full_veff",0))>0
            if full:
                fake._qtaim_force_full_veff-=1; nfull+=1; ninc=0
            else:
                ninc+=1
            fake._qtaim_veff_full_last=full
            # converged state: the full-build energy is e0; each incremental build adds -3e-10
            e_new=e0-3e-10*ninc
            env={"e_tot":e_new,"last_hf_e":e,"norm_gorb":1e-8,"cycle":i,"dm":np.zeros((2,2)),"dm_last":np.zeros((2,2)),
                 "mo_coeff":None,"mo_occ":None,"mo_energy":None,"fock":None,"mf":fake}
            e=e_new
            if mon(env):
                acc=(mon.accepted,i+1); break
        checks={"stationary_accepted_at_floor":ra[0]=="NUMERICAL_FLOOR",
                "drift_rejected":rb[0] is None,
                "large_gradient_rejected":rc[0] is None,
                "standard_pass":rd[0]=="STANDARD",
                "full_fock_confirmation":bool(acc and acc[0]=="STANDARD_FULL_FOCK" and nfull==2)}
        out.update({"checks":checks,"results":{"stationary":ra,"drift":rb,"gradient":rc,"standard":rd,
                                               "full_fock":acc,"full_builds":nfull},
                    "status":"PASS" if all(checks.values()) else "FAIL"})
    except Exception as exc:
        out.update({"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
    if strict and out.get("status")!="PASS":
        raise RuntimeError(f"DHF convergence monitor self-test failed: {out}")
    return out


def _dhf_lagged_micro_functional_selftest(strict=True):
    """The lagged-transverse stage reaches the same state as an SCF that rebuilds V_T(D) every
    cycle, its micro-SCF energy is stationary at the fixed point, and the solver object is
    restored afterwards (core Hamiltonian, Gaunt/Breit flags).

    H2O/STO-3G Dirac-Coulomb with a surrogate transverse potential V_T(D) = k M D M (M = the
    large-large overlap block, k = 3e-3): linear in D, Hermitian, Kramers-even, and with a
    symmetric bilinear form, so the target is the stationary point of
    E_DC(D) + 1/2 Tr(V_T(D) D), whose Fock matrix is h + G_DC(D) + V_T(D)."""
    global _dhf_transverse_veff
    out={"schema":"qtaim-dhf-lagged-micro-functional-selftest-v1"}
    saved_vt=_dhf_transverse_veff
    try:
        mol=gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",basis="sto-3g",verbose=0)
        a=SimpleNamespace(**{k:v for k,v in DEFAULTS.items()})
        a.dhf_progress_log=False; a.dhf_solver="auto"; a.dhf_transverse_lag_max_outer=6
        Mbox={}
        def vt(mf_, dm_):
            if "M" not in Mbox:
                S=np.asarray(mf_.get_ovlp()); n=S.shape[0]//2; M=np.zeros_like(S); M[:n,:n]=S[:n,:n]; Mbox["M"]=M
            return 3e-3*(Mbox["M"]@np.asarray(dm_)@Mbox["M"])
        _dhf_transverse_veff=vt
        with _qtaim_dhf_fullspace_policy(True):
            mf,_,kr=_configure_4c_solver(mol,a,"coulomb")
            dm=dhf_mod._proj_dmll(mol,scf.RHF(mol).run(conv_tol=1e-11).make_rdm1(),mol)
            for st,tol,tg in (("LLLL",1e-2,1e-1),("SSLL",1e-3,1e-1),("SSSS",1e-11,1e-6)):
                mf,ok,e,dm,err=_dhf_run_stage(mf,dm,f"selftest DC [{st}]",tol,tg,80,st,a,None,True,True)
            mf.with_gaunt=True
            had=("get_hcore" in mf.__dict__)
            runner=lambda m,d,lab,t,tgr,mc,**o: _run_dhf_stage(m,d,lab,t,tgr,mc,"SSSS",a,None,enforce_time_reversal=False)
            res=_dhf_lagged_transverse_stage(mf,dm,"selftest lag",1e-10,1e-5,60,a,runner,artifacts=None)
            restored=bool(("get_hcore" in mf.__dict__)==had and mf.with_gaunt is True)
            mf2,_,_=_configure_4c_solver(mol,a,"coulomb"); mf2._coulomb_level="SSSS"
            base=mf2.get_veff
            mf2.get_veff=lambda mol_=None,dm_=None,dm_last=None,vhf_last=None,hermi=1: np.asarray(base(mol_,dm_))+vt(mf2,dm_)
            mf2.max_cycle=80
            r=scf_hf.kernel(mf2,1e-12,1e-8,False,dm0=res[3],conv_check=False)
            # micro functional: E_k(D) = Tr((h+V_T(D_k)) D) + 1/2 Tr(G_DC(D) D); one more SCF
            # cycle from the converged density must change it by second-order amounts only
            h=np.asarray(mf.get_hcore()); VT=vt(mf,res[3])
            mf.with_gaunt=False
            v=np.asarray(mf.get_veff(mol,res[3])); F=h+VT+v
            e0=float(np.real(np.einsum("ij,ji->",h+VT,res[3])+0.5*np.einsum("ij,ji->",v,res[3])))
            mo_e,mo=mf.eig(F,mf.get_ovlp()); occ=mf.get_occ(mo_e,mo); d1=mf.make_rdm1(mo,occ)
            v1=np.asarray(mf.get_veff(mol,d1))
            e1=float(np.real(np.einsum("ij,ji->",h+VT,d1)+0.5*np.einsum("ij,ji->",v1,d1)))
        checks={"lagged_converged":bool(res[1]),
                "direct_converged":bool(r[0]),
                "same_energy":bool(abs(float(res[2])-float(r[1]))<=1e-9),
                "micro_energy_stationary":bool(abs(e1-e0)<=1e-10),
                "solver_restored":restored}
        out.update({"checks":checks,"lagged_energy":float(res[2]),"direct_energy":float(r[1]),
                    "micro_energy_change_one_cycle":float(e1-e0),
                    "status":"PASS" if all(checks.values()) else "FAIL"})
    except Exception as exc:
        out.update({"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
    finally:
        _dhf_transverse_veff=saved_vt
    if strict and out.get("status")!="PASS":
        raise RuntimeError(f"Lagged micro-functional self-test failed: {out}")
    return out


def _dhf_run_stage(mf, dm, label, tol, tgrad, max_cycle, level, args, artifacts, kramers, enforce_tr, **kw):
    """One SCF stage; the final (SSSS) stage of a DCG/DCB calculation uses the lagged
    transverse interaction (see _dhf_lagged_transverse_stage)."""
    def runner(m,d,lab,t,tg,mc,**over):
        mon=_DHFConvergenceMonitor(m,lab,t,tg,args)
        m.check_convergence=mon
        try:
            # a failed stage logs PySCF's whole result tuple; keep its arrays to one line
            with np.printoptions(threshold=6,edgeitems=1,linewidth=160):
                if kramers:
                    out=_run_dhf_stage(m,d,lab,t,tg,mc,level,args,artifacts,enforce_time_reversal=enforce_tr)
                else:
                    kk=dict(kw); kk.update(over)
                    out=_run_dhf_stage_open_shell(m,d,lab,t,tg,mc,level,args,artifacts,**kk)
        finally:
            m.__dict__.pop("check_convergence",None)
            m.__dict__.pop("_qtaim_force_full_veff",None)
        try:
            hist=list(getattr(out[0],"_qtaim_scf_convergence_records",[]) or [])
            hist.append(mon.record())
            out[0]._qtaim_scf_convergence_records=hist[-64:]
        except Exception:
            pass
        return out
    runner.open_shell=not bool(kramers)
    transverse=bool(getattr(mf,"with_gaunt",False) or getattr(mf,"with_breit",False))
    if str(level).upper()=="SSSS" and transverse and bool(getattr(args,"dhf_transverse_lag",True)):
        return _dhf_lagged_transverse_stage(mf,dm,label,tol,tgrad,max_cycle,args,runner,artifacts=artifacts)
    return runner(mf,dm,label,tol,tgrad,max_cycle)


def _dhf_transverse_checkpoint_identity(mf):
    """Everything the transverse (Gaunt + Breit gauge) potential depends on, apart from D.

    V_T(D) is fixed by the basis, the nuclear positions (basis centres), the speed of
    light (PySCF scales the Gaunt/Breit integrals by (1/2c)^2 through
    lib.param.LIGHT_SPEED), the Breit-gauge switch and the integral screening threshold.
    """
    mol=mf.mol
    try:
        from pyscf import lib as _pyscf_lib
        c=float(_pyscf_lib.param.LIGHT_SPEED)
    except Exception:
        c=float("nan")
    try:
        basis=hashlib.sha256(json.dumps(getattr(mol,"_basis",{}),sort_keys=True,default=str).encode("utf-8")).hexdigest()
    except Exception:
        basis="unavailable"
    return {"schema":"qtaim-dcb-transverse-checkpoint-v1",
            "natm":int(mol.natm),"charge":int(mol.charge),"spin":int(mol.spin),"n4":int(2*mol.nao_2c()),
            "Z":[int(mol.atom_charge(i)) for i in range(mol.natm)],
            "coords":[float(x) for x in np.asarray(mol.atom_coords()).ravel()],
            "basis_sha256":basis,"speed_of_light":c,
            "gaunt":bool(getattr(mf,"with_gaunt",False)),"breit":bool(getattr(mf,"with_breit",False)),
            "direct_scf_tol":float(getattr(mf,"direct_scf_tol",0.0))}


def _dhf_transverse_checkpoint_paths(artifacts, label):
    """Checkpoint files of one lagged stage.  Every stage has its own pair: an
    instability-following stage ([SSSS-follow-k]) starts on purpose from a displaced
    state, and must never continue from the density of the stage before it."""
    m=re.findall(r"\[([^\]]+)\]",str(label))
    tag=re.sub(r"[^A-Za-z0-9_.-]+","_",m[-1]) if m else "stage"
    root=Path(artifacts)
    return root/f"dhf_progress_transverse_{tag}.npz",root/f"dhf_progress_transverse_{tag}.json",tag


def _dhf_transverse_checkpoint_save(mf, VT, D, artifacts, args, label=""):
    """Keep the latest transverse potential V_T and the density it was built from.

    One transverse build of a heavy-element DCB calculation takes 1-2 h on two cores
    (AuH 79 min, HgH 85 min), and an interrupted final stage previously had to repeat it.
    With the pair (V_T, D) the restart continues from D without any transverse build
    (see _dhf_transverse_checkpoint_restore).  Removed with the other SCF progress files
    after a successful run.
    """
    if artifacts is None or not bool(getattr(args,"dhf_checkpoint_restart",True)):
        return
    try:
        pn,pj,tag=_dhf_transverse_checkpoint_paths(artifacts,label)
        tmp=pn.with_name(pn.stem+".tmp.npz")
        np.savez(tmp,VT=np.asarray(VT,complex),D=np.asarray(D,complex))
        os.replace(tmp,pn)
        _atomic_write_json(pj,dict(_dhf_transverse_checkpoint_identity(mf),stage=tag))
    except Exception as exc:
        log(f"transverse-potential checkpoint not written: {type(exc).__name__}: {exc}","WARN")


def _dhf_transverse_checkpoint_restore(mf, artifacts, args, label):
    """(V_T(D0), D0) of an interrupted final DCB stage, or None.

    The lagged loop continues from D0 itself: it is a valid starting density of the
    fixed-point iteration, closer to the DCB solution than the restarted run's own
    starting density, and V_T(D0) is then exact without any transverse build.  Refused
    (None, and V_T is built afresh) when there is no checkpoint or when anything V_T
    depends on differs (_dhf_transverse_checkpoint_identity).
    """
    if artifacts is None or not bool(getattr(args,"dhf_checkpoint_restart",True)):
        return None
    pn,pj,tag=_dhf_transverse_checkpoint_paths(artifacts,label)
    if not (pn.exists() and pj.exists()) and tag=="SSSS-final":
        # checkpoint written by v118.2 development builds (one unnamed pair)
        pn,pj=Path(artifacts)/"dhf_progress_transverse.npz",Path(artifacts)/"dhf_progress_transverse.json"
    if not (pn.exists() and pj.exists()):
        return None
    try:
        meta=json.loads(pj.read_text(encoding="utf-8"))
        if str(meta.get("stage",tag))!=tag:
            log(f"{label}: transverse-potential checkpoint of stage {meta.get('stage')} not used for stage {tag}","WARN")
            return None
        ident=_dhf_transverse_checkpoint_identity(mf)
        bad=[k for k in ident if k!="coords" and meta.get(k)!=ident[k]]
        if not np.allclose(np.asarray(meta.get("coords",[]),float),np.asarray(ident["coords"],float),atol=1e-8,rtol=0.0):
            bad.append("coords")
        if bad:
            log(f"{label}: transverse-potential checkpoint ignored (differs in {', '.join(bad)})","WARN")
            return None
        with np.load(pn,allow_pickle=False) as z:
            VT0=np.asarray(z["VT"],complex); D0=np.asarray(z["D"],complex)
        n4=int(ident["n4"])
        if VT0.shape!=(n4,n4) or D0.shape!=(n4,n4) or not (np.all(np.isfinite(VT0)) and np.all(np.isfinite(D0))):
            log(f"{label}: transverse-potential checkpoint ignored (shape or non-finite values)","WARN")
            return None
        err=_dhf_electron_error(mf,D0)
        if not (np.isfinite(err) and err<=1e-6):
            log(f"{label}: transverse-potential checkpoint ignored (its density has electron error {err:.1e})","WARN")
            return None
        log(f"{label}: transverse (Gaunt{'+Breit' if mf.with_breit else ''}) potential and its density restored "
            "from the checkpoint of the interrupted run; the lagged loop continues from that density","SCF")
        return VT0,D0
    except Exception as exc:
        log(f"{label}: transverse-potential checkpoint unusable: {type(exc).__name__}: {exc}","WARN")
        return None


def _dhf_transverse_checkpoint_selftest(strict=True):
    """Restart of the lagged DCB stage: the checkpoint pair (V_T(D0), D0) comes back
    unchanged, a checkpoint of a different Hamiltonian (Gaunt only vs Gaunt + Breit) is
    refused, and the difference build that updates V_T is exact (linearity)."""
    from types import SimpleNamespace
    from pyscf import gto as _gto, scf as _scf
    mol=_gto.M(atom="H 0 0 0; F 0 0 0.92",basis="sto-3g",verbose=0)
    mf=_scf.DHF(mol); mf.with_gaunt=True; mf.with_breit=True; mf.direct_scf=False
    n=2*int(mol.nao_2c()); rng=np.random.default_rng(7)
    def herm():
        a=rng.standard_normal((n,n))+1j*rng.standard_normal((n,n)); return 0.5*(a+a.conj().T)
    D0=herm(); D1=D0+1e-2*herm()
    args=SimpleNamespace(dhf_checkpoint_restart=True)
    # a physical density (electron count checked on restore): the converged DHF one
    mf0=_scf.DHF(mol); mf0.verbose=0; mf0.kernel()
    Dphys=np.asarray(mf0.make_rdm1(),complex)
    with tempfile.TemporaryDirectory() as td:
        VTp=_dhf_transverse_veff(mf,Dphys)
        _dhf_transverse_checkpoint_save(mf,VTp,Dphys,td,args,"selftest [SSSS-final]")
        got=_dhf_transverse_checkpoint_restore(mf,td,args,"selftest restart [SSSS-final]")
        other_stage=_dhf_transverse_checkpoint_restore(mf,td,args,"selftest [SSSS-follow-1]") is None
        pair_ok=bool(got is not None and np.array_equal(got[0],VTp) and np.array_equal(got[1],Dphys))
        mf.with_breit=False
        refused=_dhf_transverse_checkpoint_restore(mf,td,args,"selftest [SSSS-final]") is None
        mf.with_breit=True
        off=SimpleNamespace(dhf_checkpoint_restart=False)
        disabled=_dhf_transverse_checkpoint_restore(mf,td,off,"selftest [SSSS-final]") is None
    # the outer loop updates V_T from density differences: linearity of the screened build
    fresh=_dhf_transverse_veff(mf,D1)
    incr=_dhf_transverse_veff(mf,D0)+_dhf_transverse_veff(mf,D1-D0)
    err=float(np.max(np.abs(incr-fresh))); scale=float(np.max(np.abs(fresh)))
    checks={"checkpoint_pair_restored":pair_ok,"other_stage_refused":bool(other_stage),
            "difference_build_exact":err<=1e-10*max(1.0,scale),
            "other_hamiltonian_refused":bool(refused),"restart_switch_respected":bool(disabled)}
    payload={"schema":"qtaim-dcb-transverse-checkpoint-selftest-v1","status":"PASS" if all(checks.values()) else "FAIL",
             "checks":checks,"max_abs_error":err,"max_abs_VT":scale}
    if strict and payload["status"]!="PASS":
        raise RuntimeError(f"transverse checkpoint self-test failed: {payload}")
    return payload


def _dhf_lagged_transverse_stage(mf, dm, label, tol, tgrad, max_cycle, args, runner, artifacts=None):
    """Final DCB (or DCG) stage with the transverse interaction updated in an outer loop.

    In PySCF the Gaunt + Breit-gauge part of the Fock matrix costs ~30x the Dirac-Coulomb
    part (measured: 51 s vs 1.7 s for a 48-function molecule; for a uranium compound a
    single build takes hours), while its contribution is of order alpha^2 relative to the
    Coulomb interaction.  The SCF equations F_DC(D) + V_T(D) are therefore solved as a
    sequence of Dirac-Coulomb SCF problems with a frozen transverse potential,
        F_DC(D_{k+1}) + V_T(D_k)  ->  self-consistent D_{k+1},   V_T recomputed at D_{k+1},
    until V_T stops changing.  The fixed point is exactly the DCB (DCG) SCF solution,
    and acceptance is checked with the full operator: the orbital gradient of
    F_DC(D) + V_T(D) at the final density must satisfy the stage threshold, and the full
    DCB energy must change by less than the energy threshold between two outer steps (the
    transverse energy at the first check).  Typically 2-4
    transverse builds replace one per SCF cycle.  This is a plain two-level (macro/micro)
    fixed-point iteration; it needs no assumption about the size of V_T, because the
    acceptance test above uses the complete operator.
    """
    base=mf.get_veff
    max_outer=max(1,int(getattr(args,"dhf_transverse_lag_max_outer",8)))
    t0=time.perf_counter()
    restored=_dhf_transverse_checkpoint_restore(mf,artifacts,args,label)
    if restored is not None:
        VT,dm=restored
    else:
        # A Dirac-Coulomb SSSS pre-convergence before this first build was tested and
        # removed: for AuH the first update still had max|dV_T| = 1.16e-2 and dE_T =
        # 1.7e-2 hartree (1.33e-2 and 2.0e-2 without it), because for heavy atoms the
        # transverse relaxation itself is large, and it cost 16 min of SSSS Fock builds.
        VT=_dhf_transverse_veff(mf,dm)
        log(f"{label}: transverse (Gaunt{'+Breit' if mf.with_breit else ''}) build 1 in {time.perf_counter()-t0:.1f}s; "
            "Dirac-Coulomb micro-iterations with the transverse potential lagged","SCF")
        _dhf_transverse_checkpoint_save(mf,VT,dm,artifacts,args,label)
    nT=1
    e_full_prev=float("nan")
    last=(mf,False,np.nan,dm,RuntimeError("no outer iteration"))
    # The frozen V_T enters the micro-SCF as part of the one-electron operator,
    # h' = h + V_T(D_k).  The micro-SCF then solves F = h' + G_DC(D) with the energy
    # functional E_k(D) = Tr(h'D) + 1/2 Tr(G_DC(D) D), whose derivative is that Fock
    # matrix, so its energy change is second order in the density change, as in any SCF.
    # Adding V_T to the two-electron potential instead (the earlier form) made PySCF
    # evaluate 1/2 Tr(V_T D): its derivative is h + G_DC + V_T/2, not the Fock matrix,
    # and the energy then changes to first order with the density noise of the SCF.
    # bicyclo[1.1.1]pentane (267 functions) sat at a density noise of ~1e-8 per cycle and
    # 12 micro-SCFs of 200 cycles failed at the same energy (band ~2.5e-9 hartree against
    # a 1e-10 threshold).  The dominant cause there was the screening error of the
    # incremental Fock build (-3e-10 hartree per build), which _DHFConvergenceMonitor and
    # the full rebuilds of _dhf_install_progress_monitor handle; this form removes the
    # first-order term that came on top of it.
    hcore0=np.asarray(mf.get_hcore())
    _had_hcore_attr="get_hcore" in getattr(mf,"__dict__",{})
    _hcore_attr=mf.__dict__.get("get_hcore") if _had_hcore_attr else None
    for outer in range(max_outer):
        VTk=VT
        hk=hcore0+np.asarray(VTk)
        def hcore_lagged(mol=None, *a, _hk=hk, **k):
            return _hk
        g_saved,b_saved=mf.with_gaunt,mf.with_breit
        mf.with_gaunt=False; mf.with_breit=False
        mf.get_hcore=hcore_lagged
        over={}
        if (outer>0 and bool(getattr(runner,"open_shell",False)) and bool(getattr(args,"dhf_open_shell_soscf",True))
                and getattr(mf,"mo_coeff",None) is not None and getattr(mf,"mo_occ",None) is not None):
            # Continue from the state converged in the previous outer step.  Restarting the
            # second-order rung from the original (instability-displaced) orbitals, or plain
            # aufbau DIIS, can drop an open shell into a near-degenerate configuration: the
            # O2 triplet restarted from the displaced orbitals at every outer step and never
            # met the full-operator gradient test.
            over={"soscf_first":True,"mo_start":(np.asarray(mf.mo_coeff).copy(),np.asarray(mf.mo_occ).copy())}
        # The micro-SCF is converged below the stage threshold so that the full-operator
        # test (same threshold) is not failed by the micro-convergence error alone.
        tg_micro=float(tgrad)*float(getattr(args,"dhf_transverse_lag_micro_grad_factor",0.5))
        lab_k=f"{label} (lagged transverse, outer {outer+1})"
        try:
            mf,ok,e,dm_new,err=runner(mf,dm,lab_k,tol,tg_micro,max_cycle,**over)
            if (not ok) and tg_micro<float(tgrad):
                # a hard (heavy-element) micro-SCF may stall just above the tighter target:
                # finish it at the stage threshold from where it stopped instead of failing
                log(f"{lab_k}: micro-SCF did not reach |g| <= {tg_micro:.1e}; continuing at the stage threshold","WARN")
                d0=dm_new if (dm_new is not None and np.all(np.isfinite(np.asarray(dm_new)))) else dm
                mf,ok,e,dm_new,err=runner(mf,d0,lab_k,tol,float(tgrad),max_cycle,**over)
        finally:
            if _had_hcore_attr:
                mf.get_hcore=_hcore_attr
            else:
                mf.__dict__.pop("get_hcore",None)
            mf.with_gaunt,mf.with_breit=g_saved,b_saved
        last=(mf,ok,e,dm_new,err)
        if not ok:
            return last
        t1=time.perf_counter()
        # V_T is linear in D: build it from the density change (integral screening on the
        # small dD makes later transverse builds much cheaper), exact up to the screening
        # threshold (bicyclo[1.1.1]pentane: full build 2906 s, incremental 73 s near convergence).
        if bool(getattr(args,"dhf_transverse_incremental",True)):
            VT=VTk+_dhf_transverse_veff(mf,np.asarray(dm_new)-np.asarray(dm))
        else:
            VT=_dhf_transverse_veff(mf,dm_new)
        _dhf_transverse_checkpoint_save(mf,VT,dm_new,artifacts,args,label)
        nT+=1
        dV=float(np.max(np.abs(VT-VTk)))
        dE=float(0.5*np.real(np.einsum("ij,ji->",VT-VTk,dm_new)))
        # full DCB operator at the final density: energy and orbital gradient
        g0,b0=mf.with_gaunt,mf.with_breit
        mf.with_gaunt=False; mf.with_breit=False
        try:
            v_dc=np.asarray(base(mf.mol,dm_new))
        finally:
            mf.with_gaunt,mf.with_breit=g0,b0
        vfull=v_dc+VT
        h1e=mf.get_hcore()
        e_full=float(np.real(mf.energy_tot(dm_new,h1e,vfull)))
        try:
            gnorm=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ,h1e+vfull)))
        except Exception:
            gnorm=float("nan")
        # Energy criterion: the change of the full DCB energy between two outer steps, as in
        # any SCF (|dE| <= conv_tol with |g| <= conv_tol_grad); at the first check, with no
        # previous full energy, the change of the transverse energy dE_T instead.  dE_T is
        # first order in the density change while the total energy is second order near
        # the solution: AuH after the third build had |g| = 1.2e-6 and a full-energy change
        # of 5e-11 hartree but dE_T = -2.3e-6, and the dE_T test alone cost one more outer
        # step (a transverse build of 40-60 min).
        dE_full=(e_full-e_full_prev) if np.isfinite(e_full_prev) else float("nan")
        e_test=abs(dE_full) if np.isfinite(dE_full) else abs(dE)
        log(f"{label}: transverse build {nT} in {time.perf_counter()-t1:.1f}s; max|dV_T|={dV:.2e} "
            f"dE_T={dE:.2e} Ha; full-DCB E={e_full:.12f} Ha"
            +(f" (change {dE_full:+.1e})" if np.isfinite(dE_full) else "")
            +f" |g|={gnorm:.2e} (threshold {float(tgrad):.1e})","SCF")
        e_full_prev=e_full
        dm=dm_new
        # When the micro-SCF itself was accepted at the numerical floor (its per-cycle
        # energy change could not fall below tol), the outer energy test uses the same
        # band; the full-operator gradient test is unchanged.
        e_lim=max(float(tol),1e-12)
        try:
            _rec=(getattr(mf,"_qtaim_scf_convergence_records",None) or [{}])[-1]
            if _rec.get("acceptance")=="NUMERICAL_FLOOR":
                e_lim=max(e_lim,float((_rec.get("floor") or {}).get("band_limit",1e-9)))
        except Exception:
            pass
        if np.isfinite(gnorm) and gnorm<=float(tgrad) and e_test<=e_lim:
            mf.e_tot=e_full
            # the full DCB mean field of the final density is known: later consumers
            # (Fock transport to MMF-X2C, cache) reuse it instead of another DCB build
            mf._qtaim_lag_final=(np.asarray(dm,complex).copy(),np.asarray(vfull,complex).copy())
            # its Coulomb and transverse parts at the same density, for the operator
            # activation audit (it then needs no Coulomb or Gaunt + Breit build of its own)
            mf._qtaim_lag_final_components=(np.asarray(dm,complex).copy(),np.asarray(v_dc,complex).copy(),
                                            np.asarray(VT,complex).copy())
            log(f"{label}: converged with the full transverse interaction: E={e_full:.12f} Ha after {nT} "
                f"transverse builds ({(time.perf_counter()-t0)/60:.1f} min)","OK")
            return mf,True,e_full,dm,None
    return mf,False,last[2],dm,RuntimeError(f"lagged transverse loop not converged after {max_outer} outer iterations")


def _dhf_checkpoint_restart_guess(mol, args, artifacts, mf_probe):
    """Density from the most recent DHF checkpoint in ``artifacts`` (interrupted run).

    Accepted only when the checkpoint molecule has the same nuclei, positions, charge,
    spin and 4c dimension, and the density has the right electron count; it is an
    initial guess, so the full staged ladder and the stability analysis still follow.
    """
    if not bool(getattr(args,"dhf_checkpoint_restart",True)):
        return None
    try:
        pj=Path(artifacts)/"dhf_progress_dm.json"; pn=Path(artifacts)/"dhf_progress_dm.npy"
        if pj.exists() and pn.exists():
            meta=json.loads(pj.read_text(encoding="utf-8"))
            same=(int(meta.get("natm",-1))==int(mol.natm) and int(meta.get("charge",-99))==int(mol.charge)
                  and int(meta.get("spin",-99))==int(mol.spin) and int(meta.get("n4",-1))==2*int(mol.nao_2c())
                  and list(meta.get("Z",[]))==[int(mol.atom_charge(i)) for i in range(mol.natm)]
                  and np.allclose(np.asarray(meta.get("coords",[]),float),np.asarray(mol.atom_coords()).ravel(),atol=1e-8))
            if same:
                dm=np.asarray(np.load(pn,allow_pickle=False),complex)
                if _dhf_electron_error(mf_probe,dm)<=1e-6:
                    log(f"4c DHF checkpoint restart: initial guess from the last Fock build of the interrupted run "
                        f"({meta.get('label')}, build {meta.get('build')}, level {meta.get('level')})","GUESS")
                    return dm
    except Exception as exc:
        log(f"4c DHF progress restart unavailable: {type(exc).__name__}: {exc}","WARN")
    try:
        from pyscf.scf import chkfile as _chk
        n4=2*int(mol.nao_2c())
        cands=sorted(Path(artifacts).glob("*.chk"),key=lambda p:p.stat().st_mtime,reverse=True)
        for path in cands:
            try:
                m0=_chk.load_mol(str(path))
                if (int(m0.natm)!=int(mol.natm) or int(m0.charge)!=int(mol.charge) or int(m0.spin)!=int(mol.spin)
                        or not np.allclose(m0.atom_coords(),mol.atom_coords(),atol=1e-8)
                        or [m0.atom_charge(i) for i in range(m0.natm)]!=[mol.atom_charge(i) for i in range(mol.natm)]):
                    continue
                d=_chk.load(str(path),"scf")
                if not d or "mo_coeff" not in d or "mo_occ" not in d:
                    continue
                C=np.asarray(d["mo_coeff"]); occ=np.asarray(d["mo_occ"])
                if C.shape!=(n4,n4):
                    continue
                dm=mf_probe.make_rdm1(C,occ)
                if _dhf_electron_error(mf_probe,dm)>1e-6:
                    continue
                log(f"4c DHF checkpoint restart: initial guess from {path.name} (E={float(d.get('e_tot',float('nan'))):.10f})","GUESS")
                return np.asarray(dm)
            except Exception:
                continue
    except Exception as exc:
        log(f"4c DHF checkpoint restart unavailable: {type(exc).__name__}: {exc}","WARN")
    return None


def _solve_staged_dhf(mol, args, artifacts: Path, dm4_guess):
    """Solve and validate the authoritative 4c reference.

    Closed-shell even-electron states use Kramers-restricted DHF (RDHF) by
    default. Open-shell targets use unrestricted DHF. In strict mode we do not
    silently replace a closed-shell Kramers reference by an unstable U-DHF state.
    """
    interaction=args.dhf_interaction
    if interaction not in {"coulomb","gaunt","breit"}:
        fail(f"Unknown DHF interelectronic interaction: {interaction}")

    _relativistic_backend_preflight(mol,args,artifacts)
    mf_probe, probe_solver, probe_kramers = _configure_4c_solver(mol,args,interaction)
    if str(interaction).lower() == "breit":
        log("4c production target: DIRAC-COULOMB-BREIT (DCB) [default; Gaunt + Breit gauge + SSSS] before any decoupling","STATE")
    else:
        log(f"4c sensitivity target: DIRAC-{str(interaction).upper()} [NOT production-complete]","WARN")
    log(f"4c reference solver selected: {probe_solver} (Kramers-restricted={probe_kramers})","STATE")
    log(f"PySCF zquatev available: {getattr(dhf_mod,'zquatev',None) is not None}","STATE")

    guess_bank=[("transferred",np.asarray(dm4_guess))]
    restart=_dhf_checkpoint_restart_guess(mol,args,artifacts,mf_probe)
    if restart is not None:
        # Latest SCF checkpoint of an interrupted run in this cache directory (PySCF
        # writes the orbitals after every cycle): the staged solution restarts close to
        # where the interrupted one stopped instead of from the ORCA orbitals.
        guess_bank.insert(0,("checkpoint-restart",restart))
    warm=getattr(args,"_qtaim_warm_dm4",None)
    if warm is not None:
        # Converged 4c DCB density of the same molecule and Hamiltonian, produced by an
        # earlier SCF-engine revision.  It is only an initial guess: the final DCB stage
        # is solved again to the full convergence criteria and the stability analysis
        # below is repeated, so nothing of the old state is trusted without re-validation.
        guess_bank.insert(0,("persistent-cache-warm",np.asarray(warm)))
    if mol.spin==0:
        guess_bank.append(("transferred-time-reversal",_symmetrize_dhf_time_reversal(mol,np.asarray(dm4_guess))))
    for tag,kind in ((f"{probe_solver}-1e","1e"),(f"{probe_solver}-atom","atom")):
        try:
            guess_bank.append((tag,mf_probe.get_init_guess(mol,kind)))
        except Exception as exc:
            log(f"Cannot build {tag} fallback guess: {type(exc).__name__}: {exc}","WARN")

    if bool(getattr(args,"_qtaim_dhf_given_guess_only",False)):
        # orientation check of an open shell: only the rotated guess is meaningful; the
        # generic fallbacks would just converge some other solution again
        guess_bank=[g for g in guess_bank if g[0]=="transferred"]
    attempts_log=[]
    for guess_label,guess0 in guess_bank:
        guess=np.asarray(guess0)
        expected=2*mol.nao_2c()
        if guess.shape!=(expected,expected):
            log(f"4c {guess_label}: invalid guess shape {guess.shape}, expected {(expected,expected)}; skipping","WARN")
            continue
        try:
            mf,solver_name,kramers=_configure_4c_solver(mol,args,interaction)
        except Exception as exc:
            fail(str(exc))
        mf.chkfile=str(artifacts/f"{solver_name.lower()}_{guess_label.replace('-','_')}.chk")
        _dhf_install_progress_monitor(mf,f"4c {solver_name} {guess_label}",artifacts,args)
        ne_err=_dhf_electron_error(mf,guess)
        tr_err=_dhf_time_reversal_residual(mol,guess)
        log(f"4c {solver_name} {guess_label}: initial electron error={ne_err:.3e}, TR defect={tr_err:.3e}","GUESS")
        if ne_err>1e-6:
            attempts_log.append({"solver":solver_name,"guess":guess_label,"stage":"preflight","ok":False,"error":f"electron error {ne_err:.3e}"})
            continue

        dm=guess
        # Enforce TR symmetry only on ordinary initial guesses. Do not enforce it
        # after a stability rotation because that can undo the orbital-Hessian move.
        enforce_tr = not guess_label.startswith("transferred")
        stages=[("LLLL",1e-2,1e-1,max(40,min(args.scf_max_cycle,80))),
                ("SSLL",1e-3,1e-1,max(50,min(args.scf_max_cycle,100))),
                ("SSSS-final",args.scf_tol,math.sqrt(args.scf_tol),args.scf_max_cycle)]
        if guess_label=="persistent-cache-warm":
            # The guess is already a DCB (SSSS + Gaunt + Breit) solution: the Coulomb-only
            # LLLL/SSLL stages would only move it away from the target.
            stages=stages[-1:]
        staged_ok=True
        for stage,tol,tgrad,max_cycle in stages:
            mf,ok,e,dm,err=_dhf_run_stage(
                mf,dm,f"4c {solver_name} {guess_label} [{stage}]",tol,tgrad,max_cycle,
                "SSSS" if stage=="SSSS-final" else stage,args,artifacts,kramers,enforce_tr)
            _crec=(getattr(mf,"_qtaim_scf_convergence_records",None) or [None])[-1]
            attempts_log.append({"solver":solver_name,"guess":guess_label,"stage":stage,"ok":ok,
                                 "energy":float(e) if np.isscalar(e) and np.isfinite(e) else None,
                                 "error":str(err) if err else None,
                                 "convergence":_crec})
            if not ok:
                staged_ok=False
                break
        if not staged_ok:
            # A final stage that ran its cycles out at a fixed energy has stagnated, not
            # diverged.  When a second initial guess stagnates at the same state, the
            # remaining guesses lead there too: stop and report instead of repeating the
            # final stage for every guess (bicyclo[1.1.1]pentane: six guesses, 12 micro-SCFs
            # of 200 cycles, 6.7 h, all at E = -194.0329853 +/- 2e-9 hartree).
            try:
                if (attempts_log and attempts_log[-1]["stage"]=="SSSS-final" and isinstance(_crec,dict)
                        and int(_crec.get("cycles",0))>=20 and _crec.get("energy_band_last20") is not None
                        and float(_crec["energy_band_last20"])<=1e-7):
                    e_st=float((_crec.get("last") or {}).get("E",np.nan))
                    prev=[a for a in attempts_log[:-1] if a.get("stagnated_energy") is not None]
                    attempts_log[-1]["stagnated_energy"]=e_st
                    same=[a for a in prev if abs(float(a["stagnated_energy"])-e_st)<=1e-6]
                    if same:
                        write_json(artifacts/'dhf_convergence_attempts.json',{"attempts":attempts_log})
                        fail(f"4c final SCF stage stagnated at the same state for two initial guesses "
                             f"({same[0]['guess']} and {guess_label}; E={e_st:.10f} Ha, energy band over the last "
                             f"20 cycles {float(_crec['energy_band_last20']):.1e} Ha, |g| {_crec.get('gradient_min_last20'):.2e}"
                             f"..{_crec.get('gradient_max_last20'):.2e} against {math.sqrt(args.scf_tol):.1e}); "
                             "other initial guesses lead to the same state. See dhf_convergence_attempts.json.")
            except RuntimeError:
                raise
            except Exception as _st_exc:
                log(f"4c stagnation bookkeeping skipped: {type(_st_exc).__name__}: {_st_exc}","WARN")
            continue

        # ---------------------------------------------------------------------------
        # Electronic (no-pair) stability of the converged reference.
        #
        # * RDHF (closed shell): the Kramers-restricted solution is accepted on
        #   convergence + Kramers symmetry; the stability analysis is optional forensic
        #   data (--qtaim-rdhf-forensic-stability) and never mutates the RDHF state.
        # * Kramers-unrestricted DHF (open shell): the lowest eigenvalue of the orbital
        #   Hessian restricted to occupied -> positive-energy virtual rotations must be
        #   non-negative.  Rotations into the negative-energy branch are excluded (no-pair
        #   minimax principle, see _dhf_no_pair_stability).  A genuine electronic
        #   instability is followed: the occupied spinors are rotated along the unstable
        #   mode and the final SCF stage is re-converged, at most
        #   --dhf-stability-follow-rounds times.
        # ---------------------------------------------------------------------------
        stable_unrestricted = None
        stability_error = None
        forensic_stability = bool(getattr(args,"qtaim_rdhf_forensic_stability",False))
        stability_records = []
        if kramers and not forensic_stability:
            stable_unrestricted = True
            stability_error = "DEFERRED_FORENSIC_RDHF_STABILITY"
            log("4c RDHF electronic stability analysis: DEFERRED (use --qtaim-rdhf-forensic-stability for forensic mode)","INFO")
        elif kramers or bool(getattr(args,"dhf_open_shell_stability",True)):
            threshold = float(getattr(args,"dhf_no_pair_stability_threshold",-1.0e-5))
            max_follow = 0 if kramers else int(getattr(args,"dhf_stability_follow_rounds",3))
            from pyscf.scf import stability as _pyscf_stability
            for rnd in range(max_follow+1):
                try:
                    st = _dhf_no_pair_stability(mf,args,nroots=int(getattr(args,"dhf_no_pair_stability_roots",2)))
                except Exception as exc:
                    stability_error = f"{type(exc).__name__}: {exc}"
                    log(f"4c {solver_name} no-pair stability analysis failed: {stability_error}","WARN")
                    stable_unrestricted = False
                    break
                lam = st["lowest_eigenvalue"]
                stable_unrestricted = bool(lam >= threshold)
                # A previous following round that lowered the energy by less than
                # --dhf-stability-energy-tol shows that the remaining negative curvature is
                # a numerically flat direction (e.g. a near-degenerate open shell): the
                # density no longer changes at the precision of the analysis.
                if (not stable_unrestricted and stability_records
                        and abs(float(stability_records[-1].get("energy_lowering_after_follow", np.inf)))
                        < float(getattr(args, "dhf_stability_energy_tol", 1e-6))
                        and lam > -1.0e-3):
                    stable_unrestricted = True
                    log(f"4c {solver_name} electronic stability: residual eigenvalue {lam:.3e} along a flat direction "
                        f"(last following lowered E by {stability_records[-1]['energy_lowering_after_follow']:.2e} Ha); accepted","STATE")
                stability_records.append({"round":rnd,"energy_ha":float(mf.e_tot),"lowest_eigenvalue":lam,
                                          "eigenvalues":st["eigenvalues"],"electronic_parameters":st["electronic_parameters"],
                                          "all_parameters":st["all_parameters"],"wall_seconds":st["wall_seconds"],
                                          "stable":stable_unrestricted})
                log(f"4c {solver_name} electronic (no-pair) stability: lowest Hessian eigenvalue={lam:.3e} "
                    f"threshold={threshold:.1e} stable={stable_unrestricted} "
                    f"parameters={st['electronic_parameters']}/{st['all_parameters']} kernel={st['hessian_kernel']} wall={st['wall_seconds']:.1f}s",
                    "CHECK" if stable_unrestricted else "WARN")
                if stable_unrestricted or kramers or rnd==max_follow:
                    break
                # Follow the electronic instability (open shell only).
                e_before = float(mf.e_tot)
                saved_state = (np.array(mf.mo_coeff, copy=True), np.array(mf.mo_energy, copy=True),
                               np.array(mf.mo_occ, copy=True), float(mf.e_tot))
                mo_rot = _pyscf_stability._rotate_mo(mf.mo_coeff, mf.mo_occ, st["rotation"])
                dm_rot = np.asarray(mf.make_rdm1(mo_rot, mf.mo_occ), complex)
                mf,ok,e,dm,err = _dhf_run_stage(
                    mf,dm_rot,f"4c {solver_name} {guess_label} [SSSS-follow-{rnd+1}]",
                    args.scf_tol,math.sqrt(args.scf_tol),args.scf_max_cycle,"SSSS",args,artifacts,False,False,
                    soscf_first=True,mo_start=(mo_rot,np.array(mf.mo_occ,copy=True)))
                if not ok:
                    # Restore the last converged stationary state.
                    mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.e_tot = saved_state
                    mf.converged = True
                    if lam > -1.0e-3:
                        # The SCF cannot be re-converged along a shallow negative-curvature
                        # direction: the energy surface is flat there (near-degenerate open
                        # shell); the stationary state is kept and the residual curvature is
                        # recorded.
                        stable_unrestricted = True
                        stability_error = f"SHALLOW_DIRECTION_NOT_FOLLOWABLE: lambda={lam:.3e}"
                        stability_records[-1]["accepted_as_flat_direction"] = True
                        log(f"4c {solver_name} electronic stability: residual eigenvalue {lam:.3e} along a flat, "
                            f"non-followable direction; the converged stationary state (E={float(mf.e_tot):.10f}) is kept","WARN")
                        break
                    stability_error = f"instability following did not reconverge: {err}"
                    stable_unrestricted = False
                    break
                log(f"4c {solver_name} instability following round {rnd+1}: E {e_before:.10f} -> {float(mf.e_tot):.10f} Ha","STATE")
                stability_records[-1]["energy_lowering_after_follow"] = float(mf.e_tot) - e_before
            write_json(artifacts/f"{solver_name.lower()}_{guess_label.replace('-','_')}_no_pair_stability.json",
                       {"schema":"qtaim-dhf-no-pair-stability-v1","kramers_restricted":bool(kramers),
                        "threshold":threshold,"rounds":stability_records,"stable":bool(stable_unrestricted),
                        "method":"Davidson on the DHF orbital Hessian restricted to occupied -> positive-energy virtual rotations",
                        "excluded":"rotations into the negative-energy (positronic) branch (no-pair minimax principle)"})
        else:
            stable_unrestricted = True
            stability_error = "DISABLED_BY_USER"
            log("4c open-shell electronic stability analysis disabled by --no-dhf-open-shell-stability","WARN")

        # Production acceptance is method-dependent.
        # RDHF: converged SCF + electron count + Hermiticity + exact Kramers symmetry.
        # Kramers-unrestricted DHF: additionally a non-negative electronic Hessian.
        if not kramers and not bool(stable_unrestricted):
            fail(f"4c open-shell DHF solution is electronically unstable after instability following: "
                 f"{stability_error or (stability_records[-1] if stability_records else 'no stability record')}")

        dm_final=np.asarray(mf.make_rdm1(),complex)
        err_final=_dhf_electron_error(mf,dm_final)
        herm_final=np.linalg.norm(dm_final-dm_final.conj().T)/max(1.0,np.linalg.norm(dm_final))
        tr_final=_dhf_time_reversal_residual(mol,dm_final)
        if err_final>1e-8:
            fail(f"Final 4c {solver_name} density electron-number defect={err_final:.3e}")
        if herm_final>1e-9:
            fail(f"Final 4c {solver_name} density Hermiticity defect={herm_final:.3e}")
        if kramers and tr_final>1e-7:
            fail(f"Final RDHF density violates time-reversal symmetry: defect={tr_final:.3e}")

        # Bind the exact final converged density to a reusable DCB Fock. The previous
        # release defined the transport attributes but never populated them, so MMF-X2C
        # always performed a duplicate get_fock evaluation.
        try:
            _lag=getattr(mf,"_qtaim_lag_final",None)
            if (_lag is not None and np.shape(_lag[0])==np.shape(dm_final)
                    and float(np.max(np.abs(np.asarray(_lag[0])-dm_final)))<1e-12):
                _final_fock=np.asarray(mf.get_hcore(),complex)+np.asarray(_lag[1],complex)
                log("4c final DCB Fock: reusing the full DCB mean field of the lagged-transverse "
                    "acceptance check (no further Gaunt/Breit build)","CACHE")
            else:
                _final_fock=np.asarray(mf.get_fock(dm=dm_final),complex)
            mf._qtaim_converged_fock=_final_fock
            mf._qtaim_converged_fock_dm_hash=_qtaim_array_sha256(dm_final)
            mf._qtaim_converged_fock_stage="SSSS"
            mf._qtaim_converged_h1e=np.asarray(mf.get_hcore(),complex)
            mf._qtaim_converged_vhf=np.asarray(
                _final_fock-mf._qtaim_converged_h1e,complex
            )
            log(
                "4c final DCB Fock transport cache: "
                f"captured=True hash={mf._qtaim_converged_fock_dm_hash[:16]} "
                f"shape={list(_final_fock.shape)}",
                "CACHE",
            )
        except Exception as _fock_capture_exc:
            mf._qtaim_converged_fock=None
            mf._qtaim_converged_fock_dm_hash=None
            mf._qtaim_converged_h1e=None
            mf._qtaim_converged_vhf=None
            mf._qtaim_converged_fock_stage=None
            log(
                "4c final DCB Fock transport cache capture failed; "
                f"MMF-X2C will recompute from final density: "
                f"{type(_fock_capture_exc).__name__}: {_fock_capture_exc}",
                "WARN",
            )

        np.save(artifacts/'dhf_dm.npy',dm_final)
        # Persist the exact converged SCF ingredients needed by MMF-X2C. This is
        # an acceleration artifact, not a new physical source of the Fock.
        _cf=getattr(mf,'_qtaim_converged_fock',None)
        _ch=getattr(mf,'_qtaim_converged_h1e',None)
        _cv=getattr(mf,'_qtaim_converged_vhf',None)
        if _cf is not None and _ch is not None and _cv is not None:
            np.save(artifacts/'dcb_converged_fock_4c.npy',np.asarray(_cf,complex))
            np.save(artifacts/'dcb_converged_h1e_4c.npy',np.asarray(_ch,complex))
            np.save(artifacts/'dcb_converged_vhf_4c.npy',np.asarray(_cv,complex))
            write_json(artifacts/'dcb_converged_fock_manifest.json',{
                'schema':'qtaim-dcb-converged-fock-cache-v1',
                'script_version':SCRIPT_VERSION,'release_revision':RELEASE_REVISION,
                'dhf_interaction':str(interaction),
                'density_hash':_qtaim_array_sha256(dm_final),
                'fock_shape':list(np.asarray(_cf).shape),
                'fock_hash':_qtaim_array_sha256(_cf),
                'h1e_hash':_qtaim_array_sha256(_ch),
                'vhf_hash':_qtaim_array_sha256(_cv),
                'stage':str(getattr(mf,'_qtaim_converged_fock_stage','SSSS')),
            })
        np.save(artifacts/'dhf_mo_coeff.npy',mf.mo_coeff)
        np.save(artifacts/'dhf_mo_energy.npy',mf.mo_energy)
        np.save(artifacts/'dhf_mo_occ.npy',mf.mo_occ)
        write_json(artifacts/'dhf_reference.json',{"solver":solver_name,"kramers_restricted":kramers,"interaction":interaction,"energy_ha":float(mf.e_tot),"electron_number_error":float(err_final),"hermiticity_error":float(herm_final),"time_reversal_defect":float(tr_final)})
        write_json(artifacts/'dhf_convergence_attempts.json',{"attempts":attempts_log,"selected_solver":solver_name})
        mf._qtaim_from_persistent_cache = False
        log(f"4c {solver_name} production convergence PASS using guess='{guess_label}', E={mf.e_tot:.12f} Ha; constrained-Kramers acceptance={kramers}","OK")
        return mf

    write_json(artifacts/'dhf_convergence_attempts.json',{"attempts":attempts_log})
    summary='; '.join(f"{x.get('solver','?')}:{x['guess']}:{x['stage']}={'PASS' if x['ok'] else 'FAIL'}" for x in attempts_log)
    fail(f"4c reference failed final acceptance. No converged + stable 4c state was found. Attempt summary: {summary or 'no valid attempts'}")
