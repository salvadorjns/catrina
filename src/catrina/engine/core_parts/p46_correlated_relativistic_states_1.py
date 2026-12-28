# CATRINA engine, part p46_correlated_relativistic_states_1: CORRELATED RELATIVISTIC STATES (no-pair 4c DCB reference) | 1
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 70130-71007 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# ---------------------------------------------------------------------------
# CORRELATED RELATIVISTIC STATES (no-pair 4c DCB reference)
# ---------------------------------------------------------------------------
def _wavefunction_folder_for_state(mol, dhf, rep_s, field, args, state):
    """WFX/Molden/NPZ of an analysed state (natural spinors with their occupations) in
    <molecule>_wavefunction/<state>/, the same files and pointwise density check as for the DHF state."""
    if not bool(getattr(args,"wavefunction_export",True)):
        return
    base=Path(str(getattr(args,"input","") or "molecule")).stem
    wdir=Path(args.wavefunction_dir).expanduser().resolve() if getattr(args,"wavefunction_dir",None) \
        else Path(args.input).resolve().parent/f"{base}_wavefunction"
    try:
        _qtaim_export_wavefunction(mol,None,rep_s,field,args,wdir/state)
    except Exception as exc:
        log(f"Wavefunction export of state {state} failed (results unaffected): {type(exc).__name__}: {exc}","WARN")


def _run_native_scf_states(mol, dhf, rep, args, artifacts, run_qtaim_state):
    """States of CATRINA's own SCF programs (catrina.electronic_state: RHF ... GKS with NR, sfX2C-1e or X2C-1e,
    4c DHF/DKS) computed in the basis and with the nuclear model of the run, converted to the common 4c layout
    (picture change for X2C), certified and analysed by the same property/QTAIM code as the DHF state."""
    import dataclasses
    from catrina import electronic_state as _es
    specs=[x.strip() for x in str(getattr(args,"scf_states","") or "").split(",") if x.strip()]
    if not specs:
        return None
    xmol=rep.xmol
    if int(xmol.nao_nr())!=int(rep.nao_u):
        fail("--scf-states: the analysed representation is not in the scalar basis of the molecule")
    S4=np.asarray(rep.overlap4,complex)
    S4ref=_es.overlap4(xmol)
    if S4.shape!=S4ref.shape or float(np.abs(S4-S4ref).max())>1e-8*max(1.0,float(np.abs(S4).max())):
        fail("--scf-states: 4c metric of the run differs from the RKB metric of the common layout")
    summary={"schema":"catrina-native-scf-states-v1","reference":{"method":"4c DHF ("+str(getattr(args,"dhf_interaction","breit")).upper()+")",
             "e_tot":float(getattr(dhf,"e_tot",float("nan")))},"states":[]}
    saved={k:getattr(args,k,None) for k in ("_qtaim_scalar_occupied_factor","_qtaim_scalar_occupied_factor_meta",
                                            "_qtaim_pair_density","_qtaim_pair_density_identity","_qtaim_density_provenance",
                                            "qtaim_property_occupied_mo_kernel")}
    try:
        for spec in specs:
            try:
                sp=_es.parse_state_spec(spec)
                _es.check(sp["method"],sp["hamiltonian"],"qtaim")
            except ValueError as exc:
                fail(f"--scf-states {spec}: {exc}")
            log(f"CATRINA SCF state {spec}: solving","SCF")
            st=_es.run_state(xmol,sp,log=(lambda m_:log(m_,"SCF")) if getattr(args,"verbose_scf",False) else None)
            if not st.converged:
                fail(f"--scf-states {spec}: SCF did not converge")
            cert=st.provenance["certificate"]
            if cert["electron_error_4c"]>float(args.charge_tol):
                fail(f"--scf-states {spec}: density has {cert['electrons_4c']:.10f} electrons")
            name="scf_"+st.label
            h5=Path(artifacts)/f"{name}_electronic_state.h5"
            st.save(h5)
            log(f"CATRINA SCF state {spec}: E = {st.e_tot:.10f} Eh; electrons(4c) = {cert['electrons_4c']:.12f}; "
                f"picture change: {st.provenance['picture_change']}","OK")
            summary["states"].append({"state":name,"spec":sp,"e_tot":st.e_tot,"converged":st.converged,
                                      "energies":st.energies,"certificate":cert,"file":h5.name,
                                      "picture_change":st.provenance["picture_change"]})
            if args.qtaim_state not in {"x2c","both"}:
                continue
            pdiag=dict(rep.projection_diagnostics or {}); pdiag.update({"state_kind":"CATRINA_SCF","spec":spec,
                  "embedding":"identity: the state is its own 4c density in the common layout (no projection on the "
                              "positive-energy space of the DHF state)"})
            # the state is given directly in the 4c layout: embedding U = 1, '2c' picture = 4c picture
            rep_s=dataclasses.replace(rep,dm4=st.dm4,dm2=st.dm4,U=np.eye(S4.shape[0],dtype=complex),overlap2=S4,
                                      electron_error_4c=cert["electron_error_4c"],projection_diagnostics=pdiag,
                                      idempotency_error_4c=float(np.linalg.norm(st.dm4@S4@st.dm4-st.dm4)/max(1.0,np.linalg.norm(st.dm4))))
            args._qtaim_scalar_occupied_factor=None; args._qtaim_scalar_occupied_factor_meta=None
            args._qtaim_pair_density=None; args._qtaim_pair_density_identity=None
            args.qtaim_property_occupied_mo_kernel=False
            field=PhysicalDensity4C(rep_s,args)
            args._qtaim_density_provenance=_qtaim_x2c_density_provenance_audit(field,rep_s,mol,args,None)
            _atomic_write_json(Path(artifacts)/f"{name}_density_contract.json",args._qtaim_density_provenance)
            np.savez_compressed(Path(artifacts)/f"{name}_state_density.npz",dm4=st.dm4,dm2c=rep_s.dm2,U=rep_s.U)
            run_qtaim_state(name,field,rep_s.dm4,rep_s)
    finally:
        for k,v in saved.items():
            setattr(args,k,v)
    _atomic_write_json(Path(artifacts)/"catrina_scf_states.json",summary)
    return summary


def _run_amf_hamiltonian_comparison(mol, dhf, rep, args, artifacts, run_qtaim_state):
    """Two-component Hamiltonians with atomic mean-field two-electron corrections (X2C-1e, X2C-1e+AMFI, X2CAMF,
    amfX2C, eamfX2C; catrina.engine.amfx2c) compared with the converged 4c DHF state: total energies,
    occupied spinor energies and the picture-changed density; optionally each density analysed by QTAIM."""
    import dataclasses
    from catrina.engine import amfx2c as _amf
    req=[x.strip().lower() for x in str(getattr(args,"x2c_amf_comparison","none") or "none").split(",") if x.strip()]
    if not req or req==["none"]:
        return None
    allh=["x2c1e","amfi","x2camf","amfx2c","eamfx2c"]
    hams=allh if "all" in req else req
    for h in hams:
        if h not in allh:
            fail(f"--x2c-amf-comparison: unknown Hamiltonian '{h}' (choose from {', '.join(allh)}, all)")
    inter=str(getattr(args,"dhf_interaction","breit")).lower()
    log(f"Two-component Hamiltonian comparison with the 4c DHF ({inter.upper()}) state: {', '.join(hams)}","X2C")
    rep_out,states=_amf.compare_with_4c(mol,dhf,tuple(hams),inter,log=lambda m:log(m,"X2C"))
    _atomic_write_json(Path(artifacts)/"two_component_hamiltonian_comparison.json",
                       {"schema":"catrina-2c-hamiltonian-comparison-v1","reference":"4c DHF","interaction":inter,
                        "results":rep_out,
                        "references":["Knecht, Repisky, Jensen & Saue, J. Chem. Phys. 157, 114106 (2022)",
                                      "Liu & Cheng, J. Chem. Phys. 148, 144108 (2018)",
                                      "Hess, Marian, Wahlgren & Gropen, Chem. Phys. Lett. 251, 365 (1996)"]})
    if not bool(getattr(args,"x2c_amf_qtaim",False)):
        return rep_out
    T2=_sph_T2(mol); T4=scipy.linalg.block_diag(T2,T2)
    S4=np.asarray(rep.overlap4,complex); S2=np.asarray(rep.overlap2,complex)
    saved={k:getattr(args,k,None) for k in ("_qtaim_scalar_occupied_factor","_qtaim_scalar_occupied_factor_meta",
                                            "_qtaim_pair_density","_qtaim_pair_density_identity","_qtaim_density_provenance")}
    try:
        for h in hams:
            st=states[h]
            Uso=T4@np.asarray(st["U"],complex)@T2.conj().T
            dso=T2@np.asarray(st["d2"],complex)@T2.conj().T
            D4=Uso@dso@Uso.conj().T; D4=0.5*(D4+D4.conj().T)
            nel=int(mol.nelectron)
            ne4=float(np.real(np.trace(D4@S4)))
            if abs(ne4-nel)>float(args.charge_tol):
                fail(f"{h}: picture-changed density has {ne4:.10f} electrons")
            pdiag=dict(rep.projection_diagnostics or {}); pdiag.update({"state_kind":"SLATER_DETERMINANT_2C","hamiltonian":h})
            rep_h=dataclasses.replace(rep,U=Uso,dm2=dso,dm4=D4,electron_error_4c=abs(ne4-nel),projection_diagnostics=pdiag,
                                      idempotency_error_4c=float(np.linalg.norm(D4@S4@D4-D4)/max(1.0,np.linalg.norm(D4))))
            args._qtaim_scalar_occupied_factor=None; args._qtaim_scalar_occupied_factor_meta=None
            args._qtaim_pair_density=None; args._qtaim_pair_density_identity=None
            field=PhysicalDensity4C(rep_h,args)
            prov=_qtaim_x2c_density_provenance_audit(field,rep_h,mol,args,None)
            _atomic_write_json(Path(artifacts)/f"x2c_{h}_density_contract.json",prov)
            np.savez_compressed(Path(artifacts)/f"x2c_{h}_state_density.npz",dm4=D4,dm2c=dso,U=Uso)
            run_qtaim_state(f"x2c_{h}",field,rep_h.dm4,rep_h)
            _wavefunction_folder_for_state(mol,dhf,rep_h,field,args,f"x2c_{h}")
    finally:
        for k,v in saved.items():
            setattr(args,k,v)
    return rep_out


def _post_hf_methods(args):
    """Parse --post-hf: 'none' or a comma list of correlated methods (order kept, duplicates removed)."""
    from catrina.engine import correlated as _corr
    raw=str(getattr(args,"post_hf","none") or "none").lower().replace(" ","")
    if raw in {"","none"}:
        return []
    out=[]
    for m in raw.split(","):
        if not m or m=="none":
            continue
        if m not in _corr.METHODS:
            fail(f"Unknown --post-hf method '{m}'; choose from none, {', '.join(_corr.METHODS)}")
        if m not in out:
            out.append(m)
    return out


def _default_cas(nel, nspinors, n_open):
    """Automatic active space when --post-hf-cas is not given: the open Kramers pairs (n_open unpaired electrons in
    n_open pairs), one doubly occupied pair below and one empty pair above (closed shell: CAS(2,4), the HOMO/LUMO
    Kramers pairs; doublet: CAS(3,6)).  Kept inside the available electrons and spinors."""
    n_open=max(0,int(n_open))
    ne=n_open+2
    no=2*n_open+4
    ne=min(ne,nel)
    no=min(no,int(nspinors))
    if no<ne:
        no=ne
    return ne,no


def _parse_cas(args, nel, required, nspinors=None, n_open=0):
    txt=str(getattr(args,"post_hf_cas","") or "").strip()
    if not txt:
        if required:
            ne,no=_default_cas(nel,nspinors if nspinors is not None else 2*nel+4,n_open)
            args.post_hf_cas=f"{ne},{no}"
            args._post_hf_cas_auto=True
            log(f"--post-hf-cas not given: automatic active space CAS({ne},{no}) ({n_open} unpaired electron(s) in "
                f"their Kramers pairs, plus the pair below and the pair above the Fermi level); give "
                f"--post-hf-cas electrons,spinors to choose another","CORRELATION")
            return ne,no
        return None
    try:
        ne,no=(int(x) for x in txt.split(","))
    except Exception:
        fail(f"--post-hf-cas must be 'electrons,spinors', got '{txt}'")
    if ne<1 or ne>nel or no<ne:
        fail(f"--post-hf-cas {ne},{no} is not a valid active space for {nel} electrons")
    return ne,no


def _post_hf_preflight(args, mol):
    """Check the requested correlated methods as soon as the molecule is known (before SCF and QTAIM), so that a
    request that cannot run is reported in seconds instead of after hours: unknown methods, the active space
    (chosen automatically when --post-hf-cas is absent), block2 for DMRG, the CI dimension against
    --post-hf-max-determinants and the integral memory.  Methods that cannot run are removed with a warning and
    listed in the logs (args._post_hf_skipped); --post-hf-strict stops the run instead."""
    methods=_post_hf_methods(args)
    if not methods:
        return
    from catrina.engine import correlated as _corr, gasci as _gas
    nel=int(mol.nelectron); npos=int(mol.nao_2c())
    nfrz=int(getattr(args,"post_hf_frozen",0) or 0)
    if nfrz<0 or nfrz>=nel:
        fail(f"--post-hf-frozen {nfrz} must lie between 0 and {nel-1} spinors")
    n_open=abs(int(mol.spin))
    need_cas=any(m in ("casci","casscf","mrcisd","dmrg") for m in methods)
    cas=_parse_cas(args,nel-nfrz,need_cas,nspinors=npos-nfrz,n_open=n_open)
    if cas is not None and (nel-nfrz-cas[0])+cas[1]>npos-nfrz:
        fail(f"--post-hf-cas {cas[0]},{cas[1]} needs more spinors than the {npos-nfrz} correlated positive-energy spinors")
    max_det=int(getattr(args,"post_hf_max_determinants",2_000_000))
    route=str(getattr(args,"post_hf_reference","nopair4c"))
    cut=float(getattr(args,"post_hf_virtual_cutoff",0.0) or 0.0)
    mem_cap=float(getattr(args,"post_hf_max_memory_mb",0.0) or 0.0) or 0.70*_qtaim_virtual_memory().available/2**20
    nmo=npos-nfrz
    skipped={}
    for m in methods:
        why=None
        try:
            if m=="dmrg":
                from catrina.engine import dmrg4c
                if not dmrg4c.available():
                    why="block2 is not installed (pip install block2)"
            if why is None and m in ("fci","cis","cisd_ci","casci","mrcisd","casscf"):
                mm="casci" if m=="casscf" else m
                ninact,spaces=_corr.gas_spaces(mm,nel-nfrz,nmo,cas)
                nci=sum(sp[0] for sp in spaces)
                ndet=_gas.count_gas_determinants(nci,nel-nfrz-ninact,spaces)
                if ndet>max_det:
                    why=(f"{ndet:.3g} determinants exceed --post-hf-max-determinants {max_det}"
                         +("" if cut>0 else " (all virtual spinors kept; --post-hf-virtual-cutoff reduces it)"))
            if why is None and cut<=0.0:
                need=_corr.eri_memory_mb(mol,npos,route)
                if m not in ("dmrg","casci","casscf"):
                    need+=2.0*16.0*npos**4/2**20
                if need>mem_cap:
                    why=(f"about {need:.0f} MB of integrals and density matrices but {mem_cap:.0f} MB are allowed "
                         "(--post-hf-frozen, --post-hf-virtual-cutoff or --post-hf-max-memory-mb)")
        except (ValueError,RuntimeError) as exc:
            why=str(exc)
        if why:
            skipped[m]=why
    if not skipped:
        log(f"Correlated methods preflight PASS: {','.join(methods)} ({nel} electrons, {npos} positive-energy spinors"
            +(f", CAS({cas[0]},{cas[1]})" if cas else "")+")","CORRELATION")
        return
    txt="; ".join(f"{k}: {v}" for k,v in skipped.items())
    if bool(getattr(args,"post_hf_strict",False)):
        fail(f"Correlated methods that cannot run (--post-hf-strict): {txt}")
    keep=[m for m in methods if m not in skipped]
    args.post_hf=",".join(keep) if keep else "none"
    args._post_hf_skipped=skipped
    log(f"Correlated methods preflight: skipped {', '.join(skipped)} before the SCF ({txt}); running "
        f"{args.post_hf}. --post-hf-strict stops the run instead","WARN")


def _correlated_hamiltonian(mol, dhf, C_sp, nel, route, interaction, c, log_tag="CORRELATION", e_det_ref=None):
    """No-pair spinor Hamiltonian of the correlation step and its certificates.

    interaction 'scf' (default): the one-electron Dirac operator and the two-electron interaction of the SCF
    (Coulomb, Gaunt or Breit) over all four components: E_ref equals E_DHF and F equals the DCB Fock operator.
    interaction 'coulomb': Coulomb fluctuation potential with the Breit/Gaunt mean field kept in the one-body
    part (h = F_DCB - G_C[ref]), the partition of RELCCSD (Visscher, Lee & Dyall 1996).
    route 'mmf2c': large-component Coulomb integrals with h = F_DCB - G_LL[ref] (Sikkema et al. 2009)."""
    from catrina.engine import correlated as _corr
    h4=np.asarray(dhf_mod.get_hcore(mol),complex)
    o=slice(0,nel)
    dm_occ=C_sp[:,o]@C_sp[:,o].conj().T
    scf_inter=str(getattr(dhf,"_catrina_interaction",None) or "breit").lower()
    vj,vk=dhf_mod.get_jk_coulomb(mol,dm_occ,hermi=1,coulomb_allow="SSSS")
    vC=np.asarray(vj)-np.asarray(vk)
    vB=np.zeros_like(vC)
    if scf_inter in ("gaunt","breit"):
        gj,gk=dhf_mod._call_veff_gaunt_breit(mol,dm_occ,hermi=1,with_breit=(scf_inter=="breit"))
        vB=np.asarray(gj)-np.asarray(gk)
    F_mo=C_sp.conj().T@(h4+vC+vB)@C_sp
    t0=time.perf_counter()
    if route=="mmf2c":
        eri=_corr.mmf2c_eri(mol,C_sp)
        Gm=np.einsum("pqii->pq",eri[:,:,o,o])-np.einsum("piiq->pq",eri[:,o,o,:])
        h=F_mo-Gm; cert_ref=None
    elif interaction=="coulomb":
        eri=_corr.dcb_eri(mol,C_sp,c,"coulomb")
        Gm=np.einsum("pqii->pq",eri[:,:,o,o])-np.einsum("piiq->pq",eri[:,o,o,:])
        h=F_mo-Gm; cert_ref=C_sp.conj().T@vC@C_sp
    else:
        eri=_corr.dcb_eri(mol,C_sp,c,scf_inter)
        Gm=np.einsum("pqii->pq",eri[:,:,o,o])-np.einsum("piiq->pq",eri[:,o,o,:])
        h=C_sp.conj().T@h4@C_sp; cert_ref=C_sp.conj().T@(vC+vB)@C_sp
    cert=float(np.max(np.abs(Gm-cert_ref))) if cert_ref is not None else 0.0
    cert_tol=1e-8 if _corr.ERI_MODE!="cd" or route=="mmf2c" else max(1e-8,100.0*float(_corr.CD_TAU))
    if _corr.ERI_MODE=="cd" and route!="mmf2c" and _corr.LAST_CD_INFO:
        log(f"Correlation integrals by pivoted Cholesky (4c spinor pair space): {_corr.LAST_CD_INFO['n_vectors']} vectors "
            f"for {_corr.LAST_CD_INFO['n_pairs']} pairs, tau = {_corr.CD_TAU:g}; mean-field certificate tolerance "
            f"{cert_tol:.1e}",log_tag)
    H=_corr.SpinorHamiltonian(h,eri,nel,float(mol.energy_nuc()))
    e_ref=H.reference_energy()
    log(f"Correlation Hamiltonian (route {route}, two-electron {('LL Coulomb' if route=='mmf2c' else (scf_inter.upper() if interaction=='scf' else 'Coulomb'))}): "
        f"{C_sp.shape[1]}^4 spinor integrals in {time.perf_counter()-t0:.1f}s; mean-field certificate {cert:.2e}; "
        f"E(reference determinant) = {e_ref:.10f} Eh (E(DHF) = {float(dhf.e_tot):.10f})","CORRELATION")
    if cert>cert_tol:
        fail(f"Correlation integral certificate failed: max|G_MO - G_AO| = {cert:.3e} > {cert_tol:.1e}")
    e_chk=float(dhf.e_tot) if e_det_ref is None else float(e_det_ref)
    if interaction=="scf" and route=="nopair4c" and abs(e_ref-e_chk)>1e-7:
        fail(f"Correlation Hamiltonian does not reproduce the energy of its reference determinant: {e_ref-e_chk:.3e}")
    return H,{"integral_certificate_max_abs":cert,"reference_energy":e_ref,"scf_interaction":scf_inter,
             "fock_offdiagonal_max":float(np.max(np.abs(F_mo-np.diag(np.diag(F_mo)))))}


def _kramers_partners(mol, C, S4):
    """Time-reversal partner of every spinor (index, |overlap|) in the 4c j-adapted basis of PySCF."""
    n2c=int(mol.nao_2c())
    tao=np.asarray(mol.time_reversal_map())
    idx=np.abs(tao)-1; sgn=np.sign(tao).astype(float)
    TC=np.zeros_like(C)
    for b in (0,1):
        blk=C[b*n2c:(b+1)*n2c]
        o=np.zeros_like(blk); o[idx]=blk*sgn[:,None]
        TC[b*n2c:(b+1)*n2c]=o.conj()
    O=np.abs(C.conj().T@S4@TC)
    j=np.argmax(O,axis=0)
    return j,O[j,np.arange(C.shape[1])]


def _select_active_spinors(mol, C_pos, e_pos, occ_pos, nel, ne, no, explicit, S4):
    """Order of the positive-energy spinors for a CAS(ne, no): inactive occupied, active (occupied, then
    virtual), external virtual.  The reference determinant (first nel spinors) is unchanged.

    explicit: 1-based indices (DHF positive-energy spinors in energy order) chosen by the user, as in the
    relativistic MCSCF/CI programs (DIRAC, BAGEL).  Otherwise the active space is built from Kramers pairs
    (time-reversal partners): the open pairs (one partner occupied, one empty) first, then the highest
    doubly occupied and the lowest empty pairs, so that a degenerate open shell is never cut in half --
    selecting single spinors by orbital energy can exchange a sigma for a pi spinor in an open shell (OH)."""
    n=len(e_pos)
    occ=np.asarray(occ_pos)>0.5
    if explicit:
        act=[int(x)-1 for x in explicit]
        if len(act)!=no or len(set(act))!=no or min(act)<0 or max(act)>=n:
            fail(f"--post-hf-active-spinors needs {no} distinct indices between 1 and {n}")
        if int(np.sum(occ[act]))!=ne:
            fail(f"--post-hf-active-spinors: the chosen spinors contain {int(np.sum(occ[act]))} electrons, not {ne}")
        how="explicit (user)"
    else:
        part,ov=_kramers_partners(mol,C_pos,S4)
        pairs=[]; seen=set()
        for i in range(n):
            if i in seen: continue
            j=int(part[i])
            if j==i or j in seen or ov[i]<0.9:
                pairs.append((i,)); seen.add(i); continue
            pairs.append((i,j)); seen|={i,j}
        open_p=[p for p in pairs if len(p)==2 and occ[p[0]]!=occ[p[1]]]
        closed_occ=sorted([p for p in pairs if all(occ[k] for k in p) and p not in open_p],key=lambda p:-np.mean(e_pos[list(p)]))
        empty=sorted([p for p in pairs if not any(occ[k] for k in p)],key=lambda p:np.mean(e_pos[list(p)]))
        act=[k for p in open_p for k in p]
        need_occ=ne-int(np.sum(occ[act])); need_vir=(no-len(act))-need_occ
        if need_occ<0 or need_vir<0:
            fail(f"CAS({ne},{no}) is smaller than the open shell ({len(open_p)} open Kramers pairs); enlarge it or use --post-hf-active-spinors")
        for lst,need in ((closed_occ,need_occ),(empty,need_vir)):
            got=0
            for p in lst:
                if got>=need: break
                if got+len(p)>need:
                    fail(f"CAS({ne},{no}) would split a Kramers pair; use an even number of spinors per shell or --post-hf-active-spinors")
                act+=list(p); got+=len(p)
            if got!=need:
                fail(f"Not enough spinors for CAS({ne},{no})")
        how=f"Kramers pairs ({len(open_p)} open)"
    act_set=set(act)
    inact=[i for i in range(n) if occ[i] and i not in act_set]
    act_o=sorted([i for i in act if occ[i]],key=lambda i:e_pos[i]); act_v=sorted([i for i in act if not occ[i]],key=lambda i:e_pos[i])
    ext=[i for i in range(n) if (not occ[i]) and i not in act_set]
    order=np.array(sorted(inact,key=lambda i:e_pos[i])+act_o+act_v+ext)
    return order,{"selection":how,"active_spinors_1based":[int(i)+1 for i in act_o+act_v],
                  "active_energies":[float(e_pos[i]) for i in act_o+act_v]}


def _sph_T2(mol):
    from pyscf.symm import sph as _sph
    ca,cb=_sph.sph2spinor_coeff(mol)
    return np.vstack((np.asarray(ca,complex),np.asarray(cb,complex)))


def _fractional_occupation_dhf(mol, dhf, nel, ne, no, interaction, args, C_closed=None, C_active=None):
    """Kramers-symmetric spinors for open shells: DHF with fractional occupation ne/no of the no active spinors
    above the nel-ne closed-shell spinors (the average-of-configuration density of the open shell).

    A Kramers-unrestricted open-shell DHF determinant breaks time-reversal (and, for linear molecules, axial)
    symmetry; CI built on its spinors cannot reproduce the exact Kramers degeneracy of an odd-electron state.
    Relativistic multiconfigurational programs start instead from average-of-configuration spinors (DIRAC:
    J. Thyssen, PhD thesis, Odense 2001; Fleig, Olsen & Visscher 2003; Knecht et al. 2022 use the
    fractional-occupation form for the same purpose).  The density of complete Kramers pairs with equal
    occupation is time-reversal symmetric, so are the resulting spinors."""
    from pyscf import scf as _scf
    n2c=int(mol.nao_2c())
    mf=_scf.DHF(mol)
    mf.with_gaunt=interaction in ("gaunt","breit"); mf.with_breit=interaction=="breit"
    mf.conv_tol=1e-11; mf.conv_tol_grad=1e-7; mf.max_cycle=300; mf.verbose=0
    nc=nel-ne
    S4=mf.get_ovlp()
    ref={"closed":C_closed,"active":C_active}
    def get_occ(mo_energy=None, mo_coeff=None):
        # maximum-overlap occupation (IMOM: Barca, Gilbert & Gill, J. Chem. Theory Comput. 14, 1501 (2018)):
        # closed and active sets are the spinors with the largest projection on the initial closed and
        # active subspaces, so the character of the open shell cannot change during the iterations
        e=mf.mo_energy if mo_energy is None else mo_energy
        C=mf.mo_coeff if mo_coeff is None else mo_coeff
        occ=np.zeros(len(e))
        pos=np.arange(n2c,2*n2c)
        if ref["closed"] is None:
            pos=pos[np.argsort(e[pos])]
            occ[pos[:nc]]=1.0; occ[pos[nc:nc+no]]=ne/float(no)
            return occ
        pc=np.sum(np.abs(ref["closed"].conj().T@S4@C[:,pos])**2,axis=0)
        pa=np.sum(np.abs(ref["active"].conj().T@S4@C[:,pos])**2,axis=0)
        cl=pos[np.argsort(-pc)[:nc]]
        rest=np.array([p for p in pos if p not in set(cl)])
        pa_r=np.sum(np.abs(ref["active"].conj().T@S4@C[:,rest])**2,axis=0)
        ac=rest[np.argsort(-pa_r)[:no]]
        occ[cl]=1.0; occ[ac]=ne/float(no)
        return occ
    mf.get_occ=get_occ
    if C_closed is not None:
        dm0=C_closed@C_closed.conj().T+(ne/float(no))*(C_active@C_active.conj().T)
    else:
        dm0=np.asarray(dhf.make_rdm1(),complex)
    mf.kernel(dm0)
    if not mf.converged:
        mf.level_shift=0.2; mf.kernel(mf.make_rdm1())
    if not mf.converged:
        fail("Fractional-occupation (average-of-configuration) DHF for the open-shell active space did not converge")
    occ=np.asarray(mf.mo_occ,float)
    return np.asarray(mf.mo_coeff,complex),np.asarray(mf.mo_energy,float),float(mf.e_tot),occ


def _embedding_from_positive_spinors(mol, Cplus, aoT2):
    """MMF-X2C embedding U (and X, R) of the electronic space spanned by the S4-orthonormal positive-energy
    spinors Cplus (DHF j-adapted basis), transported to the Gaussian spin-orbital basis as in
    project_dhf_density_to_x2c.  Used when CASSCF electron-positron rotations re-optimize the no-pair space."""
    S2_nr=np.asarray(mol.intor_symmetric("int1e_ovlp"),float)
    S2=scipy.linalg.block_diag(S2_nr,S2_nr).astype(complex)
    se,sv=np.linalg.eigh(0.5*(S2+S2.conj().T)); S2sqrt=(sv*np.sqrt(se))@sv.conj().T
    n2=Cplus.shape[0]//2
    U=Cplus@S2sqrt; Cl=Cplus[:n2]; Cs=Cplus[n2:]
    X=Cs@np.linalg.inv(Cl); R=Cl@S2sqrt
    T4=scipy.linalg.block_diag(aoT2,aoT2); T2i=np.linalg.inv(np.asarray(aoT2,complex))
    return T4@U, aoT2@X@T2i, aoT2@R


def _correlated_method_states(method, H, nfrz, cas, nroots_req, args, mol, dhf, C_pos, e_pos, C_neg, e_neg, c):
    """Run one method; returns (states, method_meta).  Every state: dict with dm1, dm2 (basis of C_state),
    C_state (DHF j-adapted 4c coefficients of that basis), e_total, root(s), diagnostics."""
    from catrina.engine import correlated as _corr
    lg=lambda m:log(m,"CORRELATION")
    nel=H.nelec
    extra=int(getattr(args,"post_hf_degeneracy_extra_roots",4))
    tol=float(getattr(args,"post_hf_degeneracy_tol",1e-6))
    meta={}
    # --post-hf-roots counts energy LEVELS (degenerate manifolds); a level of an odd-electron system is at least
    # a Kramers pair, so twice as many roots are computed there, plus the extra roots that complete the last level
    per_level=2 if int(nel)%2 else 1
    if method in ("gmp2","gcisd","gccsd","gccsd_t"):
        r=_corr.single_reference(method,H,nfrz,conv_tol=float(getattr(args,"post_hf_conv_tol",1e-9)),
                                 max_cycle=int(getattr(args,"post_hf_max_cycle",80)),log=lg)
        r["root"]=0
        r["C_state"]=C_pos[:,:H.n]
        meta["excited_states"]="not available for this method (ground state only)"
        return [r],meta
    if method in ("casci","cis","cisd_ci","mrcisd","fci"):
        sts=_corr.ci_states(method,H,nfrz,cas,nroots=per_level*nroots_req+extra,
                            max_det=int(getattr(args,"post_hf_max_determinants",2_000_000)),log=lg)
        for s_ in sts:
            s_["C_state"]=C_pos[:,:H.n]
        return sts,meta
    if method=="dmrg":
        from catrina.engine import dmrg4c
        if not dmrg4c.available():
            fail("DMRG needs the optional package block2 (pip install block2); it is not installed")
        ne,no=cas
        Ha=H.fold_core(nfrz) if nfrz else H
        ni=Ha.nelec-ne
        Hc=Ha.fold_core(ni) if ni else Ha
        a=np.arange(no)
        sts=dmrg4c.dmrg_states(Hc.h[np.ix_(a,a)],Hc.eri[np.ix_(a,a,a,a)],ne,Hc.ecore,nroots=per_level*nroots_req+min(extra,2),
                               bond_dim=int(getattr(args,"dmrg_bond_dim",500)),log=lg)
        e_ref=H.reference_energy()
        for s_ in sts:
            d1,d2=_corr.embed(s_["dm1"],s_["dm2"],ni,Ha.n)
            if nfrz:
                d1,d2=_corr.embed(d1,d2,nfrz,H.n)
            s_.update(dm1=d1,dm2=d2,e_corr=s_["e_total"]-e_ref,C_state=C_pos[:,:H.n])
        return sts,meta
    if method=="casscf":
        from catrina.engine import mcscf4c
        ne,no=cas
        ni=nel-nfrz-ne
        # number of roots: complete the degenerate manifolds of the lowest nroots_req CASCI roots
        # State averaging must contain complete (near-)degenerate multiplets: averaging over part of a
        # multiplet breaks its symmetry during the orbital optimization (roots then cross and the averaged
        # set changes).  Multiplet components within --casscf-sa-multiplet-tol (default 1e-3 Eh, larger than
        # light-atom spin-orbit splittings of a multiplet) are averaged together.
        sa_tol=float(getattr(args,"casscf_sa_multiplet_tol",1e-3))
        probe=_corr.ci_states("casci",H,nfrz,cas,nroots=max(per_level*nroots_req,2*nroots_req)+extra,log=lambda m:None)
        groups=_corr.degenerate_manifolds([s_["e_total"] for s_ in probe],sa_tol if nroots_req>1 else tol)
        nr=sum(len(g) for g in groups[:max(1,nroots_req)])
        w=None
        wtxt=str(getattr(args,"post_hf_state_weights","") or "").strip()
        if wtxt:
            w=[float(x) for x in wtxt.split(",")]
            if len(w)!=nr:
                fail(f"--post-hf-state-weights needs {nr} weights (complete degenerate manifolds), got {len(w)}")
        if nr>1:
            lg(f"State-averaged CASSCF over {nr} roots (complete degenerate manifolds of the lowest {nroots_req})")
        mc=mcscf4c.CASSCF4c(mol,C_pos,e_pos,C_neg,e_neg,nel,nfrz,ni,no,ne,
                            interaction=str(getattr(args,"_post_hf_interaction_resolved","breit")),c=c,nroots=nr,
                            weights=w,ep_rotations=bool(getattr(args,"casscf_ep_rotations",True)),log=lg)
        mc.kernel(max_iter=int(getattr(args,"casscf_max_iter",100)),gtol=float(getattr(args,"casscf_gtol",1e-6)))
        if not mc.converged:
            fail(f"CASSCF did not converge in {mc.iterations} iterations (max|g| = {mc.final_gradient:.2e}); "
                 "raise --casscf-max-iter or change the active space")
        res=mc.result
        nocc=mc.nocc
        e_dhf=float(dhf.e_tot)
        sts=[]
        for k,rt in enumerate(res["roots"]):
            sts.append({"method":"casscf","root":k,"e_total":rt["e_total"],"e_corr":rt["e_total"]-e_dhf,
                        "dm1":rt["dm1"],"dm2":rt["dm2"],"largest_ci_weight":rt["largest_ci_weight"],
                        "C_state":mc.Cp_final[:,:nocc]})
        meta.update({"casscf_iterations":mc.iterations,"casscf_final_gradient":mc.final_gradient,
                     "casscf_convergence":getattr(mc,"convergence","strict"),
                     "electron_positron_frozen_at":getattr(mc,"ep_frozen_at",None),
                     "casscf_energy_first_iteration":mc.e_first,"state_average_roots":nr,
                     "state_average_weights":mc.w.tolist(),"electron_positron_rotations":bool(mc.ep),
                     "_Cp_final":mc.Cp_final,"_Cn_final":mc.Cn_final})
        return sts,meta
    fail(f"unknown correlated method {method}")


def _run_nopair_correlated_states(mol, dhf, rep, args, artifacts, run_qtaim_state):
    """Correlated, multiconfigurational and excited states on the 4c DCB state, each analysed by QTAIM.

    Methods (catrina.engine.correlated, gasci, mcscf4c, dmrg4c; literature in their docstrings and in the
    manual chapter "Correlated relativistic QTAIM"):
      single reference, ground state: gmp2, gcisd, gccsd, gccsd_t;
      configuration interaction with several roots: cis, cisd_ci, casci, mrcisd (+Q), fci;
      multiconfigurational SCF: casscf (state-specific or state-averaged), with electron-positron rotations;
      dmrg (block2, optional) in the active space.
    Kramers-unrestricted throughout: closed shells, open shells and excited states are handled alike.  Roots
    that are degenerate within --post-hf-degeneracy-tol form a manifold, analysed as the equal-weight ensemble
    (the density of a degenerate level without external field) unless --post-hf-state-analysis roots."""
    import dataclasses
    from catrina.engine import correlated as _corr
    methods=_post_hf_methods(args)
    if not methods:
        return []
    route=str(getattr(args,"post_hf_reference","nopair4c"))
    interaction=str(getattr(args,"post_hf_interaction","scf"))
    c=float(lib.param.LIGHT_SPEED)
    n2c=int(mol.nao_2c())
    C_all=np.asarray(dhf.mo_coeff,complex)
    e_all=np.asarray(dhf.mo_energy,float).ravel()
    occ_all=np.asarray(dhf.mo_occ,float).ravel()
    if C_all.shape!=(2*n2c,2*n2c):
        fail(f"Correlated states need the DHF spinors in the 4c j-adapted basis; got {C_all.shape}")
    if np.any(occ_all[:n2c]>1e-12):
        fail("Correlated states: the DHF reference occupies negative-energy spinors (no-pair condition violated)")
    C_pos=C_all[:,n2c:]; e_pos=e_all[n2c:]; occ_pos=occ_all[n2c:]
    C_neg=C_all[:,:n2c]; e_neg=e_all[:n2c]
    nel=int(mol.nelectron)
    if int(round(occ_pos.sum()))!=nel or np.any(np.abs(occ_pos[:nel]-1.0)>1e-12) or np.any(np.abs(occ_pos[nel:])>1e-12):
        # a non-aufbau determinant (e.g. an excited DHF determinant): reorder occupied first
        idx=np.concatenate([np.where(occ_pos>0.5)[0],np.where(occ_pos<=0.5)[0]])
        if len(np.where(occ_pos>0.5)[0])!=nel or np.any((occ_pos>1e-12)&(occ_pos<1-1e-12)):
            fail("Correlated states need an integer-occupation DHF determinant")
        C_pos=C_pos[:,idx]; e_pos=e_pos[idx]
        log("Correlated states: reference determinant is not aufbau; occupied spinors placed first","CORRELATION")
    dhf._catrina_interaction=str(getattr(args,"dhf_interaction","breit")).lower()
    args._post_hf_interaction_resolved=dhf._catrina_interaction if interaction=="scf" else "coulomb"
    nfrz=int(getattr(args,"post_hf_frozen",0) or 0)
    if nfrz<0 or nfrz>=nel:
        fail(f"--post-hf-frozen {nfrz} must lie between 0 and {nel-1} spinors")
    cut=float(getattr(args,"post_hf_virtual_cutoff",0.0) or 0.0)
    nkeep=len(e_pos) if cut<=0.0 else max(nel+1,int(np.sum(e_pos<=cut)))
    if "casscf" in methods and nkeep<len(e_pos):
        log("CASSCF optimizes all positive-energy spinors: the virtual cutoff is not applied to it","CORRELATION")
    nroots=int(getattr(args,"post_hf_roots",1) or 1)
    need_cas=any(m in ("casci","casscf","mrcisd","dmrg") for m in methods)
    cas=_parse_cas(args,nel-nfrz,need_cas,nspinors=len(e_pos)-nfrz,n_open=abs(int(mol.spin)))
    mem_need=_corr.eri_memory_mb(mol,nkeep,"nopair4c")*(2.0 if interaction=="scf" else 1.0)+2.0*16.0*nkeep**4/2**20
    mem_cap=float(getattr(args,"post_hf_max_memory_mb",0.0) or 0.0) or 0.70*_qtaim_virtual_memory().available/2**20
    log(f"Correlated states {','.join(methods)}: {nel} electrons, {nfrz} frozen spinors, {nkeep} spinors kept, "
        f"{nroots} state(s) requested, route {route}, two-electron interaction {args._post_hf_interaction_resolved}; "
        f"estimated memory {mem_need:.0f} MB of {mem_cap:.0f} MB allowed","CORRELATION")
    if mem_need>mem_cap and _corr.ERI_MODE!="cd" and route=="nopair4c":
        # exact 4c AO integrals do not fit: Cholesky-decomposed integrals (same energies to the CD threshold)
        _corr.ERI_MODE="cd"
        mem_cd=_corr.eri_memory_mb(mol,nkeep,"nopair4c")*(2.0 if interaction=="scf" else 1.0)+2.0*16.0*nkeep**4/2**20
        log(f"Correlated states: the exact four-index integrals need about {mem_need:.0f} MB of {mem_cap:.0f} MB; "
            f"switching to Cholesky-decomposed integrals (--post-hf-eri cd, tau {_corr.CD_TAU:g}): about "
            f"{mem_cd:.0f} MB","CORRELATION")
        mem_need=mem_cd
    if mem_need>mem_cap:
        fail(f"Correlated step needs about {mem_need:.0f} MB but {mem_cap:.0f} MB are allowed; freeze core spinors "
             "(--post-hf-frozen), drop high virtuals (--post-hf-virtual-cutoff) or raise --post-hf-max-memory-mb")
    C_sp=C_pos[:,:nkeep]
    H,hmeta=_correlated_hamiltonian(mol,dhf,C_sp,nel,route,interaction,c)
    # open shells: Kramers-symmetric average-of-configuration spinors for the multiconfigurational methods
    Dsp_dhf=np.asarray(dhf.make_rdm1(),complex)
    _sL=mol.intor("int1e_sigma_spinor"); _sS=mol.intor("int1e_spsigmasp_spinor")*(0.5/c)**2
    M_dhf=np.array([float(np.real(np.trace(_sL[k]@Dsp_dhf[:n2c,:n2c])+np.trace(_sS[k]@Dsp_dhf[n2c:,n2c:]))) for k in range(3)])
    open_shell=(nel%2==1) or float(np.linalg.norm(M_dhf))>1e-6
    orb_mode=str(getattr(args,"post_hf_orbitals","auto"))
    mc_methods={"casci","casscf","mrcisd","dmrg"}
    use_aoc=bool(cas) and any(m in mc_methods for m in methods) and (orb_mode=="aoc" or (orb_mode=="auto" and open_shell))
    aoc=None; act_sel=None
    if cas and any(m in mc_methods for m in methods):
        _expl=[x for x in str(getattr(args,"post_hf_active_spinors","") or "").replace(" ","").split(",") if x]
        _S4j=np.asarray(dhf.get_ovlp(),complex)
        ne_a,no_a=cas
        _ord,act_sel=_select_active_spinors(mol,C_pos,e_pos,(np.arange(len(e_pos))<nel).astype(float),nel,ne_a,no_a,_expl,_S4j)
        log(f"Active space CAS({ne_a},{no_a}) by {act_sel['selection']}: DHF positive-energy spinors "
            f"{act_sel['active_spinors_1based']} (energies {', '.join(f'{x:+.4f}' for x in act_sel['active_energies'])} Eh)","CORRELATION")
        _atomic_write_json(Path(artifacts)/"active_space_selection.json",act_sel)
        C_pos_mc=C_pos[:,_ord]; e_pos_mc=e_pos[_ord]
        if not np.array_equal(_ord,np.arange(len(e_pos))):
            H_mc,_=_correlated_hamiltonian(mol,dhf,C_pos_mc[:,:nkeep],nel,route,interaction,c)
        else:
            H_mc=H
    if use_aoc:
        ni_a=nel-ne_a
        C_fo,e_fo,E_fo,occ_fo=_fractional_occupation_dhf(mol,dhf,nel,ne_a,no_a,dhf._catrina_interaction,args,
                                                          C_closed=C_pos_mc[:,:ni_a],C_active=C_pos_mc[:,ni_a:ni_a+no_a])
        Cp_fo=C_fo[:,n2c:]; ep_fo=e_fo[n2c:]; of=occ_fo[n2c:]
        # order: closed (occupation 1), active (fractional), empty -- each by energy
        _cl=[i for i in np.argsort(ep_fo) if of[i]>1-1e-9]; _ac=[i for i in np.argsort(ep_fo) if 1e-9<of[i]<1-1e-9]
        _em=[i for i in np.argsort(ep_fo) if of[i]<=1e-9]
        if len(_ac)!=no_a:
            fail(f"Average-of-configuration DHF: {len(_ac)} fractionally occupied spinors, expected {no_a}")
        o_=np.array(_cl+_ac+_em); Cp_fo=Cp_fo[:,o_]; ep_fo=ep_fo[o_]
        from pyscf import scf as _scf2
        _chk=_scf2.DHF(mol); _chk.with_gaunt=dhf._catrina_interaction in ("gaunt","breit"); _chk.with_breit=dhf._catrina_interaction=="breit"
        _chk.verbose=0
        _dmdet=Cp_fo[:,:nel]@Cp_fo[:,:nel].conj().T
        e_det=float(_chk.energy_tot(dm=_dmdet))
        log(f"Open-shell reference ({nel} electrons, |M(DHF)| = {np.linalg.norm(M_dhf):.4f}): average-of-configuration "
            f"spinors from a fractional-occupation DHF ({ne_a} electrons in {no_a} active spinors), E(AOC) = {E_fo:.10f} Eh; "
            "used by "+", ".join(sorted(m for m in methods if m in mc_methods)),"CORRELATION")
        H_fo,hmeta_fo=_correlated_hamiltonian(mol,dhf,Cp_fo[:,:nkeep],nel,route,interaction,c,e_det_ref=e_det)
        Uaoc,Xaoc,Raoc=_embedding_from_positive_spinors(mol,Cp_fo,_sph_T2(mol))
        aoc={"H":H_fo,"C_pos":Cp_fo,"e_pos":ep_fo,"C_neg":C_fo[:,:n2c],"e_neg":e_fo[:n2c],"meta":{**hmeta_fo,"e_aoc":E_fo},
             "rep":dataclasses.replace(rep,U=Uaoc,xmat=Xaoc,rmat=Raoc)}
    from pyscf.symm import sph as _sph
    ca,cb=_sph.sph2spinor_coeff(mol)
    T2=np.vstack((np.asarray(ca,complex),np.asarray(cb,complex)))
    T4=scipy.linalg.block_diag(T2,T2)
    S4=np.asarray(rep.overlap4,complex); S2=np.asarray(rep.overlap2,complex)
    # magnetization integrals for the molecular spin of each state (closure check of the atomic values)
    sL=mol.intor("int1e_sigma_spinor"); sS=mol.intor("int1e_spsigmasp_spinor")*(0.5/c)**2
    def _mol_magnetization(Dsp):
        return [float(np.real(np.trace(sL[k]@Dsp[:n2c,:n2c])+np.trace(sS[k]@Dsp[n2c:,n2c:]))) for k in range(3)]
    analysis=str(getattr(args,"post_hf_state_analysis","manifold"))
    tol=float(getattr(args,"post_hf_degeneracy_tol",1e-6))
    suffix=("" if route=="nopair4c" else f"_{route}")+("_coulomb" if (interaction=="coulomb" and route=="nopair4c") else "")
    results=[]; index=[]
    saved={k:getattr(args,k,None) for k in ("_qtaim_scalar_occupied_factor","_qtaim_scalar_occupied_factor_meta",
                                            "_qtaim_pair_density","_qtaim_pair_density_identity",
                                            "qtaim_property_occupied_mo_kernel","_qtaim_density_provenance")}
    e_dhf=float(dhf.e_tot)
    try:
        for method in methods:
            tm=time.perf_counter()
            label=_corr.METHOD_LABEL[method]
            if aoc is not None and method in mc_methods:
                sts,mmeta=_correlated_method_states(method,aoc["H"],nfrz,cas,nroots,args,mol,dhf,aoc["C_pos"],aoc["e_pos"],
                                                    aoc["C_neg"],aoc["e_neg"],c)
                mmeta["reference_spinors"]="average-of-configuration (fractional occupation) DHF"; mmeta["active_space"]=act_sel
                rep_m=aoc["rep"]
            elif method in mc_methods and cas:
                sts,mmeta=_correlated_method_states(method,H_mc,nfrz,cas,nroots,args,mol,dhf,C_pos_mc,e_pos_mc,C_neg,e_neg,c)
                mmeta["reference_spinors"]="DHF"; mmeta["active_space"]=act_sel
                rep_m=rep
            else:
                try:
                    sts,mmeta=_correlated_method_states(method,H,nfrz,cas,nroots,args,mol,dhf,C_pos,e_pos,C_neg,e_neg,c)
                except RuntimeError as exc:
                    # one method of several that does not converge (CCSD of a stretched bond: the single-reference
                    # amplitudes diverge) does not take the others with it: recorded, and the next method runs
                    if len(methods)<2 or "converge" not in str(exc):
                        raise
                    log(f"{label}: FAILED ({exc}); the other methods of this run go on","WARN")
                    failed={"schema":"catrina-correlated-state-v2","state":f"x2c_{method}","method":label,
                            "route":route,"failed":str(exc),"e_dhf":e_dhf,"e_total":None}
                    _atomic_write_json(Path(artifacts)/f"x2c_{method}_correlation_summary.json",failed)
                    results.append(failed)
                    index.append({"state":f"x2c_{method}","method":label,"route":route,"failed":str(exc)})
                    _atomic_write_json(Path(artifacts)/"correlated_states_index.json",
                                       {"schema":"catrina-states-index-v1","e_dhf":e_dhf,"states":index})
                    continue
                mmeta["reference_spinors"]="DHF"
                rep_m=rep
            energies=[s_["e_total"] for s_ in sts]
            groups=_corr.degenerate_manifolds(energies,tol)
            # analyse the lowest `nroots` energy levels (complete degenerate manifolds)
            keep=[]
            for g in groups:
                if len(keep)>=nroots: break
                if g[-1]>=len(sts)-1 and len(sts)>1 and method not in ("casscf",):
                    log(f"{label}: the manifold of roots {g} may be incomplete (last computed root); raise "
                        "--post-hf-degeneracy-extra-roots","WARN")
                keep.append(g)
            for k,s_ in enumerate(sts):
                log(f"{label}{suffix} root {k}: E = {s_['e_total']:.10f} Eh, excitation {27.211386245988*(s_['e_total']-sts[0]['e_total']):.6f} eV"
                    +(f", +Q {s_['davidson_q']:.6f}" if "davidson_q" in s_ else ""),"CORRELATION")
            units=[]
            if analysis=="roots":
                units=[([k],f"x2c_{method}{suffix}"+("" if k==0 else f"_root{k}")) for g in keep for k in g]
            else:
                for j,g in enumerate(keep):
                    units.append((g,f"x2c_{method}{suffix}"+("" if j==0 else f"_ex{j}")))
            for ju,(g,state) in enumerate(units):
                if ju>0:
                    tm=time.perf_counter()
                C_state=np.asarray(sts[g[0]]["C_state"],complex)
                dm1=sum(sts[k]["dm1"] for k in g)/len(g); dm2=sum(sts[k]["dm2"] for k in g)/len(g)
                e_state=float(np.mean([sts[k]["e_total"] for k in g]))
                diag=_corr.rdm_diagnostics(dm1,dm2,nel)
                log(f"{label}{suffix} state {state} (roots {g}, degeneracy {len(g)}): E = {e_state:.10f} Eh, "
                    f"excitation {27.211386245988*(e_state-sts[0]['e_total']):.6f} eV; Tr gamma = {diag['trace_1rdm']:.10f}, "
                    f"Tr Gamma = {diag['trace_2rdm']:.8f}, partial trace {diag['partial_trace_error']:.1e}; natural occupations "
                    f"[{diag['natural_occupations_min']:.6f}, {diag['natural_occupations_max']:.6f}], idempotency defect "
                    f"{diag['idempotency_defect']:.3e} (measure of correlation)","CORRELATION")
                if diag["electron_error"]>1e-7 or abs(diag["trace_2rdm"]-diag["trace_2rdm_target"])>1e-6 \
                   or diag["partial_trace_error"]>1e-6 or diag["hermiticity_max_abs"]>1e-8:
                    fail(f"{label} reduced density matrices fail the trace/Hermiticity conditions: {diag}")
                if diag["n_occupations_below_0"] or diag["n_occupations_above_1"]:
                    log(f"{label}: {diag['n_occupations_below_0']} natural occupations below 0 and "
                        f"{diag['n_occupations_above_1']} above 1 -- expected for unrelaxed MP2 / response densities "
                        "(Kurlancheek & Head-Gordon 2009); reported, not hidden","WARN")
                Dsp=C_state@dm1@C_state.conj().T
                M_mol=_mol_magnetization(Dsp)
                C_so=T4@C_state
                D4=C_so@dm1@C_so.conj().T; D4=0.5*(D4+D4.conj().T)
                rep_base=rep_m
                if method=="casscf" and mmeta.get("electron_positron_rotations"):
                    Cp_f=np.asarray(mmeta["_Cp_final"],complex)
                    Uf,Xf,Rf=_embedding_from_positive_spinors(mol,Cp_f,T2)
                    rep_base=dataclasses.replace(rep_m,U=Uf,xmat=Xf,rmat=Rf)
                U=np.asarray(rep_base.U,complex)
                d2c=project_4c_density_to_2c(D4,U,S4,S2)
                D4b=U@d2c@U.conj().T; D4b=0.5*(D4b+D4b.conj().T)
                recon=float(np.linalg.norm(D4b-D4)/max(1.0,np.linalg.norm(D4)))
                ne2=float(np.real(np.trace(d2c@S2))); ne4=float(np.real(np.trace(D4b@S4)))
                if recon>float(getattr(args,"x2c_dhf_projection_tol",1e-8)) or abs(ne4-nel)>float(args.charge_tol):
                    fail(f"{label} density is not inside the positive-energy space of its no-pair projector: "
                         f"reconstruction residual {recon:.3e}, N(2c)={ne2:.10f}, N(4c)={ne4:.10f}")
                idem4=float(np.linalg.norm(D4b@S4@D4b-D4b)/max(1.0,np.linalg.norm(D4b)))
                pdiag=dict(rep_base.projection_diagnostics or {})
                pdiag.update({"state_kind":"CORRELATED_RDM","correlated_method":label,"correlation_route":route,
                              "density_origin":f"{label} RDMs on the positive-energy spinors of the 4c DCB Hamiltonian",
                              "density_kind":_corr.DENSITY_KIND[method],"retained_subspace_reconstruction_residual":recon,
                              "idempotency_error_4c":idem4,"idempotency_is_diagnostic":True,"roots":g})
                rep_c=dataclasses.replace(rep_base,dm2=d2c,dm4=D4b,idempotency_error_4c=idem4,
                                          electron_error_2c=abs(ne2-nel),electron_error_4c=abs(ne4-nel),
                                          projection_diagnostics=pdiag)
                ident=hashlib.sha256(b"".join([route.encode(),interaction.encode(),state.encode(),
                                               np.ascontiguousarray(np.round(dm1,12)).tobytes(),
                                               np.ascontiguousarray(np.round(C_so,12)).tobytes()])).hexdigest()
                args._qtaim_scalar_occupied_factor=None
                args._qtaim_scalar_occupied_factor_meta={"status":"NOT_APPLICABLE","reason":"correlated (non-idempotent) density"}
                args.qtaim_property_occupied_mo_kernel=False
                args._qtaim_pair_density={"C_so":C_so,"dm1":dm1,"dm2":dm2,"mode":str(getattr(args,"qtaim_correlated_sharing","2rdm")),
                                          "method":label,"route":route}
                args._qtaim_pair_density_identity=ident
                rootinfo=[{"root":int(k),"e_total":float(sts[k]["e_total"]),
                           "excitation_eV":27.211386245988*(float(sts[k]["e_total"])-float(sts[0]["e_total"])),
                           **{kk:float(sts[k][kk]) for kk in ("davidson_q","e_total_plus_q","reference_space_weight",
                                                               "largest_ci_weight","e_from_rdms","discarded_weight")
                              if kk in sts[k] and sts[k][kk] is not None and np.isscalar(sts[k][kk])}} for k in g]
                summary={"schema":"catrina-correlated-state-v2","state":state,"method":label,"route":route,
                         "two_electron_interaction":args._post_hf_interaction_resolved,
                         "density_kind":_corr.DENSITY_KIND[method],
                         "reference":f"converged 4c DHF ({dhf._catrina_interaction.upper()}) positive-energy spinors",
                         "e_dhf":e_dhf,"e_total":e_state,"e_corr":e_state-e_dhf,
                         "excitation_energy_eV":27.211386245988*(e_state-float(sts[0]["e_total"])),
                         "degeneracy":len(g),"roots":rootinfo,"analysis":"ensemble of the degenerate manifold" if len(g)>1 else "single root",
                         "molecular_magnetization":M_mol,"molecular_magnetization_norm":float(np.linalg.norm(M_mol)),
                         "n_frozen_spinors":nfrz,"n_spinors_kept":nkeep,"active_space":list(cas) if cas else None,
                         "virtual_cutoff_hartree":cut if cut>0 else None,"hamiltonian":hmeta,
                         "rdm_diagnostics":diag,"x2c_reconstruction_residual":recon,"electron_number_2c":ne2,
                         "electron_number_4c":ne4,"idempotency_defect_4c":idem4,
                         "method_diagnostics":{**{k:v for k,v in sts[g[0]].items() if k not in {"dm1","dm2","C_state","ci_vector"}
                                                  and (np.isscalar(v) or isinstance(v,(list,dict)))},
                                               **{k:v for k,v in mmeta.items() if not k.startswith("_")}},
                         "pair_density_identity":ident,"sharing_index_mode":args._qtaim_pair_density["mode"]}
                occ_n,_=_corr.natural_spinors(dm1)
                np.save(Path(artifacts)/f"{state}_natural_occupations.npy",occ_n)
                # the analysed density and RDMs, for the analysis server (maps, cubes) and later reuse
                np.savez_compressed(Path(artifacts)/f"{state}_state_density.npz",dm4=D4b,dm2c=d2c,U=U,C_so=C_so,dm1=dm1,
                                    natural_occupations=occ_n,identity=np.array(ident))
                field=PhysicalDensity4C(rep_c,args)
                try:                    # symmetry of the state density (axial symmetry for linear molecules)
                    _sym=_dhf_open_shell_magnetization_report(mol,Dsp,field,args)
                    summary["linear_molecule_axial_symmetry_max_relative_deviation"]=_sym.get("axial_symmetry_max_relative_deviation")
                    if _sym.get("axial_symmetry_max_relative_deviation") is not None:
                        log(f"{label}: state {state}: rho changes by up to {_sym['axial_symmetry_max_relative_deviation']:.1e} "
                            "(relative) under rotations about the molecular axis","CORRELATION")
                except Exception:
                    pass
                try:
                    prov=_qtaim_x2c_density_provenance_audit(field,rep_c,mol,args,None)
                except FloatingPointError as exc:
                    # an unrelaxed MP2 (or CC response) density with natural occupations far outside [0, 1]
                    # (C2 at R_e + 2.8 A: -0.24 and 1.23) is negative somewhere: its energy is kept, its density is
                    # not analysed (QTAIM needs rho >= 0), and the run goes on to the next method
                    prov=None
                    summary["density_analysis"]=f"skipped: {exc} (natural occupations {float(np.min(occ_n)):.3f} .. {float(np.max(occ_n)):.3f})"
                    log(f"{label}: state {state}: the density is negative somewhere ({exc}); its energy is kept and its "
                        "QTAIM analysis skipped","WARN")
                if prov is not None:
                    _atomic_write_json(Path(artifacts)/f"{state}_decoupled_density_contract.json",prov)
                    summary["density_contract_status"]=prov.get("status")
                    summary["positive_energy_retention_defect"]=prov.get("positive_energy_retention_defect_metric")
                _atomic_write_json(Path(artifacts)/f"{state}_correlation_summary.json",summary)
                log(f"{label}: state {state} ready in {time.perf_counter()-tm:.1f}s (|M| = {np.linalg.norm(M_mol):.6f})","CORRELATION")
                if prov is not None:
                    run_qtaim_state(state,field,rep_c.dm4,rep_c)
                    _wavefunction_folder_for_state(mol,dhf,rep_c,field,args,state)
                results.append(summary)
                index.append({k:summary[k] for k in ("state","method","route","two_electron_interaction","e_total",
                                                     "excitation_energy_eV","degeneracy","molecular_magnetization_norm")})
                _atomic_write_json(Path(artifacts)/"correlated_states_index.json",
                                   {"schema":"catrina-states-index-v1","e_dhf":e_dhf,"states":index})
    finally:
        for k,v in saved.items():
            setattr(args,k,v)
    return results


def _qtaim_apply_integration_ladder(args):
    """--qtaim-integration: the atomic-basin integration algorithms of AIMAll (AIMQB), cheapest first.

    proaim   : rays cut at the triangulated interatomic surfaces traced from the bond critical points
               (Biegler-Koenig, Bader & Tang 1982); the IAS-first backend (ias_auto).  Fastest; smooth surfaces.
    promega1 : every ray classified by steepest-ascent paths and the surface located by bisection of the path
               labels (Keith 1993); label-PROAIM with first-order (Euler) paths for the bulk samples and
               Dormand-Prince paths next to the surfaces and at the bisection midpoints.
    promega5 : the same with fifth-order Dormand-Prince paths; label-PROAIM with the RK5(4) tracer.
    auto     : (default) Proaim for every atom, the label partition only where Proaim is not defined or fails
               its checks (non-nuclear attractors, incomplete critical-point inventory, failed surfaces), with
               second-order (Heun) paths in the bulk and Dormand-Prince paths at the surfaces; a rung that
               fails its checks is recomputed with Dormand-Prince paths everywhere (Promega 5th order) before
               the angular rule is refined.
    An explicit --qtaim-primary-basin-backend other than ias_auto is kept as given."""
    mode=str(getattr(args,"qtaim_integration","auto") or "auto").lower()
    explicit=str(getattr(args,"qtaim_primary_basin_backend","ias_auto") or "ias_auto")
    if mode=="auto":
        if not getattr(args,"qtaim_label_tracer",None):
            args.qtaim_label_tracer="auto"
    elif mode=="proaim":
        if explicit=="ias_auto":
            args.qtaim_nna_basin_backend="ias_auto"
        args.qtaim_label_tracer="dp45"
    elif mode in ("promega1","promega5"):
        if explicit=="ias_auto":
            args.qtaim_primary_basin_backend="label_proaim"
        args.qtaim_label_tracer="euler" if mode=="promega1" else "dp45"
    else:
        fail(f"--qtaim-integration must be auto, proaim, promega1 or promega5, got '{mode}'")
    args._qtaim_euler_stats={}
    try:
        log(f"QTAIM integration ladder: --qtaim-integration {mode} -> basin backend "
            f"{getattr(args,'qtaim_primary_basin_backend','ias_auto')}, NNA backend "
            f"{getattr(args,'qtaim_nna_basin_backend','label_proaim')}, label tracer {args.qtaim_label_tracer}","CONFIG")
    except Exception:
        pass
