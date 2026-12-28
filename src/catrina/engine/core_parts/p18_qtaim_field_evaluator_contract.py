# CATRINA engine, part p18_qtaim_field_evaluator_contract: QTAIM FIELD EVALUATOR CONTRACT
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 12170-15082 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# QTAIM FIELD EVALUATOR CONTRACT
# ---------------------------------------------------------------------------
# PySCF's spinor grid evaluators expose point-dependent arrays whose leading
# dimensions encode spinor/derivative components, while this QTAIM layer
# exposes point-major public field APIs.  The public contract is:
#
#   scalar_value(P)       -> rho                  shape (N,)
#   gradient_values(P)    -> (rho, grad)          shapes (N,), (N,3)
#   laplacian_values(P)   -> (rho, laplacian)     shapes (N,), (N,)
#
# In particular, laplacian_values() is NOT allowed to be converted directly
# with np.asarray(...).ravel(): doing so flattens the two return arrays into
# length 2N and can silently survive until a boolean/indexing operation fails.
# All scientific consumers therefore pass through the adapters below.
# ---------------------------------------------------------------------------

def _qtaim_normalize_field_points(coords, context="field"):
    """Return the points as a finite (N, 3) float array or raise a descriptive error."""
    arr=np.asarray(coords,float)
    if arr.ndim==1:
        if arr.shape != (3,):
            raise ValueError(f"{context}: 1-D coordinates must have shape (3,), got {arr.shape}")
        arr=arr[None,:]
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{context}: coordinates must have shape (N,3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{context}: coordinates contain non-finite values")
    return arr

def _qtaim_validate_point_vector(values, n, name, context="field"):
    """Check that a field output has shape (N,) and finite values."""
    arr=np.asarray(values,float)
    if arr.ndim != 1 or arr.shape[0] != int(n):
        raise ValueError(
            f"{context}: {name} contract violation; expected shape ({int(n)},), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise FloatingPointError(f"{context}: {name} contains non-finite values")
    return arr

def _qtaim_scalar_values_chunked_parallel(field, X, block, args, *, context):
    """Parallel block evaluator for authoritative scalar density values."""
    # Never nest a QTAIM pool inside another QTAIM pool. Outer Problem-Atom/IAS
    # workers already hold the global execution lock and native single-thread budget;
    # their scalar work is therefore evaluated serially inside each independent task.
    if int(getattr(_QTAIM_PARALLEL_EXECUTION_TLS,"depth",0)) > 0:
        return None
    jobs=[(i0,min(int(len(X)),i0+int(block))) for i0 in range(0,int(len(X)),int(block))]
    try:
        if len(jobs)<2:
            return None
        workers=_qtaim_auto_workers(args,len(jobs),"field-scalar")
        if workers<=1:
            return None
        def one(job):
            i0,i1=job
            wf=_qtaim_thread_local_field_clone(field,args)
            Xi=X[i0:i1]
            raw=wf.scalar_value(Xi)
            rho=_qtaim_validate_point_vector(raw,i1-i0,"rho",context)
            snap=wf.density_forensic_snapshot() if hasattr(wf,"density_forensic_snapshot") else None
            return i0,i1,np.asarray(rho,float),snap
        try:
            results,meta=_qtaim_parallel_deterministic_map(jobs,one,args,stage="field-scalar",max_workers=workers)
        finally:
            # Worker-thread TLS is released in the caller thread as well; this is
            # a bounded cleanup hook for serial/fallback paths and future executors.
            _qtaim_clear_thread_local_field_clones()
        out=np.empty(len(X),float)
        snaps=[]
        for i0,i1,rho,snap in results:
            out[i0:i1]=rho
            if snap is not None: snaps.append(snap)
        telemetry={"blocks":len(jobs),"workers":int(meta.get("workers",1)),"parallel_enabled":bool(meta.get("enabled",False)),"fallback":bool(meta.get("fallback",False)),"wall_seconds":float(meta.get("wall_seconds",0.0)),"deterministic_order":bool(meta.get("deterministic_order",True))}
        try:
            args._qtaim_last_field_scalar_parallel=telemetry
        except Exception:
            pass
        if meta.get("fallback"):
            log(f"QTAIM field scalar streaming PARALLEL fallback -> serial: context={context} blocks={len(jobs)} reason={meta.get('reason')}","WARN")
        else:
            log(f"QTAIM field scalar streaming PARALLEL: context={context} blocks={len(jobs)} workers={meta.get('workers')} wall={meta.get('wall_seconds',0.0):.3f}s deterministic_order=True native_threads=1","RESOURCE")
        # Aggregate bounded forensic counters after all blocks have been collected.
        if snaps and hasattr(field,"_density_forensic"):
            agg={k:int(v) if isinstance(v,int) else v for k,v in field._density_forensic.items() if k not in {"warning_examples","rho_imag_by_label","cross_imag_by_label"}}
            agg["rho_calls"]=sum(int(x.get("rho_calls",0)) for x in snaps)
            agg["cross_calls"]=sum(int(x.get("cross_calls",0)) for x in snaps)
            agg["rho_max_imag_abs"]=max((float(x.get("rho_max_imag_abs",0.0)) for x in snaps),default=0.0)
            agg["cross_max_imag_abs"]=max((float(x.get("cross_max_imag_abs",0.0)) for x in snaps),default=0.0)
            field._density_forensic.update(agg)
        return out
    except Exception as exc:
        try:
            args._qtaim_last_field_scalar_parallel={"blocks":int(len(jobs)),"workers":1,"parallel_enabled":False,"fallback":True,"reason":f"EXCEPTION:{type(exc).__name__}"}
        except Exception:
            pass
        log(f"QTAIM field scalar streaming PARALLEL unavailable; serial authority retained: {type(exc).__name__}: {exc}","WARN")
        return None


def _qtaim_scalar_values_chunked(field, coords, args, *, context="ray_quadrature_rho"):
    """Evaluate the authoritative scalar density in allocation-aware vectorized blocks.

    Scientific contract:
      * exact point order is preserved;
      * every input point is evaluated exactly once unless the field's own cache hits;
      * the authoritative PhysicalDensity4C projection is unchanged;
      * no proximity/projection shortcut is introduced.

    Performance contract:
      The old implementation reduced every block to 256/512 points whenever system
      availability was below a global threshold.  For small AO spaces this created
      hundreds/thousands of Python↔PySCF calls even though a block occupied only a few
      MB.  Block size is now derived from AO dimension and an explicit workspace budget.
    """
    X=np.asarray(coords,float)
    if X.ndim != 2 or X.shape[1] != 3:
        raise QTAIMFieldContractError(f"{context}: expected (N,3) coordinates, got {X.shape}")
    n=int(len(X))
    if n==0:
        return np.empty(0,float)

    configured=max(128,int(getattr(args,"qtaim_grid_gradient_block_min",2048)))
    max_block=max(configured,int(getattr(args,"qtaim_grid_scalar_block_max",8192)))

    # Estimate the dominant scalar spinor temporary:
    # F ~ Npoint * 2 spin rows * (2*nao) complex numbers.
    try:
        nao=int(getattr(field,"n",getattr(field,"nao_u",getattr(field,"nao",0))))
    except Exception:
        nao=0
    nao=max(1,nao)
    bytes_per_point=max(1024, 4*nao*16*2)  # conservative scalar-path workspace estimate
    workspace_mb=max(8.0,float(getattr(args,"qtaim_scalar_block_workspace_mb",32.0)))
    budget_bytes=workspace_mb*(2**20)

    # Give small systems large vectorized blocks; bound heavy bases by workspace.
    alloc_block=int(max(128,min(max_block,budget_bytes/bytes_per_point)))
    block=max(128,min(max_block,alloc_block,n))

    started=time.perf_counter()
    log(
        f"QTAIM field scalar streaming: context={context} points={n} block={block} "
        f"nao={nao} est_workspace_mb={(block*bytes_per_point/2**20):.2f}",
        "RESOURCE"
    )
    parallel_out=_qtaim_scalar_values_chunked_parallel(field,X,block,args,context=context)
    if parallel_out is not None:
        try:
            log(f"QTAIM field scalar streaming DONE: context={context} points={n} block={block} elapsed={time.perf_counter()-started:.2f}s parallel=True","RESOURCE")
        except Exception:
            pass
        return parallel_out
    out=np.empty(n,float)

    for i0 in range(0,n,block):
        i1=min(n,i0+block)
        Xi=X[i0:i1]
        raw=field.scalar_value(Xi)
        rho=_qtaim_validate_point_vector(raw,i1-i0,"rho",context)
        out[i0:i1]=rho
        del raw,rho,Xi

        # Hot-path invariant: never call gc.collect() or psutil.virtual_memory() per
        # density block.  The block size is already bounded by the explicit workspace
        # model above, while stage-level RSS/availability guards remain outside this
        # point-evaluation loop.  Per-block allocator scans were measured in the
        # production log as repeated "ray_quadrature_rho-emergency-memory-pressure"
        # events and are pure execution overhead for this small-system path.

    try:
        vm=_qtaim_virtual_memory()
        log(
            f"QTAIM field scalar streaming DONE: context={context} points={n} "
            f"block={block} elapsed={time.perf_counter()-started:.2f}s "
            f"available={vm.available/2**20:.0f}MB",
            "RESOURCE",
        )
    except Exception:
        pass
    return out

def _qtaim_eval_block_size(field):
    """Points per call of the contract-checked evaluators (about 256 MB of AO workspace).

    Callers such as the atomic-envelope search of the gradient-field layers pass 1.9e5
    points at once.  With the heavy-atom primitives of the kinetic-balance test (AuH: 161
    AOs) one call took 5.5 GB and was killed by the memory limit; the evaluators now
    split large point sets.  Results are pointwise, so blocks change nothing."""
    try:
        nao=int(getattr(field,"n",getattr(field,"nao_u",getattr(field,"nao",0))) or 0)
    except Exception:
        nao=0
    if nao<=0:
        try:
            nao=int(field.mol.nao_nr())
        except Exception:
            nao=64
    return int(min(65536,max(512,(256*2**20)//(max(1,nao)*2048))))


def _qtaim_eval_scalar(field, coords, context="scalar_value"):
    """Contract-checked rho evaluation of any field object (in blocks for large sets)."""
    arr=_qtaim_normalize_field_points(coords, context)
    blk=_qtaim_eval_block_size(field)
    if len(arr)<=blk:
        raw=field.scalar_value(arr)
        return _qtaim_validate_point_vector(raw, len(arr), "rho", context)
    out=np.empty(len(arr),float)
    for i0 in range(0,len(arr),blk):
        a=arr[i0:i0+blk]
        out[i0:i0+len(a)]=_qtaim_validate_point_vector(field.scalar_value(a), len(a), "rho", context)
    return out

def _qtaim_eval_gradient(field, coords, context="gradient_values"):
    """Contract-checked (rho, grad rho) evaluation of any field object (in blocks)."""
    arr=_qtaim_normalize_field_points(coords, context)
    blk=_qtaim_eval_block_size(field)
    if len(arr)>blk:
        rho=np.empty(len(arr),float); grad=np.empty((len(arr),3),float)
        for i0 in range(0,len(arr),blk):
            r,g=_qtaim_eval_gradient(field, arr[i0:i0+blk], context)
            rho[i0:i0+len(r)]=r; grad[i0:i0+len(r)]=g
        return rho,grad
    raw=field.gradient_values(arr)
    if not isinstance(raw, (tuple,list)) or len(raw) != 2:
        raise TypeError(
            f"{context}: gradient_values() must return (rho, gradient); "
            f"got {type(raw).__name__}"
        )
    rho=_qtaim_validate_point_vector(raw[0], len(arr), "rho", context)
    grad=np.asarray(raw[1],float)
    if grad.shape != (len(arr),3):
        raise ValueError(
            f"{context}: gradient contract violation; expected ({len(arr)},3), got {grad.shape}"
        )
    if not np.all(np.isfinite(grad)):
        raise FloatingPointError(f"{context}: gradient contains non-finite values")
    return rho,grad

def _qtaim_eval_laplacian(field, coords, context="laplacian_values", non0tab=None):
    """Contract-checked (rho, lap rho) evaluation of any field object (in blocks when no
    screening table, which belongs to the whole point set, is given)."""
    arr=_qtaim_normalize_field_points(coords, context)
    blk=_qtaim_eval_block_size(field)
    if non0tab is None and len(arr)>blk:
        rho=np.empty(len(arr),float); lap=np.empty(len(arr),float)
        for i0 in range(0,len(arr),blk):
            r,l=_qtaim_eval_laplacian(field, arr[i0:i0+blk], context)
            rho[i0:i0+len(r)]=r; lap[i0:i0+len(r)]=l
        return rho,lap
    try:
        raw=field.laplacian_values(arr, non0tab=non0tab)
    except TypeError:
        raw=field.laplacian_values(arr)
    if not isinstance(raw, (tuple,list)) or len(raw) != 2:
        raise TypeError(
            f"{context}: laplacian_values() must return (rho, laplacian); "
            f"got {type(raw).__name__}"
        )
    rho=_qtaim_validate_point_vector(raw[0], len(arr), "rho", context)
    lap=_qtaim_validate_point_vector(raw[1], len(arr), "laplacian", context)
    return rho,lap


def _qtaim_field_evaluator_contract_selftest(strict=True):
    """Cheap runtime regression of the public scalar/gradient/Laplacian contracts."""
    class _GoodField:
        def scalar_value(self, coords):
            n=len(coords)
            return np.arange(n,dtype=float)
        def gradient_values(self, coords):
            n=len(coords)
            return np.arange(n,dtype=float), np.zeros((n,3),float)
        def laplacian_values(self, coords):
            n=len(coords)
            return np.arange(n,dtype=float), -np.arange(n,dtype=float)

    class _BadFlattenedLaplacian:
        def laplacian_values(self, coords):
            n=len(coords)
            rho=np.arange(n,dtype=float)
            lap=-np.arange(n,dtype=float)
            return np.concatenate((rho,lap))

    failures=[]
    sizes=(1,2,7,8,31,32,63,64,65,127,128,8192)
    good=_GoodField()
    for n in sizes:
        pts=np.zeros((n,3),float)
        try:
            rho=_qtaim_eval_scalar(good,pts,f"contract.scalar.N{n}")
            grho,grad=_qtaim_eval_gradient(good,pts,f"contract.gradient.N{n}")
            lrho,lap=_qtaim_eval_laplacian(good,pts,f"contract.laplacian.N{n}")
            if rho.shape!=(n,) or grho.shape!=(n,) or lrho.shape!=(n,) or grad.shape!=(n,3) or lap.shape!=(n,):
                failures.append(f"shape failure N={n}")
        except Exception as exc:
            failures.append(f"N={n}: {type(exc).__name__}: {exc}")
    try:
        _qtaim_eval_laplacian(_BadFlattenedLaplacian(),np.zeros((8,3)), "contract.negative.flattened")
        failures.append("flattened laplacian output was incorrectly accepted")
    except (TypeError,ValueError,FloatingPointError):
        pass

    payload={
        "schema":FIELD_EVALUATOR_CONTRACT_SCHEMA,
        "tested_point_counts":list(sizes),
        "expected_contract":{
            "scalar_value":"rho[N]",
            "gradient_values":"(rho[N], gradient[N,3])",
            "laplacian_values":"(rho[N], laplacian[N])",
        },
        "negative_test":"flattened_concatenated_rho_laplacian_rejected",
        "failures":failures,
        "status":"PASS" if not failures else "FAIL",
    }
    log(
        "QTAIM field-evaluator contract self-test: "
        + ("PASS " if not failures else "FAIL ") + str(payload),
        "OK" if not failures else "FATAL",
    )
    if strict and failures:
        raise RuntimeError("QTAIM field-evaluator contract failed: "+str(payload))
    return payload

def _dirac_kinetic_from_physical_basis(F,dF,weights,c):
    """Placeholder for basin-local Dirac kinetic operator.

    This operator remains intentionally disabled until the relativistic QTAIM
    stress/energy-density definition, including boundary terms, is independently
    validated.  No approximate matrix is fabricated here.
    """
    raise NotImplementedError("Basin-local Dirac kinetic operator is intentionally disabled until its QTAIM stress-tensor derivation is validated")

def nearest_nucleus(x, nuclei):
    """Distance to and index of the nucleus closest to point x."""
    d = np.linalg.norm(nuclei - x[None, :], axis=1)
    k = int(np.argmin(d))
    return float(d[k]), k


def _qtaim_build_nuclear_attractor_registry(cps, mol, args, *, strict=None):
    """Build the canonical atom -> NACP endpoint map used by QTAIM paths."""
    if strict is None:
        strict=bool(getattr(args, "strict", False))
    nuclei=np.asarray(mol.atom_coords(),float)
    candidates={}
    for cp in list(cps or []):
        if getattr(cp,"cp_type",None)!="NCP":
            continue
        atoms=getattr(cp,"atoms",None)
        if atoms is None or len(atoms)!=2 or int(atoms[0])!=int(atoms[1]):
            continue
        ia=int(atoms[0])
        if ia<0 or ia>=len(nuclei):
            continue
        pos=np.asarray(getattr(cp,"position",[]),float)
        if pos.shape!=(3,) or not np.all(np.isfinite(pos)):
            continue
        gn=float(getattr(cp,"gradient_norm",np.inf))
        disp=float(np.linalg.norm(pos-nuclei[ia]))
        # Stationarity tolerance: the gradient criterion, or the gradient produced by a
        # displacement of cp_newton_step_tol bohr on the curvature scale of this
        # attractor (heavy nuclei have |lambda| ~ 1e5-1e9 au; see _newton_cp_batch).
        try:
            lam=float(np.min(np.abs(np.asarray(getattr(cp,"eigenvalues",[]),float))))
        except Exception:
            lam=0.0
        gtol=max(float(getattr(args,"cp_newton_strict_grad",1e-10)),
                 float(getattr(args,"cp_newton_step_tol",1e-11))*(lam if np.isfinite(lam) else 0.0))
        rec={"atom":ia,"position":pos.tolist(),"gradient_norm":gn,"stationarity_tolerance":gtol,
             "nuclear_displacement":disp,"source":"canonical_NCP_inventory",
             "physical_nucleus":nuclei[ia].tolist()}
        candidates.setdefault(ia,[]).append(rec)
    missing=[ia for ia in range(len(nuclei)) if ia not in candidates]
    if missing and strict:
        raise RuntimeError(
            f"Canonical NACP endpoint registry incomplete: missing_atoms={[int(a)+1 for a in missing]} "
            f"(1-based) natm={len(nuclei)}.  No density maximum was found near these nuclei: their "
            "attractor has merged with a neighbouring bond CP (fold catastrophe), so the atom has no "
            "QTAIM basin of its own.  This happens for strongly positive hydrogen with small basis "
            "sets (cations, H bound to F/O); a larger basis set with tighter s functions restores "
            "the attractor.")
    records=[]; positions=nuclei.copy()
    for ia in range(len(nuclei)):
        opts=candidates.get(ia,[])
        if opts:
            opts=sorted(opts,key=lambda r:(float(r["gradient_norm"]),float(r["nuclear_displacement"])))
            rec=opts[0]
            if strict and (not np.isfinite(rec["gradient_norm"]) or rec["gradient_norm"]>float(rec["stationarity_tolerance"])):
                raise RuntimeError(f"Canonical NACP endpoint {ia} is not stationary: gradient_norm={rec['gradient_norm']:.3e}")
            positions[ia]=np.asarray(rec["position"],float)
        else:
            rec={"atom":ia,"position":nuclei[ia].tolist(),"gradient_norm":None,
                 "nuclear_displacement":0.0,"source":"PHYSICAL_NUCLEUS_FALLBACK_NONSTRICT_ONLY",
                 "physical_nucleus":nuclei[ia].tolist()}
        records.append(rec)
    limits=_qtaim_capture_radius_limits_from_cps(positions,cps)
    registry={"schema":"qtaim-canonical-nuclear-attractor-registry-v1","strict":bool(strict),
              "natm":int(len(nuclei)),"physical_nuclei":nuclei.tolist(),
              "attractor_positions":positions.tolist(),"records":records,"missing_atoms":missing,
              "authority":"NACP_FOR_GRADRHO_PATH_END_POINTS",
              "capture_radius_limits":[float(x) if np.isfinite(x) else None for x in limits],
              "capture_radius_limit_rule":"0.5 x distance from the attractor to the nearest other critical point or attractor"}
    args._qtaim_nuclear_attractor_registry=registry
    try:
        tight=[(int(i),float(x)) for i,x in enumerate(limits) if np.isfinite(x) and x<float(getattr(args,"grid_trust_radius",0.23))]
        if tight:
            log("QTAIM capture spheres limited by nearby critical points (bohr): "
                +", ".join(f"attractor {i+1}: {x:.4f}" for i,x in tight),"QTAIM")
    except Exception:
        pass
    return positions,registry


def _qtaim_capture_radius_limits_from_cps(positions, cps):
    """Largest safe capture radius of every attractor, from the critical-point inventory.

    A gradient path is labelled by the attractor whose capture sphere it enters, so each
    sphere must lie inside its own basin.  Every interatomic surface passes through a bond
    CP, ring and cage CPs lie on surfaces as well, and two capture spheres must not touch:
    half the distance from the attractor to the nearest other critical point or attractor
    is therefore a safe radius.  The bound matters when an attractor lies close to a
    saddle.  In H3O+ (x2c-SVPall) the hydrogen attractor sits 0.125 bohr from the nucleus,
    towards oxygen, and only 0.185 bohr from the O-H bond CP: a 0.23 bohr capture sphere
    would contain the bond CP and label oxygen paths that pass near it as hydrogen.
    Returns +inf where nothing is known."""
    P=np.asarray(positions,float).reshape(-1,3)
    n=len(P)
    lim=np.full(n,np.inf)
    if n==0:
        return lim
    if n>1:
        dp=np.linalg.norm(P[:,None,:]-P[None,:,:],axis=2)
        dp[np.arange(n),np.arange(n)]=np.inf
        lim=np.minimum(lim,0.5*dp.min(axis=1))
    for c in list(cps or []):
        try:
            x=np.asarray(getattr(c,"position",None),float).reshape(3)
        except Exception:
            continue
        if not np.all(np.isfinite(x)):
            continue
        owner=-1
        if str(getattr(c,"cp_type",""))=="NCP":
            atoms=getattr(c,"atoms",None)
            if atoms is not None and len(atoms)>0:
                owner=int(atoms[0])
        d=np.linalg.norm(P-x[None,:],axis=1)
        if 0<=owner<n:
            d[owner]=np.inf          # an attractor's own maximum
        # a CP within 0.01 bohr of an attractor is core structure of that atom (the
        # maximum shell around a finite heavy nucleus lies below 1e-3 bohr), not a
        # boundary of its basin; it must not shrink the capture sphere to that scale
        d[d<1.0e-2]=np.inf
        lim=np.minimum(lim,0.5*d)
    return lim


def _qtaim_capture_radius_limit_selftest(strict=True):
    """Capture spheres stay clear of nearby CPs (H3O+ geometry: attractor 0.185 bohr from a BCP)."""
    from types import SimpleNamespace as _NS
    nuc=np.array([[0.0,0.0,0.20787],[0.0,1.79524,-0.55369]])
    att=np.array([[0.0,0.0,0.20785],[0.0,1.67881,-0.50868]])      # H attractor 0.125 bohr off its nucleus
    cps=[_NS(cp_type="NCP",atoms=(0,0),position=att[0].tolist()),
         _NS(cp_type="NCP",atoms=(1,1),position=att[1].tolist()),
         _NS(cp_type="BCP",atoms=(0,1),position=[0.0,1.50732,-0.43967])]
    lim=_qtaim_capture_radius_limits_from_cps(att,cps)
    d_h=float(np.linalg.norm(att[1]-np.asarray(cps[2].position)))
    d_o=float(np.linalg.norm(att[0]-np.asarray(cps[2].position)))
    args=_NS(attractor_radius=0.03,grid_trust_radius=0.23,
             _qtaim_nuclear_attractor_registry={"attractor_positions":att.tolist(),
                                                 "capture_radius_limits":[float(x) for x in lim]})
    r23=_qtaim_endpoint_capture_radii(att,0.23,args)
    r03=_qtaim_endpoint_capture_radii(att,0.03,args)
    r_off=_qtaim_endpoint_capture_radii(att,0.23,_NS(attractor_radius=0.03,qtaim_capture_radius_cp_limit=False))
    checks={
        "h_limit_is_half_bcp_distance":abs(float(lim[1])-0.5*d_h)<1e-12,
        "o_limit_is_half_bcp_distance":abs(float(lim[0])-0.5*d_o)<1e-12,
        "h_sphere_excludes_bcp":bool(r23[1]<d_h),
        "large_request_clamped":bool(abs(r23[1]-0.5*d_h)<1e-12),
        "small_request_kept":bool(np.allclose(r03,0.03)),
        "limit_can_be_disabled":bool(np.allclose(r_off,0.23)),
        "nucleus_offset_not_counted":bool(np.isfinite(lim[1]) and lim[1]>0.05),
        # a core-structure CP 5e-4 bohr from a (heavy) attractor does not shrink its sphere
        "core_cp_ignored":bool(abs(float(_qtaim_capture_radius_limits_from_cps(
            att,cps+[_NS(cp_type="RCP",atoms=None,position=(att[0]+[0.0,0.0,5.0e-4]).tolist())])[0])-float(lim[0]))<1e-12),
    }
    ok=all(checks.values())
    rec={"status":"PASS" if ok else "FAIL","checks":checks,"limits":[float(x) for x in lim],
         "d_attractor_bcp":[d_o,d_h],"nuclear_offset":float(np.linalg.norm(att[1]-nuc[1]))}
    if strict and not ok:
        raise RuntimeError(f"capture-radius limit self-test failed: {rec}")
    return rec


def _qtaim_adaptive_sphere_quadrature_selftest(strict=True):
    """Spherical-triangle rule and adaptive refinement on analytic integrands.

    Checks the solid angle and two zonal moments with the base rule, and the integral of
    f = sqrt(max(0, u.n - 0.3)) (a square-root kink on a circle, the shape of the
    integrand of a re-entered basin at a tangency): exact 2 pi (2/3) 0.7^1.5."""
    R=_qtaim_label_proaim_generic_rotation()
    tris=[T@R.T for T in _qtaim_icosahedral_triangles(2)]
    D=[]; W=[]
    for T in tris:
        d,w=_qtaim_spherical_triangle_rule(T); D.append(d); W.append(w)
    D=np.concatenate(D); W=np.concatenate(W)
    nvec=np.array([0.3,-0.5,0.81]); nvec/=np.linalg.norm(nvec)
    c=D@nvec
    c0=0.3; exact=2.0*np.pi*(2.0/3.0)*(1.0-c0)**1.5
    def ev(Dd,Wd,tag):
        cc=Dd@nvec
        return np.sqrt(np.maximum(0.0,cc-c0)),np.zeros(len(Dd)),[bool(x) for x in cc>c0]
    base=float(W@np.sqrt(np.maximum(0.0,c-c0)))
    r=_qtaim_adaptive_sphere_quadrature(ev,base_level=2,max_depth=8,max_rays=200000,target=1.0e-4,rotation=R)
    def ev_smooth(Dd,Wd,tag):
        cc=Dd@nvec
        return 1.0+0.3*cc*cc,np.zeros(len(Dd)),[bool(x) for x in cc>c0]
    rs=_qtaim_adaptive_sphere_quadrature(ev_smooth,base_level=2,max_depth=8,max_rays=200000,target=1.0e-5,rotation=R)
    checks={
        "solid_angle":abs(float(np.sum(W))-4.0*np.pi)<1.0e-5,
        "second_moment":abs(float(W@c**2)-4.0*np.pi/3.0)<1.0e-5,
        "fourth_moment":abs(float(W@c**4)-4.0*np.pi/5.0)<1.0e-5,
        "children_tile_parent":all(abs(sum(float(np.sum(_qtaim_spherical_triangle_rule(C)[1]))
                                           for C in _qtaim_spherical_triangle_split(T))
                                       -float(np.sum(_qtaim_spherical_triangle_rule(T)[1])))<1.0e-5 for T in tris[:8]),
        "kink_base_error_large":abs(base-exact)>1.0e-3,
        "kink_adaptive_error":abs(r["value"]-exact)<5.0e-5,
        "kink_estimate_covers_error":r["error_estimate"]>=abs(r["value"]-exact),
        "seam_without_kink_stops_early":rs["depth"]<=2 and abs(rs["value"]-(4.0*np.pi+0.4*np.pi))<2.0e-5,
    }
    ok=all(checks.values())
    rec={"status":"PASS" if ok else "FAIL","checks":checks,"base_error":base-exact,
         "adaptive_error":r["value"]-exact,"adaptive_estimate":r["error_estimate"],"adaptive_rays":r["rays"],
         "adaptive_depth":r["depth"],"smooth_error":rs["value"]-(4.0*np.pi+0.4*np.pi),"smooth_rays":rs["rays"]}
    if strict and not ok:
        raise RuntimeError(f"adaptive spherical quadrature self-test failed: {rec}")
    return rec


def _qtaim_beta_sphere_radial_rule_selftest(strict=True):
    """Beta-sphere radial rule on hydrogen-like core densities, Z = 1...118.

    rho = exp(-2 Z r) has the steepest radial variation of any shell of the atom; its
    integral over [0, beta] is known in closed form, so the rule is checked where a single
    Gauss-Legendre rule fails (heavy cores, small and large beta)."""
    worst=0.0; worst_case=None
    for Z in (1,10,36,54,80,92,118):
        a=2.0*float(Z)
        for beta in (0.05,0.2,0.8,2.0):
            r,w=_qtaim_beta_sphere_radial_nodes(beta,20)
            num=float(np.dot(w,np.exp(-a*r)))
            # int_0^b r^2 e^{-a r} dr
            ab=a*beta
            exact=(2.0-np.exp(-ab)*(ab*ab+2.0*ab+2.0))/a**3
            err=abs(num-exact)/max(exact,1e-300)
            if err>worst:
                worst=float(err); worst_case={"Z":int(Z),"beta":float(beta),"rel_error":float(err)}
    ok=bool(worst<1e-10)
    rec={"status":"PASS" if ok else "FAIL","worst_relative_error":float(worst),"worst_case":worst_case,
         "rule":QTAIM_BETA_SPHERE_RADIAL_RULE}
    if strict and not ok:
        raise RuntimeError(f"beta-sphere radial rule self-test failed: {rec}")
    return rec


def _qtaim_endpoint_capture_radii(endpoint_positions, requested, args):
    """Capture radius of every attractor: the requested value, never above the safe limit.

    `requested` may be a scalar or one radius per attractor.  The limits come from the
    canonical attractor registry (see _qtaim_capture_radius_limits_from_cps); without a
    registry the requested radii are returned unchanged."""
    P=np.asarray(endpoint_positions,float).reshape(-1,3)
    r=np.asarray(requested if requested is not None else getattr(args,"attractor_radius",0.03),float).ravel()
    r=np.full(len(P),float(r[0])) if r.size!=len(P) else r.astype(float).copy()
    if not bool(getattr(args,"qtaim_capture_radius_cp_limit",True)):
        return r
    reg=getattr(args,"_qtaim_nuclear_attractor_registry",None)
    if isinstance(reg,dict):
        lim=reg.get("capture_radius_limits")
        if isinstance(lim,(list,tuple)) and len(lim)==len(P):
            L=np.asarray([np.inf if v is None else float(v) for v in lim],float)
            r=np.minimum(r,L)
    return r

def _qtaim_endpoint_positions(nuclei, args, *, strict=None):
    """Return canonical NACP positions for GradRho path termination."""
    if strict is None:
        strict=bool(getattr(args,"strict",False))
    reg=getattr(args,"_qtaim_nuclear_attractor_registry",None)
    if isinstance(reg,dict):
        pos=np.asarray(reg.get("attractor_positions",[]),float)
        if pos.shape==(len(nuclei),3) and np.all(np.isfinite(pos)):
            missing=list(reg.get("missing_atoms",[]))
            if strict and missing:
                raise RuntimeError(f"Canonical NACP endpoint registry has missing atoms: {missing}")
            return pos
    if strict:
        raise RuntimeError("Canonical NACP endpoint registry is required before strict GradRho tracing")
    return np.asarray(nuclei,float)

def nearest_attractor(x, nuclei, args):
    """Distance to and index of the closest nuclear attractor (NACP position when known)."""
    endpoints=_qtaim_endpoint_positions(nuclei,args)
    d=np.linalg.norm(endpoints-np.asarray(x)[None,:],axis=1)
    k=int(np.argmin(d))
    return float(d[k]),k


def _ias_perf_reset(args, label=None):
    """Reset the IAS performance counters stored on the namespace (profiling only)."""
    args._ias_perf_active=True
    args._ias_perf_label=label
    args._ias_perf_counters={
        "gradient_batches":0,
        "gradient_points":0,
        "rk45_steps":0,
        "rk45_rejected_steps":0,
        "rk45_field_errors":0,
        "zero_flux_evaluations":0,
        "zero_flux_gradient_points":0,
        "fast_path_attempts":0,
        "fast_path_accepts":0,
        "fast_path_rejects":0,
        "fallback_attempts":0,
        "fallback_accepts":0,
        "boundary_bisection_iterations":0,
        "edge_local_root_attempts":0,
        "edge_local_root_accepts":0,
        "edge_local_root_rejects":0,
        "rk2_candidate_attempts":0,
        "rk2_candidate_accepts":0,
        "rk2_candidate_rejects":0,
        "rk2_candidate_bisection_steps":0,
        "rk45_batch_calls":0,
        "rk45_batch_points":0,
        "rk45_batch_wall_seconds":0.0,
        "ray_endpoint_batch_points":0,
        "ray_endpoint_batch_wall_seconds":0.0,
        "ray_endpoint_batch_scalar_fallbacks":0,
    }


def _ias_perf_bump(args, key, value=1):
    """Increment an IAS performance counter when profiling is active."""
    if not bool(getattr(args,"_ias_perf_active",False)):
        return
    c=getattr(args,"_ias_perf_counters",None)
    if c is None:
        return
    c[key]=int(c.get(key,0))+int(value)


def _ias_perf_snapshot(args):
    """Copy of the IAS performance counters."""
    return dict(getattr(args,"_ias_perf_counters",{}) or {})


def _ias_gradient_values(field, coords, args):
    """Contract-checked (rho, grad rho) evaluation used by the IAS tracer (counted)."""
    arr=_qtaim_normalize_field_points(coords, "IAS.gradient_values")
    _ias_perf_bump(args,"gradient_batches",1)
    _ias_perf_bump(args,"gradient_points",len(arr))
    try:
        rho,grad=_qtaim_eval_gradient(field,arr,"IAS.gradient_values")
    except QTAIMFieldContractError:
        raise
    except Exception:
        # Preserve physical/evaluator failures (e.g. non-finite density) as their
        # original exception class.  Only cardinality/shape/type violations are
        # hard field-contract failures.
        raise
    if rho.shape!=(len(arr),) or grad.shape!=(len(arr),3):
        _qtaim_field_contract_raise("IAS.gradient_values.post",arr,rho,grad)
    return rho,grad


def _ias_assert_batch_lane_contract(context, coords, rho, grad, lane_ids,
                                    *, iteration=None, stage=None):
    """Enforce the IAS point-major/lane-identity invariant.

    For a batched RK stage, every input lane must produce exactly one rho and
    one 3-vector gradient, with no silent filtering/reordering/dropping.
    This is a structural invariant, never a numerical tolerance.
    """
    arr=_qtaim_normalize_field_points(coords, context)
    lane=np.asarray(lane_ids,dtype=np.int64).reshape(-1)
    rho_arr=np.asarray(rho,float).reshape(-1)
    grad_arr=np.asarray(grad,float)
    n=int(len(arr))
    payload={
        "schema":"qtaim-ias-batch-field-contract-v1",
        "context":str(context),
        "iteration":None if iteration is None else int(iteration),
        "stage":None if stage is None else str(stage),
        "expected_lanes":n,
        "input_points":n,
        "rho_points":int(len(rho_arr)),
        "gradient_rows":int(grad_arr.shape[0]) if grad_arr.ndim>=1 else 0,
        "gradient_shape":tuple(grad_arr.shape),
        "lane_ids":lane.tolist(),
        "lane_id_count":int(len(lane)),
        "lane_id_unique":bool(len(lane)==len(np.unique(lane))),
        "coords_finite":bool(np.all(np.isfinite(arr))) if arr.size else True,
        "rho_finite_count":int(np.count_nonzero(np.isfinite(rho_arr))),
        "gradient_finite_rows":int(np.count_nonzero(np.all(np.isfinite(grad_arr),axis=1))) if grad_arr.ndim==2 and grad_arr.shape[1]==3 else 0,
    }
    bad = (
        n != len(lane)
        or rho_arr.shape != (n,)
        or grad_arr.shape != (n,3)
        or not payload["lane_id_unique"]
        or not np.all(np.isfinite(arr))
        or not np.all(np.isfinite(rho_arr))
        or not np.all(np.isfinite(grad_arr))
    )
    if bad:
        # Emit a machine-readable fatal diagnostic before raising. The helper never
        # mutates the data to make the contract pass.
        try:
            log("IAS BATCH FIELD CONTRACT VIOLATION: " + json.dumps(payload, sort_keys=True),
                "FATAL")
        except Exception:
            pass
        raise QTAIMFieldContractError(str(payload))
    return arr, rho_arr, grad_arr, lane


def _ias_gradient_values_stage(field, coords, lane_ids, args, *, iteration, stage):
    """Field-evaluate one RK stage without allowing lane loss or silent reordering."""
    arr=_qtaim_normalize_field_points(coords, f"IAS.{stage}")
    lane=np.asarray(lane_ids,dtype=np.int64).reshape(-1)
    if len(lane) != len(arr):
        raise QTAIMFieldContractError(
            f"IAS stage input lane mismatch: stage={stage} iteration={iteration} "
            f"points={len(arr)} lanes={len(lane)} lane_ids={lane.tolist()}"
        )
    try:
        rho,grad=_ias_gradient_values(field,arr,args)
    except Exception as exc:
        if isinstance(exc,QTAIMFieldContractError):
            raise
        raise RuntimeError(
            f"IAS field evaluation failed at stage={stage} iteration={iteration} "
            f"lanes={lane.tolist()}: {type(exc).__name__}: {exc}"
        ) from exc
    return _ias_assert_batch_lane_contract(
        f"IAS.{stage}", arr, rho, grad, lane, iteration=iteration, stage=stage
    )


def _normalized_gradient_batch(field, coords, args):
    """rho and the unit gradient grad rho / |grad rho| at a block of points.

    Raises FloatingPointError if the gradient vanishes or is not finite (the path
    direction would be undefined).
    """
    rho,grad=_ias_gradient_values(field,coords,args)
    g=np.asarray(grad,float)
    norms=np.linalg.norm(g,axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms<=0.0):
        raise FloatingPointError("undefined/zero density gradient")
    return np.asarray(rho,float), g/norms[:,None]


def dp45_step(field, x, h, args, g0=None, return_last_stage=False):
    """Dormand-Prince 5(4) step with one vectorized gradient batch for k2..k7."""
    x=np.asarray(x,float)
    if g0 is None:
        _,g0_arr=_normalized_gradient_batch(field,x,args)
        k1=np.asarray(g0_arr[0],float)
    else:
        g0=np.asarray(g0,float)
        gn=float(np.linalg.norm(g0))
        if not np.isfinite(gn) or gn<=0.0:
            raise FloatingPointError("undefined/zero density gradient")
        k1=g0/gn

    # k2 depends only on k1.
    p2=x+h*(1/5)*k1
    # k3 depends on k1 and k2, so obtain k2 first; k3..k7 then form sequentially.
    _,g2=_normalized_gradient_batch(field,p2,args)
    k2=g2[0]

    p3=x+h*(3/40*k1 + 9/40*k2)
    p4=x+h*(44/45*k1 - 56/15*k2)  # temporary, k3 supplied below
    # The following stage construction must remain sequential in RK; however the
    # field evaluator can evaluate multiple candidate stage points in a single batch
    # only when all stage coefficients are known. Therefore we build k3 separately,
    # then k4..k7 in one batched pass is impossible because k4->k5->k6->k7 are dependent.
    # We keep the mathematical sequence but count each call; the major speedup comes
    # from reusing k1 and the cached einsum path. A separate fully batched RK engine
    # would require changing the adaptive controller and is deliberately not mixed here.
    _,g3=_normalized_gradient_batch(field,p3,args)
    k3=g3[0]

    p4=x+h*(44/45*k1 - 56/15*k2 + 32/9*k3)
    _,g4=_normalized_gradient_batch(field,p4,args)
    k4=g4[0]

    p5=x+h*(19372/6561*k1 - 25360/2187*k2 + 64448/6561*k3 - 212/729*k4)
    _,g5=_normalized_gradient_batch(field,p5,args)
    k5=g5[0]

    p6=x+h*(9017/3168*k1 - 355/33*k2 + 46732/5247*k3 + 49/176*k4 - 5103/18656*k5)
    _,g6=_normalized_gradient_batch(field,p6,args)
    k6=g6[0]

    p7=x+h*(35/384*k1 + 500/1113*k3 + 125/192*k4 - 2187/6784*k5 + 11/84*k6)
    _,g7=_normalized_gradient_batch(field,p7,args)
    k7=g7[0]

    y5=x+h*(DP_B5[0]*k1 + DP_B5[2]*k3 + DP_B5[3]*k4 + DP_B5[4]*k5 + DP_B5[5]*k6)
    y4=x+h*(DP_B4[0]*k1 + DP_B4[2]*k3 + DP_B4[3]*k4 + DP_B4[4]*k5 + DP_B4[5]*k6 + DP_B4[6]*k7)
    _ias_perf_bump(args,"rk45_steps",1)
    if return_last_stage:
        return y5,y4,k7
    return y5,y4


def _qtaim_near_known_non_nuclear_cp(x, args, max_distance=0.05):
    """Return the nearest non-nuclear CP from the certified inventory, if any.

    A small gradient alone is not evidence that a grid point is a critical point:
    low-density/tail regions can have small gradients far from any stationary point.
    Critical classification therefore requires proximity to the independently
    validated CP inventory.
    """
    cps = getattr(args, "_qtaim_cps_cache", None)
    if not cps:
        return None, float("inf")
    xx = np.asarray(x, float)
    best = None
    best_d = float("inf")
    try:
        for c in cps:
            if str(getattr(c, "cp_type", "")) == "NCP":
                continue
            pos = np.asarray(getattr(c, "position", None), float)
            if pos.shape != (3,) or not np.all(np.isfinite(pos)):
                continue
            d = float(np.linalg.norm(xx - pos))
            if d < best_d:
                best_d = d
                best = c
    except Exception:
        return None, float("inf")
    if best is None or best_d > float(max_distance):
        return None, best_d
    return best, best_d


def _qtaim_seed_capture_batch(coords, rho_values, grads, travel, args, seed_tree=None,
                              seed_coords=None, seed_labels=None, seed_rho=None):
    """Vectorized candidate generation for continuous capture into assigned grid seeds.

    The travel-distance gate follows Chevreau/Pilme's Dcomp concept: do not classify a
    starting point from proximity alone. The current path position must have advanced
    far enough, and multiple nearby assigned grid nodes must support the same basin.
    """
    x=np.asarray(coords,float); rr=np.asarray(rho_values,float).ravel(); gg=np.asarray(grads,float)
    tr=np.asarray(travel,float).ravel(); n=len(x); out=[None]*n
    if n==0 or not bool(getattr(args,"qtaim_trace_seed_capture",True)):
        return out
    tree=seed_tree if seed_tree is not None else getattr(args,"_qtaim_seed_tree",None)
    sc=np.asarray(seed_coords if seed_coords is not None else getattr(args,"_qtaim_seed_coords",np.empty((0,3))),float)
    sl=np.asarray(seed_labels if seed_labels is not None else getattr(args,"_qtaim_seed_labels",np.empty(0,np.int32)),np.int32)
    sr=np.asarray(seed_rho if seed_rho is not None else getattr(args,"_qtaim_seed_rho",np.empty(0)),float)
    if tree is None or len(sc)==0 or len(sl)!=len(sc) or len(sr)!=len(sc): return out
    radius=max(1e-4,float(getattr(args,"qtaim_trace_seed_capture_radius",0.45)))
    k=max(2,min(int(getattr(args,"qtaim_trace_seed_capture_k",12)),len(sc)))
    qd,qi=tree.query(x,k=k,distance_upper_bound=radius)
    if k==1: qd=qd[:,None]; qi=qi[:,None]
    qd=np.asarray(qd,float); qi=np.asarray(qi,np.int64)
    cos_min=float(getattr(args,"qtaim_trace_seed_capture_cosine_min",0.60))
    rho_eps=float(getattr(args,"qtaim_trace_seed_capture_rho_eps",1e-14))
    min_same=max(1,int(getattr(args,"qtaim_trace_seed_capture_min_same_label",2)))
    margin=max(0.0,float(getattr(args,"qtaim_trace_seed_capture_margin",0.10)))
    dcomp=max(0.0,float(getattr(args,"qtaim_trace_seed_capture_dcomp_bohr",0.40)))
    for i in range(n):
        if not np.isfinite(tr[i]) or tr[i] < dcomp: continue
        g=gg[i]; gn=float(np.linalg.norm(g))
        if not np.isfinite(gn) or gn<=1e-14 or not np.isfinite(rr[i]): continue
        candidates=[]
        for d,j in zip(np.atleast_1d(qd[i]),np.atleast_1d(qi[i])):
            if not np.isfinite(d) or d<=1e-12 or j<0 or j>=len(sc): continue
            lab=int(sl[j])
            if lab<0: continue
            dr=float(sr[j]-rr[i])
            if not np.isfinite(dr) or dr<=rho_eps: continue
            disp=sc[j]-x[i]; dn=float(np.linalg.norm(disp))
            if dn<=1e-12: continue
            c=float(np.dot(g,disp)/max(gn*dn,1e-30))
            if c<cos_min: continue
            candidates.append((lab,float(c*dr/max(dn,1e-8)),float(d),int(j),float(c),dr))
        if not candidates: continue
        by_label={}
        for item in candidates: by_label.setdefault(item[0],[]).append(item)
        ranked=[]
        for lab,arr in by_label.items():
            arr=sorted(arr,key=lambda z:z[1],reverse=True)
            ranked.append((sum(z[1] for z in arr),len(arr),arr[0],lab,arr))
        ranked.sort(key=lambda z:z[0],reverse=True)
        best=ranked[0]; second=ranked[1][0] if len(ranked)>1 else 0.0
        if best[1] < min_same: continue
        if second>0.0 and best[0] < (1.0+margin)*second: continue
        out[i]={"label":int(best[3]),"seed_index":int(best[2][3]),"distance":float(best[2][2]),
                "cosine":float(best[2][4]),"density_gain":float(best[2][5]),
                "same_label_seeds":int(best[1]),"score":float(best[0]),
                "candidate_count":int(len(candidates)),"method":"continuous_capture_to_authoritative_seed_batch",
                "dcomp_bohr":float(dcomp)}
    return out

def _qtaim_seed_capture_candidate(x, rho_value, grad, args, seed_tree=None, seed_coords=None, seed_labels=None, seed_rho=None):
    """Return an authoritative basin seed capture if the continuous ascent is safely entering
    the neighborhood of an already assigned grid point.

    This is the key performance path derived from Tang-Sanville-Henkelman: a continuous
    ascent does not need to be integrated all the way to the nucleus once it reaches an
    already assigned seed. Unlike a pure nearest-neighbor shortcut, capture requires:
      * an uphill density step to the seed;
      * gradient/displacement directional alignment;
      * multiple nearby seeds carrying the same basin when available;
      * separation from competing basin labels.
    """
    if not bool(getattr(args, "qtaim_trace_seed_capture", True)):
        return None
    tree = seed_tree
    sc = seed_coords
    sl = seed_labels
    sr = seed_rho
    if tree is None:
        tree = getattr(args, "_qtaim_seed_tree", None)
    if sc is None:
        sc = getattr(args, "_qtaim_seed_coords", None)
    if sl is None:
        sl = getattr(args, "_qtaim_seed_labels", None)
    if sr is None:
        sr = getattr(args, "_qtaim_seed_rho", None)
    if tree is None or sc is None or sl is None or sr is None or len(sc) == 0:
        return None
    x = np.asarray(x, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64).reshape(3)
    gn = float(np.linalg.norm(g))
    if not np.all(np.isfinite(x)) or not np.isfinite(rho_value) or not np.isfinite(gn) or gn <= 1e-14:
        return None
    radius = max(1e-4, float(getattr(args, "qtaim_trace_seed_capture_radius", 0.24)))
    k = max(2, min(int(getattr(args, "qtaim_trace_seed_capture_k", 8)), len(sc)))
    try:
        dd, ii = tree.query(x, k=k, distance_upper_bound=radius)
    except Exception:
        return None
    dd = np.atleast_1d(np.asarray(dd, dtype=np.float64))
    ii = np.atleast_1d(np.asarray(ii, dtype=np.int64))
    candidates = []
    rho_eps = float(getattr(args, "qtaim_trace_seed_capture_rho_eps", 1e-14))
    cos_min = float(getattr(args, "qtaim_trace_seed_capture_cosine_min", 0.60))
    for d, j in zip(dd, ii):
        if not np.isfinite(d) or d <= 1e-12 or j < 0 or j >= len(sc):
            continue
        lab = int(sl[j])
        if lab < 0:
            continue
        drho = float(sr[j] - rho_value)
        if not np.isfinite(drho) or drho <= rho_eps:
            continue
        disp = np.asarray(sc[j], dtype=np.float64) - x
        dn = float(np.linalg.norm(disp))
        if dn <= 1e-12:
            continue
        cos = float(np.dot(g, disp) / max(gn * dn, 1e-30))
        if cos < cos_min:
            continue
        score = float(cos * drho / max(dn, 1e-8))
        candidates.append((lab, float(score), float(d), int(j), float(cos), drho))
    if not candidates:
        return None
    # Aggregate by basin label rather than accepting a single nearest point. This
    # suppresses captures that sit across an IAS from another assigned seed.
    by_label = {}
    for item in candidates:
        by_label.setdefault(item[0], []).append(item)
    ranked = []
    for lab, arr in by_label.items():
        arr_sorted = sorted(arr, key=lambda q: q[1], reverse=True)
        ranked.append((sum(q[1] for q in arr_sorted), len(arr_sorted), arr_sorted[0], lab, arr_sorted))
    ranked.sort(key=lambda q: q[0], reverse=True)
    best = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else 0.0
    min_same = max(1, int(getattr(args, "qtaim_trace_seed_capture_min_same_label", 2)))
    margin = max(0.0, float(getattr(args, "qtaim_trace_seed_capture_margin", 0.10)))
    if best[1] < min_same:
        return None
    if second_score > 0.0 and best[0] < (1.0 + margin) * second_score:
        return None
    return {
        "label": int(best[3]),
        "seed_index": int(best[2][3]),
        "distance": float(best[2][2]),
        "cosine": float(best[2][4]),
        "density_gain": float(best[2][5]),
        "same_label_seeds": int(best[1]),
        "score": float(best[0]),
        "candidate_count": int(len(candidates)),
        "method": "continuous_capture_to_authoritative_seed",
    }


def _qtaim_auto_open_ray_local_partition_witness(
    field, atom, ray_indices, directions, beta, rwork, ias_extent, mol, args,
    *, state_fp="unknown-state", mesh_fp="unknown-mesh"
):
    """Evidence-driven endpoint family witness for finite-IAS zero-crossing rays.

    This is an implementation-level analogue of the published off-grid
    QCT strategy: use density-ordered/cellular gradient-ascent classification
    only where the explicit IAS has no crossing and the radial work domain
    extends beyond the represented IAS.  It never creates a boundary and never
    assigns by proximity alone.

    For each selected zero-crossing ray we evaluate deterministic fractions of
    the interval from the IAS represented extent toward R_work.  All resolved
    labels must equal the starting atom and no unresolved/different-atom label
    may occur.  The result is a routing certificate; strict scientific closure
    is still required downstream.
    """
    ids=np.asarray(ray_indices,dtype=np.int64).ravel()
    dirs=np.asarray(directions,float)
    if len(ids)==0:
        return {
            "schema":"qtaim-auto-local-open-ray-witness-v1","status":"NO_INPUT",
            "atom":int(atom),"input_rays":0,"resolved":0,"same_atom":0,
            "different_atom":0,"unresolved":0,"fractions":[],
            "PASS":True,"method":"cellular_neargrid_dcomp_challenge_then_rk45_recovery_only"
        }
    if dirs.ndim!=2 or dirs.shape[1]!=3 or len(dirs)<int(np.max(ids))+1:
        return {
            "schema":"qtaim-auto-local-open-ray-witness-v1","status":"INVALID_INPUT",
            "atom":int(atom),"input_rays":int(len(ids)),"resolved":0,
            "same_atom":0,"different_atom":0,"unresolved":int(len(ids)),
            "fractions":[],"PASS":False,"method":"cellular_neargrid_dcomp_challenge_then_rk45_recovery_only"
        }
    try:
        extent=float(ias_extent)
        rw=float(rwork); bb=float(beta)
        start_r=max(bb,extent)
        if not (np.isfinite(start_r) and np.isfinite(rw) and rw>start_r+1e-10):
            return {
                "schema":"qtaim-auto-local-open-ray-witness-v1","status":"NO_TAIL_DOMAIN",
                "atom":int(atom),"input_rays":int(len(ids)),"resolved":0,
                "same_atom":0,"different_atom":0,"unresolved":0,
                "fractions":[],"PASS":True,"method":"none_needed"
            }
        # Cheap -> medium -> expensive witness policy.
        # Stage 1: only one batched endpoint at R_work for every zero-hit ray.
        # Stage 2: only rays that are still same-atom/unresolved receive one
        # interior probe. Different-atom evidence escalates immediately to the
        # existing exact bracket/capture route.
        rw=float(rwork)
        # Put the second probe strictly inside the unrepresented IAS->R_work tail.
        tail_start=max(bb, extent)
        interior_r=tail_start + 0.5*(rw-tail_start)
        if interior_r <= bb + 1e-10 or interior_r >= rw - 1e-10:
            interior_r=bb + 0.5*(rw-bb)
        stage_plan=[("RWORK",rw,ids.copy())]
        coords=[]; meta_rows=[]
        for rid in ids.tolist():
            u=np.asarray(dirs[int(rid)],float); un=float(np.linalg.norm(u))
            if not np.isfinite(un) or un<=1e-15:
                coords.append(np.array([np.nan,np.nan,np.nan])); meta_rows.append((int(rid),"RWORK",rw,len(coords)-1))
            else:
                u=u/un; coords.append(np.asarray(mol.atom_coord(int(atom)),float)+rw*u); meta_rows.append((int(rid),"RWORK",rw,len(coords)-1))
        coords=np.asarray(coords,float)

        witness_args=_qtaim_clone_namespace(args)
        witness_args._qtaim_auto_local_open_ray_witness=True
        # preserve the proven local-witness hierarchy while separating
        # accelerator challenge from authoritative resolution. The first pass is cheap:
        #   persistent/in-memory cellular cache -> near-grid -> bounded Dcomp/Silvi-RK2.
        # Only lanes still unresolved after those evidence layers are promoted to the
        # existing batched RK45 authority, and only for this zero-IAS-hit subset.
        # The critical optimization is that the witness may READ a compatible
        # persistent/legacy seed cache even when the parent namespace has not already
        # loaded it in memory, but it is never allowed to BUILD a new global 3-D
        # seed grid as a side effect of probing one atom's zero-hit rays.
        _parent_seed_cache=getattr(args,"_qtaim_ray_cellular_seed_cache",None)
        if isinstance(_parent_seed_cache,dict):
            witness_args._qtaim_ray_cellular_seed_cache=_parent_seed_cache
            witness_args._qtaim_ray_cellular_seed_state_hash=getattr(args,"_qtaim_ray_cellular_seed_state_hash",None)
        # baseline witness remains cache-consumer-only. Once the caller
        # has already entered an explicit Problem-Atom recovery subset, the same
        # existing seed builder may construct its validated cellular cache exactly
        # once after all cache read-through attempts. This is the expensive stage
        # authorization supplied by concrete hard-ray evidence; it is never active
        # in the ordinary baseline pass.
        _recovery_subset_active=bool(getattr(args,"_qtaim_recovery_subset_mode",False))
        witness_args.qtaim_ray_cellular_seed_enabled=True
        witness_args._qtaim_ray_cellular_allow_seed_build=bool(_recovery_subset_active)
        witness_args.qtaim_ray_cellular_capture_enabled=True
        witness_args.qtaim_ray_endpoint_batch_enabled=True
        witness_args.qtaim_rk45_batch_enabled=True
        # The two witness probes remain accelerator challenges; any lanes that survive
        # both probes are explicitly promoted below to the authoritative RK45 classifier.
        witness_args.qtaim_trace_silvi_pathological_fallback=False
        witness_args.qtaim_ray_endpoint_batch_scalar_fallback=True
        witness_args.qtaim_ray_endpoint_batch_min_points=1
        witness_args.qtaim_ray_endpoint_batch_size=max(16,int(getattr(args,"qtaim_ias_auto_open_ray_local_batch_size",128)))
        witness_args.qtaim_ray_cellular_endpoint_validation_points=0
        cache_root=_qtaim_persistent_cache_root(witness_args,getattr(witness_args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
        cache_res={"npolar":max(1,int(len(ids))),"nazimuth":1}
        cache_key=_qtaim_endpoint_cache_key(witness_args,state_fp,int(atom),coords,mesh_fp,cache_res)
        results=_qtaim_cached_endpoint_load(witness_args,cache_root,cache_key,len(coords))
        if results is None:
            results=_qtaim_ray_trace_labels_batch(field,coords,mol,witness_args,authoritative_fallback=False)
            # Promote the shared scientific seed cache back to the parent namespace.
            # This is transport only: the seed cache is an accelerator artifact and
            # is validated/content-addressed independently of endpoint acceptance.
            if isinstance(getattr(witness_args,"_qtaim_ray_cellular_seed_cache",None),dict) and witness_args._qtaim_ray_cellular_seed_cache.get("enabled",False):
                args._qtaim_ray_cellular_seed_cache=witness_args._qtaim_ray_cellular_seed_cache
                args._qtaim_ray_cellular_seed_state_hash=getattr(witness_args,"_qtaim_ray_cellular_seed_state_hash",None)
            _qtaim_cached_endpoint_save(witness_args,cache_root,cache_key,results)

        def _decode(result):
            lab=-1; status="UNRESOLVED"; tr=None
            if result is not None:
                try:
                    lab=int(result[0]); tr=dict(result[1]) if isinstance(result[1],dict) else None
                    status=str((result[1] or {}).get("status","UNKNOWN"))
                except Exception:
                    lab=-1; status="UNRESOLVED"
            return lab,status,tr

        endpoint_by_ray={}
        for (rid,stage,rr,ci),result in zip(meta_rows,results if isinstance(results,list) else []):
            lab,status,tr=_decode(result)
            endpoint_by_ray[int(rid)]= {"fraction":1.0,"stage":stage,"label":lab,"status":status,"radius":float(rr),"trace":tr}

        # Stage 2 candidates: endpoint same-atom or unresolved.
        stage2_ids=[]
        different_rays=[]
        for rid in ids.tolist():
            row=endpoint_by_ray.get(int(rid),{})
            lab=int(row.get("label",-1))
            if lab>=0 and lab!=int(atom):
                different_rays.append(int(rid))
            else:
                stage2_ids.append(int(rid))

        interior_by_ray={}
        if stage2_ids:
            coords2=[]; meta2=[]
            for rid in stage2_ids:
                u=np.asarray(dirs[int(rid)],float); un=float(np.linalg.norm(u))
                if not np.isfinite(un) or un<=1e-15:
                    coords2.append(np.array([np.nan,np.nan,np.nan])); meta2.append((int(rid),"INTERIOR",float(interior_r),len(coords2)-1))
                else:
                    u=u/un; coords2.append(np.asarray(mol.atom_coord(int(atom)),float)+float(interior_r)*u); meta2.append((int(rid),"INTERIOR",float(interior_r),len(coords2)-1))
            coords2=np.asarray(coords2,float)
            cache_res2={"npolar":max(1,int(len(stage2_ids))),"nazimuth":1}
            cache_key2=_qtaim_endpoint_cache_key(witness_args,state_fp,int(atom),coords2,mesh_fp,cache_res2)
            results2=_qtaim_cached_endpoint_load(witness_args,cache_root,cache_key2,len(coords2))
            if results2 is None:
                results2=_qtaim_ray_trace_labels_batch(field,coords2,mol,witness_args,authoritative_fallback=False)
                if isinstance(getattr(witness_args,"_qtaim_ray_cellular_seed_cache",None),dict) and witness_args._qtaim_ray_cellular_seed_cache.get("enabled",False):
                    args._qtaim_ray_cellular_seed_cache=witness_args._qtaim_ray_cellular_seed_cache
                    args._qtaim_ray_cellular_seed_state_hash=getattr(witness_args,"_qtaim_ray_cellular_seed_state_hash",None)
                _qtaim_cached_endpoint_save(witness_args,cache_root,cache_key2,results2)
            for (rid,stage,rr,ci),result in zip(meta2,results2 if isinstance(results2,list) else []):
                lab,status,tr=_decode(result)
                interior_by_ray[int(rid)]={"fraction":0.5,"stage":stage,"label":lab,"status":status,"radius":float(rr),"trace":tr}

        # an unresolved cheap challenge is not evidence of a
        # missing IAS crossing. It is evidence that the accelerator could not classify
        # that particular endpoint. The authoritative batched RK45 classifier already
        # exists in _qtaim_ray_trace_labels_batch; use it ONLY for the unresolved
        # zero-hit subset. This is the exact evidence-driven escalation needed to
        # distinguish a genuine open ray from a missing boundary, without tracing all
        # 4500 rays or fabricating any IAS geometry.
        # The R_WORK endpoint is the only evidence that may authorize an open ray.
        # A same-atom midpoint is diagnostic only: the path can still cross an
        # interatomic surface between the midpoint and R_WORK. Therefore every
        # unresolved R_WORK endpoint is promoted to the authoritative classifier,
        # even when its interior probe happened to resolve.
        unresolved_ids=[
            int(rid) for rid in ids.tolist()
            if int(endpoint_by_ray.get(int(rid),{}).get("label",-1))<0
        ]
        recovery_rk45_meta={
            "enabled":bool(unresolved_ids),"input":int(len(unresolved_ids)),
            "resolved":0,"unresolved":int(len(unresolved_ids)),
            "cache_hits":0,"wall_seconds":0.0,
            "reason":"TARGETED_AUTHORITATIVE_FALLBACK_FOR_UNRESOLVED_ZERO_HIT_RAYS"
        }
        if unresolved_ids:
            fallback_started=time.perf_counter()
            fb_coords=[]
            fb_meta=[]
            for rid in unresolved_ids:
                u=np.asarray(dirs[int(rid)],float); un=float(np.linalg.norm(u))
                if not np.isfinite(un) or un<=1e-15:
                    fb_coords.append(np.asarray([np.nan,np.nan,np.nan],float))
                else:
                    u=u/un
                    fb_coords.append(
                        np.asarray(mol.atom_coord(int(atom)),float)+float(rw)*u
                    )
                fb_meta.append(int(rid))
            try:
                fb_results=_qtaim_ray_trace_labels_batch(
                    field,np.asarray(fb_coords,float),mol,witness_args,
                    authoritative_fallback=True
                )
            except Exception as exc:
                fb_results=[(-1,{
                    "status":"AUTHORITATIVE_FALLBACK_EXCEPTION",
                    "error":f"{type(exc).__name__}: {exc}"
                }) for _ in fb_meta]
                log(
                    f"QTAIM local zero-hit authoritative fallback failed A{int(atom)+1}: "
                    f"{type(exc).__name__}: {exc}","WARN"
                )
            fb_resolved=0; fb_unresolved=0
            # Preserve the exact result ordering expected by the endpoint-cache contract.
            # The cache entry is upgraded in-place from challenge-only evidence to the
            # authoritative result for precisely the lanes that needed escalation.
            merged_results=list(results) if isinstance(results,list) else [(-1,{"status":"CACHE_RESULT_MISSING"}) for _ in ids.tolist()]
            result_index_by_ray={int(rid):int(ci) for (rid,stage,rr,ci) in meta_rows}
            for rid,(lab,rec) in zip(fb_meta,fb_results if isinstance(fb_results,list) else []):
                try:
                    lab=int(lab)
                except Exception:
                    lab=-1
                tr=dict(rec) if isinstance(rec,dict) else {"status":"UNRESOLVED"}
                endpoint_by_ray[int(rid)]={
                    "fraction":1.0,"stage":"RWORK_AUTHORITATIVE_RK45",
                    "label":lab,"status":str(tr.get("status","UNKNOWN")),
                    "radius":float(rw),"trace":tr,
                }
                _ri=result_index_by_ray.get(int(rid))
                if _ri is not None and 0 <= _ri < len(merged_results):
                    merged_results[_ri]=(int(lab),dict(tr))
                if lab>=0:
                    fb_resolved += 1
                else:
                    fb_unresolved += 1
            recovery_rk45_meta.update({
                "resolved":int(fb_resolved),"unresolved":int(fb_unresolved),
                "wall_seconds":float(time.perf_counter()-fallback_started),
                "reason":"TARGETED_AUTHORITATIVE_FALLBACK_FOR_UNRESOLVED_ZERO_HIT_RAYS",
            })
            # Persist the upgraded authoritative endpoint evidence. This makes the
            # expensive RK45 escalation a one-time computation for this exact scientific
            # endpoint family rather than repeating it at every radial/angular stage.
            try:
                _qtaim_cached_endpoint_save(witness_args,cache_root,cache_key,merged_results)
            except Exception as exc:
                log(
                    f"QTAIM local zero-hit authoritative endpoint cache WRITE failed: "
                    f"{type(exc).__name__}: {exc}","WARN"
                )
            # Recompute routing from the authoritative endpoint where available.
            for rid in unresolved_ids:
                e=endpoint_by_ray.get(int(rid),{})
                lab=int(e.get("label",-1))
                if lab>=0 and lab==int(atom):
                    interior_by_ray.setdefault(int(rid),{
                        "fraction":1.0,"stage":"RWORK_AUTHORITATIVE_RK45",
                        "label":lab,"status":str(e.get("status","UNKNOWN")),
                        "radius":float(rw),"trace":dict(e.get("trace",{}) or {}),
                    })
            log(
                f"QTAIM local zero-hit authoritative fallback A{int(atom)+1}: "
                f"input={len(unresolved_ids)} resolved={fb_resolved} unresolved={fb_unresolved} "
                f"wall={recovery_rk45_meta['wall_seconds']:.3f}s",
                "QTAIM" if fb_unresolved==0 else "WARN"
            )

        same=different=unresolved=0
        safe_rays=[]; different_rays_final=[]; unresolved_rays=[]
        endpoint_evidence_by_ray={}; probe_rows_by_ray={}
        for rid in ids.tolist():
            rid=int(rid); e=endpoint_by_ray.get(rid,{"label":-1,"status":"UNRESOLVED","radius":rw,"trace":None,"stage":"RWORK"})
            m=interior_by_ray.get(rid)
            rows=[e] + ([m] if m is not None else [])
            probe_rows_by_ray[str(rid)]=[dict(x) for x in rows]
            good=[x for x in rows if int(x.get("label",-1))>=0]
            contradictory=[x for x in good if int(x.get("label"))!=int(atom)]
            final=e
            if int(final.get("label",-1))<0 and m is not None:
                final=m
            final_resolved=int(final.get("label",-1))>=0
            final_same=bool(final_resolved and int(final.get("label"))==int(atom))
            if contradictory:
                different+=1; different_rays_final.append(rid); routing_class="EXACT_REPAIR"
                chosen=max(contradictory,key=lambda x: float(x.get("radius",0.0)))
            elif (
                final_same and
                str(final.get("stage","")).upper().startswith("RWORK_AUTHORITATIVE_RK45")
            ):
                # An authoritative R_work endpoint is the highest-grade local witness.
                # Do not let an earlier unresolved midpoint challenge veto it; that
                # would preserve stale diagnostic state after the authoritative fallback.
                same+=1; safe_rays.append(rid); routing_class="LOCAL_TAIL_ENDPOINT_AUTHORITATIVE"; chosen=final
            elif final_same and int(e.get("label",-1))==int(atom):
                # Non-authoritative endpoint evidence is sufficient only when the
                # actual R_WORK endpoint itself resolved to this atom. A midpoint
                # cannot authorize an open tail.
                same+=1; safe_rays.append(rid); routing_class="LOCAL_TAIL_ENDPOINT"; chosen=e
            else:
                unresolved+=1; unresolved_rays.append(rid); routing_class="UNRESOLVED"; chosen=final
            endpoint_evidence_by_ray[str(rid)]={
                "final_probe":dict(final),
                "resolved_count":int(len(good)),
                "unresolved_count":int(len(rows)-len(good)),
                "contradictory_resolved_count":int(len(contradictory)),
                "all_resolved_labels_same_atom":bool(good and all(int(x.get("label"))==int(atom) for x in good)),
                "routing_class":routing_class,
                "contradiction_radius":float(chosen.get("radius",rw)) if routing_class=="EXACT_REPAIR" else None,
            }
        passed=bool(different==0 and unresolved==0 and same==len(ids))

        return {
            "schema":"qtaim-auto-local-open-ray-witness-v1",
            "status":"PASS" if passed else "INCONCLUSIVE",
            "atom":int(atom),"input_rays":int(len(ids)),
            "resolved":int(same+different),"same_atom":int(same),
            "different_atom":int(different),"unresolved":int(unresolved),
            "safe_ray_indices":safe_rays,
            "different_atom_ray_indices":different_rays_final,
            "unresolved_ray_indices":unresolved_rays,
            "endpoint_evidence_by_ray":endpoint_evidence_by_ray,
            "probe_rows_by_ray":probe_rows_by_ray,
            "fractions":[0.5,1.0],
            "start_radius":float(bb),"interior_radius":float(interior_r),"rwork":float(rw),
            "ias_extent":float(extent),
            "stages":["RWORK","INTERIOR_IF_AMBIGUOUS"],
            "PASS":passed,
            "method":"cellular_neargrid_dcomp_challenge_only",
            "recovery_mode":bool(_recovery_subset_active),
            "rk45_recovery":dict(recovery_rk45_meta),
            "scientific_role":"local_tail_endpoint_routing_witness_only",
        }
    except Exception as exc:
        return {
            "schema":"qtaim-auto-local-open-ray-witness-v1","status":"ERROR",
            "atom":int(atom),"input_rays":int(len(ids)),"resolved":0,
            "same_atom":0,"different_atom":0,"unresolved":int(len(ids)),
            "fractions":[],"PASS":False,
            "method":"cellular_neargrid_dcomp_challenge_only",
            "error":f"{type(exc).__name__}: {exc}"
        }


def _qtaim_ias_natural_open_domain_certificate(args, mol, coverage_cert=None):
    """Return a fail-closed certificate for natural open-ray continuation.

    This is the general Auto/Proaim production policy: a finite IAS may stop at its
    natural density-envelope boundary.  Clean rays with no IAS crossing are ordinary
    open basin rays and may continue through the independent radial work domain.
    The historical compact-diatomic restriction is retained only as a compatibility
    fallback for incomplete/non-natural IAS families; it is not required when the
    current IAS family itself is complete and natural.
    """
    cert=dict(coverage_cert or getattr(args,"_qtaim_ias_ray_coverage_certificate",{}) or {})
    backend=str(getattr(args,"_qtaim_effective_primary_backend",getattr(args,"qtaim_primary_basin_backend","ias_auto"))).lower().strip()
    force_finite=bool(getattr(args,"_qtaim_force_finite_ias_domain",False))
    strict=bool(getattr(args,"strict",False))
    geom=bool(cert.get("intersection_geometry_certified",False))
    natural=bool(cert.get("natural_open_envelope_certified",False))
    cap_required=bool(cert.get("hard_radius_requirement",cert.get("global_radial_coverage_required",False)))
    cutoff=float(getattr(args,"ias_proaim_infinite_density_rho_cutoff",1.0e-10))
    # The current scientific IAS contract is explicitly the 1e-10 "infinite" envelope.
    # Do not silently widen it: a historical 1e-3 truncation must fail closed here.
    cutoff_ok=bool(np.isfinite(cutoff) and cutoff <= 1.0e-10*(1.0+1.0e-9))
    checks={
        "backend_ias_auto": backend=="ias_auto",
        "strict": strict,
        "intersection_geometry_certified": geom,
        "natural_open_envelope_certified": natural,
        "no_global_radial_coverage_required": not cap_required,
        "not_force_finite": not force_finite,
        "infinite_density_cutoff_contract": cutoff_ok,
    }
    failures=[k for k,v in checks.items() if not v]
    return {
        "schema":"qtaim-natural-open-ray-domain-v2",
        "status":"PASS" if not failures else "FAIL",
        "PASS":not failures,
        "checks":checks,
        "failures":failures,
        "backend":backend,
        "atom_count":int(getattr(mol,"natm",0)) if mol is not None else None,
        "ias_infinite_density_rho_cutoff":cutoff,
        "policy_revision":QTAIM_RAY_OPEN_DOMAIN_POLICY_REVISION,
        "basis":"COMPLETE_IAS_NATURAL_RHO_ENVELOPE",
        "boundary_frontier_witness_role":"DIAGNOSTIC_OR_ESCALATION_ONLY",
        "radial_domain_independent_of_ias_extent":True,
    }


def _qtaim_resolve_ray_domain_authority(coverage_meta, *, force_finite=False):
    """Single source of truth for IAS-domain versus ray-local open ownership.

    `open_ray_domain_allowed` means the natural IAS envelope eliminates any need for
    global IAS-to-R_work continuation. It does NOT, by itself, authorize every finite
    zero-hit sampled ray. When the ray cap exceeds the represented finite mesh, ray-local
    zero-hit ownership requires an explicit component witness.
    """
    c=dict(coverage_meta or {})
    natural=bool(c.get("open_ray_domain_allowed",False) and c.get("natural_open_envelope_certified",False))
    cap_covered=bool(c.get("ray_cap_covered_by_finite_ias",c.get("coverage_satisfied",False)))
    forced=bool(force_finite)
    authority={
        "schema":"qtaim-ray-domain-authority-v1",
        "natural_open_domain":bool(natural and not forced),
        "ray_cap_covered":bool(cap_covered),
        "global_radial_coverage_required":bool(c.get("global_radial_coverage_required",False)),
        "zero_hit_component_authority_required":bool(natural and not forced and not cap_covered),
        "blanket_zero_hit_open_allowed":False,
        "global_ias_extension_allowed":bool(c.get("global_radial_coverage_required",False) and not forced),
        "local_tail_witness_fallback_allowed":bool(
            (not natural) and not forced and bool(c.get("local_tail_witness_policy",False))
        ),
    }
    if forced:
        authority["mode"]="FORCE_FINITE_IAS"
    elif cap_covered:
        authority["mode"]="FINITE_IAS_COVERED"
    elif natural:
        authority["mode"]="NATURAL_IAS_DOMAIN_COMPONENT_WITNESS"
    elif bool(c.get("local_tail_witness_policy",False)):
        authority["mode"]="LEGACY_LOCAL_TAIL_WITNESS"
    else:
        authority["mode"]="IAS_CONTINUATION_REQUIRED"
    return authority


def _qtaim_bind_ias_coverage_certificate(
    coverage_certificate, *, stage_identity, ray_stage_cap, mesh_fp
):
    """Bind reusable geometry evidence to the ray stage that consumes it.

    `reason` in an IAS geometry certificate records why the geometry service was
    requested or which cache family supplied it; it is not a stage identifier. The
    certificate can legitimately be reused across radial stages when its physical
    mesh and ray cap are identical. This wrapper records the consuming stage and
    repeats the consumer's cap/fingerprint so the final authority validator can check
    the handoff without confusing cache provenance with execution identity.

    The underlying certificate is copied, never mutated. Missing/malformed evidence
    remains missing/malformed and is rejected by the downstream validator.
    """
    if not isinstance(coverage_certificate, dict) or not coverage_certificate:
        return {}
    bound = dict(coverage_certificate)
    bound["consumer_binding_schema"] = "qtaim-ias-ray-stage-coverage-binding-v1"
    bound["consumer_stage_identity"] = str(stage_identity or "").strip()
    try:
        bound["consumer_ray_stage_cap"] = float(ray_stage_cap)
    except (TypeError, ValueError, OverflowError):
        # Preserve invalidity so that the authoritative validator fails closed.
        bound["consumer_ray_stage_cap"] = ray_stage_cap
    bound["consumer_mesh_fingerprint"] = str(mesh_fp or "").strip()
    return bound


def _qtaim_final_stage_ias_coverage_report(
    final_meta, *, expected_ray_cap=None, expected_mesh_fp=None, expected_stage_id=None
):
    """Validate and return the coverage certificate emitted by the final ray stage.

    The returned stage metadata is authoritative. Deliberately do not read a mutable
    parent argparse namespace here: it can hold an earlier stage's certificate after
    adaptive convergence has cloned the execution namespace. The certificate must be
    self-consistent with the final stage's radius, mesh identity, extent and stage tag.
    """
    meta = final_meta if isinstance(final_meta, dict) else {}
    raw_cert = meta.get("ias_coverage_service_certificate")
    failures = []
    if not isinstance(raw_cert, dict) or not raw_cert:
        return {
            "schema": "qtaim-final-stage-ias-coverage-report-v2",
            "status": "FAIL", "PASS": False, "source": "final_stage_meta",
            "ray_cap_covered_by_finite_ias": False, "certificate": {},
            "failures": ["missing_final_stage_coverage_certificate"],
        }
    cert = dict(raw_cert)

    cert_status = str(cert.get("status", "")).strip().upper()
    if cert_status != "PASS":
        failures.append("coverage_certificate_status_not_pass")
    geometry_value = cert.get("intersection_geometry_certified", cert.get("coverage_satisfied", None))
    if geometry_value is not True:
        failures.append("intersection_geometry_not_certified")
    for policy_field in (
        "open_ray_domain_allowed", "natural_open_envelope_certified",
        "local_tail_witness_policy", "global_radial_coverage_required",
    ):
        if type(cert.get(policy_field)) is not bool:
            failures.append("missing_or_invalid_domain_policy_" + policy_field)

    source_fp = str(cert.get("source_mesh_fp", "") or "").strip()
    result_fp = str(cert.get("result_mesh_fp", "") or "").strip()
    meta_fp = str(meta.get("ias_mesh_fingerprint", "") or "").strip()
    if not source_fp:
        failures.append("coverage_certificate_missing_source_mesh_fingerprint")
    if not result_fp:
        failures.append("coverage_certificate_missing_result_mesh_fingerprint")
    if source_fp and result_fp and source_fp != result_fp:
        failures.append("source_result_mesh_fingerprint_mismatch")
    if not meta_fp:
        failures.append("final_stage_mesh_fingerprint_missing")
    if meta_fp and expected_mesh_fp is not None and str(expected_mesh_fp).strip() != meta_fp:
        failures.append("expected_final_stage_mesh_fingerprint_mismatch")
    observed_fp = result_fp or source_fp
    if observed_fp and meta_fp and observed_fp != meta_fp:
        failures.append("final_stage_mesh_fingerprint_mismatch")

    raw_cap = cert.get("ray_stage_cap", cert.get("ray_cap", None))
    cap_value = None
    try:
        if raw_cap is None:
            raise ValueError("missing ray_stage_cap")
        cap_value = float(raw_cap)
        if not (math.isfinite(cap_value) and cap_value > 0.0):
            raise ValueError("non-finite or non-positive ray_stage_cap")
    except (TypeError, ValueError, OverflowError):
        failures.append("invalid_coverage_ray_stage_cap")

    meta_cap = meta.get("ias_ray_stage_cap", None)
    expected_cap_value = None
    if meta_cap is None:
        failures.append("final_stage_ray_cap_missing")
    else:
        try:
            expected_cap_value = float(meta_cap)
            if not (math.isfinite(expected_cap_value) and expected_cap_value > 0.0):
                raise ValueError("non-finite or non-positive final-stage ray cap")
            if expected_ray_cap is not None:
                external_cap = float(expected_ray_cap)
                ext_tol = max(1.0e-7, 1.0e-8 * max(abs(external_cap), abs(expected_cap_value), 1.0))
                if not math.isfinite(external_cap) or abs(external_cap - expected_cap_value) > ext_tol:
                    failures.append("expected_final_stage_ray_cap_mismatch")
            if cap_value is not None:
                cap_tol = max(1.0e-7, 1.0e-8 * max(abs(expected_cap_value), abs(cap_value), 1.0))
                if abs(cap_value - expected_cap_value) > cap_tol:
                    failures.append("coverage_ray_stage_cap_mismatch")
        except (TypeError, ValueError, OverflowError):
            failures.append("invalid_expected_ray_stage_cap")

    try:
        consumer_cap = float(cert.get("consumer_ray_stage_cap"))
        if not (math.isfinite(consumer_cap) and consumer_cap > 0.0):
            raise ValueError("invalid consumer ray-stage cap")
        if expected_cap_value is not None:
            binding_tol = max(1.0e-7, 1.0e-8 * max(abs(consumer_cap), abs(expected_cap_value), 1.0))
            if abs(consumer_cap - expected_cap_value) > binding_tol:
                failures.append("coverage_certificate_consumer_ray_cap_mismatch")
    except (TypeError, ValueError, OverflowError):
        failures.append("coverage_certificate_consumer_ray_cap_missing_or_invalid")

    stage_id = str(meta.get("ias_ray_stage_identity", "") or "").strip()
    reason = str(cert.get("reason", "") or "").strip()
    consumer_binding_schema = str(cert.get("consumer_binding_schema", "") or "").strip()
    consumer_stage_id = str(cert.get("consumer_stage_identity", "") or "").strip()
    consumer_mesh_fp = str(cert.get("consumer_mesh_fingerprint", "") or "").strip()
    if not stage_id:
        failures.append("final_stage_identity_missing")
    if expected_stage_id is not None and str(expected_stage_id).strip() != stage_id:
        failures.append("expected_final_stage_identity_mismatch")
    if not reason:
        failures.append("coverage_certificate_provenance_reason_missing")
    if consumer_binding_schema != "qtaim-ias-ray-stage-coverage-binding-v1":
        failures.append("coverage_certificate_stage_binding_schema_missing_or_invalid")
    if not consumer_stage_id:
        failures.append("coverage_certificate_consumer_stage_identity_missing")
    elif stage_id and consumer_stage_id != stage_id:
        failures.append("coverage_stage_identity_mismatch")
    if not consumer_mesh_fp:
        failures.append("coverage_certificate_consumer_mesh_fingerprint_missing")
    elif meta_fp and consumer_mesh_fp != meta_fp:
        failures.append("coverage_certificate_consumer_mesh_fingerprint_mismatch")

    covered_value = cert.get("ray_cap_covered_by_finite_ias", None)
    if type(covered_value) is not bool:
        failures.append("coverage_certificate_missing_or_invalid_ray_cap_verdict")
        covered = False
    else:
        covered = covered_value
    coverage_satisfied_value = cert.get("coverage_satisfied", None)
    if type(coverage_satisfied_value) is not bool:
        failures.append("coverage_certificate_missing_or_invalid_coverage_satisfied")
    elif type(covered_value) is bool and coverage_satisfied_value != covered:
        failures.append("coverage_satisfied_verdict_mismatch")
    exceeds_value = cert.get("ray_cap_exceeds_ias_extent", None)
    if type(exceeds_value) is not bool:
        failures.append("coverage_certificate_missing_or_invalid_extent_verdict")
    elif type(covered_value) is bool and exceeds_value == covered:
        failures.append("coverage_verdict_contradicts_extent_verdict")

    extent_value = cert.get("ias_extent", None)
    tol_value = cert.get("coverage_tolerance", None)
    extent = None
    try:
        if extent_value is None:
            raise ValueError("missing IAS extent")
        extent = float(extent_value)
        if not (math.isfinite(extent) and extent > 0.0):
            raise ValueError("non-finite or non-positive IAS extent")
    except (TypeError, ValueError, OverflowError):
        failures.append("invalid_coverage_ias_extent")
    try:
        if tol_value is None:
            raise ValueError("missing coverage tolerance")
        coverage_tol = float(tol_value)
        if not (math.isfinite(coverage_tol) and coverage_tol >= 0.0):
            raise ValueError("non-finite or negative coverage tolerance")
    except (TypeError, ValueError, OverflowError):
        coverage_tol = None
        failures.append("invalid_coverage_tolerance")
    if cap_value is not None and extent is not None and coverage_tol is not None:
        extent_implies_covered = bool(cap_value <= extent + coverage_tol)
        if type(covered_value) is bool and covered != extent_implies_covered:
            failures.append("coverage_verdict_inconsistent_with_extent_and_cap")

    natural_route = (
        cert.get("open_ray_domain_allowed") is True
        and cert.get("natural_open_envelope_certified") is True
    )
    local_route = cert.get("local_tail_witness_policy") is True
    global_extension_route = cert.get("global_radial_coverage_required") is True
    if cert.get("open_ray_domain_allowed") is True and not natural_route:
        failures.append("natural_open_route_lacks_envelope_certificate")
    if natural_route and local_route:
        failures.append("conflicting_natural_and_local_tail_routes")
    if covered and global_extension_route:
        failures.append("covered_ray_cap_conflicts_with_global_extension_requirement")
    if type(covered_value) is bool and not covered and not (
        natural_route or local_route or global_extension_route
    ):
        failures.append("uncovered_ray_cap_has_no_authorized_domain_route")

    return {
        "schema": "qtaim-final-stage-ias-coverage-report-v2",
        "status": "PASS" if not failures else "FAIL",
        "PASS": not failures,
        "source": "final_stage_meta",
        "ray_cap_covered_by_finite_ias": bool(covered),
        "ray_stage_cap": cap_value,
        "expected_ray_cap": expected_cap_value,
        "ias_extent": extent,
        "coverage_tolerance": coverage_tol,
        "mesh_fingerprint": observed_fp or None,
        "stage_identity": stage_id or None,
        "certificate": cert,
        "failures": failures,
    }


def _qtaim_local_tail_certificate_decision(
    coverage_certificate, *, ray_cap_covered, open_rays, witness_records
):
    """Separate local-tail witness evidence from whether that evidence is applicable.

    A finite IAS that covers the complete ray cap does not need a local-tail witness.
    Conversely, when an uncovered ray cap explicitly selects the local-tail fallback,
    missing or incomplete witness evidence remains a hard failure. Malformed metadata
    is recorded as invalid evidence instead of leaking ValueError out of the contract.
    """
    coverage = coverage_certificate if isinstance(coverage_certificate, dict) else {}
    records = [dict(r) for r in (witness_records or []) if isinstance(r, dict)]
    local_policy = coverage.get("local_tail_witness_policy") is True
    natural_open = coverage.get("open_ray_domain_allowed") is True
    coverage_valid = type(ray_cap_covered) is bool
    covered = ray_cap_covered if coverage_valid else False

    invalid_values = []
    try:
        open_value = float(open_rays)
        if not math.isfinite(open_value) or open_value < 0.0 or not open_value.is_integer():
            raise ValueError("open_rays must be a finite non-negative integer")
        open_count = int(open_value)
    except (TypeError, ValueError, OverflowError):
        open_count = 0
        invalid_values.append("open_rays")

    def read_count(record, key, record_index):
        value = record.get(key, 0)
        try:
            numeric = float(value or 0)
            if not math.isfinite(numeric) or numeric < 0.0 or not numeric.is_integer():
                raise ValueError("count must be a finite non-negative integer")
            return int(numeric)
        except (TypeError, ValueError, OverflowError):
            invalid_values.append(f"witness_records[{record_index}].{key}")
            return 0

    count_rows = []
    for index, record in enumerate(records):
        count_rows.append({
            key: read_count(record, key, index)
            for key in ("input_rays", "same_atom", "different_atom", "unresolved")
        })
    input_rays = sum(row["input_rays"] for row in count_rows)
    safe_rays = sum(row["same_atom"] for row in count_rows)
    different = sum(row["different_atom"] for row in count_rows)
    unresolved = sum(row["unresolved"] for row in count_rows)

    required = bool(
        (open_count > 0 or "open_rays" in invalid_values)
        and (not covered or not coverage_valid)
        and local_policy
        and not natural_open
    )
    evidence_pass = bool(
        not invalid_values and records and input_rays > 0
        and unresolved == 0 and different == 0 and safe_rays == input_rays
    )
    if not coverage_valid:
        status = "FAIL"
        contract_satisfied = False
    elif not required:
        status = "NOT_APPLICABLE"
        contract_satisfied = True
    else:
        status = "PASS" if evidence_pass else "FAIL"
        contract_satisfied = evidence_pass
    return {
        "schema": "qtaim-auto-local-open-ray-certificate-v2",
        "status": status,
        "applicability": "REQUIRED" if required else "NOT_REQUIRED",
        "required": bool(required),
        "evidence_pass": bool(evidence_pass),
        "contract_satisfied": bool(contract_satisfied),
        "input_rays": int(input_rays), "safe_rays": int(safe_rays),
        "different_atom": int(different), "unresolved": int(unresolved),
        "records": int(len(records)),
        "invalid_values": list(invalid_values),
        "ray_cap_covered_by_finite_ias": bool(covered),
        "natural_open_domain_allowed": bool(natural_open),
        "local_tail_witness_policy": bool(local_policy),
    }


def _qtaim_resolution_summary(meta, domain_converged):
    """Report formal convergence separately from fixed-resolution readiness."""
    m = meta if isinstance(meta, dict) else {}
    radial_formal = bool(m.get("radial_converged", m.get("radial_convergence_pass", False)))
    angular_formal = bool(m.get("angular_converged", m.get("angular_convergence_pass", False)))
    radial_structural = bool(m.get("radial_production_certified", False))
    angular_structural = bool(m.get("angular_production_certified", False))
    # Readiness is derived from its declared acceptance routes rather than trusting a
    # potentially stale flattened alias from an earlier convergence stage.
    radial_ready = bool(radial_formal or radial_structural)
    angular_ready = bool(angular_formal or angular_structural)
    domain_ready = bool(domain_converged)
    structural_both = bool(radial_structural and angular_structural)
    formal_complete = bool(radial_formal and angular_formal and domain_ready)
    all_ready = bool(radial_ready and angular_ready and domain_ready)
    if formal_complete:
        status = "FORMALLY_CONVERGED"
    elif structural_both and domain_ready:
        status = "STRUCTURAL_READINESS_ONLY_NOT_FORMALLY_CONVERGED"
    elif all_ready:
        status = "READY_WITH_MIXED_FORMAL_AND_STRUCTURAL_EVIDENCE"
    else:
        status = "NOT_FULLY_CERTIFIED"
    return {
        "schema": "qtaim-resolution-summary-v1",
        "status": status,
        "structural_resolution_certified": structural_both,
        "radial_formally_converged": radial_formal,
        "angular_formally_converged": angular_formal,
        "radial_structural_certificate": radial_structural,
        "angular_structural_certificate": angular_structural,
        "radial_resolution_ready": radial_ready,
        "angular_resolution_ready": angular_ready,
        "domain_converged": domain_ready,
        "all_resolution_axes_ready": all_ready,
        "formal_convergence_complete": formal_complete,
        "electron_closure_is_not_a_convergence_substitute": True,
    }


def _qtaim_zero_hit_boundary_component_plan(
    ray_geometry, directions, max_components=96, witnesses_per_component=4
):
    """Build a deterministic connected-component plan for ALL zero-hit rays.

    Natural-open IAS is a domain statement, not ownership-by-proximity. A single
    representative can therefore never certify an entire connected angular
    component. Each selected component receives a bounded, deterministic set of
    directionally separated witnesses. A component is eligible for blanket
    OPEN_RAY promotion only when every required witness agrees with the launching
    atom and none is unresolved/foreign.

    ``max_components`` bounds how many components may be audited. It never silently
    converts skipped components into authorized open rays.
    """
    dirs=np.asarray(directions,float)
    n=len(dirs)
    crossed=np.asarray([len(g[0])>0 for g in ray_geometry],dtype=bool)
    witness_count=max(1,int(witnesses_per_component))
    base={
        "schema":"qtaim-zero-hit-boundary-component-plan-v4",
        "zero_ids":[],"boundary_zero_ids":[],"deep_zero_ids":[],
        "components":[],"boundary_component_ids":[],"deep_component_ids":[],
        "representative_ids":[],"all_representative_ids":[],
        "component_representative_ids":{},
        "uncertified_component_ids":[],"component_sizes":[],"component_boundary_flags":[],
        "macro_component_ids":[],"micro_component_ids":[],"macro_representative_ids":[],
        "macro_component_ray_count":0,"macro_component_min_size":0,"macro_component_min_fraction":0.0,
        "direction_count":int(n),
        "adjacency_k":0,"max_components":int(max(1,int(max_components))),
        "witnesses_per_component":int(witness_count),
        "cap_exceeded":False,"boundary_component_count":0,"component_count":0,
    }
    if n==0:
        base["status"]="EMPTY"
        return base
    if dirs.ndim!=2 or dirs.shape[1]!=3 or len(crossed)!=n:
        base.update({"status":"INVALID","zero_ids":list(range(n)),
                     "boundary_zero_ids":list(range(n))})
        return base

    norms=np.linalg.norm(dirs,axis=1)
    unit=np.zeros_like(dirs)
    good=norms>1e-15
    unit[good]=dirs[good]/norms[good,None]
    try:
        tree=cKDTree(unit)
        k=min(12,max(2,n))
        _,nn=tree.query(unit,k=k)
        if k==1:
            nn=nn[:,None]
        nn=np.asarray(nn,dtype=np.int64)
    except Exception:
        k=min(12,max(2,n))
        nn=np.empty((n,k),dtype=np.int64)
        for i in range(n):
            score=unit@unit[i]
            nn[i]=np.argsort(-score,kind="stable")[:k]

    zero_ids=[int(i) for i in np.flatnonzero(~crossed)]
    zero_set=set(zero_ids)
    if not zero_ids:
        base.update({"status":"PASS","adjacency_k":int(k)})
        return base

    parent={i:i for i in zero_ids}
    rank={i:0 for i in zero_ids}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra==rb:
            return
        if rank[ra]<rank[rb]:
            ra,rb=rb,ra
        parent[rb]=ra
        if rank[ra]==rank[rb]:
            rank[ra]+=1

    for i in zero_ids:
        for j0 in nn[i]:
            j=int(j0)
            if j!=i and j in zero_set:
                union(i,j)

    groups={}
    for i in zero_ids:
        groups.setdefault(find(i),[]).append(i)
    components=[sorted(v) for _,v in sorted(groups.items(),key=lambda kv:min(kv[1]))]

    boundary_component_ids=[]
    deep_component_ids=[]
    boundary_zero=[]
    component_boundary_flags=[]
    component_representative_ids={}

    def _spread_representatives(comp, touch_angles, touches):
        """Deterministic max-min angular spread with stable physical seeds."""
        comp=[int(x) for x in sorted(comp)]
        if not comp:
            return []
        if touches and touch_angles:
            primary=int(max(comp,key=lambda i:(float(touch_angles.get(i,-np.inf)),-int(i))))
        else:
            arr=np.asarray([unit[i] for i in comp],float)
            center=np.sum(arr,axis=0)
            cn=float(np.linalg.norm(center))
            if cn>1e-15:
                center/=cn
                primary=int(min(comp,key=lambda i:(float(np.arccos(np.clip(np.dot(unit[i],center),-1.0,1.0))),int(i))))
            else:
                primary=int(comp[0])
        selected=[primary]
        remaining=[i for i in comp if i!=primary]
        while remaining and len(selected)<witness_count:
            best_i=None
            best_key=None
            for i in remaining:
                ang=float(min(
                    np.arccos(np.clip(float(np.dot(unit[i],unit[j])),-1.0,1.0))
                    for j in selected
                ))
                boundary=float(touch_angles.get(i,np.inf)) if touches else np.inf
                key=(ang,-boundary,-int(i))
                if best_key is None or key>best_key:
                    best_key=key
                    best_i=int(i)
            selected.append(int(best_i))
            remaining.remove(int(best_i))
        return sorted(set(selected))

    reps_all=[]
    for ci,comp in enumerate(components):
        touches=False
        touch_angles={}
        for i in comp:
            best=np.inf
            for j0 in nn[i]:
                j=int(j0)
                if crossed[j]:
                    dot=float(np.clip(np.dot(unit[i],unit[j]),-1.0,1.0))
                    best=min(best,float(np.arccos(dot)))
            if np.isfinite(best):
                touches=True
                touch_angles[i]=best
        component_boundary_flags.append(bool(touches))
        if touches:
            boundary_component_ids.append(ci)
            boundary_zero.extend(comp)
        else:
            deep_component_ids.append(ci)

        reps=_spread_representatives(comp,touch_angles,touches)
        component_representative_ids[str(int(ci))]=[int(x) for x in reps]
        reps_all.extend(reps)

    boundary_set=set(int(i) for i in boundary_zero)
    deep_zero=sorted(zero_set-boundary_set)

    max_components=max(1,int(max_components))
    selected_components=list(range(min(len(components),max_components)))
    selected=[
        int(rep)
        for ci in selected_components
        for rep in component_representative_ids.get(str(int(ci)),[])
    ]
    untested=[ci for ci in range(len(components)) if ci not in set(selected_components)]

    comp_sizes=[int(len(c)) for c in components]
    base.update({
        "status":"PASS",
        "zero_ids":zero_ids,
        "boundary_zero_ids":sorted(boundary_zero),
        "deep_zero_ids":deep_zero,
        "components":[list(c) for c in components],
        "boundary_component_ids":boundary_component_ids,
        "deep_component_ids":deep_component_ids,
        "representative_ids":selected,
        "all_representative_ids":[int(x) for x in reps_all],
        "component_representative_ids":component_representative_ids,
        "uncertified_component_ids":[int(x) for x in untested],
        "component_sizes":comp_sizes,
        "component_boundary_flags":[bool(x) for x in component_boundary_flags],
        "adjacency_k":int(k),
        "max_components":int(max_components),
        "witnesses_per_component":int(witness_count),
        "cap_exceeded":bool(len(components)>len(selected_components)),
        "boundary_component_count":int(len(boundary_component_ids)),
        "component_count":int(len(components)),
        "direction_count":int(n),
    })
    return base


def _qtaim_natural_open_macro_component_certificate(plan, args):
    """Geometric eligibility for macro zero-hit components; never authority by itself."""
    comps=[list(map(int,c)) for c in (plan.get("components",[]) or [])]
    flags=[bool(x) for x in (plan.get("component_boundary_flags",[]) or [])]
    n=max(0,int(plan.get("direction_count",0) or 0))
    fraction=max(0.0,float(getattr(args,"qtaim_ray_natural_open_macro_component_min_fraction",0.01)))
    min_size=max(1,int(getattr(args,"qtaim_ray_natural_open_macro_component_min_size",32)))
    threshold=max(min_size,int(np.ceil(fraction*float(n))) if n>0 else min_size)
    macro=[]; micro=[]
    for ci,c in enumerate(comps):
        is_macro=bool(len(c)>=threshold and ci<len(flags) and flags[ci])
        (macro if is_macro else micro).append(int(ci))
    component_rep_map=dict(plan.get("component_representative_ids",{}) or {})
    if component_rep_map:
        macro_reps=[
            int(rep)
            for ci in macro
            for rep in (component_rep_map.get(str(int(ci)),[]) or [])
        ]
    else:
        reps_all=[int(x) for x in (plan.get("all_representative_ids",[]) or [])]
        macro_reps=[reps_all[ci] for ci in macro if ci<len(reps_all)]
    return {
        "schema":"qtaim-natural-open-macro-component-certificate-v1",
        "status":"PASS",
        "direction_count":int(n),
        "fraction_threshold":float(fraction),
        "min_size":int(min_size),
        "effective_min_size":int(threshold),
        "macro_component_ids":macro,
        "micro_component_ids":micro,
        "macro_representative_ids":sorted(int(x) for x in macro_reps),
        "macro_component_ray_count":int(sum(len(comps[ci]) for ci in macro)),
        "macro_component_count":int(len(macro)),
        "micro_component_count":int(len(micro)),
        "authority":"GEOMETRIC_ELIGIBILITY_ONLY",
    }


def _qtaim_natural_open_boundary_density_probe(field, atom, directions, mol, args, plan, rwork, beta):
    """Medium-cost scalar-density probe: one point per boundary component."""
    reps=[int(x) for x in plan.get("representative_ids",[]) or []]
    if not reps:
        return {"schema":"qtaim-natural-open-boundary-density-probe-v1","status":"NO_COMPONENTS",
                "representatives":[],"safe_components":[],"escalate_ids":[],"rho":[],"threshold":None}
    dirs=np.asarray(directions,float)
    coords=[]
    valid_ids=[]
    O=np.asarray(mol.atom_coord(int(atom)),float)
    for rid in reps:
        u=np.asarray(dirs[rid],float); un=float(np.linalg.norm(u))
        if np.isfinite(un) and un>1e-15:
            coords.append(O+float(rwork)*u/un); valid_ids.append(rid)
    if not coords:
        return {"schema":"qtaim-natural-open-boundary-density-probe-v1","status":"INVALID_DIRECTIONS",
                "representatives":reps,"safe_components":[],"escalate_ids":reps,"rho":[],"threshold":None}
    try:
        rho=np.asarray(field.scalar_value(np.asarray(coords,float))).ravel()
    except Exception as exc:
        return {"schema":"qtaim-natural-open-boundary-density-probe-v1","status":"ERROR",
                "representatives":valid_ids,"safe_components":[],"escalate_ids":valid_ids,
                "rho":[],"threshold":None,"error":f"{type(exc).__name__}: {exc}"}
    cutoff=float(getattr(args,"ias_proaim_infinite_density_rho_cutoff",1.0e-10))
    mult=max(1.0,float(getattr(args,"qtaim_ray_natural_open_boundary_rho_multiplier",10.0)))
    threshold=cutoff*mult
    safe=[]; escalate=[]; rows=[]
    for rid,rv in zip(valid_ids,rho):
        ok=bool(np.isfinite(rv) and abs(float(rv))<=threshold)
        (safe if ok else escalate).append(int(rid))
        rows.append({"ray_index":int(rid),"rho_rwork":float(rv) if np.isfinite(rv) else None,"threshold":float(threshold),"pass":ok})
    return {"schema":"qtaim-natural-open-boundary-density-probe-v1","status":"PASS","representatives":valid_ids,
            "safe_components":safe,"escalate_ids":escalate,"rho":rows,"threshold":float(threshold),
            "cutoff":float(cutoff),"multiplier":float(mult)}


def _qtaim_natural_open_component_gradient_probe(
    field, atom, directions, mol, args, plan, rwork, ias_extent, *,
    state_fp="unknown-state", mesh_fp="unknown-mesh"
):
    """Bounded medium-cost owner challenge for connected zero-hit components.

    This routine deliberately uses density-gradient direction, not distance/proximity, to
    propose an owner.  It is a routing witness only: a self-owner result can suppress the
    expensive endpoint witness for that component when the far-tail density is also inside
    the natural-envelope budget.  A foreign-owner or ambiguous result is escalated to the
    already-authoritative endpoint machinery for the representative only.

    The witness never invents an IAS crossing and never provides a blanket zero-hit authority.
    """
    reps=tuple(int(x) for x in (plan.get("representative_ids",[]) or []))
    schema="qtaim-natural-open-component-gradient-probe-v1"
    if not reps:
        return {"schema":schema,"status":"NO_COMPONENTS","representatives":[],
                "safe_rep_ids":[],"different_rep_ids":[],"escalate_rep_ids":[],
                "rows":[],"cache_hit":False}
    dirs=np.asarray(directions,float)
    if dirs.ndim!=2 or dirs.shape[1]!=3:
        return {"schema":schema,"status":"INVALID_DIRECTIONS","representatives":list(reps),
                "safe_rep_ids":[],"different_rep_ids":[],"escalate_rep_ids":list(reps),"rows":[],
                "cache_hit":False}
    try:
        O=np.asarray(mol.atom_coord(int(atom)),float)
        nuclei=np.asarray(mol.atom_coords(),float)
        if nuclei.ndim!=2 or nuclei.shape[1]!=3:
            raise ValueError("molecule atom coordinates are not (N,3)")
    except Exception as exc:
        return {"schema":schema,"status":"ERROR","representatives":list(reps),
                "safe_rep_ids":[],"different_rep_ids":[],"escalate_rep_ids":list(reps),"rows":[],
                "cache_hit":False,"error":f"{type(exc).__name__}: {exc}"}

    fvals=getattr(args,"qtaim_ray_natural_open_component_gradient_probe_fractions",(0.25,0.65))
    try:
        fractions=tuple(float(x) for x in fvals)
    except Exception:
        fractions=(0.25,0.65)
    fractions=tuple(sorted(set(max(0.05,min(0.95,x)) for x in fractions)))
    if len(fractions)<2:
        fractions=(0.25,0.65)
    R0=float(ias_extent); R1=float(rwork)
    if not (np.isfinite(R0) and np.isfinite(R1) and R1>R0+1e-8):
        return {"schema":schema,"status":"NO_TAIL","representatives":list(reps),
                "safe_rep_ids":[],"different_rep_ids":[],"escalate_rep_ids":list(reps),"rows":[],
                "cache_hit":False}

    key=_qtaim_cache_hash({
        "schema":schema,"policy":QTAIM_RAY_OPEN_DOMAIN_POLICY_REVISION,
        "state_fp":str(state_fp),"mesh_fp":str(mesh_fp),"atom":int(atom),
        "reps":list(reps),"fractions":list(fractions),"rwork":float(R1),"ias_extent":float(R0),
        "cosine_min":float(getattr(args,"qtaim_ray_natural_open_component_gradient_cosine_min",0.85)),
        "cosine_margin":float(getattr(args,"qtaim_ray_natural_open_component_gradient_cosine_margin",0.05)),
        "rho_multiplier":float(getattr(args,"qtaim_ray_natural_open_component_gradient_rho_multiplier",10.0)),
        "dirs_hash":_qtaim_cache_array_hash(dirs[np.asarray(reps,dtype=np.int64)])
    })
    cached=_QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO.get(key)
    if isinstance(cached,dict):
        out=copy.deepcopy(cached); out["cache_hit"]=True
        return out

    coords=[]; meta=[]
    for rid in reps:
        u=np.asarray(dirs[rid],float); un=float(np.linalg.norm(u))
        if not np.isfinite(un) or un<=1e-15:
            for fi in fractions:
                meta.append((rid,fi,False)); coords.append(np.full(3,np.nan))
            continue
        uh=u/un
        for fi in fractions:
            rr=R0+float(fi)*(R1-R0)
            coords.append(O+rr*uh); meta.append((rid,fi,True))
    coords_arr=np.asarray(coords,float)
    good_coords=np.all(np.isfinite(coords_arr),axis=1)
    rho=np.full(len(coords_arr),np.nan,float)
    grad=np.full((len(coords_arr),3),np.nan,float)
    try:
        if np.any(good_coords):
            rrho,rgrad=_ias_gradient_values(field,coords_arr[good_coords],args)
            rho[good_coords]=np.asarray(rrho,float).reshape(-1)
            grad[good_coords]=np.asarray(rgrad,float)
    except Exception as exc:
        out={"schema":schema,"status":"ERROR","representatives":list(reps),
             "safe_rep_ids":[],"different_rep_ids":[],"escalate_rep_ids":list(reps),"rows":[],
             "cache_hit":False,"error":f"{type(exc).__name__}: {exc}"}
        return out

    cos_min=float(getattr(args,"qtaim_ray_natural_open_component_gradient_cosine_min",0.85))
    cos_margin=float(getattr(args,"qtaim_ray_natural_open_component_gradient_cosine_margin",0.05))
    rho_mult=max(1.0,float(getattr(args,"qtaim_ray_natural_open_component_gradient_rho_multiplier",10.0)))
    cutoff=float(getattr(args,"ias_proaim_infinite_density_rho_cutoff",1.0e-10))
    rho_limit=cutoff*rho_mult
    safe=[]; different=[]; escalate=[]; rows=[]
    for rid in reps:
        sample=[]
        for j,(rrid,fi,ok) in enumerate(meta):
            if int(rrid)!=int(rid): continue
            g=np.asarray(grad[j],float); ng=float(np.linalg.norm(g)); x=np.asarray(coords_arr[j],float)
            if (not ok) or not np.isfinite(ng) or ng<=1e-30 or not np.all(np.isfinite(x)):
                sample.append({"fraction":float(fi),"rho":None,"gradient_norm":None,
                               "owner":None,"cosine":None,"margin":None,"valid":False}); continue
            vec=nuclei-x[None,:]
            nv=np.linalg.norm(vec,axis=1)
            valid=nv>1e-15
            scores=np.full(len(nuclei),-np.inf,float)
            scores[valid]=(vec[valid]@g)/((nv[valid])*ng)
            order=np.argsort(-scores,kind="stable")
            owner=int(order[0]) if len(order) else -1
            top=float(scores[owner]) if owner>=0 else -np.inf
            second=float(scores[order[1]]) if len(order)>1 else -np.inf
            margin=float(top-second) if np.isfinite(top) and np.isfinite(second) else np.inf
            sample.append({"fraction":float(fi),"rho":float(rho[j]) if np.isfinite(rho[j]) else None,
                           "gradient_norm":float(ng),"owner":owner,"cosine":top,"margin":margin,
                           "valid":bool(np.isfinite(top))})
        valid_samples=[s for s in sample if s["valid"]]
        same_two=bool(len(valid_samples)>=2 and all(s["owner"]==valid_samples[0]["owner"] for s in valid_samples))
        owner=int(valid_samples[0]["owner"]) if valid_samples else -1
        strong=bool(same_two and all(float(s["cosine"])>=cos_min and float(s["margin"])>=cos_margin for s in valid_samples))
        far=valid_samples[-1] if valid_samples else None
        self_safe=bool(strong and owner==int(atom) and far is not None and far.get("rho") is not None
                       and abs(float(far["rho"]))<=rho_limit)
        foreign=bool(strong and owner>=0 and owner!=int(atom))
        decision="SELF_SAFE" if self_safe else "FOREIGN_OWNER" if foreign else "ESCALATE"
        (safe if self_safe else different if foreign else escalate).append(int(rid))
        rows.append({"representative":int(rid),"decision":decision,"owner":None if owner<0 else owner,
                     "samples":sample,"rho_limit":float(rho_limit),"cosine_min":float(cos_min),
                     "cosine_margin":float(cos_margin)})
    out={"schema":schema,"status":"PASS","representatives":list(reps),
         "safe_rep_ids":sorted(safe),"different_rep_ids":sorted(different),
         "escalate_rep_ids":sorted(escalate),"rows":rows,"cache_hit":False,
         "fractions":list(fractions),"rho_limit":float(rho_limit),"cutoff":float(cutoff),
         "owner_basis":"GRADIENT_DIRECTION_NOT_PROXIMITY",
         "scientific_role":"MEDIUM_COST_COMPONENT_OWNERSHIP_CHALLENGE"}
    if len(_QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO)>=_QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO_MAX:
        try: _QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO.pop(next(iter(_QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO)))
        except Exception: _QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO.clear()
    _QTAIM_NATURAL_OPEN_COMPONENT_GRADIENT_MEMO[key]=copy.deepcopy(out)
    return out


def _qtaim_ias_small_system_open_ray_mode(args, mol=None):
    """Authorize natural-open rays only for an explicitly known compact diatomic.

    A system-size agnostic natural-open policy is unsafe; a benzene production
    run demonstrated why: a finite
    IAS stopped near 8.77 au while R_work was 13 au, yet 4440 zero-crossing rays
    were accepted as open.  The resulting basin partition integrated about 47.82
    electrons for a 42-electron benzene state.

    The production contract is therefore fail-closed unless the caller supplies
    the real molecule and its ``natm`` is within the configured compact-open limit
    (default 2).  ``mol=None`` is deliberately NOT authorized.  Callers that do
    not own molecule metadata must use the finite-domain path or pass the actual
    molecule explicitly; they may never infer open-ray authority from the raw
    CLI flag alone.
    """
    try:
        if str(getattr(args, "qtaim_primary_basin_backend", "ias_auto")).lower().strip() != "ias_auto":
            return False
        if not bool(getattr(args, "strict", False)):
            return False
        if not bool(getattr(args, "qtaim_ias_allow_small_system_open_ray_completion", True)):
            return False
        # An explicit finite-domain/forensic override always wins over Auto.
        if bool(getattr(args, "_qtaim_force_finite_ias_domain", False)):
            return False
        if mol is None:
            # Some validator/cache call sites historically did not carry the PySCF
            # molecule object.  Recover natm only from the already-bound molecular
            # geometry metadata.  Without that evidence, remain fail-closed.
            coords = getattr(args, "_qtaim_mol_coords", None)
            if coords is None:
                return False
            try:
                shape = getattr(coords, "shape", None)
                if shape is not None and len(shape) == 2 and int(shape[1]) == 3:
                    natm = int(shape[0])
                else:
                    natm = int(len(coords))
            except Exception:
                return False
        else:
            natm = int(getattr(mol, "natm", 0))
        max_atoms = max(1, int(getattr(args, "qtaim_ias_open_ray_max_atoms", 2)))
        return bool(1 <= natm <= max_atoms)
    except Exception:
        return False


def _qtaim_ias_path_target_policy(args, outer_domain_radius, mol=None):
    """Return the authoritative IAS ODE target.

    Normal Auto/Proaim production uses the natural density-envelope termination
    and therefore returns ``None``.  An explicit finite-domain request uses the
    requested outer-domain radius.  Internal IAS continuation transactions use
    ``_qtaim_ias_continuation_target_radius_override`` and must retain that
    explicit target even when the public finite-domain switch is disabled.

    ``R_work`` is never promoted to an IAS target merely because it is finite;
    the override is created only by the explicit IAS-continuation controller.
    """
    try:
        override=getattr(args,"_qtaim_ias_continuation_target_radius_override",None)
    except Exception:
        override=None

    if override is not None:
        try:
            r_override=float(override)
        except (TypeError,ValueError):
            r_override=float("nan")
        if np.isfinite(r_override) and r_override>0.0:
            return r_override
        # A malformed explicit continuation override is not silently converted
        # into natural-open mode.  Leave the domain policy fail-closed.
        raise RuntimeError(
            "Invalid explicit IAS continuation target radius: "
            f"{override!r}"
        )

    try:
        force_finite=bool(getattr(args,"_qtaim_force_finite_ias_domain",False))
    except Exception:
        force_finite=False
    if not force_finite:
        return None
    r=float(outer_domain_radius)
    return r if np.isfinite(r) and r>0.0 else None


def _qtaim_ray_full_audit_enabled(args, mol=None):
    """Enable exhaustive endpoint tracing only when explicitly requested.

    IAS/BVH/ray geometry remain exhaustive in strict production. Continuous
    endpoint ODE tracing is an expensive audit/fallback and is therefore not
    automatically enabled merely because LiH has two atoms.
    """
    override=getattr(args, "_qtaim_ray_full_audit_override", None)
    if override is not None:
        return bool(override)
    return bool(getattr(args, "qtaim_ray_forensic_full_endpoint_audit", False))


def _qtaim_ray_endpoint_audit_is_authoritative(args, mol=None):
    """True when gradient-path endpoint audits decide ray membership (frontier rays or forced audit)."""
    if bool(getattr(args, "_qtaim_frontier_endpoint_authority_active", False)) and bool(getattr(args, "_qtaim_current_ray_frontier", False)):
        return True
    return bool(getattr(args, "qtaim_ray_endpoint_audit_authoritative", False)
                or _qtaim_ray_full_audit_enabled(args, mol))


def _qtaim_ray_single_crossing_audit_pick(direction, args):
    """Deterministic audit selector shared by scalar and batched ray paths."""
    if bool(getattr(args, "_qtaim_ray_force_full_audit", False)):
        return True
    frac=float(np.clip(getattr(args, "qtaim_ray_single_crossing_audit_fraction", 0.02), 0.0, 1.0))
    key=np.asarray(np.round(np.asarray(direction, float), 8), np.float64).tobytes()
    return (int.from_bytes(hashlib.sha256(key).digest()[:8], "little") / 2**64) < frac


def _qtaim_ray_open_multipath_endpoint_audit_pick(direction, args):
    """Deterministic sparse endpoint audit for open/multiple-crossing rays.

    Clean Proaim/Promega geometry is authoritative for ordinary rays; continuous
    endpoint tracing is reserved for a small, reproducible audit sample and
    genuinely ambiguous/capture cases.
    """
    if bool(getattr(args, "_qtaim_ray_force_full_audit", False)):
        return True
    frac=float(np.clip(getattr(args, "qtaim_ray_open_multipath_endpoint_audit_fraction", 0.02), 0.0, 1.0))
    key=(b"open-multipath-audit" + np.asarray(np.round(np.asarray(direction, float), 8), np.float64).tobytes())
    return (int.from_bytes(hashlib.sha256(key).digest()[:8], "little") / 2**64) < frac


def _qtaim_ray_seam_crack_repair(O, dirs, raw_geom, backend, args, npol, naz, dist_tol=1e-8):
    """rays that fall into a seam crack between two interatomic surfaces.

    Two IAS sheets of the same atom meet along an RCP seam line (or at a CCP) but are
    separate triangle meshes, so their boundary lanes leave a crack of width up to
    ~1e-3 bohr along the line.  A ray exactly in a symmetry plane (equal-weight grids
    contain whole azimuthal half-planes) can pass through the crack and report no
    crossing, which assigned the whole ray, including the neighbouring basins, to the
    atom (cyclopropane: the carbon whose mirror plane contains a grid azimuth gained
    2.4e-4 e).  For every angular-frontier ray without a crossing, four rays tilted by
    qtaim_ray_seam_crack_angle (3e-3 rad) are cast; if all four cross the same number
    of times, the surface is continuous around the ray and the zero count is a
    discretisation crack: the ray takes the mean crossing radii (O(eta^2) accurate) and
    the crossed triangles of the first tilted ray.  The same test is applied to every
    multi-crossing ray (a crack can also drop one crossing of a re-entrant ray, which
    then shows same-basin side witnesses).  Rays at a genuine IAS rim, where some
    tilted rays miss or the tilted counts disagree, are left untouched."""
    meta={"schema":"qtaim-ray-seam-crack-repair-v1","status":"NOT_RUN","candidates":0,"repaired":0,"repaired_rays":[]}
    if not bool(getattr(args,"qtaim_ray_seam_crack_repair",True)) or not raw_geom:
        meta["status"]="DISABLED"; return raw_geom,meta
    D=np.asarray(dirs,float)
    try:
        fr=_qtaim_ray_angular_frontier_indices(raw_geom,npol,naz,directions=D)
    except Exception:
        fr=set()
    eta=float(getattr(args,"qtaim_ray_seam_crack_angle",3.0e-3))
    use_bvh=bool(getattr(args,"qtaim_ray_use_bvh",True)) and backend.get("bvh") is not None
    def _cast(uu):
        if use_bvh:
            tt,hh=_qtaim_ray_hits_backend(O,uu,backend,args)
        else:
            tt,hh=_qtaim_ray_triangle_hits(O,uu,backend["v0"],backend["v1"],backend["v2"],
                                           parallel_tol=float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),dist_tol=dist_tol)
        tt=np.asarray(tt,float); hh=np.asarray(hh,np.int32)
        o=np.argsort(tt)
        return tt[o],hh[o] if len(hh)==len(tt) else hh
    out=list(raw_geom)
    multi=[i for i,g in enumerate(raw_geom) if len(np.asarray(g[0]))>=2]
    for i in sorted(set(int(x) for x in fr)|set(multi)):
        n_i=len(np.asarray(raw_geom[i][0]))
        if n_i==1 or (n_i==0 and i not in fr):
            continue
        meta["candidates"]+=1
        u=D[i]/max(float(np.linalg.norm(D[i])),1e-30)
        a=np.cross(u,[1.0,0.0,0.0] if abs(u[0])<0.9 else [0.0,1.0,0.0]); a/=float(np.linalg.norm(a))
        b=np.cross(u,a)
        res=[]
        for k in range(4):
            ang=0.5*np.pi*k+0.25*np.pi
            up=u+eta*(np.cos(ang)*a+np.sin(ang)*b); up/=float(np.linalg.norm(up))
            res.append(_cast(up))
        cnt={len(r[0]) for r in res}
        if len(cnt)!=1:
            continue
        m=cnt.pop()
        if m==0 or m==n_i:
            continue
        tmean=np.mean(np.asarray([r[0] for r in res],float),axis=0)
        out[i]=(tmean,np.asarray(res[0][1],np.int32))
        meta["repaired"]+=1
        if len(meta["repaired_rays"])<64:
            meta["repaired_rays"].append({"ray":int(i),"crossings":int(m),"t":[float(x) for x in tmean]})
    meta["status"]="PASS"
    return out,meta


def _qtaim_ray_angular_frontier_indices(ray_geometry, npolar, nazimuth, directions=None):
    """Return rays adjacent to a change in IAS intersection topology.

    Tensor-product grids use their exact four-neighbour topology.  For Lebedev or
    any other non-tensor spherical rule, the same frontier concept is defined on
    the geometric adjacency graph of the sampled directions.  A convex-hull edge
    graph is preferred because the Lebedev nodes lie on a sphere; a deterministic
    k-nearest-neighbour fallback is used only if the hull is degenerate.
    """
    npol=int(npolar); naz=int(nazimuth); n=len(ray_geometry)
    if n==0 or npol<1 or naz<1:
        return set()
    crossed=np.fromiter((len(g[0])>0 for g in ray_geometry),dtype=bool,count=n)

    # Exact tensor-grid topology.
    if n==npol*naz and directions is None:
        out=set()
        for ip in range(npol):
            for iz in range(naz):
                i=ip*naz+iz
                neigh=[ip*naz+((iz-1)%naz), ip*naz+((iz+1)%naz)]
                if ip>0: neigh.append((ip-1)*naz+iz)
                if ip+1<npol: neigh.append((ip+1)*naz+iz)
                if crossed[i] or any(crossed[j] for j in neigh):
                    if (not crossed[i]) or any(crossed[j] != crossed[i] for j in neigh):
                        out.add(i)
        return out

    if directions is None:
        return set()
    D=np.asarray(directions,float)
    if D.ndim!=2 or D.shape[1]!=3 or len(D)!=n or not np.all(np.isfinite(D)):
        return set()
    norms=np.linalg.norm(D,axis=1)
    good=norms>1e-14
    if not np.all(good):
        return set()
    D=D/norms[:,None]

    edges=set()
    try:
        from scipy.spatial import ConvexHull
        hull=ConvexHull(D, qhull_options="QJ")
        for tri in np.asarray(hull.simplices,np.int32):
            if len(tri)!=3: continue
            a,b,c=map(int,tri)
            for u,v in ((a,b),(b,c),(c,a)):
                if u!=v: edges.add((min(u,v),max(u,v)))
    except Exception:
        # Deterministic spherical kNN fallback; inverse-cosine distance is
        # monotone with Euclidean chord distance for unit vectors.
        from scipy.spatial import cKDTree
        k=min(8,n-1)
        if k>0:
            tree=cKDTree(D)
            _,idx=tree.query(D,k=k+1)
            for i,row in enumerate(np.asarray(idx)[:,1:]):
                for j in np.atleast_1d(row):
                    j=int(j)
                    if i!=j: edges.add((min(i,j),max(i,j)))
    out=set()
    for a,b in edges:
        if bool(crossed[a]) != bool(crossed[b]):
            out.add(a); out.add(b)
    return out


def _qtaim_batch_near_known_cp(x, args, max_distance=0.05):
    """Locate the nearest non-nuclear CP for each point in a small batch."""
    x=np.asarray(x,float)
    cps=[]
    for c in (getattr(args, "_qtaim_cps_cache", None) or []):
        if str(getattr(c, "cp_type", "")) == "NCP":
            continue
        pos=np.asarray(getattr(c, "position", None), float)
        if pos.shape==(3,) and np.all(np.isfinite(pos)):
            cps.append((c,pos))
    if not cps:
        return [None]*len(x), np.full(len(x),np.inf)
    P=np.vstack([p for _,p in cps])
    D=np.linalg.norm(x[:,None,:]-P[None,:,:],axis=2)
    idx=np.argmin(D,axis=1)
    dmin=D[np.arange(len(x)),idx]
    out=[None if d>float(max_distance) else cps[int(j)][0] for d,j in zip(dmin,idx)]
    return out,dmin


def _trace_rk45_batch(field, points, nuclei, args, *, attractor_radius=None,
                      max_arclength=None, scalar_retry=None):
    """Vectorized Dormand-Prince RK5(4) with independent adaptive lanes.

    Mathematical flow is identical to the scalar reference:
        dx/ds = grad(rho)/|grad(rho)|.
    The difference is only evaluation granularity: all currently active lanes
    at a given RK stage are evaluated by one batched field call. Each lane keeps
    its own h, error controller, reject count, arc length and termination state.

    The scalar tracer remains the fallback oracle for any lane that the batch
    integrator cannot certify.
    """
    x0=np.asarray(points,float)
    if x0.ndim==1:
        x0=x0[None,:]
    if x0.ndim!=2 or x0.shape[1]!=3:
        raise ValueError(f"RK45 batch points must have shape (n,3), got {x0.shape}")
    n=len(x0)
    if n==0:
        return []

    batch_size=max(1,int(getattr(args,"qtaim_rk45_batch_size",64)))
    if n>batch_size:
        out=[]
        for start in range(0,n,batch_size):
            out.extend(_trace_rk45_batch(
                field,x0[start:start+batch_size],nuclei,args,
                attractor_radius=attractor_radius,max_arclength=max_arclength,
                scalar_retry=scalar_retry
            ))
        return out

    nuclei=np.asarray(nuclei,float)
    endpoint_positions=_qtaim_endpoint_positions(nuclei,args)
    # one capture radius per attractor, never larger than its safe limit
    ar=_qtaim_endpoint_capture_radii(endpoint_positions,attractor_radius,args)
    max_arc=float(max_arclength if max_arclength is not None else getattr(args,"basin_max_arclength",160.0))
    max_steps=int(getattr(args,"basin_max_steps",8000))
    hmin=float(getattr(args,"basin_hmin",1e-5))
    hmax=float(getattr(args,"basin_hmax",0.15))
    h0=float(getattr(args,"basin_h0",0.04))
    atol=float(getattr(args,"basin_atol",2e-10))
    rtol=float(getattr(args,"basin_rtol",2e-8))
    low_thr=float(getattr(args,"qtaim_trace_low_gradient_continue",getattr(args,"cp_trace_gradient_floor",1e-7)))
    reg_floor=max(1e-16,float(getattr(args,"qtaim_trace_low_gradient_reg_floor",1e-10)))
    low_max=max(1,int(getattr(args,"qtaim_trace_low_gradient_max_steps",256)))
    rho_tol=max(0.0,float(getattr(args,"qtaim_trace_low_gradient_rho_progress_tol",1e-14)))
    bt_lim=max(1,int(getattr(args,"qtaim_trace_low_gradient_backtrack_limit",8)))
    low_step_cap=max(hmin,float(getattr(args,"qtaim_trace_low_gradient_step_cap",0.05)))
    use_memory=bool(getattr(args,"qtaim_trace_low_gradient_direction_memory",True))
    seed_every=max(1,int(getattr(args,"qtaim_trace_seed_capture_check_every",1)))
    seed_tree=getattr(args,"_qtaim_seed_tree",None)
    seed_coords=getattr(args,"_qtaim_seed_coords",None)
    seed_labels=getattr(args,"_qtaim_seed_labels",None)
    seed_rho=getattr(args,"_qtaim_seed_rho",None)
    max_rejects=max(1,int(getattr(args,"qtaim_trace_max_rejects",8)))

    min_active=max(1,int(getattr(args,"qtaim_rk45_batch_min_active",4)))
    fallback=bool(getattr(args,"qtaim_rk45_batch_scalar_retry",True)
                   if scalar_retry is None else scalar_retry)
    if (not bool(getattr(args,"qtaim_rk45_batch_enabled",True))) or n<min_active:
        return [
            _trace_one_rk45_diagnostic(field,p,nuclei,args,
                                       attractor_radius=ar,max_arclength=max_arc)
            for p in x0
        ]

    x=x0.copy()
    active=np.ones(n,bool)
    labels=np.full(n,-1,np.int32)
    status=np.full(n,"ACTIVE",object)
    steps=np.zeros(n,np.int32)
    arclen=np.zeros(n,float)
    h=np.full(n,np.clip(h0,hmin,hmax),float)
    reject_count=np.zeros(n,np.uint16)
    low_steps=np.zeros(n,np.uint16)
    low_backtracks=np.zeros(n,np.uint16)
    best_rho=np.full(n,-np.inf,float)
    prev_dir=np.zeros((n,3),float)
    have_prev=np.zeros(n,bool)
    accepted_min=np.full(n,np.inf,float)
    accepted_max=np.zeros(n,float)
    seed_info=[None]*n
    trace_mode=np.full(n,"regular",object)
    perf_t0=time.perf_counter()

    for outer in range(max_steps):
        if not np.any(active):
            break

        # -------------------- current field state --------------------
        ia=np.flatnonzero(active)
        xa=x[ia]

        dmat=xa[:,None,:]-endpoint_positions[None,:,:]
        dists=np.linalg.norm(dmat,axis=2)
        nearest=np.argmin(dists,axis=1)
        dmin=dists[np.arange(len(ia)),nearest]
        hit=dmin<=ar[nearest]
        if np.any(hit):
            ii=ia[hit]
            labels[ii]=nearest[hit].astype(np.int32)
            status[ii]="NUCLEAR"
            active[ii]=False

        ia=np.flatnonzero(active)
        if not len(ia):
            break
        xa=x[ia]

        try:
            rho,g=_ias_gradient_values(field,xa,args)
        except Exception:
            status[ia]="FIELD_ERROR"
            active[ia]=False
            continue
        rho=np.asarray(rho,float).ravel()
        g=np.asarray(g,float)
        gn=np.linalg.norm(g,axis=1)
        good=np.isfinite(rho)&np.isfinite(gn)&(gn>=0.0)&np.all(np.isfinite(g),axis=1)
        if np.any(~good):
            status[ia[~good]]="NONFINITE"
            active[ia[~good]]=False
        if np.any(good):
            ia=ia[good]
            xa=xa[good]
            rho=rho[good]
            g=g[good]
            gn=gn[good]
        else:
            continue
        best_rho[ia]=np.maximum(best_rho[ia],rho)

        # Published-style assigned-seed capture is already vectorized in this codebase.
        if bool(getattr(args,"qtaim_trace_seed_capture",True)) and (outer%seed_every==0):
            caps=_qtaim_seed_capture_batch(
                xa,rho,g,arclen[ia],args,
                seed_tree=seed_tree,seed_coords=seed_coords,
                seed_labels=seed_labels,seed_rho=seed_rho
            )
            hit_cap=np.array([c is not None for c in caps],bool)
            if np.any(hit_cap):
                for loc in np.flatnonzero(hit_cap):
                    gi=int(ia[int(loc)])
                    cap=caps[int(loc)]
                    labels[gi]=int(cap["label"])
                    seed_info[gi]=cap
                    status[gi]="SEED_CAPTURE"
                    trace_mode[gi]="seed_capture"
                    active[gi]=False
                keep=~hit_cap
                ia=ia[keep]; xa=xa[keep]; rho=rho[keep]; g=g[keep]; gn=gn[keep]
                if not len(ia):
                    continue

        # Keep the regular lanes from the already-evaluated field state. Low lanes
        # may advance through the dedicated rho-progress controller below; they must
        # never receive a second RK step in the same outer iteration.
        # A lane is "low-gradient" only if |grad rho| is small both absolutely and
        # relative to rho.  In density tails |grad rho|/rho tends to a constant of
        # order sqrt(8 IP) (~1 au), so an absolute threshold alone would freeze every
        # path that starts far from the molecule (rho < 1e-7) although its direction
        # grad rho/|grad rho| is perfectly defined there.
        _low_rel=float(getattr(args,"qtaim_trace_low_gradient_rel",1e-3))
        _is_low=(gn<low_thr)&(gn<_low_rel*np.maximum(np.abs(rho),1e-300))
        regular_ia_initial=ia[~_is_low]
        regular_x_initial=xa[~_is_low].copy()
        regular_g_initial=g[~_is_low].copy()
        regular_gn_initial=gn[~_is_low].copy()

        # -------------------- low-gradient lanes ---------------------
        low=_is_low
        advanced_low=np.zeros(n,bool)
        if np.any(low):
            low_ia=ia[low]
            low_x=xa[low]
            low_rho=rho[low]
            low_g=g[low]
            low_gn=gn[low]

            cp_objs,cp_dist=_qtaim_batch_near_known_cp(
                low_x,args,max_distance=float(getattr(args,"qtaim_cp_trace_confirm_radius",0.05))
            )
            strict_g=float(getattr(args,"cp_newton_strict_grad",1e-10))
            cp_kill=np.zeros(len(low_ia),bool)
            for j,gi0 in enumerate(low_ia):
                gi=int(gi0)
                if cp_objs[j] is not None and low_gn[j]<=strict_g:
                    try:
                        _,_,hess,_=field.point(x[gi])
                        ev=np.linalg.eigvalsh(np.asarray(hess,float))
                        sig=np.sign(np.where(np.abs(ev)<=args.cp_eig_tol,0.0,ev))
                        if np.count_nonzero(sig)==3:
                            status[gi]="CRITICAL_POINT"
                            trace_mode[gi]="cp"
                            active[gi]=False
                            cp_kill[j]=True
                            continue
                    except Exception:
                        pass
                low_steps[gi]=np.uint16(min(65535,int(low_steps[gi])+1))
                trace_mode[gi]="low_gradient"
                if int(low_steps[gi])>low_max:
                    status[gi]="LOW_GRADIENT_STAGNATION"
                    active[gi]=False
                    cp_kill[j]=True

            keep=~cp_kill
            low_ia=low_ia[keep]; low_x=low_x[keep]
            low_rho=low_rho[keep]; low_g=low_g[keep]; low_gn=low_gn[keep]
            if len(low_ia):
                if use_memory:
                    raw=low_g/np.maximum(low_gn[:,None],1e-30)
                    prev=prev_dir[low_ia]
                    alpha=low_gn/np.maximum(low_gn+reg_floor,1e-30)
                    v=alpha[:,None]*raw+(1.0-alpha)[:,None]*prev
                    nv=np.linalg.norm(v,axis=1)
                    badv=~np.isfinite(nv)|(nv<=1e-30)
                    if np.any(badv):
                        v[badv]=raw[badv]
                        nv=np.linalg.norm(v,axis=1)
                    v=v/np.maximum(nv[:,None],1e-30)
                else:
                    v=low_g/np.maximum(low_gn[:,None],1e-30)
                dot=np.sum(low_g*v,axis=1)
                v=np.where((dot<0.0)[:,None],-v,v)

                htry=np.minimum(h[low_ia],low_step_cap)
                accepted=np.zeros(len(low_ia),bool)
                xtrial_best=low_x.copy()
                rho_trial=np.full(len(low_ia),np.nan)
                for _ in range(bt_lim):
                    trial=low_x+htry[:,None]*v
                    try:
                        rt,_=_ias_gradient_values(field,trial,args)
                        rt=np.asarray(rt,float).ravel()
                    except Exception:
                        rt=np.full(len(trial),np.nan)
                    good_step=np.isfinite(rt)&(rt>low_rho+rho_tol)
                    newly=good_step&~accepted
                    if np.any(newly):
                        xtrial_best[newly]=trial[newly]
                        rho_trial[newly]=rt[newly]
                        accepted[newly]=True
                    unresolved=~accepted
                    if not np.any(unresolved):
                        break
                    htry[unresolved]*=0.5
                    low_backtracks[low_ia[unresolved]]=np.minimum(
                        65535,low_backtracks[low_ia[unresolved]]+1
                    )
                    htry=np.maximum(htry,hmin)

                if np.any(accepted):
                    ai=low_ia[accepted]
                    hh=htry[accepted]
                    x[ai]=xtrial_best[accepted]
                    arclen[ai]+=hh
                    steps[ai]+=1
                    reject_count[ai]=0
                    prev_dir[ai]=v[accepted]
                    have_prev[ai]=True
                    best_rho[ai]=np.maximum(best_rho[ai],rho_trial[accepted])
                    accepted_min[ai]=np.minimum(accepted_min[ai],hh)
                    accepted_max[ai]=np.maximum(accepted_max[ai],hh)
                    h[ai]=np.minimum(hmax,np.maximum(hmin,hh*1.2))
                    advanced_low[ai]=True

                fail=low_ia[~accepted]
                if len(fail):
                    reject_count[fail]=np.minimum(65535,reject_count[fail]+1)
                    floor=h[fail]<=hmin*(1.0+1e-9)
                    kill=floor|(reject_count[fail]>=max_rejects)
                    if np.any(kill):
                        status[fail[kill]]="LOW_GRADIENT_STAGNATION"
                        active[fail[kill]]=False

        # -------------------- regular DP5(4) lanes -------------------
        # These are exactly the lanes that were above the low-gradient threshold
        # in the current state evaluation. Reusing their cached gradient removes
        # one full AO/gradient pass per RK outer iteration.
        reg_keep=active[regular_ia_initial] & (~advanced_low[regular_ia_initial])
        ir=regular_ia_initial[reg_keep]
        if not len(ir):
            continue
        xr=regular_x_initial[reg_keep]
        g_reg=regular_g_initial[reg_keep]
        gn_reg=regular_gn_initial[reg_keep]
        hr=h[ir].copy()
        k1=g_reg/np.maximum(gn_reg[:,None],1e-30)

        try:
            p2=xr+hr[:,None]*(DP_A[1][0]*k1)
            _,g2=_ias_gradient_values(field,p2,args); g2=np.asarray(g2,float)
            n2=np.linalg.norm(g2,axis=1); ok2=np.isfinite(n2)&(n2>0); k2=g2/np.maximum(n2[:,None],1e-30)

            p3=xr+hr[:,None]*(DP_A[2][0]*k1+DP_A[2][1]*k2)
            _,g3=_ias_gradient_values(field,p3,args); g3=np.asarray(g3,float)
            n3=np.linalg.norm(g3,axis=1); ok3=np.isfinite(n3)&(n3>0); k3=g3/np.maximum(n3[:,None],1e-30)

            p4=xr+hr[:,None]*(DP_A[3][0]*k1+DP_A[3][1]*k2+DP_A[3][2]*k3)
            _,g4=_ias_gradient_values(field,p4,args); g4=np.asarray(g4,float)
            n4=np.linalg.norm(g4,axis=1); ok4=np.isfinite(n4)&(n4>0); k4=g4/np.maximum(n4[:,None],1e-30)

            p5=xr+hr[:,None]*(DP_A[4][0]*k1+DP_A[4][1]*k2+DP_A[4][2]*k3+DP_A[4][3]*k4)
            _,g5=_ias_gradient_values(field,p5,args); g5=np.asarray(g5,float)
            n5=np.linalg.norm(g5,axis=1); ok5=np.isfinite(n5)&(n5>0); k5=g5/np.maximum(n5[:,None],1e-30)

            p6=xr+hr[:,None]*(DP_A[5][0]*k1+DP_A[5][1]*k2+DP_A[5][2]*k3+DP_A[5][3]*k4+DP_A[5][4]*k5)
            _,g6=_ias_gradient_values(field,p6,args); g6=np.asarray(g6,float)
            n6=np.linalg.norm(g6,axis=1); ok6=np.isfinite(n6)&(n6>0); k6=g6/np.maximum(n6[:,None],1e-30)

            p7=xr+hr[:,None]*(DP_A[6][0]*k1+DP_A[6][1]*k2+DP_A[6][2]*k3+DP_A[6][3]*k4+DP_A[6][4]*k5+DP_A[6][5]*k6)
            _,g7=_ias_gradient_values(field,p7,args); g7=np.asarray(g7,float)
            n7=np.linalg.norm(g7,axis=1); ok7=np.isfinite(n7)&(n7>0); k7=g7/np.maximum(n7[:,None],1e-30)
            stage_ok=ok2&ok3&ok4&ok5&ok6&ok7
        except Exception:
            stage_ok=np.zeros(len(ir),bool)
            k3=k4=k5=k6=k7=np.zeros_like(k1)

        y5=xr+hr[:,None]*(DP_B5[0]*k1+DP_B5[2]*k3+DP_B5[3]*k4+DP_B5[4]*k5+DP_B5[5]*k6)
        y4=xr+hr[:,None]*(DP_B4[0]*k1+DP_B4[2]*k3+DP_B4[3]*k4+DP_B4[4]*k5+DP_B4[5]*k6+DP_B4[6]*k7)
        err=np.linalg.norm(y5-y4,axis=1)
        scale=atol+rtol*np.maximum.reduce(
            [np.ones(len(xr),float),
             np.linalg.norm(xr,axis=1),
             np.linalg.norm(y5,axis=1)]
        )
        ratio=err/np.maximum(scale,1e-30)
        accept=stage_ok&(ratio<=1.0)
        # Match scalar behavior: accept at the step floor only when the stage
        # evaluation itself is valid.
        accept|=((hr<=hmin*(1.0+1e-9))&stage_ok)

        if np.any(accept):
            ai=ir[accept]; hh=hr[accept]
            x[ai]=y5[accept]
            arclen[ai]+=hh
            steps[ai]+=1
            reject_count[ai]=0
            prev_dir[ai]=k7[accept]
            have_prev[ai]=True
            accepted_min[ai]=np.minimum(accepted_min[ai],hh)
            accepted_max[ai]=np.maximum(accepted_max[ai],hh)
            ee=np.maximum(ratio[accept],1e-16)
            fac=np.where(ratio[accept]==0.0,5.0,np.clip(0.9*ee**(-0.2),0.2,5.0))
            h[ai]=np.minimum(hmax,np.maximum(hmin,hh*fac))

        reject=~accept
        if np.any(reject):
            ri=ir[reject]
            old=hr[reject]
            rr=ratio[reject]
            fac=np.where(np.isfinite(rr),np.clip(0.9*np.maximum(rr,1e-16)**(-0.2),0.1,0.95),0.1)
            nh=np.maximum(hmin,old*fac)
            h[ri]=nh
            reject_count[ri]=np.minimum(65535,reject_count[ri]+1)
            kill=(nh<=hmin*(1.0+1e-9))&(reject_count[ri]>=max_rejects)
            if np.any(kill):
                status[ri[kill]]="STEP_FLOOR"
                active[ri[kill]]=False

        # The scalar tracer checks the termination budgets at the top of the loop;
        # we do it here as soon as a step has been accepted.
        aa=ir[active[ir]]
        if len(aa):
            arc_hit=arclen[aa]>=max_arc
            step_hit=steps[aa]>=max_steps
            if np.any(arc_hit):
                status[aa[arc_hit]]="MAX_ARCLENGTH"
                active[aa[arc_hit]]=False
            if np.any(step_hit):
                status[aa[step_hit]]="MAX_STEPS"
                active[aa[step_hit]]=False

    unresolved=np.flatnonzero(active | ((labels<0)&~np.isin(status,["NUCLEAR","SEED_CAPTURE"])))
    # Any lane not explicitly classified is not silently accepted.
    unresolved=np.unique(unresolved).astype(np.int32)
    results=[None]*n
    for i in range(n):
        if status[i] in {"NUCLEAR","SEED_CAPTURE"}:
            results[i]={
                "status":str(status[i]),"atom":int(labels[i]),"steps":int(steps[i]),
                "min_step":float(accepted_min[i] if np.isfinite(accepted_min[i]) else h[i]),
                "max_step":float(accepted_max[i] if accepted_max[i]>0 else h[i]),
                "arclength":float(arclen[i]),"position":x[i].tolist(),
                "trace_mode":str(trace_mode[i]),
                "low_gradient_steps":int(low_steps[i]),
                "low_gradient_backtracks":int(low_backtracks[i]),
                "best_rho":float(best_rho[i]),
                "batch_integrator":True,
                "seed_capture":seed_info[i],
            }

    if len(unresolved) and fallback:
        for i in unresolved:
            r=_trace_one_rk45_diagnostic(
                field,x0[int(i)],nuclei,args,
                attractor_radius=ar,max_arclength=max_arc
            )
            r["batch_integrator"]="scalar_reference_retry"
            results[int(i)]=r

    for i in range(n):
        if results[i] is None:
            results[i]={
                "status":str(status[i]),"atom":-1,"steps":int(steps[i]),
                "min_step":float(accepted_min[i] if np.isfinite(accepted_min[i]) else h[i]),
                "max_step":float(accepted_max[i] if accepted_max[i]>0 else h[i]),
                "arclength":float(arclen[i]),"position":x[i].tolist(),
                "trace_mode":str(trace_mode[i]),
                "low_gradient_steps":int(low_steps[i]),
                "low_gradient_backtracks":int(low_backtracks[i]),
                "best_rho":float(best_rho[i]),
                "batch_integrator":True,
            }

    elapsed=time.perf_counter()-perf_t0
    _ias_perf_bump(args,"rk45_batch_calls",1)
    _ias_perf_bump(args,"rk45_batch_points",n)
    _ias_perf_bump(args,"rk45_batch_wall_seconds",elapsed)
    return results
