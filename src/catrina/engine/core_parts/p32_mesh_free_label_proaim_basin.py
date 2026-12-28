# CATRINA engine, part p32_mesh_free_label_proaim_basin: Mesh-free label PROAIM basin (definition-based safety net for IAS-first)
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 42233-43951 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Mesh-free label PROAIM basin (definition-based safety net for IAS-first)
# -----------------------------------------------------------------------------
#
# Why.  The IAS-first backend builds every interatomic surface explicitly from the
# stable manifolds of the BCPs.  This is the most accurate route, but it is also the
# one that meets the known hard cases of QTAIM partitioning: surfaces that fold near
# ring/cage CPs (bicyclo[1.1.1]pentane, cubane), seams where three or more basins
# meet, almost-degenerate BCP/RCP pairs, non-nuclear attractors, and very flat
# densities between distant fragments.  Each of these can stop the surface
# construction even though the basins themselves are perfectly well defined.
#
# What.  A basin is, by definition, the set of points whose gradient path ends at the
# attractor (Bader 1990).  This backend uses only that definition:
#   * atomic rays from every attractor (nuclei and NNA pseudo-atoms), Lebedev
#     directions (PROAIM layout: Biegler-Koenig, Bader and Tang, J. Comput. Chem. 3,
#     317 (1982); AIMAll inner/outer regions);
#   * a beta sphere per attractor whose surface is verified by gradient-path labels;
#   * labels sampled along each ray, completed with labels of the neighbouring rays
#     (thin slivers of foreign basins), and every label change located by bisection of
#     the gradient-path label.  Labelling points by their steepest-ascent path is the
#     basis of the grid partition of Rodriguez et al., J. Comput. Chem. 30, 1082 (2009);
#     allowing several basin-boundary crossings per ray is what AIMAll's Promega
#     (5th-order) method does (up to five; AIMQB manual, version 19.10.12).  Bisection
#     is our choice: a label is a step function along the ray, and bisection is the only
#     root finder that needs nothing but that step;
#   * Gauss-Legendre panels on each owned radial interval.
# It needs no surface mesh, so it cannot fail for geometric reasons; its accuracy is
# controlled by the angular grid, which is escalated until the electron number closes.
# It is used automatically when the IAS-first construction raises, and can be chosen
# directly with --qtaim-primary-basin-backend label_proaim.

_QTAIM_LABEL_PROAIM_BACKEND="label_proaim_ray_quadrature"


class _QTAIMSkipScopeAnnotation(Exception):
    """Skips the IAS-mesh scope annotation of the surface certificate (label-PROAIM)."""


class _QTAIMLabelPoolError(RuntimeError):
    """The label-PROAIM worker pool failed or stalled; the basin is retraced serially."""


def _trace_euler_batch(field, points, nuclei, args, *, attractor_radius=None, max_arclength=None, order=1):
    """First-order (Euler) steepest-ascent paths, vectorized over lanes: AIMAll's Promega 1st-order tracer
    (order=2: Heun's second-order Runge-Kutta, two field calls per step, the integrator that Rodriguez et al.
    found fastest at equal accuracy).

    x_{k+1} = x_k + h grad(rho)/|grad(rho)|, one field call per step (Dormand-Prince needs six).  A step that
    lowers the density is rejected and retried with h reduced by 25 % (Rodriguez et al., J. Comput. Chem. 30,
    1082 (2009)); an accepted step lets h grow by 25 % up to --qtaim-euler-hmax, and h shrinks when successive
    gradients turn by more than 20 degrees.  A path ends inside the capture (trust) sphere of an attractor.
    Returns the trace dictionaries of _trace_rk45_batch (atom, status, steps, arclength); lanes that do not
    reach an attractor are returned with atom -1 so that the caller re-traces them with Dormand-Prince."""
    x0=np.asarray(points,float).reshape(-1,3)
    n=len(x0)
    if n==0:
        return []
    nuclei=np.asarray(nuclei,float)
    endpoint_positions=_qtaim_endpoint_positions(nuclei,args)
    ar=_qtaim_endpoint_capture_radii(endpoint_positions,attractor_radius,args)
    max_arc=float(max_arclength if max_arclength is not None else getattr(args,"basin_max_arclength",160.0))
    hmax=float(getattr(args,"qtaim_euler_hmax",0.25))
    h0=float(getattr(args,"qtaim_euler_h0",0.05))
    hmin=float(getattr(args,"qtaim_euler_hmin",1e-4))
    max_steps=int(getattr(args,"qtaim_euler_max_steps",4000))
    x=x0.copy()
    atom=np.full(n,-1,np.int64)
    status=np.full(n,"ACTIVE",object)
    active=np.ones(n,bool)
    h=np.full(n,h0,float)
    arc=np.zeros(n,float)
    nstep=np.zeros(n,np.int64)
    rho_old=np.full(n,-np.inf,float)
    g_old=np.zeros((n,3),float)
    x_old=x.copy()
    evals=0
    for _it in range(max_steps):
        ia=np.flatnonzero(active)
        if not len(ia):
            break
        d=np.linalg.norm(x[ia][:,None,:]-endpoint_positions[None,:,:],axis=2)
        near=np.argmin(d,axis=1)
        hit=d[np.arange(len(ia)),near]<=ar[near]
        if np.any(hit):
            atom[ia[hit]]=near[hit]; status[ia[hit]]="NUCLEAR"; active[ia[hit]]=False
            ia=ia[~hit]
        if not len(ia):
            break
        try:
            rho,g=_ias_gradient_values(field,x[ia],args)
        except Exception:
            status[ia]="FIELD_ERROR"; active[ia]=False
            continue
        evals+=len(ia)
        rho=np.asarray(rho,float).ravel(); g=np.asarray(g,float).reshape(-1,3)
        gn=np.linalg.norm(g,axis=1)
        bad=~(np.isfinite(rho)&np.isfinite(gn))
        if np.any(bad):
            status[ia[bad]]="NONFINITE"; active[ia[bad]]=False
        ok=~bad
        # density went down: reject the step, go back and shorten it
        down=ok&(rho<rho_old[ia]-1e-14*np.abs(rho_old[ia]))&(nstep[ia]>0)
        if np.any(down):
            j=ia[down]
            x[j]=x_old[j]; arc[j]-=h[j]; h[j]*=0.75
            dead=j[h[j]<hmin]
            if len(dead):
                status[dead]="STEP_UNDERFLOW"; active[dead]=False
            live=j[h[j]>=hmin]
            if len(live):
                gl=g_old[live]; gnl=np.linalg.norm(gl,axis=1)
                x[live]=x_old[live]+h[live,None]*gl/np.maximum(gnl,1e-300)[:,None]
                arc[live]+=h[live]
        acc=ok&~down
        if not np.any(acc):
            continue
        j=ia[acc]; gj=g[acc]; gnj=gn[acc]
        flat=gnj<1e-12
        if np.any(flat):
            status[j[flat]]="LOW_GRADIENT"; active[j[flat]]=False
            j=j[~flat]; gj=gj[~flat]; gnj=gnj[~flat]; rj=rho[acc][~flat]
        else:
            rj=rho[acc]
        if not len(j):
            continue
        u=gj/gnj[:,None]
        # curvature control: shrink when the direction turns by more than ~20 degrees
        uold=g_old[j]/np.maximum(np.linalg.norm(g_old[j],axis=1),1e-300)[:,None]
        cosang=np.where(nstep[j]>0,np.sum(u*uold,axis=1),1.0)
        h[j]=np.where(cosang<0.94,np.maximum(hmin,0.5*h[j]),np.minimum(hmax,1.25*h[j]))
        x_old[j]=x[j]; g_old[j]=gj; rho_old[j]=rj
        if order>=2:
            # Heun: average of the directions at x and at the Euler predictor
            try:
                _rp,_gp=_ias_gradient_values(field,x[j]+h[j,None]*u,args)
                evals+=len(j)
                _gp=np.asarray(_gp,float).reshape(-1,3); _gpn=np.linalg.norm(_gp,axis=1)
                _okp=np.isfinite(_gpn)&(_gpn>1e-12)
                up=np.where(_okp[:,None],_gp/np.maximum(_gpn,1e-300)[:,None],u)
                v=0.5*(u+up); vn=np.linalg.norm(v,axis=1)
                u=np.where((vn>1e-12)[:,None],v/np.maximum(vn,1e-300)[:,None],u)
            except Exception:
                pass
        x[j]=x[j]+h[j,None]*u
        arc[j]+=h[j]; nstep[j]+=1
        long_=arc[j]>max_arc
        if np.any(long_):
            status[j[long_]]="MAX_ARC"; active[j[long_]]=False
    status[active]="MAX_STEPS"
    try:
        st=getattr(args,"_qtaim_euler_stats",None)
        if isinstance(st,dict):
            st["paths"]=st.get("paths",0)+n; st["evals"]=st.get("evals",0)+evals
            st["unresolved"]=st.get("unresolved",0)+int(np.count_nonzero(atom<0))
    except Exception:
        pass
    integ="HEUN_RK2_NORMALIZED_GRADIENT" if order>=2 else "EULER_FIRST_ORDER_NORMALIZED_GRADIENT"
    return [{"atom":int(atom[i]),"status":str(status[i]),"steps":int(nstep[i]),"arclength":float(arc[i]),
             "integrator":integ} for i in range(n)]


def _qtaim_label_trace(field, pts, X, targs, cap, max_arc, tracer):
    """Labels of the steepest-ascent paths of pts with the chosen integrator: 'dp45' (Dormand-Prince RK5(4),
    AIMAll's Promega 5th order), 'euler' (first order, Promega 1st order) or 'rk2' (Heun); paths that the
    low-order tracers leave unresolved are traced again with Dormand-Prince."""
    pts=np.asarray(pts,float).reshape(-1,3)
    lab=np.full(len(pts),-1,np.int64)
    if not len(pts):
        return lab
    if tracer in ("euler","rk2"):
        res=_trace_euler_batch(field,pts,X,targs,attractor_radius=cap,max_arclength=max_arc,
                               order=2 if tracer=="rk2" else 1)
        for i,r in enumerate(res):
            if r.get("status")=="NUCLEAR" and int(r.get("atom",-1))>=0:
                lab[i]=int(r["atom"])
        redo=np.flatnonzero(lab<0)
        if len(redo):
            lab[redo]=_qtaim_label_trace(field,pts[redo],X,targs,cap,max_arc,"dp45")
        return lab
    res=_trace_rk45_batch(field,pts,X,targs,attractor_radius=cap,max_arclength=max_arc,scalar_retry=True)
    if len(res)!=len(pts):
        raise RuntimeError(f"label-PROAIM trace cardinality mismatch: {len(pts)} points, {len(res)} results")
    for i,r in enumerate(res):
        a,tr=_qtaim_normalize_endpoint_result(r)
        if tr.get("status") in {"NUCLEAR","SEED_CAPTURE"} and int(a)>=0:
            lab[i]=int(a)
    return lab


def _qtaim_label_tracer_for(mode, bulk):
    """Integrator of a label-PROAIM path.  Bisection midpoints and beta-sphere checks lie at or near an
    interatomic surface and always use Dormand-Prince (Promega 5th order).  The bulk samples of the rays use
    the integrator of --qtaim-label-tracer: euler (Promega 1st order), rk2 (Heun), dp45, or auto = rk2; with
    a low-order bulk integrator the samples next to every label change are re-traced with Dormand-Prince, and
    in auto mode a rung that fails its checks is recomputed with Dormand-Prince everywhere before the angular
    rule is refined (cheap algorithm first, then the expensive one, as AIMAll's Auto)."""
    if not bulk:
        return "dp45"
    mode=str(mode or "auto").lower()
    if mode in ("euler","rk2","dp45"):
        return mode
    return "rk2"


def _qtaim_worker_label_proaim(payload):
    """Worker task: gradient-path labels of a block of label-PROAIM points."""
    bi,pts,batch,cap,steps=payload[:5]
    tracer=payload[5] if len(payload)>5 else "dp45"
    wargs=_QTAIM_WORKER_ARGS
    try:
        wargs.qtaim_rk45_batch_size=int(batch)
        wargs.basin_hmax,wargs.basin_h0,wargs.basin_rtol,wargs.basin_atol=(float(v) for v in steps)
    except Exception:
        pass
    pts=np.asarray(pts,float)
    if tracer=="euler":
        return int(bi),_qtaim_label_trace(_QTAIM_WORKER_FIELD,pts,_QTAIM_WORKER_NUCLEI,wargs,np.asarray(cap,float),
                                          float(getattr(wargs,"qtaim_ray_endpoint_trace_max_arc",64.0)),"euler")
    res=_trace_rk45_batch(
        _QTAIM_WORKER_FIELD,pts,_QTAIM_WORKER_NUCLEI,wargs,
        attractor_radius=np.asarray(cap,float),
        max_arclength=float(getattr(wargs,"qtaim_ray_endpoint_trace_max_arc",64.0)),
        scalar_retry=True,
    )
    lab=np.full(len(pts),-1,np.int64)
    for i,r in enumerate(res):
        a,tr=_qtaim_normalize_endpoint_result(r)
        if tr.get("status") in {"NUCLEAR","SEED_CAPTURE"} and int(a)>=0:
            lab[i]=int(a)
    return int(bi),lab


def _qtaim_label_proaim_labels(field, pts, X, beta, targs, stats, fast=False, bulk=False):
    """Basin label of every point (-1 = path not resolved).

    Points inside a verified beta sphere get that attractor directly; every other point
    is classified by its steepest-ascent path (vectorized Dormand-Prince tracer).
    fast=True uses the coarse step profile (stats['_targs_fast']) for points that are not
    close to a basin boundary (label samples, wide bisection brackets)."""
    # low-order paths only for the bulk samples of the rays; bisection midpoints lie at a surface by construction
    tracer=_qtaim_label_tracer_for(stats.get("_tracer_mode","dp45"),bulk)
    if fast and stats.get("_targs_fast") is not None:
        targs=stats["_targs_fast"]
    pts=np.asarray(pts,float).reshape(-1,3)
    lab=np.full(len(pts),-1,np.int64)
    if not len(pts):
        return lab
    blk=32768
    for s in range(0,len(pts),blk):
        P=pts[s:s+blk]
        d=np.linalg.norm(P[:,None,:]-X[None,:,:],axis=2)
        inside=d<beta[None,:]
        hit=np.any(inside,axis=1)
        if np.any(hit):
            sub=lab[s:s+blk]
            sub[hit]=np.argmax(inside[hit],axis=1)
    todo=np.nonzero(lab<0)[0]
    stats["beta_shortcut"]=int(stats.get("beta_shortcut",0))+int(len(pts)-len(todo))
    # a path that enters the smallest verified beta sphere of any attractor has reached
    # that attractor's basin: stop it there instead of following the nuclear cusp down
    # to 0.03 bohr, where the adaptive step becomes tiny
    cap=np.asarray(stats.get("_capture_radius",getattr(targs,"attractor_radius",0.03)),float)
    pool=stats.get("_pool")
    nw=int(stats.get("_workers",1))
    if pool is not None and nw>1 and len(todo)>=256:
        # independent paths: blocks in the worker pool, labels collected in order
        nb=max(nw,min(8*nw,len(todo)//128))
        blocks=[b for b in np.array_split(todo,nb) if len(b)]
        batch=int(targs.qtaim_rk45_batch_size)
        steps=(getattr(targs,"basin_hmax",0.15),getattr(targs,"basin_h0",0.04),
               getattr(targs,"basin_rtol",2e-8),getattr(targs,"basin_atol",2e-10))
        # A worker killed by the operating system (out of memory) loses its task and
        # imap would wait for ever; each result therefore has a deadline that follows
        # the slowest block seen so far.
        it_=pool.imap(_qtaim_worker_label_proaim,[(k,pts[b],batch,cap,steps,tracer) for k,b in enumerate(blocks)],chunksize=1)
        t_last=time.perf_counter(); slowest=0.0
        first_deadline=float(getattr(targs,"qtaim_label_proaim_block_timeout",3600.0))
        for _n in range(len(blocks)):
            deadline=first_deadline if slowest<=0.0 else max(600.0,20.0*slowest)
            try:
                bi,lb=it_.next(timeout=deadline)
            except mp.TimeoutError:
                raise _QTAIMLabelPoolError(f"worker pool returned no result for {deadline:.0f} s (block {_n+1}/{len(blocks)})")
            now=time.perf_counter(); slowest=max(slowest,now-t_last); t_last=now
            lab[blocks[bi]]=lb
        stats["traced"]=int(stats.get("traced",0))+int(len(todo))
        return lab
    # traced in chunks: only the label of each path is kept (the trace records of
    # 1e5-1e6 paths would otherwise hold gigabytes)
    chunk=max(1024,int(getattr(targs,"qtaim_label_proaim_trace_chunk",16384)))
    for c0 in range(0,len(todo),chunk):
        sub_idx=todo[c0:c0+chunk]
        lab[sub_idx]=_qtaim_label_trace(field,pts[sub_idx],X,targs,cap,
                                        float(getattr(targs,"qtaim_ray_endpoint_trace_max_arc",64.0)),tracer)
        stats["traced"]=int(stats.get("traced",0))+int(len(sub_idx))
    return lab


def _qtaim_label_proaim_beta(field, mol, args, X, targs, stats):
    """Beta-sphere radii whose whole surface is verified to belong to the attractor."""
    n=len(X)
    try:
        beta,_=_qtaim_beta_sphere_radii(field,mol,args)
        beta=np.asarray(beta,float)[:n]
        if len(beta)<n:
            beta=np.concatenate([beta,np.full(n-len(beta),0.3)])
    except Exception:
        beta=np.full(n,0.3)
    # every interatomic surface of A passes through its bond CPs, and ring/cage CPs lie
    # on surfaces too: the sphere must stay clear of all of them.  In water the O-H BCP is
    # only 0.28 bohr from H, inside the trust radius, and a sparse label test can miss the
    # small cap of the sphere that crosses the surface.
    try:
        _cps=[c for c in (getattr(args,"_qtaim_cps_cache",None) or []) if str(getattr(c,"cp_type","")) in {"BCP","RCP","CCP"}]
        _cpx=np.asarray([c.position for c in _cps],float).reshape(-1,3)
    except Exception:
        _cpx=np.empty((0,3))
    for A in range(n):
        if not np.isfinite(beta[A]) or beta[A]<=0.0:
            beta[A]=0.3
        if len(_cpx):
            beta[A]=min(beta[A],0.75*float(np.min(np.linalg.norm(_cpx-X[A],axis=1))))
        if n>1:
            # the gradient trust radius can collapse for hydrogen (|grad rho| small and
            # anisotropic); start from 30 % of the nearest-attractor distance then, because
            # the label test below decides anyway
            d=np.linalg.norm(X-X[A],axis=1); d[A]=np.inf
            beta[A]=min(max(beta[A],0.30*float(np.min(d))),0.45*float(np.min(d)))
            if len(_cpx):
                beta[A]=min(beta[A],0.75*float(np.min(np.linalg.norm(_cpx-X[A],axis=1))))
    dirs,_=_qtaim_ray_angular_quadrature(int(getattr(args,"qtaim_label_proaim_beta_check_points",302)),0,rule="lebedev")
    zero=np.zeros(n)
    pending=list(range(n)); history={}
    for _ in range(8):
        if not pending:
            break
        P=np.concatenate([X[A][None,:]+beta[A]*dirs for A in pending])
        lab=_qtaim_label_proaim_labels(field,P,X,zero,targs,stats).reshape(len(pending),len(dirs))
        nxt=[]
        for k,A in enumerate(pending):
            bad=int(np.count_nonzero(lab[k]!=A))
            history.setdefault(int(A),[]).append({"beta":float(beta[A]),"foreign_or_unresolved":bad})
            if bad:
                beta[A]*=0.6; nxt.append(A)
        pending=nxt
    if pending:
        raise RuntimeError(f"label-PROAIM could not verify a beta sphere for attractors {[int(a)+1 for a in pending]}")
    # the test samples the sphere; keep a 10 % margin to the verified radius
    return 0.9*beta,history


def _qtaim_label_proaim_outer_radius(field, X, A, dmax, args, stats):
    """Outer radius of the rays of attractor A from a bound on the omitted tail mass.

    A fixed 12 bohr beyond the farthest attractor is far too short for diffuse anions
    (H-, F-, OH-, CN-...): their density decays as exp(-kappa r) with kappa = 2 sqrt(2 EA)
    of only 0.5-1 bohr^-1.  The density is probed on 302 directions every bohr; for an
    exponential tail rho(r) = c exp(-kappa r) the mass outside the sphere of radius R is
    4 pi int_R^inf rho r^2 dr = 4 pi rho(R) R^2/kappa (1 + 2/(kappa R) + 2/(kappa R)^2),
    with kappa from the last two radii.  The smallest R whose bound (summed over the
    directions with their solid-angle weights) is below --qtaim-label-proaim-tail-electrons
    (1e-7 e) is used, never less than 12 bohr beyond the farthest attractor."""
    cache=stats.setdefault("_rlim_cache",{})
    if int(A) in cache:
        return cache[int(A)]
    tail_min=float(getattr(args,"qtaim_label_proaim_tail",12.0))
    eps=float(getattr(args,"qtaim_label_proaim_tail_electrons",1.0e-7))
    rcap=float(dmax)+float(getattr(args,"qtaim_label_proaim_tail_max",60.0))
    dirs,w=_qtaim_ray_angular_quadrature(302,0,rule="lebedev")
    radii=np.arange(float(dmax)+4.0,rcap+1.0,1.0)
    P=(X[A][None,None,:]+dirs[:,None,:]*radii[None,:,None]).reshape(-1,3)
    rho=np.abs(np.asarray(_qtaim_scalar_values_chunked(field,P,args,context="label_proaim_tail_probe"),float)).reshape(len(dirs),len(radii))
    R=float(radii[-1]); bound_at=float("nan")
    for j in range(1,len(radii)):
        r=radii[j]; r0=np.maximum(rho[:,j-1],1e-300); r1=np.maximum(rho[:,j],1e-300)
        kap=np.clip(np.log(r0/r1)/(radii[j]-radii[j-1]),0.05,50.0)
        m=4.0*np.pi*r1*r*r/kap*(1.0+2.0/(kap*r)+2.0/(kap*r)**2)
        b=float(np.dot(w,m))/(4.0*np.pi)
        if b<eps:
            R=float(r); bound_at=b
            break
    else:
        bound_at=b
    R=max(R,float(dmax)+tail_min)
    cache[int(A)]=(R,bound_at)
    return R,bound_at


def _qtaim_label_proaim_sample_radii(beta, dmax, rlim, h_in, h_out):
    """Label sample radii along one ray: fine inside the molecule, coarse in the tail."""
    r=[float(beta)]
    inner_end=float(dmax)+2.0
    while r[-1]<rlim-1e-12:
        h=h_in if r[-1]<inner_end else (2.0*h_in if r[-1]<inner_end+3.0 else h_out)
        r.append(min(rlim,r[-1]+h))
    return np.asarray(r,float)


def _qtaim_label_proaim_panels(a, b, order, w0, growth, wmax):
    """Composite Gauss-Legendre nodes on [a,b] with the r^2 dr volume weight.

    The first panel is at most half the starting radius: an owned interval that starts
    close to a heavy nucleus (small beta sphere) crosses the core shells there, and a
    fixed 0.2-bohr first panel left 1e-3 e (Hg, Og; beta = 0.02-0.05 bohr) against a dense
    reference, while the relative first panel keeps every tested segment below 1e-10 e."""
    if not (np.isfinite(a) and np.isfinite(b)) or b<=a:
        return np.empty(0),np.empty(0)
    xg,wg=_qtaim_leggauss_cached(int(order))
    bounds=[a]; w=min(float(w0),max(0.5*float(a),1.0e-4))
    while bounds[-1]<b-1e-14:
        bounds.append(min(b,bounds[-1]+w)); w=min(wmax,w*growth)
    lo=np.asarray(bounds[:-1]); hi=np.asarray(bounds[1:])
    mid=0.5*(lo+hi); half=0.5*(hi-lo)
    r=(mid[:,None]+half[:,None]*xg[None,:]).ravel()
    wr=(half[:,None]*wg[None,:]).ravel()*r*r
    return r,wr


def _qtaim_label_proaim_generic_rotation():
    """Fixed generic orientation of the label-PROAIM angular rules.

    Lebedev points lie on the coordinate planes and axes, and molecules are usually
    given in a symmetry frame, so whole families of rays would run exactly inside
    mirror-plane interatomic surfaces (bicyclo[1.1.1]pentane: the C-C sheets in z=0
    and y=0), where the label of a point is decided by round-off.  The rules are exact
    for the same spherical harmonics after any rotation, so they are applied in a fixed,
    generic orientation (Euler angles 0.6435, 1.1071, 0.3398 rad)."""
    _a,_b,_c=0.6435011087932844,1.1071487177940904,0.3398369094541219
    _Rz=lambda t: np.array([[np.cos(t),-np.sin(t),0.0],[np.sin(t),np.cos(t),0.0],[0.0,0.0,1.0]])
    _Ry=lambda t: np.array([[np.cos(t),0.0,np.sin(t)],[0.0,1.0,0.0],[-np.sin(t),0.0,np.cos(t)]])
    return _Rz(_a)@_Ry(_b)@_Rz(_c)


def _qtaim_label_proaim_build(field, mol, args, nang, X, beta, targs, stats, atoms=None, *,
                              dirs_override=None, angw_override=None, include_beta=True,
                              ray_info=None, ck_tag=None):
    """One complete label-PROAIM basin at a fixed outer angular grid.

    dirs_override/angw_override replace the rotated Lebedev rule by explicit directions
    and weights (the adaptive spherical-triangle rule uses them), include_beta=False
    leaves out the beta-sphere quadrature (added once by the caller), and ray_info, a
    dict, receives per-ray results: own-interval electrons and Laplacian, the number of
    owned intervals, the electrons in owned intervals after the first one (re-entry),
    a label signature and the ray index of every outer quadrature point."""
    t0=time.perf_counter()
    n=len(X)
    # atoms whose basins are (re)built at this angular level; the others keep the
    # quadrature of the previous level (each basin is integrated from its own rays)
    sel=list(range(n)) if atoms is None else sorted(int(a) for a in atoms)
    if dirs_override is None:
        dirs,angw=_qtaim_ray_angular_quadrature(int(nang),0,rule="lebedev")
        if bool(getattr(args,"qtaim_label_proaim_rotate_grid",True)):
            dirs=dirs@_qtaim_label_proaim_generic_rotation().T
    else:
        dirs=np.asarray(dirs_override,float).reshape(-1,3)
        dirs=dirs/np.linalg.norm(dirs,axis=1)[:,None]
        angw=np.asarray(angw_override,float).ravel()
        if len(angw)!=len(dirs):
            raise ValueError("label-PROAIM: angw_override and dirs_override differ in length")
    nd=len(dirs)
    _grid_txt=f"Lebedev {nd}" if dirs_override is None else f"adaptive batch {ck_tag or ''} ({nd} rays)"
    h_in=float(getattr(args,"qtaim_label_proaim_label_step",0.25))
    h_out=float(getattr(args,"qtaim_label_proaim_tail_label_step",1.0))
    tail=float(getattr(args,"qtaim_label_proaim_tail",12.0))
    rho_tail=float(getattr(args,"qtaim_label_proaim_rho_tail",1e-10))
    btol=float(getattr(args,"qtaim_label_proaim_bisection_tol",1e-6))
    knn=int(getattr(args,"qtaim_label_proaim_neighbour_rays",6))
    rlim=np.zeros(n); tail_bound=np.zeros(n)
    for A in range(n):
        _d=np.linalg.norm(X-X[A],axis=1)
        rlim[A],tail_bound[A]=_qtaim_label_proaim_outer_radius(field,X,A,float(np.max(_d)) if n>1 else 0.0,args,stats)
    # ---- restart checkpoint ------------------------------------------------------
    # A label-PROAIM basin of a large molecule traces 1e6 paths (an hour on one core);
    # the labelled samples and the bisection state are saved, so an interrupted run
    # (wall-time limit, out of memory, power cut) resumes where it stopped.
    ck_path=None
    if stats.get("_ckpt_dir"):
        _h=hashlib.sha256()
        _h.update(f"{SCRIPT_VERSION}|{getattr(args,'_qtaim_active_state_fp','')}|{nd}|{h_in}|{h_out}|{tail}|{rho_tail}|{btol}|{knn}".encode())
        _h.update(f"tracer={stats.get('_tracer_mode','dp45')}|{getattr(args,'qtaim_euler_hmax',0.25)}".encode())
        _h.update(np.ascontiguousarray(np.round(dirs,12)).tobytes())
        if atoms is not None:
            _h.update(repr(sel).encode())
        _h.update(np.ascontiguousarray(np.round(X,10)).tobytes()); _h.update(np.ascontiguousarray(np.round(beta,10)).tobytes())
        _h.update(repr([round(float(x),6) for x in rlim]).encode())
        # labels depend on the capture spheres (attractor positions and radii)
        _h.update(repr([round(float(x),8) for x in np.ravel(stats.get("_capture_radius",0.0))]).encode())
        _h.update(np.ascontiguousarray(np.round(_qtaim_endpoint_positions(X,args,strict=False),10)).tobytes())
        try:
            _lim=(getattr(args,"_qtaim_nuclear_attractor_registry",None) or {}).get("capture_radius_limits")
        except Exception:
            _lim=None
        _h.update(repr(_lim).encode())
        ck_key=_h.hexdigest()
        if ck_tag:
            ck_path=Path(stats["_ckpt_dir"])/f"label_proaim_{ck_tag}.npz"
        else:
            ck_path=Path(stats["_ckpt_dir"])/(f"label_proaim_L{nd}.npz" if atoms is None else f"label_proaim_L{nd}_part.npz")
    ck_last=[time.perf_counter()]

    def ck_save(stage, extra=None):
        if ck_path is None:
            return
        keys=sorted(rays)
        data={"key":np.array(ck_key),"stage":np.array(stage),
              "keys":np.asarray(keys,np.int64).reshape(-1,2),
              "len":np.asarray([len(rays[k][0]) for k in keys],np.int64),
              "rs":np.concatenate([rays[k][0] for k in keys]),
              "lb":np.concatenate([rays[k][1] for k in keys]).astype(np.int64)}
        data.update(extra or {})
        tmp=ck_path.with_name(ck_path.name+".tmp.npz")
        try:
            np.savez(tmp,**data); os.replace(tmp,ck_path)
        except Exception as _e:
            log(f"QTAIM LABEL-PROAIM checkpoint not written: {type(_e).__name__}: {_e}","WARN")
        ck_last[0]=time.perf_counter()

    def ck_load():
        try:
            if ck_path is None or not ck_path.exists():
                return None
            z=dict(np.load(ck_path,allow_pickle=False))
            if str(z["key"])!=ck_key:
                return None
            off=np.concatenate([[0],np.cumsum(z["len"])])
            for t,(A,i) in enumerate(z["keys"].tolist()):
                rays[(int(A),int(i))]=[z["rs"][off[t]:off[t+1]].copy(),z["lb"][off[t]:off[t+1]].copy()]
            return z
        except Exception as _e:
            log(f"QTAIM LABEL-PROAIM checkpoint unreadable, recomputing: {type(_e).__name__}: {_e}","WARN")
            return None
    # ---- per-ray label samples -------------------------------------------------
    rays={}           # (A,i) -> [radii, labels]
    for A in sel:
        d=np.linalg.norm(X-X[A],axis=1)
        dmax=float(np.max(d)) if n>1 else 0.0
        rs=_qtaim_label_proaim_sample_radii(beta[A],dmax,rlim[A],h_in,h_out)
        for i in range(nd):
            rays[(A,i)]=[rs.copy(),None]

    def label_rays(keys):
        """Label the (still unlabelled) samples of the given rays in one batch."""
        P=[]; own=[]
        for k in keys:
            A,i=k; rs,lb=rays[k]
            if lb is None:
                lb=np.full(len(rs),-3,np.int64); rays[k][1]=lb
            idx=np.nonzero(lb==-3)[0]
            if len(idx):
                P.append(X[A][None,:]+rs[idx,None]*dirs[i][None,:]); own.append((k,idx))
        if not P:
            return
        P=np.concatenate(P)
        # streamed in AO-sized blocks: one call for 1e5-1e6 points would build the
        # full AO table at once (bicyclo[1.1.1]pentane, 267 AOs: > 5 GB)
        rho=np.asarray(_qtaim_scalar_values_chunked(field,P,args,context="label_proaim_samples"),float).ravel()
        lab=np.full(len(P),-2,np.int64)          # -2: tail, inherits the previous label
        live=np.nonzero(np.isfinite(rho)&(rho>=rho_tail))[0]
        lab[live]=_qtaim_label_proaim_labels(field,P[live],X,beta,targs,stats,fast=True,bulk=True)
        pos=0
        for k,idx in own:
            rays[k][1][idx]=lab[pos:pos+len(idx)]; pos+=len(idx)

    tree=cKDTree(dirs)
    _,nbr=tree.query(dirs,k=min(nd,knn+1))
    ck=ck_load()
    if ck is not None:
        log(f"QTAIM LABEL-PROAIM {_grid_txt}: checkpoint HIT ({str(ck['stage'])}); "
            "labelled samples restored","CHECKPOINT")
    else:
        label_rays(list(rays.keys()))
    stats["coarse_samples"]=int(sum(len(v[0]) for v in rays.values()))
    log(f"QTAIM LABEL-PROAIM {_grid_txt}: label samples {stats['coarse_samples']} on {len(rays)} rays "
        f"(traced so far {stats.get('traced',0)}) {time.perf_counter()-t0:.0f}s","QTAIM")

    def runs(A,i):
        """Foreign-label runs (label, mid radius) of a ray, after tail inheritance."""
        rs,lb=rays[(A,i)]
        lab=lb.copy(); lab[0]=A
        for j in range(1,len(lab)):
            if lab[j]<0:
                lab[j]=lab[j-1]
        out=[]; j=0
        while j<len(lab):
            if lab[j]!=A:
                k=j
                while k+1<len(lab) and lab[k+1]==lab[j]:
                    k+=1
                out.append((int(lab[j]),0.5*(rs[j]+rs[k])))
                j=k+1
            else:
                j+=1
        return out

    # ---- neighbour completion: thin foreign slivers missed between two samples ----
    # A foreign interval seen on a neighbouring ray (same label, similar radius) but not
    # on this ray is sampled here too; repeated until no ray changes, so a sliver that is
    # wide enough to be seen on one ray propagates to all rays that cross it.
    inserted=int(ck["inserted"]) if ck is not None else 0
    for _round in range(0 if ck is not None else int(getattr(args,"qtaim_label_proaim_neighbour_rounds",4))):
        touched=[]
        for A in sel:
            runs_A=[runs(A,i) for i in range(nd)]
            for i in range(nd):
                mine=runs_A[i]
                extra=[]
                for j in nbr[i][1:]:
                    for l,rm in runs_A[int(j)]:
                        if not any(l==l2 and abs(rm-r2)<0.75 for l2,r2 in mine):
                            extra.append(rm)
                if not extra:
                    continue
                rs,lb=rays[(A,i)]
                add=[r for r in sorted(set(np.round(extra,6))) if np.min(np.abs(rs-r))>0.2*h_in]
                if add:
                    order=np.argsort(np.concatenate([rs,add]),kind="mergesort")
                    rays[(A,i)]=[np.concatenate([rs,add])[order],np.concatenate([lb,np.full(len(add),-3,np.int64)])[order]]
                    inserted+=len(add); touched.append((A,i))
        if not touched:
            break
        label_rays(touched)
    stats["neighbour_inserted_samples"]=int(stats.get("neighbour_inserted_samples",0))+int(inserted)
    # ---- low-order bulk paths: the samples next to every label change are traced again with fifth order ----
    # Low-order paths are reliable away from the interatomic surfaces; next to a surface an O(h^2) error can
    # carry a path across it.  Every sample adjacent to a label change is therefore re-labelled with
    # Dormand-Prince, and when that changes its label the next sample along the ray is checked too, until the
    # change is bracketed by two fifth-order labels (cheap algorithm in the bulk, expensive one at the surface).
    if ck is None and _qtaim_label_tracer_for(stats.get("_tracer_mode","dp45"),True)!="dp45":
        _cert=set(); _changed=0; _traced=0
        for _round in range(int(getattr(args,"qtaim_label_proaim_certify_rounds",24))):
            todo=[]
            for (A,i),(rs,lb) in rays.items():
                eff=lb.copy(); eff[0]=A
                for j in range(1,len(eff)):
                    if eff[j]<0:
                        eff[j]=eff[j-1]
                for j in np.nonzero(eff[1:]!=eff[:-1])[0]:
                    for jj in (int(j),int(j)+1):
                        if jj>0 and lb[jj]>=0 and (A,i,jj) not in _cert:
                            todo.append((A,i,jj)); _cert.add((A,i,jj))
            if not todo:
                break
            P=np.asarray([X[A]+rays[(A,i)][0][jj]*dirs[i] for A,i,jj in todo],float)
            new=_qtaim_label_proaim_labels(field,P,X,beta,targs,stats,fast=False)
            _traced+=len(todo)
            for (A,i,jj),l in zip(todo,new):
                if int(l)>=0 and int(l)!=int(rays[(A,i)][1][jj]):
                    rays[(A,i)][1][jj]=int(l); _changed+=1
        stats["certified_samples"]=int(stats.get("certified_samples",0))+_traced
        stats["certified_label_changes"]=int(stats.get("certified_label_changes",0))+_changed
        log(f"QTAIM LABEL-PROAIM {_grid_txt}: {_traced} samples next to the surfaces traced again with fifth-order "
            f"paths, {_changed} labels corrected","QTAIM")
    if ck is None:
        ck_save("samples",{"inserted":np.array(inserted)})

    # ---- brackets of every label change, bisected in lock-step ---------------------
    if ck is not None and str(ck["stage"])=="bisect":
        unresolved=int(ck["unresolved"])
        b_key=[tuple(int(v) for v in k) for k in ck["b_key"].tolist()]
        lo=ck["lo"].tolist(); hi=ck["hi"].tolist(); llo=ck["llo"].astype(int).tolist(); lhi=ck["lhi"].astype(int).tolist()
    else:
        unresolved=0
        b_key=[]; lo=[]; hi=[]; llo=[]; lhi=[]
        for (A,i),(rs,lb) in rays.items():
            lab=lb.copy(); lab[0]=A
            for j in range(1,len(lab)):
                if lab[j]==-1:
                    unresolved+=1
                if lab[j]<0:
                    lab[j]=lab[j-1]
            rays[(A,i)][1]=lab
            ch=np.nonzero(lab[1:]!=lab[:-1])[0]
            for j in ch:
                b_key.append((A,i)); lo.append(rs[j]); hi.append(rs[j+1]); llo.append(lab[j]); lhi.append(lab[j+1])
        lo=list(lo); hi=list(hi); llo=list(llo); lhi=list(lhi)
        log(f"QTAIM LABEL-PROAIM {_grid_txt}: neighbour completion added {inserted} samples; "
            f"{len(lo)} label changes to bisect {time.perf_counter()-t0:.0f}s","QTAIM")
    trans=[]               # (key, t, left label, right label, r_lo, r_hi)
    active=list(range(len(lo))); it=0; mid_unresolved=0; mid_evals=0
    # Error-budgeted stopping width.  Moving a boundary point by dr changes the atomic
    # populations by rho(t) t^2 w_ang dr, so each bracket stops when that is below
    # --qtaim-label-proaim-bracket-electron-tol (1e-8 e): near a BCP (rho ~ 0.1) this is
    # the 1e-6 bohr floor, in the outer density it is coarser (at most 1e-3 bohr).
    tolb=[float("nan")]*len(lo)
    eps_b=float(getattr(args,"qtaim_label_proaim_bracket_electron_tol",1e-8))
    if ck is not None and str(ck["stage"])=="bisect":
        active=[int(v) for v in ck["active"].tolist()]; it=int(ck["it"]); mid_unresolved=int(ck["mid_unresolved"])
        mid_evals=int(ck["mid_evals"]) if "mid_evals" in ck else 0
        if "tolb" in ck:
            tolb=[float(v) for v in ck["tolb"].tolist()]

    def bracket_open(b):
        t=tolb[b] if b<len(tolb) and np.isfinite(tolb[b]) else btol*max(1.0,hi[b])
        return hi[b]-lo[b]>t
    while active and it<80:
        it+=1
        mids=np.asarray([0.5*(lo[b]+hi[b]) for b in active])
        P=np.asarray([X[b_key[b][0]]+mids[k]*dirs[b_key[b][1]] for k,b in enumerate(active)])
        # wide brackets: coarse step profile; within 0.02 bohr of the boundary the
        # production tolerances, so the located boundary is the accurate one
        width=np.asarray([hi[b]-lo[b] for b in active])
        wide=width>float(getattr(args,"qtaim_label_proaim_fast_bracket",0.02))
        need=[k for k,b in enumerate(active) if (not wide[k]) and not np.isfinite(tolb[b])]
        if need:
            _rho=np.asarray(_qtaim_scalar_values_chunked(field,P[need],args,context="label_proaim_brackets"),float).ravel()
            for k,rb in zip(need,_rho):
                b=active[k]; t=float(mids[k]); w=float(angw[b_key[b][1]])
                cand=eps_b/max(abs(float(rb))*t*t*w,1e-300)
                tolb[b]=float(min(1e-3,max(btol*max(1.0,t),cand)))
        lm=np.empty(len(active),np.int64)
        if np.any(wide):
            lm[wide]=_qtaim_label_proaim_labels(field,P[wide],X,beta,targs,stats,fast=True)
        if np.any(~wide):
            lm[~wide]=_qtaim_label_proaim_labels(field,P[~wide],X,beta,targs,stats)
        mid_evals+=len(active)
        bad=np.nonzero(lm<0)[0]
        if len(bad):
            # a path that ends at a saddle (its start lies on a stable manifold) or stalls
            # carries no label; a point 10 % of the bracket away is classified instead
            alt=np.asarray([mids[k]+0.1*(hi[active[k]]-lo[active[k]]) for k in bad])
            Palt=np.asarray([X[b_key[active[k]][0]]+alt[j]*dirs[b_key[active[k]][1]] for j,k in enumerate(bad)])
            la=_qtaim_label_proaim_labels(field,Palt,X,beta,targs,stats)
            for j,k in enumerate(bad):
                if la[j]>=0:
                    mids[k]=alt[j]; lm[k]=la[j]
        nxt=[]
        for k,b in enumerate(active):
            m=float(mids[k]); l=int(lm[k])
            if l<0:
                mid_unresolved+=1; l=int(lhi[b])
            if l==llo[b]:
                lo[b]=m
            elif l==lhi[b]:
                hi[b]=m
            else:
                # a third basin between the two samples: split the bracket
                b_key.append(b_key[b]); lo.append(m); hi.append(hi[b]); llo.append(l); lhi.append(lhi[b])
                tolb.append(tolb[b])
                nxt.append(len(lo)-1)
                hi[b]=m; lhi[b]=l
            if bracket_open(b):
                nxt.append(b)
        active=[b for b in dict.fromkeys(nxt) if bracket_open(b)]
        if time.perf_counter()-ck_last[0]>float(getattr(args,"qtaim_label_proaim_checkpoint_seconds",120.0)):
            ck_save("bisect",{"inserted":np.array(inserted),"unresolved":np.array(unresolved),
                              "b_key":np.asarray(b_key,np.int64).reshape(-1,2),"lo":np.asarray(lo),"hi":np.asarray(hi),
                              "llo":np.asarray(llo,np.int64),"lhi":np.asarray(lhi,np.int64),
                              "active":np.asarray(active,np.int64),"it":np.array(it),"mid_unresolved":np.array(mid_unresolved),
                              "mid_evals":np.array(mid_evals),"tolb":np.asarray(tolb,float)})
    open_brackets=int(len(active))
    for b in range(len(lo)):
        trans.append((b_key[b],0.5*(lo[b]+hi[b]),int(llo[b]),int(lhi[b]),lo[b],hi[b]))
    by_ray={}
    for tr in trans:
        by_ray.setdefault(tr[0],[]).append(tr)
    # ---- quadrature -----------------------------------------------------------------
    order=int(getattr(args,"qtaim_label_proaim_radial_order",8))
    w0=float(getattr(args,"qtaim_label_proaim_panel_width",0.2))
    nin=int(getattr(args,"qtaim_ray_inner_radial_order",20))
    idirs,iangw=_qtaim_ray_angular_quadrature(int(getattr(args,"qtaim_ray_inner_angular_points",302)),0,rule="lebedev")
    xyz=[]; wts=[]; labs=[]; rkey=[]; rseg=[]
    bp=[]; bpair=[]; blo=[]; bhi=[]
    seq_err=0
    nseg=np.zeros(n*nd,np.int64); sig={}
    for A in sel:
        if include_beta:
            ri,wi=_qtaim_beta_sphere_radial_nodes(beta[A],nin)
            xyz.append((X[A][None,None,:]+idirs[:,None,:]*ri[None,:,None]).reshape(-1,3))
            wts.append((iangw[:,None]*wi[None,:]).reshape(-1))
            labs.append(np.full(len(idirs)*len(ri),A,np.int32))
            rkey.append(np.full(len(idirs)*len(ri),-1,np.int64)); rseg.append(np.full(len(idirs)*len(ri),-1,np.int64))
        for i in range(nd):
            u=dirs[i]
            cur=A; start=float(beta[A])
            segs=[]; seq=[A]
            for (_k,t,l0,l1,a,b) in sorted(by_ray.get((A,i),[]),key=lambda z:z[1]):
                if l0!=cur:
                    seq_err+=1
                if cur==A:
                    segs.append((start,t))
                bp.append(X[A]+t*u); bpair.append((min(l0,l1),max(l0,l1)))
                blo.append(X[A]+a*u); bhi.append(X[A]+b*u)
                cur=l1; start=t; seq.append(int(l1))
            if cur==A:
                segs.append((start,float(rlim[A])))
            nseg[A*nd+i]=len(segs)
            if ray_info is not None:
                sig[A*nd+i]=tuple(seq)
            for js,(a,b) in enumerate(segs):
                r,wr=_qtaim_label_proaim_panels(a,b,order,w0,1.4,2.0)
                if len(r):
                    xyz.append(X[A][None,:]+r[:,None]*u[None,:])
                    wts.append(angw[i]*wr)
                    labs.append(np.full(len(r),A,np.int32))
                    rkey.append(np.full(len(r),A*nd+i,np.int64)); rseg.append(np.full(len(r),js,np.int64))
    coords=np.concatenate(xyz); weights=np.concatenate(wts); assigned=np.concatenate(labs)
    rkey=np.concatenate(rkey); rseg=np.concatenate(rseg)
    rho=np.asarray(_qtaim_scalar_values_chunked(field,coords,args,context="label_proaim_quadrature"),float).ravel()
    NA=np.bincount(assigned,weights=weights*rho,minlength=n)
    # electrons in the owned intervals after the first one: rays that leave the basin
    # and enter it again.  Their angular integrand has square-root kinks where a ray
    # becomes tangent to the surface, which a fixed angular rule integrates slowly
    _on=rkey>=0
    if dirs_override is None:
        _re=np.bincount(assigned[_on&(rseg>=1)],weights=(weights*rho)[_on&(rseg>=1)],minlength=n)
        reentry=stats.setdefault("_reentry_by_atom",{})
        for A in sel:
            reentry[int(A)]=float(_re[A])
    # L(A) = -1/4 int_A lap rho: outer points by quadrature, beta sphere by the Gauss
    # flux of grad rho through its surface (exact; the volume form cancels badly near
    # a nucleus).  It vanishes for an exact zero-flux basin, so it measures the whole
    # partition (Bader 1990), not only the electron count.
    LA=np.zeros(n)
    lap_ray=np.zeros(n*nd) if ray_info is not None else None
    try:
        outer=np.nonzero(np.linalg.norm(coords-X[assigned],axis=1)>=beta[assigned])[0]
        lblk=max(256,int(getattr(args,"qtaim_label_proaim_laplacian_block",2048)))
        for s0 in range(0,len(outer),lblk):
            idx=outer[s0:s0+lblk]
            _r,_lap=field.laplacian_values(coords[idx])
            _wl=weights[idx]*np.asarray(_lap,float).ravel()
            LA+=np.bincount(assigned[idx],weights=_wl,minlength=n)
            if lap_ray is not None:
                _m=rkey[idx]>=0
                lap_ray+=np.bincount(rkey[idx][_m],weights=_wl[_m],minlength=n*nd)
        if include_beta:
            fdirs,fw=_qtaim_ray_angular_quadrature(int(getattr(args,"qtaim_beta_flux_angular_points",974)),0,rule="lebedev")
            for A in sel:
                _gv=field.gradient_values(X[A][None,:]+beta[A]*fdirs)
                _g=np.asarray(_gv[1] if isinstance(_gv,tuple) else _gv,float)
                LA[A]+=beta[A]*beta[A]*float(np.dot(fw,np.einsum("ij,ij->i",_g,fdirs)))
        LA=-0.25*LA
    except Exception as _lexc:
        log(f"QTAIM LABEL-PROAIM: L(A) check unavailable ({type(_lexc).__name__}: {_lexc})","WARN")
        LA=np.full(n,np.nan); lap_ray=None
    if ray_info is not None:
        ray_info.update({
            "nd":int(nd),"atoms":list(sel),"dirs":dirs,
            "electrons":np.bincount(rkey[_on],weights=(weights*rho)[_on],minlength=n*nd),
            "laplacian":lap_ray,
            "segments":nseg,
            "reentry":np.bincount(rkey[_on&(rseg>=1)],weights=(weights*rho)[_on&(rseg>=1)],minlength=n*nd),
            "signature":sig,
            "point_ray":rkey,
        })
    bpa=np.asarray(bp,float).reshape(-1,3); pairs=np.asarray(bpair,np.int32).reshape(-1,2)
    blo=np.asarray(blo,float).reshape(-1,3); bhi=np.asarray(bhi,float).reshape(-1,3)
    total_samples=max(1,int(stats.get("coarse_samples",1))+int(inserted))
    meta={
        "angular_points":int(nd),"inner_angular_points":int(len(idirs)),
        "radial_order":order,"inner_radial_order":nin,"panel_width":w0,
        "label_step":h_in,"tail_label_step":h_out,"tail_extent":tail,"rho_tail":rho_tail,
        "outer_radius_by_atom":[float(x) for x in rlim],
        "omitted_tail_electron_bound_by_atom":[float(x) for x in tail_bound],
        "brackets":int(len(lo)),"bisection_iterations":int(it),"bisection_tol":btol,
        "bisection_width_max":float(np.nanmax(tolb)) if np.any(np.isfinite(tolb)) else btol,
        "bracket_electron_tol":eps_b,
        "neighbour_inserted_samples":int(inserted),
        "unresolved_samples":int(unresolved),"unresolved_sample_fraction":float(unresolved/total_samples),
        "unresolved_bisection_midpoints":int(mid_unresolved),
        "bisection_midpoints":int(mid_evals),
        "unconverged_brackets":int(open_brackets),
        "label_sequence_errors":int(seq_err),
        "points":int(len(coords)),"electron_number":float(np.sum(NA)),
        "electron_number_by_atom":[float(x) for x in NA],
        "L_by_atom":[float(x) for x in LA],
        "max_abs_L":float(np.nanmax(np.abs(LA))) if np.any(np.isfinite(LA)) else float("nan"),
        "wall_seconds":float(time.perf_counter()-t0),
    }
    return coords,weights,assigned,bpa,pairs,blo,bhi,meta


# ---- adaptive spherical-triangle angular rule for re-entrant basins -------------------
# Why.  When rays leave a basin and enter it again (non-nuclear attractors, atoms in
# cages and in very flat densities), the angular integrand f(u) = int_own rho r^2 dr has
# square-root kinks along the curves where a ray becomes tangent to the surface: an
# owned interval is born there with a length ~ sqrt(angle).  A fixed angular rule
# converges slowly and erratically on such a function.  For the NNA of Li2 (DCB) the
# rotated Lebedev rule with the exact surface (axisymmetric reference, N = 1.406538 e)
# gives +1.5e-3, +9.5e-4, +8.6e-4 and -4.1e-4 e with 1202, 2030, 3074 and 5810
# directions, while the two Li basins, entered once per ray, are exact to 1e-5 e.
# What.  The sphere is tiled by the radial projection of a subdivided icosahedron; every
# spherical triangle carries Radon's 7-point degree-5 rule mapped from its flat triangle
# (solid-angle Jacobian det[v1,v2,v3]/|x|^3; [REF-RADON-1948]; the radial-projection
# mapping is the one analysed in [REF-LI-JIAO-2023]).  Two rays of one triangle with
# different label sequences bracket a kink or seam curve; the midpoints of such pairs
# sample the curves, and each level splits every triangle within two circumradii of a
# curve point, so the triangles shrink towards the curves (graded refinement: a triangle
# that only touches a kink has a rule error of the same order as one that it crosses;
# refining only the crossed triangles converged to a wrong value, 1.5e-4 off for an
# analytic square-root kink).  Near such a kink the error falls by 2^1.5 per level, so the
# error left after a level is estimated as 0.55 x its signed change plus 5 % of its
# absolute change; splits that change nothing retire their curve points (harmless seams,
# crossings far in the tail).  Smooth regions keep the base rule.  On the exact Li2 NNA
# integrand (interpolated to 1e-5 e) this gives errors of +2.6e-4, below 1e-6 and
# -1.2e-5 e after 1, 2 and 3 levels (9.3k, 24k and 51k rays) against +8.6e-4 e for
# Lebedev 3074.

def _qtaim_radon7_rule():
    """Radon's 7-point degree-5 rule on a triangle (barycentric points, weights sum 1)."""
    s=float(np.sqrt(15.0)); a1=(6.0-s)/21.0; a2=(6.0+s)/21.0
    bary=np.array([[1.0/3,1.0/3,1.0/3],[a1,a1,1-2*a1],[a1,1-2*a1,a1],[1-2*a1,a1,a1],
                   [a2,a2,1-2*a2],[a2,1-2*a2,a2],[1-2*a2,a2,a2]],float)
    w=np.array([9.0/40]+[(155.0-s)/1200.0]*3+[(155.0+s)/1200.0]*3,float)
    return bary,w


def _qtaim_spherical_triangle_rule(T):
    """Directions and solid-angle weights of the 7-point rule on a spherical triangle T (3x3)."""
    bary,w=_qtaim_radon7_rule()
    T=np.asarray(T,float)
    x=bary@T; nx=np.linalg.norm(x,axis=1)
    return x/nx[:,None],0.5*w*abs(float(np.linalg.det(T)))/nx**3


def _qtaim_spherical_triangle_split(T):
    """The four spherical triangles of T obtained from its normalized edge midpoints."""
    a,b,c=np.asarray(T,float)
    ab=(a+b)/np.linalg.norm(a+b); bc=(b+c)/np.linalg.norm(b+c); ca=(c+a)/np.linalg.norm(c+a)
    return [np.array([a,ab,ca]),np.array([ab,b,bc]),np.array([ca,bc,c]),np.array([ab,bc,ca])]


def _qtaim_icosahedral_triangles(level):
    """Spherical triangles of an icosahedron subdivided `level` times (20*4^level)."""
    t=(1.0+np.sqrt(5.0))/2.0
    V=np.array([[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],
                [t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]],float)
    V/=np.linalg.norm(V,axis=1)[:,None]
    F=[[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
       [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]]
    tris=[V[f] for f in F]
    for _ in range(int(level)):
        tris=[s for T in tris for s in _qtaim_spherical_triangle_split(T)]
    return tris


def _qtaim_adaptive_sphere_quadrature(evaluate, *, base_level=2, max_depth=6, max_rays=60000,
                                      target=1.0e-5, target_g=float("inf"), rotation=None, proximity=2.0,
                                      log_fn=None):
    """Adaptive spherical-triangle quadrature of a ray integrand over the unit sphere.

    evaluate(dirs, weights, tag) -> (f, g, sig): two per-ray integrands (both drive the
    refinement, e.g. the N and L contributions of a basin) and a hashable signature per
    ray (its label sequence).  Two rays of one triangle with different signatures bracket
    a kink or seam curve; the midpoint of every such pair is kept as a point of that
    curve.  Each level splits every leaf triangle whose centroid lies within `proximity`
    circumradii of a curve point, so the triangles shrink towards the curves (a graded
    mesh): a triangle that only touches a curve carries a rule error of the same order as
    one that it crosses.  A split that changes the integrals by less than 1e-3 of the
    targets retires the curve points it carried (a harmless seam, or a crossing far out in
    the tail), and its change is kept as a residual.  The error left after a level is
    estimated from its change (near a square-root kink the error falls by 2^1.5 per level:
    0.55 x the signed change) plus 5 % of its absolute change plus the residuals.
    Returns the weight of every evaluated ray (evaluation order; zero for the rays of
    split triangles), the integrals, the estimates and the history."""
    target=float(target); target_g=float(target_g)
    eps_f=max(1.0e-12,1.0e-3*target); eps_g=max(1.0e-12,1.0e-3*min(target_g,1.0))
    R=np.eye(3) if rotation is None else np.asarray(rotation,float)
    r_w=[]

    def run(tlist, tag):
        D=[]; W=[]; C=[]; rad=[]
        for T in tlist:
            d,w=_qtaim_spherical_triangle_rule(T); D.append(d); W.append(w)
            c=np.sum(T,axis=0); c=c/np.linalg.norm(c); C.append(c)
            rad.append(float(np.max(np.arccos(np.clip(T@c,-1.0,1.0)))))
        D=np.concatenate(D); W=np.concatenate(W)
        f,g,sig=evaluate(D,W,tag)
        f=np.asarray(f,float).ravel(); g=np.nan_to_num(np.asarray(g,float).ravel())
        g0=len(r_w); r_w.extend(W.tolist())
        Q=(W*f).reshape(-1,7).sum(axis=1); QG=(W*g).reshape(-1,7).sum(axis=1)
        kp=[]
        for j in range(len(tlist)):
            sj=sig[7*j:7*j+7]; pj=[]
            if len(set(sj))>1:
                for a in range(7):
                    for b in range(a+1,7):
                        if sj[a]!=sj[b]:
                            m=D[7*j+a]+D[7*j+b]; pj.append(m/np.linalg.norm(m))
            kp.append(np.asarray(pj,float).reshape(-1,3))
        ids=[np.arange(g0+7*j,g0+7*j+7) for j in range(len(tlist))]
        return Q,QG,ids,np.asarray(C),np.asarray(rad),kp

    tris=[T@R.T for T in _qtaim_icosahedral_triangles(int(base_level))]
    Q0,QG0,ids0,C0,rad0,kp0=run(tris,"base")
    leaf={j:(tris[j],float(Q0[j]),float(QG0[j]),ids0[j],C0[j],float(rad0[j]),0) for j in range(len(tris))}
    curve={j:kp0[j] for j in range(len(tris)) if len(kp0[j])}      # active curve points by origin
    total=float(np.sum(Q0)); total_g=float(np.sum(QG0))
    hist=[{"depth":0,"rays":int(len(r_w)),"value":total,"value_g":total_g,
           "curve_points":int(sum(len(v) for v in curve.values()))}]
    est=0.0 if not curve else float("inf"); est_g=0.0 if not curve else float("inf")
    residual=0.0; residual_g=0.0
    depth=0; tid=len(tris); stop="no_kink_or_seam"
    while curve:
        tree=cKDTree(np.concatenate(list(curve.values())))
        keys=list(leaf.keys())
        cen=np.asarray([leaf[j][4] for j in keys]); rad=np.asarray([leaf[j][5] for j in keys])
        lev=np.asarray([leaf[j][6] for j in keys])
        dist,_=tree.query(cen)
        # chord distance of unit vectors ~ angle for the small angles that matter here
        near=dist<=float(proximity)*rad
        cand=[keys[i] for i in np.nonzero(near&(lev<int(max_depth)))[0]]
        if not cand:
            stop="max_depth" if np.any(near&(lev>=int(max_depth))) else "curves_resolved"; break
        if len(r_w)+28*len(cand)>int(max_rays):
            stop="ray_budget"; break
        depth+=1
        ch=[]
        for j in cand:
            ch.extend(_qtaim_spherical_triangle_split(leaf[j][0]))
        Qc,QGc,idsc,Cc,radc,kpc=run(ch,f"d{depth}")
        dsum=0.0; dsum_g=0.0; dsig=0.0; dsig_g=0.0
        for k,j in enumerate(cand):
            T,QT,QGT,_ids,_c,_r,lv=leaf.pop(j)
            q4=Qc[4*k:4*k+4]; qg4=QGc[4*k:4*k+4]
            delta=float(np.sum(q4)-QT); delta_g=float(np.sum(qg4)-QGT)
            dsig+=delta; dsig_g+=delta_g; dsum+=abs(delta); dsum_g+=abs(delta_g)
            significant=abs(delta)>eps_f or abs(delta_g)>eps_g
            curve.pop(j,None)
            if not significant:
                residual+=0.55*abs(delta); residual_g+=0.55*abs(delta_g)
            for m_ in range(4):
                leaf[tid]=(ch[4*k+m_],float(q4[m_]),float(qg4[m_]),idsc[4*k+m_],Cc[4*k+m_],float(radc[4*k+m_]),lv+1)
                if significant and len(kpc[4*k+m_]):
                    curve[tid]=kpc[4*k+m_]
                tid+=1
        total+=dsig; total_g+=dsig_g
        est=residual+0.55*abs(dsig)+0.05*dsum; est_g=residual_g+0.55*abs(dsig_g)+0.05*dsum_g
        hist.append({"depth":depth,"rays":int(len(r_w)),"value":total,"value_g":total_g,
                     "split_triangles":int(len(cand)),"change":dsig,"abs_change":dsum,
                     "change_g":dsig_g,"abs_change_g":dsum_g,"residual":residual,"residual_g":residual_g,
                     "error_estimate":est,"error_estimate_g":est_g,
                     "curve_points":int(sum(len(v) for v in curve.values()))})
        if log_fn is not None:
            log_fn(hist[-1])
        if est<=target and est_g<=target_g:
            stop="error_estimate"; break
    if not curve and depth>0 and stop=="no_kink_or_seam":
        stop="curves_retired"
        est=residual+(0.55*abs(hist[-1].get("change",0.0))+0.05*hist[-1].get("abs_change",0.0) if len(hist)>1 else 0.0)
    W=np.zeros(len(r_w)); rw=np.asarray(r_w,float)
    for v in leaf.values():
        W[v[3]]=rw[v[3]]
    return {"weights":W,"value":total,"value_g":total_g,"depth":int(depth),"stop":stop,
            "error_estimate":float(est),"error_estimate_g":float(est_g),"history":hist,
            "rays":int(len(r_w)),"rays_in_quadrature":int(np.count_nonzero(W)),
            "leaf_triangles":int(len(leaf)),"base_triangles":int(len(tris))}


def _qtaim_label_proaim_adaptive_build(field, mol, args, X, beta, targs, stats, A, *, target, target_L=None,
                                       max_rays=None, max_depth=None):
    """Label-PROAIM basin of attractor A with the adaptive spherical-triangle angular rule.

    target/target_L: estimated errors (electrons) allowed for N(A) and L(A); max_rays and
    max_depth override the configured limits.  The ray batches are checkpointed by name,
    so a later rebuild of the same basin with a smaller target reuses their labels.
    Returns the same tuple as _qtaim_label_proaim_build (for this one basin)."""
    t0=time.perf_counter()
    n=len(X); A=int(A)
    pts=[]; pw=[]; pray=[]                        # outer points, weights, ray id
    r_el=[]; r_lap=[]; r_wb=[]                    # per ray: electrons, Laplacian (weighted), weight
    bnd=[[],[],[],[]]; metas=[]

    def evaluate(D, Wd, tag):
        # the rays are built with their rule weights, so that each label bracket stops at
        # the width its own weight allows (--qtaim-label-proaim-bracket-electron-tol)
        info={}
        c,w,_a,bp,pr,blo,bhi,m=_qtaim_label_proaim_build(
            field,mol,args,0,X,beta,targs,stats,atoms=[A],dirs_override=D,
            angw_override=Wd,include_beta=False,ray_info=info,ck_tag=f"A{A+1}_adaptive_{tag}")
        nd=len(D); keys=A*nd+np.arange(nd); g0=len(r_el)
        el=np.asarray(info["electrons"],float)[keys]
        lap=(np.asarray(info["laplacian"],float)[keys] if info.get("laplacian") is not None
             else np.full(nd,np.nan))
        seg=np.asarray(info["segments"])[keys]
        sig=[(int(seg[t]),info["signature"].get(int(keys[t]),())) for t in range(nd)]
        rk=np.asarray(info["point_ray"]); on=rk>=0
        pts.append(c[on]); pw.append(w[on]); pray.append(rk[on]-A*nd+g0)
        r_el.extend(el.tolist()); r_lap.extend(lap.tolist()); r_wb.extend(np.asarray(Wd,float).tolist())
        for lst,arr in zip(bnd,(bp,pr,blo,bhi)):
            lst.append(arr)
        metas.append(m)
        return el/Wd,-0.25*lap/Wd,sig

    def progress(h):
        log(f"QTAIM LABEL-PROAIM adaptive {mol.atom_pure_symbol(A)}{A+1}: depth {h['depth']}, "
            f"{h['split_triangles']} triangles split, {h['rays']} rays, outer N={h['value']:.8f}, "
            f"change N {h['change']:+.2e} L {h['change_g']:+.2e}, error estimate N {h['error_estimate']:.2e} "
            f"(target {float(target):.1e}) L {h['error_estimate_g']:.2e}"
            +(f" (target {float(target_L):.1e})" if target_L is not None else ""),"QTAIM")

    res=_qtaim_adaptive_sphere_quadrature(
        evaluate,base_level=int(getattr(args,"qtaim_label_proaim_adaptive_base_level",2)),
        max_depth=int(max_depth if max_depth is not None else getattr(args,"qtaim_label_proaim_adaptive_max_depth",6)),
        max_rays=int(max_rays if max_rays is not None else getattr(args,"qtaim_label_proaim_adaptive_max_rays",60000)),
        target=float(target),target_g=float(target_L) if target_L is not None else float("inf"),
        rotation=_qtaim_label_proaim_generic_rotation(),log_fn=progress)
    W=res["weights"]
    # ---- assembly: leaf rays keep their rule weights, split triangles give theirs up -----
    wb=np.asarray(r_wb,float); scale=np.where(wb>0.0,W/np.where(wb>0.0,wb,1.0),0.0)
    pts=np.concatenate(pts); pray=np.concatenate(pray); pw=np.concatenate(pw)*scale[pray]
    keep=pw!=0.0
    pts=pts[keep]; pw=pw[keep]
    nin=int(getattr(args,"qtaim_ray_inner_radial_order",20))
    idirs,iangw=_qtaim_ray_angular_quadrature(int(getattr(args,"qtaim_ray_inner_angular_points",302)),0,rule="lebedev")
    ri,wi=_qtaim_beta_sphere_radial_nodes(beta[A],nin)
    bxyz=(X[A][None,None,:]+idirs[:,None,:]*ri[None,:,None]).reshape(-1,3)
    bw=(iangw[:,None]*wi[None,:]).reshape(-1)
    coords=np.concatenate([bxyz,pts]); weights=np.concatenate([bw,pw])
    assigned=np.full(len(coords),A,np.int32)
    rho_b=np.asarray(_qtaim_scalar_values_chunked(field,bxyz,args,context="label_proaim_quadrature"),float).ravel()
    el=np.asarray(r_el,float); lap=np.asarray(r_lap,float)
    NA_A=float(np.dot(bw,rho_b)+np.dot(scale,el))
    LA_A=float("nan")
    try:
        if np.all(np.isfinite(lap[W!=0.0])):
            fdirs,fw=_qtaim_ray_angular_quadrature(int(getattr(args,"qtaim_beta_flux_angular_points",974)),0,rule="lebedev")
            _gv=field.gradient_values(X[A][None,:]+beta[A]*fdirs)
            _g=np.asarray(_gv[1] if isinstance(_gv,tuple) else _gv,float)
            flux=beta[A]*beta[A]*float(np.dot(fw,np.einsum("ij,ij->i",_g,fdirs)))
            LA_A=-0.25*(float(np.dot(scale[W!=0.0],lap[W!=0.0]))+flux)
    except Exception as _lexc:
        log(f"QTAIM LABEL-PROAIM adaptive: L(A) unavailable ({type(_lexc).__name__}: {_lexc})","WARN")
    NA=np.zeros(n); LA=np.zeros(n); NA[A]=NA_A; LA[A]=LA_A
    cat=lambda lst,shape: (np.concatenate([np.asarray(x).reshape(shape) for x in lst]) if lst else np.empty(shape))
    bpa=cat(bnd[0],(-1,3)); pairs=cat(bnd[1],(-1,2)).astype(np.int32); blo=cat(bnd[2],(-1,3)); bhi=cat(bnd[3],(-1,3))
    s=lambda k: int(sum(int(m.get(k,0)) for m in metas))
    m0=metas[0]
    meta={k2:m0[k2] for k2 in ("inner_angular_points","radial_order","inner_radial_order","panel_width","label_step",
                                "tail_label_step","tail_extent","rho_tail","outer_radius_by_atom",
                                "omitted_tail_electron_bound_by_atom","bisection_tol","bracket_electron_tol") if k2 in m0}
    meta.update({
        "angular_points":int(res["rays_in_quadrature"]),
        "brackets":s("brackets"),"bisection_iterations":max(int(m.get("bisection_iterations",0)) for m in metas),
        "bisection_width_max":max(float(m.get("bisection_width_max",0.0)) for m in metas),
        "neighbour_inserted_samples":s("neighbour_inserted_samples"),
        "unresolved_samples":s("unresolved_samples"),
        "unresolved_sample_fraction":float(max(float(m.get("unresolved_sample_fraction",0.0)) for m in metas)),
        "unresolved_bisection_midpoints":s("unresolved_bisection_midpoints"),
        "bisection_midpoints":s("bisection_midpoints"),
        "unconverged_brackets":s("unconverged_brackets"),
        "label_sequence_errors":s("label_sequence_errors"),
        "points":int(len(coords)),"electron_number":float(NA_A),
        "electron_number_by_atom":[float(x) for x in NA],"L_by_atom":[float(x) for x in LA],
        "max_abs_L":float(abs(LA_A)) if np.isfinite(LA_A) else float("nan"),
        "wall_seconds":float(time.perf_counter()-t0),
        "adaptive_angular":{"atom":A,"rule":"radon7_icosahedral_adaptive_v1",
                            "base_level":int(getattr(args,"qtaim_label_proaim_adaptive_base_level",2)),
                            "base_triangles":res["base_triangles"],"depth":res["depth"],"stop":res["stop"],
                            "rays_traced":res["rays"],"rays_in_quadrature":res["rays_in_quadrature"],
                            "leaf_triangles":res["leaf_triangles"],
                            "error_estimate":res["error_estimate"],"error_estimate_L":res["error_estimate_g"],
                            "target":float(target),"target_L":None if target_L is None else float(target_L),
                            "history":res["history"]},
    })
    log(f"QTAIM LABEL-PROAIM adaptive {mol.atom_pure_symbol(A)}{A+1}: N={NA_A:.8f} L={LA_A:+.2e}, "
        f"{res['rays_in_quadrature']} rays in {res['leaf_triangles']} triangles (depth {res['depth']}, "
        f"stop: {res['stop']}, error estimate N {res['error_estimate']:.1e} L {res['error_estimate_g']:.1e}) "
        f"{time.perf_counter()-t0:.0f}s","QTAIM")
    return coords,weights,assigned,bpa,pairs,blo,bhi,meta


def _qtaim_label_proaim_merge_builds(outs, n):
    """Combine label-PROAIM builds of disjoint basin sets into one build tuple."""
    if len(outs)==1:
        return outs[0]
    c=np.concatenate([o[0] for o in outs]); w=np.concatenate([o[1] for o in outs]); a=np.concatenate([o[2] for o in outs])
    bp=np.concatenate([np.asarray(o[3]).reshape(-1,3) for o in outs]); pr=np.concatenate([np.asarray(o[4]).reshape(-1,2) for o in outs])
    blo=np.concatenate([np.asarray(o[5]).reshape(-1,3) for o in outs]); bhi=np.concatenate([np.asarray(o[6]).reshape(-1,3) for o in outs])
    metas=[o[7] for o in outs]
    meta=dict(metas[0])
    NA=np.zeros(n); LA=np.zeros(n)
    for o in outs:
        for A in np.unique(np.asarray(o[2],int)):
            NA[A]=o[7]["electron_number_by_atom"][A]; LA[A]=o[7]["L_by_atom"][A]
    for k2 in ("brackets","neighbour_inserted_samples","unresolved_samples","unresolved_bisection_midpoints",
               "bisection_midpoints","unconverged_brackets","label_sequence_errors"):
        meta[k2]=int(sum(int(m.get(k2,0)) for m in metas))
    meta["bisection_width_max"]=max(float(m.get("bisection_width_max",0.0)) for m in metas)
    meta["unresolved_sample_fraction"]=max(float(m.get("unresolved_sample_fraction",0.0)) for m in metas)
    meta["wall_seconds"]=float(sum(float(m.get("wall_seconds",0.0)) for m in metas))
    meta["points"]=int(len(c)); meta["electron_number"]=float(np.sum(NA))
    meta["electron_number_by_atom"]=[float(x) for x in NA]; meta["L_by_atom"]=[float(x) for x in LA]
    meta["max_abs_L"]=float(np.nanmax(np.abs(LA))) if np.any(np.isfinite(LA)) else float("nan")
    ad=[m["adaptive_angular"] for m in metas if m.get("adaptive_angular")]
    if ad:
        meta["adaptive_angular_by_atom"]=ad
    meta.pop("adaptive_angular",None)
    return c,w,a,bp,pr,blo,bhi,meta


def _qtaim_label_proaim_basin(field, mol, args, *, reason=None, state_dir=None):
    """Authoritative mesh-free label-PROAIM basin with angular escalation on closure."""
    t0=time.perf_counter()
    X=np.asarray(mol.atom_coords(),float)
    targs=_qtaim_clone_namespace(args)
    targs.qtaim_rk45_batch_size=max(int(getattr(args,"qtaim_rk45_batch_size",64)),
                                    int(getattr(args,"qtaim_label_proaim_batch_size",1024)))
    # labels are pure gradient-path labels: no capture by already-labelled grid seeds
    # (a grid stage run earlier would otherwise leave its seed index on the namespace;
    # seed capture moved water boundaries enough to give max|L(A)| = 3e-2)
    targs._qtaim_seed_tree=None; targs._qtaim_seed_coords=np.empty((0,3))
    targs._qtaim_seed_labels=np.empty((0,),dtype=np.int32); targs._qtaim_seed_rho=np.empty((0,),dtype=float)
    stats={"_ckpt_dir":str(state_dir) if state_dir is not None else None}
    args._qtaim_label_proaim_beta=None
    workers=1
    try:
        workers=int(_qtaim_auto_workers(args,64,"label-proaim")) if _qtaim_pool_allowed() else 1
    except Exception:
        workers=1
    if workers>1:
        try:
            # private state the strict tracer needs in the workers (not part of the
            # public configuration snapshot): canonical attractor end points and CPs
            _ws={k:getattr(args,k) for k in ("_qtaim_nuclear_attractor_registry","_qtaim_cps_cache")
                 if getattr(args,k,None) is not None}
            with _QTAIMPoolGuard(field,X,args,workers,"label-proaim",worker_state=_ws) as pool:
                stats["_pool"]=pool; stats["_workers"]=workers
                return _qtaim_label_proaim_basin_run(field,mol,args,X,targs,stats,reason,t0)
        except _QTAIMDeferredLabel:
            raise
        except _QTAIMLabelPoolError as exc:
            log(f"QTAIM LABEL-PROAIM: worker pool failed ({exc}); continuing serially from the checkpoint","WARN")
        except (OSError,EOFError,mp.TimeoutError) as exc:
            log(f"QTAIM LABEL-PROAIM: worker pool failed ({type(exc).__name__}: {exc}); continuing serially from the checkpoint","WARN")
        except RuntimeError as exc:
            if "label-PROAIM" in str(exc):
                raise
            log(f"QTAIM LABEL-PROAIM: worker pool unavailable ({type(exc).__name__}: {exc}); tracing serially","WARN")
        stats={"_ckpt_dir":str(state_dir) if state_dir is not None else None}
    return _qtaim_label_proaim_basin_run(field,mol,args,X,targs,stats,reason,t0)


def _qtaim_label_proaim_build_values(history, n):
    """Population of every basin at each build that recomputed it (oldest first).

    A level that rebuilt only some basins records them in "rebuilt_atoms"; the other
    basins carry their previous values, which are not a new build."""
    vals=[[] for _ in range(int(n))]
    for h in history:
        reb=h.get("rebuilt_atoms")
        Ns=h.get("electron_number_by_atom") or []
        for A in range(int(n)):
            if A<len(Ns) and (reb is None or A in reb):
                vals[A].append(float(Ns[A]))
    return vals


def _qtaim_label_proaim_closure_completion(meta, history, n, target, tol, ltol, reentry, re_thr):
    """Closure completion of the one basin that the angular rules cannot integrate.

    The basins partition space (Bader 1990), so for any additive property
        P(A*) = P(all space) - sum_{B != A*} P(B),
    with exact totals for the electron number (the electron count of the density),
    the overlap matrices (the metric) and the Laplacian integral (zero).  When exactly
    one basin A* is suspect (|L(A*)| above a quarter of its tolerance, or, when the
    closure fails with every |L| small, the only basin with re-entered ray intervals)
    and every other basin is certified - |L(B)| <= 0.1 x tolerance, built on two
    angular rungs with |dN(B)| <= 0.1 x the closure tolerance, and the sum of those
    changes <= half the closure tolerance - the error of the completed basin is that
    sum, whatever the shape of A*.  The shape that defeats the angular rules is that of
    a central atom in a high-coordination complex: SF6 (DCB), S separates every pair of
    neighbouring F basins (no F-F bond path) and reaches infinity in thin fins along
    the mirror planes between them; the boundary radius of a ray from S rises from
    1.14 bohr towards F to 2.35 bohr 0.25 deg from a mirror plane and is unbounded on it,
    and the Lebedev rules gave N(S) 5e-3 e too low while the six F basins agreed to
    1e-6 e between 1202 and 2030 directions.
    Returns None (no single suspect), or a dict with the suspect, the basins still
    needing a second build ("need") and, when certified, the completed N and L.
    """
    n=int(n)
    if n<2 or not np.isfinite(target):
        return None
    N=np.asarray(meta.get("electron_number_by_atom",[]),float); L=np.asarray(meta.get("L_by_atom",[]),float)
    if len(N)!=n or len(L)!=n or not (np.all(np.isfinite(N)) and np.all(np.isfinite(L))):
        return None
    aL=np.abs(L)
    sus=[int(A) for A in range(n) if aL[A]>0.25*ltol]
    err=float(np.sum(N)-target)
    if not sus and abs(err)>tol:
        sus=[int(A) for A in range(n) if float(reentry.get(int(A),0.0))>=re_thr]
    if len(sus)!=1:
        return None
    A=sus[0]; others=[B for B in range(n) if B!=A]
    vals=_qtaim_label_proaim_build_values(history,n)
    need=[B for B in others if len(vals[B])<2]
    dN={B:(abs(vals[B][-1]-vals[B][-2]) if len(vals[B])>=2 else float("inf")) for B in others}
    N_c=float(target-sum(float(N[B]) for B in others))
    L_c=float(-sum(float(L[B]) for B in others))
    budget=float(sum(dN.values()))
    reasons=[]
    if need:
        reasons.append("second build needed for "+",".join(str(B+1) for B in need))
    else:
        if any(dN[B]>0.1*tol for B in others):
            reasons.append(f"another basin still changes by up to {max(dN.values()):.1e} e")
        if budget>0.5*tol:
            reasons.append(f"summed changes of the other basins {budget:.1e} e > {0.5*tol:.1e} e")
    if any(aL[B]>0.1*ltol for B in others):
        reasons.append(f"another basin has |L| up to {max(aL[B] for B in others):.1e}")
    if abs(N_c-float(N[A]))>max(20.0*tol,2.0e-2) or N_c<0.0:
        reasons.append(f"completed N {N_c:.6f} implausibly far from the direct {float(N[A]):.6f}")
    return {"atom":int(A),"need":[int(B) for B in need],"certified":not reasons,"reasons":reasons,
            "direct_N":float(N[A]),"direct_L":float(L[A]),"completed_N":N_c,"completed_L":L_c,
            "other_basin_changes":{str(B):float(v) for B,v in dN.items()},
            "error_bound_electrons":budget if not need else float("inf"),
            "closure_defect_direct":err}


def _qtaim_closure_completion_selftest(strict=True):
    """Closure completion: candidate selection and certification on SF6-like ladder
    histories, and the property algebra (N, AOM, dipole about the completed nucleus,
    volume, kinetic) against a direct integration on a synthetic partition."""
    from types import SimpleNamespace
    checks={}
    F=[9.723340,9.723341,9.723339,9.723342,9.723340,9.723338]
    h1={"electron_number_by_atom":[11.65501]+F,"L_by_atom":[6.5e-3]+[1e-5]*6}
    h2={"electron_number_by_atom":[11.65546]+[x+1e-6 for x in F],"L_by_atom":[6.7e-3]+[1.2e-5]*6,
        "rebuilt_atoms":list(range(7))}
    c1=_qtaim_label_proaim_closure_completion(h1,[h1],7,70.0,5e-4,1e-3,{},1e-3)
    checks["single_suspect_needs_second_builds"]=bool(c1 and c1["atom"]==0 and not c1["certified"] and c1["need"]==[1,2,3,4,5,6])
    c2=_qtaim_label_proaim_closure_completion(h2,[h1,h2],7,70.0,5e-4,1e-3,{},1e-3)
    want=70.0-sum(x+1e-6 for x in F)
    checks["certified_after_two_rungs"]=bool(c2 and c2["certified"] and abs(c2["completed_N"]-want)<1e-12)
    h_part={"electron_number_by_atom":[11.65546]+F,"L_by_atom":[6.7e-3]+[1e-5]*6,"rebuilt_atoms":[0]}
    c3=_qtaim_label_proaim_closure_completion(h_part,[h1,h_part],7,70.0,5e-4,1e-3,{},1e-3)
    checks["partial_rebuild_is_not_a_second_build"]=bool(c3 and not c3["certified"] and c3["need"])
    h_two={"electron_number_by_atom":[11.65546]+F,"L_by_atom":[6.7e-3,9e-4]+[1e-5]*5}
    checks["two_suspects_refused"]=_qtaim_label_proaim_closure_completion(h_two,[h1,h_two],7,70.0,5e-4,1e-3,{},1e-3) is None
    h_mov={"electron_number_by_atom":[11.65546]+[F[0]+2e-4]+F[1:],"L_by_atom":[6.7e-3]+[1e-5]*6,
           "rebuilt_atoms":list(range(7))}
    c5=_qtaim_label_proaim_closure_completion(h_mov,[h1,h_mov],7,70.0,5e-4,1e-3,{},1e-3)
    checks["moving_basin_refused"]=bool(c5 and not c5["certified"])
    li1={"electron_number_by_atom":[2.29672,2.29672,1.40804],"L_by_atom":[2.6e-6,2.6e-6,-1.3e-4]}
    li2={"electron_number_by_atom":[2.296723,2.296723,1.40750],"L_by_atom":[2.6e-6,2.6e-6,-1.2e-4],"rebuilt_atoms":[0,1,2]}
    c6=_qtaim_label_proaim_closure_completion(li2,[li1,li2],3,6.0,5e-4,1e-3,{2:4.2e-2},1e-3)
    checks["nna_by_reentry_when_every_L_is_small"]=bool(c6 and c6["atom"]==2 and c6["certified"]
                                                       and abs(c6["completed_N"]-(6.0-2*2.296723))<1e-12)
    # property algebra on a synthetic partition of a finite point set
    rng=np.random.default_rng(3)
    Xc=np.array([[0.0,0.0,0.0],[1.6,0.0,0.0],[0.0,1.9,0.4]])
    P=rng.normal(scale=1.5,size=(4000,3)); W=rng.uniform(0.01,0.02,len(P))
    lab=np.argmin(np.linalg.norm(P[:,None,:]-Xc[None],axis=2),axis=1).astype(np.int32)
    rho=np.exp(-np.linalg.norm(P,axis=1)); lap=np.sin(P[:,0]); kin=np.column_stack([P[:,1]**2,np.cos(P[:,2])])
    Fb=rng.normal(size=(len(P),2,3))+1j*rng.normal(size=(len(P),2,3))
    def route(field,basin,dm,mol,args,**kw):
        c=np.asarray(basin.coords); w=np.asarray(basin.weights); a=np.asarray(basin.assigned)
        idx=np.array([int(np.nonzero((P==x).all(1))[0][0]) for x in c]) if len(c)!=len(P) else np.arange(len(P))
        N=np.bincount(a,weights=w*rho[idx],minlength=3); L=np.bincount(a,weights=w*lap[idx],minlength=3)
        D=np.zeros((3,3)); V=np.bincount(a,weights=w*(rho[idx]>0.3),minlength=3); K=np.zeros((3,3)); S=[]
        for A in range(3):
            m=a==A; D[A]=-np.einsum("p,pk->k",w[m]*rho[idx][m],c[m]-Xc[A])
            K[A,:2]=np.einsum("p,pk->k",w[m],kin[idx][m]); K[A,2]=0.0
            S.append(np.einsum("p,pab,pac->bc",w[m],Fb[idx][m].conj(),Fb[idx][m]))
        return N,L,D,V,K,S
    true=route(None,SimpleNamespace(coords=P,weights=W,assigned=lab),None,None,None)
    keep=~((lab==1)&(np.arange(len(P))%3==0))          # the direct basin 2 misses a third of its points
    direct=route(None,SimpleNamespace(coords=P[keep],weights=W[keep],assigned=lab[keep]),None,None,None)
    mol=SimpleNamespace(nelectron=float(np.dot(W,rho)),atom_coords=lambda: Xc,atom_pure_symbol=lambda A: "X")
    field=SimpleNamespace(rep=SimpleNamespace(overlap4=sum(true[5])))
    args=SimpleNamespace(_qtaim_primary_basin_backend_meta={"closure_completion":{"applied":True,"atom":1}},
                         qtaim_closure_completion_grid_level=7,_qtaim_closure_completion_grid=(7,P,W,{}))
    out=_qtaim_property_closure_completion(field,SimpleNamespace(coords=P[keep]),np.zeros((3,3)),mol,args,direct,route)
    errs={"N":abs(out[0][1]-true[0][1]),"dipole":float(np.max(np.abs(out[2][1]-true[2][1]))),
          "volume":abs(out[3][1]-true[3][1]),"kinetic":float(np.max(np.abs(out[4][1,:2]-true[4][1,:2]))),
          "aom":float(np.max(np.abs(out[5][1]-true[5][1]))),"others_unchanged":float(np.max(np.abs(out[0][[0,2]]-direct[0][[0,2]])))}
    checks["property_algebra_exact"]=bool(all(v<=1e-9 for v in errs.values()) and abs(direct[0][1]-true[0][1])>1e-3)
    # the single-suspect diagnostic of validate_qtaim (SF6 IAS-first L values)
    Ls=[-5.8046e-4,4.49e-5,4.47e-5,5.16e-5,3.89e-5,5.27e-5,3.84e-5]
    ints={str(i):-4*v for i,v in enumerate(Ls)}; pr={i:{"label":f"X{i+1}"} for i in range(7)}
    m7=SimpleNamespace(natm=7,atom_pure_symbol=lambda A: "X")
    d1=_qtaim_single_basin_L_suspect(ints,pr,m7,SimpleNamespace(qtaim_production_laplacian_L_tol=1e-3))
    d2=_qtaim_single_basin_L_suspect(ints,pr,m7,SimpleNamespace(qtaim_production_laplacian_L_tol=1e-3,
        _qtaim_primary_basin_backend_meta={"closure_completion":{"applied":True,"atom":0}}))
    checks["single_suspect_diagnostic"]=bool(d1 and d1["atom"]==0 and d2 is None)
    payload={"schema":"qtaim-closure-completion-selftest-v1","status":"PASS" if all(checks.values()) else "FAIL",
             "checks":checks,"property_errors":errs}
    if strict and payload["status"]!="PASS":
        raise RuntimeError(f"closure completion self-test failed: {payload}")
    return payload


def _qtaim_label_proaim_basin_run(field, mol, args, X, targs, stats, reason, t0):
    """Body of _qtaim_label_proaim_basin (beta spheres, angular escalation, result)."""
    beta,beta_hist=_qtaim_label_proaim_beta(field,mol,args,X,targs,stats)
    # Capture spheres are centred on the attractors (NACPs) and must lie inside the
    # verified beta spheres, which are centred on the nuclei.  An attractor can sit away
    # from its nucleus (hydrogen in H3O+/x2c-SVPall: 0.125 bohr towards oxygen, 0.185 bohr
    # from the O-H bond CP); a capture sphere of 0.95*min(beta) around it would then
    # reach past the bond CP and label oxygen paths as hydrogen.
    _att=_qtaim_endpoint_positions(X,args,strict=False)
    _off=np.linalg.norm(np.asarray(_att,float)-X,axis=1) if np.shape(_att)==np.shape(X) else np.zeros(len(X))
    _floor=float(getattr(args,"attractor_radius",0.03))
    _cap=np.minimum(0.95*float(np.min(beta)),0.95*beta-_off)
    stats["_capture_radius"]=np.where(_cap>=_floor,_cap,_floor)
    stats["attractor_offsets_bohr"]=[float(x) for x in _off]
    # coarse step profile for paths that start far from any basin boundary: the
    # production step cap (0.15 bohr) and rtol 2e-8 make a path from the density tail
    # cost hundreds of RK stages, while the label of such a path is insensitive to them
    fast=_qtaim_clone_namespace(targs)
    fast.basin_hmax=max(float(getattr(targs,"basin_hmax",0.15)),float(getattr(args,"qtaim_label_proaim_fast_hmax",0.6)))
    fast.basin_h0=max(float(getattr(targs,"basin_h0",0.04)),0.1)
    fast.basin_rtol=max(float(getattr(targs,"basin_rtol",2e-8)),1e-7)
    fast.basin_atol=max(float(getattr(targs,"basin_atol",2e-10)),1e-9)
    stats["_targs_fast"]=fast if bool(getattr(args,"qtaim_label_proaim_fast_profile",True)) else None
    stats["_tracer_mode"]=str(getattr(args,"qtaim_label_tracer","auto") or "auto").lower()
    log("QTAIM LABEL-PROAIM: verified beta spheres "
        +", ".join(f"{mol.atom_pure_symbol(A)}{A+1}={beta[A]:.3f}" for A in range(len(X)))+" bohr","QTAIM")
    try:
        target=float(getattr(mol,"nelectron",np.nan))
    except Exception:
        target=float("nan")
    tol=float(getattr(args,"qtaim_label_proaim_electron_tol",getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4)))
    levels=[int(x) for x in str(getattr(args,"qtaim_label_proaim_angular","1202,2030,3074,5810")).split(",") if str(x).strip()]
    history=[]; best=None; rebuild=None
    # after acceptance, basins with |L(A)| above a quarter of the tolerance get one more
    # rung (polish): the safety net then reaches the accuracy of the surface backend
    # instead of stopping at the acceptance threshold (HCN: C at 2.6e-4 e)
    polish=bool(getattr(args,"qtaim_label_proaim_polish",True)); polishing=False; accepted=None
    # basins that rays leave and re-enter are rebuilt on the adaptive spherical-triangle
    # rule instead of the next Lebedev rung (see _qtaim_label_proaim_adaptive_build)
    use_adaptive=bool(getattr(args,"qtaim_label_proaim_adaptive",True))
    re_thr=float(getattr(args,"qtaim_label_proaim_adaptive_reentry_electrons",1.0e-3))
    adaptive_done={}; adaptive_limits={}; lebedev_rebuilds={}
    # closure completion of a single unintegrable basin (see
    # _qtaim_label_proaim_closure_completion); while it is pending, its suspect is rebuilt
    # on the cheap Lebedev rung and the other basins get the second build they need
    use_completion=bool(getattr(args,"qtaim_label_proaim_closure_completion",True))
    completion=None; completion_pending=None
    k=-1
    while k+1<len(levels):
        k+=1; nang=levels[k]
        if rebuild is None and adaptive_done:
            # a full rebuild keeps the adaptive basins: they already meet their target
            # (when every basin is adaptive, all of them are tightened instead)
            rebuild=[A for A in range(len(X)) if A not in adaptive_done] or sorted(adaptive_done)
        ad_atoms=[]
        if use_adaptive and rebuild is not None:
            # the kink error of a fixed rule grows with the electrons in re-entered intervals
            # (Li2 NNA: 4.2e-2 e re-entered, 1.5e-3 e error with Lebedev 1202); smaller
            # re-entries are left to the cheaper Lebedev rungs except on the last rung
            # A basin that a Lebedev rung has already rebuilt without fixing it is rebuilt
            # on the adaptive rule as well: its angular integrand has features that a fixed
            # rule samples erratically.  The exception is a single such basin with every
            # other basin certified: it is closure-completed instead (pending: rebuilt on
            # the cheap rung).  For the fins of a central atom (SF6: the S boundary radius
            # is unbounded on the mirror planes between F basins, and rises over decades
            # of angular distance from them) the isotropic refinement is not economical:
            # N(S) +1.04e-3 and -3.2e-4 e after one and two levels (24.5k rays), still
            # 2.8e-3 e above the completed value.
            _re=stats.get("_reentry_by_atom",{})
            _thr=re_thr if k+1<len(levels) else min(re_thr,1.0e-5)
            ad_atoms=[int(A) for A in rebuild if (A in adaptive_done or float(_re.get(int(A),0.0))>=_thr
                      or lebedev_rebuilds.get(int(A),0)>=1) and int(A)!=completion_pending]
        if ad_atoms:
            outs=[]; ad_info=[]; leb=[int(A) for A in rebuild if int(A) not in ad_atoms]
            for A in ad_atoms:
                _n=adaptive_done.get(A,0)+1
                _f=float(getattr(args,"qtaim_label_proaim_adaptive_target",0.5))/(4.0**(_n-1))
                _ltol=float(getattr(args,"qtaim_production_laplacian_L_tol",1.0e-3))
                # a basin rebuilt again gets a smaller target, and twice the ray budget and
                # one more level when the last build stopped at its limits
                _lim=adaptive_limits.get(A,(int(getattr(args,"qtaim_label_proaim_adaptive_max_rays",60000)),
                                            int(getattr(args,"qtaim_label_proaim_adaptive_max_depth",6))))
                try:
                    o=_qtaim_label_proaim_adaptive_build(field,mol,args,X,beta,targs,stats,A,target=_f*tol,target_L=_f*_ltol,
                                                         max_rays=_lim[0],max_depth=_lim[1])
                except (MemoryError,ValueError,np.linalg.LinAlgError) as _aexc:
                    # the Lebedev rung remains a valid (if slower to converge) quadrature
                    log(f"QTAIM LABEL-PROAIM adaptive rule failed for {mol.atom_pure_symbol(A)}{A+1} "
                        f"({type(_aexc).__name__}: {_aexc}); this basin uses Lebedev {nang}","WARN")
                    leb.append(int(A)); continue
                adaptive_done[A]=_n
                _st=str((o[7].get("adaptive_angular") or {}).get("stop",""))
                adaptive_limits[A]=(2*_lim[0],_lim[1]+1) if _st in {"ray_budget","max_depth"} else _lim
                ad_info.append(o[7].get("adaptive_angular"))
                outs.append(o)
            if leb:
                outs.insert(0,_qtaim_label_proaim_build(field,mol,args,nang,X,beta,targs,stats,atoms=sorted(leb)))
            out=_qtaim_label_proaim_merge_builds(outs,len(X))
            out[7]["angular_points"]=int(nang) if leb else int(out[7].get("angular_points",0))
            out[7]["adaptive_angular_by_atom"]=ad_info
            out[7].pop("adaptive_angular",None)
        else:
            out=_qtaim_label_proaim_build(field,mol,args,nang,X,beta,targs,stats,atoms=rebuild)
        if rebuild is not None:
            for A in rebuild:
                if int(A) not in ad_atoms or int(A) not in adaptive_done:
                    lebedev_rebuilds[int(A)]=lebedev_rebuilds.get(int(A),0)+1
        if rebuild is not None and best is not None:
            # merge: atoms not rebuilt keep the previous level's quadrature and values
            pc,pw,pa,pb,pp,plo,phi,pm=best
            nc,nw,na,nb,np_,nlo,nhi,nm=out
            keep=~np.isin(pa,np.asarray(rebuild,int))
            NA=np.asarray(pm["electron_number_by_atom"],float).copy(); LA=np.asarray(pm["L_by_atom"],float).copy()
            for A in rebuild:
                NA[A]=nm["electron_number_by_atom"][A]; LA[A]=nm["L_by_atom"][A]
            nm=dict(nm)
            nm["electron_number_by_atom"]=[float(x) for x in NA]; nm["L_by_atom"]=[float(x) for x in LA]
            nm["electron_number"]=float(np.sum(NA))
            nm["max_abs_L"]=float(np.nanmax(np.abs(LA))) if np.any(np.isfinite(LA)) else float("nan")
            nm["points"]=int(np.count_nonzero(keep)+len(nc))
            nm["rebuilt_atoms"]=[int(a) for a in rebuild]
            out=(np.concatenate([pc[keep],nc]),np.concatenate([pw[keep],nw]),np.concatenate([pa[keep],na]),
                 np.concatenate([pb,nb]),np.concatenate([pp,np_]),np.concatenate([plo,nlo]),np.concatenate([phi,nhi]),nm)
            del best
        meta=out[-1]
        err=abs(meta["electron_number"]-target) if np.isfinite(target) else float("nan")
        meta["electron_error"]=float(err)
        if history:
            prev=np.asarray(history[-1]["electron_number_by_atom"]); cur=np.asarray(meta["electron_number_by_atom"])
            meta["max_atomic_population_change"]=float(np.max(np.abs(cur-prev)))
        meta["reentry_electrons_by_atom"]=[float(stats.get("_reentry_by_atom",{}).get(A,0.0)) for A in range(len(X))]
        history.append({k2:v for k2,v in meta.items()})
        ltol=float(getattr(args,"qtaim_production_laplacian_L_tol",1.0e-3))
        lok=bool(not np.isfinite(meta["max_abs_L"]) or meta["max_abs_L"]<=ltol)
        umax=float(getattr(args,"qtaim_label_proaim_max_unresolved_fraction",1e-3))
        ok=bool(np.isfinite(err) and err<=tol and lok
                and meta["unresolved_sample_fraction"]<=umax
                and int(meta.get("unresolved_bisection_midpoints",0))<=umax*max(1,int(meta.get("bisection_midpoints",0)))
                and int(meta.get("label_sequence_errors",0))==0
                and int(meta.get("unconverged_brackets",0))==0)
        _ad=meta.get("adaptive_angular_by_atom") or []
        _rule=(f"Lebedev {meta['angular_points']} directions" if not _ad else
               "adaptive spherical triangles for "+", ".join(
                   f"{mol.atom_pure_symbol(int(d['atom']))}{int(d['atom'])+1}"
                   f" ({d['rays_in_quadrature']} rays)" for d in _ad)
               +(f", Lebedev {meta['angular_points']} for {len(rebuild)-len(_ad)} other rebuilt basins"
                 if rebuild is not None and len(rebuild)>len(_ad) else ""))
        log(f"QTAIM LABEL-PROAIM level {k+1}/{len(levels)}: {_rule}, "
            f"{meta['points']} points, {meta['brackets']} label brackets, N={meta['electron_number']:.9f} "
            f"(target {target:.6f}, |dN|={err:.3e}, tol {tol:.1e}) max|L(A)|={meta['max_abs_L']:.2e} (tol {ltol:.0e}"
            +(f", at {mol.atom_pure_symbol(int(np.nanargmax(np.abs(meta['L_by_atom']))))}{int(np.nanargmax(np.abs(meta['L_by_atom'])))+1}"
              if np.any(np.isfinite(meta['L_by_atom'])) else "")+") "
            f"unresolved samples={meta['unresolved_samples']} "
            f"traces={stats.get('traced',0)} wall={meta['wall_seconds']:.1f}s -> {'ACCEPT' if ok else 'ESCALATE'}",
            "QTAIM" if ok else "WARN")
        _rea=stats.get("_reentry_by_atom",{})
        log("QTAIM LABEL-PROAIM populations: "+" ".join(
            f"{mol.atom_pure_symbol(A)}{A+1}={meta['electron_number_by_atom'][A]:.5f}/L={meta['L_by_atom'][A]:+.1e}"
            +(f"/re-entry={float(_rea.get(A,0.0)):.1e}" if float(_rea.get(A,0.0))>=1e-7 else "")
            for A in range(len(X))),"QTAIM")
        _cand=None
        if (not ok) and use_completion and not polishing:
            _cand=_qtaim_label_proaim_closure_completion(meta,history,len(X),target,tol,ltol,_rea,re_thr)
        completion_pending=None
        if _cand is not None:
            _A=int(_cand["atom"]); _nm=f"{mol.atom_pure_symbol(_A)}{_A+1}"
            if _cand["certified"]:
                _keep={k2:meta.get(k2) for k2 in ("electron_number_by_atom","L_by_atom","electron_number","electron_error","max_abs_L")}
                _NA=list(meta["electron_number_by_atom"]); _LA=list(meta["L_by_atom"])
                _NA[_A]=_cand["completed_N"]; _LA[_A]=_cand["completed_L"]
                meta["electron_number_by_atom"]=[float(x) for x in _NA]; meta["L_by_atom"]=[float(x) for x in _LA]
                meta["electron_number"]=float(np.sum(_NA)); meta["electron_error"]=float(abs(meta["electron_number"]-target))
                meta["max_abs_L"]=float(np.nanmax(np.abs(_LA)))
                ok=bool(meta["electron_error"]<=tol and meta["max_abs_L"]<=ltol
                        and meta["unresolved_sample_fraction"]<=umax
                        and int(meta.get("unresolved_bisection_midpoints",0))<=umax*max(1,int(meta.get("bisection_midpoints",0)))
                        and int(meta.get("label_sequence_errors",0))==0
                        and int(meta.get("unconverged_brackets",0))==0)
                if ok:
                    _cand["applied"]=True; meta["closure_completion"]=_cand; completion=_cand
                    err=float(meta["electron_error"])          # the polish test below uses it
                    log(f"QTAIM LABEL-PROAIM closure completion: {_nm} = all space minus the other basins: "
                        f"N={_cand['completed_N']:.6f} (direct {_cand['direct_N']:.6f}, difference "
                        f"{_cand['completed_N']-_cand['direct_N']:+.2e} e), L={_cand['completed_L']:+.1e} "
                        f"(direct {_cand['direct_L']:+.1e}); error bound {_cand['error_bound_electrons']:.1e} e "
                        "from the rung-to-rung changes of the certified basins -> ACCEPT","QTAIM")
                else:
                    meta.update(_keep)
            else:
                log(f"QTAIM LABEL-PROAIM closure completion of {_nm} not yet certified: "+"; ".join(_cand["reasons"]),"QTAIM")
                if _cand["need"]:
                    completion_pending=_A
        if (not ok) and stats.get("_tracer_mode")=="auto" and not polishing and completion is None:
            # AIMAll-style ladder: the cheap paths failed this rung, so the same rung is computed again with
            # fifth-order paths everywhere before the angular rule is refined
            stats["_tracer_mode"]="dp45"; stats["_tracer_escalated"]=int(k+1)
            log(f"QTAIM LABEL-PROAIM algorithm escalation: rung {k+1} with second-order paths in the bulk did not pass "
                "its checks; the same rung is recomputed with fifth-order (Dormand-Prince) paths everywhere "
                "(Promega 5th order) before the angular rule is refined","WARN")
            history=[]; best=None; rebuild=None; adaptive_done={}; adaptive_limits={}; lebedev_rebuilds={}
            completion_pending=None
            k-=1
            continue
        best=out
        if polishing:
            if not ok:
                best=accepted
                log("QTAIM LABEL-PROAIM polish did not pass its gates; the accepted level is kept","WARN")
            break
        if ok:
            LA=np.abs(np.asarray(meta["L_by_atom"],float))
            flagged=[int(A) for A in range(len(X)) if (not np.isfinite(LA[A])) or LA[A]>0.25*ltol]
            if not flagged and np.isfinite(err) and err>0.25*tol and np.any(np.isfinite(LA)):
                # closure well above its target with no basin flagged by L(A): refine the
                # basin whose boundary error indicator is largest
                flagged=[int(np.nanargmax(LA))]
            if polish and flagged and k+1<len(levels):
                accepted=out; polishing=True; rebuild=flagged
                log("QTAIM LABEL-PROAIM polish: "+", ".join(f"{mol.atom_pure_symbol(A)}{A+1}" for A in flagged)
                    +f" recomputed with the next rung (|L(A)| > {0.25*ltol:.1e}, or the largest |L(A)| when "
                    f"|dN| > {0.25*tol:.1e})","QTAIM")
                continue
            break
        if k+1<len(levels):
            # escalate only the basins that need it: |L(A)| measures the error of each
            # basin's own boundary, and every basin is integrated from its own rays
            LA=np.abs(np.asarray(meta["L_by_atom"],float))
            flagged=[int(A) for A in range(len(X)) if (not np.isfinite(LA[A])) or LA[A]>0.25*ltol]
            if not flagged and use_adaptive and np.isfinite(err) and err>tol:
                # closure fails with every |L(A)| small: a basin that rays leave and
                # re-enter integrates with a kinked angular integrand (Li2: the NNA, 1e-3 e
                # with Lebedev 3074); those basins go to the adaptive angular rule
                _re=stats.get("_reentry_by_atom",{})
                flagged=[int(A) for A in range(len(X)) if A not in adaptive_done and float(_re.get(A,0.0))>=re_thr]
            if (not flagged and len(history)>=2 and not history[-1].get("rebuilt_atoms")
                    and not history[-2].get("rebuilt_atoms")):
                # closure fails with every |L(A)| small: the error sits in the basins whose
                # population still moves between two full rungs (Li2: the NNA, 4.6e-4 e,
                # while each Li moved 1e-5 e); the converged basins keep their quadrature
                _dp=np.abs(np.asarray(history[-1]["electron_number_by_atom"],float)
                           -np.asarray(history[-2]["electron_number_by_atom"],float))
                if np.all(np.isfinite(_dp)) and float(np.max(_dp))>0.0:
                    _thr=max(0.1*float(np.max(_dp)),1.0e-6)
                    flagged=[int(A) for A in range(len(X)) if _dp[A]>=_thr]
            rebuild=flagged if flagged else None
            if rebuild is not None and completion_pending is not None and _cand is not None:
                # the closure completion needs a second build of the basins that were
                # integrated only once (their rung-to-rung change certifies them)
                rebuild=sorted(set(rebuild)|{int(completion_pending)}|set(int(B) for B in _cand["need"]))
            log("QTAIM LABEL-PROAIM: next level rebuilds "
                +("all basins" if rebuild is None else ", ".join(f"{mol.atom_pure_symbol(A)}{A+1}" for A in rebuild)
                  +" (the others keep their quadrature)"),"QTAIM")
            del out
            gc.collect()
    else:
        raise RuntimeError(f"label-PROAIM basin did not meet electron closure / L(A): history={[(h['angular_points'],h['electron_error'],h['max_abs_L']) for h in history]}")
    coords,weights,assigned,bpa,pairs,blo,bhi,meta=best
    nb_keep=int(getattr(args,"qtaim_label_proaim_max_boundary_samples",50000))
    if len(bpa)>nb_keep:
        sel=np.linspace(0,len(bpa)-1,nb_keep).astype(np.int64)
        bpa,pairs,blo,bhi=bpa[sel],pairs[sel],blo[sel],bhi[sel]
    args._qtaim_label_proaim_beta=[float(b) for b in beta]
    basin=BasinResult(coords,weights,assigned,bpa,pairs,float(meta["unresolved_sample_fraction"]),
                      0.0,0.0,0.0,0,0.0,int(len(coords)),blo,bhi)
    quad_meta={
        "backend":_QTAIM_LABEL_PROAIM_BACKEND,
        "method":"mesh-free PROAIM ray quadrature with gradient-path label bisection",
        "method_reference":"Bader, Atoms in Molecules (1990); Biegler-Koenig, Bader, Tang, J. Comput. Chem. 3, 317 (1982); "
                           "Rodriguez, Koester, Ayers, Santos-Valle, Vela, Merino, J. Comput. Chem. 30, 1082 (2009)",
        "basin_definition":"gradient-path label (attractor reached by steepest ascent); no surface mesh",
        "beta_radii":[float(b) for b in beta],"beta_verification":beta_hist,
        "electron_number":float(meta["electron_number"]),"electron_number_target":float(target),
        "electron_error":float(meta["electron_error"]),"electron_tolerance":float(tol),
        "electron_closure_pass":True,
        "electron_closure_aimall_auto_pass":True,
        "adaptive_ray_contract_pass":True,
        "electron_number_by_atom":meta["electron_number_by_atom"],
        "closure_completion":(dict(completion) if completion is not None else None),
        "angular_history":history,"fixed_resolution":{k2:meta[k2] for k2 in ("angular_points","inner_angular_points","radial_order","inner_radial_order","panel_width","label_step")},
        "boundary_samples":int(len(bpa)),"label_traces":int(stats.get("traced",0)),
        "beta_shortcut_labels":int(stats.get("beta_shortcut",0)),
        "unresolved_sample_fraction":float(meta["unresolved_sample_fraction"]),
        "label_sequence_errors":int(meta["label_sequence_errors"]),
        "max_abs_L":float(meta["max_abs_L"]),"L_by_atom":meta["L_by_atom"],
        "workers":int(stats.get("_workers",1)),
        "wall_seconds":float(time.perf_counter()-t0),
    }
    if reason:
        quad_meta["primary_fallback_from"]="ias_auto"
        quad_meta["primary_fallback_reason"]=str(reason)[:2000]
    return basin,quad_meta


def _qtaim_label_proaim_surface_certificate(basin, quad_meta, args, state_dir):
    """Surface certificate of a label-PROAIM basin.

    The basin boundary is located where the gradient-path label changes, which is the
    definition of the zero-flux surface (Bader 1990), so the certificate checks the
    bracket of every boundary sample (two labels, width below the bisection tolerance),
    the label-sequence consistency of every ray and the electron closure."""
    blo=np.asarray(basin.boundary_side_lo if basin.boundary_side_lo is not None else np.empty((0,3)),float)
    bhi=np.asarray(basin.boundary_side_hi if basin.boundary_side_hi is not None else np.empty((0,3)),float)
    width=np.linalg.norm(bhi-blo,axis=1) if len(blo) else np.empty(0)
    hist=list(quad_meta.get("angular_history",[]) or [])
    btol=float(hist[-1].get("bisection_tol",1e-6)) if hist else 1e-6
    rmax=max([1.0]+[float(x) for h in hist for x in (h.get("outer_radius_by_atom",[]) or [])])
    wmax=max([btol*rmax,1.0e-3]+[float(h.get("bisection_width_max",0.0)) for h in hist])
    wide=int(np.count_nonzero(width>wmax*1.01)) if len(width) else 0
    pairs=np.asarray(basin.boundary_pairs,int).reshape(-1,2)
    distinct=bool(len(pairs)==0 or np.all(pairs[:,0]!=pairs[:,1]))
    checks={
        "boundary_brackets_within_tolerance":wide==0,
        "boundary_pairs_distinct":distinct,
        "label_sequence_consistent":int(quad_meta.get("label_sequence_errors",0))==0,
        "brackets_converged":int((hist[-1] if hist else {}).get("unconverged_brackets",0))==0,
        "electron_closure":bool(quad_meta.get("electron_closure_pass",False)),
        "boundary_samples":len(pairs)>=int(getattr(args,"boundary_min_samples",24)) or int(getattr(basin,"cell_count",0))==0 or len(set(np.asarray(basin.assigned).tolist()))<=1,
    }
    cert={
        "schema":"qtaim-label-proaim-surface-certificate-v1",
        "surface_source":"gradient_path_label_bisection",
        "production_authority":"LABEL_PROAIM_DEFINITION_CERTIFICATE",
        "certificate_scope":"BASIN_BOUNDARY_BY_GRADIENT_PATH_LABELS",
        "PASS":bool(all(checks.values())),"status":"PASS" if all(checks.values()) else "FAIL",
        "checks":checks,"boundary_samples":int(len(pairs)),
        "max_bracket_width":float(np.max(width)) if len(width) else 0.0,
        "pairs":sorted({(int(a),int(b)) for a,b in pairs.tolist()}),
        "zero_flux_status":"BY_CONSTRUCTION_GRADIENT_PATH_LABELS",
        "zero_flux_full_surface_certified":False,
        "geometry_pass":bool(all(checks.values())),
    }
    _atomic_write_json(Path(state_dir)/"flux_validation.json",cert)
    _atomic_write_json(Path(state_dir)/"production_surface_flux_certificate.json",cert)
    return cert
