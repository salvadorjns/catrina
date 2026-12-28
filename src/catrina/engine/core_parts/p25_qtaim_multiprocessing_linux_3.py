# CATRINA engine, part p25_qtaim_multiprocessing_linux_3: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | 3
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 24556-27401 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_ray_radial_nodes(r0,r1,n):
    """Gauss-Legendre nodes/weights for the radial volume integral."""
    r0=float(r0); r1=float(r1); n=max(4,int(n))
    if not np.isfinite(r0) or not np.isfinite(r1) or r1 <= r0:
        return np.empty(0,float),np.empty(0,float)
    x,w=_qtaim_leggauss(n)
    mid=0.5*(r0+r1); half=0.5*(r1-r0)
    r=mid+half*x
    wr=half*w*r*r
    return r.astype(float),wr.astype(float)


QTAIM_BETA_SPHERE_RADIAL_RULE="geometric_halving_gl_v1"


def _qtaim_beta_sphere_radial_nodes(beta, nin, *, rmin=1.0e-4):
    """Radial nodes/weights (r^2 dr) on [0, beta] for the beta-sphere integral.

    A single Gauss-Legendre rule on [0, beta] cannot follow the core shells of heavy
    atoms: against a dense reference on X2C-HF/dyall-v2z atomic densities (Gaussian
    nucleus) it leaves, per atom, 3e-5 e (Hg, 80 points), 6e-5 e (U6+, 96 points),
    up to 1.5e-3 e (Og, 96 points) and 3e-4 e even for Kr (48 points, beta=1.5 bohr).
    The panels used here halve towards the nucleus (beta, beta/2, ..., < rmin, then
    [0, r_min]) with p >= 10 Gauss-Legendre points each, so every panel spans one
    decade-fraction of the radial scale on which the core density varies; the same
    tests give errors below 2e-9 e for Ne...Og at beta = 0.15...2.5 bohr.  nin keeps its
    meaning as the radial-resolution knob: p = max(10, ceil(nin/6))."""
    beta=float(beta)
    if not np.isfinite(beta) or beta<=0.0:
        return np.empty(0,float),np.empty(0,float)
    p=max(10,int(np.ceil(float(nin)/6.0)))
    bounds=[beta]
    while bounds[-1]>float(rmin):
        bounds.append(0.5*bounds[-1])
    bounds.append(0.0)
    bounds=bounds[::-1]
    xg,wg=_qtaim_leggauss_cached(p)
    lo=np.asarray(bounds[:-1]); hi=np.asarray(bounds[1:])
    mid=0.5*(lo+hi); half=0.5*(hi-lo)
    r=(mid[:,None]+half[:,None]*xg[None,:]).ravel()
    wr=(half[:,None]*wg[None,:]).ravel()*r*r
    return r.astype(float),wr.astype(float)


def _qtaim_ray_composite_radial_nodes(r0, r1, *, panel_order=8, initial_width=0.25, growth=2.0, max_width=4.0, max_panels=32):
    """Composite Gauss-Legendre radial quadrature for long spherical shells.

    A single Gauss-Legendre rule over a long interval [r0,r1] can lose
    resolution near the lower endpoint where the density varies most rapidly.
    Composite panels keep the same volume-integral measure r^2 dr while
    concentrating nodes near r0 and coarsening smoothly into the asymptotic
    density tail.
    """
    r0=float(r0); r1=float(r1)
    if not np.isfinite(r0) or not np.isfinite(r1) or r1 <= r0:
        return np.empty(0,float), np.empty(0,float)
    n=max(4,int(panel_order)); width=max(1e-6,float(initial_width)); growth=max(1.0,float(growth)); maxw=max(width,float(max_width)); maxp=max(1,int(max_panels))
    key=(round(r0,14),round(r1,14),int(n),round(width,14),round(growth,14),round(maxw,14),int(maxp))
    cached=getattr(_qtaim_ray_composite_radial_nodes,"_cache",None)
    if cached is None:
        cached={}
        setattr(_qtaim_ray_composite_radial_nodes,"_cache",cached)
    hit=cached.get(key)
    if hit is not None:
        return hit
    bounds=[r0]; cur=r0; panels=0
    while cur < r1-1e-14 and panels < maxp:
        step=min(width, r1-cur)
        cur += step
        bounds.append(cur)
        panels += 1
        width=min(maxw, width*growth)
    if bounds[-1] < r1-1e-12:
        bounds.append(r1)
    xg,wg=_qtaim_leggauss(n)
    rr=[]; ww=[]
    for a,b in zip(bounds[:-1],bounds[1:]):
        if b <= a: continue
        mid=0.5*(a+b); half=0.5*(b-a)
        r=mid+half*xg
        w=half*wg*r*r
        rr.append(r); ww.append(w)
    if not rr:
        out=(np.empty(0,float), np.empty(0,float))
        cached[key]=out
        return out
    out=(np.concatenate(rr).astype(float), np.concatenate(ww).astype(float))
    cached[key]=out
    return out


def _qtaim_ray_triangle_hits(origin,direction,v0,v1,v2,parallel_tol=1e-10,dist_tol=1e-8):
    """Return positive ray/IAS-triangle intersections and the hit triangle indices."""
    O=np.asarray(origin,float); D=np.asarray(direction,float)
    a=np.asarray(v0,float); b=np.asarray(v1,float); c=np.asarray(v2,float)
    if len(a)==0:
        return np.empty(0,float),np.empty(0,np.int32)
    e1=b-a; e2=c-a; pvec=np.cross(np.broadcast_to(D,e2.shape),e2)
    det=np.einsum('ij,ij->i',e1,pvec); ok=np.abs(det)>float(parallel_tol)
    if not np.any(ok): return np.empty(0,float),np.empty(0,np.int32)
    invdet=np.zeros_like(det); invdet[ok]=1.0/det[ok]
    tvec=O[None,:]-a
    uu=np.einsum('ij,ij->i',tvec,pvec)*invdet
    qvec=np.cross(tvec,e1)
    vv=np.einsum('ij,ij->i',np.broadcast_to(D,qvec.shape),qvec)*invdet
    tt=np.einsum('ij,ij->i',e2,qvec)*invdet
    ok &= (uu>=-1e-9)&(uu<=1.0+1e-9)&(vv>=-1e-9)&(uu+vv<=1.0+1e-9)&(tt>float(dist_tol))
    idx=np.flatnonzero(ok).astype(np.int32); vals=np.asarray(tt[ok],float)
    if len(vals)==0: return np.empty(0,float),np.empty(0,np.int32)
    order=np.argsort(vals,kind='mergesort'); vals=vals[order]; idx=idx[order]
    out_t=[]; out_i=[]; merge=max(float(dist_tol),1e-7)
    for x,j in zip(vals,idx):
        x=float(x); j=int(j)
        if not out_t or abs(x-out_t[-1])>merge:
            out_t.append(x); out_i.append(j)
    return np.asarray(out_t,float),np.asarray(out_i,np.int32)


def _qtaim_ray_triangle_intersections(origin,direction,v0,v1,v2,parallel_tol=1e-10,dist_tol=1e-8):
    """Distances along a ray at which it crosses a set of triangles."""
    vals,_=_qtaim_ray_triangle_hits(origin,direction,v0,v1,v2,parallel_tol=parallel_tol,dist_tol=dist_tol)
    return vals


def _qtaim_ias_triangle_inventory(meshes, atom_index):
    """Collect IAS triangles incident to an atom from persistent mesh records."""
    vs=[]; ts=[]
    for mesh in meshes or []:
        pair=tuple(map(int,mesh.get("pair",())))
        if int(atom_index) not in pair:
            continue
        V=np.asarray(mesh.get("vertices",[]),float)
        T=np.asarray(mesh.get("triangles",[]),np.int32)
        if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or len(T)==0:
            continue
        vs.append(V[T[:,0]]); ts.append(np.stack((V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]),axis=1))
    if not vs:
        return (np.empty((0,3)),np.empty((0,3)),np.empty((0,3)))
    V0=np.concatenate(vs,axis=0)
    E=np.concatenate(ts,axis=0)
    return V0,E[:,0,:]+V0,E[:,1,:]+V0


def _qtaim_ias_triangle_pair_inventory(meshes, atom_index):
    """Collect IAS triangles incident to an atom while preserving the surface pair."""
    v0=[]; v1=[]; v2=[]; pairs=[]
    for mesh in meshes or []:
        pair=tuple(map(int,mesh.get('pair',())))
        if len(pair)!=2 or int(atom_index) not in pair: continue
        V=np.asarray(mesh.get('vertices',[]),float); T=np.asarray(mesh.get('triangles',[]),np.int32)
        if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or len(T)==0: continue
        v0.append(V[T[:,0]]); v1.append(V[T[:,1]]); v2.append(V[T[:,2]]); pairs.extend([pair]*len(T))
    if not v0: return np.empty((0,3)),np.empty((0,3)),np.empty((0,3)),[]
    return np.concatenate(v0),np.concatenate(v1),np.concatenate(v2),pairs


def _qtaim_primary_ias_seed_mesh(field,mol,cps,args,state_dir=None,state_fp=None):
    """Return a CP-derived IAS seed mesh before any Cartesian basin assignment."""
    state_dir=Path(state_dir) if state_dir is not None else None
    # A converged persisted mesh is the preferred production surface.
    if state_dir is not None and state_fp is not None and bool(getattr(args,"qtaim_ias_mesh_reuse",True)):
        ok,diag=_validate_ias_mesh_checkpoint_literature(state_dir,state_fp,args,basin=None,strict=False)
        if ok:
            meshes=_ias_load_mesh_file(state_dir/"ias_mesh.npz")
            args._qtaim_primary_ias_mesh=meshes
            args._qtaim_primary_ias_mesh_meta={"source":"persisted_converged","validation":diag}
            args._qtaim_primary_ias_seed_boundary_points=np.empty((0,3),float)
            args._qtaim_primary_ias_seed_boundary_pairs=np.empty((0,2),np.int32)
            args._qtaim_primary_ias_seed_boundary_lo=np.empty((0,3),float)
            args._qtaim_primary_ias_seed_boundary_hi=np.empty((0,3),float)
            log(f"QTAIM IAS-FIRST: reused validated IAS mesh vertices={diag.get('vertices',0)} triangles={diag.get('triangles',0)}","QTAIM")
            return meshes
    cps=getattr(args,"_qtaim_cps_cache",None)
    if not cps:
        raise RuntimeError("IAS-first basin integration requires a validated critical-point inventory before basin construction")
    # Reuse an already-built non-converged CP-derived seed mesh within the same
    # scientific transaction. The reuse key is conservative: state fingerprint,
    # script version, IAS domain policy, CP inventory cardinality/pairs and the
    # observable path-resolution controls all participate.
    cp_key=tuple(
        sorted(
            (
                str(getattr(c,"cp_type","")),
                tuple(np.round(np.asarray(getattr(c,"position",[0,0,0]),float),12)),
                tuple(map(int,getattr(c,"atoms",()) or ())),
            )
            for c in cps
            if str(getattr(c,"cp_type",""))=="BCP"
        )
    )
    seed_reuse_key=(
        str(state_fp), str(SCRIPT_VERSION), str(QTAIM_IAS_DOMAIN_POLICY_REVISION),
        str(QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION), cp_key,
        int(getattr(args,"ias_proaim_initial_trajectories",83)),
        float(getattr(args,"ias_proaim_launch_radius",0.0025)),
        float(getattr(args,"ias_proaim_path_step",0.025)),
        int(getattr(args,"ias_proaim_max_path_points",600)),
        bool(getattr(args,"ias_proaim_adaptive_refinement_enabled",True)),
        int(getattr(args,"ias_proaim_rcp_adaptive_insert_budget",96)),
        int(getattr(args,"ias_proaim_rcp_adaptive_round_batch",16)),
        int(getattr(args,"ias_proaim_rcp_adaptive_max_per_interval",8)),
    )
    cached_key=getattr(args,"_qtaim_ias_seed_runtime_key",None)
    cached_mesh=getattr(args,"_qtaim_ias_seed_runtime_mesh",None)
    cached_meta=getattr(args,"_qtaim_ias_seed_runtime_payload",None)
    if cached_key==seed_reuse_key and isinstance(cached_mesh,list) and cached_mesh:
        meshes=cached_mesh
        seed_pts=np.asarray((cached_meta or {}).get("seed_pts",np.empty((0,3))),float)
        seed_pairs=np.asarray((cached_meta or {}).get("seed_pairs",np.empty((0,2))),np.int32)
        seed_lo=np.asarray((cached_meta or {}).get("seed_lo",np.empty((0,3))),float)
        seed_hi=np.asarray((cached_meta or {}).get("seed_hi",np.empty((0,3))),float)
        args._qtaim_ias_seed_runtime_reuse_hits=int(getattr(args,"_qtaim_ias_seed_runtime_reuse_hits",0))+1
        log(
            f"QTAIM IAS seed runtime cache HIT: components={len(meshes)} "
            f"vertices={sum(len(m.get('vertices',[])) for m in meshes)} reuse_hits={getattr(args,'_qtaim_ias_seed_runtime_reuse_hits',0)}",
            "CACHE",
        )
    else:
        meshes,seed_pts,seed_pairs,seed_lo,seed_hi=_build_bcp_seeded_ias_meshes(field,mol,cps,args)
        args._qtaim_ias_seed_runtime_key=seed_reuse_key
        args._qtaim_ias_seed_runtime_mesh=meshes
        args._qtaim_ias_seed_runtime_payload={
            "seed_pts":np.asarray(seed_pts,float),
            "seed_pairs":np.asarray(seed_pairs,np.int32),
            "seed_lo":np.asarray(seed_lo,float),
            "seed_hi":np.asarray(seed_hi,float),
        }
        args._qtaim_ias_seed_runtime_reuse_hits=0
    if not meshes:
        raise RuntimeError("IAS-first basin integration could not construct a CP-derived IAS seed mesh")
    args._qtaim_primary_ias_mesh=meshes
    args._qtaim_primary_ias_seed_boundary_points=np.asarray(seed_pts,float)
    args._qtaim_primary_ias_seed_boundary_pairs=np.asarray(seed_pairs,np.int32)
    args._qtaim_primary_ias_seed_boundary_lo=np.asarray(seed_lo,float)
    args._qtaim_primary_ias_seed_boundary_hi=np.asarray(seed_hi,float)
    args._qtaim_primary_ias_mesh_meta={
        "source":"cp_bcp_gradient_growth_seed",
        "components":int(len(meshes)),
        "vertices":int(sum(len(m.get("vertices",[])) for m in meshes)),
        "triangles":int(sum(len(m.get("triangles",[])) for m in meshes)),
        "seed_boundary_points":int(len(seed_pts)),
        "converged":False
    }
    log(
        f"QTAIM IAS-FIRST: CP-derived IAS seed mesh components={len(meshes)} "
        f"vertices={args._qtaim_primary_ias_mesh_meta['vertices']} "
        f"triangles={args._qtaim_primary_ias_mesh_meta['triangles']}",
        "QTAIM",
    )
    return meshes


def _qtaim_beta_sphere_radii(field,mol,args):
    """Conservative non-overlapping inner atomic spheres.

    The gradient-certified trust radius is an upper bound for a sphere known to
    remain in the atom's basin.  For integration we additionally cap it at 45% of
    the nearest internuclear distance so the analytic inner regions cannot overlap.
    """
    # a label-PROAIM basin carries its own label-verified beta spheres; the property
    # pass (beta-sphere Laplacian flux) must use exactly the spheres of its quadrature
    _lp=getattr(args,"_qtaim_label_proaim_beta",None)
    if (_lp is not None and str(getattr(args,"_qtaim_effective_primary_backend",""))=="label_proaim"
            and len(_lp)==int(mol.natm)):
        _b=np.asarray(_lp,float)
        return _b.copy(),_b.copy()
    trust=_compute_atomic_trust_radii(field,mol,args)
    xyz=np.asarray(mol.atom_coords(),float); out=[]
    for A in range(mol.natm):
        if mol.natm==1:
            nearest=np.inf
        else:
            d=np.linalg.norm(xyz-xyz[A],axis=1); d[A]=np.inf; nearest=float(np.min(d))
        cap=0.45*nearest if np.isfinite(nearest) else np.inf
        beta=min(float(trust[A])*float(getattr(args,'qtaim_ray_beta_sphere_factor',1.0)),cap)
        beta=max(0.05,beta)
        out.append(beta)
    return np.asarray(out,float),np.asarray(trust,float)


def _qtaim_ray_scale_tol(abs_tol, rel_tol, radius, floor=1e-30):
    """Scale a geometric ray tolerance with the local radial length scale."""
    try:
        r=max(abs(float(radius)),1.0)
    except Exception:
        r=1.0
    return max(float(abs_tol), float(rel_tol)*r, float(floor))


def _qtaim_build_ray_bvh(v0, v1, v2, leaf_size=24):
    """Build a compact median-split AABB tree for ray/triangle queries.

    The tree is purely geometric and therefore independent of the density evaluator.
    It is rebuilt once per atom/pair inventory and reused for every angular ray.
    """
    a=np.asarray(v0,float); b=np.asarray(v1,float); c=np.asarray(v2,float)
    n=len(a)
    if n==0:
        return None
    # the BVH is a pure function of the triangle coordinates; it was rebuilt
    # 15x per CH4 run (stage precompute, frontier backend, every shell).  Memoized.
    _h=hashlib.sha1()
    for _arr in (a,b,c):
        _h.update(np.ascontiguousarray(_arr).tobytes())
    _bkey=(n,int(leaf_size),_h.hexdigest())
    _bhit=_QTAIM_RAY_BVH_MEMO.get(_bkey)
    if _bhit is not None:
        return _bhit
    _bvh=_qtaim_build_ray_bvh_uncached(a,b,c,leaf_size)
    # Bounded by stored triangles (oldest evicted first): ring systems carry several
    # 1e6-triangle IAS generations and an unbounded memo can exhaust RAM.
    _budget=int(globals().get("_QTAIM_RAY_BVH_MEMO_MAX_TRIANGLES",3_000_000))
    if n<=_budget:
        while _QTAIM_RAY_BVH_MEMO and sum(int(k[0]) for k in _QTAIM_RAY_BVH_MEMO)+n>_budget:
            _QTAIM_RAY_BVH_MEMO.pop(next(iter(_QTAIM_RAY_BVH_MEMO)))
        _QTAIM_RAY_BVH_MEMO[_bkey]=_bvh
    return _bvh


_QTAIM_RAY_BVH_MEMO = {}


def _qtaim_build_ray_bvh_uncached(a, b, c, leaf_size=24):
    """Bounding-volume hierarchy over IAS triangles for fast ray/triangle tests.

    Triangles are split recursively along the longest axis of their centroid box until
    a leaf holds at most ``leaf_size`` triangles; nodes store axis-aligned boxes.
    """
    n=len(a)
    lo=np.minimum(np.minimum(a,b),c)
    hi=np.maximum(np.maximum(a,b),c)
    ctr=(a+b+c)/3.0
    leaf=max(4,int(leaf_size))
    nodes=[]; order=[]

    def build(ids):
        idx=len(nodes)
        bmin=np.min(lo[ids],axis=0); bmax=np.max(hi[ids],axis=0)
        node=[bmin,bmax,-1,-1,0,0]
        nodes.append(node)
        if len(ids)<=leaf:
            start=len(order); order.extend(ids.tolist()); node[4]=start; node[5]=len(order); return idx
        ext=bmax-bmin; axis=int(np.argmax(ext))
        s=ids[np.argsort(ctr[ids,axis],kind='mergesort')]
        mid=max(1,min(len(s)-1,len(s)//2))
        l=build(s[:mid]); r=build(s[mid:]); node[2]=l; node[3]=r
        return idx

    build(np.arange(n,dtype=np.int32))
    return {"nodes":nodes,"order":np.asarray(order,np.int32),"leaf_size":leaf,
            "triangle_count":int(n)}


def _qtaim_ray_aabb_hit(origin, direction, bmin, bmax, tmin=0.0, tmax=np.inf):
    """Conservative slab test for a ray against an AABB.

    The AABB test is a geometric *culling* predicate: a true result may include a
    false positive, but it must never exclude a triangle whose closed AABB the ray
    touches.  A scale-aware pad is therefore applied only to the box limits.  The
    exact triangle test remains authoritative whenever candidates are returned.
    """
    O=np.asarray(origin,float); D=np.asarray(direction,float)
    mn=np.asarray(bmin,float); mx=np.asarray(bmax,float)
    scale=max(
        1.0,
        float(np.max(np.abs(O))) if O.size else 0.0,
        float(np.max(np.abs(mn))) if mn.size else 0.0,
        float(np.max(np.abs(mx))) if mx.size else 0.0,
    )
    pad=32.0*np.finfo(float).eps*scale
    mn=mn-pad; mx=mx+pad
    lo=float(tmin); hi=float(tmax)
    for k in range(3):
        dk=float(D[k]); ok=float(O[k])
        if abs(dk)<1e-15:
            if ok<mn[k] or ok>mx[k]: return False
            continue
        a=(mn[k]-ok)/dk; b=(mx[k]-ok)/dk
        if a>b: a,b=b,a
        lo=max(lo,a); hi=min(hi,b)
        if hi<lo: return False
    return bool(hi>=max(lo,0.0))


def _qtaim_ray_bvh_flat_nodes(bvh):
    """Plain-float node table for the BVH traversal (built once per BVH)."""
    flat=bvh.get("_flat_nodes")
    if flat is None:
        flat=[]
        for node in bvh["nodes"]:
            mn=[float(x) for x in np.asarray(node[0],float)]
            mx=[float(x) for x in np.asarray(node[1],float)]
            mabs=max(max(abs(v) for v in mn),max(abs(v) for v in mx))
            flat.append((mn[0],mn[1],mn[2],mx[0],mx[1],mx[2],mabs,
                         int(node[2]),int(node[3]),int(node[4]),int(node[5])))
        bvh["_flat_nodes"]=flat
    return flat


def _qtaim_ray_bvh_candidates(origin, direction, bvh):
    """BVH superset culling.  The slab predicate is the exact float
    transcription of _qtaim_ray_aabb_hit(origin,direction,bmin,bmax,0,inf) (same pad,
    same parallel-axis rule) evaluated on a cached plain-float node table; the
    NumPy-per-node version cost ~35 s per CH4 run (1.2M calls)."""
    if bvh is None: return None
    order=bvh["order"]
    flat=_qtaim_ray_bvh_flat_nodes(bvh)
    O=np.asarray(origin,float); D=np.asarray(direction,float)
    o=(float(O[0]),float(O[1]),float(O[2])); d=(float(D[0]),float(D[1]),float(D[2]))
    oabs=max(abs(o[0]),abs(o[1]),abs(o[2]))
    epad=32.0*float(np.finfo(float).eps)
    inf=float("inf")
    out=[]; stack=[0]
    while stack:
        ni=stack.pop(); nd=flat[ni]
        pad=epad*max(1.0,oabs,nd[6])
        lo=0.0; hi=inf; hit=True
        for k in (0,1,2):
            mnk=nd[k]-pad; mxk=nd[3+k]+pad; dk=d[k]; ok=o[k]
            if abs(dk)<1e-15:
                if ok<mnk or ok>mxk:
                    hit=False; break
                continue
            a=(mnk-ok)/dk; b=(mxk-ok)/dk
            if a>b: a,b=b,a
            if a>lo: lo=a
            if b<hi: hi=b
            if hi<lo:
                hit=False; break
        if not hit or not (hi>=max(lo,0.0)):
            continue
        left,right,start,end=nd[7],nd[8],nd[9],nd[10]
        if left<0 and right<0:
            out.extend(order[start:end].tolist())
        else:
            if right>=0: stack.append(right)
            if left>=0: stack.append(left)
    if not out: return np.empty((0,),np.int32)
    return np.asarray(out,np.int32)


def _qtaim_backend_seam_points(meshes, atom_index, backend, args=None):
    """RCP points on the boundary of atom ``atom_index``'s interatomic surfaces.

    Every ring sheet ends at its RCP, where three or more basins meet in a single point.
    A ray aimed exactly at that point (symmetry directions of Lebedev/equal-weight
    grids do this for symmetric rings) meets the triangulated sheets only at their
    common end vertex and floating-point ray/triangle tests can miss it; the ray is
    then integrated through the whole ring centre.  The RCP is attached to the ray
    backend so ``_qtaim_ray_hits_backend`` registers the exit there."""
    pts=[]; idx=[]; dbr=[]
    try:
        A=int(atom_index)
        tri_c=None
        for m in meshes or []:
            pr=tuple(int(x) for x in (m.get("pair") or ()))
            if A not in pr:
                continue
            g=m.get("proaim_rcp_guidance")
            if not isinstance(g,dict) or not bool(m.get("proaim_rcp_conditioned",False)):
                continue
            for it in (g.get("associated_rcps") or []):
                if it.get("position") is None or float(it.get("distance",1e9))>4.5:
                    continue
                p=np.asarray(it["position"],float)
                if any(float(np.linalg.norm(p-q))<1e-8 for q in pts):
                    continue
                if tri_c is None:
                    tri_c=(np.asarray(backend["v0"],float)+np.asarray(backend["v1"],float)+np.asarray(backend["v2"],float))/3.0
                if not len(tri_c):
                    continue
                dd=np.linalg.norm(tri_c-p[None,:],axis=1); k=int(np.argmin(dd))
                if float(dd[k])>0.25:
                    continue      # this RCP does not bound a represented sheet of A
                pts.append(p); idx.append(k); dbr.append(float(it.get("distance",1e9)))
    except Exception:
        pts=[]; idx=[]; dbr=[]
    backend["seam_points"]=np.asarray(pts,float).reshape(-1,3)
    backend["seam_point_triangles"]=np.asarray(idx,np.int32)
    # Seam zone: triangles whose centroid lies within --qtaim-ray-seam-label-radius of a
    # ring CP that bounds the sheets.  There the interatomic surfaces meet along a crease,
    # |grad rho| -> 0 and the triangulation cannot follow the zero-flux surface (long
    # edges that bridge lanes ending on different sides of the RCP).  A ray that crosses
    # such a triangle is classified by gradient-path labels (the definition of the basin)
    # instead of by the mesh crossing; the rest of the surface keeps the mesh authority.
    try:
        _a=args if args is not None else globals().get("_current_qtaim_args")
        rz=float(getattr(_a,"qtaim_ray_seam_label_radius",0.6)) if _a is not None else 0.6
        if _a is not None and not bool(getattr(_a,"qtaim_ray_seam_label_routing",True)):
            rz=0.0
    except Exception:
        rz=0.6
    try:
        P=backend["seam_points"]
        ntri=len(np.asarray(backend["v0"]))
        mask=np.zeros(ntri,bool)
        if len(P) and rz>0.0:
            C=(np.asarray(backend["v0"],float)+np.asarray(backend["v1"],float)+np.asarray(backend["v2"],float))/3.0
            for p,d in zip(P,(dbr if len(dbr)==len(P) else [1e9]*len(P))):
                mask|=np.linalg.norm(C-p[None,:],axis=1)<_qtaim_seam_radius(rz,d)
        # Surfaces that bound a non-nuclear attractor: the NNA basin is small and its
        # sheets are strongly curved and meet at ring CPs on all sides, so the whole
        # sheet is treated as seam zone (classification by gradient-path labels).
        # triangles of the seam band (next to constructed RCP seam lanes), in the same
        # order as _qtaim_ias_triangle_pair_inventory
        if rz>0.0:
            parts=[]
            for m in meshes or []:
                pr=tuple(int(x) for x in (m.get("pair") or ()))
                if len(pr)!=2 or int(atom_index) not in pr:
                    continue
                V=np.asarray(m.get("vertices",[]),float); T=np.asarray(m.get("triangles",[]),np.int32)
                if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or len(T)==0:
                    continue
                parts.append(_qtaim_mesh_seam_band_triangles(m))
            if parts:
                band=np.concatenate(parts)
                if len(band)==ntri:
                    mask|=band
        nna=_qtaim_nna_indices(args)
        if nna and (args is None or bool(getattr(args,"qtaim_ray_nna_label_routing",True))):
            prs=backend.get("pair") or []
            if len(prs)==ntri:
                mask|=np.fromiter(((int(a) in nna or int(b) in nna) for a,b in prs),bool,count=ntri)
        backend["seam_zone_mask"]=mask if mask.any() else None
    except Exception:
        backend["seam_zone_mask"]=None
    return backend


def _qtaim_seam_radius(rz, bcp_rcp_distance):
    """Seam-zone radius around one ring CP.  A BCP closer than 0.8 bohr to the RCP (near the
    bifurcation catastrophe, e.g. B2H6) spoils the mesh over a wider region: the radius is
    then 1.8 x the BCP-RCP distance, between rz and 1.2 bohr."""
    rz=float(rz)
    if rz<=0.0:
        return 0.0
    d=float(bcp_rcp_distance)
    return max(rz,min(1.2,1.8*d)) if d<0.8 else rz


def _qtaim_nna_indices(args):
    """Attractor indices of the non-nuclear attractors of the current molecule (may be empty)."""
    try:
        _a=args if args is not None else globals().get("_current_qtaim_args")
        m=getattr(_a,"_qtaim_mol",None)
        if isinstance(m,QTAIMAttractorMolecule):
            return set(range(int(m.base_natm),int(m.natm)))
    except Exception:
        pass
    return set()


def _qtaim_ray_hits_seam_zone(geom, backend):
    """True when one of the ray's IAS hits lies on a seam-zone triangle (see above)."""
    try:
        mask=backend.get("seam_zone_mask") if isinstance(backend,dict) else None
        if mask is None or geom is None:
            return False
        idx=np.asarray(geom[1]).astype(np.int64).ravel()
        idx=idx[(idx>=0)&(idx<len(mask))]
        return bool(len(idx) and np.any(np.asarray(mask)[idx]))
    except Exception:
        return False


def _qtaim_ray_hits_backend(origin, direction, backend, args):
    """IAS crossings of one ray: mesh hits plus near-RCP seam corrections.

    Rays that pass within ``qtaim_ray_rcp_snap_radius`` of an RCP seam corner (where the
    resampled seam lanes cut the corner) receive the crossing at the RCP explicitly.
    """
    tt,ii=_qtaim_ray_hits_backend_mesh(origin, direction, backend, args)
    sp=backend.get("seam_points") if isinstance(backend,dict) else None
    if sp is None or not len(sp):
        return tt,ii
    O=np.asarray(origin,float); u=np.asarray(direction,float)
    un=float(np.linalg.norm(u))
    if un<=0.0:
        return tt,ii
    u=u/un
    # The RCP corner of the seam lanes (separatrix -> unstable line, 90 degrees) is
    # chorded by the common normalized-arclength resampling (level spacing ~0.025 bohr,
    # corner cut <= ~0.01 bohr); rays passing that close to the RCP exit there.
    eps=float(getattr(args,"qtaim_ray_rcp_snap_radius",3.0e-2))
    add_t=[]; add_i=[]
    for p,k in zip(np.asarray(sp,float),np.asarray(backend.get("seam_point_triangles",[]),np.int32)):
        tc=float((p-O)@u)
        if tc<=0.0:
            continue
        if float(np.linalg.norm(O+tc*u-p))>eps:
            continue
        if len(tt) and float(np.min(np.abs(np.asarray(tt,float)-tc)))<=max(2.0*eps,1e-3):
            continue
        add_t.append(tc); add_i.append(int(k))
    if not add_t:
        return tt,ii
    tt=np.concatenate([np.asarray(tt,float),np.asarray(add_t,float)])
    ii=np.concatenate([np.asarray(ii,np.int32),np.asarray(add_i,np.int32)])
    o=np.argsort(tt,kind="mergesort")
    return tt[o],ii[o]


def _qtaim_ray_hits_backend_mesh(origin, direction, backend, args):
    """Indexed ray/triangle intersection with a safe BVH superset-culling contract.

    The BVH stores every IAS triangle in one reachable leaf. The AABB predicate
    is conservative, so an AABB miss cannot discard a triangle whose closed box
    the ray actually touches. Consequently an empty BVH traversal is a certified
    geometric no-hit; exact triangle intersection remains authoritative whenever
    candidate triangles are returned. The O(N_triangle) scan is forensic-only.
    """
    v0,v1,v2=backend["v0"],backend["v1"],backend["v2"]
    at=_qtaim_ray_scale_tol(
        getattr(args,"qtaim_ray_parallel_tol",1e-10),
        getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),
        1.0,
        floor=1e-14,
    )
    dt=_qtaim_ray_scale_tol(
        getattr(args,"qtaim_ray_intersection_tol",1e-8),
        getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),
        1.0,
        floor=1e-14,
    )
    if backend.get("bvh") is not None and bool(getattr(args,"qtaim_ray_use_bvh",True)):
        bvh=backend["bvh"]
        if bvh is None or int(bvh.get("triangle_count",0))==0:
            return np.empty(0,float),np.empty(0,np.int32)

        # A root miss proves that no descendant triangle can be intersected.
        # This is a legitimate OPEN-ray result in compact IAS mode.
        root_hit=_qtaim_ray_aabb_hit(
            origin,direction,bvh["nodes"][0][0],bvh["nodes"][0][1],0.0,np.inf
        )
        if not root_hit:
            return np.empty(0,float),np.empty(0,np.int32)

        cand=_qtaim_ray_bvh_candidates(origin,direction,bvh)
        if cand is not None and len(cand):
            tt,ii=_qtaim_ray_triangle_hits(
                origin,direction,v0[cand],v1[cand],v2[cand],
                parallel_tol=at,dist_tol=dt
            )
            if len(ii):
                ii=cand[np.asarray(ii,np.int32)]
            return tt,ii

        # The traversal visited every child whose conservative AABB can contain
        # a hit and found no candidate leaf. Therefore the exact triangle set has
        # no intersection. The optional scan is a forensic equivalence witness.
        if bool(getattr(args,"qtaim_ray_bvh_empty_fullscan_fallback",False)):
            return _qtaim_ray_triangle_hits(
                origin,direction,v0,v1,v2,parallel_tol=at,dist_tol=dt
            )
        return np.empty(0,float),np.empty(0,np.int32)

    return _qtaim_ray_triangle_hits(
        origin,direction,v0,v1,v2,parallel_tol=at,dist_tol=dt
    )

def _qtaim_ray_tail_probe(field, origin, direction, r0, r1, atom, mol, args):
    """Density-only finite-shell tail diagnostic for a geometrically open ray.

    The IAS intersection inventory already establishes that the ray has no
    intersection with the certified IAS mesh.  Tail checking is therefore a
    radial quadrature accuracy problem, not a basin-classification problem.
    """
    if r1 <= r0:
        return {"status":"NOT_REQUESTED","tail_electrons":0.0,
                "r0":float(r0),"r1":float(r1),"monotone_abs_rho":True,
                "label_trace_performed":False}
    nodes=np.linspace(float(r0),float(r1),3)
    rho=[]
    for r in nodes:
        try:
            rv=float(np.asarray(
                field.scalar_value(
                    (np.asarray(origin,float)+r*np.asarray(direction,float))[None,:]
                )
            ).ravel()[0])
        except Exception:
            rv=float("nan")
        rho.append(rv)
    finite=bool(np.all(np.isfinite(rho)))
    monotone=bool(
        finite and all(abs(rho[i+1]) <= abs(rho[i])*(1.0+1e-10) for i in range(2))
    )
    tail_e=float("nan")
    try:
        if bool(getattr(args,"qtaim_ray_tail_composite_panels",True)):
            rr,ww=_qtaim_ray_composite_radial_nodes(
                float(r0),float(r1),
                panel_order=max(4,int(getattr(args,"qtaim_ray_tail_nodes",12))),
                initial_width=min(0.25,float(getattr(args,"qtaim_ray_outer_panel_initial_width",0.25))),
                growth=float(getattr(args,"qtaim_ray_outer_panel_growth",2.0)),
                max_width=float(getattr(args,"qtaim_ray_outer_panel_max_width",4.0)),
                max_panels=int(getattr(args,"qtaim_ray_outer_panel_max_count",32)),
            )
        else:
            rr,ww=_qtaim_ray_radial_nodes(float(r0),float(r1),max(4,int(getattr(args,"qtaim_ray_tail_nodes",12))))
        if len(rr):
            xx=np.asarray(origin,float)[None,:] + rr[:,None]*np.asarray(direction,float)[None,:]
            vv=np.asarray(field.scalar_value(xx),float).ravel()
            if np.all(np.isfinite(vv)):
                tail_e=float(np.dot(ww,vv))
    except Exception:
        tail_e=float("nan")
    return {
        "status":"PASS" if (finite and monotone and np.isfinite(tail_e)) else "NEEDS_REVIEW",
        "radii_bohr":[float(x) for x in nodes],
        "rho_probe":[float(x) if np.isfinite(x) else None for x in rho],
        "monotone_abs_rho":monotone,
        "tail_electrons":float(tail_e) if np.isfinite(tail_e) else None,
        "tail_rho_last":float(rho[-1]) if np.isfinite(rho[-1]) else None,
        "label_trace_performed":False,
        "method":"density_only_finite_shell"
    }

class _QTAIMDeferredLabel(BaseException):
    """raised only inside a label-discovery pass (never escapes it).

    Derives from BaseException so that ``except Exception`` guards inside the ray
    classifier cannot swallow it and silently change the classification branch."""


# Batched label oracle.  While active, _qtaim_ray_trace_label first looks the
# exact probe coordinate up in a table filled by the vectorized RK45 tracer.  In a
# discovery pass a missing coordinate is recorded and the classification of that ray
# is suspended; the next pass resumes after all recorded probes have been traced in
# ONE batch.  The final classification pass reads every label from the table, so the
# classifier logic, probe coordinates and acceptance rules are exactly the scalar ones.
_QTAIM_LABEL_ORACLE_CTX=None


def _qtaim_label_oracle_key(point):
    """Exact byte key of a probe point for the batched label table."""
    return np.ascontiguousarray(np.asarray(point,float).ravel()).tobytes()


def _qtaim_label_oracle_fill(field, points, mol, args, ctx, *, chunk=None):
    """Trace ``points`` with the vectorized RK45 tracer and store (label, trace)."""
    pts=np.asarray(points,float).reshape(-1,3)
    if not len(pts):
        return 0
    targs=args
    try:
        bs=int(chunk if chunk is not None else getattr(args,"qtaim_label_oracle_batch_size",256))
        if bs>int(getattr(args,"qtaim_rk45_batch_size",64)):
            targs=_qtaim_clone_namespace(args); targs.qtaim_rk45_batch_size=int(bs)
    except Exception:
        targs=args
    res=_trace_rk45_batch(
        field,pts,mol.atom_coords(),targs,
        attractor_radius=float(getattr(args,"attractor_radius",0.03)),
        max_arclength=float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0)),
        scalar_retry=bool(getattr(args,"qtaim_ray_endpoint_batch_scalar_fallback",True)),
    )
    if len(res)!=len(pts):
        raise RuntimeError(f"label oracle batch cardinality mismatch: points={len(pts)} results={len(res)}")
    table=ctx["table"]
    for r in res:
        if isinstance(r,dict) and r.get("batch_integrator")=="scalar_reference_retry":
            ctx["scalar_retries"]=int(ctx.get("scalar_retries",0))+1
            st=str(r.get("status"))
            ctx.setdefault("scalar_retry_status",{})[st]=int(ctx.setdefault("scalar_retry_status",{}).get(st,0))+1
    for p,r in zip(pts,res):
        lab,tr=_qtaim_normalize_endpoint_result(r)
        # keep the scalar diagnostics of the trace, not its path arrays: the table holds
        # up to ~1e5 probes per shell and full paths exhausted the memory (B2H6, 2x grid)
        tr={k:v for k,v in dict(tr).items()
            if not (isinstance(v,(list,tuple,np.ndarray)) and len(v)>16)}
        tr["label_oracle"]="TRACE_RK45_BATCH"
        ok=bool(tr.get("status") in {"NUCLEAR","SEED_CAPTURE"} and int(lab)>=0)
        table[_qtaim_label_oracle_key(p)]=(int(lab) if ok else -1,tr)
    ctx["traced"]=int(ctx.get("traced",0))+len(pts)
    return len(pts)


def _qtaim_label_oracle_speculate_bisection(field, origin, direction, lo, hi):
    """in a label-discovery pass, also request the next bisection levels.

    The probe coordinates are formed with exactly the arithmetic of the bisection
    loops (mid=0.5*(lo+hi); origin+mid*direction), so whichever branch the bisection
    takes, its next ``qtaim_label_oracle_bisection_lookahead`` midpoints are already
    in the table.  Outside a discovery pass this is a no-op."""
    ctx=_QTAIM_LABEL_ORACLE_CTX
    if ctx is None or not ctx.get("defer",False) or ctx.get("field_id")!=id(field):
        return
    depth=int(ctx.get("lookahead",3))
    if depth<=0:
        return
    origin=np.asarray(origin,float); direction=np.asarray(direction,float)
    table=ctx["table"]; req=ctx["requests"]
    brackets=[(float(lo),float(hi))]
    for _ in range(depth+1):
        nxt=[]
        for a,b in brackets:
            m=0.5*(a+b)
            x=origin+m*direction
            k=_qtaim_label_oracle_key(x)
            if k not in table and k not in req:
                req[k]=np.asarray(x,float).ravel().copy()
            nxt.append((a,m)); nxt.append((m,b))
        brackets=nxt


def _qtaim_ray_trace_label(field, point, mol, args):
    """Basin label (atom index) of a point from its gradient-ascent path.

    When the batched label oracle is active the label is read from its table; in
    discovery mode an unknown point is recorded and the classification of the ray is
    deferred (_QTAIMDeferredLabel).  Otherwise a single RK45 path is traced.
    """
    ctx=_QTAIM_LABEL_ORACLE_CTX
    if ctx is not None and ctx.get("field_id")==id(field):
        key=_qtaim_label_oracle_key(point)
        hit=ctx["table"].get(key)
        if hit is not None:
            ctx["hits"]=int(ctx.get("hits",0))+1
            return int(hit[0]),dict(hit[1])
        if ctx.get("defer",False):
            ctx["requests"][key]=np.asarray(point,float).ravel().copy()
            raise _QTAIMDeferredLabel()
        ctx["misses"]=int(ctx.get("misses",0))+1
    try:
        tr=_trace_one_rk45_diagnostic(
            field,np.asarray(point,float),mol.atom_coords(),args,
            attractor_radius=float(getattr(args,"attractor_radius",0.03)),
            max_arclength=float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0)),
        )
        if tr.get("status") in {"NUCLEAR","SEED_CAPTURE"} and int(tr.get("atom",-1))>=0:
            return int(tr["atom"]),tr
        return -1,tr
    except Exception as exc:
        return -1,{"status":"TRACE_EXCEPTION","error":f"{type(exc).__name__}: {exc}"}


def _qtaim_ray_multihit_geometry_state_machine(field, atom, O, u, beta, rmax, ts, hit_idx, backend, mol, args, tol, side_witness_cache=None):
    """Classify a multi-hit ray from the actual IAS surface-pair sequence.

    Each geometric intersection carries the pair of basins defining the hit IAS.
    Starting from the atom-centered basin, a valid pair containing the current basin
    deterministically identifies the adjacent basin after the crossing.  Gradient side
    witnesses are retained only for the first hit (to preserve the LiH missing-frontier
    regression) and for repeated-pair/tangency cases. Any inconsistent topology falls
    back to the original full witness branch; no uncertain geometric inference is accepted.
    """
    try:
        pairs=backend.get("pair",[]) if backend is not None else []
        hits=[]
        for k,(tt,jj) in enumerate(zip(np.asarray(ts,float),np.asarray(hit_idx,np.int32))):
            jj=int(jj)
            if jj<0 or jj>=len(pairs):
                return None
            hp=tuple(map(int,pairs[jj]))
            if len(hp)!=2 or hp[0]<0 or hp[1]<0 or hp[0]==hp[1]:
                return None
            hits.append((float(tt),hp,int(k)))
        if not hits:
            return None
        transitions=[]
        current=int(atom)
        witness=[]
        prev_pair=None

        def side_witness(k,t,hp):
            cached = side_witness_cache.get(int(k)) if isinstance(side_witness_cache,dict) else None
            if isinstance(cached,dict):
                return dict(cached)
            left_bound=float(beta) if k==0 else float(ts[k-1])
            right_bound=float(rmax) if k==len(ts)-1 else float(ts[k+1])
            gap_left=max(t-left_bound,0.0); gap_right=max(right_bound-t,0.0)
            delta=max(10.0*tol,min(1.0e-4,0.20*max(min(gap_left,gap_right),10.0*tol)))
            xl=O+(t-delta)*u; xr=O+(t+delta)*u
            lab_l,tr_l=_qtaim_ray_trace_label(field,xl,mol,args)
            lab_r,tr_r=_qtaim_ray_trace_label(field,xr,mol,args)
            return {"crossing_index":int(k),"radius":float(t),"probe_delta":float(delta),
                    "lab_left":int(lab_l),"lab_right":int(lab_r),
                    "trace_left":dict(tr_l),"trace_right":dict(tr_r),
                    "side_transition":bool(lab_l>=0 and lab_r>=0 and lab_l!=lab_r)}

        for k,(t,hp,_) in enumerate(hits):
            # First crossing is always witnessed to retain the established missing-frontier
            # safeguard.  The witness must agree with the basin-pair topology.
            need_witness=(k==0) or (prev_pair==hp)
            if need_witness:
                w=side_witness(k,t,hp); witness.append(w)
                ll=int(w["lab_left"]); rr=int(w["lab_right"])
                if ll<0 or rr<0 or ll==rr:
                    # Same-basin contact is a tangency only when that basin is the current basin.
                    if ll==rr==current:
                        prev_pair=hp; continue
                    return None
                if ll!=current or rr not in hp or ll not in hp:
                    # Includes the concrete missing-frontier pattern: the ray is already in the
                    # neighboring basin before the first stored IAS contact.
                    return None
                other=int(hp[1] if hp[0]==current else hp[0])
                if rr!=other:
                    return None
                transitions.append(float(t)); current=other; prev_pair=hp; continue

            # Distinct IAS pair: the current basin must be one endpoint of this surface.
            if current not in hp:
                return None
            other=int(hp[1] if hp[0]==current else hp[0])
            transitions.append(float(t)); current=other; prev_pair=hp

        intervals=[]; prev=float(beta); inside=True
        for t in transitions:
            if inside and t>prev:
                intervals.append((prev,float(t)))
            inside=not inside; prev=float(t)
        return {"transitions":transitions,"witnesses":witness,"final_basin":int(current),"intervals":intervals,
                "hit_pairs":[list(hp) for _,hp,_ in hits],"used_side_witnesses":len(witness),
                "geometry_state_machine":True}
    except Exception:
        return None


def _qtaim_ias_tail_handoff_context(meshes):
    """Read-only IAS-tail handoff contract for the ray engine."""
    meshes=list(meshes or [])
    active=[m for m in meshes if bool(m.get("tail_handoff",False))]
    if not active:
        return {"enabled":False,"schema":"qtaim-ias-tail-handoff-v1"}
    rmins=[]; rmaxs=[]; targets=[]; pairs=[]
    for m in active:
        pair=tuple(map(int,m.get("pair",(-1,-1))))
        if len(pair)==2 and all(i>=0 for i in pair): pairs.append(list(pair))
        for key,out in (("tail_handoff_radius_min",rmins),("tail_handoff_radius_max",rmaxs),("tail_handoff_target_radius",targets)):
            val=float(m.get(key,np.nan))
            if np.isfinite(val): out.append(val)
    mixed=any(str(m.get("tail_handoff_status",""))=="MIXED_IAS_TAIL" for m in active)
    tail_counts=[int(m.get("tail_handoff_tail_count",0)) for m in active]
    total_counts=[int(m.get("tail_handoff_total_paths",0)) for m in active]
    mixed=mixed or any(0<t<n for t,n in zip(tail_counts,total_counts) if n>0)
    return {"enabled":True,"schema":"qtaim-ias-tail-handoff-v2",
            "status":"MIXED_IAS_TAIL" if mixed else "INNER_IAS_ONLY",
            "capture_required":True,
            "tail_handoff_tail_count":int(sum(tail_counts)),
            "tail_handoff_total_paths":int(sum(total_counts)),
            "radius_min":float(min(rmins)) if rmins else None,
            "radius_max":float(max(rmaxs)) if rmaxs else None,
            "target_radius":float(max(targets)) if targets else None,
            "radius_spread":float(max(rmaxs)-min(rmins)) if rmins and rmaxs else None,
            "pairs":pairs,
            "classifier_policy":"IAS_inside_tail; Capture_required_for_outer_unresolved_crossing"}


def _qtaim_ray_boundary_capture(field, origin, direction, beta, rmax, target_atom, mol, args, *, pair=None):
    """Topological 1-D boundary capture for a ray missing the stored IAS mesh.

    This is a controlled Promega-like rescue.  It is accepted only when the beta
    endpoint is in the target basin, the outer endpoint is in a different basin,
    and the final radial bracket is below the configured capture tolerance.
    """
    origin=np.asarray(origin,float); direction=np.asarray(direction,float)
    lab0=int(target_atom)
    x1=origin+float(rmax)*direction
    lab1,tr1=_qtaim_ray_trace_label(field,x1,mol,args)
    if lab1<0 or lab1==lab0:
        return None,{"status":"NO_CAPTURE","endpoint_label":int(lab1),"trace":tr1}
    lo=float(beta); hi=float(rmax)
    niter=max(4,int(getattr(args,"qtaim_ray_boundary_bisection_steps",18)))
    for _ in range(niter):
        _qtaim_label_oracle_speculate_bisection(field,origin,direction,lo,hi)
        mid=0.5*(lo+hi); xm=origin+mid*direction
        lab,tr=_qtaim_ray_trace_label(field,xm,mol,args)
        if lab==lab0: lo=mid
        elif lab>=0: hi=mid
        else:
            # Unresolved interior points are never silently treated as the other basin.
            return None,{"status":"CAPTURE_UNRESOLVED","endpoint_label":int(lab1),"midpoint_label":int(lab),"trace":tr,"bracket_lo":lo,"bracket_hi":hi}
    width=hi-lo; mid=0.5*(lo+hi)
    cap_tol=float(getattr(args,"qtaim_ray_boundary_bisection_tol",1e-7))
    if width>cap_tol:
        return None,{"status":"CAPTURE_BRACKET_TOO_WIDE","bracket_lo":lo,"bracket_hi":hi,"width":width}
    lab_lo,_=_qtaim_ray_trace_label(field,origin+lo*direction,mol,args)
    lab_hi,_=_qtaim_ray_trace_label(field,origin+hi*direction,mol,args)
    pair_ok=(pair is None) or ({int(lab_lo),int(lab_hi)}=={int(pair[0]),int(pair[1])} and int(lab_lo)!=int(lab_hi))
    if not pair_ok:
        return None,{"status":"CAPTURE_PAIR_MISMATCH","lab_lo":int(lab_lo),"lab_hi":int(lab_hi),"pair":list(map(int,pair)) if pair is not None else None}
    return mid,{"status":"CAPTURED","endpoint_label":int(lab1),"bracket_lo":float(lo),"bracket_hi":float(hi),
                "bracket_width":float(width),"lab_lo":int(lab_lo),"lab_hi":int(lab_hi),
                "pair_certified":bool(pair_ok),"method":"1d_topological_boundary_capture"}


def _qtaim_provisional_ias_basin_from_seed(args):
    """BasinResult carrying only certified IAS seed brackets for pre-integration refinement."""
    pts=np.asarray(getattr(args,'_qtaim_primary_ias_seed_boundary_points',np.empty((0,3))),float)
    pairs=np.asarray(getattr(args,'_qtaim_primary_ias_seed_boundary_pairs',np.empty((0,2),np.int32)),np.int32)
    lo=np.asarray(getattr(args,'_qtaim_primary_ias_seed_boundary_lo',np.empty((0,3))),float)
    hi=np.asarray(getattr(args,'_qtaim_primary_ias_seed_boundary_hi',np.empty((0,3))),float)
    if pts.ndim!=2 or pts.shape[1]!=3 or len(pts)<int(getattr(args,'boundary_min_samples',24)):
        raise RuntimeError(f'IAS seed mesh does not provide enough certified boundary brackets: {len(pts)}')
    if pairs.shape!=(len(pts),2) or lo.shape!=pts.shape or hi.shape!=pts.shape:
        raise RuntimeError('IAS seed boundary bracket arrays are inconsistent')
    return BasinResult(np.empty((0,3),float),np.empty(0,float),np.empty(0,np.int32),
                       pts,pairs,0.0,0.0,0.0,0.0,0,0.0,0,lo,hi)


def _qtaim_assert_open_ray_endpoint_policy(args):
    """Guard the production Proaim open-ray endpoint policy."""
    frac=float(getattr(args, "qtaim_ray_open_multipath_endpoint_audit_fraction", 0.02))
    if not (0.0 <= frac <= 1.0):
        raise RuntimeError(
            "Invalid qtaim_ray_open_multipath_endpoint_audit_fraction: "
            f"{frac}; expected 0 <= fraction <= 1."
        )
    if frac >= 1.0:
        log(
            "QTAIM endpoint policy: 100% open-ray endpoint audit requested; this is DIAGNOSTIC-ONLY and must never define production basin membership.",
            "WARN",
        )
    if not _qtaim_ray_endpoint_audit_is_authoritative(args, None):
        log("QTAIM endpoint audit policy: NON-AUTHORITATIVE; IAS/Proaim geometry remains the production basin classifier.", "QTAIM")


def _qtaim_point_segment_distance(point, a, b):
    """Euclidean point-to-segment distance in R^3, with a degeneracy guard."""
    p=np.asarray(point,float); a=np.asarray(a,float); b=np.asarray(b,float)
    ab=b-a
    den=float(np.dot(ab,ab))
    if den<=1e-30:
        return float(np.linalg.norm(p-a))
    t=float(np.dot(p-a,ab)/den)
    t=max(0.0,min(1.0,t))
    return float(np.linalg.norm(p-(a+t*ab)))


def _qtaim_unique_float_rows(A, return_inverse=False, return_counts=False):
    """np.unique(A, axis=0) for finite float rows via one lexsort.

    Same unique rows, same (lexicographic numeric) order, same inverse/counts as
    np.unique(axis=0); avoids numpy's structured-dtype sort on ~1e6 IAS vertices."""
    A=np.asarray(A)
    if A.ndim!=2 or A.size==0 or not np.issubdtype(A.dtype,np.floating) or not np.all(np.isfinite(A)):
        return np.unique(A,axis=0,return_inverse=return_inverse,return_counts=return_counts)
    order=np.lexsort(tuple(A[:,j] for j in range(A.shape[1]-1,-1,-1)))
    S=A[order]
    new=np.ones(len(S),dtype=bool)
    new[1:]=np.any(S[1:]!=S[:-1],axis=1)
    uniq=S[new]
    out=[uniq]
    if return_inverse:
        gid=np.cumsum(new)-1
        inv=np.empty(len(A),dtype=np.intp); inv[order]=gid
        out.append(inv)
    if return_counts:
        starts=np.flatnonzero(new)
        out.append(np.diff(np.append(starts,len(S))).astype(np.intp))
    return out[0] if len(out)==1 else tuple(out)


def _qtaim_unique_edge_rows(E, return_inverse=False, return_counts=False):
    """np.unique(E, axis=0) for non-negative integer edge rows (n,2).

    Rows are encoded as one int64 key a*M+b (M = max index + 1), which sorts in the
    same lexicographic order, so outputs are identical to np.unique(axis=0) but the
    1-D sort is several times faster on million-edge IAS meshes."""
    E=np.asarray(E)
    if (E.ndim!=2 or E.shape[1]!=2 or E.size==0 or not np.issubdtype(E.dtype,np.integer)
            or int(E.min())<0 or int(E.max())>=2_000_000_000):
        return np.unique(E,axis=0,return_inverse=return_inverse,return_counts=return_counts)
    M=int(E.max())+1
    key=E[:,0].astype(np.int64)*M+E[:,1].astype(np.int64)
    res=np.unique(key,return_inverse=return_inverse,return_counts=return_counts)
    if not isinstance(res,tuple):
        res=(res,)
    uk=res[0]
    uniq=np.empty((len(uk),2),dtype=E.dtype)
    uniq[:,0]=uk//M; uniq[:,1]=uk%M
    out=(uniq,)+tuple(np.asarray(r).reshape(-1) for r in res[1:])
    return out[0] if len(out)==1 else out


def _qtaim_ias_boundary_edge_inventory(meshes, atom_index):
    """Return the actual boundary edges of IAS patches incident on atom_index.

    Boundary edges are counted per individual IAS component.  An edge shared by
    two triangles of the same component is interior; an edge occurring once is
    part of that component's open boundary.  This is deliberately geometric
    evidence only and is never used to relax a failed ray classification.
    """
    segments=[]; component_meta=[]
    for mi,m in enumerate(meshes or []):
        pair=tuple(map(int,m.get("pair",())))
        if len(pair)!=2 or int(atom_index) not in pair:
            continue
        V=np.asarray(m.get("vertices",[]),float)
        T=np.asarray(m.get("triangles",[]),np.int32)
        if V.ndim!=2 or V.shape!=(len(V),3) or T.ndim!=2 or T.shape[1]!=3 or len(T)==0:
            continue
        # vectorized edge-incidence count (was a per-triangle Python loop,
        # executed per atom and per radial shell over ~7e5 triangles for CH4).
        _E=np.sort(np.concatenate((T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]),axis=0).astype(np.int64),axis=1)
        _uniq,_cnt=_qtaim_unique_edge_rows(_E,return_counts=True)
        local=[]
        for ia,ib in _uniq[_cnt==1]:
            local.append((V[int(ia)].copy(),V[int(ib)].copy()))
            segments.append((V[int(ia)].copy(),V[int(ib)].copy(),int(mi),pair))
        component_meta.append({
            "mesh_index":int(mi),
            "pair":list(pair),
            "boundary_edges":int(len(local)),
        })
    return segments,component_meta


def _qtaim_ray_crossing_forensic(field, atom, direction, beta, rmax, hit_idx,
                                 ts, backend, mol, args, *, pair=None):
    """Forensic certificate for one IAS ray/triangle crossing.

    This routine does not rescue or reclassify a ray.  It records independent
    local evidence needed to distinguish a genuine transverse IAS crossing from
    a tangency, edge/boundary hit, locally non-zero-flux triangle, or endpoint
    tracer failure.

    The density audit is repeated at the actual crossing point using the same
    complex 4c density matrix.  The observable is Re(psi^dagger D4 psi); no
    real-part density-matrix substitution is permitted.
    """
    O=np.asarray(mol.atom_coord(atom),float)
    u=np.asarray(direction,float)
    tri=int(hit_idx)
    v0=np.asarray(backend["v0"][tri],float)
    v1=np.asarray(backend["v1"][tri],float)
    v2=np.asarray(backend["v2"][tri],float)
    t=float(ts)
    p=O+t*u
    e01=v1-v0; e02=v2-v0; e12=v2-v1
    lens=np.array([np.linalg.norm(e01),np.linalg.norm(e02),np.linalg.norm(e12)],float)
    area_vec=np.cross(e01,e02)
    area2=float(np.linalg.norm(area_vec))
    area=0.5*area2
    normal=area_vec/area2 if area2>1e-30 else np.full(3,np.nan)
    ray_dot=float(np.dot(u,normal)) if np.all(np.isfinite(normal)) else float("nan")
    abs_ray_dot=abs(ray_dot) if np.isfinite(ray_dot) else float("nan")

    # Barycentric coordinates: a direct local test for an edge/vertex hit.
    d00=float(np.dot(e01,e01)); d01=float(np.dot(e01,e02)); d11=float(np.dot(e02,e02))
    vp=p-v0; d20=float(np.dot(vp,e01)); d21=float(np.dot(vp,e02))
    den=d00*d11-d01*d01
    if abs(den)>1e-30:
        bary_v=(d11*d20-d01*d21)/den
        bary_w=(d00*d21-d01*d20)/den
        bary_u=1.0-bary_v-bary_w
        bary=np.array([bary_u,bary_v,bary_w],float)
    else:
        bary=np.full(3,np.nan)
    bary_min=float(np.min(bary)) if np.all(np.isfinite(bary)) else float("nan")
    bary_max=float(np.max(bary)) if np.all(np.isfinite(bary)) else float("nan")
    tri_edge_dist=min(
        _qtaim_point_segment_distance(p,v0,v1),
        _qtaim_point_segment_distance(p,v1,v2),
        _qtaim_point_segment_distance(p,v2,v0),
    )
    min_edge=float(np.min(lens)) if len(lens) else float("nan")
    max_edge=float(np.max(lens)) if len(lens) else float("nan")
    aspect=(max_edge/min_edge) if min_edge>1e-30 else float("inf")

    boundary_segments=backend.get("boundary_edges",[])
    boundary_dist=float("inf")
    boundary_edge_id=None
    for ei,(ea,eb,*_) in enumerate(boundary_segments):
        dd=_qtaim_point_segment_distance(p,ea,eb)
        if dd<boundary_dist:
            boundary_dist=dd; boundary_edge_id=int(ei)
    if not np.isfinite(boundary_dist):
        boundary_dist=None

    # Physical density at the exact crossing and a small two-sided stencil.
    density_diag={"status":"NOT_EVALUATED"}
    try:
        rho_pt,grad_pt,hess_pt,lap_pt=field.point(p)
        rho_pt=float(rho_pt); grad_pt=np.asarray(grad_pt,float); hess_pt=np.asarray(hess_pt,float); lap_pt=float(lap_pt)
        grad_norm=float(np.linalg.norm(grad_pt))
        normal_flux=float(np.dot(grad_pt,normal)) if np.all(np.isfinite(normal)) else float("nan")
        flux_rel=abs(normal_flux)/max(grad_norm,1e-30)
        density_diag.update({
            "status":"PASS",
            "rho":rho_pt,
            "gradient":grad_pt.tolist(),
            "gradient_norm":grad_norm,
            "hessian":hess_pt.tolist(),
            "hessian_max_abs":float(np.max(np.abs(hess_pt),initial=0.0)),
            "laplacian":lap_pt,
            "normal_flux":normal_flux,
            "normal_flux_relative_to_gradient":flux_rel,
        })
        if hasattr(field,"component_values"):
            comp=field.component_values(p[None,:])
            density_diag["rho_large"]=float(np.asarray(comp["rho_large"]).ravel()[0])
            density_diag["rho_small"]=float(np.asarray(comp["rho_small"]).ravel()[0])
            density_diag["rho_cross"]=float(np.asarray(comp["rho_cross"]).ravel()[0])
            density_diag["rho_L_plus_S_residual"]=float(
                density_diag["rho"]-(density_diag["rho_large"]+density_diag["rho_small"])
            )
        if hasattr(field,"basis_values") and hasattr(field,"dm"):
            F=np.asarray(field.basis_values(p[None,:]),complex)
            D=np.asarray(field.dm,complex)
            raw=np.einsum("pab,bc,pac->p",F,D,F.conj(),optimize=True)[0]
            density_diag["raw_complex_charge_real"]=float(np.real(raw))
            density_diag["raw_complex_charge_imag"]=float(np.imag(raw))
            density_diag["raw_real_vs_production_abs"]=abs(float(np.real(raw))-rho_pt)
            density_diag["raw_complex_relative_imag"]=abs(float(np.imag(raw)))/max(abs(float(np.real(raw))),1e-300)
            density_diag["complex_density_contract_pass"]=bool(
                density_diag["raw_real_vs_production_abs"]<=1e-12
                and density_diag["raw_complex_relative_imag"]<=1e-10
            )
    except Exception as exc:
        density_diag={"status":"ERROR","error":f"{type(exc).__name__}: {exc}"}

    # The local displacement is deliberately tied to the triangle scale; it is
    # not a new basin tolerance and is only used to ask the tracer a two-sided
    # local question.
    probe_frac=float(getattr(args,"qtaim_ray_crossing_forensics_probe_fraction",0.25))
    probe_min=float(getattr(args,"qtaim_ray_crossing_forensics_probe_min",1e-5))
    probe_max=float(getattr(args,"qtaim_ray_crossing_forensics_probe_max",2e-2))
    local_eps=max(probe_min,min(probe_max,probe_frac*max(min_edge,probe_min))) if np.isfinite(min_edge) else probe_min
    local={}
    if bool(getattr(args,"qtaim_ray_crossing_forensics_local_trace",DEFAULTS["qtaim_ray_crossing_forensics_local_trace"])):
        for side,sgn in (("minus",-1.0),("plus",1.0)):
            rr=max(float(beta)+1e-10,t+sgn*local_eps)
            # Never probe beyond the ray domain.
            rr=min(max(float(rmax)-1e-10, float(beta)+1e-10),rr)
            try:
                lab,tr=_qtaim_ray_trace_label(field,O+rr*u,mol,args)
                local[side]={
                    "radius":float(rr),
                    "label":int(lab),
                    "status":str(tr.get("status")),
                    "trace":tr,
                }
            except Exception as exc:
                local[side]={"radius":float(rr),"label":-1,"status":"TRACE_EXCEPTION",
                             "error":f"{type(exc).__name__}: {exc}"}
    other=None
    if pair is not None and len(pair)==2:
        other=int(pair[1] if int(pair[0])==int(atom) else pair[0])
    lm=int(local.get("minus",{}).get("label",-1))
    lp=int(local.get("plus",{}).get("label",-1))
    if lm>=0 and lp>=0 and lm!=lp:
        if other is not None and {lm,lp}=={int(atom),other}:
            local["classification"]="LOCAL_CROSSING_CONFIRMED"
        else:
            local["classification"]="LOCAL_CROSSING_OTHER_BASIN"
    elif lm>=0 and lp>=0 and lm==lp==int(atom):
        local["classification"]="LOCAL_SAME_BASIN"
    elif lm>=0 and lp>=0:
        local["classification"]="LOCAL_UNEXPECTED_PAIR"
    else:
        local["classification"]="LOCAL_TRACE_UNRESOLVED"

    transverse_min=float(getattr(args,"qtaim_ray_crossing_forensics_transverse_min",1e-3))
    edge_min=float(getattr(args,"qtaim_ray_crossing_forensics_edge_min",1e-4))
    boundary_min=float(getattr(args,"qtaim_ray_crossing_forensics_boundary_min",1e-4))
    zero_flux_tol=float(getattr(args,"qtaim_ray_crossing_forensics_zero_flux_rel_tol",0.10))
    flat_grad_tol=float(getattr(args,"qtaim_ray_crossing_forensics_flat_gradient_tol",1e-10))
    if not np.isfinite(abs_ray_dot):
        crossing_class="INVALID_NORMAL"
    elif abs_ray_dot<transverse_min:
        crossing_class="TANGENTIAL_CROSSING"
    elif tri_edge_dist<=edge_min or bary_min<=edge_min/max(min_edge,1e-30):
        crossing_class="TRIANGLE_EDGE_OR_VERTEX_CROSSING"
    elif boundary_dist is not None and boundary_dist<=boundary_min:
        crossing_class="IAS_BOUNDARY_CROSSING"
    else:
        crossing_class="TRANSVERSE_INTERIOR_CROSSING"

    if density_diag.get("status")=="PASS":
        gn=float(density_diag.get("gradient_norm",0.0))
        if gn<=flat_grad_tol:
            flux_class="FLAT_GRADIENT_NEAR_CROSSING"
        else:
            flux_class=("LOCAL_ZERO_FLUX_WITHIN_DIAGNOSTIC_TOL"
                        if abs(float(density_diag.get("normal_flux",np.inf)))/max(gn,1e-30)<=zero_flux_tol
                        else "LOCAL_ZERO_FLUX_FAIL_DIAGNOSTIC")
    else:
        flux_class="DENSITY_DIAGNOSTIC_UNAVAILABLE"

    diagnosis="UNRESOLVED"
    if local.get("classification")=="LOCAL_CROSSING_CONFIRMED":
        diagnosis="LOCAL_IAS_CROSSING_CONFIRMED"
    elif local.get("classification")=="LOCAL_SAME_BASIN":
        diagnosis="LOCAL_SAME_BASIN_CROSSING_SUSPECT"
    elif crossing_class in {"TANGENTIAL_CROSSING","TRIANGLE_EDGE_OR_VERTEX_CROSSING","IAS_BOUNDARY_CROSSING"}:
        diagnosis=crossing_class
    elif local.get("classification")=="LOCAL_TRACE_UNRESOLVED":
        diagnosis="ENDPOINT_OR_LOCAL_TRACE_UNRESOLVED"
    elif flux_class=="LOCAL_ZERO_FLUX_FAIL_DIAGNOSTIC":
        diagnosis="IAS_LOCAL_ZERO_FLUX_SUSPECT"
    elif density_diag.get("complex_density_contract_pass") is False:
        diagnosis="DENSITY_CONTRACT_LOCAL_MISMATCH"

    return {
        "schema":QTAIM_RAY_FORENSIC_SCHEMA,
        "atom":int(atom),
        "pair":list(map(int,pair)) if pair is not None else None,
        "intersection_radius":t,
        "intersection_point":p.tolist(),
        "triangle_index":tri,
        "triangle_vertices":[v0.tolist(),v1.tolist(),v2.tolist()],
        "triangle_area":area,
        "triangle_edge_lengths":lens.tolist(),
        "triangle_aspect_ratio":aspect,
        "barycentric":[float(x) for x in bary] if np.all(np.isfinite(bary)) else None,
        "barycentric_min":bary_min,
        "triangle_edge_distance":float(tri_edge_dist),
        "ias_boundary_distance":boundary_dist,
        "ias_boundary_edge_index":boundary_edge_id,
        "ray_direction":u.tolist(),
        "triangle_normal":normal.tolist() if np.all(np.isfinite(normal)) else None,
        "abs_ray_normal_dot":abs_ray_dot,
        "ray_normal_dot":ray_dot,
        "crossing_geometry_class":crossing_class,
        "local_probe_radius":float(local_eps),
        "local_two_sided_trace":local,
        "local_crossing_classification":local.get("classification"),
        "local_flux_classification":flux_class,
        "diagnosis":diagnosis,
        "density_contract_at_crossing":density_diag,
    }


def _qtaim_open_gap_forensic_signature(atom, direction, endpoint_label, mol):
    """Cheap symmetry signature for deep open-gap forensics.

    For a homonuclear/heteronuclear diatomic the density is axially symmetric about
    the internuclear axis. Rays with the same |cos(theta)| and endpoint basin are
    equivalent for the purpose of diagnosing a missing IAS crossing. We still emit
    a lightweight record for every ray; only the expensive transition trace is
    deduplicated. For general molecules no symmetry reduction is applied.
    """
    try:
        if int(getattr(mol, "natm", 0)) != 2:
            return None
        z=[int(round(float(mol.atom_charge(i)))) for i in range(2)]
        if sorted(z) != [1,3]:
            return None
        xyz=np.asarray(mol.atom_coords(),float)
        axis=xyz[1]-xyz[0]; norm=float(np.linalg.norm(axis))
        if norm <= 1e-12:
            return None
        c=abs(float(np.dot(np.asarray(direction,float),axis/norm)))
        return (int(atom), int(endpoint_label), round(c,4))
    except Exception:
        return None


def _qtaim_open_gap_transition_cache_key(field, atom, direction, beta, rmax, endpoint_label, args):
    """Build a deterministic key for the expensive exact-repair 1-D transition query."""
    u=np.asarray(direction,float).ravel()
    un=float(np.linalg.norm(u))
    if un>0.0 and np.isfinite(un):
        u=u/un
    payload={
        "state_fp":str(getattr(args,"_qtaim_active_state_fp","unknown-state")),
        "atom":int(atom),
        "direction":[float(x) for x in np.round(u,14)],
        "beta":round(float(beta),12),
        "rmax":round(float(rmax),12),
        "endpoint_label":int(endpoint_label),
        "endpoint_status":str(getattr(args,"_qtaim_cache_endpoint_status","")),
        "endpoint_trace_status":str(getattr(args,"_qtaim_cache_endpoint_trace_status","")),
        "endpoint_radius":round(float(getattr(args,"_qtaim_cache_endpoint_radius",rmax)),12),
        "attractor_radius":float(getattr(args,"attractor_radius",0.03)),
        "max_arclength":float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0)),
        "bisection_steps":int(max(
            getattr(args,"qtaim_ray_open_gap_bisection_steps",28),
            getattr(args,"qtaim_ray_boundary_bisection_steps",18),
        )),
        "boundary_bisection_tol":float(getattr(args,"qtaim_ray_boundary_bisection_tol",1e-7)),
        # transition evidence is solver-contract specific.
        # The scientific state fingerprint intentionally remains independent of release
        # version, but a cached transition bracket produced by a different verifier cannot
        # be silently promoted to a new acceptance witness.
        "transition_solver_contract":"silvi-rk2-midpoint+adaptive-heun-low+targeted-endpoint-v1",
    }
    return _qtaim_cache_hash(payload)


def _qtaim_open_gap_transition_cache_get(key):
    """Return an isolated copy of a memoized transition result, if present."""
    try:
        with _QTAIM_OPEN_GAP_TRANSITION_CACHE_LOCK:
            value=_QTAIM_OPEN_GAP_TRANSITION_CACHE.get(str(key))
            if value is None:
                return None
            _QTAIM_OPEN_GAP_TRANSITION_CACHE.move_to_end(str(key))
            return copy.deepcopy(value)
    except Exception:
        return None


def _qtaim_open_gap_transition_cache_put(key, value):
    """Store a bounded transition result in the process-local LRU cache."""
    try:
        with _QTAIM_OPEN_GAP_TRANSITION_CACHE_LOCK:
            _QTAIM_OPEN_GAP_TRANSITION_CACHE[str(key)]=copy.deepcopy(value)
            _QTAIM_OPEN_GAP_TRANSITION_CACHE.move_to_end(str(key))
            while len(_QTAIM_OPEN_GAP_TRANSITION_CACHE)>int(_QTAIM_OPEN_GAP_TRANSITION_CACHE_MAX):
                _QTAIM_OPEN_GAP_TRANSITION_CACHE.popitem(last=False)
    except Exception:
        pass


def _qtaim_transition_endpoint_labels_fast(field, points, mol, args, *, authoritative_fallback=False):
    """Vectorized endpoint labeling using the existing Silvi/RK2 kernel.

    ``authoritative_fallback=False`` is deliberate for iterative transition bisection:
    an unresolved midpoint is marked unresolved and the lane is not allowed to launch a
    second RK45/BATCH oracle from inside the bisection loop.  The existing authoritative
    endpoint batch remains available to callers that explicitly request it.
    """
    pts=np.asarray(points,float)
    if pts.ndim==1:
        pts=pts[None,:]
    if len(pts)==0:
        return []

    out=[None]*len(pts)
    try:
        fast_args=_qtaim_clone_namespace(args)
        fast_args.grid_max_steps=min(int(getattr(args,"grid_max_steps",4000)),512)
        fast_args.qtaim_trace_low_gradient_max_steps=min(int(getattr(args,"qtaim_trace_low_gradient_max_steps",256)),96)
        fast_args.qtaim_trace_stagnation_window=min(int(getattr(args,"qtaim_trace_stagnation_window",64)),48)
        # Critical performance rule: midpoint labeling may use only the cheap existing
        # vectorized Silvi/RK2 engine. Pathological RK45 fallback is forbidden here.
        fast_args.qtaim_trace_silvi_pathological_fallback=False
        labels,steps,arcs,meta=_trace_grid_block_rk2(field,pts,mol.atom_coords(),fast_args)
        statuses=list((meta or {}).get("status_by_point",[]) or [])
        for i,lab in enumerate(np.asarray(labels,np.int32).tolist()):
            st=str(statuses[i]).upper() if i<len(statuses) else "UNRESOLVED"
            if int(lab)>=0 and st in {"NUCLEAR","SEED_CAPTURE"}:
                out[i]={"status":st,"atom":int(lab),
                        "steps":int(steps[i]) if i<len(steps) else 0,
                        "arclength":float(arcs[i]) if i<len(arcs) else 0.0,
                        "endpoint_engine":"EXISTING_SILVI_RK2"}
    except Exception:
        pass

    # Full authoritative batch fallback is retained, but is opt-in and intended for
    # one-shot endpoint bootstraps, never for every midpoint of a bisection.
    if authoritative_fallback:
        pending=[int(i) for i,v in enumerate(out) if v is None]
        if pending:
            try:
                traces=_qtaim_ray_trace_labels_batch(field,pts[pending],mol,args,authoritative_fallback=True)
                if len(traces)==len(pending):
                    for j,tr in zip(pending,traces):
                        lab,rec=_qtaim_normalize_endpoint_result(tr)
                        rec=dict(rec or {})
                        rec["endpoint_engine"]=str(rec.get("batch_integrator") or rec.get("trace_mode") or "EXISTING_ENDPOINT_BATCH")
                        rec["atom"]=int(lab) if int(lab)>=0 else -1
                        out[j]=rec
            except Exception:
                pass

    return [dict(v or {"status":"UNRESOLVED","atom":-1,"endpoint_engine":"UNRESOLVED"}) for v in out]

def _qtaim_exact_repair_transition_batch(field, requests, mol, args):
    """Vectorized exact-repair transition solver using existing fast kernels only.

    Production design:
      * consume the existing transition cache first;
      * use the existing vectorized Silvi/RK2 endpoint kernel for all midpoint lanes;
      * never invoke authoritative RK45 from inside the midpoint loop;
      * perform ONE vectorized adaptive-Heun low-side verification; the targeted foreign
        endpoint witness is reused only after its authoritative status is validated;
      * cache only independently verified brackets so the parallel worker consumes them
        with the existing one-high-side-recheck fast path.
    """
    t0=time.perf_counter()
    stats={
        "schema":"qtaim-exact-repair-transition-batch-v2",
        "requested":int(len(requests or [])),
        "cache_hits":0,"cache_misses":0,"batched":0,"bracketed":0,
        "cached_bracketed":0,"cached_nonbracketed":0,
        "scalar_verification_checks":0,"scalar_verification_failures":0,
        "vectorized_final_verification_points":0,"vectorized_midpoint_batches":0,
        "midpoint_unresolved":0,"stale_unverified_cache_entries":0,"exceptions":0,"wall_seconds":0.0,
        "zero_hit_requests":0,"non_zero_hit_requests_rejected":0,
    }
    if not requests:
        stats["wall_seconds"]=float(time.perf_counter()-t0)
        return stats
    stats["zero_hit_requests"]=int(sum(1 for r in requests if str(r.get("transition_scope"))=="ZERO_HIT"))
    stats["non_zero_hit_requests_rejected"]=int(len(requests)-stats["zero_hit_requests"])

    work=[]
    for req in requests:
        try:
            _key_args=_qtaim_clone_namespace(args)
            _key_args._qtaim_cache_endpoint_status=str(req.get("endpoint_status","" )).upper()
            _key_args._qtaim_cache_endpoint_trace_status=(
                str(req.get("endpoint_trace",{}).get("status","" )).upper()
                if isinstance(req.get("endpoint_trace",{}),dict) else ""
            )
            try:
                _key_args._qtaim_cache_endpoint_radius=float(req.get("endpoint_radius",req["rmax"]))
            except Exception:
                _key_args._qtaim_cache_endpoint_radius=float("nan")
            key=_qtaim_open_gap_transition_cache_key(
                field,int(req["atom"]),np.asarray(req["direction"],float),
                float(req["beta"]),float(req["rmax"]),int(req["endpoint_label"]),_key_args
            )
            cached=_qtaim_open_gap_transition_cache_get(key)
            if cached is not None:
                _cached_status=str(cached.get("bracket_status",""))
                _cached_verified=bool(cached.get("transition_batch_verified",False))
                # A bracketed but unverified entry is never an acceptance witness.
                # Recompute it under the current solver contract instead of allowing a
                # historical cache record to dead-end targeted recovery.
                if _cached_status=="TRANSITION_BRACKETED" and not _cached_verified:
                    stats["stale_unverified_cache_entries"]+=1
                    work.append((dict(req),str(key)))
                    continue
                stats["cache_hits"]+=1
                if _cached_status=="TRANSITION_BRACKETED":
                    stats["cached_bracketed"]+=1
                else:
                    stats["cached_nonbracketed"]+=1
                continue
            stats["cache_misses"]+=1
            work.append((dict(req),str(key)))
        except Exception:
            stats["exceptions"]+=1
            work.append((dict(req),None))

    if not work:
        stats["wall_seconds"]=float(time.perf_counter()-t0)
        return stats

    def label_of(tr):
        try:
            if isinstance(tr,dict) and str(tr.get("status","")).upper() in {"NUCLEAR","SEED_CAPTURE"}:
                a=int(tr.get("atom",-1))
                if a>=0: return a
        except Exception:
            pass
        return -1

    states=[]
    for req,key in work:
        atom=int(req["atom"])
        scope=str(req.get("transition_scope",""))
        if scope!="ZERO_HIT":
            states.append({"req":req,"key":key,"invalid":True,
                           "bracket_status":"POST_IAS_SCOPE_REQUIRES_LOCAL_INTERVAL_TRANSACTION"})
            continue
        endpoint_label=int(req.get("endpoint_label",-1))
        endpoint_status=str(req.get("endpoint_status","" )).upper()
        endpoint_trace=req.get("endpoint_trace",{})
        endpoint_trace_status=(str(endpoint_trace.get("status","" )).upper()
                               if isinstance(endpoint_trace,dict) else "")
        endpoint_radius=req.get("endpoint_radius",None)
        try:
            endpoint_radius=float(endpoint_radius)
        except Exception:
            endpoint_radius=float("nan")
        endpoint_witness_ok=bool(
            endpoint_label>=0 and endpoint_label!=atom
            and endpoint_status in {"NUCLEAR","SEED_CAPTURE"}
            and endpoint_trace_status==endpoint_status
        )
        if not endpoint_witness_ok:
            states.append({"req":req,"key":key,"invalid":True,
                           "bracket_status":"ENDPOINT_WITNESS_NOT_AUTHORITATIVE"})
            continue
        u=np.asarray(req["direction"],float)
        un=float(np.linalg.norm(u))
        if not np.isfinite(un) or un<=0.0:
            states.append({"req":req,"key":key,"invalid":True,"bracket_status":"INVALID_DIRECTION"})
            continue
        u=u/un
        O=np.asarray(mol.atom_coord(atom),float)
        beta=float(req["beta"]); rmax=float(req["rmax"])
        if (not np.isfinite(endpoint_radius) or endpoint_radius<=beta or
            abs(endpoint_radius-rmax)>max(1.0e-12,10.0e-10*max(1.0,abs(rmax)))):
            states.append({"req":req,"key":key,"invalid":True,
                           "bracket_status":"ENDPOINT_RADIUS_DATAFLOW_MISMATCH"})
            continue
        trust=list(getattr(args,"_qtaim_atomic_trust_radii",[]) or [])
        try:
            trust_radius=float(trust[atom])
        except Exception:
            trust_radius=float("nan")
        tol=max(1e-12,float(getattr(args,"qtaim_ray_boundary_bisection_tol",1e-7)))
        _coord_scale=max(1.0,abs(beta),abs(rmax))
        _min_coord_step=float(np.spacing(_coord_scale)) if np.isfinite(_coord_scale) else float("inf")
        if (not np.isfinite(trust_radius)) or trust_radius+1e-10<beta or not np.isfinite(rmax) or rmax<=beta:
            states.append({"req":req,"key":key,"invalid":True,
                           "bracket_status":"TRUST_SPHERE_LOW_SIDE_NOT_CERTIFIED"})
            continue
        if tol < _min_coord_step:
            states.append({"req":req,"key":key,"invalid":True,
                           "bracket_status":"TRANSITION_BISECTION_PRECISION_CEILING",
                           "precision_resolution":_min_coord_step})
            continue
        states.append({"req":req,"key":key,"invalid":False,
                       "atom":atom,"u":u,"O":O,"lo":beta,"hi":rmax,
                       "history":[],"active":True,"early_converged":False,
                       "endpoint_label":int(req["endpoint_label"]),
                       "tol":tol,"low_side_authority":"TRUST_SPHERE",
                       "trust_radius":trust_radius,"coordinate_resolution":_min_coord_step})

    # One vectorized Silvi/RK2 call per bisection level. Unresolved midpoint lanes are
    # retired without invoking any second tracer; the production scalar worker remains
    # the single fallback for those lanes.
    max_niter=0
    for s in states:
        if s.get("invalid",False): continue
        width0=float(s["hi"])-float(s["lo"]); tol=float(s["tol"])
        try: req_n=int(math.ceil(math.log2(max(width0/tol,1.0))))+1
        except Exception: req_n=28
        max_niter=max(max_niter,max(1,req_n))
    configured=max(8,int(getattr(args,"qtaim_ray_boundary_bisection_steps",18)))
    niter=min(64,max(configured,max_niter)) if max_niter else 0

    for ib in range(niter):
        active=[i for i,s in enumerate(states) if bool(s.get("active",False))]
        if not active: break
        mids=[]
        for i in active:
            ss=states[i]
            mid=0.5*(float(ss["lo"])+float(ss["hi"]))
            ss["mid"]=mid
            mids.append(ss["O"]+mid*ss["u"])
        stats["vectorized_midpoint_batches"]+=1
        try:
            traces=_qtaim_transition_endpoint_labels_fast(field,np.vstack(mids),mol,args,authoritative_fallback=False)
        except Exception:
            traces=[{"status":"TRACE_EXCEPTION","atom":-1} for _ in active]
            stats["exceptions"]+=1
        for j,i in enumerate(active):
            ss=states[i]
            tr=traces[j] if j<len(traces) else {"status":"TRACE_EXCEPTION","atom":-1}
            lab=label_of(tr)
            ss["history"].append({"iter":int(ib),"r":float(ss["mid"]),
                                  "label":int(lab),"status":str(tr.get("status"))})
            if lab==int(ss["atom"]):
                ss["lo"]=float(ss["mid"])
            elif lab>=0 and lab!=int(ss["atom"]):
                ss["hi"]=float(ss["mid"])
            else:
                ss["active"]=False
                ss["bracket_status"]="TRACE_UNRESOLVED_DURING_BISECTION"
                stats["midpoint_unresolved"]+=1
                continue
            if (float(ss["hi"])-float(ss["lo"])) <= float(ss["tol"]):
                ss["early_converged"]=True
                ss["active"]=False
                ss["bracket_status"]="TRANSITION_BRACKETED"

    # final transition verification must not re-run
    # the full RK45 endpoint engine for every bracket side. The batch already has the
    # same physical ODE classified by Silvi/RK2 at the bisection midpoints. Verify the
    # final low side with the independent adaptive-Heun implementation, while reusing
    # the already-certified foreign endpoint supplied by the targeted witness. This
    # preserves the same basin-ownership predicate and rejects unresolved low sides.
    # Only unresolved low-side lanes may fall back once to the scalar RK45 reference.
    bracket_states=[]; verify_low_pts=[]; verify_low_indices=[]
    for ss in states:
        if ss.get("invalid",False):
            continue
        if str(ss.get("bracket_status",""))=="TRANSITION_BRACKETED" or (
            not bool(ss.get("active",False)) and bool(ss.get("early_converged",False))
        ):
            bracket_states.append(ss)
            verify_low_pts.append(ss["O"]+float(ss["lo"])*ss["u"])
            verify_low_indices.append(len(bracket_states)-1)

    low_results=[None]*len(bracket_states)
    stats["vectorized_final_verification_points"] = int(len(verify_low_pts))
    if verify_low_pts:
        verify_args=_qtaim_clone_namespace(args)
        verify_args.qtaim_trace_integrator="adaptive_heun"
        verify_args.qtaim_trace_seed_capture=False
        verify_args.qtaim_trace_silvi_pathological_fallback=False
        verify_args.grid_max_steps=min(int(getattr(args,"grid_max_steps",4000)),1024)
        verify_args.qtaim_trace_stagnation_max_arc_bohr=min(
            float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0)),64.0
        )
        try:
            vlabs,vsteps,varcs,vmeta=_trace_grid_block_adaptive_heun(
                field,np.asarray(verify_low_pts,float),np.asarray(mol.atom_coords(),float),verify_args
            )
            _vstatus=list((vmeta or {}).get("status_by_point",[]) or [])
            for ii in range(len(bracket_states)):
                lab=int(vlabs[ii]) if ii<len(vlabs) else -1
                st=_vstatus[ii] if ii<len(_vstatus) else "UNRESOLVED"
                low_results[ii]={
                    "label":lab,
                    "status":str(st),
                    "steps":int(vsteps[ii]) if ii<len(vsteps) else 0,
                    "arclength":float(varcs[ii]) if ii<len(varcs) else 0.0,
                }
        except Exception:
            stats["exceptions"]+=1
            low_results=[None]*len(bracket_states)

    final_k=0
    for ss in states:
        req=ss["req"]; key=ss["key"]
        if ss.get("invalid",False):
            status=str(ss.get("bracket_status") or "NO_VALID_BASIN_TRANSITION_BRACKET")
        elif str(ss.get("bracket_status","")):
            status=str(ss["bracket_status"])
        elif not bool(ss.get("active",False)):
            status="TRACE_UNRESOLVED_DURING_BISECTION"
        elif (float(ss.get("hi",float("inf")))-float(ss.get("lo",-float("inf")))) <= float(ss.get("tol",0.0)):
            status="TRANSITION_BRACKETED"
        else:
            status="TRANSITION_BISECTION_NOT_CONVERGED"
        cache_rec={
            "schema":QTAIM_RAY_FORENSIC_SCHEMA,"kind":"open_gap",
            "atom":int(req["atom"]),"beta":float(req["beta"]),"rmax":float(req["rmax"]),
            "endpoint_label":int(req["endpoint_label"]),
            "endpoint_status":str(req.get("endpoint_status","")),
            "endpoint_radius":float(req.get("endpoint_radius",req["rmax"])),
            "bracket_status":status,
            "transition_solver":"EXISTING_SILVI_RK2_BATCH_PLUS_ADAPTIVE_HEUN_FINAL_CHECK",
            "transition_solver_contract":"silvi-rk2-midpoint+adaptive-heun-low+targeted-endpoint-v1",
            "transition_batch_verified":False,
            "low_side_authority":str(ss.get("low_side_authority","TRUST_SPHERE")),
            "history":list(ss.get("history",[])),
        }
        if "lo" in ss and "hi" in ss:
            cache_rec["bracket_lo"]=float(ss["lo"]); cache_rec["bracket_hi"]=float(ss["hi"])
            cache_rec["bracket_width"]=float(abs(float(ss["hi"])-float(ss["lo"])))
        # Invalid requests are input-contract failures, not scientific transition results.
        # Never serialize them into the transition cache, otherwise a transient bad endpoint
        # witness can poison a later valid request with the same geometric key.
        if ss.get("invalid",False):
            continue
        if status=="TRANSITION_BRACKETED":
            cache_rec["transition_radius"]=float(0.5*(float(ss["lo"])+float(ss["hi"])))
            cache_rec["transition_point"]=(ss["O"]+cache_rec["transition_radius"]*ss["u"]).tolist()
            stats["bracketed"]+=1
            idx=final_k
            low=low_results[idx] if idx<len(low_results) else None
            final_k+=1
            low_label=int(low.get("label",-1)) if isinstance(low,dict) else -1
            low_status=str(low.get("status","UNRESOLVED")) if isinstance(low,dict) else "UNRESOLVED"
            endpoint_label=int(req["endpoint_label"])
            endpoint_status=str(req.get("endpoint_status","" )).upper()
            endpoint_trace=req.get("endpoint_trace",{})
            endpoint_trace_status=(str(endpoint_trace.get("status","" )).upper()
                                   if isinstance(endpoint_trace,dict) else "")
            endpoint_authoritative=bool(
                endpoint_label>=0 and endpoint_label!=int(req["atom"])
                and endpoint_status in {"NUCLEAR","SEED_CAPTURE"}
                and endpoint_trace_status==endpoint_status
            )
            verified=(low_label==int(req["atom"]) and endpoint_authoritative)
            if not verified and low_label<0 and low is not None:
                # Exactly one reference fallback for an unresolved final low side.
                stats["scalar_verification_checks"] += 1
                try:
                    rr=_trace_one_rk45_diagnostic(
                        field,ss["O"]+float(ss["lo"])*ss["u"],np.asarray(mol.atom_coords(),float),args,
                        attractor_radius=float(getattr(args,"grid_trust_radius",0.23)),
                        max_arclength=min(float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0)),64.0),
                    )
                    rlab=int(rr.get("atom",-1)) if str(rr.get("status","")) in {"NUCLEAR","SEED_CAPTURE"} else -1
                    low_label=rlab
                    low_status=str(rr.get("status","UNRESOLVED"))
                    verified=(low_label==int(req["atom"]) and endpoint_authoritative)
                    cache_rec["scalar_low_fallback"]={"label":low_label,"status":low_status}
                except Exception as exc:
                    cache_rec["scalar_low_fallback"]={"status":"EXCEPTION","error":f"{type(exc).__name__}:{exc}"}
            cache_rec["transition_batch_verified"]=bool(verified)
            cache_rec["batch_verification"]={
                "lo_label":int(low_label),"hi_label":int(endpoint_label),
                "lo_status":str(low_status),
                "hi_status":str(req.get("endpoint_status", "TARGETED_WITNESS")),
                "hi_trace_status":str(endpoint_trace_status),
                "endpoint_authoritative":bool(endpoint_authoritative),
                "independent_low_verifier":"ADAPTIVE_HEUN",
                "high_endpoint_reused_from_targeted_witness":True,
                "verify_batch_cardinality":int(len(bracket_states)),
            }
            if not verified:
                stats["scalar_verification_failures"]+=1
                continue
        else:
            cache_rec["transition_batch_verified"]=True
        if key is not None:
            _qtaim_open_gap_transition_cache_put(key,cache_rec)
            if status=="TRANSITION_BRACKETED": stats["cached_bracketed"]+=1
            else: stats["cached_nonbracketed"]+=1
        stats["batched"]+=1

    stats["wall_seconds"]=float(time.perf_counter()-t0)
    return stats

def _qtaim_ray_open_gap_forensic(field, atom, direction, beta, rmax, endpoint_label,
                                 endpoint_trace, backend, mol, args, *, pair=None, force_fresh=False):
    """Forensic oracle for an OPEN_RAY whose endpoint contradicts the open-ray assumption.

    A zero-intersection ray is only safe if the endpoint remains in the starting basin.
    If the endpoint tracer reaches another basin, the scientifically useful question is
    not "does RK45 disagree?" but "where is the basin transition, and is the stored IAS
    mesh missing that crossing?"  This routine brackets the transition along the same
    ray, refines it with independent scalar labels, then queries the exact full
    ray/triangle intersection oracle and nearest-triangle geometry at the transition.

    It NEVER changes the production classification.  It only produces evidence.
    """
    O=np.asarray(mol.atom_coord(atom),float); u=np.asarray(direction,float)
    lo=max(float(beta)+1e-8, float(beta)+1e-6*max(1.0,float(rmax)))
    hi=float(rmax)
    rec={"schema":QTAIM_RAY_FORENSIC_SCHEMA,"kind":"open_gap",
         "atom":int(atom),"pair":list(map(int,pair)) if pair is not None else None,
         "beta":float(beta),"rmax":float(rmax),"endpoint_label":int(endpoint_label),
         "endpoint_trace_status":str(endpoint_trace.get("status")) if isinstance(endpoint_trace,dict) else None,
         "bracket_status":"NOT_STARTED","transition_cache":"MISS"}
    try:
        cache_key=_qtaim_open_gap_transition_cache_key(field,atom,u,beta,rmax,endpoint_label,args)
        cached=None if bool(force_fresh) else _qtaim_open_gap_transition_cache_get(cache_key)
        if bool(force_fresh):
            rec["transition_cache"]="BYPASS_FRESH"
            rec["transition_cache_reason"]="R31_POSITIVE_BETA_SIDE_BRACKET"
        if cached is not None:
            rec.update(cached)
            rec["transition_cache"]="HIT"
            rec["transition_cache_key"]=str(cache_key)[:16]
            if rec.get("bracket_status")!="TRANSITION_BRACKETED":
                # A cached non-bracketed result is the same fail-closed radial evidence
                # for the same density/state/ray. Do not repeat 28 expensive scalar traces.
                return rec
            try:
                lo=float(rec["bracket_lo"]); hi=float(rec["bracket_hi"])
                rb=float(rec["transition_radius"])
                pb=np.asarray(rec.get("transition_point",(O+rb*u).tolist()),float)
            except Exception:
                # Corrupt/incomplete cache entries are discarded by falling back to the
                # authoritative transition query rather than manufacturing a bracket.
                cached=None
                rec["transition_cache"]="CORRUPT_REJECTED"
        if cached is None:
            lab_lo,tr_lo=_qtaim_ray_trace_label(field,O+lo*u,mol,args)
            lab_hi=int(endpoint_label); tr_hi=dict(endpoint_trace) if isinstance(endpoint_trace,dict) else {}
            rec["lo"]={"r":float(lo),"label":int(lab_lo),"status":str(tr_lo.get("status")),"trace":tr_lo}
            rec["hi"]={"r":float(hi),"label":int(lab_hi),"status":str(tr_hi.get("status")),"trace":tr_hi}
            if lab_lo!=int(atom) or lab_hi<0 or lab_hi==int(atom):
                # R29 diagnostic-only witness: expose which side of the bracket contract
                # failed.  This is intentionally observational and never changes the
                # fail-closed scientific outcome.  In particular, distinguish a
                # near-beta foreign/unresolved label from the expected
                # start-basin -> foreign-endpoint transition.
                if lab_lo < 0:
                    _why="LOW_SIDE_UNRESOLVED"
                elif lab_hi < 0:
                    _why="HIGH_SIDE_UNRESOLVED"
                elif lab_hi == int(atom):
                    _why="ENDPOINT_NOT_FOREIGN"
                elif lab_lo != int(atom):
                    _why="LOW_SIDE_NOT_START_ATOM"
                else:
                    _why="BRACKET_PRECONDITION_NOT_MET"
                rec["no_bracket_reason"]=_why
                rec["bracket_precondition_witness"]={
                    "expected_start_atom":int(atom),
                    "lab_lo":int(lab_lo),
                    "lab_hi":int(lab_hi),
                    "lo_radius":float(lo),
                    "hi_radius":float(hi),
                    "lo_status":str(tr_lo.get("status")),
                    "hi_status":str(tr_hi.get("status")),
                    "lo_trace_available":bool(isinstance(tr_lo,dict) and tr_lo),
                    "hi_trace_available":bool(isinstance(tr_hi,dict) and tr_hi),
                }
                rec["bracket_status"]="NO_VALID_BASIN_TRANSITION_BRACKET"
                _qtaim_open_gap_transition_cache_put(cache_key,{k:v for k,v in rec.items() if k not in {"transition_cache","transition_cache_key"}})
                rec["transition_cache_key"]=str(cache_key)[:16]
                return rec
            niter=max(8,int(getattr(args,"qtaim_ray_open_gap_bisection_steps",28)))
            history=[]
            for ib in range(niter):
                _qtaim_label_oracle_speculate_bisection(field,O,u,lo,hi)
                mid=0.5*(lo+hi)
                lab,tr=_qtaim_ray_trace_label(field,O+mid*u,mol,args)
                history.append({"iter":int(ib),"r":float(mid),"label":int(lab),"status":str(tr.get("status"))})
                if lab==int(atom):
                    lo=mid
                elif lab>=0:
                    hi=mid
                else:
                    rec["bracket_status"]="TRACE_UNRESOLVED_DURING_BISECTION"
                    rec["history"]=history
                    rec["bracket_lo"]=float(lo); rec["bracket_hi"]=float(hi)
                    _qtaim_open_gap_transition_cache_put(cache_key,{k:v for k,v in rec.items() if k not in {"transition_cache","transition_cache_key"}})
                    rec["transition_cache_key"]=str(cache_key)[:16]
                    return rec
            rb=0.5*(lo+hi); pb=O+rb*u
            rec.update({"bracket_status":"TRANSITION_BRACKETED","transition_radius":float(rb),
                        "transition_point":pb.tolist(),"bracket_lo":float(lo),"bracket_hi":float(hi),
                        "bracket_width":float(hi-lo),"history":history})
            _qtaim_open_gap_transition_cache_put(cache_key,{k:v for k,v in rec.items() if k not in {"transition_cache","transition_cache_key"}})
            rec["transition_cache_key"]=str(cache_key)[:16]

        # Exact full-scan geometric oracle at the transition point/ray.  The same
        # triangle intersection implementation used by production is queried again,
        # but independently of the BVH/cache result used for this ray.
        v0=np.asarray(backend["v0"],float); v1=np.asarray(backend["v1"],float); v2=np.asarray(backend["v2"],float)
        tt,ii=_qtaim_ray_triangle_hits(
            O,u,v0,v1,v2,
            parallel_tol=float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),
            dist_tol=_qtaim_ray_scale_tol(getattr(args,"qtaim_ray_intersection_tol",1e-8),
                                          getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),max(beta,rmax))
        )
        tt=np.asarray(tt,float); ii=np.asarray(ii,np.int32)
        rec["full_scan_intersections"]=[{"radius":float(t),"triangle":int(j)} for t,j in zip(tt,ii)]
        if len(tt):
            nearest=int(np.argmin(np.abs(tt-rb)))
            rec["nearest_ray_intersection"]={"radius":float(tt[nearest]),"triangle":int(ii[nearest]),
                                               "delta_radius":float(abs(tt[nearest]-rb))}
        else:
            rec["nearest_ray_intersection"]=None

        # Nearest triangle distance to the independently located basin transition.
        # This distinguishes a genuine mesh gap from a numerical ray-intersection miss.
        if len(v0):
            # This is forensic-only geometry.  The previous implementation executed
            # a Python loop over every triangle for every deep endpoint record.  With
            # ~1e5 triangles and only a few records that dominated LiH runtime.
            # Vectorized Ericson point-triangle distance preserves the diagnostic
            # quantity while moving the O(Ntri) work into NumPy.
            pa=v0; pbv=v1; pc=v2; pp=np.asarray(pb,float)[None,:]
            ab=pbv-pa; ac=pc-pa; ap=pp-pa
            d1=np.einsum("ij,ij->i",ab,ap); d2=np.einsum("ij,ij->i",ac,ap)
            bp=pp-pbv; d3=np.einsum("ij,ij->i",ab,bp); d4=np.einsum("ij,ij->i",ac,bp)
            cp=pp-pc
            d5=np.einsum("ij,ij->i",ab,cp); d6=np.einsum("ij,ij->i",ac,cp)
            vv=np.zeros(len(pa)); ww=np.zeros(len(pa))
            closest=np.empty_like(pa)
            # Region masks.
            mA=(d1<=0)&(d2<=0)
            closest[mA]=pa[mA]
            mB=(d3>=0)&(d4<=d3)
            closest[mB]=pbv[mB]
            mC=(d6>=0)&(d5<=d6)
            closest[mC]=pc[mC]
            vc=d1*d4-d3*d2
            mAB=(~mA)&(~mB)&(vc<=0)&(d1>=0)&(d3<=0)
            denAB=np.where(np.abs(d1-d3)>1e-30,d1-d3,1e-30)
            tAB=d1/denAB
            closest[mAB]=pa[mAB]+tAB[mAB,None]*ab[mAB]
            vb=d5*d2-d1*d6
            mAC=(~mA)&(~mB)&(~mC)&(~mAB)&(vb<=0)&(d2>=0)&(d6<=0)
            denAC=np.where(np.abs(d2-d6)>1e-30,d2-d6,1e-30)
            tAC=d2/denAC
            closest[mAC]=pa[mAC]+tAC[mAC,None]*ac[mAC]
            va=d3*d6-d5*d4
            mBC=(~mA)&(~mB)&(~mC)&(~mAB)&(~mAC)&(va<=0)&((d4-d3)>=0)&((d5-d6)>=0)
            denBC=np.where(np.abs((d4-d3)+(d5-d6))>1e-30,(d4-d3)+(d5-d6),1e-30)
            tBC=(d4-d3)/denBC
            closest[mBC]=pbv[mBC]+tBC[mBC,None]*(pc[mBC]-pbv[mBC])
            mFace=~(mA|mB|mC|mAB|mAC|mBC)
            denFace=np.where(np.abs(va+vb+vc)>1e-30,va+vb+vc,1e-30)
            vvF=vb/denFace; wwF=vc/denFace
            closest[mFace]=pa[mFace]+ab[mFace]*vvF[mFace,None]+ac[mFace]*wwF[mFace,None]
            dist2=np.einsum("ij,ij->i",closest-pp,closest-pp)
            # Ensure deterministic finite selection even for pathological triangles.
            dist2=np.where(np.isfinite(dist2),dist2,np.inf)
            best_j=int(np.argmin(dist2))
            best_d=float(np.sqrt(max(float(dist2[best_j]),0.0)))
            best_q=np.asarray(closest[best_j],float)
            rec["nearest_mesh_triangle"]={
                "triangle":best_j,"distance":best_d,"closest_point":best_q.tolist(),
                "method":"vectorized_point_triangle_distance_all_triangles"
            }
        else:
            rec["nearest_mesh_triangle"]={"triangle":None,"distance":None}

        # Density/zero-flux evidence at the independently located transition.
        try:
            rho,g,h,lap=field.point(pb)
            g=np.asarray(g,float); rho=float(rho)
            rec["density_at_transition"]={"rho":rho,"gradient":g.tolist(),"gradient_norm":float(np.linalg.norm(g)),"laplacian":float(lap),"hessian_max_abs":float(np.max(np.abs(h),initial=0.0))}
            if hasattr(field,"basis_values") and hasattr(field,"dm"):
                F=np.asarray(field.basis_values(pb[None,:]),complex); D=np.asarray(field.dm,complex)
                raw=np.einsum("pab,bc,pac->p",F,D,F.conj(),optimize=True)[0]
                rec["density_at_transition"].update({"raw_complex_real":float(np.real(raw)),"raw_complex_imag":float(np.imag(raw)),
                    "raw_vs_production_abs":abs(float(np.real(raw))-rho)})
        except Exception as exc:
            rec["density_at_transition"]={"status":"ERROR","error":f"{type(exc).__name__}: {exc}"}

        if len(tt)==0:
            rec["diagnosis"]="MESH_GAP_AT_BASIN_TRANSITION"
        elif rec.get("nearest_ray_intersection",{}).get("delta_radius",np.inf)>float(getattr(args,"qtaim_ray_open_gap_intersection_radius_tol",1e-5)):
            rec["diagnosis"]="IAS_INTERSECTION_TOPOLOGY_DISAGREES_WITH_TRACE"
        else:
            rec["diagnosis"]="TRACE_TRANSITION_MATCHES_IAS_INTERSECTION"
        return rec
    except Exception as exc:
        rec.update({"bracket_status":"FORENSIC_EXCEPTION","diagnosis":"FORENSIC_EXCEPTION","error":f"{type(exc).__name__}: {exc}"})
        return rec


def _qtaim_ray_endpoint_forensic(field, atom, direction, radius, endpoint_label,
                                  endpoint_trace, backend, mol, args, *, pair=None):
    """Independent forensic record for an audited ray endpoint.

    This does not classify the basin.  It records whether the endpoint lies near
    an IAS patch boundary and whether the physical complex density evaluator is
    numerically consistent at the exact point used by the tracer.
    """
    O=np.asarray(mol.atom_coord(atom),float)
    u=np.asarray(direction,float)
    r=float(radius)
    p=O+r*u
    boundary_segments=backend.get("boundary_edges",[])
    bd=float("inf"); be=None
    for ei,(a,b,*_) in enumerate(boundary_segments):
        dd=_qtaim_point_segment_distance(p,a,b)
        if dd<bd: bd=dd; be=int(ei)
    if not np.isfinite(bd): bd=None
    density={"status":"NOT_EVALUATED"}
    try:
        rho,grad,hess,lap=field.point(p)
        rho=float(rho); grad=np.asarray(grad,float); hess=np.asarray(hess,float)
        density.update({
            "status":"PASS","rho":rho,"gradient":grad.tolist(),
            "gradient_norm":float(np.linalg.norm(grad)),
            "hessian_max_abs":float(np.max(np.abs(hess),initial=0.0)),
            "laplacian":float(lap),
        })
        if hasattr(field,"component_values"):
            comp=field.component_values(p[None,:])
            density["rho_large"]=float(np.asarray(comp["rho_large"]).ravel()[0])
            density["rho_small"]=float(np.asarray(comp["rho_small"]).ravel()[0])
            density["rho_cross"]=float(np.asarray(comp["rho_cross"]).ravel()[0])
            density["rho_L_plus_S_residual"]=float(
                rho-(density["rho_large"]+density["rho_small"])
            )
        if hasattr(field,"basis_values") and hasattr(field,"dm"):
            F=np.asarray(field.basis_values(p[None,:]),complex)
            D=np.asarray(field.dm,complex)
            raw=np.einsum("pab,bc,pac->p",F,D,F.conj(),optimize=True)[0]
            density["raw_complex_charge_real"]=float(np.real(raw))
            density["raw_complex_charge_imag"]=float(np.imag(raw))
            density["raw_real_vs_production_abs"]=abs(float(np.real(raw))-rho)
            density["raw_complex_relative_imag"]=abs(float(np.imag(raw)))/max(abs(float(np.real(raw))),1e-300)
            density["complex_density_contract_pass"]=bool(
                density["raw_real_vs_production_abs"]<=1e-12
                and density["raw_complex_relative_imag"]<=1e-10
            )
    except Exception as exc:
        density={"status":"ERROR","error":f"{type(exc).__name__}: {exc}"}
    return {
        "schema":QTAIM_RAY_FORENSIC_SCHEMA,
        "kind":"endpoint",
        "atom":int(atom),
        "pair":list(map(int,pair)) if pair is not None else None,
        "radius":r,
        "point":p.tolist(),
        "direction":u.tolist(),
        "endpoint_label":int(endpoint_label),
        "endpoint_trace_status":str(endpoint_trace.get("status")) if isinstance(endpoint_trace,dict) else None,
        "endpoint_trace":dict(endpoint_trace) if isinstance(endpoint_trace,dict) else {},
        "ias_boundary_distance":bd,
        "ias_boundary_edge_index":be,
        "density_contract_at_endpoint":density,
    }


def _qtaim_ray_interval_contract(intervals, record, beta, ts, effective_end_radius, args, *, atom=None, ray_index=None):
    """Validate IAS ray intervals before quadrature consumes them.

    Intervals must be finite, ordered, non-overlapping, lie within the requested
    radial domain, start at the beta sphere when present, and be topologically
    consistent with an inside-starting ray crossing sequence. Capture paths are
    validated geometrically but exempted from the exact crossing-count relation
    because capture deliberately replaces the uncertain outer boundary.
    """
    b0=float(beta); cap=float(effective_end_radius)
    ts=np.asarray(ts,float).ravel()
    # Rays classified from gradient-path labels (label bisection) are exempt from the
    # crossing-count relation like captured rays: their boundaries are located on the
    # basin definition itself, not on the mesh hits whose number the relation counts.
    captured=bool((record or {}).get("capture",False) or (record or {}).get("label_classified",False))
    ints=[]
    try:
        for a,b in intervals or []:
            ints.append((float(a),float(b)))
    except Exception as exc:
        return False,{"schema":"qtaim-ray-interval-contract-v1","status":"FAIL","reason":"NON_NUMERIC_INTERVAL","error":f"{type(exc).__name__}: {exc}"}
    tol=_qtaim_ray_scale_tol(
        getattr(args,"qtaim_ray_intersection_tol",1e-8),
        getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),
        max(abs(b0),abs(cap),1.0),
    )
    failures=[]
    if not np.isfinite(b0) or not np.isfinite(cap) or cap < b0-tol:
        failures.append("invalid_radial_domain")
    prev_end=None
    for i,(a,b) in enumerate(ints):
        if not np.isfinite(a) or not np.isfinite(b): failures.append(f"interval_{i}_nonfinite")
        if b <= a+tol: failures.append(f"interval_{i}_nonpositive")
        if a < b0-tol: failures.append(f"interval_{i}_below_beta")
        if b > cap+tol: failures.append(f"interval_{i}_beyond_cap")
        if prev_end is not None and a < prev_end-tol: failures.append(f"interval_{i}_overlap_or_unsorted")
        prev_end=b
    if ints and abs(ints[0][0]-b0)>max(tol,1e-9):
        failures.append("first_interval_not_beta_anchored")
    # Atom-centered rays begin inside the atom basin. With zero IAS crossings
    # the ray is an open Proaim ray, so the atom contribution is the single
    # interval [beta, effective_end_radius]. With k>=1 clean crossings, the
    # alternating inside/outside topology gives ceil(k/2) inside intervals.
    # Starting at the beta sphere places the ray inside the atom basin. Each IAS
    # crossing toggles the inside/outside state. For k>0 crossings, an even k leaves
    # the ray inside at the cap and therefore contributes one final inside interval;
    # an odd k leaves it outside. The exact inside-interval count is 1 + floor(k/2).
    # The previous (k+1)//2 formula was wrong for every even k and generated false
    # INTERVAL_CONTRACT failures for otherwise valid multi-crossing rays.
    # only TOPOLOGICAL transitions toggle the inside/outside state.  When the
    # classifier witnessed some geometric hits as tangential contacts (same basin on
    # both sides), the record carries topological_transition_count/tangential_hit_count
    # and those must define the expected interval count (H2O H ray 270: 2 tangential
    # hits -> 1 interval, previously rejected as "expected=2").
    k_eff=int(len(ts))
    _rec=record or {}
    if "topological_transition_count" in _rec and "tangential_hit_count" in _rec:
        try:
            _k=int(_rec["topological_transition_count"]); _tan=int(_rec["tangential_hit_count"])
            if 0<=_k<=len(ts) and _k+_tan==len(ts):
                k_eff=_k
        except Exception:
            pass
    expected=1 + (k_eff//2)
    open_no_crossing=bool(len(ts)==0 and not captured)
    if not captured and len(ints)!=expected:
        failures.append(f"interval_count={len(ints)}_expected={expected}_for_crossings={len(ts)}")
    payload={"schema":"qtaim-ray-interval-contract-v1","status":"PASS" if not failures else "FAIL",
             "atom":None if atom is None else int(atom)+1,
             "ray_index":None if ray_index is None else int(ray_index),
             "beta":b0,"effective_end_radius":cap,
             "intersection_count":int(len(ts)),"interval_count":int(len(ints)),
             "expected_interval_count":None if captured else int(expected),
             "open_no_crossing":bool(open_no_crossing),
             "capture":captured,"tolerance":tol,"intervals":[[a,b] for a,b in ints],"failures":failures}
    return not failures,payload


def _qtaim_filter_ray_intersections_to_domain(ts, hit_idx, beta, rmax, tol):
    """Separate raw IAS hits from intersections that can affect this finite ray domain.

    The IAS mesh may be deliberately continued beyond the current radial work domain.
    Such intersections remain useful diagnostics, but they must not define integration
    intervals outside [beta, rmax].  This helper performs the single authoritative
    domain projection used by the production ray classifier.
    """
    ts_raw=np.asarray(ts,float).reshape(-1)
    hi_raw=np.asarray(hit_idx,np.int32).reshape(-1) if hit_idx is not None else np.empty(0,np.int32)
    if len(hi_raw) not in (0,len(ts_raw)):
        hi_raw=np.empty(0,np.int32)
    tol=float(max(tol,0.0))
    lo=float(beta)+tol
    hi=float(rmax)+tol
    finite=np.isfinite(ts_raw)
    above_beta=finite & (ts_raw>lo)
    beyond=above_beta & (ts_raw>hi)
    inside=above_beta & (ts_raw<=hi)
    ts_dom=ts_raw[inside]
    if len(hi_raw)==len(ts_raw):
        hi_dom=hi_raw[inside]
        hi_beyond=hi_raw[beyond]
    else:
        hi_dom=np.empty(0,np.int32)
        hi_beyond=np.empty(0,np.int32)
    return (ts_dom,hi_dom), {
        "raw_count":int(len(ts_raw)),
        "raw_finite_count":int(np.count_nonzero(finite)),
        "domain_count":int(len(ts_dom)),
        "beyond_domain_count":int(np.count_nonzero(beyond)),
        "below_or_at_beta_count":int(len(ts_raw)-np.count_nonzero(above_beta)),
        "raw_radii_beyond_domain":ts_raw[beyond].tolist(),
        "raw_triangles_beyond_domain":hi_beyond.tolist(),
        "beta":float(beta),
        "rmax":float(rmax),
        "tolerance":float(tol),
    }


def _qtaim_ias_coverage_actual_radius(coverage_cert, default=0.0):
    """Return the certified finite IAS extent using the live certificate schema.

    The geometry service publishes ``ias_extent`` as the canonical represented radius;
    older paths may also expose ``actual_radius``.  Classification must accept the
    canonical field without treating a missing legacy alias as zero coverage.
    """
    c=dict(coverage_cert or {}) if isinstance(coverage_cert,dict) else {}
    for key in ("ias_extent", "actual_radius"):
        try:
            value=float(c.get(key, float("nan")))
        except (TypeError,ValueError):
            value=float("nan")
        if np.isfinite(value) and value >= 0.0:
            return value
    try:
        value=float(default)
    except (TypeError,ValueError):
        value=float("nan")
    return value if np.isfinite(value) and value >= 0.0 else 0.0


def _qtaim_ray_local_geometry_authority(intersections,beta,rmax,tol):
    """Validate exact ray-local IAS geometry without using the global IAS extent."""
    try:
        ts_raw,hi_raw=intersections
    except Exception:
        return False,{"status":"INVALID_PAYLOAD"}
    ts=np.asarray(ts_raw,float).reshape(-1)
    hi=np.asarray(hi_raw,np.int64).reshape(-1) if hi_raw is not None else np.empty(0,np.int64)
    if len(hi) not in (0,len(ts)):
        return False,{"status":"CARDINALITY_MISMATCH","radii":int(len(ts)),"triangles":int(len(hi))}
    if not np.all(np.isfinite(ts)):
        return False,{"status":"NONFINITE_RADIUS"}
    beta_f=float(beta); rmax_f=float(rmax); tol_f=max(float(tol),0.0)
    if len(ts) and (np.any(ts<=beta_f+tol_f) or np.any(ts>rmax_f+tol_f)):
        return False,{"status":"OUTSIDE_RAY_DOMAIN"}
    if len(ts)>1 and np.any(np.diff(ts)<=0.0):
        return False,{"status":"UNORDERED_OR_DUPLICATE_RADII"}
    if len(hi)==len(ts) and np.any(hi<0):
        return False,{"status":"NEGATIVE_TRIANGLE_INDEX"}
    return True,{"status":"PASS","count":int(len(ts)),"max_radius":float(np.max(ts)) if len(ts) else None}


def _qtaim_ray_resolution_for_level(args, level):
    """Deterministic ray resolution contract for convergence levels."""
    base=int(getattr(args,"grid_level",6)); delta=max(0,int(level)-base)
    max_extra=max(0,int(getattr(args,"qtaim_ray_convergence_max_level_extra",3)))
    delta=min(delta,max_extra)
    ang_inc=max(1,int(getattr(args,"qtaim_ray_convergence_angular_increment",4)))
    rad_inc=max(1,int(getattr(args,"qtaim_ray_convergence_radial_increment",8)))
    npol=max(4,int(getattr(args,"qtaim_ray_npolar",30))+delta*ang_inc)
    naz=max(8,int(getattr(args,"qtaim_ray_nazimuth",60))+2*delta*ang_inc)
    nin=max(4,int(getattr(args,"qtaim_ray_inner_radial_order",20))+delta*rad_inc)
    nout=max(4,int(getattr(args,"qtaim_ray_outer_radial_order",24))+delta*rad_inc)
    return {"npolar":npol,"nazimuth":naz,"inner_radial_order":nin,"outer_radial_order":nout,"resolution_delta":delta}


def _qtaim_ray_geometry_cache_key(args, state_fp, mesh_fp, atom_index, dirs, beta, max_r, res, weights=None):
    """Cache key of the ray/IAS intersection geometry of one atom."""
    return _qtaim_cache_hash({
        "schema":QTAIM_RAY_GEOMETRY_CACHE_SCHEMA,
        "state_fp":str(state_fp),
        "mesh_fp":str(mesh_fp),
        "atom":int(atom_index),
        "beta":float(beta),
        "npolar":int(res["npolar"]),
        "nazimuth":int(res["nazimuth"]),
        "intersection_tol":float(getattr(args,"qtaim_ray_intersection_tol",1e-8)),
        "intersection_rel_tol":float(getattr(args,"qtaim_ray_intersection_rel_tol",2e-10)),
        "parallel_tol":float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),
        "angular_manifest":_qtaim_ray_angular_manifest(
            np.asarray(dirs,float),
            np.asarray(weights,float) if weights is not None else (_ for _ in ()).throw(ValueError("Ray angular cache key requires explicit angular weights")),
            rule=str(res.get("angular_rule",getattr(args,"qtaim_ray_angular_rule","unknown"))),
            npolar=int(res.get("npolar",0)),nazimuth=int(res.get("nazimuth",0)),
        ),
    })


def _qtaim_label_routing_policy(args):
    """Settings that decide which rays are classified by gradient-path labels (cache identity)."""
    return {"revision":"v118-seam-nna-label-routing-4-seam-band",
            "seam":bool(getattr(args,"qtaim_ray_seam_label_routing",True)),
            "seam_radius":float(getattr(args,"qtaim_ray_seam_label_radius",0.6)),
            "nna":bool(getattr(args,"qtaim_ray_nna_label_routing",True)),
            "nna_attractors":len(_qtaim_nna_indices(args)),
            "label_fallback":bool(getattr(args,"qtaim_ray_label_bisection_fallback",True)),
            "max_labels":int(getattr(args,"qtaim_ray_label_bisection_max_labels",160))}


def _qtaim_ray_classification_cache_key(args,state_fp,mesh_fp,atom_index,dirs,beta,rmax,res,endpoint_profile,weights=None):
    """Cache identity for Proaim ray classification. Radial quadrature order is intentionally excluded."""
    return _qtaim_cache_hash({
        "schema":str(getattr(args,"qtaim_ray_classification_cache_schema","qtaim-ray-classification-cache-v5-natural-open-policy")),
        "open_domain_policy_revision":str(QTAIM_RAY_OPEN_DOMAIN_POLICY_REVISION),
        "script":SCRIPT_VERSION,"state_fp":str(state_fp),"mesh_fp":str(mesh_fp),
        "atom":int(atom_index),"beta":float(beta),"rmax":float(rmax),
        "npolar":int(res["npolar"]),"nazimuth":int(res["nazimuth"]),
        "angular_manifest":_qtaim_ray_angular_manifest(
            np.asarray(dirs,float),
            np.asarray(weights,float) if weights is not None else (_ for _ in ()).throw(ValueError("Ray angular cache key requires explicit angular weights")),
            rule=str(res.get("angular_rule",getattr(args,"qtaim_ray_angular_rule","unknown"))),
            npolar=int(res.get("npolar",0)),nazimuth=int(res.get("nazimuth",0)),
        ),
        "intersection_tol":float(getattr(args,"qtaim_ray_intersection_tol",1e-8)),
        "intersection_rel_tol":float(getattr(args,"qtaim_ray_intersection_rel_tol",2e-10)),
        "parallel_tol":float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),
        "max_intersections":int(getattr(args,"qtaim_ray_max_intersections",6)),
        "single_crossing_fastpath":bool(getattr(args,"qtaim_ray_single_crossing_fastpath",True)),
        "endpoint_profile":dict(endpoint_profile or {}),
        "label_routing_policy":_qtaim_label_routing_policy(args),
    })

def _qtaim_ray_classification_cache_load(args,root,key,nrays):
    """Load cached per-ray segment classifications (only fully certified sets are cached)."""
    if not bool(getattr(args,"qtaim_ray_classification_cache_enabled",True)) or root is None:
        return None
    try:
        path=Path(root)/"ray_classification_cache"/f"{key}.json"
        if not path.exists(): return None
        obj=json.loads(path.read_text(encoding="utf-8"))
        schema=str(getattr(args,"qtaim_ray_classification_cache_schema","qtaim-ray-classification-cache-v5-natural-open-policy"))
        if obj.get("schema")!=schema or int(obj.get("n_rays",-1))!=int(nrays): return None
        records=obj.get("records")
        if not isinstance(records,list) or len(records)!=int(nrays):
            return None
        for entry in records:
            if not isinstance(entry,dict):
                return None
            intervals=entry.get("intervals")
            rec=entry.get("record")
            if not isinstance(intervals,list) or not isinstance(rec,dict):
                return None
            if bool(rec.get("hard_failure",False)) or bool(rec.get("problem",False)):
                return None
            for pair in intervals:
                if not (isinstance(pair,list) and len(pair)==2):
                    return None
                try:
                    a=float(pair[0]); b=float(pair[1])
                except (TypeError,ValueError):
                    return None
                if not (np.isfinite(a) and np.isfinite(b) and b>a):
                    return None
        return records
    except Exception:
        return None

def _qtaim_ray_classification_cache_save(args,root,key,records,meta):
    """Save per-ray segment classifications when no ray had a problem."""
    if not bool(getattr(args,"qtaim_ray_classification_cache_enabled",True)) or root is None:
        return
    if len(records)>int(getattr(args,"qtaim_ray_classification_cache_max_records",250000)): return
    try:
        for entry in records:
            if not isinstance(entry,dict):
                return
            rec=dict(entry.get("record",{}) or {})
            if bool(rec.get("hard_failure",False)) or bool(rec.get("problem",False)):
                return
        d=Path(root)/"ray_classification_cache"; d.mkdir(parents=True,exist_ok=True)
        schema=str(getattr(args,"qtaim_ray_classification_cache_schema","qtaim-ray-classification-cache-v5-natural-open-policy"))
        _meta=dict(meta or {})
        if "angular_manifest" not in _meta:
            _meta["angular_manifest"]=dict(getattr(args,"_qtaim_current_ray_angular_manifest",{}) or {})
        _atomic_write_json(d/f"{key}.json",{
            "schema":schema,"key":key,"n_rays":int(len(records)),
            "records":records,"meta":_meta
        })
    except Exception as exc:
        log(f"QTAIM ray-classification cache write failed: {type(exc).__name__}: {exc}","WARN")

def _qtaim_ray_classification_cache_record(intervals,rec):
    """Compact persistent form; excludes transient forensic payloads."""
    keep=("reason","method","problem","hard_failure","failure_class","capture",
          "extended_outer_radius","mesh_intersections","ray_class","status",
          "endpoint_label","endpoint_trace_status","endpoint_audit",
          "endpoint_audit_parity_mismatch","endpoint_audit_unresolved",
          "endpoint_audit_parity_resolved_by_capture","endpoint_audit_diagnostic_only",
          "endpoint_parity_consistent","single_crossing_radius","geometric_surface_evidence",
          "tail_status","tail_omitted_electrons_bound","audit_only","fast_single_crossing",
          "single_crossing_audit")
    safe={}
    for k in keep:
        if k not in rec: continue
        v=rec[k]
        if isinstance(v,np.generic): v=v.item()
        if isinstance(v,(str,int,float,bool)) or v is None: safe[k]=v
    return {"intervals":[[float(a),float(b)] for a,b in (intervals or [])],"record":safe}

def _qtaim_endpoint_cache_key(args, state_fp, atom_index, points, mesh_fp, res):
    """Cache key of the gradient-path endpoints of a set of probe points."""
    return _qtaim_cache_hash({
        "schema":QTAIM_RAY_ENDPOINT_CACHE_SCHEMA,
        "classification_revision":QTAIM_RAY_ENDPOINT_CLASSIFICATION_REVISION,
        "state_fp":str(state_fp),
        "mesh_fp":str(mesh_fp),
        "atom":int(atom_index),
        "points_hash":_qtaim_cache_array_hash(np.asarray(points,float)),
        "npolar":int(res["npolar"]),
        "nazimuth":int(res["nazimuth"]),
        "trace_max_arc":float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0)),
        "trace_max_steps":int(getattr(args,"qtaim_ray_endpoint_trace_max_steps",4000)),
        "cellular_enabled":bool(getattr(args,"qtaim_ray_cellular_seed_enabled",True)),
        "cellular_state":str(getattr(args,"_qtaim_ray_cellular_seed_state_hash","")),
    })


def _qtaim_cached_ray_geometry_load(args, cache_root, key):
    """Load the cached ray/IAS intersection distances of one atom (validated layout)."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_geometry_cache_persist",True)): return None
    d=cache_root/"ray_geometry"; path=d/f"geom_{key[:20]}.npz"; meta=d/f"geom_{key[:20]}.json"
    data,m=_qtaim_load_npz_cache(path,meta,QTAIM_RAY_GEOMETRY_CACHE_SCHEMA,key,args)
    if data is None: return None
    off=np.asarray(data.get("offsets",[]),np.int64)
    ts=np.asarray(data.get("ts",[]),float)
    hi=np.asarray(data.get("hit",[]),np.int32)
    ray_count=int(data.get("ray_count",len(off)-1)) if np.ndim(data.get("ray_count",[]))==0 else len(off)-1
    if len(off)!=ray_count+1 or len(off)<1:
        return None
    if len(ts)!=len(hi):
        return None
    if int(off[0])!=0 or np.any(np.diff(off)<0) or int(off[-1])!=len(ts):
        return None
    if len(ts) and not np.all(np.isfinite(ts)):
        return None
    if len(hi) and not np.all(hi>=0):
        return None
    geom=[]
    try:
        for i in range(ray_count):
            a,b=int(off[i]),int(off[i+1])
            tseg=ts[a:b].copy()
            hseg=hi[a:b].copy()
            if len(tseg)>1 and np.any(np.diff(tseg)<=0):
                return None
            if len(tseg)!=len(hseg):
                return None
            geom.append((tseg,hseg))
    except Exception:
        return None
    return geom


def _qtaim_cached_ray_geometry_save(args, cache_root, key, geometry):
    """Save the ray/IAS intersection distances of one atom (flattened with offsets)."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_geometry_cache_persist",True)): return
    d=cache_root/"ray_geometry"; d.mkdir(parents=True,exist_ok=True); path=d/f"geom_{key[:20]}.npz"; meta=d/f"geom_{key[:20]}.json"
    offsets=[0]; tparts=[]; hparts=[]
    for ts,hi in geometry:
        ts=np.asarray(ts,float); hi=np.asarray(hi,np.int32); tparts.append(ts); hparts.append(hi); offsets.append(offsets[-1]+len(ts))
    ts=np.concatenate(tparts) if tparts else np.empty(0,float); hi=np.concatenate(hparts) if hparts else np.empty(0,np.int32)
    if _qtaim_save_npz_cache(path,args,offsets=np.asarray(offsets,np.int64),ts=ts,hit=hi):
        _qtaim_save_json_cache(meta,{
            "schema":QTAIM_RAY_GEOMETRY_CACHE_SCHEMA,
            "cache_key":key,
            "file":{"path":str(path),"size_bytes":int(path.stat().st_size),"sha256":sha256_file(path)},
            "ray_count":int(len(geometry)),
            "provenance":{
                "atom_index":int(getattr(args,"_qtaim_current_ray_geometry_atom",-1)),
                "state_fp":str(getattr(args,"_qtaim_current_ray_geometry_state_fp","unknown-state")),
                "mesh_fp":str(getattr(args,"_qtaim_current_ray_geometry_mesh_fp","unknown-mesh")),
                "beta_radius":float(getattr(args,"_qtaim_current_ray_geometry_beta",float("nan"))),
                "outer_radius":float(getattr(args,"_qtaim_current_ray_geometry_outer_radius",float("nan"))),
                "npolar":int(getattr(args,"_qtaim_current_ray_geometry_npolar",0)),
                "nazimuth":int(getattr(args,"_qtaim_current_ray_geometry_nazimuth",0)),
                "dirs_hash":str(getattr(args,"_qtaim_current_ray_geometry_dirs_hash","")),
                "angular_manifest":dict(getattr(args,"_qtaim_current_ray_angular_manifest",{}) or {}),
            },
        },args)


def _qtaim_normalize_endpoint_result(result):
    """Normalize all endpoint-trace representations to ``(atom, trace_dict)``.

    The endpoint backend historically had two valid internal representations:
    the scalar tracer returns ``(label, dict)`` while the batched RK45 backend
    returns a trace dictionary.  Production code must not rely on whichever
    representation happened to reach a call site.  This helper is the single
    normalization boundary used by cache, batch, and scalar paths.
    """
    if isinstance(result, dict):
        # v2 persistent-cache record: {atom: int, trace: {...}}.
        if isinstance(result.get("trace"), dict):
            tr=dict(result.get("trace") or {})
            atom_raw=result.get("atom", tr.get("atom", -1))
            try:
                atom=int(atom_raw)
            except Exception:
                atom=-1
            if "atom" not in tr:
                tr["atom"]=atom
            return atom,tr
        # Native batched-RK45 trace dictionary.
        tr=dict(result)
        atom=int(tr.get("atom", -1)) if tr.get("atom", -1) is not None else -1
        return atom,tr
    if isinstance(result, (tuple,list)) and len(result)==2:
        atom_raw,tr_raw=result
        try:
            atom=int(atom_raw)
        except Exception:
            atom=-1
        tr=dict(tr_raw) if isinstance(tr_raw, dict) else {
            "status":"INVALID_ENDPOINT_TRACE_RECORD",
            "error":f"trace payload type={type(tr_raw).__name__}",
        }
        if "atom" not in tr:
            tr["atom"]=atom
        return atom,tr
    return -1,{
        "status":"INVALID_ENDPOINT_TRACE_RECORD",
        "error":f"endpoint result type={type(result).__name__}",
        "atom":-1,
    }


def _qtaim_cached_endpoint_load(args, cache_root, key, expected_n):
    """Load cached gradient-path endpoint records."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_endpoint_cache_persist",True)): return None
    d=cache_root/"ray_endpoints"; path=d/f"end_{key[:20]}.json"
    try:
        if not path.exists():
            _qtaim_cache_record(args,"miss",path=str(path)); return None
        m=json.loads(path.read_text(encoding="utf-8"))
        if m.get("schema")!=QTAIM_RAY_ENDPOINT_CACHE_SCHEMA or m.get("cache_key")!=key or int(m.get("count",-1))!=int(expected_n):
            _qtaim_cache_record(args,"invalid",path=str(path),reason="schema_or_count"); return None
        raw=list(m.get("results",[]))
        if len(raw)!=int(expected_n):
            _qtaim_cache_record(args,"invalid",path=str(path),reason="count_payload"); return None
        normalized=[_qtaim_normalize_endpoint_result(r) for r in raw]
        _qtaim_cache_record(args,"hit",path=str(path)); return normalized
    except Exception as exc:
        _qtaim_cache_record(args,"invalid",path=str(path),reason=f"{type(exc).__name__}:{exc}"); return None


def _qtaim_cached_endpoint_save(args, cache_root, key, results):
    """Save gradient-path endpoint records (JSON-safe copy)."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_endpoint_cache_persist",True)): return
    if isinstance(results,tuple) and len(results)==2 and isinstance(results[0],list):
        raise RuntimeError("QTAIM endpoint-cache interface violation: expected list of endpoint records, got (records, mask)")
    if not isinstance(results,list):
        raise RuntimeError(f"QTAIM endpoint-cache interface violation: expected list, got {type(results).__name__}")
    d=cache_root/"ray_endpoints"; d.mkdir(parents=True,exist_ok=True); path=d/f"end_{key[:20]}.json"
    safe=[]
    for result in results:
        atom,tr=_qtaim_normalize_endpoint_result(result)
        rr={"atom":int(atom),"trace":{}}
        for k,v in dict(tr).items():
            if isinstance(v,np.ndarray): rr["trace"][k]=v.tolist()
            elif isinstance(v,(np.integer,np.floating)): rr["trace"][k]=v.item()
            elif isinstance(v,float) and not np.isfinite(v): rr["trace"][k]=None
            else: rr["trace"][k]=v
        safe.append(rr)
    _qtaim_save_json_cache(path,{"schema":QTAIM_RAY_ENDPOINT_CACHE_SCHEMA,"cache_key":key,"count":int(len(results)),"results":safe},args)


def _qtaim_ray_shell_edges(r0, r1, args):
    """Deterministic diagnostic shell edges for radial convergence and tail auditing."""
    r0=float(r0); r1=float(r1)
    if r1 <= r0:
        return np.asarray([r0, r1], float)
    base = [float(r0)]
    for x in getattr(args, "qtaim_ray_tail_density_probe_points", [4,8,12,16,24,32]):
        x=float(x)
        if r0 < x < r1:
            base.append(x)
    base.append(float(r1))
    out=sorted(set(round(x,12) for x in base))
    return np.asarray(out, float)


def _qtaim_ray_tail_angular_diagnostic(field, mol, atom_index, dirs, radii):
    """Probe max/min/mean density on fixed angular rays at diagnostic radii."""
    O=np.asarray(mol.atom_coord(int(atom_index)),float)
    rec={}
    for rr in radii:
        rr=float(rr)
        pts=O[None,:] + rr*np.asarray(dirs,float)
        try:
            vals=np.asarray(field.scalar_value(pts),float).ravel()
            finite=vals[np.isfinite(vals)]
            if finite.size:
                rec[f"{rr:g}"]={
                    "rho_min":float(np.min(finite)),
                    "rho_max":float(np.max(finite)),
                    "rho_mean":float(np.mean(finite)),
                    "rho_p99":float(np.percentile(finite,99.0)),
                    "n":int(finite.size),
                }
            else:
                rec[f"{rr:g}"]={"rho_min":None,"rho_max":None,"rho_mean":None,"rho_p99":None,"n":0}
        except Exception as exc:
            rec[f"{rr:g}"]={"error":f"{type(exc).__name__}: {exc}"}
    return rec


def _qtaim_global_density_volume_witness(field, mol, args, *, radius=None, npolar=None,
                                         nazimuth=None, radial_order=64, state_dir=None):
    """Cheap diagnostic total-density integral over an enclosing molecular sphere.

    This is deliberately independent of basin assignment and gradient-path tracing.  It
    answers a narrow question on shell-closure failure: does the same authoritative scalar
    rho integrate to approximately the molecular electron count over a single non-partitioned
    enclosing volume?  It never changes the production basin or electron ledger.
    """
    target=float(getattr(mol, "nelectron", np.nan))
    if not np.isfinite(target) or target <= 0:
        return {"schema":"qtaim-global-density-volume-witness-v1","status":"UNAVAILABLE",
                "PASS":False,"reason":"NONFINITE_ELECTRON_TARGET"}
    center=0.5*(np.asarray(mol.atom_coord(0),float)+np.asarray(mol.atom_coord(mol.natm-1),float))
    # Enclose all nuclear centers with a generous finite radius; 13 bohr mirrors AIMAll's
    # documented default maximum atomic-integration radius and is intentionally diagnostic.
    dmax=max(float(np.linalg.norm(np.asarray(mol.atom_coord(a),float)-center))
             for a in range(int(mol.natm)))
    if radius is None:
        radius=max(13.0, dmax+8.0)
    radius=float(radius)
    npol=int(npolar if npolar is not None else getattr(args,"qtaim_global_witness_npolar",30))
    naz=int(nazimuth if nazimuth is not None else getattr(args,"qtaim_global_witness_nazimuth",60))
    nrad=max(16,int(radial_order))
    dirs,ang_w=_qtaim_ray_angular_quadrature(npol,naz,rule="product_gl")

    # Composite radial mass witness.  The enclosing sphere is partition-free, but
    # nuclei lie at finite radii from its center; one low-order GL rule over [0,R]
    # can alias compact nuclear density.  Deterministic panels are therefore placed
    # around the actual nuclear radii.  This remains diagnostic-only.
    nuclear_radii=sorted({
        max(0.0,min(float(radius),
            float(np.linalg.norm(np.asarray(mol.atom_coord(a),float)-center))))
        for a in range(int(mol.natm))
    })
    breaks=[0.0]
    for dr in nuclear_radii:
        for b in (0.5*dr, dr, min(float(radius),1.5*dr)):
            if 1.0e-10 < b < float(radius)-1.0e-10:
                breaks.append(float(b))
    breaks.append(float(radius))
    breaks=sorted(set(round(float(x),12) for x in breaks))
    panels=list(zip(breaks[:-1],breaks[1:]))
    panel_order=max(12,min(32,max(8,nrad//2)))
    xp,wp=_qtaim_leggauss(panel_order)
    rr_parts=[]; rw_parts=[]; radial_panels=[]
    for a0,a1 in panels:
        mid=0.5*(a0+a1); half=0.5*(a1-a0)
        rpanel=mid+half*xp
        wpanel=half*wp*(rpanel**2)
        rr_parts.append(rpanel); rw_parts.append(wpanel)
        radial_panels.append({
            "r0":float(a0),"r1":float(a1),
            "order":int(panel_order),"points":int(len(rpanel))
        })
    rr=np.concatenate(rr_parts) if rr_parts else np.empty(0,float)
    rw=np.concatenate(rw_parts) if rw_parts else np.empty(0,float)
    X=(center[None,None,:] + rr[:,None,None]*dirs[None,:,:]).reshape(-1,3)
    W=(rw[:,None]*np.asarray(ang_w,float)[None,:]).reshape(-1)
    t0=time.perf_counter()
    rho=_qtaim_scalar_values_chunked(field,X,args,context="global_density_volume_witness")
    elapsed=time.perf_counter()-t0
    finite=np.isfinite(rho)
    if not np.all(finite):
        return {"schema":"qtaim-global-density-volume-witness-v1","status":"NONFINITE_DENSITY",
                "PASS":False,"target":target,"radius":radius,"points":int(len(X)),
                "nonfinite_points":int(np.count_nonzero(~finite)),
                "elapsed_s":float(elapsed)}
    N=float(np.dot(W,rho))
    deficit=max(0.0,target-N)
    # This witness has NO basin assignment. Therefore N_global > N_target cannot be
    # caused by QTAIM basin overlap/overpartition; it flags density/global-quadrature
    # or density-reconstruction inconsistency instead.
    over=max(0.0,N-target)
    return {
        "schema":"qtaim-global-density-volume-witness-v1",
        "status":"COMPLETED","PASS":True,"authoritative":False,
        "density_source":"same_authoritative_scalar_rho",
        "integration_domain":"single_enclosing_sphere",
        "center":center.tolist(),"radius":radius,
        "npolar":npol,"nazimuth":naz,"angular_points":int(len(dirs)),
        "radial_order_requested":nrad,
        "radial_panel_order":int(panel_order),
        "radial_panels":radial_panels,
        "radial_points_actual":int(len(rr)),
        "points":int(len(X)),
        "target_electrons":target,"global_electrons":N,
        "finite_sphere_deficit":float(deficit),
        "global_over_target":float(over),
        "shell_qtaim_sum":None,
        "interpretation":_qtaim_global_density_witness_interpretation({"global_electrons":N}, target, atol=5.0e-4),
        "elapsed_s":float(elapsed),
        "state_dir":str(state_dir) if state_dir is not None else None,
    }


def _qtaim_diatomic_ias_partition_volume_witness(field, mol, args, meshes, *, state_dir=None):
    """Diagnostic common-volume test for overlap/gap of a certified diatomic IAS."""
    if int(getattr(mol,"natm",0)) != 2:
        return {"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"NOT_APPLICABLE","PASS":True,"authoritative":False}
    if not bool(getattr(args,"qtaim_diatomic_ias_partition_witness",False)):
        return {"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"DISABLED","PASS":True,"authoritative":False}
    if not meshes:
        return {"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"UNAVAILABLE","PASS":False,"authoritative":False,"reason":"NO_IAS_MESH"}
    try:
        ext_meta=dict(getattr(args,"_qtaim_ias_ray_coverage_certificate",{}) or {})
        ias_extent=float(ext_meta.get("ias_extent",_qtaim_ias_representation_extent(meshes,mol)))
        if not np.isfinite(ias_extent) or ias_extent<=0.0:
            return {"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"UNAVAILABLE","PASS":False,"authoritative":False,"reason":"NONFINITE_IAS_EXTENT"}
        center=0.5*(np.asarray(mol.atom_coord(0),float)+np.asarray(mol.atom_coord(1),float))
        dmax=max(float(np.linalg.norm(np.asarray(mol.atom_coord(a),float)-center)) for a in range(2))
        radius=min(float(getattr(args,"qtaim_global_witness_radius",13.0)),ias_extent)
        if radius < max(float(getattr(args,"qtaim_diatomic_ias_partition_witness_min_radius",4.0)),dmax):
            return {"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"UNAVAILABLE","PASS":False,"authoritative":False,"reason":"IAS_EXTENT_TOO_SMALL","ias_extent":ias_extent,"radius_used":radius}
        npol=max(4,int(getattr(args,"qtaim_diatomic_ias_partition_witness_npolar",12))); naz=max(8,int(getattr(args,"qtaim_diatomic_ias_partition_witness_nazimuth",24))); nrad=max(8,int(getattr(args,"qtaim_diatomic_ias_partition_witness_radial_order",24))); max_points=max(256,int(getattr(args,"qtaim_diatomic_ias_partition_witness_max_points",10000)))
        dirs,ang_w=_qtaim_ray_angular_quadrature(npol,naz,rule="product_gl")
        x,w=_qtaim_leggauss(nrad); rr=0.5*(x+1.0)*radius; rw=0.5*radius*w*rr*rr
        X=(center[None,None,:]+rr[:,None,None]*dirs[None,:,:]).reshape(-1,3); W=(rw[:,None]*np.asarray(ang_w,float)[None,:]).reshape(-1)
        if len(X)>max_points:
            idx=np.linspace(0,len(X)-1,max_points,dtype=int); X=X[idx]; W=W[idx]; sampling="deterministic_subsample"
        else: sampling="full_product_grid"
        rho=np.asarray(_qtaim_scalar_values_chunked(field,X,args,context="diatomic_ias_partition_volume_witness"),float)
        if len(rho)!=len(X) or not np.all(np.isfinite(rho)):
            return {"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"NONFINITE_DENSITY","PASS":False,"authoritative":False,"points":int(len(X))}
        state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state")); mesh_fp=str(getattr(args,"_qtaim_current_ias_mesh_fp","") or _qtaim_mesh_collection_fingerprint(meshes)); betas,_=_qtaim_beta_sphere_radii(field,mol,args)
        backends=[_qtaim_ray_backend_for_atom(meshes,A,args,state_fp=state_fp,mesh_fp=mesh_fp) for A in range(2)]
        inside=np.zeros((2,len(X)),dtype=bool)
        for A in range(2):
            O=np.asarray(mol.atom_coord(A),float); beta=float(betas[A]); B=backends[A]
            for i,pnt in enumerate(X):
                d=np.asarray(pnt,float)-O; r=float(np.linalg.norm(d))
                if r<=max(beta,1e-10): inside[A,i]=True; continue
                if r<=1e-10: continue
                ts,_=_qtaim_ray_hits_backend(O,d/r,B,args); ts=np.asarray(ts,float)
                inside[A,i]=(int(np.count_nonzero((ts>beta+1e-8)&(ts<r-1e-8)))%2==0)
        both=inside[0]&inside[1]; neither=~inside[0]&~inside[1]; xor=inside[0]^inside[1]
        total_mass=float(np.dot(W,rho)); overlap_mass=float(np.dot(W[both],rho[both])); gap_mass=float(np.dot(W[neither],rho[neither])); exclusive_mass=float(np.dot(W[xor],rho[xor]))
        total_volume=float(np.sum(W)); overlap_volume=float(np.sum(W[both])); gap_volume=float(np.sum(W[neither]))
        interpretation=("OVERLAP_OVERPARTITION_EVIDENCE" if overlap_mass>gap_mass and overlap_mass>0 else "GAP_UNDERPARTITION_EVIDENCE" if gap_mass>overlap_mass and gap_mass>0 else "MIXED_OR_NEGLIGIBLE_GEOMETRIC_DEFECT")
        result={"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"COMPLETED","PASS":True,"authoritative":False,"sampling":sampling,"points":int(len(X)),"npolar":npol,"nazimuth":naz,"radial_order":nrad,"radius_used":float(radius),"ias_extent":float(ias_extent),"total_volume":total_volume,"overlap_volume":overlap_volume,"gap_volume":gap_volume,"overlap_volume_fraction":float(overlap_volume/max(total_volume,1e-300)),"gap_volume_fraction":float(gap_volume/max(total_volume,1e-300)),"density_mass_sampled":total_mass,"overlap_electrons":overlap_mass,"gap_electrons":gap_mass,"exclusive_electrons":exclusive_mass,"density_mass_identity_sample":float(overlap_mass+gap_mass+exclusive_mass),"interpretation":interpretation,"production_effect":"DIAGNOSTIC_ONLY_NO_BASIN_MUTATION"}
        try:
            root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir","."))); root.mkdir(parents=True,exist_ok=True); _atomic_write_json(root/"diatomic_ias_partition_volume_witness.json",result)
        except Exception: pass
        return result
    except Exception as exc:
        return {"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"ERROR","PASS":False,"authoritative":False,"exception":f"{type(exc).__name__}: {exc}"}


def _qtaim_commit_compact_recovery_transaction(
    baseline_basin, baseline_meta, recovered_by_atom, recovered_basins, problem_atoms, mol
):
    """Commit selected Problem-Atom replacements as a strict baseline->delta transaction.

    A subset recovery result is never authoritative by itself.  The baseline remains the
    complete molecular partition and only the target atoms are replaced.  The commit is
    rejected fail-closed if the baseline ledger is incomplete, recovered labels escape the
    target set, or the resulting basin loses non-target atomic contributions.
    """
    jobs=tuple(sorted(set(int(a) for a in problem_atoms)))
    if not jobs:
        return baseline_basin,dict(baseline_meta)
    natm=int(getattr(mol,"natm",-1))
    if natm<=0:
        raise RuntimeError("compact recovery transaction requires a positive molecular atom count")

    X0=np.asarray(baseline_basin.coords,float); W0=np.asarray(baseline_basin.weights,float); L0=np.asarray(baseline_basin.assigned,np.int32)
    if X0.ndim!=2 or X0.shape[1]!=3 or W0.ndim!=1 or L0.ndim!=1 or len(X0)!=len(W0) or len(X0)!=len(L0):
        raise RuntimeError("compact recovery transaction baseline BasinResult shape invariant failed")
    if not np.all(np.isfinite(X0)) or not np.all(np.isfinite(W0)):
        raise RuntimeError("compact recovery transaction baseline contains non-finite point/weight data")

    raw_base=(baseline_meta.get("electron_number_by_atom",{}) or {})
    base_by={str(a):float(raw_base[str(a)]) for a in range(natm) if str(a) in raw_base}
    missing=[a for a in range(natm) if str(a) not in base_by or not np.isfinite(base_by[str(a)])]
    if missing:
        raise RuntimeError(f"compact recovery transaction incomplete baseline atomic ledger: missing={missing}")

    if any(a<0 or a>=natm for a in jobs):
        raise RuntimeError(f"compact recovery transaction target atom out of range: jobs={jobs}")
    target_set=set(jobs)
    if not set(recovered_basins).issuperset(target_set):
        missing_b=sorted(target_set-set(recovered_basins))
        raise RuntimeError(f"compact recovery transaction missing recovered basin atoms: {missing_b}")
    if not set(str(k) for k in (recovered_by_atom or {})).issuperset(str(a) for a in jobs):
        raise RuntimeError(f"compact recovery transaction missing recovered electron values: jobs={jobs}")

    keep=np.ones(len(X0),bool)
    for a in jobs:
        keep &= (L0!=a)
    baseline_target_points=int(np.count_nonzero(~keep))
    baseline_non_target_counts={a:int(np.count_nonzero(L0==a)) for a in range(natm) if a not in target_set}
    xs=[X0[keep]]; ws=[W0[keep]]; ls=[L0[keep]]
    committed_by=dict(base_by)
    target_recovered_point_counts={}
    for a in jobs:
        b=recovered_basins.get(a)
        key=str(a)
        if b is None:
            raise RuntimeError(f"compact recovery transaction missing atom {a}")
        value=float((recovered_by_atom or {})[key])
        if not np.isfinite(value):
            raise RuntimeError(f"compact recovery transaction non-finite electron value for atom {a}")
        bx=np.asarray(b.coords,float); bw=np.asarray(b.weights,float); bl=np.asarray(b.assigned,np.int32)
        if bx.ndim!=2 or bx.shape[1]!=3 or bw.ndim!=1 or bl.ndim!=1 or len(bx)!=len(bw) or len(bx)!=len(bl):
            raise RuntimeError(f"compact recovery transaction recovered BasinResult shape invariant failed for atom {a}")
        if not np.all(np.isfinite(bx)) or not np.all(np.isfinite(bw)):
            raise RuntimeError(f"compact recovery transaction recovered atom {a} contains non-finite point/weight data")
        # A target basin may carry only its own target label.  Cross-target labels would
        # silently overwrite another atom's baseline and violate delta-only semantics.
        if len(bl) and np.any(bl!=a):
            unique=sorted(set(int(x) for x in bl.tolist()))
            raise RuntimeError(f"compact recovery transaction target label contamination: atom={a} labels={unique}")
        xs.append(bx); ws.append(bw); ls.append(bl)
        committed_by[key]=value
        target_recovered_point_counts[str(a)]=int(len(bx))

    merged_basin=BasinResult(
        np.concatenate(xs),np.concatenate(ws),np.concatenate(ls),
        np.asarray(baseline_basin.boundary_points,float),np.asarray(baseline_basin.boundary_pairs,np.int32),
        baseline_basin.unresolved_fraction,baseline_basin.min_step,baseline_basin.max_step,
        baseline_basin.mean_steps,baseline_basin.max_steps,baseline_basin.path_length_mean,
        baseline_basin.cell_count,baseline_basin.boundary_side_lo,baseline_basin.boundary_side_hi
    )
    # Non-target point populations are invariant under a compact recovery transaction.
    merged_labels=np.asarray(merged_basin.assigned,np.int32)
    for a,count0 in baseline_non_target_counts.items():
        count1=int(np.count_nonzero(merged_labels==a))
        if count1!=count0:
            raise RuntimeError(f"compact recovery transaction non-target atom point loss: atom={a} baseline={count0} merged={count1}")

    target=float(getattr(mol,"nelectron",np.nan)); merged_N=float(sum(committed_by.values()))
    if not np.isfinite(merged_N):
        raise RuntimeError("compact recovery transaction produced non-finite electron ledger")
    out_meta=dict(baseline_meta)
    out_meta["electron_number_by_atom"]=committed_by
    out_meta["electron_number"]=merged_N
    out_meta["electron_number_target"]=target
    out_meta["electron_number_error"]=abs(merged_N-target) if np.isfinite(target) else float("inf")
    ledger_err=abs(float(sum(committed_by.values()))-merged_N)
    if ledger_err>1e-12:
        raise RuntimeError(f"compact recovery transaction ledger invariant failed: {ledger_err:.3e}")

    # The molecular baseline point count can change because the target atom may use a
    # different angular rule.  What is invariant is delta accounting: all non-target
    # records survive and only baseline target records are replaced.
    out_meta["_qtaim_recovery_transaction_applied"]=True
    out_meta["_qtaim_recovery_transaction_atoms"]=list(jobs)
    out_meta["_qtaim_recovery_transaction_schema"]="qtaim-baseline-delta-target-merge-v2"
    out_meta["_qtaim_recovery_transaction_baseline_electron_number"]=float(baseline_meta.get("electron_number",np.nan))
    out_meta["_qtaim_recovery_transaction_committed_electron_number"]=merged_N
    out_meta["_qtaim_recovery_transaction_baseline_points"]=int(len(X0))
    out_meta["_qtaim_recovery_transaction_baseline_target_points"]=baseline_target_points
    out_meta["_qtaim_recovery_transaction_recovered_target_points"]=target_recovered_point_counts
    out_meta["_qtaim_recovery_transaction_merged_points"]=int(len(merged_basin.coords))
    out_meta["_qtaim_recovery_transaction_non_target_atoms_preserved"]=True
    out_meta["_qtaim_recovery_transaction_target_only"]=True
    return merged_basin,out_meta
