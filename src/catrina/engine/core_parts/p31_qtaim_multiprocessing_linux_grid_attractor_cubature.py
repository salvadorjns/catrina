# CATRINA engine, part p31_qtaim_multiprocessing_linux_grid_attractor_cubature: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | grid_attractor_cubature
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 41891-42232 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_ray_grid_independent_audit(field,mol,args,meshes):
    """Independent IAS/grid audit with stratified bulk + boundary-focused sampling."""
    if not bool(getattr(args,"qtaim_ray_independent_grid_audit",False)):
        return {"enabled":False,"reason":"disabled"}
    nprobe=max(32,int(getattr(args,"qtaim_ray_independent_audit_points",512)))

    coords,weights,_=_build_published_qtaim_grid(mol,args,level=getattr(args,"grid_level",6))
    coords=np.asarray(coords,float); weights=np.asarray(weights,float)
    if len(coords)<=nprobe: pts=coords.copy(); selected_idx=np.arange(len(coords),dtype=int)
    else:
        rng=np.random.default_rng(int(getattr(args,"qtaim_ray_independent_audit_seed",20260824)))
        trust=_compute_atomic_trust_radii(field,mol,args)
        frac_b=float(np.clip(getattr(args,"qtaim_ray_independent_audit_boundary_fraction",0.30),0.0,0.8)); nb=int(round(frac_b*nprobe)); rem=nprobe-nb
        bpts=[]
        for m in meshes:
            V=np.asarray(m.get("vertices",[]),float)
            if len(V): bpts.append(V)
        if bpts:
            B=np.vstack(bpts); tree=cKDTree(B); db,_=tree.query(coords,k=1)
            cand=np.argsort(db,kind='mergesort')[:min(nb,len(coords))]
        else:
            cand=np.empty(0,dtype=int)
        mask=np.ones(len(coords),bool); mask[cand]=False
        pool=np.flatnonzero(mask)
        if len(pool)>rem: rest=rng.choice(pool,size=rem,replace=False)
        else: rest=pool
        selected_idx=np.sort(np.unique(np.concatenate([cand,rest])))
        if len(selected_idx)<nprobe:
            extra=rng.choice(np.setdiff1d(np.arange(len(coords)),selected_idx,assume_unique=True),size=min(nprobe-len(selected_idx),len(coords)-len(selected_idx)),replace=False)
            selected_idx=np.sort(np.unique(np.concatenate([selected_idx,extra])))
        pts=coords[selected_idx]
    records=[]; mismatch=0; unclassified=0; primary_counts={}; status_counts={}
    trust=_compute_atomic_trust_radii(field,mol,args)
    for p in pts:
        ref,refmeta=_qtaim_ray_trace_label(field,p,mol,args)
        candidates=[]
        for A in range(mol.natm):
            O=np.asarray(mol.atom_coord(A),float); v=np.asarray(p)-O; r=float(np.linalg.norm(v))
            if r<=float(trust[A])+1e-10: candidates.append(A); continue
            if r<=0: continue
            d=v/r; tri=_qtaim_ias_triangle_inventory(meshes,A)
            if len(tri[0])==0: continue
            ts=_qtaim_ray_triangle_intersections(O,d,tri[0],tri[1],tri[2],parallel_tol=float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),dist_tol=_qtaim_ray_scale_tol(getattr(args,"qtaim_ray_intersection_tol",1e-8),getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),r))
            prev=float(trust[A]); inside=True
            for tt in ts:
                tt=float(tt)
                if inside and prev<=r<=tt: candidates.append(A)
                inside=not inside; prev=tt
            if inside and r>=prev: candidates.append(A)
        if len(candidates)==1:
            primary=int(candidates[0]); primary_counts[str(primary)]=primary_counts.get(str(primary),0)+1; ok=(ref==primary); mismatch+=int(not ok)
        else:
            primary=-1; unclassified+=1; ok=(ref<0)
        st=str(refmeta.get("status")); status_counts[st]=status_counts.get(st,0)+1
        records.append({"point":p.tolist(),"reference_atom":int(ref),"primary_atom":int(primary),"primary_candidates":[int(a) for a in candidates],"reference_status":st,"pass":bool(ok)})
    frac_un=float(unclassified/max(1,len(pts))); max_un=float(getattr(args,"qtaim_ray_independent_audit_max_unclassified",0.0))
    out={"schema":"qtaim-ias-ray-independent-grid-audit-v2","enabled":True,"points":int(len(pts)),
         "mismatches":int(mismatch),"unclassified":int(unclassified),"unclassified_fraction":float(frac_un),
         "max_mismatch":int(getattr(args,"qtaim_ray_independent_audit_max_mismatch",0)),"max_unclassified_fraction":max_un,
         "sample_indices":selected_idx.tolist(),"status_counts":status_counts,"primary_counts":primary_counts,
         "PASS":bool(mismatch<=int(getattr(args,"qtaim_ray_independent_audit_max_mismatch",0)) and frac_un<=max_un),"records":records,
         "sampling":"boundary-focused + deterministic-seeded uniform remainder","authority":"audit_only"}
    args._qtaim_ray_independent_audit=out
    write_json(Path(getattr(args,"artifacts_dir","."))/"ias_ray_independent_grid_audit.json",out)
    if args.strict and not out["PASS"]:
        fail(f"IAS-ray independent grid audit failed: mismatches={mismatch} unclassified_fraction={frac_un:.3f}")
    return out


def grid_attractor_cubature(field, mol, args, *, level: Optional[int] = None):
    """Reference QTAIM integration via published grid-based attractor assignment.

    The method deliberately avoids explicit zero-flux surface construction.
    It assigns quadrature points to attractors by steepest density ascent and
    performs the volume integration over the resulting point subsets.
    """
    coords, weights, grid_meta = _build_published_qtaim_grid(mol, args, level=level)
    prune_tol=float(getattr(args, "grid_density_prune_tol", 0.0))
    if prune_tol < 0.0 or not np.isfinite(prune_tol):
        fail(f"Invalid grid_density_prune_tol={prune_tol}")
    if prune_tol > 0.0:
        rho_probe=np.asarray(field.scalar_value(coords), float)
        negligible=(np.abs(rho_probe) < prune_tol) & np.isfinite(rho_probe)
        bound=float(np.sum(weights[negligible])*prune_tol)
        if bound > float(args.quad_property_tol):
            fail(f"grid_density_prune_tol={prune_tol:.3e} gives conservative integration bound {bound:.3e} > quad_property_tol={args.quad_property_tol:.3e}; reduce pruning tolerance")
        grid_meta["density_pruned_points"]=int(np.count_nonzero(negligible))
        grid_meta["density_pruned_weight_sum"]=float(np.sum(weights[negligible]))
        grid_meta["density_pruned_error_bound"]=bound
        grid_meta["density_prune_tol"]=prune_tol
        if np.any(negligible):
            coords=coords[~negligible]
            weights=weights[~negligible]
    else:
        grid_meta["density_pruned_points"]=0
        grid_meta["density_pruned_weight_sum"]=0.0
        grid_meta["density_pruned_error_bound"]=0.0
        grid_meta["density_prune_tol"]=0.0
    labels, steps, arcs, recovery = _classify_published_grid(field, mol, args, coords, weights)
    screening_meta=dict(getattr(args,"_qtaim_grid_screening_meta",{}))
    nuclei = mol.atom_coords()

    # Apply only fully certified assignments.  Any unresolved point is a hard
    # failure in strict mode; a CP/boundary point can be split only when its
    # local neighboring attractors are explicitly demonstrated.
    split_points = {}
    unresolved = []
    for item in recovery:
        idx = int(item["index"])
        status = item.get("status")
        if status == "MEASURE_ZERO" and item.get("fractions"):
            split_points[idx] = list(item["fractions"])
        elif labels[idx] < 0:
            unresolved.append(idx)

    # exhaustive partition accounting. Every point must belong to exactly
    # one bookkeeping state before the quadrature stage can proceed.
    smeta=getattr(args,"_qtaim_grid_screening_meta",{}) or {}
    part={"total_points":int(len(labels)),"certified_basin":int(np.count_nonzero(labels>=0)),
          "tail_certified":int(np.count_nonzero(labels==-3)),"special_or_measure_zero":int(np.count_nonzero(labels==-2)),
          "unresolved":int(np.count_nonzero(labels==-1)),"split_measure_zero_points":int(len(split_points))}
    part["reconciled_sum"]=int(part["certified_basin"]+part["tail_certified"]+part["special_or_measure_zero"]+part["unresolved"])
    part["identity_pass"]=bool(part["reconciled_sum"]==part["total_points"])
    part["tail_electron_error_bound"]=float(smeta.get("electron_number_error_bound",0.0))
    part["tail_moment_error_bound"]=float(smeta.get("moment_error_bound",0.0))
    args._qtaim_grid_partition_reconciliation=part
    write_json(Path(args.artifacts_dir)/"qtaim_grid_partition_reconciliation.json",part)
    if bool(getattr(args,"qtaim_trace_partition_reconciliation_strict",True)) and not part["identity_pass"]:
        fail(f"QTAIM grid partition accounting identity failed: {part}")

    if unresolved:
        _print_grid_debug(coords, weights=weights, labels=labels, steps=steps, arcs=arcs, recovery=recovery, grid_meta=grid_meta, args=args, stage="FINAL-FAIL")
        try:
            diag = {"level": int(grid_meta.get("level", -1)), "points": int(len(coords)), "unresolved": int(len(unresolved)), "resolved": int(len(coords)-len(unresolved)), "recovery_status_counts": dict(grid_meta.get("recovery_status_counts",{}) or {}), "recovery_attempted": int(grid_meta.get("recovery_attempted",0) or 0), "recovery_resolved": int(grid_meta.get("recovery_resolved",0) or 0), "recovery_seed_capture_validation": dict(grid_meta.get("seed_capture_validation",{}) or {}), "sample_unresolved": []}
            for rr in recovery:
                st=str(rr.get("status","UNKNOWN")); diag["recovery_status_counts"][st]=diag["recovery_status_counts"].get(st,0)+1
            nuclei=np.asarray(mol.atom_coords(), float)
            for j in unresolved[:20]:
                d=np.linalg.norm(nuclei-coords[j],axis=1)
                diag["sample_unresolved"].append({"index":int(j),"xyz":coords[j].tolist(),"nearest_atom":int(np.argmin(d)),"nearest_distance":float(np.min(d)),"steps":int(steps[j]),"arclength":float(arcs[j])})
            write_json(Path(args.artifacts_dir) / "grid_assignment_failure.json", diag)
        except Exception as exc:
            log(f"GRID-DEBUG failed to write grid_assignment_failure.json: {exc}", "WARN")
        fail(
            f"Published grid QTAIM attractor assignment left {len(unresolved)} "
            f"unresolved grid points at level {grid_meta['level']}"
        )

    out_xyz=[]; out_w=[]; out_lab=[]
    for i,(pt,wv,lv) in enumerate(zip(coords,weights,labels)):
        if lv >= 0:
            out_xyz.append(pt); out_w.append(wv); out_lab.append(int(lv))
        elif lv == -3:
            # Literature-style tail screening: omitted contribution is bounded and recorded.
            continue
        elif i in split_points:
            for a,frac in split_points[i]:
                out_xyz.append(pt); out_w.append(wv*float(frac)); out_lab.append(int(a))
        else:
            fail(f"Internal published-grid label failure at point {i}")

    out_xyz=np.asarray(out_xyz,float)
    out_w=np.asarray(out_w,float)
    out_lab=np.asarray(out_lab,np.int32)
    if len(out_xyz)==0 or np.any(out_lab<0):
        fail("Published grid QTAIM produced no valid basin-assigned quadrature points")
    if len(out_xyz) != int(np.count_nonzero(labels >= 0)) + int(sum(len(v) for v in split_points.values())):
        fail("Published grid QTAIM internal bookkeeping mismatch: output points do not match assigned/split points")

    # Boundary certification is intentionally capped: bisection launches a full gradient-path trace.
    boundary_pts=[]; boundary_pairs=[]; boundary_side_lo=[]; boundary_side_hi=[]
    reuse_boundary=bool(getattr(args,"_qtaim_convergence_mode",False) and getattr(args,"qtaim_convergence_reuse_boundary",True))
    if reuse_boundary:
        _c0=np.asarray(getattr(args,"_qtaim_cached_boundary_points",np.empty((0,3))),float)
        if not (_c0.ndim==2 and len(_c0)>=int(args.boundary_min_samples)):
            # nothing (or too little) stored by the production level: certify this level's boundary normally
            reuse_boundary=False
    if reuse_boundary:
        cached=np.asarray(getattr(args,"_qtaim_cached_boundary_points",np.empty((0,3))),float)
        cached_pairs=np.asarray(getattr(args,"_qtaim_cached_boundary_pairs",np.empty((0,2),np.int32)),np.int32)
        cached_lo=np.asarray(getattr(args,"_qtaim_cached_boundary_side_lo",np.empty((0,3))),float)
        cached_hi=np.asarray(getattr(args,"_qtaim_cached_boundary_side_hi",np.empty((0,3))),float)
        if cached.ndim==2 and cached.shape==(len(cached),3) and len(cached)>=int(args.boundary_min_samples):
            boundary_pts=[x for x in cached]
            boundary_pairs=[tuple(map(int,p)) for p in cached_pairs[:len(cached)]]
            if cached_lo.shape==(len(cached),3) and cached_hi.shape==(len(cached),3):
                boundary_side_lo=[x for x in cached_lo]
                boundary_side_hi=[x for x in cached_hi]
            log(f"QTAIM boundary certification reused from production checkpoint: samples={len(boundary_pts)}","CHECKPOINT")
    strategy=str(getattr(args,"qtaim_boundary_strategy","auto"))
    bcp_available=bool(any(str(c.cp_type)=="BCP" and c.atoms is not None for c in (getattr(args,"_qtaim_cps_cache",[]) or [])))
    bcp_growth_mode=(strategy in {"auto","bcp_growth"} and bcp_available)
    candidates=[]
    if not reuse_boundary and not bcp_growth_mode:
        tree=cKDTree(coords); nn=min(8,max(2,len(coords)-1)); _,idxs=tree.query(coords,k=nn+1)
        seen=set()
        for i in range(len(coords)):
            li=int(labels[i])
            if li<0: continue
            for jj in range(1,nn+1):
                j=int(idxs[i,jj]); lj=int(labels[j])
                if lj<0 or lj==li: continue
                key=(min(i,j),max(i,j))
                if key not in seen: seen.add(key); candidates.append((i,j,li,lj))
                break
    if bcp_growth_mode and not reuse_boundary:
        # Explicit IAS is seeded from BCP gradient growth; expensive arbitrary grid-edge bisection is not repeated.
        # The BCP growth itself is independently checked by the adaptive IAS surface/zero-flux gates.
        cps=getattr(args,"_qtaim_cps_cache",[]) or []
        _,seed_pts,seed_pairs,seed_lo,seed_hi=_build_bcp_seeded_ias_meshes(field,mol,cps,args)
        if len(seed_pts):
            boundary_pts=[x for x in seed_pts]; boundary_pairs=[tuple(map(int,p)) for p in seed_pairs]; boundary_side_lo=[x for x in seed_lo]; boundary_side_hi=[x for x in seed_hi]
        log(f"QTAIM boundary certification: BCP-growth seed surface samples={len(boundary_pts)}; arbitrary grid-edge bisection skipped","QTAIM")
        candidates=[]
    elif reuse_boundary:
        candidates=[]
        log(f"QTAIM boundary certification skipped at convergence level; reused_samples={len(boundary_pts)}","CHECKPOINT")
    else:
        fast_cap=max(int(args.boundary_min_samples),int(getattr(args,"qtaim_boundary_fast_cap",24)))
        full_cap=max(fast_cap,int(getattr(args,"qtaim_boundary_fallback_cap",128)),int(args.qtaim_boundary_bisections))
        cap=full_cap if strategy=="full" else fast_cap
        if len(candidates)>cap: candidates=[candidates[k] for k in np.linspace(0,len(candidates)-1,cap,dtype=int)]
        log(f"QTAIM boundary certification: strategy={strategy} candidates={len(candidates)} cap={cap} required={args.boundary_min_samples}","PARALLEL")
    t_boundary=time.perf_counter()
    bw=0 if reuse_boundary else max(1,_qtaim_auto_workers(args,len(candidates),stage="boundary"))
    if bw>1 and candidates and _qtaim_pool_allowed():
        done=0; last=t_boundary
        payloads=[(k,coords[i],coords[j],li,lj) for k,(i,j,li,lj) in enumerate(candidates)]
        with _QTAIMPoolGuard(field,nuclei,args,bw,"boundary") as pool:
            for result in pool.imap_unordered(_qtaim_worker_boundary,payloads,max(1,int(getattr(args,"qtaim_parallel_chunksize",1)))):
                if not (isinstance(result, tuple) and len(result)==2):
                    fail(f"QTAIM boundary worker contract violation: expected (index, point), got {type(result).__name__}")
                k,bp=result
                i,j,li,lj=candidates[k]
                if bp is not None:
                    # The worker returns only the certified boundary point.  The
                    # original bracketing endpoints are carried by `candidates`
                    # and must be reconstructed here from (i, j, li, lj).
                    # The previous adaptive-IAS implementation accidentally used
                    # stale local variables `a`/`b`, which are not defined in this
                    # parallel branch and caused an UnboundLocalError before the
                    # IAS mesh could be constructed.
                    xa=np.asarray(coords[i],float)
                    xb=np.asarray(coords[j],float)
                    plo,phi=(xa,xb) if int(li)<=int(lj) else (xb,xa)
                    boundary_pts.append(np.asarray(bp,float))
                    boundary_pairs.append((min(li,lj),max(li,lj)))
                    boundary_side_lo.append(plo)
                    boundary_side_hi.append(phi)
                done+=1; now=time.perf_counter()
                if now-last>=args.qtaim_progress_seconds or done==len(candidates):
                    log(f"QTAIM boundary progress: {done}/{len(candidates)} ({100*done/len(candidates):.1f}%) elapsed={now-t_boundary:.1f}s","PARALLEL"); last=now
    else:
        for i,j,li,lj in candidates:
            bp=boundary_bisect(field,coords[i],coords[j],li,lj,nuclei,args)
            if bp is not None:
                plo,phi=(np.asarray(coords[i],float),np.asarray(coords[j],float)) if int(li)<=int(lj) else (np.asarray(coords[j],float),np.asarray(coords[i],float))
                boundary_pts.append(bp); boundary_pairs.append((min(li,lj),max(li,lj))); boundary_side_lo.append(plo); boundary_side_hi.append(phi)
            if len(boundary_pts)>=int(args.boundary_min_samples) and strategy in {"auto","fast"}:
                log(f"QTAIM boundary fast-stop: certified_samples={len(boundary_pts)} required={args.boundary_min_samples}","QTAIM")
                break
    if (not reuse_boundary) and strategy=="auto" and len(boundary_pts)<int(args.boundary_min_samples):
        # Auto fallback: double the search budget only for genuinely problematic surfaces.
        allcap=max(full_cap,cap*2)
        extra=[]; seen2=set()
        for ii in range(len(coords)):
            li=int(labels[ii])
            if li<0: continue
            for jj in range(1,nn+1):
                jjidx=int(idxs[ii,jj]); lj=int(labels[jjidx])
                if lj<0 or lj==li: continue
                key=(ii,jjidx,li,lj)
                if key in seen2: continue
                seen2.add(key); extra.append((ii,jjidx,li,lj))
                if len(extra)>=allcap: break
            if len(extra)>=allcap: break
        log(f"QTAIM boundary Auto fallback: retry_candidates={len(extra)}","QTAIM")
        for i,j,li,lj in extra:
            bp=boundary_bisect(field,coords[i],coords[j],li,lj,nuclei,args)
            if bp is not None:
                plo,phi=(np.asarray(coords[i],float),np.asarray(coords[j],float)) if int(li)<=int(lj) else (np.asarray(coords[j],float),np.asarray(coords[i],float))
                boundary_pts.append(bp); boundary_pairs.append((min(li,lj),max(li,lj))); boundary_side_lo.append(plo); boundary_side_hi.append(phi)
            if len(boundary_pts)>=int(args.boundary_min_samples): break
    if reuse_boundary:
        log(f"QTAIM boundary certification done in {time.perf_counter()-t_boundary:.2f}s; samples={len(boundary_pts)} (checkpoint-reused; scheduler skipped)","QTAIM")
    else:
        log(f"QTAIM boundary certification done in {time.perf_counter()-t_boundary:.2f}s; samples={len(boundary_pts)}","QTAIM")
    # Deduplicate boundary points spatially.
    if boundary_pts:
        bpa=np.asarray(boundary_pts,float)
        keep=[]
        seen=cKDTree(bpa)
        taken=np.zeros(len(bpa),bool)
        for i in range(len(bpa)):
            if taken[i]: continue
            ids=seen.query_ball_point(bpa[i], r=max(args.boundary_bisect_tol*10,1e-6))
            taken[ids]=True
            keep.append(i)
        bpa=bpa[keep]
        pairs=np.asarray([boundary_pairs[i] for i in keep],np.int32)
        blo=np.asarray([boundary_side_lo[i] for i in keep],float) if boundary_side_lo else np.empty((0,3),float)
        bhi=np.asarray([boundary_side_hi[i] for i in keep],float) if boundary_side_hi else np.empty((0,3),float)
    else:
        bpa=np.empty((0,3)); pairs=np.empty((0,2),np.int32); blo=np.empty((0,3),float); bhi=np.empty((0,3),float)

    if args.strict and mol.natm>1 and len(bpa)<args.boundary_min_samples and not bcp_growth_mode:
        fail(f"Published grid QTAIM produced only {len(bpa)} boundary samples (required {args.boundary_min_samples})")
    if args.strict and bcp_growth_mode and len(bpa)==0:
        fail("BCP-growth IAS initialization produced no boundary seed samples")

    basin=BasinResult(
        out_xyz,out_w,out_lab,bpa,pairs,0.0,
        min(float(args.grid_rk_step),float(np.min(out_w)) if len(out_w) else float(args.grid_rk_step)),
        float(args.grid_rk_step),
        float(np.mean(steps)) if len(steps) else 0.0,
        int(np.max(steps,initial=0)),
        float(np.mean(arcs)) if len(arcs) else 0.0,
        int(grid_meta["points"]),
        blo,bhi,
    )
    meta={
        "backend":"published_grid_attractor_assignment",
        "method_reference":"Rodriguez et al., Chem. Phys. Lett. 472 (2009) 149-152",
        "grid":grid_meta,
        "block_size":int(args.grid_block_size),
        "rk_order":2,
        "rk_step":float(args.grid_rk_step),
        "trust_radius":float(args.grid_trust_radius),
        "assigned_points":int(len(coords)-len(unresolved)),
        "unresolved_points":int(len(unresolved)),
        "recovery_points":int(len(recovery)),
        "boundary_samples":int(len(bpa)),
        "weight_sum":float(np.sum(out_w)),
        "integration":"point-subset volume quadrature after hybrid cellular/off-grid attractor assignment",
        "literature_acceleration": {"rodriguez_cellular": True, "trust_spheres": True, "chevreau_boundary_layer": True},
        "screening": screening_meta,
        "grid_gradient_runtime":dict(getattr(args,"_qtaim_grid_gradient_runtime",{}) or {}),
    }
    meta["grid_gradient_wall_seconds"]=float(meta.get("grid_gradient_runtime",{}).get("wall_seconds",0.0))
    return basin, meta
