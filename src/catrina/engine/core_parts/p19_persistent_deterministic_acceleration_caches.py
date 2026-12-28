# CATRINA engine, part p19_persistent_deterministic_acceleration_caches: Persistent deterministic acceleration caches
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 15083-16830 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Persistent deterministic acceleration caches
# -----------------------------------------------------------------------------
QTAIM_CELLULAR_SEED_CACHE_SCHEMA = "qtaim-cellular-seed-cache-v2"
QTAIM_RAY_GEOMETRY_CACHE_SCHEMA = "qtaim-ray-geometry-cache-v5-rcp-seam-snap"
QTAIM_RAY_ENDPOINT_CACHE_SCHEMA = "qtaim-ray-endpoint-cache-v5-local-forensics"
QTAIM_RAY_ENDPOINT_CLASSIFICATION_REVISION = "qtaim-ray-endpoint-classification-v2-cellular-dcomp-targeted-rk45"
QTAIM_RAY_FORENSIC_SCHEMA = "qtaim-ray-crossing-forensics-v1"
QTAIM_IAS_TRIAL_CACHE_SCHEMA = "qtaim-ias-trial-cache-v6-path-domain-policy-local-tail"
QTAIM_IAS_METRICS_CACHE_SCHEMA = "qtaim-ias-metrics-cache-v1"
QTAIM_IAS_RELAX_CACHE_SCHEMA = "qtaim-ias-relax-cache-v1"


def _qtaim_persistent_cache_root(args, state_dir=None):
    """Stable content-addressed cache root across non-scientific source revisions."""
    if not bool(getattr(args, "qtaim_persistent_stage_cache", True)):
        return None
    current=Path(state_dir or getattr(args, "_qtaim_state_dir", getattr(args, "artifacts_dir", "."))).resolve()
    # State directories are versioned artifacts; move persistent cache one level up
    # so iterative code revisions do not erase deterministic QTAIM work.
    parent=current.parent if current.name.startswith("qtaim_") else current
    inp=Path(getattr(args,"input","qtaim")).expanduser()
    stem=re.sub(r"[^A-Za-z0-9_.-]+","_",inp.stem or "qtaim")
    root=parent/f".{stem}_qtaim_cache"
    root.mkdir(parents=True,exist_ok=True)
    return root


def _qtaim_cache_hash(payload):
    """SHA-256 of the canonical JSON of a cache-identity payload."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _qtaim_cache_array_hash(arr):
    """SHA-256 of an array's dtype, shape and bytes (cache identity)."""
    a=np.ascontiguousarray(np.asarray(arr))
    h=hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(repr(tuple(a.shape)).encode())
    h.update(a.view(np.uint8).tobytes())
    return h.hexdigest()


_QTAIM_MESH_FP_MEMO=OrderedDict()


def _qtaim_mesh_collection_fingerprint(meshes):
    """SHA-256 of the IAS mesh family (pairs, vertices, triangles).

    memoized per array identity + content checksum (sum and weighted sum of
    every array), so a mesh mutated in place is re-hashed; the digest is unchanged."""
    try:
        sig=[]
        for m in meshes:
            ent=[repr(tuple(map(int,m.get("pair",(-1,-1)))))]
            for key in ("vertices","triangles"):
                a=np.asarray(m.get(key,[]))
                af=a.reshape(-1).astype(np.float64,copy=False) if a.size else np.zeros(0)
                w=(np.arange(af.size,dtype=np.float64)%1021.0)+1.0
                ent.append((id(m.get(key)),str(a.dtype),tuple(a.shape),
                            float(af.sum()) if af.size else 0.0,float(af@w) if af.size else 0.0))
            sig.append(tuple(ent))
        memo_key=tuple(sig)
        hit=_QTAIM_MESH_FP_MEMO.get(memo_key)
        if hit is not None:
            return hit
    except Exception:
        memo_key=None
    digest=_qtaim_mesh_collection_fingerprint_uncached(meshes)
    if memo_key is not None:
        _QTAIM_MESH_FP_MEMO[memo_key]=digest
        while len(_QTAIM_MESH_FP_MEMO)>32:
            _QTAIM_MESH_FP_MEMO.popitem(last=False)
    return digest


def _qtaim_mesh_collection_fingerprint_uncached(meshes):
    """SHA-256 fingerprint of a list of IAS meshes (pairs, vertices, triangles)."""
    h=hashlib.sha256()
    for m in meshes:
        pair=tuple(map(int,m.get("pair",(-1,-1))))
        h.update(repr(pair).encode())
        for key in ("vertices","triangles"):
            a=np.ascontiguousarray(np.asarray(m.get(key,[])))
            h.update(key.encode())
            h.update(str(a.dtype).encode())
            h.update(repr(tuple(a.shape)).encode())
            h.update(a.view(np.uint8).tobytes())
    return h.hexdigest()


def _qtaim_cache_record(args, event, **extra):
    """Count a persistent-cache event (hit/miss/write/invalid) on the namespace."""
    st=getattr(args,"_qtaim_stage_cache_stats",None)
    if not isinstance(st,dict):
        st={"hits":0,"misses":0,"writes":0,"invalid":0,"events":[]}
        args._qtaim_stage_cache_stats=st
    if event=="hit": st["hits"]+=1
    elif event=="miss": st["misses"]+=1
    elif event=="write": st["writes"]+=1
    elif event=="invalid": st["invalid"]+=1
    if len(st["events"])<128:
        st["events"].append(dict(event=event,**extra))


def _qtaim_cache_file_ok(path, max_mb):
    """True if a cache file exists and is not larger than ``max_mb``."""
    try:
        return Path(path).exists() and Path(path).stat().st_size <= int(float(max_mb)*1024*1024)
    except Exception:
        return False


def _qtaim_save_json_cache(path, payload, args):
    """Atomically write a JSON cache record; failures only produce a warning."""
    try:
        _atomic_write_json(Path(path), payload)
        _qtaim_cache_record(args,"write",path=str(path))
        return True
    except Exception as exc:
        log(f"QTAIM persistent cache write failed: {type(exc).__name__}: {exc}","WARN")
        return False


def _qtaim_save_npz_cache(path, args, **arrays):
    """Atomically write a compressed NPZ cache (respecting the size limit)."""
    try:
        if not bool(getattr(args,"qtaim_persistent_stage_cache",True)):
            return False
        _atomic_savez_compressed(Path(path), **arrays)
        if not _qtaim_cache_file_ok(path,float(getattr(args,"qtaim_stage_cache_max_mb",512.0))):
            try: Path(path).unlink(missing_ok=True)
            except Exception: pass
            log(f"QTAIM persistent cache skipped (size limit): {path}","WARN")
            return False
        _qtaim_cache_record(args,"write",path=str(path))
        return True
    except Exception as exc:
        log(f"QTAIM persistent NPZ cache write failed: {type(exc).__name__}: {exc}","WARN")
        return False


def _qtaim_load_npz_cache(path, meta_path, expected_schema, expected_key, args):
    """Load an NPZ cache after checking its schema, key and SHA-256; None on any mismatch."""
    try:
        if not Path(path).exists() or not Path(meta_path).exists():
            _qtaim_cache_record(args,"miss",path=str(path)); return None,None
        meta=json.loads(Path(meta_path).read_text(encoding="utf-8"))
        if meta.get("schema")!=expected_schema or meta.get("cache_key")!=expected_key:
            _qtaim_cache_record(args,"invalid",path=str(path),reason="schema_or_key")
            return None,None
        if meta.get("file",{}).get("sha256") and meta["file"]["sha256"]!=sha256_file(Path(path)):
            _qtaim_cache_record(args,"invalid",path=str(path),reason="sha256")
            return None,None
        with np.load(path,allow_pickle=False) as z:
            data={k:np.asarray(z[k]) for k in z.files}
        _qtaim_cache_record(args,"hit",path=str(path))
        return data,meta
    except Exception as exc:
        _qtaim_cache_record(args,"invalid",path=str(path),reason=f"{type(exc).__name__}:{exc}")
        return None,None


def _qtaim_ray_cellular_seed_build_allowed(args):
    """Single fail-closed authority for global cellular seed construction.

    The private runtime flag is the lifecycle authority when present. The public
    configuration is accepted only as a compatibility fallback and defaults OFF.
    This prevents a cloned/recovery namespace from silently changing a production
    no-build decision back to the historical default.
    """
    private=getattr(args,"_qtaim_ray_cellular_allow_seed_build",None)
    if private is not None:
        return bool(private)
    return bool(getattr(args,"qtaim_ray_cellular_allow_seed_build",False))


def _qtaim_build_ray_cellular_seed_cache(field, mol, args):
    """Build a coarse, published-style cellular/off-grid seed cache for ray endpoints.

    This is an accelerator only.  Seeds begin with certified nuclear trust-sphere
    assignments and are expanded by conservative density-ordered higher-neighbor
    propagation (Silvi/TopMod/Rodriguez/Chevreau style).  A bounded off-grid RK2/Dcomp
    wave may add further seeds.  The resulting cache never replaces the authoritative
    IAS basin; ambiguous endpoints fall through to the batched RK45 oracle.
    """
    if not bool(getattr(args, "qtaim_ray_cellular_seed_enabled", True)):
        return {"enabled": False, "reason": "disabled"}

    cache = getattr(args, "_qtaim_ray_cellular_seed_cache", None)
    # Disabled/miss sentinels carry state_hash=None; they must never shadow a later
    # explicit recovery request that is allowed to build the same validated cache.
    cache_state_hash = cache.get("state_hash") if isinstance(cache,dict) else None
    expected_state_hash = getattr(args, "_qtaim_ray_cellular_seed_state_hash", None)
    if (
        isinstance(cache, dict)
        and bool(cache.get("enabled",False))
        and cache_state_hash
        and cache_state_hash == expected_state_hash
        and len(cache.get("coords",[]))>0
    ):
        return cache

    level = max(0, min(9, int(getattr(args, "qtaim_ray_cellular_seed_grid_level", 2))))
    started = time.perf_counter()
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    cache_root=_qtaim_persistent_cache_root(args)
    seed_cfg={
        "schema":QTAIM_CELLULAR_SEED_CACHE_SCHEMA,"state_fp":state_fp,"grid_level":int(level),
        "seed_max_rounds":int(getattr(args,"qtaim_ray_cellular_seed_max_rounds",4)),
        "seed_min_consensus":int(getattr(args,"qtaim_ray_cellular_seed_min_consensus",3)),
        "seed_distance_factor":float(getattr(args,"qtaim_ray_cellular_seed_distance_factor",2.5)),
        "seed_radius":float(getattr(args,"qtaim_ray_cellular_seed_radius",0.75)),
        "capture_dcomp":float(getattr(args,"qtaim_ray_cellular_capture_dcomp_bohr",0.40)),
        "capture_step":float(getattr(args,"qtaim_ray_cellular_capture_step",0.10)),
        "capture_max_steps":int(getattr(args,"qtaim_ray_cellular_capture_max_steps",16)),
        "neighbor_count":int(getattr(args,"qtaim_neighbor_count",18)),
        # Revision tag of the discrete-gradient seed algorithm (part of the cache key).
        "algorithm_revision":"115.0.14-discrete-gradient-field-binding-v1",
    }
    seed_key=_qtaim_cache_hash(seed_cfg)
    seed_data_path=seed_meta_path=None
    if cache_root is not None and bool(getattr(args,"qtaim_seed_cache_persist",True)):
        seed_dir=cache_root/"cellular_seed"; seed_dir.mkdir(parents=True,exist_ok=True)
        seed_data_path=seed_dir/f"seed_{seed_key[:20]}.npz"; seed_meta_path=seed_dir/f"seed_{seed_key[:20]}.json"
        data,meta=_qtaim_load_npz_cache(seed_data_path,seed_meta_path,QTAIM_CELLULAR_SEED_CACHE_SCHEMA,seed_key,args)
        if data is not None:
            sc=np.asarray(data["coords"],float); sl=np.asarray(data["labels"],np.int32); sr=np.asarray(data["rho"],float)
            if len(sc)==len(sl)==len(sr) and len(sc):
                state_hash=str(meta.get("seed_state_hash"))
                out={"enabled":True,"grid_level":int(level),"grid_points":int(meta.get("grid_points",len(sc))),
                     "seed_points":int(len(sc)),"seed_fraction":float(len(sc)/max(1,int(meta.get("grid_points",len(sc))))),
                     "cellular_propagated":int(meta.get("cellular_propagated",0)),"offgrid_dcomp_added":int(meta.get("offgrid_dcomp_added",0)),
                     "offgrid_rounds":int(meta.get("offgrid_rounds",0)),"state_hash":state_hash,"wall_seconds":0.0,
                     "method":str(meta.get("method","persistent_seed_cache")),"grid_meta":dict(meta.get("grid_meta",{})),
                     "coords":sc,"labels":sl,"rho":sr,"tree":cKDTree(sc),
                     "validation":dict(meta.get("validation",{})),"cache_hit":True,"cache_path":str(seed_data_path)}
                args._qtaim_ray_cellular_seed_cache=out; args._qtaim_ray_cellular_seed_state_hash=state_hash
                log(f"QTAIM cellular seed cache HIT: level={level} seeds={len(sc)} path={seed_data_path}","CACHE")
                return out

    # BOUNDED legacy read-through: search a small, deterministic history window.
    # Earlier revisions scanned every qtaim_v* artifact directory and could spend
    # noticeable startup time opening/hashing many stale caches. The opposite extreme
    # (newest directory only) can miss a valid seed cache when the newest revision
    # intentionally did not build one. Search only the newest bounded set, inspect
    # metadata first, and hash/read the NPZ only after a compatible JSON is found.
    try:
        base_dir=Path(getattr(args,"artifacts_dir",".")).resolve().parent
        _stem=glob.escape(Path(getattr(args,'input','qtaim')).stem)
        legacy_dirs=sorted(
            list(base_dir.glob(f"{_stem}_qtaim_v*_artifacts"))+list(base_dir.glob(f"{_stem}_catrina_v*_artifacts")),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        legacy_dir_cap=max(1,min(8,int(getattr(args,"qtaim_seed_cache_legacy_dir_cap",8))))
        wanted={k:v for k,v in seed_cfg.items() if k!="schema"}
        for lr in legacy_dirs[:legacy_dir_cap]:
            ldir=lr/"qtaim_x2c_projected_dhf"/"tmp_cache"/"cellular_seed"
            candidates=[]
            if ldir.exists():
                for mpth in ldir.glob("seed_*.json"):
                    try:
                        lm=json.loads(mpth.read_text(encoding="utf-8"))
                        got={k:v for k,v in lm.items() if k in wanted}
                        if got==wanted:
                            candidates.append((mpth.stat().st_mtime,mpth))
                    except Exception:
                        continue
            for _,mpth in sorted(candidates,reverse=True)[:1]:
                try:
                    lm=json.loads(mpth.read_text(encoding="utf-8"))
                    lnpz=mpth.with_suffix(".npz")
                    data,meta=_qtaim_load_npz_cache(
                        lnpz,mpth,QTAIM_CELLULAR_SEED_CACHE_SCHEMA,lm.get("cache_key",""),args
                    )
                    if data is None: continue
                    sc=np.asarray(data["coords"],float); sl=np.asarray(data["labels"],np.int32); sr=np.asarray(data["rho"],float)
                    if len(sc)!=len(sl) or len(sc)!=len(sr) or not len(sc): continue
                    state_hash=str(lm.get("seed_state_hash",""))
                    out={"enabled":True,"grid_level":int(level),"grid_points":int(lm.get("grid_points",len(sc))),
                         "seed_points":int(len(sc)),"seed_fraction":float(len(sc)/max(1,int(lm.get("grid_points",len(sc))))),
                         "cellular_propagated":int(lm.get("cellular_propagated",0)),"offgrid_dcomp_added":int(lm.get("offgrid_dcomp_added",0)),
                         "offgrid_rounds":int(lm.get("offgrid_rounds",0)),"state_hash":state_hash,"wall_seconds":0.0,
                         "method":str(lm.get("method","legacy_persistent_seed_cache")),"grid_meta":dict(lm.get("grid_meta",{})),
                         "coords":sc,"labels":sl,"rho":sr,"tree":cKDTree(sc),
                         "validation":dict(lm.get("validation",{})),"cache_hit":True,"cache_migrated":True,
                         "cache_path":str(lnpz)}
                    args._qtaim_ray_cellular_seed_cache=out; args._qtaim_ray_cellular_seed_state_hash=state_hash
                    log(f"QTAIM cellular seed cache LEGACY-HIT: dir={lr.name} level={level} seeds={len(sc)} path={lnpz}","CACHE")
                    return out
                except Exception as exc:
                    log(f"QTAIM cellular legacy cache candidate rejected: {type(exc).__name__}: {exc}","INFO")
    except Exception as exc:
        log(f"QTAIM cellular legacy cache scan skipped: {type(exc).__name__}: {exc}","INFO")

    # Cost firewall: after all exact persistent and deterministic legacy cache
    # read-through attempts above have missed, a caller that explicitly forbids
    # seed construction must stop here.  This preserves the existing fast
    # cellular/Dcomp accelerator without allowing a local challenge to materialize
    # the full ~155k-point 3-D seed grid.
    if not _qtaim_ray_cellular_seed_build_allowed(args):
        meta={"enabled":False,"reason":"persistent_cache_miss_build_disabled",
              "grid_build_skipped":True,"cache_readthrough_attempted":True}
        args._qtaim_ray_cellular_seed_cache=meta
        args._qtaim_ray_cellular_seed_state_hash=None
        log("QTAIM cellular seed builder: cache miss with seed build disabled; no global grid constructed","INFO")
        return meta

    local = args.as_namespace(include_runtime=True) if isinstance(args, QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    local._qtaim_current_grid_level = level
    log(f"QTAIM cellular seed builder: materializing level={level} grid", "PROGRESS")
    try:
        coords, weights, grid_meta = _build_published_qtaim_grid(mol, local, level=level)
    except Exception as exc:
        meta={"enabled": False, "reason": f"grid_build_failed:{type(exc).__name__}:{exc}"}
        args._qtaim_ray_cellular_seed_cache=meta
        return meta

    coords=np.asarray(coords,float)
    if len(coords)==0:
        meta={"enabled":False,"reason":"empty_seed_grid"}
        args._qtaim_ray_cellular_seed_cache=meta
        return meta

    # Keep the seed grid independent of basin integration weights; only coordinates,
    # density and labels are needed for capture.
    log(f"QTAIM cellular seed builder: grid ready points={len(coords)}; evaluating rho/gradient", "PROGRESS")
    try:
        rho,grad,_pre_meta=_qtaim_parallel_grid_gradient_prepass(field,coords,local)
        rho=np.asarray(rho,float).ravel()
        grad=np.asarray(grad,float)
    except Exception as exc:
        meta={"enabled":False,"reason":f"gradient_prepass_failed:{type(exc).__name__}:{exc}"}
        args._qtaim_ray_cellular_seed_cache=meta
        return meta

    nuclei=np.asarray(mol.atom_coords(),float)
    labels=np.full(len(coords),-1,np.int32)
    trust=_compute_atomic_trust_radii(field,mol,local)
    dmat=np.linalg.norm(coords[:,None,:]-nuclei[None,:,:],axis=2)
    inside=dmat <= np.asarray(trust)[None,:]
    uniq=(np.sum(inside,axis=1)==1)
    if np.any(uniq):
        labels[uniq]=np.argmax(inside[uniq],axis=1).astype(np.int32)

    tree=cKDTree(coords)
    k=max(6,min(int(getattr(local,"qtaim_neighbor_count",18)),max(2,len(coords))))
    try:
        kd_dist,kd_idx=tree.query(coords,k=k,workers=1)
    except TypeError:
        kd_dist,kd_idx=tree.query(coords,k=k)
    kd_dist=np.asarray(kd_dist,float); kd_idx=np.asarray(kd_idx,np.int64)

    # First pass: density-ordered cellular propagation on the same graph machinery
    # already used by the independent published-grid backend.
    log(f"QTAIM cellular seed builder: entering Silvi density-ordered propagation points={len(coords)}", "PROGRESS")
    prop_total=0
    for rnd in range(max(1,int(getattr(args,"qtaim_ray_cellular_seed_max_rounds",4)))):
        before=int(np.count_nonzero(labels>=0))
        local.qtaim_graph_rescue_min_higher=int(getattr(args,"qtaim_ray_cellular_seed_min_consensus",3))
        local.qtaim_graph_rescue_density_eps=float(getattr(args,"qtaim_graph_rescue_density_eps",1e-14))
        local.qtaim_neighbor_distance_factor=float(getattr(args,"qtaim_ray_cellular_seed_distance_factor",2.5))
        local.qtaim_cellular_max_rounds=1
        stats=_qtaim_silvi_density_ordered_propagation(coords,rho,labels,kd_idx,kd_dist,local)
        after=int(np.count_nonzero(labels>=0))
        prop_total += max(0,after-before)
        if after==before:
            break

        # Refresh the seed index after every accepted cellular wave.  This is the
        # published "resolved region grows, later paths terminate at assigned seeds"
        # acceleration rather than a one-shot nearest-neighbor classifier.
        seed_idx=np.flatnonzero(labels>=0)
        if len(seed_idx):
            try:
                tree=cKDTree(coords[seed_idx])
            except Exception:
                tree=None
        if tree is None:
            break

    # CRITICAL FAST-PATH POLICY: do NOT trace every unresolved coarse-grid node here.
    # The published architecture first grows the resolved cellular region and uses
    # discrete-ascent path memoization to compress monotone trajectories. The remaining
    # nodes are boundary candidates, not a reason to launch a global continuous Dcomp wave.
    # Endpoint-specific Dcomp evidence remains available later through the compact open-ray
    # challenge. This keeps seed-cache construction proportional to the cheap graph layers.
    wave_rounds=0
    offgrid_added=0
    log(
        f"QTAIM cellular seed builder: pre-recovery stop; unresolved_grid={int(np.count_nonzero(labels<0))} "
        f"resolved_seeds={int(np.count_nonzero(labels>=0))} global_Dcomp_sweep=DISABLED",
        "INFO",
    )

    # The seed builder deliberately stops before any global continuous trace.
    # The module-level discrete-ascent memoizer is invoked below to compress
    # monotone KNN paths before unresolved nodes are left as boundary candidates.
    log(
        f"QTAIM cellular seed builder: cellular propagation accepted={int(prop_total)} "
        f"remaining={int(np.count_nonzero(labels<0))}; no global unresolved trace",
        "PROGRESS",
    )

    log("QTAIM cellular seed builder: finishing cheap seed layers", "PROGRESS")
    # reuse the existing published discrete-ascent resolver before
    # any continuous recovery. This is the same monotone KNN/path-compression
    # machinery already used by _classify_published_grid.
    discrete_stats={"enabled":False,"accepted":0,
                    "unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3))),
                    "reason":"DISABLED"}
    if bool(getattr(args,"qtaim_discrete_ascent_seed_cache",True)):
        try:
            # The discrete-ascent resolver receives the local namespace, not the
            # outer stage namespace. Bind the active physical field and nuclei to
            # that same object so its gradient gate/validation sees the exact field
            # used to build the seed cache.
            local._qtaim_graph_validation_field=field
            local._debug_nuclei=np.asarray(mol.atom_coords(),float)
            discrete_stats=_qtaim_discrete_ascent_seed_cache(
                coords,rho,labels,kd_idx,kd_dist,local,stage="ray_seed_pre_recovery"
            )
            log(
                f"QTAIM cellular seed builder: discrete-ascent accepted={discrete_stats.get('accepted',0)} "
                f"remaining={discrete_stats.get('unresolved_after',0)} "
                f"validation_mismatches={discrete_stats.get('validation',{}).get('mismatches',0)}",
                "INFO" if discrete_stats.get('validation',{}).get('mismatches',0)==0 else "WARN"
            )
        except Exception as exc:
            discrete_stats={"enabled":False,"accepted":0,
                            "unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3))),
                            "reason":f"EXCEPTION:{type(exc).__name__}:{exc}"}
            log(f"QTAIM cellular seed builder: discrete-ascent unavailable; preserving conservative seed set: {type(exc).__name__}: {exc}","WARN")

    seed_idx=np.flatnonzero(labels>=0)
    if not len(seed_idx):
        meta={"enabled":False,"reason":"no_certified_seed_points"}
        args._qtaim_ray_cellular_seed_cache=meta
        return meta

    sc=np.ascontiguousarray(coords[seed_idx],dtype=np.float64)
    sl=np.ascontiguousarray(labels[seed_idx],dtype=np.int32)
    sr=np.ascontiguousarray(rho[seed_idx],dtype=np.float64)
    state_hash=hashlib.sha256(
        np.ascontiguousarray(sc).view(np.uint8).tobytes()
        +np.ascontiguousarray(sl).view(np.uint8).tobytes()
    ).hexdigest()

    meta={
        "enabled":True,
        "grid_level":int(level),
        "grid_points":int(len(coords)),
        "seed_points":int(len(seed_idx)),
        "seed_fraction":float(len(seed_idx)/max(1,len(coords))),
        "cellular_propagated":int(prop_total),
        "discrete_ascent":dict(discrete_stats),
        "discrete_ascent_accepted":int(discrete_stats.get("accepted",0)),
        "offgrid_dcomp_added":int(offgrid_added),
        "offgrid_rounds":int(wave_rounds),
        "state_hash":state_hash,
        "wall_seconds":float(time.perf_counter()-started),
        "method":"trust_sphere + density_ordered_cellular + discrete_ascent_seed_cache",
        "scientific_basis":["REF-RODRIGUEZ-2009","REF-CHEVREAU-PILME-2023","REF-TANG-2009"],
        "grid_meta":dict(grid_meta),
        "coords":sc,
        "labels":sl,
        "rho":sr,
        "tree":cKDTree(sc),
        "validation":{"enabled":False,"checked":0,"mismatches":0}
    }

    # Deterministic scalar oracle spot-check.  This is a correctness guard for the
    # accelerator; a mismatch disables the cellular endpoint accelerator instead of
    # silently changing the authoritative result.
    vp=min(int(getattr(args,"qtaim_ray_cellular_validation_points",16)),len(sc))
    if vp>0 and bool(getattr(args,"qtaim_ray_cellular_disable_on_validation_mismatch",True)):
        sel=np.linspace(0,len(sc)-1,vp,dtype=np.int64)
        bad=0; examples=[]
        for idx in np.unique(sel):
            try:
                rr=_trace_one_rk45_diagnostic(
                    field,sc[int(idx)],nuclei,args,
                    attractor_radius=float(getattr(args,"grid_trust_radius",0.23)),
                    max_arclength=float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0))
                )
                truth=int(rr.get("atom",-1)) if rr.get("status")=="NUCLEAR" else -1
            except Exception:
                truth=-1
            if truth>=0 and truth!=int(sl[int(idx)]):
                bad+=1
                if len(examples)<8:
                    examples.append({"index":int(idx),"seed_label":int(sl[int(idx)]),"truth":int(truth)})
        meta["validation"]={"enabled":True,"checked":int(len(np.unique(sel))),"mismatches":int(bad),"examples":examples}
        if bad and bool(getattr(args,"qtaim_ray_cellular_disable_on_validation_mismatch",True)):
            meta["enabled"]=False
            meta["reason"]="seed_validation_mismatch"
            args._qtaim_ray_cellular_seed_cache=meta
            return meta

    if cache_root is not None and bool(getattr(args,"qtaim_seed_cache_persist",True)) and seed_data_path is not None:
        cm=dict(seed_cfg,seed_state_hash=state_hash,grid_points=int(len(coords)),seed_points=int(len(sc)),
                cellular_propagated=int(prop_total),discrete_ascent_accepted=int(discrete_stats.get("accepted",0)),
                discrete_ascent=dict(discrete_stats),offgrid_dcomp_added=int(offgrid_added),offgrid_rounds=int(wave_rounds),
                method="trust_sphere + density_ordered_cellular + discrete_ascent_seed_cache",grid_meta=dict(grid_meta),
                validation=dict(meta.get("validation",{})))
        if _qtaim_save_npz_cache(seed_data_path,args,coords=sc,labels=sl,rho=sr):
            cm["file"]={"path":str(seed_data_path),"size_bytes":int(seed_data_path.stat().st_size),"sha256":sha256_file(seed_data_path)}
            # The cache contract owns schema/cache_key.  Do not inject them twice
            # through **cm, and never let a metadata-write failure disable an
            # already computed scientific accelerator.
            cache_meta=dict(cm)
            cache_meta.pop("schema", None)
            cache_meta.pop("cache_key", None)
            try:
                ok_meta=_qtaim_save_json_cache(
                    seed_meta_path,
                    dict(schema=QTAIM_CELLULAR_SEED_CACHE_SCHEMA, cache_key=seed_key, **cache_meta),
                    args,
                )
            except Exception as exc:
                ok_meta=False
                log(f"QTAIM cellular seed cache metadata WRITE failed; using in-memory accelerator: {type(exc).__name__}: {exc}", "WARN")
            meta["cache_path"]=str(seed_data_path)
            meta["cache_meta_path"]=str(seed_meta_path) if ok_meta else None
            meta["cache_hit"]=False
            log(f"QTAIM cellular seed cache WRITE: level={level} seeds={len(sc)} data={seed_data_path} metadata={'OK' if ok_meta else 'FAILED_NONFATAL'}", "CACHE")
    args._qtaim_ray_cellular_seed_cache=meta
    args._qtaim_ray_cellular_seed_state_hash=state_hash
    return meta


def _qtaim_ray_cellular_neargrid_capture_batch(field, points, args, cache):
    """Near-grid endpoint capture using already certified density-ordered seeds.

    This is the direct off-grid/near-grid acceleration described by the published
    QTAIM basin-assignment literature: if an endpoint lies close to several already
    assigned higher-density grid points and those points agree on one attractor,
    the endpoint can be assigned without following a full continuous trajectory.

    The accelerator is conservative: it requires label consensus, a higher-density
    witness, a local geometric radius and (when available) alignment with the local
    gradient. Ambiguous endpoints are left for the Dcomp/RK45 authoritative paths.
    """
    pts=np.asarray(points,float)
    if pts.ndim==1: pts=pts[None,:]
    n=len(pts)
    labels=np.full(n,-1,np.int32)
    meta={"enabled":False,"input":int(n),"resolved":0,"unresolved":int(n),"reason":""}
    if n==0 or not cache.get("enabled",False):
        meta["reason"]="cache_disabled_or_empty"; return labels, np.zeros(n,bool), meta
    if not bool(getattr(args,"qtaim_ray_cellular_neargrid_capture",True)):
        meta["reason"]="disabled"; return labels, np.zeros(n,bool), meta
    sc=np.asarray(cache.get("coords"),float); sl=np.asarray(cache.get("labels"),np.int32); sr=np.asarray(cache.get("rho"),float)
    tree=cache.get("tree")
    if tree is None or len(sc)==0 or len(sl)!=len(sc) or len(sr)!=len(sc):
        meta["reason"]="invalid_seed_arrays"; return labels, np.zeros(n,bool), meta
    k=max(2,min(int(getattr(args,"qtaim_ray_cellular_neargrid_k",12)),len(sc)))
    min_cons=max(2,min(int(getattr(args,"qtaim_ray_cellular_neargrid_min_consensus",3)),k))
    max_dist=max(1e-6,float(getattr(args,"qtaim_ray_cellular_neargrid_max_distance",0.90)))
    cos_min=float(getattr(args,"qtaim_ray_cellular_neargrid_cosine_min",0.20))
    deps=float(getattr(args,"qtaim_ray_cellular_neargrid_density_eps",1e-14))
    try:
        rr,gg=field.gradient_values(pts)
        rr=np.asarray(rr,float).ravel(); gg=np.asarray(gg,float)
    except Exception:
        rr=np.full(n,np.nan); gg=np.full((n,3),np.nan)
    dd,ii=tree.query(pts,k=k,distance_upper_bound=max_dist)
    dd=np.asarray(dd,float); ii=np.asarray(ii,np.int64)
    if dd.ndim==1: dd=dd[:,None]; ii=ii[:,None]
    resolved=0; consensus_hits=0; cosine_hits=0; density_hits=0
    for j in range(n):
        valid=np.isfinite(dd[j])&(ii[j]>=0)&(ii[j]<len(sl))&(sl[np.clip(ii[j],0,len(sl)-1)]>=0)
        if not np.any(valid): continue
        ids=ii[j,valid]; ds=dd[j,valid]
        labs=sl[ids]; rhos=sr[ids]
        higher=np.isfinite(rr[j]) & np.isfinite(rhos) & (rhos>rr[j]+deps)
        ids=ids[higher]; ds=ds[higher]; labs=labs[higher]; rhos=rhos[higher]
        if len(labs)<min_cons: continue
        vals,cnt=np.unique(labs,return_counts=True); q=int(np.argmax(cnt)); lab=int(vals[q]);
        if int(cnt[q])<min_cons: continue
        consensus_hits+=1
        # If gradient is available, require the agreed seed neighborhood to lie
        # generally up-gradient. This avoids accepting a nearby but opposite-basin
        # seed on the wrong side of a narrow separatrix.
        if np.all(np.isfinite(gg[j])) and np.linalg.norm(gg[j])>1e-14:
            gh=gg[j]/np.linalg.norm(gg[j])
            vec=sc[ids[labs==lab]]-pts[j]
            vn=np.linalg.norm(vec,axis=1)
            goodv=vn>1e-12
            if np.any(goodv):
                cos=np.sum((vec[goodv]/vn[goodv,None])*gh[None,:],axis=1)
                if float(np.max(cos))<cos_min: continue
                cosine_hits+=1
        density_hits+=1
        # Require at least one seed at a finite positive distance and within the
        # prescribed capture radius; consensus already protects basin identity.
        if float(np.min(ds))>max_dist: continue
        labels[j]=lab; resolved+=1
    hit=labels>=0
    meta.update({"enabled":True,"resolved":int(resolved),"unresolved":int(n-resolved),
                 "consensus_candidates":int(consensus_hits),"density_witness":int(density_hits),
                 "gradient_alignment_pass":int(cosine_hits),"k":int(k),"min_consensus":int(min_cons),
                 "max_distance":float(max_dist),"cosine_min":float(cos_min)})
    return labels, hit, meta

def _qtaim_ray_cellular_capture_batch(field, points, mol, args, *, authoritative_fallback=True):
    """Run the existing bounded Silvi/Rodriguez endpoint accelerator.

    A persistent seed cache enables near-grid/Dcomp capture. When the cache is absent,
    the same vectorized off-grid normalized-gradient RK2 kernel remains usable as the
    medium-cost endpoint challenge; it simply has no seed-tree capture stage. The global
    3-D seed-grid construction stays controlled by the fail-closed seed-build authority.
    """
    pts=np.asarray(points,float)
    if pts.ndim==1: pts=pts[None,:]
    if not len(pts): return [], np.zeros(0,bool)
    cache_args=args
    if not _qtaim_cellular_seed_build_allowed_for_batch(args,mol,len(pts)):
        cache_args=_qtaim_clone_namespace(args)
        cache_args._qtaim_ray_cellular_allow_seed_build=False
    cache=_qtaim_build_ray_cellular_seed_cache(field,mol,cache_args)
    seed_cache_ready=bool(isinstance(cache,dict) and cache.get("enabled",False) and len(cache.get("coords",[])))
    if seed_cache_ready:
        args._qtaim_ray_cellular_seed_cache=cache
        args._qtaim_ray_cellular_seed_state_hash=getattr(cache_args,"_qtaim_ray_cellular_seed_state_hash",None)

    local=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    if seed_cache_ready:
        local._qtaim_seed_coords=cache["coords"]; local._qtaim_seed_labels=cache["labels"]; local._qtaim_seed_rho=cache["rho"]; local._qtaim_seed_tree=cache["tree"]
    else:
        # The off-grid RK2/Silvi transport is independent of the seed tree.  Do not
        # synthesize grid labels; the kernel may still certify an actual nuclear attractor.
        local._qtaim_seed_coords=None; local._qtaim_seed_labels=None; local._qtaim_seed_rho=None; local._qtaim_seed_tree=None
    step_cap=min(float(getattr(args,"qtaim_ray_cellular_capture_step",0.10)),0.10)
    base_max_steps=max(8,int(getattr(args,"qtaim_ray_cellular_capture_max_steps",16)))
    # For endpoints far outside the seed cloud, 16 x 0.1 bohr is physically too
    # short to reach a certified seed.  Estimate the required travel from the
    # endpoint to the nearest cached seed and extend the vectorized RK2 budget only
    # when that evidence exists.  Cap it to keep the accelerator bounded.
    try:
        nearest_seed_dist=np.asarray(cache["tree"].query(pts,k=1)[0],float).ravel()
        finite_dist=nearest_seed_dist[np.isfinite(nearest_seed_dist)]
        if finite_dist.size:
            adaptive_steps=int(np.ceil(float(np.max(finite_dist))/max(step_cap,1e-8)))+8
        else:
            adaptive_steps=base_max_steps
    except Exception:
        adaptive_steps=base_max_steps
    adaptive_cap=max(base_max_steps,int(getattr(args,"qtaim_ray_cellular_capture_max_steps_cap",256)))
    local.grid_rk_step=float(step_cap)
    local.grid_max_steps=min(adaptive_cap,max(base_max_steps,adaptive_steps))
    local.qtaim_graph_rescue_dcomp_bohr=float(getattr(args,"qtaim_ray_cellular_capture_dcomp_bohr",0.40))
    local.qtaim_trace_seed_capture_radius=float(getattr(args,"qtaim_ray_cellular_seed_radius",0.75))
    local.qtaim_trace_seed_capture_k=max(4,int(getattr(args,"qtaim_trace_seed_capture_k",12)))
    local.qtaim_trace_seed_capture_min_same_label=max(2,int(getattr(args,"qtaim_trace_seed_capture_min_same_label",2)))
    local.qtaim_trace_seed_capture_cosine_min=float(getattr(args,"qtaim_trace_seed_capture_cosine_min",0.60))
    local.qtaim_trace_seed_capture=True

    bs=max(32,int(getattr(args,"qtaim_ray_cellular_batch_size",
                              max(256,int(getattr(args,"qtaim_ray_endpoint_batch_size",64))))))
    try:
        avail_mb=float(_qtaim_virtual_memory().available/2**20)
        if avail_mb < float(getattr(args,"qtaim_memory_guard_min_available_mb",2048)):
            bs=min(bs,128)
        elif avail_mb < float(getattr(args,"qtaim_memory_guard_emergency_available_mb",1536)):
            bs=min(bs,64)
    except Exception:
        pass
    labels=np.full(len(pts),-1,np.int32)
    statuses=np.full(len(pts),"UNRESOLVED",object)
    steps=np.zeros(len(pts),np.int32)
    # Scientific/runtime contract: this function must never publish a timing
    # field from a name that is not defined on every control path.  Keep the
    # accumulator explicit so startup static analysis and runtime execution
    # agree, including empty/disabled accelerator paths.
    rho_eval_wall=0.0
    t0=time.perf_counter()

    # Stage 0: direct near-grid capture from already assigned seeds. This is the
    # cheapest published-style acceleration and should resolve ordinary endpoints
    # before any off-grid RK2/Dcomp work is attempted.
    ng_meta={"enabled":False,"resolved":0,"unresolved":len(pts),"skipped_no_seed_cache":not seed_cache_ready}
    if seed_cache_ready:
        try:
            _t_density=time.perf_counter()
            ng_labels, ng_mask, ng_meta = _qtaim_ray_cellular_neargrid_capture_batch(field,pts,args,cache)
            rho_eval_wall += time.perf_counter()-_t_density
            if np.any(ng_mask):
                labels[ng_mask]=np.asarray(ng_labels,np.int32)[ng_mask]
                statuses[ng_mask]="CELLULAR_NEARGRID"
        except Exception as exc:
            ng_meta={"enabled":False,"resolved":0,"unresolved":len(pts),"skipped_no_seed_cache":False,"reason":f"neargrid_capture_failed:{type(exc).__name__}:{exc}"}
            log(f"QTAIM cellular near-grid accelerator unavailable; continuing with seedless Dcomp/RK2: {type(exc).__name__}: {exc}","WARN")

    # Challenge mode continues through the bounded Dcomp/Silvi-RK2 layer.
    # Only the authoritative continuous RK45 oracle is forbidden here.
    remaining=np.flatnonzero(labels<0)
    for q0 in range(0,len(remaining),bs):
        idx_global=remaining[q0:q0+bs]
        idx=np.asarray(idx_global,dtype=np.int64)
        _t_density=time.perf_counter()
        lab,st,ar,meta=_trace_grid_block_silvi_rk2(field,pts[idx],np.asarray(mol.atom_coords(),float),local)
        rho_eval_wall += time.perf_counter()-_t_density
        lab=np.asarray(lab,np.int32)
        hit=lab>=0
        if np.any(hit):
            labels[idx[hit]]=lab[hit]
            statuses[idx[hit]]="CELLULAR_DCOMP_CAPTURE"
            steps[idx[hit]]=np.asarray(st,np.int32)[hit]

    if not authoritative_fallback:
        out=[]
        for i in range(len(pts)):
            if labels[i]>=0:
                mode=str(statuses[i])
                out.append((int(labels[i]),{
                    "status":"SEED_CAPTURE","atom":int(labels[i]),"steps":int(steps[i]),
                    "trace_mode":"neargrid_cellular" if mode=="CELLULAR_NEARGRID" else "cellular_dcomp",
                    "batch_integrator":"neargrid_consensus" if mode=="CELLULAR_NEARGRID" else "silvi_rk2_cellular_seed"
                }))
            else:
                out.append((-1,{"status":"CELLULAR_CHALLENGE_UNRESOLVED","steps":int(steps[i])}))
        resolved_total=int(np.count_nonzero(labels>=0))
        args._qtaim_ray_cellular_last_runtime={
            "wall_seconds":float(time.perf_counter()-t0),
            "density_evaluation_wall_seconds":float(rho_eval_wall),
            "points":int(len(pts)),"resolved":resolved_total,
            "neargrid":dict(ng_meta),
            "dcomp_resolved":int(max(0,resolved_total-int(ng_meta.get("resolved",0)))),
            "challenge_only":True,"dcomp_skipped":bool(not seed_cache_ready),
            "seedless_direct_rk2":bool(not seed_cache_ready),
            "seed_cache_ready":bool(seed_cache_ready),
            "rk45_forbidden":True,"unresolved_after_dcomp":int(len(pts)-resolved_total)
        }
        return out,labels>=0

    out=[]
    for i in range(len(pts)):
        if labels[i]>=0:
            mode = str(statuses[i]) if str(statuses[i]) in {"CELLULAR_NEARGRID","CELLULAR_DCOMP_CAPTURE"} else "CELLULAR_DCOMP_CAPTURE"
            out.append((int(labels[i]),{"status":"SEED_CAPTURE","atom":int(labels[i]),"steps":int(steps[i]),
                                      "trace_mode":"neargrid_cellular" if mode=="CELLULAR_NEARGRID" else "cellular_dcomp",
                                      "batch_integrator":"neargrid_consensus" if mode=="CELLULAR_NEARGRID" else "silvi_rk2_cellular_seed"}))
        else:
            out.append((-1,{"status":"CELLULAR_UNRESOLVED","steps":int(steps[i])}))
    resolved_total=int(np.count_nonzero(labels>=0))
    args._qtaim_ray_cellular_last_runtime={"wall_seconds":float(time.perf_counter()-t0),"density_evaluation_wall_seconds":float(rho_eval_wall),"points":int(len(pts)),"resolved":resolved_total,"neargrid":dict(ng_meta),"dcomp_resolved":int(max(0,resolved_total-int(ng_meta.get("resolved",0)))),"seedless_direct_rk2":bool(not seed_cache_ready),"seed_cache_ready":bool(seed_cache_ready)}
    return out, labels>=0


def _qtaim_cellular_seed_build_allowed_for_batch(args, mol, n_points):
    """Gate global cellular seed construction by actual endpoint-batch demand.

    Existing validated seed caches remain reusable for any batch size. A cache miss on a
    tiny endpoint batch must not materialize the fixed-cost global 3-D seed grid merely
    because the caller later escalates to the authoritative endpoint oracle.
    """
    n=max(0,int(n_points))
    cache=getattr(args,"_qtaim_ray_cellular_seed_cache",None)
    cache_ready=bool(
        isinstance(cache,dict) and cache.get("enabled",False)
        and len(cache.get("coords",[]))>0
    )
    if cache_ready:
        return False
    if not _qtaim_ray_cellular_seed_build_allowed(args):
        return False
    natm=int(getattr(mol,"natm",10**9))
    default_min=256 if natm<=2 else max(1,int(getattr(args,"qtaim_ray_cellular_min_points",128)))
    build_min=max(1,int(getattr(args,"qtaim_ray_cellular_seed_build_min_points",default_min)))
    return bool(n>=build_min)


def _qtaim_ray_trace_labels_batch(field, points, mol, args, *, authoritative_fallback=True):
    """Classify ray endpoints using published cellular/Dcomp acceleration, then batched RK45."""
    pts=np.asarray(points,float)
    if pts.ndim==1:
        pts=pts[None,:]
    if not len(pts):
        return []

    out=[None]*len(pts)
    unresolved_idx=np.arange(len(pts),dtype=np.int64)

    # Published acceleration layer:
    # 1) coarse trust-sphere + density-ordered cellular seeds,
    # 2) short off-grid Silvi/Rodriguez Dcomp capture,
    # 3) only the remaining boundary/ambiguous endpoints use the full RK45 oracle.
    cellular_hits=0
    cellular_wall=0.0
    configured_cellular_min_points=max(1,int(getattr(args,"qtaim_ray_cellular_min_points",128)))
    small_system_cellular_min=max(1,int(getattr(args,"qtaim_ray_small_system_cellular_min_points",16)))
    # For a two-atom problem, small endpoint batches are common and cheap to
    # accelerate; do not force them into RK45 merely because they contain <128 lanes.
    natm=int(getattr(mol,"natm",10**9))
    cellular_min_points=small_system_cellular_min if natm<=2 else configured_cellular_min_points
    force_full_endpoint=bool(getattr(args,"_qtaim_ray_full_audit_override",False))
    allow_cellular_seed_build=_qtaim_ray_cellular_seed_build_allowed(args)
    existing_seed_cache=getattr(args,"_qtaim_ray_cellular_seed_cache",None)
    seed_cache_ready=bool(
        isinstance(existing_seed_cache,dict)
        and existing_seed_cache.get("enabled",False)
        and len(existing_seed_cache.get("coords",[]))>0
    )
    build_min_points=max(
        cellular_min_points,
        int(getattr(args,"qtaim_ray_cellular_seed_build_min_points",
                    256 if natm<=2 else cellular_min_points))
    )
    # The seed-grid construction itself is a 3-D density evaluation.  Never pay
    # that fixed cost for a tiny non-authoritative audit batch unless a seed cache
    # already exists.  This is especially important for small molecules.
    # cache-read eligibility is independent from seed-build eligibility.
    # The previous order checked only the in-memory seed cache before deciding
    # whether to enter _qtaim_ray_cellular_capture_batch, which made the existing
    # persistent/legacy read-through unreachable whenever a cloned namespace started
    # without _qtaim_ray_cellular_seed_cache. Read the already-supported cache now;
    # a challenge-mode miss still stops at the no-build firewall.
    _seed_cache_readthrough_attempted=False
    if (
        bool(getattr(args,"qtaim_ray_cellular_seed_enabled",True))
        and not seed_cache_ready
    ):
        _seed_cache_readthrough_attempted=True
        _read_args=args
        if allow_cellular_seed_build and len(pts)<build_min_points:
            _read_args=_qtaim_clone_namespace(args)
            _read_args._qtaim_ray_cellular_allow_seed_build=False
        try:
            _probe_cache=_qtaim_build_ray_cellular_seed_cache(field,mol,_read_args)
            if isinstance(_probe_cache,dict) and _probe_cache.get("enabled",False) and len(_probe_cache.get("coords",[])):
                existing_seed_cache=_probe_cache
                args._qtaim_ray_cellular_seed_cache=_probe_cache
                args._qtaim_ray_cellular_seed_state_hash=getattr(_read_args,"_qtaim_ray_cellular_seed_state_hash",None)
                seed_cache_ready=True
        except Exception as _seed_read_exc:
            log(f"QTAIM cellular seed cache read-through unavailable: {type(_seed_read_exc).__name__}: {_seed_read_exc}","INFO")
    build_min_points=max(
        cellular_min_points,
        int(getattr(args,"qtaim_ray_cellular_seed_build_min_points",
                    256 if natm<=2 else cellular_min_points))
    )
    # The seed-grid construction itself is a 3-D density evaluation.  Never pay
    # that fixed cost for a tiny non-authoritative audit batch unless a seed cache
    # already exists.  This is especially important for small molecules.
    seedless_rk2_allowed=bool(
        getattr(args,"qtaim_ray_cellular_seedless_rk2_enabled",True)
        and bool(getattr(args,"qtaim_ray_cellular_capture_enabled",True))
    )
    cellular_eligible=bool(
        force_full_endpoint
        or seed_cache_ready
        or (allow_cellular_seed_build and len(pts)>=build_min_points)
        or seedless_rk2_allowed
    )
    if bool(getattr(args,"qtaim_ray_cellular_seed_enabled",True)) and bool(getattr(args,"qtaim_ray_cellular_capture_enabled",True)) and cellular_eligible:
        tc=time.perf_counter()
        try:
            cres,mask=_qtaim_ray_cellular_capture_batch(field,pts,mol,args,authoritative_fallback=authoritative_fallback)
            for i,(lab,rec) in enumerate(cres):
                if bool(mask[i]) and int(lab)>=0:
                    out[i]=(int(lab),rec)
            cellular_hits=int(np.count_nonzero(mask))
            unresolved_idx=np.flatnonzero(~mask)
        except Exception as exc:
            cellular_wall=time.perf_counter()-tc
            log(f"IAS cellular endpoint accelerator unavailable: {type(exc).__name__}: {exc}", "WARN")
            unresolved_idx=np.arange(len(pts),dtype=np.int64)
        else:
            cellular_wall=time.perf_counter()-tc

    args._qtaim_ray_cellular_last_runtime=dict(
        getattr(args,"_qtaim_ray_cellular_last_runtime",{}) or {},
        wall_seconds=float(cellular_wall),
        input_points=int(len(pts)),
        resolved=int(cellular_hits),
        unresolved=int(len(unresolved_idx)),
        min_points=int(cellular_min_points),
        build_min_points=int(build_min_points),
        seed_cache_ready=bool(seed_cache_ready),
        force_full_endpoint=bool(force_full_endpoint),
        allow_seed_build=bool(allow_cellular_seed_build),
        seed_cache_readthrough_attempted=bool(_seed_cache_readthrough_attempted),
        eligible=bool(cellular_eligible),
        skipped_small_batch=bool(not cellular_eligible),
        skip_reason=(
            "" if cellular_eligible else
            ("seed_build_disabled_without_cache" if not allow_cellular_seed_build and not seed_cache_ready
             else f"tiny_batch_without_seed_cache:{len(pts)}<{build_min_points}")
        ),
    )
    _crt=getattr(args,"_qtaim_ray_cellular_last_runtime",{}) or {}
    _ng=dict(_crt.get("neargrid",{}) or {})
    log(f"QTAIM cellular endpoint accelerator: input={len(pts)} neargrid={int(_ng.get('resolved',0))} dcomp={int(_crt.get('dcomp_resolved',0))} unresolved={len(unresolved_idx)} wall={float(cellular_wall):.3f}s", "INFO" if cellular_hits else "WARN")

    # Bounded endpoint audit: validate a small deterministic sample of cellular hits
    # against the scalar RK45 oracle. A mismatch removes only the sampled accelerator
    # labels and leaves all other endpoints on the fast path.
    if cellular_hits and bool(getattr(args,"qtaim_ray_cellular_disable_on_validation_mismatch",True)):
        sample_n=min(int(getattr(args,"qtaim_ray_cellular_endpoint_validation_points",16)), cellular_hits)
        if sample_n>0:
            hit_idx=np.flatnonzero(np.array([r is not None for r in out],dtype=bool))
            hit_idx=hit_idx[:sample_n] if len(hit_idx)>sample_n else hit_idx
            bad=[]; vf=getattr(args,"_qtaim_graph_validation_field",field); nuclei=np.asarray(mol.atom_coords(),float)
            for jj in hit_idx:
                rec=out[int(jj)]
                if rec is None or int(rec[0])<0: continue
                try:
                    rr=_trace_one_rk45_diagnostic(vf,pts[int(jj)],nuclei,args,attractor_radius=float(getattr(args,"grid_trust_radius",0.23)),max_arclength=float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0)))
                    truth=int(rr.get("atom",-1)) if rr.get("status")=="NUCLEAR" else -1
                except Exception:
                    truth=-1
                if truth>=0 and truth!=int(rec[0]):
                    bad.append(int(jj)); out[int(jj)]=None
            if bad:
                badset=set(bad); unresolved_idx=np.unique(np.concatenate([unresolved_idx,np.asarray(bad,dtype=np.int64)]))
                args._qtaim_ray_cellular_last_runtime=dict(getattr(args,"_qtaim_ray_cellular_last_runtime",{}) or {},endpoint_validation_checked=int(len(hit_idx)),endpoint_validation_mismatches=int(len(bad)),endpoint_validation_indices=bad)

    if len(unresolved_idx) and not bool(authoritative_fallback):
        # Challenge-only mode deliberately returns unresolved lanes without invoking
        # the authoritative endpoint RK45 fallback. The caller must not turn a diagnostic
        # accelerator miss into a second full integration pass.
        for i in unresolved_idx:
            out[int(i)]=(-1,{"status":"CELLULAR_UNRESOLVED","authoritative_fallback":"DISABLED_FOR_CHALLENGE"})
        return out

    if len(unresolved_idx):
        enabled=bool(getattr(args,"qtaim_ray_endpoint_batch_enabled",True) and
                     getattr(args,"qtaim_rk45_batch_enabled",True))
        min_points=max(1,int(getattr(args,"qtaim_ray_endpoint_batch_min_points",8)))
        batch_size=max(1,int(getattr(args,"qtaim_ray_endpoint_batch_size",64)))
        if not enabled or len(unresolved_idx)<min_points:
            rr=[_qtaim_ray_trace_label(field,pts[int(i)],mol,args) for i in unresolved_idx]
        else:
            rr=[]
            nuclei=mol.atom_coords()
            total_batches=int(math.ceil(len(unresolved_idx)/batch_size))
            started=time.perf_counter()
            _qtaim_stage_progress(
                args,"IAS RAY ENDPOINT RK45 BATCH",0,total_batches,started,
                extra=f"points={len(unresolved_idx)} batch={batch_size} cellular={cellular_hits}",force=True
            )
            for ib,q0 in enumerate(range(0,len(unresolved_idx),batch_size),1):
                idx=unresolved_idx[q0:q0+batch_size]
                chunk=pts[idx]
                chunk_results=_trace_rk45_batch(
                    field,chunk,nuclei,args,
                    attractor_radius=float(getattr(args,"attractor_radius",0.03)),
                    max_arclength=float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0)),
                    scalar_retry=bool(getattr(args,"qtaim_ray_endpoint_batch_scalar_fallback",True)),
                )
                rr.extend(chunk_results)
                if bool(getattr(args,"qtaim_rk45_batch_progress",True)):
                    _qtaim_stage_progress(
                        args,"IAS RAY ENDPOINT RK45 BATCH",ib,total_batches,started,
                        extra=f"points={min(len(unresolved_idx),q0+len(idx))}/{len(unresolved_idx)} cellular={cellular_hits}",
                        force=False
                    )
            _qtaim_stage_progress(
                args,"IAS RAY ENDPOINT RK45 BATCH",total_batches,total_batches,started,
                extra=f"points={len(unresolved_idx)} cellular={cellular_hits}",force=True
            )
            _qtaim_stage_progress_end()
        for i,r in zip(unresolved_idx,rr):
            lab_norm,tr_norm=_qtaim_normalize_endpoint_result(r)
            if tr_norm.get("status") in {"NUCLEAR","SEED_CAPTURE"} and lab_norm>=0:
                out[int(i)]=(int(lab_norm),tr_norm)
            else:
                out[int(i)]=(-1,tr_norm)

    return out


def _trace_one_rk45_diagnostic(field, x0, nuclei, args, *, attractor_radius=None, max_arclength=None):
    """Certified adaptive gradient-ascent trace with low-gradient continuation.

    A small gradient is not itself a CP and is not a reason to terminate the path.
    Outside a validated CP neighborhood, low-gradient regions use a regularized direction
    and explicit positive-density-progress certification. No unresolved result is converted
    into a basin label by proximity.
    """
    x=np.asarray(x0,float).copy(); h=float(args.basin_h0); total=0.0; steps=0; accepted=[]
    seed_tree=getattr(args,"_qtaim_seed_tree",None); seed_coords=getattr(args,"_qtaim_seed_coords",None)
    seed_labels=getattr(args,"_qtaim_seed_labels",None); seed_rho=getattr(args,"_qtaim_seed_rho",None)
    seed_every=max(1,int(getattr(args,"qtaim_trace_seed_capture_check_every",1)))
    max_arc=float(max_arclength if max_arclength is not None else args.basin_max_arclength)
    low_thr=float(getattr(args,"qtaim_trace_low_gradient_continue",getattr(args,"cp_trace_gradient_floor",1e-7)))
    reg_floor=max(1e-16,float(getattr(args,"qtaim_trace_low_gradient_reg_floor",1e-10)))
    low_max=max(1,int(getattr(args,"qtaim_trace_low_gradient_max_steps",256)))
    rho_tol=max(0.0,float(getattr(args,"qtaim_trace_low_gradient_rho_progress_tol",1e-14)))
    bt_lim=max(1,int(getattr(args,"qtaim_trace_low_gradient_backtrack_limit",8)))
    low_step_cap=max(float(args.basin_hmin),float(getattr(args,"qtaim_trace_low_gradient_step_cap",0.05)))
    use_memory=bool(getattr(args,"qtaim_trace_low_gradient_direction_memory",True))
    low_steps=0; low_backtracks=0; best_rho=-np.inf; prev_dir=None; trace_mode="regular"

    def regularized_direction(g,gn):
        nonlocal prev_dir
        if not np.isfinite(gn) or gn<=0:
            return prev_dir.copy() if (use_memory and prev_dir is not None) else None
        raw=np.asarray(g,float)/max(gn,1e-30)
        if use_memory and prev_dir is not None:
            alpha=gn/max(gn+reg_floor,1e-30)
            v=alpha*raw+(1.0-alpha)*prev_dir
            nv=float(np.linalg.norm(v)); v=raw if (not np.isfinite(nv) or nv<=1e-30) else v/nv
        else:
            v=raw
        prev_dir=np.asarray(v,float).copy(); return prev_dir

    endpoint_positions=_qtaim_endpoint_positions(nuclei,args)
    ar=_qtaim_endpoint_capture_radii(endpoint_positions,attractor_radius if attractor_radius is not None else args.attractor_radius,args)
    while steps < args.basin_max_steps and total < max_arc:
        d,a=nearest_attractor(x,endpoint_positions,args)
        if d<=ar[a]:
            return {"status":"NUCLEAR","atom":int(a),"steps":steps,"min_step":min(accepted,default=h),"max_step":max(accepted,default=h),"arclength":total,"position":x.tolist(),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho,"endpoint_type":"NACP","endpoint_distance_bohr":float(d)}
        try:
            rho_arr,g_arr=_ias_gradient_values(field,np.asarray(x)[None,:],args)
            rho=float(np.asarray(rho_arr).ravel()[0]); g=np.asarray(g_arr)[0]; gn=float(np.linalg.norm(g))
            if np.isfinite(rho): best_rho=max(best_rho,rho)
            if not np.isfinite(rho) or not np.isfinite(gn):
                return {"status":"NONFINITE","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
            if gn>1e-14 and (steps%seed_every)==0:
                cap_dcomp=_qtaim_silvi_dcomp_capture_candidate(x,x0,rho,g,args,seed_tree=seed_tree,seed_coords=seed_coords,seed_labels=seed_labels,seed_rho=seed_rho)
                if cap_dcomp is not None:
                    return {"status":"SEED_CAPTURE","atom":int(cap_dcomp["label"]),"steps":steps,"min_step":min(accepted,default=h),"max_step":max(accepted,default=h),"arclength":total,"position":x.tolist(),"seed_capture":cap_dcomp,"trace_mode":"silvi_dcomp_capture","low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
                cap=_qtaim_seed_capture_candidate(x,rho,g,args,seed_tree=seed_tree,seed_coords=seed_coords,seed_labels=seed_labels,seed_rho=seed_rho)
                if cap is not None:
                    return {"status":"SEED_CAPTURE","atom":int(cap["label"]),"steps":steps,"min_step":min(accepted,default=h),"max_step":max(accepted,default=h),"arclength":total,"position":x.tolist(),"seed_capture":cap,"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
            # low-gradient handling only where |grad rho| is small relative to rho too
            # (see the batch tracer): in density tails the direction stays well defined.
            if gn<low_thr and gn<float(getattr(args,"qtaim_trace_low_gradient_rel",1e-3))*max(abs(rho),1e-300):
                cp_obj,cp_dist=_qtaim_near_known_non_nuclear_cp(x,args,max_distance=float(getattr(args,"qtaim_cp_trace_confirm_radius",0.05)))
                strict_g=float(getattr(args,"cp_newton_strict_grad",1e-10))
                if cp_obj is not None and gn<=strict_g:
                    try:
                        _,_,hess,_=field.point(x); ev=np.linalg.eigvalsh(np.asarray(hess,float)); sig=np.sign(np.where(np.abs(ev)<=args.cp_eig_tol,0.0,ev))
                        if np.count_nonzero(sig)==3:
                            return {"status":"CRITICAL_POINT","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"grad_norm":gn,"cp_distance":float(cp_dist),"cp_type":str(getattr(cp_obj,"cp_type","CP")),"hessian_eigenvalues":ev.tolist(),"trace_mode":"cp","low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
                    except Exception:
                        pass
                trace_mode="low_gradient"; low_steps+=1
                if low_steps>low_max:
                    return {"status":"LOW_GRADIENT_STAGNATION","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"grad_norm":gn,"cp_distance":float(cp_dist),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
                v=regularized_direction(g,gn)
                if v is None or not np.all(np.isfinite(v)):
                    return {"status":"LOW_GRADIENT_UNCERTAIN","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"grad_norm":gn,"cp_distance":float(cp_dist),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
                if float(np.dot(g,v))<0.0: v=-v
                h_try=min(h,low_step_cap); accepted_low=False
                for _ in range(bt_lim):
                    xt=x+h_try*v
                    try:
                        rt,gt=_ias_gradient_values(field,np.asarray(xt)[None,:],args); rho_t=float(np.asarray(rt).ravel()[0])
                    except Exception:
                        rho_t=float("nan")
                    if np.isfinite(rho_t) and rho_t>rho+rho_tol:
                        x=xt; total+=h_try; steps+=1; accepted.append(h_try); best_rho=max(best_rho,rho_t); h=max(float(args.basin_hmin),min(float(args.basin_hmax),h_try*1.2)); accepted_low=True; break
                    h_try*=0.5; low_backtracks+=1
                    if h_try<float(args.basin_hmin): break
                if not accepted_low:
                    return {"status":"LOW_GRADIENT_STAGNATION","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"grad_norm":gn,"cp_distance":float(cp_dist),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
                continue
            if not (gn>0.0 and np.isfinite(gn)):
                return {"status":"LOW_GRADIENT_UNCERTAIN","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"grad_norm":gn,"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
            trace_mode="regular"; y5,y4,g7=dp45_step(field,x,h,args,g0=g,return_last_stage=True)
        except FloatingPointError as exc:
            return {"status":"FIELD_ERROR","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"error":str(exc),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
        err=np.linalg.norm(y5-y4); scale=args.basin_atol+args.basin_rtol*max(1.0,np.linalg.norm(x),np.linalg.norm(y5)); ratio=err/max(scale,1e-30)
        if ratio<=1.0:
            x=y5; total+=h; steps+=1; accepted.append(h); prev_dir=np.asarray(g7,float)/max(float(np.linalg.norm(g7)),1e-30)
            fac=5.0 if ratio==0 else min(5.0,max(0.2,0.9*ratio**(-0.2))); h=min(args.basin_hmax,max(args.basin_hmin,h*fac))
        else:
            fac=max(0.1,0.9*ratio**(-0.2)); nh=max(args.basin_hmin,h*fac)
            if nh<=args.basin_hmin and ratio>1.0:
                return {"status":"STEP_FLOOR","atom":-1,"steps":steps,"arclength":total,"position":x.tolist(),"error_ratio":float(ratio),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}
            h=nh
    return {"status":"MAX_ARCLENGTH","atom":-1,"steps":steps,"min_step":min(accepted,default=h),"max_step":max(accepted,default=h),"arclength":total,"position":x.tolist(),"trace_mode":trace_mode,"low_gradient_steps":low_steps,"low_gradient_backtracks":low_backtracks,"best_rho":best_rho}

def trace_one_rk45(field, x0, nuclei, args, **kwargs):
    """Compatibility wrapper preserving all diagnostic keyword controls."""
    r = _trace_one_rk45_diagnostic(field, x0, nuclei, args, **kwargs)
    return (r.get("atom", -1), r.get("steps",0),
            r.get("min_step",args.basin_h0), r.get("max_step",args.basin_h0),
            r.get("arclength",0.0))


def _bcp_candidate_pair(cp_pos, nuclei):
    """Rank plausible nucleus pairs using geometry only; geometry does not prove connectivity."""
    pairs=[]
    n=len(nuclei)
    for i in range(n):
        for j in range(i+1,n):
            rij=nuclei[j]-nuclei[i]
            d=np.linalg.norm(rij)
            if d<1e-12:
                continue
            t=float(np.dot(cp_pos-nuclei[i],rij)/(d*d))
            t_clamped=min(1.0,max(0.0,t))
            proj=nuclei[i]+t_clamped*rij
            off=float(np.linalg.norm(cp_pos-proj))
            pairs.append((off,i,j,t_clamped,d))
    return sorted(pairs)


def _trace_bcp_event(field, x0, attractors, args, event_radii):
    """Trace one BCP branch as normalized steepest-ascent with adaptive RK2.

    Connectivity is a trajectory/evidence statement: the branch must enter an
    attractor event sphere. No endpoint is assigned by proximity. The exact
    normalized-gradient dynamics gives d(rho)/ds = |grad rho|, so density
    monotonicity is the path invariant used here; Euclidean distance to an
    attractor is deliberately not an acceptance condition.
    """
    attempts=[]
    attractors=np.asarray(attractors,float)
    if attractors.ndim != 2 or attractors.shape[1] != 3 or len(attractors)==0:
        return {"status":"NO_ATTRACTORS","atom":-1,"event_certified":False}, attempts

    ordered=sorted(float(r) for r in event_radii if float(r)>0.0)[::-1]

    for er in ordered:
        x=np.asarray(x0,float).copy()
        h=float(args.basin_h0)
        total=0.0
        steps=0
        accepted_steps=[]
        last_x=x.copy()
        last_min_dist=float(np.min(np.linalg.norm(attractors-x[None,:],axis=1)))
        rho_prev=None
        last_rho=None
        monotonic_rho=True
        last_inward=float("nan")
        last_gn=float("nan")
        event_atom=-1
        status="MAX_ARCLENGTH"
        error_ratio=None
        event_position=None
        event_crossing=False

        geom_tol=max(
            float(getattr(args,"basin_atol",1e-10)),
            float(getattr(args,"basin_rtol",1e-7))*max(1.0,er)
        )
        rho_tol_scale=max(
            float(getattr(args,"basin_atol",1e-10)),
            float(getattr(args,"basin_rtol",1e-7))
        )

        while steps < int(args.basin_max_steps) and total < min(float(args.basin_max_arclength),20.0):
            dists=np.linalg.norm(attractors-x[None,:],axis=1)
            nearest=int(np.argmin(dists))
            d=float(dists[nearest])

            try:
                rho_arr,g_arr=field.gradient_values(x[None,:])
                rho0=float(np.asarray(rho_arr).ravel()[0])
                g0=np.asarray(g_arr,float)[0]
            except Exception:
                status="FIELD_ERROR"
                break

            gn0=float(np.linalg.norm(g0))
            last_gn=gn0
            if not np.isfinite(rho0) or not np.isfinite(gn0) or gn0<=0.0:
                status="LOW_GRADIENT_UNCERTAIN"
                break

            rvec=x-attractors[nearest]
            last_inward=float(-np.dot(g0,rvec/max(d,1e-30)))

            if d <= er:
                # Accepted event must be an actual sphere entry when this attempt
                # came from outside. Locate the first inward crossing robustly.
                if last_min_dist > er and np.all(np.isfinite(last_x)):
                    xa=last_x.copy()
                    xb=x.copy()
                    for _ in range(80):
                        if np.linalg.norm(xb-xa) <= geom_tol:
                            break
                        xm=0.5*(xa+xb)
                        dm=float(np.min(np.linalg.norm(attractors-xm[None,:],axis=1)))
                        if dm <= er:
                            xb=xm
                        else:
                            xa=xm
                    x=xb
                    event_crossing=True

                dists=np.linalg.norm(attractors-x[None,:],axis=1)
                a=int(np.argmin(dists))
                d=float(dists[a])
                try:
                    rhoe_arr,ge_arr=field.gradient_values(x[None,:])
                    rhoe=float(np.asarray(rhoe_arr).ravel()[0])
                    ge=np.asarray(ge_arr,float)[0]
                    gne=float(np.linalg.norm(ge))
                    inward_e=float(-np.dot(ge,(x-attractors[a])/max(d,1e-30)))
                except Exception:
                    rhoe=float("nan"); gne=float("nan"); inward_e=float("nan")

                last_gn=gne
                last_inward=inward_e
                direction_certified=bool(
                    np.isfinite(gne) and
                    (gne < float(args.gradient_floor) or inward_e > 0.0)
                )
                # For a bracketed crossing, x is intentionally moved backwards from the
                # accepted step endpoint to the first sphere boundary. Compare against
                # the density at last_x (the point known to be outside), not against
                # rho_prev (the endpoint of the accepted step, which may already be
                # inside the sphere and therefore have a larger rho).
                rho_reference = last_rho if last_rho is not None else rho_prev
                density_certified=bool(
                    rho_reference is None or
                    (
                        np.isfinite(rhoe) and np.isfinite(rho_reference) and
                        rhoe >= rho_reference -
                        rho_tol_scale*max(1.0,abs(rho_reference),abs(rhoe))
                    )
                )
                if direction_certified and density_certified and d <= er+geom_tol:
                    event_atom=a
                    event_position=x.copy()
                    status="NUCLEAR_EVENT"
                else:
                    event_position=x.copy()
                    status="NUCLEAR_EVENT_REJECTED"
                break

            # Explicit second-order Heun RK2 step for d r/ds = grad(rho)/|grad(rho)|.
            k1=g0/gn0
            xt=x+h*k1
            try:
                rho1_arr,g1_arr=field.gradient_values(xt[None,:])
                rho1=float(np.asarray(rho1_arr).ravel()[0])
                g1=np.asarray(g1_arr,float)[0]
            except Exception:
                status="FIELD_ERROR"
                break

            gn1=float(np.linalg.norm(g1))
            if not np.isfinite(rho1) or not np.isfinite(gn1) or gn1<=0.0:
                new_h=max(float(args.basin_hmin),0.5*h)
                if new_h >= h:
                    status="LOW_GRADIENT_UNCERTAIN"
                    break
                h=new_h
                continue

            k2=g1/gn1
            y=x+0.5*h*(k1+k2)
            defect=0.5*h*float(np.linalg.norm(k2-k1))
            scale=float(args.basin_atol + args.basin_rtol*max(1.0,np.linalg.norm(x),np.linalg.norm(y)))
            ratio=defect/max(scale,1e-30)

            if ratio <= 1.0:
                rho_tol=rho_tol_scale*max(1.0,abs(rho0),abs(rho1))
                if rho1 < rho0-rho_tol:
                    h2=max(float(args.basin_hmin),0.5*h)
                    if h2 >= h:
                        status="DENSITY_MONOTONICITY_FAILURE"
                        break
                    h=h2
                    continue

                if rho_prev is not None and rho0 < rho_prev-rho_tol:
                    monotonic_rho=False
                    status="DENSITY_MONOTONICITY_FAILURE"
                    break

                last_x=x.copy()
                last_min_dist=d
                last_rho=float(rho0)
                x=y
                rho_prev=float(rho1)
                total+=h
                steps+=1
                accepted_steps.append(h)

                factor=2.0 if ratio==0.0 else min(2.5,max(0.25,0.9*ratio**(-0.5)))
                h=min(float(args.basin_hmax),max(float(args.basin_hmin),h*factor))
            else:
                factor=max(0.25,0.9*ratio**(-0.5))
                new_h=max(float(args.basin_hmin),h*factor)
                if new_h >= h:
                    new_h=0.5*h
                if new_h <= float(args.basin_hmin) and ratio>1.0:
                    status="STEP_FLOOR"
                    error_ratio=float(ratio)
                    break
                h=new_h

        attempts.append({
            "event_radius":er,
            "status":status,
            "atom":int(event_atom),
            "steps":int(steps),
            "arclength":float(total),
            "position":(event_position.tolist() if event_position is not None else x.tolist()),
            "min_step":float(min(accepted_steps,default=h)),
            "max_step":float(max(accepted_steps,default=h)),
            "monotonic_distance":True,
            "monotonic_density":bool(monotonic_rho),
            "inward_radial_gradient":None if not np.isfinite(last_inward) else float(last_inward),
            "gradient_norm":None if not np.isfinite(last_gn) else float(last_gn),
            "error_ratio":error_ratio,
            "endpoint_gradient_below_direction_floor":bool(
                np.isfinite(last_gn) and last_gn < float(args.gradient_floor)
            ),
            "sphere_crossing_bracketed":bool(event_crossing),
            "integrator":"RK2_HEUN_NORMALIZED_GRADIENT",
        })
        if status=="NUCLEAR_EVENT":
            continue

    accepted=[a for a in attempts if a["status"]=="NUCLEAR_EVENT" and a["atom"]>=0]
    ids=[a["atom"] for a in accepted]
    stable=bool(
        len(accepted)>=2 and len(set(ids))==1 and
        all(bool(a.get("monotonic_density",True)) for a in accepted)
    )
    if stable:
        chosen=min(accepted,key=lambda a:a["event_radius"])
        chosen=dict(chosen)
        chosen["status"]="NUCLEAR"
        chosen["event_convergence_count"]=len(accepted)
        chosen["tested_event_radii"]=ordered
        chosen["event_atom"]=int(chosen["atom"])
        chosen["event_certified"]=True
        return chosen,attempts

    final=attempts[-1] if attempts else {"status":"NO_EVENT_RADII","atom":-1}
    final=dict(final)
    final["tested_event_radii"]=ordered
    final["event_convergence_count"]=len(accepted)
    final["event_certified"]=False
    return final,attempts


def _trace_bcp_event_batch(field, X0, attractors, args, event_radii):
    """Batch BCP-side traces with one trajectory per lane and nested event radii.

    Performance root fix:
      * A BCP branch is integrated only once toward the smallest nuclear event
        sphere.
      * Larger, nested event spheres are certified from the same trajectory by
        first-entry brackets; the old implementation restarted the trajectory
        independently for every event radius and therefore repeated most field
        evaluations.
      * All lanes share batched field evaluations.
      * No endpoint is assigned by proximity: an accepted event still requires
        an actual inward sphere crossing plus density monotonicity and a
        same-nucleus consistency check across >=2 nested radii.
    """
    X0=np.asarray(X0,float)
    A=np.asarray(attractors,float)
    if X0.ndim==1:
        X0=X0[None,:]
    if X0.ndim!=2 or X0.shape[1]!=3 or A.ndim!=2 or A.shape[1]!=3 or len(A)==0:
        raise ValueError(f"invalid BCP batch shapes X0={X0.shape} A={A.shape}")

    radii=sorted(set(float(x) for x in event_radii if float(x)>0.0), reverse=True)
    if not radii:
        raise ValueError("BCP event_radii must contain at least one positive radius")
    min_event=float(radii[-1])

    n=len(X0)
    max_steps=int(getattr(args,"qtaim_bcp_path_max_steps",getattr(args,"basin_max_steps",8000)))
    max_arc=float(getattr(args,"qtaim_bcp_path_max_arclength",
                           min(float(getattr(args,"basin_max_arclength",160.0)),20.0)))
    atol=float(getattr(args,"qtaim_bcp_path_atol",
                       getattr(args,"basin_atol",2e-10)))
    rtol=float(getattr(args,"qtaim_bcp_path_rtol",
                       getattr(args,"basin_rtol",2e-8)))
    h0=float(getattr(args,"qtaim_bcp_path_h0",
                     getattr(args,"basin_h0",0.04)))
    hmin=float(getattr(args,"qtaim_bcp_path_hmin",
                       getattr(args,"basin_hmin",1e-5)))
    hmax=float(getattr(args,"qtaim_bcp_path_hmax",
                       getattr(args,"basin_hmax",0.15)))
    grad_floor=float(getattr(args,"gradient_floor",1e-12))

    X=X0.copy()
    h=np.full(n,h0,float)
    total=np.zeros(n,float)
    steps=np.zeros(n,np.int32)
    active=np.ones(n,bool)

    last_x=X.copy()
    last_d=np.full(n,np.inf,float)
    last_rho=np.full(n,np.nan,float)
    monotonic=np.ones(n,bool)
    last_gn=np.full(n,np.nan,float)
    last_inward=np.full(n,np.nan,float)
    status=np.full(n,"MAX_ARCLENGTH",dtype=object)

    # events[i][radius] = accepted first-entry evidence
    events=[{} for _ in range(n)]

    def first_entry_bracket(xa, xb, ra):
        da=float(np.min(np.linalg.norm(A-xa[None,:],axis=1)))
        db=float(np.min(np.linalg.norm(A-xb[None,:],axis=1)))
        if not (da>ra and db<=ra):
            return xb.copy()
        lo=xa.copy(); hi=xb.copy()
        geom_tol=max(atol,rtol*max(1.0,ra))
        for _ in range(64):
            if np.linalg.norm(hi-lo)<=geom_tol:
                break
            mid=0.5*(lo+hi)
            dm=float(np.min(np.linalg.norm(A-mid[None,:],axis=1)))
            if dm<=ra:
                hi=mid
            else:
                lo=mid
        return hi

    for _it in range(max_steps):
        ia=np.flatnonzero(active)
        if len(ia)==0:
            break

        over=total[ia] >= max_arc
        if np.any(over):
            active[ia[over]]=False
            status[ia[over]]="MAX_ARCLENGTH"
            ia=ia[~over]
            if len(ia)==0:
                break

        P=X[ia]
        dmat=np.linalg.norm(A[None,:,:]-P[:,None,:],axis=2)
        nearest=np.argmin(dmat,axis=1)

        try:
            rho0,g0=field.gradient_values(P)
            rho0=np.asarray(rho0,float).reshape(-1)
            g0=np.asarray(g0,float)
            if rho0.shape!=(len(ia),) or g0.shape!=(len(ia),3):
                raise ValueError("BCP batch gradient shape mismatch")
        except Exception as exc:
            active[ia]=False
            status[ia]=f"FIELD_ERROR:{type(exc).__name__}"
            continue

        gn0=np.linalg.norm(g0,axis=1)
        bad=(~np.isfinite(rho0))|(~np.isfinite(gn0))|(gn0<=grad_floor)
        if np.any(bad):
            active[ia[bad]]=False
            status[ia[bad]]="LOW_GRADIENT_UNCERTAIN"
        if np.all(bad):
            continue

        good_idx=ia[~bad]
        Pgood=P[~bad]
        ggood=g0[~bad]
        rhogood=rho0[~bad]

        # Evaluate a Heun predictor/corrector for all surviving lanes.
        hgood=h[good_idx]
        k1=ggood/np.linalg.norm(ggood,axis=1)[:,None]
        xt=Pgood+hgood[:,None]*k1
        try:
            rho1,g1=field.gradient_values(xt)
            rho1=np.asarray(rho1,float).reshape(-1)
            g1=np.asarray(g1,float)
            if rho1.shape!=(len(good_idx),) or g1.shape!=(len(good_idx),3):
                raise ValueError("BCP batch predictor gradient shape mismatch")
        except Exception as exc:
            active[good_idx]=False
            status[good_idx]=f"FIELD_ERROR:{type(exc).__name__}"
            continue

        gn1=np.linalg.norm(g1,axis=1)
        bad1=(~np.isfinite(rho1))|(~np.isfinite(gn1))|(gn1<=grad_floor)
        if np.any(bad1):
            ids_bad=good_idx[bad1]
            hnew=np.maximum(hmin,0.5*h[ids_bad])
            can_retry=hnew < h[ids_bad]
            h[ids_bad[can_retry]]=hnew[can_retry]
            active[ids_bad[~can_retry]]=False
            status[ids_bad[~can_retry]]="LOW_GRADIENT_UNCERTAIN"

        ok1=~bad1
        if not np.any(ok1):
            continue

        ids=good_idx[ok1]
        prev_rho_step={int(gi):float(rv) for gi,rv in zip(ids.tolist(),rhogood[ok1])}
        y=Pgood[ok1]+0.5*h[ids,None]*(
            k1[ok1] + g1[ok1]/gn1[ok1,None]
        )
        defect=0.5*h[ids]*np.linalg.norm(
            g1[ok1]/gn1[ok1,None]-k1[ok1],axis=1
        )
        scale=atol+rtol*np.maximum(
            1.0,
            np.maximum(np.linalg.norm(Pgood[ok1],axis=1),
                       np.linalg.norm(y,axis=1))
        )
        ratio=defect/np.maximum(scale,1e-30)
        accept=ratio<=1.0

        for pos,gi0 in enumerate(ids):
            gi=int(gi0)
            hh=float(h[gi])
            if not accept[pos]:
                factor=max(0.25,0.9*float(ratio[pos])**(-0.5)) if float(ratio[pos])>0 else 0.5
                nh=max(hmin,hh*factor)
                if nh>=hh:
                    nh=0.5*hh
                if nh<=hmin and float(ratio[pos])>1.0:
                    active[gi]=False
                    status[gi]="STEP_FLOOR"
                else:
                    h[gi]=nh
                continue

            rho_old=float(rhogood[ok1][pos])
            rho_new=float(rho1[ok1][pos])
            rho_tol=max(atol,rtol)*max(1.0,abs(rho_old),abs(rho_new))
            if rho_new < rho_old-rho_tol:
                active[gi]=False
                monotonic[gi]=False
                status[gi]="DENSITY_MONOTONICITY_FAILURE"
                continue
            if np.isfinite(last_rho[gi]) and rho_old < last_rho[gi]-rho_tol:
                active[gi]=False
                monotonic[gi]=False
                status[gi]="DENSITY_MONOTONICITY_FAILURE"
                continue

            last_x[gi]=X[gi].copy()
            last_d[gi]=float(np.min(np.linalg.norm(A-X[gi][None,:],axis=1)))
            last_rho[gi]=rho_new
            X[gi]=y[pos]
            total[gi]+=hh
            steps[gi]+=1
            last_gn[gi]=float(np.linalg.norm(g1[ok1][pos]))
            hfactor=2.0 if float(ratio[pos])==0.0 else min(
                2.5,max(0.25,0.9*float(ratio[pos])**(-0.5))
            )
            h[gi]=min(hmax,max(hmin,hh*hfactor))

        # Detect first crossings against all nested event radii using the
        # accepted segment last_x -> X.  This is the key single-pass reduction.
        newly=[]
        for gi in ids.tolist():
            gi=int(gi)
            d_prev=float(last_d[gi])
            d_now=float(np.min(np.linalg.norm(A-X[gi][None,:],axis=1)))
            if not np.isfinite(d_prev):
                d_prev=float(np.min(np.linalg.norm(A-last_x[gi][None,:],axis=1)))
            if d_prev <= d_now and d_now > min_event:
                # Density/trajectory advanced outward or stalled; keep going only
                # if a threshold can still be crossed in a later accepted step.
                pass
            crossed_this=[]
            for ra in radii:
                if ra in events[gi]:
                    continue
                if d_prev > ra and d_now <= ra:
                    xb=first_entry_bracket(last_x[gi],X[gi],ra)
                    crossed_this.append((ra,xb))
            if crossed_this:
                newly.extend((gi,ra,xb) for ra,xb in crossed_this)

        if newly:
            # One batched field call validates all event crossings generated by this
            # step; no scalar point-by-point field calls are needed.
            E=np.vstack([x for _,_,x in newly])
            try:
                erho,eg=field.gradient_values(E)
                erho=np.asarray(erho,float).reshape(-1)
                eg=np.asarray(eg,float)
            except Exception:
                erho=np.full(len(newly),np.nan,float)
                eg=np.full((len(newly),3),np.nan,float)

            for k,(gi,ra,xb) in enumerate(newly):
                gi=int(gi); xx=np.asarray(xb,float)
                gg=np.asarray(eg[k],float)
                rr=float(erho[k]) if k<len(erho) else float("nan")
                if not np.all(np.isfinite(gg)) or not np.isfinite(rr):
                    continue
                distA=np.linalg.norm(A-xx[None,:],axis=1)
                aa=int(np.argmin(distA)); dd=float(distA[aa])
                inward=float(-np.dot(
                    gg,(xx-A[aa])/max(dd,1e-30)
                ))
                direction_ok=bool(
                    np.isfinite(inward) and
                    (np.linalg.norm(gg)<grad_floor or inward>0.0)
                )
                ref=prev_rho_step.get(gi,last_rho[gi])
                density_ok=bool(
                    (not np.isfinite(ref)) or
                    rr>=ref-max(atol,rtol)*max(1.0,abs(ref),abs(rr))
                )
                if direction_ok and density_ok and dd<=ra+max(atol,rtol*max(1.0,ra)):
                    events[gi][float(ra)]={
                        "event_radius":float(ra),"status":"NUCLEAR_EVENT",
                        "atom":aa,"position":xx.tolist(),"gradient_norm":float(np.linalg.norm(gg)),
                        "inward_radial_gradient":float(inward),
                        "monotonic_density":bool(monotonic[gi]),
                        "sphere_crossing_bracketed":True,
                        "steps":int(steps[gi]),"arclength":float(total[gi])
                    }
                    last_inward[gi]=inward

            # Once all required radii are certified, no further trajectory
            # propagation is needed.
            for gi in {int(x[0]) for x in newly}:
                if len(events[gi]) >= len(radii):
                    active[gi]=False
                    status[gi]="NUCLEAR_EVENT"

    out=[]
    for i in range(n):
        att=[dict(events[i][ra]) for ra in radii if ra in events[i]]
        accepted=[a for a in att if a.get("status")=="NUCLEAR_EVENT" and int(a.get("atom",-1))>=0]
        ids_atoms=[int(a["atom"]) for a in accepted]
        # Preserve the prior acceptance contract: at least two event radii,
        # identical nucleus, and density monotonicity.
        if len(accepted)>=2 and len(set(ids_atoms))==1 and all(bool(a.get("monotonic_density",True)) for a in accepted):
            ch=min(accepted,key=lambda a:a["event_radius"])
            z=dict(ch)
            z.update({
                "status":"NUCLEAR",
                "event_convergence_count":len(accepted),
                "tested_event_radii":radii,
                "event_atom":int(z["atom"]),
                "event_certified":True,
                "nested_event_single_pass":True
            })
        else:
            z=dict(accepted[-1] if accepted else {
                "status":str(status[i]),"atom":-1
            })
            z.update({
                "tested_event_radii":radii,
                "event_convergence_count":len(accepted),
                "event_certified":False,
                "nested_event_single_pass":True
            })
        attempts=[]
        for ra in radii:
            ev=events[i].get(ra)
            if ev is not None:
                attempts.append(dict(ev))
        if not attempts:
            attempts.append({
                "event_radius":float(radii[-1]),
                "status":str(status[i]),
                "atom":int(z.get("atom",-1)),
                "steps":int(steps[i]),
                "arclength":float(total[i]),
                "position":X[i].tolist(),
                "min_step":float(hmin),
                "max_step":float(max(h0,hmax)),
                "monotonic_density":bool(monotonic[i]),
                "inward_radial_gradient":None if not np.isfinite(last_inward[i]) else float(last_inward[i]),
                "gradient_norm":None if not np.isfinite(last_gn[i]) else float(last_gn[i]),
                "sphere_crossing_bracketed":False,
                "integrator":"RK2_HEUN_BATCH_NESTED"
            })
        out.append((z,attempts))
    return [x[0] for x in out],[x[1] for x in out]


def _trace_bcp_sides_batch(field, cp_entries, attractors, args):
    """Batch BCP-side trials by offset; stop each successful side before later offsets."""
    configured=sorted(set(float(x) for x in getattr(args,'bcp_connectivity_offsets',[0.005,0.01,0.02,0.04,0.08,0.16]) if float(x)>0.0))
    event_radii=sorted(set(float(x) for x in getattr(args,'bcp_nuclear_event_radii',[0.16,0.08,0.04,0.02]) if float(x)>0.0), reverse=True)
    side_state={(int(bi),float(sgn)):None for bi in range(len(cp_entries)) for sgn in (-1.0,1.0)}
    all_attempts={k:[] for k in side_state}; done=set(); stats={"batch":False,"jobs":0,"batch_calls":0,"fallback":0,"branch_steps":0,"event_attempts":0}
    min_branches=max(2,int(getattr(args,'qtaim_bcp_connectivity_batch_min_branches',2)))
    batch_size=max(2,int(getattr(args,'qtaim_bcp_connectivity_batch_size',32)))
    batch_enabled=bool(getattr(args,'qtaim_bcp_connectivity_batch_enabled',True))
    scalar_fallback=bool(getattr(args,'qtaim_bcp_connectivity_batch_scalar_fallback',True))
    for oi,off in enumerate(configured):
        jobs=[]
        for bi,(cp_pos,direction) in enumerate(cp_entries):
            for sgn in (-1.0,1.0):
                key=(int(bi),float(sgn))
                if key in done: continue
                x0=np.asarray(cp_pos,float)+float(off)*float(sgn)*np.asarray(direction,float)
                jobs.append((key,float(off),x0))
        if not jobs: break
        stats["jobs"] += len(jobs); use_batch=batch_enabled and len(jobs)>=min_branches
        for q0 in range(0,len(jobs),batch_size):
            chunk=jobs[q0:q0+batch_size]; stats["batch_calls"]+=1
            X=np.vstack([j[2] for j in chunk])
            try:
                if use_batch:
                    rr,aa=_trace_bcp_event_batch(field,X,attractors,args,event_radii)
                    stats["batch"]=True
                else:
                    raise RuntimeError("batch_disabled_or_below_minimum")
                if len(rr)!=len(chunk) or len(aa)!=len(chunk): raise ValueError("batch cardinality mismatch")
            except Exception:
                if not scalar_fallback: raise
                stats["fallback"] += len(chunk)
                rr=[]; aa=[]
                for key,offv,x0 in chunk:
                    r,a=_trace_bcp_event(field,x0,attractors,args,event_radii); rr.append(r); aa.append(a)
            for (key,offv,x0),r,a in zip(chunk,rr,aa):
                r=dict(r); r.update({'offset':float(offv),'start':np.asarray(x0,float).tolist(),'event_attempts':a})
                all_attempts[key].extend(a)
                stats["branch_steps"] += int(r.get('steps',0) or 0); stats["event_attempts"] += len(a)
                side_state[key]=r
                if r.get('status')=='NUCLEAR' and r.get('event_certified',False): done.add(key)
    # A side that exhausted every offset has its final (largest-offset) result.
    return side_state,stats


def verify_bcp_connectivity(field, cps, mol, args):
    """Verify BCP bond paths through explicit gradient-ascent evidence, batch-first."""
    nuclei=np.asarray(mol.atom_coords(),float)
    attractors,registry=_qtaim_build_nuclear_attractor_registry(
        cps,mol,args,strict=bool(getattr(args,"strict",False))
    )
    diagnostics=[]; t0=time.perf_counter(); n_bcp=0; connected_count=0
    entries=[]
    for cp in cps:
        if cp.cp_type!="BCP": continue
        eig=np.asarray(cp.eigenvalues,float); vec=np.asarray(cp.eigenvectors,float)
        if eig.size!=3 or vec.shape!=(3,3): entries.append((cp,None,"INVALID_HESSIAN")); continue
        pos_index=int(np.argmax(eig)); e3=np.asarray(vec[:,pos_index],float); nrm=np.linalg.norm(e3)
        if not np.isfinite(nrm) or nrm<=0.0: entries.append((cp,None,"INVALID_BCP_AXIS")); continue
        e3=e3/nrm; entries.append((cp,e3,None))
    valid_entries=[(cp,e3) for cp,e3,err in entries if err is None]; batch_final,bmeta=_trace_bcp_sides_batch(field,[(cp.position,e3) for cp,e3 in valid_entries],attractors,args)
    for cp,e3,err in entries:
        n_bcp+=1
        if err is not None:
            diagnostics.append({"position":cp.position,"status":err}); continue
        vi=next(i for i,(c,_) in enumerate(valid_entries) if c is cp)
        sides=[batch_final.get((vi,-1.0),{"status":"NO_BATCH_RESULT","atom":-1,"event_certified":False}),batch_final.get((vi,1.0),{"status":"NO_BATCH_RESULT","atom":-1,"event_certified":False})]
        atoms=[int(s["atom"]) for s in sides if s.get("status")=="NUCLEAR" and s.get("event_certified",False) and s.get("atom",-1)>=0]
        connected=(len(atoms)==2 and atoms[0]!=atoms[1])
        if connected: cp.atoms=(min(atoms),max(atoms)); connected_count+=1
        candidates=_bcp_candidate_pair(np.asarray(cp.position),nuclei)
        diagnostics.append({"position":cp.position,"eigenvalues":eig.tolist(),"positive_curvature_index":int(np.argmax(eig)),"positive_curvature_eigenvector":e3.tolist(),"geometric_pair_candidates":[{"distance_to_segment":float(a),"i":int(i),"j":int(j),"fraction":float(t),"bond_length":float(d)} for a,i,j,t,d in candidates[:6]],"endpoint_authority":"CANONICAL_NACP","endpoint_selection":"GRADIENT_ASCENT_FIRST_EVENT","nuclear_attractor_registry":registry,"sides":sides,"connected":bool(connected),"atoms":list(cp.atoms) if cp.atoms is not None else None})
    elapsed=time.perf_counter()-t0
    log(f"QTAIM BCP connectivity summary: bcps={n_bcp} connected={connected_count}/{n_bcp} branch_steps={int(bmeta.get('branch_steps',0))} event_attempts={int(bmeta.get('event_attempts',0))} wall={elapsed:.3f}s integrator=RK2_HEUN_BATCH batch_first={bool(bmeta.get('batch',False))} scalar_fallback={int(bmeta.get('fallback',0))} batch_calls={int(bmeta.get('batch_calls',0))}","QTAIM" if connected_count==n_bcp else "WARN")
    return diagnostics
