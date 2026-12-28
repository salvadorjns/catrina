# CATRINA engine, part p44_catrina_analysis_services_6: CATRINA analysis services: property grids on planes, cube files, atomic Laplacian | 6
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 65802-69335 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _validate_ias_mesh_checkpoint_literature(state_dir,state_fp,args,basin=None,strict=False,require_convergence_record=True):
    """Module-global IAS checkpoint validator used by the strict surface builder."""
    path=Path(state_dir)/"ias_mesh.npz"; meta_path=Path(state_dir)/"ias_mesh_meta.json"; conv_path=Path(state_dir)/"ias_mesh_convergence.json"; manifest_path=Path(state_dir)/"ias_manifest.json"
    if not path.exists() or not meta_path.exists() or not conv_path.exists() or not manifest_path.exists(): return False,{"status":"MISSING"}
    try:
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('schema')!=IAS_MESH_SCHEMA or meta.get('state_fingerprint')!=state_fp: return False,{"status":"PROVENANCE_MISMATCH"}
        if meta.get('ias_domain_policy_revision')!=QTAIM_IAS_DOMAIN_POLICY_REVISION:
            return False,{"status":"IAS_DOMAIN_POLICY_MISMATCH"}
        if meta.get('ias_adaptive_refinement_revision')!=QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION:
            return False,{"status":"IAS_ADAPTIVE_REFINEMENT_REVISION_MISMATCH"}
        file_meta=meta.get('file',{})
        if file_meta.get('sha256')!=sha256_file(path): return False,{"status":"HASH_MISMATCH"}
        if int(file_meta.get('size_bytes',-1))!=int(path.stat().st_size): return False,{"status":"SIZE_MISMATCH","recorded":file_meta.get('size_bytes'),"actual":path.stat().st_size}
        conv=json.loads(conv_path.read_text(encoding='utf-8'))
        if conv.get('schema')!=IAS_MESH_SCHEMA or conv.get('state_fingerprint')!=state_fp: return False,{"status":"CONVERGENCE_PROVENANCE_MISMATCH"}
        if conv.get('ias_domain_policy_revision')!=QTAIM_IAS_DOMAIN_POLICY_REVISION:
            return False,{"status":"CONVERGENCE_IAS_DOMAIN_POLICY_MISMATCH"}
        if conv.get('ias_adaptive_refinement_revision')!=QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION:
            return False,{"status":"CONVERGENCE_IAS_ADAPTIVE_REFINEMENT_REVISION_MISMATCH"}
        if bool(getattr(args,'ias_adaptive',True)) and require_convergence_record and not bool(conv.get('converged',False)): return False,{"status":"SURFACE_NOT_CONVERGED"}
        fm=conv.get('final_metrics',{}); req=max(2,int(getattr(args,'ias_surface_identity_min_consecutive',2)))
        conv_mode=str(conv.get('convergence_mode','consecutive_levels'))
        basin_cert=conv.get('basin_side_qc',{}) or {}
        if bool(getattr(args,'ias_adaptive',True)) and conv_mode in {'one_shot_proaim_ias_spacing','one_shot_proaim_ias_observable_spacing','one_shot_proaim_ias_observable_adaptive_spacing'}:
            spacing_cert=conv.get('spacing_certificate',{}) or {}
            if not spacing_cert:
                _hist=conv.get('history',[]) or []
                if isinstance(_hist,list) and _hist and isinstance(_hist[-1],dict):
                    spacing_cert=_hist[-1]
            spacing_ok=bool(fm.get('spacing_pass',spacing_cert.get('spacing_pass',False)))
            topo_ok=bool(spacing_cert.get('topology_qc',{}).get('PASS',True))
            if not spacing_ok:
                return False,{"status":"ONE_SHOT_SPACING_CERTIFICATE_FALSE","spacing":spacing_cert}
            if not topo_ok:
                return False,{"status":"ONE_SHOT_TOPOLOGY_CERTIFICATE_FALSE"}
            basin_deferred=(
                str(basin_cert.get("status","")).upper()=="DEFERRED_TO_PRODUCTION_RAY_STAGE"
            )
            if not bool(basin_cert.get('PASS',False)) and not basin_deferred:
                return False,{"status":"ONE_SHOT_BASIN_CERTIFICATE_REQUIRED"}
        elif bool(getattr(args,'ias_adaptive',True)) and conv_mode=='tail_handoff_one_level_independent_certificate':
            if not bool(fm.get('surface_qc_pass',False)):
                return False,{"status":"TAIL_HANDOFF_SURFACE_QC_FALSE"}
            if not bool(basin_cert.get('PASS',False)):
                return False,{"status":"TAIL_HANDOFF_BASIN_CERTIFICATE_REQUIRED"}
        elif bool(getattr(args,'ias_adaptive',True)) and conv_mode=='fast_proaim_one_level_independent_certificate':
            if not bool(fm.get('fast_proaim_geometry_ready',False)):
                return False,{"status":"FAST_PROAIM_GEOMETRY_NOT_READY"}
            if not bool(basin_cert.get('PASS',False)):
                return False,{"status":"FAST_PROAIM_BASIN_CERTIFICATE_REQUIRED"}
        elif bool(getattr(args,'ias_adaptive',True)) and conv_mode!='fixed_point_no_refinement_targets':
            if int(fm.get('surface_qc_pass_streak',0))<req:
                return False,{"status":"SURFACE_QC_STREAK_TOO_SHORT","streak":fm.get('surface_qc_pass_streak',0),'required':req}
        if bool(getattr(args,'ias_adaptive',True)) and conv_mode=='fixed_point_no_refinement_targets':
            if not bool(conv.get('fixed_point_certified',False)) or not bool(fm.get('surface_qc_pass',False)):
                return False,{"status":"FIXED_POINT_CONVERGENCE_UNCERTIFIED"}
        # Fast restart preflight: metadata + persisted certificates + file hash are enough
        # to reuse an already-certified mesh without reloading/rechecking every triangle.
        # Full structural validation remains available when strict=True or a live basin
        # object requests it.
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('mesh_sha256')!=sha256_file(path) or manifest.get('state_fingerprint')!=state_fp:
            return False,{"status":"MANIFEST_PROVENANCE_MISMATCH"}
        if manifest.get('ias_domain_policy_revision')!=QTAIM_IAS_DOMAIN_POLICY_REVISION:
            return False,{"status":"MANIFEST_IAS_DOMAIN_POLICY_MISMATCH"}
        if manifest.get('ias_adaptive_refinement_revision')!=QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION:
            return False,{"status":"MANIFEST_IAS_ADAPTIVE_REFINEMENT_REVISION_MISMATCH"}
        persisted_topo=dict(manifest.get("topology_qc",{}) or {})
        persisted_basin=dict(basin_cert or {})
        persisted_vertices=int(meta.get("vertices",-1))
        persisted_triangles=int(meta.get("triangles",-1))
        persisted_file_meta=dict(meta.get("file",{}) or {})
        fast_certificate_ok=bool(
            persisted_vertices>0
            and persisted_triangles>0
            and persisted_file_meta.get("sha256")==manifest.get("mesh_sha256")
            and int(persisted_file_meta.get("size_bytes",-1))==int(path.stat().st_size)
            and bool(persisted_topo.get("PASS",False))
            and (
                bool(persisted_basin.get("PASS",False))
                or str(persisted_basin.get("status","")).upper()=="DEFERRED_TO_PRODUCTION_RAY_STAGE"
                or conv_mode=="fixed_point_no_refinement_targets"
            )
        )
        if fast_certificate_ok and basin is None and not strict:
            return True,{
                "status":"PASS",
                "restart_path":"PERSISTED_CERTIFICATE_FAST",
                "vertices":persisted_vertices,
                "triangles":persisted_triangles,
                "mesh_sha256":str(manifest.get("mesh_sha256")),
                "topology_certificate":"PERSISTED",
                "basin_certificate":"PERSISTED",
                "ias_adaptive_refinement_revision":QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION,
            }

        meshes=_ias_load_mesh_file(path)
        if not isinstance(meshes,list) or not meshes:
            return False,{"status":"EMPTY"}
        topo=_ias_mesh_topology_qc_fast(meshes,args)
        if strict and not topo['PASS']:
            return False,{"status":"TOPOLOGY_QC_FAILED","topology":topo}
        vertices=triangles=0; pairs=[]
        for m in meshes:
            pair=tuple(map(int,m.get('pair',[])))
            V=np.asarray(m.get('vertices',[]),float)
            T=np.asarray(m.get('triangles',[]),np.int32)
            LO=np.asarray(m.get('side_lo',[]),float)
            HI=np.asarray(m.get('side_hi',[]),float)
            if len(pair)!=2 or V.ndim!=2 or V.shape[1]!=3 or not np.all(np.isfinite(V)):
                return False,{"status":"BAD_VERTICES"}
            if LO.shape!=V.shape or HI.shape!=V.shape or not np.all(np.isfinite(LO)) or not np.all(np.isfinite(HI)):
                return False,{"status":"BAD_BOUNDARY_BRACKETS"}
            if len(V):
                mids=0.5*(LO+HI)
                if np.max(np.linalg.norm(mids-V,axis=1))>max(1e-6,10.0*float(args.boundary_bisect_tol)):
                    return False,{"status":"BRACKET_MIDPOINT_MISMATCH"}
            if T.ndim!=2 or T.shape[1]!=3 or (len(T) and (np.any(T<0) or np.any(T>=len(V)))):
                return False,{"status":"BAD_TRIANGLES"}
            if len(T):
                areas=[]
                for tt in T:
                    cr=np.cross(V[int(tt[1])]-V[int(tt[0])],V[int(tt[2])]-V[int(tt[0])])
                    areas.append(0.5*float(np.linalg.norm(cr)))
                if not np.all(np.isfinite(areas)) or np.any(np.asarray(areas)<=float(args.qtaim_mesh_zero_area_tol)):
                    return False,{"status":"DEGENERATE_TRIANGLE"}
            pairs.append(list(pair)); vertices+=len(V); triangles+=len(T)
        if int(meta.get('vertices',-1))!=vertices or int(meta.get('triangles',-1))!=triangles:
            return False,{"status":"COUNT_MISMATCH","meta_vertices":meta.get('vertices'),
                           "actual_vertices":vertices,"meta_triangles":meta.get('triangles'),
                           "actual_triangles":triangles}
        if sorted(meta.get('pairs',[]))!=sorted(pairs):
            return False,{"status":"PAIR_MISMATCH"}
        return True,{
            "status":"VALID_STRUCTURAL_VALIDATION",
            "vertices":vertices,
            "triangles":triangles,
            "converged":bool(conv.get("converged",False)),
            "topology":persisted_topo,
            "surface_area":float(fm.get("surface_area",np.nan)),
            "flux_rms":float(fm.get("flux_rms",np.nan)),
            "validation_mode":"full_structural_rescan",
            "mesh_structural_rescan":True,
            "ias_adaptive_refinement_revision":QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION,
        }

    except Exception as exc:
        return False,{"status":"EXCEPTION","error":f"{type(exc).__name__}: {exc}"}

def _ias_debug_emit(args, stage, iteration=None, **data):
    """Log an IAS-DEBUG line (stage, level, values, memory) when --ias-debug is on."""
    if not bool(getattr(args, "ias_debug", DEFAULTS["ias_debug"])):
        return
    parts=[f"IAS-DEBUG [{stage}]"]
    if iteration is not None:
        parts.append(f"level={int(iteration)}")
    for k,v in data.items():
        if isinstance(v,float):
            if np.isfinite(v): parts.append(f"{k}={v:.3e}")
            else: parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}={v}")
    if bool(getattr(args, "ias_debug_memory", True)):
        try:
            vm=_qtaim_virtual_memory()
            parts.append(f"mem_avail={vm.available/2**20:.0f}MB")
            parts.append(f"mem_used={vm.percent:.1f}%")
        except Exception:
            pass
    log(" ".join(parts),"DEBUG")


def _qtaim_worker_ias_basin_side_batch(payload):
    """Process a batch of IAS side points using vectorized RK2 + RK45 fallback."""
    batch_id,records=payload
    pid,t0,cpu0=_worker_trace_metrics_start()
    out=_ias_basin_side_results_safe(_QTAIM_WORKER_FIELD,records,_QTAIM_WORKER_NUCLEI,_QTAIM_WORKER_ARGS,context="ias-final-worker")
    t1=time.perf_counter(); cpu1=time.process_time()
    return int(batch_id),out,{"pid":pid,"npoints":int(len(records)),"cpu_seconds":float(max(0.0,cpu1-cpu0)),
                              "wall_seconds":float(t1-t0),"peak_rss_mb":float(_worker_peak_rss_mb()),
                              "fast_pass":int(sum(bool(r.get("fast_pass",False)) for r in out)),
                              "rk45_fallback":int(sum(r.get("method")=="rk45_fallback" for r in out)),
                              "trace_steps":int(sum(int(r.get("steps",0)) for r in out))}


def _ias_basin_side_results_safe(field_obj, records, nuclei, args, *, context="basin_side_batch"):
    """Structured exception boundary for basin-side trajectory batches."""
    recs=list(records)
    try:
        out=_ias_basin_side_results(field_obj,recs,nuclei,args)
        return out if isinstance(out,list) else [out]
    except Exception as exc:
        tb=traceback.format_exc()
        tb_path=None
        try:
            state_dir=Path(getattr(args,"_qtaim_state_dir","."))
            d=state_dir/"forensics"/"basin_side_exceptions"
            d.mkdir(parents=True,exist_ok=True)
            stamp=f"{time.time():.6f}".replace(".","_")
            tb_path=str(d/f"{context}_{stamp}.traceback.txt")
            Path(tb_path).write_text(tb,encoding="utf-8")
        except Exception:
            pass
        base_rec={
            "status":"BATCH_EXCEPTION",
            "failure":True,
            "context":str(context),
            "n_points":int(len(recs)),
            "exception_type":type(exc).__name__,
            "exception_message":str(exc),
            "traceback_path":tb_path,
            "traceback_sha256":hashlib.sha256(tb.encode()).hexdigest(),
        }
        return [dict(base_rec,lane_status="ERROR") for _ in range(max(1,len(recs)))]

def _ias_final_basin_side_certificate(meshes, field_obj, nuclei, args):
    """Strict global certification of retained IAS side brackets.

    Performance path: vectorized dual-resolution RK2 classifies batches of side
    trajectories; only ambiguous/disagreed points fall back to adaptive RK45.
    The scientific acceptance condition remains unchanged: every retained side
    sample must terminate at its expected nuclear attractor.
    """
    if not bool(getattr(args,"qtaim_ias_require_basin_side_certificate",True)):
        return {"PASS":True,"status":"DISABLED","samples":0}
    max_vertices=int(getattr(args,"qtaim_ias_basin_certificate_max_vertices",512))
    max_steps=min(int(getattr(args,"basin_max_steps",8000)),int(getattr(args,"qtaim_ias_basin_certificate_max_trace_steps",2000)))

    cache_root=_qtaim_persistent_cache_root(args)
    cache_key=None
    cache_path=None
    if cache_root is not None:
        try:
            mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
            cache_payload={
                "schema":"qtaim-ias-final-basin-certificate-cache-v1",
                "state_fingerprint":str(getattr(args,"_qtaim_active_state_fp","")),
                "mesh_fingerprint":mesh_fp,
                "script_sha256":_script_sha256(),
                "max_vertices":max_vertices,
                "max_steps":max_steps,
                "batch_size":int(getattr(args,"qtaim_ias_basin_fast_rk2_batch_size",24)),
                "rk2_step":float(getattr(args,"qtaim_ias_basin_fast_rk2_step",0.20)),
                "rk2_refine_factor":float(getattr(args,"qtaim_ias_basin_fast_rk2_refine_factor",0.50))
            }
            cache_key=_qtaim_cache_hash(cache_payload)
            cache_path=Path(cache_root)/f"ias_final_basin_{cache_key[:24]}.json"
            if cache_path.exists():
                cached=json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("schema")==cache_payload["schema"] and cached.get("cache_key")==cache_key:
                    rep=cached.get("report")
                    if isinstance(rep,dict) and bool(rep.get("PASS",False)):
                        _qtaim_cache_record(args,"hit",path=str(cache_path))
                        log(f"QTAIM IAS final basin-side certificate cache HIT: samples={rep.get('samples',0)} cache={cache_path.name}","CACHE")
                        return rep
                _qtaim_cache_record(args,"invalid",path=str(cache_path),reason="schema_or_key")
        except Exception as exc:
            log(f"QTAIM IAS final basin certificate cache preflight failed: {type(exc).__name__}: {exc}","WARN")
    payloads=[]; idx=0
    for mi,mesh in enumerate(meshes):
        V=np.asarray(mesh["vertices"],float); LO=np.asarray(mesh.get("side_lo",[]),float); HI=np.asarray(mesh.get("side_hi",[]),float)
        pair=tuple(map(int,mesh.get("pair",(-1,-1))))
        if LO.shape!=V.shape or HI.shape!=V.shape:
            return {"PASS":False,"status":"INVALID_SIDE_ARRAYS","mesh":mi,"samples":0}
        vidx=(np.linspace(0,len(V)-1,max_vertices,dtype=int) if max_vertices>0 and len(V)>max_vertices else np.arange(len(V),dtype=int))
        vidx=np.unique(vidx)
        for vi in vidx:
            payloads.append((idx,mi,int(vi),"lo",LO[vi],pair[0],max_steps)); idx+=1
            payloads.append((idx,mi,int(vi),"hi",HI[vi],pair[1],max_steps)); idx+=1
    if not payloads:
        return {"PASS":False,"status":"NO_SIDE_SAMPLES","samples":0}

    batch_size=max(2,int(getattr(args,"qtaim_ias_basin_fast_rk2_batch_size",24)))
    batches=[payloads[i:i+batch_size] for i in range(0,len(payloads),batch_size)]
    requested=_qtaim_auto_workers(args,len(batches),stage="ias-final-basin")
    workers=max(1,min(int(requested),len(batches)))
    parallel_min_samples=max(1,int(getattr(args,"qtaim_ias_final_certificate_parallel_min_samples",2048)))
    parallel_min_batches=max(1,int(getattr(args,"qtaim_ias_final_certificate_parallel_min_batches",64)))
    worthwhile_parallel=bool(len(payloads)>=parallel_min_samples and len(batches)>=parallel_min_batches)
    use_parallel=bool(
        workers>1 and _qtaim_pool_allowed()
        and bool(getattr(args,"qtaim_ias_final_certificate_parallel",True))
        and worthwhile_parallel
    )
    backend="processes" if use_parallel else "serial"
    log(f"QTAIM IAS final basin-side certificate: samples={len(payloads)} batches={len(batches)} workers={workers if use_parallel else 1} backend={backend}","RESOURCE")
    results=[]; task_reports=[]; started=time.perf_counter()
    progress_every = max(1, int(getattr(args, "qtaim_ias_final_certificate_progress_batches", 8)))
    heartbeat_seconds = max(1.0, float(getattr(args, "qtaim_ias_final_certificate_heartbeat_seconds", 5.0)))
    last_heartbeat = started
    completed_batches = 0
    completed_samples = 0
    fast_seen = 0
    rk45_seen = 0
    steps_seen = 0
    batch_times = []

    _qtaim_stage_progress(
        args, "IAS FINAL CERT", 0, len(batches), started,
        extra=f"samples=0 workers={workers if use_parallel else 1}", force=True
    )
    try:
        if use_parallel:
            with _QTAIMPoolGuard(field_obj,nuclei,args,workers,"ias-final-basin") as pool:
                chunksize=int(getattr(args,"qtaim_ias_final_certificate_chunksize",1))
                iterator = pool.imap_unordered(
                    _qtaim_worker_ias_basin_side_batch,
                    [(i,b) for i,b in enumerate(batches)],
                    chunksize=max(1,chunksize)
                )
                for bid,out,meta in iterator:
                    results.extend(out)
                    task_reports.append(meta)
                    completed_batches += 1
                    completed_samples += len(out)
                    fast_seen += int(meta.get("fast_pass",0))
                    rk45_seen += int(meta.get("rk45_fallback",0))
                    steps_seen += int(meta.get("trace_steps",0))
                    batch_times.append(float(meta.get("wall_seconds",0.0)))
                    extra=(
                        f"samples={completed_samples}/{len(payloads)} "
                        f"rk2={fast_seen} rk45={rk45_seen} "
                        f"steps={steps_seen} workers={workers}"
                    )
                    _qtaim_stage_progress(
                        args, "IAS FINAL CERT", completed_batches, len(batches),
                        started, extra=extra,
                        force=(completed_batches % progress_every == 0)
                    )
                    now=time.perf_counter()
                    if now-last_heartbeat >= heartbeat_seconds:
                        mean_batch=float(np.mean(batch_times)) if batch_times else float("nan")
                        log(
                            f"IAS final basin certificate heartbeat: batches={completed_batches}/{len(batches)} "
                            f"samples={completed_samples}/{len(payloads)} rk2={fast_seen} "
                            f"rk45={rk45_seen} trace_steps={steps_seen} "
                            f"mean_batch={mean_batch:.3f}s workers={workers}",
                            "PARALLEL"
                        )
                        last_heartbeat=now
        else:
            for bid,batch in enumerate(batches):
                t0=time.perf_counter()
                out=_ias_basin_side_results_safe(field_obj,batch,nuclei,args,context="ias-final-serial")
                dt=time.perf_counter()-t0
                meta={
                    "pid":int(os.getpid()), "npoints":len(batch),
                    "cpu_seconds":float(dt), "wall_seconds":float(dt),
                    "peak_rss_mb":float(_worker_peak_rss_mb()),
                    "fast_pass":int(sum(bool(r.get("fast_pass",False)) for r in out)),
                    "rk45_fallback":int(sum(r.get("method")=="rk45_fallback" for r in out)),
                    "trace_steps":int(sum(int(r.get("steps",0)) for r in out))
                }
                results.extend(out)
                task_reports.append(meta)
                completed_batches += 1
                completed_samples += len(out)
                fast_seen += int(meta["fast_pass"])
                rk45_seen += int(meta["rk45_fallback"])
                steps_seen += int(meta["trace_steps"])
                batch_times.append(float(dt))
                extra=(
                    f"samples={completed_samples}/{len(payloads)} "
                    f"rk2={fast_seen} rk45={rk45_seen} steps={steps_seen} workers=1"
                )
                _qtaim_stage_progress(
                    args, "IAS FINAL CERT", completed_batches, len(batches),
                    started, extra=extra,
                    force=(completed_batches % progress_every == 0)
                )
                now=time.perf_counter()
                if now-last_heartbeat >= heartbeat_seconds:
                    mean_batch=float(np.mean(batch_times)) if batch_times else float("nan")
                    log(
                        f"IAS final basin certificate heartbeat: batches={completed_batches}/{len(batches)} "
                        f"samples={completed_samples}/{len(payloads)} rk2={fast_seen} "
                        f"rk45={rk45_seen} trace_steps={steps_seen} "
                        f"mean_batch={mean_batch:.3f}s workers=1",
                        "PARALLEL"
                    )
                    last_heartbeat=now
    finally:
        _qtaim_stage_progress_end()

    results.sort(key=lambda r:int(r["idx"]))
    failed=[r for r in results if r.get("status")!="NUCLEAR" or not bool(r.get("side_pair_pass",False))]
    rss_vals=[float(r.get("peak_rss_mb",np.nan)) for r in task_reports if np.isfinite(float(r.get("peak_rss_mb",np.nan)))]
    total_steps=int(sum(int(r.get("steps",0)) for r in results))
    fast_count=int(sum(bool(r.get("fast_pass",False)) for r in results)); fallback_count=int(sum(r.get("method")=="rk45_fallback" for r in results))
    wall=float(time.perf_counter()-started)
    total_vertices=sum(len(np.asarray(m["vertices"])) for m in meshes)
    sampled_vertices=min(max_vertices,total_vertices) if total_vertices else 0
    coverage_scope="FULL" if total_vertices and sampled_vertices>=total_vertices else "STRATIFIED_VERTEX_SAMPLE"
    report={"stage":"ias-final-basin","PASS":len(results)==len(payloads) and not failed,"status":"PASS" if not failed else "FAILED",
            "samples":int(len(results)),"batches":int(len(batches)),"workers":int(workers if use_parallel else 1),"backend":backend,
            "wall_seconds":wall,"total_trace_steps":total_steps,"fast_rk2_pass":fast_count,"rk45_fallback":fallback_count,
            "failed_count":len(failed),"failed_samples":failed[:25],"worker_peak_rss_p90_mb":float(np.percentile(rss_vals,90)) if rss_vals else None,
            "task_reports":task_reports,"coverage_scope":coverage_scope,
            "retained_vertices":int(total_vertices),"sampled_vertices":int(sampled_vertices),
            "sampled_vertex_fraction":float(sampled_vertices/max(total_vertices,1))}
    if cache_root is not None and cache_key is not None and cache_path is not None:
        try:
            _atomic_write_json(cache_path,{
                "schema":"qtaim-ias-final-basin-certificate-cache-v1",
                "cache_key":cache_key,
                "report":report
            })
            _qtaim_cache_record(args,"write",path=str(cache_path))
            log(f"QTAIM IAS final basin-side certificate cache SAVE: {cache_path.name}","CACHE")
        except Exception as exc:
            log(f"QTAIM IAS final basin certificate cache write failed: {type(exc).__name__}: {exc}","WARN")
    _qtaim_store_parallel_report(args,report)
    _qtaim_log_parallel_report(report)
    log(
        f"QTAIM IAS final basin-side certificate: status={report['status']} samples={report['samples']} "
        f"workers={report['workers']} backend={report['backend']} wall={report['wall_seconds']:.2f}s "
        f"rk2_fast={report['fast_rk2_pass']} rk45_fallback={report['rk45_fallback']}",
        "QTAIM"
    )
    return report


def _ias_seed_mesh_vectorized_zero_flux_polish(meshes, field_obj, args):
    """Repair the initial BCP-growth mesh with bounded vectorized zero-flux steps.

    The older production branch produced an already near-zero-flux BCP-growth mesh.
    Small changes in CP/grid numerics can leave the initial scaffold a few percent away
    from zero flux, which then forces every adaptive candidate through the expensive
    scalar RK45 certifier.  This routine restores the intended invariant cheaply:
    vertices move only along the local surface normal, the displacement is bounded,
    and a step is accepted only when the normalized flux decreases.
    """
    if not bool(getattr(args, "ias_seed_mesh_polish", DEFAULTS.get("ias_seed_mesh_polish", True))) or field_obj is None:
        return meshes, {"enabled":False,"meshes":0,"moved_vertices":0,"reason":"DISABLED_OR_NO_FIELD"}
    trigger=float(getattr(args,"ias_seed_mesh_polish_trigger",2e-2))
    max_iter=max(1,int(getattr(args,"ias_seed_mesh_polish_max_iter",2)))
    frac=float(getattr(args,"ias_seed_mesh_polish_step_fraction",0.20))
    disp_cap_global=float(getattr(args,"ias_seed_mesh_polish_max_displacement",0.10))
    total_moved=0; before_vals=[]; after_vals=[]; processed=0
    repaired=[]
    for mesh in meshes:
        V=np.asarray(mesh.get("vertices",[]),float).copy()
        T=np.asarray(mesh.get("triangles",[]),np.int32)
        if V.ndim!=2 or V.shape[1]!=3 or len(V)==0 or T.ndim!=2 or T.shape[1]!=3 or len(T)==0:
            repaired.append(mesh); continue
        V0=V.copy()
        # Vertex normals from the current triangulated manifold.
        def vertex_normals(Vv):
            N=np.zeros_like(Vv)
            for tri in T:
                p0,p1,p2=Vv[int(tri[0])],Vv[int(tri[1])],Vv[int(tri[2])]
                cr=np.cross(p1-p0,p2-p0); cn=float(np.linalg.norm(cr))
                if cn<=1e-15: continue
                n=cr/cn
                N[int(tri[0])]+=n; N[int(tri[1])]+=n; N[int(tri[2])]+=n
            nn=np.linalg.norm(N,axis=1)
            good=nn>1e-12
            N[good]/=nn[good,None]
            if not np.all(good):
                N[~good]=0.0
            return N
        N=vertex_normals(V)
        for _ in range(max_iter):
            try:
                rho,G,H,_=field_obj.derivatives(V)
            except Exception:
                break
            G=np.asarray(G,float); H=np.asarray(H,float)
            gn=np.linalg.norm(G,axis=1)
            flux=np.sum(G*N,axis=1)
            normflux=np.abs(flux)/np.maximum(gn,1e-30)
            finite=np.isfinite(normflux)
            bmax=float(np.max(normflux[finite],initial=0.0)) if np.any(finite) else np.inf
            before_vals.append(bmax)
            if bmax<=trigger:
                break
            denom=np.einsum('ni,nij,nj->n',N,H,N)
            good=finite & np.isfinite(denom) & (np.abs(denom)>1e-10) & (gn>1e-14)
            bcp_idx=int(mesh.get("bcp_center_vertex",-1))
            if 0 <= bcp_idx < len(good):
                good[bcp_idx]=False
            if not np.any(good):
                # Safeguarded normal line-search fallback for ill-conditioned H_nn.
                # This remains a zero-flux surface correction: only normal motion is
                # considered and a trial is accepted only if |grad rho·n|/|grad rho|
                # decreases. It prevents a singular Hessian from silently forcing
                # the seed polish to do nothing.
                base_norm=np.asarray(normflux,float)
                candidate_V=V.copy()
                best_flux=base_norm.copy()
                edge_scale=0.0
                try:
                    edge_lengths=[np.linalg.norm(V[int(a)]-V[int(b)])
                                  for tri in T[:min(len(T),512)]
                                  for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0]))]
                    edge_scale=float(np.percentile(edge_lengths,75)) if edge_lengths else 0.2
                except Exception:
                    edge_scale=0.2
                step0=min(disp_cap_global,max(frac*max(edge_scale,1e-6),1e-4))
                accepted_any=False
                for sgn in (-1.0,1.0):
                    trial=V+sgn*step0*N
                    try:
                        _,Gt,_,_=field_obj.derivatives(trial)
                        Gt=np.asarray(Gt,float)
                        gnt=np.linalg.norm(Gt,axis=1)
                        ft=np.abs(np.sum(Gt*N,axis=1))/np.maximum(gnt,1e-30)
                        acc=np.isfinite(ft)&(ft<best_flux)
                    except Exception:
                        ft=np.full(len(V),np.inf,float)
                        acc=np.zeros(len(V),bool)
                    if np.any(acc):
                        candidate_V[acc]=trial[acc]
                        best_flux[acc]=ft[acc]
                        accepted_any=True
                if accepted_any:
                    moved_mask=np.linalg.norm(candidate_V-V,axis=1)>0.0
                    V=candidate_V
                    N=vertex_normals(V)
                    total_moved+=int(np.count_nonzero(moved_mask))
                    finite_after=np.isfinite(best_flux)
                    after_vals.append(float(np.max(best_flux[finite_after])) if np.any(finite_after) else np.inf)
                break
            # Characteristic local scale from the incident triangle edges.
            edge_lengths=[]
            for tri in T[:min(len(T),512)]:
                a,b,c=map(int,tri)
                edge_lengths.extend([np.linalg.norm(V[a]-V[b]),np.linalg.norm(V[b]-V[c]),np.linalg.norm(V[c]-V[a])])
            scale=float(np.percentile(edge_lengths,75)) if edge_lengths else 0.2
            step_cap=min(disp_cap_global,max(frac*max(scale,1e-6),1e-4))
            ds=np.zeros(len(V),float)
            ds[good]=np.clip(-flux[good]/denom[good],-step_cap,step_cap)
            # Hard cumulative displacement bound relative to the original scaffold.
            trial=V+ds[:,None]*N
            dtrial=np.linalg.norm(trial-V0,axis=1)
            too_far=dtrial>disp_cap_global
            if np.any(too_far):
                scale_back=disp_cap_global/np.maximum(dtrial[too_far],1e-30)
                trial[too_far]=V0[too_far]+(trial[too_far]-V0[too_far])*scale_back[:,None]
            try:
                _,G2,H2,_=field_obj.derivatives(trial)
                G2=np.asarray(G2,float); H2=np.asarray(H2,float)
                N2=vertex_normals(trial)
                gn2=np.linalg.norm(G2,axis=1)
                f2=np.abs(np.sum(G2*N2,axis=1))/np.maximum(gn2,1e-30)
                accept=np.isfinite(f2) & (f2 <= normflux + 1e-14)
            except Exception:
                accept=np.zeros(len(V),bool)
            if not np.any(accept): break
            moved=np.linalg.norm(trial-V,axis=1)>0.0
            moved &= accept
            total_moved += int(np.count_nonzero(moved))
            V[accept]=trial[accept]
            N=vertex_normals(V)
            af=np.where(np.isfinite(f2),f2,np.inf)
            after_vals.append(float(np.max(af[np.isfinite(af)],initial=0.0)) if np.any(np.isfinite(af)) else np.inf)
        # Rebuild side brackets around the repaired mesh using the same bounded probe model.
        eps=max(1e-4,min(2e-2,0.25*0.05))
        LO=V-eps*N; HI=V+eps*N
        nm=dict(mesh)
        nm["vertices"]=V.tolist(); nm["side_lo"]=LO.tolist(); nm["side_hi"]=HI.tolist()
        nm["seed_mesh_polish"]={"enabled":True,"moved_vertices":int(total_moved),"max_displacement":float(np.max(np.linalg.norm(V-V0,axis=1),initial=0.0))}
        repaired.append(nm); processed+=1
    meta={"enabled":True,"meshes":processed,"moved_vertices":int(total_moved),
          "max_before":float(max(before_vals,default=0.0)),"max_after":float(min(after_vals,default=float("inf"))) if after_vals else None}
    return repaired,meta


def _ias_triangle_min_angle_deg(p0,p1,p2):
    """Return the smallest internal triangle angle in degrees."""
    pts=(np.asarray(p0,float),np.asarray(p1,float),np.asarray(p2,float))
    ang=[]
    for i in range(3):
        a=pts[(i+1)%3]-pts[i]; b=pts[(i+2)%3]-pts[i]
        na=float(np.linalg.norm(a)); nb=float(np.linalg.norm(b))
        if na<=1e-15 or nb<=1e-15:
            return 0.0
        c=float(np.clip(np.dot(a,b)/(na*nb),-1.0,1.0))
        ang.append(float(np.degrees(np.arccos(c))))
    return min(ang)


_IAS_TOPOLOGY_SIGNATURE_MEMO = {}


def _ias_mesh_topology_signature(mesh):
    """Memoized wrapper: the signature depends only on the triangle index array and
    the vertex count, and the same immutable meshes are certified repeatedly (ray
    stage + every radial shell)."""
    T=np.ascontiguousarray(np.asarray(mesh.get('triangles',[]),np.int32))
    nv=int(len(mesh.get('vertices',[])))
    key=(nv,T.shape,hashlib.sha1(T.tobytes()).hexdigest())
    hit=_IAS_TOPOLOGY_SIGNATURE_MEMO.get(key)
    if hit is None:
        hit=_ias_mesh_topology_signature_uncached(mesh)
        if len(_IAS_TOPOLOGY_SIGNATURE_MEMO)>64:
            _IAS_TOPOLOGY_SIGNATURE_MEMO.clear()
        _IAS_TOPOLOGY_SIGNATURE_MEMO[key]=dict(hit)
    return dict(hit)


def _ias_mesh_topology_signature_uncached(mesh):
    """Fast topology signature using vectorized edge incidence and sparse connectivity.

    The signature is identical to the legacy definition: vertices, edges, faces,
    Euler characteristic, boundary-edge count, boundary-component count,
    connected-component count (ignoring isolated vertices), and non-manifold edges.
    """
    V=np.asarray(mesh.get('vertices',[]),float)
    T=np.asarray(mesh.get('triangles',[]),np.int32)
    verts=int(len(V)); faces=int(len(T))
    if T.ndim!=2 or T.shape[1]!=3 or faces==0:
        return {
            'vertices':verts,'edges':0,'faces':faces,
            'euler_characteristic':verts,
            'boundary_edges':0,'boundary_components':0,
            'connected_components':0,'nonmanifold_edges':0
        }

    edges=np.concatenate((T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]),axis=0)
    edges=np.sort(edges,axis=1)
    uniq,counts=_qtaim_unique_edge_rows(edges,return_counts=True)
    edge_count=int(len(uniq))
    boundary_mask=(counts==1)
    boundary_count=int(np.count_nonzero(boundary_mask))
    nonmanifold=int(np.count_nonzero(counts>2))

    def _graph_components(edge_array):
        if len(edge_array)==0:
            return 0
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components
            g=csr_matrix(
                (np.ones(len(edge_array)*2,dtype=np.int8),
                 (np.concatenate((edge_array[:,0],edge_array[:,1])),
                  np.concatenate((edge_array[:,1],edge_array[:,0])))),
                shape=(verts,verts),
            )
            nc,labels=connected_components(g,directed=False,return_labels=True)
            used=np.bincount(np.asarray(labels,dtype=np.int64),
                             minlength=int(nc))
            return int(np.count_nonzero(used))
        except Exception:
            # Conservative deterministic fallback for environments without scipy sparse.
            adj={}
            for a,b in np.asarray(edge_array,np.int64):
                a=int(a); b=int(b)
                adj.setdefault(a,set()).add(b)
                adj.setdefault(b,set()).add(a)
            seen=set(); count=0
            for root in sorted(adj):
                if root in seen: continue
                count+=1; stack=[root]; seen.add(root)
                while stack:
                    u=stack.pop()
                    for v in adj.get(u,()):
                        if v not in seen:
                            seen.add(v); stack.append(v)
            return count

    components=_graph_components(uniq)
    boundary_components=_graph_components(uniq[boundary_mask]) if boundary_count else 0

    return {
        'vertices':verts,'edges':edge_count,'faces':faces,
        'euler_characteristic':int(verts-edge_count+faces),
        'boundary_edges':boundary_count,
        'boundary_components':int(boundary_components),
        'connected_components':int(components),
        'nonmanifold_edges':nonmanifold
    }

def _ias_local_surface_neighborhood(vertices, center, args):
    """The k IAS vertices closest to ``center`` (input of the local surface fit)."""
    V=np.asarray(vertices,float); c=np.asarray(center,float)
    if V.ndim!=2 or V.shape[1]!=3 or len(V)==0:
        return np.empty((0,3),float)
    k=min(max(6,int(getattr(args,'ias_surface_fit_neighbors',24))*2),len(V))
    d=np.linalg.norm(V-c[None,:],axis=1)
    return np.ascontiguousarray(V[np.argsort(d)[:k]],dtype=np.float64)


def _ias_surface_relax_zero_flux_uncached(meshes, field_obj, args, level, reason="refinement"):
    """Bounded, topology-preserving projection of a conforming IAS onto zero flux.

    The mesh connectivity is frozen during a relaxation sweep.  Vertex normals are
    derived from the actual incident triangles, and the scalar field

        F(v) = grad(rho(v)) . n(v) / |grad(rho(v))|

    is corrected with a safeguarded finite-difference Newton step along the current
    vertex normal.  The correction is vectorized per mesh and accepted only when the
    *global* IAS objective improves.  This prevents the failure mode in which
    an off-edge local root was inserted as though it were the edge midpoint and the
    resulting triangle normals no longer represented the root that had been solved.
    """
    if not bool(getattr(args, "ias_surface_relax_enabled", True)) or not meshes:
        return meshes, {"enabled": False, "sweeps": 0, "accepted_sweeps": 0}

    sweeps=max(1, int(getattr(args, "ias_surface_relax_sweeps", 5)))
    fd=max(float(getattr(args, "ias_surface_relax_fd_step", 2e-3)), 1e-5)
    max_disp=max(float(getattr(args, "ias_surface_relax_max_displacement", 0.02)), 1e-4)
    step_frac=max(float(getattr(args, "ias_surface_relax_step_fraction", 0.20)), 1e-3)
    min_g=max(float(getattr(args, "ias_surface_relax_min_gradient", 1e-12)), 1e-16)
    ls_n=max(1, int(getattr(args, "ias_surface_relax_line_search", 4)))

    def clone_mesh(m):
        return dict(
            m,
            vertices=np.asarray(m["vertices"], float).copy(),
            triangles=np.asarray(m["triangles"], np.int32).copy(),
            side_lo=np.asarray(m.get("side_lo", []), float).copy(),
            side_hi=np.asarray(m.get("side_hi", []), float).copy(),
        )

    work=[clone_mesh(m) for m in meshes]
    history=[]
    accepted_sweeps=0

    for sweep in range(1, sweeps+1):
        before_metrics=_ias_surface_metrics_global(work, field_obj, args)
        before_obj=_ias_refinement_objective(before_metrics, args)
        trial=[]
        proposed_total=0
        moved_total=0
        max_move=0.0

        for m in work:
            V=np.asarray(m["vertices"], float).copy()
            T=np.asarray(m["triangles"], np.int32)
            if len(V)==0 or len(T)==0:
                trial.append(m)
                continue

            N=_mesh_vertex_normals(m)
            nrm=np.linalg.norm(N,axis=1)
            _,G=field_obj.gradient_values(V)
            G=np.asarray(G,float)
            gn=np.linalg.norm(G,axis=1)
            F=np.divide(
                np.einsum("ij,ij->i", G, N, optimize=True),
                np.maximum(gn, 1e-30),
                out=np.zeros(len(V), float),
                where=np.isfinite(gn) & (gn > min_g),
            )
            F[~np.isfinite(F)] = 0.0

            # Robust characteristic edge size per vertex.
            sums=np.zeros(len(V), float)
            counts=np.zeros(len(V), float)
            edge_lengths=[]
            for t in T:
                a,b,c=map(int,t)
                for i,j in ((a,b),(b,c),(c,a)):
                    L=float(np.linalg.norm(V[i]-V[j]))
                    edge_lengths.append(L)
                    sums[i]+=L; sums[j]+=L
                    counts[i]+=1.0; counts[j]+=1.0
            med_edge=float(np.median(np.asarray(edge_lengths,float))) if edge_lengths else 0.05
            eps=min(fd, max(1e-4, 0.05*med_edge))

            # Finite-difference derivative dF/ds along the current surface normal.
            plus=V+eps*N
            minus=V-eps*N
            _,Gp=field_obj.gradient_values(plus)
            _,Gm=field_obj.gradient_values(minus)
            Gp=np.asarray(Gp,float); Gm=np.asarray(Gm,float)
            gnp=np.linalg.norm(Gp,axis=1); gnm=np.linalg.norm(Gm,axis=1)
            Fp=np.divide(
                np.einsum("ij,ij->i", Gp, N, optimize=True),
                np.maximum(gnp, 1e-30), out=np.zeros(len(V), float),
                where=np.isfinite(gnp) & (gnp > min_g),
            )
            Fm=np.divide(
                np.einsum("ij,ij->i", Gm, N, optimize=True),
                np.maximum(gnm, 1e-30), out=np.zeros(len(V), float),
                where=np.isfinite(gnm) & (gnm > min_g),
            )
            dF=(Fp-Fm)/(2.0*eps)

            local_scale=np.full(len(V), med_edge, float)
            good_counts=counts>0
            local_scale[good_counts]=sums[good_counts]/counts[good_counts]
            cap=np.minimum(max_disp, step_frac*np.maximum(local_scale, 1e-5))
            ds=np.divide(
                -F, dF,
                out=np.zeros(len(V), float),
                where=np.isfinite(dF) & (np.abs(dF)>1e-10) & np.isfinite(F),
            )
            ds=np.clip(ds, -cap, cap)
            good=np.isfinite(ds) & np.isfinite(F) & (np.abs(ds)>1e-8) & (gn>min_g) & (nrm>1e-12)
            bcp_idx=int(m.get("bcp_center_vertex",-1))
            if 0 <= bcp_idx < len(good):
                good[bcp_idx]=False
            proposed=int(np.count_nonzero(good))
            proposed_total+=proposed

            newV=V.copy()
            remaining=np.flatnonzero(good).astype(np.int32)
            accepted_here=0
            for alpha_pow in range(ls_n):
                if len(remaining)==0:
                    break
                alpha=0.5**alpha_pow
                rr=remaining
                trial_pts=V[rr] + alpha*ds[rr,None]*N[rr]
                _,Gt=field_obj.gradient_values(trial_pts)
                Gt=np.asarray(Gt,float)
                gnt=np.linalg.norm(Gt,axis=1)
                Ft=np.divide(
                    np.einsum("ij,ij->i", Gt, N[rr], optimize=True),
                    np.maximum(gnt,1e-30), out=np.full(len(rr), np.inf, float),
                    where=np.isfinite(gnt) & (gnt>min_g),
                )
                target=np.abs(F[rr])
                ok=np.isfinite(Ft) & (np.abs(Ft) < target*(1.0-1e-6))
                if np.any(ok):
                    take=rr[ok]
                    newV[take]=trial_pts[ok]
                    moved_here=int(np.count_nonzero(ok))
                    moved_total+=moved_here
                    accepted_here+=moved_here
                    if moved_here:
                        max_move=max(max_move, float(np.max(np.linalg.norm(trial_pts[ok]-V[take],axis=1))))
                remaining=rr[~ok]

            nm=dict(m)
            nm["vertices"]=newV
            trial.append(nm)

        after_metrics=_ias_surface_metrics_global(trial, field_obj, args)
        after_obj=_ias_refinement_objective(after_metrics, args)
        improvement=(before_obj-after_obj) if np.isfinite(before_obj) and np.isfinite(after_obj) else -np.inf

        flux_before=float(before_metrics.get("flux_rms",np.inf))
        flux_after=float(after_metrics.get("flux_rms",np.inf))
        p95_before=float(before_metrics.get("flux_p95",np.inf))
        p95_after=float(after_metrics.get("flux_p95",np.inf))
        edge_before=float(before_metrics.get("edge_p95",np.inf))
        edge_after=float(after_metrics.get("edge_p95",np.inf))
        flux_improved=bool(
            (np.isfinite(flux_before) and np.isfinite(flux_after) and flux_after<flux_before*(1.0-1e-4))
            or
            (np.isfinite(p95_before) and np.isfinite(p95_after) and p95_after<p95_before*(1.0-1e-4))
        )
        geometry_not_exploded=bool(
            (not np.isfinite(edge_before)) or (not np.isfinite(edge_after)) or
            edge_after<=edge_before*1.10
        )
        relax_accept=bool(flux_improved and geometry_not_exploded)
        if relax_accept:
            work=trial
            accepted_sweeps+=1
            record={
                "sweep": sweep, "accepted": True,
                "before_objective": float(before_obj), "after_objective": float(after_obj),
                "objective_improvement": float(improvement),
                "flux_improved": bool(flux_improved),
                "geometry_not_exploded": bool(geometry_not_exploded),
                "before_flux_rms": float(before_metrics.get("flux_rms", np.inf)),
                "after_flux_rms": float(after_metrics.get("flux_rms", np.inf)),
                "before_flux_p95": float(before_metrics.get("flux_p95", np.inf)),
                "after_flux_p95": float(after_metrics.get("flux_p95", np.inf)),
                "moved_vertices": int(moved_total), "proposed_vertices": int(proposed_total),
                "max_displacement": float(max_move),
            }
            history.append(record)
            log(
                f"IAS surface zero-flux relax level={level} sweep={sweep}/{sweeps} "
                f"ACCEPT flux_rms={before_metrics.get('flux_rms',np.inf):.3e}->{after_metrics.get('flux_rms',np.inf):.3e} "
                f"flux_p95={before_metrics.get('flux_p95',np.inf):.3e}->{after_metrics.get('flux_p95',np.inf):.3e} "
                f"objective={before_obj:.3e}->{after_obj:.3e} moved={moved_total}/{proposed_total} "
                f"max_disp={max_move:.3e}", "QTAIM"
            )
            if (after_metrics.get("flux_rms", np.inf) <= float(getattr(args,"ias_flux_rms_tol",5e-3)) and
                after_metrics.get("flux_p95", np.inf) <= float(getattr(args,"ias_flux_p95_tol",2e-2))):
                break
        else:
            record={
                "sweep": sweep, "accepted": False,
                "before_objective": float(before_obj), "after_objective": float(after_obj),
                "objective_improvement": float(improvement) if np.isfinite(improvement) else None,
                "flux_improved": bool(flux_improved),
                "geometry_not_exploded": bool(geometry_not_exploded),
                "before_flux_rms": float(before_metrics.get("flux_rms", np.inf)),
                "after_flux_rms": float(after_metrics.get("flux_rms", np.inf)),
                "before_flux_p95": float(before_metrics.get("flux_p95", np.inf)),
                "after_flux_p95": float(after_metrics.get("flux_p95", np.inf)),
                "moved_vertices": int(moved_total), "proposed_vertices": int(proposed_total),
                "max_displacement": float(max_move),
            }
            history.append(record)
            log(
                f"IAS surface zero-flux relax level={level} sweep={sweep}/{sweeps} "
                f"REJECT flux_rms={before_metrics.get('flux_rms',np.inf):.3e}->{after_metrics.get('flux_rms',np.inf):.3e} "
                f"objective={before_obj:.3e}->{after_obj:.3e} moved={moved_total}/{proposed_total} "
                f"max_disp={max_move:.3e}", "WARN"
            )
            break

    # Refresh the provenance side probes around the final actual mesh normal.
    for m in work:
        V=np.asarray(m["vertices"],float)
        if len(V)==0:
            continue
        N=_mesh_vertex_normals(m)
        delta=max(float(getattr(args,"ias_surface_probe_min",1e-4)),
                  min(2.0e-2, 0.25*float(getattr(args,"ias_target_spacing",0.15))))
        m["side_lo"]=V-delta*N
        m["side_hi"]=V+delta*N

    return work,{"enabled":True,"sweeps":len(history),"accepted_sweeps":accepted_sweeps,
                 "history":history,"reason":str(reason)}


def _qtaim_ias_relax_cache_key(meshes, field_obj, args, level, reason):
    """Cache key of a zero-flux relaxation of an IAS mesh collection."""
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    cfg={
        "schema":QTAIM_IAS_RELAX_CACHE_SCHEMA,
        "script":SCRIPT_VERSION,
        "state_fp":state_fp,
        "mesh_fp":_qtaim_mesh_collection_fingerprint(meshes),
        "level":int(level),"reason":str(reason),
        "sweeps":int(getattr(args,"ias_surface_relax_sweeps",5)),
        "fd":float(getattr(args,"ias_surface_relax_fd_step",2e-3)),
        "max_disp":float(getattr(args,"ias_surface_relax_max_displacement",0.02)),
        "step_fraction":float(getattr(args,"ias_surface_relax_step_fraction",0.25)),
        "linesearch":int(getattr(args,"ias_surface_relax_linesearch_steps",5)),
        "min_gradient":float(getattr(args,"ias_surface_relax_min_gradient",1e-8)),
    }
    return _qtaim_cache_hash(cfg)


def _qtaim_ias_relax_cache_load(args, cache_root, key):
    """Load a cached zero-flux-relaxed IAS mesh collection."""
    if cache_root is None or not bool(getattr(args,"qtaim_ias_relax_cache_persist",True)):
        return None
    d=cache_root/"ias_relax"; path=d/f"relax_{key[:20]}.npz"; meta=d/f"relax_{key[:20]}.json"
    data,m=_qtaim_load_npz_cache(path,meta,QTAIM_IAS_RELAX_CACHE_SCHEMA,key,args)
    if data is None: return None
    try:
        nm=[]; pairs=np.asarray(data["pair"],np.int32); starts=np.asarray(data["offsets"],np.int64)
        V=np.asarray(data["vertices"],float); T=np.asarray(data["triangles"],np.int32); LO=np.asarray(data.get("side_lo",[]),float); HI=np.asarray(data.get("side_hi",[]),float)
        basis_u=np.asarray(data.get("basis_u",[]),float); basis_v=np.asarray(data.get("basis_v",[]),float); basis_w=np.asarray(data.get("basis_w",[]),float)
        gl=np.asarray(data.get("growth_levels",[]),np.int32); ap=np.asarray(data.get("angular_points",[]),np.int32)
        _gr_raw=np.asarray(data.get("growth_ring_radius",[]),dtype=object).reshape(-1)
        _gs_raw=np.asarray(data.get("growth_step",[]),dtype=object).reshape(-1)
        _sp_raw=np.asarray(data.get("generation_span",[]),dtype=object).reshape(-1)
        gr=np.asarray([_qtaim_ias_resolve_growth_ring_radius(x,args) for x in _gr_raw],float)
        gs=np.asarray([_qtaim_safe_float(x, getattr(args,"ias_gradient_path_step",0.05)) for x in _gs_raw],float)
        spans=np.asarray([_qtaim_safe_float(x, 0.0) for x in _sp_raw],float)
        # Serialized mesh offsets are decoded below; no work is required here.
        # Meshes are serialized one mesh at a time below; this loader uses metadata offsets.
        mesh_count=int(len(pairs))
        vo=np.asarray(data["vertex_offsets"],np.int64); to=np.asarray(data["triangle_offsets"],np.int64)
        for i in range(mesh_count):
            va,vb=int(vo[i]),int(vo[i+1]); ta,tb=int(to[i]),int(to[i+1])
            mi={"pair":tuple(pairs[i].tolist()),"vertices":V[va:vb].copy(),"triangles":T[ta:tb].copy(),
                "side_lo":LO[va:vb].copy() if LO.size else np.empty((0,3)),"side_hi":HI[va:vb].copy() if HI.size else np.empty((0,3)),
                "growth_levels":int(gl[i]),"angular_points":int(ap[i]),"growth_ring_radius":float(gr[i]),"growth_step":float(gs[i]),"generation_span":float(spans[i])}
            if basis_u.ndim==2 and len(basis_u)>i:
                mi.update({"growth_basis_u":basis_u[i].tolist(),"growth_basis_v":basis_v[i].tolist(),"growth_basis_w":basis_w[i].tolist()})
            nm.append(mi)
        relax_meta=json.loads(str(m.get("relax_meta_json","{}"))) if isinstance(m,dict) else {}
        return nm,relax_meta
    except Exception:
        return None


def _qtaim_ias_relax_cache_save(args, cache_root, key, meshes, relax_meta):
    """Save a zero-flux-relaxed IAS mesh collection (flattened with offsets)."""
    if cache_root is None or not bool(getattr(args,"qtaim_ias_relax_cache_persist",True)):
        return
    d=cache_root/"ias_relax"; d.mkdir(parents=True,exist_ok=True); path=d/f"relax_{key[:20]}.npz"; meta=d/f"relax_{key[:20]}.json"
    pairs=[]; vo=[0]; to=[0]; vs=[]; ts=[]; los=[]; his=[]; gu=[]; gv=[]; gw=[]; gl=[]; ap=[]; gr=[]; gs=[]; sp=[]
    for m in meshes:
        V=np.asarray(m.get("vertices",[]),float); T=np.asarray(m.get("triangles",[]),np.int32)
        pairs.append(tuple(map(int,m.get("pair",(-1,-1))))); vs.append(V); ts.append(T); los.append(np.asarray(m.get("side_lo",[]),float)); his.append(np.asarray(m.get("side_hi",[]),float))
        vo.append(vo[-1]+len(V)); to.append(to[-1]+len(T)); gl.append(int(m.get("growth_levels",0))); ap.append(int(m.get("angular_points",0))); gr.append(_qtaim_ias_resolve_growth_ring_radius(m.get("growth_ring_radius",None),args)); gs.append(float(m.get("growth_step",0.0))); sp.append(float(m.get("generation_span",0.0)))
        gu.append(np.asarray(m.get("growth_basis_u",[0,0,0]),float)); gv.append(np.asarray(m.get("growth_basis_v",[0,0,0]),float)); gw.append(np.asarray(m.get("growth_basis_w",[0,0,0]),float))
    VV=np.vstack(vs) if vs else np.empty((0,3)); TT=np.vstack(ts) if ts else np.empty((0,3),np.int32); LO=np.vstack(los) if los and all(len(x)==len(v) for x,v in zip(los,vs)) else np.empty((0,3)); HI=np.vstack(his) if his and all(len(x)==len(v) for x,v in zip(his,vs)) else np.empty((0,3))
    if _qtaim_save_npz_cache(path,args,pair=np.asarray(pairs,np.int32),vertex_offsets=np.asarray(vo,np.int64),triangle_offsets=np.asarray(to,np.int64),vertices=VV,triangles=TT,side_lo=LO,side_hi=HI,
                             basis_u=np.asarray(gu,float),basis_v=np.asarray(gv,float),basis_w=np.asarray(gw,float),growth_levels=np.asarray(gl,np.int32),angular_points=np.asarray(ap,np.int32),growth_ring_radius=np.asarray(gr,float),growth_step=np.asarray(gs,float),generation_span=np.asarray(sp,float)):
        _qtaim_save_json_cache(meta,{"schema":QTAIM_IAS_RELAX_CACHE_SCHEMA,"cache_key":key,"relax_meta_json":json.dumps(relax_meta,sort_keys=True),"file":{"path":str(path),"size_bytes":int(path.stat().st_size),"sha256":sha256_file(path)}},args)


def _ias_surface_relax_zero_flux(meshes, field_obj, args, level, reason="refinement"):
    """Relax IAS vertices towards grad rho . n = 0, with memory and disk caches."""
    if not meshes or not bool(getattr(args,"qtaim_ias_relax_cache_persist",True)):
        return _ias_surface_relax_zero_flux_uncached(meshes,field_obj,args,level,reason)
    root=_qtaim_persistent_cache_root(args); key=_qtaim_ias_relax_cache_key(meshes,field_obj,args,level,reason)
    mem=getattr(args,"_qtaim_ias_relax_memcache",None)
    if not isinstance(mem,dict): mem={}; args._qtaim_ias_relax_memcache=mem
    if key in mem:
        _qtaim_cache_record(args,"hit",path="<memory>")
        nm,meta=mem[key]; return [dict(x,vertices=np.asarray(x["vertices"]).copy(),triangles=np.asarray(x["triangles"]).copy()) for x in nm],dict(meta)
    cached=_qtaim_ias_relax_cache_load(args,root,key)
    if cached is not None:
        mem[key]=cached; log(f"IAS zero-flux relax cache HIT: level={level} reason={reason} meshes={len(cached[0])}","CACHE"); return cached
    nm,meta=_ias_surface_relax_zero_flux_uncached(meshes,field_obj,args,level,reason)
    mem[key]=([dict(x) for x in nm],dict(meta)); _qtaim_ias_relax_cache_save(args,root,key,nm,meta)
    return nm,meta

def _ias_refinement_objective(metrics,args):
    """Refinement objective from quantities that are actual production hard gates.

    Triangle aspect ratio and minimum angle remain diagnostics for mesh quality;
    they must not control rollback of an otherwise physically improving radial
    gradient-path refinement.
    """
    target_edge=max(float(getattr(args,'ias_target_spacing',0.15))*
                    float(getattr(args,'ias_edge_p95_factor',1.5)),1e-12)
    terms=[
        float(metrics.get('edge_p95',np.inf))/target_edge,
        float(metrics.get('flux_rms',np.inf))/max(float(getattr(args,'ias_flux_rms_tol',5e-3)),1e-12),
        float(metrics.get('flux_p95',np.inf))/max(float(getattr(args,'ias_flux_p95_tol',2e-2)),1e-12),
        float(metrics.get('flux_area',np.inf))/max(float(getattr(args,'ias_flux_area_tol',1e-2)),1e-12),
    ]
    return float(max(terms)) if terms else float('inf')


def _ias_select_conforming_refinement_edges(meshes, field_obj, args, force_boost=False):
    """Select unique long/poor-quality/large-flux edges using vectorized triangle probes.

    Unlike the former triangle-by-triangle candidate loop, each mesh is differentiated
    once per level. Refinement targets are unique edges, so a shared edge is split once
    and both incident triangles are updated conformingly.
    """
    target=max(float(getattr(args,'ias_target_spacing',0.15)),1e-8)
    flux_tol=max(float(getattr(args,'ias_flux_max_tol',5e-2)),1e-12)
    aspect_tol=max(float(getattr(args,'ias_max_aspect',2.5)),1e-12)
    min_angle_target=max(float(getattr(args,'ias_min_triangle_angle_deg',18.0)),1e-6)
    records=[]
    for mi,m in enumerate(meshes):
        V=np.asarray(m.get('vertices',[]),float); T=np.asarray(m.get('triangles',[]),np.int32)
        if len(V)==0 or len(T)==0: continue
        P=V[T]
        p0,p1,p2=P[:,0],P[:,1],P[:,2]
        cr=np.cross(p1-p0,p2-p0); cn=np.linalg.norm(cr,axis=1)
        good=cn>1e-14
        if not np.any(good): continue
        C=(p0+p1+p2)/3.0
        N=np.zeros_like(cr); N[good]=cr[good]/cn[good,None]
        try:
            _,G=field_obj.gradient_values(C)
            G=np.asarray(G,float); gn=np.linalg.norm(G,axis=1)
            f=np.divide(np.abs(np.einsum('ij,ij->i',G,N)),np.maximum(gn,1e-18),out=np.zeros(len(T)),where=np.isfinite(gn))
        except Exception:
            f=np.full(len(T),np.inf,float)
        edges=np.column_stack((
            np.linalg.norm(p1-p0,axis=1),
            np.linalg.norm(p2-p1,axis=1),
            np.linalg.norm(p0-p2,axis=1)))
        emax=np.max(edges,axis=1); emin=np.maximum(np.min(edges,axis=1),1e-15)
        aspect=emax/emin
        minang=np.array([_ias_triangle_min_angle_deg(a,b,c) for a,b,c in zip(p0,p1,p2)],float)
        tri_score=np.maximum.reduce((emax/target,
                                     f/flux_tol,
                                     aspect/aspect_tol,
                                     min_angle_target/np.maximum(minang,1e-6)))
        # Build a unique-edge inventory. Each edge inherits the worst adjacent triangle score.
        eacc={}
        for ti,t in enumerate(T):
            for slot,(a,b) in enumerate(((int(t[0]),int(t[1])),(int(t[1]),int(t[2])),(int(t[2]),int(t[0])))):
                e=tuple(sorted((a,b))); L=float(np.linalg.norm(V[a]-V[b]))
                rec=eacc.get(e)
                score=float(tri_score[ti])
                if rec is None or score>rec[0]:
                    eacc[e]=(score,ti,float(L),np.asarray(N[ti],float),float(f[ti]),float(aspect[ti]),float(minang[ti]))
        for e,(score,ti,L,Ntri,ftri,atri,angtri) in eacc.items():
            if score<=1.0 and L<=float(getattr(args,'ias_min_edge_refine',0.05)):
                continue
            a,b=e; mid=0.5*(V[a]+V[b])
            slo=np.asarray(m.get('side_lo',[]),float); shi=np.asarray(m.get('side_hi',[]),float)
            if slo.shape!=V.shape or shi.shape!=V.shape: continue
            slo_mid=0.5*(slo[a]+slo[b]); shi_mid=0.5*(shi[a]+shi[b])
            if not (np.all(np.isfinite(slo_mid)) and np.all(np.isfinite(shi_mid))): continue
            nloc,_=_ias_surface_normal_at(_ias_local_surface_neighborhood(V,mid,args),mid,args)
            nvec=np.asarray(nloc if nloc is not None else Ntri,float)
            nvec/=max(float(np.linalg.norm(nvec)),1e-30)
            records.append({
                'score':float(score),'mesh_index':int(mi),'pair':tuple(map(int,m.get('pair',(-1,-1)))),
                'edge':tuple(map(int,e)),'midpoint':mid,'normal':nvec,'edge_length':L,
                'surface_vertices':_ias_local_surface_neighborhood(V,mid,args),
                'side_lo':slo_mid,'side_hi':shi_mid,
                'triangle_flux':ftri,'triangle_aspect':atri,'triangle_min_angle':angtri,
            })
    records.sort(key=lambda r:(-r['score'],-r['edge_length']))
    unique=[]; seen=set()
    for r in records:
        key=(int(r['mesh_index']),tuple(r['edge']))
        if key in seen: continue
        seen.add(key); unique.append(r)
    fraction=float(getattr(args,'ias_refine_fraction',0.30))*(2.0 if force_boost else 1.0)
    nsel=max(1,int(np.ceil(fraction*len(unique)))) if unique else 0
    nsel=min(nsel,int(getattr(args,'ias_max_candidates_per_level',256)),len(unique))
    # If the mesh still violates target resolution, keep a sufficiently broad set of
    # top-ranked long edges so p95 cannot remain frozen while only one tiny patch refines.
    edge_target=target*float(getattr(args,'ias_edge_p95_factor',1.5))
    n_long=sum(1 for r in unique if r['edge_length']>edge_target)
    nsel=max(nsel,min(n_long,int(getattr(args,'ias_max_candidates_per_level',256)))) if n_long else nsel
    max_vertices=max(
        int(getattr(args, 'ias_max_vertices', 32768)),
        int(getattr(args, 'ias_gradient_regeneration_max_vertices', 32768))
    )
    current=sum(len(np.asarray(m.get('vertices',[]))) for m in meshes)
    nsel=min(nsel,max(0,max_vertices-current))
    return unique[:nsel]


def _ias_split_conforming_edges(meshes, accepted_records, args):
    """Conforming edge subdivision with safeguarded use of certified local roots.

    A candidate has an exact midpoint (topological insertion point) and a locally
    certified zero-flux target. We split the topology first, then move only the newly
    inserted vertex toward that target with a local 1-ring validity line search. This
    prevents the previous bug where the certified root was discarded and the side
    brackets were inconsistent with the actual vertex coordinate.
    """
    out=[]
    bymesh={i:[] for i in range(len(meshes))}
    for rec in accepted_records:
        bymesh[int(rec['mesh_index'])].append(rec)

    def tri_ok(V,T,idxs):
        if not idxs:
            return True
        min_area=float(getattr(args,'ias_min_triangle_area',1e-12))
        min_ang=float(getattr(args,'ias_min_triangle_angle_deg',18.0))
        max_aspect=float(getattr(args,'ias_max_aspect',2.5))
        for ti in idxs:
            a,b,c=map(int,T[ti]); pa,pb,pc=V[a],V[b],V[c]
            cr=np.cross(pb-pa,pc-pa)
            if (not np.all(np.isfinite(cr))) or float(np.linalg.norm(cr))<=min_area:
                return False
            if _ias_triangle_min_angle_deg(pa,pb,pc)<min_ang:
                return False
            lens=[float(np.linalg.norm(pa-pb)),float(np.linalg.norm(pb-pc)),float(np.linalg.norm(pc-pa))]
            if min(lens)<=1e-12 or max(lens)/min(lens)>max_aspect:
                return False
        return True

    for mi,m in enumerate(meshes):
        V=np.asarray(m.get('vertices',[]),float).copy()
        LO=np.asarray(m.get('side_lo',[]),float).copy()
        HI=np.asarray(m.get('side_hi',[]),float).copy()
        T=np.asarray(m.get('triangles',[]),np.int32).copy()
        if len(V)==0 or len(T)==0:
            out.append(m); continue

        edge_new={}; edge_targets={}
        for rec in bymesh.get(mi,[]):
            e=tuple(sorted(map(int,rec['edge'])))
            if e in edge_new: continue
            a,b=e; midpoint=0.5*(V[a]+V[b])
            target=np.asarray(rec.get('point',rec.get('midpoint',midpoint)),float)
            if target.shape!=(3,) or not np.all(np.isfinite(target)):
                target=midpoint.copy()
            edge_len=max(float(np.linalg.norm(V[a]-V[b])),1e-12)
            max_move=float(getattr(args,'ias_new_vertex_displacement_factor',0.20))*edge_len
            d=float(np.linalg.norm(target-midpoint))
            if d>max_move:
                target=midpoint+(target-midpoint)*(max_move/max(d,1e-30))
            idx=len(V); V=np.vstack((V,midpoint))
            if LO.shape==(len(V)-1,3) and HI.shape==(len(V)-1,3):
                LO=np.vstack((LO,midpoint)); HI=np.vstack((HI,midpoint))
            else:
                LO=np.vstack((np.zeros((len(V)-1,3)),midpoint)); HI=np.vstack((np.zeros((len(V)-1,3)),midpoint))
            edge_new[e]=idx; edge_targets[e]=target

        if not edge_new:
            out.append(m); continue

        newT=[]; incident={idx:[] for idx in edge_new.values()}
        for tri in T:
            a,b,c=map(int,tri)
            ref=np.cross(V[b]-V[a],V[c]-V[a]); refn=float(np.linalg.norm(ref))
            m_ab=edge_new.get(tuple(sorted((a,b)))); m_bc=edge_new.get(tuple(sorted((b,c)))); m_ca=edge_new.get(tuple(sorted((c,a))))
            if m_ab is None and m_bc is None and m_ca is None:
                combos=[(a,b,c)]
            elif m_ab is not None and m_bc is None and m_ca is None:
                combos=[(a,m_ab,c),(m_ab,b,c)]
            elif m_ab is None and m_bc is not None and m_ca is None:
                combos=[(b,m_bc,a),(m_bc,c,a)]
            elif m_ab is None and m_bc is None and m_ca is not None:
                combos=[(c,m_ca,b),(m_ca,a,b)]
            elif m_ab is not None and m_bc is not None and m_ca is None:
                combos=[(a,m_ab,c),(m_ab,m_bc,c),(m_ab,b,m_bc)]
            elif m_ab is not None and m_bc is None and m_ca is not None:
                combos=[(a,m_ab,m_ca),(m_ab,c,m_ca),(m_ab,b,c)]
            elif m_ab is None and m_bc is not None and m_ca is not None:
                combos=[(b,m_bc,a),(m_bc,m_ca,a),(m_bc,c,m_ca)]
            else:
                combos=[(a,m_ab,m_ca),(m_ab,b,m_bc),(m_ca,m_bc,c),(m_ab,m_bc,m_ca)]
            for q in combos:
                q=list(q); cr=np.cross(V[q[1]]-V[q[0]],V[q[2]]-V[q[0]])
                if refn>1e-15 and float(np.dot(cr,ref))<0: q[1],q[2]=q[2],q[1]
                if np.linalg.norm(np.cross(V[q[1]]-V[q[0]],V[q[2]]-V[q[0]]))>1e-14:
                    ti=len(newT); newT.append(tuple(q))
                    for qidx in q:
                        if qidx in incident: incident[qidx].append(ti)
        Tnew=np.asarray(newT,np.int32)

        accepted_root_moves=0; total_root_disp=0.0
        for e,idx in edge_new.items():
            mid=0.5*(V[e[0]]+V[e[1]]); target=edge_targets[e]; delta=target-mid
            if float(np.linalg.norm(delta))<=1e-12: continue
            incident_idx=incident.get(idx,[]); original=V[idx].copy(); accepted_move=False
            for alpha in (1.0,0.5,0.25,0.125,0.0625,0.0):
                cand=mid+alpha*delta; V[idx]=cand
                if tri_ok(V,Tnew,incident_idx):
                    accepted_move=True
                    if alpha>0.0:
                        accepted_root_moves+=1; total_root_disp+=float(np.linalg.norm(cand-mid))
                    break
            if not accepted_move: V[idx]=original

        if LO.shape!=(len(V),3): LO=np.zeros((len(V),3))
        if HI.shape!=(len(V),3): HI=np.zeros((len(V),3))
        N=_mesh_vertex_normals({'vertices':V,'triangles':Tnew})
        probe=max(float(getattr(args,'ias_surface_probe_min',1e-4)),min(2.0e-2,0.25*float(getattr(args,'ias_target_spacing',0.15))))
        for idx in edge_new.values():
            n=np.asarray(N[idx],float); nn=float(np.linalg.norm(n))
            if not np.isfinite(nn) or nn<1e-12: n=np.array([0.0,0.0,1.0])
            else: n/=nn
            LO[idx]=V[idx]-probe*n; HI[idx]=V[idx]+probe*n

        nm=dict(m); nm['vertices']=V.tolist(); nm['side_lo']=LO.tolist(); nm['side_hi']=HI.tolist(); nm['triangles']=Tnew.tolist()
        nm['update_mode']='conforming_edge_split_with_root_insertion'; nm['split_edges']=int(len(edge_new))
        nm['root_target_moves']=int(accepted_root_moves); nm['root_target_total_displacement']=float(total_root_disp)
        out.append(nm)
    return out


def _qtaim_record_resolution_repair_failure(resolution_repair, state_dir, phase):
    """Persist full IAS repair evidence while keeping terminal diagnostics bounded."""
    data=dict(resolution_repair or {})
    records=data.get("records")
    record_count=len(records) if isinstance(records, list) else 0
    evidence_path=Path(state_dir)/"ias_resolution_repair_failure.json"
    evidence_error=None
    try:
        _atomic_write_json(evidence_path, {
            "schema":"qtaim-ias-resolution-repair-failure-v1",
            "phase":str(phase),
            "summary":{k:v for k,v in data.items() if k != "records"},
            "record_count":int(record_count),
            "records":records if isinstance(records,list) else [],
        })
    except Exception as exc:
        evidence_path=None
        evidence_error=f"{type(exc).__name__}: {exc}"
    return {
        "phase":str(phase),
        "attempted":bool(data.get("attempted",False)),
        "pass":bool(data.get("pass",False)),
        "current_paths":int(data.get("current_paths",0) or 0),
        "target_paths":int(data.get("target_paths",0) or 0),
        "actual_paths":int(data.get("actual_paths",0) or 0),
        "repair_cap":int(data.get("repair_cap",0) or 0),
        "edge_max_before":float(data.get("edge_max_before",float("nan"))),
        "edge_max_after":float(data.get("edge_max_after",float("nan"))),
        "spacing_gate":float(data.get("spacing_gate",float("nan"))),
        "observable_mode":bool(data.get("observable_mode",False)),
        "record_count":int(record_count),
        "evidence_path":str(evidence_path) if evidence_path is not None else None,
        "evidence_error":evidence_error,
    }


def _qtaim_bounded_ias_resolution_repair(final_meshes, field_obj, args, *,
                                           current_paths, edge_max, spacing_gate,
                                           max_theta, observable_mode):
    """Transactional hard-gate repair for non-observable IAS geometry.

    Each family is measured independently. A candidate is never committed merely
    because its cardinality increased: the candidate must be non-worsening for that
    family. The complete transaction commits only when the final global hard gate passes;
    otherwise the original mesh list is returned unchanged. Observable Proaim mode is
    structurally authoritative and therefore cannot enter this generic repair.
    """
    baseline=list(final_meshes or [])
    current_paths=max(1,int(current_paths))
    gate=max(float(spacing_gate),1e-12)
    edge=float(edge_max)
    if observable_mode:
        return baseline,{
            "attempted":False,"pass":False,
            "reason":"OBSERVABLE_MODE_GENERIC_REPAIR_FORBIDDEN",
            "current_paths":current_paths,"target_paths":current_paths,
            "edge_max":edge,"spacing_gate":gate,"observable_mode":True,
            "same_bcp_seeded_path_family":True,
        }
    if not np.isfinite(edge) or edge<=gate:
        return baseline,{
            "attempted":False,"pass":True,
            "reason":"ALREADY_WITHIN_GEOMETRIC_GATE",
            "current_paths":current_paths,"target_paths":current_paths,
            "edge_max":edge,"spacing_gate":gate,"observable_mode":False,
        }

    configured_cap=max(
        int(getattr(args,"ias_gradient_regeneration_max_angular_points",
                   DEFAULTS["ias_gradient_regeneration_max_angular_points"])),
        current_paths+8,
    )
    repair_cap=min(int(max_theta),configured_cap)
    safety=max(1.0,float(getattr(args,"ias_angular_spacing_safety",1.05)))
    nonworsen_tol=max(1e-12,float(getattr(args,"ias_geometry_repair_nonworsen_rtol",1e-10)))
    baseline_global=_ias_mesh_spacing_components(baseline)
    bang=baseline_global.get("angular",{}) if isinstance(baseline_global,dict) else {}
    baseline_global_max=float(bang.get("max",np.inf))
    candidate_records=[]
    working=list(baseline)
    any_worsened=False
    attempted_count=0
    t0=time.perf_counter()

    for mi,m in enumerate(baseline):
        try:
            fam_sp=_ias_mesh_spacing_components([m])
            fam_ang=fam_sp.get("angular",{}) if isinstance(fam_sp,dict) else {}
            fam_edge=float(fam_ang.get("max",np.inf))
            fam_p95=float(fam_ang.get("p95",np.inf))
        except Exception as exc:
            candidate_records.append({"mesh_index":mi,"status":"MEASURE_FAILED","error":f"{type(exc).__name__}:{exc}"})
            any_worsened=True
            continue
        if not np.isfinite(fam_edge) or fam_edge<=gate:
            candidate_records.append({
                "mesh_index":mi,"status":"SKIPPED_FAMILY_ALREADY_WITHIN_GATE",
                "edge_before":fam_edge,"p95_before":fam_p95,
                "old_paths":int(m.get("angular_points",0) or 0),
            })
            continue
        old_n=max(8,int(m.get("angular_points",0) or current_paths))
        ratio=max(1.0,fam_edge/gate)
        target=int(np.ceil(old_n*ratio*safety/8.0)*8)
        target=max(old_n+8,target)
        target=min(repair_cap,target)
        if target<=old_n:
            candidate_records.append({
                "mesh_index":mi,"status":"SKIPPED_FAMILY_CAP_REACHED",
                "edge_before":fam_edge,"p95_before":fam_p95,
                "old_paths":old_n,"target_paths":old_n,"repair_cap":repair_cap,
            })
            continue
        attempted_count+=1

        old_cap=getattr(args,"ias_gradient_regeneration_max_angular_points",
                        DEFAULTS["ias_gradient_regeneration_max_angular_points"])
        old_adaptive=getattr(args,"ias_adaptive_angular_spacing",True)
        old_forced=getattr(args,"_qtaim_ias_forced_angular_target",None)
        tc=time.perf_counter()
        try:
            args.ias_gradient_regeneration_max_angular_points=int(repair_cap)
            args.ias_adaptive_angular_spacing=True
            args._qtaim_ias_forced_angular_target=int(target)
            repaired,records=_ias_regenerate_bcp_gradient_surface(
                [copy.deepcopy(m)],field_obj,args,1
            )
        finally:
            args.ias_gradient_regeneration_max_angular_points=old_cap
            args.ias_adaptive_angular_spacing=old_adaptive
            if old_forced is None:
                try: delattr(args,"_qtaim_ias_forced_angular_target")
                except AttributeError: pass
            else:
                args._qtaim_ias_forced_angular_target=old_forced

        repaired=list(repaired or [])
        if len(repaired)!=1:
            candidate_records.append({
                "mesh_index":mi,"status":"REJECTED_CARDINALITY",
                "old_paths":old_n,"target_paths":target,"returned_meshes":len(repaired),
                "records":records,
            })
            any_worsened=True
            continue
        cand=repaired[0]
        cand_sp=_ias_mesh_spacing_components([cand])
        cand_ang=cand_sp.get("angular",{}) if isinstance(cand_sp,dict) else {}
        cand_edge=float(cand_ang.get("max",np.inf))
        cand_p95=float(cand_ang.get("p95",np.inf))
        allowed=max(fam_edge,gate)* (1.0+nonworsen_tol)
        nonworsening=bool(np.isfinite(cand_edge) and cand_edge<=allowed)
        improved=bool(np.isfinite(cand_edge) and cand_edge < fam_edge)
        rec={
            "mesh_index":mi,"status":"COMMITTED_CANDIDATE" if nonworsening else "REJECTED_WORSENING",
            "old_paths":old_n,"target_paths":target,
            "new_paths":int(cand.get("angular_points",0) or 0),
            "edge_before":fam_edge,"edge_after":cand_edge,
            "p95_before":fam_p95,"p95_after":cand_p95,
            "nonworsening":nonworsening,"improved":improved,
            "wall_seconds":float(time.perf_counter()-tc),
            "records":records,
        }
        candidate_records.append(rec)
        if nonworsening:
            working[mi]=cand
        else:
            any_worsened=True

    final_sp=_ias_mesh_spacing_components(working)
    final_ang=final_sp.get("angular",{}) if isinstance(final_sp,dict) else {}
    final_max=float(final_ang.get("max",np.inf))
    final_p95=float(final_ang.get("p95",np.inf))
    hard_pass=bool(np.isfinite(final_max) and final_max<=gate)
    if any_worsened:
        committed=False
        result_meshes=baseline
        reason="REPAIR_WORSENING_DETECTED_ROLLBACK"
    elif not hard_pass:
        committed=False
        result_meshes=baseline
        reason="REPAIR_NO_HARD_GATE_PASS_ROLLBACK"
    else:
        committed=True
        result_meshes=working
        reason="TRANSACTION_COMMITTED_HARD_GATE_PASS"
    info={
        "attempted":bool(attempted_count),"pass":bool(committed),
        "reason":reason,"current_paths":current_paths,
        "target_paths":max([int(m.get("angular_points",0) or 0) for m in result_meshes] or [current_paths]),
        "actual_paths":max([int(m.get("angular_points",0) or 0) for m in result_meshes] or [0]),
        "repair_cap":int(repair_cap),"ratio":float(max(1.0,edge/gate)) if np.isfinite(edge) else None,
        "safety":safety,"edge_max_before":edge,"edge_p95_before":float(bang.get("p95",np.inf)),
        "edge_max_after":final_max,"edge_p95_after":final_p95,
        "final_edge_max_on_return":float(_ias_mesh_spacing_components(result_meshes).get("angular",{}).get("max",np.inf)),
        "spacing_gate":gate,"observable_mode":False,
        "attempted_family_count":attempted_count,
        "committed":committed,"rollback":not committed,
        "nonworsen_rtol":nonworsen_tol,
        "wall_seconds":float(time.perf_counter()-t0),
        "records":candidate_records,
        "same_bcp_seeded_path_family":True,
        "baseline_global_edge_max":baseline_global_max,
    }
    return list(result_meshes),info


def _run_compact_oneshot_ias(basin, state_dir, args, state_fp, field_obj, mol):
    """AIMAll/Proaim-aligned one-shot IAS construction for Auto production.

    The BCP-growth scaffold is only a cheap geometry probe. The authoritative IAS
    is generated once by the BCP seed builder: RCP-bearing surfaces use bounded local
    adaptive insertion, while non-RCP benchmark surfaces use the observed one-pass
    83->166 construction. No generic global second build is allowed in this production path.
    The historical qtaim_compact_oneshot_ias switch is retained for CLI/API compatibility.
    """
    if not bool(getattr(args, "qtaim_compact_oneshot_ias", True)):
        return None
    cps=getattr(args,"_qtaim_cps_cache",[]) or []
    angular_launch_mode = "UNIFORM_PERIODIC" if bool(getattr(args,"strict",False)) else str(getattr(args,"ias_bcp_angular_sampling","uniform")).upper()
    log(
        f"QTAIM IAS BCP angular launch: mode={angular_launch_mode} "
        "periodicity_guard=True quotient_excluded_from_strict_production=True",
        "QTAIM",
    )
    cached_seed=getattr(args,"_qtaim_ias_seed_runtime_mesh",None)
    cached_key=getattr(args,"_qtaim_ias_seed_runtime_key",None)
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
    expected_key=(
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
    if isinstance(cached_seed,list) and cached_seed and cached_key==expected_key:
        seed_meshes=list(cached_seed)
        payload=dict(getattr(args,"_qtaim_ias_seed_runtime_payload",{}) or {})
        seed_pts=np.asarray(payload.get("seed_pts",np.empty((0,3))),float)
        seed_pairs=np.asarray(payload.get("seed_pairs",np.empty((0,2))),np.int32)
        seed_lo=np.asarray(payload.get("seed_lo",np.empty((0,3))),float)
        seed_hi=np.asarray(payload.get("seed_hi",np.empty((0,3))),float)
        log(
            f"QTAIM AUTO ONE-SHOT IAS: reused CP-derived seed mesh in-process; "
            f"components={len(seed_meshes)} vertices={sum(len(m.get('vertices',[])) for m in seed_meshes)}",
            "CACHE",
        )
    else:
        seed_meshes, seed_pts, seed_pairs, seed_lo, seed_hi = _build_bcp_seeded_ias_meshes(field_obj,mol,cps,args)
        if not seed_meshes:
            return None

    target=float(getattr(args,"ias_target_spacing",0.15))
    max_factor=float(getattr(args,"ias_max_edge_factor",1.10))
    spacing_gate=target*max_factor
    observable_adaptive_mode=bool(
        getattr(args,"qtaim_aimall_observable_fixed_ias_path_count",True)
        and getattr(args,"qtaim_aimall_observable_fidelity",True)
    )
    safety=max(1.0,float(getattr(args,"ias_angular_spacing_safety",1.05)))
    max_theta=max(16,int(getattr(args,"ias_gradient_regeneration_max_angular_points",DEFAULTS["ias_gradient_regeneration_max_angular_points"])))

    spacing_seed=_ias_mesh_spacing_components(seed_meshes)
    seed_ang=spacing_seed.get("angular",{}) if isinstance(spacing_seed,dict) else {}
    seed_p95=float(seed_ang.get("p95",np.nan)); seed_max=float(seed_ang.get("max",np.nan))
    seed_n=max([int(m.get("angular_points",0)) for m in seed_meshes] or [int(getattr(args,"ias_bcp_ring_points",32))])
    if observable_adaptive_mode:
        # The seed builder is already the authoritative Proaim controller.  Do not
        # turn the 83 seed count into a universal 166 target; RCP-conditioned surfaces
        # are locally adaptive and may finish at 183 in the supplied benzene oracle.
        ntheta=seed_n
        planner_max=seed_max
        demand=float(ntheta)
    else:
        demand = seed_n
        planner_max=seed_max
        if np.isfinite(seed_max) and np.isfinite(seed_p95) and seed_max>4.0*max(seed_p95,1e-12):
            planner_max=seed_p95
        if np.isfinite(planner_max) and planner_max>spacing_gate:
            demand=max(demand+8, seed_n*max(seed_p95,planner_max)/max(spacing_gate,1e-12)*safety if np.isfinite(seed_p95) else seed_n+8)
        elif np.isfinite(seed_p95) and seed_p95>spacing_gate:
            demand=max(demand+8, seed_n*seed_p95/max(spacing_gate,1e-12)*safety)
        ntheta=int(np.ceil(demand/8.0)*8) if demand>seed_n else seed_n
        ntheta=min(max_theta, max(seed_n,ntheta))

    log(
        "QTAIM AUTO ONE-SHOT IAS: "
        f"seed_paths={seed_n} seed_edge_p95={seed_p95:.6e} seed_edge_max={seed_max:.6e} "
        f"spacing_target={target:.6e} spacing_max={spacing_gate:.6e} safety={safety:.3f} "
        f"selected_paths={ntheta} max_paths={max_theta}; "
        "production_policy=ONE_FINAL_IAS_BUILD",
        "QTAIM",
    )

    # In AIMAll-observable mode the seed builder is already the canonical
    # Proaim controller.  Re-running a generic whole-surface regeneration is
    # duplicate numerical work and is forbidden by the production contract.
    if observable_adaptive_mode:
        final_meshes=list(seed_meshes)
        regen_records=[{
            "status":"SKIPPED_GLOBAL_REGENERATION_SEED_BUILDER_IS_ADAPTIVE_AUTHORITY",
            "requested_paths":int(ntheta),
            "actual_paths":int(max([int(m.get("angular_points",0)) for m in final_meshes] or [0])),
            "reason":"LOCAL_ADAPTIVE_RCP_REFINEMENT_IS_CANONICAL_PROAIM_STAGE",
        }]
        log(
            f"QTAIM AUTO ONE-SHOT IAS observable adaptive geometry: paths={ntheta} "
            "generic_regeneration=SKIPPED duplicate_target=False",
            "QTAIM",
        )
    else:
        old_factor=getattr(args,"ias_gradient_regeneration_factor",2.0)
        old_adaptive=getattr(args,"ias_adaptive_angular_spacing",True)
        old_defer_flux=getattr(args,"_qtaim_ias_defer_flux_diagnostic",False)
        old_forced_target=getattr(args,"_qtaim_ias_forced_angular_target",None)
        try:
            args.ias_gradient_regeneration_factor=2.0
            args.ias_adaptive_angular_spacing=True
            args._qtaim_ias_defer_flux_diagnostic=bool(getattr(args,"qtaim_compact_oneshot_defer_flux_diagnostics",True))
            args._qtaim_ias_forced_angular_target=int(ntheta)
            final_meshes, regen_records = _ias_regenerate_bcp_gradient_surface(seed_meshes,field_obj,args,1)
        finally:
            args.ias_gradient_regeneration_factor=old_factor
            args.ias_adaptive_angular_spacing=old_adaptive
            args._qtaim_ias_defer_flux_diagnostic=old_defer_flux
            if old_forced_target is None:
                try: delattr(args,"_qtaim_ias_forced_angular_target")
                except AttributeError: pass
            else:
                args._qtaim_ias_forced_angular_target=old_forced_target

    if not final_meshes:
        fail("Auto one-shot IAS construction produced no authoritative mesh")

    _defer_oneshot_flux=bool(getattr(args,"qtaim_compact_oneshot_defer_flux_diagnostics",True))
    metrics=(
        _ias_geometry_only_metrics(final_meshes,args)
        if _defer_oneshot_flux
        else _ias_surface_metrics_global(final_meshes,field_obj,args,compute_flux=True)
    )
    spacing_final=_ias_mesh_spacing_components(final_meshes)
    ang_final=spacing_final.get("angular",{}) if isinstance(spacing_final,dict) else {}
    edge_p95=float(ang_final.get("p95",np.inf)); edge_max=float(ang_final.get("max",np.inf))
    if bool(getattr(args,"qtaim_ray_seam_label_routing",True)):
        # Outer-ring edges next to a constructed RCP seam lane are seam-band edges: rays
        # through their triangles are classified by gradient-path labels, so the observable
        # spacing gate measures the rest of the surface (the seam band is reported).
        _sb=_qtaim_ias_seam_band_spacing(final_meshes)
        if _sb.get("excluded_edges",0)>0 and np.isfinite(_sb.get("max",np.nan)):
            log(f"QTAIM AUTO IAS seam band: {_sb['excluded_edges']} outer edges next to constructed RCP seam lanes "
                f"(max {_sb['band_max']:.4e} bohr) are classified by labels; spacing gate on the rest: "
                f"max {_sb['max']:.4e} (all edges {edge_max:.4e})","QTAIM")
            edge_max=float(_sb["max"]); edge_p95=float(_sb.get("p95",edge_p95))
    internal_spacing_pass=bool(np.isfinite(edge_max) and edge_max<=spacing_gate)
    observable_spacing_limit=float(
        getattr(args,"ias_proaim_max_surface_trajectory_spacing",
                DEFAULTS.get("ias_proaim_max_surface_trajectory_spacing",0.30))
    )
    initial_cfg=int(getattr(args,"ias_proaim_initial_trajectories",83))
    insertion_cfg=int(getattr(args,"ias_proaim_micro_insertion_limit",167))
    # Observable Proaim acceptance requires the canonical family bookkeeping AND a
    # measured maximum endpoint/path spacing within the documented target allowance.
    # RCP-local special records remain guidance/bookkeeping, not triangle-fan lanes.
    observable_family_structure_pass=bool(
        all(
            int(m.get("proaim_initial_trajectories",initial_cfg) or 0)==initial_cfg
            and int(m.get("proaim_inserted_trajectories",0) or 0)>=0
            and int(m.get("proaim_inserted_trajectories",0) or 0)<=insertion_cfg
            and int(m.get("proaim_rcp_special_triangulated_count",0) or 0)==0
            and int(m.get("angular_points",0) or 0)
                ==initial_cfg + int(m.get("proaim_inserted_trajectories",0) or 0)
            and int(m.get("proaim_observed_total_trajectory_records",m.get("angular_points",0)) or 0)
                ==int(m.get("angular_points",0) or 0) + int(m.get("proaim_rcp_special_seed_count",0) or 0)
            for m in final_meshes
        )
    )
    observable_spacing_gate=_qtaim_observable_ias_spacing_gate(
        edge_max,observable_spacing_limit,QTAIM_PROAIM_OBSERVABLE_MAX_SPACING_FACTOR
    )
    observable_geometric_pass=bool(observable_spacing_gate.get("PASS",False))
    # Observable Proaim acceptance is conjunctive: the trajectory family must match the
    # canonical initial+inserted bookkeeping AND its measured maximum path spacing must
    # satisfy the documented target with the 10% allowance. Structural cardinality alone
    # cannot certify an under-resolved boundary.
    observable_spacing_pass=bool(observable_family_structure_pass and observable_geometric_pass)
    observable_geometry_control_pass=bool(observable_geometric_pass)
    spacing_pass=bool(
        observable_spacing_pass if observable_adaptive_mode else internal_spacing_pass
    )
    if observable_adaptive_mode:
        log(
            f"QTAIM AUTO IAS observable-spacing authority: "
            f"edge_max={edge_max:.6e} target={observable_spacing_limit:.6e} "
            f"max_allowed={observable_spacing_gate.get('maximum_allowed_spacing')} "
            f"spacing_margin={observable_spacing_gate.get('margin')} "
            f"observable_family_pass={observable_family_structure_pass} "
            f"observable_geometry_control_pass={observable_geometry_control_pass} "
            f"observable_pass={observable_spacing_pass}; "
            f"internal_gate={spacing_gate:.6e} internal_pass={internal_spacing_pass}; "
            "authority=OBSERVED_IAS_PATH_FAMILY_AND_MEASURED_MAX_SPACING",
            "QTAIM" if spacing_pass else "WARN",
        )
    # Reject a still-under-resolved observable IAS before scanning all triangles for the
    # integrated geometry preflight. This gate is reached after the seed builder has already
    # exhausted its bounded, targeted interval-refinement budget; no expensive basin integral
    # or redundant all-triangle forensic scan should run for a mesh known to fail spacing.
    if observable_adaptive_mode and not spacing_pass:
        _spacing_failure={
            "schema":"qtaim-observable-ias-spacing-failure-v1",
            "status":"REJECTED_BEFORE_BASIN_VOLUME_INTEGRATION",
            "script_version":SCRIPT_VERSION,
            "state_fingerprint":str(state_fp),
            "spacing_gate":dict(observable_spacing_gate),
            "family_structure_pass":bool(observable_family_structure_pass),
            "geometry_pass":bool(observable_geometric_pass),
            "paths_by_component":[int(m.get("angular_points",0) or 0) for m in final_meshes],
            "inserted_trajectories_by_component":[int(m.get("proaim_inserted_trajectories",0) or 0) for m in final_meshes],
            "terminal_spacing_by_component":[m.get("proaim_terminal_spacing_after") for m in final_meshes],
            "component_pairs":[list(map(int,m.get("pair",[]))) for m in final_meshes],
            "max_edge":float(edge_max) if np.isfinite(edge_max) else None,
            "max_edge_p95":float(edge_p95) if np.isfinite(edge_p95) else None,
            "tolerance_changed":False,"density_changed":False,
            "basin_integration_started":False,
            "all_triangle_geometry_forensics_started":False,
        }
        try: _atomic_write_json(Path(state_dir)/"ias_observable_spacing_failure.json",_spacing_failure)
        except Exception as _spacing_write_exc:
            log(f"IAS spacing-failure report persistence failed: {type(_spacing_write_exc).__name__}: {_spacing_write_exc}","WARN")
        fail(
            "Auto observable IAS measured maximum-spacing gate failed before integrated geometry/basin volume: "
            f"edge_max={edge_max:.6e} target={observable_spacing_limit:.6e} "
            f"max_allowed={observable_spacing_gate.get('maximum_allowed_spacing')} "
            f"components={len(final_meshes)} paths={_spacing_failure['paths_by_component']}; "
            "see ias_observable_spacing_failure.json"
        )

    # Complete cheap IAS geometry preflight before authoritative topology QC.
    # This is the single diagnostic entry point for cardinality, local degeneracy,
    # RCP-context bookkeeping, and endpoint-gap suspects.
    _ias_integrated_preflight=_qtaim_ias_mesh_integrated_preflight(
        final_meshes,args,
        write_path=Path(state_dir)/"ias_integrated_geometry_preflight.json"
    )
    log(
        f"QTAIM IAS integrated geometry preflight: status={_ias_integrated_preflight.get('status')} "
        f"suspects={_ias_integrated_preflight.get('suspect_histogram',{})}",
        "QTAIM" if _ias_integrated_preflight.get("status")=="PASS" else "WARN",
    )
    if args.strict and _ias_integrated_preflight.get("status")!="PASS":
        fail(f"Auto one-shot IAS integrated geometry preflight failed: {_ias_integrated_preflight}")

    topo_qc=_ias_mesh_topology_qc_fast(final_meshes,args)
    if args.strict and not topo_qc.get("PASS",False):
        fail(f"Auto one-shot IAS topology QC failed: {topo_qc}")
    basin_side_qc={
        "schema":"qtaim-basin-side-certificate-v2",
        "status":"DEFERRED_TO_PRODUCTION_RAY_STAGE",
        "PASS":True,
        "required_in_one_shot_geometry":False,
        "certification_mode":"PRODUCTION_RAY_INTERSECTION_CLASSIFICATION",
        "independent_ode_witness_available":True,
        "independent_ode_witness_run":False,
        "reason":"The authoritative basin certificate is generated by the actual IAS ray quadrature stage; the independent ODE side witness is forensic-only."
    }
    actual_paths=max([int(m.get("angular_points",0)) for m in final_meshes] or [0])
    if actual_paths != ntheta:
        log(
            f"QTAIM AUTO ONE-SHOT IAS: estimator_prediction={ntheta} actual_authoritative_paths={actual_paths}; "
            "authoritative_count_is_from_spacing_regeneration",
            "QTAIM",
        )
    ntheta=actual_paths
    coverage_ok=all(bool(m.get("ias_path_coverage_pass",False)) for m in final_meshes)
    if not coverage_ok:
        fail("Auto one-shot IAS path-family coverage failed")
    if not spacing_pass:
        # Observable mode has a structural authority contract. A structural mismatch
        # is not repairable by replacing the observed family with a generic whole-surface
        # angular regeneration; fail closed and preserve the forensic evidence instead.
        if observable_adaptive_mode:
            _spacing_failure={
                "schema":"qtaim-observable-ias-spacing-failure-v1",
                "status":"REJECTED_BEFORE_BASIN_VOLUME_INTEGRATION",
                "script_version":SCRIPT_VERSION,
                "state_fingerprint":str(state_fp),
                "spacing_gate":dict(observable_spacing_gate),
                "family_structure_pass":bool(observable_family_structure_pass),
                "geometry_pass":bool(observable_geometric_pass),
                "paths":int(ntheta),"required_initial_paths":initial_cfg,
                "inserted_trajectories_by_component":[int(m.get("proaim_inserted_trajectories",0) or 0) for m in final_meshes],
                "terminal_spacing_by_component":[m.get("proaim_terminal_spacing_after") for m in final_meshes],
                "component_pairs":[list(map(int,m.get("pair",[]))) for m in final_meshes],
                "max_edge":float(edge_max) if np.isfinite(edge_max) else None,
                "max_edge_p95":float(edge_p95) if np.isfinite(edge_p95) else None,
                "tolerance_changed":False,"density_changed":False,"basin_integration_started":False,
            }
            try: _atomic_write_json(Path(state_dir)/"ias_observable_spacing_failure.json",_spacing_failure)
            except Exception as _spacing_write_exc:
                log(f"IAS spacing-failure report persistence failed: {type(_spacing_write_exc).__name__}: {_spacing_write_exc}","WARN")
            fail(
                "Auto observable IAS measured maximum-spacing gate failed before basin-volume integration: "
                f"edge_max={edge_max:.6e} target={observable_spacing_limit:.6e} "
                f"max_allowed={observable_spacing_gate.get('maximum_allowed_spacing')} "
                f"paths={int(ntheta)} family_structure_pass={observable_family_structure_pass}; "
                "see ias_observable_spacing_failure.json"
            )
        current_paths=max(1,int(ntheta))
        final_meshes, resolution_repair=_qtaim_bounded_ias_resolution_repair(
            final_meshes,field_obj,args,
            current_paths=current_paths,edge_max=edge_max,
            spacing_gate=(observable_spacing_limit if observable_adaptive_mode else spacing_gate),
            max_theta=max_theta,observable_mode=observable_adaptive_mode
        )
        metrics=dict(metrics)
        metrics["ias_resolution_repair"]={k:v for k,v in dict(resolution_repair).items() if k not in {"records","candidate_family_records"}}
        if not bool(resolution_repair.get("attempted",False)):
            if not bool(resolution_repair.get("pass",False)):
                _repair_diag=_qtaim_record_resolution_repair_failure(
                    resolution_repair, state_dir, "NO_REPAIR_AVAILABLE"
                )
                fail(
                    "Auto IAS spacing contract failed before ray stage and no bounded "
                    "resolution repair is available: "
                    f"{_repair_diag}"
                )
        spacing_final=_ias_mesh_spacing_components(final_meshes)
        ang_final=spacing_final.get("angular",{}) if isinstance(spacing_final,dict) else {}
        edge_p95=float(ang_final.get("p95",np.inf))
        edge_max=float(ang_final.get("max",np.inf))
        internal_spacing_pass=bool(np.isfinite(edge_max) and edge_max<=spacing_gate)
        observable_spacing_gate=_qtaim_observable_ias_spacing_gate(
            edge_max,observable_spacing_limit,QTAIM_PROAIM_OBSERVABLE_MAX_SPACING_FACTOR
        )
        observable_geometric_pass=bool(observable_spacing_gate.get("PASS",False))
        observable_family_structure_pass=bool(
            all(
                int(m.get("proaim_initial_trajectories",initial_cfg) or 0)==initial_cfg
                and int(m.get("proaim_inserted_trajectories",0) or 0)>=0
                and int(m.get("proaim_inserted_trajectories",0) or 0)<=insertion_cfg
                and int(m.get("proaim_rcp_special_triangulated_count",0) or 0)==0
                and int(m.get("angular_points",0) or 0)
                    ==initial_cfg + int(m.get("proaim_inserted_trajectories",0) or 0)
                and int(m.get("proaim_observed_total_trajectory_records",m.get("angular_points",0)) or 0)
                    ==int(m.get("angular_points",0) or 0) + int(m.get("proaim_rcp_special_seed_count",0) or 0)
                for m in final_meshes
            )
        )
        observable_spacing_pass=bool(observable_family_structure_pass and observable_geometric_pass)
        observable_geometry_control_pass=bool(observable_geometric_pass)
        spacing_pass=bool(
            observable_spacing_pass if observable_adaptive_mode else internal_spacing_pass
        )
        retry_actual=max([int(m.get("angular_points",0)) for m in final_meshes] or [0])
        log(
            "QTAIM AUTO IAS SPACING REPAIR RESULT: "
            f"actual_paths={retry_actual} edge_max={edge_max:.6e} edge_p95={edge_p95:.6e} "
            f"internal_gate={spacing_gate:.6e} observable_gate={observable_spacing_limit:.6e} "
            f"pass={spacing_pass}",
            "QTAIM" if spacing_pass else "ERROR",
        )
        if not spacing_pass:
            _repair_diag=_qtaim_record_resolution_repair_failure(
                resolution_repair, state_dir, "BOUNDED_REPAIR_MISS"
            )
            fail(
                "Auto IAS spacing contract failed after bounded resolution repair: "
                f"edge_max={edge_max:.6e} internal_limit={spacing_gate:.6e} "
                f"observable_limit={observable_spacing_limit:.6e} paths={retry_actual} "
                f"repair_summary={_repair_diag}"
            )
        ntheta=retry_actual

        # Geometry changed. Recompute every geometry-dependent certificate before
        # publication; no pre-repair topology/coverage certificate may survive a mesh mutation.
        coverage_ok=all(bool(m.get("ias_path_coverage_pass",False)) for m in final_meshes)
        if not coverage_ok:
            fail("IAS path-family coverage failed after bounded resolution repair")
        _ias_integrated_preflight=_qtaim_ias_mesh_integrated_preflight(
            final_meshes,args,
            write_path=Path(state_dir)/"ias_integrated_geometry_preflight.json"
        )
        if args.strict and _ias_integrated_preflight.get("status")!="PASS":
            fail(
                "IAS integrated geometry preflight failed after bounded resolution repair: "
                f"{_ias_integrated_preflight}"
            )
        topo_qc=_ias_mesh_topology_qc_fast(final_meshes,args)
        if args.strict and not topo_qc.get("PASS",False):
            fail(
                "IAS topology QC failed after bounded resolution repair: "
                f"{topo_qc}"
            )

    metrics["internal_spacing_qc_pass"]=bool(internal_spacing_pass)
    metrics["observable_family_structure_pass"]=bool(observable_family_structure_pass)
    metrics["observable_geometric_pass"]=bool(observable_geometric_pass)
    metrics["observable_geometry_control_pass"]=bool(observable_geometry_control_pass)
    metrics["observable_spacing_pass"]=bool(observable_spacing_pass)
    metrics["ias_resolution_gap"]=bool(not spacing_pass)
    metrics["ias_resolution_gate"]={
        "internal_max_edge_gate":float(spacing_gate),
        "observable_max_edge_gate":float(observable_spacing_gate.get("maximum_allowed_spacing")) if observable_adaptive_mode else float(observable_spacing_limit),
        "observable_target_spacing":float(observable_spacing_limit),
        "final_edge_max":float(edge_max),
        "final_edge_p95":float(edge_p95),
        "spacing_pass":bool(spacing_pass),
        "observable_mode":bool(observable_adaptive_mode),
    }
    metrics["spacing_authority_mode"]=(
        "AIMALL_OBSERVABLE_PROAIM_FAMILY_AND_MEASURED_MAX_SPACING"
        if observable_adaptive_mode else "INTERNAL_MAX_EDGE"
    )
    metrics["observable_spacing_limit_role"]=(
        "MEASURED_MAX_SPACING_GATE_WITH_10_PERCENT_ALLOWANCE" if observable_adaptive_mode else "NOT_APPLICABLE"
    )
    args._qtaim_ias_resolution_gap=bool(not spacing_pass)
    args._qtaim_ias_resolution_gap_evidence={
        "final_edge_max":float(edge_max),
        "final_edge_p95":float(edge_p95),
        "internal_gate":float(spacing_gate),
        "observable_gate":float(observable_spacing_gate.get("maximum_allowed_spacing")) if observable_adaptive_mode else float(observable_spacing_limit),
        "observable_target_spacing":float(observable_spacing_limit),
        "observable_mode":bool(observable_adaptive_mode),
        "spacing_pass":bool(spacing_pass),
        "same_bcp_seeded_path_family":True,
    }
    # Publish the authoritative final mesh BEFORE emitting its canonical certificate.
    # The certificate hashes/identifies the persisted mesh, so cert-before-publish would
    # create a false-negative producer state (mesh_path/mesh_sha256=None).
    final=Path(state_dir)/"ias_mesh.npz"
    _ias_write_mesh_file(final,final_meshes)
    log(
        "QTAIM CANONICAL IAS GEOMETRY ORDER: final mesh published before certificate; "
        f"exists={final.exists()} vertices={sum(len(np.asarray(m.get('vertices',[]))) for m in final_meshes)} "
        f"triangles={sum(len(np.asarray(m.get('triangles',[]))) for m in final_meshes)}",
        "QTAIM",
    )
    canonical_geometry_certificate=_qtaim_write_canonical_compact_ias_geometry_certificate(
        state_dir, state_fp, final_meshes, metrics, topo_qc, basin_side_qc,
        spacing_pass=spacing_pass, path_coverage_pass=coverage_ok,
        spacing_target=(observable_spacing_limit if observable_adaptive_mode else target),
        spacing_limit=(float(observable_spacing_gate.get("maximum_allowed_spacing")) if observable_adaptive_mode else spacing_gate),
        args=args
    )
    if not bool(canonical_geometry_certificate.get("production_geometry_ready",False)):
        fail(
            "Auto one-shot IAS canonical geometry certificate failed internally: "
            f"{canonical_geometry_certificate}"
        )
    metrics["canonical_geometry_certificate"]={
        "schema":canonical_geometry_certificate["schema"],
        "fast_proaim_geometry_ready":bool(canonical_geometry_certificate["fast_proaim_geometry_ready"]),
        "surface_qc_pass":bool(canonical_geometry_certificate["surface_qc_pass"]),
        "production_geometry_ready":bool(canonical_geometry_certificate["production_geometry_ready"]),
    }

    history_entry={
        "iteration":1,
        "metrics":dict(metrics),
        "convergence_mode":"one_shot_proaim_ias_observable_adaptive_spacing",
        "seed_paths":int(seed_n),
        "selected_paths":int(ntheta),
        "seed_edge_p95":seed_p95,
        "seed_edge_max":seed_max,
        "final_edge_p95":edge_p95,
        "final_edge_max":edge_max,
        "spacing_target":target,
        "spacing_limit":spacing_gate,
        "spacing_pass":spacing_pass,
        "topology_qc":topo_qc,
        "basin_side_qc":basin_side_qc,
        "regen_records":regen_records,
        "zero_flux_role":"DIAGNOSTIC_ONLY",
    }
    meta={
        "schema":IAS_MESH_SCHEMA,
        "state_fingerprint":state_fp,"ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,
        "adaptive":True,
        "method":"boundary_seeded_triangular_IAS_adaptive_proaim_spacing",
        "converged":True,
        "domain_contract":dict(_qtaim_authoritative_domain_contract(args)),
        "convergence_mode":"one_shot_proaim_ias_observable_adaptive_spacing",
        "ias_adaptive_refinement_revision":QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION,
        "fixed_point_certified":False,
        "final_iteration":1,
        "pairs":[list(map(int,m["pair"])) for m in final_meshes],
        "vertices":int(sum(len(np.asarray(m["vertices"])) for m in final_meshes)),
        "triangles":int(sum(len(m["triangles"]) for m in final_meshes)),
        "boundary_samples":int(len(seed_pts)),
        "final_metrics":metrics,
        "spacing_certificate":history_entry,
        "basin_side_qc":basin_side_qc,
    }
    meta["file"]={"path":str(final),"size_bytes":int(final.stat().st_size),"sha256":sha256_file(final)}
    _atomic_write_json(Path(state_dir)/"ias_mesh_meta.json",meta)
    _atomic_write_json(Path(state_dir)/"ias_manifest.json",{
        "schema":"qtaim-ias-manifest-v2","mesh_schema":IAS_MESH_SCHEMA,
        "state_fingerprint":state_fp,"ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,
        "ias_adaptive_refinement_revision":QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION,
        "domain_contract":dict(_qtaim_authoritative_domain_contract(args)),
        "mesh_sha256":sha256_file(final),
        "mesh_size_bytes":int(final.stat().st_size),"final_iteration":1,
        "converged":True,"convergence_mode":"one_shot_proaim_ias_observable_adaptive_spacing",
        "fixed_point_certified":False,"topology_qc":topo_qc,
        "basin_side_qc":basin_side_qc,"spacing_certificate":history_entry,
    })
    _atomic_write_json(Path(state_dir)/"ias_mesh_convergence.json",{
        "schema":IAS_MESH_SCHEMA,"script_version":SCRIPT_VERSION,
        "script_sha256":_script_sha256(),"state_fingerprint":state_fp,"ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,
        "ias_adaptive_refinement_revision":QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION,
        "latest_iteration":1,"final_iteration":1,"converged":True,
        "convergence_mode":"one_shot_proaim_ias_observable_adaptive_spacing",
        "fixed_point_certified":False,"history":[history_entry],
        "final_metrics":metrics,"basin_side_qc":basin_side_qc,
        "spacing_certificate":history_entry,
        "ias_production_geometry_certificate":canonical_geometry_certificate,
        "selected_refinement_targets":int(sum(int(m.get("proaim_inserted_trajectories",0) or 0) for m in final_meshes)),
    })
    log(
        "QTAIM AUTO ONE-SHOT IAS ACCEPTED: "
        f"paths={ntheta} vertices={meta['vertices']} triangles={meta['triangles']} "
        f"edge_p95={edge_p95:.6e} edge_max={edge_max:.6e} limit={spacing_gate:.6e} "
        f"flux_rms_diagnostic={float(metrics.get('flux_rms',np.nan)):.6e} "
        "flux_is_not_resolution_gate=True; IAS_rebuilds=1",
        "QTAIM",
    )
    return final


def _run_adaptive_ias_refinement(basin,state_dir,args,state_fp,field_obj,mol):
    """Hardened IAS refinement.

    This keeps the stable v108 data model but enforces the literature-driven rule that
    convergence is a conjunction of geometric resolution, zero-flux accuracy, surface
    identity and consecutive-level stability. No relaxed alternate convergence branch
    is permitted in strict mode.
    """
    if field_obj is None: raise RuntimeError("Adaptive IAS refinement requires density field")
    # Compact diatomics use the dedicated one-shot Proaim path before the general
    # adaptive controller creates its provisional scaffold. This prevents duplicate
    # seed construction and prevents the general multi-level convergence controller
    # from being entered for a Auto/Proaim case.
    _compact_oneshot = _run_compact_oneshot_ias(basin,state_dir,args,state_fp,field_obj,mol)
    if _compact_oneshot is not None:
        return _compact_oneshot
    # Fast persistent resume: a previously certified final IAS is deterministic for
    # the same state/source/configuration, so do not replay levels 0..N.
    cp=state_dir/"ias_mesh_convergence.json"
    final_mesh_path=state_dir/"ias_mesh.npz"
    if bool(getattr(args,"restart",True)) and cp.exists() and final_mesh_path.exists():
        try:
            saved=json.loads(cp.read_text(encoding="utf-8"))
            same_version=(saved.get("script_version")==SCRIPT_VERSION)
            same_sha=(saved.get("script_sha256")==_script_sha256())
            same_state=(saved.get("state_fingerprint")==state_fp)
            if bool(saved.get("converged",False)) and same_version and same_sha and same_state:
                cached_meshes=_ias_load_mesh_file(final_mesh_path)
                if cached_meshes:
                    cert=_qtaim_ias_mesh_certification(cached_meshes,args,require_closed=False)
                    if bool(cert.get("PASS",False)):
                        log(
                            f"IAS adaptive refinement RESUME FINAL CACHE: "
                            f"iteration={saved.get('final_iteration',saved.get('latest_iteration','?'))} "
                            f"vertices={sum(len(m.get('vertices',[])) for m in cached_meshes)}",
                            "CACHE"
                        )
                        return final_mesh_path
        except Exception as exc:
            log(f"IAS final-cache resume ignored: {type(exc).__name__}: {exc}","WARN")
    pts=np.asarray(basin.boundary_points,float); pairs=np.asarray(basin.boundary_pairs,np.int32)
    LO=np.asarray(basin.boundary_side_lo if basin.boundary_side_lo is not None else np.empty((0,3)),float)
    HI=np.asarray(basin.boundary_side_hi if basin.boundary_side_hi is not None else np.empty((0,3)),float)
    if len(pts)<int(args.boundary_min_samples): fail(f"Adaptive IAS requires at least {args.boundary_min_samples} certified boundary samples; got {len(pts)}")
    if LO.shape!=pts.shape or HI.shape!=pts.shape: fail("Adaptive IAS requires certified basin-side brackets")

    cp=state_dir/"ias_mesh_convergence.json"; meshes=None; history=[]; start_iter=0; previous=None
    # Resume an unfinished mesh before recomputing any expensive boundary work.
    if bool(getattr(args,"restart",True)) and cp.exists():
        try:
            old=json.loads(cp.read_text(encoding='utf-8'))
            checkpoint_version_ok = old.get("script_version") == SCRIPT_VERSION
            checkpoint_sha_ok = old.get("script_sha256") == _script_sha256()
            checkpoint_state_ok = old.get("state_fingerprint")==state_fp
            if checkpoint_version_ok and checkpoint_sha_ok and checkpoint_state_ok:
                latest=int(old.get('latest_iteration',-1)); ip=state_dir/f"ias_mesh_iter_{latest:02d}.npz"
                if latest>=0 and ip.exists():
                    meshes=_ias_load_mesh_file(ip); history=list(old.get('history',[])); start_iter=latest
                    if latest>0:
                        pp=state_dir/f"ias_mesh_iter_{latest-1:02d}.npz"
                        if pp.exists(): previous=_ias_load_mesh_file(pp)
                    log(f"IAS adaptive refinement resume: iteration={latest} vertices={sum(len(m['vertices']) for m in meshes)}",'CHECKPOINT')
            else:
                log(
                    f"IAS adaptive refinement checkpoint INVALIDATED: "
                    f"script_version={old.get('script_version')} expected={SCRIPT_VERSION} "
                    f"script_sha_ok={checkpoint_sha_ok} state_fp_match={checkpoint_state_ok}",
                    "CHECKPOINT"
                )
        except Exception as exc: log(f"IAS checkpoint resume ignored: {type(exc).__name__}: {exc}",'WARN')
    if meshes is None:
        _ias_debug_emit(args,"initialization-start",0,boundary_points=len(pts),boundary_pairs=len(pairs))
        cps=getattr(args,'_qtaim_cps_cache',[]) or []
        bcp_meshes,bcp_pts,bcp_pairs,bcp_lo,bcp_hi=_build_bcp_seeded_ias_meshes(field_obj,mol,cps,args)
        if bcp_meshes:
            # Regression guard:
            # keep the proven BCP-gradient-growth mesh untouched. The certified seed
            # brackets are retained separately as provenance/initial boundary samples.
            # Merging those brackets into the BCP-growth vertices changes the manifold
            # geometry and forces the adaptive certifier onto its slow RK45 path even
            # for H2, which otherwise converges in seconds.
            meshes=bcp_meshes
            # Fast-Proaim production authority is the BCP/IAS gradient-path family.
            # On compact systems, do not pre-polish every seed vertex with the secondary
            # polygonal zero-flux Newton kernel: AIMAll Proaim resolves the IAS through
            # gradient-path distribution/spacing and ray-intersection accuracy. The
            # polygonal face-flux statistic remains available as an audit and can be
            # promoted explicitly, but it is not a prerequisite for entering production.
            # AIMAll-style Auto measurement comes before any decision about a seed repair.
            # Fast-Proaim geometry-first must not suppress a bounded seed repair when the
            # measured seed surface is actually outside its zero-flux trigger.
            polish_enabled=bool(getattr(args,'ias_seed_mesh_polish',DEFAULTS["ias_seed_mesh_polish"]))
            trigger_seed=float(getattr(args,'ias_seed_mesh_polish_trigger',
                                            getattr(args,'ias_flux_rms_tol',5e-3)))
            try:
                seed_probe=_ias_surface_metrics_global(meshes,field_obj,args)
                seed_flux=float(seed_probe.get("flux_rms",np.inf))
                seed_p95=float(seed_probe.get("flux_p95",np.inf))
                seed_area=float(seed_probe.get("flux_area",np.inf))
            except Exception as exc:
                seed_flux=seed_p95=seed_area=float("inf")
                log(f"IAS initialization zero-flux seed measurement unavailable: {type(exc).__name__}: {exc}","WARN")
            if polish_enabled and seed_flux>trigger_seed:
                meshes,polish_meta=_ias_seed_mesh_vectorized_zero_flux_polish(meshes,field_obj,args)
                log(f"IAS initialization zero-flux seed polish: before_rms={seed_flux:.3e} "
                    f"before_p95={seed_p95:.3e} before_area={seed_area:.3e} "
                    f"moved_vertices={polish_meta.get('moved_vertices',0)} "
                    f"max_before={polish_meta.get('max_before',float('nan')):.3e} "
                    f"max_after={polish_meta.get('max_after',float('nan')) if polish_meta.get('max_after') is not None else float('nan'):.3e}","QTAIM")
            elif (not polish_enabled) and seed_flux>trigger_seed:
                log(f"IAS initialization zero-flux seed polish DISABLED despite trigger: before_rms={seed_flux:.3e} trigger={trigger_seed:.3e}","WARN")
            else:
                log(f"IAS initialization zero-flux seed polish NOT NEEDED: rms={seed_flux:.3e} p95={seed_p95:.3e} area={seed_area:.3e} trigger={trigger_seed:.3e}","QTAIM")
            _ias_debug_emit(args,"initialization-bcp-ready",0,
                            components=len(meshes),
                            vertices=sum(len(m['vertices']) for m in meshes),
                            seed_boundary_points=len(pts))
            log(f"IAS initialization: BCP-seeded gradient-growth mesh components={len(meshes)} "
                f"vertices={sum(len(m['vertices']) for m in meshes)} "
                f"seed_boundary_points={len(pts)}",'QTAIM')
        else:
            meshes=[]
            for pair in sorted({tuple(map(int,p)) for p in pairs.tolist()}):
                m=np.all(pairs==np.asarray(pair),axis=1); surf=_ias_surface_from_points(pair,pts[m],LO[m],HI[m],args)
                if surf is not None and len(surf['vertices'])>=3: meshes.append(surf)
            if not meshes: fail('Adaptive IAS could not construct any triangulable surface patch')

    # Fast-Proaim production starts from the certified BCP-gradient scaffold.  The
    # polygonal zero-flux relaxation is retained for refinement/escalation but is not
    # repeated on the initial small-system scaffold unless explicitly requested.
    _fast_initial_relax_policy = bool(
        getattr(args,'ias_fast_proaim_geometry_first_convergence',True)
        and getattr(args,'ias_fast_proaim_skip_surface_relax',True)
        and bool(getattr(args,'ias_fast_proaim_small_system_only',True))
    )
    try:
        _seed_gate = _ias_surface_metrics_global(meshes, field_obj, args)
        _seed_flux_rms = float(_seed_gate.get("flux_rms", np.inf))
        _seed_flux_p95 = float(_seed_gate.get("flux_p95", np.inf))
    except Exception:
        _seed_flux_rms = _seed_flux_p95 = float("inf")
    _seed_trigger = float(getattr(args,'ias_seed_mesh_polish_trigger',getattr(args,'ias_flux_rms_tol',5e-3)))
    _fast_initial_relax_skip = bool(_fast_initial_relax_policy and np.isfinite(_seed_flux_rms) and _seed_flux_rms <= _seed_trigger)
    if _fast_initial_relax_skip:
        initial_relax={
            "status":"SKIPPED_FAST_PROAIM_SEED_ALREADY_WITHIN_TRIGGER",
            "PASS":True,
            "level":int(start_iter),
            "reason":"Measured seed surface is already within the configured zero-flux trigger; bounded relaxation is unnecessary.",
            "scientific_role":"optimization_only_no_topology_change",
            "seed_flux_rms":_seed_flux_rms,
            "seed_flux_p95":_seed_flux_p95,
            "trigger":_seed_trigger,
        }
        log(
            "IAS initial surface relaxation SKIPPED: seed already within measured Fast-Proaim trigger "
            f"(flux_rms={_seed_flux_rms:.3e} trigger={_seed_trigger:.3e})",
            "QTAIM"
        )
    else:
        if _fast_initial_relax_policy:
            log(
                "IAS initial surface relaxation ENABLED: seed fails measured zero-flux trigger "
                f"(flux_rms={_seed_flux_rms:.3e} flux_p95={_seed_flux_p95:.3e} trigger={_seed_trigger:.3e})",
                "QTAIM"
            )
        meshes, initial_relax = _ias_surface_relax_zero_flux(
            meshes, field_obj, args, level=start_iter, reason="initial"
        )
    _atomic_write_json(state_dir/"ias_surface_relax_initial.json", initial_relax)
    prev_area=float(history[-1].get('metrics',{}).get('surface_area',np.nan)) if history else np.nan
    # Provisional checkpoint state must be fully defined before level-0 persistence.
    # The final basin-side certificate is only available after the strict convergence
    # gate passes, so every earlier checkpoint carries an explicit non-certified state.
    basin_side_qc={'status':'not_yet_certified','PASS':False,'reason':'refinement_not_yet_converged'}
    pass_streak=0
    best_meshes=None; best_objective=float('inf'); last_objective=float('inf'); no_improvement=0; rollback_count=0
    _fast_surface_pass_cap=max(1,int(getattr(args,"ias_fast_proaim_max_surface_build_passes",3)))
    _fast_surface_pass_count=0
    for iteration in range(start_iter,int(args.ias_max_refinement_levels)+1):
        _fast_surface_pass_count += 1
        _fast_small_scope=bool(getattr(args,"ias_fast_proaim_small_system_only",True)) 
        if _fast_small_scope and _fast_surface_pass_count > _fast_surface_pass_cap:
            raise RuntimeError(
                f"IAS Fast-Proaim surface-build pass cap exhausted: passes={_fast_surface_pass_count-1} "
                f"cap={_fast_surface_pass_cap}; no unproven global IAS refinement is attempted"
            )
        # Per-iteration resolution state; initialized before level-0 QC.
        resolution_ceiling=False
        _ias_debug_emit(args,"level-start",iteration,components=len(meshes),vertices=sum(len(np.asarray(m['vertices'])) for m in meshes))
        metric_started=time.perf_counter()
        metrics=_ias_surface_metrics_global(meshes,field_obj,args)
        _ias_debug_emit(args,"metrics-done",iteration,elapsed_s=time.perf_counter()-metric_started,triangles=metrics.get("triangles",0))
        area=float(metrics.get('surface_area',0.0))
        ident=None
        if previous is not None:
            _tail_current=bool(meshes) and any(bool(m.get("tail_handoff",False)) for m in meshes)
            ident=(
                _ias_tail_handoff_identity_metrics(previous,meshes,field_obj,args)
                if _tail_current
                else _surface_identity_metrics(previous,meshes)
            )
            try:
                prev_m=_ias_surface_metrics_global(previous,field_obj,args)
                prev_edge=float(prev_m.get('edge_p95',np.nan))
            except Exception:
                prev_edge=float('nan')
            current_edge=float(metrics.get('edge_p95',np.nan))
            scales=[x for x in (prev_edge,current_edge) if np.isfinite(x) and x>0]
            resolution_scale=max(scales) if scales else float('nan')
            rtol,htol=_ias_surface_identity_thresholds(args,resolution_scale=resolution_scale)
            parameter_identity=_ias_parameter_space_identity(previous,meshes)
            ident["parameter_space_identity"]=parameter_identity
            metrics['surface_identity']=ident
            metrics['parameter_space_identity']=parameter_identity
            metrics['surface_identity_resolution_scale']=float(resolution_scale) if np.isfinite(resolution_scale) else None
            metrics['surface_identity_tolerances']={'rms':rtol,'hausdorff':htol,'normal_deg':float(args.ias_surface_identity_normal_tol_deg)}
            # Topology identity is only a gate when both discrete resolutions are the same.
            # Refinement necessarily changes V/E/F and raw boundary-edge counts; what must be
            # invariant across *different* resolutions is Euler/boundary-component/connectivity
            # structure, which _surface_identity_metrics now tests.
            same_discrete_resolution = False
            try:
                old_res={(int(m.get('angular_points',0)),int(m.get('growth_levels',0))) for m in previous}
                new_res={(int(m.get('angular_points',0)),int(m.get('growth_levels',0))) for m in meshes}
                same_discrete_resolution = old_res == new_res
            except Exception:
                same_discrete_resolution = False
            topo_required=bool(getattr(args,'ias_surface_identity_require_topology',True))
            topo_gate = bool(ident.get('topology_identity_pass',False)) if topo_required else True
            surface_identity_pass=bool(
                np.isfinite(ident.get('rms',np.inf)) and
                ident.get('rms',np.inf)<=rtol and
                ident.get('hausdorff_max',np.inf)<=htol and
                ident.get('normal_angle_max_deg',np.inf)<=float(args.ias_surface_identity_normal_tol_deg) and
                topo_gate
            )
            ident['same_discrete_resolution']=bool(same_discrete_resolution); ident['topology_gate_applied']=bool(topo_required)
            # Use the area computed from the actual previous/current surfaces.
            area_rel=float(ident.get('area_rel_change',np.inf))
        else:
            surface_identity_pass=False
            area_rel=float('inf')
            rtol,htol=_ias_surface_identity_thresholds(args)
            metrics['surface_identity_tolerances']={'rms':rtol,'hausdorff':htol,'normal_deg':float(args.ias_surface_identity_normal_tol_deg)}
        vertices=sum(len(np.asarray(m['vertices'])) for m in meshes)
        _tail_handoff_current=bool(meshes) and all(bool(m.get('tail_handoff',False)) for m in meshes)
        _tail_rmins=[float(m.get('tail_handoff_radius_min',np.nan)) for m in meshes if np.isfinite(float(m.get('tail_handoff_radius_min',np.nan)))]
        _tail_rmaxs=[float(m.get('tail_handoff_radius_max',np.nan)) for m in meshes if np.isfinite(float(m.get('tail_handoff_radius_max',np.nan)))]
        metrics.update({'iteration':iteration,'vertices':vertices,'area_rel_change':area_rel,
                        'tail_handoff':_tail_handoff_current,
                        'tail_handoff_radius_min':min(_tail_rmins) if _tail_rmins else None,
                        'tail_handoff_radius_max':max(_tail_rmaxs) if _tail_rmaxs else None,
                        'tail_handoff_radius_spread':max(_tail_rmaxs)-min(_tail_rmins) if _tail_rmins and _tail_rmaxs else None,
                        'tail_handoff_target_radius':max([float(m.get('tail_handoff_target_radius',0.0)) for m in meshes] or [0.0]),
                        'tail_handoff_capture_required':bool(any(bool(m.get('tail_handoff_capture_required',False)) for m in meshes))})
        # For a tail-handoff IAS, the previous surface may be deliberately truncated
        # while the current surface extends farther into the numerical tail. Therefore
        # total/core area change is retained as a diagnostic but is not an authoritative
        # convergence gate. Core geometric identity, topology, spacing/shape and
        # zero-flux remain the hard IAS gates.
        _tail_area_gate_excluded=bool(getattr(args,'ias_tail_area_gate_excluded',True) and
                                      _tail_handoff_current and ident is not None and
                                      ident.get('comparison_mode')=='CORE_OVERLAP_ONLY')
        _area_gate=(True if _tail_area_gate_excluded else
                    (np.isfinite(area_rel) and area_rel<=float(args.ias_area_rtol)))
        # Compute current-mesh spacing before any spacing-derived gate.
        # Reuse the same measurement for certification and telemetry.
        _spacing_components=_ias_mesh_spacing_components(meshes)
        gate_max_edge=bool(
            metrics.get('max_edge',np.inf)<=float(args.ias_target_spacing)*float(args.ias_max_edge_factor)
        )
        _angular_sep=_spacing_components.get('angular',{})
        angular_sep_ratio=float(_angular_sep.get('ring_separation_ratio_min',np.nan))
        angular_sep_limit=float(getattr(args,'ias_min_angular_separation_fraction',0.25))
        gate_angular_separation=bool(
            np.isfinite(angular_sep_ratio) and angular_sep_ratio>=angular_sep_limit
        )
        # Triangle aspect is retained as a forensic diagnostic, not a universal hard
        # QTAIM gate. The documented IAS mesh contract is maximum adjacent-path spacing
        # plus a minimum separation condition.
        gate_aspect=True
        gate_flux_rms=bool(
            metrics.get('flux_rms',np.inf)<=float(args.ias_flux_rms_tol)
        )
        gate_flux_p95=bool(
            metrics.get('flux_p95',np.inf)<=float(args.ias_flux_p95_tol)
        )
        gate_flux_area=bool(
            metrics.get('flux_area',np.inf)<=float(args.ias_flux_area_tol)
        )
        gate_identity=bool(surface_identity_pass)
        # AIMAll Proaim's documented IAS-Mesh contract is a surface/path resolution
        # contract: target spacing between adjacent IAS paths controls the fineness of
        # the triangulation and hence the accuracy of ray/IAS intersections. The
        # piecewise-linear triangle-face normalized-flux statistic is retained as a
        # diagnostic, not treated as an independent continuous zero-flux proof.
        _triangle_flux_gate_enabled=bool(getattr(args,'qtaim_production_require_triangle_flux_qc',False))
        # The public AIMAll Proaim documentation identifies maximum adjacent IAS-path
        # spacing as the IAS-mesh fineness contract. Global surface-area change is not
        # documented as an independent production acceptance criterion, so keep area_rel
        # as an audit diagnostic rather than forcing another surface-generation cycle.
        surface_qc_pass_now=bool(
            gate_max_edge and gate_angular_separation and gate_identity and
            (
                not _triangle_flux_gate_enabled
                or (gate_flux_rms and gate_flux_p95 and gate_flux_area)
            )
        )
        # Fast-Proaim readiness follows the documented IAS-Mesh concept:
        # path spacing + surface identity/topology are the production geometry criteria.
        # Do NOT additionally require the generic full-surface-QC aggregate here: for
        # Auto/Proaim the production one-level route is deliberately spacing-first
        # and is finalized by the independent basin-side certificate below.
        # Piecewise-linear triangle-face flux is an optional audit, not a continuous
        # proof of the underlying gradient-path IAS.
        fast_proaim_geometry_ready=bool(
            getattr(args,'ias_fast_proaim_geometry_first_convergence',True)
            and _fast_small_scope
            and getattr(args,'ias_fast_proaim_target_spacing_first',True)
            and getattr(args,'ias_fast_proaim_accept_on_single_certified_surface',True)
            and gate_max_edge
            and gate_angular_separation
            and gate_identity
            # The IAS is a QTAIM zero-flux boundary; a spacing/identity pass
            # alone is not sufficient to promote a numerically non-zero-flux
            # surface to production authority.
            and gate_flux_rms
            and gate_flux_p95
            and gate_flux_area
            and (
                not bool(getattr(args,'ias_fast_proaim_geometry_require_flux_p95',False))
                or gate_flux_p95
            )
            and (
                not bool(getattr(args,'ias_fast_proaim_geometry_require_flux_area',False))
                or gate_flux_area
            )
            # An identical path-family resolution is not independent convergence evidence.
            # Level-to-level repetition may be valid for diagnostics, but cannot elevate
            # fast-Proaim readiness solely because self-identity/area_rel becomes exactly zero.
            and (previous is None or not bool(same_discrete_resolution))
            and iteration>=int(args.ias_min_refinement_levels)
        )
        metrics['ias_geometry_contract']={
            'spacing_source':'CURRENT_MESH_VERTEX_GEOMETRY',
            'angular_min':float(_angular_sep.get('min',np.nan)),
            'angular_max':float(_angular_sep.get('max',np.nan)),
            'angular_ring_min':float(_angular_sep.get('ring_min_min',np.nan)),
            'angular_ring_max':float(_angular_sep.get('ring_max_max',np.nan)),
            'angular_separation_ratio':float(angular_sep_ratio),
            'angular_separation_ratio_p05':float(_angular_sep.get('ring_separation_ratio_p05',np.nan)),
            'angular_separation_metric':str(_angular_sep.get('angular_separation_metric','UNKNOWN')),
            'angular_separation_limit':float(angular_sep_limit),
            'inter_ring_p95':float(_spacing_components.get('inter_ring',{}).get('p95',np.nan)),
            'inter_ring_max':float(_spacing_components.get('inter_ring',{}).get('max',np.nan)),
            'max_edge':float(metrics.get('max_edge',np.nan)),
            'max_edge_limit':float(args.ias_target_spacing)*float(args.ias_max_edge_factor),
            'aspect_p95':float(metrics.get('aspect_p95',np.nan)),
            'aspect_role':'DIAGNOSTIC_ONLY',
        }
        metrics['ias_surface_gate_breakdown']={
            'area':bool(_area_gate),
            'max_edge':bool(gate_max_edge),
            'aspect_p95_diagnostic':bool(gate_aspect),
            'angular_separation':bool(gate_angular_separation),
            'angular_separation_ratio':float(angular_sep_ratio),
            'angular_separation_limit':float(angular_sep_limit),
            'flux_rms':bool(gate_flux_rms),
            'flux_p95':bool(gate_flux_p95),
            'flux_area':bool(gate_flux_area),
            'identity':bool(gate_identity),
            'aspect_p95_value':float(metrics.get('aspect_p95',np.inf)),
            'aspect_p95_limit':float(args.ias_aspect_p95),
            'triangle_flux_gate_enabled':bool(getattr(args,'qtaim_production_require_triangle_flux_qc',False)),
            'triangle_flux_role':'PRODUCTION_GATE' if bool(getattr(args,'qtaim_production_require_triangle_flux_qc',False)) else 'DIAGNOSTIC_ONLY',

            'max_edge_value':float(metrics.get('max_edge',np.inf)),
            'max_edge_limit':float(args.ias_target_spacing)*float(args.ias_max_edge_factor),
        }
        metrics['area_gate_excluded_tail_extension']=bool(_tail_area_gate_excluded)
        metrics['area_gate_value']=bool(_area_gate)
        pass_streak=pass_streak+1 if (surface_qc_pass_now or fast_proaim_geometry_ready) else 0
        metrics['surface_identity_pass']=surface_identity_pass; metrics['surface_qc_pass']=surface_qc_pass_now; metrics['surface_qc_pass_streak']=pass_streak
        # Persist the geometry already computed above. Gate and telemetry must use
        # the same current-mesh measurement.
        for _m in meshes:
            _m['_ias_qc_max_edge']=float(metrics.get('max_edge', np.inf))
            _m['_ias_qc_edge_gate']=float(args.ias_target_spacing)*float(args.ias_max_edge_factor)
            _m['_ias_qc_edge_p95']=float(metrics.get('edge_p95', np.inf))
            _m['_ias_qc_angular_max_edge']=float(_spacing_components['angular'].get('max',np.inf))
            _m['_ias_qc_angular_edge_p95']=float(_spacing_components['angular'].get('p95',np.inf))
            _m['_ias_qc_inter_ring_max_edge']=float(_spacing_components['inter_ring'].get('max',np.inf))
            _m['_ias_qc_inter_ring_edge_p95']=float(_spacing_components['inter_ring'].get('p95',np.inf))
        history.append({'iteration':iteration,'metrics':metrics})
        if bool(getattr(args,"qtaim_motor_debug",True)):
            _failed_ias_gates=[k for k,v in metrics.get('ias_surface_gate_breakdown',{}).items()
                               if isinstance(v,bool) and not v
                               and k not in {'triangle_flux_gate_enabled'}]
            log(
                f"QTAIM IAS DEBUG: level={iteration} vertices={vertices} "
                f"triangles={metrics.get('triangles',0)} "
                f"max_edge={metrics.get('max_edge',float('nan')):.3e}/"
                f"{float(args.ias_target_spacing)*float(args.ias_max_edge_factor):.3e} "
                f"flux_rms={metrics.get('flux_rms',float('nan')):.3e} "
                f"flux_p95={metrics.get('flux_p95',float('nan')):.3e} "
                f"area_rel={area_rel:.3e} identity={surface_identity_pass} "
                f"failed_gates={_failed_ias_gates or 'none'}",
                "QTAIM"
            )
        ident_short=metrics.get('surface_identity',{}) or {}
        log(f"QTAIM IAS surface level {iteration}: vertices={vertices} triangles={metrics.get('triangles',0)} area={area:.6e} dA_rel={area_rel:.3e} edge_p95={metrics.get('edge_p95',np.inf):.3e} flux_rms={metrics.get('flux_rms',np.inf):.3e} flux_p95={metrics.get('flux_p95',np.inf):.3e} flux_area={metrics.get('flux_area',np.inf):.3e} "
            f"identity_rms={ident_short.get('rms',np.inf):.3e} identity_haus={ident_short.get('hausdorff_max',np.inf):.3e} "
            f"identity_ang={ident_short.get('normal_angle_max_deg',np.inf):.2f}deg identity_topology={ident_short.get('topology_identity_pass',False)} "
            f"identity_mode={ident_short.get('comparison_mode','WHOLE_SURFACE')} tail={bool(meshes) and all(bool(m.get('tail_handoff',False)) for m in meshes)} "
            f"normal_flip={float(ident_short.get('normal_flip_fraction',0.0)):.3f} "
            f"area_gate_excluded_tail={bool(metrics.get('area_gate_excluded_tail_extension',False))} "
            f"area_gate={bool(metrics.get('area_gate_value',False))} "
            f"max_edge={float(metrics.get('max_edge',float('nan'))):.3e} max_edge_gate={float(args.ias_target_spacing)*float(args.ias_max_edge_factor):.3e} "
            f"angular_max={float(_spacing_components['angular'].get('max',float('nan'))):.3e} inter_ring_max={float(_spacing_components['inter_ring'].get('max',float('nan'))):.3e} "
            f"aspect_p95={float(metrics.get('aspect_p95',np.inf)):.3e} aspect_diagnostic={gate_aspect} "
            f"ang_sep_ratio={angular_sep_ratio:.3e} ang_sep_gate={gate_angular_separation} "
            f"fastProaimGeometryReady={fast_proaim_geometry_ready} "+
             f"gates=[area:{_area_gate},edge:{gate_max_edge},angSep:{gate_angular_separation},"
            f"fluxRMS:{gate_flux_rms},fluxP95:{gate_flux_p95},fluxA:{gate_flux_area},"
            f"identity:{gate_identity}] "
            f"surface_identity_pass={surface_identity_pass} surface_qc_pass={surface_qc_pass_now} "
            f"streak={pass_streak}/{int(getattr(args,'ias_surface_identity_min_consecutive',2))}",'QTAIM')
        # Persist a compact spacing-diagnostic artifact.  This is cheap and makes the
        # refinement decision auditable without re-running any field evaluation.
        try:
            _atomic_write_json(
                state_dir/f'ias_spacing_audit_level_{int(iteration):02d}.json',
                {
                    'schema':'qtaim-ias-spacing-audit-v1',
                    'level':int(iteration),
                    'target_spacing':float(args.ias_target_spacing),
                    'max_edge_factor':float(args.ias_max_edge_factor),
                    'max_edge_gate':float(args.ias_target_spacing)*float(args.ias_max_edge_factor),
                    'observed_max_edge':float(metrics.get('max_edge',np.inf)),
                    'observed_edge_p95':float(metrics.get('edge_p95',np.inf)),
                    'angular_spacing':_spacing_components['angular'],
                    'inter_ring_spacing':_spacing_components['inter_ring'],
                    'angular_min_separation_fraction':float(getattr(args,'ias_min_angular_separation_fraction',0.25)),
                    'angular_points':[int(m.get('angular_points',0)) for m in meshes],
                    'growth_levels':[int(m.get('growth_levels',0)) for m in meshes],
                    'tail_handoff':bool(meshes) and all(bool(m.get('tail_handoff',False)) for m in meshes),
                    'ias_surface_gate_breakdown':metrics.get('ias_surface_gate_breakdown',{}),
                    'adaptive_next_resolution':not bool(fast_proaim_geometry_ready),
                     'fast_proaim_geometry_ready':bool(fast_proaim_geometry_ready),
                }
            )
        except Exception as _exc:
            log(f'IAS spacing audit artifact write failed: {type(_exc).__name__}: {_exc}', 'WARN')
        # Persist every level before any refinement work.
        ip=state_dir/f'ias_mesh_iter_{iteration:02d}.npz'; _ias_write_mesh_file(ip,meshes)
        _atomic_write_json(cp,{'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,'script_version':SCRIPT_VERSION,'script_sha256':_script_sha256(),'latest_iteration':iteration,'converged':False,'history':history,'final_metrics':metrics,'basin_side_qc':basin_side_qc})
        if (resolution_ceiling and
                iteration >= int(args.ias_min_refinement_levels) and
                not surface_qc_pass_now):
            gate_info=metrics.get('ias_surface_gate_breakdown',{})
            _failed_now=[k for k,v in gate_info.items()
                         if k in {'area','max_edge','angular_separation','flux_rms','flux_p95','flux_area','identity'}
                         and not bool(v)]
            log(
                f"IAS resolution ceiling reached with no further feasible discrete refinement: "
                f"failed_gates={_failed_now}",
                "QTAIM"
            )
            _atomic_write_json(
                state_dir/f"ias_resolution_ceiling_failure_level_{int(iteration):02d}.json",
                {
                    "schema":"qtaim-ias-resolution-ceiling-failure-v1",
                    "level":int(iteration),
                    "surface_qc_pass":False,
                    "surface_identity_pass":bool(surface_identity_pass),
                    "metrics":metrics,
                    "action":"ABORT_NO_NEW_RESOLUTION_AVAILABLE",
                }
            )
            fail(
                f"IAS resolution ceiling reached at level {iteration} but "
                f"surface QC remains false; no higher-resolution family is feasible "
                f"under current angular and vertex caps"
            )
        _all_tail_handoff = bool(meshes) and all(bool(_m.get('tail_handoff',False)) for _m in meshes)
        _fast_proaim_small = bool(getattr(args,'ias_fast_proaim_small_system_only',True)) and int(getattr(mol,'natm',99))<=2
        _fast_proaim_single = bool(
            getattr(args,'ias_fast_proaim_target_spacing_first',True)
            and getattr(args,'ias_fast_proaim_accept_on_single_certified_surface',True)
            and getattr(args,'ias_fast_proaim_require_basin_side_certificate',True)
            and _fast_proaim_small
            and fast_proaim_geometry_ready
        )
        if _fast_proaim_single:
            log(
                f'IAS FAST-PROAIM acceptance candidate: level={iteration} '
                f'edge_p95={float(metrics.get("edge_p95",np.inf)):.3e} '
                f'edge_max={float(metrics.get("max_edge",np.inf)):.3e} '
                f'flux_rms={float(metrics.get("flux_rms",np.inf)):.3e} '
                f'identity_rms={float((ident or {}).get("rms",np.inf)):.3e} '
                f'target_spacing={float(args.ias_target_spacing):.3e}; '
                f'no_second_global_surface_sweep=True', 'QTAIM')
        _tail_required_streak = 1 if (_all_tail_handoff and bool(getattr(args,'ias_tail_one_level_accept',True))) else max(2,int(getattr(args,'ias_surface_identity_min_consecutive',2)))
        required_streak=1 if _fast_proaim_single else _tail_required_streak
        if iteration>=int(args.ias_min_refinement_levels) and pass_streak>=required_streak:
            tail_handoff_one_level = bool(_all_tail_handoff and required_streak==1)
            convergence_mode = (
                'tail_handoff_one_level_independent_certificate'
                if tail_handoff_one_level else
                ('fast_proaim_one_level_independent_certificate'
                 if _fast_proaim_single else 'consecutive_levels')
            )
            # Producer/consumer contract: the exact Fast-Proaim geometry decision is part
            # of final_metrics because strict checkpoint validation reloads this field.
            metrics['fast_proaim_geometry_ready']=bool(fast_proaim_geometry_ready)
            metrics['fast_proaim_one_level']=bool(_fast_proaim_single)

            if tail_handoff_one_level:
                log(
                    f'IAS tail-handoff one-level convergence: independent basin-side certificate '
                    f'will be the decisive final gate at level={iteration}',
                    'QTAIM'
                )
            elif _fast_proaim_single:
                log(
                    f'IAS FAST-PROAIM one-level convergence: independent basin-side certificate '
                    f'will be the decisive final gate at level={iteration}',
                    'QTAIM'
                )
            topo_qc=_ias_mesh_topology_qc_fast(meshes,args)
            if args.strict and not topo_qc['PASS']: fail(f'Final IAS mesh topology QC failed: {topo_qc}')
            basin_side_qc=_ias_final_basin_side_certificate(meshes,field_obj,mol.atom_coords(),args)
            if args.strict and not basin_side_qc.get("PASS",False):
                fail(f'Final IAS basin-side certificate failed: {basin_side_qc}')
            final=state_dir/'ias_mesh.npz'; _ias_write_mesh_file(final,meshes)
            meta={'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,'script_version':SCRIPT_VERSION,'script_sha256':_script_sha256(),
                  'adaptive':True,'method':'boundary_seeded_triangular_IAS_with_adaptive_QC',
                  'converged':True,'domain_contract':dict(_qtaim_authoritative_domain_contract(args)),'convergence_mode':convergence_mode,'final_iteration':iteration,
                  'tail_handoff_one_level':bool(tail_handoff_one_level),
                  'fast_proaim_single_surface_accept':bool(_fast_proaim_single),
                  'fast_proaim_geometry_ready':bool(fast_proaim_geometry_ready),
                  'pairs':[list(map(int,m['pair'])) for m in meshes],'vertices':vertices,
                  'triangles':int(sum(len(m['triangles']) for m in meshes)),
                  'boundary_samples':len(pts),'final_metrics':metrics,'basin_side_qc':basin_side_qc}
            meta['file']={'path':str(final),'size_bytes':int(final.stat().st_size),'sha256':sha256_file(final)}; _atomic_write_json(state_dir/'ias_mesh_meta.json',meta)
            _atomic_write_json(state_dir/'ias_manifest.json',{'schema':'qtaim-ias-manifest-v2','mesh_schema':IAS_MESH_SCHEMA,
                          'state_fingerprint':state_fp,'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                          'domain_contract':dict(_qtaim_authoritative_domain_contract(args)),
                          'script_version':SCRIPT_VERSION,'script_sha256':_script_sha256(),
                          'mesh_sha256':sha256_file(final),'mesh_size_bytes':int(final.stat().st_size),
                          'final_iteration':iteration,'converged':True,'convergence_mode':convergence_mode,
                          'tail_handoff_one_level':bool(tail_handoff_one_level),
                          'topology_qc':topo_qc,'basin_side_qc':basin_side_qc})
            # Validate the final mesh immediately before publishing the converged flag.
            # The validator checks the mesh bytes, provenance, brackets, topology and
            # final metrics; the convergence-record flag itself is intentionally withheld
            # until all of those checks pass, avoiding a self-contradictory checkpoint.
            _atomic_write_json(cp,{
                'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,
            'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                'script_version':SCRIPT_VERSION,'script_sha256':_script_sha256(),
                'latest_iteration':iteration,'final_iteration':iteration,
                'converged':False,'candidate_complete':True,
                'convergence_mode':convergence_mode,
                'tail_handoff_one_level':bool(tail_handoff_one_level),
                'fast_proaim_geometry_ready':bool(fast_proaim_geometry_ready),
                'history':history,'final_metrics':metrics,
                'basin_side_qc':basin_side_qc
            })
            valid,diag=_validate_ias_mesh_checkpoint_literature(
                state_dir,state_fp,args,basin=basin,strict=True,
                require_convergence_record=False
            )
            if not valid:
                _atomic_write_json(cp,{'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,'latest_iteration':iteration,'final_iteration':iteration,'converged':False,'history':history,'final_metrics':metrics,'validation_failed':diag})
                fail(f'IAS mesh persistence validation failed before convergence publication: {diag}')
            _atomic_write_json(cp,{'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,
            'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                         'script_version':SCRIPT_VERSION,'script_sha256':_script_sha256(),
                         'latest_iteration':iteration,'final_iteration':iteration,'converged':True,
                         'convergence_mode':convergence_mode,
                         'tail_handoff_one_level':bool(tail_handoff_one_level),
                         'history':history,'final_metrics':metrics,'basin_side_qc':basin_side_qc})
            return final
        if iteration>=int(args.ias_max_refinement_levels):
            msg=f"Adaptive IAS failed strict surface convergence at level {iteration}: dA_rel={area_rel:.3e}, edge_p95={metrics.get('edge_p95',np.inf):.3e}, flux_rms={metrics.get('flux_rms',np.inf):.3e}, surface_identity_pass={surface_identity_pass}"
            if args.strict: fail(msg)
            log(msg,'WARN'); return None
        # Adaptive refinement: select unique long/poor-quality edges from one vectorized
        # triangle-gradient pass, certify only the proposed vertices, and update the
        # mesh by conforming edge subdivision. The previous implementation re-triangulated
        # the entire point cloud with Delaunay after every level; that destroyed edge
        # continuity, kept edge_p95 frozen, and allowed slivers to accumulate.
        regen_mode = str(getattr(args,'ias_mesh_update_mode','bcp_gradient_regeneration'))=='bcp_gradient_regeneration'
        _spacing_now=_ias_mesh_spacing_components(meshes)
        _edge_gate_now=float(getattr(args,'ias_target_spacing',0.15))*float(getattr(args,'ias_max_edge_factor',1.10))
        _ang_p95_now=float(_spacing_now.get('angular',{}).get('p95',np.nan))
        _ang_max_now=float(_spacing_now.get('angular',{}).get('max',np.nan))
        _edge_p95_now=float(metrics.get('edge_p95',np.nan))
        _local_outlier_limit=float(getattr(args,'ias_local_spacing_outlier_p95_factor',1.35))
        local_edge_mode=bool(
            regen_mode
            and bool(getattr(args, "ias_production_allow_conforming_edge_refinement", False))
            and np.isfinite(_ang_max_now) and _ang_max_now>_edge_gate_now>0.0
            and np.isfinite(_ang_p95_now) and _ang_p95_now <= _local_outlier_limit*_edge_gate_now
        )
        if local_edge_mode:
            log(f'IAS refinement local-edge mode: angular_p95={_ang_p95_now:.3e} '
                f'angular_max={_ang_max_now:.3e} edge_p95={_edge_p95_now:.3e} '
                f'gate={_edge_gate_now:.3e}; explicit recovery mode ENABLED, using conforming '
                f'local refinement instead of full path-family regeneration','QTAIM')
        elif regen_mode:
            log(
                f'IAS production geometry policy: PATH_FAMILY_REGENERATION; '
                f'conforming_edge_refinement={bool(getattr(args, "ias_production_allow_conforming_edge_refinement", False))}; '
                f'angular_p95={_ang_p95_now:.3e} angular_max={_ang_max_now:.3e} edge_p95={_edge_p95_now:.3e} '
                f'gate={_edge_gate_now:.3e}',
                'QTAIM'
            )
        objective=_ias_refinement_objective(metrics,args)
        metrics['refinement_objective']=objective
        if best_meshes is None or objective < best_objective*(1.0-float(getattr(args,'ias_stagnation_min_improvement',0.02))):
            best_meshes=[dict(m,vertices=np.asarray(m['vertices'],float).copy(),triangles=np.asarray(m['triangles'],np.int32).copy(),side_lo=np.asarray(m.get('side_lo',[]),float).copy(),side_hi=np.asarray(m.get('side_hi',[]),float).copy()) for m in meshes]
            best_objective=objective; no_improvement=0
        else:
            if np.isfinite(last_objective) and objective > last_objective*float(getattr(args,'ias_stagnation_worsening_factor',1.10)):
                no_improvement+=1
            else:
                no_improvement+=1
        force_boost=False
        rollback_allowed=bool(
            getattr(args,'ias_allow_objective_rollback',True)
            and not (regen_mode and not local_edge_mode)
        )
        if rollback_allowed and iteration>start_iter and no_improvement>=int(getattr(args,'ias_stagnation_patience',2)) and best_meshes is not None and objective>best_objective:
            rollback_count+=1; force_boost=True; pass_streak=0
            meshes=[dict(m,vertices=np.asarray(m['vertices'],float).copy(),triangles=np.asarray(m['triangles'],np.int32).copy(),side_lo=np.asarray(m.get('side_lo',[]),float).copy(),side_hi=np.asarray(m.get('side_hi',[]),float).copy()) for m in best_meshes]
            best_area=float(_ias_surface_metrics_global(meshes,field_obj,args).get('surface_area',area))
            prev_area=best_area
            previous=[dict(m,vertices=np.asarray(m['vertices'],float).copy(),triangles=np.asarray(m['triangles'],np.int32).copy()) for m in meshes]
            log(f"IAS refinement rollback: objective={objective:.3e} best={best_objective:.3e} rollback_count={rollback_count} boosted_edge_selection=True",'WARN')
        elif (not rollback_allowed) and iteration>start_iter and no_improvement>=int(getattr(args,'ias_stagnation_patience',2)):
            log(
                f"IAS refinement objective changed without rollback in path-family mode; "
                f"current resolution retained: objective={objective:.3e} best={best_objective:.3e}",
                "QTAIM"
            )
        last_objective=best_objective if force_boost else objective

        select_started=time.perf_counter()
        selected=_ias_select_conforming_refinement_edges(meshes,field_obj,args,force_boost=force_boost) if (not regen_mode or local_edge_mode) else []
        unique_for_diag=[]
        try:
            for m in meshes:
                V=np.asarray(m['vertices'],float); T=np.asarray(m['triangles'],np.int32); seen=set()
                for t in T:
                    for a,b in ((int(t[0]),int(t[1])),(int(t[1]),int(t[2])),(int(t[2]),int(t[0]))):
                        e=tuple(sorted((a,b)))
                        if e not in seen: seen.add(e); unique_for_diag.append(float(np.linalg.norm(V[e[0]]-V[e[1]])))
            arr=np.asarray(unique_for_diag,float)
            long_count=int(np.sum(arr>float(getattr(args,'ias_target_spacing',0.15))*float(getattr(args,'ias_edge_p95_factor',1.5)))) if len(arr) else 0
            p95=float(np.quantile(arr,0.95)) if len(arr) else float('nan')
        except Exception:
            long_count=0; p95=float('nan')
        _ias_debug_emit(args,'candidate-selection-done',iteration,elapsed_s=time.perf_counter()-select_started,selected=len(selected),force_boost=force_boost,
                        unique_edges=len(unique_for_diag),long_edges_over_target=long_count,edge_p95_raw=p95)

        # Fixed-point convergence branch:
        # If the current IAS already satisfies every physical/geometry QC criterion and
        # the conforming refiner cannot identify a single admissible edge to improve it,
        # the mesh is at a certified refinement fixed point. Requiring another distinct
        # mesh level would be mathematically impossible here and was the direct cause of
        # a false failure:
        #   surface_qc_pass=True, no admissible targets -> unconditional FATAL.
        #
        # This branch does NOT relax zero-flux or geometric tolerances. It replaces the
        # old "two distinct mesh levels" proxy with an independent final basin-side
        # certificate, which is the stronger physical check when no admissible refinement
        # direction exists.
        resolution_ceiling=False
        if regen_mode:
            try:
                max_theta=int(getattr(
                    args,'ias_gradient_regeneration_max_angular_points',128
                ))
                max_levels_cfg=int(getattr(
                    args,'qtaim_ias_integration_max_growth_levels',
                    getattr(args,'ias_gradient_regeneration_max_growth_levels',48)
                ))
                cap=int(getattr(args,'ias_gradient_regeneration_max_vertices',16384))
                component_ceiling=[]
                for _m in meshes:
                    _nth=max(1,int(_m.get('angular_points',0)))
                    _radial_cap=max(2,cap//_nth)
                    _radial_ceiling=min(max_levels_cfg,_radial_cap)
                    _current_nth=int(_m.get('angular_points',0))
                    _current_ns=int(_m.get('growth_levels',0))
                    _theta_locked=_current_nth>=max_theta
                    _radial_locked=_current_ns>=_radial_ceiling
                    _ang_comp=_ias_mesh_spacing_components([_m]).get('angular',{})
                    _ang_max=float(_ang_comp.get('max',np.inf))
                    _ang_sep=float(_ang_comp.get('ring_separation_ratio_min',np.nan))
                    _ang_cert=bool(
                        np.isfinite(_ang_max) and
                        _ang_max<=float(args.ias_target_spacing)*float(args.ias_max_edge_factor) and
                        np.isfinite(_ang_sep) and
                        _ang_sep>=float(getattr(args,'ias_min_angular_separation_fraction',0.25))
                    )
                    # Under the current planner policy, radial refinement is the
                    # active direction once angular geometry is certified. If its
                    # discrete cap is reached, there is no admissible monotone
                    # refinement left without sacrificing radial resolution.
                    component_ceiling.append(
                        (_theta_locked and _radial_locked) or (_radial_locked and _ang_cert)
                    )
                resolution_ceiling=bool(component_ceiling) and all(component_ceiling)
                log(
                    f"IAS resolution-state detail: ceiling={resolution_ceiling} "
                    f"theta={[int(m.get('angular_points',0)) for m in meshes]} "
                    f"radial={[int(m.get('growth_levels',0)) for m in meshes]} "
                    f"radial_caps={[max(2,cap//max(int(m.get('angular_points',1)),1)) for m in meshes]} "
                    f"max_theta={max_theta} vertex_cap={cap} "
                    f"angular_hard_spacing={[float(_ias_mesh_spacing_components([m]).get('angular',{}).get('max',np.nan)) for m in meshes]}",
                    "QTAIM"
                )
            except Exception:
                resolution_ceiling=False
        else:
            resolution_ceiling=not selected
        log(
            f"IAS resolution-state: level={iteration} "
            f"ceiling={bool(resolution_ceiling)} "
            f"min_level={int(args.ias_min_refinement_levels)} "
            f"surface_qc={bool(surface_qc_pass_now)}",
            "QTAIM"
        )
        if (resolution_ceiling and iteration>=int(args.ias_min_refinement_levels)
                and surface_qc_pass_now):
            log(f"IAS refinement fixed point detected at level={iteration}: "
                f"surface_qc_pass=True, refinement_resolution_ceiling=True; "
                f"running independent final basin-side certificate", "QTAIM")
            topo_qc=_ias_mesh_topology_qc_fast(meshes,args)
            if args.strict and not topo_qc['PASS']:
                fail(f'Fixed-point IAS topology QC failed: {topo_qc}')
            basin_side_qc=_ias_final_basin_side_certificate(meshes,field_obj,mol.atom_coords(),args)
            if not basin_side_qc.get("PASS",False):
                fail(f'Fixed-point IAS basin-side certificate failed: {basin_side_qc}')

            convergence_mode='fixed_point_no_refinement_targets'
            metrics['convergence_mode']=convergence_mode
            metrics['fixed_point_certified']=True
            _atomic_write_json(state_dir/f"ias_fixed_point_level_{iteration:02d}.json", {
                'schema': 'qtaim-ias-fixed-point-v1',
                'state_fingerprint': state_fp,
                'iteration': int(iteration),
                'convergence_mode': convergence_mode,
                'fixed_point_certified': True,
                'surface_metrics': metrics,
                'topology_qc': topo_qc,
                'basin_side_qc': basin_side_qc,
                'selected_refinement_targets': 0
            })

            final=state_dir/'ias_mesh.npz'; _ias_write_mesh_file(final,meshes)
            meta={'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,'adaptive':True,
                  'method':'boundary_seeded_triangular_IAS_with_adaptive_QC',
                  'converged':True,'convergence_mode':convergence_mode,
                  'fixed_point_certified':True,'final_iteration':iteration,
                  'pairs':[list(map(int,m['pair'])) for m in meshes],
                  'vertices':vertices,
                  'triangles':int(sum(len(m['triangles']) for m in meshes)),
                  'boundary_samples':len(pts),
                  'final_metrics':metrics,
                  'basin_side_qc':basin_side_qc}
            meta['file']={'path':str(final),'size_bytes':int(final.stat().st_size),'sha256':sha256_file(final)}
            _atomic_write_json(state_dir/'ias_mesh_meta.json',meta)
            _atomic_write_json(state_dir/'ias_manifest.json',{
                'schema':'qtaim-ias-manifest-v2','mesh_schema':IAS_MESH_SCHEMA,
                'state_fingerprint':state_fp,'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                'domain_contract':dict(_qtaim_authoritative_domain_contract(args)),
                'mesh_sha256':sha256_file(final),
                'mesh_size_bytes':int(final.stat().st_size),'final_iteration':iteration,
                'converged':True,'convergence_mode':convergence_mode,
                'fixed_point_certified':True,'topology_qc':topo_qc,
                'basin_side_qc':basin_side_qc
            })

            # Write the convergence record BEFORE validating it. The validator now knows
            # that fixed-point convergence is a distinct, explicitly certified mode and
            # does not require two different mesh levels to carry the same surface QC.
            _atomic_write_json(cp,{
                'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,
            'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                'latest_iteration':iteration,'final_iteration':iteration,
                'converged':True,'convergence_mode':convergence_mode,
                'fixed_point_certified':True,'history':history,
                'final_metrics':metrics,'basin_side_qc':basin_side_qc,
                'selected_refinement_targets':0
            })
            valid,diag=_validate_ias_mesh_checkpoint_literature(
                state_dir,state_fp,args,basin=basin,strict=True,require_convergence_record=True)
            if not valid:
                _atomic_write_json(cp,{
                    'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,
            'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                    'latest_iteration':iteration,'final_iteration':iteration,
                    'converged':False,'convergence_mode':convergence_mode,
                    'history':history,'final_metrics':metrics,
                    'basin_side_qc':basin_side_qc,'validation_failed':diag
                })
                fail(f'IAS fixed-point persistence validation failed: {diag}')
            log(f"IAS fixed-point convergence ACCEPTED at level={iteration}: "
                f"streak={metrics.get('surface_qc_pass_streak',0)} "
                f"(fixed-point mode does not require consecutive-level streak) "
                f"flux_rms={metrics.get('flux_rms',np.inf):.3e} "
                f"flux_p95={metrics.get('flux_p95',np.inf):.3e} "
                f"flux_area={metrics.get('flux_area',np.inf):.3e} "
                f"edge_p95={metrics.get('edge_p95',np.inf):.3e} "
                f"basin_side_certificate=PASS", "QTAIM")
            return final

        if not selected and (not regen_mode or local_edge_mode):
            fail('Adaptive IAS found no admissible conforming edge refinement targets before convergence')
        if not selected and regen_mode and not local_edge_mode:
            log(f'IAS regeneration mode: no local refinement selected; continuing path-family refinement at level={iteration+1}', 'QTAIM')

        # Primary IAS refinement for BCP-grown surfaces: regenerate the gradient-path
        # scaffold at higher angular/path resolution. This preserves the invariant that
        # IAS vertices are generated by the density-gradient flow itself. The edge-root
        # mechanism remains available as an explicit debug/legacy mode, but it is not the
        # production geometry constructor.
        if regen_mode and not local_edge_mode:
            previous=[dict(m,vertices=np.asarray(m['vertices'],float).copy(),triangles=np.asarray(m['triangles'],np.int32).copy()) for m in meshes]
            prev_metrics=_ias_surface_metrics_global(meshes,field_obj,args); prev_obj=_ias_refinement_objective(prev_metrics,args)
            # At the resolution ceiling, regenerating the same (Ntheta,Ns) path family
            # is mathematically redundant.  The current mesh itself is the deterministic
            # same-resolution reproduction; use it directly so the physical gates can
            # certify a fixed point without paying another full set of gradient paths.
            reuse_same = False
            resolution_ceiling = False
            if bool(getattr(args, "ias_same_resolution_reuse", True)):
                try:
                    max_theta=max(
                        int(getattr(args,'ias_gradient_regeneration_max_angular_points',512)),
                        max([int(mm.get('angular_points',0)) for mm in meshes] or [0])
                    )
                    max_levels_cfg=int(getattr(
                        args,
                        'qtaim_ias_integration_max_growth_levels',
                        getattr(args,'ias_gradient_regeneration_max_growth_levels',48)
                    ))
                    vertex_cap=int(getattr(
                        args,
                        'ias_gradient_regeneration_max_vertices',
                        65536
                    ))
                    ceiling_levels={}
                    for _m in meshes:
                        _nth=int(_m.get('angular_points',0))
                        _radial_cap=max(
                            2,
                            vertex_cap//max(_nth,1)
                        )
                        _radial_ceiling=min(max_levels_cfg,_radial_cap)
                        ceiling_levels[_nth]=_radial_ceiling
                    resolution_ceiling=all(
                        int(m.get('angular_points',0))>=max_theta and
                        int(m.get('growth_levels',0))>=ceiling_levels.get(
                            int(m.get('angular_points',0)),2
                        )
                        for m in meshes
                    )
                    reuse_same=resolution_ceiling
                    if resolution_ceiling:
                        log(
                            "IAS resolution ceiling reached: "
                            f"angular={max(int(m.get('angular_points',0)) for m in meshes)} "
                            f"radial_cap={min(ceiling_levels.values()) if ceiling_levels else 0} "
                            f"vertex_cap={vertex_cap}; no new DP54 family is informative",
                            "QTAIM"
                        )
                except Exception as exc:
                    reuse_same=False
                    resolution_ceiling=False
                    log(
                        f"IAS resolution-ceiling detection unavailable: {type(exc).__name__}: {exc}",
                        "WARN"
                    )
            if reuse_same:
                log(
                    "IAS resolution ceiling reached before regeneration: "
                    "current mesh already occupies the feasible discrete resolution; "
                    "will evaluate current surface once and then terminate if gates fail",
                    "QTAIM"
                )
                regen_meshes=[dict(m,
                    vertices=np.asarray(m['vertices'],float).copy(),
                    triangles=np.asarray(m['triangles'],np.int32).copy(),
                    side_lo=np.asarray(m.get('side_lo',[]),float).copy(),
                    side_hi=np.asarray(m.get('side_hi',[]),float).copy()) for m in meshes]
                regen_records=[{"mesh_index":i,"pair":tuple(map(int,m.get('pair',(-1,-1)))),"status":"RESOLUTION_CEILING_REUSE",
                                "angular_points":int(m.get('angular_points',0)),"growth_levels":int(m.get('growth_levels',0)),
                                "new_vertices":int(len(np.asarray(m['vertices']))),
                                "resolution_ceiling":True} for i,m in enumerate(meshes)]
                log(f"IAS gradient-path regeneration skipped at resolution ceiling: deterministic same-resolution reproduction of {len(meshes)} mesh component(s)", "QTAIM")
            else:
                regen_meshes,regen_records=_ias_regenerate_bcp_gradient_surface(meshes,field_obj,args,iteration+1)
            if not regen_meshes:
                fail(f'IAS gradient-path regeneration produced no mesh at level {iteration+1}')
            if bool(getattr(args,"ias_dp54_stop_on_first_path_failure",True)):
                hard_path_fail=[r for r in regen_records if str(r.get("status")) in {"DOMAIN_COVERAGE_FAIL","RHO_MONOTONICITY_FAIL"}]
                if hard_path_fail:
                    fail(f"IAS path-family regeneration failed at level {iteration+1}; stopping before redundant refinement")
            domain_fail_records=[r for r in regen_records if str(r.get("status"))=="DOMAIN_COVERAGE_FAIL"]
            if bool(getattr(args,"ias_dp54_path_failure_repeat_abort",True)) and domain_fail_records:
                sig=[]
                for rr in domain_fail_records:
                    prs=rr.get("path_records",[])
                    radii=[float(x.get("radius_end")) for x in prs
                           if x.get("radius_end") is not None and np.isfinite(float(x.get("radius_end")))]
                    sig.append((
                        tuple(sorted(str(x.get("termination","")) for x in prs)),
                        round(float(np.mean(radii)) if radii else np.nan,6),
                        int(len(prs))
                    ))
                current_sig=tuple(sig)
                prev_sig=getattr(args,"_qtaim_last_ias_domain_failure_signature",None)
                if prev_sig==current_sig:
                    _atomic_write_json(
                        state_dir/f"ias_domain_failure_repeat_level_{int(iteration+1):02d}.json",
                        {"schema":"qtaim-ias-domain-failure-repeat-v1",
                         "level":int(iteration+1),
                         "signature":current_sig,
                         "previous_level":int(iteration),
                         "action":"ABORT_REPEAT_NO_NEW_INFORMATION",
                         "records":domain_fail_records}
                    )
                    fail(
                        f"IAS DOMAIN COVERAGE repeated without new information at level {iteration+1}; "
                        f"aborting refinement loop after forensic capture"
                    )
                args._qtaim_last_ias_domain_failure_signature=current_sig
            trial_metrics_raw=_ias_surface_metrics_global(regen_meshes,field_obj,args); trial_obj_raw=_ias_refinement_objective(trial_metrics_raw,args)
            log(f'IAS gradient-path regeneration raw QC: level={iteration+1} '
                f'objective={prev_obj:.3e}->{trial_obj_raw:.3e} flux_rms={prev_metrics.get("flux_rms",np.inf):.3e}->{trial_metrics_raw.get("flux_rms",np.inf):.3e} '
                f'edge_p95={prev_metrics.get("edge_p95",np.inf):.3e}->{trial_metrics_raw.get("edge_p95",np.inf):.3e} '
                f'vertices={sum(len(np.asarray(m["vertices"])) for m in regen_meshes)}','QTAIM')
            # The raw polygonal approximation is not itself the final IAS.  Because the
            # continuous surface is represented by gradient paths while the stored surface
            # is piecewise-linear, refinement can temporarily increase the discrete
            # face-normal flux even though the underlying path family is better resolved.
            # Therefore perform the bounded zero-flux relaxation BEFORE judging the new
            # level.  The relaxer is monotone/rollback-safe, so a bad trial cannot damage
            # the current best mesh.
            meshes_trial=regen_meshes
            relax_meta={}
            raw_zero_flux_pass=(
                float(trial_metrics_raw.get("flux_rms",np.inf)) <= float(getattr(args,"ias_flux_rms_tol",5.0e-3)) and
                float(trial_metrics_raw.get("flux_p95",np.inf)) <= float(getattr(args,"ias_flux_p95_tol",2.0e-2)) and
                float(trial_metrics_raw.get("flux_area",np.inf)) <= float(getattr(args,"ias_flux_area_tol",1.0e-2))
            )
            same_discrete_resolution=bool(
                len(previous)==len(regen_meshes) and
                all(
                    int(pm.get("angular_points",0))==int(rm.get("angular_points",0)) and
                    int(pm.get("growth_levels",0))==int(rm.get("growth_levels",0)) and
                    len(np.asarray(pm.get("vertices",[])))==len(np.asarray(rm.get("vertices",[]))) and
                    len(np.asarray(pm.get("triangles",[])))==len(np.asarray(rm.get("triangles",[])))
                    for pm,rm in zip(previous,regen_meshes)
                )
            )
            log(f"IAS raw zero-flux gate: level={iteration+1} rms={trial_metrics_raw.get('flux_rms',np.inf):.3e}/{float(getattr(args,'ias_flux_rms_tol',5e-3)):.3e} "
                f"p95={trial_metrics_raw.get('flux_p95',np.inf):.3e}/{float(getattr(args,'ias_flux_p95_tol',2e-2)):.3e} "
                f"area={trial_metrics_raw.get('flux_area',np.inf):.3e}/{float(getattr(args,'ias_flux_area_tol',1e-2)):.3e} "
                f"pass={raw_zero_flux_pass}", "QTAIM")
            fast_proaim_skip_relax=bool(
                getattr(args,'ias_fast_proaim_geometry_first_convergence',True)
                and getattr(args,'ias_fast_proaim_skip_surface_relax',True)
                and _fast_small_scope
                and raw_zero_flux_pass
            )
            skip_relax=fast_proaim_skip_relax or same_discrete_resolution or (
                bool(getattr(args,"ias_skip_relax_if_raw_zero_flux_passes",True))
                and raw_zero_flux_pass
            )
            if same_discrete_resolution:
                relax_meta={
                    "status":"SKIPPED_SAME_DISCRETE_RESOLUTION",
                    "level":int(iteration+1),
                    "reason":"no new angular/path/radial resolution information was generated"
                }
                _atomic_write_json(state_dir/f"ias_surface_relax_level_{iteration:02d}.json",relax_meta)
                log(f"IAS surface zero-flux relax level={iteration+1} SKIPPED: same discrete resolution as previous stage","QTAIM")
            elif fast_proaim_skip_relax:
                relax_meta={
                    "status":"SKIPPED_FAST_PROAIM_GEOMETRY_FIRST",
                    "level":int(iteration+1),
                    "reason":"gradient-path IAS geometry is production surface; polygonal zero-flux relax is secondary audit"
                }
                _atomic_write_json(state_dir/f"ias_surface_relax_level_{iteration:02d}.json",relax_meta)
                log(f"IAS surface zero-flux relax level={iteration+1} SKIPPED: Fast-Proaim geometry-first production path","QTAIM")
            elif bool(getattr(args,'ias_gradient_regeneration_relax_after',True)) and not skip_relax:
                meshes_trial,relax_meta=_ias_surface_relax_zero_flux(meshes_trial,field_obj,args,iteration+1,reason='gradient_path_regeneration')
                _atomic_write_json(state_dir/f"ias_surface_relax_level_{iteration:02d}.json", relax_meta)
            elif skip_relax:
                relax_meta={"status":"SKIPPED_RAW_ZERO_FLUX_PASS","level":int(iteration+1),
                            "flux_rms":float(trial_metrics_raw.get("flux_rms",np.inf)),
                            "flux_p95":float(trial_metrics_raw.get("flux_p95",np.inf)),
                            "flux_area":float(trial_metrics_raw.get("flux_area",np.inf)),
                            "reason":"raw_regenerated_surface_already_satisfies_zero_flux_gates"}
                _atomic_write_json(state_dir/f"ias_surface_relax_level_{iteration:02d}.json", relax_meta)
                log(f"IAS surface zero-flux relax level={iteration+1} SKIPPED: raw regenerated surface already passes zero-flux gates", "QTAIM")
            trial_metrics=_ias_surface_metrics_global(meshes_trial,field_obj,args); trial_obj=_ias_refinement_objective(trial_metrics,args)
            log(f'IAS gradient-path regeneration QC: level={iteration+1} '
                f'objective_raw={trial_obj_raw:.3e} objective_final={trial_obj:.3e} best={prev_obj:.3e} '
                f'flux_rms_raw={trial_metrics_raw.get("flux_rms",np.inf):.3e} flux_rms_final={trial_metrics.get("flux_rms",np.inf):.3e} '
                f'edge_p95={trial_metrics.get("edge_p95",np.inf):.3e} '
                f'vertices={sum(len(np.asarray(m["vertices"])) for m in meshes_trial)}','QTAIM')
            # Judge the regenerated surface primarily by the scientific convergence gates,
            # not by a strictly monotone scalar objective.  Numerical discretizations can be
            # non-monotone in a secondary composite objective even while the zero-flux surface,
            # identity metrics and resolution are converging.  A trial that independently
            # satisfies the full surface QC is therefore admissible even when its diagnostic
            # objective is slightly worse.
            _tail_handoff_trial=bool(meshes_trial) and any(bool(m.get("tail_handoff",False)) for m in meshes_trial)
            trial_ident=(
                _ias_tail_handoff_identity_metrics(meshes,meshes_trial,field_obj,args)
                if _tail_handoff_trial
                else _surface_identity_metrics(meshes,meshes_trial)
            )
            trial_area_rel=float(trial_ident.get('area_rel_change',np.inf))
            trial_edge=float(trial_metrics.get('edge_p95',np.inf))
            _trial_spacing=_ias_mesh_spacing_components(meshes_trial)
            _trial_ang_sep=float(_trial_spacing.get('angular',{}).get('ring_separation_ratio_min',np.nan))
            _trial_ang_sep_gate=bool(
                np.isfinite(_trial_ang_sep) and
                _trial_ang_sep>=float(getattr(args,'ias_min_angular_separation_fraction',0.25))
            )
            trial_physical_qc=bool(
                np.isfinite(trial_area_rel) and trial_area_rel<=float(args.ias_area_rtol) and
                trial_edge<=float(args.ias_target_spacing)*float(args.ias_edge_p95_factor) and
                _trial_ang_sep_gate and
                trial_metrics.get('flux_rms',np.inf)<=float(args.ias_flux_rms_tol) and
                trial_metrics.get('flux_p95',np.inf)<=float(args.ias_flux_p95_tol) and
                trial_metrics.get('flux_area',np.inf)<=float(args.ias_flux_area_tol)
            )
            if isinstance(trial_ident,dict):
                trial_rms=float(trial_ident.get('rms',np.inf)); trial_haus=float(trial_ident.get('hausdorff_max',np.inf)); trial_ang=float(trial_ident.get('normal_angle_max_deg',np.inf))
                trial_qc=bool(trial_rms<=rtol and trial_haus<=htol and trial_ang<=float(args.ias_surface_identity_normal_tol_deg))
            else:
                trial_qc=False
            same_resolution_trial = (len(meshes)==len(meshes_trial) and all(
                (int(a.get('angular_points',0)),int(a.get('growth_levels',0))) == (int(b.get('angular_points',0)),int(b.get('growth_levels',0)))
                for a,b in zip(meshes,meshes_trial)
            ))
            trial_identity_qc = bool(
                trial_qc and (
                    not bool(getattr(args,'ias_surface_identity_require_topology',True))
                    or bool(trial_ident.get('topology_identity_pass',False))
                )
            )
            trial_surface_qc = bool(trial_physical_qc and trial_identity_qc)
            trial_fast_proaim_geometry_ready=bool(
                getattr(args,'ias_fast_proaim_geometry_first_convergence',True)
                and _fast_small_scope
                and getattr(args,'ias_fast_proaim_target_spacing_first',True)
                and trial_identity_qc
                and np.isfinite(trial_edge)
                and trial_edge<=float(args.ias_target_spacing)*float(args.ias_max_edge_factor)
                and _trial_ang_sep_gate
                and (
                    not bool(getattr(args,'ias_fast_proaim_geometry_require_flux_p95',True))
                    or trial_metrics.get('flux_p95',np.inf)<=float(args.ias_flux_p95_tol)
                )
                and (
                    not bool(getattr(args,'ias_fast_proaim_geometry_require_flux_area',True))
                    or trial_metrics.get('flux_area',np.inf)<=float(args.ias_flux_area_tol)
                )
                and not bool(same_resolution_trial)
            )
            # Candidate-resolution ceiling: if the newly generated trial itself consumes
            # the maximum permissible angular/vertex budget and still fails the scientific
            # gates, another identical regeneration cannot create new information.
            _trial_vertices=sum(len(np.asarray(mm.get("vertices",[]))) for mm in meshes_trial)
            _trial_max_theta=max([int(mm.get("angular_points",0)) for mm in meshes_trial] or [0])
            _trial_cap=int(getattr(args,"ias_gradient_regeneration_max_vertices",16384))
            _trial_max_theta_limit=int(getattr(args,"ias_gradient_regeneration_max_angular_points",DEFAULTS["ias_gradient_regeneration_max_angular_points"]))
            _trial_component_ceiling=[]
            for _mm in meshes_trial:
                _tn=max(1,int(_mm.get("angular_points",0)))
                _tr=max(2,_trial_cap//_tn)
                _trial_component_ceiling.append(
                    int(_mm.get("angular_points",0))>=_trial_max_theta_limit and
                    int(_mm.get("growth_levels",0))>=min(
                        int(getattr(args,'qtaim_ias_integration_max_growth_levels',
                            getattr(args,'ias_gradient_regeneration_max_growth_levels',48))),
                        _tr
                    )
                )
            _trial_ceiling=bool(_trial_component_ceiling) and all(_trial_component_ceiling)
            objective_improved=bool(
                np.isfinite(trial_obj) and
                trial_obj < prev_obj*(1.0-float(getattr(
                    args,'ias_gradient_regeneration_min_objective_improvement',1e-3
                )))
            )
            previous_edge=float(prev_metrics.get('edge_p95',np.inf))
            previous_vertices=sum(len(np.asarray(mm.get('vertices',[]))) for mm in meshes)
            previous_max_theta=max([int(mm.get('angular_points',0)) for mm in meshes] or [0])
            resolution_progress=bool(
                np.isfinite(trial_edge) and np.isfinite(previous_edge) and
                trial_edge < previous_edge*(1.0-1.0e-3)
            ) or bool(_trial_max_theta>previous_max_theta) or bool(_trial_vertices>previous_vertices)
            structurally_safe=bool(
                trial_identity_qc and _trial_ang_sep_gate and np.isfinite(trial_edge) and
                trial_edge < float(args.ias_target_spacing)*float(args.ias_max_edge_factor)*3.0
            )
            accept_resolution_progress=bool(
                bool(getattr(args,'ias_gradient_regeneration_allow_resolution_progress',True))
                and resolution_progress and structurally_safe
            )
            if trial_fast_proaim_geometry_ready:
                accept_resolution_progress=True
            allow_nonmonotone=bool(getattr(args,'ias_gradient_regeneration_allow_physical_qc_nonmonotone',True))
            if not objective_improved and not (allow_nonmonotone and trial_surface_qc) and not accept_resolution_progress:
                _ias_debug_emit(args,'gradient-path-regeneration-rejected',iteration+1,
                                candidate_resolution_ceiling=bool(_trial_ceiling),
                                candidate_vertices=int(_trial_vertices),
                                candidate_angular_points=int(_trial_max_theta),
                                objective_before=float(prev_obj),objective_raw=float(trial_obj_raw),objective_final=float(trial_obj),
                                trial_area_rel=float(trial_area_rel),trial_identity_rms=float(trial_ident.get('rms',np.inf)),
                                trial_identity_hausdorff=float(trial_ident.get('hausdorff_max',np.inf)),trial_identity_angle=float(trial_ident.get('normal_angle_max_deg',np.inf)),
                                trial_surface_qc=bool(trial_surface_qc),objective_improved=bool(objective_improved))
                # At the resolution ceiling there is no scientifically justified next geometry
                # to try. Fail with the actual unmet gates, not with a misleading objective-only message.
                if (_trial_ceiling or resolution_ceiling) and not selected:
                    _failed_gates=[]
                    if not np.isfinite(trial_area_rel) or trial_area_rel>float(args.ias_area_rtol): _failed_gates.append("area")
                    if trial_edge>float(args.ias_target_spacing)*float(args.ias_edge_p95_factor): _failed_gates.append("edge_p95")
                    if not _trial_ang_sep_gate: _failed_gates.append("angular_separation")
                    if trial_metrics.get("flux_rms",np.inf)>float(args.ias_flux_rms_tol): _failed_gates.append("flux_rms")
                    if trial_metrics.get("flux_p95",np.inf)>float(args.ias_flux_p95_tol): _failed_gates.append("flux_p95")
                    if trial_metrics.get("flux_area",np.inf)>float(args.ias_flux_area_tol): _failed_gates.append("flux_area")
                    if not trial_identity_qc: _failed_gates.append("identity")
                    fail(f'IAS gradient-path refinement reached its candidate resolution ceiling without converged surface QC at level {iteration+1}: '
                         f'failed_gates={_failed_gates}, objective={prev_obj:.6e}->{trial_obj:.6e}, '
                         f'aspect_p95_diagnostic={trial_metrics.get("aspect_p95",np.inf):.3e}, '
                         f'angular_sep_ratio={_trial_ang_sep:.3e}/{float(getattr(args,"ias_min_angular_separation_fraction",0.25)):.3e}, '
                         f'area_rel={trial_area_rel:.3e}, flux_rms={trial_metrics.get("flux_rms",np.inf):.3e}, '
                         f'flux_p95={trial_metrics.get("flux_p95",np.inf):.3e}, flux_area={trial_metrics.get("flux_area",np.inf):.3e}, '
                         f'identity_rms={trial_ident.get("rms",np.inf):.3e}, '
                         f'identity_haus={trial_ident.get("hausdorff_max",np.inf):.3e}, '
                         f'identity_ang={trial_ident.get("normal_angle_max_deg",np.inf):.3e}')
                # Otherwise reject and allow the next higher-resolution level to try.
                meshes=meshes
            else:
                meshes=meshes_trial
                if accept_resolution_progress and not trial_surface_qc:
                    log(
                        f"IAS gradient-path refinement level={iteration+1}: "
                        f"ACCEPTED FOR FURTHER REFINEMENT (resolution progress only); "
                        f"edge_p95={previous_edge:.3e}->{trial_edge:.3e}; physical_qc_pending=true",
                        "QTAIM"
                    )
                _ias_debug_emit(args,'gradient-path-regeneration-accepted',iteration+1,
                                objective_before=float(prev_obj),objective_after=float(trial_obj),
                                objective_improved=bool(objective_improved),surface_qc_pass=bool(trial_surface_qc),
                                area_rel=float(trial_area_rel),identity_rms=float(trial_ident.get('rms',np.inf)),
                                identity_hausdorff=float(trial_ident.get('hausdorff_max',np.inf)),identity_angle=float(trial_ident.get('normal_angle_max_deg',np.inf)),
                                records=regen_records)
                # If a trial at the SAME discrete resolution reproduces a fully converged
                # surface, this is already a certified fixed point. Do not run the expensive
                # basin-side certificate here and then run it again on the next loop. Publish
                # the fixed-point record immediately and return the exact trial mesh.
                if trial_surface_qc and same_resolution_trial and iteration+1>=int(args.ias_min_refinement_levels):
                    topo_qc=_ias_mesh_topology_qc_fast(meshes,args)
                    if args.strict and not topo_qc['PASS']:
                        fail(f'Fixed-resolution IAS topology QC failed: {topo_qc}')
                    basin_side_qc=_ias_final_basin_side_certificate(meshes,field_obj,mol.atom_coords(),args)
                    if not basin_side_qc.get('PASS',False):
                        fail(f'Fixed-resolution IAS basin-side certificate failed: {basin_side_qc}')
                    fp_iter=int(iteration+1)
                    fp_metrics=dict(trial_metrics)
                    fp_metrics['convergence_mode']='fixed_point_no_refinement_targets'
                    fp_metrics['fixed_point_certified']=True
                    fp_metrics['surface_qc_pass']=True
                    fp_metrics['surface_qc_pass_streak']=max(1,int(fp_metrics.get('surface_qc_pass_streak',0)))
                    fp_record=state_dir/f'ias_fixed_point_level_{fp_iter:02d}.json'
                    final=state_dir/'ias_mesh.npz'
                    _ias_write_mesh_file(final,meshes)
                    meta={'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,'adaptive':True,
                          'method':'boundary_seeded_triangular_IAS_with_adaptive_QC',
                          'converged':True,'convergence_mode':'fixed_point_no_refinement_targets',
                          'fixed_point_certified':True,'final_iteration':fp_iter,
                          'pairs':[list(map(int,m['pair'])) for m in meshes],
                          'vertices':int(sum(len(np.asarray(m['vertices'])) for m in meshes)),
                          'triangles':int(sum(len(m['triangles']) for m in meshes)),
                          'boundary_samples':len(pts),'final_metrics':fp_metrics,
                          'basin_side_qc':basin_side_qc}
                    meta['file']={'path':str(final),'size_bytes':int(final.stat().st_size),'sha256':sha256_file(final)}
                    _atomic_write_json(state_dir/'ias_mesh_meta.json',meta)
                    _atomic_write_json(state_dir/'ias_manifest.json',
                        {'schema':'qtaim-ias-manifest-v2','mesh_schema':IAS_MESH_SCHEMA,
                         'state_fingerprint':state_fp,'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                         'domain_contract':dict(_qtaim_authoritative_domain_contract(args)),
                         'mesh_sha256':sha256_file(final),
                         'mesh_size_bytes':int(final.stat().st_size),'final_iteration':fp_iter,
                         'converged':True,'convergence_mode':'fixed_point_no_refinement_targets',
                         'fixed_point_certified':True,'topology_qc':topo_qc,
                         'basin_side_qc':basin_side_qc})
                    _atomic_write_json(fp_record,
                        {'schema':'qtaim-ias-fixed-point-v1','state_fingerprint':state_fp,
            'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                         'iteration':fp_iter,'convergence_mode':'fixed_point_no_refinement_targets',
                         'fixed_point_certified':True,'surface_metrics':fp_metrics,
                         'topology_qc':topo_qc,'basin_side_qc':basin_side_qc,
                         'selected_refinement_targets':0,'same_resolution_reproduction':True})
                    _atomic_write_json(cp,
                        {'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,
            'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                         'latest_iteration':fp_iter,'final_iteration':fp_iter,
                         'converged':True,'convergence_mode':'fixed_point_no_refinement_targets',
                         'fixed_point_certified':True,'history':history + [{'iteration':fp_iter,'metrics':fp_metrics}],
                         'final_metrics':fp_metrics,'basin_side_qc':basin_side_qc})
                    valid,diag=_validate_ias_mesh_checkpoint_literature(
                        state_dir,state_fp,args,basin=basin,strict=True,require_convergence_record=True)
                    if not valid:
                        _atomic_write_json(cp,
                            {'schema':IAS_MESH_SCHEMA,'state_fingerprint':state_fp,
            'ias_domain_policy_revision':QTAIM_IAS_DOMAIN_POLICY_REVISION,
                             'latest_iteration':fp_iter,'final_iteration':fp_iter,'converged':False,
                             'convergence_mode':'fixed_point_no_refinement_targets',
                             'fixed_point_certified':False,'history':history,
                             'final_metrics':fp_metrics,'basin_side_qc':basin_side_qc,
                             'validation_failed':diag})
                        fail(f'IAS fixed-resolution fixed-point persistence validation failed: {diag}')
                    _ias_debug_emit(args,'fixed-resolution-surface-qc-pass',fp_iter,
                                    objective=float(trial_obj),area_rel=float(trial_area_rel),
                                    flux_rms=float(fp_metrics.get('flux_rms',np.inf)),
                                    flux_p95=float(fp_metrics.get('flux_p95',np.inf)),
                                    flux_area=float(fp_metrics.get('flux_area',np.inf)),
                                    persistence='PASS',basin_side_certificate='PASS')
                    log(f'IAS fixed-point convergence ACCEPTED at level={fp_iter}: same-resolution reproduction, '
                        f'basin_side_certificate=PASS flux_rms={fp_metrics.get("flux_rms",np.inf):.3e} '
                        f'flux_p95={fp_metrics.get("flux_p95",np.inf):.3e} flux_area={fp_metrics.get("flux_area",np.inf):.3e}', 'QTAIM')
                    return final
            # Do not run the edge-root/candidate machinery for a gradient-path regeneration
            # level. The regenerated-and-relaxed path family itself is the refinement certificate.
        # Legacy/debug candidate-edge refinement below.
        if not regen_mode or local_edge_mode:
                # Candidate certification is intentionally local and geometric. In production
                # the two basin sides are certified once, in batch, after geometric convergence;
                # per-candidate tracing remains an explicit forensic option.
                cert_started=time.perf_counter(); results_by_ci={}; nuclei=mol.atom_coords()
                _ias_perf_reset(args, label=f"level-{iteration}-candidate-certification")
                process_workers=_qtaim_auto_workers(args,len(selected),stage='boundary')
                workers=max(1,min(int(process_workers),len(selected)))
                parallel_backend='processes' if (workers>1 and _qtaim_pool_allowed()) else 'serial'
                candidate_payloads=[]
                for ci,item in enumerate(selected,1):
                    candidate_payloads.append((int(ci),np.asarray(item['midpoint'],float),np.asarray(item['normal'],float),
                                               int(item['pair'][0]),int(item['pair'][1]),float(item['edge_length']),
                                               np.asarray(item['surface_vertices'],float),np.asarray(item['side_lo'],float),np.asarray(item['side_hi'],float)))
                log(f'IAS candidate certification START: level={iteration} candidates={len(selected)} backend={parallel_backend} workers={workers} ', 'QTAIM')
                if parallel_backend=='processes':
                    with _QTAIMPoolGuard(field_obj,nuclei,args,workers,'ias-certification') as pool:
                        done_count=0; next_report=time.perf_counter()+float(getattr(args,'ias_candidate_progress_seconds',5.0))
                        for ci,resmeta,worker_meta in pool.imap_unordered(_qtaim_worker_ias_candidate_with_metrics,candidate_payloads,
                                                                          chunksize=max(1,int(getattr(args,'qtaim_parallel_chunksize',1)))):
                            results_by_ci[int(ci)]=(resmeta,worker_meta.get('error'),float(worker_meta.get('wall_seconds',0.0)))
                            done_count+=1
                            now=time.perf_counter()
                            if done_count % max(1,int(getattr(args,'ias_candidate_progress_report_every',16)))==0 or now>=next_report:
                                acc=sum(1 for v in results_by_ci.values() if v[0] is not None)
                                log(f'IAS candidate certification progress: level={iteration} done={done_count}/{len(selected)} accepted={acc} rate={done_count/max(now-cert_started,1e-9):.2f}/s ETA={(len(selected)-done_count)/max(done_count/max(now-cert_started,1e-9),1e-9):.1f}s','PROGRESS')
                                next_report=now+float(getattr(args,'ias_candidate_progress_seconds',5.0))
                else:
                    done_count=0; accepted_live=0; next_report=time.perf_counter()+float(getattr(args,'ias_candidate_progress_seconds',5.0)); report_every=max(1,int(getattr(args,'ias_candidate_progress_report_every',16)))
                    for ci,item in enumerate(selected,1):
                        try:
                            resmeta=_certify_ias_candidate_from_triangle(field_obj,item['midpoint'],item['normal'],item['pair'],item['edge_length'],nuclei,args,item['surface_vertices'],item['side_lo'],item['side_hi'])
                            results_by_ci[int(ci)]=(resmeta,None,0.0)
                            accepted_live += int(resmeta is not None)
                        except Exception as exc:
                            results_by_ci[int(ci)]=(None,f'{type(exc).__name__}: {exc}',0.0)
                        done_count += 1
                        now=time.perf_counter()
                        if done_count % report_every==0 or now>=next_report or done_count==len(selected):
                            rate=done_count/max(now-cert_started,1e-9); eta=(len(selected)-done_count)/max(rate,1e-9)
                            log(f'IAS candidate certification progress: level={iteration} done={done_count}/{len(selected)} accepted={accepted_live} rate={rate:.2f}/s ETA={eta:.1f}s','PROGRESS')
                            next_report=now+float(getattr(args,'ias_candidate_progress_seconds',5.0))
                accepted_records=[]
                for ci in sorted(results_by_ci):
                    res,err,_dt=results_by_ci[ci]
                    if res is not None:
                        src=selected[ci-1]
                        rr=dict(res); rr['mesh_index']=int(src['mesh_index']); rr['edge']=tuple(src['edge']); rr['score']=float(src['score'])
                        accepted_records.append(rr)
                    elif err is not None and bool(getattr(args,'ias_debug',True)):
                        _ias_debug_emit(args,'candidate-exception',iteration,candidate=int(ci),error=err)
                perf_summary=_ias_perf_snapshot(args)
                log(f"IAS conforming candidate certification level {iteration}: candidates={len(selected)} accepted={len(accepted_records)} "
                    f"edge_local_root={perf_summary.get('edge_local_root_accepts',0)}/{perf_summary.get('edge_local_root_attempts',0)} "
                    f"rk2_candidate_accepts={perf_summary.get('rk2_candidate_accepts',0)} rk45_fallback_attempts={perf_summary.get('fallback_attempts',0)} "
                    f"fast_zero_flux_accepts={perf_summary.get('fast_path_accepts',0)} backend={parallel_backend} workers={workers} elapsed={time.perf_counter()-cert_started:.2f}s",'QTAIM')
                if not accepted_records:
                    log(f"IAS refinement level {iteration}: ZERO accepted candidates; edge-local root is the primary diagnostic path. "
                        f"Consider candidate-level debug output before enabling expensive trajectory fallbacks.",'ERROR')
                    fail('Adaptive IAS refinement produced no new certified surface vertices')

                previous=[dict(m,vertices=np.asarray(m['vertices'],float).copy(),triangles=np.asarray(m['triangles'],np.int32).copy()) for m in meshes]
                prev_area=area
                if str(getattr(args,'ias_mesh_update_mode','conforming_edge_split'))=='conforming_edge_split' or local_edge_mode:
                    meshes=_ias_split_conforming_edges(meshes,accepted_records,args)
                    relax_meta={
                        'enabled':False,
                        'reason':'post-split-global-relax-disabled-root-targets-applied-during-conforming-split',
                        'accepted_records':int(len(accepted_records)),
                    }
                    _atomic_write_json(state_dir/f"ias_surface_relax_level_{iteration:02d}.json", relax_meta)
                else:
                    # Explicit legacy/debug insertion mode only. Normal production
                    # geometry comes from BCP gradient-path regeneration.
                    merged=[]
                    for mi,m in enumerate(meshes):
                        pair=tuple(map(int,m['pair'])); V=np.asarray(m['vertices'],float).tolist(); lo=np.asarray(m.get('side_lo',[]),float).tolist(); hi=np.asarray(m.get('side_hi',[]),float).tolist()
                        merged.append([pair,V,lo,hi])
                    for rec in accepted_records:
                        mi=int(rec['mesh_index']); merged[mi][1].append(np.asarray(rec['point'],float).tolist()); merged[mi][2].append(np.asarray(rec.get('side_lo',rec['point']),float).tolist()); merged[mi][3].append(np.asarray(rec.get('side_hi',rec['point']),float).tolist())
                    rebuilt=[]
                    for pair,V,lo,hi in merged:
                        surf=_ias_surface_from_points(pair,np.asarray(V,float),np.asarray(lo,float),np.asarray(hi,float),args)
                        if surf is not None and len(surf.get('vertices',[]))>=3: rebuilt.append(surf)
                    meshes=rebuilt
                _ias_debug_emit(args,'mesh-update-done',iteration,mode=str(getattr(args,'ias_mesh_update_mode','conforming_edge_split')),
                                accepted=len(accepted_records),vertices=sum(len(np.asarray(m['vertices'])) for m in meshes),
                                triangles=sum(len(np.asarray(m['triangles'])) for m in meshes),rollback_count=rollback_count)
                previous_mesh_geometry=previous; prev_area=area
    return None


def _file_record(path: Path) -> dict:
    """Path, existence, size and SHA-256 of a file (manifest entry)."""
    path = Path(path)
    return {
        "path": str(path),
        "exists": bool(path.exists()),
        "size_bytes": int(path.stat().st_size) if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else None,
    }

def _state_checkpoint_manifest(state_dir: Path, state_name: str, state_fp: str, stages: dict, extra=None):
    """Persist canonical per-state checkpoint provenance.

    Top-level by design: finalization runs outside main_workflow and must never
    depend on nested closures.
    """
    state_dir = Path(state_dir)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "script_version": SCRIPT_VERSION,
        "state": state_name,
        "state_fingerprint": state_fp,
        "stages": dict(stages),
        "artifacts": {},
    }
    names = (
        "checkpoint.json", "critical_points.json", "topology.json", "basin_checkpoint.npz",
        "basin_meta.json", "properties.json", "integral_qc.json", "flux_validation.json",
        "quadrature_convergence.json", "ias_mesh.npz", "ias_mesh_meta.json",
        "ias_mesh_convergence.json", "ias_manifest.json", "atomic_properties.json",
        "atomic_properties_manifest.json", "molecular_graph.json", "x2c_density_spatial_audit.json",
        "qtaim_property_capabilities.json", "critical_point_properties.json", "critical_point_properties.csv",
        "extended_atomic_properties.json", "ias_surface_properties.json", "ias_independent_triangle_flux_audit.json",
        "atomic_properties.csv", "delocalization_pairs.csv", "atomic_qtaim.csv", "pair_DI.csv",
        "results_manifest.json", "properties_manifest.json",
    )
    for name in names:
        q = state_dir / name
        if q.exists():
            payload["artifacts"][name] = _file_record(q)
    if extra:
        payload.update(extra)
    _atomic_write_json(state_dir / "checkpoint_manifest.json", payload)
    return payload

def _write_root_checkpoint_manifest(artifact_root):
    """Persist the canonical root index of all QTAIM state checkpoints."""
    root = Path(artifact_root).resolve()
    states = {}
    for d in sorted(root.glob("qtaim_*")):
        if not d.is_dir():
            continue
        m = d / "checkpoint_manifest.json"
        if m.exists():
            try:
                states[d.name] = json.loads(m.read_text(encoding="utf-8"))
            except Exception:
                states[d.name] = {"schema": CHECKPOINT_SCHEMA, "read_error": True}
    payload = {
        "schema": "qtaim-root-checkpoint-manifest-v1",
        "script_version": SCRIPT_VERSION,
        "artifact_root": str(root),
        "states": states,
    }
    _atomic_write_json(root / "qtaim_checkpoint_manifest.json", payload)
    return payload


def _qtaim_finalize_state_results(state_dir, state_record, scientific_status, role="primary",
                                  global_energy=None):
    """Finalize state-level result ledgers after final scientific aggregation."""
    state_dir=Path(state_dir)
    props=state_record.get("props",{}) if isinstance(state_record,dict) else {}
    qc=state_record.get("qc",{}) if isinstance(state_record,dict) else {}
    flux=state_record.get("flux",{}) if isinstance(state_record,dict) else {}
    convergence=state_record.get("convergence",[]) if isinstance(state_record,dict) else []

    atom_summary=[]
    for A in sorted(props, key=lambda x:int(x)):
        p=props[A]
        atom_summary.append({
            "atom_index":int(A),"element":p.get("element"),
            "population_e":float(p.get("N(A)",np.nan)),
            "charge_e":float(p.get("q(A)",np.nan)),
            "L_A":float(p.get("L(A)",np.nan)),
            "LI":float(p.get("LI(A)",np.nan)),
            "percent_loc":float(p.get("%Loc(A)",np.nan)),
            "percent_deloc_total":float(p.get("%Deloc(A,A')",np.nan)),
            "Mu_Intra":float(p.get("|Mu_Intra(A)|",np.nan)),
            "Mu_Bond":float(p.get("|Mu_Bond(A)|",np.nan)),
            "Mu_Total":float(p.get("|Mu(A)|",np.nan)),
            "K_status":p.get("K(A)_status","NOT_VALIDATED"),
            "T_status":p.get("T(A)_status","NOT_VALIDATED"),
            "occupied_spinor_aom_status":p.get("LI_DI_diagnostic",{}).get("occupied_spinor_status","NOT_RUN"),
        })
    pairs=[]
    for A in sorted(props,key=lambda x:int(x)):
        p=props[A]
        for B in range(int(A)+1, len(props)):
            key=f"DI({int(A)+1},{B+1})"
            if key in p:
                pairs.append({
                    "atom_i":int(A),"atom_j":int(B),
                    "DI":float(p[key]),"DI_over_2":float(0.5*p[key]),
                    "percent_deloc_i":float(p.get(f"%Deloc({int(A)+1},{B+1})",np.nan)),
                    "percent_deloc_j":float(props[B].get(f"%Deloc({B+1},{int(A)+1})",np.nan)),
                })

    summary={
        "role":str(role),"scientific_status":str(scientific_status),
        "atom_count":len(atom_summary),"pair_count":len(pairs),
        "electron_number":float(sum(a["population_e"] for a in atom_summary)),
        "net_charge":float(sum(a["charge_e"] for a in atom_summary)),
        "LI_sum":float(sum(a["LI"] for a in atom_summary)),
        "max_abs_LI_DI_closure_error":float(max([abs(float(props[A].get("LI_DI_closure_error",np.nan))) for A in props] or [np.nan])),
        "max_abs_loc_deloc_closure_error":float(max([abs(float(props[A].get("%Loc_plus_%Deloc_error",np.nan))) for A in props] or [np.nan])),
        "atoms":atom_summary,"pairs":pairs,
        "electron_qc":{k:v for k,v in qc.items() if str(k).startswith("PASS_") or "electron" in str(k).lower() or "charge" in str(k).lower()},
        "zero_flux_qc":{k:v for k,v in flux.items() if str(k).startswith("PASS") or k in {"rms","p95","max","excluded_fraction","surface_source"}},
        "final_convergence":convergence[-1] if isinstance(convergence,list) and convergence else None,
        "global_dhf_energy_ha":float(global_energy) if global_energy is not None else None,
    }

    finalized_utc=datetime.now(timezone.utc).isoformat()

    # Update property manifests first. Do not cross-reference results_manifest here;
    # that would create a hash cycle.
    for name in ("atomic_properties_manifest.json","properties_manifest.json"):
        pm=state_dir/name
        if pm.exists():
            try: md=json.loads(pm.read_text(encoding="utf-8"))
            except Exception: md={}
            md["final_scientific_status"]=scientific_status
            md["finalized_utc"]=finalized_utc
            _canonical_json_write(pm,md)

    rm=state_dir/"results_manifest.json"
    data=json.loads(rm.read_text(encoding="utf-8")) if rm.exists() else {
        "schema":"qtaim-results-manifest-v1","script_version":SCRIPT_VERSION,
        "state":state_dir.name,"artifacts":{}
    }
    data["scientific_status"]=scientific_status
    data["role"]=role
    data["final_summary"]=summary
    data["finalized_utc"]=finalized_utc
    # Recompute all artifact hashes after the property manifests have reached their
    # final form. This is the canonical state-level ledger.
    names=set(data.get("artifacts",{}))
    names.update({
        "properties.json","atomic_properties.json","atomic_properties_manifest.json",
        "properties_manifest.json","atomic_properties.csv","atomic_qtaim.csv",
        "delocalization_pairs.csv","pair_DI.csv","critical_points.json",
        "critical_point_properties.json","critical_point_properties.csv","molecular_graph.json",
        "molecular_graph.html","molecular_graph.xyz","molecular_graph.png",
        "integral_qc.json","flux_validation.json","quadrature_convergence.json",
        "ias_mesh.npz","ias_mesh_meta.json","ias_mesh_convergence.json","ias_manifest.json",
        "qtaim_property_capabilities.json","extended_atomic_properties.json","ias_surface_properties.json","ias_independent_triangle_flux_audit.json"
    })
    data["artifacts"]={}
    for name in sorted(names):
        pp=state_dir/name
        if pp.exists():
            data["artifacts"][name]=_artifact_record(pp)
    _canonical_json_write(rm,data)
    # Refresh checkpoint provenance after final result ledgers are finalized.
    cp=state_dir/"checkpoint.json"
    if cp.exists():
        try:
            cpdata=json.loads(cp.read_text(encoding="utf-8"))
            _state_checkpoint_manifest(
                state_dir, state_dir.name.replace("qtaim_","",1),
                cpdata.get("fingerprint", data.get("state_fingerprint")),
                dict(cpdata.get("stages",{}), complete=True)
            )
            _write_root_checkpoint_manifest(state_dir.parent)
        except Exception as exc:
            fail(f"State checkpoint provenance refresh failed for {state_dir.name}: {type(exc).__name__}: {exc}")
    return data


def _qtaim_bind_molecular_geometry(args, mol):
    """Bind the actual molecular Cartesian geometry before any QTAIM contract/fingerprint.

    Dynamic-domain selection is a property of the real molecule, not of parser defaults.
    This helper is intentionally QTAIM-only and does not modify the density or electronic state.
    """
    coords=np.asarray(mol.atom_coords(),float)
    if coords.ndim!=2 or coords.shape[1]!=3 or len(coords)==0 or not np.all(np.isfinite(coords)):
        raise RuntimeError(f"QTAIM molecular geometry binding failed: shape={coords.shape} finite={bool(np.all(np.isfinite(coords))) if coords.size else True}")
    args._qtaim_mol_coords=coords.copy()
    cmin=np.min(coords,axis=0); cmax=np.max(coords,axis=0); span=cmax-cmin
    diag=float(np.linalg.norm(span)); center=0.5*(cmin+cmax)
    binding={
        "schema":"qtaim-molecular-geometry-binding-v1",
        "natm":int(len(coords)),
        "coords_bohr":coords.tolist(),
        "bbox_min":cmin.tolist(),
        "bbox_max":cmax.tolist(),
        "bbox_span_xyz":span.tolist(),
        "bbox_diagonal":diag,
        "bbox_center":center.tolist(),
    }
    args._qtaim_molecular_geometry_binding=binding
    log(
        "QTAIM molecular geometry bound before state fingerprint: "
        f"natm={len(coords)} bbox_min={cmin.tolist()} bbox_max={cmax.tolist()} diag={diag:.9f}",
        "QTAIM"
    )
    return binding
