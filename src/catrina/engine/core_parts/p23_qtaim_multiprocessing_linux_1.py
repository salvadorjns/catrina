# CATRINA engine, part p23_qtaim_multiprocessing_linux_1: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | 1
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 18953-21733 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write)
# -----------------------------------------------------------------------------
_QTAIM_WORKER_FIELD=None; _QTAIM_WORKER_NUCLEI=None; _QTAIM_WORKER_ARGS=None; _current_qtaim_args=None
_QTAIM_PARENT_FIELD=None; _QTAIM_PARENT_NUCLEI=None; _QTAIM_PARENT_ARGS=None; _QTAIM_PARENT_BARRIER=None
_QTAIM_PARENT_HEARTBEAT_QUEUE=None; _QTAIM_WORKER_HEARTBEAT_QUEUE=None; _QTAIM_WORKER_BLOCK_ID=None; _QTAIM_WORKER_THREAD_LIMIT=None
_QTAIM_PARENT_WORKER_STATE=None; _QTAIM_WORKER_SEED_TREE=None; _QTAIM_WORKER_SEED_LABELS=None; _QTAIM_WORKER_SEED_RHO=None; _QTAIM_WORKER_SEED_COORDS=None
_QTAIM_PARALLEL_SELFTEST_DONE=False

def _worker_peak_rss_mb() -> float:
    """Return process peak RSS in MB using kernel/resource accounting."""
    try:
        # Linux ru_maxrss is KiB.
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        try:
            return float(psutil.Process(os.getpid()).memory_info().rss) / 2**20
        except Exception:
            return float("nan")

def _qtaim_worker_init(field=None, nuclei=None, args_snapshot=None, barrier=None, heartbeat_queue=None, worker_state=None):
    """Initialize a worker from explicit state when spawn/forkserver is used.

    Under fork, scientific objects are inherited copy-on-write and initializer
    arguments are intentionally omitted. Under spawn/forkserver, state is passed
    explicitly and must be pickleable.
    """
    global _QTAIM_WORKER_FIELD,_QTAIM_WORKER_NUCLEI,_QTAIM_WORKER_ARGS
    global _QTAIM_PARENT_BARRIER,_QTAIM_WORKER_HEARTBEAT_QUEUE,_QTAIM_WORKER_BLOCK_ID
    # A worker must not outlive the program: when the main process is killed (wall-time
    # limit of a queue, timeout, Ctrl-C) the kernel sends SIGTERM to every worker
    # (Linux PR_SET_PDEATHSIG); otherwise orphaned workers keep the cores and memory.
    try:
        if sys.platform.startswith("linux"):
            import ctypes, signal as _signal
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(_signal.SIGTERM), 0, 0, 0)
            if os.getppid() == 1:
                os._exit(1)
    except Exception:
        pass

    _QTAIM_WORKER_FIELD = field if field is not None else _QTAIM_PARENT_FIELD
    nuclei_value = nuclei if nuclei is not None else _QTAIM_PARENT_NUCLEI
    _QTAIM_WORKER_NUCLEI = np.asarray(nuclei_value, float)
    if args_snapshot is None:
        snapshot = _QTAIM_PARENT_ARGS or {}
    elif isinstance(args_snapshot, RunConfigSnapshot):
        snapshot = args_snapshot.as_dict()
    elif isinstance(args_snapshot, dict):
        snapshot = dict(args_snapshot)
    else:
        raise TypeError(f"Unsupported worker config snapshot type: {type(args_snapshot)!r}")
    _QTAIM_WORKER_ARGS = argparse.Namespace(**snapshot)
    _QTAIM_WORKER_ARGS._qtaim_worker_mode = True
    # Optional read-only worker state for recovery accelerators. Under fork this is
    # inherited copy-on-write; under forkserver/spawn it is passed explicitly once
    # at worker initialization, never once per grid point.
    state = worker_state if worker_state is not None else (_QTAIM_PARENT_WORKER_STATE or {})
    if isinstance(state, dict):
        for _k, _v in state.items():
            setattr(_QTAIM_WORKER_ARGS, str(_k), _v)
    global _QTAIM_WORKER_SEED_TREE,_QTAIM_WORKER_SEED_LABELS,_QTAIM_WORKER_SEED_RHO,_QTAIM_WORKER_SEED_COORDS
    _QTAIM_WORKER_SEED_TREE = None; _QTAIM_WORKER_SEED_LABELS = None; _QTAIM_WORKER_SEED_RHO = None; _QTAIM_WORKER_SEED_COORDS = None
    try:
        _sc = np.asarray(getattr(_QTAIM_WORKER_ARGS, "_qtaim_seed_coords", np.empty((0,3))), dtype=np.float64)
        _sl = np.asarray(getattr(_QTAIM_WORKER_ARGS, "_qtaim_seed_labels", np.empty((0,),dtype=np.int32)), dtype=np.int32)
        _sr = np.asarray(getattr(_QTAIM_WORKER_ARGS, "_qtaim_seed_rho", np.empty((0,),dtype=np.float64)), dtype=np.float64)
        if _sc.ndim == 2 and _sc.shape[1] == 3 and len(_sc) == len(_sl) == len(_sr) and len(_sc) > 0:
            _QTAIM_WORKER_SEED_COORDS = _sc
            _QTAIM_WORKER_SEED_LABELS = _sl
            _QTAIM_WORKER_SEED_RHO = _sr
            _QTAIM_WORKER_SEED_TREE = cKDTree(_sc)
    except Exception:
        pass
    _QTAIM_PARENT_BARRIER = barrier if barrier is not None else _QTAIM_PARENT_BARRIER
    _QTAIM_WORKER_HEARTBEAT_QUEUE = heartbeat_queue if heartbeat_queue is not None else _QTAIM_PARENT_HEARTBEAT_QUEUE
    _QTAIM_WORKER_BLOCK_ID = None
    # QTAIM workers must not inherit the 4C SCF thread budget.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        lib.num_threads(1)
    except Exception:
        pass
    global _QTAIM_WORKER_THREAD_LIMIT
    if _threadpool_limits is not None:
        try:
            _QTAIM_WORKER_THREAD_LIMIT = _threadpool_limits(limits=1)
            _QTAIM_WORKER_THREAD_LIMIT.__enter__()
        except Exception:
            _QTAIM_WORKER_THREAD_LIMIT = None

def _qtaim_worker_concurrency_probe(_):
    """Real concurrency test: synchronized barrier + CPU-bound interval."""
    pid=int(os.getpid())
    t0=time.perf_counter(); cpu0=time.process_time()
    barrier=_QTAIM_PARENT_BARRIER
    if barrier is None:
        raise RuntimeError("QTAIM concurrency barrier was not inherited by forked worker")
    try:
        barrier.wait(timeout=float(getattr(_QTAIM_WORKER_ARGS,"qtaim_parallel_probe_timeout",5.0)))
    except Exception as exc:
        raise RuntimeError(f"QTAIM concurrency barrier failed in worker {pid}: {type(exc).__name__}: {exc}")
    start=time.perf_counter()
    target=float(getattr(_QTAIM_WORKER_ARGS,"qtaim_parallel_probe_seconds",0.25))
    # Deliberately CPU-bound; processes have independent interpreters/GILs.
    while (time.perf_counter()-start) < target:
        _ = sum((i*i) & 0xFFFF for i in range(2000))
    t1=time.perf_counter(); cpu1=time.process_time()
    return {
        "pid":pid,
        "start":float(start),
        "end":float(t1),
        "wall_seconds":float(t1-t0),
        "cpu_seconds":float(max(0.0,cpu1-cpu0)),
        "peak_rss_mb":_worker_peak_rss_mb(),
        "blas_threads":_qtaim_blas_thread_state(),
    }


def _worker_trace_metrics_start():
    """(pid, wall clock, CPU clock) at the start of a worker task."""
    return int(os.getpid()), time.perf_counter(), time.process_time()

def _qtaim_worker_trace(payload):
    """Worker task: assign a block of grid points to basins by gradient-path tracing."""
    bi,pts=payload
    global _QTAIM_WORKER_BLOCK_ID
    _QTAIM_WORKER_BLOCK_ID=int(bi)
    pid,t0,cpu0=_worker_trace_metrics_start()
    pss0, pss_metric0 = _qtaim_worker_residency_mb(pid)
    hbq=globals().get("_QTAIM_WORKER_HEARTBEAT_QUEUE",None)
    if hbq is not None:
        try:
            hbq.put_nowait({"event":"start","pid":pid,"block_id":int(bi),"npoints":int(len(pts)),
                            "timestamp":float(t0),"rss_mb":float(_worker_peak_rss_mb()),"pss_mb":float(pss0),"residency_metric":pss_metric0})
        except Exception:
            pass
    lab,st,ar,meta=_trace_grid_block_rk2(_QTAIM_WORKER_FIELD,np.asarray(pts,float),_QTAIM_WORKER_NUCLEI,_QTAIM_WORKER_ARGS)
    t1=time.perf_counter(); cpu1=time.process_time()
    if hbq is not None:
        try:
            pss1_now, pss_metric1 = _qtaim_worker_residency_mb(pid)
            hbq.put_nowait({"event":"finish","pid":pid,"block_id":int(bi),"npoints":int(len(pts)),
                            "nsteps":int(np.sum(np.asarray(st,dtype=np.int64))) if len(st) else 0,
                            "timestamp":float(t1),"rss_mb":float(_worker_peak_rss_mb()),"pss_mb":float(pss1_now),"residency_metric":pss_metric1})
        except Exception:
            pass
    _QTAIM_WORKER_BLOCK_ID=None
    pss1, pss_metric1 = _qtaim_worker_residency_mb(pid)
    worker_meta=dict(meta or {})
    worker_meta.update({
        "pid":pid,
        "npoints":int(len(pts)),
        "nsteps":int(np.sum(np.asarray(st,dtype=np.int64))) if len(st) else 0,
        "cpu_seconds":float(max(0.0,cpu1-cpu0)),
        "wall_seconds":float(t1-t0),
        "start_timestamp":float(t0),
        "end_timestamp":float(t1),
        "peak_rss_mb":_worker_peak_rss_mb(),
        "residency_pss_mb":float(max(pss0,pss1)) if np.isfinite(pss0) and np.isfinite(pss1) else (float(pss1) if np.isfinite(pss1) else float(pss0)),
        "residency_metric":str(pss_metric1),
    })
    return int(bi),lab,st,ar,worker_meta

def _qtaim_worker_boundary(payload):
    """Worker task: bisect the basin boundary between two points with different labels."""
    bi,a,b,la,lb=payload
    pid,t0,cpu0=_worker_trace_metrics_start()
    r=boundary_bisect(_QTAIM_WORKER_FIELD,np.asarray(a,float),np.asarray(b,float),int(la),int(lb),_QTAIM_WORKER_NUCLEI,_QTAIM_WORKER_ARGS)
    t1=time.perf_counter(); cpu1=time.process_time()
    meta={"pid":pid,"npoints":1,"cpu_seconds":float(max(0.0,cpu1-cpu0)),"wall_seconds":float(t1-t0),
          "start_timestamp":float(t0),"end_timestamp":float(t1),"peak_rss_mb":_worker_peak_rss_mb()}
    return int(bi),r,meta

def _qtaim_worker_ias_candidate_with_metrics(payload):
    """Worker task: certify one IAS candidate point (with timing metadata)."""
    bi,mid,normal,la,lb,edge_length,sv,side_lo,side_hi=payload
    pid,t0,cpu0=_worker_trace_metrics_start()
    try:
        res=_certify_ias_candidate_from_triangle(
            _QTAIM_WORKER_FIELD,np.asarray(mid,float),np.asarray(normal,float),
            (int(la),int(lb)),float(edge_length),_QTAIM_WORKER_NUCLEI,
            _QTAIM_WORKER_ARGS,np.asarray(sv,float),
            np.asarray(side_lo,float),np.asarray(side_hi,float)
        )
        err=None
    except Exception as exc:
        res=None
        err=f"{type(exc).__name__}: {exc}"
    t1=time.perf_counter(); cpu1=time.process_time()
    return int(bi),res,{"pid":pid,"npoints":1,"cpu_seconds":float(max(0.0,cpu1-cpu0)),
                         "wall_seconds":float(t1-t0),"start_timestamp":float(t0),"end_timestamp":float(t1),
                         "peak_rss_mb":_worker_peak_rss_mb(),"error":err}


def _qtaim_worker_recovery_batch(payload):
    """Recovery worker with an explicit scientifically-authoritative scalar RK45 path.

    The vectorized Heun recovery backend is retained as an optional acceleration,
    but it is NOT used as the strict production fallback when its deterministic
    reference probe disagrees with Dormand--Prince.  This prevents a fast but
    topologically incorrect recovery layer from silently leaving valid trajectories
    unresolved.
    """
    if len(payload)==5:
        batch_id, indices, points, attractor_radius, payload_effective = payload
    else:
        batch_id, indices, points, attractor_radius = payload
        payload_effective = None
    t0=time.perf_counter(); cpu0=time.process_time()
    field=_QTAIM_WORKER_FIELD; nuclei=_QTAIM_WORKER_NUCLEI; args=_QTAIM_WORKER_ARGS
    effective=str(payload_effective if payload_effective is not None else getattr(args,"qtaim_recovery_integrator","rk45_scalar")).lower()
    try:
        if effective in {"silvi_rk2","silvi_offgrid_rk2"}:
            lab,st,ar,meta=_trace_grid_block_silvi_rk2(field,np.asarray(points,float),nuclei,args)
            lab=np.asarray(lab,np.int32); st=np.asarray(st,np.int32); ar=np.asarray(ar,float); meta=dict(meta)
        elif effective in {"rk45_scalar", "rk45", "dormand_prince", "strict_rk45"}:
            labs=[]; sts=[]; ars=[]; statuses=[]; infos=[]; status_counts={}; seed_n=0
            trace_args=args
            if effective in {"rk45_scalar","rk45","dormand_prince","strict_rk45"}:
                trace_args=argparse.Namespace(**vars(args)); trace_args.basin_h0=min(float(getattr(args,"basin_h0",0.04)),0.08); trace_args.basin_hmax=min(float(getattr(args,"basin_hmax",0.15)),0.20)
            for x0 in np.asarray(points,float):
                r=_trace_one_rk45_diagnostic(
                    field,np.asarray(x0,float),nuclei,trace_args,
                    attractor_radius=float(attractor_radius),
                    max_arclength=float(getattr(trace_args,"qtaim_trace_stagnation_max_arc_bohr",128.0))
                )
                st=str(r.get("status","UNRESOLVED"))
                lab=int(r.get("atom",-1)) if st in {"NUCLEAR","SEED_CAPTURE"} and int(r.get("atom",-1))>=0 else -1
                labs.append(lab); sts.append(int(r.get("steps",0))); ars.append(float(r.get("arclength",0.0))); statuses.append(st)
                info=r.get("seed_capture") if st=="SEED_CAPTURE" else None; infos.append(info)
                if info is not None: seed_n += 1
                status_counts[st]=status_counts.get(st,0)+1
            meta={"integrator":"rk45_scalar","resolved":int(np.count_nonzero(np.asarray(labs)>=0)),
                  "unresolved":int(np.count_nonzero(np.asarray(labs)<0)),"max_steps":int(np.max(sts,initial=0)),
                  "mean_steps":float(np.mean(sts)) if sts else 0.0,"status_by_point":statuses,
                  "status_counts":status_counts,"seed_capture_info":infos,"seed_captures":seed_n}
        else:
            lab,st,ar,meta=_trace_grid_block_adaptive_heun(field,np.asarray(points,float),nuclei,args)
            lab=np.asarray(lab,np.int32); st=np.asarray(st,np.int32); ar=np.asarray(ar,float)
            meta=dict(meta); meta["integrator"]="adaptive_heun_vectorized"
        lab=np.asarray(lab,np.int32); st=np.asarray(st,np.int32); ar=np.asarray(ar,float)
        return {"batch_id":int(batch_id),"indices":[int(x) for x in indices],
                "labels":lab.tolist(),"steps":st.tolist(),"arclength":ar.tolist(),
                "status_by_point":list(meta.get("status_by_point",["NUCLEAR" if int(x)>=0 else "UNRESOLVED" for x in lab])),
                "status_counts":dict(meta.get("status_counts",{})),
                "seed_capture_info":list(meta.get("seed_capture_info",[])),
                "seed_captures":int(meta.get("seed_captures",0)),"trace_count":int(len(indices)),
                "wall_seconds":float(time.perf_counter()-t0),"cpu_seconds":float(max(0.0,time.process_time()-cpu0)),
                "pid":int(os.getpid()),"meta":meta}
    except Exception as exc:
        return {"batch_id":int(batch_id),"indices":[int(x) for x in indices],
                "labels":[-1]*len(indices),"steps":[0]*len(indices),"arclength":[0.0]*len(indices),
                "status_by_point":[type(exc).__name__]*len(indices),"status_counts":{type(exc).__name__:len(indices)},"seed_capture_info":[None]*len(indices),
                "seed_captures":0,"trace_count":0,"wall_seconds":float(time.perf_counter()-t0),
                "cpu_seconds":float(max(0.0,time.process_time()-cpu0)),"pid":int(os.getpid()),
                "error":f"{type(exc).__name__}: {exc}"}

def _qtaim_recovery_checkpoint_paths(args):
    """Paths of the grid-recovery checkpoint (NPZ data, JSON metadata)."""
    root=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
    root.mkdir(parents=True,exist_ok=True)
    return root/"grid_recovery_checkpoint.npz", root/"grid_recovery_checkpoint.json"


def _qtaim_load_recovery_checkpoint(args):
    """Load the grid-recovery checkpoint if resuming is enabled."""
    if not bool(getattr(args,"qtaim_recovery_checkpoint",True)) or not bool(getattr(args,"qtaim_trace_resume",True)):
        return None
    npz_path,_=_qtaim_recovery_checkpoint_paths(args)
    if not npz_path.exists(): return None
    try:
        z=np.load(npz_path,allow_pickle=False); return {"indices":np.asarray(z["indices"],dtype=np.int64),"labels":np.asarray(z["labels"],dtype=np.int32),"steps":np.asarray(z["steps"],dtype=np.int32),"arcs":np.asarray(z["arcs"],dtype=np.float64)}
    except Exception as exc:
        log(f"GRID RECOVERY checkpoint load ignored: {type(exc).__name__}: {exc}","WARN"); return None

def _qtaim_recovery_terminal_progress(args, completed, total, start_time,
                                       active, slow_points, trace_count,
                                       longest_task, force=False, recent_durations=None,
                                       service_workers=None):
    """TTY-only compact recovery progress bar; never floods the terminal."""
    if not bool(getattr(args, "qtaim_recovery_terminal_progress", True)):
        return
    try:
        if not sys.stdout.isatty():
            return
    except Exception:
        return
    global _QTAIM_TRACE_PROGRESS_LAST_TEXT, _QTAIM_TRACE_PROGRESS_LAST_RENDER, _QTAIM_TRACE_PROGRESS_TTY_ACTIVE
    now = time.perf_counter()
    refresh = max(0.2, float(getattr(args, "qtaim_recovery_terminal_refresh_seconds", 0.5)))
    if not force and now - _QTAIM_TRACE_PROGRESS_LAST_RENDER < refresh:
        return
    wall = max(now - start_time, 1e-12)
    attempted_frac = min(1.0, max(0.0, completed / max(1, total)))
    resolved_hint = int(getattr(args, "_qtaim_recovery_resolved_count", 0))
    resolved_frac = min(1.0, max(0.0, resolved_hint / max(1, total)))
    width = 30
    fill = int(round(width * resolved_frac))
    bar = "#" * fill + "-" * (width - fill)
    rate = completed / wall if completed else 0.0
    resolved_rate = resolved_hint / wall if resolved_hint else 0.0
    eta = (total - resolved_hint) / resolved_rate if resolved_rate > 0 else float("nan")
    rolling_eta = float("nan")
    if recent_durations:
        try:
            rd=np.asarray(list(recent_durations)[-max(8,int(getattr(args,"qtaim_graph_rescue_eta_window",32))) :],float)
            rd=rd[np.isfinite(rd)&(rd>0)]
            if rd.size>=8:
                # `active` is a task/inflight count, not the number of workers.
                # The old estimator therefore had the wrong dimensions and could
                # report multi-hour ETAs while the observed throughput was tens of
                # points/s. Use the proven worker count for service capacity.
                nw=max(1,int(service_workers if service_workers is not None else (getattr(args,"_qtaim_recovery_service_workers",0) or active or 1)))
                median_service=float(np.median(rd))
                service_rate=float(nw)/max(median_service,1e-12)
                # ETA is scientific *resolution* ETA, not merely task-completion ETA.
                rolling_eta=max(0.0,float(total-resolved_hint))/max(resolved_rate,service_rate,1e-12)
        except Exception:
            rolling_eta=float("nan")
    eta_use=rolling_eta if np.isfinite(rolling_eta) else (eta if resolved_hint == 0 else max(0.0,(total-resolved_hint)/max(resolved_rate,1e-12)))
    eta_txt = f"{eta_use:7.1f}s" if np.isfinite(eta_use) else "    --.-s"
    text = (
        f"\rQTAIM RECOVERY [{bar}] resolved={100.0*resolved_frac:5.1f}% "
        f"{resolved_hint}/{total} attempted={100.0*attempted_frac:5.1f}%({completed}) active={active} rate={rate:6.1f}/s "
        f"ETA={eta_txt} traces={trace_count} slow={slow_points} longest={longest_task:5.1f}s"
    )
    pad = max(0, len(_QTAIM_TRACE_PROGRESS_LAST_TEXT) - len(text))
    sys.stdout.write(text + (" " * pad))
    sys.stdout.flush()
    _QTAIM_TRACE_PROGRESS_LAST_TEXT = text
    _QTAIM_TRACE_PROGRESS_LAST_RENDER = now
    _QTAIM_TRACE_PROGRESS_TTY_ACTIVE = True


def _qtaim_store_parallel_report(args, report: dict) -> None:
    """Persist a parallel-stage report without making execution depend on I/O.

    The report is kept in-memory for the root manifest and, when a canonical
    artifact directory is available, written as a stage-specific JSON file.
    Persistence failures are non-fatal in non-strict mode, but are surfaced
    explicitly in the report so the scientific run cannot silently claim that
    telemetry was persisted.
    """
    if not isinstance(report, dict):
        return
    stage = str(report.get("stage", "unknown")).strip() or "unknown"
    reports = getattr(args, "_qtaim_parallel_reports", None)
    if not isinstance(reports, dict):
        reports = {}
        setattr(args, "_qtaim_parallel_reports", reports)
    # Keep a list per stage so repeated invocations (e.g. grid level audits)
    # are not overwritten.
    slot = reports.setdefault(stage, [])
    if isinstance(slot, dict):
        slot = [slot]
        reports[stage] = slot
    slot.append(dict(report))

    # Update observed PSS/RSS from the current task report. PSS is preferred under
    # fork/CoW because shared pages are apportioned across workers. RSS remains a
    # compatibility/diagnostic metric.
    pss_vals=[]
    for task in report.get("task_reports", []) or []:
        try:
            x=float(task.get("residency_pss_mb", float("nan")))
        except Exception:
            x=float("nan")
        if np.isfinite(x): pss_vals.append(x)
    if pss_vals:
        obs=float(np.percentile(np.asarray(pss_vals,float),90))
        by_stage=dict(getattr(args,"_qtaim_observed_worker_pss_by_stage",{}) or {})
        by_stage[stage]=max(float(by_stage.get(stage,0.0)),obs)
        args._qtaim_observed_worker_pss_by_stage=by_stage
        args._qtaim_observed_worker_pss_mb=max(float(getattr(args,"_qtaim_observed_worker_pss_mb",0.0)),obs)

    # Update observed RSS from the current task report.  This feeds the dynamic
    # resource governor on subsequent stages without making it depend on psutil
    # sampling races in the parent process.
    rss = []
    for task in report.get("task_reports", []) or []:
        try:
            x = float(task.get("peak_rss_mb", float("nan")))
        except Exception:
            x = float("nan")
        if np.isfinite(x):
            rss.append(x)
    if rss:
        observed_current = float(np.percentile(rss, 90))
        by_stage = dict(getattr(args, "_qtaim_observed_worker_rss_by_stage", {}) or {})
        prev_stage = float(by_stage.get(stage, float("nan")))
        observed_stage = max(prev_stage, observed_current) if np.isfinite(prev_stage) else observed_current
        by_stage[stage] = observed_stage
        args._qtaim_observed_worker_rss_by_stage = by_stage
        previous_global = float(getattr(args, "_qtaim_observed_worker_rss_mb", float("nan")))
        global_observed = max(previous_global, observed_current) if np.isfinite(previous_global) else observed_current
        setattr(args, "_qtaim_observed_worker_rss_mb", global_observed)

    root = getattr(args, "artifacts_dir", None) or getattr(args, "outdir", None)
    if root:
        try:
            rootp = Path(root)
            rootp.mkdir(parents=True, exist_ok=True)
            safe_stage = re.sub(r"[^A-Za-z0-9_.-]+", "_", stage)
            level = getattr(args, "_qtaim_current_grid_level", getattr(args, "grid_level", None))
            suffix = f"_level_{int(level)}" if level is not None else ""
            path = rootp / f"parallel_report_{safe_stage}{suffix}.json"
            write_json(path, {
                "schema": "qtaim-parallel-stage-report-v2",
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "report": report,
            })
            report["persisted_path"] = str(path)
            try:
                report["persisted_sha256"] = sha256_file(path)
            except Exception:
                report["persisted_sha256"] = None
            report["persistence_status"] = "PASS"
        except Exception as exc:
            report["persistence_status"] = "FAIL"
            report["persistence_error"] = f"{type(exc).__name__}: {exc}"
            log(f"QTAIM parallel report persistence failed [{stage}]: {type(exc).__name__}: {exc}", "WARN")
    else:
        report["persistence_status"] = "NOT_AVAILABLE"


def _qtaim_log_parallel_report(report: dict) -> None:
    """Emit high-value, scientifically interpretable parallel telemetry."""
    if not isinstance(report, dict):
        return
    stage = str(report.get("stage", "unknown"))
    workers = int(report.get("requested_workers", 1) or 1)
    started = report.get("started_workers")
    executed = int(report.get("workers_that_executed", 0) or 0)
    overlap = int(report.get("max_overlapping_workers", 0) or 0)
    points = int(report.get("points", 0) or 0)
    blocks = int(report.get("blocks", 0) or 0)
    wall = float(report.get("wall_seconds", 0.0) or 0.0)
    cpu = float(report.get("aggregate_cpu_seconds", 0.0) or 0.0)
    eff = float(report.get("parallel_efficiency_percent", float("nan")))
    speed = float(report.get("speedup_estimate", float("nan")))
    rss = float(report.get("worker_peak_rss_p90_mb", float("nan")))
    log(
        f"QTAIM parallel audit [{stage}]: requested={workers} "
        f"started={started if started is not None else 'unknown'} "
        f"executed={executed} overlap={overlap} blocks={blocks} points={points} "
        f"wall={wall:.3f}s aggregate_cpu={cpu:.3f}s "
        f"efficiency={eff:.1f}% speedup={speed:.2f}x "
        f"rss_p90={rss:.1f}MB p95_block_steps={float(report.get('p95_block_steps',float('nan'))):.0f} "
        f"max_block_steps={int(report.get('max_block_steps',0) or 0)}",
        "PARALLEL",
    )
    if workers > 1:
        if executed < workers:
            log(
                f"QTAIM parallel audit [{stage}] WARNING: only {executed}/{workers} "
                "workers executed at least one task; inspect task granularity or worker startup.",
                "WARN",
            )
        if overlap < min(workers, executed):
            log(
                f"QTAIM parallel audit [{stage}] WARNING: measured overlap={overlap}, "
                f"executed_workers={executed}; concurrency was lower than worker availability.",
                "WARN",
            )
        if np.isfinite(eff) and eff < 25.0:
            log(
                f"QTAIM parallel audit [{stage}] WARNING: low measured parallel efficiency "
                f"({eff:.1f}%).",
                "WARN",
            )
    if report.get("persistence_status") == "FAIL":
        log(f"QTAIM parallel audit [{stage}] telemetry persistence FAILED", "WARN")


def _qtaim_parallel_stage_report(stage: str, reports: Sequence[dict], workers: int, wall_seconds: float) -> dict:
    """Summarize worker reports of a parallel stage (CPU time, overlap, RSS, points)."""
    rr=[dict(x) for x in reports if isinstance(x,dict)]
    pids=sorted({int(x["pid"]) for x in rr if "pid" in x})
    total_cpu=float(sum(float(x.get("cpu_seconds",0.0)) for x in rr))
    total_points=int(sum(int(x.get("npoints",0)) for x in rr))
    total_steps=int(sum(int(x.get("nsteps",0)) for x in rr))
    rss=[float(x.get("peak_rss_mb",np.nan)) for x in rr]
    rss=[x for x in rss if np.isfinite(x)]
    busy_ranges=[(float(x["start_timestamp"]),float(x["end_timestamp"])) for x in rr
                 if "start_timestamp" in x and "end_timestamp" in x]
    overlap_workers=0
    if busy_ranges:
        events=[]
        for a,b in busy_ranges:
            events.append((a,1)); events.append((b,-1))
        current=0
        for _,delta in sorted(events,key=lambda z:(z[0],-z[1])):
            current+=delta
            overlap_workers=max(overlap_workers,current)
    wall=max(float(wall_seconds),1e-12)
    eff=100.0*total_cpu/(max(1,int(workers))*wall)
    speedup=total_cpu/wall if wall>0 else float("nan")
    nsteps_per_point=(total_steps/total_points) if total_points else float("nan")
    p95_steps=float(np.percentile([float(x.get("nsteps",0)) for x in rr],95)) if rr else float("nan")
    max_steps=int(max([int(x.get("max_steps",0) or 0) for x in rr] + [0]))
    q90=float(np.percentile(rss,90)) if rss else float("nan")
    per_worker={}
    for x in rr:
        pid=int(x.get("pid",-1))
        if pid<0: continue
        w=per_worker.setdefault(str(pid),{"pid":pid,"blocks":0,"points":0,"cpu_seconds":0.0,
                                          "wall_sum_seconds":0.0,"max_steps":0,"peak_rss_mb":float("nan")})
        w["blocks"]+=1; w["points"]+=int(x.get("npoints",0) or 0)
        w["cpu_seconds"]+=float(x.get("cpu_seconds",0.0) or 0.0)
        w["wall_sum_seconds"]+=float(x.get("wall_seconds",0.0) or 0.0)
        w["max_steps"]=max(w["max_steps"],int(x.get("max_steps",0) or 0))
        rv=float(x.get("peak_rss_mb",float("nan")))
        if np.isfinite(rv): w["peak_rss_mb"]=rv if not np.isfinite(w["peak_rss_mb"]) else max(w["peak_rss_mb"],rv)
    return {
        "stage":stage,"requested_workers":int(workers),"started_workers":None,
        "workers_that_executed":len(pids),"worker_pids":pids,
        "blocks":len(rr),"points":total_points,"wall_seconds":wall,
        "aggregate_cpu_seconds":total_cpu,"parallel_efficiency_percent":float(eff),
        "speedup_estimate":float(speedup),"max_overlapping_workers":int(overlap_workers),
        "mean_steps_per_point":float(nsteps_per_point),
        "worker_peak_rss_mean_mb":float(np.mean(rss)) if rss else float("nan"),
        "worker_peak_rss_p90_mb":q90,
        "worker_peak_rss_max_mb":float(np.max(rss)) if rss else float("nan"),
        "p95_block_steps":p95_steps,"max_block_steps":max_steps,
        "per_worker":per_worker,
        "task_reports":rr,
    }

def _qtaim_hdf5_prefork_guard_selftest():
    """Regression test: get_obj_ids(OBJ_ALL) must not be confused with open files."""
    if h5py is None:
        return {"status":"SKIPPED","reason":"h5py unavailable"}
    h5f=h5py.h5f
    # The API contract requires an explicit OBJ_FILE filter for a file-handle gate.
    if not hasattr(h5f, "OBJ_FILE"):
        raise RuntimeError("h5py.h5f.OBJ_FILE is unavailable; cannot perform a safe file-only fork gate")
    return {
        "status":"PASS",
        "all_ids_api":"OBJ_ALL",
        "file_ids_api":"OBJ_FILE",
        "file_only_filter_required":True,
    }


def _qtaim_hdf5_prefork_guard(args, method):
    """Check *open file identifiers* before a fork-based worker pool.

    Important: h5py.h5f.get_obj_ids() defaults to OBJ_ALL and therefore returns
    groups/datasets/attributes/datatype identifiers as well as file identifiers.
    Counting that list as "open files" creates false positives (e.g. dozens of
    dataset/group IDs can exist while zero HDF5 files are open).  For the fork
    boundary we must request OBJ_FILE explicitly. h5py recommends opening HDF5
    files independently in each reader process; inheriting an open file across
    fork is unsafe.
    """
    method=str(method).lower()
    out={
        "enabled":bool(getattr(args,"qtaim_hdf5_prefork_guard",True)),
        "method":method,
        "status":"NOT_CHECKED",
        "open_handles":0,
        "open_file_ids":0,
        "all_hdf5_object_ids":0,
        "open_handle_names":[],
        "all_object_type_counts":{},
    }
    if method!="fork" or not out["enabled"] or h5py is None:
        out["status"]="SKIPPED"
        return out
    try:
        h5f=h5py.h5f
        # Diagnostic only: total live HDF5 identifiers.
        all_ids=h5f.get_obj_ids()
        out["all_hdf5_object_ids"]=int(len(all_ids) if all_ids is not None else 0)

        # SCIENTIFIC/SAFETY gate: count only actual file identifiers.
        file_ids=h5f.get_obj_ids(types=h5f.OBJ_FILE)
        n=len(file_ids) if file_ids is not None else 0
        names=[]
        for hid in file_ids or []:
            try:
                nm=h5f.get_name(hid)
                if nm:
                    names.append(nm.decode() if isinstance(nm,bytes) else str(nm))
            except Exception:
                continue
        out["open_file_ids"]=int(n)
        out["open_handles"]=int(n)
        out["open_handle_names"]=names[:16]
        out["status"]="PASS" if n==0 else "FAIL_OPEN_FILE_HANDLES"
        if n:
            msg=(f"Unsafe fork boundary: {n} HDF5 FILE handle(s) are open. "
                 f"All live HDF5 object IDs={out['all_hdf5_object_ids']}. "
                 f"Close all h5py.File objects before creating QTAIM workers. "
                 f"files={names[:8]}")
            if bool(getattr(args,"strict",True)):
                fail(msg)
            log(msg,"WARN")
        return out
    except Exception as exc:
        out.update({"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"})
        if bool(getattr(args,"strict",True)): fail(f"Could not verify HDF5 pre-fork safety: {out}")
        log(f"HDF5 pre-fork safety unavailable: {out}","WARN")
        return out


class _QTAIMPoolGuard:
    """Context manager that owns a process pool for one QTAIM stage.

    On entry the read-only field, nuclei and a frozen configuration are published as
    globals and inherited by forked workers (copy-on-write); the start method, worker
    count, native-thread limits and a concurrency probe are set up.  On exit the pool
    is closed (or terminated on error) and the globals are cleared.
    """
    def __init__(self, field, nuclei, args, workers, stage, worker_state=None):
        """Record the field, nuclei, configuration, worker count and stage name."""
        self.field=field; self.nuclei=np.asarray(nuclei,float); self.args=args; self.workers=int(workers); self.stage=stage
        self.worker_state=dict(worker_state or {})
        # Workers receive only the public configuration.  The attractor registry (path end
        # points and safe capture radii) is scientific state every tracer needs: without
        # it a worker would capture paths at the nuclei with the unbounded radius while the
        # main process uses the attractors, and the two would label points differently.
        _reg=getattr(args,"_qtaim_nuclear_attractor_registry",None)
        if isinstance(_reg,dict) and "_qtaim_nuclear_attractor_registry" not in self.worker_state:
            self.worker_state["_qtaim_nuclear_attractor_registry"]=_reg
        self.pool=None; self.telemetry=None; self.pids=[]; self.concurrency_report=None
    def __enter__(self):
        """Create the worker pool (fork when safe) and run the concurrency audit once."""
        global _QTAIM_PARENT_FIELD,_QTAIM_PARENT_NUCLEI,_QTAIM_PARENT_ARGS,_QTAIM_PARENT_BARRIER,_QTAIM_PARENT_HEARTBEAT_QUEUE,_QTAIM_PARENT_WORKER_STATE,_QTAIM_PARALLEL_SELFTEST_DONE
        _QTAIM_PARENT_FIELD=self.field
        _QTAIM_PARENT_NUCLEI=self.nuclei
        _QTAIM_PARENT_WORKER_STATE=self.worker_state
        snapshot=RunConfigSnapshot.from_namespace(self.args)
        _QTAIM_PARENT_ARGS=snapshot.as_dict()
        requested=str(getattr(self.args,'qtaim_parallel_start_method','auto')).lower()
        available=set(mp.get_all_start_methods())
        if requested == 'auto':
            active_threads=threading.active_count()
            self.args._qtaim_active_threads_before_pool=int(active_threads)
            # Python 3.14+ changed the POSIX default away from fork because fork
            # of a multithreaded interpreter is unsafe. On older Linux/Python, keep
            # fork for CoW performance only when the parent is single-threaded; otherwise
            # prefer forkserver.
            if sys.platform.startswith('linux') and 'forkserver' in available and (
                sys.version_info >= (3,14) or active_threads > 1
            ):
                method='forkserver'
            elif sys.platform.startswith('linux') and 'fork' in available:
                method='fork'
            elif 'forkserver' in available:
                method='forkserver'
            elif 'spawn' in available:
                method='spawn'
            else:
                raise RuntimeError("No supported multiprocessing start method is available")
        else:
            method=requested
        if method not in available:
            raise RuntimeError(f"Requested QTAIM multiprocessing start method '{method}' is unavailable; available={sorted(available)}")
        h5guard=_qtaim_hdf5_prefork_guard(self.args,method)
        self.args._qtaim_hdf5_prefork_guard_result=h5guard
        ctx=mp.get_context(method)
        use_barrier=bool(getattr(self.args,"qtaim_parallel_concurrency_barrier",True)) and self.workers>1
        _QTAIM_PARENT_BARRIER=ctx.Barrier(self.workers) if use_barrier else None
        _QTAIM_PARENT_HEARTBEAT_QUEUE=ctx.Queue(maxsize=max(256,self.workers*128))
        if method == "fork":
            initargs=()
        else:
            initargs=(self.field, self.nuclei, snapshot.as_dict(), _QTAIM_PARENT_BARRIER, _QTAIM_PARENT_HEARTBEAT_QUEUE, self.worker_state)
        # freeze the parent heap across fork so worker GC passes do not
        # privatize every inherited container page (see ray-geometry precompute).
        if method == "fork":
            gc.collect(); gc.freeze()
        try:
            self.pool=ctx.Pool(self.workers,initializer=_qtaim_worker_init,initargs=initargs,maxtasksperchild=None)
        finally:
            if method == "fork":
                gc.unfreeze()
        self.pids=[int(p.pid) for p in getattr(self.pool,'_pool',[]) if getattr(p,'pid',None)]
        try: self.pool._qtaim_started_pids=list(self.pids)
        except Exception: pass
        log(f"QTAIM parallel pool [{self.stage}]: requested={self.workers} started={len(self.pids)} pids={self.pids}","PARALLEL")
        self.args._qtaim_last_started_worker_count=len(self.pids)
        self.args._qtaim_last_started_worker_pids=list(self.pids)
        if len(self.pids) < self.workers:
            log(f"QTAIM parallel pool [{self.stage}] DEGRADED: requested={self.workers} started={len(self.pids)}","WARN")
        if (bool(getattr(self.args,'qtaim_parallel_smoke_test',True)) and
            not _QTAIM_PARALLEL_SELFTEST_DONE and self.workers>1):
            try:
                t0=time.perf_counter()
                results=list(self.pool.imap(_qtaim_worker_concurrency_probe,range(self.workers),chunksize=1))
                wall=time.perf_counter()-t0
                uniq=sorted({int(r["pid"]) for r in results})
                min_start=min(float(r["start"]) for r in results)
                overlap=sum(1 for r in results if float(r["start"]) <= (min_start+float(getattr(self.args,"qtaim_parallel_probe_seconds",0.25))*0.35))
                self.concurrency_report={
                    "requested_workers":self.workers,"started_workers":len(self.pids),
                    "unique_worker_pids":len(uniq),"worker_pids":uniq,
                    "probe_wall_seconds":float(wall),
                    "max_overlapping_workers_estimate":int(overlap),
                    "all_workers_entered":len(uniq)>=self.workers,
                    "concurrency_pass":bool(len(uniq)>=self.workers and overlap>=self.workers and wall < float(getattr(self.args,"qtaim_parallel_probe_seconds",0.25))*3.0),
                    "results":results,
                }
                ok=self.concurrency_report["concurrency_pass"]
                _wblas=sorted({str(r.get("blas_threads")) for r in results})
                log(f"QTAIM parallel concurrency audit: expected={self.workers} started={len(self.pids)} "
                    f"unique_pids={len(uniq)} overlap={overlap} wall={wall:.3f}s pass={ok} worker_blas_threads={_wblas}",
                    "OK" if ok else "WARN")
                try:
                    _over=[n for r in results for (_lib,n) in (r.get("blas_threads") or []) if n is not None and int(n)>1]
                    if _over:
                        log(f"QTAIM worker native-thread oversubscription: workers report BLAS threads={sorted(set(_over))} (expected 1)","WARN")
                except Exception:
                    pass
                self.args._qtaim_parallel_concurrency_report=self.concurrency_report
                _QTAIM_PARALLEL_SELFTEST_DONE=True
            except Exception as exc:
                self.concurrency_report={"concurrency_pass":False,"error":f"{type(exc).__name__}: {exc}",
                                         "requested_workers":self.workers,"started_workers":len(self.pids)}
                log(f"QTAIM parallel concurrency audit failed: {type(exc).__name__}: {exc}","WARN")
        self.telemetry=None  # CPU-percent polling is intentionally not used as the scientific concurrency metric.
        return self.pool
    def __exit__(self, exc_type, exc, tb):
        """Close or terminate the pool and release the shared globals."""
        if self.pool is not None:
            try:
                if exc_type is None: self.pool.close()
                else: self.pool.terminate()
            finally:
                self.pool.join()
        global _QTAIM_PARENT_BARRIER,_QTAIM_PARENT_HEARTBEAT_QUEUE
        _QTAIM_PARENT_BARRIER=None
        try:
            if _QTAIM_PARENT_HEARTBEAT_QUEUE is not None:
                _QTAIM_PARENT_HEARTBEAT_QUEUE.close()
                _QTAIM_PARENT_HEARTBEAT_QUEUE.join_thread()
        except Exception:
            pass
        _QTAIM_PARENT_HEARTBEAT_QUEUE=None

def _qtaim_pool_allowed():
    """Return whether at least one supported multiprocessing context exists."""
    methods=set(mp.get_all_start_methods())
    return bool({"fork","forkserver","spawn"} & methods)

def _fit_local_ias_implicit_patch(vertices, center, args):
    """Conditioned local quadratic surface fit used only to estimate normals.

    The fit is deliberately defensive: a sliver-dominated neighborhood must never
    be allowed to feed an ill-conditioned quadratic solve into the IAS projector.
    A weighted least-squares quadratic is used when the local geometry is well
    conditioned; otherwise the normal falls back to a PCA plane.  The scalar
    zero-flux gate never relies on the polynomial fit being exact.
    """
    V=np.asarray(vertices,float); c=np.asarray(center,float)
    if V.ndim!=2 or V.shape[1]!=3 or len(V)<3:
        return None
    d=np.linalg.norm(V-c[None,:],axis=1)
    k=max(6,min(int(getattr(args,'ias_surface_fit_neighbors',24)),len(V)))
    ids=np.argsort(d)[:k]; P=V[ids]-c[None,:]
    if len(P)<3 or not np.all(np.isfinite(P)):
        return None
    try:
        cov=(P.T@P)/max(len(P),1)
        ev,U=np.linalg.eigh(0.5*(cov+cov.T))
    except Exception:
        return None
    if U.shape!=(3,3) or not np.all(np.isfinite(U)) or not np.all(np.isfinite(ev)):
        return None
    order=np.argsort(ev); ev=ev[order]; U=U[:,order]
    n=U[:,0]; u=U[:,2]; v=U[:,1]
    n/=max(np.linalg.norm(n),1e-30); u/=max(np.linalg.norm(u),1e-30); v/=max(np.linalg.norm(v),1e-30)
    ratio=float(ev[1]/max(ev[2],1e-30)) if ev[2]>0 else 0.0
    xi=P@u; eta=P@v; zeta=P@n
    mode='pca_plane_fallback'; cond=float('inf'); rmse=float('sqrt') if False else float('inf')
    fxi=feta=0.0; coeff=np.zeros(6,float)
    use_quad=(str(getattr(args,'ias_surface_model','quadratic_mls'))=='quadratic_mls' and len(P)>=6
              and ratio>=float(getattr(args,'ias_surface_fit_min_pca_ratio',1e-3)))
    if use_quad:
        A=np.column_stack((np.ones(len(P)),xi,eta,xi*xi,xi*eta,eta*eta))
        if bool(getattr(args,'ias_surface_fit_weighted',True)):
            h=max(float(np.max(d[ids])),1e-6)
            w=np.exp(-((d[ids]/h)**2)); w=np.maximum(w,1e-8)
        else:
            w=np.ones(len(P),float)
        sw=np.sqrt(w); Aw=A*sw[:,None]; zw=zeta*sw
        try:
            cond=float(np.linalg.cond(Aw))
        except Exception:
            cond=float('inf')
        if np.isfinite(cond) and cond<=float(getattr(args,'ias_surface_fit_condition_max',1e8)):
            try:
                coeff=np.linalg.lstsq(Aw,zw,rcond=None)[0]
                fitted=A@coeff; residual=zeta-fitted; rmse=float(np.sqrt(np.average(residual*residual,weights=w)))
                fxi=float(coeff[1]); feta=float(coeff[2]); mode='quadratic_mls_weighted'
            except Exception:
                pass
    if mode=='pca_plane_fallback':
        coeff[0]=float(np.average(zeta,weights=np.ones(len(zeta))))
        residual=zeta-coeff[0]
        rmse=float(np.sqrt(np.mean(residual*residual)))
        fxi=feta=0.0
    normal=n-fxi*u-feta*v
    normal/=max(np.linalg.norm(normal),1e-30)
    return {'normal':normal,'rmse':rmse,'neighbors':int(len(P)),'pca_eigenvalues':ev.tolist(),
            'pca_tangent_ratio':ratio,'condition_number':cond,'fit_mode':mode}

def _ias_surface_normal_at(vertices, center, args):
    """Unit normal of the IAS near ``center`` from a local implicit-patch fit."""
    q=_fit_local_ias_implicit_patch(vertices,center,args); return (None,None) if q is None else (np.asarray(q['normal'],float),q)

def _ias_zero_flux_residual(field, point, normal, args=None):
    """|grad rho . n| / |grad rho| at a surface point (0 on an exact zero-flux surface)."""
    if args is None:
        rho,g=field.gradient_values(np.asarray(point,float)[None,:])
    else:
        rho,g=_ias_gradient_values(field,np.asarray(point,float)[None,:],args)
        _ias_perf_bump(args,"zero_flux_evaluations",1)
    gv=np.asarray(g,float)[0]; gn=float(np.linalg.norm(gv))
    if not np.isfinite(gn) or gn<=1e-16: return float('nan')
    n=np.asarray(normal,float); n/=max(np.linalg.norm(n),1e-30)
    return float(abs(np.dot(gv,n))/gn)


def _ias_basin_label_rk2_dual(field_obj, points, expected_atoms, nuclei, args):
    """Dual-resolution vectorized basin-label certificate.

    This is a certification accelerator, not a relaxed acceptance rule.  Both a
    coarse and a refined second-order normalized-gradient integration must terminate
    inside the expected nuclear trust sphere.  Any disagreement, unresolved path,
    critical candidate, or non-finite trajectory is returned as fallback work for
    the original adaptive RK45 certifier.  The method follows the same RK2 path
    family already used by the published grid-assignment engine.
    """
    points=np.asarray(points,float); expected=np.asarray(expected_atoms,np.int32)
    n=len(points)
    if n==0:
        return np.empty(0,np.int32), np.empty(0,np.int32), np.empty(0,np.int32), np.empty(0,np.int32), {"fast":0,"fallback":0,"coarse_steps":0,"fine_steps":0}
    if not bool(getattr(args,"qtaim_ias_basin_fast_rk2",True)):
        return np.full(n,-999,np.int32), np.arange(n,dtype=np.int32), np.zeros(n,np.int32), np.zeros(n,np.int32), {"fast":0,"fallback":n,"coarse_steps":0,"fine_steps":0}
    local_fast=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    local_fast.grid_rk_step=float(getattr(args,"qtaim_ias_basin_fast_rk2_step",0.20))
    local_fast.grid_max_steps=min(int(getattr(args,"grid_max_steps",4000)), int(getattr(args,"qtaim_ias_basin_certificate_max_trace_steps",2000)))
    coarse,coarse_steps,_,meta_c=_trace_grid_block_rk2(field_obj,points,nuclei,local_fast)
    local_fine=argparse.Namespace(**vars(local_fast))
    local_fine.grid_rk_step=float(local_fast.grid_rk_step)*float(getattr(args,"qtaim_ias_basin_fast_rk2_refine_factor",0.50))
    fine,fine_steps,_,meta_f=_trace_grid_block_rk2(field_obj,points,nuclei,local_fine)
    ok=(coarse==expected)&(fine==expected)&(coarse>=0)&(fine>=0)
    accepted=np.flatnonzero(ok).astype(np.int32)
    fallback=np.flatnonzero(~ok).astype(np.int32)
    labels=np.full(n,-999,np.int32); labels[accepted]=expected[accepted]
    return labels,fallback,coarse_steps.astype(np.int32,copy=False),fine_steps.astype(np.int32,copy=False),{
        "fast":int(len(accepted)),"fallback":int(len(fallback)),
        "coarse_steps":int(np.sum(coarse_steps,dtype=np.int64)),
        "fine_steps":int(np.sum(fine_steps,dtype=np.int64)),
        "coarse_resolved":int(meta_c.get("resolved",0)),"fine_resolved":int(meta_f.get("resolved",0)),
        "coarse_critical":int(meta_c.get("critical_candidates",0)),"fine_critical":int(meta_f.get("critical_candidates",0)),
    }


def _ias_basin_side_results(field_obj, point_records, nuclei, args):
    """Certify IAS side points with orientation-aware dual-resolution RK2.

    A surface normal has no intrinsic sign.  Therefore ``side_lo`` and ``side_hi``
    cannot be required to map to a fixed member of the atom pair.  The correct
    invariant is that the two sides of each retained surface vertex terminate in
    the two adjacent attractors, one on each side.  We first perform coarse/fine
    RK2 without imposing a sign convention, then accept a vertex pair when both
    resolutions agree and the two sides are distinct members of the IAS pair.
    Only unresolved/ambiguous pairs are sent to the authoritative RK45 trace.
    """
    if not point_records:
        return []

    points=np.asarray([r[4] for r in point_records],float)
    coarse_local=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    coarse_local.grid_rk_step=float(getattr(args,"qtaim_ias_basin_fast_rk2_step",0.20))
    coarse_local.grid_max_steps=min(int(getattr(args,"grid_max_steps",4000)),
                                    int(getattr(args,"qtaim_ias_basin_certificate_max_trace_steps",2000)))
    fine_local=argparse.Namespace(**vars(coarse_local))
    fine_local.grid_rk_step=float(coarse_local.grid_rk_step)*float(getattr(args,"qtaim_ias_basin_fast_rk2_refine_factor",0.50))

    n=len(point_records)
    try:
        coarse,coarse_steps,_,meta_c=_trace_grid_block_rk2(field_obj,points,nuclei,coarse_local)
        fine,fine_steps,_,meta_f=_trace_grid_block_rk2(field_obj,points,nuclei,fine_local)
        coarse=np.asarray(coarse,np.int32); fine=np.asarray(fine,np.int32)
    except Exception:
        coarse=np.full(n,-999,np.int32); fine=np.full(n,-999,np.int32)
        coarse_steps=np.zeros(n,np.int32); fine_steps=np.zeros(n,np.int32)
        meta_c={"resolved":0,"critical_candidates":0}; meta_f={"resolved":0,"critical_candidates":0}

    # Map each surface vertex to its two side records.  The normal sign is arbitrary,
    # so accept either (A,B) or (B,A), but never (A,A), (B,B), or another attractor.
    groups={}
    for j,rec in enumerate(point_records):
        key=(int(rec[1]),int(rec[2]))
        groups.setdefault(key,{})[str(rec[3])]=j

    fast_pair_ok={}
    la_by_group={}; lb_by_group={}
    for key,g in groups.items():
        ilo=g.get("lo"); ihi=g.get("hi")
        if ilo is None or ihi is None:
            continue
        la=int(point_records[ilo][5]); lb=int(point_records[ihi][5]); la_by_group[key]=la; lb_by_group[key]=lb
        pair_set={la,lb}
        c0=int(coarse[ilo]); c1=int(coarse[ihi]); f0=int(fine[ilo]); f1=int(fine[ihi])
        # Both RK2 resolutions must agree side-by-side, and the two sides must land in
        # the two distinct adjacent attractors.  Accept either orientation.
        fast_pair_ok[key]=(c0==f0 and c1==f1 and {c0,c1}==pair_set and c0!=c1)

    fallback_indices=[]
    prevalidated_side={}
    for key,g in groups.items():
        ilo=g.get("lo"); ihi=g.get("hi")
        if ilo is None or ihi is None:
            for j in g.values(): fallback_indices.append(int(j))
            continue
        if fast_pair_ok.get(key,False):
            continue
        la=int(point_records[ilo][5]); lb=int(point_records[ihi][5]); pair_set={la,lb}
        c0=int(coarse[ilo]); c1=int(coarse[ihi]); f0=int(fine[ilo]); f1=int(fine[ihi])
        stable_lo=(c0==f0 and c0 in pair_set and c0>=0)
        stable_hi=(c1==f1 and c1 in pair_set and c1>=0)
        if stable_lo and not stable_hi:
            prevalidated_side[(key,"lo")]=int(f0); fallback_indices.append(int(ihi))
        elif stable_hi and not stable_lo:
            prevalidated_side[(key,"hi")]=int(f1); fallback_indices.append(int(ilo))
        else:
            fallback_indices.extend([int(ilo),int(ihi)])

    # Any unpaired record is necessarily fallback work.
    for j in range(n):
        key=(int(point_records[j][1]),int(point_records[j][2]))
        if key not in groups or "lo" not in groups[key] or "hi" not in groups[key]:
            fallback_indices.append(j)
    fallback_set=set(fallback_indices)

    meta={
        "fast":int(sum(2 for ok in fast_pair_ok.values() if ok)),
        "single_side_prevalidated":int(len(prevalidated_side)),
        "fallback":int(len(fallback_set)),
        "coarse_steps":int(np.sum(np.asarray(coarse_steps,dtype=np.int64))),
        "fine_steps":int(np.sum(np.asarray(fine_steps,dtype=np.int64))),
        "coarse_resolved":int(meta_c.get("resolved",0)),
        "fine_resolved":int(meta_f.get("resolved",0)),
        "coarse_critical":int(meta_c.get("critical_candidates",0)),
        "fine_critical":int(meta_f.get("critical_candidates",0)),
        "orientation_aware":True,
    }

    out=[]
    for j,rec in enumerate(point_records):
        idx,mi,vi,side,pt,exp,max_steps=rec
        key=(int(mi),int(vi))
        if j not in fallback_set:
            atom=int(fine[j])
            pair_fast=bool(fast_pair_ok.get(key,False))
            method="rk2_dual" if pair_fast else "rk2_single_side_prevalidated"
            out.append({"idx":int(idx),"mesh":int(mi),"vertex":int(vi),"side":str(side),
                        "expected_atom":int(exp),"status":"NUCLEAR","atom":atom,
                        "steps":int(fine_steps[j]),"coarse_steps":int(coarse_steps[j]),"fine_steps":int(fine_steps[j]),
                        "error":None,"method":method,"fast_pass":True,
                        "coarse_fine_certified":True,"orientation_aware":True,
                        "orientation_swapped":bool(atom!=int(exp)),"side_pair_pass":pair_fast,
                        "side_prevalidated":bool(not pair_fast and (key,str(side)) in prevalidated_side),
                        "rk2_meta":meta})
            continue

        local=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
        local.basin_max_steps=int(max_steps)
        try:
            res=_trace_one_rk45_diagnostic(field_obj,np.asarray(pt,float),nuclei,local,
                                           attractor_radius=float(getattr(local,"grid_trust_radius",0.23)))
            atom=int(res.get("atom",-1)); status=str(res.get("status","UNKNOWN"))
        except Exception as exc:
            atom=-1; status="ERROR"; res={"error":f"{type(exc).__name__}: {exc}","steps":0}

        out.append({"idx":int(idx),"mesh":int(mi),"vertex":int(vi),"side":str(side),
                    "expected_atom":int(exp),"status":status,"atom":atom,"steps":int(res.get("steps",0)),
                    "error":res.get("error"),"method":"rk45_fallback","fast_pass":False,
                    "coarse_fine_certified":False,"orientation_aware":True,"orientation_swapped":bool(atom==int(point_records[groups[key].get("hi" if side=="lo" else "lo",j)][5])),
                    "side_pair_pass":False,"rk2_meta":meta})

    # Re-evaluate pair-level certificate after fallbacks.  A pair passes iff both sides
    # terminate at the two distinct members of its atom pair, in either orientation.
    bykey={}
    for r in out:
        bykey.setdefault((r["mesh"],r["vertex"]),{})[r["side"]]=r
    for key,g in bykey.items():
        if "lo" not in g or "hi" not in g:
            continue
        la=int(g["lo"]["expected_atom"]); lb=int(g["hi"]["expected_atom"])
        a=int(g["lo"]["atom"]); b=int(g["hi"]["atom"])
        ok=(g["lo"]["status"]=="NUCLEAR" and g["hi"]["status"]=="NUCLEAR" and {a,b}=={la,lb} and a!=b)
        g["lo"]["side_pair_pass"]=bool(ok)
        g["hi"]["side_pair_pass"]=bool(ok)
        if ok:
            g["lo"]["orientation_swapped"]=bool(a!=la)
            g["hi"]["orientation_swapped"]=bool(b!=lb)
    return out


def _ias_certify_basin_sides(field_obj, root, side_lo, side_hi, pair, nuclei, args):
    """Strictly certify both inherited IAS sides, with RK2 dual-resolution fast path.

    The acceptance condition is unchanged: both sides must terminate at the two
    expected attractors.  RK2 is only an integration accelerator; disagreement or
    unresolved paths fall back to the original adaptive RK45 trajectory.
    """
    if not bool(getattr(args,"qtaim_ias_require_basin_side_certificate",True)):
        return {"PASS":True,"mode":"disabled"}
    max_steps=min(int(getattr(args,"basin_max_steps",8000)),int(getattr(args,"qtaim_ias_basin_certificate_max_trace_steps",2000)))
    records=[
        (0,0,0,"lo",np.asarray(side_lo,float),int(pair[0]),max_steps),
        (1,0,1,"hi",np.asarray(side_hi,float),int(pair[1]),max_steps),
    ]
    out=_ias_basin_side_results_safe(field_obj,records,nuclei,args,context="ias-side-cert")
    failed=[r for r in out if r.get("status")!="NUCLEAR" or int(r.get("atom",-1))!=int(r.get("expected_atom",-1))]
    return {"PASS":not failed,"mode":"rk2_dual_with_rk45_fallback",
            "fast_count":int(sum(bool(r.get("fast_pass",False)) for r in out)),
            "fallback_count":int(sum(r.get("method")=="rk45_fallback" for r in out)),
            "traces":out,"failed":failed[:4]}


def _ias_maybe_basin_certify(field_obj, root, side_lo, side_hi, pair, nuclei, args):
    """Apply the selected basin-side certification policy.

    Production refinement defaults to ``final_only``: local candidate construction is
    provisional and the whole retained surface is certified in a single batched pass
    after geometric convergence. ``per_candidate`` is retained as a forensic/debug
    mode for small systems.
    """
    mode=str(getattr(args,'ias_candidate_basin_certification','final_only'))
    if mode=='per_candidate':
        return _ias_certify_basin_sides(field_obj,root,side_lo,side_hi,pair,nuclei,args)
    return {'PASS':True,'mode':'deferred_final','candidate_pair_inherited':True}


def _ias_fast_candidate_zero_flux(field_obj, centroid, normal, pair, edge_length, nuclei, args, surface_vertices, side_lo, side_hi):
    """Fast local IAS predictor using inherited certified side brackets.

    The point is obtained by solving the local zero-flux condition
    n·grad(r)=0 along the triangle normal. No attractor re-tracing is used on
    the fast path. The inherited side brackets provide the basin-pair context;
    local zero-flux transversality, displacement and surface smoothness are then
    checked. Any failure falls back to the robust RK45/bisection certifier.
    """
    _ias_perf_bump(args,"fast_path_attempts",1)
    p=np.asarray(centroid,float)
    n=np.asarray(normal,float)
    lo=np.asarray(side_lo,float); hi=np.asarray(side_hi,float)
    sv=np.asarray(surface_vertices,float)
    if p.shape!=(3,) or n.shape!=(3,) or lo.shape!=(3,) or hi.shape!=(3,):
        _ias_perf_bump(args,"fast_path_rejects",1); return None
    nn=float(np.linalg.norm(n))
    if not np.isfinite(nn) or nn<1e-12 or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        _ias_perf_bump(args,"fast_path_rejects",1); return None
    n/=nn

    # Refit the normal at the candidate from the current manifold whenever possible.
    fit_info=None
    if len(sv)>=3:
        nfit,fit_info=_ias_surface_normal_at(sv,p,args)
        if nfit is not None and np.all(np.isfinite(nfit)):
            nd=float(np.dot(n,nfit))
            nd=np.clip(abs(nd),-1.0,1.0)
            normal_angle=np.degrees(np.arccos(nd))
            if normal_angle <= float(args.ias_fast_normal_tol_deg):
                n=np.asarray(nfit,float)
                n/=max(float(np.linalg.norm(n)),1e-30)
            else:
                _ias_perf_bump(args,"fast_path_rejects",1); return None

    # Project the inherited certified side points onto the local normal line.
    s0=float(np.dot(lo-p,n)); s1=float(np.dot(hi-p,n))
    if not np.isfinite(s0+s1) or abs(s1-s0)<float(args.ias_fast_root_tol)*2.0:
        _ias_perf_bump(args,"fast_path_rejects",1); return None
    if s0>s1:
        s0,s1=s1,s0
    if not (s0 < 0.0 < s1):
        # The inherited bracket should straddle the candidate surface point. If
        # it does not, the local predictor is not trusted.
        _ias_perf_bump(args,"fast_path_rejects",1); return None

    def eval_F(svals):
        xx=np.asarray([p+float(s)*n for s in svals],float)
        _,gg=_ias_gradient_values(field_obj,xx,args)
        _ias_perf_bump(args,"zero_flux_gradient_points",len(svals))
        _ias_perf_bump(args,"zero_flux_evaluations",len(svals))
        ff=np.asarray(gg,float)@n
        return ff, np.asarray(gg,float)

    f_end,g_end=eval_F((s0,s1))
    fa,fb=float(f_end[0]),float(f_end[1])
    if not (np.isfinite(fa) and np.isfinite(fb)):
        _ias_perf_bump(args,"fast_path_rejects",1); return None

    # Root solve: safeguarded secant inside the inherited bracket, falling back
    # to bisection whenever the secant point leaves the bracket.
    a,b=s0,s1
    best_s=0.5*(a+b); best_abs=np.inf
    for _ in range(int(args.ias_fast_max_iter)):
        width=b-a
        if width <= float(args.ias_fast_root_tol):
            best_s=0.5*(a+b)
            break
        if abs(fb-fa)>1e-30:
            s=(a*fb-b*fa)/(fb-fa)
        else:
            s=0.5*(a+b)
        if not (a+0.1*width < s < b-0.1*width):
            s=0.5*(a+b)
        ff,_gg=eval_F((s,))
        fs=float(ff[0])
        if not np.isfinite(fs):
            _ias_perf_bump(args,"fast_path_rejects",1); return None
        if abs(fs)<best_abs:
            best_abs=abs(fs); best_s=s
        if fa*fs<=0.0:
            b=s; fb=fs
        else:
            a=s; fa=fs
        if abs(fs)<=float(args.ias_fast_zero_flux_tol)*max(float(np.linalg.norm(_gg[0])),1e-30):
            best_s=s
            break

    root=p+best_s*n
    ff_root,g_root=eval_F((best_s,))
    gv=np.asarray(g_root[0],float); gn=float(np.linalg.norm(gv))
    if not np.isfinite(gn) or gn<=1e-14:
        _ias_perf_bump(args,"fast_path_rejects",1); return None
    residual=float(abs(ff_root[0])/gn)
    if not np.isfinite(residual) or residual>float(args.ias_fast_zero_flux_tol):
        _ias_perf_bump(args,"fast_path_rejects",1); return None

    displacement=float(np.linalg.norm(root-p))
    if displacement>float(args.ias_new_vertex_displacement_factor)*max(float(edge_length),1e-6):
        _ias_perf_bump(args,"fast_path_rejects",1); return None

    # Check local transversality with symmetric probes. The final stored brackets
    # are centered on the certified root, preserving the mesh schema invariant.
    probe_delta=max(float(args.ias_surface_probe_min),
                    min(float(args.ias_fast_probe_fraction)*max(float(edge_length),1e-6),
                        0.25*max(s1-s0, float(args.ias_surface_probe_min))))
    probes=np.asarray([root-probe_delta*n,root,root+probe_delta*n],float)
    _,gprobe=_ias_gradient_values(field_obj,probes,args)
    fprobe=np.asarray(gprobe,float)@n
    if not np.all(np.isfinite(fprobe)):
        _ias_perf_bump(args,"fast_path_rejects",1); return None
    if fprobe[0]*fprobe[2] >= 0.0 and abs(fprobe[1])>float(args.ias_fast_zero_flux_tol)*max(gn,1e-30):
        _ias_perf_bump(args,"fast_path_rejects",1); return None

    n2=n
    if len(sv)>=3:
        nfit,fit_q=_ias_surface_normal_at(sv,root,args)
        if nfit is not None:
            n2=np.asarray(nfit,float); n2/=max(float(np.linalg.norm(n2)),1e-30)
            # Keep the local surface model smooth enough that the predictor is not
            # being applied across a geometric kink.
            if fit_q is not None:
                rmse=float(fit_q.get("rmse",np.inf))
                if np.isfinite(rmse) and rmse>float(args.ias_fast_surface_rmse_factor)*max(float(edge_length),1e-6):
                    _ias_perf_bump(args,"fast_path_rejects",1); return None

    side_lo_new=root-probe_delta*n2
    side_hi_new=root+probe_delta*n2
    basin_cert=_ias_maybe_basin_certify(
        field_obj,root,side_lo_new,side_hi_new,pair,nuclei,args
    )
    if not bool(basin_cert.get("PASS",False)):
        _ias_perf_bump(args,"fast_path_rejects",1)
        return None
    _ias_perf_bump(args,"fast_path_accepts",1)
    return {
        "point":root,
        "split_point":np.asarray(centroid,float).copy(),
        "target_root":root.copy(),
        "side_lo":side_lo_new,
        "side_hi":side_hi_new,
        "displacement":displacement,
        "probe_delta":float(probe_delta),
        "surface_normal":np.asarray(n2,float),
        "zero_flux_residual":residual,
        "certification_method":"direct_zero_flux_fastpath",
        "basin_pair_inherited":True,
        "basin_side_certificate":basin_cert,
    }


def _ias_flux_polish_point(field_obj, point, normal, args, surface_vertices=None, edge_length=1.0):
    """Safeguarded local Newton correction of the zero-flux scalar g·n=0.

    The Euclidean segment bracket remains a valid topological locator; this local
    normal polish improves geometric certification without pretending the IAS is flat.
    The correction is accepted only when the normalized flux decreases and the move is
    bounded. The local normal is refreshed from the quadratic surface fit when available.
    """
    if not bool(getattr(args,"ias_flux_polish_enabled",True)): return np.asarray(point,float), {"enabled":False}
    p=np.asarray(point,float).copy(); max_iter=int(getattr(args,"ias_flux_polish_max_iter",6)); step_cap=float(getattr(args,"ias_flux_polish_step_fraction",0.25))*max(float(edge_length),1e-6); max_disp=float(getattr(args,"ias_flux_polish_max_displacement",0.15))*max(float(edge_length),1e-6); min_h=float(getattr(args,"ias_flux_polish_min_hessian_projection",1e-10))
    try: nfit,_=_ias_surface_normal_at(np.asarray(surface_vertices,float),p,args) if surface_vertices is not None else (None,None)
    except Exception: nfit=None
    n=np.asarray(nfit if nfit is not None else normal,float); n/=max(np.linalg.norm(n),1e-30); p0=p.copy(); before=float("nan"); after=float("nan"); accepted=0
    for _ in range(max_iter):
        rho,g,h,lap=field_obj.point(p); g=np.asarray(g,float); h=np.asarray(h,float); gn=float(np.linalg.norm(g))
        if not np.isfinite(gn) or gn<=1e-14: break
        f=float(np.dot(g,n)/gn); before=f if not np.isfinite(before) else before; f_abs=abs(f)
        if f_abs<=float(getattr(args,"ias_fast_zero_flux_tol",2e-2)): after=f; break
        denom=float(n@h@n)
        if not np.isfinite(denom) or abs(denom)<min_h: break
        q=float(np.dot(g,n)); ds=float(np.clip(-q/denom,-step_cap,step_cap)); new=p+ds*n
        if np.linalg.norm(new-p0)>max_disp: ds=np.sign(ds)*max(0.0,max_disp-np.linalg.norm(p-p0)); new=p+ds*n
        try: _r2,g2=_ias_gradient_values(field_obj,new[None,:],args); g2=np.asarray(g2,float)[0]; gn2=float(np.linalg.norm(g2)); f2=float(np.dot(g2,n)/max(gn2,1e-30))
        except Exception: break
        if not np.isfinite(f2) or abs(f2)>=f_abs: break
        p=new; accepted+=1; after=f2
        try:
            nfit,_=_ias_surface_normal_at(np.asarray(surface_vertices,float),p,args) if surface_vertices is not None else (None,None)
            if nfit is not None: n=np.asarray(nfit,float); n/=max(np.linalg.norm(n),1e-30)
        except Exception: pass
    return p,{"enabled":True,"iterations":int(accepted),"flux_before":None if not np.isfinite(before) else float(before),"flux_after":None if not np.isfinite(after) else float(after),"displacement_bohr":float(np.linalg.norm(p-p0))}


def _ias_candidate_rk2_bisection_fallback(field_obj, centroid, normal, pair, edge_length,
                                            nuclei, args, surface_vertices=None, side_lo=None, side_hi=None):
    """Fast IAS candidate fallback using the validated vectorized RK2 path family.

    This is deliberately *not* a relaxed acceptance route.  The endpoint brackets
    must already belong to the two expected basins.  We only replace repeated scalar
    RK45 midpoint tracing by the same second-order normalized-gradient classifier
    already used by the validated IAS basin-side certificate.  The final point is
    still checked by the local zero-flux residual and by a fresh two-sided basin
    certificate; only failure of this route reaches the legacy RK45 certifier.
    """
    if not bool(getattr(args, "ias_candidate_rk2_fallback", True)):
        return None
    if side_lo is None or side_hi is None:
        return None
    _ias_perf_bump(args, "rk2_candidate_attempts", 1)
    la, lb = map(int, pair)
    a = np.asarray(side_lo, float).copy()
    b = np.asarray(side_hi, float).copy()
    if a.shape != (3,) or b.shape != (3,) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None
    if np.linalg.norm(b-a) < 1e-8:
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None

    local = args.as_namespace(include_runtime=True) if isinstance(args, QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    local.grid_rk_step = min(float(getattr(args, "qtaim_ias_basin_fast_rk2_step", 0.20)), 0.20)
    local.grid_max_steps = min(int(getattr(args, "grid_max_steps", 4000)),
                               int(getattr(args, "qtaim_ias_basin_certificate_max_trace_steps", 2000)))
    # The candidate's inherited side brackets are already certified.  Verify both ends
    # with the same dual-resolution RK2 contract before starting the bisection.
    pts = np.asarray([a, b], float)
    exp = np.asarray([la, lb], np.int32)
    try:
        labels, fallback, *_ = _ias_basin_label_rk2_dual(field_obj, pts, exp, nuclei, local)
    except Exception:
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None
    if len(fallback) or not (int(labels[0]) == la and int(labels[1]) == lb):
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None

    tol = max(float(getattr(args, "ias_candidate_rk2_bisection_tol", 1e-5)), 1e-6)
    max_iter = max(4, int(getattr(args, "ias_candidate_rk2_bisection_steps", 18)))
    for _ in range(max_iter):
        seg = b - a
        if float(np.linalg.norm(seg)) <= tol:
            break
        mid = 0.5*(a+b)
        try:
            labs, _, _, _ = _trace_grid_block_rk2(field_obj, np.asarray([mid]), nuclei, local)
            lm = int(np.asarray(labs).ravel()[0])
        except Exception:
            _ias_perf_bump(args, "rk2_candidate_rejects", 1)
            return None
        _ias_perf_bump(args, "rk2_candidate_bisection_steps", 1)
        if lm == la:
            a = mid
            continue
        if lm == lb:
            b = mid
            continue
        # A stationary boundary event is expected at/near the IAS. Probe symmetrically
        # at 1/4 and 3/4 of the remaining bracket to preserve the original basin pair.
        q1 = a + 0.25*seg
        q3 = a + 0.75*seg
        try:
            labs, _, _, _ = _trace_grid_block_rk2(field_obj, np.asarray([q1, q3]), nuclei, local)
            l1, l3 = map(int, np.asarray(labs).ravel()[:2])
        except Exception:
            _ias_perf_bump(args, "rk2_candidate_rejects", 1)
            return None
        if (l1, l3) == (la, lb):
            a, b = q1, q3
            continue
        if (l1, l3) == (lb, la):
            a, b = q3, q1
            continue
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None

    root = 0.5*(a+b)
    n = np.asarray(normal, float)
    if surface_vertices is not None and len(surface_vertices) >= 3:
        try:
            nfit, _ = _ias_surface_normal_at(np.asarray(surface_vertices, float), root, args)
            if nfit is not None:
                n = np.asarray(nfit, float)
        except Exception:
            pass
    nn = float(np.linalg.norm(n))
    if not np.isfinite(nn) or nn < 1e-12:
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None
    n /= nn

    try:
        residual = float(_ias_zero_flux_residual(field_obj, root, n, args))
    except Exception:
        residual = float("inf")
    if not np.isfinite(residual) or residual > float(getattr(args, "ias_fast_zero_flux_tol", 2e-2)):
        # One bounded local surface-normal polish is allowed before rejection.
        try:
            root2, pol = _ias_flux_polish_point(field_obj, root, n, args,
                                                 surface_vertices=surface_vertices,
                                                 edge_length=edge_length)
            residual2 = float(_ias_zero_flux_residual(field_obj, root2, n, args))
            if np.isfinite(residual2) and residual2 < residual:
                root = np.asarray(root2, float)
                residual = residual2
        except Exception:
            pass
    if not np.isfinite(residual) or residual > float(getattr(args, "ias_fast_zero_flux_tol", 2e-2)):
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None

    if float(np.linalg.norm(root-np.asarray(centroid,float))) > float(getattr(args, "ias_new_vertex_displacement_factor", 0.75))*max(float(edge_length),1e-6):
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None

    probe_delta=max(float(getattr(args,"ias_surface_probe_min",1e-4)),
                    min(float(getattr(args,"ias_fast_probe_fraction",0.25))*max(float(edge_length),1e-6),
                        0.25*max(float(np.linalg.norm(b-a)),float(getattr(args,"ias_surface_probe_min",1e-4)))))
    side_lo_new=root-probe_delta*n
    side_hi_new=root+probe_delta*n
    basin_cert=_ias_maybe_basin_certify(field_obj,root,side_lo_new,side_hi_new,pair,nuclei,args)
    if not bool(basin_cert.get("PASS",False)):
        _ias_perf_bump(args, "rk2_candidate_rejects", 1)
        return None
    _ias_perf_bump(args, "rk2_candidate_accepts", 1)
    return {
        "point":root,
        "side_lo":side_lo_new,
        "side_hi":side_hi_new,
        "displacement":float(np.linalg.norm(root-np.asarray(centroid,float))),
        "probe_delta":float(probe_delta),
        "surface_normal":n,
        "zero_flux_residual":float(residual),
        "certification_method":"rk2_bisection_fastpath",
        "basin_pair_inherited":True,
        "basin_side_certificate":basin_cert,
    }


def _ias_edge_local_zero_flux_root(field_obj, centroid, normal, pair, edge_length, args, surface_vertices=None):
    """Fast conforming-edge midpoint correction using only local surface geometry.

    A refinement edge belongs to an already constructed IAS triangle pair.  Its midpoint
    therefore does not need a fresh basin trace just to locate the nearby zero-flux point.
    We solve F(s) = grad(r+s*n)·n = 0 locally with safeguarded Newton steps, refreshing the
    surface normal from a local MLS/PCA neighborhood.  Basin ownership is certified later,
    globally, on the retained final IAS sides.  This separates geometric refinement from
    expensive attractor tracing and is the key performance path for IAS refinement.
    """
    if not bool(getattr(args, "ias_edge_local_root_enabled", True)):
        return None
    _ias_perf_bump(args, "edge_local_root_attempts", 1)
    p=np.asarray(centroid,float).copy(); n=np.asarray(normal,float).copy(); V=np.asarray(surface_vertices,float) if surface_vertices is not None else np.empty((0,3),float)
    if p.shape!=(3,) or n.shape!=(3,) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(n)):
        _ias_perf_bump(args, "edge_local_root_rejects", 1); return None
    nn=float(np.linalg.norm(n))
    if not np.isfinite(nn) or nn<1e-12:
        _ias_perf_bump(args, "edge_local_root_rejects", 1); return None
    n/=nn
    if len(V)>=6:
        try:
            nfit,fit=_ias_surface_normal_at(V,p,args)
            if nfit is not None and np.all(np.isfinite(nfit)):
                nfit=np.asarray(nfit,float); nfit/=max(float(np.linalg.norm(nfit)),1e-30)
                if float(np.dot(nfit,n))<0.0: nfit=-nfit
                ang=float(np.degrees(np.arccos(np.clip(abs(float(np.dot(nfit,n))),-1.0,1.0))))
                if ang <= float(getattr(args,'ias_fast_normal_tol_deg',20.0)):
                    n=nfit
        except Exception:
            pass
    edge=max(float(edge_length),1e-6)
    step_cap=min(float(getattr(args,'ias_edge_local_root_max_displacement',0.10)),
                 float(getattr(args,'ias_edge_local_root_step_fraction',0.15))*edge)
    step_cap=max(step_cap,1e-4)
    tol=float(getattr(args,'ias_edge_local_root_tol',5e-3))

    def eval_point(x):
        rho,g,h,lap=field_obj.point(np.asarray(x,float))
        g=np.asarray(g,float); h=np.asarray(h,float)
        gn=float(np.linalg.norm(g))
        if not np.isfinite(gn) or gn<=1e-14 or not np.all(np.isfinite(h)):
            return None
        f=float(np.dot(g,n)/gn)
        denom=float(n@h@n)
        return f,denom,gn

    x=p.copy(); best_x=x.copy(); best_abs=float('inf'); total_disp=0.0; accepted=0
    for _ in range(max(1,int(getattr(args,'ias_edge_local_root_max_iter',6)))):
        ev=eval_point(x)
        if ev is None: break
        f,denom,gn=ev
        af=abs(f)
        if af<best_abs:
            best_abs=af; best_x=x.copy()
        if af<=tol:
            break
        if not np.isfinite(denom) or abs(denom)<float(getattr(args,'ias_flux_polish_min_hessian_projection',1e-8)):
            break
        ds=float(np.clip(-(f*gn)/denom,-step_cap,step_cap))
        if not np.isfinite(ds) or abs(ds)<1e-7: break
        trial=x+ds*n
        if float(np.linalg.norm(trial-p))>float(getattr(args,'ias_new_vertex_displacement_factor',0.20))*edge:
            break
        ev2=eval_point(trial)
        if ev2 is None or abs(ev2[0])>=af:
            ds*=0.5
            trial=x+ds*n
            ev2=eval_point(trial)
            if ev2 is None or abs(ev2[0])>=af: break
        x=trial; total_disp=float(np.linalg.norm(x-p)); accepted+=1
        # Refresh normal only if the local surface model remains well conditioned.
        if len(V)>=6:
            try:
                nfit,fit=_ias_surface_normal_at(V,x,args)
                if nfit is not None and np.all(np.isfinite(nfit)):
                    nfit=np.asarray(nfit,float); nfit/=max(float(np.linalg.norm(nfit)),1e-30)
                    if float(np.dot(nfit,n))<0.0: nfit=-nfit
                    n=nfit
            except Exception:
                pass
    root=best_x
    ev=eval_point(root)
    if ev is None:
        _ias_perf_bump(args,'edge_local_root_rejects',1); return None
    residual=abs(float(ev[0]))
    if not np.isfinite(residual) or residual>tol:
        _ias_perf_bump(args,'edge_local_root_rejects',1); return None
    displacement=float(np.linalg.norm(root-p))
    if displacement>float(getattr(args,'ias_new_vertex_displacement_factor',0.20))*edge:
        _ias_perf_bump(args,'edge_local_root_rejects',1); return None
    # Construct fresh local side probes for the final global basin-side certification.
    probe_delta=max(float(getattr(args,'ias_surface_probe_min',1e-3)),
                    min(float(getattr(args,'ias_fast_probe_fraction',0.25))*edge,0.25*edge))
    side_lo=root-probe_delta*n; side_hi=root+probe_delta*n
    _ias_perf_bump(args,'edge_local_root_accepts',1)
    return {
        'point':root,
        'split_point':np.asarray(centroid,float).copy(),
        'target_root':root.copy(),
        'side_lo':side_lo,'side_hi':side_hi,
        'displacement':displacement,'probe_delta':float(probe_delta),
        'surface_normal':np.asarray(n,float),'zero_flux_residual':float(residual),
        'certification_method':'edge_local_zero_flux_newton',
        'basin_pair_inherited':True,'edge_local_root_steps':int(accepted),
    }


def _certify_ias_candidate_from_triangle(field_obj, centroid, normal, pair, edge_length, nuclei, args,
                                         surface_vertices=None, side_lo=None, side_hi=None):
    """Strict IAS refinement candidate certification with a cheap local-root primary path.

    During geometric mesh refinement the edge midpoint is already topologically attached
    to an existing IAS triangle pair.  We therefore solve only the local zero-flux geometry
    here.  Basin ownership is deferred to the final global side certificate.  Expensive
    trajectory fallbacks are disabled by default so one bad edge can never stall an entire
    refinement level.
    """
    local=None
    if bool(getattr(args,'ias_edge_local_root_enabled',True)):
        try:
            local=_ias_edge_local_zero_flux_root(field_obj,centroid,normal,pair,edge_length,args,surface_vertices)
        except Exception as exc:
            local=None
            if bool(getattr(args,'ias_debug',True)):
                _ias_debug_emit(args,'edge-local-root-exception',candidate_pair=tuple(pair),error=f'{type(exc).__name__}: {exc}')
        if local is not None:
            return local
    # Legacy direct fast path remains available as a secondary geometric predictor.
    if bool(getattr(args,'ias_fast_path',True)) and side_lo is not None and side_hi is not None:
        try:
            fast=_ias_fast_candidate_zero_flux(field_obj,centroid,normal,pair,edge_length,nuclei,args,
                                               surface_vertices,side_lo,side_hi)
        except Exception as exc:
            fast=None
            if bool(getattr(args,'ias_debug',True)):
                _ias_debug_emit(args,'fast-path-exception',candidate_pair=tuple(pair),error=f'{type(exc).__name__}: {exc}')
        if fast is not None:
            return fast
    # Expensive trajectory fallback is opt-in for refinement.  This prevents a single
    # refinement level from degenerating into hundreds of independent gradient traces.
    if bool(getattr(args,'ias_candidate_rk2_fallback_after_local_root',False)) and side_lo is not None and side_hi is not None:
        try:
            rk2_fast=_ias_candidate_rk2_bisection_fallback(field_obj,centroid,normal,pair,edge_length,nuclei,args,surface_vertices,side_lo,side_hi)
        except Exception:
            rk2_fast=None
        if rk2_fast is not None:
            return rk2_fast
    if bool(getattr(args,'ias_candidate_expensive_fallback',False)):
        _ias_perf_bump(args,'fallback_attempts',1)
        robust=_certify_ias_candidate_from_triangle_robust(field_obj,centroid,normal,pair,edge_length,nuclei,args,surface_vertices)
        if robust is not None:
            robust=dict(robust); robust['certification_method']='rk45_bisection_fallback'; _ias_perf_bump(args,'fallback_accepts',1)
        return robust
    return None


def _certify_ias_candidate_from_triangle_robust(field_obj, centroid, normal, pair, edge_length, nuclei, args, surface_vertices=None):
    """Certify an IAS point by tracing gradient paths from both sides of the surface.

    Points at increasing distances along the normal are traced; the candidate is
    accepted when the two sides reach the two atoms of the surface's BCP pair.
    """
    p=np.asarray(centroid,float)
    if surface_vertices is not None:
        nfit,_=_ias_surface_normal_at(np.asarray(surface_vertices,float),p,args)
        if nfit is not None: normal=nfit
    n=np.asarray(normal,float); nn=float(np.linalg.norm(n))
    if not np.isfinite(nn) or nn<1e-12: return None
    n/=nn; la,lb=map(int,pair); max_delta=max(float(args.ias_surface_probe_min),float(args.ias_surface_probe_max_fraction)*max(float(edge_length),1e-6)); delta=max(float(args.ias_surface_probe_min),min(max_delta,0.25*max(float(edge_length),1e-6))); growth=max(1.2,float(args.ias_surface_probe_growth))
    for _ in range(12):
        if delta>max_delta*1.0000001: break
        for sign in (1.0,-1.0):
            dvec=sign*n; xm=p-delta*dvec; xp=p+delta*dvec
            try: lm,*_=trace_one_rk45(field_obj,xm,nuclei,args,attractor_radius=float(args.grid_trust_radius)); lp,*_=trace_one_rk45(field_obj,xp,nuclei,args,attractor_radius=float(args.grid_trust_radius))
            except Exception: continue
            if (lm,lp)==(la,lb):
                bp=boundary_bisect(field_obj,xm,xp,la,lb,nuclei,args)
            elif (lm,lp)==(lb,la):
                bp=boundary_bisect(field_obj,xp,xm,lb,la,nuclei,args)
            else: bp=None
            if bp is None: continue
            bp=np.asarray(bp,float); disp=float(np.linalg.norm(bp-p))
            if disp>float(args.ias_new_vertex_displacement_factor)*max(float(edge_length),1e-6): continue
            n2=n
            if surface_vertices is not None:
                nfit,_=_ias_surface_normal_at(np.asarray(surface_vertices,float),bp,args)
                if nfit is not None: n2=nfit
            bp_pol,pol_meta=_ias_flux_polish_point(field_obj,bp,n2,args,surface_vertices=surface_vertices,edge_length=edge_length)
            if np.linalg.norm(bp_pol-bp)>0.0:
                bp=np.asarray(bp_pol,float); disp=float(np.linalg.norm(bp-p)); nfit,_=_ias_surface_normal_at(np.asarray(surface_vertices,float),bp,args) if surface_vertices is not None else (None,None); n2=np.asarray(nfit,float) if nfit is not None else n2; n2/=max(np.linalg.norm(n2),1e-30)
            flux=_ias_zero_flux_residual(field_obj,bp,n2,args)
            if np.isfinite(flux) and flux>float(args.ias_new_vertex_flux_tol): continue
            return {'point':bp,'side_lo':xm if (lm,lp)==(la,lb) else xp,'side_hi':xp if (lm,lp)==(la,lb) else xm,'displacement':disp,'probe_delta':float(delta),'surface_normal':np.asarray(n2,float),'zero_flux_residual':None if not np.isfinite(flux) else float(flux),'flux_polish':pol_meta}
        delta=min(max_delta,delta*growth)
    return None


def _qtaim_worker_cp(payload):
    """Worker task: refine one CP seed by least squares on grad rho = 0 and classify it."""
    bi,seed=payload
    field=_QTAIM_WORKER_FIELD; nuclei=np.asarray(_QTAIM_WORKER_NUCLEI,float); args=_QTAIM_WORKER_ARGS
    lo=nuclei.min(axis=0)-2.5; hi=nuclei.max(axis=0)+2.5
    try:
        sol=least_squares(lambda x: field.point(x)[1],np.asarray(seed,float),
                          jac=lambda x: field.point(x)[2],bounds=(lo,hi),
                          xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=1500,x_scale="jac",loss="linear")
        x=np.asarray(sol.x,float); rho,g,h,lap=field.point(x)
        if (not np.all(np.isfinite(x)) or not np.isfinite(rho) or np.linalg.norm(g)>args.cp_grad_tol or rho<=args.rho_floor):
            return int(bi),{"ok":False,"error":"residual"}
        eig,vec=np.linalg.eigh(h); rank,sig,label=classify_hessian(eig,args.cp_eig_tol)
        if rank!=3: return int(bi),{"ok":False,"error":"degenerate"}
        guards=[]
        for ia in range(len(nuclei)):
            d=np.linalg.norm(nuclei-nuclei[ia][None,:],axis=1); d=d[d>1e-12]
            guards.append(max(float(args.cp_nuclear_guard_min), float(args.cp_nuclear_guard_fraction)*float(np.min(d)) if len(d) else float(args.cp_nuclear_guard_min)))
        ctype=_classify_cp_candidate(x,label,nuclei,guards,args.cp_duplicate_tol)
        if ctype=="NEAR_NUCLEAR_REJECT": return int(bi),{"ok":False,"error":"near_nuclear","position":x.tolist()}
        return int(bi),{"ok":True,"ctype":ctype,"position":x.tolist(),"rho":float(rho),"grad_norm":float(np.linalg.norm(g)),"lap":float(lap),"eigenvalues":eig.tolist(),"eigenvectors":vec.tolist()}
    except Exception as exc:
        return int(bi),{"ok":False,"error":type(exc).__name__}


def _qtaim_property_aom_component_block_gemm(Fa, wm, n2):
    """Exact S_A contraction exploiting the physical 4c component sparsity.

    F has four spinor-component rows. Rows 0/1 occupy only the upper n2 columns;
    rows 2/3 occupy only the lower n2 columns. Therefore

        S_A = sum_p w_p F_p^H F_p

    is exactly block diagonal and can be formed from two weighted GEMMs on the
    non-zero physical blocks. No approximation or threshold is introduced.
    """
    Fa=np.asarray(Fa,complex)
    wm=np.asarray(wm,float).reshape(-1)
    if Fa.ndim!=3 or Fa.shape[1]!=4 or Fa.shape[2]!=2*int(n2) or len(Fa)!=len(wm):
        raise ValueError(f"Invalid physical 4c basis for component-block GEMM: F={Fa.shape} w={wm.shape} n2={n2}")
    sw=np.sqrt(wm)
    L=np.concatenate((Fa[:,0,:n2],Fa[:,1,:n2]),axis=0)
    S=np.concatenate((Fa[:,2,n2:],Fa[:,3,n2:]),axis=0)
    sw2=np.concatenate((sw,sw),axis=0)
    LW=np.array(L,copy=True); LW*=sw2[:,None]
    SW=np.array(S,copy=True); SW*=sw2[:,None]
    ll=np.asarray(LW.conj().T @ LW,complex)
    ss=np.asarray(SW.conj().T @ SW,complex)
    out=np.zeros((2*int(n2),2*int(n2)),complex)
    out[:n2,:n2]=ll
    out[n2:,n2:]=ss
    return out


def _qtaim_property_block_core(field, mol, payload):
    """Pure QTAIM property-block kernel using an immutable PropertyPlan."""
    bi,pts,wts,labs,plan = payload
    if field is None:
        raise RuntimeError("QTAIM property-block core received field=None")
    pts=np.asarray(pts,float); wts=np.asarray(wts,float); labs=np.asarray(labs,np.int32)
    natm=int(plan.natm); n4=int(plan.n4); rho_threshold=float(plan.rho_threshold)
    # The production property kernel previously evaluated AO derivatives with non0tab
    # and then called basis_values() a second time without screening because S_A must
    # use the unscreened physical 4c basis. property_field_values() already returns that
    # same physical F from its deriv=3 pass. Reusing it exactly removes one full AO pass
    # per property block while preserving the unscreened AOM identity.
    if bool(getattr(plan, "fused_unscreened_basis", True)):
        non0tab=None
    else:
        non0tab = _qtaim_make_non0tab(mol, pts, argparse.Namespace(**{
            "qtaim_grid_ao_screening": getattr(plan, "ao_screening", False),
            "qtaim_grid_ao_screening_min_points": int(getattr(plan,"ao_screening_min_points",2048)),
            "qtaim_grid_ao_screening_min_nbas": int(getattr(plan,"ao_screening_min_nbas",16)),
            "qtaim_grid_ao_screening_cutoff": float(getattr(plan, "ao_screening_cutoff", 1e-15))
        })) if getattr(plan, "ao_screening", False) else None
    kinetic=None
    occupied_output=False
    if hasattr(field,"property_field_values"):
        try:
            occupied_output=bool(
                getattr(plan,"use_occupied_mo_kernel",False) and
                hasattr(field,"property_field_values_occupied") and
                plan.occupied_coefficients is not None
            )
            if occupied_output:
                result=field.property_field_values_occupied(
                    pts,plan.occupied_coefficients,rho_threshold,
                    return_kinetic=bool(getattr(plan,"compute_kinetic_diagnostic",True)),
                    return_occupied_spinors=True
                )
            else:
                result=field.property_field_values(
                    pts,rho_threshold,non0tab=non0tab,
                    return_kinetic=bool(getattr(plan,"compute_kinetic_diagnostic",True))
                )
        except TypeError:
            occupied_output=False
            result=field.property_field_values(
                pts,rho_threshold,non0tab=non0tab,
                return_kinetic=bool(getattr(plan,"compute_kinetic_diagnostic",True))
            )
        if len(result)==4:
            rho,lap,F,kinetic=result
        else:
            rho,lap,F=result
        if occupied_output:
            psi=np.asarray(F,complex)
            if psi.ndim!=3 or psi.shape[0]!=len(pts) or psi.shape[1]!=4:
                raise RuntimeError(f"Occupied spinor block shape invalid: psi={psi.shape} points={len(pts)}")
            nocc=int(psi.shape[2])
            F=None
        elif non0tab is not None:
            F=field.basis_values(pts)
    else:
        rho,_,_,lap=field.derivatives(pts)
        F=field.basis_values(pts)
    rho=np.asarray(rho,float).ravel()
    lap=np.asarray(lap,float).ravel()
    if occupied_output:
        if len(rho)!=len(pts) or len(lap)!=len(pts):
            raise RuntimeError(
                f"Property kernel output length mismatch: points={len(pts)} rho={len(rho)} lap={len(lap)}"
            )
    else:
        F=np.asarray(F,complex)
        if len(rho)!=len(pts) or len(lap)!=len(pts) or len(F)!=len(pts):
            raise RuntimeError(
                f"Property kernel output length mismatch: points={len(pts)} rho={len(rho)} lap={len(lap)} F={len(F)}"
            )
    N=np.zeros(natm,float); L=np.zeros(natm,float); D=np.zeros((natm,3),float)
    # Kgrad column 2 = volume-quadrature Laplacian over the inner beta-sphere
    # points of each atom (the term the beta-sphere Gauss-theorem correction replaces),
    # accumulated here from the Laplacian already evaluated, instead of re-evaluating
    # every inner point serially afterwards.  NaN when the plan carries no radii.
    Vcore=np.zeros(natm,float); Kgrad=np.zeros((natm,3),float); S=[]
    Kgrad[:,2]=np.nan
    valid=(labs>=0)&(labs<natm)
    if np.any(valid):
        lv=labs[valid]; wv=wts[valid]; rv=rho[valid]; lvv=lap[valid]; ptsv=pts[valid]
        if kinetic is not None:
            kin=np.asarray(kinetic,float)
            if kin.ndim==1:
                kin=np.column_stack([kin,np.full(len(kin),np.nan)])
            if kin.shape!=(len(pts),2):
                raise RuntimeError(f"Kinetic density block shape invalid: {kin.shape} points={len(pts)}")
            kin=kin[valid]
            Kgrad[:,0]=np.bincount(lv,weights=wv*kin[:,0],minlength=natm)
            Kgrad[:,1]=np.bincount(lv,weights=wv*kin[:,1],minlength=natm)
        else:
            Kgrad[:,:2]=np.nan
        _ibr=getattr(plan,"inner_beta_radii",None)
        if _ibr is not None:
            _bet=np.asarray(_ibr,float); _ac=np.asarray(plan.atom_coords,float)
            _inner=np.linalg.norm(ptsv-_ac[lv],axis=1)<_bet[lv]*(1.0-1e-12)
            Kgrad[:,2]=np.bincount(lv[_inner],weights=wv[_inner]*lvv[_inner],minlength=natm)
        Fv=None if occupied_output else F[valid]
        psiv=psi[valid] if occupied_output else None
        N[:]=np.bincount(lv,weights=wv*rv,minlength=natm)
        L[:]=np.bincount(lv,weights=wv*lvv,minlength=natm)
        if rho_threshold>0.0:
            Vcore[:]=np.bincount(lv,weights=wv*(rv>=rho_threshold),minlength=natm)
        atom_coords=np.asarray(plan.atom_coords,float)
        for A in range(natm):
            m=(lv==A)
            if not np.any(m):
                if occupied_output:
                    S.append(np.zeros((nocc,nocc),complex))
                else:
                    S.append(np.zeros((n4,n4),complex))
                continue
            wm=wv[m]; cm=ptsv[m]; rmw=rv[m]; R=atom_coords[A]
            D[A] = -np.asarray([
                np.dot(wm,(cm[:,k]-R[k])*rmw) for k in range(3)
            ], float)
            if occupied_output:
                # Exact compact occupied-space overlap Q_A = C_occ^dagger S_A C_occ.
                pa=psiv[m]
                QA=np.zeros((nocc,nocc),complex)
                for k in range(4):
                    X=pa[:,k,:]
                    QA += X.conj().T @ (wm[:,None]*X)
                S.append(0.5*(QA+QA.conj().T))
            else:
                Fa=Fv[m]
                if bool(getattr(plan,"use_aom_gemm",False)):
                    if bool(getattr(plan,"aom_component_block_gemm",True)):
                        SA=_qtaim_property_aom_component_block_gemm(Fa,wm,n4//2)
                    else:
                        ncomp=int(Fa.shape[1])
                        flat=np.asarray(Fa,complex).reshape(-1,n4)
                        FW=np.array(flat,copy=True)
                        FW *= np.sqrt(np.repeat(np.asarray(wm,float),ncomp))[:,None]
                        SA=np.asarray(FW.conj().T @ FW,complex)
                    if bool(getattr(plan,"aom_gemm_full_audit",False)):
                        legacy_S=np.einsum(
                            'p,pab,pac->bc', wm, Fa.conj(), Fa, optimize=True
                        ).astype(complex,copy=False)
                        diff=float(np.max(np.abs(SA-legacy_S),initial=0.0))
                        scale=max(1.0,float(np.max(np.abs(legacy_S),initial=0.0)))
                        tol=float(plan.aom_gemm_equivalence_atol)+float(plan.aom_gemm_equivalence_rtol)*scale
                        if not np.isfinite(diff) or diff>tol:
                            raise RuntimeError(f"Weighted-GEMM S_A full audit failed for atom {A}: diff={diff:.3e} tol={tol:.3e}")
                    S.append(SA)
                else:
                    S.append(np.einsum(
                        'p,pab,pac->bc', wm, Fa.conj(), Fa, optimize=True
                    ).astype(complex,copy=False))
    return int(bi),N,L,D,Vcore,Kgrad,S

def _qtaim_worker_property_block(payload):
    """Forked-process wrapper around the field-explicit property-block kernel with RSS telemetry."""
    t0=time.perf_counter()
    result=_qtaim_property_block_core(
        _QTAIM_WORKER_FIELD,
        _QTAIM_WORKER_FIELD.mol if _QTAIM_WORKER_FIELD is not None else None,
        payload
    )
    meta={"pid":int(os.getpid()),
          "wall_seconds":float(time.perf_counter()-t0),
          "peak_rss_mb":float(_worker_peak_rss_mb())}
    return (*result, meta)

def _memory_release_runtime(reason: str = "") -> Dict[str, float]:
    """Release Python/C heap aggressively and report system memory.

    This is deliberately conservative: it never discards scientifically
    relevant arrays; it only returns unreachable Python objects and glibc
    heap pages to the OS when possible.
    """
    try:
        # a full generation-2 collection over the multi-million-object IAS
        # mesh lists cost ~2.5 s per call (17 s per CH4 run).  Full collection only
        # under memory pressure; otherwise the young generations.
        if float(_qtaim_virtual_memory().percent) >= float(globals().get("_QTAIM_FULL_GC_PERCENT", 70.0)):
            for _memo_name in ("_QTAIM_RAY_BVH_MEMO","_IAS_MESH_FILE_MEMO",
                               "_QTAIM_RAY_BACKEND_MEMO","_QTAIM_RAY_BACKEND_MEMO_BYTES"):
                _memo=globals().get(_memo_name)
                if isinstance(_memo,dict):
                    _memo.clear()
            gc.collect()
        else:
            gc.collect(1)
    except Exception:
        pass
    # The allocator is not forcibly trimmed here: allocator trimming can serialize the
    # process and mask true residency problems. RSS is measured explicitly
    # by the stage memory controller instead.
    vm = _qtaim_virtual_memory()
    result = {"available_mb": float(vm.available / 2**20), "used_percent": float(vm.percent)}
    if reason and bool(globals().get("_QTAIM_RUNTIME_INTERNAL_DEBUG", False)):
        now=time.monotonic()
        global _QTAIM_MEMORY_LOG_STATE
        state=globals().setdefault("_QTAIM_MEMORY_LOG_STATE",{})
        prev=state.get(str(reason),(-1.0,-1.0))
        emit=(str(reason)!="ray_quadrature_rho-block-memory-pressure"
              or now-float(prev[0])>=2.0
              or abs(float(result["available_mb"])-float(prev[1]))>=64.0)
        if emit:
            log(
                f"QTAIM runtime memory release [{reason}]: "
                f"available={result['available_mb']:.0f}MB used={result['used_percent']:.1f}%",
                "RESOURCE",
            )
            state[str(reason)]=(now,float(result["available_mb"]))
    return result


def _qtaim_release_memory(reason: str = "") -> Dict[str, float]:
    """Stable internal memory-release interface used by trace/grid stages.

    This wrapper is intentionally kept separate from the implementation so that
    all QTAIM execution stages share one audited release hook.  Keeping the
    symbol explicit also prevents a refactor from reintroducing the exact
    undefined-name failure that previously surfaced only after the trace stage.
    """
    return _memory_release_runtime(reason)


def _qtaim_parent_rss_mb():
    """Return parent-process RSS in MiB without relying on virtual-memory accounting."""
    try:
        return float(psutil.Process(os.getpid()).memory_info().rss / 2**20)
    except Exception:
        return float("nan")


def _qtaim_process_pss_mb(pid=None):
    """Return current proportional set size (PSS) from Linux smaps_rollup.

    PSS is the appropriate per-process residency estimator under fork/CoW because
    shared pages are charged proportionally rather than counted in full for every worker.
    The kernel documents Pss/Pss_Anon/Pss_File/Pss_Shmem in smaps_rollup.
    """
    pid = int(os.getpid() if pid is None else pid)
    if not sys.platform.startswith("linux"):
        return float("nan")
    try:
        p=Path(f"/proc/{pid}/smaps_rollup")
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Pss:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float("nan")


def _qtaim_worker_residency_mb(pid=None):
    """Current worker residency using configured metric with RSS fallback."""
    metric=str(getattr(globals().get("_QTAIM_WORKER_ARGS",None),"qtaim_memory_residency_metric","pss")).lower()
    pss=_qtaim_process_pss_mb(pid)
    rss=float("nan")
    try:
        rss=float(psutil.Process(int(os.getpid() if pid is None else pid)).memory_info().rss)/2**20
    except Exception:
        pass
    if metric=="rss":
        return rss, "rss"
    if metric in {"pss","auto"} and np.isfinite(pss):
        return pss, "pss"
    return rss, "rss_fallback"


def _qtaim_update_worker_rss_telemetry(args, stage, reports):
    """Update the per-stage worker memory statistics (quantile and moving average)."""
    vals=[]
    for r in reports or []:
        if isinstance(r,dict):
            v=r.get("peak_rss_mb")
            try:
                v=float(v)
                if np.isfinite(v) and v>0: vals.append(v)
            except Exception:
                pass
    if not vals:
        return {"samples":0,"p90_mb":float("nan"),"ema_mb":float("nan"),"highwater_mb":float("nan")}
    q=float(getattr(args,"qtaim_worker_rss_quantile",0.90))
    q=float(np.clip(q,0.5,0.999))
    p90=float(np.quantile(np.asarray(vals,float),q,method="linear" if len(vals)>1 else "nearest"))
    alpha=float(np.clip(getattr(args,"qtaim_worker_rss_ema_alpha",0.35),0.05,1.0))
    stage_map=dict(getattr(args,"_qtaim_worker_rss_stage_ema",{}) or {})
    prev=float(stage_map.get(stage,float("nan")))
    ema=p90 if not np.isfinite(prev) else alpha*p90+(1.0-alpha)*prev
    high=float(ema)*float(getattr(args,"qtaim_worker_rss_highwater_factor",1.15))
    stage_map[stage]=float(ema)
    args._qtaim_worker_rss_stage_ema=stage_map
    args._qtaim_worker_rss_p90_by_stage=dict(getattr(args,"_qtaim_worker_rss_p90_by_stage",{}) or {})
    args._qtaim_worker_rss_p90_by_stage[stage]=float(p90)
    args._qtaim_worker_rss_highwater_by_stage=dict(getattr(args,"_qtaim_worker_rss_highwater_by_stage",{}) or {})
    args._qtaim_worker_rss_highwater_by_stage[stage]=float(high)
    return {"samples":len(vals),"p90_mb":p90,"ema_mb":float(ema),"highwater_mb":high}

def _qtaim_parent_gc_if_needed(args, level, reason=""):
    """Run a full garbage collection before memory-heavy levels; returns RSS telemetry."""
    try:
        threshold=int(getattr(args,"qtaim_parent_gc_before_level",9))
        if int(level) >= threshold:
            gc.collect()
            # Record RSS after collection; do not call malloc_trim.
            return {"level":int(level),"gc_collected":True,"parent_rss_mb":_qtaim_parent_rss_mb()}
    except Exception:
        pass
    return {"level":int(level),"gc_collected":False,"parent_rss_mb":_qtaim_parent_rss_mb()}

def _qtaim_memory_residency_model(args, requested_workers: int, stage: str = "generic") -> Dict[str, Any]:
    """Stage-local memory residency model.

    _qtaim_virtual_memory().available already accounts for the resident pages of
    the parent process. Therefore parent RSS is recorded for provenance but is
    NOT subtracted a second time. The only explicit reserve is the emergency
    reserve used to keep the machine out of swap/OOM territory.
    """
    vm = _qtaim_virtual_memory()
    avail_mb = float(vm.available / 2**20)
    total_mb = float(vm.total / 2**20)
    frac, configured_worker_mb = _qtaim_stage_profile(args, stage)

    parent_rss = _qtaim_parent_rss_mb()
    emergency_cfg = float(getattr(args, "qtaim_memory_guard_emergency_available_mb", 1536))
    emergency_frac = float(getattr(args, "qtaim_memory_guard_emergency_fraction", 0.10))
    emergency_min = float(getattr(args, "qtaim_memory_guard_emergency_min_mb", 768))
    emergency_max = float(getattr(args, "qtaim_memory_guard_emergency_max_mb", 1536))
    safety = max(1.05, float(getattr(args, "qtaim_memory_guard_worker_safety_factor", 1.25)))

    residency_metric=str(getattr(args,"qtaim_memory_residency_metric","pss")).lower()
    if residency_metric not in {"pss","rss","auto"}: residency_metric="pss"
    observed_by_stage = dict(getattr(args, "_qtaim_observed_worker_pss_by_stage", {}) or {}) if residency_metric in {"pss","auto"} else dict(getattr(args, "_qtaim_observed_worker_rss_by_stage", {}) or {})
    observed = float(observed_by_stage.get(stage, np.nan))
    telemetry_high_map = getattr(args, "_qtaim_worker_pss_highwater_by_stage", {}) if residency_metric in {"pss","auto"} else getattr(args, "_qtaim_worker_rss_highwater_by_stage", {})
    telemetry_ema_map = getattr(args, "_qtaim_worker_pss_stage_ema", {}) if residency_metric in {"pss","auto"} else getattr(args, "_qtaim_worker_rss_stage_ema", {})
    telemetry_high = float((telemetry_high_map or {}).get(stage, np.nan))
    telemetry_ema = float((telemetry_ema_map or {}).get(stage, np.nan))
    if np.isfinite(telemetry_high) and telemetry_high > 0:
        observed=max(observed if np.isfinite(observed) else 0.0,telemetry_high)
    elif np.isfinite(telemetry_ema) and telemetry_ema > 0:
        observed=max(observed if np.isfinite(observed) else 0.0,telemetry_ema)
    if not np.isfinite(observed) or observed <= 0.0:
        observed = float(getattr(args, "_qtaim_observed_worker_pss_mb" if residency_metric in {"pss","auto"} else "_qtaim_observed_worker_rss_mb", np.nan))
    if not np.isfinite(observed) or observed <= 0.0:
        # auto may fall back to RSS if PSS is unavailable.
        residency_metric="rss_fallback"
        observed=float(getattr(args,"_qtaim_observed_worker_rss_mb",np.nan))

    worker_base = configured_worker_mb
    if np.isfinite(observed):
        worker_base = max(worker_base, observed)
    worker_slot = max(64.0, worker_base * safety)

    parent_growth_factor = max(0.0, float(getattr(args, "qtaim_memory_guard_parent_growth_factor", 2.0)))
    # Parent RSS is diagnostic; only its *transient growth* is reserved.
    # This avoids double-counting psutil.available while still protecting against
    # observed parent-side allocations during high-memory stages.
    previous_parent = float(getattr(args, "_qtaim_parent_rss_prev_mb", np.nan))
    parent_growth = max(0.0, parent_rss - previous_parent) if np.isfinite(previous_parent) and np.isfinite(parent_rss) else 0.0
    args._qtaim_parent_rss_prev_mb = parent_rss
    emergency_dynamic = max(emergency_min, total_mb * emergency_frac, parent_growth_factor * parent_growth)
    emergency = min(emergency_max, max(emergency_cfg * 0.75, emergency_dynamic))

    requested = max(1, int(requested_workers))
    safe_available = max(0.0, avail_mb - emergency)

    if not bool(getattr(args, "qtaim_dynamic_memory_guard", True)):
        effective = requested
        mode = "GUARD_DISABLED"
    elif avail_mb <= emergency:
        effective = 1
        mode = "EMERGENCY_SERIAL"
    else:
        plausible = max(1, int(math.floor(safe_available / worker_slot)))
        target_effective = max(1, min(requested, plausible))
        previous_workers = int((getattr(args,"_qtaim_memory_last_workers_by_stage",{}) or {}).get(stage,1))
        hysteresis = min(0.50, max(0.0, float(getattr(args,"qtaim_memory_guard_worker_hysteresis",0.15))))
        if target_effective > previous_workers:
            # Increase only when the *post-reserve* headroom exceeds the next
            # worker demand by a hysteresis margin. Decreases are immediate.
            can_grow = safe_available >= (target_effective * worker_slot * (1.0 + hysteresis))
            effective = target_effective if can_grow else min(previous_workers, target_effective)
        else:
            effective = target_effective
        mode = "MEMORY_THROTTLED" if effective < requested else "TARGET"

    try:
        swap_ratio = float(psutil.swap_memory().percent) / 100.0
    except Exception:
        swap_ratio = 0.0
    if swap_ratio >= float(getattr(args, "qtaim_swap_guard_fraction", 0.50)) and effective > 1:
        effective = max(1, effective // 2)
        mode = "SWAP_THROTTLED"

    history=dict(getattr(args,"_qtaim_memory_last_workers_by_stage",{}) or {})
    history[stage]=int(effective)
    args._qtaim_memory_last_workers_by_stage=history

    result = {
        "stage": str(stage),
        "requested_workers": int(requested),
        "effective_workers": int(effective),
        "available_mb": float(avail_mb),
        "total_mb": float(total_mb),
        "parent_rss_mb": float(parent_rss) if np.isfinite(parent_rss) else None,
        "parent_rss_is_diagnostic_only": True,
        "emergency_reserve_mb": float(emergency),
        "parent_reserve_mb": float(emergency),  # legacy diagnostic alias; not a separate reservation
        "configured_worker_mb": float(configured_worker_mb),
        "observed_worker_rss_mb": float(observed) if (residency_metric.startswith("rss") and np.isfinite(observed)) else None,
        "observed_worker_pss_mb": float(observed) if (residency_metric.startswith("pss") and np.isfinite(observed)) else None,
        "residency_metric": str(residency_metric),
        "worker_slot_mb": float(worker_slot),
        "safety_factor": float(safety),
        "safe_available_mb": float(safe_available),
        "mode": str(mode),
        "cpu_fraction": float(frac),
        "swap_ratio": float(swap_ratio),
    }
    args._qtaim_memory_residency_by_stage = dict(getattr(args, "_qtaim_memory_residency_by_stage", {}) or {})
    args._qtaim_memory_residency_by_stage[str(stage)] = result
    return result


def _qtaim_stage_profile(args, stage: str):
    """(CPU fraction, memory per worker in MB) used to size the pool of a stage."""
    # Backwards-compatible public wrapper for code that expects the old interface.
    frac = float(getattr(args, "qtaim_cpu_fraction", 0.80))
    worker_mb = max(64.0, float(getattr(args, "qtaim_memory_per_worker_mb", 512)))
    stage_overrides = {
        "ias-final-basin": (frac, float(getattr(args, "qtaim_ias_final_certificate_worker_mb", 192))),
        "ias-certification": (frac, float(getattr(args, "qtaim_ias_candidate_certificate_worker_mb", 256))),
        "grid-derivatives": (float(getattr(args, "qtaim_grid_gradient_cpu_fraction", frac)),
                             float(getattr(args, "qtaim_grid_gradient_worker_mb", 160))),
        "cp-search": (frac, min(worker_mb, 384.0)),
        "property-field": (frac, float(getattr(args, "qtaim_property_worker_mb", 256))),
        "field-scalar": (frac, max(64.0, 2.0*float(getattr(args, "qtaim_scalar_block_workspace_mb", 32.0)))),
        "problem-atom-recovery": (frac, max(64.0, float(getattr(args, "qtaim_memory_per_worker_mb", 512)))),
        "ias-ray-fallback": (frac, max(64.0, float(getattr(args, "qtaim_memory_per_worker_mb", 512)))),
        "ias-path-regeneration": (frac, float(getattr(args, "qtaim_ias_candidate_certificate_worker_mb", 256))),
    }
    if stage in stage_overrides:
        frac, worker_mb = stage_overrides[stage]
    return frac, worker_mb


def _qtaim_auto_workers(args, blocks, stage: str = "generic"):
    """Number of workers for a stage from CPU slots, memory budget and task count."""
    usable = _qtaim_usable_qtaim_cpu_slots(args)
    frac, worker_mb = _qtaim_stage_profile(args, stage)
    if stage in {"property-field", "field-scalar"}:
        # Dense PySCF field evaluation is dominated by memory bandwidth/cache
        # behavior. Keep the default worker target within the physical-core
        # envelope instead of launching one Python worker per logical CPU.
        physical = max(1, int(psutil.cpu_count(logical=False) or usable))
        physical_target = max(1, int(math.ceil(min(frac, 0.80) * physical)))
        target = min(usable, physical_target)
    else:
        target = max(1, int(math.ceil(frac * usable)))
    cap = int(getattr(args, "qtaim_max_workers", 0)) or usable
    req = int(getattr(args, "qtaim_workers", 0)) or target
    requested = max(1, min(req, cap, max(1, int(blocks))))
    guard = _qtaim_memory_residency_model(args, requested, stage)
    workers = max(1, min(int(guard["effective_workers"]), max(1, int(blocks))))
    level = int(getattr(args, "_qtaim_current_grid_level", getattr(args, "grid_level", 6)))
    key = (stage, workers, level, round(guard["available_mb"] / 256), guard["mode"])
    last = getattr(args, "_qtaim_last_worker_report", None)
    if key != last:
        log(
            f"QTAIM resource policy [{stage}] cpu_target={100*frac:.0f}% "
            f"target_workers={target} level={level} available={guard['available_mb']:.0f}MB "
            f"parent_rss={guard['parent_rss_mb'] if guard['parent_rss_mb'] is not None else float('nan'):.0f}MB "
            f"emergency_reserve={guard['emergency_reserve_mb']:.0f}MB worker_slot={guard['worker_slot_mb']:.0f}MB "
            f"effective_workers={workers} mode={guard['mode']}",
            "RESOURCE"
        )
        args._qtaim_last_worker_report = key
    return workers


def _qtaim_block_size_runtime(args, default: Optional[int] = None) -> int:
    """Reduce block size under memory pressure to cap peak array size."""
    base=max(128,int(default if default is not None else args.qtaim_block_size))
    if not getattr(args, "qtaim_dynamic_memory_guard", True):
        return base
    avail_mb=float(_qtaim_virtual_memory().available/2**20)
    if avail_mb < float(args.qtaim_memory_guard_emergency_available_mb):
        return max(256, min(base, 512))
    if avail_mb < float(args.qtaim_memory_guard_min_available_mb):
        return max(256, min(base, 1024))
    return base

def _qtaim_dynamic_trace_block_size(args, npoints: int, workers: int) -> int:
    """Select trace blocks by estimated RK work, with a conservative large-AO cap.

    The previous point-count-only policy allowed a 1024-point LiH block to contain
    trajectories with >1500 RK steps, producing ~300 s watchdog timeouts and poor
    load balance.  This policy keeps the same RK2 mathematics but partitions the
    work into smaller, checkpointable tasks.
    """
    n=max(0,int(npoints)); w=max(1,int(workers))
    if n==0:
        return max(128,int(getattr(args,"grid_block_size",512)))
    configured=max(128,int(getattr(args,"grid_block_size",512)))
    min_points=min(n,max(32,int(getattr(args,"qtaim_trace_min_block_points",128))))
    step_budget=max(10000,int(getattr(args,"qtaim_trace_step_budget_per_block",180000)))
    cm=dict(getattr(args,"_qtaim_trace_cost_model",{}) or {})
    mean_steps=float(cm.get("mean_steps_per_point",0.0) or 0.0)
    p95_steps=float(cm.get("p95_steps",0.0) or 0.0)
    max_steps=float(cm.get("max_steps",0.0) or 0.0)
    char_steps=max(p95_steps,0.5*max_steps,mean_steps,1.0)
    # Prefer an explicit system-size hint propagated by the caller.
    nao_nr=int(getattr(args,"_qtaim_trace_nao_nr",0) or 0)
    large_system=nao_nr>=int(getattr(args,"qtaim_trace_large_system_ao",32))
    if cm:
        desired=max(1,int(step_budget/char_steps))
    else:
        target_tasks=max(w*4,w*max(2,int(getattr(args,"qtaim_parallel_min_tasks_per_worker",2))))
        desired=int(math.ceil(n/max(1,target_tasks)))
    if large_system:
        # Hard cap large-AO trace chunks.  The cost of a trajectory is highly
        # heterogeneous; many small checkpointable blocks give substantially
        # better load balancing than a nominal 1024-point chunk.
        hard_cap=int(getattr(args, "qtaim_trace_large_system_max_block_points", 256))
        desired=min(desired,max(min_points,min(configured//2,hard_cap)))
    if nao_nr>=int(getattr(args, "qtaim_trace_very_large_system_ao",64)):
        desired=min(desired, max(min_points, int(getattr(args, "qtaim_trace_large_system_max_block_points",256)//2)))
    # Respect the memory guard.
    avail_mb=float(_qtaim_virtual_memory().available/2**20)
    emergency=float(getattr(args,"qtaim_memory_guard_emergency_available_mb",1536))
    low=float(getattr(args,"qtaim_memory_guard_min_available_mb",2048))
    if bool(getattr(args,"qtaim_dynamic_memory_guard",True)):
        upper=min(configured,256) if avail_mb<=emergency else configured if avail_mb<=low else max(configured,2*configured)
    else:
        upper=max(configured,2*configured)
    block=max(min_points,min(desired,upper,n))
    if n>=4*w*min_points:
        block=min(block,max(min_points,int(math.ceil(n/max(4*w,1)))))
    return int(max(1,min(block,n)))


def _qtaim_trajectory_forensic_enqueue(args, event):
    """Queue bounded forensic telemetry; never perform disk I/O in an ODE loop."""
    try:
        q=getattr(args,"_qtaim_trajectory_forensic_queue",None)
        if q is None:
            return False
        q.put_nowait(dict(event))
        return True
    except Exception:
        return False

def _trace_grid_block_adaptive_heun(field, points, nuclei, args):
    """Adaptive explicit Heun/Euler ascent with embedded local error control.

    The flow is dx/ds = grad(rho)/|grad(rho)|. This is not a Hamiltonian flow, so
    symplectic integrators are not appropriate. Heun/Euler provides a cheap second-
    order accepted step plus first-order defect for adaptive step control.
    """
    x=np.asarray(points,float).copy(); n=len(x)
    labels=np.full(n,-1,np.int32); active=np.ones(n,bool)
    steps=np.zeros(n,np.int32); arclen=np.zeros(n,float)
    h=np.full(n,max(float(getattr(args,"qtaim_trace_min_step",1e-3)),float(getattr(args,"qtaim_trace_initial_step",0.20))),float)
    hmax=float(getattr(args,"qtaim_trace_max_step",0.40)); hmin=float(getattr(args,"qtaim_trace_min_step",1e-3))
    atol=float(getattr(args,"qtaim_trace_atol",2e-6)); rtol=float(getattr(args,"qtaim_trace_rtol",2e-5))
    safety=float(np.clip(getattr(args,"qtaim_trace_step_safety",0.90),0.1,0.99))
    grow=float(max(1.05,getattr(args,"qtaim_trace_step_grow_max",1.8)))
    shrink=float(np.clip(getattr(args,"qtaim_trace_step_shrink_min",0.20),0.05,0.8))
    max_rejects=int(max(1,getattr(args,"qtaim_trace_max_rejects",8)))
    reject_count=np.zeros(n,np.uint8)
    reverse_count=np.zeros(n,np.uint8); prev_dir=np.zeros((n,3)); have_prev=np.zeros(n,bool)
    stagnation=np.zeros(n,np.uint16); best_d=np.full(n,np.inf)
    cp_trigger=float(getattr(args,"qtaim_trace_cp_gradient_trigger",1e-7)); trust=float(getattr(args,"grid_trust_radius",0.23)); max_arc=float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0))
    # capture at the attractors (NACPs), each sphere within its safe radius
    cap_pos=_qtaim_endpoint_positions(np.asarray(nuclei,float),args,strict=False)
    trust_vec=_qtaim_endpoint_capture_radii(cap_pos,trust,args)
    rb_lim=max(2,int(getattr(args,"qtaim_trace_stagnation_reverse_steps",4))); rb_dot=float(getattr(args,"qtaim_trace_stagnation_dot",-0.75)); stag_win=int(getattr(args,"qtaim_trace_stagnation_window",64)); stag_tol=float(getattr(args,"qtaim_trace_stagnation_distance_tol",1e-6))
    hbq=globals().get("_QTAIM_WORKER_HEARTBEAT_QUEUE",None); hb_block=globals().get("_QTAIM_WORKER_BLOCK_ID",None); hb_last=time.perf_counter()
    hb_steps=max(1,int(getattr(args,"qtaim_trace_heartbeat_steps",25))); hb_secs=max(0.2,float(getattr(args,"qtaim_trace_heartbeat_seconds",1.0)))
    rejected_total=0; accepted_total=0; min_h_seen=hmax; max_h_seen=hmin
    seed_capture_info=[None]*n; seed_capture_count=0
    # Per-point termination provenance. Scientific recovery decisions must distinguish
    # a true basin arrival from gradient failure, oscillation, step rejection, or budget exit.
    # Codes are integer for low overhead; they are mapped to names in the returned metadata.
    term_code=np.zeros(n,dtype=np.int8)  # 0 ACTIVE
    TERM_NAMES={0:"ACTIVE",1:"NUCLEAR",2:"SEED_CAPTURE",3:"FIELD_NONFINITE",4:"LOW_GRADIENT_CONTINUATION",5:"OSCILLATION",6:"STEP_REJECT_LIMIT",7:"MAX_ARCLENGTH",8:"STAGNATION",9:"MAX_STEPS"}
    for outer in range(int(args.grid_max_steps)):
        if not np.any(active): break
        ia=np.flatnonzero(active); xa=x[ia]
        dmat=xa[:,None,:]-cap_pos[None,:,:]; dists=np.linalg.norm(dmat,axis=2); nearest=np.argmin(dists,axis=1); dmin=dists[np.arange(len(ia)),nearest]
        done=dmin<=trust_vec[nearest]
        if np.any(done):
            labels[ia[done]]=nearest[done].astype(np.int32); term_code[ia[done]]=1; active[ia[done]]=False
        ia=np.flatnonzero(active)
        if len(ia)==0: break
        xa=x[ia]
        try:
            rho1,g1=field.gradient_values(xa); rho1=np.asarray(rho1,float).ravel(); g1=np.asarray(g1,float)
        except Exception:
            reject_count[ia]=np.minimum(255,reject_count[ia]+1); bad=reject_count[ia]>=max_rejects; labels[ia[bad]]=-1; term_code[ia[bad]]=3; active[ia[bad]]=False; continue
        gn1=np.linalg.norm(g1,axis=1); bad=(~np.isfinite(gn1))|(gn1<=0); near=(~bad)&(gn1<=cp_trigger)
        if len(ia) and bool(getattr(args,"qtaim_trace_seed_capture",True)) and (outer % max(1,int(getattr(args,"qtaim_trace_seed_capture_check_every",2)))==0):
            caps=_qtaim_seed_capture_batch(xa,rho1,g1,arclen[ia],args)
            hit=np.array([c is not None for c in caps],dtype=bool)
            if np.any(hit):
                hit_local=np.flatnonzero(hit); hidx=ia[hit_local]
                for loc,gi in zip(hit_local,hidx):
                    cap=caps[int(loc)]; labels[int(gi)]=int(cap["label"]); seed_capture_info[int(gi)]=cap; term_code[int(gi)]=2
                seed_capture_count += int(len(hit_local)); active[hidx]=False
                keep_cap=~hit
                ia=ia[keep_cap]; xa=xa[keep_cap]; rho1=rho1[keep_cap]; g1=g1[keep_cap]; gn1=gn1[keep_cap]; bad=bad[keep_cap]; near=near[keep_cap]
        if len(ia)==0: continue
        if np.any(bad): labels[ia[bad]]=-1; term_code[ia[bad]]=3; active[ia[bad]]=False
        # low-gradient points remain active; regularize the direction and
        # require rho ascent on the trial point before accepting a step.
        keep=(~bad); ia=ia[keep]; xa=xa[keep]; rho1=rho1[keep]; g1=g1[keep]; gn1=gn1[keep]
        if len(ia)==0: continue
        low=gn1<=cp_trigger
        k1=np.zeros_like(g1)
        if np.any(~low): k1[~low]=g1[~low]/gn1[~low,None]
        if np.any(low):
            epsg=max(1e-16,float(getattr(args,"qtaim_trace_low_gradient_reg_floor",1e-10)))
            raw=g1[low]/np.maximum(gn1[low,None],1e-30)
            if bool(getattr(args,"qtaim_trace_low_gradient_direction_memory",True)):
                prev=prev_dir[ia[low]]; alpha=gn1[low]/np.maximum(gn1[low]+epsg,1e-30)
                vv=alpha[:,None]*raw+(1.0-alpha)[:,None]*prev; nv=np.linalg.norm(vv,axis=1)
                badv=~np.isfinite(nv)|(nv<=1e-30)
                if np.any(badv): vv[badv]=raw[badv]; nv[badv]=np.linalg.norm(vv[badv],axis=1)
                k1[low]=vv/np.maximum(nv[:,None],1e-30)
            else: k1[low]=raw
        for j,gi in enumerate(ia):
            gi=int(gi)
            if have_prev[gi]:
                dot=float(np.dot(prev_dir[gi],k1[j])); reverse_count[gi]=min(255,reverse_count[gi]+1) if dot<=rb_dot else 0
            prev_dir[gi]=k1[j]; have_prev[gi]=True
        oscill=reverse_count[ia]>=rb_lim
        if np.any(oscill): labels[ia[oscill]]=-1; term_code[ia[oscill]]=5; active[ia[oscill]]=False
        keep=~oscill; ia=ia[keep]; xa=xa[keep]; k1=k1[keep]
        if len(ia)==0: continue
        euler=xa+h[ia,None]*k1
        try:
            rho2,g2=field.gradient_values(euler); rho2=np.asarray(rho2,float).ravel(); g2=np.asarray(g2,float)
        except Exception:
            rho2=np.full(len(euler),np.nan); g2=np.full_like(euler,np.nan)
        gn2=np.linalg.norm(g2,axis=1); ok=np.isfinite(gn2)&(gn2>0)
        rho_tol=max(0.0,float(getattr(args,"qtaim_trace_low_gradient_rho_progress_tol",1e-14)))
        ok &= ((~low) | (np.isfinite(rho2)&(rho2>rho1+rho_tol)))
        k2=np.zeros_like(g2); k2[ok]=g2[ok]/gn2[ok,None]
        heun=xa+0.5*h[ia,None]*(k1+k2)
        defect=np.linalg.norm(heun-euler,axis=1)
        scale=atol+rtol*np.maximum(1.0,np.linalg.norm(heun-xa,axis=1))
        err=np.where(ok,defect/np.maximum(scale,1e-30),np.inf)
        accept=ok&(err<=1.0)
        force=(h[ia]<=hmin*1.000001)&ok
        accept|=force
        reject=~accept
        if np.any(reject):
            rix=ia[reject]; old=h[rix]; factor=np.where(np.isfinite(err[reject]),np.clip(safety*np.maximum(err[reject],1e-16)**(-0.5),shrink,0.95),shrink); h[rix]=np.maximum(hmin,old*factor); reject_count[rix]=np.minimum(255,reject_count[rix]+1); rejected_total += int(np.count_nonzero(reject))
            failr=reject_count[rix]>=max_rejects
            if np.any(failr): labels[rix[failr]]=-1; term_code[rix[failr]]=6; active[rix[failr]]=False
        if np.any(accept):
            aix=ia[accept]; xn=heun[accept]; hh=h[aix]; x[aix]=xn; arclen[aix]+=hh; steps[aix]+=1; reject_count[aix]=0; accepted_total += int(np.count_nonzero(accept))
            for j,gi in enumerate(aix):
                gi=int(gi); d=float(np.linalg.norm(xn[j]-nuclei[nearest[keep][accept][j]])) if False else float(np.min(np.linalg.norm(xn[j][None,:]-nuclei,axis=1)))
                if d < best_d[gi]-stag_tol: stagnation[gi]=0; best_d[gi]=d
                else: stagnation[gi]=min(65535,stagnation[gi]+1)
            ee=np.maximum(err[accept],1e-12); fac=np.clip(safety*ee**(-0.5),1.0,grow); h[aix]=np.minimum(hmax, np.maximum(hmin, hh*fac)); min_h_seen=min(min_h_seen,float(np.min(hh))); max_h_seen=max(max_h_seen,float(np.max(hh)))
            over=np.maximum(arclen[aix],0.0)>=max_arc
            if np.any(over): labels[aix[over]]=-1; term_code[aix[over]]=7; active[aix[over]]=False
            stagn=stagnation[aix]>=stag_win
            if np.any(stagn): labels[aix[stagn]]=-1; term_code[aix[stagn]]=8; active[aix[stagn]]=False
        now=time.perf_counter()
        if (outer % 50) == 0 and np.any(active):
            try:
                _ai=np.flatnonzero(active)
                _lanes=[]
                for _j in _ai[:min(32,len(_ai))]:
                    _lanes.append({
                        "iteration":int(outer),
                        "lane":int(_j),
                        "x":np.asarray(x[_j],float).tolist(),
                        "step_size":float(h[_j]),
                        "rejects":int(reject_count[_j]),
                    })
                _qtaim_trajectory_forensic_enqueue(args,{
                    "event":"trajectory_snapshot",
                    "pid":int(os.getpid()),
                    "block_id":int(hb_block) if hb_block is not None else None,
                    "integrator":"adaptive_heun",
                    "active_total":int(len(_ai)),
                    "lanes":_lanes,
                    "timestamp":float(now),
                })
            except Exception:
                pass
        if hbq is not None and hb_block is not None and ((outer%hb_steps)==0 or now-hb_last>=hb_secs):
            try:
                hbq.put_nowait({"event":"heartbeat","pid":int(os.getpid()),"block_id":int(hb_block),"step":int(np.max(steps,initial=0)),"active":int(np.count_nonzero(active)),"timestamp":float(now),"rss_mb":float(_worker_peak_rss_mb()),"pss_mb":float(_qtaim_process_pss_mb()),"integrator":"adaptive_heun"})
            except Exception: pass
            hb_last=now
    if np.any(active):
        labels[active]=-1; term_code[active]=9
    eff,_=_qtaim_stage_profile(args,"grid-derivatives")
    status_by_point=[TERM_NAMES.get(int(c),"UNKNOWN") for c in term_code]
    status_counts={}
    for st_name in status_by_point: status_counts[st_name]=status_counts.get(st_name,0)+1
    meta={"integrator":"adaptive_heun","resolved":int(np.count_nonzero(labels>=0)),"critical_candidates":int(np.count_nonzero(labels==-2)),"unresolved":int(np.count_nonzero(labels==-1)),"max_steps":int(np.max(steps,initial=0)),"mean_steps":float(np.mean(steps)) if len(steps) else 0.0,"mean_arclength":float(np.mean(arclen)) if len(arclen) else 0.0,"effective_cpu_fraction":float(eff),"accepted_steps":int(accepted_total),"rejected_steps":int(rejected_total),"min_step_seen":float(min_h_seen),"max_step_seen":float(max_h_seen),"atol":atol,"rtol":rtol,"seed_captures":int(seed_capture_count),"seed_capture_info":seed_capture_info,"status_by_point":status_by_point,"status_counts":status_counts}
    return labels,steps,arclen,meta


def _trace_grid_block_silvi_rk2(field, points, nuclei, args):
    """Vectorized off-grid steepest-ascent recovery following the published Silvi strategy.

    The path moves freely off the original grid with a normalized RK2 step. Density
    decrease triggers a 25% step reduction and retry, as in Rodriguez et al.
    Once the path has travelled Dcomp, nearby already-assigned grid points are used
    as a capture certificate; only true boundary cases continue toward the attractor.
    """
    x=np.asarray(points,float).copy(); x_start=x.copy(); n=len(x); labels=np.full(n,-1,np.int32)
    active=np.ones(n,bool); steps=np.zeros(n,np.int32); arclen=np.zeros(n,float)
    h0=min(float(getattr(args,"grid_rk_step",0.10)),0.10); hmin=max(float(getattr(args,"basin_hmin",1e-5)),1e-5); hmax=min(max(h0,float(getattr(args,"basin_hmax",0.15))),0.20)
    h=np.full(n,h0,float); trust=float(getattr(args,"grid_trust_radius",0.23)); max_steps=min(int(getattr(args,"grid_max_steps",4000)),max(100,int(getattr(args,"basin_max_steps",8000))))
    cap_pos=_qtaim_endpoint_positions(np.asarray(nuclei,float),args,strict=False)
    trust_vec=_qtaim_endpoint_capture_radii(cap_pos,trust,args)
    max_arc=float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0)); dcomp=max(0.0,float(getattr(args,"qtaim_graph_rescue_dcomp_bohr",0.40)))
    rho_eps=float(getattr(args,"qtaim_graph_rescue_density_eps",1e-14)); capture_radius=max(float(getattr(args,"qtaim_trace_seed_capture_radius",0.45)),1e-3); k=max(2,int(getattr(args,"qtaim_trace_seed_capture_k",8)))
    seed_tree=getattr(args,"_qtaim_seed_tree",None); seed_coords=getattr(args,"_qtaim_seed_coords",None); seed_labels=getattr(args,"_qtaim_seed_labels",None); seed_rho=getattr(args,"_qtaim_seed_rho",None)
    rejected=np.zeros(n,np.uint8); accepted_total=0; rejected_total=0; capture_total=0; status_code=np.zeros(n,np.int8)
    # Dcomp is a travel-distance threshold. Capture is re-tested on later trajectory
    # positions until success/termination; a failed test is not cached as a failure.
    capture_attempts=np.zeros(n,dtype=np.uint32)
    low_steps=np.zeros(n,np.uint16)
    stagnation=np.zeros(n,np.uint16)
    best_d=np.full(n,np.inf,float)
    fallback_indices=[]
    hbq=globals().get("_QTAIM_WORKER_HEARTBEAT_QUEUE",None)
    hb_block=globals().get("_QTAIM_WORKER_BLOCK_ID",None)
    hb_steps=max(1,int(getattr(args,"qtaim_trace_heartbeat_steps",25)))
    hb_secs=max(0.2,float(getattr(args,"qtaim_trace_heartbeat_seconds",1.0)))
    hb_last=time.perf_counter()
    low_thr=max(0.0,float(getattr(args,"qtaim_trace_low_gradient_continue",1e-7)))
    low_max=max(1,int(getattr(args,"qtaim_trace_low_gradient_max_steps",256)))
    stag_win=max(4,int(getattr(args,"qtaim_trace_stagnation_window",64)))
    stag_tol=max(1e-12,float(getattr(args,"qtaim_trace_stagnation_distance_tol",1e-6)))
    fallback_enabled=bool(getattr(args,"qtaim_trace_silvi_pathological_fallback",True))
    capture_every=max(1,int(getattr(args,"qtaim_trace_seed_capture_check_every",1)))
    for outer in range(max_steps):
        now_hb=time.perf_counter()
        if hbq is not None and hb_block is not None and ((outer % hb_steps)==0 or (now_hb-hb_last)>=hb_secs):
            try:
                hbq.put_nowait({
                    "event":"heartbeat","pid":int(os.getpid()),"block_id":int(hb_block),
                    "step":int(outer),"active":int(np.count_nonzero(active)),
                    "capture_total":int(capture_total),
                    "accepted_steps":int(accepted_total),
                    "rejected_steps":int(rejected_total),
                    "timestamp":float(now_hb),
                    "rss_mb":float(_worker_peak_rss_mb()),
                })
            except Exception:
                pass
            hb_last=now_hb
        if not np.any(active): break
        ia=np.flatnonzero(active); xa=x[ia]
        dmat=xa[:,None,:]-cap_pos[None,:,:]; _dd=np.linalg.norm(dmat,axis=2); _nn=np.argmin(_dd,axis=1)
        dmin=_dd[np.arange(len(ia)),_nn]; near=dmin<=trust_vec[_nn]
        if np.any(near): labels[ia[near]]=_nn[near].astype(np.int32); active[ia[near]]=False; status_code[ia[near]]=1
        ia=np.flatnonzero(active)
        if not len(ia): break
        xa=x[ia]
        try:
            rho1,g1=field.gradient_values(xa); rho1=np.asarray(rho1,float).ravel(); g1=np.asarray(g1,float)
        except Exception:
            status_code[ia]=3; active[ia]=False; continue
        gn1=np.linalg.norm(g1,axis=1); bad=(~np.isfinite(rho1))|(~np.isfinite(gn1))|(gn1<=1e-14)
        if np.any(bad):
            bad_idx=ia[bad]
            status_code[bad_idx]=4; active[bad_idx]=False
            if fallback_enabled:
                fallback_indices.extend(int(x) for x in bad_idx)
        keep=~bad; ia=ia[keep]; xa=xa[keep]; rho1=rho1[keep]; g1=g1[keep]; gn1=gn1[keep]
        if not len(ia): continue
        k1=g1/np.maximum(gn1[:,None],1e-30)
        # Near a non-nuclear CP/separatrix, normalized gradient ascent can advance
        # indefinitely because the physical direction becomes poorly conditioned.
        # Reuse the same evidence-based low-gradient/stagnation criteria already used
        # by the reference RK45/Heun path, but keep the trigger cheap and vectorized.
        low_mask=gn1<=low_thr
        low_steps[ia[low_mask]]=np.minimum(65535,low_steps[ia[low_mask]]+1)
        low_steps[ia[~low_mask]]=0
        dcur=np.linalg.norm(xa[:,None,:]-np.asarray(nuclei,float)[None,:,:],axis=2).min(axis=1)
        for _j,_gi in enumerate(ia):
            _gi=int(_gi)
            if dcur[_j] < best_d[_gi]-stag_tol:
                best_d[_gi]=dcur[_j]; stagnation[_gi]=0
            else:
                stagnation[_gi]=min(65535,stagnation[_gi]+1)
        pathological=(low_steps[ia]>low_max)|(stagnation[ia]>=stag_win)
        if np.any(pathological):
            pidx=ia[pathological]
            status_code[pidx]=8
            active[pidx]=False
            if fallback_enabled:
                fallback_indices.extend(int(x) for x in pidx)
            ia=ia[~pathological]
            xa=xa[~pathological]
            rho1=rho1[~pathological]
            g1=g1[~pathological]
            gn1=gn1[~pathological]
        if not len(ia):
            continue
        k1=g1/np.maximum(gn1[:,None],1e-30)
        hh=h[ia].copy(); accepted_mask=np.zeros(len(ia),bool); xnew=xa.copy(); rho_new=rho1.copy()
        for _ in range(8):
            xm=xa+0.5*hh[:,None]*k1
            try:
                rm,gm=field.gradient_values(xm); rm=np.asarray(rm,float).ravel(); gm=np.asarray(gm,float)
            except Exception:
                rm=np.full(len(xm),np.nan); gm=np.full_like(xm,np.nan)
            gnm=np.linalg.norm(gm,axis=1); good=np.isfinite(rm)&np.isfinite(gnm)&(gnm>1e-14)
            k2=np.zeros_like(gm); k2[good]=gm[good]/gnm[good,None]
            xt=xa+hh[:,None]*k2
            try:
                rt=field.scalar_value(xt); rt=np.asarray(rt,float).ravel()
            except Exception:
                rt=np.full(len(xt),np.nan)
            good &= np.isfinite(rt)&(rt>rho1+rho_eps)
            if np.any(good):
                xnew[good]=xt[good]; rho_new[good]=rt[good]; accepted_mask[good]=True
            badtry=~good
            if not np.any(badtry): break
            hh[badtry]*=0.75; rejected_total+=int(np.count_nonzero(badtry))
            if np.all(hh<=hmin*(1.000001)): break
        if np.any(accepted_mask):
            aix=ia[accepted_mask]; dx=np.asarray(xnew[accepted_mask])-x[aix]; ds=np.linalg.norm(dx,axis=1); x[aix]=xnew[accepted_mask]; arclen[aix]+=ds; steps[aix]+=1; accepted_total+=int(np.count_nonzero(accepted_mask)); h[aix]=np.minimum(hmax,np.maximum(hmin,hh[accepted_mask]*1.1))
            # Published Dcomp capture: inspect nearest already-assigned grid points
            # along the continuous path and assign only when they agree on one basin.
            if seed_tree is not None and seed_coords is not None and seed_labels is not None and len(seed_coords):
                # Published Silvi: after Dcomp, inspect the CURRENT off-grid point
                # against nearby already-assigned grid neighbours. Keep trying later
                # current points until capture or termination.
                eligible=np.flatnonzero(
                    (arclen[aix]>=dcomp) &
                    ((steps[aix] % capture_every)==0)
                )
                if len(eligible):
                    global_idx=aix[eligible]
                    capture_attempts[global_idx]+=1
                    captured=[]
                    for pos,gi0 in enumerate(global_idx):
                        gi0=int(gi0)
                        cap=_qtaim_silvi_dcomp_capture_candidate(
                            x[gi0],x_start[gi0],float(rho_new[eligible[pos]]),
                            None,args,seed_tree=seed_tree,
                            seed_coords=seed_coords,seed_labels=seed_labels
                        )
                        if cap is not None:
                            labels[gi0]=int(cap["label"])
                            active[gi0]=False
                            status_code[gi0]=2
                            capture_total+=1
                            captured.append(gi0)
        # Force a hard stop when repeated rejection reaches numerical floor.
        fail_idx=ia[(~accepted_mask)&(hh<=hmin*(1.000001))]
        if len(fail_idx): status_code[fail_idx]=5; active[fail_idx]=False
        over=ia[np.asarray(arclen[ia]>=max_arc)]
        if len(over): status_code[over]=6; active[over]=False
    if np.any(active): status_code[np.flatnonzero(active)]=7; labels[np.flatnonzero(active)]=-1
    # Evidence-based expensive fallback: only trajectories that demonstrably enter
    # low-gradient/stagnating behaviour are delegated to the already validated RK45
    # path. Normal trajectories remain on the cheap vectorized Silvi route.
    fallback_unique=sorted(set(int(i) for i in fallback_indices if 0<=int(i)<n))
    fallback_meta=[]
    if fallback_enabled and fallback_unique:
        for gi in fallback_unique:
            try:
                rr=_trace_one_rk45_diagnostic(
                    field, x[gi], nuclei, args,
                    attractor_radius=float(getattr(args,"grid_trust_radius",0.23)),
                    max_arclength=float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0)),
                )
                st=str(rr.get("status","UNRESOLVED"))
                if st=="NUCLEAR" or st=="SEED_CAPTURE":
                    labels[gi]=int(rr.get("atom",-1))
                    if labels[gi]>=0:
                        status_code[gi]=1 if st=="NUCLEAR" else 2
                elif st=="CRITICAL_POINT":
                    status_code[gi]=8
                else:
                    status_code[gi]=8
                steps[gi]=int(rr.get("steps",int(steps[gi])))
                arclen[gi]=float(rr.get("arclength",float(arclen[gi])))
                fallback_meta.append({"index":gi,"status":st,"steps":int(rr.get("steps",0)),
                                      "arclength":float(rr.get("arclength",0.0))})
            except Exception as exc:
                status_code[gi]=3
                fallback_meta.append({"index":gi,"status":"FALLBACK_ERROR","error":f"{type(exc).__name__}: {exc}"})
    status_names={0:"ACTIVE",1:"NUCLEAR",2:"SEED_CAPTURE",3:"FIELD_ERROR",4:"LOW_GRADIENT_BOUNDARY",5:"STEP_REJECT_LIMIT",6:"MAX_ARCLENGTH",7:"MAX_STEPS",8:"STAGNATION_OR_CRITICAL_FALLBACK"}
    status_by_point=[status_names.get(int(c),"UNKNOWN") for c in status_code]
    return labels,steps,arclen,{"integrator":"silvi_rk2","resolved":int(np.count_nonzero(labels>=0)),"unresolved":int(np.count_nonzero(labels<0)),"accepted_steps":int(accepted_total),"rejected_steps":int(rejected_total),"seed_captures":int(capture_total),"capture_queries":int(np.sum(capture_attempts)),"pathological_fallback_count":int(len(fallback_unique)),"pathological_fallback":fallback_meta,"status_by_point":status_by_point}


def _trace_grid_block_rk2(field, points, nuclei, args):
    """Assign a block of grid points to basins with the configured gradient-path integrator."""
    method=str(getattr(args,"qtaim_trace_integrator","silvi_rk2")).lower()
    if method in {"silvi_rk2","silvi_offgrid_rk2"}:
        return _trace_grid_block_silvi_rk2(field,points,nuclei,args)
    if method=="fixed_rk2": return _trace_grid_block_fixed_rk2(field,points,nuclei,args)
    if method=="rk45_reference":
        # Reference path is intentionally scalar/per-point and reserved for diagnostics.
        labs=[]; sts=[]; ars=[]; cp=0; un=0
        for x0 in np.asarray(points,float):
            r=_trace_one_rk45_diagnostic(field,x0,nuclei,args,attractor_radius=float(getattr(args,"grid_trust_radius",0.23)),max_arclength=float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0)))
            st=str(r.get("status","UNRESOLVED")); labs.append(int(r.get("atom",-1)) if st=="NUCLEAR" else -2 if st in {"CRITICAL","BCP","SEPARATRIX"} else -1); sts.append(int(r.get("steps",0))); ars.append(float(r.get("arclength",0.0))); cp += int(labs[-1]==-2); un += int(labs[-1]<0)
        return np.asarray(labs,np.int32),np.asarray(sts,np.int32),np.asarray(ars,float),{"integrator":"rk45_reference","resolved":int(np.count_nonzero(np.asarray(labs)>=0)),"critical_candidates":cp,"unresolved":un,"max_steps":int(np.max(sts,initial=0)),"mean_steps":float(np.mean(sts)) if len(sts) else 0.0}
    return _trace_grid_block_adaptive_heun(field,points,nuclei,args)


def _trace_grid_block_fixed_rk2(field, points, nuclei, args):
    """Vectorized second-order RK steepest-ascent assignment.

    The published Rodriguez algorithm uses block-wise steepest-ascent paths and
    reports a second-order Runge-Kutta path construction in the implementation.
    We retain a fixed path step as an explicit, auditable numerical parameter.
    """
    x = np.asarray(points, float).copy()
    n = len(x)
    labels = np.full(n, -1, dtype=np.int32)
    active = np.ones(n, dtype=bool)
    steps = np.zeros(n, dtype=np.int32)
    arclen = np.zeros(n, dtype=float)
    h = float(args.grid_rk_step)
    trust = float(args.grid_trust_radius)
    cap_pos = _qtaim_endpoint_positions(np.asarray(nuclei, float), args, strict=False)
    trust_vec = _qtaim_endpoint_capture_radii(cap_pos, trust, args)
    hbq = globals().get("_QTAIM_WORKER_HEARTBEAT_QUEUE", None)
    hb_block = globals().get("_QTAIM_WORKER_BLOCK_ID", None)
    hb_every_steps = max(1, int(getattr(args, "qtaim_trace_heartbeat_steps", 25)))
    hb_every_seconds = max(0.2, float(getattr(args, "qtaim_trace_heartbeat_seconds", 1.0)))
    hb_last = time.perf_counter()
    reverse_count=np.zeros(n,dtype=np.uint8)
    prev_dir=np.zeros((n,3),dtype=float)
    have_prev_dir=np.zeros(n,dtype=bool)
    stagnation_count=np.zeros(n,dtype=np.uint16)
    best_dmin=np.full(n,np.inf,dtype=float)
    cp_trigger=float(getattr(args,"qtaim_trace_cp_gradient_trigger",getattr(args,"cp_trace_gradient_floor",1e-7)))
    reverse_limit=max(2,int(getattr(args,"qtaim_trace_stagnation_reverse_steps",4)))
    reverse_dot=float(getattr(args,"qtaim_trace_stagnation_dot",-0.75))
    # Very small gradients indicate a possible CP/separatrix.  Do not accept the
    # point here; hand it to the validated recovery layer instead of letting a
    # normalized-gradient walk orbit a flat region for thousands of steps.
    for _ in range(int(args.grid_max_steps)):
        if hbq is not None and hb_block is not None:
            now_hb = time.perf_counter()
            if (_ % hb_every_steps == 0) or (now_hb - hb_last >= hb_every_seconds):
                try:
                    hbq.put_nowait({"event":"heartbeat","pid":int(os.getpid()),"block_id":int(hb_block),
                                    "step":int(np.max(steps,initial=0)),"active":int(np.count_nonzero(active)),
                                    "timestamp":float(now_hb),"rss_mb":float(_worker_peak_rss_mb())})
                except Exception:
                    pass
                hb_last = now_hb
        if not np.any(active):
            break
        ia = np.flatnonzero(active)
        xa = x[ia]
        dmat = xa[:, None, :] - cap_pos[None, :, :]
        dists = np.linalg.norm(dmat, axis=2)
        nearest = np.argmin(dists, axis=1)
        dmin = dists[np.arange(len(ia)), nearest]
        done = dmin <= trust_vec[nearest]
        if np.any(done):
            labels[ia[done]] = nearest[done].astype(np.int32)
            active[ia[done]] = False
        still=np.flatnonzero(~done)
        if len(still):
            ia_still=ia[still]; dm_still=dmin[still]
            tol_d=float(getattr(args,"qtaim_trace_stagnation_distance_tol",1e-6))
            improved=dm_still < (best_dmin[ia_still]-tol_d)
            stagnation_count[ia_still[improved]]=0
            stagnation_count[ia_still[~improved]] = np.minimum(65535, stagnation_count[ia_still[~improved]]+1)
            best_dmin[ia_still]=np.minimum(best_dmin[ia_still],dm_still)
            win=int(getattr(args,"qtaim_trace_stagnation_window",64))
            stagnant=stagnation_count[ia_still]>=win
            if np.any(stagnant):
                labels[ia_still[stagnant]]=-1
                active[ia_still[stagnant]]=False
        if not np.any(active):
            break
        ia = np.flatnonzero(active)
        xa = x[ia]
        try:
            rho1, g1 = field.gradient_values(xa)
            g1 = np.asarray(g1, float)
        except Exception:
            # Keep unresolved points for scalar recovery below.
            continue
        gn1=np.linalg.norm(g1,axis=1)
        bad=(~np.isfinite(gn1)) | (gn1<=0.0)
        if np.any(bad):
            active[ia[bad]]=False; labels[ia[bad]]=-1
        near_cp=(~bad) & (gn1<=cp_trigger)
        if np.any(near_cp):
            active[ia[near_cp]]=False; labels[ia[near_cp]]=-1
        good_mask=(~bad) & (~near_cp)
        good_idx=np.flatnonzero(good_mask)
        if len(good_idx)==0: continue
        ia_good=ia[good_idx]; xgood=x[ia_good]; k1=g1[good_idx]/gn1[good_idx,None]
        # Detect repeated direction reversal, a strong indicator that the fixed-step
        # normalized path is orbiting a separatrix/CP rather than approaching an attractor.
        for q,gi0 in enumerate(ia_good):
            gi=int(gi0)
            if have_prev_dir[gi]:
                dot=float(np.dot(prev_dir[gi],k1[q]))
                reverse_count[gi]=min(255,reverse_count[gi]+1) if dot<=reverse_dot else 0
            prev_dir[gi]=k1[q]; have_prev_dir[gi]=True
        oscillatory=np.array([reverse_count[int(i)]>=reverse_limit for i in ia_good],dtype=bool)
        if np.any(oscillatory):
            active[ia_good[oscillatory]]=False; labels[ia_good[oscillatory]]=-1
        keep=~oscillatory
        ia_good=ia_good[keep]; xgood=xgood[keep]; k1=k1[keep]
        if len(ia_good)==0: continue
        xtrial=xgood+h*k1
        try:
            rho2, g2 = field.gradient_values(xtrial)
            g2 = np.asarray(g2, float)
        except Exception:
            # Conservative fallback: a first-order normalized-gradient step.
            xnew = xgood + h * k1
            x[ia_good] = xnew
            arclen[ia_good] += h
            steps[ia_good] += 1
            continue
        gn2 = np.linalg.norm(g2, axis=1)
        bad2 = (~np.isfinite(gn2)) | (gn2 <= 0.0)
        k2 = np.zeros_like(g2)
        ok2 = ~bad2
        if np.any(ok2):
            k2[ok2] = g2[ok2] / gn2[ok2, None]
        xnew = xgood.copy()
        xnew[ok2] += 0.5 * h * (k1[ok2] + k2[ok2])
        # Do not move points for which the predictor lands in a numerically
        # undefined gradient field; those are passed to local recovery.
        x[ia_good[ok2]] = xnew[ok2]
        arclen[ia_good[ok2]] += h
        steps[ia_good[ok2]] += 1
        max_arc=float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0))
        over_arc=arclen[ia_good[ok2]]>=max_arc
        if np.any(over_arc):
            labels[ia_good[ok2][over_arc]]=-1
            active[ia_good[ok2][over_arc]]=False
        if np.any(bad2):
            labels[ia_good[bad2]] = -1
            active[ia_good[bad2]] = False
        if np.any(steps[ia_good] >= int(args.grid_max_steps)):
            lim = ia_good[steps[ia_good] >= int(args.grid_max_steps)]
            labels[lim] = -1
            active[lim] = False

    # Any still-active points have exceeded the step budget.
    labels[active] = -1
    effective_frac,_effective_worker_mb=_qtaim_stage_profile(args,"grid-derivatives")
    meta = {
        "resolved": int(np.count_nonzero(labels >= 0)),
        "critical_candidates": int(np.count_nonzero(labels == -2)),
        "unresolved": int(np.count_nonzero(labels == -1)),
        "max_steps": int(np.max(steps, initial=0)),
        "mean_steps": float(np.mean(steps)) if len(steps) else 0.0,
        "mean_arclength": float(np.mean(arclen)) if len(arclen) else 0.0,
        "effective_cpu_fraction": float(effective_frac),
    }
    return labels, steps, arclen, meta


def _fibonacci_directions(n):
    """n nearly uniform unit vectors on the sphere (Fibonacci spiral)."""
    n=max(16,int(n)); k=np.arange(n,dtype=float); z=1.0-2.0*(k+0.5)/n; phi=np.pi*(3.0-np.sqrt(5.0)); r=np.sqrt(np.maximum(0.0,1.0-z*z)); a=phi*k
    return np.column_stack((r*np.cos(a),r*np.sin(a),z))


def _qtaim_trust_sphere_cache_key(args, mol, atom_index, nang, frac, start_r, step_r, max_r,
                                  min_r, cosmin, boundary_refinement):
    """Cache key of the beta (trust) sphere determination of one atom."""
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    return _qtaim_cache_hash({
        "schema":"qtaim-trust-sphere-audit-v2",
        "script":SCRIPT_VERSION,
        "state_fp":state_fp,
        "natm":int(mol.natm),
        "atom":int(atom_index),
        "nang_high":int(nang),
        "nang_low":int(max(16,int(round(nang*frac)))),
        "fraction":float(frac),
        "start_r":float(start_r),
        "step_r":float(step_r),
        "max_r":float(max_r),
        "min_r":float(min_r),
        "cosmin":float(cosmin),
        "boundary_refinement":bool(boundary_refinement),
        "boundary_refinement_steps":int(getattr(args,"qtaim_trust_sphere_boundary_refinement_steps",2)),
    })


def _qtaim_trust_shell_diagnostics(rr, dirs, grad, cosmin, step_r):
    """Test whether a spherical shell lies inside the atom's basin.

    The density must decrease outward everywhere on the shell: the cosine between the
    inward radial direction and grad rho must exceed ``cosmin`` for all directions.
    """
    gv=np.asarray(grad,float)
    gn=np.linalg.norm(gv,axis=1)
    finite=bool(np.all(np.isfinite(gv)) and np.all(np.isfinite(gn)))
    cv=np.einsum('ij,ij->i',-np.asarray(dirs,float),gv)/np.maximum(gn,1e-30)
    good=bool(finite and np.all(gn>step_r*1e-8) and np.all(cv>=cosmin))
    return {
        "radius_bohr":float(rr),
        "pass":good,
        "gradient_min":float(np.min(gn)) if gn.size else float("nan"),
        "gradient_median":float(np.median(gn)) if gn.size else float("nan"),
        "gradient_max":float(np.max(gn)) if gn.size else float("nan"),
        "cos_min":float(np.min(cv)) if cv.size else float("nan"),
        "cos_p01":float(np.quantile(cv,0.01)) if cv.size else float("nan"),
        "cos_median":float(np.median(cv)) if cv.size else float("nan"),
        "cos_fail_count":int(np.count_nonzero(cv<cosmin)) if cv.size else 0,
        "gradient_fail_count":int(np.count_nonzero(gn<=step_r*1e-8)) if gn.size else 0,
        "finite":finite,
        "failure_reason":(
            None if good else
            ("NONFINITE_FIELD" if not finite else
             "LOW_GRADIENT" if np.any(gn<=step_r*1e-8) else
             "DIRECTION_CONE_VIOLATION")
        ),
    }


def _qtaim_refine_trust_boundary(field, center, dirs, r_pass, r_fail, cosmin, step_r, steps):
    """Optional local radial boundary refinement; diagnostic only, never expands the production sphere."""
    if not (np.isfinite(r_pass) and np.isfinite(r_fail) and r_fail>r_pass):
        return None
    lo=float(r_pass); hi=float(r_fail)
    history=[]
    for _ in range(max(0,int(steps))):
        mid=0.5*(lo+hi)
        try:
            _,g=field.gradient_values(np.asarray(center,float)[None,:]+mid*dirs)
            diag=_qtaim_trust_shell_diagnostics(mid,dirs,g,cosmin,step_r)
        except Exception as exc:
            diag={"radius_bohr":mid,"pass":False,"failure_reason":f"EVAL:{type(exc).__name__}"}
        history.append(diag)
        if bool(diag.get("pass",False)): lo=mid
        else: hi=mid
    return {"bracket_low_bohr":float(lo),"bracket_high_bohr":float(hi),
            "estimated_boundary_bohr":float(0.5*(lo+hi)),
            "iterations":len(history),"history":history}
