# CATRINA engine, part p24_qtaim_multiprocessing_linux_2: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | 2
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 21734-24555 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _compute_atomic_trust_radii(field,mol,args):
    """AIMAll-style conservative screening sphere; computed once per physical state."""
    if not bool(getattr(args,"qtaim_trust_sphere",True)):
        return [float(getattr(args,"grid_trust_radius",0.23))]*mol.natm

    nang=max(16,int(getattr(args,"qtaim_trust_sphere_angular_points",128)))
    use_stab=bool(getattr(args,"qtaim_trust_sphere_angular_stability",True))
    frac=float(np.clip(getattr(args,"qtaim_trust_sphere_angular_stability_fraction",0.5),0.1,0.9))
    dirs_hi=_fibonacci_directions(nang)
    dirs_lo=_fibonacci_directions(max(16,int(round(nang*frac)))) if use_stab else None
    cosmin=np.cos(np.deg2rad(float(getattr(args,"qtaim_trust_sphere_angle_deg",45.0))))
    start_r=float(getattr(args,"qtaim_trust_sphere_shell_start",0.10))
    step_r=float(getattr(args,"qtaim_trust_sphere_shell_step",0.10))
    max_r=float(getattr(args,"qtaim_trust_sphere_shell_max",1.50))
    min_r=float(getattr(args,"qtaim_trust_sphere_min_radius",0.15))
    closure_tol=max(0.0,float(getattr(args,"qtaim_trust_sphere_radial_closure_tol",0.10)))
    stability_gate=bool(getattr(args,"qtaim_trust_sphere_stability_gate",False))
    log_shells=bool(getattr(args,"qtaim_trust_sphere_log_shells",True))
    cache_enabled=bool(getattr(args,"qtaim_trust_sphere_audit_cache",True))
    boundary_refine=bool(getattr(args,"qtaim_trust_sphere_boundary_refinement",False))
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    state_cache_key=_qtaim_cache_hash({
        "schema":"qtaim-trust-sphere-state-v1",
        "state_fp":state_fp,
        "natm":int(mol.natm),
        "atom_coords":np.asarray(mol.atom_coords(),float).round(12).tolist(),
        "nang":int(nang),
        "fraction":float(frac),
        "start_r":float(start_r),
        "step_r":float(step_r),
        "max_r":float(max_r),
        "min_r":float(min_r),
        "cosmin":float(cosmin),
        "use_stability":bool(use_stab),
        "boundary_refine":bool(boundary_refine),
    })
    cached_state=_QTAIM_TRUST_SPHERE_MEMO.get(state_cache_key)
    if cached_state is not None and len(cached_state.get("radii",[]))==mol.natm:
        args._qtaim_atomic_trust_radii=list(cached_state["radii"])
        args._qtaim_atomic_trust_audit=dict(cached_state.get("audit",{}))
        log(
            f"QTAIM trust-sphere state cache HIT: natm={mol.natm} state={state_fp[:12]} "
            f"radii={cached_state['radii']}",
            "CACHE"
        )
        return list(cached_state["radii"])

    cache_root=getattr(args,"_qtaim_cache_root",None)
    if cache_root is None:
        cache_root=getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",None))

    def _valid_cert(obj,tag):
        if not isinstance(obj,dict):
            return False
        if obj.get("schema")!="qtaim-trust-sphere-audit-v3" or obj.get("resolution")!=tag:
            return False
        try:
            return (
                np.isfinite(float(obj["last_pass_bohr"])) and
                (obj.get("first_fail_bohr") is None or np.isfinite(float(obj["first_fail_bohr"]))) and
                isinstance(obj.get("shells",[]),list)
            )
        except Exception:
            return False

    def load_cert(key,tag):
        # The process-local memo is faster than JSON and safe because key includes state.
        hit=_QTAIM_TRUST_SPHERE_MEMO.get(key)
        if _valid_cert(hit,tag):
            return dict(hit),True
        if not cache_enabled or cache_root is None:
            return None,False
        path=Path(cache_root)/"trust_sphere"/f"{key}.json"
        try:
            if not path.exists():
                return None,False
            obj=json.loads(path.read_text(encoding="utf-8"))
            if not _valid_cert(obj,tag):
                return None,False
            _QTAIM_TRUST_SPHERE_MEMO[key]=dict(obj)
            return obj,True
        except Exception:
            return None,False

    def save_cert(key,tag,data):
        payload=dict(data)
        payload.update({
            "schema":"qtaim-trust-sphere-audit-v3",
            "resolution":tag,
            "key":key,
            "state_fp":state_fp,
        })
        _QTAIM_TRUST_SPHERE_MEMO[key]=dict(payload)
        if not cache_enabled or cache_root is None:
            return
        try:
            d=Path(cache_root)/"trust_sphere"
            d.mkdir(parents=True,exist_ok=True)
            _atomic_write_json(d/f"{key}.json",payload)
        except Exception as exc:
            log(
                f"QTAIM trust-sphere cache write failed {tag}: "
                f"{type(exc).__name__}: {exc}",
                "WARN"
            )

    def cert(A,dirs,tag):
        center=np.asarray(mol.atom_coord(A),float)
        # Start without a certified radius.  We must never synthesize min_r as if
        # it had been evaluated successfully: a trust sphere is a screening
        # certificate, so an actual passing shell at or above min_r is required.
        last=0.0
        first_fail=None
        shell_records=[]
        stop_reason="MAX_RADIUS_REACHED"
        for rr in np.arange(start_r,max_r+0.5*step_r,step_r):
            rr=float(rr)
            try:
                _,g=field.gradient_values(center[None,:]+rr*dirs)
                diag=_qtaim_trust_shell_diagnostics(rr,dirs,g,cosmin,step_r)
            except Exception as exc:
                diag={
                    "radius_bohr":rr,"pass":False,
                    "failure_reason":f"EVAL:{type(exc).__name__}",
                    "gradient_min":float("nan"),"gradient_median":float("nan"),
                    "gradient_max":float("nan"),"cos_min":float("nan"),
                    "cos_p01":float("nan"),"cos_median":float("nan"),
                    "cos_fail_count":-1,"gradient_fail_count":-1,"finite":False,
                }
            diag["resolution"]=tag
            shell_records.append(diag)
            if log_shells:
                log(
                    f"QTAIM trust shell A{A}: res={tag} r={rr:.3f} "
                    f"pass={bool(diag.get('pass',False))} "
                    f"gmin={float(diag.get('gradient_min',float('nan'))):.3e} "
                    f"cosmin={float(diag.get('cos_min',float('nan'))):.6f} "
                    f"cosfail={int(diag.get('cos_fail_count',-1))} "
                    f"reason={diag.get('failure_reason')}",
                    "QTAIM" if diag.get("pass",False) else "WARN"
                )
            if not bool(diag.get("pass",False)):
                first_fail=rr
                stop_reason=str(diag.get("failure_reason"))
                break
            last=rr
        return {
            "last_pass_bohr":float(last),
            "first_fail_bohr":None if first_fail is None else float(first_fail),
            "stop_reason":stop_reason,
            "shells":shell_records,
            "n_shells_evaluated":len(shell_records),
        }

    radii=[]
    audits=[]
    for A in range(mol.natm):
        key_hi=_qtaim_trust_sphere_cache_key(
            args,mol,A,nang,1.0,start_r,step_r,max_r,min_r,cosmin,boundary_refine
        )
        key_lo=_qtaim_trust_sphere_cache_key(
            args,mol,A,nang,frac,start_r,step_r,max_r,min_r,cosmin,boundary_refine
        )

        hi,hi_cache=load_cert(key_hi,"high")
        if hi is None:
            hi=cert(A,dirs_hi,"high")
            save_cert(key_hi,"high",hi)
            hi_cache=False

        if use_stab:
            lo,lo_cache=load_cert(key_lo,"low")
            if lo is None:
                lo=cert(A,dirs_lo,"low")
                save_cert(key_lo,"low",lo)
                lo_cache=False
        else:
            lo=dict(hi)
            lo["resolution"]="low"
            lo_cache=hi_cache

        hi_last=float(hi.get("last_pass_bohr",0.0))
        lo_last=float(lo.get("last_pass_bohr",0.0))
        hi_first=hi.get("first_fail_bohr")
        lo_first=lo.get("first_fail_bohr")
        rel=abs(hi_last-lo_last)/max(hi_last,lo_last,1e-8)
        agreement_same_last=bool(abs(hi_last-lo_last)<=1e-12)

        boundary=None
        if boundary_refine and hi_first is not None and lo_first is not None:
            rpass=max(hi_last,lo_last)
            rfail=min(float(hi_first),float(lo_first))
            if rfail>rpass:
                boundary=_qtaim_refine_trust_boundary(
                    field,np.asarray(mol.atom_coord(A),float),dirs_hi,rpass,rfail,
                    cosmin,step_r,int(getattr(args,"qtaim_trust_sphere_boundary_refinement_steps",2))
                )

        prod=min(hi_last,lo_last)
        production_ok=bool(np.isfinite(prod) and prod >= min_r)
        stability_ok=(not use_stab) or rel<=closure_tol
        # The high/low comparison is a stability witness for a screening sphere,
        # not the authoritative basin boundary. Production deliberately uses the
        # conservative minimum certified radius. A strict fatal gate is available
        # explicitly for forensic stability studies.
        ok=bool(production_ok and (not stability_gate or stability_ok))
        audits.append({
            "atom":int(A),
            "radius_high_bohr":hi_last,
            "radius_low_bohr":lo_last,
            "radius_production_bohr":prod,
            "relative_radial_discrepancy":rel,
            "closure_tolerance":closure_tol,
            "stability_gate_enabled":bool(stability_gate),
            "production_radius_pass":bool(production_ok),
            "stability_pass":bool(stability_ok),
            "closure_pass":bool(ok),
            "high_last_pass_bohr":hi_last,
            "high_first_fail_bohr":None if hi_first is None else float(hi_first),
            "low_last_pass_bohr":lo_last,
            "low_first_fail_bohr":None if lo_first is None else float(lo_first),
            "same_last_pass":agreement_same_last,
            "high_stop_reason":hi.get("stop_reason"),
            "low_stop_reason":lo.get("stop_reason"),
            "high_shells_evaluated":int(hi.get("n_shells_evaluated",0)),
            "low_shells_evaluated":int(lo.get("n_shells_evaluated",0)),
            "high_cache_hit":bool(hi_cache),
            "low_cache_hit":bool(lo_cache),
            "boundary_refinement":boundary,
        })
        log(
            f"QTAIM trust sphere A{A}: selected={prod:.3f} bohr "
            f"high[last={hi_last:.3f},fail={hi_first if hi_first is not None else 'none'}] "
            f"low[last={lo_last:.3f},fail={lo_first if lo_first is not None else 'none'}] "
            f"same_last={agreement_same_last} rel={rel:.3e} "
            f"stability={'PASS' if stability_ok else 'WARN'} "
            f"production={'PASS' if production_ok else 'FAIL'} "
            f"gate={'ON' if stability_gate else 'OFF'} "
            f"cache=[H:{hi_cache},L:{lo_cache}]",
            "QTAIM" if ok else "WARN"
        )
        if bool(getattr(args,"strict",False)) and stability_gate and not ok:
            fail(
                f"Trust-sphere closure failed A{A}: high={hi_last} low={lo_last} "
                f"rel={rel:.3e} tol={closure_tol:.3e}"
            )

    radii=[float(a["radius_production_bohr"]) for a in audits]
    audit={
        "enabled":use_stab,
        "state_fp":state_fp,
        "angular_points_high":int(nang),
        "angular_points_low":int(max(16,int(round(nang*frac)))) if use_stab else None,
        "step_r_bohr":float(step_r),
        "start_r_bohr":float(start_r),
        "max_r_bohr":float(max_r),
        "min_r_bohr":float(min_r),
        "cosine_floor":float(cosmin),
        "stability_gate_enabled":bool(stability_gate),
        "atoms":audits,
        "production_status":"PASS" if all(x.get("production_radius_pass",False) for x in audits) else "FAIL",
        "stability_status":"PASS" if all(x.get("stability_pass",False) for x in audits) else "WARN",
        "status":"PASS" if all(x["closure_pass"] for x in audits) else ("PASS_PRODUCTION_WITH_STABILITY_WARNING" if all(x.get("production_radius_pass",False) for x in audits) else "FAIL"),
    }
    args._qtaim_atomic_trust_radii=list(radii)
    args._qtaim_atomic_trust_audit=audit
    _QTAIM_TRUST_SPHERE_MEMO[state_cache_key]={
        "radii":list(radii),
        "audit":dict(audit),
    }
    return radii

def _qtaim_trace_checkpoint_dir(args, level: Optional[int] = None) -> Path:
    """Directory of the per-block grid-trace checkpoints of one grid level."""
    state_dir = Path(getattr(args, "_qtaim_state_dir", getattr(args, "artifacts_dir", ".")))
    lev = int(getattr(args, "_qtaim_current_grid_level",
                      getattr(args, "grid_level", 6) if level is None else level))
    out = state_dir / "grid_trace_checkpoints" / f"level_{lev}"
    out.mkdir(parents=True, exist_ok=True)
    return out

def _qtaim_trace_context_hash(global_indices: np.ndarray, pts: np.ndarray) -> str:
    """Hash of the point indices and coordinates of a trace block (checkpoint identity)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(global_indices, dtype=np.int64)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(pts, dtype=np.float64)).tobytes())
    return h.hexdigest()

def _qtaim_trace_checkpoint_paths(args, block_id: int, level: Optional[int] = None) -> Tuple[Path, Path]:
    """NPZ/JSON paths of the checkpoint of one trace block."""
    root = _qtaim_trace_checkpoint_dir(args, level)
    stem = f"block_{int(block_id):05d}"
    return root / f"{stem}.npz", root / f"{stem}.json"

def _qtaim_atomic_save_trace_checkpoint(args, block_id: int, i0: int, i1: int,
                                         global_indices: np.ndarray, pts: np.ndarray,
                                         labels: np.ndarray, steps: np.ndarray,
                                         arcs: np.ndarray, meta: dict,
                                         level: Optional[int] = None) -> dict:
    """Atomically save the labels of a completed trace block."""
    npz_path, json_path = _qtaim_trace_checkpoint_paths(args, block_id, level)
    context_hash = _qtaim_trace_context_hash(global_indices, pts)
    record = {"schema":"qtaim-grid-trace-block-v1","block_id":int(block_id),
              "i0":int(i0),"i1":int(i1),"npoints":int(len(global_indices)),
              "context_sha256":context_hash,"completed":True,"meta":dict(meta or {}),
              "saved_at":datetime.now(timezone.utc).isoformat()}
    npz_tmp=npz_path.with_name(npz_path.name+".tmp")
    json_tmp=json_path.with_name(json_path.name+".tmp")
    try:
        with npz_tmp.open("wb") as fh:
            np.savez_compressed(fh,global_indices=np.asarray(global_indices,dtype=np.int64),
                                labels=np.asarray(labels,dtype=np.int32),
                                steps=np.asarray(steps,dtype=np.int32),
                                arcs=np.asarray(arcs,dtype=np.float64))
        os.replace(npz_tmp,npz_path)
        write_json(json_tmp,record); os.replace(json_tmp,json_path)
        return {"status":"PASS","path":str(npz_path),"meta_path":str(json_path),"context_sha256":context_hash}
    except Exception as exc:
        for q in (npz_tmp,json_tmp):
            try:
                if q.exists(): q.unlink()
            except Exception: pass
        raise RuntimeError(f"Failed to persist trace checkpoint block {block_id}: {type(exc).__name__}: {exc}") from exc

def _qtaim_load_trace_checkpoint(args, block_id: int, i0: int, i1: int,
                                  global_indices: np.ndarray, pts: np.ndarray,
                                  level: Optional[int] = None) -> Optional[dict]:
    """Load a trace-block checkpoint if it matches the block exactly."""
    if not bool(getattr(args,"qtaim_trace_resume",True)): return None
    npz_path,json_path=_qtaim_trace_checkpoint_paths(args,block_id,level)
    if not (npz_path.exists() and json_path.exists()): return None
    try:
        rec=json.loads(json_path.read_text(encoding="utf-8"))
        if rec.get("schema")!="qtaim-grid-trace-block-v1" or not bool(rec.get("completed",False)): return None
        if int(rec.get("block_id",-1))!=int(block_id) or int(rec.get("i0",-1))!=int(i0) or int(rec.get("i1",-1))!=int(i1): return None
        if str(rec.get("context_sha256",""))!=_qtaim_trace_context_hash(global_indices,pts): return None
        with np.load(npz_path,allow_pickle=False) as data:
            gi=np.asarray(data["global_indices"],dtype=np.int64); lab=np.asarray(data["labels"],dtype=np.int32)
            st=np.asarray(data["steps"],dtype=np.int32); ar=np.asarray(data["arcs"],dtype=np.float64)
        gi0=np.asarray(global_indices,dtype=np.int64)
        if gi.shape!=(len(gi0),) or not np.array_equal(gi,gi0): return None
        if lab.shape!=st.shape or lab.shape!=ar.shape or lab.shape!=(len(gi0),): return None
        if np.any(st<0) or np.any(~np.isfinite(ar)): return None
        return {"labels":lab,"steps":st,"arcs":ar,"meta":dict(rec.get("meta") or {}),
                "checkpoint_path":str(npz_path),"record":rec}
    except Exception as exc:
        if bool(getattr(args,"qtaim_trace_resume_strict",True)):
            log(f"QTAIM trace checkpoint rejected block={block_id}: {type(exc).__name__}: {exc}","WARN")
        return None

def _qtaim_trace_write_manifest(args, level: Optional[int], context: dict) -> None:
    """Write the manifest of the trace checkpoints of a grid level."""
    root=_qtaim_trace_checkpoint_dir(args,level)
    p=root/"manifest.json"; tmp=p.with_name(p.name+".tmp")
    payload=dict(context); payload["schema"]="qtaim-grid-trace-manifest-v1"; payload["saved_at"]=datetime.now(timezone.utc).isoformat()
    try:
        write_json(tmp,payload); os.replace(tmp,p)
    except Exception as exc:
        log(f"QTAIM trace checkpoint manifest persistence failed: {type(exc).__name__}: {exc}","WARN")

def _qtaim_trace_emit_progress(args, completed, total, completed_points, total_points,
                               start_time, block_times, in_flight, watchdog_info=None):
    """Log the progress, throughput and ETA of a grid-trace stage."""
    now=time.perf_counter(); wall=max(now-start_time,1e-12)
    rate=completed_points/wall if completed_points>0 else 0.0
    eta=(max(0,total_points-completed_points)/rate) if rate>0 else float("nan")
    mean_block=float(np.mean(block_times)) if block_times else float("nan")
    p95_block=float(np.quantile(block_times,0.95)) if block_times else float("nan")
    workers_hint=max(1,int(getattr(args,"_qtaim_last_started_worker_count",1)))
    active=min(workers_hint,len(in_flight))
    extra=f" watchdog={watchdog_info}" if watchdog_info else ""
    log(f"GRID TRACE progress: completed={completed}/{total} points={completed_points}/{total_points} "
        f"workers_active={active} tasks_in_flight={len(in_flight)} wall={wall:.1f}s "
        f"mean_block={mean_block:.2f}s p95_block={p95_block:.2f}s ETA={eta:.1f}s{extra}","PARALLEL")


_QTAIM_TRACE_PROGRESS_TTY_ACTIVE = False
_QTAIM_TRACE_PROGRESS_LAST_TEXT = ""
_QTAIM_TRACE_PROGRESS_LAST_RENDER = 0.0

# Compact, reusable in-place progress dashboard for long IAS/final-certificate stages.
_QTAIM_STAGE_PROGRESS_ACTIVE = False
_QTAIM_STAGE_PROGRESS_LAST_TEXT = ""
_QTAIM_STAGE_PROGRESS_LAST_RENDER = 0.0


def _qtaim_stage_progress(args, label, completed, total, start_time,
                          extra="", force=False):
    """Render a compact single-line progress bar on TTY; heartbeat-log otherwise."""
    global _QTAIM_STAGE_PROGRESS_ACTIVE
    global _QTAIM_STAGE_PROGRESS_LAST_TEXT, _QTAIM_STAGE_PROGRESS_LAST_RENDER
    try:
        is_tty = bool(sys.stdout.isatty())
    except Exception:
        is_tty = False
    total_i = max(1, int(total))
    done_i = min(total_i, max(0, int(completed)))
    now = time.perf_counter()
    refresh = max(0.25, float(getattr(args, "qtaim_stage_progress_refresh_seconds", 0.5)))
    if not force and (now - _QTAIM_STAGE_PROGRESS_LAST_RENDER) < refresh:
        return
    elapsed = max(now - float(start_time), 1e-12)
    rate = done_i / elapsed if done_i else 0.0
    eta = (total_i - done_i) / rate if rate > 0 else float("nan")
    frac = done_i / total_i
    width = 30
    fill = int(round(width * frac))
    bar = "#" * fill + "-" * (width - fill)
    eta_txt = f"{eta:6.1f}s" if np.isfinite(eta) else "   --.-s"
    text = (f"{label} [{bar}] {100.0*frac:6.2f}% "
            f"{done_i}/{total_i} rate={rate:6.2f}/s ETA={eta_txt}")
    if extra:
        text += f" {extra}"
    if is_tty:
        pad = max(0, len(_QTAIM_STAGE_PROGRESS_LAST_TEXT) - len(text))
        sys.stdout.write("\r" + text + (" " * pad))
        sys.stdout.flush()
        _QTAIM_STAGE_PROGRESS_LAST_TEXT = text
        _QTAIM_STAGE_PROGRESS_LAST_RENDER = now
        _QTAIM_STAGE_PROGRESS_ACTIVE = True
    else:
        # In redirected/non-TTY runs keep progress observability without flooding logs.
        # One persistent heartbeat every 5 s, plus the first and final frame.
        heartbeat_period = max(5.0, 2.0 * refresh)
        if force or done_i == 0 or (now - _QTAIM_STAGE_PROGRESS_LAST_RENDER) >= heartbeat_period:
            log(f"{label} progress: {done_i}/{total_i} ({100.0*frac:.2f}%) "
                f"rate={rate:.2f}/s ETA={eta_txt}{(' ' + extra) if extra else ''}",
                "PARALLEL")
            _QTAIM_STAGE_PROGRESS_LAST_RENDER = now


def _qtaim_stage_progress_end(keep_final=True):
    """Finish a compact progress dashboard.

    In interactive terminals the final frame is intentionally preserved as a
    normal completed line, so the terminal keeps an audit trail of completed
    long stages instead of erasing the result with carriage-return spaces.
    """
    global _QTAIM_STAGE_PROGRESS_ACTIVE
    global _QTAIM_STAGE_PROGRESS_LAST_TEXT, _QTAIM_STAGE_PROGRESS_LAST_RENDER
    if _QTAIM_STAGE_PROGRESS_ACTIVE:
        try:
            if bool(keep_final) and _QTAIM_STAGE_PROGRESS_LAST_TEXT:
                sys.stdout.write("\r" + _QTAIM_STAGE_PROGRESS_LAST_TEXT + "\n")
            else:
                sys.stdout.write("\r" + (" " * len(_QTAIM_STAGE_PROGRESS_LAST_TEXT)) + "\r")
            sys.stdout.flush()
        except Exception:
            pass
    _QTAIM_STAGE_PROGRESS_ACTIVE = False
    _QTAIM_STAGE_PROGRESS_LAST_TEXT = ""
    _QTAIM_STAGE_PROGRESS_LAST_RENDER = 0.0


_QTAIM_DP54_PROGRESS_LAST_BUCKET = {}
_QTAIM_DP54_PROGRESS_LAST_TEXT = ""
_QTAIM_DP54_PROGRESS_ACTIVE = False
_QTAIM_DP54_PROGRESS_LAST_TIME = {}


def _ias_dp54_terminal_progress(args, iteration, steps, active, total_steps,
                                radial_last, grad_min, max_err, *, target_radius=None, force=False,
                                final_steps=None):
    """Heartbeat-aware DP54 progress; milestone buckets remain rate-limited."""
    global _QTAIM_DP54_PROGRESS_LAST_BUCKET, _QTAIM_DP54_PROGRESS_LAST_TEXT
    global _QTAIM_DP54_PROGRESS_ACTIVE, _QTAIM_DP54_PROGRESS_LAST_TIME
    try:
        is_tty=bool(sys.stdout.isatty())
    except Exception:
        is_tty=False
    now=time.perf_counter()
    total=max(1,int(total_steps))
    st=np.asarray(steps,dtype=float)
    done=float(np.mean(st)) if st.size else 0.0
    pct=min(100.0,max(0.0,100.0*done/total))
    bucket=int(min(10,max(0,np.floor((pct+1e-12)/10.0))))
    key=int(iteration)
    last_bucket=_QTAIM_DP54_PROGRESS_LAST_BUCKET.get(key,-1)
    heartbeat=max(1.0,float(getattr(args,"qtaim_dp54_progress_heartbeat_seconds",5.0)))
    heartbeat_due=(now-float(_QTAIM_DP54_PROGRESS_LAST_TIME.get(key,0.0)))>=heartbeat
    if not force and bucket<=last_bucket and not heartbeat_due:
        return
    _QTAIM_DP54_PROGRESS_LAST_BUCKET[key]=max(last_bucket,bucket)
    _QTAIM_DP54_PROGRESS_LAST_TIME[key]=now
    width=32; fill=int(round(width*pct/100.0))
    bar="#"*fill+"-"*(width-fill)
    n_active=int(np.count_nonzero(active)); n_total=int(len(active))
    target_for_progress=float(target_radius) if target_radius is not None else float("nan")
    reached=int(np.count_nonzero((~active)&(np.asarray(radial_last,float)>=target_for_progress))) if n_total else 0
    rmax=float(np.nanmax(radial_last)) if np.any(np.isfinite(radial_last)) else float("nan")
    gmin=float(np.nanmin(grad_min)) if np.any(np.isfinite(grad_min)) else float("nan")
    emax=float(np.nanmax(max_err)) if np.any(np.isfinite(max_err)) else float("nan")
    txt=(f"IAS DP54 [{bar}] {pct:5.1f}% | step {done:6.0f}/{total} | active {n_active}/{n_total} | "
         f"reached {reached}/{n_total} | Rmax {rmax:7.3f} | |g|min {gmin:.2e} | err {emax:.2e}")
    if final_steps is not None:
        # completion line reports the steps the lanes really used (the
        # step limit is only a ceiling); Rmax is shown only for finite-radius targets.
        fs=np.asarray(final_steps,dtype=float)
        smin=int(np.min(fs)) if fs.size else 0; smax=int(np.max(fs)) if fs.size else 0
        rtxt=(f"Rmax {rmax:7.3f} | " if target_radius is not None and np.isfinite(rmax) else "")
        txt=(f"IAS DP54 [{'#'*width}] done | lanes {n_total} | steps used {smin}-{smax} (limit {total}) | "
             f"{rtxt}|g|min {gmin:.2e} | err {emax:.2e}")
    if is_tty:
        pad=max(0,len(_QTAIM_DP54_PROGRESS_LAST_TEXT)-len(txt))
        sys.stdout.write("\r"+txt+" "*pad); sys.stdout.flush()
        _QTAIM_DP54_PROGRESS_LAST_TEXT=txt; _QTAIM_DP54_PROGRESS_ACTIVE=True
    else:
        log(txt,"PARALLEL")
def _ias_dp54_terminal_progress_end():
    """Finish the single-line DP54 progress display."""
    global _QTAIM_DP54_PROGRESS_LAST_BUCKET, _QTAIM_DP54_PROGRESS_LAST_TEXT
    global _QTAIM_DP54_PROGRESS_ACTIVE
    if _QTAIM_DP54_PROGRESS_ACTIVE and _QTAIM_DP54_PROGRESS_LAST_TEXT:
        try:
            sys.stdout.write("\r" + _QTAIM_DP54_PROGRESS_LAST_TEXT + "\n")
            sys.stdout.flush()
        except Exception:
            pass
    _QTAIM_DP54_PROGRESS_ACTIVE = False
    _QTAIM_DP54_PROGRESS_LAST_TEXT = ""
    _QTAIM_DP54_PROGRESS_LAST_BUCKET = {}


def _qtaim_trace_terminal_progress(args, completed, total, completed_points, total_points,
                                   start_time, block_times, in_flight, info, force=False):
    """Render one in-place terminal progress line; never floods stdout.

    The persistent log keeps detailed checkpoints/watchdog records. The terminal gets
    a compact TTY-only dashboard that is overwritten in place with carriage return.
    """
    global _QTAIM_TRACE_PROGRESS_TTY_ACTIVE, _QTAIM_TRACE_PROGRESS_LAST_TEXT, _QTAIM_TRACE_PROGRESS_LAST_RENDER
    if not bool(getattr(args, "qtaim_trace_terminal_progress", True)):
        return
    try:
        is_tty = bool(sys.stdout.isatty())
    except Exception:
        is_tty = False
    if not is_tty:
        return
    now = time.perf_counter()
    refresh = max(0.2, float(getattr(args, "qtaim_trace_terminal_refresh_seconds", 0.5)))
    if not force and (now - _QTAIM_TRACE_PROGRESS_LAST_RENDER) < refresh:
        return
    wall = max(now - start_time, 1e-12)
    frac = (completed_points / total_points) if total_points else 1.0
    frac = min(1.0, max(0.0, frac))
    width = 28
    fill = int(round(width * frac))
    bar = "#" * fill + "-" * (width - fill)
    rate = completed_points / wall if completed_points else 0.0
    eta = (total_points - completed_points) / rate if rate > 0 else float("nan")
    active = len(in_flight)
    heartbeat_count = 0
    longest = 0.0
    if info is None:
        info = {}
    for bi, inf in info.items():
        longest = max(longest, now - float(inf.get("submit_time", now)))
        if float(inf.get("last_heartbeat", inf.get("submit_time", now))) > float(inf.get("submit_time", now)) + 1e-9:
            heartbeat_count += 1
    eta_txt = f"{eta:6.1f}s" if np.isfinite(eta) else "   --.-s"
    text = (f"\rQTAIM TRACE [{bar}] {100.0*frac:6.2f}% "
            f"blocks {completed}/{total} points {completed_points}/{total_points} "
            f"active={active} hb={heartbeat_count} rate={rate:7.1f} pt/s ETA={eta_txt} longest={longest:6.1f}s")
    # Erase any longer previous line before writing the new one.
    pad = max(0, len(_QTAIM_TRACE_PROGRESS_LAST_TEXT) - len(text))
    sys.stdout.write(text + (" " * pad))
    sys.stdout.flush()
    _QTAIM_TRACE_PROGRESS_LAST_TEXT = text
    _QTAIM_TRACE_PROGRESS_LAST_RENDER = now
    _QTAIM_TRACE_PROGRESS_TTY_ACTIVE = True


def _qtaim_trace_terminal_progress_end():
    """Finish the single-line grid-trace progress display."""
    global _QTAIM_TRACE_PROGRESS_TTY_ACTIVE, _QTAIM_TRACE_PROGRESS_LAST_TEXT
    if _QTAIM_TRACE_PROGRESS_TTY_ACTIVE:
        try:
            sys.stdout.write("\r" + (" " * len(_QTAIM_TRACE_PROGRESS_LAST_TEXT)) + "\r\n")
            sys.stdout.flush()
        except Exception:
            pass
    _QTAIM_TRACE_PROGRESS_TTY_ACTIVE = False
    _QTAIM_TRACE_PROGRESS_LAST_TEXT = ""


def _qtaim_trace_watchdog_record(message: str, terminal: bool = False):
    """Persist watchdog diagnostics while keeping normal terminals quiet."""
    if LOG_FILE is not None:
        try:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            entry = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}][WARN] {message}\n"
            with LOG_FILE.open("a", encoding="utf-8") as fh:
                fh.write(entry)
        except Exception:
            pass
    if terminal or bool(_QTAIM_TERMINAL_DEBUG):
        log(message, "WARN")


def _qtaim_trace_live_state_snapshot(state, now=None):
    """Build a JSON-serializable trace state snapshot without assuming optional keys.

    This is deliberately independent from terminal rendering.  It is used by both the
    monitor thread and the parent supervisor so a UI failure cannot make diagnostics
    disappear.  In particular, every worker entry may be partially populated during
    submission/heartbeat startup; missing fields must never abort the snapshot.
    """
    now = time.perf_counter() if now is None else float(now)
    with _QTAIM_PROGRESS_LOCK:
        completed = int(_QTAIM_PROGRESS_STATE.get("completed", 0)) if _QTAIM_PROGRESS_STATE else int(state.get("completed", 0))
        total = max(1, int(_QTAIM_PROGRESS_STATE.get("total", 1))) if _QTAIM_PROGRESS_STATE else max(1, int(state.get("total", 1)))
        completed_points = int(_QTAIM_PROGRESS_STATE.get("completed_points", 0)) if _QTAIM_PROGRESS_STATE else int(state.get("completed_points", 0))
        total_points = max(1, int(_QTAIM_PROGRESS_STATE.get("total_points", 1))) if _QTAIM_PROGRESS_STATE else max(1, int(state.get("total_points", 1)))
        start_time = float(_QTAIM_PROGRESS_STATE.get("start_time", now)) if _QTAIM_PROGRESS_STATE else float(state.get("start_time", now))
        raw_info = dict((_QTAIM_PROGRESS_STATE or state).get("info", {}) or {})
        raw_inflight = dict((_QTAIM_PROGRESS_STATE or state).get("inflight", {}) or {})
        worker_states = []
        oldest = None
        for bi, inf0 in raw_info.items():
            inf = dict(inf0 or {})
            submit = float(inf.get("submit_time", now))
            heartbeat = float(inf.get("last_heartbeat", submit))
            age = max(0.0, now - submit)
            hb_age = max(0.0, now - heartbeat)
            item = {
                "block": int(bi),
                "age_s": age,
                "steps": int(inf.get("steps", 0) or 0),
                "pid": inf.get("pid"),
                "heartbeat_age_s": hb_age,
                "rss_mb": float(inf.get("rss_mb", float("nan"))),
                "npoints": int(inf.get("npoints", 0) or 0),
            }
            worker_states.append(item)
            if oldest is None or age > oldest["age_s"]:
                oldest = dict(item)
        wall = max(now - start_time, 1e-12)
        rate = completed_points / wall if completed_points else 0.0
        eta = ((total_points - completed_points) / rate) if rate > 0.0 else float("nan")
        return {
            "schema": "qtaim-trace-live-v2",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "percent": 100.0 * completed_points / total_points,
            "completed_blocks": completed,
            "total_blocks": total,
            "completed_points": completed_points,
            "total_points": total_points,
            "active_workers": len(raw_inflight),
            "rate_points_s": rate,
            "eta_s": eta if np.isfinite(eta) else None,
            "oldest": oldest,
            "worker_states": worker_states,
            "monitor_pid": os.getpid(),
            "monitor_thread_alive": bool(_QTAIM_PROGRESS_MONITOR_THREAD is not None and _QTAIM_PROGRESS_MONITOR_THREAD.is_alive()),
        }

def _qtaim_trace_live_state_write(state, force=False):
    """Atomically persist live trace state; never raises into scientific code."""
    try:
        path = state.get("live_state_path")
        if not path:
            return False
        now = time.perf_counter()
        interval = max(0.5, float(state.get("live_state_interval", 2.0)))
        last = float(state.get("last_live_state_write", 0.0) or 0.0)
        if not force and (now - last) < interval:
            return False
        payload = _qtaim_trace_live_state_snapshot(state, now=now)
        lp = Path(path); lp.parent.mkdir(parents=True, exist_ok=True)
        tmp = lp.with_name(lp.name + f".{os.getpid()}.tmp")
        write_json(tmp, payload)
        os.replace(tmp, lp)
        state["last_live_state_write"] = now
        state["live_state_write_error"] = None
        return True
    except Exception as exc:
        state["live_state_write_error"] = f"{type(exc).__name__}: {exc}"
        return False

def _qtaim_trace_progress_monitor_start(args, state):
    """Independent progress observer with a TTY dashboard and a low-rate plain fallback.

    The monitor never mutates scientific state.  It only snapshots parent-owned state and
    renders observability.  Exceptions are surfaced once to the persistent log instead of
    being silently swallowed, because a dead monitor is itself a diagnosable failure mode.
    """
    global _QTAIM_PROGRESS_MONITOR_STOP, _QTAIM_PROGRESS_MONITOR_THREAD, _QTAIM_PROGRESS_STATE
    stop = threading.Event()
    _QTAIM_PROGRESS_MONITOR_STOP = stop
    _QTAIM_PROGRESS_STATE = state
    refresh = max(0.2, float(getattr(args, "qtaim_trace_terminal_refresh_seconds", 0.5)))
    plain_period = max(5.0, float(getattr(args, "qtaim_trace_plain_status_seconds", 20.0)))
    try:
        tty = bool(sys.stdout.isatty())
    except Exception:
        tty = False
    state["terminal_tty"] = tty
    state["monitor_started_at"] = time.perf_counter()
    log(
        f"GRID TRACE monitor started: tty_dashboard={tty} refresh={refresh:.2f}s "
        f"plain_status_period={plain_period:.1f}s",
        "INFO",
    )

    def runner():
        last_plain = 0.0
        last_monitor_error = 0.0
        monitor_error_period = 60.0
        while not stop.wait(refresh):
            try:
                with _QTAIM_PROGRESS_LOCK:
                    snap = dict(state)
                    snap["block_times"] = list(state.get("block_times", []))
                    snap["inflight"] = dict(state.get("inflight", {}))
                    snap["info"] = {k: dict(v) for k, v in dict(state.get("info", {})).items()}
                now = time.perf_counter()
                # Persist live state independently of terminal UI.  A malformed worker
                # entry must not make observability disappear; the snapshot helper treats
                # all fields as optional and writes atomically.
                _qtaim_trace_live_state_write(state)
                rendered = False
                if tty:
                    _qtaim_trace_terminal_progress(
                        args, snap["completed"], snap["total"], snap["completed_points"],
                        snap["total_points"], snap["start_time"], snap["block_times"],
                        snap["inflight"], snap["info"], force=True,
                    )
                    rendered = True
                if (now - last_plain) >= plain_period or not tty:
                    completed = int(snap.get("completed", 0))
                    total = max(1, int(snap.get("total", 1)))
                    cp = int(snap.get("completed_points", 0))
                    tp = max(1, int(snap.get("total_points", 1)))
                    wall = max(now - float(snap.get("start_time", now)), 1e-12)
                    rate = cp / wall if cp > 0 else 0.0
                    eta = ((tp - cp) / rate) if rate > 0 else float("nan")
                    active = len(snap["inflight"])
                    oldest = None
                    for bi, inf in snap["info"].items():
                        age = now - float(inf.get("submit_time", now))
                        if oldest is None or age > oldest["age_s"]:
                            oldest = {"bi": bi, "age_s": age, "steps": int(inf.get("steps", 0) or 0),
                                      "pid": inf.get("pid"), "heartbeat_age": now - float(inf.get("last_heartbeat", now))}
                    eta_txt = f"{eta:.1f}s" if np.isfinite(eta) else "unknown"
                    oldest_txt = "none"
                    if oldest is not None:
                        oldest_txt = (f"block={oldest['bi']} age={oldest['age_s']:.1f}s "
                                      f"steps={oldest['steps']} pid={oldest['pid']} "
                                      f"hb_age={oldest['heartbeat_age']:.1f}s")
                    log(
                        f"GRID TRACE heartbeat: {100.0*cp/tp:6.2f}% blocks={completed}/{total} "
                        f"points={cp}/{tp} active={active} rate={rate:.1f}pt/s ETA={eta_txt} {oldest_txt}",
                        "INFO",
                    )
                    last_plain = now
                    rendered = True
                # If tty rendering is active, re-render after the INFO log so the live line
                # is restored rather than leaving the terminal on a stale status line.
                if tty and rendered:
                    with _QTAIM_PROGRESS_LOCK:
                        snap2 = dict(state)
                        snap2["block_times"] = list(state.get("block_times", []))
                        snap2["inflight"] = dict(state.get("inflight", {}))
                        snap2["info"] = {k: dict(v) for k, v in dict(state.get("info", {})).items()}
                    _qtaim_trace_terminal_progress(
                        args, snap2["completed"], snap2["total"], snap2["completed_points"],
                        snap2["total_points"], snap2["start_time"], snap2["block_times"],
                        snap2["inflight"], snap2["info"], force=True,
                    )
            except Exception as exc:
                now = time.perf_counter()
                if (now - last_monitor_error) >= monitor_error_period:
                    last_monitor_error = now
                    _qtaim_trace_watchdog_record(
                        f"GRID TRACE progress monitor exception: {type(exc).__name__}: {exc}",
                        terminal=True,
                    )

    th = threading.Thread(target=runner, name="qtaim-trace-progress", daemon=True)
    th.start()
    _QTAIM_PROGRESS_MONITOR_THREAD = th
    return stop, th


def _qtaim_trace_progress_monitor_stop():
    """Stop the background progress-monitor thread."""
    global _QTAIM_PROGRESS_MONITOR_STOP, _QTAIM_PROGRESS_MONITOR_THREAD, _QTAIM_PROGRESS_STATE
    stop=_QTAIM_PROGRESS_MONITOR_STOP; th=_QTAIM_PROGRESS_MONITOR_THREAD
    if stop is not None:
        stop.set()
    if th is not None and th.is_alive():
        th.join(timeout=2.0)
    _QTAIM_PROGRESS_MONITOR_STOP=None; _QTAIM_PROGRESS_MONITOR_THREAD=None; _QTAIM_PROGRESS_STATE=None


def _qtaim_run_checkpointed_trace_pool(field,nuclei,args,rem,coords,labels,steps,arcs,ranges,workers):
    """Run the grid trace over blocks in a worker pool with resumable checkpoints.

    Blocks already completed in a previous (interrupted) run are reloaded; the others
    are traced in parallel, checkpointed as they finish, and monitored by a watchdog.
    """
    total_blocks=len(ranges); total_points=len(rem)
    level=int(getattr(args,"_qtaim_current_grid_level",getattr(args,"grid_level",6)))
    stage_reports=[]; completed_blocks={}; block_times=[]; start_time=time.perf_counter()
    for bi,(i0,i1) in enumerate(ranges):
        idx=np.asarray(rem[i0:i1],dtype=np.int64); pts=np.asarray(coords[idx],float)
        loaded=_qtaim_load_trace_checkpoint(args,bi,i0,i1,idx,pts,level)
        if loaded is None: continue
        labels[idx]=loaded["labels"]; steps[idx]=loaded["steps"]; arcs[idx]=loaded["arcs"]
        m=dict(loaded["meta"]); m["block_id"]=int(bi); m["checkpoint_reused"]=True
        stage_reports.append(m); completed_blocks[bi]=m
        bt=float(m.get("wall_seconds",0.0) or 0.0)
        if np.isfinite(bt) and bt>0: block_times.append(bt)
    completed_points=sum(len(rem[ranges[bi][0]:ranges[bi][1]]) for bi in completed_blocks)
    if completed_blocks:
        log(f"GRID TRACE checkpoint resume: reused_blocks={len(completed_blocks)}/{total_blocks} points={completed_points}/{total_points}","CHECKPOINT")
    pending=[bi for bi in range(total_blocks) if bi not in completed_blocks]
    if not pending:
        wall=time.perf_counter()-start_time
        manifest={"schema":"qtaim-grid-trace-manifest-v1","level":level,"total_blocks":total_blocks,
                  "completed_blocks":len(completed_blocks),"completed_points":completed_points,"total_points":total_points,
                  "checkpoint_dir":str(_qtaim_trace_checkpoint_dir(args,level)),"worker_count":workers,
                  "block_wall_seconds":[float(x) for x in block_times],"wall_seconds":wall,"resumed_only":True}
        _qtaim_trace_write_manifest(args,level,manifest)
        _qtaim_trace_terminal_progress_end()
        return stage_reports,manifest

    watchdog=max(0.0,float(getattr(args,"qtaim_trace_watchdog_seconds",30.0)))
    timeout=max(0.0,float(getattr(args,"qtaim_trace_timeout_seconds",300.0)))
    progress_step_threshold=max(1,int(getattr(args,"qtaim_trace_timeout_progress_step_threshold",1000)))
    progress_grace_factor=max(0.0,float(getattr(args,"qtaim_trace_timeout_progress_grace_factor",1.0)))
    progress_s=max(0.5,float(getattr(args,"qtaim_trace_progress_seconds",5.0)))
    max_inflight=max(workers,workers*max(1,int(getattr(args,"qtaim_trace_max_inflight_factor",2))))
    log(f"GRID TRACE START: points={total_points} blocks={total_blocks} pending={len(pending)} workers={workers} inflight_cap={max_inflight} progress_observability=enabled","INFO")
    # Initialize pool state BEFORE the first progress render: the renderer reads the
    # 'info' mapping, so it must exist before any trace block is launched.
    inflight={}; info={}; next_pos=0; last_progress=start_time
    progress_state={"completed":len(completed_blocks),"total":total_blocks,"completed_points":completed_points,
                    "total_points":total_points,"start_time":start_time,"block_times":block_times,
                    "inflight":inflight,"info":info,
                    "live_state_path":str(Path(getattr(args, "_qtaim_state_dir", getattr(args, "artifacts_dir", "."))) / "grid_trace_live.json"),
                    "live_state_interval":max(0.5,float(getattr(args,"qtaim_trace_live_state_seconds",2.0))),
                    "last_live_state_write":0.0, "live_state_write_error":None}
    # Reset terminal dashboard state for each independent trace-pool invocation.
    global _QTAIM_TRACE_PROGRESS_LAST_RENDER, _QTAIM_TRACE_PROGRESS_LAST_TEXT
    _QTAIM_TRACE_PROGRESS_LAST_RENDER = 0.0
    _QTAIM_TRACE_PROGRESS_LAST_TEXT = ""
    _qtaim_trace_live_state_write(progress_state, force=True)
    _qtaim_trace_terminal_progress(args,len(completed_blocks),total_blocks,completed_points,total_points,start_time,block_times,inflight,info,force=True)
    monitor_started = False
    monitor_restart_count = 0

    try:
        pool_ctx=_QTAIMPoolGuard(field,nuclei,args,workers,"grid-derivatives")
        with pool_ctx as pool:
            # IMPORTANT: start the progress-monitor thread only AFTER the process pool
            # has been created. On POSIX/Linux, starting a thread before a fork-based
            # multiprocessing Pool is unsafe: Python explicitly warns that fork is not
            # safe in a multithreaded process; doing so can leave progress observability
            # intermittently dead.
            progress_state["pool_pids"] = list(getattr(pool_ctx, "pids", []))
            progress_state["pool_worker_count"] = int(len(getattr(pool_ctx, "pids", [])))
            progress_state["monitor_restart_count"] = 0
            _qtaim_trace_progress_monitor_start(args, progress_state)
            monitor_started = True
            def submit(bi):
                i0,i1=ranges[bi]; idx=np.asarray(rem[i0:i1],dtype=np.int64); pts=np.asarray(coords[idx],float)
                ar=pool.apply_async(_qtaim_worker_trace,((int(bi),pts),))
                now=time.perf_counter()
                inflight[bi]=ar; info[bi]={"submit_time":now,"last_heartbeat":now,"npoints":int(len(idx)),
                                          "steps":0,"pid":None,"rss_mb":float("nan"),"last_watchdog_log":0.0}
                with _QTAIM_PROGRESS_LOCK:
                    progress_state["inflight"]=dict(inflight); progress_state["info"]={k:dict(v) for k,v in info.items()}
            while next_pos<len(pending) and len(inflight)<max_inflight:
                submit(pending[next_pos]); next_pos+=1
            log(f"GRID TRACE DISPATCHED: initial_inflight={len(inflight)} remaining_pending={len(pending)-next_pos}","INFO")
    
            while inflight:
                # Defensive monitor-liveness check. The dashboard is observability only;
                # if its thread ever exits unexpectedly, restart it without touching the
                # scientific state. A bounded restart count prevents restart storms.
                mon = globals().get("_QTAIM_PROGRESS_MONITOR_THREAD", None)
                if monitor_started and (mon is None or not mon.is_alive()):
                    if monitor_restart_count < 3:
                        monitor_restart_count += 1
                        progress_state["monitor_restart_count"] = monitor_restart_count
                        log(f"GRID TRACE progress monitor unexpectedly stopped; restarting ({monitor_restart_count}/3)", "WARN")
                        _qtaim_trace_progress_monitor_start(args, progress_state)
                    else:
                        _qtaim_trace_watchdog_record(
                            "GRID TRACE progress monitor stopped repeatedly; continuing computation without live dashboard",
                            terminal=True)
                hbq=globals().get("_QTAIM_PARENT_HEARTBEAT_QUEUE",None)
                if hbq is not None:
                    while True:
                        try: ev=hbq.get_nowait()
                        except queue.Empty: break
                        except Exception: break
                        if not isinstance(ev,dict): continue
                        bi=int(ev.get("block_id",-1))
                        if bi in info:
                            info[bi]["last_heartbeat"]=time.perf_counter()
                            if ev.get("step") is not None: info[bi]["steps"]=int(ev["step"])
                            if ev.get("pid") is not None: info[bi]["pid"]=int(ev["pid"])
                            if ev.get("rss_mb") is not None: info[bi]["rss_mb"]=float(ev["rss_mb"])
    
                finished=[]
                for bi,ar in list(inflight.items()):
                    if not ar.ready(): continue
                    result=ar.get(timeout=0.01)
                    if not (isinstance(result,tuple) and len(result)==5):
                        raise RuntimeError(f"Grid trace worker contract violation for block {bi}")
                    rbi,lab,st,arc,meta=result
                    if int(rbi)!=int(bi): raise RuntimeError(f"Grid trace block mismatch: expected {bi}, got {rbi}")
                    i0,i1=ranges[bi]; idx=np.asarray(rem[i0:i1],dtype=np.int64)
                    if len(lab)!=len(idx): raise RuntimeError(f"Grid trace block {bi}: returned {len(lab)} labels for {len(idx)} points")
                    labels[idx]=lab; steps[idx]=st; arcs[idx]=arc
                    meta=dict(meta or {}); meta.update({"block_id":int(bi),"checkpoint_reused":False})
                    if bool(getattr(args,"qtaim_trace_checkpoint",True)):
                        _qtaim_atomic_save_trace_checkpoint(args,bi,i0,i1,idx,coords[idx],lab,st,arc,meta,level)
                        meta["checkpoint_persisted"]=True
                    stage_reports.append(meta); completed_blocks[bi]=meta; finished.append(bi)
                    bt=float(meta.get("wall_seconds",0.0) or 0.0)
                    if np.isfinite(bt) and bt>0: block_times.append(bt)
                    completed_points+=len(idx)
                    _qtaim_release_memory("parallel-trace-block")
                    if next_pos<len(pending):
                        submit(pending[next_pos]); next_pos+=1
                for bi in finished:
                    inflight.pop(bi,None); info.pop(bi,None)
    
                now=time.perf_counter()
                _qtaim_trace_live_state_write(progress_state)
                with _QTAIM_PROGRESS_LOCK:
                    progress_state["completed"]=len(completed_blocks); progress_state["completed_points"]=completed_points
                    progress_state["block_times"]=list(block_times); progress_state["inflight"]=dict(inflight); progress_state["info"]={k:dict(v) for k,v in info.items()}
                if now-last_progress>=progress_s:
                    _qtaim_trace_emit_progress(args,len(completed_blocks),total_blocks,completed_points,total_points,start_time,block_times,inflight)
                    last_progress=now
                stale=[]
                warn_repeat=max(5.0,float(getattr(args,"qtaim_trace_watchdog_repeat_seconds",60.0)))
                for bi,inf in info.items():
                    elapsed=now-inf["submit_time"]; silence=now-inf["last_heartbeat"]
                    if watchdog>0 and elapsed>=watchdog and silence>=watchdog:
                        stale.append((bi,elapsed,silence,inf))
                for bi,elapsed,silence,inf in stale:
                    last_w=float(inf.get("last_watchdog_log",0.0) or 0.0)
                    if (now-last_w)>=warn_repeat:
                        inf["last_watchdog_log"]=now
                        hb_state = "no heartbeat received yet" if inf.get("pid") is None else f"pid={inf.get('pid')}"
                        _qtaim_trace_watchdog_record(
                            f"GRID TRACE long task: block={bi} points={inf['npoints']} elapsed={elapsed:.1f}s "
                            f"{hb_state} steps_estimate={inf.get('steps',0)} "
                            f"RSS={inf.get('rss_mb',float('nan')):.1f}MB heartbeat_silence={silence:.1f}s",
                            terminal=bool(getattr(args,"qtaim_trace_watchdog_terminal_warnings",False)))
                if timeout>0:
                    offenders=[]
                    for bi,inf in info.items():
                        elapsed=now-inf["submit_time"]
                        # A live worker reporting thousands of RK steps is slow but not
                        # necessarily hung.  Extend its deadline proportionally only while
                        # heartbeats are current.  A silent worker still receives the base timeout.
                        steps_live=int(inf.get("steps",0) or 0)
                        silence=now-float(inf.get("last_heartbeat",inf["submit_time"]))
                        dynamic_timeout=timeout
                        if steps_live>=progress_step_threshold and silence<watchdog:
                            dynamic_timeout=max(timeout, timeout*(1.0+progress_grace_factor*(steps_live/progress_step_threshold)))
                        if elapsed>=dynamic_timeout:
                            offenders.append((bi,elapsed,inf,dynamic_timeout))
                    if offenders:
                        bi,elapsed,inf,dynamic_timeout=offenders[0]
                        log(f"GRID TRACE TIMEOUT: block={bi} points={inf['npoints']} elapsed={elapsed:.1f}s "
                            f"worker_pid={inf.get('pid')} steps_estimate={inf.get('steps',0)} deadline={dynamic_timeout:.1f}s; completed checkpoints preserved","FATAL")
                        raise RuntimeError(f"Grid trace block timeout after {elapsed:.1f}s (block={bi}); restart will resume completed blocks")
                if inflight: time.sleep(0.10)
    finally:
        # Stop the independent renderer before clearing the final dashboard line.
        _qtaim_trace_progress_monitor_stop()
        # Never leave an in-place dashboard stranded on the terminal after an
        # exception, worker failure, timeout, or contract violation.
        _qtaim_trace_terminal_progress_end()
    wall=time.perf_counter()-start_time
    unres=int(np.count_nonzero(labels[rem] < 0)) if len(rem) else 0
    rem_steps=np.asarray(steps[rem],dtype=float) if len(rem) else np.zeros(0)
    manifest={"schema":"qtaim-grid-trace-manifest-v1","level":level,"total_blocks":total_blocks,
              "completed_blocks":len(completed_blocks),"completed_points":int(completed_points),
              "total_points":total_points,"checkpoint_dir":str(_qtaim_trace_checkpoint_dir(args,level)),
              "worker_count":workers,"block_wall_seconds":[float(x) for x in block_times],"wall_seconds":wall}
    _qtaim_trace_write_manifest(args,level,manifest)
    _qtaim_trace_emit_progress(args,len(completed_blocks),total_blocks,completed_points,total_points,start_time,block_times,{},None)
    log(f"GRID TRACE COMPLETE: wall={wall:.3f}s blocks={total_blocks} points={completed_points}/{total_points} "
        f"unresolved={unres} mean_steps={float(np.mean(rem_steps)) if rem_steps.size else 0.0:.1f} "
        f"p95_steps={float(np.quantile(rem_steps,0.95)) if rem_steps.size else 0.0:.1f} "
        f"max_steps={int(np.max(rem_steps,initial=0)) if rem_steps.size else 0}","PARALLEL")
    return stage_reports,manifest

def _qtaim_worker_grid_scalar(payload):
    """Worker task: rho on a block of points."""
    bi, pts, screen_plan = payload
    arr = np.asarray(pts, float)
    non0tab = _qtaim_make_non0tab(_QTAIM_WORKER_FIELD.mol, arr, _QTAIM_WORKER_ARGS) if bool(screen_plan.get("enabled", False)) else None
    try:
        rho = _QTAIM_WORKER_FIELD.scalar_value(arr, non0tab=non0tab)
    except TypeError:
        rho = _QTAIM_WORKER_FIELD.scalar_value(arr)
        non0tab = None
    return int(bi), np.asarray(rho, float).ravel(), {
        "pid": int(os.getpid()), "npoints": int(len(arr)),
        "peak_rss_mb": float(_worker_peak_rss_mb()),
        "screening_used": bool(non0tab is not None),
    }


def _qtaim_parallel_grid_scalar_prepass(field, coords, args):
    """Evaluate only rho on the quadrature grid.

    This is deliberately separated from the gradient stage.  Rodriguez et al.
    exploit the cellular structure of an atom-centered grid to avoid expensive
    free-space gradient tracing for already classifiable points; evaluating rho
    first extends that idea by making the tail/error screening decision before
    paying for gradient AO derivatives.  Exact gradient tracing is still used
    for the unresolved boundary layer.
    """
    coords = np.asarray(coords, float)
    n = len(coords)
    if n == 0:
        return np.empty(0, float), {"workers": 0, "backend": "empty", "wall_seconds": 0.0, "blocks": 0, "block_size": 0}
    # rho needs only first derivatives/value-level AO evaluation in the current field
    # implementations, so use a larger block and smaller memory estimate than the
    # gradient/Hessian prepass.  AO screening remains independently auditable.
    bpp = max(1024, int(getattr(args, "qtaim_grid_rho_first_bytes_per_point", 4096)))
    usable = _qtaim_usable_qtaim_cpu_slots(args)
    frac = float(getattr(args, "qtaim_grid_gradient_cpu_fraction", getattr(args, "qtaim_cpu_fraction", 1.0)))
    target = max(1, int(math.ceil(frac * usable)))
    cap = int(getattr(args, "qtaim_max_workers", 0)) or usable
    requested = max(1, min(target, cap, n))
    mem = _qtaim_memory_residency_model(args, requested, "grid-derivatives")
    # rho-only blocks are intentionally larger than derivative blocks, while the
    # worker count remains governed by the same stage memory guard.
    desired = int((max(64.0, float(mem["worker_slot_mb"])) * 0.70 * 2**20) / bpp)
    lo = max(1024, int(getattr(args, "qtaim_grid_rho_first_block_min", 4096)))
    hi = max(lo, int(getattr(args, "qtaim_grid_rho_first_block_max", 65536)))
    bsz = max(lo, min(desired, hi, n))
    ranges = [(i, min(i + bsz, n)) for i in range(0, n, bsz)]
    workers = _qtaim_auto_workers(args, len(ranges), stage="grid-derivatives")
    use_parallel = bool(getattr(args, "qtaim_grid_rho_first_parallel", True) and workers > 1 and _qtaim_pool_allowed())
    screening_enabled = bool(getattr(args, "qtaim_grid_ao_screening", True)) and (
        int(getattr(getattr(field, "mol", None), "nbas", 0)) >= int(getattr(args, "qtaim_grid_ao_screening_min_nbas", 16))
        and n >= int(getattr(args, "qtaim_grid_ao_screening_min_points", 2048))
    )
    payloads = [(bi, coords[i0:i1], {"enabled": screening_enabled}) for bi, (i0, i1) in enumerate(ranges)]
    rho = np.empty(n, float)
    reports = []
    t0 = time.perf_counter()
    backend = "processes" if use_parallel else "serial"
    if use_parallel:
        try:
            with _QTAIMPoolGuard(field, np.empty((0, 3)), args, workers, "grid-rho-prepass") as pool:
                for bi, rr, meta in pool.imap_unordered(_qtaim_worker_grid_scalar, payloads, max(1, int(getattr(args, "qtaim_parallel_chunksize", 1)))):
                    i0, i1 = ranges[bi]
                    rho[i0:i1] = rr
                    reports.append(meta)
        except Exception as exc:
            msg=f"QTAIM rho-first parallel prepass failed: {type(exc).__name__}: {exc}"
            if bool(getattr(args,"strict",True)) and "HDF5" in str(exc):
                fail(msg)
            log(msg + "; reverting serial", "WARN")
            backend = "serial-fallback"
            for bi, (i0, i1) in enumerate(ranges):
                arr = coords[i0:i1]
                non0tab = _qtaim_make_non0tab(field.mol, arr, args) if screening_enabled else None
                try:
                    rr = field.scalar_value(arr, non0tab=non0tab)
                except TypeError:
                    rr = field.scalar_value(arr)
                rho[i0:i1] = np.asarray(rr, float).ravel()
    else:
        for bi, (i0, i1) in enumerate(ranges):
            arr = coords[i0:i1]
            non0tab = _qtaim_make_non0tab(field.mol, arr, args) if screening_enabled else None
            try:
                rr = field.scalar_value(arr, non0tab=non0tab)
            except TypeError:
                rr = field.scalar_value(arr)
            rho[i0:i1] = np.asarray(rr, float).ravel()
    if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8):
        raise FloatingPointError("Non-finite or strongly negative reconstructed electron density in rho-first grid prepass")
    meta = {
        "workers": int(workers if use_parallel else 1),
        "backend": backend,
        "blocks": int(len(ranges)),
        "block_size": int(bsz),
        "wall_seconds": float(time.perf_counter() - t0),
        "ao_screening": screening_enabled,
        "task_reports": reports,
        "screened_equivalence": None,
    }
    # The rho-only stage has no derivative equivalence obligation.  Validate its
    # screened/unscreened numerical identity on a tiny independent sample.
    if screening_enabled:
        m = min(n, int(getattr(args, "qtaim_grid_gradient_equivalence_points", 32)))
        rr0 = np.asarray(field.scalar_value(coords[:m]), float).ravel()
        rr1 = np.asarray(rho[:m], float).ravel()
        diff = float(np.max(np.abs(rr0 - rr1))) if m else 0.0
        scale = max(1.0, float(np.max(np.abs(rr0))) if m else 1.0)
        tol = max(1e-12, 512 * np.finfo(float).eps * scale)
        meta["screened_equivalence"] = {"points": int(m), "max_abs_difference": diff, "tolerance": tol, "PASS": bool(diff <= tol)}
        if args.strict and not meta["screened_equivalence"]["PASS"]:
            fail(f"rho-first screened/unscreened equivalence failed: rho={diff:.3e} tol={tol:.3e}")
    args._qtaim_grid_rho_first_runtime = dict(meta)
    return rho, meta


def _qtaim_worker_grid_gradient(payload):
    """Worker task: rho and grad rho on a block of points."""
    bi,pts,screen_plan=payload
    arr=np.asarray(pts,float)
    non0tab=_qtaim_make_non0tab(_QTAIM_WORKER_FIELD.mol,arr,_QTAIM_WORKER_ARGS) if bool(screen_plan.get("enabled",False)) else None
    try:
        rho,grad=_QTAIM_WORKER_FIELD.gradient_values(arr,non0tab=non0tab)
    except TypeError:
        rho,grad=_QTAIM_WORKER_FIELD.gradient_values(arr)
        non0tab=None
    return int(bi),np.asarray(rho,float),np.asarray(grad,float),{
        "pid":int(os.getpid()),"npoints":int(len(arr)),"peak_rss_mb":float(_worker_peak_rss_mb()),
        "screening_used":bool(non0tab is not None)
    }

def _qtaim_parallel_grid_gradient_prepass(field, coords, args):
    """Evaluate rho/gradient prepass with audited AO screening and process parallelism."""
    coords=np.asarray(coords,float)
    n=len(coords)
    if n==0:
        return np.empty(0,float),np.empty((0,3),float),{"workers":0,"backend":"empty","wall_seconds":0.0}
    if getattr(field,"mol",None) is not None:
        ctx = _qtaim_get_grid_execution_context(
            int(getattr(args,"_qtaim_current_grid_level",getattr(args,"grid_level",6))),
            n, getattr(field,"mol",None), args
        )
        bsz=int(ctx["block_size"])
    else:
        workers_hint=max(1,_qtaim_auto_workers(args,n,stage="grid-derivatives"))
        bsz=_qtaim_dynamic_trace_block_size(args,n,workers_hint)
        ctx={"level":int(getattr(args,"_qtaim_current_grid_level",getattr(args,"grid_level",6))),
             "points":int(n),"block_size":int(bsz),"ao_screening":False}
    ranges=[(i,min(i+bsz,n)) for i in range(0,n,bsz)]
    workers=_qtaim_auto_workers(args,len(ranges),stage="grid-derivatives")
    if int(ctx.get("effective_workers",workers)) != workers:
        # Refresh the same-level context with the actual task count.
        ctx = _qtaim_get_grid_execution_context(
            int(getattr(args,"_qtaim_current_grid_level",getattr(args,"grid_level",6))),
            n, getattr(field,"mol",None), args, requested_workers=workers
        )
        bsz=int(ctx["block_size"])
        ranges=[(i,min(i+bsz,n)) for i in range(0,n,bsz)]
        workers=_qtaim_auto_workers(args,len(ranges),stage="grid-derivatives")
    use_parallel=bool(getattr(args,"qtaim_grid_gradient_parallel",True) and workers>1 and _qtaim_pool_allowed())
    rho=np.empty(n,float); grad=np.empty((n,3),float); t0=time.perf_counter()
    backend="processes" if use_parallel else "serial"
    screening_enabled=bool(ctx.get("ao_screening", False))
    screening_probe=_qtaim_grid_ao_screen_equivalence_probe(field,getattr(field,"mol",None),coords,args) if screening_enabled else {"enabled":False,"reason":"screening_not_active"}
    args._qtaim_grid_ao_screening_equivalence=screening_probe
    if args.strict and screening_enabled and bool(screening_probe.get("enabled",False)) and not bool(screening_probe.get("PASS",False)):
        fail(f"Grid AO-screening equivalence probe failed before production prepass: {screening_probe}")
    payloads=[(bi,coords[i0:i1],{"enabled":screening_enabled}) for bi,(i0,i1) in enumerate(ranges)]
    task_reports=[]
    if use_parallel:
        try:
            with _QTAIMPoolGuard(field,np.empty((0,3)),args,workers,"grid-gradient-prepass") as pool:
                for bi,rr,gg,meta in pool.imap_unordered(_qtaim_worker_grid_gradient,payloads,max(1,int(getattr(args,"qtaim_parallel_chunksize",1)))):
                    i0,i1=ranges[bi]; rho[i0:i1]=rr.ravel(); grad[i0:i1]=gg; task_reports.append(meta)
        except Exception as exc:
            msg=f"QTAIM grid-gradient parallel prepass failed: {type(exc).__name__}: {exc}"
            if bool(getattr(args,"strict",True)) and "HDF5" in str(exc):
                fail(msg)
            log(msg + "; reverting serial", "WARN")
            backend="serial-fallback"
            for bi,(i0,i1) in enumerate(ranges):
                arr=coords[i0:i1]
                non0tab=_qtaim_make_non0tab(field.mol,arr,args) if screening_enabled else None
                try:
                    rr,gg=field.gradient_values(arr,non0tab=non0tab)
                except TypeError:
                    rr,gg=field.gradient_values(arr)
                rho[i0:i1]=rr.ravel(); grad[i0:i1]=gg
    else:
        for bi,(i0,i1) in enumerate(ranges):
            arr=coords[i0:i1]; non0tab=_qtaim_make_non0tab(field.mol,arr,args) if screening_enabled else None
            try:
                rr,gg=field.gradient_values(arr,non0tab=non0tab)
            except TypeError:
                rr,gg=field.gradient_values(arr)
            rho[i0:i1]=rr.ravel(); grad[i0:i1]=gg
    worker_rss_telemetry=_qtaim_update_worker_rss_telemetry(args,"grid-derivatives",task_reports)
    # Independent unscreened-vs-screened check on the actual field path. This is a strict
    # representation test, not a scientific convergence tolerance.
    if screening_enabled:
        m=min(n,int(getattr(args,"qtaim_grid_gradient_equivalence_points",32)))
        rr0,gg0=field.gradient_values(coords[:m])
        rr0=np.asarray(rr0).ravel(); gg0=np.asarray(gg0)
        rr1=np.asarray(rho[:m]).ravel(); gg1=np.asarray(grad[:m])
        dr=float(np.max(np.abs(rr0-rr1))) if m else 0.0; dg=float(np.max(np.abs(gg0-gg1))) if m else 0.0
        rs=max(1.0,float(np.max(np.abs(rr0))) if m else 1.0); gs=max(1.0,float(np.max(np.abs(gg0))) if m else 1.0)
        tr=max(1e-12,512*np.finfo(float).eps*rs); tg=max(1e-12,1024*np.finfo(float).eps*gs)
        if args.strict and (dr>tr or dg>tg or not np.isfinite(dr) or not np.isfinite(dg)):
            fail(f"Grid screened/unscreened production equivalence failed: rho={dr:.3e}/{tr:.3e} gradient={dg:.3e}/{tg:.3e}")
        args._qtaim_grid_gradient_screening_runtime={"enabled":True,"points":int(m),"rho_diff":dr,"gradient_diff":dg,"rho_tol":tr,"gradient_tol":tg}
    else:
        args._qtaim_grid_gradient_screening_runtime={"enabled":False,"reason":"screening_not_active"}
    meta={"workers":int(workers if use_parallel else 1),"backend":backend,"blocks":int(len(ranges)),"block_size":int(bsz),"wall_seconds":float(time.perf_counter()-t0),"ao_screening":screening_enabled,"screening_probe":dict(screening_probe),"screening_runtime":dict(getattr(args,"_qtaim_grid_gradient_screening_runtime",{}) or {}),"task_reports":task_reports,"worker_rss_telemetry":dict(worker_rss_telemetry)}
    args._qtaim_grid_gradient_runtime=dict(meta)
    return rho,grad,meta


def _qtaim_discrete_ascent_seed_cache(coords, rho, labels, knn, knn_dist, args, stage="pre_recovery"):
    """Fast monotone graph-path resolver for unresolved grid nodes.

    Scientific basis: the grid-based Bader/QCT algorithms of Tang-Sanville-Henkelman
    terminate ascent paths when they reach already assigned nodes; Chevreau-Pilmé
    similarly order points by scalar value and exploit higher-density neighbors.
    Here the grid is irregular (PySCF atom-centered quadrature), so this is NOT treated
    as a standalone exact topological method. It is a conservative accelerator only:

      1. follow the steepest *discrete* higher-density KNN edge;
      2. require monotone density ascent and bounded hop geometry;
      3. accept only if the path reaches an authoritative labeled seed;
      4. require endpoint same-basin consensus or two independent ascent choices to
         converge to the same label;
      5. optionally RK45-validate a deterministic sample of accepted paths.

    Ambiguous paths remain unresolved and continue to the authoritative continuous
    recovery solver. Because density strictly increases along accepted edges, cycles
    are impossible and path compression gives near-linear work in the number of
    unresolved nodes and KNN edges.
    """
    if not bool(getattr(args, "qtaim_discrete_ascent_seed_cache", True)):
        return {"enabled": False, "stage": stage, "accepted": 0}
    rho=np.asarray(rho, float); labels=np.asarray(labels)
    knn=np.asarray(knn); knn_dist=np.asarray(knn_dist, float)
    n=len(labels)
    unresolved=np.flatnonzero((labels<0)&(labels!=-3))
    if len(unresolved)==0:
        return {"enabled": True, "stage": stage, "accepted": 0, "unresolved_before": 0, "unresolved_after": 0}
    kpaths=max(1,min(2,int(getattr(args,"qtaim_discrete_ascent_top_paths",2))))
    max_hops=max(4,int(getattr(args,"qtaim_discrete_ascent_max_hops",256)))
    dcomp=max(0.0,float(getattr(args,"qtaim_discrete_ascent_dcomp_bohr",0.40)))
    hop_factor=max(1.0,float(getattr(args,"qtaim_discrete_ascent_max_hop_factor",2.75)))
    eps=max(0.0,float(getattr(args,"qtaim_discrete_ascent_density_eps",1e-14)))
    end_cons=max(1,int(getattr(args,"qtaim_discrete_ascent_min_endpoint_consensus",3)))

    # Build the directed steepest-discrete-ascent choices once.  Score is density
    # increase per unit geometric distance; ties are deterministic by KNN order.
    next1=np.full(n,-1,np.int32)
    next2=np.full(n,-1,np.int32)
    for i0 in unresolved:
        i=int(i0)
        ns=np.asarray(knn[i],dtype=np.int64)
        ds=np.asarray(knn_dist[i],dtype=np.float64)
        valid=(ns>=0)&(ns<n)&(ns!=i)&np.isfinite(ds)&(ds>1e-12)&np.isfinite(rho[ns])&(rho[ns]>rho[i]+eps)
        if not np.any(valid):
            continue
        cand=np.flatnonzero(valid)
        slope=(rho[ns[cand]]-rho[i])/ds[cand]
        # Reject jumps grossly larger than the local KNN spacing.  This prevents
        # crossing an entire basin wall just because a distant node has slightly
        # higher density.
        local=float(np.median(ds[valid])) if np.any(valid) else 0.0
        max_hop=hop_factor*max(local,1e-8)
        cand=cand[ds[cand] <= max_hop]
        if cand.size==0:
            continue
        slope=(rho[ns[cand]]-rho[i])/ds[cand]
        order=np.argsort(-slope,kind="mergesort")
        next1[i]=int(ns[cand[order[0]]])
        if kpaths>1 and len(order)>1:
            next2[i]=int(ns[cand[order[1]]])

    def endpoint_consensus(node):
        ns=np.atleast_1d(knn[node]).astype(np.int64,copy=False)
        labs=labels[ns]
        labs=labs[labs>=0]
        if labs.size==0:
            return None,0
        vals,cnt=np.unique(labs,return_counts=True)
        j=int(np.argmax(cnt))
        return int(vals[j]),int(cnt[j])

    memo=np.full(n,-2,np.int32)  # -2 unknown, -1 dead/ambiguous, >=0 basin label
    memo[labels>=0]=labels[labels>=0].astype(np.int32)
    memo[labels==-3]=-3
    accepted=[]; path_hops=[]; path_arcs=[]; dead=ambiguous=no_seed=0
    chosen_next = {}
    accepted_initial_count = 0

    # Descending-density order means any monotone path target has already had a
    # chance to acquire an authoritative label before the source is processed.
    order_unres=unresolved[np.argsort(np.nan_to_num(rho[unresolved],nan=-np.inf),kind="mergesort")[::-1]]

    def follow(start, which):
        cur=int(start); path=[]; dist=0.0; seen=set()
        for hop in range(max_hops):
            if cur<0 or cur>=n:
                return None,path,dist,"invalid"
            if memo[cur]>=0:
                return int(memo[cur]),path,dist,"seed"
            if memo[cur] in (-1,-3):
                return None,path,dist,"dead"
            if cur in seen:
                return None,path,dist,"cycle"
            seen.add(cur); path.append(cur)
            nxt=int(next1[cur] if which==1 else next2[cur])
            if nxt<0:
                return None,path,dist,"no_higher"
            step=float(knn_dist[cur, np.flatnonzero(knn[cur]==nxt)[0]]) if np.any(knn[cur]==nxt) else 0.0
            if not np.isfinite(step) or step<=0.0:
                return None,path,dist,"bad_step"
            dist += step
            cur=nxt
        return None,path,dist,"max_hops"

    for i0 in order_unres:
        i=int(i0)
        if labels[i]>=0 or labels[i]==-3 or memo[i]>=0:
            continue
        results=[]
        for which in range(1,kpaths+1):
            if which==2 and next2[i]<0:
                continue
            lab,path,dist,status=follow(i,which)
            results.append((lab,path,dist,status))
        valid_results=[r for r in results if r[0] is not None and r[2]>=dcomp]
        chosen=None
        if len(valid_results)>=2 and valid_results[0][0]==valid_results[1][0]:
            chosen=valid_results[0]
        elif (not bool(getattr(args, "qtaim_discrete_ascent_require_dual_path", True))
              and len(valid_results)>=1):
            lab,path,dist,status=valid_results[0]
            # Optional legacy one-path acceptance, explicitly disabled by default
            # because a single KNN edge can straddle an IAS on an irregular grid.
            endpoint=path[-1] if path else i
            e_lab,e_cnt=endpoint_consensus(endpoint)
            if e_lab==lab and e_cnt>=end_cons:
                chosen=(lab,path,dist,status)
        if chosen is None:
            # Mark only the source as ambiguous for this pass; descendants are still
            # allowed to become resolved later via a separately processed path.
            if any(r[0] is None for r in results): no_seed += 1
            else: ambiguous += 1
            continue
        lab,path,dist,status=chosen
        # Keep every traversed edge for cheap continuous-gradient validation.
        if len(path) >= 2:
            for _a, _b in zip(path[:-1], path[1:]):
                chosen_next[int(_a)] = int(_b)
        for node in path:
            if memo[node] < 0:
                memo[node]=int(lab)
                labels[node]=int(lab)
                accepted.append(int(node))
                path_hops.append(len(path))
                path_arcs.append(float(dist))
        
    # Deterministic independent RK45 validation sample.  Only points that were
    # assigned by this accelerator are validated; a mismatch invalidates that node
    # and leaves it for authoritative recovery on the next pass.
    accepted_initial_count = int(len(set(accepted)))
    # Cheap full-set gradient-direction gate. This is not an independent basin
    # assignment; it is an algebraic sanity filter on every accepted discrete edge.
    # It costs vectorized gradient evaluation once instead of RK45 for every node.
    gradient_gate = {"enabled":False,"checked":0,"rejected":0,"dependency_quarantine_nodes":0,"cosine_min":float(getattr(args,"qtaim_discrete_ascent_gradient_cosine_min",0.60))}
    if bool(getattr(args,"qtaim_discrete_ascent_gradient_gate",True)) and accepted and chosen_next:
        try:
            acc_idx=np.asarray(sorted(set(accepted)),dtype=np.int64)
            nxt_idx=np.asarray([chosen_next.get(int(i),-1) for i in acc_idx],dtype=np.int64)
            valid_pair=(nxt_idx>=0)&(nxt_idx<len(coords))
            if np.any(valid_pair):
                rr,gg=_ias_gradient_values(getattr(args,"_qtaim_graph_validation_field",None),coords[acc_idx[valid_pair]],args)
                disp=coords[nxt_idx[valid_pair]]-coords[acc_idx[valid_pair]]; gn=np.linalg.norm(np.asarray(gg,float),axis=1); dn=np.linalg.norm(disp,axis=1)
                cosv=np.sum(np.asarray(gg,float)*disp,axis=1)/np.maximum(gn*dn,1e-30)
                gate=np.isfinite(cosv)&(gn>1e-14)&(dn>1e-12)&(cosv>=float(getattr(args,"qtaim_discrete_ascent_gradient_cosine_min",0.60)))
                gradient_gate.update({"enabled":True,"checked":int(len(acc_idx[valid_pair])),"rejected":int(np.count_nonzero(~gate)),"mean_cosine":float(np.nanmean(cosv)) if len(cosv) else float("nan"),"min_cosine":float(np.nanmin(cosv)) if len(cosv) else float("nan")})
                if np.any(~gate):
                    roots=set(int(x) for x in acc_idx[valid_pair][~gate]); reverse_adj={}
                    for parent,child in chosen_next.items(): reverse_adj.setdefault(int(child),[]).append(int(parent))
                    quarantine=set(roots); stack=list(roots)
                    while stack:
                        child=stack.pop()
                        for parent in reverse_adj.get(child,[]):
                            if parent not in quarantine: quarantine.add(parent); stack.append(parent)
                    for bi in quarantine: labels[bi]=-1; memo[bi]=-1
                    accepted=[int(x) for x in accepted if int(x) not in quarantine]
                    gradient_gate["dependency_quarantine_nodes"]=int(len(quarantine)); gradient_gate["dependency_quarantine_roots"]=sorted(roots)
        except Exception as exc:
            gradient_gate["error"]=f"{type(exc).__name__}: {exc}"
            if bool(getattr(args,"strict",False)): fail(f"Discrete-ascent gradient gate failed: {gradient_gate}")
    validation={"enabled":False,"sampled":0,"mismatches":0,"mismatch_indices":[],"invalid_reference_status":0,"dependency_quarantine_nodes":0}
    if bool(getattr(args,"qtaim_discrete_ascent_validate",True)) and accepted:
        validation["enabled"]=True; sample_n=min(len(accepted),max(1,int(getattr(args,"qtaim_discrete_ascent_validate_points",32))))
        sample_ids=np.linspace(0,len(accepted)-1,sample_n,dtype=int); val_field=getattr(args,"_qtaim_graph_validation_field",None); nuclei=getattr(args,"_debug_nuclei",None)
        if val_field is not None and nuclei is not None:
            bad=[]; failures=[]
            for sid in np.unique(sample_ids):
                idx=int(accepted[int(sid)]); r=_trace_one_rk45_diagnostic(val_field,coords[idx],nuclei,args,attractor_radius=float(args.attractor_radius)); status=str(r.get("status","UNKNOWN")); atom=int(r.get("atom",-1)); assigned=int(labels[idx]); validation["sampled"]+=1
                ok_terminal=(status=="NUCLEAR" and atom>=0)
                if (not ok_terminal) and bool(getattr(args,"qtaim_trace_validation_require_terminal_nuclear",True)): failures.append({"index":idx,"status":status,"steps":int(r.get("steps",0))})
                if (not ok_terminal) or atom!=assigned: bad.append(idx)
            validation["mismatches"]=len(bad); validation["mismatch_indices"]=bad; validation["invalid_reference_status"]=len(failures); validation["invalid_reference_examples"]=failures[:32]
            if bad:
                roots=set(int(i) for i in bad); reverse_adj={}
                for parent,child in chosen_next.items(): reverse_adj.setdefault(int(child),[]).append(int(parent))
                quarantine=set(roots); stack=list(roots)
                while stack:
                    child=stack.pop()
                    for parent in reverse_adj.get(child,[]):
                        if parent not in quarantine: quarantine.add(parent); stack.append(parent)
                for idx in quarantine: labels[idx]=-1; memo[idx]=-1
                accepted=[int(i) for i in accepted if int(i) not in quarantine]
                validation["dependency_quarantine_nodes"]=int(len(quarantine)); validation["policy"]="dependency_cone_quarantine"
        else:
            validation["reason"]="validation_field_or_nuclei_unavailable"
    return {
        "enabled":True,
        "stage":stage,
        "accepted":int(len(accepted)),
        "accepted_before_validation":int(accepted_initial_count),
        "gradient_gate":gradient_gate,
        "unresolved_before":int(len(unresolved)),
        "unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3))),
        "dead_or_no_seed":int(no_seed),
        "ambiguous":int(ambiguous),
        "max_hops":int(max_hops),
        "dcomp_bohr":float(dcomp),
        "hop_factor":float(hop_factor),
        "path_hops_mean":float(np.mean(path_hops)) if path_hops else 0.0,
        "path_hops_max":int(max(path_hops)) if path_hops else 0,
        "path_arc_mean":float(np.mean(path_arcs)) if path_arcs else 0.0,
        "validation":validation,
        "method":"monotone_discrete_steepest_ascent_path_memoization",
    }


def _qtaim_silvi_density_ordered_propagation(coords, rho, labels, knn, knn_dist, args):
    """Density-ordered higher-neighbor propagation following Silvi/TopMod.

    Points are processed from high to low density. An unassigned point is assigned
    when every qualifying higher-density nearest neighbour is already assigned to
    the same attractor. Remaining points are boundary candidates for off-grid tracing.
    """
    rho=np.asarray(rho,float); labels=np.asarray(labels)
    unresolved=np.flatnonzero((labels<0)&(labels!=-3))
    if len(unresolved)==0:
        return {"enabled":True,"accepted":0,"rounds":0,"unresolved_before":0,"unresolved_after":0,"method":"silvi_density_ordered_higher_neighbor"}
    eps=max(0.0,float(getattr(args,"qtaim_graph_rescue_density_eps",1e-14)))
    min_h=max(1,int(getattr(args,"qtaim_graph_rescue_min_higher",1)))
    max_rounds=max(1,int(getattr(args,"qtaim_cellular_max_rounds",64)))
    order=unresolved[np.argsort(np.nan_to_num(rho[unresolved],nan=-np.inf),kind="mergesort")[::-1]]
    total=0; by_round=[]
    for rr in range(max_rounds):
        gain=0
        for i0 in order:
            i=int(i0)
            if labels[i]>=0 or labels[i]==-3: continue
            ns=np.asarray(knn[i],dtype=np.int64); ds=np.asarray(knn_dist[i],dtype=float)
            keep=(ns>=0)&(ns<len(labels))&(ns!=i)&np.isfinite(ds)&(ds>1e-12)&np.isfinite(rho[ns])&(rho[ns]>rho[i]+eps)
            ns=ns[keep]
            if len(ns)<min_h: continue
            labs=np.asarray(labels[ns],dtype=np.int32)
            if np.any(labs<0) or not np.all(labs==labs[0]): continue
            labels[i]=int(labs[0]); gain+=1
        by_round.append(int(gain)); total+=gain
        log(f"QTAIM Silvi density-ordered propagation round={rr+1} accepted={gain} unresolved_after={int(np.count_nonzero((labels<0)&(labels!=-3)))}","PARALLEL")
        if gain==0: break
    return {"enabled":True,"accepted":int(total),"rounds":len(by_round),"accepted_by_round":by_round,
            "unresolved_before":int(len(unresolved)),"unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3))),
            "method":"silvi_density_ordered_higher_neighbor",
            "criterion":"all_higher_density_KNN_neighbors_same_authoritative_attractor"}


def _qtaim_silvi_dcomp_capture_candidate(x, x0, rho_value, grad, args, seed_tree=None, seed_coords=None, seed_labels=None, seed_rho=None):
    """Silvi Dcomp capture using nearby already-assigned grid neighbours.

    Dcomp is the travelled off-grid distance before the current trajectory point
    is tested for capture. The published criterion is neighbour assignment to the
    same basin; no additional density-order or gradient-cosine gate is imposed.
    """
    tree=seed_tree if seed_tree is not None else getattr(args,"_qtaim_seed_tree",None)
    sc=seed_coords if seed_coords is not None else getattr(args,"_qtaim_seed_coords",None)
    sl=seed_labels if seed_labels is not None else getattr(args,"_qtaim_seed_labels",None)
    if tree is None or sc is None or sl is None or len(sc)==0:
        return None
    dcomp=max(0.0,float(getattr(args,"qtaim_graph_rescue_dcomp_bohr",0.40)))
    if float(np.linalg.norm(np.asarray(x,float)-np.asarray(x0,float))) < dcomp:
        return None
    k=max(1,min(int(getattr(args,"qtaim_trace_seed_capture_k",8)),len(sc)))
    radius=max(float(getattr(args,"qtaim_trace_seed_capture_radius",0.45)),1e-3)
    try:
        dd,ii=tree.query(np.asarray(x,float),k=k,distance_upper_bound=radius)
    except Exception:
        return None
    dd=np.atleast_1d(np.asarray(dd,float))
    ii=np.atleast_1d(np.asarray(ii,np.int64))
    labels_seen=[]
    for d,j in zip(dd,ii):
        if np.isfinite(d) and 0<=j<len(sc):
            lab=int(sl[j])
            if lab>=0:
                labels_seen.append(lab)
    min_cons=max(1,int(getattr(args,"qtaim_discrete_ascent_min_endpoint_consensus",1)))
    if len(labels_seen)<min_cons:
        return None
    if len(set(labels_seen))!=1:
        return None
    return {
        "label":int(labels_seen[0]),
        "same_label_neighbors":int(len(labels_seen)),
        "method":"silvi_offgrid_dcomp_capture",
        "dcomp_bohr":dcomp,
    }


def _classify_published_grid(field,mol,args,coords,weights):
    """Hybrid off-grid/cellular basin assignment inspired by Rodríguez and Chevreau.

    The expensive free-space gradient ascent is reserved for points close to basin
    boundaries. Trust-sphere points, high-density cellular points with unanimous
    already-assigned higher-density neighbors, and low-contribution tail points are
    resolved without a full trajectory trace.
    """
    nuclei=mol.atom_coords(); args._debug_nuclei=np.asarray(nuclei,float)
    coords=np.asarray(coords,float); weights=np.asarray(weights,float)
    labels=np.full(len(coords),-1,np.int32); steps=np.zeros(len(coords),np.int32); arcs=np.zeros(len(coords),float)
    # Performance-critical design: evaluate scalar density first, then defer expensive
    # AO derivative/gradient evaluation until after scalar tail screening and cellular
    # propagation.  The exact off-grid basin trace still evaluates the gradient at
    # every integration step for points that remain unresolved.
    if bool(getattr(args,"qtaim_grid_rho_first",True)):
        rho,rho_meta=_qtaim_parallel_grid_scalar_prepass(field,coords,args)
        args._qtaim_grid_rho_first_runtime=dict(rho_meta)
        grad=None
    else:
        rho,grad,gradient_meta=_qtaim_parallel_grid_gradient_prepass(field,coords,args)
        args._qtaim_grid_gradient_runtime=dict(gradient_meta)
    screened=np.zeros(len(coords),bool); screen_bound=0.0; moment_bound=0.0
    if bool(getattr(args,"qtaim_tail_screening",True)):
        contrib=np.abs(weights*rho); rnorm=np.linalg.norm(coords,axis=1); moment=np.abs(weights*rho)*(1.0+rnorm+rnorm*rnorm)
        # Scalar-only tail certificate: the discarded electron and first/second
        # moment contribution is explicitly bounded.  A gradient test is not needed
        # for this numerical integration error bound; gradient tracing remains exact
        # on every non-screened point.
        cand=np.isfinite(contrib)&np.isfinite(moment)&(rho>=0.0)
        order=np.flatnonzero(cand)[np.argsort(contrib[cand]+moment[cand])]
        eb=0.0; mb=0.0; maxe=float(args.qtaim_tail_electron_budget); maxm=float(args.qtaim_tail_moment_budget)
        for idx in order:
            e=float(contrib[idx]); m=float(moment[idx])
            if eb+e<=maxe and mb+m<=maxm:
                screened[idx]=True; eb+=e; mb+=m
        screen_bound=eb; moment_bound=mb
        labels[screened]=-3
    trust_radii=_compute_atomic_trust_radii(field,mol,args)
    # Certified trust-sphere assignments.
    dmat=np.linalg.norm(coords[:,None,:]-nuclei[None,:,:],axis=2)
    within=dmat <= np.asarray(trust_radii)[None,:]
    uniq=(np.sum(within,axis=1)==1)&(~screened)
    if np.any(uniq): labels[uniq]=np.argmax(within[uniq],axis=1).astype(np.int32)

    pending=np.flatnonzero(labels<0)
    pending=pending[labels[pending]!=-3]
    # Vectorized cellular propagation.  The previous implementation iterated in
    # Python over ~10^5 points in density order, which made the parent process
    # saturate one CPU while the pool had not even started.  We instead perform
    # conservative fixed-point rounds using only labels from the previous round.
    cellular_assigned=np.zeros(len(coords),dtype=bool)
    cellular_rounds=0
    if str(getattr(args,"qtaim_grid_assignment_mode","hybrid_offgrid")) in {"hybrid_offgrid","legacy"} and len(pending):
        tree=cKDTree(coords); k=min(max(8,int(args.qtaim_neighbor_count)),max(2,len(coords)))
        kd_req=int(getattr(args,"qtaim_kdtree_workers",1))
        # Avoid nested parallelism: QTAIM owns the process-level CPU budget.
        # cKDTree is therefore explicitly single-threaded unless the user
        # overrides it for an isolated benchmark.
        kd_req=max(1,kd_req)
        try:
            knn_dist,knn=tree.query(coords,k=k,workers=kd_req)
            log(f"QTAIM cKDTree neighbor query: k={k} workers={kd_req} backend={'single-threaded' if kd_req==1 else 'native-SciPy-parallel'}","PARALLEL")
        except TypeError:
            knn_dist,knn=tree.query(coords,k=k)
            log(f"QTAIM cKDTree neighbor query: k={k} workers=1 (SciPy API fallback)","PARALLEL")
        if bool(getattr(args,"qtaim_cellular_vectorized",True)):
            max_rounds=max(1,int(getattr(args,"qtaim_cellular_max_rounds",64)))
            batch=max(512,int(getattr(args,"qtaim_cellular_batch_size",8192)))
            natm=max(1,mol.natm)
            for rrnd in range(max_rounds):
                snapshot=labels.copy()
                unresolved=np.flatnonzero((snapshot<0)&(snapshot!=-3))
                if not len(unresolved): break
                accepted_total=0
                for q0 in range(0,len(unresolved),batch):
                    idx=unresolved[q0:q0+batch]
                    ns=knn[idx]
                    rrho=rho[ns]
                    llab=snapshot[ns]
                    valid=(llab>=0)&(rrho>rho[idx,None]+1e-14)
                    nvalid=np.sum(valid,axis=1)
                    if not np.any(nvalid>=int(args.qtaim_neighbor_min_consensus)):
                        continue
                    votes=np.zeros((len(idx),natm),dtype=np.int16)
                    for aa in range(natm):
                        votes[:,aa]=np.sum(valid&(llab==aa),axis=1)
                    best=np.argmax(votes,axis=1)
                    best_count=votes[np.arange(len(idx)),best]
                    frac_vote=best_count/np.maximum(nvalid,1)
                    win=(valid&(llab==best[:,None]))
                    dsel=np.where(win,knn_dist[idx],-np.inf)
                    dmax=np.max(dsel,axis=1)
                    local_nn=np.median(knn_dist[idx,1:] if knn_dist.shape[1]>1 else knn_dist[idx],axis=1)
                    take=(nvalid>=int(args.qtaim_neighbor_min_consensus))&(frac_vote>=float(args.qtaim_neighbor_consensus_fraction))&(dmax<=float(args.qtaim_neighbor_distance_factor)*np.maximum(local_nn,1e-8))
                    if np.any(take):
                        dst=idx[take]; labels[dst]=best[take].astype(np.int32); cellular_assigned[dst]=True; accepted_total+=int(np.count_nonzero(take))
                cellular_rounds=rrnd+1
                if accepted_total==0: break
                if rrnd<3 or rrnd%5==0:
                    log(f"QTAIM cellular propagation round={rrnd+1} accepted={accepted_total} unresolved_after={int(np.count_nonzero((labels<0)&(labels!=-3)))}","PARALLEL")
        else:
            order=np.argsort(-np.nan_to_num(rho,nan=-np.inf))
            for i in order:
                if labels[i]>=0 or labels[i]==-3: continue
                ns=np.atleast_1d(knn[i]); ns=ns[ns!=i]
                ns=ns[(rho[ns]>rho[i]+1e-14)&(labels[ns]>=0)]
                if len(ns)<int(args.qtaim_neighbor_min_consensus): continue
                vals=labels[ns]; u,c=np.unique(vals,return_counts=True); j=int(np.argmax(c)); frac_vote=float(c[j])/len(vals)
                dmax=float(np.max(np.linalg.norm(coords[ns[vals==u[j]]]-coords[i],axis=1))) if np.any(vals==u[j]) else np.inf
                local_nn=float(np.median(np.linalg.norm(coords[np.atleast_1d(knn[i])[1:]]-coords[i],axis=1))) if len(ns) else 0.0
                if frac_vote>=float(args.qtaim_neighbor_consensus_fraction) and dmax<=float(args.qtaim_neighbor_distance_factor)*max(local_nn,1e-8):
                    labels[i]=int(u[j]); cellular_assigned[i]=True

    
    def _qtaim_density_ordered_graph_rescue(coords, rho, labels, knn, knn_dist, args, stage="post", validate=True, max_rounds_override=None):
        """Conservative density-ordered near-grid basin propagation.

        Rodriguez et al. exploit cellular grids/trust spheres to reduce explicit path
        following; Chevreau & Pilme (JCC 2023, DOI 10.1002/jcc.27105) describe sorting
        points by scalar value and assigning a point directly when all higher-density
        neighbors are already assigned to the same attractor. We use that idea as an
        acceleration layer only. Border/ambiguous points remain unresolved and are sent
        to the authoritative off-grid recovery path.
        """
        if not bool(getattr(args, "qtaim_density_ordered_graph_rescue", True)):
            return {"enabled":False,"stage":stage,"accepted":0,"unresolved_before":int(np.count_nonzero((labels<0)&(labels!=-3))),"unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3))),"boundary_candidates":0,"blocked_by_unresolved_higher":0,"no_higher_density":0}
        rho=np.asarray(rho,float); labels=np.asarray(labels); knn=np.asarray(knn); knn_dist=np.asarray(knn_dist,float)
        unresolved=np.flatnonzero((labels<0)&(labels!=-3))
        n_before=len(unresolved)
        if n_before==0:
            return {"enabled":True,"stage":stage,"accepted":0,"unresolved_before":0,"unresolved_after":0,"boundary_candidates":0,"blocked_by_unresolved_higher":0,"no_higher_density":0}
        order=unresolved[np.argsort(np.nan_to_num(rho[unresolved],nan=-np.inf),kind="mergesort")[::-1]]
        min_h=max(1,int(getattr(args,"qtaim_graph_rescue_min_higher",1)))
        eps=max(0.0,float(getattr(args,"qtaim_graph_rescue_density_eps",1e-14)))
        dcomp=max(0.0,float(getattr(args,"qtaim_graph_rescue_dcomp_bohr",0.40)))
        df=max(1.0,float(getattr(args,"qtaim_neighbor_distance_factor",2.5)))
        accepted=[]; boundary=blocked=no_higher=distance_rejected=0
        round_stats=[]
        max_rounds=max(1,int(max_rounds_override if max_rounds_override is not None else getattr(args,"qtaim_cellular_max_rounds",64)))

        # Density-ordered assignment is a propagation/fixed-point process.
        # A point blocked by an unassigned higher-density neighbour must be
        # revisited after that neighbour acquires an authoritative label.
        for rr in range(max_rounds):
            unresolved_now=np.flatnonzero((labels<0)&(labels!=-3))
            if len(unresolved_now)==0:
                round_stats.append({
                    "round":int(rr+1),"accepted":0,"unresolved_after":0,
                    "blocked":0,"boundary":0,"no_higher":0,"distance_rejected":0
                })
                break
            order_now=unresolved_now[
                np.argsort(
                    np.nan_to_num(rho[unresolved_now],nan=-np.inf),
                    kind="mergesort"
                )[::-1]
            ]
            gain=0
            round_blocked=round_boundary=round_no_higher=round_distance_rejected=0
            for ii0 in order_now:
                ii=int(ii0)
                if labels[ii]>=0 or labels[ii]==-3:
                    continue
                ns=np.atleast_1d(knn[ii]).astype(np.int64,copy=False)
                ds=np.atleast_1d(knn_dist[ii]).astype(float,copy=False)
                keep=(
                    (ns!=ii)&(ns>=0)&(ns<len(labels))&
                    np.isfinite(ds)&np.isfinite(rho[ns])&
                    (rho[ns]>rho[ii]+eps)
                )
                ns=ns[keep]; ds=ds[keep]
                if len(ns)==0:
                    no_higher+=1; round_no_higher+=1; continue
                labs=labels[ns]
                if np.any(labs<0):
                    blocked+=1; round_blocked+=1; continue
                u=np.unique(labs.astype(np.int64))
                if len(u)!=1:
                    boundary+=1; round_boundary+=1; continue
                local=float(np.median(ds)) if len(ds) else 0.0
                if float(np.max(ds))>df*max(local,1e-8):
                    distance_rejected+=1; round_distance_rejected+=1; continue
                labels[ii]=int(u[0])
                accepted.append(ii)
                gain+=1
            rem_now=int(np.count_nonzero((labels<0)&(labels!=-3)))
            round_stats.append({
                "round":int(rr+1),
                "accepted":int(gain),
                "unresolved_after":rem_now,
                "blocked":int(round_blocked),
                "boundary":int(round_boundary),
                "no_higher":int(round_no_higher),
                "distance_rejected":int(round_distance_rejected),
            })
            log(
                f"QTAIM density-ordered graph rescue [round {rr+1}]: "
                f"accepted={gain} remaining={rem_now} blocked={round_blocked} "
                f"boundary={round_boundary} no_higher={round_no_higher} "
                f"distance_rejected={round_distance_rejected}",
                "PARALLEL" if gain else "INFO"
            )
            if gain==0:
                break
        validation={"enabled":bool(validate and getattr(args,"qtaim_graph_rescue_validation",True)),"checked":0,"mismatches":0,"indices":[]}
        vp=max(0,int(getattr(args,"qtaim_graph_rescue_validation_points",64)))
        field=getattr(args,"_qtaim_graph_validation_field",None); nuclei=getattr(args,"_debug_nuclei",None)
        if validation["enabled"] and field is not None and nuclei is not None and accepted and vp>0:
            sel=np.asarray(accepted,dtype=np.int64)
            if len(sel)>vp: sel=sel[np.linspace(0,len(sel)-1,vp,dtype=np.int64)]
            validation["checked"]=int(len(sel)); validation["indices"]=sel.tolist(); bad=[]
            for ii in sel:
                try:
                    rr=_trace_one_rk45_diagnostic(field, np.asarray(coords[int(ii)],float), np.asarray(nuclei,float), args, attractor_radius=float(getattr(args,"grid_trust_radius",0.23)))
                    truth=int(rr.get("atom",-1)) if rr.get("status")=="NUCLEAR" else -1
                except Exception:
                    truth=-1
                if truth>=0 and truth!=int(labels[int(ii)]):
                    bad.append(int(ii)); labels[int(ii)]=-1
            validation["mismatches"]=len(bad); validation["mismatch_indices"]=bad
        return {"enabled":True,"stage":stage,"accepted":int(len(accepted)),"unresolved_before":int(n_before),"unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3))),"boundary_candidates":int(boundary),"blocked_by_unresolved_higher":int(blocked),"no_higher_density":int(no_higher),"distance_rejected":int(distance_rejected),"min_higher":min_h,"density_eps":eps,"dcomp_bohr":dcomp,"dcomp_role":"offgrid_travel_distance_only","neighbor_distance_factor":df,"rounds":int(len(round_stats)),"round_stats":round_stats,"validation":validation}

    args._qtaim_graph_validation_field=field
    graph_stats_pre=_qtaim_density_ordered_graph_rescue(coords,rho,labels,knn,knn_dist,args,stage="pre_trace") if "knn" in locals() and "knn_dist" in locals() else {"enabled":False}
    args._qtaim_graph_rescue_pre=dict(graph_stats_pre)
    log(
        f"QTAIM density-ordered graph rescue [pre-trace]: "
        f"accepted={graph_stats_pre.get('accepted',0)} "
        f"remaining={graph_stats_pre.get('unresolved_after',0)} "
        f"boundary={graph_stats_pre.get('boundary_candidates',0)} "
        f"blocked_by_unresolved={graph_stats_pre.get('blocked_by_unresolved_higher',0)} "
        f"no_higher={graph_stats_pre.get('no_higher_density',0)} "
        f"distance_rejected={graph_stats_pre.get('distance_rejected',0)} "
        f"validation_mismatches={graph_stats_pre.get('validation',{}).get('mismatches',0)}",
        "INFO" if graph_stats_pre.get('validation',{}).get('mismatches',0)==0 else "WARN"
     )

    def _qtaim_parallel_arc_equivalence(serial_arcs, parallel_arcs, abs_tol, rel_tol):
        """Return a scale-aware numerical equivalence audit for accumulated arcs.

        Labels and RK-step counts remain exact invariants.  Arc length is an
        accumulated floating-point quantity, so requiring bitwise identity is
        inappropriate.  We use |a-b| <= abs_tol + rel_tol*max(|a|,|b|).
        """
        a = np.asarray(serial_arcs, dtype=np.float64)
        b = np.asarray(parallel_arcs, dtype=np.float64)
        if a.shape != b.shape:
            return {
                "shape_equal": False, "max_abs": float("inf"),
                "max_rel": float("inf"), "pass": False,
                "threshold_abs": float(abs_tol), "threshold_rel": float(rel_tol),
            }
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            return {
                "shape_equal": True, "max_abs": float("inf"),
                "max_rel": float("inf"), "pass": False,
                "threshold_abs": float(abs_tol), "threshold_rel": float(rel_tol),
                "nonfinite": True,
            }
        diff = np.abs(a-b)
        scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)
        rel = diff/scale
        # Combined absolute + relative tolerance, intentionally asymmetric only
        # through max(scale), so the criterion is invariant to which route is first.
        allowed = float(abs_tol) + float(rel_tol)*scale
        ok = bool(np.all(diff <= allowed))
        return {
            "shape_equal": True,
            "max_abs": float(np.max(diff)) if diff.size else 0.0,
            "max_rel": float(np.max(rel)) if rel.size else 0.0,
            "rms_abs": float(np.sqrt(np.mean(diff*diff))) if diff.size else 0.0,
            "threshold_abs": float(abs_tol),
            "threshold_rel": float(rel_tol),
            "max_allowed": float(np.max(allowed)) if allowed.size else float(abs_tol),
            "pass": ok,
            "nonfinite": False,
        }

# Free-space off-grid ascent only for the boundary-layer remainder.

    # PRE-TRACE literature accelerators.
    # These layers MUST run before the expensive continuous trace because their
    # purpose is to shrink the true boundary-layer population first.
    silvi_stats={"enabled":False,"accepted":0,"unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3)))}
    if "knn" in locals() and "knn_dist" in locals() and bool(getattr(args,"qtaim_density_ordered_graph_rescue",True)):
        silvi_stats=_qtaim_silvi_density_ordered_propagation(coords,rho,labels,knn,knn_dist,args)
    args._qtaim_silvi_density_ordered_stats=dict(silvi_stats)

    # IMPORTANT: run the discrete-ascent seed cache HERE, at outer
    # _classify_published_grid scope, before any RK45 recovery is submitted.
    # Placed inside _recovery_wavefront_rescue() after its return statement it
    # would be unreachable. The log therefore
    # never reported the seed cache and all 6976 candidates went straight to RK45.
    args._qtaim_graph_validation_field=field
    discrete_stats=_qtaim_discrete_ascent_seed_cache(
        coords, rho, labels, knn, knn_dist, args, stage="post_trace_discrete"
    ) if ("knn" in locals() and "knn_dist" in locals()) else {"enabled":False,"accepted":0,"unresolved_after":int(np.count_nonzero((labels<0)&(labels!=-3))),"reason":"knn_unavailable"}
    args._qtaim_discrete_ascent_stats=dict(discrete_stats)
    log(
        f"QTAIM discrete-ascent seed cache: enabled={discrete_stats.get('enabled',False)} "
        f"accepted={discrete_stats.get('accepted',0)} "
        f"remaining={discrete_stats.get('unresolved_after',0)} "
        f"mean_hops={discrete_stats.get('path_hops_mean',0.0):.1f} "
        f"max_hops={discrete_stats.get('path_hops_max',0)} "
        f"validation_mismatches={discrete_stats.get('validation',{}).get('mismatches',0)}",
        "INFO" if discrete_stats.get('validation',{}).get('mismatches',0)==0 else "WARN"
    )


    rem=np.flatnonzero((labels==-1))
    log(
        f"QTAIM PRE-TRACE BOUNDARY SET: points={len(rem)} "
        f"fraction={(len(rem)/max(len(coords),1)):.6%} "
        f"tail_screened={int(np.count_nonzero(labels==-3))} "
        f"cheap_assigned={int(np.count_nonzero(labels>=0))}",
        "INFO"
    )
    provisional_blocks=max(1,int(math.ceil(len(rem)/max(128,int(args.grid_block_size)))) if len(rem) else 1)
    workers=_qtaim_auto_workers(args,max(1,provisional_blocks),stage="grid-derivatives")
    try:
        args._qtaim_trace_nao_nr=int(getattr(getattr(field,"mol",None),"nao_nr",lambda:0)())
    except Exception:
        args._qtaim_trace_nao_nr=0
    bsz=_qtaim_dynamic_trace_block_size(args,len(rem),workers)
    ranges=[(i,min(i+bsz,len(rem))) for i in range(0,len(rem),bsz)]
    # Re-evaluate worker count now that the adaptive chunk count is known.
    workers=_qtaim_auto_workers(args,max(1,len(ranges)),stage="grid-derivatives")
    frac,_=_qtaim_stage_profile(args,"grid-derivatives")
    log(f"QTAIM grid assignment: mode={getattr(args,'qtaim_grid_assignment_mode','hybrid_offgrid')} points={len(coords)} screened={int(np.count_nonzero(screened))} cellular={int(np.count_nonzero(cellular_assigned))} boundary_trace={len(rem)} workers={workers} cpu_fraction={frac:.2f}","PARALLEL")
    t0=time.perf_counter()
    stage_reports=[]
    if workers>1 and ranges and _qtaim_pool_allowed():
        audit_ok=None
        audit_n=min(len(rem),int(getattr(args,"qtaim_parallel_audit_points",1024)))
        audit_path=None
        try:
            sd=Path(getattr(args,"_qtaim_state_dir",args.artifacts_dir))
            audit_path=sd/f"parallel_audit_grid_derivatives_level_{int(getattr(args,'grid_level',6))}.json"
        except Exception:
            audit_path=None
        if bool(getattr(args,"qtaim_parallel_audit",True)) and not getattr(args,"_qtaim_parallel_audit_done",False) and audit_n>0:
            if audit_path is not None and audit_path.exists():
                try:
                    audit=json.loads(audit_path.read_text(encoding="utf-8"))
                    audit_ok=bool(audit.get("PASS",False))
                    args._qtaim_trace_cost_model=dict(audit.get("cost_model") or {})
                    log(f"QTAIM parallel correctness audit checkpoint HIT: points={audit.get('points')} PASS={audit_ok}","CHECKPOINT")
                except Exception:
                    audit_ok=None
            if audit_ok is None:
                sample_pts=np.asarray(coords[rem[:audit_n]],float)
                t_a=time.perf_counter(); s_lab,s_st,s_ar,_=_trace_grid_block_rk2(field,sample_pts,nuclei,args); serial_wall=time.perf_counter()-t_a
                t_a=time.perf_counter(); audit_block=_qtaim_dynamic_trace_block_size(args,audit_n,workers)
                audit_ranges=[(j,min(j+audit_block,audit_n)) for j in range(0,audit_n,audit_block)]
                p_lab_all=np.full(audit_n,-1,dtype=np.int32); p_st_all=np.zeros(audit_n,dtype=np.int32); p_ar_all=np.zeros(audit_n,float); audit_worker_meta=[]
                with _QTAIMPoolGuard(field,nuclei,args,workers,"parallel-audit") as apool:
                    payloads=[(bi,sample_pts[j0:j1]) for bi,(j0,j1) in enumerate(audit_ranges)]
                    for bi,pl,ps,pa,pm in apool.imap_unordered(_qtaim_worker_trace,payloads,1):
                        j0,j1=audit_ranges[bi]; p_lab_all[j0:j1]=pl; p_st_all[j0:j1]=ps; p_ar_all[j0:j1]=pa; audit_worker_meta.append(pm)
                parallel_wall=time.perf_counter()-t_a
                label_equal=bool(np.array_equal(np.asarray(s_lab),np.asarray(p_lab_all))); step_equal=bool(np.array_equal(np.asarray(s_st),np.asarray(p_st_all)))
                arc_tol_abs=float(getattr(args,"qtaim_parallel_audit_arc_abs_tol",1.0e-10))
                arc_tol_rel=float(getattr(args,"qtaim_parallel_audit_arc_rel_tol",1.0e-12))
                arc_cmp=_qtaim_parallel_arc_equivalence(s_ar,p_ar_all,arc_tol_abs,arc_tol_rel)
                arc_err=float(arc_cmp["max_abs"])
                if not label_equal:
                    audit_reason="FAIL_LABEL_MISMATCH"
                elif not step_equal:
                    audit_reason="FAIL_STEP_MISMATCH"
                elif not bool(arc_cmp["pass"]):
                    audit_reason="FAIL_ARC_NUMERICAL_TOLERANCE"
                elif arc_err == 0.0:
                    audit_reason="PASS_EXACT"
                else:
                    audit_reason="PASS_WITHIN_NUMERICAL_TOLERANCE"
                audit_ok=bool(label_equal and step_equal and bool(arc_cmp["pass"]))
                args._qtaim_trace_cost_model={"source":"parallel_correctness_audit","points":int(audit_n),
                    "mean_steps_per_point":float(np.mean(np.asarray(s_st,dtype=float))) if len(s_st) else float("nan"),
                    "p95_steps":float(np.quantile(np.asarray(s_st,dtype=float),0.95)) if len(s_st) else float("nan"),
                    "max_steps":int(np.max(s_st,initial=0)),"serial_wall_s":float(serial_wall),"parallel_wall_s":float(parallel_wall),
                    "arc_audit":dict(arc_cmp),"audit_reason":audit_reason}
                audit={"schema":"qtaim-parallel-correctness-v3","stage":"grid-derivatives","points":int(audit_n),"PASS":audit_ok,
                    "labels_identical":label_equal,"steps_identical":step_equal,
                    "max_arclength_abs_difference":arc_err,
                    "max_arclength_relative_difference":float(arc_cmp["max_rel"]),
                    "rms_arclength_abs_difference":float(arc_cmp["rms_abs"]),
                    "arc_absolute_tolerance":float(arc_tol_abs),
                    "arc_relative_tolerance":float(arc_tol_rel),
                    "max_allowed_arc_difference":float(arc_cmp["max_allowed"]),
                    "audit_reason":audit_reason,
                    "serial_wall_s":float(serial_wall),"parallel_wall_s":float(parallel_wall),"workers":int(workers),
                    "parallel_blocks":len(audit_ranges),"worker_meta":audit_worker_meta,"cost_model":dict(args._qtaim_trace_cost_model)}
                if audit_path is not None:
                    audit_path.parent.mkdir(parents=True,exist_ok=True); write_json(audit_path,audit)
                log(f"QTAIM parallel correctness audit: points={audit_n} labels_equal={label_equal} steps_equal={step_equal} max_arc_diff={arc_err:.3e} max_arc_rel={float(arc_cmp['max_rel']):.3e} tol_abs={arc_tol_abs:.1e} tol_rel={arc_tol_rel:.1e} reason={audit_reason} PASS={audit_ok}","OK" if audit_ok else "WARN")
            args._qtaim_parallel_audit_done=True
            if args.strict and not audit_ok: fail("QTAIM parallel correctness audit failed: serial and parallel grid-trace results differ")
            if bool(getattr(args,"qtaim_trace_reference_probe_enabled",True)):
                probe_n=min(int(getattr(args,"qtaim_trace_reference_probe_points",16)),len(rem))
                probe_pts=np.asarray(coords[rem[:probe_n]],float)
                probe_args=_qtaim_clone_namespace(args)
                probe_args.qtaim_trace_seed_capture=False
                probe_args._qtaim_seed_tree=None; probe_args._qtaim_seed_coords=np.empty((0,3)); probe_args._qtaim_seed_labels=np.empty((0,),dtype=np.int32); probe_args._qtaim_seed_rho=np.empty((0,),dtype=float)
                production_trace_integrator=str(getattr(args,"qtaim_trace_integrator","silvi_rk2")).lower()
                if production_trace_integrator in {"silvi_rk2","silvi_offgrid_rk2"}:
                    ah_lab,ah_st,ah_ar,_=_trace_grid_block_silvi_rk2(field,probe_pts,nuclei,probe_args)
                elif production_trace_integrator=="fixed_rk2":
                    ah_lab,ah_st,ah_ar,_=_trace_grid_block_fixed_rk2(field,probe_pts,nuclei,probe_args)
                else:
                    ah_lab,ah_st,ah_ar,_=_trace_grid_block_adaptive_heun(field,probe_pts,nuclei,probe_args)
                rk_lab=[]
                rk_steps=[]
                for pp in probe_pts:
                    rr=_trace_one_rk45_diagnostic(field,pp,nuclei,probe_args,attractor_radius=float(getattr(args,"grid_trust_radius",0.23)),max_arclength=float(getattr(args,"qtaim_trace_stagnation_max_arc_bohr",128.0)))
                    rk_lab.append(int(rr.get("atom",-1)) if rr.get("status")=="NUCLEAR" else -2 if rr.get("status") in {"CRITICAL","BCP","SEPARATRIX"} else -1); rk_steps.append(int(rr.get("steps",0)))
                rk_lab=np.asarray(rk_lab,np.int32); rk_steps=np.asarray(rk_steps,np.int32); label_match=bool(np.array_equal(ah_lab,rk_lab));
                probe={"schema":"qtaim-trace-integrator-reference-probe-v2","production_integrator":production_trace_integrator,"reference_integrator":"Dormand-Prince RK45","points":int(probe_n),"labels_identical":label_match,"production_steps":ah_st.tolist(),"reference_steps":rk_steps.tolist(),"max_step_difference":int(np.max(np.abs(ah_st-rk_steps),initial=0))}
                write_json(Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"trace_integrator_reference_probe.json",probe)
                log("QTAIM trace integrator reference probe: "+str(probe),"OK" if label_match else "WARN")
                if bool(getattr(args,"strict",False)) and not label_match: fail("Adaptive Heun trace disagrees with independent RK45 reference probe")

        stage_reports,trace_run_meta=_qtaim_run_checkpointed_trace_pool(field,nuclei,args,rem,coords,labels,steps,arcs,ranges,workers)
        wall_pool=float(trace_run_meta.get("wall_seconds",0.0) or 0.0)
        report=_qtaim_parallel_stage_report("grid-derivatives",stage_reports,workers,wall_pool)
        report["started_workers"]=int(getattr(args,"_qtaim_last_started_worker_count",workers)); report["trace_run"]=trace_run_meta
        _qtaim_store_parallel_report(args,report); _qtaim_log_parallel_report(report)
    else:
        t_serial=time.perf_counter(); stage_reports=[]; level=int(getattr(args,"_qtaim_current_grid_level",getattr(args,"grid_level",6))); completed_points=0; block_times=[]
        for bi,(i0,i1) in enumerate(ranges):
            idx=np.asarray(rem[i0:i1],dtype=np.int64); pts=np.asarray(coords[idx],float)
            loaded=_qtaim_load_trace_checkpoint(args,bi,i0,i1,idx,pts,level)
            if loaded is not None:
                labels[idx]=loaded["labels"]; steps[idx]=loaded["steps"]; arcs[idx]=loaded["arcs"]; stage_reports.append(dict(loaded["meta"],block_id=int(bi),checkpoint_reused=True)); completed_points+=len(idx)
                bt=float(loaded["meta"].get("wall_seconds",0.0) or 0.0); block_times.append(bt) if bt>0 else None
                log(f"GRID TRACE checkpoint HIT: block={bi} points={len(idx)}","CHECKPOINT"); continue
            t0b=time.perf_counter(); cpu0=time.process_time(); lab,st,ar,meta=_trace_grid_block_rk2(field,pts,nuclei,args); labels[idx]=lab; steps[idx]=st; arcs[idx]=ar
            m=dict(meta or {}); m.update({"pid":os.getpid(),"block_id":int(bi),"npoints":int(len(idx)),"nsteps":int(np.sum(st)) if len(st) else 0,
                "cpu_seconds":float(time.process_time()-cpu0),"wall_seconds":float(time.perf_counter()-t0b),"start_timestamp":float(t0b),"end_timestamp":float(time.perf_counter()),
                "peak_rss_mb":_worker_peak_rss_mb(),"checkpoint_reused":False})
            if bool(getattr(args,"qtaim_trace_checkpoint",True)): _qtaim_atomic_save_trace_checkpoint(args,bi,i0,i1,idx,pts,lab,st,ar,m,level)
            stage_reports.append(m); completed_points+=len(idx); block_times.append(float(m["wall_seconds"])); _qtaim_release_memory("serial-trace-block")
            _qtaim_trace_emit_progress(args,bi+1,len(ranges),completed_points,len(rem),t_serial,block_times,{},None)
        report=_qtaim_parallel_stage_report("grid-derivatives",stage_reports,1,time.perf_counter()-t_serial); report["started_workers"]=1
        _qtaim_store_parallel_report(args,report); _qtaim_log_parallel_report(report)

    # Post-trace cellular rescue. Reuse the already-built neighbor graph and the
    # labels produced by the expensive off-grid stage before launching any RK45
    # recovery. This implements the core optimization described for modern
    # grid-based QCT: expensive off-grid ascent is concentrated near actual
    # separator/border points, while points with an unambiguous higher-density
    # neighbor consensus are assigned directly.
    if bool(getattr(args,"qtaim_recovery_post_trace_cellular_rescue",True)) and "knn" in locals() and "knn_dist" in locals():
        post_rounds=0; post_accepted=0
        for rrnd in range(6):
            snapshot=labels.copy()
            unresolved=np.flatnonzero((snapshot<0)&(snapshot!=-3))
            if not len(unresolved): break
            accepted_round=0
            for q0 in range(0,len(unresolved),8192):
                idx=unresolved[q0:q0+8192]
                ns=knn[idx]; rrho=rho[ns]; llab=snapshot[ns]
                valid=(llab>=0)&(rrho>rho[idx,None]+1e-14)
                nvalid=np.sum(valid,axis=1)
                if not np.any(nvalid>=int(args.qtaim_neighbor_min_consensus)): continue
                natm=max(1,mol.natm)
                votes=np.zeros((len(idx),natm),dtype=np.int16)
                for aa in range(natm):
                    votes[:,aa]=np.sum(valid&(llab==aa),axis=1)
                best=np.argmax(votes,axis=1)
                best_count=votes[np.arange(len(idx)),best]
                frac=best_count/np.maximum(nvalid,1)
                win=valid&(llab==best[:,None])
                dsel=np.where(win,knn_dist[idx],-np.inf)
                dmax=np.max(dsel,axis=1)
                local_nn=np.median(knn_dist[idx,1:] if knn_dist.shape[1]>1 else knn_dist[idx],axis=1)
                take=(nvalid>=int(args.qtaim_neighbor_min_consensus))&(frac>=float(args.qtaim_neighbor_consensus_fraction))&(dmax<=float(args.qtaim_neighbor_distance_factor)*np.maximum(local_nn,1e-8))
                if np.any(take):
                    labels[idx[take]]=best[take].astype(np.int32)
                    accepted_round += int(np.count_nonzero(take))
            post_rounds += 1; post_accepted += accepted_round
            if accepted_round == 0: break
        if post_accepted:
            log(f"QTAIM post-trace cellular rescue: rounds={post_rounds} accepted={post_accepted} remaining={int(np.count_nonzero((labels<0)&(labels!=-3)))}","INFO")

        args._qtaim_graph_validation_field=field
        graph_stats_post=_qtaim_density_ordered_graph_rescue(coords,rho,labels,knn,knn_dist,args,stage="post_trace")
        args._qtaim_graph_rescue_post=dict(graph_stats_post)
        if graph_stats_post.get("accepted",0) or graph_stats_post.get("validation",{}).get("mismatches",0):
            log(f"QTAIM density-ordered graph rescue [post-trace]: accepted={graph_stats_post.get('accepted',0)} remaining={graph_stats_post.get('unresolved_after',0)} boundary={graph_stats_post.get('boundary_candidates',0)} validation_mismatches={graph_stats_post.get('validation',{}).get('mismatches',0)}", "INFO" if graph_stats_post.get('validation',{}).get('mismatches',0)==0 else "WARN")

    # Incremental recovery wavefront support.  The previous implementation called
    # the global density-ordered graph rescue every 32 completed recovery tasks.
    # That routine sorts and scans the entire unresolved grid (O(N log N) plus
    # Python-level neighbor checks) and therefore became the dominant cost in the
    # long tail.  The published QTAIM/Bader strategies instead exploit local grid
    # connectivity: once a point is assigned, only nearby downstream points can
    # become newly assignable.  We therefore build a reverse-KNN index once and
    # propagate labels only through the affected local neighborhood.
    reverse_knn_ptr = None
    reverse_knn_src = None
    reverse_knn_build_meta = {}
    if bool(getattr(args, "qtaim_recovery_wavefront_rescue", DEFAULTS["qtaim_recovery_wavefront_rescue"])) and "knn" in locals() and "knn_dist" in locals():
        _rknn_t0 = time.perf_counter()
        try:
            _knn_arr = np.asarray(knn, dtype=np.int32)
            _n_grid, _k_grid = _knn_arr.shape
            _src = np.repeat(np.arange(_n_grid, dtype=np.int32), _k_grid)
            _dst = _knn_arr.reshape(-1)
            _valid = (
                (_dst >= 0) & (_dst < _n_grid) &
                (_src != _dst) &
                np.isfinite(rho[_src]) & np.isfinite(rho[_dst]) &
                (rho[_dst] > rho[_src] + float(getattr(args, "qtaim_graph_rescue_density_eps", 1e-14)))
            )
            _src = _src[_valid]
            _dst = _dst[_valid]
            _ord = np.argsort(_dst, kind="mergesort")
            _dst = _dst[_ord]
            reverse_knn_src = np.asarray(_src[_ord], dtype=np.int32)
            _counts = np.bincount(_dst, minlength=_n_grid).astype(np.int64, copy=False)
            reverse_knn_ptr = np.empty(_n_grid + 1, dtype=np.int64)
            reverse_knn_ptr[0] = 0
            reverse_knn_ptr[1:] = np.cumsum(_counts, dtype=np.int64)
            reverse_knn_build_meta = {
                "enabled": True,
                "grid_points": int(_n_grid),
                "knn_width": int(_k_grid),
                "higher_density_edges": int(len(reverse_knn_src)),
                "build_seconds": float(time.perf_counter() - _rknn_t0),
                "memory_mb": float((reverse_knn_src.nbytes + reverse_knn_ptr.nbytes) / (1024.0**2)),
                "method": "incremental_reverse_kNN",
            }
            log(
                f"QTAIM recovery local-wave graph: points={_n_grid} k={_k_grid} "
                f"higher_density_edges={len(reverse_knn_src)} build={reverse_knn_build_meta['build_seconds']:.3f}s "
                f"memory={reverse_knn_build_meta['memory_mb']:.1f}MB",
                "INFO",
            )
        except Exception as _exc:
            reverse_knn_ptr = None
            reverse_knn_src = None
            reverse_knn_build_meta = {
                "enabled": False,
                "error": f"{type(_exc).__name__}: {_exc}",
                "build_seconds": float(time.perf_counter() - _rknn_t0),
            }
            log(f"QTAIM recovery local-wave graph unavailable: {reverse_knn_build_meta['error']}", "WARN")

    def _recovery_wavefront_rescue(frontier_indices, wave_id):
        """Incrementally propagate authoritative recovery labels through affected KNN edges.

        This replaces the former *global* density-order scan.  Only candidates whose
        higher-density KNN neighborhood contains a newly resolved seed are examined.
        Assignment conditions remain the same as the conservative graph-rescue gate:
        all higher-density neighbors must be resolved, they must agree on one basin,
        and the geometric dcomp/neighbor-distance tests must pass.  No RK45 validation
        is performed here; authoritative RK45/measure-zero results seed this accelerator.
        """
        if not bool(getattr(args, "qtaim_recovery_wavefront_rescue", DEFAULTS["qtaim_recovery_wavefront_rescue"])):
            return {"enabled": False, "accepted": 0, "remaining": int(max(0, recovery_total-recovery_done)), "wave_id": int(wave_id)}
        if reverse_knn_ptr is None or reverse_knn_src is None:
            return {"enabled": False, "accepted": 0, "remaining": int(max(0, recovery_total-recovery_done)), "wave_id": int(wave_id), "reason": "reverse_graph_unavailable"}
        frontier = [int(i) for i in frontier_indices if int(i) >= 0]
        if not frontier:
            return {"enabled": True, "accepted": 0, "remaining": int(max(0, recovery_total-recovery_done)), "wave_id": int(wave_id), "reason": "empty_frontier"}

        from collections import deque
        queue = deque(frontier)
        token = int(wave_id)
        # generation marks avoid a full-size Boolean reset for every wave
        if not hasattr(args, "_qtaim_recovery_wave_seen"):
            args._qtaim_recovery_wave_seen = np.zeros(len(labels), dtype=np.int32)
        seen = args._qtaim_recovery_wave_seen
        min_h = max(1, int(getattr(args, "qtaim_graph_rescue_min_higher", 1)))
        eps = max(0.0, float(getattr(args, "qtaim_graph_rescue_density_eps", 1e-14)))
        dcomp = max(0.0, float(getattr(args, "qtaim_graph_rescue_dcomp_bohr", 0.40)))
        df = max(1.0, float(getattr(args, "qtaim_neighbor_distance_factor", 2.5)))
        accepted = []
        examined = 0

        while queue:
            seed = int(queue.popleft())
            if seed < 0 or seed >= len(labels):
                continue
            beg = int(reverse_knn_ptr[seed])
            end = int(reverse_knn_ptr[seed + 1])
            for ii0 in reverse_knn_src[beg:end]:
                ii = int(ii0)
                if seen[ii] == token:
                    continue
                seen[ii] = token
                examined += 1
                if int(labels[ii]) >= 0 or int(labels[ii]) == -3:
                    continue
                ns_all = np.asarray(knn[ii], dtype=np.int64)
                ds_all = np.asarray(knn_dist[ii], dtype=np.float64)
                keep = (
                    (ns_all != ii) & (ns_all >= 0) & (ns_all < len(labels)) &
                    np.isfinite(ds_all) & np.isfinite(rho[ns_all]) &
                    (rho[ns_all] > rho[ii] + eps)
                )
                ns = ns_all[keep]
                ds = ds_all[keep]
                if len(ns) < min_h:
                    continue
                labs = labels[ns]
                # Preserve the conservative graph-rescue semantics: every
                # higher-density neighbor must already have an authoritative label,
                # and every such label must agree.
                if np.any(labs < 0):
                    continue
                if not np.all(labs == labs[0]):
                    continue
                dmax = float(np.max(ds))
                if dcomp > 0.0 and dmax > dcomp:
                    continue
                local = float(np.median(ds)) if len(ds) else 0.0
                if dmax > df * max(local, 1e-8):
                    continue
                labels[ii] = int(labs[0])
                accepted.append(ii)
                queue.append(ii)

        return {
            "enabled": True,
            "accepted": int(len(accepted)),
            "accepted_indices": [int(i) for i in accepted],
            "remaining": int(max(0, recovery_total-recovery_done)),
            "wave_id": int(wave_id),
            "frontier": int(len(frontier)),
            "examined_reverse_candidates": int(examined),
            "method": "incremental_reverse_kNN",
        }


    # Local continuation recovery only for true failures/measure-zero points.
    # IMPORTANT: label -3 means an intentionally tail-screened point. It is
    # already certified by the electron/moment error bounds above and must NOT
    # be sent through an expensive RK45 recovery trace. The previous condition
    # `labels < 0` accidentally retraced every screened point, creating an
    # apparently silent multi-thousand-point stall after GRID TRACE COMPLETE.
    recovery=[]
    recovery_candidates=np.flatnonzero((labels<0) & (labels!=-3))
    # Recovery is itself an expensive boundary-layer solver. Process candidates in
    # descending density order so high-density authoritative seeds arrive early and
    # can unlock cheaper near-grid propagation waves for neighboring low-density points.
    if len(recovery_candidates)>1:
        recovery_candidates=recovery_candidates[np.argsort(
            np.nan_to_num(rho[recovery_candidates],nan=-np.inf),
            kind="mergesort"
        )[::-1]]
    # Resume completed recovery nodes after an interrupted run; results are independent
    # point assignments and therefore safe to replay deterministically.
    recovery_resume=_qtaim_load_recovery_checkpoint(args)
    recovery_resumed=0
    if recovery_resume is not None and len(recovery_resume.get("indices",[])):
        ridx=recovery_resume["indices"]
        good=(ridx>=0)&(ridx<len(labels))
        ridx=ridx[good]
        labels[ridx]=recovery_resume["labels"][good]
        steps[ridx]=recovery_resume["steps"][good]
        arcs[ridx]=recovery_resume["arcs"][good]
        recovery_resumed=int(len(ridx))
        keep=np.ones(len(recovery_candidates),dtype=bool)
        done_set=set(int(i) for i in ridx)
        keep=np.array([int(i) not in done_set for i in recovery_candidates],dtype=bool)
        recovery_candidates=recovery_candidates[keep]
        log(f"GRID RECOVERY checkpoint resumed: reused={recovery_resumed} remaining={len(recovery_candidates)}","CHECKPOINT")
    screened_count=int(np.count_nonzero(labels==-3))
    if screened_count:
        log(f"GRID RECOVERY: excluding {screened_count} certified tail-screened points from RK45 recovery","INFO")
    recovery_t0=time.perf_counter()
    recovery_done=int(recovery_resumed); recovery_slow=0; recovery_traces=0
    recovery_durations=[]; recovery_completed_indices=set(int(i) for i in (recovery_resume["indices"] if recovery_resume is not None else []))
    recovery_task_completed=0
    recovery_wave_count=0
    recovery_wave_interval=max(1,int(getattr(args,"qtaim_recovery_wavefront_interval",32)))
    recovery_total=len(recovery_candidates)+int(recovery_resumed)
    critical_candidates=np.flatnonzero(labels==-2)
    unresolved_candidates=np.flatnonzero(labels==-1)

    if recovery_total:
        log(
            f"GRID RECOVERY CANDIDATE BREAKDOWN: total={recovery_total} "
            f"critical={len(critical_candidates)} unresolved={len(unresolved_candidates)} "
            f"screened={screened_count}",
            "INFO",
        )
        proven_workers=int(getattr(args,"_qtaim_last_started_worker_count",1) or 1)
        use_parallel=bool(getattr(args,"qtaim_recovery_parallel",True)) and proven_workers>1
        recovery_workers=max(1, min(proven_workers,
                                    max(1,int(getattr(args,"qtaim_recovery_worker_factor",2))) * proven_workers))
        # Do not treat queued/inflight tasks as workers: the host may intentionally be
        # memory-throttled. The ETA estimator and wave scheduling use the proven service
        # worker count, not the inflight task count.
        args._qtaim_recovery_service_workers=int(recovery_workers if use_parallel else 1)
        log(
            f"GRID RECOVERY START: silvi_authoritative={int(getattr(args,'_qtaim_silvi_density_ordered_stats',{}).get('accepted',0))} true_unresolved={recovery_total} "
            f"total_grid_points={len(coords)} mode={'parallel' if use_parallel else 'serial'} "
            f"workers={recovery_workers if use_parallel else 1}",
            "INFO",
        )

        recovery_live_path=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"grid_recovery_live.json"

        def _write_recovery_live(active=0, longest=0.0):
            if not bool(getattr(args,"qtaim_recovery_live_state",True)):
                return
            now=time.perf_counter()
            rate=recovery_done/max(now-recovery_t0,1e-9)
            eta=(recovery_total-recovery_done)/rate if rate>0 else None
            payload={
                "schema":"qtaim-grid-recovery-live-v2",
                "timestamp":datetime.now(timezone.utc).isoformat(),
                "completed":int(recovery_done),
                "total":int(recovery_total),
                "percent":float(100.0*recovery_done/max(1,recovery_total)),
                "remaining":int(max(0,recovery_total-recovery_done)),
                "active_workers":int(active),
                "rate_points_s":float(rate),
                "eta_s":None if eta is None else float(eta),
                "slow_points":int(recovery_slow),
                "trace_calls":int(recovery_traces),
                "longest_task_s":float(longest),
            }
            try:
                tmp=recovery_live_path.with_name(recovery_live_path.name+".tmp")
                write_json(tmp,payload); os.replace(tmp,recovery_live_path)
            except Exception:
                pass

        _write_recovery_live(active=0)
        last_plain=time.perf_counter()
        last_render=0.0

        # Snapshot the authoritative grid seeds before the recovery pool is created.
        # The seed cloud is inherited COW under fork or transmitted once to each worker
        # under forkserver/spawn; it is never serialized per recovery point.
        seed_idx = np.flatnonzero(labels >= 0)
        seed_state = {}
        args._qtaim_seed_tree = None
        args._qtaim_seed_coords = np.empty((0,3), dtype=np.float64)
        args._qtaim_seed_labels = np.empty((0,), dtype=np.int32)
        args._qtaim_seed_rho = np.empty((0,), dtype=np.float64)
        if len(seed_idx):
            seed_coords = np.ascontiguousarray(coords[seed_idx], dtype=np.float64)
            seed_labels = np.ascontiguousarray(labels[seed_idx], dtype=np.int32)
            seed_rho = np.ascontiguousarray(rho[seed_idx], dtype=np.float64)
            seed_state = {
                "_qtaim_seed_coords": seed_coords,
                "_qtaim_seed_labels": seed_labels,
                "_qtaim_seed_rho": seed_rho,
            }
            args._qtaim_seed_coords = seed_coords
            args._qtaim_seed_labels = seed_labels
            args._qtaim_seed_rho = seed_rho
            try:
                args._qtaim_seed_tree = cKDTree(seed_coords)
            except Exception:
                args._qtaim_seed_tree = None
            log(
                f"GRID RECOVERY seed-capture index: seeds={len(seed_idx)} "
                f"radius={float(getattr(args,'qtaim_trace_seed_capture_radius',0.24)):.3f} bohr "
                f"cos_min={float(getattr(args,'qtaim_trace_seed_capture_cosine_min',0.60)):.2f}",
                "INFO",
            )
        # ------------------------------------------------------------------
        # Boundary-layer routing diagnostic. Read-only: it does not change labels.
        # It measures whether the remaining unresolved nodes are actually boundary
        # nodes or whether the local-consensus gates are unnecessarily conservative.
        # ------------------------------------------------------------------
        try:
            _u=np.flatnonzero((labels<0)&(labels!=-3))
            if len(_u) and "knn" in locals() and "knn_dist" in locals():
                _ns=np.asarray(knn[_u],dtype=np.int64)
                _ld=np.asarray(labels[_ns],dtype=np.int32)
                _rh=np.asarray(rho[_ns],dtype=np.float64)
                _valid=(_ld>=0)&np.isfinite(_rh)&(_rh>rho[_u,None]+1e-14)
                _nv=np.sum(_valid,axis=1)
                _best=np.zeros(len(_u),dtype=np.int32)
                for _aa in range(max(1,mol.natm)):
                    _cnt=np.sum(_valid&(_ld==_aa),axis=1)
                    _best=np.maximum(_best,_cnt.astype(np.int32))
                _frac=_best/np.maximum(_nv,1)
                _diag={
                    "unresolved":int(len(_u)),
                    "higher_density_neighbor_count_0":int(np.count_nonzero(_nv==0)),
                    "higher_density_neighbor_count_1":int(np.count_nonzero(_nv==1)),
                    "higher_density_neighbor_count_2":int(np.count_nonzero(_nv==2)),
                    "higher_density_neighbor_count_ge3":int(np.count_nonzero(_nv>=3)),
                    "consensus_fraction_ge_1":int(np.count_nonzero(_frac>=1.0)),
                    "consensus_fraction_ge_0_5":int(np.count_nonzero(_frac>=0.5)),
                    "max_higher_density_neighbors":int(np.max(_nv,initial=0)),
                    "mean_higher_density_neighbors":float(np.mean(_nv)) if len(_nv) else 0.0,
                }
                write_json(Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"grid_boundary_routing_diagnostic.json",_diag)
                log(
                    f"GRID BOUNDARY ROUTING DIAGNOSTIC: unresolved={_diag['unresolved']} "
                    f"higher_neighbors=[0:{_diag['higher_density_neighbor_count_0']},"
                    f"1:{_diag['higher_density_neighbor_count_1']},"
                    f"2:{_diag['higher_density_neighbor_count_2']},"
                    f">=3:{_diag['higher_density_neighbor_count_ge3']}] "
                    f"mean={_diag['mean_higher_density_neighbors']:.2f}",
                    "INFO"
                )
        except Exception as exc:
            log(f"GRID boundary routing diagnostic unavailable: {type(exc).__name__}: {exc}","WARN")

        # ------------------------------------------------------------------
        # RECOVERY / DIAGNOSTIC HARDENING
        # ------------------------------------------------------------------
        # The old engine launched one process task per unresolved point and executed
        # scalar RK45 plus a scalar local fallback.  The audit shows that this is the
        # dominant cost and that completion counters could reach 100% while thousands
        # of labels remained unresolved.  Recovery now operates on vectorized batches.
        batch_size=max(16,int(getattr(args,"qtaim_recovery_batch_size",128)))
        max_attempts=max(1,int(getattr(args,"qtaim_recovery_max_attempts",1)))
        wavefront_batches=max(1,int(getattr(args,"qtaim_recovery_wavefront_batches",4)))
        attempt_count={int(i):0 for i in recovery_candidates}
        recovery_attempted=0; recovery_resolved=0; recovery_seed_captures=0; recovery_task_completed=0; recovery_wave_count=0
        recovery_status_counts={}; last_plain=time.perf_counter()
        args._qtaim_recovery_resolved_count=0

        def _remaining_indices():
            return [int(i) for i in recovery_candidates if int(labels[int(i)])==-1 and attempt_count.get(int(i),0)<max_attempts]

        def _make_payloads(indices):
            return [(bid,chunk,np.asarray(coords[chunk],float),float(args.grid_trust_radius),str(effective_recovery_integrator))
                    for bid,chunk in enumerate([indices[i:i+batch_size] for i in range(0,len(indices),batch_size)])]

        def _refresh_seed_state():
            """Refresh the authoritative seed cloud after parent-side propagation.

            Recovery workers are batch-scoped. Refreshing here ensures every new pool
            generation sees all newly certified labels without serializing the full label
            array for every grid point.
            """
            nonlocal seed_state
            idx=np.flatnonzero(labels>=0)
            if len(idx):
                sc=np.ascontiguousarray(coords[idx],dtype=np.float64)
                sl=np.ascontiguousarray(labels[idx],dtype=np.int32)
                sr=np.ascontiguousarray(rho[idx],dtype=np.float64)
                seed_state={"_qtaim_seed_coords":sc,"_qtaim_seed_labels":sl,"_qtaim_seed_rho":sr}
                args._qtaim_seed_coords=sc; args._qtaim_seed_labels=sl; args._qtaim_seed_rho=sr
                try: args._qtaim_seed_tree=cKDTree(sc)
                except Exception: args._qtaim_seed_tree=None
                return int(len(idx))
            seed_state={"_qtaim_seed_coords":np.empty((0,3),float),"_qtaim_seed_labels":np.empty(0,np.int32),"_qtaim_seed_rho":np.empty(0,float)}
            args._qtaim_seed_coords=seed_state["_qtaim_seed_coords"]; args._qtaim_seed_labels=seed_state["_qtaim_seed_labels"]; args._qtaim_seed_rho=seed_state["_qtaim_seed_rho"]; args._qtaim_seed_tree=None
            return 0

        def _apply_batch_result(result):
            nonlocal recovery_attempted,recovery_resolved,recovery_seed_captures,recovery_task_completed,recovery_wave_count
            inds=[int(x) for x in result.get("indices",[])]; labs=np.asarray(result.get("labels",[-1]*len(inds)),dtype=np.int32)
            sts=list(result.get("status_by_point",["UNRESOLVED"]*len(inds))); steps_r=np.asarray(result.get("steps",[0]*len(inds)),dtype=np.int32); arcs_r=np.asarray(result.get("arclength",[0.0]*len(inds)),dtype=float)
            infos=list(result.get("seed_capture_info",[None]*len(inds)))
            recovery_attempted += len(inds); recovery_task_completed += 1; recovery_seed_captures += int(result.get("seed_captures",0) or 0)
            newly=[]
            for pos,idx in enumerate(inds):
                st=str(sts[pos]) if pos<len(sts) else "UNRESOLVED"; recovery_status_counts[st]=recovery_status_counts.get(st,0)+1
                if idx<0 or idx>=len(labels): continue
                if int(labels[idx])!=-1: continue
                lab=int(labs[pos]) if pos<len(labs) else -1
                if lab>=0:
                    labels[idx]=lab; steps[idx]=int(steps_r[pos]); arcs[idx]=float(arcs_r[pos]); recovery_resolved+=1; newly.append(idx)
                    rec={"index":idx,"status":st,"atom":lab}
                    if pos<len(infos) and infos[pos] is not None: rec["seed_capture"]=infos[pos]
                    recovery.append(rec); recovery_completed_indices.add(idx)
                else:
                    recovery.append({"index":idx,"status":st,"fractions":None})
            # One local reverse-neighbour propagation after each completed batch.  Measure
            # actual label transitions so bookkeeping cannot overstate progress.
            if newly and reverse_knn_ptr is not None and (recovery_task_completed % wavefront_batches == 0):
                before=int(np.count_nonzero((labels<0)&(labels!=-3)))
                recovery_wave_count+=1
                wave=_recovery_wavefront_rescue(newly,recovery_wave_count)
                after=int(np.count_nonzero((labels<0)&(labels!=-3)))
                gain=max(0,before-after)
                if gain:
                    recovery_resolved+=gain
                    for ii in wave.get("accepted_indices",[]):
                        jj=int(ii)
                        if 0<=jj<len(labels) and int(labels[jj])>=0:
                            recovery.append({"index":jj,"status":"WAVEFRONT_RESCUE","atom":int(labels[jj])}); recovery_completed_indices.add(jj)
                    _refresh_seed_state()
            args._qtaim_recovery_resolved_count=int(recovery_resolved)
            return newly

        recovery_live_path=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"grid_recovery_live.json"
        def _write_recovery_live_v23(active=0,longest=0.0):
            now=time.perf_counter(); unresolved_now=int(np.count_nonzero((labels<0)&(labels!=-3)))
            rate=recovery_attempted/max(now-recovery_t0,1e-9)
            payload={"schema":"qtaim-grid-recovery-live-v3","timestamp":datetime.now(timezone.utc).isoformat(),
                     "attempted":int(recovery_attempted),"total":int(recovery_total),"attempted_percent":float(100.0*recovery_attempted/max(1,recovery_total)),
                     "resolved":int(recovery_resolved),"resolved_percent":float(100.0*recovery_resolved/max(1,recovery_total)),
                     "unresolved_now":unresolved_now,"active_workers":int(active),"rate_attempts_s":float(rate),
                     "eta_resolution_s":(float((recovery_total-recovery_resolved)/max(recovery_resolved/max(now-recovery_t0,1e-9),1e-12)) if recovery_resolved else None),
                     "seed_captures":int(recovery_seed_captures),"task_completions":int(recovery_task_completed),
                     "status_counts":dict(recovery_status_counts),"longest_task_s":float(longest)}
            try:
                tmp=recovery_live_path.with_name(recovery_live_path.name+".tmp"); write_json(tmp,payload); os.replace(tmp,recovery_live_path)
            except Exception: pass

        _write_recovery_live_v23(active=0)
        requested_recovery_integrator=str(getattr(args,"qtaim_recovery_integrator","rk45_scalar")).lower()
        effective_recovery_integrator=requested_recovery_integrator
        args._qtaim_recovery_effective_integrator=effective_recovery_integrator
        if recovery_total:
            log(f"GRID RECOVERY V3 START: candidates={recovery_total} batch_size={batch_size} max_attempts={max_attempts} requested={requested_recovery_integrator}", "INFO")

        # Reference equivalence probe for the selected batch engine.  In strict mode,
        # disagreement is a routing decision: the authoritative fallback becomes
        # scalar Dormand--Prince rather than continuing with a known-disagreeing vector
        # approximation.
        # subset with scalar Dormand-Prince before trusting the production recovery path.
        if recovery_total and bool(getattr(args,"qtaim_recovery_reference_probe_enabled",True)):
            probe_n=min(int(getattr(args,"qtaim_recovery_reference_probe_points",16)),recovery_total)
            probe_idx=np.asarray(recovery_candidates[:probe_n],dtype=np.int64)
            try:
                pcoords=np.asarray(coords[probe_idx],float)
                probe_args=_qtaim_clone_namespace(args)
                probe_args.qtaim_trace_seed_capture=False
                probe_args._qtaim_seed_tree=None; probe_args._qtaim_seed_coords=np.empty((0,3)); probe_args._qtaim_seed_labels=np.empty((0,),dtype=np.int32); probe_args._qtaim_seed_rho=np.empty((0,),dtype=float)
                if requested_recovery_integrator in {"silvi_rk2","silvi_offgrid_rk2","rk45_scalar","rk45","dormand_prince","strict_rk45"}:
                    bl=[]; bsteps=[]; bars=[]; probe_args.basin_h0=min(float(getattr(probe_args,"basin_h0",0.04)),0.08); probe_args.basin_hmax=min(float(getattr(probe_args,"basin_hmax",0.15)),0.20)
                    if requested_recovery_integrator in {"silvi_rk2","silvi_offgrid_rk2"}:
                        bl_arr,bs_arr,ba_arr,bmeta=_trace_grid_block_silvi_rk2(field,pcoords,nuclei,probe_args)
                        bl=list(np.asarray(bl_arr,dtype=int)); bsteps=list(np.asarray(bs_arr,dtype=int)); bars=list(np.asarray(ba_arr,dtype=float))
                    else:
                        for pp in pcoords:
                            rr=_trace_one_rk45_diagnostic(field,pp,nuclei,probe_args,attractor_radius=float(args.grid_trust_radius))
                            bl.append(int(rr.get("atom",-1)) if rr.get("status") in {"NUCLEAR","SEED_CAPTURE"} else -1); bsteps.append(int(rr.get("steps",0))); bars.append(float(rr.get("arclength",0.0)))
                    ref=[]
                    for pp in pcoords:
                        rr=_trace_one_rk45_diagnostic(field,pp,nuclei,probe_args,attractor_radius=float(args.grid_trust_radius))
                        ref.append(int(rr.get("atom",-1)) if rr.get("status") in {"NUCLEAR","SEED_CAPTURE"} else -1)
                else:
                    bl,bsteps,bars,bmeta=_trace_grid_block_adaptive_heun(field,pcoords,nuclei,probe_args)
                    ref=[]
                    for pp in pcoords:
                        rr=_trace_one_rk45_diagnostic(field,pp,nuclei,probe_args,attractor_radius=float(args.grid_trust_radius))
                        ref.append(int(rr.get("atom",-1)) if rr.get("status") in {"NUCLEAR","SEED_CAPTURE"} else -1)
                probe_pass=bool(np.array_equal(np.asarray(np.asarray(bl)>=0,dtype=np.int8),np.asarray(np.asarray(ref)>=0,dtype=np.int8)) and np.all((np.asarray(bl)<0)|(np.asarray(bl)==np.asarray(ref))))
                bl_arr=np.asarray(bl,dtype=np.int32); ref_arr=np.asarray(ref,dtype=np.int32)
                both_unresolved=bool(np.all(bl_arr<0) and np.all(ref_arr<0))
                resolution_mismatch=bool(np.any((bl_arr>=0)!=(ref_arr>=0)))
                label_mismatch=bool(np.any((bl_arr>=0)&(ref_arr>=0)&(bl_arr!=ref_arr)))
                comparable_resolved=bool(np.any(bl_arr>=0) or np.any(ref_arr>=0))
                honest_probe_pass=bool(comparable_resolved and not both_unresolved and not resolution_mismatch and not label_mismatch)
                probe_status=("PASS" if honest_probe_pass else "BOTH_UNRESOLVED" if both_unresolved else "RESOLUTION_MISMATCH" if resolution_mismatch else "LABEL_MISMATCH")
                probe={"schema":"qtaim-recovery-reference-probe-v4","points":probe_n,"production":requested_recovery_integrator,"reference":"independent-cross-method-check","labels":bl_arr.tolist(),"reference_labels":ref_arr.tolist(),"PASS":honest_probe_pass,"status":probe_status,"both_unresolved":both_unresolved,"resolution_mismatch":resolution_mismatch,"label_mismatch":label_mismatch,"comparable_resolved":comparable_resolved,"production_steps":np.asarray(bsteps).tolist()}
                probe_pass=honest_probe_pass
                write_json(Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"recovery_vectorized_reference_probe.json",probe)
                log("QTAIM recovery/reference probe: "+str(probe),"OK" if probe_pass else "WARN")
                # BOTH_UNRESOLVED is not a disagreement: neither method produced a basin
                # label on the sampled points, so no cross-method numerical contradiction
                # has been established.  Strict fallback is authorized only by an actual
                # resolved-vs-unresolved or resolved-label mismatch.
                probe_disagreement=bool(resolution_mismatch or label_mismatch)
                if probe_disagreement and bool(getattr(args,"strict",False)) and bool(getattr(args,"qtaim_recovery_strict_fallback_to_rk45",True)):
                    effective_recovery_integrator="rk45_scalar"
                    args._qtaim_recovery_effective_integrator=effective_recovery_integrator
                    log("GRID RECOVERY ROUTING: independent reference probe found an actual resolved-label disagreement; strict mode has switched the authoritative recovery backend to scalar Dormand--Prince RK45.","WARN")
                elif probe_disagreement and bool(getattr(args,"strict",False)):
                    fail("Recovery backend disagrees with scalar RK45 reference and strict fallback is disabled")
                elif both_unresolved:
                    log("GRID RECOVERY ROUTING: reference probe INCONCLUSIVE (both methods unresolved); retaining requested vectorized recovery backend.","INFO")
            except Exception as exc:
                log(f"QTAIM recovery vectorized/reference probe unavailable: {type(exc).__name__}: {exc}","WARN")

        remaining=_remaining_indices()
        while remaining:
            payloads=_make_payloads(remaining)

            # Producer/consumer schema is part of the scientific execution contract.
            # Both process-pool and serial recovery must consume exactly:
            # (batch_id, indices, points, attractor_radius, effective_integrator).
            bad_payloads=[
                (i, len(p) if hasattr(p,"__len__") else None, type(p).__name__)
                for i,p in enumerate(payloads)
                if not isinstance(p,(tuple,list)) or len(p)!=5
            ]
            if bad_payloads:
                fail(
                    "QTAIM recovery payload contract violated: "
                    f"expected 5-field payloads, bad={bad_payloads[:8]}"
                )

            if use_parallel and payloads:
                try:
                    _refresh_seed_state()
                    with _QTAIMPoolGuard(field,nuclei,args,recovery_workers,"grid-recovery",worker_state=seed_state) as pool:
                        pending={}; next_pos=0
                        while next_pos<len(payloads) and len(pending)<max(1,recovery_workers*2):
                            bid,idxs,pts,aradius,eff_payload=payloads[next_pos]; next_pos+=1
                            for ii in idxs: attempt_count[int(ii)]=attempt_count.get(int(ii),0)+1
                            ar=pool.apply_async(_qtaim_worker_recovery_batch,((bid,idxs,pts,aradius,eff_payload),)); ar._qtaim_submit_time=time.perf_counter(); pending[ar]=bid
                        while pending:
                            finished=[]
                            for ar,bid in list(pending.items()):
                                if ar.ready():
                                    try: result=ar.get(timeout=0)
                                    except Exception as exc: result={"batch_id":bid,"indices":payloads[bid][1],"labels":[-1]*len(payloads[bid][1]),"steps":[0]*len(payloads[bid][1]),"arclength":[0.0]*len(payloads[bid][1]),"status_by_point":[type(exc).__name__]*len(payloads[bid][1])}
                                    finished.append((ar,result))
                            now=time.perf_counter(); longest=max([0.0]+[now-float(getattr(ar,"_qtaim_submit_time",now)) for ar in pending])
                            args._qtaim_recovery_resolved_count=int(recovery_resolved)
                            _qtaim_recovery_terminal_progress(args,recovery_attempted,recovery_total,recovery_t0,len(pending),0,recovery_task_completed,longest,force=False,service_workers=recovery_workers)
                            if now-last_plain>=float(getattr(args,"qtaim_recovery_plain_status_seconds",15.0)):
                                rate=recovery_attempted/max(now-recovery_t0,1e-9)
                                log(f"GRID RECOVERY heartbeat: attempted={recovery_attempted}/{recovery_total} ({100.0*recovery_attempted/max(1,recovery_total):.2f}%) resolved={recovery_resolved} unresolved={int(np.count_nonzero((labels<0)&(labels!=-3)))} active={len(pending)} rate={rate:.2f}pt/s seeds={recovery_seed_captures}","INFO")
                                _write_recovery_live_v23(active=len(pending),longest=longest); last_plain=now
                            if not finished:
                                time.sleep(0.05); continue
                            for ar,result in finished:
                                pending.pop(ar,None); _apply_batch_result(result)
                            args._qtaim_recovery_resolved_count=int(recovery_resolved)
                            _qtaim_recovery_terminal_progress(args,recovery_attempted,recovery_total,recovery_t0,len(pending),0,recovery_task_completed, longest, force=True, service_workers=recovery_workers)
                            # Fill free slots with fresh batches from current label state.
                            while next_pos<len(payloads) and len(pending)<max(1,recovery_workers*2):
                                bid,idxs,pts,aradius,eff_payload=payloads[next_pos]; next_pos+=1
                                idxs=[int(i) for i in idxs if int(labels[int(i)])==-1 and attempt_count.get(int(i),0)<max_attempts]
                                if not idxs: continue
                                for ii in idxs: attempt_count[ii]=attempt_count.get(ii,0)+1
                                ar=pool.apply_async(_qtaim_worker_recovery_batch,((bid,idxs,np.asarray(coords[idxs],float),aradius,eff_payload),)); ar._qtaim_submit_time=time.perf_counter(); pending[ar]=bid
                            _write_recovery_live_v23(active=len(pending),longest=longest)
                except Exception as exc:
                    log(f"GRID RECOVERY vectorized parallel backend failed: {type(exc).__name__}: {exc}; using serial vectorized fallback","WARN")
                    use_parallel=False
            else:
                for bid,idxs,pts,aradius,eff_payload in payloads:
                    idxs=[int(i) for i in idxs if int(labels[int(i)])==-1 and attempt_count.get(int(i),0)<max_attempts]
                    if not idxs: continue
                    for ii in idxs: attempt_count[ii]=attempt_count.get(ii,0)+1
                    batch_integrator=str(eff_payload if eff_payload is not None else effective_recovery_integrator).lower()
                    if batch_integrator in {"silvi_rk2","silvi_offgrid_rk2","rk45_scalar","rk45","dormand_prince","strict_rk45"}:
                        trace_args=argparse.Namespace(**vars(args)); trace_args.basin_h0=min(float(getattr(args,"basin_h0",0.04)),0.08); trace_args.basin_hmax=min(float(getattr(args,"basin_hmax",0.15)),0.20)
                        if batch_integrator in {"silvi_rk2","silvi_offgrid_rk2"}:
                            lab,st,ar,meta=_trace_grid_block_silvi_rk2(field,np.asarray(coords[idxs],float),nuclei,trace_args)
                        else:
                            lab=[]; st=[]; ar=[]; meta={"integrator":"rk45_scalar","seed_captures":0,"seed_capture_info":[]}
                            for pp in np.asarray(coords[idxs],float):
                                rr=_trace_one_rk45_diagnostic(field,pp,nuclei,trace_args,attractor_radius=float(args.grid_trust_radius),max_arclength=float(getattr(trace_args,"qtaim_trace_stagnation_max_arc_bohr",128.0)))
                                lab.append(int(rr.get("atom",-1)) if rr.get("status") in {"NUCLEAR","SEED_CAPTURE"} else -1); st.append(int(rr.get("steps",0))); ar.append(float(rr.get("arclength",0.0)))
                    else:
                        lab,st,ar,meta=_trace_grid_block_adaptive_heun(field,np.asarray(coords[idxs],float),nuclei,args)
                    _apply_batch_result({"batch_id":bid,"indices":idxs,"labels":np.asarray(lab).tolist(),"steps":np.asarray(st).tolist(),"arclength":np.asarray(ar).tolist(),"status_by_point":["NUCLEAR" if int(x)>=0 else "UNRESOLVED" for x in lab],"seed_captures":meta.get("seed_captures",0),"seed_capture_info":meta.get("seed_capture_info",[])})
            new_remaining=_remaining_indices()
            if len(new_remaining)>=len(remaining) and not use_parallel:
                break
            if len(new_remaining)>=len(remaining) and use_parallel:
                # No further scientific progress was achieved in this pass. Do not spin
                # indefinitely. The next phase creates explicit unresolved diagnostics.
                break
            remaining=new_remaining
            args._qtaim_recovery_resolved_count=int(recovery_resolved)
            _write_recovery_live_v23(active=0)

        final_unresolved=int(np.count_nonzero((labels<0)&(labels!=-3)))
        args._qtaim_recovery_status_counts=dict(recovery_status_counts)
        args._qtaim_recovery_attempted=int(recovery_attempted)
        args._qtaim_recovery_task_completions=int(recovery_task_completed)
        args._qtaim_recovery_wave_count=int(recovery_wave_count)
        log(f"GRID RECOVERY COMPLETE: attempted={recovery_attempted} resolved={recovery_resolved} unresolved_now={final_unresolved} seed_captures={recovery_seed_captures} task_completions={recovery_task_completed} wavefront_waves={recovery_wave_count} status_counts={recovery_status_counts} elapsed={time.perf_counter()-recovery_t0:.2f}s","INFO")
        args._qtaim_recovery_resolved_count=int(recovery_resolved)
        _write_recovery_live_v23(active=0); _qtaim_trace_terminal_progress_end()

    # Independent validation of the new seed-capture accelerator. This check is deliberately
    # performed with seed capture disabled so it tests the physical trajectory assignment,
    # not the accelerator against itself.
    if bool(getattr(args,"qtaim_trace_seed_capture_validation",True)):
        cap_records=[r for r in recovery if str(r.get("status"))=="SEED_CAPTURE" and int(r.get("index",-1))>=0]
        sample_n=min(len(cap_records),max(0,int(getattr(args,"qtaim_trace_seed_capture_validation_points",32))))
        val={"enabled":bool(cap_records),"sampled":0,"mismatches":0,"indices":[],"status":"SKIPPED" if sample_n==0 else "PASS"}
        if sample_n:
            ids=np.linspace(0,len(cap_records)-1,sample_n,dtype=int); p_args=_qtaim_clone_namespace(args); p_args.qtaim_trace_seed_capture=False
            p_args._qtaim_seed_tree=None; p_args._qtaim_seed_coords=np.empty((0,3)); p_args._qtaim_seed_labels=np.empty((0,),dtype=np.int32); p_args._qtaim_seed_rho=np.empty((0,),dtype=float)
            for sid in np.unique(ids):
                rec=cap_records[int(sid)]; idx=int(rec["index"]); expected=int(rec["atom"])
                try: rr=_trace_one_rk45_diagnostic(field,np.asarray(coords[idx],float),nuclei,p_args,attractor_radius=float(args.grid_trust_radius))
                except Exception: rr={"status":"EXCEPTION","atom":-1}
                val["sampled"]+=1; val["indices"].append(idx)
                got=int(rr.get("atom",-1)) if str(rr.get("status")) in {"NUCLEAR","SEED_CAPTURE"} else -1
                if got!=expected: val["mismatches"]+=1
            if val["mismatches"]: val["status"]="FAIL"
        args._qtaim_seed_capture_validation=val
        log("QTAIM seed-capture independent validation: "+str(val),"OK" if val["status"] in {"PASS","SKIPPED"} else "FATAL")
        if bool(getattr(args,"strict",False)) and val["status"]=="FAIL":
            fail("Continuous seed-capture accelerator disagrees with independent scalar trajectory validation")

    args._qtaim_grid_screening_meta={"enabled":bool(getattr(args,"qtaim_tail_screening",True)),"screened_points":int(np.count_nonzero(screened)),"electron_number_error_bound":float(screen_bound),"moment_error_bound":float(moment_bound),"trust_radii_bohr":[float(x) for x in trust_radii], "trust_sphere_audit":dict(getattr(args,"_qtaim_atomic_trust_audit",{}) or {}),"cellular_assigned_points":int(np.count_nonzero(cellular_assigned)),"offgrid_traced_points":int(len(rem)),"seed_capture_enabled":bool(getattr(args,"qtaim_trace_seed_capture",True)),"seed_capture_validation":dict(getattr(args,"_qtaim_seed_capture_validation",{}) or {}),"recovery_attempted":int(getattr(args,"_qtaim_recovery_attempted",0)),"recovery_resolved":int(getattr(args,"_qtaim_recovery_resolved_count",0)),"recovery_status_counts":dict(getattr(args,"_qtaim_recovery_status_counts",{}) or {}),"recovery_wavefront_waves":int(getattr(args,"_qtaim_recovery_wave_count",0)),"elapsed_s":float(time.perf_counter()-t0),
                                        "trace_cost_model":dict(getattr(args,"_qtaim_trace_cost_model",{}) or {}),
                                        "rho_first_prepass":dict(getattr(args,"_qtaim_grid_rho_first_runtime",{}) or {}),
                                        "gradient_prepass":dict(getattr(args,"_qtaim_grid_gradient_runtime",{}) or {}),
                                        "gradient_prepass_deferred":bool(getattr(args,"qtaim_grid_rho_first",True)),
                                         "graph_rescue_pre":dict(getattr(args,"_qtaim_graph_rescue_pre",{}) or {}), "partition_reconciliation":dict(getattr(args,"_qtaim_grid_partition_reconciliation",{}) or {}),
                                        "silvi_density_ordered":dict(getattr(args,"_qtaim_silvi_density_ordered_stats",{}) or {}),
                                        "discrete_ascent_seed_cache":dict(getattr(args,"_qtaim_discrete_ascent_stats",{}) or {})}
    _print_grid_debug(coords,weights,labels,steps,arcs,recovery,args._qtaim_grid_screening_meta,args,"after-hybrid"); return labels,steps,arcs,recovery

def _print_grid_debug(coords, weights, labels, steps, arcs, recovery, grid_meta, args, stage="grid"):
    """Print only high-value diagnostics for grid-attractor debugging."""
    if not getattr(args, "debug_grid", True):
        return
    labels_i = np.asarray(labels, dtype=int)
    resolved = labels_i >= 0
    unresolved = (labels_i < 0) & (labels_i != -3)
    uniq, cnt = np.unique(labels_i[resolved], return_counts=True) if np.any(resolved) else (np.array([],int), np.array([],int))
    print("", flush=True)
    log(f"GRID-DEBUG [{stage}] points={len(coords)} weight_sum={np.sum(weights):.12e}", "DEBUG")
    log(f"GRID-DEBUG [{stage}] resolved={np.count_nonzero(resolved)} unresolved={np.count_nonzero(unresolved)}", "DEBUG")
    if len(uniq):
        log("GRID-DEBUG basin counts: " + ", ".join(f"A{int(a)}={int(c)}" for a,c in zip(uniq,cnt)), "DEBUG")
    if np.any(unresolved):
        ui = np.flatnonzero(unresolved)
        # Status summary from recovery records
        rs={}
        for r in recovery:
            st=str(r.get("status","UNKNOWN")); rs[st]=rs.get(st,0)+1
        if rs:
            log("GRID-DEBUG recovery statuses: " + ", ".join(f"{k}={v}" for k,v in sorted(rs.items())), "DEBUG")
        log(f"GRID-DEBUG unresolved step stats: min={steps[ui].min()} max={steps[ui].max()} mean={steps[ui].mean():.1f}", "DEBUG")
        log(f"GRID-DEBUG unresolved arclength: min={arcs[ui].min():.3e} max={arcs[ui].max():.3e} mean={arcs[ui].mean():.3e}", "DEBUG")
        # Sample only a few points, never thousands.
        sample=ui[:min(8,len(ui))]
        nuclei=np.asarray(args._debug_nuclei, float) if hasattr(args,'_debug_nuclei') else None
        for j in sample:
            if nuclei is not None:
                d=np.linalg.norm(nuclei-coords[j],axis=1)
                dmin=float(d.min())
            else:
                dmin=float('nan')
            log(f"GRID-DEBUG unresolved[{int(j)}]: xyz={coords[j].round(6).tolist()} d_nuc={dmin:.6e} steps={int(steps[j])} arc={arcs[j]:.6e}", "DEBUG")
    if len(steps):
        log(f"GRID-DEBUG path steps: min={steps.min()} max={steps.max()} mean={steps.mean():.1f}", "DEBUG")
    log(f"GRID-DEBUG recovery records={len(recovery)}", "DEBUG")

def _qtaim_write_quadrature_telemetry_csv(stage_dir, records):
    """Write a machine-readable per-level performance telemetry table."""
    path=Path(stage_dir)/"quadrature_telemetry.csv"
    fields=[
        "level","npoints","block_size","workers","memory_mode","available_mb",
        "parent_rss_start_mb","parent_rss_peak_mb","worker_rss_p90_mb","worker_rss_ema_mb",
        "worker_rss_highwater_mb","n_screened","n_cellular","n_boundary","n_batches",
        "grid_wall_seconds","property_wall_seconds","wall_seconds_total",
        "max_property_delta","successive_max_delta","electron_delta","PASS"
    ]
    rows=[]
    for r in records:
        t=dict(r.get("telemetry",{}) or {})
        rows.append({k:t.get(k,r.get(k,"")) for k in fields})
    with path.open("w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    return path


def _qtaim_independent_equal_weight_sphere(npoints):
    """Independent deterministic equal-weight spherical direction set. AIMAll cardinalities are benchmarks only; AIMAll private GS generation is not reproduced."""
    n=int(npoints)
    if n<=0: raise ValueError("Independent equal-weight spherical rule requires npoints>0")
    i=np.arange(n,dtype=float)
    z=-1.0+2.0*(i+0.5)/float(n)
    phi=(i+1.0)*np.pi*(3.0-np.sqrt(5.0))
    st=np.sqrt(np.maximum(0.0,1.0-z*z))
    dirs=np.column_stack((st*np.cos(phi),st*np.sin(phi),z))
    weights=np.full(n,4.0*np.pi/float(n),dtype=float)
    return dirs,weights


def _qtaim_aimall_observable_atom_angular_profile(atom,bcp_count,args):
    """Choose observed Auto angular tiers, with an explicit Laplacian-only refinement tier."""
    if not bool(getattr(args,"qtaim_aimall_observable_fidelity",True)):
        return "product_gl",None,None,{"mode":"GENERAL"}
    b=int(bcp_count)
    base_n=4500 if b>=3 else (2700 if b==2 else 1800)
    # Closure-driven angular escalation (see _qtaim_build_ray_basin_with_closure_escalation):
    # all atoms use a multiple of the observed AIMAll cardinality when the electron
    # closure of the previous build was not reached.
    base_n=int(base_n*max(1,int(getattr(args,"_qtaim_closure_angular_multiplier",1) or 1)))
    if bool(getattr(args,"_qtaim_laplacian_angular_retry_active",False)):
        multiplier=int(getattr(args,"qtaim_laplacian_retry_angular_multiplier",2))
        if multiplier<2 or multiplier>4:
            raise ValueError(f"qtaim_laplacian_retry_angular_multiplier must be in [2,4], got {multiplier}")
        n=base_n*multiplier
        return "independent_equal_weight",n,1,{
            "mode":"LAPLACIAN_ONLY_ANGULAR_REFINEMENT",
            "atom":int(atom),"bcp_count":b,
            "baseline_angular_points":int(base_n),
            "angular_multiplier":int(multiplier),
            "angular_points":int(n),
        }
    return "independent_equal_weight",base_n,1,{"mode":"OBSERVED_CARDINALITY_BENCHMARK","atom":int(atom),"bcp_count":b,"angular_points":base_n}


def _qtaim_laplacian_retry_domain_schedule(domain_radii, base_radius, active):
    """Return the work-domain schedule, freezing it for Laplacian-only angular trials.

    Angular resolution is being tested independently. If a candidate changes the
    electron count, extending the radial domain at the same time would confound the
    error source and violate the retry's same-domain transaction contract. Therefore
    an active angular retry is limited to the exact starting work radius; normal runs
    retain their unchanged incremental-domain schedule.
    """
    radii=[float(x) for x in domain_radii]
    if not active:
        return radii
    base=float(base_radius)
    if not math.isfinite(base) or base<=0.0:
        raise ValueError(f"Invalid frozen Laplacian-retry work radius: {base_radius!r}")
    if not radii or not all(math.isfinite(x) and x>0.0 for x in radii):
        raise ValueError("Invalid incremental-domain schedule for Laplacian angular retry")
    if abs(radii[0]-base)>1.0e-8:
        raise RuntimeError(
            f"Laplacian angular retry cannot freeze a schedule whose first radius "
            f"{radii[0]:.12g} differs from base R_work {base:.12g}"
        )
    return [base]


def _qtaim_ray_angular_manifest(dirs, weights, *, rule, npolar=None, nazimuth=None):
    """Content-addressed identity for indexed angular directions and weights."""
    d=np.asarray(dirs,float); w=np.asarray(weights,float).ravel()
    if d.ndim!=2 or d.shape[1]!=3 or len(d)!=len(w) or len(d)==0:
        raise ValueError(f"Invalid angular manifest shapes: dirs={d.shape} weights={w.shape}")
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(w)):
        raise ValueError("Angular manifest contains non-finite values")
    if np.any(np.linalg.norm(d,axis=1)<=0.0):
        raise ValueError("Angular manifest contains zero-length direction")
    d=np.ascontiguousarray(d,dtype=np.float64); w=np.ascontiguousarray(w,dtype=np.float64)
    idx=np.arange(len(d),dtype=np.int64)
    d_hash=_qtaim_cache_array_hash(d); w_hash=_qtaim_cache_array_hash(w); idx_hash=_qtaim_cache_array_hash(idx)
    paired=_qtaim_cache_hash({"schema":"qtaim-ray-angular-indexed-pair-v1","n":int(len(d)),"index_hash":idx_hash,"dirs_hash":d_hash,"weights_hash":w_hash})
    return {"schema":"qtaim-ray-angular-manifest-v1","rule":str(rule),"n_points":int(len(d)),
            "npolar":int(npolar) if npolar is not None else None,"nazimuth":int(nazimuth) if nazimuth is not None else None,
            "index_hash":idx_hash,"dirs_hash":d_hash,"weights_hash":w_hash,"indexed_pair_hash":paired}


def _qtaim_ray_angular_quadrature(npolar, nazimuth, *, rule="product_gl"):
    """Deterministic spherical angular quadrature for IAS atomic rays.

    Production default: spherical-polar product Gauss-Legendre in cos(theta)
    times uniform azimuth.  AIMAll documents its default outer angular quadrature
    as "Auto (GS4 Start)" (start from a GS4 grid and increase it only if necessary;
    AIMQB manual, version 19.10.12) but does not publish how the GS grids are built,
    so this implementation uses an auditable product-Gauss rule and makes no claim
    to reproduce them.  A deterministic very-small azimuth rotation is used to avoid
    exact ray/triangle-edge coincidences; Lebedev remains an explicit alternate.
    """
    mode=str(rule).strip().lower()
    npol_req=int(npolar); naz_req=int(nazimuth)
    if mode=="independent_equal_weight":
        dkey=int(npol_req if npol_req>0 else naz_req)
        if dkey<=0: raise ValueError(f"Invalid independent equal-weight spherical point count: {dkey}")
        cache_key=("independent_equal_weight",dkey)
    elif mode in {"product_gl","gauss_legendre"}:
        npol=max(4,npol_req); naz=max(8,naz_req)
        phi_shift_fraction=float(DEFAULTS.get("qtaim_ray_product_gl_phi_offset_fraction",0.5)) if "DEFAULTS" in globals() else 0.5
        phi_shift_fraction=phi_shift_fraction%1.0
        cache_key=("product_gl",npol,naz,round(phi_shift_fraction,12))
    else:
        cache_key=(mode,npol_req,naz_req)
    cached=_QTAIM_ANGULAR_GRID_MEMO.get(cache_key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy()
    if mode=="independent_equal_weight":
        dkey=int(npol_req if npol_req>0 else naz_req)
        if dkey<=0: raise ValueError(f"Invalid independent equal-weight spherical point count: {dkey}")
        dirs,weights=_qtaim_independent_equal_weight_sphere(dkey)
    elif mode=="lebedev":
        npts=npol_req
        supported=set(map(int,LEBEDEV_NGRID))
        if npts not in supported:
            raise ValueError(f"Unsupported Lebedev grid size {npts}; supported={sorted(supported)}")
        g=MakeAngularGrid(npts); arr=np.asarray(g,float)
        if arr.ndim!=2 or arr.shape[1]<4: raise RuntimeError(f"Invalid PySCF Lebedev angular grid shape={arr.shape}")
        dirs=np.asarray(arr[:,:3],float)
        weights=np.asarray(arr[:,3],float)*(4.0*np.pi)
        norms=np.linalg.norm(dirs,axis=1)
        if np.any(norms<=0.0): raise RuntimeError("Lebedev grid contains zero-length direction")
        dirs=dirs/norms[:,None]
    elif mode in {"product_gl","gauss_legendre"}:
        x,w=_qtaim_leggauss(npol)
        phi=(2.0*np.pi/float(naz))*(np.arange(naz,dtype=float)+phi_shift_fraction)
        dirs=[]; weights=[]
        for xi,wi in zip(x,w):
            st=np.sqrt(max(0.0,1.0-float(xi)*float(xi)))
            for ph in phi:
                dirs.append((st*np.cos(ph),st*np.sin(ph),float(xi)))
                weights.append(float(wi)*(2.0*np.pi/float(naz)))
        dirs=np.asarray(dirs,float); weights=np.asarray(weights,float)
    else:
        raise ValueError(f"Unknown QTAIM angular rule: {rule!r}")
    if len(_QTAIM_ANGULAR_GRID_MEMO)>=_QTAIM_ANGULAR_GRID_MEMO_MAX:
        _QTAIM_ANGULAR_GRID_MEMO.pop(next(iter(_QTAIM_ANGULAR_GRID_MEMO)))
    _QTAIM_ANGULAR_GRID_MEMO[cache_key]=(np.asarray(dirs,float).copy(),np.asarray(weights,float).copy())
    return np.asarray(dirs,float),np.asarray(weights,float)
