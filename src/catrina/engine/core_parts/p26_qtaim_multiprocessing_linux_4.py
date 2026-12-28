# CATRINA engine, part p26_qtaim_multiprocessing_linux_4: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | 4
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 27402-30237 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_compact_problem_atoms_from_auto_witness(meta, Lroute, args):
    """Select Auto problem atoms from independent baseline evidence.

    AIMAll Auto reruns only atoms implicated by the baseline result.  For this
    implementation the routing witness has one production selector and one diagnostic channel:
      (1) full-resolution |L(A)| selects Problem Atoms;
      (2) authoritative CAPTURED rays are recorded as local evidence only.

    A captured ray is not an AIMAll-documented standalone Auto acceptance criterion.
    It therefore cannot trigger a 2700-point retry by itself; it is retained explicitly
    so future runs can test whether capture and L(A) correlate without contaminating the
    production routing policy.
    """
    Lmap = {str(k): float(v) for k, v in (Lroute.get("L_by_atom", {}) or {}).items()}
    Lthr = float(getattr(args, "qtaim_compact_local_L_routing_tol", 5.0e-4))

    capture_by_atom = {}
    capture_reason_by_atom = {}
    for rec in (meta.get("atom_records", []) or []):
        try:
            A = int(rec.get("atom_index", -1))
        except Exception:
            continue
        if A < 0:
            continue
        counts = rec.get("ray_class_counts", {}) or {}
        captured = int(counts.get("CAPTURED", rec.get("captured_rays", 0)) or 0)
        if captured:
            capture_by_atom[str(A)] = captured
            reasons = []
            if int(rec.get("pre_ias_missing_frontier_captured", 0) or 0):
                reasons.append("PRE_IAS_MISSING_FRONTIER_CAPTURED")
            # The per-atom record may only expose the aggregate class count.
            if not reasons:
                reasons.append("CAPTURED")
            capture_reason_by_atom[str(A)] = reasons

    l_atoms = sorted(
        int(k) for k, v in Lmap.items()
        if np.isfinite(v) and abs(v) > Lthr
    )
    capture_atoms = sorted(int(k) for k, v in capture_by_atom.items() if int(v) > 0)
    # AIMAll's published Auto logic explicitly ties Outer-Ang escalation to the
    # integrated L(A) diagnostic and says that only Problem Atoms are rerun. A
    # CAPTURED ray is useful forensic evidence about a local IAS/ray event, but the
    # public documentation does not identify capture-count presence as an Auto
    # problem-atom criterion. Do not invent that criterion in production.
    #
    # AIMAll Auto also exposes a bounded Problem-Atom rerun path.  In our compact
    # CH4 production profile the producer may carry an explicit benchmark-derived
    # TOPOLOGY_HINT_ONLY list when the full L(A) audit was deliberately deferred.
    # That list is an execution hint only; ordinary L(A) routing remains unchanged.
    topology_hint_mode = str(Lroute.get("status", "")).strip() == "TOPOLOGY_HINT_ONLY"
    topology_hint_atoms=[]
    if topology_hint_mode:
        for a in (Lroute.get("problem_atoms", []) or []):
            try:
                ia=int(a)
                if 0 <= ia < int(getattr(args, "_qtaim_natm_hint", 10**9)):
                    topology_hint_atoms.append(ia)
            except (TypeError, ValueError):
                continue
        topology_hint_atoms=sorted(set(topology_hint_atoms))
    if topology_hint_mode:
        problem_atoms=list(topology_hint_atoms)
        selection_basis=str(Lroute.get("selection_basis",
                                       "AIMALL_BCP_TOPOLOGY_HINT_THEN_BOUNDED_RECOVERY"))
    else:
        problem_atoms=list(l_atoms)
        selection_basis="EXACT_L_PRIMARY_CAPTURE_DIAGNOSTIC_ONLY"

    reason_by_atom = {}
    for A in problem_atoms:
        reasons = (["AIMALL_BCP_TOPOLOGY_EXECUTION_HINT"] if topology_hint_mode
                   else ["ABS_L_ABOVE_ROUTING_TOL"])
        if A in capture_atoms:
            reasons.extend(capture_reason_by_atom.get(str(A), ["CAPTURED_DIAGNOSTIC_ONLY"]))
        reason_by_atom[str(A)] = sorted(set(reasons))

    capture_only_atoms = sorted(set(capture_atoms).difference(l_atoms))

    return {
        "problem_atoms": problem_atoms,
        "L_by_atom": Lmap,
        "L_threshold": Lthr,
        "L_problem_atoms": l_atoms,
        "captured_rays_by_atom": {str(k): int(v) for k, v in capture_by_atom.items()},
        "capture_problem_atoms": capture_atoms,
        "capture_only_atoms": capture_only_atoms,
        "routing_reason_by_atom": reason_by_atom,
        "selection_basis": selection_basis,
        "topology_hint_mode": bool(topology_hint_mode),
        "topology_hint_atoms": topology_hint_atoms,
    }


def _qtaim_compact_problem_atom_routing_selftest(strict=True):
    """Regression test for problem-atom routing of a compact LiH-like system."""
    class _Args:
        qtaim_compact_local_L_routing_tol = 5.0e-4

    meta = {
        "atom_records": [
            {"atom_index": 0, "ray_class_counts": {"CAPTURED": 10}},
            {"atom_index": 1, "ray_class_counts": {"CAPTURED": 0}},
        ]
    }
    route = _qtaim_compact_problem_atoms_from_auto_witness(
        meta, {"L_by_atom": {"0": 1.0e-6, "1": 8.0e-4}}, _Args()
    )
    expected = [1]
    failures = []
    if route["problem_atoms"] != expected:
        failures.append(f"expected_L_primary={expected} got={route['problem_atoms']}")
    if route["capture_problem_atoms"] != [0]:
        failures.append(f"capture_problem_atoms={route['capture_problem_atoms']}")
    if route["capture_only_atoms"] != [0]:
        failures.append(f"capture_only_atoms={route['capture_only_atoms']}")
    if route["L_problem_atoms"] != [1]:
        failures.append(f"L_problem_atoms={route['L_problem_atoms']}")
    if route["routing_reason_by_atom"].get("0") is not None:
        failures.append(f"reason_A0={route['routing_reason_by_atom'].get('0')}")
    out = {
        "schema": "qtaim-compact-problem-atom-routing-v1",
        "status": "PASS" if not failures else "FAIL",
        "expected_problem_atoms": expected,
        "result": route,
        "failures": failures,
    }
    if failures and strict:
        raise RuntimeError(f"QTAIM compact problem-atom routing self-test failed: {out}")
    return out


def _qtaim_compact_recovery_structural_witness(meta, mol, args):
    """Select compact-Auto recovery atoms from authoritative ray-stage structure.

    L(A) is intentionally *not* the primary selector here.  A sampled Laplacian
    estimate is a diagnostic quantity; it cannot manufacture a topology/integration
    failure.  The production selector therefore uses only concrete per-atom ray
    evidence already emitted by the authoritative IAS stage.

    Selection precedence:
      1. hard ray failures / interval failures / mesh misses / parity failures /
         endpoint-unresolved failures;
      2. captured/open-ray failure evidence that survived into the atom record;
      3. no structural candidates -> empty set (fail closed).

    A diagnostic L(A) record may still be returned to the caller for telemetry,
    but it never adds an atom to the execution set.
    """
    records=list(meta.get("atom_records",[]) or []) if isinstance(meta,dict) else []
    structural=[]
    execution=[]
    diagnostics={}
    for rec in records:
        try:
            a=int(rec.get("atom_index"))
        except Exception:
            continue
        hard=int(rec.get("hard_failures",0) or 0)
        parity=int(rec.get("parity_failures",0) or 0)
        interval=int(rec.get("interval_contract_failures",0) or 0)
        mesh=int(rec.get("mesh_misses",0) or 0)
        endpoint=int(rec.get("endpoint_unresolved",0) or 0)
        problem=int(rec.get("problem_rays",0) or 0)
        reasons=dict(rec.get("problem_reason_counts",{}) or {})
        structural_failure=bool(hard or parity or interval or mesh or endpoint)
        challenge=dict(rec.get("cellular_open_ray_challenge",{}) or {})
        different=int(challenge.get("different_atom",0) or 0)
        # IMPORTANT: problem_reason_counts is a telemetry histogram over *all*
        # ray outcomes, not a failure-only histogram.  In the benzene run it therefore
        # contains successful reasons such as SINGLE_CROSSING_TOPOLOGICAL_FAST in
        # addition to IAS_INTERSECTION_GEOMETRY_UNCERTIFIED.  Those successful labels
        # must never manufacture executable Problem-Atom evidence.
        hard_reason_counts={}
        for rr in list(rec.get("problem_ray_records_all",[]) or []):
            if not bool((rr or {}).get("hard_failure",False)):
                continue
            rr_reason=str((rr or {}).get("reason") or (rr or {}).get("failure_class") or "")
            if rr_reason:
                hard_reason_counts[rr_reason]=hard_reason_counts.get(rr_reason,0)+1
        # Diagnostic Problem Atom: every concrete production hard failure remains
        # visible for forensic accounting.
        # Executable recovery atom: only evidence that supplies a local geometric or
        # interval contradiction may authorize expensive recovery. In particular, the
        # recurring baseline class IAS_INTERSECTION_GEOMETRY_UNCERTIFIED is a domain
        # coverage condition, not by itself evidence that an individual atom needs a
        # costly angular/RK45 rerun.
        noncoverage_hard=bool(
            hard and any(
                str(k)!="IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"
                for k in hard_reason_counts
            )
        )
        actionable=bool(
            different>0 or parity>0 or interval>0 or mesh>0 or endpoint>0 or noncoverage_hard
        )
        diagnostics[str(a)]={
            "hard_failures":hard,
            "parity_failures":parity,
            "interval_contract_failures":interval,
            "mesh_misses":mesh,
            "endpoint_unresolved":endpoint,
            "problem_rays":problem,
            "problem_reason_counts":reasons,
            "hard_reason_counts":hard_reason_counts,
            "cellular_different_atom":different,
            "noncoverage_hard_failure":noncoverage_hard,
            "actionable_recovery_evidence":actionable,
        }
        if structural_failure:
            structural.append(a)
        if actionable:
            execution.append(a)

    structural=sorted(set(structural))
    execution=sorted(set(execution))
    return {
        "schema":"qtaim-compact-recovery-structural-routing-v2",
        "status":"READY" if structural else "NO_STRUCTURAL_PROBLEM_ATOMS",
        "selection_basis":"AUTHORITATIVE_RAY_STRUCTURAL_WITNESS",
        "problem_atoms":structural,
        "execution_problem_atoms":execution,
        "atom_witness":diagnostics,
        "l_a_is_not_authoritative":True,
        "fail_closed_when_empty":True,
    }


def _qtaim_weighted_stratified_basin_sample(weights, assigned, natm, max_points):
    """Deterministic per-atom stratified sample with exact weight-mass conservation.

    The returned weights aggregate every source quadrature weight in the sample bin,
    so constant integrands are integrated exactly even in diagnostic sample mode.  A
    finite sample remains a diagnostic estimate for varying integrands; it is never a
    convergence certificate.
    """
    W=np.asarray(weights,float).reshape(-1)
    A=np.asarray(assigned,np.int32).reshape(-1)
    if len(W)!=len(A):
        raise ValueError(f"weight/assignment cardinality mismatch: {len(W)} != {len(A)}")
    if not np.all(np.isfinite(W)):
        raise ValueError("non-finite basin quadrature weights")
    nall=len(W)
    if int(max_points)<=0 or nall<=int(max_points):
        return np.arange(nall,dtype=np.int64),W.copy(),{
            "sampled":False,"requested_max_points":int(max_points),"selected_points":nall,
            "weight_conservation_by_atom":{str(a):0.0 for a in range(int(natm))},
            "method":"FULL_SOURCE_WEIGHTS",
        }
    target=int(max_points)
    atom_ids={int(a):np.flatnonzero(A==int(a)) for a in range(int(natm))}
    active=[a for a,ids in atom_ids.items() if len(ids)]
    if target<len(active):
        raise ValueError(
            f"sample budget {target} is smaller than the {len(active)} represented atomic basins"
        )
    counts=np.asarray([len(atom_ids[a]) for a in active],np.int64)
    raw=target*counts.astype(float)/max(1,nall)
    alloc=np.maximum(1,np.floor(raw).astype(np.int64))
    alloc=np.minimum(alloc,counts)
    # Largest-remainder apportionment with a deterministic atom-order tie break.
    while int(np.sum(alloc))>target:
        candidates=[i for i in range(len(active)) if alloc[i]>1]
        if not candidates:
            raise ValueError("cannot honor sample point cap while representing every atom")
        i=max(candidates,key=lambda j:(alloc[j]-raw[j],counts[j],-active[j]))
        alloc[i]-=1
    while int(np.sum(alloc))<target:
        candidates=[i for i in range(len(active)) if alloc[i]<counts[i]]
        if not candidates:
            break
        i=max(candidates,key=lambda j:(raw[j]-alloc[j],counts[j],-active[j]))
        alloc[i]+=1
    selected=[]; selected_weights=[]; atom_conservation={}
    for i,a in enumerate(active):
        ids=atom_ids[a]
        groups=np.array_split(ids,int(alloc[i]))
        expected=float(np.sum(W[ids]))
        represented=0.0
        for group in groups:
            if not len(group):
                continue
            # Midpoint in deterministic basin-point order; the effective sample weight
            # is the exact sum of the original weights in this stratum.
            selected.append(int(group[len(group)//2]))
            wg=float(np.sum(W[group]))
            selected_weights.append(wg)
            represented+=wg
        atom_conservation[str(a)]=float(abs(represented-expected))
    sel=np.asarray(selected,np.int64)
    effw=np.asarray(selected_weights,float)
    if len(sel)>target or len(sel)!=len(effw):
        raise RuntimeError(f"weighted sample cardinality invariant failed: selected={len(sel)} cap={target}")
    return sel,effw,{
        "sampled":bool(len(sel)<nall),"requested_max_points":target,"selected_points":int(len(sel)),
        "weight_conservation_by_atom":atom_conservation,
        "method":"DETERMINISTIC_ATOM_STRATIFIED_BINS_WITH_CONSERVATIVE_BIN_WEIGHTS",
    }


def _qtaim_laplacian_audit_policy(*, primary_pass, audit_requested, max_points,
                                  status, audit_pass, hard_gate_eligible, sampled=False):
    """Combine primary and independent Laplacian checks without optional-audit false gates.

    An explicitly requested full audit (max_points=0) must complete and pass.  If a
    positive sample cap happens to cover the entire basin, that completed full audit is
    also authoritative.  A genuinely sampled estimate is diagnostic-only.
    """
    requested=bool(audit_requested)
    cap=max(0,int(max_points))
    stat=str(status or "NOT_RUN").upper()
    actual_full=bool(
        requested and stat=="COMPLETED" and not bool(sampled)
        and bool(hard_gate_eligible)
    )
    full_requested=bool(requested and cap==0)
    gate_applied=bool(full_requested or actual_full)
    if not requested:
        reason="AUDIT_NOT_REQUESTED_PRIMARY_GATE_ONLY"
        independent_full_pass=None
    elif actual_full:
        independent_full_pass=bool(audit_pass is True)
        reason="FULL_AUDIT_PASS" if independent_full_pass else "FULL_AUDIT_NUMERIC_FAILURE"
    elif full_requested:
        independent_full_pass=False
        reason=f"FULL_AUDIT_REQUIRED_BUT_{stat}"
    else:
        independent_full_pass=None
        reason=("SAMPLED_ESTIMATE_DIAGNOSTIC_ONLY" if stat=="SAMPLED_ESTIMATE" or sampled
                else f"OPTIONAL_PARTIAL_AUDIT_{stat}_DOES_NOT_OVERRIDE_PRIMARY_GATE")
    combined=bool(primary_pass and (not gate_applied or independent_full_pass is True))
    return {
        "PASS":combined,
        "primary_pass":bool(primary_pass),
        "audit_requested":requested,
        "max_points":cap,
        "status":stat,
        "actual_full_audit":actual_full,
        "full_audit_required":full_requested,
        "hard_gate_applied":gate_applied,
        "independent_full_pass":independent_full_pass,
        "reason":reason,
    }


def _qtaim_observable_ias_spacing_gate(edge_max, target_spacing, max_factor=1.10):
    """Evaluate the Proaim IAS path-spacing contract using its documented 10% allowance.

    The target spacing is not itself the maximum: AIMAll documentation permits a maximum
    adjacent-path spacing 10% above the selected target.  This gate is distinct from the
    stricter internal triangle-edge heuristic and is part of observable production readiness.
    """
    try:
        observed=float(edge_max); target=float(target_spacing); factor=float(max_factor)
    except Exception:
        observed=float("nan"); target=float("nan"); factor=float("nan")
    inputs_finite=bool(np.isfinite(observed) and np.isfinite(target) and np.isfinite(factor))
    inputs_valid=bool(inputs_finite and target>0.0 and factor>=1.0)
    maximum=float(target*factor) if inputs_valid else float("nan")
    passed=bool(inputs_valid and observed<=maximum + max(1.0e-12,1.0e-10*maximum))
    return {
        "schema":"qtaim-observable-ias-spacing-gate-v1",
        "PASS":passed,
        "observed_max_spacing":observed if np.isfinite(observed) else None,
        "target_spacing":target if np.isfinite(target) else None,
        "max_factor":factor if np.isfinite(factor) else None,
        "maximum_allowed_spacing":maximum if np.isfinite(maximum) else None,
        "margin":float(maximum-observed) if inputs_valid and np.isfinite(observed) else None,
        "criterion":"max adjacent IAS-path endpoint spacing <= target_spacing * max_factor",
        "source":"AIMAll manual: maximum allowable spacing is 10 percent larger than target",
    }


def _qtaim_select_ias_gap_refinement_intervals(endpoints, launch_angles, max_spacing, remaining_budget):
    """Select worst over-spaced cyclic IAS intervals deterministically, within a hard budget.

    Indices in the returned records refer to the original endpoints/launch_angles arrays.
    This is a geometry-only planner; it does not fabricate paths or certify the field.
    """
    E=np.asarray(endpoints,float); angles=np.asarray(launch_angles,float)
    budget=max(0,int(remaining_budget))
    try: gap_limit=float(max_spacing)
    except Exception: gap_limit=float("nan")
    if E.ndim!=2 or E.shape[1]!=3 or angles.shape!=(len(E),) or len(E)<3:
        raise ValueError(f"invalid IAS endpoint/angle shapes: endpoints={E.shape} angles={angles.shape}")
    if not np.all(np.isfinite(E)) or not np.all(np.isfinite(angles)):
        raise ValueError("non-finite IAS endpoints or launch angles")
    if not np.isfinite(gap_limit) or gap_limit<=0.0:
        raise ValueError(f"max_spacing must be finite and positive; got {max_spacing!r}")
    if budget==0:
        return []
    order=np.argsort(np.mod(angles,2.0*np.pi),kind="mergesort")
    nxt=np.roll(order,-1)
    gaps=np.linalg.norm(E[nxt]-E[order],axis=1)
    bad=np.flatnonzero(gaps>gap_limit + max(1.0e-12,1.0e-10*gap_limit))
    ranked=sorted((int(i) for i in bad),key=lambda i:(-float(gaps[i]),int(i)))[:budget]
    return [{
        "left_index":int(order[i]),
        "right_index":int(nxt[i]),
        "ordered_interval_index":int(i),
        "gap_before":float(gaps[i]),
    } for i in ranked]


def _qtaim_fd_laplacian_from_gradient(field, points, steps=(1e-3, 5e-4, 2.5e-4)):
    """Estimate Laplacian as div(grad rho) by central differences at several h values."""
    P=np.asarray(points,float)
    if P.ndim==1:
        P=P.reshape(1,3)
    if P.ndim!=2 or P.shape[1]!=3 or len(P)==0 or not np.all(np.isfinite(P)):
        return {"status":"ERROR","exception":"invalid_or_empty_points","points":int(len(P)) if P.ndim else 0}
    clean_steps=tuple(float(h) for h in steps)
    if not clean_steps or any((not np.isfinite(h) or h<=0.0) for h in clean_steps):
        return {"status":"ERROR","exception":"finite_positive_steps_required","steps":list(clean_steps)}
    ladder={}
    try:
        for h in clean_steps:
            lap=np.zeros(len(P),float)
            for axis in range(3):
                plus=P.copy(); minus=P.copy()
                plus[:,axis]+=h; minus[:,axis]-=h
                _,gp=field.gradient_values(plus)
                _,gm=field.gradient_values(minus)
                gp=np.asarray(gp,float); gm=np.asarray(gm,float)
                if gp.shape!=(len(P),3) or gm.shape!=(len(P),3):
                    raise ValueError(
                        f"gradient shape mismatch for h={h} axis={axis}: {gp.shape}, {gm.shape}"
                    )
                lap+=(gp[:,axis]-gm[:,axis])/(2.0*h)
            if not np.all(np.isfinite(lap)):
                raise ValueError(f"non-finite finite-difference Laplacian at h={h}")
            ladder[f"{h:.12g}"]=lap
    except Exception as exc:
        return {
            "status":"ERROR","exception":f"{type(exc).__name__}: {exc}",
            "points":int(len(P)),"steps":list(clean_steps),
        }
    selected_key=f"{clean_steps[-1]:.12g}"
    changes={}
    keys=list(ladder)
    for k0,k1 in zip(keys[:-1],keys[1:]):
        changes[f"{k0}->{k1}"]=float(np.max(np.abs(ladder[k0]-ladder[k1]),initial=0.0))
    return {
        "status":"COMPLETED","points":int(len(P)),"steps":list(clean_steps),
        "laplacian_by_step":{k:v.tolist() for k,v in ladder.items()},
        "selected_step":float(clean_steps[-1]),
        "selected_laplacian":ladder[selected_key].tolist(),
        "step_consistency_max_abs":changes,
        "max_step_consistency_abs":float(max(changes.values(),default=0.0)),
        "formula":"sum_a [grad_a(r+h e_a)-grad_a(r-h e_a)]/(2h)",
        "method":"central_difference_of_analytic_public_gradient_api",
    }


def _qtaim_basin_laplacian_audit(field, basin, mol, args):
    """Reevaluate L(A)=-1/4 integral_Omega_A laplacian(rho)dV on final basin points.

    A capped sample is deterministic and weight-conserving per atom, but it is a
    diagnostic estimate, not a full-basin certificate. The completed full audit uses
    the same absolute integral tolerance as the primary QTAIM invariant.
    """
    if not bool(getattr(args,"qtaim_ray_laplacian_audit",DEFAULTS["qtaim_ray_laplacian_audit"])):
        return {"schema":"qtaim-laplacian-basin-audit-v3","status":"DISABLED","PASS":None,
                "hard_gate_eligible":False,"diagnostic_only":True}
    X=np.asarray(basin.coords,float); W=np.asarray(basin.weights,float); Aidx=np.asarray(basin.assigned,np.int32)
    max_points=max(0,int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192)))
    if X.ndim!=2 or X.shape[1]!=3 or len(X)==0 or len(W)!=len(X) or len(Aidx)!=len(X):
        return {"schema":"qtaim-laplacian-basin-audit-v3","status":"NO_POINTS_OR_BAD_BASIN_SHAPE",
                "PASS":False,"hard_gate_eligible":False,"points":int(len(X)) if X.ndim else 0}
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(W)):
        return {"schema":"qtaim-laplacian-basin-audit-v3","status":"ERROR","PASS":False,
                "hard_gate_eligible":False,"exception":"nonfinite_basin_coordinates_or_weights"}
    try:
        sel,Ws,sampling_meta=_qtaim_weighted_stratified_basin_sample(W,Aidx,mol.natm,max_points)
        Xs=X[sel]; As=Aidx[sel]
    except Exception as exc:
        return {"schema":"qtaim-laplacian-basin-audit-v3","status":"ERROR","PASS":False,
                "hard_gate_eligible":False,"exception":f"{type(exc).__name__}: {exc}"}
    scaled=bool(sampling_meta.get("sampled",False))
    try:
        bs=max(128,min(2048,int(getattr(args,"qtaim_grid_gradient_block_min",2048))))
        try:
            bs=_qtaim_block_size_runtime(args,default=bs)
        except Exception:
            pass
        lap_chunks=[]
        lap_non0tab=None
        lap_screening_enabled=False
        try:
            if (hasattr(field,"mol") and
                    not bool(getattr(args,"qtaim_laplacian_force_unscreened",False))):
                lap_non0tab=_qtaim_make_non0tab(field.mol,Xs,args,derivative_order=3)
                lap_screening_enabled=lap_non0tab is not None
        except Exception as _screen_exc:
            lap_non0tab=None
            log(
                "QTAIM L(A) Laplacian AO screening unavailable; using exact unscreened evaluator: "
                f"{type(_screen_exc).__name__}: {_screen_exc}",
                "WARN",
            )
        for j0 in range(0,len(Xs),bs):
            j1=min(len(Xs),j0+bs)
            _mask_slice = lap_non0tab[j0:j1] if lap_non0tab is not None else None
            _,lap_j=_qtaim_eval_laplacian(
                field,Xs[j0:j1],"basin_laplacian_audit",non0tab=_mask_slice
            )
            lj=np.asarray(lap_j,float).ravel()
            if len(lj)!=(j1-j0) or not np.all(np.isfinite(lj)):
                raise ValueError(f"Laplacian cardinality/nonfinite contract failed for block {j0}:{j1}")
            lap_chunks.append(lj)
        lap=np.concatenate(lap_chunks) if lap_chunks else np.empty(0,float)
    except Exception as exc:
        return {"schema":"qtaim-laplacian-basin-audit-v3","status":"ERROR","PASS":False,
                "hard_gate_eligible":False,"sampled":scaled,"samples":int(len(Xs)),
                "full_points":int(len(X)),"exception":f"{type(exc).__name__}: {exc}"}
    out={
        "schema":"qtaim-laplacian-basin-audit-v3",
        "definition":"L(A)=-(1/4) integral_Omega_A Laplacian(rho) dV",
        "status":"SAMPLED_ESTIMATE" if scaled else "COMPLETED",
        "PASS":None if scaled else False,
        "sampled":scaled,
        "samples":int(len(Xs)),
        "full_points":int(len(X)),
        "sample_fraction":float(len(Xs)/max(1,len(X))),
        "ao_screening_enabled":bool(lap_screening_enabled),
        "ao_screening_points":int(len(Xs)) if lap_screening_enabled else 0,
        "weight_conservation_by_atom":dict(sampling_meta.get("weight_conservation_by_atom",{})),
        "sampling_method":sampling_meta.get("method"),
        "sample_budget":int(max_points),
        "hard_gate_eligible":bool(not scaled),
        "field_contract":FIELD_EVALUATOR_CONTRACT_SCHEMA,
        "field_route":"_qtaim_eval_laplacian / PhysicalDensity4C derivative AO kernel",
        "force_unscreened_reference":bool(getattr(args,"qtaim_laplacian_force_unscreened",False)),
        "spatial_quadrature_independence":False,
        "independence_scope":"independent field reevaluation on the same final basin coordinates, weights, and atom assignments; this checks field/kernel consistency, not independent spatial quadrature convergence",
        "L_by_atom":{},
        "laplacian_integral_by_atom":{},
        "L_total":None,
    }
    vals=[]; integrals=[]
    for a in range(mol.natm):
        m=(As==a)
        if not np.any(m):
            continue
        integral=float(np.dot(Ws[m],lap[m]))
        val=-0.25*integral
        out["L_by_atom"][str(a)]=val
        out["laplacian_integral_by_atom"][str(a)]=integral
        vals.append(val); integrals.append(integral)
    out["L_total"]=float(sum(vals)) if vals else 0.0
    out["max_abs_L_A"]=float(max(abs(v) for v in vals)) if vals else float("inf")
    out["max_abs_integral_laplacian"]=float(max(abs(v) for v in integrals)) if integrals else float("inf")
    # Use the exact same tolerance and object as the primary property invariant. Since
    # integral(laplacian)=-4 L(A), comparing |L(A)| directly with this tolerance would
    # incorrectly make the independent audit four times more permissive.
    tol=float(getattr(args,"laplacian_tol",getattr(args,"qtaim_ray_laplacian_tol",2e-4)))
    out["integral_tolerance"]=tol
    out["L_A_equivalent_tolerance"]=tol/4.0
    if not scaled:
        expected_atoms={str(a) for a in range(int(mol.natm))}
        represented_atoms=set(out["laplacian_integral_by_atom"])
        missing_atoms=sorted(expected_atoms-represented_atoms,key=lambda z:int(z))
        out["missing_atoms"]=missing_atoms
        out["PASS"]=bool(
            bool(integrals) and not missing_atoms
            and all(np.isfinite(v) and abs(v)<=tol for v in integrals)
        )
        out["gate_quantity"]="max_A_abs_integral_Omega_Laplacian_rho"
    else:
        out["diagnostic_only"]=True
        out["gate_quantity"]=None
    return out


def _qtaim_laplacian_integral_increment(field, coords, weights, assigned, natm, args, *, context="laplacian_increment"):
    """Integrate Laplacian(rho) by atom on a supplied point/weight partition.

    This helper is intentionally unscreened and has no acceptance side effects.  It
    is used only to audit newly added domain-shell points independently of the
    already accumulated property kernel.  Labels, weights, field values and point
    cardinality are checked before summation.
    """
    X=np.asarray(coords,float); W=np.asarray(weights,float); A=np.asarray(assigned,np.int32)
    n=int(natm)
    if X.ndim!=2 or X.shape[1]!=3 or W.ndim!=1 or A.ndim!=1 or len(X)!=len(W) or len(W)!=len(A):
        raise ValueError(f"{context}: invalid X/W/assignment shapes {X.shape}/{W.shape}/{A.shape}")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(W)):
        raise ValueError(f"{context}: non-finite coordinates or weights")
    if np.any(A<0) or np.any(A>=n):
        bad=np.unique(A[(A<0)|(A>=n)]).tolist()
        raise ValueError(f"{context}: unassigned/out-of-range atom labels {bad}")
    totals=np.zeros(n,float)
    if len(X)==0:
        return {str(i):0.0 for i in range(n)}, {"points":0,"block_size":0,"screening":False}
    try:
        block=max(128,min(8192,int(getattr(args,"qtaim_grid_gradient_block_min",2048))))
    except Exception:
        block=2048
    for j0 in range(0,len(X),block):
        j1=min(len(X),j0+block)
        _,lap=_qtaim_eval_laplacian(field,X[j0:j1],f"{context}[{j0}:{j1}]",non0tab=None)
        lj=np.asarray(lap,float).ravel()
        if len(lj)!=(j1-j0) or not np.all(np.isfinite(lj)):
            raise FloatingPointError(f"{context}: non-finite or wrong-cardinality Laplacian block {j0}:{j1}")
        totals += np.bincount(A[j0:j1],weights=W[j0:j1]*lj,minlength=n)
    return {str(i):float(totals[i]) for i in range(n)}, {
        "points":int(len(X)),"block_size":int(block),"screening":False,
        "field_route":"_qtaim_eval_laplacian_unscreened",
    }


def _qtaim_add_laplacian_integral_vectors(base, increment, natm):
    """Validated atomwise accumulation used by domain-shell convergence telemetry."""
    n=int(natm); out={}
    for a in range(n):
        k=str(a)
        if k not in base or k not in increment:
            raise ValueError(f"Laplacian integral accumulation missing atom index {a}")
        x=float(base[k]); dx=float(increment[k])
        if not np.isfinite(x) or not np.isfinite(dx):
            raise ValueError(f"Laplacian integral accumulation non-finite for atom {a}: {x}, {dx}")
        out[k]=x+dx
    return out


def _qtaim_laplacian_domain_shell_diagnostic(field, mol, args, meshes, basin, props, basin_meta, qc, state_dir):
    """Failure-only shell extension audit for the atomic Laplacian integral.

    It extends a private copy of the accepted basin and IAS mesh, adds only shell
    integrals from newly generated points, and writes a radius-by-radius telemetry
    report.  The production basin, properties, mesh, strict gate, and tolerances are
    never changed.  This is an incremental-domain sensitivity diagnostic, not a
    continuous zero-flux proof or an independent angular/radial quadrature.
    """
    root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
    out_path=root/"qtaim_laplacian_domain_convergence.json"
    tol=float(getattr(args,"laplacian_tol",2e-4))
    payload={
        "schema":"qtaim-laplacian-domain-shell-convergence-v1",
        "status":"STARTED","authoritative":False,"diagnostic_only":True,
        "script_version":SCRIPT_VERSION,
        "state_fingerprint":str(getattr(args,"_qtaim_active_state_fp","unknown-state")),
        "laplacian_tolerance":tol,"tolerance_changed":False,"gate_waived":False,
        "production_acceptance_changed":False,"continuous_zero_flux_certified":False,
        "spatial_quadrature_independent":False,
        "interpretation":"Cumulative atomwise integral(rho Laplacian) after adding the reported outer shells; shell geometry may include IAS continuation. Diagnostic only; a passing trend does not itself authorize production QC.",
        "base":{},"stages":[],"exception":None,
    }
    try:
        if not bool(qc.get("strict_gate_failures")):
            payload.update({"status":"NOT_TRIGGERED_NO_STRICT_FAILURE"})
            _atomic_write_json(out_path,payload); return payload
        base_radius=basin_meta.get("final_outer_radius",basin_meta.get("work_radius",None))
        if base_radius is None or not np.isfinite(float(base_radius)):
            contract=_qtaim_authoritative_domain_contract(args)
            base_radius=float(contract["R_work"])
        base_radius=float(base_radius)
        hard=float(_qtaim_authoritative_domain_contract(args)["R_domain_hard_ceiling"])
        raw_radii=list(getattr(args,"qtaim_laplacian_domain_probe_radii",[9.5,10.5]) or [])
        radii=sorted(set(float(x) for x in raw_radii if np.isfinite(float(x)) and float(x)>base_radius+1e-10 and float(x)<=hard+1e-10))
        if len(radii)>6:
            raise ValueError("at most six explicit Laplacian domain probe radii are permitted; hard ceiling is not appended implicitly")
        res=dict((basin_meta or {}).get("production_ray_resolution",{}) or {})
        if not res:
            raise RuntimeError("accepted basin metadata has no production_ray_resolution; refusing an unbound shell diagnostic")
        base_integrals={}
        for a in range(int(mol.natm)):
            p=props.get(a,props.get(str(a),{}))
            if not isinstance(p,dict):
                raise RuntimeError(f"missing atomic property record for atom {a}")
            raw=p.get("DelSqRho_IAS(A)",p.get("DelSqRho_integral(A)"))
            if raw is None or not np.isfinite(float(raw)):
                raise RuntimeError(f"missing/non-finite accepted Laplacian integral for atom {a}")
            base_integrals[str(a)]=float(raw)
        nbase=qc.get("electron_number",basin_meta.get("electron_number",None))
        if nbase is None or not np.isfinite(float(nbase)):
            nbase=float(sum(float((props.get(a,props.get(str(a),{}))).get("N(A)",0.0)) for a in range(int(mol.natm))))
        mesh_fp_base=_qtaim_mesh_collection_fingerprint(meshes)
        payload["base"]={
            "radius_bohr":base_radius,"electron_number":float(nbase),
            "electron_number_error":abs(float(nbase)-float(getattr(mol,"nelectron",np.nan))),
            "laplacian_integrals_by_atom":base_integrals,
            "max_abs_integral":max(abs(v) for v in base_integrals.values()),
            "ias_mesh_fingerprint":mesh_fp_base,"point_count":int(len(basin.coords)),
        }
        if not radii:
            payload.update({"status":"NOT_APPLICABLE_NO_LARGER_DOMAIN","requested_hard_ceiling":hard})
            _atomic_write_json(out_path,payload); return payload

        # Keep all geometry, caches, checkpoints and temporary mesh files in a private
        # diagnostic workspace. _qtaim_extend_basin_outer_shell may continue the IAS;
        # it must never publish that candidate into the canonical production mesh.
        probe_dir=root/"laplacian_domain_shell_workspace"
        probe_dir.mkdir(parents=True,exist_ok=True)
        diag_args=_qtaim_clone_namespace(args)
        diag_args.artifacts_dir=str(probe_dir)
        diag_args._qtaim_state_dir=str(probe_dir)
        diag_args.qtaim_ray_single_pass_small_system=False
        diag_args.qtaim_ray_laplacian_audit=False
        diag_args.qtaim_laplacian_force_unscreened=True
        diag_args._qtaim_force_finite_ias_domain=True
        diag_meshes=copy.deepcopy(list(meshes or []))
        diag_args._qtaim_primary_ias_mesh=diag_meshes
        # Seed the private workspace with its own canonical baseline mesh. Every IAS
        # continuation read/write during this diagnosis stays isolated from production.
        _ias_write_mesh_file(probe_dir/"ias_mesh.npz",diag_meshes)
        diag_basin=basin
        current_radius=base_radius
        current_integrals=dict(base_integrals)
        current_N=float(nbase)
        previous_points=len(diag_basin.coords)
        resolution=_qtaim_validate_production_ray_resolution(res,diag_args)
        payload.update({
            "requested_probe_radii_bohr":[float(x) for x in radii],
            "hard_ceiling_bohr":float(hard),
            "last_completed_radius_bohr":float(current_radius),
            "current_electron_number":float(current_N),
            "current_laplacian_integrals_by_atom":dict(current_integrals),
            "partial_results_preserved":True,
            "authoritative":False,"gate_waived":False,"production_acceptance_changed":False,
        })
        _atomic_write_json(out_path,payload)
        for target_radius in radii:
            stage_started=time.perf_counter()
            old_mesh_fp=_qtaim_mesh_collection_fingerprint(diag_meshes)
            payload["in_progress_stage"]={
                "radius_before_bohr":float(current_radius),
                "radius_target_bohr":float(target_radius),
                "mesh_fingerprint_before":old_mesh_fp,
                "started_unix_seconds":float(time.time()),
                "status":"IAS_EXTENSION_IN_PROGRESS",
                "authoritative":False,
            }
            payload["status"]="IN_PROGRESS_DIAGNOSTIC_ONLY"
            _atomic_write_json(out_path,payload)
            expanded,meta=_qtaim_extend_basin_outer_shell(
                field,mol,diag_args,diag_meshes,diag_basin,current_radius,float(target_radius),
                production_resolution=resolution,state_dir=probe_dir,
                ias_continuation_level=int(getattr(args,"grid_level",6)),
            )
            if expanded is None:
                raise RuntimeError(f"shell extension returned no candidate for {current_radius}->{target_radius}: {meta}")
            if str(meta.get("status","")) not in {"PASS","NO_EXTENSION"}:
                raise RuntimeError(f"shell extension failed for {current_radius}->{target_radius}: {meta}")
            new_total_points=len(expanded.coords)
            if new_total_points < previous_points:
                raise RuntimeError("shell extension unexpectedly removed points from the diagnostic basin")
            # Shell extension is cumulative by contract. Reject any edit/reordering of
            # points, quadrature weights or ownership labels in the existing basin.
            if (not np.array_equal(np.asarray(expanded.coords[:previous_points]),np.asarray(diag_basin.coords))
                    or not np.array_equal(np.asarray(expanded.weights[:previous_points]),np.asarray(diag_basin.weights))
                    or not np.array_equal(np.asarray(expanded.assigned[:previous_points]),np.asarray(diag_basin.assigned))):
                raise RuntimeError("shell extension changed the accepted basin prefix; incremental integral addition is invalid")
            Xnew=np.asarray(expanded.coords[previous_points:],float)
            Wnew=np.asarray(expanded.weights[previous_points:],float)
            Anew=np.asarray(expanded.assigned[previous_points:],np.int32)
            increment,lapmeta=_qtaim_laplacian_integral_increment(
                field,Xnew,Wnew,Anew,int(mol.natm),diag_args,
                context=f"domain_shell_laplacian_{current_radius:.6f}_{float(target_radius):.6f}",
            )
            cumulative=_qtaim_add_laplacian_integral_vectors(current_integrals,increment,int(mol.natm))
            shell_N=float(meta.get("shell_electrons_total",0.0) or 0.0)
            new_N=current_N+shell_N
            shell_cert=dict(meta.get("shell_domain_certificate",{}) or {})
            shell_cert_pass=bool(meta.get("status") in {"PASS","NO_EXTENSION"} and shell_cert.get("intersection_geometry_certified",False))
            endpoint_required=bool(shell_cert.get("open_ray_endpoint_certification_required",False))
            if endpoint_required:
                byatom=dict(shell_cert.get("open_ray_endpoint_certification_by_atom",{}) or {})
                shell_cert_pass=bool(shell_cert_pass and byatom and all(bool(v.get("PASS",False)) for v in byatom.values()))
            mesh_fp_new=_qtaim_mesh_collection_fingerprint(diag_meshes)
            max_abs=max(abs(float(v)) for v in cumulative.values())
            delta={k:float(cumulative[k]-current_integrals[k]) for k in cumulative}
            stage={
                "radius_before_bohr":float(current_radius),"radius_after_bohr":float(target_radius),
                "status":"COMPLETED_DIAGNOSTIC_STAGE","authoritative":False,
                "points_added":int(len(Xnew)),"cumulative_points":int(new_total_points),
                "shell_electrons":shell_N,"electron_number_cumulative":float(new_N),
                "electron_number_error_cumulative":abs(float(new_N)-float(getattr(mol,"nelectron",np.nan))),
                "laplacian_integral_increment_by_atom":increment,
                "laplacian_integral_cumulative_by_atom":cumulative,
                "laplacian_integral_delta_by_atom":delta,
                "max_abs_laplacian_integral_cumulative":float(max_abs),
                "all_atoms_within_unchanged_tolerance":bool(max_abs<=tol),
                "tolerance":tol,"tolerance_changed":False,
                "laplacian_point_evaluation":lapmeta,
                "shell_domain_certificate":shell_cert,
                "shell_certificate_pass":bool(shell_cert_pass),
                "ias_mesh_fingerprint_before":old_mesh_fp,
                "ias_mesh_fingerprint_after":mesh_fp_new,
                "ias_geometry_extended":bool(meta.get("ias_frontier_extended",False) or mesh_fp_new!=old_mesh_fp),
                "shell_meta_status":str(meta.get("status","UNKNOWN")),
                "elapsed_seconds":float(time.perf_counter()-stage_started),
            }
            payload["stages"].append(stage)
            diag_basin=expanded; previous_points=new_total_points
            diag_args._qtaim_primary_ias_mesh=diag_meshes
            _ias_write_mesh_file(probe_dir/"ias_mesh.npz",diag_meshes)
            current_radius=float(target_radius); current_integrals=cumulative; current_N=float(new_N)
            payload.pop("in_progress_stage",None)
            payload.update({
                "status":"IN_PROGRESS_DIAGNOSTIC_ONLY",
                "last_completed_radius_bohr":float(current_radius),
                "current_radius_bohr":float(current_radius),
                "current_electron_number":float(current_N),
                "current_laplacian_integrals_by_atom":dict(current_integrals),
                "current_max_abs_integral":max(abs(float(v)) for v in current_integrals.values()),
                "last_completed_mesh_fingerprint":_qtaim_mesh_collection_fingerprint(diag_meshes),
                "partial_results_preserved":True,
                "authoritative":False,"gate_waived":False,"production_acceptance_changed":False,
            })
            _atomic_write_json(out_path,payload)
            log(
                "QTAIM LAPLACIAN DOMAIN DIAGNOSTIC: "
                f"R={current_radius:.6f} points_added={len(Xnew)} N={current_N:.12f} "
                f"max_abs_integral={max_abs:.3e} tol={tol:.3e} "
                f"IAS_extended={stage['ias_geometry_extended']} shell_pass={shell_cert_pass}; report-only",
                "QTAIM",
            )
        last=payload["stages"][-1] if payload["stages"] else {}
        if last:
            delta_last=last.get("laplacian_integral_delta_by_atom",{})
            payload["last_shell_max_abs_delta"]=max((abs(float(v)) for v in delta_last.values()),default=float("inf"))
            payload["last_shell_delta_tolerance"] = tol
            payload["all_atoms_within_unchanged_tolerance_final"] = bool(last.get("all_atoms_within_unchanged_tolerance",False))
            payload["domain_mass_closure_strict_final"] = bool(float(last.get("electron_number_error_cumulative",float("inf")))<=float(getattr(args,"qtaim_convergence_electron_target_tol",2e-6)))
        payload.update({
            "status":"COMPLETED_DIAGNOSTIC_ONLY",
            "final_radius_bohr":float(current_radius),
            "final_electron_number":float(current_N),
            "final_laplacian_integrals_by_atom":dict(current_integrals),
            "final_max_abs_integral":max(abs(v) for v in current_integrals.values()),
            "ias_mesh_fingerprint_final":_qtaim_mesh_collection_fingerprint(diag_meshes),
            "authoritative":False,"gate_waived":False,"production_acceptance_changed":False,
        })
    except KeyboardInterrupt:
        _interrupted_stage=dict(payload.get("in_progress_stage",{}) or {})
        payload.pop("in_progress_stage",None)
        payload.update({
            "status":"INTERRUPTED_BY_USER",
            "exception":"KeyboardInterrupt",
            "interrupted_radius_target_bohr":_interrupted_stage.get("radius_target_bohr"),
            "last_completed_radius_bohr":float(current_radius) if "current_radius" in locals() else payload.get("base",{}).get("radius_bohr"),
            "current_electron_number":float(current_N) if "current_N" in locals() else payload.get("base",{}).get("electron_number"),
            "current_laplacian_integrals_by_atom":dict(current_integrals) if "current_integrals" in locals() else payload.get("base",{}).get("laplacian_integrals_by_atom",{}),
            "partial_results_preserved":True,
            "authoritative":False,"gate_waived":False,"production_acceptance_changed":False,
        })
        try: _atomic_write_json(out_path,payload)
        except Exception as write_exc: payload["artifact_write_error"]=f"{type(write_exc).__name__}: {write_exc}"
        log(f"QTAIM Laplacian domain-shell diagnostic interrupted by user; completed stages checkpointed at {payload.get('last_completed_radius_bohr')}; strict QC unchanged","WARN")
        raise
    except Exception as exc:
        payload.update({"status":"PARTIAL_DIAGNOSTIC_FAILURE","exception":f"{type(exc).__name__}: {exc}",
                        "last_completed_radius_bohr":float(current_radius) if "current_radius" in locals() else payload.get("base",{}).get("radius_bohr"),
                        "partial_results_preserved":True,
                        "authoritative":False,"gate_waived":False,"production_acceptance_changed":False})
        try: _atomic_write_json(out_path,payload)
        except Exception as write_exc: payload["artifact_write_error"]=f"{type(write_exc).__name__}: {write_exc}"
        log(f"QTAIM Laplacian domain-shell diagnostic incomplete: {type(exc).__name__}: {exc}; strict QC unchanged","WARN")
    try:
        _atomic_write_json(out_path,payload)
    except Exception as exc:
        payload.setdefault("artifact_write_error",f"{type(exc).__name__}: {exc}")
    return payload


def _qtaim_laplacian_followup_candidate_decision(qc, basin_meta, laplacian_gate_names):
    """Fail-closed disposition for an additional radial integration candidate.

    A candidate is authoritative only on a complete strict PASS. A candidate with
    Laplacian-only failures may be used as the starting basin for the next resolution,
    but it must not be reported as scientifically accepted. Any non-Laplacian QC or
    basin/domain certificate failure rejects the candidate transaction.
    """
    failures=set((qc or {}).get("strict_gate_failures",[]) or [])
    lap_gates=set(laplacian_gate_names or ())
    pass_all=bool((qc or {}).get("PASS_ALL",False))
    contract_failures=[]
    meta=basin_meta or {}
    for key in ("domain_converged","adaptive_ray_contract_pass",
                "ray_classification_structural_pass","ias_path_coverage_pass"):
        if not bool(meta.get(key,False)):
            contract_failures.append(key)
    nonlap=sorted(failures-lap_gates)
    if pass_all and not contract_failures:
        return {"disposition":"AUTHORITATIVE_STRICT_PASS","candidate_admissible":True,
                "authoritative":True,"strict_gate_failures":sorted(failures),
                "non_laplacian_failures":nonlap,"basin_contract_failures":contract_failures}
    if failures and failures.issubset(lap_gates) and not nonlap and not contract_failures:
        return {"disposition":"LAPLACIAN_ONLY_ADMISSIBLE_FOR_NEXT_ORDER",
                "candidate_admissible":True,"authoritative":False,
                "strict_gate_failures":sorted(failures),
                "non_laplacian_failures":[],"basin_contract_failures":[]}
    reason=("NONLAPLACIAN_STRICT_GATE" if nonlap else
            "BASIN_DOMAIN_CONTRACT_FAILURE" if contract_failures else
            "EMPTY_FAILURE_LEDGER_WITHOUT_PASS" if not failures else
            "UNCLASSIFIED_STRICT_FAILURE")
    return {"disposition":"REJECTED_FAIL_CLOSED","reason":reason,
            "candidate_admissible":False,"authoritative":False,
            "strict_gate_failures":sorted(failures),
            "non_laplacian_failures":nonlap,"basin_contract_failures":contract_failures}


def _qtaim_mesh_segment_triangle_hit(p0, p1, a, b, c, tol=1e-10):
    """Robust-enough segment/triangle test used only for IAS self-intersection QC."""
    p0=np.asarray(p0,float); p1=np.asarray(p1,float)
    a=np.asarray(a,float); b=np.asarray(b,float); c=np.asarray(c,float)
    d=p1-p0
    e1=b-a; e2=c-a
    h=np.cross(d,e2)
    det=float(np.dot(e1,h))
    if abs(det)>tol:
        inv=1.0/det
        s=p0-a
        u=float(np.dot(s,h)*inv)
        if u < -tol or u > 1.0+tol: return False
        q=np.cross(s,e1)
        v=float(np.dot(d,q)*inv)
        if v < -tol or u+v > 1.0+tol: return False
        t=float(np.dot(e2,q)*inv)
        return -tol <= t <= 1.0+tol
    # Parallel/coplanar case: project to the dominant triangle normal axis and
    # perform 2-D edge/containment tests.
    n=np.cross(e1,e2); nn=float(np.linalg.norm(n))
    if nn<=tol: return False
    if abs(float(np.dot(n,p0-a)))>tol*max(1.0,nn): return False
    axis=int(np.argmax(np.abs(n)))
    def proj(x):
        x=np.asarray(x,float)
        return np.delete(x,axis)
    P0,P1=proj(p0),proj(p1); A,B,C=proj(a),proj(b),proj(c)
    def orient(x,y,z):
        return float((y[0]-x[0])*(z[1]-x[1])-(y[1]-x[1])*(z[0]-x[0]))
    def onseg(x,y,p):
        return (min(x[0],y[0])-tol<=p[0]<=max(x[0],y[0])+tol and
                min(x[1],y[1])-tol<=p[1]<=max(x[1],y[1])+tol and
                abs(orient(x,y,p))<=tol)
    def segseg(x1,x2,y1,y2):
        o1=orient(x1,x2,y1); o2=orient(x1,x2,y2)
        o3=orient(y1,y2,x1); o4=orient(y1,y2,x2)
        if ((o1>tol and o2<-tol) or (o1<-tol and o2>tol)) and ((o3>tol and o4<-tol) or (o3<-tol and o4>tol)):
            return True
        return (abs(o1)<=tol and onseg(x1,x2,y1)) or (abs(o2)<=tol and onseg(x1,x2,y2)) or \
               (abs(o3)<=tol and onseg(y1,y2,x1)) or (abs(o4)<=tol and onseg(y1,y2,x2))
    for x,y in ((P0,P1),(A,B),(B,C),(C,A)):
        pass
    for e0,e1 in ((A,B),(B,C),(C,A)):
        if segseg(P0,P1,e0,e1): return True
    # Endpoint containment in triangle.
    def inside(p):
        s1=orient(A,B,p); s2=orient(B,C,p); s3=orient(C,A,p)
        return (s1>=-tol and s2>=-tol and s3>=-tol) or (s1<=tol and s2<=tol and s3<=tol)
    return inside(P0) or inside(P1)


def _qtaim_ias_self_intersection_qc(mesh,args):
    """Certified non-adjacent triangle intersection QC with fast spatial broad phase.

    The old implementation performed a Python active-list sweep over every triangle
    and could spend tens of seconds for a ~10k-triangle IAS mesh.  The scientific
    test is unchanged: adjacent triangles are exempt and every candidate pair is
    checked by the exact segment/triangle predicate.  Only the broad phase is
    replaced by a cKDTree candidate search followed by exact AABB filtering.
    """
    if not bool(getattr(args,"qtaim_ias_mesh_self_intersection_audit",DEFAULTS["qtaim_ias_mesh_self_intersection_audit"])):
        return {"enabled":False,"status":"DISABLED","PASS":True}

    t0=time.perf_counter()
    V=np.asarray(mesh.get("vertices",[]),float)
    T=np.asarray(mesh.get("triangles",[]),np.int32)
    n=len(T)
    if n<2:
        return {
            "enabled":True,"status":"COMPLETED","triangles":int(n),
            "candidate_pairs":0,"broad_phase_pairs":0,"intersections":0,
            "broad_phase":"cKDTree_center_radius",
            "PASS":True,
            "wall_seconds":float(time.perf_counter()-t0),
        }

    P=V[T]
    lo=np.min(P,axis=1)
    hi=np.max(P,axis=1)
    centers=0.5*(lo+hi)
    half_diag=0.5*np.linalg.norm(hi-lo,axis=1)
    broad_radius=max(float(np.max(2.0*half_diag)),1e-12)
    cap=max(1,int(getattr(args,"qtaim_ias_mesh_self_intersection_pair_cap",200000)))
    tol=max(1e-10,float(getattr(args,"qtaim_ray_intersection_tol",1e-8)))

    # AABB overlap implies ||center_i-center_j|| <= ri+rj <= 2*rmax.
    # Hence query_pairs(2*rmax) is a conservative broad phase: no true
    # AABB-overlapping pair can be discarded here.
    tree=cKDTree(centers)
    raw_pairs=tree.query_pairs(r=broad_radius,output_type="ndarray")
    broad_phase_pairs=int(len(raw_pairs))

    if broad_phase_pairs==0:
        return {
            "enabled":True,"status":"COMPLETED","triangles":int(n),
            "broad_phase_pairs":0,"candidate_pairs":0,"intersections":0,
            "broad_phase":"cKDTree_center_radius",
            "broad_phase_radius":broad_radius,
            "PASS":True,
            "wall_seconds":float(time.perf_counter()-t0),
        }

    ii=raw_pairs[:,0].astype(np.int64,copy=False)
    jj=raw_pairs[:,1].astype(np.int64,copy=False)

    # Exact AABB overlap filter, vectorized.
    overlap=(
        (lo[ii,0] <= hi[jj,0]+tol) & (hi[ii,0] >= lo[jj,0]-tol) &
        (lo[ii,1] <= hi[jj,1]+tol) & (hi[ii,1] >= lo[jj,1]-tol) &
        (lo[ii,2] <= hi[jj,2]+tol) & (hi[ii,2] >= lo[jj,2]-tol)
    )
    ii=ii[overlap]; jj=jj[overlap]

    # Remove expected topological adjacency. Build a compact vertex->triangle
    # incidence map once; each triangle has only 3 vertices.
    incidence={}
    for ti,tri in enumerate(T):
        for v in map(int,tri):
            incidence.setdefault(v,set()).add(int(ti))

    candidate_pairs=0
    intersections=[]
    report_all=bool(getattr(args,"qtaim_ias_mesh_report_all_failures",DEFAULTS["qtaim_ias_mesh_report_all_failures"]))

    for i0,j0 in zip(ii.tolist(),jj.tolist()):
        # Shared vertex => adjacent topological neighborhood; exempt exactly as
        # in the original QC.
        ti=T[int(i0)]; tj=T[int(j0)]
        if int(ti[0]) in incidence and (
            int(ti[0]) in incidence.get(int(j0),set()) or
            int(tj[0]) in incidence.get(int(i0),set())
        ):
            # The incidence test above is intentionally conservative but the
            # direct set intersection below is exact and clearer.
            if len(set(map(int,ti)) & set(map(int,tj)))>=1:
                continue
        candidate_pairs+=1
        if candidate_pairs>cap:
            return {
                "enabled":True,"status":"UNKNOWN_CANDIDATE_CAP",
                "triangles":int(n),"broad_phase":"cKDTree_center_radius",
                "broad_phase_pairs":broad_phase_pairs,
                "candidate_pairs":int(candidate_pairs),"candidate_cap":int(cap),
                "intersections":len(intersections),"PASS":False,
                "wall_seconds":float(time.perf_counter()-t0),
            }

        A,B,C=P[int(i0),0],P[int(i0),1],P[int(i0),2]
        D,E,F=P[int(j0),0],P[int(j0),1],P[int(j0),2]
        hit=(
            _qtaim_mesh_segment_triangle_hit(A,B,D,E,F,tol) or
            _qtaim_mesh_segment_triangle_hit(B,C,D,E,F,tol) or
            _qtaim_mesh_segment_triangle_hit(C,A,D,E,F,tol) or
            _qtaim_mesh_segment_triangle_hit(D,E,A,B,C,tol) or
            _qtaim_mesh_segment_triangle_hit(E,F,A,B,C,tol) or
            _qtaim_mesh_segment_triangle_hit(F,D,A,B,C,tol)
        )
        if hit:
            intersections.append((int(i0),int(j0)))
            if len(intersections)>=64 and not report_all:
                break

    return {
        "enabled":True,
        "status":"COMPLETED",
        "triangles":int(n),
        "broad_phase":"cKDTree_center_radius",
        "broad_phase_radius":float(broad_radius),
        "broad_phase_pairs":int(broad_phase_pairs),
        "candidate_pairs":int(candidate_pairs),
        "intersections":len(intersections),
        "intersection_pairs":[[int(a),int(b)] for a,b in intersections[:64]],
        "PASS":bool(len(intersections)==0),
        "wall_seconds":float(time.perf_counter()-t0),
    }


def _qtaim_ias_mesh_certification(meshes, args, *, require_closed=False):
    """Full geometry/topology certificate used before IAS can become ray authority.

    A completed certificate is deterministic for a fixed state + IAS mesh +
    geometry-QC configuration, so successful certificates may be safely persisted.
    Failed/partial results are never cached as valid.
    """
    cache_root=_qtaim_persistent_cache_root(args)
    cache_key=None; cache_path=None
    try:
        state_fp=str(getattr(args,"_qtaim_active_state_fp",""))
        mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
        cache_key=_qtaim_cache_hash({
            "schema":"qtaim-ias-geometry-certificate-cache-v1",
            "script":SCRIPT_VERSION,
            "state_fp":state_fp,
            "mesh_fp":mesh_fp,
            "require_closed":bool(require_closed),
            "duplicate_tol":float(getattr(args,"qtaim_mesh_duplicate_tol",1e-8)),
            "zero_area_tol":float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14)),
            "orientation_audit":bool(getattr(args,"qtaim_ias_mesh_orientation_audit",True)),
            "boundary_role_contract_revision":QTAIM_IAS_BOUNDARY_ROLE_REVISION,
        })
        if cache_root is not None:
            cache_path=Path(cache_root)/"ias_geometry_certificate"/f"{cache_key[:24]}.json"
            if cache_path.exists():
                cached=json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("schema")=="qtaim-ias-geometry-certificate-cache-v1" and cached.get("cache_key")==cache_key:
                    cert=cached.get("certificate")
                    if isinstance(cert,dict) and "PASS" in cert:
                        _qtaim_cache_record(args,"hit",path=str(cache_path))
                        log(f"QTAIM IAS geometry certificate cache HIT: {cache_path.name} PASS={cert.get('PASS')}","CACHE")
                        return cert
    except Exception as exc:
        log(f"QTAIM IAS geometry certificate cache preflight failed: {type(exc).__name__}: {exc}","WARN")
    t_topo=time.perf_counter()
    topo=_ias_mesh_topology_qc_fast(meshes,args)
    topo_seconds=time.perf_counter()-t_topo
    records=[]; orientation_failures=0; boundary_edges=0; nonmanifold=0
    self_reports=[]; duplicate_total=0; zero_total=0
    t_components=time.perf_counter()
    # Reuse the already-vectorized per-mesh topology record. Only orientation and
    # optional forensic self-intersection remain in this second pass.
    for mi,m in enumerate(meshes or []):
        V=np.asarray(m.get("vertices",[]),float); T=np.asarray(m.get("triangles",[]),np.int32)
        pair=list(map(int,m.get("pair",[])))
        diag=topo.get("components",[{}]*len(meshes))[mi] if mi < len(topo.get("components",[])) else {}
        orient_bad=[]
        if len(T):
            # Directed edges: orientation sign is +1 when the directed edge already
            # follows sorted vertex order and -1 otherwise. Two-manifold shared edges
            # must have opposite signs for consistent orientation.
            directed=np.concatenate((T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]),axis=0)
            sorted_edges=np.sort(directed,axis=1)
            signs=np.where((directed[:,0]==sorted_edges[:,0]) & (directed[:,1]==sorted_edges[:,1]),1,-1).astype(np.int8)
            tri_ids=np.repeat(np.arange(len(T),dtype=np.int64),3)
            uniq_edges, inv, counts=_qtaim_unique_edge_rows(sorted_edges,return_inverse=True,return_counts=True)
            shared=np.flatnonzero(counts==2)
            if len(shared):
                order=np.argsort(inv,kind="mergesort")
                starts=np.concatenate(([0],np.cumsum(counts,dtype=np.int64)[:-1]))
                p0=order[starts[shared]]
                p1=order[starts[shared]+1]
                bad_mask=(signs[p0]==signs[p1])
                bad_eids=shared[bad_mask]
                if len(bad_eids):
                    orient_bad=np.column_stack((
                        uniq_edges[bad_eids,0],
                        uniq_edges[bad_eids,1],
                        tri_ids[p0[bad_mask]],
                        tri_ids[p1[bad_mask]],
                    )).astype(np.int64).tolist()
        orientation_failures += len(orient_bad)
        boundary_edges += int(diag.get("boundary_edges",0))
        nonmanifold += int(diag.get("nonmanifold_edges",0))
        dup=int(diag.get("duplicate_vertices",0))
        zero=int(diag.get("zero_area_triangles",0))
        if bool(getattr(args,"qtaim_ias_mesh_self_intersection_audit",False)):
            t_si=time.perf_counter()
            si=_qtaim_ias_self_intersection_qc(m,args)
            si["production_role"]="FORENSIC_QC"
            si["wall_seconds"]=float(si.get("wall_seconds",time.perf_counter()-t_si))
        else:
            si={
                "enabled":False,
                "status":"SKIPPED_PRODUCTION_STRUCTURAL_CERTIFICATE",
                "production_role":"FORENSIC_QC",
                "candidate_pairs":0,
                "intersections":0,
                "PASS":True,
                "wall_seconds":0.0,
                "reason":"Exhaustive pairwise triangle intersection is not a production gate for the ordered IAS path-family surface; enable explicitly for forensic geometry investigation."
            }
        self_reports.append({"mesh_index":int(mi),"pair":pair,"orientation_failures":orient_bad[:64],
                             "orientation_failure_count":len(orient_bad),"self_intersection":si})
        records.append({"mesh_index":int(mi),"pair":pair,"vertices":len(V),"triangles":len(T),
                        "orientation_failure_count":len(orient_bad),"boundary_edges":int(diag.get("boundary_edges",0)),
                        "nonmanifold_edges":int(diag.get("nonmanifold_edges",0)),"duplicate_vertices":dup,
                        "zero_area_triangles":zero,"topology_signature":_ias_mesh_topology_signature(m)})
        boundary_role=_qtaim_ias_boundary_role_certificate(m)
        records[-1]["boundary_role_certificate"]=boundary_role
    components_seconds=time.perf_counter()-t_components

    self_pass=all(
        bool(x["self_intersection"].get("PASS",False))
        if str(x["self_intersection"].get("status","")).startswith("SKIPPED_PRODUCTION")
        else bool(x["self_intersection"].get("PASS",False))
        for x in self_reports
    )
    orientation_pass=(orientation_failures==0) if bool(getattr(args,"qtaim_ias_mesh_orientation_audit",True)) else True
    topo_pass=bool(topo.get("PASS",False))
    closed_pass=(boundary_edges==0) if require_closed else True
    boundary_internal_failures=sum(
        int((r.get("boundary_role_certificate",{}) or {}).get("unexpected_internal",0) or 0)
        for r in records
    )
    boundary_role_pass=(boundary_internal_failures==0)

    # Structural IAS-path certificate:
    # for a connected ordered path-family surface, the production geometry gate is
    # local topology + orientation + nondegeneracy.  Exhaustive global pairwise
    # triangle intersection remains forensic-only because coplanar/touching
    # neighbors are not equivalent to physical surface crossings.
    structural_checks={
        "topology_pass":bool(topo_pass),
        "orientation_pass":bool(orientation_pass),
        "nondegenerate_pass":bool(zero_total==0 and duplicate_total==0),
        "boundary_role_pass":bool(boundary_role_pass),
        "nonmanifold_pass":bool(nonmanifold==0),
        "boundary_policy_pass":bool(closed_pass),
        "forensic_self_intersection_not_required":bool(
            not bool(getattr(args,"qtaim_ias_mesh_self_intersection_audit",False))
            or self_pass
        ),
    }
    structural_pass=all(structural_checks.values())
    passed=bool(structural_pass)
    certificate={
        "schema":"qtaim-ias-geometry-certificate-v2",
        "PASS":passed,
        "topology_qc":topo,
        "components":records,
        "self_intersection_reports":self_reports,
        "orientation_failure_count":int(orientation_failures),
        "boundary_edges_total":int(boundary_edges),
        "nonmanifold_edges_total":int(nonmanifold),
        "duplicate_vertices_total":int(duplicate_total),
        "zero_area_triangles_total":int(zero_total),
        "closed_surface_required":bool(require_closed),
        "closed_surface_pass":bool(closed_pass),
        "scientific_role":"IAS geometry authority gate; production uses structural path-family QC; exhaustive triangle-pair self-intersection is forensic-only.",
        "boundary_role_contract_revision":QTAIM_IAS_BOUNDARY_ROLE_REVISION,
        "structural_qc":structural_checks,
        "forensic_self_intersection_enabled":bool(getattr(args,"qtaim_ias_mesh_self_intersection_audit",False)),
        "timing_seconds":{
            "topology_qc":float(topo_seconds),
            "component_qc":float(components_seconds),
            "total_before_cache_write":float(time.perf_counter()-t_topo),
            "self_intersection_wall_seconds":float(sum(float(x.get("self_intersection",{}).get("wall_seconds",0.0)) for x in self_reports)),
        }
    }
    if cache_root is not None and cache_key is not None and cache_path is not None and bool(certificate.get("PASS",False)):
        try:
            cache_path.parent.mkdir(parents=True,exist_ok=True)
            _atomic_write_json(cache_path,{
                "schema":"qtaim-ias-geometry-certificate-cache-v1",
                "cache_key":cache_key,
                "certificate":certificate,
            })
            _qtaim_cache_record(args,"write",path=str(cache_path))
            log(f"QTAIM IAS geometry certificate cache SAVE: {cache_path.name}","CACHE")
        except Exception as exc:
            log(f"QTAIM IAS geometry certificate cache write failed: {type(exc).__name__}: {exc}","WARN")
    return certificate


def _qtaim_ray_stage_cache_reusability_certificate(meta, args):
    """Local fixed-resolution integrity certificate; does not claim convergence."""
    authority=bool(meta.get("open_ray_endpoint_certification_authoritative",False))
    endpoint_ok=(
        not authority
        or (
            int(meta.get("endpoint_audit_requested",0))==int(meta.get("endpoint_audited",0))
            and int(meta.get("endpoint_audit_unresolved_mismatches",0))==0
            and int(meta.get("endpoint_audit_unresolved_diagnostic",0))==0
            and int(meta.get("endpoint_unresolved",0))==0
        )
    )
    checks={
        "hard_failures_zero":int(meta.get("hard_failures",0))==0,
        "interval_contract_failures_zero":int(meta.get("interval_contract_failures",0))==0,
        "mesh_misses_zero":int(meta.get("mesh_misses",0))==0,
        "ray_classification_complete":bool(meta.get("ray_classification_pass",False)),
        "angular_quadrature_contract":bool(meta.get("angular_quadrature_contract",{}).get("PASS",False)),
        "radial_shell_sanity":bool(meta.get("radial_shell_sanity_pass",True)),
        "bvh_fullscan_consistency":int(meta.get("bvh_audit_mismatches",0))==0,
        "endpoint_policy":bool(endpoint_ok),
        "finite_electron_number":bool(np.isfinite(float(meta.get("electron_number",np.nan)))),
        "weights_finite":bool(meta.get("ray_stage_cache_weight_finite",False)),
    }
    failures=[k for k,v in checks.items() if not v]
    return {
        "schema":"qtaim-ray-stage-cache-reusability-v1",
        "PASS":not failures,
        "checks":checks,
        "failures":failures,
        "final_scientific_certificate_intentionally_not_claimed":True,
    }


def _qtaim_ray_stage_cache_reusability_contract_selftest(strict=True):
    """Semantically test the fixed-resolution cache certificate without production args."""
    synthetic_args=SimpleNamespace(qtaim_ray_require_audit_resolution=True)
    synthetic_meta={
        "open_ray_endpoint_certification_authoritative":False,
        "hard_failures":0,
        "interval_contract_failures":0,
        "mesh_misses":0,
        "ray_classification_pass":True,
        "angular_quadrature_contract":{"PASS":True},
        "radial_shell_sanity_pass":True,
        "bvh_audit_mismatches":0,
        "electron_number":1.0,
        "ray_stage_cache_weight_finite":True,
    }
    cert=_qtaim_ray_stage_cache_reusability_certificate(synthetic_meta,synthetic_args)
    checks={
        "certificate_returns_dict":isinstance(cert,dict),
        "certificate_pass_key":bool(cert.get("PASS",False)),
        "final_convergence_not_claimed":bool(cert.get("final_scientific_certificate_intentionally_not_claimed",False)),
        "hard_failure_gate":bool(cert.get("checks",{}).get("hard_failures_zero",False)),
        "classification_gate":bool(cert.get("checks",{}).get("ray_classification_complete",False)),
        "bvh_gate":bool(cert.get("checks",{}).get("bvh_fullscan_consistency",False)),
    }
    failures=[k for k,v in checks.items() if not v]
    payload={"schema":"qtaim-ray-stage-cache-reusability-contract-v2",
             "status":"PASS" if not failures else "FAIL",
             "checks":checks,"failures":failures}
    if failures and strict:
        raise RuntimeError(f"QTAIM ray-stage cache reusability contract failed: {payload}")
    return payload


def _qtaim_ray_stage_scientific_certificate(meta, args):
    """Certify one fixed-resolution IAS ray stage without conflating convergence."""
    target=float(meta.get("electron_number_target",np.nan))
    N=float(meta.get("electron_number",np.nan))
    eerr=float(meta.get("electron_number_error",np.inf))
    etol=float(meta.get("electron_number_tolerance",getattr(args,"qtaim_ray_convergence_electron_tol",2e-5)))
    by_atom=dict(meta.get("electron_number_by_atom",{}) or {})
    per_atom_finite=bool(all(np.isfinite(float(v)) for v in by_atom.values())) if by_atom else False
    by_atom_sum=float(sum(float(v) for v in by_atom.values())) if by_atom else np.nan
    per_atom_sum_error=abs(by_atom_sum-N) if np.isfinite(by_atom_sum) else np.inf
    per_atom_tol=max(1e-12,0.25*etol)
    effective_authority=bool(meta.get("open_ray_endpoint_certification_authoritative",False))
    endpoint_complete=(int(meta.get("endpoint_audit_requested",0))==int(meta.get("endpoint_audited",0)))
    require_resolution=bool(getattr(args,"qtaim_ray_require_audit_resolution",True)) and effective_authority
    checks={
        "finite_electron_number":bool(np.isfinite(N)),
        "electron_closure_finite":bool(np.isfinite(eerr)),
        "per_atom_electron_finite":per_atom_finite,
        "per_atom_sum_identity":bool(np.isfinite(per_atom_sum_error) and per_atom_sum_error<=per_atom_tol),
        "hard_failures_zero":int(meta.get("hard_failures",0))==0,
         "interval_contract_failures_zero":int(meta.get("interval_contract_failures",0))==0,
        "ray_classification_complete":bool(meta.get("ray_classification_pass",False)),
        "ias_path_coverage_certificate":bool(
            meta.get("ias_path_coverage_pass",False)
            or (
                _qtaim_ias_small_system_open_ray_mode(args)
                and bool(meta.get("open_ray_endpoint_certification_authoritative",False))
                and bool(meta.get("endpoint_audit_complete",False))
                and int(meta.get("endpoint_audit_unresolved_diagnostic",0))==0
                and int(meta.get("endpoint_audit_unresolved_mismatches",0))==0
                and int(meta.get("hard_failures",0))==0
                and int(meta.get("mesh_misses",0))==0
                and int(meta.get("interval_contract_failures",0))==0
                and bool(meta.get("ray_classification_pass",False))
                and bool(meta.get("radial_shell_sanity_pass",True))
            )
        ),
        "radial_rule_contract_zero":int(meta.get("radial_rule_contract_failures",0))==0,
        "angular_quadrature_contract":bool(meta.get("angular_quadrature_contract",{}).get("PASS",False)),
        "endpoint_audit_complete":endpoint_complete,
        "endpoint_unresolved_zero":(not effective_authority or int(meta.get("endpoint_unresolved",0))==0 or not require_resolution),
        "parity_failures_zero":int(meta.get("parity_failures",0))==0,
        "mesh_misses_zero":int(meta.get("mesh_misses",0))==0,
        "tail_failures_zero":int(meta.get("tail_failures",0))==0,
        "radial_shell_sanity":bool(meta.get("radial_shell_sanity_pass",True)),
        "boundary_samples":int(meta.get("boundary_samples",0))>=int(getattr(args,"boundary_min_samples",24)),
        "ias_geometry_certificate":bool(meta.get("ias_geometry_certificate",{}).get("PASS",False)),
        "bvh_fullscan_consistency":int(meta.get("bvh_audit_mismatches",0))==0,
        "endpoint_audit_unresolved_mismatches_zero":int(meta.get("endpoint_audit_unresolved_mismatches",0))==0,
        "endpoint_audit_unresolved_zero_when_authoritative":(
            not effective_authority or int(meta.get("endpoint_audit_unresolved_diagnostic",0))==0
        ),
    }
    return {"schema":"qtaim-ray-stage-scientific-certificate-v2","PASS":bool(all(checks.values())),
            "checks":checks,"electron_number":N,"target":float(meta.get("electron_number_target",np.nan)),
            "electron_error":eerr,"electron_tolerance":etol,"electron_closure_deferred_to_domain_convergence":True,"electron_number_by_atom":by_atom,
            "per_atom_sum_error":float(per_atom_sum_error),"per_atom_tolerance":per_atom_tol,
            "endpoint_audit_requested":int(meta.get("endpoint_audit_requested",0)),
            "endpoint_audited":int(meta.get("endpoint_audited",0)),
            "endpoint_audit_complete":endpoint_complete}


def _qtaim_select_incremental_domain_schedule(args, mol, meshes):
    """Choose a geometry-derived starting sphere and evidence-driven shell endpoints.

    R_initial remains geometry-derived. The finite IAS extent does not redefine
    that initial radius, but in compact-system mode it informs *where to probe*
    for outer-domain convergence. A bounded sequence tests the first domain past
    the represented IAS frontier, one later shell, and finally the hard ceiling.
    None of these radii independently certifies convergence; the shell controller
    must establish mass and negligible-tail evidence.
    """
    binding=_qtaim_bind_molecular_geometry(args,mol)
    coords=np.asarray(binding["coords_bohr"],float)
    # Definitive geometry-aware validation happens only after the actual molecular
    # geometry exists.  This is the scientific boundary: startup checks validate
    # configuration, then this stage validates the real QTAIM domain.
    _domain_validation=_qtaim_validate_ray_contract(args)
    log(
        "QTAIM dynamic-domain runtime validation: "
        f"status={_domain_validation.get('PASS')} "
        f"mode={_domain_validation.get('domain_validation')} "
        f"coords={len(coords)}",
        "QTAIM",
    )
    contract=_qtaim_authoritative_domain_contract(args)
    base=float(contract["R_work"])
    hard=float(contract["R_domain_hard_ceiling"])
    rmin=float(contract["R_auto_min"])
    rmax=float(contract["R_auto_max"])
    clearance=float(getattr(args,"qtaim_ray_domain_ias_clearance",0.50))
    auto=bool(contract.get("auto_selected",False))
    if not all(np.isfinite(x) for x in (base,hard,rmin,rmax,clearance)):
        raise RuntimeError("Non-finite QTAIM incremental-domain controller parameter")
    if not (0.0 < rmin <= base <= hard and rmax >= base):
        raise RuntimeError(
            f"Invalid incremental-domain controller bounds: "
            f"rmin={rmin} base={base} rmax={rmax} hard={hard}"
        )

    # Do not measure a pair-specific IAS family from every unrelated nucleus.  That
    # overstates the geometric extent for polyatomic systems and conflicts with the
    # authoritative IAS-family coverage inventory consumed by ray classification.
    _ias_extent_inventory=_qtaim_ias_extent_inventory(meshes,mol)
    _ias_extent_raw=_ias_extent_inventory.get("global_max_extent")
    ias_extent=float(_ias_extent_raw) if _ias_extent_raw is not None and np.isfinite(float(_ias_extent_raw)) else 0.0
    frontier_by_mesh=[{
        "pair":list(map(int,rec.get("pair",(-1,-1)))),
        "radius_max":float(rec.get("represented_radius",float("nan"))),
        "vertices":int(rec.get("vertices",0)),
        "triangles":int(rec.get("triangles",0)),
        "extent_definition":"max_vertex_distance_to_nearest_nucleus_of_this_IAS_pair",
    } for rec in (_ias_extent_inventory.get("families",[]) or [])]

    # Critical separation invariant: the radial work domain is geometry-derived
    # (or explicitly configured) and is NOT enlarged merely to contain the finite IAS.
    # The IAS extent is a boundary-representation diagnostic, not a radial-domain
    # requirement.
    required_initial=base
    # natural-envelope start.  When every IAS family ended at the natural
    # density envelope (rho=1e-10) and the smallest represented family radius lies
    # inside the geometry-derived work sphere, the zero-crossing rays between the IAS
    # rim and R_work cannot be certified by the stage-1 classifier and the finite-domain
    # continuation would have to follow gradient paths through rho<1e-10 (impossible for
    # compact densities, |grad rho|~1e-14).  The primary stage then starts inside the
    # represented IAS and the outer shells, which carry the explicit natural-envelope
    # misassignment bound, integrate the remainder up to the hard ceiling.
    natural_start=None
    try:
        _fams=[float(r.get("represented_radius",float("nan"))) for r in (_ias_extent_inventory.get("families",[]) or [])]
        _fams=[x for x in _fams if np.isfinite(x) and x>0.0]
        _all_natural=bool(meshes) and all(
            (not bool(m.get("ias_finite_domain_targeted",False)))
            and all(str(k) in {"RHO_ENVELOPE","CCP_TERMINAL"} for k in (m.get("path_termination_counts",{}) or {}).keys())
            for m in (meshes or []))
        # Only when the work sphere lies well beyond the represented IAS: a finite
        # continuation through rho<1e-10 reaches ~1.5-2 bohr past the envelope rim
        # (cyclopropane/6-31G: rim 7.6 -> 9.7 bohr succeeds, -> 10 fails), so smaller
        # gaps keep the validated continuation route.
        _gap_min=float(getattr(args,"qtaim_ray_domain_natural_start_min_gap",2.5))
        if (auto and _fams and _all_natural
                and bool(getattr(args,"qtaim_ray_domain_natural_envelope_start",True))
                and base-min(_fams) > _gap_min):
            natural_start=float(max(rmin,min(_fams)-max(clearance,0.0)))
            required_initial=natural_start
            log(f"QTAIM DOMAIN NATURAL-ENVELOPE START: IAS families end at the density envelope "
                f"(min extent={min(_fams):.6f}, max={max(_fams):.6f}) inside R_work={base:.6f}; "
                f"primary ray domain R_initial={natural_start:.6f}, outer shells to R_hard={hard:.6f}","QTAIM")
    except Exception as exc:
        log(f"QTAIM natural-envelope start evaluation skipped: {type(exc).__name__}: {exc}","WARN")
    initial=required_initial if auto else base
    initial=min(initial,hard,rmax)
    if initial < required_initial-1e-10:
        raise RuntimeError(
            f"QTAIM radial work-domain controller violated its own lower bound: "
            f"required={required_initial:.6f} initial={initial:.6f}"
        )

    configured=[float(x) for x in getattr(args,"qtaim_ray_domain_radii",[]) if np.isfinite(float(x))]
    candidates=sorted(set(x for x in configured if x>=initial-1e-12 and x<=hard+1e-12))
    if not candidates or abs(candidates[0]-initial)>1e-10:
        candidates=[initial]+candidates

    shell_steps=[float(x) for x in getattr(args,"qtaim_ray_domain_shell_sequence",[])
                  if np.isfinite(float(x)) and float(x)>0.0]
    if not shell_steps:
        diag=float(contract.get("geometry_basis",{}).get("bbox_diagonal",0.0) or 0.0)
        dynamic_step=max(1.5,0.50*diag)
        shell_steps=[dynamic_step]*4

    # Compact systems keep the geometry-derived initial work radius but must not
    # infer domain convergence from a single electron-number closure. Use observed
    # IAS extent only to schedule bounded diagnostic/production shell checkpoints:
    # the first just outside the frontier, another 1 bohr later, and the hard ceiling.
    # The shell evidence, not these target radii, decides whether the domain converged.
    single_pass_small_system = bool(
        getattr(args,"qtaim_ray_single_pass_small_system",True)
    )
    r=initial
    if single_pass_small_system:
        staged=[r]
        if hard > r + 1e-12:
            raw_first=max(r+1.0,ias_extent+max(clearance,0.0))
            first=min(hard,math.ceil((raw_first-1e-12)*2.0)/2.0)
            if first>staged[-1]+1e-12: staged.append(first)
            second=min(hard,staged[-1]+1.0)
            if second>staged[-1]+1e-12: staged.append(second)
            if staged[-1]<hard-1e-12: staged.append(hard)
        candidates=staged
    elif len(candidates)==1:
        for step in shell_steps:
            nxt=min(hard,r+step)
            if nxt>r+1e-12:
                candidates.append(nxt); r=nxt
            if r>=hard-1e-12:
                break
    if candidates[-1] < hard-1e-12:
        candidates.append(hard)

    schedule=[]
    for r in candidates:
        r=float(min(max(r,initial),hard))
        if not schedule or r>schedule[-1]+1e-12:
            schedule.append(r)
    if len(schedule)<2 and hard>initial+1e-12:
        schedule.append(hard)

    geom=contract.get("geometry_basis",{})
    log(
        "QTAIM DOMAIN GEOMETRY: "
        f"bbox_min={geom.get('bbox_min')} bbox_max={geom.get('bbox_max')} "
        f"span={geom.get('bbox_span_xyz')} diag={float(geom.get('bbox_diagonal',0.0) or 0.0):.6f} "
        f"R_geom={float(geom.get('R_geom',ias_extent) or ias_extent):.6f} "
        f"margin={float(geom.get('geometry_margin',0.0) or 0.0):.6f} "
        f"R_initial={initial:.6f} R_IAS_target={float(contract['R_IAS_target']):.6f} "
        f"R_hard={hard:.6f} auto={auto} single_pass_small_system={single_pass_small_system} "
        f"IAS_influence_on_Rwork=False IAS_influence_on_compact_probe_schedule={single_pass_small_system}",
        "QTAIM"
    )
    log(
        f"QTAIM DOMAIN IAS FRONTIER INVENTORY: current_extent={ias_extent:.6f} "
        f"clearance={clearance:.3f} frontier_by_mesh={frontier_by_mesh}",
        "QTAIM"
    )
    return {
        "schema":"qtaim-incremental-domain-controller-v2-dynamic-geometry",
        "R_initial":float(schedule[0]),
        "R_hard_ceiling":float(hard),
        "ias_max_extent":float(ias_extent),
        "ias_clearance":float(clearance),
        "ias_extent_is_radial_requirement":False,
        "ias_extent_drives_compact_followup_shell_schedule":bool(single_pass_small_system),
        "compact_followup_policy":"initial geometry radius + IAS-frontier clearance checkpoint + one-bohr checkpoint + hard ceiling; strict shell evidence required",
        "required_initial":float(required_initial),
        "natural_envelope_start":natural_start,
        "geometry_basis":geom,
        "schedule":[float(x) for x in schedule],
        "shells":[[float(schedule[i]),float(schedule[i+1])] for i in range(len(schedule)-1)],
        "auto_selected":bool(auto),
        "single_pass_small_system":bool(single_pass_small_system),
        "stop_on_tail_certification":bool(getattr(args,"qtaim_ray_domain_stop_on_tail_certification",True)),
        "ceiling_requires_explicit_tail_bound":bool(
            getattr(args,"qtaim_ray_domain_require_tail_bound_before_ceiling_acceptance",True)
        ),
    }


def _qtaim_ias_target_consistency_selftest(strict=True):
    """Verify IAS construction radius and radial work radius are independent contracts."""
    try:
        base=SimpleNamespace(
            qtaim_ray_domain_initial_radius=6.0,
            qtaim_ray_domain_ias_clearance=0.50,
            qtaim_ias_initial_target_radius=3.50,
            qtaim_ray_outer_max_radius=999.0,
            qtaim_ias_integration_radius=0.0,
            qtaim_ias_integration_radius_margin=0.30,
            qtaim_ray_outer_hard_max_radius=12.0,
            qtaim_ray_domain_auto_min_radius=1.5,
            qtaim_ray_domain_auto_max_radius=12.0,
            qtaim_ray_domain_auto_select=False,
            qtaim_ray_domain_geometry_margin_factor=0.35,
            qtaim_ray_domain_geometry_margin_min=2.0,
            qtaim_ray_tail_probe_radius=12.0,
            ias_dp54_tail_min_radius=5.0,
            ias_dp54_tail_gradient_stop=1e-9,
        )
        a4=SimpleNamespace(**vars(base)); a4.qtaim_ray_domain_initial_radius=4.0
        a8=SimpleNamespace(**vars(base)); a8.qtaim_ray_domain_initial_radius=8.0
        c6=_qtaim_authoritative_domain_contract(base)
        c4=_qtaim_authoritative_domain_contract(a4)
        c8=_qtaim_authoritative_domain_contract(a8)
        checks={
            "R_work_finite":all(np.isfinite(float(c["R_work"])) for c in (c4,c6,c8)),
            "R_IAS_finite":all(np.isfinite(float(c["R_IAS_target"])) for c in (c4,c6,c8)),
            "ias_target_is_explicit_parameter":all(abs(float(c["R_IAS_target"])-3.50)<=1e-12 for c in (c4,c6,c8)),
            "ias_target_independent_of_work":len({float(c4["R_IAS_target"]),float(c6["R_IAS_target"]),float(c8["R_IAS_target"])})==1,
            "work_domain_remains_authoritative":abs(float(c6["R_work"])-6.0)<=1e-12 and abs(float(c8["R_work"])-8.0)<=1e-12,
            "clearance_not_target_definer":"does not define R_IAS_target" in str(c6["ias_clearance_role"]),
        }
        failures=[k for k,v in checks.items() if not v]
        out={
            "schema":"qtaim-ias-target-consistency-selftest-v2",
            "status":"PASS" if not failures else "FAIL",
            "checks":checks,"failures":failures,
            "R_work":[float(c4["R_work"]),float(c6["R_work"]),float(c8["R_work"])],
            "R_IAS_target":[float(c4["R_IAS_target"]),float(c6["R_IAS_target"]),float(c8["R_IAS_target"])],
        }
    except Exception as exc:
        out={"schema":"qtaim-ias-target-consistency-selftest-v2","status":"FAIL",
             "checks":{},"failures":[f"exception:{type(exc).__name__}: {exc}"]}
    if out["status"]!="PASS" and strict:
        raise RuntimeError(f"QTAIM IAS target consistency self-test failed: {out}")
    return out


def _qtaim_ias_geometry_scaled_target_selftest(strict=True):
    """Regression: qtaim_ias_initial_target_radius's default must scale
    with molecular geometry (never below the historical 3.50 bohr floor) instead
    of being one fixed constant for every molecule -- the exact defect that made
    an earlier compact-open IAS geometry preflight loop crawl the
    IAS extent outward one full-mesh-rebuild pass at a time for CH4.
    """
    try:
        common=dict(
            qtaim_ray_domain_initial_radius=None,
            qtaim_ray_outer_max_radius=0.0,
            qtaim_ray_domain_auto_select=True,
            qtaim_ias_integration_radius_margin=0.30,
            qtaim_ray_outer_hard_max_radius=13.0,
            qtaim_ray_domain_auto_min_radius=1.5,
            qtaim_ray_domain_auto_max_radius=13.0,
            qtaim_ray_domain_geometry_margin_factor=0.35,
            qtaim_ray_domain_geometry_margin_min=2.0,
            qtaim_ias_initial_target_radius=None,
            qtaim_ias_integration_radius=None,
            qtaim_ray_domain_ias_clearance=0.50,
            qtaim_ray_tail_probe_radius=13.0,
            ias_dp54_tail_min_radius=5.0,
            ias_dp54_tail_gradient_stop=1e-9,
        )
        # CH4-scale bounding box (same order of magnitude as a production CH4 run
        # that needed 4 preflight passes to reach IAS extent 6.5).
        ch4_args=SimpleNamespace(**common,_qtaim_mol_coords=np.asarray([
            [-0.7286,-0.2889,-1.3004],[2.0524,3.0500,1.9277],
            [0.6619,1.3805,0.3137],[0.6619,1.3805,0.3137],[0.6619,1.3805,0.3137],
        ],float))
        c_ch4=_qtaim_authoritative_domain_contract(ch4_args)
        # H2-scale bounding box: the formula's raw value falls below the historical
        # 3.50 bohr floor here, so the floor must be the one that applies.
        h2_args=SimpleNamespace(**common,_qtaim_mol_coords=np.asarray([[0.0,0.0,0.0],[1.4,0.0,0.0]],float))
        c_h2=_qtaim_authoritative_domain_contract(h2_args)
        # An explicit user override must still win outright, unchanged from before.
        explicit_args=SimpleNamespace(**{**common,"qtaim_ias_initial_target_radius":9.0},
                                       _qtaim_mol_coords=np.asarray([
            [-0.7286,-0.2889,-1.3004],[2.0524,3.0500,1.9277],
            [0.6619,1.3805,0.3137],[0.6619,1.3805,0.3137],[0.6619,1.3805,0.3137],
        ],float))
        c_explicit=_qtaim_authoritative_domain_contract(explicit_args)
        checks={
            "ch4_target_finite":np.isfinite(float(c_ch4["R_IAS_target"])),
            "ch4_target_scales_up_past_historical_crawl_endpoint":float(c_ch4["R_IAS_target"])>6.5,
            "ch4_target_matches_geometry_basis":abs(
                float(c_ch4["R_IAS_target"])-float(c_ch4["geometry_basis"]["R_geom_plus_margin"])
            )<=1e-9,
            "h2_target_floored_at_historical_value":abs(float(c_h2["R_IAS_target"])-3.50)<=1e-9,
            "h2_geometry_raw_value_is_below_floor":float(h2_args._qtaim_mol_coords is not None) and (
                "R_geom_plus_margin" not in c_h2["geometry_basis"]
                or float(c_h2["geometry_basis"]["R_geom_plus_margin"])<3.50
            ),
            "explicit_override_still_wins":abs(float(c_explicit["R_IAS_target"])-9.0)<=1e-9,
        }
        failures=[k for k,v in checks.items() if not v]
        out={
            "schema":"qtaim-ias-geometry-scaled-target-selftest-v1",
            "status":"PASS" if not failures else "FAIL",
            "checks":checks,"failures":failures,
            "R_IAS_target_ch4":float(c_ch4["R_IAS_target"]),
            "R_IAS_target_h2":float(c_h2["R_IAS_target"]),
            "R_IAS_target_explicit":float(c_explicit["R_IAS_target"]),
        }
    except Exception as exc:
        out={"schema":"qtaim-ias-geometry-scaled-target-selftest-v1","status":"FAIL",
             "checks":{},"failures":[f"exception:{type(exc).__name__}: {exc}"]}
    if out["status"]!="PASS" and strict:
        raise RuntimeError(f"QTAIM IAS geometry-scaled target self-test failed: {out}")
    return out


def _qtaim_ray_basin_stage_cache_key(
    args, state_fp, mesh_fp, level, res, radius, *,
    mol=None, full_endpoint_audit=False, stage_kind="convergence"
):
    """Content identity for one IAS ray stage.

    The key contains every execution-profile switch that can change the basin payload,
    its endpoint semantics, or the interpretation of the cached result.  Diagnostic-only
    serialization switches are deliberately excluded because they do not change X/W/L.
    """
    stage_kind=str(stage_kind)
    expensive=bool(getattr(args,"_qtaim_ray_expensive_audits_enabled",False))
    authoritative=bool(_qtaim_ray_endpoint_audit_is_authoritative(args,mol))
    return _qtaim_cache_hash({
        "schema":"qtaim-ray-basin-stage-cache-v11-angular-retry-identity",
        "script":str(SCRIPT_VERSION),
        "stage_id":str(getattr(args,"_qtaim_ray_stage_id",getattr(args,"_qtaim_ray_stage_kind","unknown"))),
        # A doubled angular rule must never hit the baseline ray-stage cache merely
        # because the global radial/angular planner dimensions are unchanged.
        "laplacian_angular_retry_active":bool(getattr(args,"_qtaim_laplacian_angular_retry_active",False)),
        "closure_angular_multiplier":int(getattr(args,"_qtaim_closure_angular_multiplier",1) or 1),
        "laplacian_angular_retry_multiplier":int(getattr(args,"qtaim_laplacian_retry_angular_multiplier",2)) if bool(getattr(args,"_qtaim_laplacian_angular_retry_active",False)) else 1,
        "state_fp":str(state_fp),
        "mesh_fp":str(mesh_fp),
        "level":int(level),
        "npolar":int(res.get("npolar",0)),
        "nazimuth":int(res.get("nazimuth",0)),
        "angular_rule":str(getattr(args,"qtaim_ray_angular_rule","product_gl")).lower().strip(),
        "angular_rule_schema":"pyscf-lebedev-v1" if str(getattr(args,"qtaim_ray_angular_rule","product_gl")).lower().strip()=="lebedev" else "product-gl-v1",
        "nin":int(res.get("inner_radial_order",0)),
        "inner_radial_rule":QTAIM_BETA_SPHERE_RADIAL_RULE,
        "nout":int(res.get("outer_radial_order",0)),
        "radius":float(radius),
        "natm":int(getattr(mol,"natm",0)) if mol is not None else 0,
        "stage_kind":stage_kind,
        "stage_full_endpoint_audit":bool(full_endpoint_audit),
        "effective_expensive_endpoint_audits":expensive,
        "endpoint_authoritative":authoritative,
        "endpoint_audit_stage_final_only":bool(
            getattr(args,"qtaim_ray_endpoint_audit_stage_final_only",True)
        ),
        "frontier_endpoint_authority_in_convergence":bool(getattr(args,"qtaim_ray_frontier_endpoint_authority_in_convergence",False)),
        "frontier_endpoint_authority_max_rays":int(getattr(args,"qtaim_ray_frontier_endpoint_authority_max_rays",4096)),
        "small_system_max_atoms":int(
            getattr(args,"qtaim_ray_small_system_max_atoms",2)
        ),
        "atom_subset":tuple(int(a) for a in (getattr(args,"_qtaim_ray_atom_subset",()) or ())),
        "label_routing_policy":_qtaim_label_routing_policy(args),
    })


def _qtaim_cached_basin_stage_load(args, cache_root, key):
    """Load a cached, certified ray-quadrature stage (points, weights, owners, rho)."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_basin_stage_cache_persist",True)):
        return None
    d=Path(cache_root)/"ray_basin_stage"; d.mkdir(parents=True,exist_ok=True)
    meta_path=d/f"{key}.json"; data_path=d/f"{key}.npz"
    if not meta_path.exists() or not data_path.exists():
        return None
    try:
        meta=json.loads(meta_path.read_text())
        expected_stage_kind=str(getattr(args,"_qtaim_ray_stage_kind","convergence"))
        cached_stage_kind=str(meta.get("stage_kind",""))
        if cached_stage_kind and cached_stage_kind != expected_stage_kind:
            log(
                f"QTAIM ray-stage cache rejected: stage-kind mismatch "
                f"cached={cached_stage_kind} requested={expected_stage_kind} key={key}",
                "CACHE"
            )
            return None
        require_scientific=bool(getattr(args,"qtaim_ray_cache_require_certified",True))
        stage_authoritative=bool(meta.get("open_ray_endpoint_certification_authoritative",False)
                                 or meta.get("endpoint_authority_expected_final_stage",False))
        cert=meta.get("stage_scientific_certificate",{}) or {}
        local_cert=meta.get("stage_cache_reusability_certificate",{}) or {}
        scientific_ok=bool(cert.get("PASS",False))
        local_ok=bool(local_cert.get("PASS",False))
        if require_scientific:
            acceptable = scientific_ok if stage_authoritative else local_ok
            if not acceptable and bool(getattr(args,"qtaim_ray_cache_reject_failed",True)):
                which="scientific" if stage_authoritative else "local"
                log(
                    f"QTAIM ray-stage cache rejected: {which} certificate missing/failed "
                    f"authoritative={stage_authoritative} key={key}",
                    "CACHE"
                )
                return None
        z=np.load(data_path, allow_pickle=False)
        b=BasinResult(
            np.asarray(z["coords"],float), np.asarray(z["weights"],float), np.asarray(z["assigned"],np.int32),
            np.asarray(z["boundary_points"],float), np.asarray(z["boundary_pairs"],np.int32),
            float(meta.get("unresolved_fraction",0.0)), float(meta.get("min_step",0.0)),
            float(meta.get("max_step",0.0)), float(meta.get("mean_steps",0.0)),
            int(meta.get("max_steps",0)), float(meta.get("path_length_mean",0.0)),
            int(meta.get("cell_count",0)), np.asarray(z["boundary_side_lo"],float),
            np.asarray(z["boundary_side_hi"],float)
        )
        return b,meta
    except Exception:
        return None


def _qtaim_cached_basin_stage_save(args, cache_root, key, basin, meta):
    """Save a ray-quadrature stage; uncertified stages are never cached."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_basin_stage_cache_persist",True)):
        return False
    # Failed/review stages are scientifically disposable. Never persist them as
    # reusable basin states; this prevents a previous failed angular/radial attempt
    # from becoming the next run's apparent "input".
    cert=meta.get("stage_scientific_certificate",{}) if isinstance(meta,dict) else {}
    if not bool(getattr(args,"qtaim_cache_failed_stages",False)) and not bool(cert.get("PASS",False)):
        log(f"QTAIM ray-stage cache NOT written: stage is uncertified key={key}","CACHE")
        return False
    d=Path(cache_root)/"ray_basin_stage"; d.mkdir(parents=True,exist_ok=True)
    tmp=d/f".{key}.{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp,
            coords=np.asarray(basin.coords,float), weights=np.asarray(basin.weights,float),
            assigned=np.asarray(basin.assigned,np.int32),
            boundary_points=np.asarray(basin.boundary_points,float),
            boundary_pairs=np.asarray(basin.boundary_pairs,np.int32),
            boundary_side_lo=np.asarray(basin.boundary_side_lo,float),
            boundary_side_hi=np.asarray(basin.boundary_side_hi,float))
        os.replace(tmp,d/f"{key}.npz")
        m=dict(meta)
        m.pop("_cache_weights_for_cert",None)
        for k in ("atom_records","persistent_stage_cache_stats"):
            if k in m: m[k]=None
        _atomic_write_json(d/f"{key}.json",m)
        return True
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return False


QTAIM_PRODUCTION_RAY_RESOLUTION_SCHEMA = "qtaim-production-ray-resolution-v4-independent-spherical-benchmark"


def _qtaim_build_production_ray_resolution(args, npol, naz, nin, nout, angular_rule,
                                           acceptance_basis, requested_angular_points=None):
    """Build the single authoritative production ray-resolution contract."""
    npol=int(npol); naz=int(naz); nin=int(nin); nout=int(nout)
    rule=str(angular_rule).lower().strip(); basis=str(acceptance_basis).strip()
    if bool(getattr(args,"qtaim_aimall_observable_fidelity",True)) and rule in {"product_gl","gauss_legendre"}:
        # In observable-fidelity mode the requested cardinality is retained but the
        # direction family switches to the recovered GS point set.
        requested_fallback=int(npol)*int(naz)
        npol=requested_fallback; naz=1; rule="independent_equal_weight"
    if rule not in {"independent_equal_weight"} and (npol < 4 or naz < 8 or nin < 4 or nout < 4):
        raise RuntimeError(f"Invalid production ray resolution angular=({npol},{naz}) radial=({nin},{nout})")
    dirs,weights=_qtaim_ray_angular_quadrature(npol,naz,rule=rule)
    dirs=np.asarray(dirs,float); weights=np.asarray(weights,float)
    actual=int(len(dirs))
    if dirs.ndim!=2 or dirs.shape[1]!=3 or actual<=0 or len(weights)!=actual:
        raise RuntimeError("Production angular rule returned invalid direction/weight cardinality")
    wsum=float(np.sum(weights)); expected=4.0*np.pi
    tol=float(getattr(args,"qtaim_ray_runtime_quadrature_tol",1e-12))
    unit_err=float(np.max(np.abs(np.linalg.norm(dirs,axis=1)-1.0)))
    werr=abs(wsum-expected)
    if (not np.all(np.isfinite(dirs)) or not np.all(np.isfinite(weights)) or np.any(weights<=0.0)
            or unit_err>tol or werr>tol*max(1.0,expected)):
        raise RuntimeError(f"Production angular rule contract failed points={actual} weight_err={werr:.3e} unit_err={unit_err:.3e}")
    rec={"schema":QTAIM_PRODUCTION_RAY_RESOLUTION_SCHEMA,"script_version":SCRIPT_VERSION,
         "angular_rule":rule,"npolar":npol,"nazimuth":naz,"angular_points_actual":actual,
         "inner_radial_order":nin,"outer_radial_order":nout,"acceptance_basis":basis,
         "inner_radial_rule":QTAIM_BETA_SPHERE_RADIAL_RULE,
         "requested_angular_points":None if requested_angular_points is None else int(requested_angular_points),
         "angular_weight_sum":wsum,"angular_weight_sum_error":werr,"unit_direction_error":unit_err,
         "source":"selected_after_radial_and_angular_resolution"}
    rec["contract_hash"]=_qtaim_cache_hash(rec)
    return rec


def _qtaim_validate_production_ray_resolution(resolution,args=None):
    """Validate the immutable production ray-resolution contract without rebuilding quadrature."""
    if not isinstance(resolution,dict): raise RuntimeError("Missing production ray resolution contract")
    required={"schema","angular_rule","npolar","nazimuth","angular_points_actual",
              "inner_radial_order","outer_radial_order","acceptance_basis","contract_hash"}
    missing=sorted(required-set(resolution))
    if missing: raise RuntimeError(f"Production ray resolution contract missing fields: {missing}")
    if str(resolution["schema"])!=QTAIM_PRODUCTION_RAY_RESOLUTION_SCHEMA:
        raise RuntimeError(f"Unsupported production ray resolution schema: {resolution['schema']!r}")
    base=dict(resolution); supplied=base.pop("contract_hash",None)
    if supplied != _qtaim_cache_hash(base):
        raise RuntimeError("Production ray resolution contract hash mismatch")
    _rule=str(resolution["angular_rule"]).lower().strip()
    if _rule in {"independent_equal_weight"}:
        _ang_ok=(int(resolution["npolar"]) >= 1 and int(resolution["nazimuth"]) >= 1)
    else:
        _ang_ok=(int(resolution["npolar"]) >= 4 and int(resolution["nazimuth"]) >= 8)
    if (not _ang_ok or int(resolution["angular_points_actual"]) <= 0 or
            int(resolution["inner_radial_order"]) < 4 or int(resolution["outer_radial_order"]) < 4):
        raise RuntimeError("Production ray resolution contract contains invalid numeric values")
    return dict(resolution)


def _qtaim_ray_shell_cache_key(args, state_fp, mesh_fp, atom_index, resolution, r0, r1):
    """Cache key of one outer radial shell of one atom (geometry, resolution, policy)."""
    resolution=_qtaim_validate_production_ray_resolution(resolution,args)
    endpoint_authoritative=bool(
        getattr(args,"qtaim_ray_endpoint_audit_authoritative",False)
        and getattr(args,"_qtaim_endpoint_certification_map",None)
    )
    effective_frontier_authority=bool(
        getattr(args,"_qtaim_frontier_endpoint_authority_active",False)
        or getattr(args,"_qtaim_current_shell_compact_open",False)
    )
    frontier_hash=str(getattr(args,"_qtaim_current_shell_frontier_indices_hash",""))
    return _qtaim_cache_hash({
        "schema":"qtaim-ray-shell-cache-v3","script":SCRIPT_VERSION,
        "state_fp":str(state_fp),"mesh_fp":str(mesh_fp),"atom":int(atom_index),
        "resolution_contract_hash":str(resolution["contract_hash"]),
        "npolar":int(resolution["npolar"]),"nazimuth":int(resolution["nazimuth"]),
        "nin":int(resolution["inner_radial_order"]),"nout":int(resolution["outer_radial_order"]),
        "angular_rule":str(resolution["angular_rule"]).lower().strip(),
        "angular_points_actual":int(resolution["angular_points_actual"]),
        "r0":float(r0),"r1":float(r1),
        "endpoint_authoritative":endpoint_authoritative,
        "endpoint_certificate_mode":"exhaustive_v1" if endpoint_authoritative else "sparse_or_none",
        "frontier_authority_effective":effective_frontier_authority,
        "frontier_indices_hash":frontier_hash,
        "label_routing_policy":_qtaim_label_routing_policy(args),
        "shell_classification_policy":(
            "bound_first_parity_v2_mass_ranked"
            if (bool(getattr(args,"qtaim_shell_envelope_bound_first",True))
                and not bool(getattr(args,"_qtaim_shell_bound_first_escalated",False)))
            else "gradient_path_label_v1"),
    })


def _qtaim_cached_ray_shell_load(args, cache_root, key):
    """Load a cached outer shell of one atom after validating its metadata."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_shell_cache_persist",True)):
        return None
    d=Path(cache_root)/"ray_shell"; d.mkdir(parents=True,exist_ok=True)
    mp=d/f"{key}.json"; npz=d/f"{key}.npz"
    if not mp.exists() or not npz.exists():
        return None
    try:
        meta=json.loads(mp.read_text())
        if meta.get("schema")!="qtaim-ray-shell-cache-v3" or meta.get("cache_key")!=key:
            return None
        required={"atom","r0","r1","points","interval_contract_pass","all_rays_certified",
                  "resolution_contract_hash","npolar","nazimuth","nin","nout","angular_rule"}
        if not required.issubset(meta):
            return None
        z=np.load(npz,allow_pickle=False)
        payload={k:np.asarray(z[k]) for k in ("coords","weights","assigned","rho")}
        n=len(payload["rho"])
        if any(len(payload[k])!=n for k in ("coords","weights","assigned")):
            return None
        if payload["coords"].ndim!=2 or payload["coords"].shape[1]!=3:
            return None
        if (not np.all(np.isfinite(payload["coords"])) or
            not np.all(np.isfinite(payload["weights"])) or
            not np.all(np.isfinite(payload["rho"]))):
            return None
        if np.any(payload["weights"]<=0) or not np.all(payload["assigned"]==int(meta["atom"])):
            return None
        if int(meta["points"])!=n:
            return None
        if not str(meta.get("resolution_contract_hash","")):
            return None
        if not bool(meta["interval_contract_pass"]) or not bool(meta["all_rays_certified"]):
            return None
        return payload,meta
    except Exception:
        return None


def _qtaim_cached_ray_shell_save(args, cache_root, key, payload, meta):
    """Save the quadrature points of one outer shell of one atom."""
    if cache_root is None or not bool(getattr(args,"qtaim_ray_shell_cache_persist",True)):
        return False
    d=Path(cache_root)/"ray_shell"; d.mkdir(parents=True,exist_ok=True)
    tmp=d/f".{key}.{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp,
            coords=np.asarray(payload["coords"],float), weights=np.asarray(payload["weights"],float),
            assigned=np.asarray(payload["assigned"],np.int32), rho=np.asarray(payload["rho"],float))
        os.replace(tmp,d/f"{key}.npz")
        _atomic_write_json(d/f"{key}.json",dict(meta))
        return True
    except Exception:
        try: tmp.unlink(missing_ok=True)
        except Exception: pass
        return False


def _qtaim_ias_extent_inventory(meshes, mol):
    """Build one deterministic IAS-coverage inventory at family and atom scope.

    A ray launched from atom A can only intersect IAS families incident on A.  Therefore
    the safe atom-local represented radius is the minimum extent among those incident
    families.  The global minimum remains useful as a conservative diagnostic, but it is
    never a substitute for the atom-local contract.
    """
    coords=np.asarray(mol.atom_coords(),float)
    natm=int(getattr(mol,"natm",len(coords)))
    families=[]
    by_atom={str(A):[] for A in range(natm)}
    for mi,m in enumerate(list(meshes or [])):
        V=np.asarray(m.get("vertices",[]),float)
        pair=tuple(map(int,m.get("pair",(-1,-1))))
        if V.ndim!=2 or V.shape[1]!=3 or len(V)==0 or len(pair)!=2:
            continue
        if any(i<0 or i>=len(coords) for i in pair):
            continue
        nuc=np.asarray([coords[pair[0]],coords[pair[1]]],float)
        rr=np.min(np.linalg.norm(V[:,None,:]-nuc[None,:,:],axis=2),axis=1)
        finite=rr[np.isfinite(rr)]
        if not len(finite):
            continue
        extent=float(np.max(finite))
        rec={"mesh_index":int(mi),"pair":[int(pair[0]),int(pair[1])],
             "represented_radius":extent,"vertices":int(len(V)),
             "triangles":int(len(np.asarray(m.get("triangles",[]))))}
        families.append(rec)
        for A in pair:
            by_atom.setdefault(str(int(A)),[]).append(dict(rec))
    global_min=min((float(x["represented_radius"]) for x in families),default=float("nan"))
    global_max=max((float(x["represented_radius"]) for x in families),default=float("nan"))
    atom_records={}; coverage_by_atom={}
    for A in range(natm):
        vals=list(by_atom.get(str(A),[]))
        ext=[float(x["represented_radius"]) for x in vals if np.isfinite(float(x["represented_radius"]))]
        local_min=min(ext) if ext else float("nan")
        local_max=max(ext) if ext else float("nan")
        atom_records[str(A)]={
            "atom":int(A),"incident_families":vals,
            "incident_family_count":int(len(vals)),
            "represented_radius_min":float(local_min) if np.isfinite(local_min) else None,
            "represented_radius_max":float(local_max) if np.isfinite(local_max) else None,
        }
        coverage_by_atom[str(A)]=dict(atom_records[str(A)])
    return {
        "schema":"qtaim-ias-coverage-inventory-v1",
        "family_count":int(len(families)),
        "families":families,
        "global_min_extent":float(global_min) if np.isfinite(global_min) else None,
        "global_max_extent":float(global_max) if np.isfinite(global_max) else None,
        "by_atom":coverage_by_atom,
    }


def _qtaim_ias_atom_extent(meshes, mol, atom_index):
    """Return the safe IAS represented radius for one active atom."""
    inv=_qtaim_ias_extent_inventory(meshes,mol)
    rec=(inv.get("by_atom",{}) or {}).get(str(int(atom_index)),{})
    val=rec.get("represented_radius_min")
    try:
        val=float(val)
    except (TypeError,ValueError):
        val=float("nan")
    return val,rec,inv


def _qtaim_ias_representation_extent(meshes, mol):
    """Return the conservative global minimum IAS radius (diagnostic only)."""
    inv=_qtaim_ias_extent_inventory(meshes,mol)
    val=inv.get("global_min_extent")
    return float(val) if val is not None and np.isfinite(float(val)) else float("nan")


def _qtaim_extend_ias_representation_to_radius(
    meshes, field_obj, mol, args, target_radius, level, *, state_dir=None, reason="domain_tail"
):
    """Extend the existing BCP-seeded IAS representation only as far as the domain needs.

    This is the QTAIM geometric continuation replacing the incorrect interpretation of a
    truncated finite IAS as an already-certified infinite boundary.  The mathematical
    surface is unchanged: the same BCP-seeded gradient-path family is regenerated farther
    outward.  Only its finite numerical representation is extended.

    Production policy for the LiH/H2 fast path:
      * one continuation is built before any shell can exceed the current IAS extent;
      * no endpoint RK45 frontier audit is needed to manufacture the missing boundary;
      * the continuation is cached by the normal IAS trial/path-family contracts;
      * failure is fail-closed: outer-shell quadrature is never permitted to overlap basins.
    """
    current=list(meshes or [])
    if not current:
        raise RuntimeError("IAS continuation requested with an empty mesh family")
    target=float(target_radius)
    if not np.isfinite(target) or target<=0.0:
        raise RuntimeError(f"Invalid IAS continuation target radius: {target!r}")

    old_extent=_qtaim_ias_representation_extent(current,mol)
    tol=max(
        1e-8,
        10.0*float(getattr(args,"qtaim_ray_intersection_tol",1e-8)),
        10.0*float(getattr(args,"ias_dp54_domain_bisection_tol",1e-9)),
    )
    if np.isfinite(old_extent) and target<=old_extent+tol:
        meta={
            "schema":"qtaim-ias-continuation-v1",
            "status":"NOT_REQUIRED",
            "reason":str(reason),
            "old_extent":float(old_extent),
            "target_radius":float(target),
            "new_extent":float(old_extent),
            "extension_performed":False,
            "surface_identity":"SAME_PHYSICAL_BCP_SEEDED_GRADIENT_PATH_FAMILY",
        }
        log(
            f"QTAIM IAS CONTINUATION: not required old_extent={old_extent:.6f} "
            f"target={target:.6f} reason={reason}",
            "QTAIM",
        )
        return current,meta

    # Work on a private namespace.  The continuation MUST be finite-domain, even on the
    # tiny-system Auto/open-ray production profile, because we are constructing the boundary
    # representation needed to partition shells beyond the old finite truncation.
    local=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    local._qtaim_ias_continuation_target_radius_override=float(target)
    local._qtaim_tail_logic_trace_tag={
        "level":int(level),
        "mesh_index":getattr(args,"_qtaim_ias_worker_mesh_index",None),
        "reason":str(reason),
        "target_radius":float(target),
        "old_extent":float(old_extent),
    }
    local.qtaim_ias_allow_small_system_open_ray_completion=False
    local.qtaim_ias_open_ray_max_atoms=0
    local.qtaim_ias_require_complete_path_coverage=True
    local.ias_dp54_require_domain_coverage=True
    local.ias_dp54_require_rho_monotonicity=True
    local.strict=True
    local._qtaim_ray_retrying=True
    local._qtaim_skip_laplacian_audit=True

    # Tail continuation is a geometry-representation operation, not a global convergence
    # sweep.  Permit enough radial rings/vertices to reach the target without violating the
    # global 32k default; the ceiling is local and bounded.
    local.ias_gradient_regeneration_max_angular_points=max(
        int(getattr(args,"ias_gradient_regeneration_max_angular_points",DEFAULTS["ias_gradient_regeneration_max_angular_points"])), 576
    )
    local.ias_gradient_regeneration_max_growth_levels=max(
        int(getattr(args,"ias_gradient_regeneration_max_growth_levels",48)), 128
    )
    local.qtaim_ias_integration_max_growth_levels=max(
        int(getattr(args,"qtaim_ias_integration_max_growth_levels",48)), 128
    )
    local.ias_fast_proaim_max_path_levels=max(
        int(getattr(args,"ias_fast_proaim_max_path_levels",48)), 128
    )
    continuation_vertex_cap=int(
        max(
            65536,
            int(getattr(args,"qtaim_ias_continuation_max_vertices",QTAIM_IAS_CONTINUATION_MAX_VERTICES)),
        )
    )
    local.ias_gradient_regeneration_max_vertices=max(
        int(getattr(args,"ias_gradient_regeneration_max_vertices",32768)), continuation_vertex_cap
    )
    local.ias_max_vertices=max(
        int(getattr(args,"ias_max_vertices",32768)), continuation_vertex_cap
    )

    # Do not call the global surface convergence controller here.  Regenerate the same
    # authoritative BCP path family exactly once at the required continuation radius.
    t0=time.perf_counter()
    log(
        "IAS TAIL LOGIC PHASE=PREPARE: "
        f"mesh_count={len(current)} old_extent={old_extent:.6f} target={target:.6f} "
        f"worker_mesh={getattr(local,'_qtaim_ias_worker_mesh_index',None)} reason={reason}",
        "QTAIM")
    continued,records=_ias_regenerate_bcp_gradient_surface_batched(
        current,field_obj,local,level
    )

    if not continued:
        raise RuntimeError(
            f"IAS continuation produced no meshes: old_extent={old_extent:.6f} target={target:.6f}"
        )

    new_extent=_qtaim_ias_representation_extent(continued,mol)
    _invalid_records=[r for r in (records or []) if isinstance(r,dict) and str(r.get("status","")).upper() not in {"PASS","COMPLETED","SUCCESS","PERSISTENT_TRIAL_CACHE_HIT"}]
    _term_counts={}
    _path_expected_explicit=0; _path_expected_fallback=0; _path_returned=0; _group_path_counts=[]
    for _rg in (records or []):
        if isinstance(_rg,dict):
            _paths=_rg.get("path_records",[]) if isinstance(_rg.get("path_records",[]),list) else []
            _returned_group=len(_paths)
            _path_returned+=_returned_group
            _pc_raw=_rg.get("angular_points",None)
            try:
                _pc=int(_pc_raw) if _pc_raw is not None else 0
            except (TypeError,ValueError):
                _pc=0
            if _pc>0:
                _path_expected_explicit+=_pc
            else:
                _path_expected_fallback+=_returned_group
            _group_path_counts.append({"mesh_index":_rg.get("mesh_index"),"pair":_rg.get("pair"),"angular_points":_pc_raw,"returned_path_records":_returned_group,"expected_source":"angular_points" if _pc>0 else "path_records_fallback"})
            for _prr in _paths:
                _tt=str(_prr.get("termination","UNKNOWN")); _term_counts[_tt]=_term_counts.get(_tt,0)+1
    _path_expected=_path_expected_explicit+_path_expected_fallback
    _path_cardinality_pass=bool(_path_expected==_path_returned)
    log(
        "IAS TAIL LOGIC PHASE=VERIFY: "
        f"target={target:.6f} new_extent={float(new_extent) if np.isfinite(new_extent) else float('nan'):.6f} "
        f"families_returned={len(continued)} record_groups={len(records or [])} "
        f"invalid_groups={len(_invalid_records)} expected_paths={_path_expected} "
        f"expected_explicit={_path_expected_explicit} expected_fallback={_path_expected_fallback} "
        f"returned_path_records={_path_returned} path_cardinality_pass={_path_cardinality_pass} "
        f"group_path_counts={_group_path_counts} terminations={_term_counts}",
        "QTAIM")
    if not np.isfinite(new_extent) or new_extent < target-tol:
        detail={
            "schema":"qtaim-ias-continuation-failure-v1",
            "status":"FAIL",
            "reason":str(reason),
            "old_extent":float(old_extent),
            "target_radius":float(target),
            "new_extent":float(new_extent) if np.isfinite(new_extent) else None,
            "shortfall":float(target-new_extent) if np.isfinite(new_extent) else None,
            "records":records,
        }
        try:
            root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            root.mkdir(parents=True,exist_ok=True)
            _atomic_write_json(root/"ias_continuation_failure.json",detail)
        finally:
            pass
        raise RuntimeError(
            "QTAIM IAS continuation failed closed: "
            f"old_extent={old_extent:.6f} target={target:.6f} "
            f"new_extent={new_extent if np.isfinite(new_extent) else float('nan'):.6f}"
        )

    mesh_fp=_qtaim_mesh_collection_fingerprint(continued)
    term_counts={}
    mono=[]; radii=[]; steps=[]
    for rec_group in records:
        for rec in (rec_group.get("path_records",[]) if isinstance(rec_group,dict) else []):
            term=str(rec.get("termination","UNKNOWN"))
            term_counts[term]=term_counts.get(term,0)+1
            if isinstance(rec.get("rho_monotone"),(bool,np.bool_)): mono.append(bool(rec["rho_monotone"]))
            rv=rec.get("radius_end")
            if rv is not None and np.isfinite(float(rv)): radii.append(float(rv))
            steps.append(int(rec.get("steps",0)))

    meta={
        "schema":"qtaim-ias-continuation-v1",
        "status":"PASS",
        "reason":str(reason),
        "old_extent":float(old_extent) if np.isfinite(old_extent) else None,
        "target_radius":float(target),
        "new_extent":float(new_extent),
        "extension_performed":True,
        "surface_identity":"SAME_PHYSICAL_BCP_SEEDED_GRADIENT_PATH_FAMILY",
        "new_mesh_fingerprint":mesh_fp,
        "elapsed_s":float(time.perf_counter()-t0),
        "records_summary":records,
        "termination_counts":term_counts,
        "path_radius_end_min":float(min(radii)) if radii else None,
        "path_radius_end_max":float(max(radii)) if radii else None,
        "steps_p05_p50_p95":np.percentile(np.asarray(steps,float),[5,50,95]).tolist() if steps else [None,None,None],
        "rho_monotonicity_pass":bool(all(mono)) if mono else False,
        "target_coverage_pass":bool(new_extent>=target-tol),
    }

    try:
        root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
        root.mkdir(parents=True,exist_ok=True)
        _atomic_write_json(root/"ias_continuation_certificate.json",meta)
    except Exception as exc:
        log(f"QTAIM IAS continuation artifact warning: {type(exc).__name__}: {exc}","WARN")

    log(
        "QTAIM IAS CONTINUATION PASS: "
        f"old_extent={old_extent:.6f} -> target={target:.6f} -> new_extent={new_extent:.6f} "
        f"path_termination={term_counts} mesh_fp={mesh_fp[:12]} wall={meta['elapsed_s']:.2f}s",
        "QTAIM",
    )
    return continued,meta


def _qtaim_certify_ias_intersection_geometry(
    meshes, field_obj, mol, args, ray_cap, *, state_dir=None, reason="ray_stage"
):
    """Certify IAS geometry for ray/intersection use without equating IAS extent to R_work.

    QTAIM separates two numerical objects:
      1. the physical IAS represented by a finite BCP-seeded path family, and
      2. the radial work/tail domain used to integrate an atomic basin.

    The IAS mesh resolution and the radial work domain are distinct numerical controls.  They
    are nevertheless coupled by a hard coverage invariant: whenever a shell extends beyond
    the finite IAS representation, that same BCP-seeded IAS family must be continued before
    ray/basin classification is allowed.  This preserves the AIMAll-style separation of
    surface resolution and radial quadrature without turning a truncated surface into an
    invalid overlapping basin partition.

    The service is deliberately O(1) with respect to radial extent.  It validates the
    persisted IAS family, computes its actual represented extent, and publishes a
    provenance certificate.  It never launches global frontier continuation merely
    because a radial quadrature stage has a larger R_work.

    For compact diatomics using the explicit Lebedev open-ray policy, a clean
    zero-crossing ray may continue through the radial work domain without globally
    extending the IAS.  Outside that explicitly authorized policy, a requested
    ray cap beyond the finite IAS representation requires IAS continuation and
    therefore fails closed here because this service does not perform global
    continuation.
    """
    current=list(meshes or [])
    if not current:
        raise RuntimeError("IAS intersection-geometry service requires a non-empty IAS mesh family")
    try:
        ray_cap_f=float(ray_cap)
    except Exception:
        ray_cap_f=float("nan")
    if not np.isfinite(ray_cap_f) or ray_cap_f<=0.0:
        raise RuntimeError(f"Invalid ray-stage radial cap: {ray_cap!r}")

    tol=max(
        1e-8,
        10.0*float(getattr(args,"qtaim_ray_intersection_tol",1e-8)),
        10.0*float(getattr(args,"ias_dp54_domain_bisection_tol",1e-9)),
    )
    source_fp=_qtaim_mesh_collection_fingerprint(current)
    # Geometry-only certificate: invariant under radial quadrature order and work
    # radius for a fixed IAS mesh. Reuse exact-compatible certificates across stages.
    cert_cache_key=(
        str(source_fp), round(float(ray_cap_f),12), round(float(tol),15),
        bool(_qtaim_ias_small_system_open_ray_mode(args,mol)),
        bool(getattr(args,"_qtaim_force_finite_ias_domain",False)),
        bool(getattr(args,"qtaim_ias_auto_open_ray_local_probe_enabled",True)),
        str(QTAIM_IAS_DOMAIN_POLICY_REVISION),
        str(QTAIM_RAY_OPEN_DOMAIN_POLICY_REVISION),
        int(getattr(mol,"natm",0)),
        str(getattr(args,"qtaim_ray_angular_rule","product_gl")).lower().strip(),
    )
    _cached_cert=_QTAIM_IAS_INTERSECTION_CERT_MEMO.get(cert_cache_key)
    if isinstance(_cached_cert,dict):
        meta=dict(_cached_cert.get("meta",{}))
        meta["reason"]=str(reason)
        meta["cache_reused"]=True
        args._qtaim_current_ias_mesh_fp=str(source_fp)
        args._qtaim_ias_ray_coverage_certificate=dict(meta)
        try:
            root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            root.mkdir(parents=True,exist_ok=True)
            safe_reason=str(reason).replace("/","_").replace(" ","_")
            _atomic_write_json(root/f"ias_intersection_geometry_{safe_reason}.json",meta)
        except Exception as exc:
            log(f"QTAIM cached IAS intersection artifact warning: {type(exc).__name__}: {exc}","WARN")
        log(
            f"QTAIM IAS INTERSECTION GEOMETRY CACHE HIT: reason={reason} "
            f"ias_extent={float(meta.get('ias_extent',0.0)):.6f} ray_cap={ray_cap_f:.6f} "
            f"mesh_fp={source_fp[:12]}",
            "CACHE"
        )
        return current,meta
    records=[]
    for mi,m in enumerate(current):
        V=np.asarray(m.get("vertices",[]),float)
        T=np.asarray(m.get("triangles",[]),np.int32)
        pair=tuple(map(int,m.get("pair",(-1,-1))))
        if V.ndim!=2 or V.shape[1]!=3 or len(V)==0 or T.ndim!=2 or T.shape[1]!=3 or len(pair)!=2:
            raise RuntimeError(
                f"IAS intersection geometry invalid mesh {mi}: "
                f"vertices_shape={V.shape} triangles_shape={T.shape} pair={pair}"
            )
        topo=_ias_mesh_topology_signature(m)
        path_cov=dict(m.get("ias_path_coverage_certificate",{}) or {})
        target_raw=(path_cov["path_target_radius"] if "path_target_radius" in path_cov
                 else path_cov.get("target_radius",m.get("ias_target_radius",np.nan)))
        try:
            target=float(target_raw)
        except Exception:
            target=float("nan")
        nuc=np.asarray([mol.atom_coord(pair[0]),mol.atom_coord(pair[1])],float)
        rr=np.min(np.linalg.norm(V[:,None,:]-nuc[None,:,:],axis=2),axis=1)
        extent=float(np.max(rr)) if len(rr) else 0.0
        spacing=float(m.get("ias_spacing_metrics",{}).get("max_edge",np.nan)) if isinstance(m.get("ias_spacing_metrics",{}),dict) else float("nan")
        if not np.isfinite(spacing):
            try:
                # vectorized (was a Python loop with one np.linalg.norm per
                # edge: 2.1M calls, ~10 s per certification on a CH4 mesh).  The maximum
                # over all edge instances equals the maximum over unique edges.
                _E=np.concatenate((T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]),axis=0).astype(np.int64)
                spacing=float(np.max(np.linalg.norm(V[_E[:,0]]-V[_E[:,1]],axis=1))) if len(_E) else float("nan")
            except Exception:
                spacing=float("nan")
        path_pass=bool(m.get("ias_path_coverage_pass",False) or path_cov.get("PASS",False))
        geom_pass=bool(
            topo.get("connected_components",0)>=1
            and topo.get("nonmanifold_edges",1)==0
            and np.isfinite(extent)
            and extent>0.0
            and path_pass
        )
        records.append({
            "mesh_index":int(mi),
            "pair":list(pair),
            "path_family_pass":path_pass,
            "path_target_radius":target,
            "path_termination_counts":dict(path_cov.get("termination_counts",{})),
            "path_records_count":int(path_cov.get("path_records_count",path_cov.get("records_returned",0))),
            "path_family_expected":int(path_cov.get("family_expected",path_cov.get("expected_paths",0))),
            "path_family_returned":int(path_cov.get("family_returned",path_cov.get("records_returned",path_cov.get("path_records_count",0)))),
            "path_invalid_lanes":int(path_cov.get("path_invalid_lanes",0)),
            "path_count":int(path_cov.get("expected_paths",path_cov.get("family_expected",0))),
            "represented_radius_min":float(np.min(rr)),
            "represented_radius_max":extent,
            "max_edge":spacing,
            "vertices":int(len(V)),
            "triangles":int(len(T)),
            "topology":topo,
            "geometry_pass":geom_pass,
        })

    if not records or not all(r["geometry_pass"] for r in records):
        raise RuntimeError(
            f"IAS intersection geometry is not certified: reason={reason} records={records}"
        )

    actual_extent=min(float(r["represented_radius_max"]) for r in records)
    coverage_inventory=_qtaim_ias_extent_inventory(current,mol)
    # A finite IAS is a valid local geometric object, but it is NOT a valid basin
    # partition outside its represented extent.  The radial work domain remains an
    # independent numerical axis; however any shell that exceeds the represented IAS
    # radius requires continuation of that same physical boundary representation.
    ray_cap_covered=bool(ray_cap_f<=actual_extent+tol)

    # Explicit production policy.  The finite IAS is authoritative for every
    # crossing it actually represents.  A complete natural IAS family also authorizes
    # clean zero-crossing rays to remain open beyond the represented extent because
    # those rays are outside the finite surface by topology, not by a missing boundary.
    # Natural-open authorization is not a raw CLI boolean.  The final IAS family
    # must itself be complete and terminate at the configured Proaim infinite-surface
    # density envelope. A weak-gradient/field-floor termination alone is not sufficient.
    natural_family_checks=[]
    for rec in records:
        try:
            mesh_ref=dict(rec.get("mesh_ref",{}) or {})
        except Exception:
            pass
        # ``records`` carries a compact path accounting summary rather than the full
        # mesh object. Reconstruct the same acceptance predicate from those fields.
        terms=dict(rec.get("path_termination_counts",{}) or {})
        expected=int(rec.get("path_family_expected",rec.get("path_count",0)) or 0)
        returned=int(rec.get("path_family_returned",rec.get("path_records_count",expected)) or 0)
        record_count=int(rec.get("path_records_count",returned) or 0)
        invalid=int(rec.get("path_invalid_lanes",0) or 0)
        total=sum(int(v) for v in terms.values()) if terms else -1
        envelope_hits=int(terms.get("RHO_ENVELOPE",0) or 0) if terms else 0
        natural_family_checks.append(bool(
            expected>0 and returned==expected and record_count==expected and invalid==0
            and total==expected and envelope_hits==expected
        ))
    natural_open_envelope_certified=bool(natural_family_checks and all(natural_family_checks))
    force_finite_ias=bool(getattr(args,"_qtaim_force_finite_ias_domain",False))
    natural_open_certificate=_qtaim_ias_natural_open_domain_certificate(
        args,mol,{
            "intersection_geometry_certified":True,
            "natural_open_envelope_certified":bool(natural_open_envelope_certified),
            "hard_radius_requirement":False,
            "global_radial_coverage_required":False,
        }
    )
    # General Auto/Proaim production may use natural open rays whenever the IAS family
    # itself is complete and terminates at the documented infinite-surface density envelope.
    # The independent radial work domain is NOT an IAS continuation target.
    open_ray_domain_allowed=bool(natural_open_certificate.get("PASS",False) and not force_finite_ias)
    # Sparse local endpoint work is a fallback only when the natural-open certificate fails.
    # It is never the baseline classifier for a complete natural IAS family.
    local_tail_witness_policy=bool(
        (not force_finite_ias)
        and str(getattr(args,"_qtaim_effective_primary_backend",getattr(args,"qtaim_primary_basin_backend","ias_auto")))=="ias_auto"
        and not open_ray_domain_allowed
        and bool(getattr(args,"qtaim_ias_auto_open_ray_local_probe_enabled",True))
    )
    global_extension_required=bool(
        (not ray_cap_covered)
        and (
            force_finite_ias
            or ((not open_ray_domain_allowed) and (not local_tail_witness_policy))
        )
    )

    meta={
        "schema":"qtaim-ias-intersection-geometry-v1-local-tail-policy",
        "status":"PASS",
        "intersection_geometry_certified":True,
        "coverage_satisfied":bool(ray_cap_covered),
        "hard_radius_requirement":bool(global_extension_required),
        "global_radial_coverage_required":bool(global_extension_required),
        "local_tail_witness_policy":bool(local_tail_witness_policy),
        "open_ray_domain_allowed":bool(open_ray_domain_allowed),
        "natural_open_envelope_certified":bool(natural_open_envelope_certified),
        "ray_stage_cap":ray_cap_f,
        "ias_extent":actual_extent,
        "coverage_tolerance":float(tol),
        "ias_extent_global_min":coverage_inventory.get("global_min_extent"),
        "ias_extent_global_max":coverage_inventory.get("global_max_extent"),
        "ias_extent_by_atom":{str(k):dict(v) for k,v in (coverage_inventory.get("by_atom",{}) or {}).items()},
        "source_mesh_fp":source_fp,
        "result_mesh_fp":source_fp,
        "extension_performed":False,
        "physical_ias_boundary_unchanged":True,
        "ray_cap_exceeds_ias_extent":bool(not ray_cap_covered),
        "ray_cap_covered_by_finite_ias":bool(ray_cap_covered),
        "reason":str(reason),
        "frontier_records":records,
        "certificate":{
            "PASS":True,
            "basis":"certified_ias_intersections_plus_local_frontier_capture",
            "ray_domain_and_ias_extent_are_independent":True,
            "global_IAS_extension_to_R_work":bool(global_extension_required),
            "ray_cap_requires_continuation_when_exceeded":bool(global_extension_required),
            "open_ray_domain_allowed":bool(open_ray_domain_allowed),
            "natural_open_domain_certificate":dict(natural_open_certificate),
            "ray_stage_cap":ray_cap_f,
            "ias_extent":actual_extent,
            "local_missing_crossing_policy":"frontier_audit_and_capture",
        },
    }
    # Cache only the immutable scientific certificate, never the stage-local reason.
    if len(_QTAIM_IAS_INTERSECTION_CERT_MEMO) >= int(_QTAIM_IAS_INTERSECTION_CERT_MEMO_MAX):
        try:
            _QTAIM_IAS_INTERSECTION_CERT_MEMO.pop(next(iter(_QTAIM_IAS_INTERSECTION_CERT_MEMO)))
        except Exception:
            _QTAIM_IAS_INTERSECTION_CERT_MEMO.clear()
    _QTAIM_IAS_INTERSECTION_CERT_MEMO[cert_cache_key]={"meta":dict(meta)}
    meta["cache_reused"]=False
    args._qtaim_current_ias_mesh_fp=str(source_fp)
    args._qtaim_ias_ray_coverage_certificate=dict(meta)
    log(
        f"QTAIM IAS INTERSECTION GEOMETRY PASS: reason={reason} "
        f"ias_extent={actual_extent:.6f} ray_cap={ray_cap_f:.6f} "
        f"global_extension={global_extension_required} ray_cap_covered={ray_cap_covered} frontier_capture=local mesh_fp={source_fp[:12]}",
        "QTAIM",
    )
    try:
        root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
        root.mkdir(parents=True,exist_ok=True)
        safe_reason=str(reason).replace("/","_").replace(" ","_")
        _atomic_write_json(
            root/f"ias_intersection_geometry_{safe_reason}.json",
            meta,
        )
    except Exception as exc:
        log(f"QTAIM IAS intersection-geometry artifact warning: {type(exc).__name__}: {exc}","WARN")
    return current,meta


def _qtaim_shell_segment_label_intervals(field, atom, O, u, r0, r1, ts, mol, args):
    """basin membership of the outer-shell ray segment [r0, r1] from
    gradient-path labels (the PROMEGA definition of the atomic surface).

    The segment is cut at the represented IAS hits inside it; both ends of every
    piece are labelled (offset d inside the piece).  Every label change is located by
    bisection to ``qtaim_shell_label_bisection_tol`` (1e-6 bohr), and the search then
    continues from the located change, so a piece may hold several transitions
    (A -> B -> A' along a ray that leaves and re-enters sheets).  Only the shell
    segment is classified: crossings inside r0 belong to the primary ray stage.
    A label that cannot be traced makes the function return None (fail-closed for the
    caller).  A probe that is unresolved only because it lies within the bisection
    tolerance of the surface (the path runs into the BCP) ends that bisection there.
    """
    O=np.asarray(O,float); u=np.asarray(u,float)
    r0=float(r0); r1=float(r1)
    if not (np.isfinite(r0) and np.isfinite(r1) and r1>r0):
        return None
    btol=float(getattr(args,"qtaim_shell_label_bisection_tol",1.0e-6))
    max_tr=max(1,int(getattr(args,"qtaim_shell_label_max_transitions_per_piece",6)))
    cuts=[r0]+sorted(float(t) for t in np.asarray(ts,float).ravel() if r0<float(t)<r1)+[r1]
    cache={}
    nlab=[0]
    def lab(r):
        k=float(r)
        if k not in cache:
            l,_tr=_qtaim_ray_trace_label(field,O+k*u,mol,args)
            cache[k]=int(l); nlab[0]+=1
        return cache[k]
    pieces=[]; nbis=0
    for a,b in zip(cuts[:-1],cuts[1:]):
        if b-a<=2.0*btol:
            continue
        d=min(1.0e-4,0.25*(b-a))
        la=lab(a+d); lb=lab(b-d)
        if la<0 or lb<0:
            return None
        start=a; lo_start=a+d; cur=la; ntr=0
        while cur!=lb:
            ntr+=1
            if ntr>max_tr:
                return None
            lo=lo_start; hi=b-d; lab_hi=lb
            while hi-lo>btol:
                _qtaim_label_oracle_speculate_bisection(field,O,u,lo,hi)
                mid=0.5*(lo+hi); lm=lab(mid); nbis+=1
                if lm<0:
                    if hi-lo<=50.0*btol:
                        break
                    return None
                if lm==cur: lo=mid
                else: hi=mid; lab_hi=lm
            t=0.5*(lo+hi)
            pieces.append((start,t,cur)); start=t; cur=lab_hi; lo_start=hi
        pieces.append((start,b,cur))
    intervals=[]
    for a,b,l in pieces:
        if l!=int(atom) or b<=a:
            continue
        if intervals and abs(intervals[-1][1]-a)<=2.0*btol:
            intervals[-1]=(intervals[-1][0],b)
        else:
            intervals.append((a,b))
    return {"intervals":[(float(a),float(b)) for a,b in intervals],
            "meta":{"pieces":[(float(a),float(b),int(l)) for a,b,l in pieces],"labels_traced":int(nlab[0]),
                    "bisection_steps":int(nbis),"segment":[r0,r1],"cuts":len(cuts)-2}}


def _qtaim_shell_label_classification_needed(intervals, rec, atom_index, nhits, shell_beyond_envelope, args):
    """a natural-envelope shell ray whose IAS-parity classification failed
    (or produced frontier evidence) is classified from gradient-path labels instead."""
    if not bool(getattr(args,"qtaim_shell_label_classification",True)):
        return False
    if bool(getattr(args,"qtaim_ray_nna_label_routing",True)) and _qtaim_nna_indices(args):
        # A non-nuclear attractor can own an unbounded basin (e.g. above and below the
        # ring of a planar metal cluster) whose sheets the finite IAS meshes do not
        # follow to large radii: every outer-shell ray is classified from labels.
        return True
    if not shell_beyond_envelope:
        return False
    if intervals is None or bool((rec or {}).get("hard_failure",False)):
        return True
    return bool(_qtaim_shell_frontier_mismatch_witness(rec,atom_index,mesh_intersections=nhits))


def _qtaim_shell_frontier_mismatch_witness(record, atom_index, mesh_intersections=None):
    """Identify authoritative evidence that the finite IAS misses a basin boundary.

    Two fail-closed evidence schemas are accepted:

      (A) OPEN_RAY_AUDIT_PARITY_MISMATCH:
          zero stored IAS intersections + endpoint in a different basin.

      (B) MULTI_INTERSECTION_MISSING_POST_IAS_FRONTIER_UNRESOLVED:
          one or more geometric ray/triangle hits, but *zero topological transitions*
          after local side witnesses, and the certified endpoint is in a different
          basin.  This catches tangential/sliver IAS hits that are geometrically
          present but do not represent a basin-side transition.

    The predicate is diagnostic/domain authority only.  It never assigns a basin,
    modifies density, changes quadrature weights, or accepts an unresolved ray.
    """
    if not isinstance(record, dict):
        return False

    reason = str(record.get("reason") or "")
    failure_class = str(record.get("failure_class") or "")
    if failure_class != "PARITY_FAILURE":
        return False

    try:
        nint = int(
            record.get("mesh_intersections", 0)
            if mesh_intersections is None else mesh_intersections
        )
    except (TypeError, ValueError):
        return False

    try:
        endpoint = int(record.get("endpoint_label", -1))
        atom = int(atom_index)
    except (TypeError, ValueError):
        return False
    if endpoint < 0 or endpoint == atom:
        return False

    if reason == "OPEN_RAY_AUDIT_PARITY_MISMATCH":
        return nint == 0

    if reason == "MULTI_INTERSECTION_MISSING_POST_IAS_FRONTIER_UNRESOLVED":
        try:
            ntrans = int(record.get("topological_transition_count", -1))
            ntan = int(record.get("tangential_hit_count", -1))
        except (TypeError, ValueError):
            return False
        if nint <= 0 or ntrans != 0 or ntan != nint:
            return False
        witnesses = record.get("crossing_side_witnesses", [])
        if not isinstance(witnesses, list) or len(witnesses) != nint:
            return False
        # Every geometric hit must have been locally classified as a same-basin
        # contact.  No unexamined hit may authorize IAS continuation.
        return all(
            isinstance(w, dict) and not bool(w.get("side_transition", False))
            and int(w.get("lab_left", -1)) >= 0 and int(w.get("lab_right", -1)) >= 0
            for w in witnesses
        )

    return False


def _qtaim_extend_basin_outer_shell(
    field, mol, args, meshes, basin, old_radius, new_radius, *,
    production_resolution, state_dir=None, ias_continuation_level=None
):
    """Wrapper that marks the outer-shell context (the label-bisection ray
    fallback is a primary-stage tool; outer-shell rays keep their own authorities)."""
    global _QTAIM_LABEL_ORACLE_CTX
    _prev=getattr(args,"_qtaim_in_outer_shell",False)
    args._qtaim_in_outer_shell=True
    _t_shell=time.perf_counter()
    try:
        return _qtaim_extend_basin_outer_shell_impl(
            field,mol,args,meshes,basin,old_radius,new_radius,
            production_resolution=production_resolution,state_dir=state_dir,
            ias_continuation_level=ias_continuation_level)
    finally:
        args._qtaim_in_outer_shell=_prev
        _QTAIM_LABEL_ORACLE_CTX=None
        if not _prev:
            try:
                _pf=getattr(args,"_qtaim_profile",None)
                if isinstance(_pf,dict):
                    _pf["outer_shells"]=float(_pf.get("outer_shells",0.0))+float(time.perf_counter()-_t_shell)
            except Exception:
                pass


def _qtaim_shell_label_oracle_prepass(field, A, dirs, geom_all, beta, new_radius, triangles, mol, loc,
                                      backend, *, shell_frontier_indices, endpoint_results_A, args,
                                      old_radius=None, shell_beyond_envelope=False, candidate_rays=None):
    """lock-step batched label discovery for the multi-hit rays of one shell.

    The classifier is run on shallow namespace copies with the label oracle in
    discovery mode: a ray stops at its first label that is not yet known and records
    the exact probe coordinate.  All recorded probes are traced together with the
    vectorized RK45 tracer, and the rays resume.  Side-witness probes and the far
    endpoint are seeded up front, so the remaining sequential depth is only that of
    the bisection captures.  Nothing here is consumed directly: the regular shell
    loop re-runs the classifier with the filled table (misses fall back to the scalar
    tracer), so classification logic and probe coordinates are unchanged.
    """
    global _QTAIM_LABEL_ORACLE_CTX
    _QTAIM_LABEL_ORACLE_CTX=None
    if not bool(getattr(args,"qtaim_shell_label_oracle",True)):
        return None
    t0=time.perf_counter()
    _seam=bool(getattr(args,"qtaim_ray_seam_label_routing",True))
    _all=bool(getattr(args,"qtaim_ray_nna_label_routing",True)) and bool(_qtaim_nna_indices(args))
    # multi-hit rays, every ray that crosses a seam zone / NNA sheet (label-classified),
    # and with non-nuclear attractors every ray of the shell
    cand=[int(i) for i,g in enumerate(geom_all)
          if _all or len(g[0])>=2 or (_seam and len(g[0])>=1 and _qtaim_ray_hits_seam_zone(g,backend))]
    if candidate_rays is not None:
        _cr=set(int(i) for i in candidate_rays)
        cand=[i for i in cand if i in _cr]
    if not cand:
        return None
    ctx={"field_id":id(field),"table":{},"requests":{},"defer":False,"traced":0,"hits":0,"misses":0,
         "lookahead":int(getattr(args,"qtaim_label_oracle_bisection_lookahead",1))}
    O=np.asarray(mol.atom_coord(A),float)
    tol=_qtaim_ray_scale_tol(getattr(loc,"qtaim_ray_intersection_tol",1e-8),
                             getattr(loc,"qtaim_ray_intersection_rel_tol",2e-10),
                             max(float(beta),float(new_radius)))
    seeds={}
    for i in cand:
        u=np.asarray(dirs[i],float)
        ts=np.asarray(geom_all[i][0],float); ts=ts[ts>float(beta)+tol]
        for k,t in enumerate(ts):
            t=float(t)
            lb=float(beta) if k==0 else float(ts[k-1])
            rb=float(new_radius) if k==len(ts)-1 else float(ts[k+1])
            delta=max(10.0*tol,min(1.0e-4,0.20*max(min(max(t-lb,0.0),max(rb-t,0.0)),10.0*tol)))
            for x in (O+(t-delta)*u,O+(t+delta)*u):
                seeds[_qtaim_label_oracle_key(x)]=x
        x=O+float(float(new_radius))*u
        seeds[_qtaim_label_oracle_key(x)]=x
    try:
        if seeds:
            _qtaim_label_oracle_fill(field,np.asarray(list(seeds.values()),float),mol,loc,ctx)
    except Exception as exc:
        log(f"QTAIM shell label oracle A{A+1}: seed batch unavailable ({type(exc).__name__}: {exc}); scalar labels retained","WARN")
        return None
    pending=list(cand); rounds=0; done=0; skipped=0
    max_rounds=max(1,int(getattr(args,"qtaim_shell_label_oracle_max_rounds",96)))
    _QTAIM_LABEL_ORACLE_CTX=ctx
    try:
        while pending and rounds<max_rounds:
            rounds+=1
            ctx["requests"]={}; ctx["defer"]=True
            still=[]
            for i in pending:
                l2=argparse.Namespace(**vars(loc)) if isinstance(loc,argparse.Namespace) else _qtaim_clone_namespace(loc)
                l2._qtaim_current_ray_frontier=bool(int(i) in shell_frontier_indices)
                l2._qtaim_current_ray_index=int(i)
                l2._qtaim_current_ray_local_open_authority=False
                er=(endpoint_results_A[i] if endpoint_results_A is not None and endpoint_results_A[i] is not None else None)
                try:
                    iv,_rec=_qtaim_ray_segments_for_atom(
                        field,A,dirs[i],beta,new_radius,triangles,mol,l2,
                        force_promega=False,pair=None,backend=backend,
                        precomputed_intersections=geom_all[i],endpoint_result=er)
                    if iv is None:
                        iv,_rec=_qtaim_ray_segments_for_atom(
                            field,A,dirs[i],beta,new_radius,triangles,mol,l2,
                            force_promega=True,pair=None,backend=backend,
                            precomputed_intersections=geom_all[i],endpoint_result=er)
                    if _qtaim_shell_label_classification_needed(iv,_rec,A,len(geom_all[i][0]),shell_beyond_envelope,args):
                        _qtaim_shell_segment_label_intervals(
                            field,A,O,np.asarray(dirs[i],float),old_radius,new_radius,geom_all[i][0],mol,l2)
                    done+=1
                except _QTAIMDeferredLabel:
                    still.append(i)
                except Exception:
                    skipped+=1
            ctx["defer"]=False
            reqs=ctx["requests"]; ctx["requests"]={}
            pending=still
            if not reqs:
                break
            _qtaim_label_oracle_fill(field,np.asarray(list(reqs.values()),float),mol,loc,ctx)
    except Exception as exc:
        log(f"QTAIM shell label oracle A{A+1}: discovery stopped ({type(exc).__name__}: {exc}); remaining labels traced on demand","WARN")
    finally:
        ctx["defer"]=False; ctx["requests"]={}
    ctx["hits"]=0; ctx["misses"]=0
    ctx["meta"]={"atom":int(A),"multi_hit_rays":len(cand),"rounds":int(rounds),"resolved_rays":int(done),
                 "unfinished_rays":int(len(pending)),"skipped_rays":int(skipped),
                 "labels_traced":int(ctx["traced"]),"wall_seconds":float(time.perf_counter()-t0)}
    ctx["meta"]["scalar_retries"]=int(ctx.get("scalar_retries",0))
    ctx["meta"]["scalar_retry_status"]=dict(ctx.get("scalar_retry_status",{}))
    log(f"QTAIM shell label oracle A{A+1}: multi_hit_rays={len(cand)} labels={ctx['traced']} rounds={rounds} "
        f"scalar_retries={ctx['meta']['scalar_retries']} {ctx['meta']['scalar_retry_status']} "
        f"wall={ctx['meta']['wall_seconds']:.2f}s source=TRACE_RK45_BATCH (classifier re-run reads the table)","QTAIM")
    return ctx
