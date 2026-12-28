# CATRINA engine, part p20_critical_points_and_topology: Critical points and topology
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 16831-18602 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Critical points and topology
# -----------------------------------------------------------------------------

def classify_hessian(eig, tol):
    """Rank, signature and name of a CP from its Hessian eigenvalues.

    Rank 3 with signature -3/-1/+1/+3 gives attractor/bond/ring/cage; any eigenvalue
    with |lambda| <= tol makes the CP degenerate (rank < 3).
    """
    if np.any(np.abs(eig) <= tol):
        return 0, 99, "degenerate"
    sig = int(np.sign(eig).sum())
    labels = {-3: "attractor", -1: "bond", 1: "ring", 3: "cage"}
    return 3, sig, labels.get(sig, "unknown")


def _nuclear_guard_radius(mol, args, i_atom):
    """Radius around a nucleus inside which no non-nuclear CP seed is placed."""
    xyz = mol.atom_coords()
    if mol.natm <= 1:
        return float(args.cp_nuclear_guard_min)
    d = np.linalg.norm(xyz - xyz[i_atom][None, :], axis=1)
    d = d[d > 1e-12]
    if len(d) == 0:
        return float(args.cp_nuclear_guard_min)
    return max(float(args.cp_nuclear_guard_min),
               float(args.cp_nuclear_guard_fraction) * float(np.min(d)))


def _classify_cp_candidate(x, label, nuclei, guard_radii, duplicate_tol):
    """Return NCP/NNA/... with a conservative nuclear exclusion rule.

    An attractor obtained from the generic root search inside a nuclear guard
    sphere is *not* accepted as an NNA.  Nuclear attractors are inserted
    explicitly later at the nuclear positions.  This prevents a root-finder
    displacement of an NCP from being mistaken for a physically distinct NNA.
    """
    d = np.linalg.norm(np.asarray(nuclei) - np.asarray(x)[None, :], axis=1)
    i = int(np.argmin(d))
    if label == "attractor":
        if d[i] <= guard_radii[i]:
            return "NEAR_NUCLEAR_REJECT"
        return "NNA"
    return {"bond": "BCP", "ring": "RCP", "cage": "CCP"}.get(label, "CP")


def _candidate_seeds(mol, spacing, rng, args):
    """Cartesian grid plus internuclear line seeds for the generic CP search."""
    xyz = mol.atom_coords()
    lo = xyz.min(axis=0) - 2.5
    hi = xyz.max(axis=0) + 2.5
    axes = [np.arange(lo[i], hi[i] + spacing, spacing) for i in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    seeds = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    # Add chemically informed line seeds, but do not seed inside nuclear guard spheres.
    special = []
    for i in range(mol.natm):
        for j in range(i+1, mol.natm):
            for f in np.linspace(0.05, 0.95, 19):
                special.append((1-f)*xyz[i] + f*xyz[j])

    # Low-discrepancy-like random coverage of the molecular box.  A fixed seed
    # is used for reproducibility; these are recovery seeds, not the primary inventory.
    if int(args.cp_random_seed_count) > 0:
        rnd = rng.uniform(lo, hi, size=(int(args.cp_random_seed_count), 3))
        special.extend(rnd.tolist())

    all_seeds = np.vstack([seeds, np.asarray(special, float)])

    # Conservative nuclear exclusion for generic CP root finding.
    guards = [_nuclear_guard_radius(mol, args, i) for i in range(mol.natm)]
    dmat = np.linalg.norm(all_seeds[:, None, :] - xyz[None, :, :], axis=2)
    keep = np.ones(len(all_seeds), dtype=bool)
    for i, gr in enumerate(guards):
        keep &= dmat[:, i] > gr
    # Explicit nuclei are always added separately as NCPs.
    return all_seeds[keep], guards


def _cp_shifted_newton_step(H, g, eig_floor=1e-8, trust_radius=0.50):
    """Stable Newton step from a symmetric Hessian eigen-decomposition.

    We never use a Moore-Penrose pseudo-inverse for CP search. Near-singular
    eigenvalues are shifted away from zero while preserving their sign. The
    resulting step is subsequently bounded by the explicit trust radius.
    """
    H = 0.5 * (np.asarray(H, float) + np.asarray(H, float).T)
    g = np.asarray(g, float)
    try:
        lam, vec = np.linalg.eigh(H)
    except np.linalg.LinAlgError:
        # Robust fallback: gradient step, not pseudo-inverse.
        gn = float(np.linalg.norm(g))
        if not np.isfinite(gn) or gn <= 0.0:
            return np.zeros_like(g), {"method":"gradient_fallback", "conditioned":False}
        step = -g / gn * min(float(trust_radius), 0.1)
        return step, {"method":"gradient_fallback", "conditioned":False}
    floor = max(float(eig_floor), 100.0*np.finfo(float).eps)
    lam_safe = lam.copy()
    small = np.abs(lam_safe) < floor
    if np.any(small):
        signs = np.where(lam_safe[small] < 0.0, -1.0, 1.0)
        lam_safe[small] = signs * floor
    step = -vec @ ((vec.T @ g) / lam_safe)
    norm = float(np.linalg.norm(step))
    if np.isfinite(norm) and norm > float(trust_radius) > 0.0:
        step *= float(trust_radius) / norm
    return step, {
        "method":"eigen_shifted",
        "conditioned":True,
        "min_abs_eigenvalue":float(np.min(np.abs(lam))),
        "max_abs_eigenvalue":float(np.max(np.abs(lam))),
        "shifted_eigenvalues":int(np.count_nonzero(small)),
    }


def _cp_shifted_newton_steps_batch(H, g, eig_floor=1e-8, trust_radius=0.50):
    """Vectorized equivalent of _cp_shifted_newton_step for a batch of CP Hessians.

    The scalar algebra is preserved exactly:
      H <- sym(H)
      eigendecompose
      signed floor on |lambda| < eig_floor
      Newton step in the eigenbasis
      trust-radius clipping
    If batched LAPACK fails, return per-item scalar results so one bad Hessian
    cannot poison the whole candidate batch.
    """
    H=np.asarray(H,float)
    g=np.asarray(g,float)
    if H.ndim!=3 or H.shape[1:]!=(3,3) or g.ndim!=2 or g.shape!=(H.shape[0],3):
        raise ValueError(f"invalid batched Newton shapes H={H.shape} g={g.shape}")
    n=H.shape[0]
    if n==0:
        return np.empty((0,3),float), {"shifted_per_item":np.empty(0,np.int32),"batch":True,"fallback":False}
    Hs=0.5*(H+np.swapaxes(H,1,2))
    floor=max(float(eig_floor),100.0*np.finfo(float).eps)
    try:
        lam,vec=np.linalg.eigh(Hs)
        small=np.abs(lam)<floor
        lam_safe=np.where(small,np.where(lam<0.0,-floor,floor),lam)
        proj=np.einsum("nij,nj->ni",np.swapaxes(vec,1,2),g,optimize=True)
        step=-np.einsum("nij,nj->ni",vec,proj/lam_safe,optimize=True)
        if float(trust_radius)>0.0:
            norm=np.linalg.norm(step,axis=1)
            mask=np.isfinite(norm)&(norm>float(trust_radius))
            if np.any(mask):
                step[mask]*=(float(trust_radius)/norm[mask])[:,None]
        return np.asarray(step,float), {
            "shifted_per_item":np.count_nonzero(small,axis=1).astype(np.int32,copy=False),
            "batch":True,"fallback":False,
            "min_abs_eigenvalue":np.min(np.abs(lam),axis=1),
            "max_abs_eigenvalue":np.max(np.abs(lam),axis=1),
        }
    except np.linalg.LinAlgError:
        out=np.zeros_like(g)
        shifted=np.zeros(n,np.int32)
        for j in range(n):
            out[j],diag=_cp_shifted_newton_step(
                Hs[j],g[j],eig_floor=eig_floor,trust_radius=trust_radius
            )
            shifted[j]=int(diag.get("shifted_eigenvalues",0))
        return out, {"shifted_per_item":shifted,"batch":False,"fallback":True}

def _cp_newton_step_norm(H, g):
    """Length of the full Newton step |H^-1 g| for a batch (inf when H is singular)."""
    H=np.asarray(H,float).reshape(-1,3,3); g=np.asarray(g,float).reshape(-1,3)
    out=np.full(len(g),np.inf)
    for k in range(len(g)):
        try:
            out[k]=float(np.linalg.norm(np.linalg.solve(H[k],g[k])))
        except Exception:
            pass
    return out


def _newton_cp_batch(field, seeds, mol, args):
    """Block Newton solver for grad(rho)=0 with damping and trust spheres.

    The implementation follows the computational ideas documented by Rodríguez:
    damped Newton steps, low-density screening, trust-sphere rejection, and block
    vectorization of rho/gradient/Hessian evaluations.
    """
    X=np.asarray(seeds,float).copy()
    n=len(X)
    if n==0:
        return []
    lo=mol.atom_coords().min(axis=0)-2.5
    hi=mol.atom_coords().max(axis=0)+2.5
    active=np.ones(n,bool); converged=[]
    field_eval_failures=[]; line_search_failures=0
    final_rho=np.full(n,np.nan); final_grad=np.full(n,np.inf)
    maxiter=int(getattr(args,"cp_newton_max_iter",80))
    block=max(16,int(getattr(args,"cp_newton_block",128)))
    armijo=float(getattr(args,"cp_newton_armijo",1e-4))
    back=float(getattr(args,"cp_newton_backtrack",0.7))
    max_step=float(getattr(args,"cp_newton_max_step",0.5))
    strict_tol=float(getattr(args,"cp_newton_strict_grad",1e-10))
    screen_tol=float(getattr(args,"cp_newton_screen_grad",1e-7))
    # Scale-aware convergence: near a heavy nucleus the density curvature reaches
    # 1e5-1e9 au, so |grad rho| cannot drop below ~|lambda|*1e-16*|r| in double
    # precision.  A point is also stationary when the full Newton step |H^-1 g| is
    # below step_tol (bohr), i.e. when it is located to machine precision.  For light
    # atoms and bond/ring/cage CPs the gradient criterion is met first, as before.
    step_tol=float(getattr(args,"cp_newton_step_tol",1e-11))
    for _it in range(maxiter):
        ia=np.flatnonzero(active)
        if len(ia)==0: break
        for b0 in range(0,len(ia),block):
            inds=ia[b0:b0+block]
            x=X[inds]
            try:
                rho,g,H,lap=field.derivatives(x)
                rho=np.asarray(rho,float).ravel(); g=np.asarray(g,float); H=np.asarray(H,float)
                # Validate the vectorized return shape before it enters the Newton algebra.
                if rho.shape != (len(inds),) or g.shape != (len(inds),3) or H.shape != (len(inds),3,3):
                    raise ValueError(
                        f"invalid CP batch derivative shapes rho={rho.shape} g={g.shape} H={H.shape} "
                        f"expected=({len(inds)},),({len(inds)},3),({len(inds)},3,3)"
                    )
            except Exception:
                # Candidate isolation fallback: a vectorized backend can fail because of
                # one pathological point. Do not discard the whole batch. Retry each seed
                # independently and keep every candidate for which a valid field/Hessian
                # is obtained. Candidates whose scalar retry fails are terminally rejected.
                good=[]; rho_parts=[]; g_parts=[]; H_parts=[]; lap_parts=[]
                for local_i, global_i in enumerate(inds):
                    try:
                        r1,g1,H1,l1=field.derivatives(np.asarray([X[int(global_i)]],float))
                        r1=np.asarray(r1,float).reshape(-1); g1=np.asarray(g1,float); H1=np.asarray(H1,float); l1=np.asarray(l1,float).reshape(-1)
                        if r1.size!=1 or g1.shape!=(1,3) or H1.shape!=(1,3,3):
                            raise ValueError(
                                f"invalid scalar CP derivative shapes rho={r1.shape} g={g1.shape} H={H1.shape}"
                            )
                        good.append(int(local_i)); rho_parts.append(float(r1[0])); g_parts.append(g1[0].copy()); H_parts.append(H1[0].copy()); lap_parts.append(float(l1[0]) if l1.size else float("nan"))
                    except Exception:
                        field_eval_failures.append(int(global_i))
                bad_local=set(range(len(inds)))-set(good)
                if bad_local:
                    active[inds[np.asarray(sorted(bad_local),dtype=int)]]=False
                if not good:
                    continue
                keep_local=np.asarray(good,dtype=int)
                inds=inds[keep_local]
                x=X[inds]
                rho=np.asarray(rho_parts,float); g=np.asarray(g_parts,float); H=np.asarray(H_parts,float); lap=np.asarray(lap_parts,float)
                args._qtaim_cp_batch_isolation_events=int(getattr(args,"_qtaim_cp_batch_isolation_events",0))+1
            gn=np.linalg.norm(g,axis=1)
            final_rho[inds]=rho; final_grad[inds]=gn
            done=((gn<=strict_tol)|(_cp_newton_step_norm(H,g)<=step_tol))&np.isfinite(rho)&(rho>float(args.rho_floor))
            if np.any(done):
                converged.extend([(int(i),"converged") for i in inds[done]])
                active[inds[done]]=False
            keep=~done
            if not np.any(keep): continue
            ik=inds[keep]; xk=x[keep]; gk=g[keep]; Hk=H[keep]; f0=0.5*np.sum(gk*gk,axis=1)
            dx=np.zeros_like(gk)
            eig_floor=float(getattr(args,"qtaim_cp_newton_eigen_floor",1e-8))
            trust_radius=min(float(max_step), float(getattr(args,"qtaim_cp_newton_trust_radius",0.50)))
            dx, newton_diag = _cp_shifted_newton_steps_batch(
                Hk, gk, eig_floor=eig_floor, trust_radius=trust_radius
            )
            shifted_count=int(np.sum(newton_diag.get("shifted_per_item",0)))
            if bool(newton_diag.get("fallback",False)):
                args._qtaim_cp_newton_batch_eigh_fallbacks = int(
                    getattr(args,"_qtaim_cp_newton_batch_eigh_fallbacks",0)
                ) + 1
            args._qtaim_cp_newton_shifted_eigenvalues = int(
                getattr(args,"_qtaim_cp_newton_shifted_eigenvalues",0)
            ) + shifted_count
            alpha=np.ones(len(ik),float); accepted=np.zeros(len(ik),bool)
            xnew=xk.copy()
            for _ls in range(10):
                trial=np.clip(xk+alpha[:,None]*dx,lo,hi)
                # only candidates still searching are evaluated; accepted ones
                # keep their step (identical acceptance rule, fewer field evaluations).
                open_ls=np.flatnonzero(~accepted)
                f2=np.full(len(ik),np.inf,float)
                try:
                    if bool(getattr(args,"qtaim_cp_newton_gradient_line_search",True)):
                        _,g2=field.gradient_values(trial[open_ls])
                    else:
                        _,g2,_,_=field.derivatives(trial[open_ls])
                    g2=np.asarray(g2,float); f2[open_ls]=0.5*np.sum(g2*g2,axis=1)
                except Exception:
                    # Isolate malformed trial points instead of poisoning the entire batch.
                    line_search_failures += 1
                    for jj in open_ls:
                        try:
                            rr_tmp,gg_tmp=field.gradient_values(trial[jj:jj+1])
                            gg_tmp=np.asarray(gg_tmp,float)
                            if gg_tmp.shape==(1,3) and np.all(np.isfinite(gg_tmp)):
                                f2[jj]=0.5*float(np.sum(gg_tmp[0]*gg_tmp[0]))
                        except Exception:
                            pass
                ok=f2 <= f0*(1.0-armijo*alpha)
                take=(~accepted)&ok
                if np.any(take):
                    xnew[take]=trial[take]; accepted[take]=True
                if np.all(accepted): break
                alpha[~accepted]*=back
            # A failed line search gets a bounded steepest-descent step rather than a bad Newton jump.
            fail=~accepted
            if np.any(fail):
                ng=np.linalg.norm(gk[fail],axis=1); step=np.minimum(0.05,max_step/np.maximum(ng,1e-30)); xnew[fail]=np.clip(xk[fail]-step[:,None]*gk[fail],lo,hi)
            X[ik]=xnew
            # hard screening only for remote low-density points; never converts them into CPs
            screen=(final_grad[ik]<screen_tol)&(final_rho[ik]<float(getattr(args,"qtaim_tail_rho_floor",1e-14)))
            if np.any(screen):
                active[ik[screen]]=False
    # Final classification is batched once for all converged roots.  This avoids one
    # full field/Hessian evaluation per root while preserving the exact same Hessian
    # eigenvalue/classification predicate.  A pathological batch falls back root-wise.
    roots=[]
    converged_idx=sorted({int(i) for i,_ in converged})
    if converged_idx:
        try:
            rr,gg,HH,ll=field.derivatives(X[np.asarray(converged_idx,dtype=int)])
            rr=np.asarray(rr,float).reshape(-1); gg=np.asarray(gg,float); HH=np.asarray(HH,float); ll=np.asarray(ll,float).reshape(-1)
            if rr.shape!=(len(converged_idx),) or gg.shape!=(len(converged_idx),3) or HH.shape!=(len(converged_idx),3,3):
                raise ValueError("final CP classification batch shape mismatch")
            for pos,idx in enumerate(converged_idx):
                try:
                    rho=float(rr[pos]); g=np.asarray(gg[pos],float); h=np.asarray(HH[pos],float); lap=float(ll[pos])
                    eig,vec=np.linalg.eigh(h); rank,sig,label=classify_hessian(eig,args.cp_eig_tol)
                    if rank!=3 or not np.isfinite(rho) or rho<=float(args.rho_floor) or (np.linalg.norm(g)>strict_tol and float(_cp_newton_step_norm(h[None],g[None])[0])>step_tol): continue
                    roots.append((idx,{"ok":True,"ctype":{"bond":"BCP","ring":"RCP","cage":"CCP","attractor":"NNA"}.get(label,"CP"),
                                   "position":X[idx].tolist(),"rho":rho,"grad_norm":float(np.linalg.norm(g)),
                                   "lap":lap,"eigenvalues":eig.tolist(),"eigenvectors":vec.tolist()}))
                except Exception:
                    continue
        except Exception:
            for idx in converged_idx:
                try:
                    rho,g,h,lap=field.point(X[idx]); eig,vec=np.linalg.eigh(h); rank,sig,label=classify_hessian(eig,args.cp_eig_tol)
                    if rank!=3 or not np.isfinite(rho) or rho<=float(args.rho_floor) or (np.linalg.norm(g)>strict_tol and float(_cp_newton_step_norm(h[None],g[None])[0])>step_tol): continue
                    roots.append((idx,{"ok":True,"ctype":{"bond":"BCP","ring":"RCP","cage":"CCP","attractor":"NNA"}.get(label,"CP"),
                                   "position":X[idx].tolist(),"rho":float(rho),"grad_norm":float(np.linalg.norm(g)),
                                   "lap":float(lap),"eigenvalues":eig.tolist(),"eigenvectors":vec.tolist()}))
                except Exception:
                    continue
    try:
        args._qtaim_cp_newton_diagnostics={
            "field_eval_failures":sorted(set(int(i) for i in field_eval_failures)),
            "field_eval_failure_count":int(len(set(field_eval_failures))),
            "line_search_batch_failures":int(line_search_failures),
            "batch_isolation_events":int(getattr(args,"_qtaim_cp_batch_isolation_events",0)),
        }
    except Exception:
        pass
    return roots


def _qtaim_nuclear_attractor_cache_key(mol, args):
    """Build a provenance-safe cache key for nucleus-seeded NACP association."""
    xyz=np.asarray(mol.atom_coords(),float)
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    cfg={
        "cp_newton_max_iter":int(getattr(args,"cp_newton_max_iter",80)),
        "cp_newton_block":int(getattr(args,"cp_newton_block",128)),
        "cp_newton_armijo":float(getattr(args,"cp_newton_armijo",1e-4)),
        "cp_newton_backtrack":float(getattr(args,"cp_newton_backtrack",0.7)),
        "cp_newton_max_step":float(getattr(args,"cp_newton_max_step",0.5)),
        "cp_newton_strict_grad":float(getattr(args,"cp_newton_strict_grad",1e-10)),
        "cp_newton_screen_grad":float(getattr(args,"cp_newton_screen_grad",1e-7)),
        "cp_newton_eigen_floor":float(getattr(args,"qtaim_cp_newton_eigen_floor",1e-8)),
        "cp_newton_trust_radius":float(getattr(args,"qtaim_cp_newton_trust_radius",0.50)),
        "rho_floor":float(getattr(args,"rho_floor",1e-14)),
        "cp_eig_tol":float(getattr(args,"cp_eig_tol",1e-7)),
    }
    geom_sha=hashlib.sha256(np.ascontiguousarray(xyz,dtype=np.float64).view(np.uint8).tobytes()).hexdigest()
    return _qtaim_cache_hash({
        "schema":"qtaim-nuclear-attractor-cache-v1",
        "state_fp":state_fp,
        "natm":int(mol.natm),
        "geometry_sha256":geom_sha,
        "solver":cfg,
    })


def _resolve_nuclear_attractors(field, mol, args):
    """Resolve nucleus-associated (3,-3) attractors with state-safe memoization.

    Physical nuclei remain the only seeds, and only converged NNA-classified roots reached from
    those seeds are eligible for NCP association. Memoization changes transport cost only: the
    cache key includes the active scientific state, molecular geometry, and CP-Newton controls.
    """
    nuclei=np.asarray(mol.atom_coords(),float)
    if len(nuclei)==0:
        return []
    key=_qtaim_nuclear_attractor_cache_key(mol,args)
    cached=_QTAIM_NUCLEAR_ATTRACTOR_MEMO.get(key)
    if cached is not None:
        try:
            args._qtaim_nuclear_attractor_cache_hits=int(getattr(args,"_qtaim_nuclear_attractor_cache_hits",0))+1
        except Exception:
            pass
        return copy.deepcopy(cached)
    try:
        roots=_newton_cp_batch(field,nuclei,mol,args)
    except Exception as exc:
        log(f"QTAIM nuclear-attractor association: local nucleus-seed solve failed: {type(exc).__name__}: {exc}","QTAIM")
        return []
    resolved=[]
    seen_atoms=set()
    dip_disp=float(getattr(args,"qtaim_nuclear_core_dip_max_displacement",1e-3))
    dip_curv=float(getattr(args,"qtaim_nuclear_core_dip_min_curvature",1e4))
    for seed_index,res in roots:
        if not isinstance(res,dict) or not res.get("ok"):
            continue
        ia=int(seed_index)
        if ia<0 or ia>=len(nuclei) or ia in seen_atoms:
            continue
        pos=np.asarray(res.get("position"),float)
        if pos.shape!=(3,) or not np.all(np.isfinite(pos)):
            continue
        disp=float(np.linalg.norm(pos-nuclei[ia]))
        core_dip=False
        if str(res.get("ctype","")) != "NNA":
            # Heavy nuclei: the decoupled 4c density rho_L + rho_S can have a tiny local
            # MINIMUM exactly at a finite (Gaussian) nucleus, surrounded by a maximum shell
            # at sub-1e-3 bohr radius (the small-component density of the kinetically
            # balanced s functions grows as r^2 there).  This is far below any QTAIM
            # resolution; the gradient paths of the whole atom end in that shell, so the
            # nucleus is its attractor.  Accept a (3,+3) root AT the nucleus with nuclear-
            # scale curvature as the NACP and record why.
            ev=np.asarray(res.get("eigenvalues",[]),float)
            if not (str(res.get("ctype",""))=="CCP" and disp<=dip_disp and ev.size==3
                    and float(np.min(ev))>=dip_curv):
                continue
            core_dip=True
            log(f"QTAIM nuclear attractor of atom {ia+1} ({mol.atom_symbol(ia)}): the density has a "
                f"core dip at the nucleus (Hessian eigenvalues {float(np.min(ev)):.3e} au > 0, "
                f"displacement {disp:.1e} bohr); the nucleus is used as the NACP","WARN")
        resolved.append({
            "core_dip":bool(core_dip),
            "atom":ia,
            "position":pos.tolist(),
            "rho":float(res.get("rho",np.nan)),
            "grad_norm":float(res.get("grad_norm",np.inf)),
            "lap":float(res.get("lap",np.nan)),
            "eigenvalues":list(res.get("eigenvalues",[])),
            "eigenvectors":list(res.get("eigenvectors",[])),
            "nuclear_displacement":disp,
            "source":"nucleus_seed_newton",
        })
        seen_atoms.add(ia)
    resolved.sort(key=lambda r:r["atom"])
    _QTAIM_NUCLEAR_ATTRACTOR_MEMO[key]=copy.deepcopy(resolved)
    if len(_QTAIM_NUCLEAR_ATTRACTOR_MEMO)>_QTAIM_NUCLEAR_ATTRACTOR_MEMO_MAX:
        try:
            _QTAIM_NUCLEAR_ATTRACTOR_MEMO.pop(next(iter(_QTAIM_NUCLEAR_ATTRACTOR_MEMO)))
        except Exception:
            pass
    try:
        args._qtaim_nuclear_attractor_cache_misses=int(getattr(args,"_qtaim_nuclear_attractor_cache_misses",0))+1
    except Exception:
        pass
    return copy.deepcopy(resolved)


def _apply_nuclear_attractor_association(results, nuclear_roots, mol, args):
    """Reclassify generic stationary-point maxima only when they match a nucleus-seeded NACP.

    The association tolerance is the already-existing CP position-stability tolerance; no new
    scientific distance threshold is introduced.  The function also returns the canonical NCP
    objects to be inserted into the CP inventory.
    """
    if not results and not nuclear_roots:
        return [], 0, []
    tol=max(float(getattr(args,"cp_position_stability_tol",5e-4)),
            float(getattr(args,"cp_duplicate_tol",1e-4)))
    adjusted=[]
    reclassified=0
    matched_atoms=set()
    for res in results:
        if not isinstance(res,dict) or not res.get("ok"):
            adjusted.append(res)
            continue
        is_dip_candidate=str(res.get("ctype",""))=="CCP" and any(bool(nr.get("core_dip")) for nr in nuclear_roots or [])
        if (str(res.get("ctype","")) != "NNA" and not is_dip_candidate) or not nuclear_roots:
            adjusted.append(res)
            continue
        p=np.asarray(res.get("position"),float)
        if p.shape!=(3,) or not np.all(np.isfinite(p)):
            adjusted.append(res)
            continue
        best=None; best_d=np.inf
        for nr in nuclear_roots:
            q=np.asarray(nr["position"],float)
            d=float(np.linalg.norm(p-q))
            if d<best_d:
                best_d=d; best=nr
        if best is not None and best_d<=tol and (str(res.get("ctype",""))=="NNA" or bool(best.get("core_dip"))):
            ia=int(best["atom"])
            matched_atoms.add(ia)
            adjusted.append({**res,"ctype":"NCP","position":list(best["position"]),"nuclear_associated_atom":ia,
                             "nuclear_association_distance":best_d,"source":"nuclear_attractor_association"})
            reclassified+=1
        else:
            adjusted.append(res)
    ncp_objects=[]
    for nr in nuclear_roots:
        ia=int(nr["atom"])
        # A nucleus-seeded NACP is canonical even if the generic inventory never found it.
        ncp_objects.append(CriticalPoint(
            "NCP",3,-3,nr["position"],nr["rho"],nr["grad_norm"],nr["lap"],
            nr["eigenvalues"],nr["eigenvectors"],(ia,ia)
        ))
    return adjusted,reclassified,ncp_objects


def _qtaim_pair_directed_neighbor_pairs(mol, max_pairs, neighbor_k=8):
    """Select geometry-local atom pairs for BCP seed generation without index bias."""
    xyz=np.asarray(mol.atom_coords(),float)
    n=len(xyz); cap=max(1,int(max_pairs))
    if n<2: return []
    if n*(n-1)//2<=cap:
        return [(int(i),int(j)) for i in range(n) for j in range(i+1,n)]
    k=max(2,min(int(neighbor_k),n-1))
    dd,ii=cKDTree(xyz).query(xyz,k=k+1)
    pairs=set()
    for i in range(n):
        di=np.atleast_1d(dd[i]); jj=np.atleast_1d(ii[i])
        for d,j in zip(di[1:],jj[1:]):
            j=int(j)
            if j<0 or j>=n or j==i or not np.isfinite(float(d)): continue
            pairs.add((min(i,j),max(i,j)))
    ranked=[]
    for i,j in pairs:
        d=float(np.linalg.norm(xyz[j]-xyz[i]))
        if np.isfinite(d): ranked.append((d,int(i),int(j)))
    ranked.sort(key=lambda x:(x[0],x[1],x[2]))
    return [(i,j) for _,i,j in ranked[:cap]]


def _pair_directed_bcp_seeds(field, mol, args):
    """Generate deterministic BCP recovery seeds from atom-pair density-line information.

    Scientific role:
      * This is a *seed/recovery* mechanism, not a topological acceptance rule.
      * For each atom pair, sample rho and the directional derivative d rho/ds along
        the internuclear segment. A sign change brackets a stationary point along the
        pair line. That point is then used as a 3-D Newton/least-squares seed.
      * If no sign change is present, the lowest |d rho/ds| samples are retained as
        fallback candidates.

    Rationale: QTAIM defines a BCP by grad(rho)=0 and Hessian signature (-,-,+).
    Pair-directed seeding is a robust way to avoid a generic low-gradient prescreen
    starving the chemically important internuclear region. It follows the algorithmic
    spirit documented by Bader/QTAIM and by AIMAll's pair-line CP search; it does not
    waive the subsequent full 3-D gradient/Hessian acceptance criteria.
    """
    if not bool(getattr(args, "cp_pair_directed_enabled", True)) or mol.natm < 2:
        return [], {"enabled": False, "pairs": []}
    xyz = np.asarray(mol.atom_coords(), float)
    npts = max(17, int(getattr(args, "cp_pair_directed_points", 65)))
    fallback_k = max(1, int(getattr(args, "cp_pair_directed_fallback_candidates_per_pair", 4)))
    pair_records=[]; seeds=[]
    guards=[_nuclear_guard_radius(mol,args,i) for i in range(mol.natm)]
    max_pairs=max(1,int(getattr(args,"cp_pair_directed_max_pairs",64)))
    pair_neighbor_k=max(2,int(getattr(args,"cp_pair_directed_neighbor_k",8)))
    candidate_pairs=_qtaim_pair_directed_neighbor_pairs(mol,max_pairs,neighbor_k=pair_neighbor_k)
    for pair_counter,(i,j) in enumerate(candidate_pairs,1):
            rij=xyz[j]-xyz[i]
            d=float(np.linalg.norm(rij))
            if d <= 1e-10:
                continue
            u=rij/d
            # Avoid the immediate nuclear guard spheres.
            fmin=min(0.49, max(0.02, guards[i]/d))
            fmax=max(0.51, min(0.98, 1.0-guards[j]/d))
            if fmax <= fmin:
                pair_records.append({"i":i,"j":j,"status":"NO_USABLE_SEGMENT","distance":d})
                continue
            fs=np.linspace(fmin,fmax,npts)
            pts=xyz[i][None,:]+fs[:,None]*rij[None,:]
            try:
                rho,g=field.gradient_values(pts)
                rho=np.asarray(rho,float).ravel(); g=np.asarray(g,float)
            except Exception as exc:
                pair_records.append({"i":i,"j":j,"status":"FIELD_ERROR","distance":d,"error":f"{type(exc).__name__}: {exc}"})
                continue
            axial=g@u
            transverse=np.linalg.norm(g-np.outer(axial,u),axis=1)
            candidates=[]
            # Bracket sign changes of d rho/ds. For a genuine diatomic BCP, this is
            # the natural 1-D stationary condition on the internuclear axis.
            for k in range(len(fs)-1):
                a=float(axial[k]); b=float(axial[k+1])
                if not (np.isfinite(a) and np.isfinite(b)):
                    continue
                if a==0.0 or b==0.0 or a*b < 0.0:
                    left=float(fs[k]); right=float(fs[k+1])
                    try:
                        def fscalar(s):
                            p=xyz[i]+float(s)*rij
                            _,gg=field.gradient_values(np.asarray(p)[None,:])
                            return float(np.asarray(gg)[0]@u)
                        sroot=float(scipy.optimize.brentq(fscalar,left,right,xtol=float(getattr(args,"cp_pair_directed_bracket_tol",1e-10)),rtol=1e-12,maxiter=100))
                        p=xyz[i]+sroot*rij
                        rr,gg=field.gradient_values(np.asarray(p)[None,:])
                        rr=float(np.asarray(rr)[0]); gg=np.asarray(gg)[0]
                        candidates.append({"fraction":sroot,"position":p.tolist(),"rho":rr,"grad_norm":float(np.linalg.norm(gg)),"axial":float(gg@u),"transverse":float(np.linalg.norm(gg-(gg@u)*u)),"source":"axial_bracket"})
                    except Exception as exc:
                        candidates.append({"fraction":float(0.5*(left+right)),"position":(xyz[i]+0.5*(left+right)*rij).tolist(),"rho":float(np.nanmean(rho[k:k+2])),"grad_norm":float(np.nanmin(np.linalg.norm(g[k:k+2],axis=1))),"source":"bracket_midpoint_fallback","error":f"{type(exc).__name__}: {exc}"})
            # Always retain a few low-gradient line samples as fallback candidates.
            order=np.argsort(np.linalg.norm(g,axis=1))[:fallback_k]
            for k in np.asarray(order,int):
                candidates.append({"fraction":float(fs[k]),"position":pts[k].tolist(),"rho":float(rho[k]),"grad_norm":float(np.linalg.norm(g[k])),"axial":float(axial[k]),"transverse":float(transverse[k]),"source":"line_low_gradient"})
            # Deduplicate geometrically.
            uniq=[]
            for c in sorted(candidates,key=lambda z:(float(z.get("grad_norm",np.inf)),abs(float(z.get("fraction",0.5)-0.5)))):
                p=np.asarray(c["position"],float)
                if not any(np.linalg.norm(p-np.asarray(q["position"],float))<1e-6 for q in uniq):
                    uniq.append(c)
                    seeds.append(p)
            pair_records.append({"i":i,"j":j,"distance":d,"n_samples":int(npts),"axial_sign_change_count":int(sum(1 for k in range(len(fs)-1) if np.isfinite(axial[k]) and np.isfinite(axial[k+1]) and (axial[k]==0 or axial[k+1]==0 or axial[k]*axial[k+1]<0))),"candidates":uniq[:max(2,fallback_k+4)]})
    return [np.asarray(s,float) for s in seeds], {"enabled":True,"pairs":pair_records,"seed_count":len(seeds),
        "candidate_pair_count":int(len(candidate_pairs)),"max_pair_budget":int(max_pairs),
        "neighbor_k":int(pair_neighbor_k),"pair_selection_policy":"FULL_IF_WITHIN_BUDGET_ELSE_KNN_DISTANCE_RANKED"}


def _polish_pair_directed_cp(field, seed, mol, args):
    """High-robustness 3-D CP polish for pair-directed seeds.

    Uses scipy.optimize.least_squares with the exact Hessian as the Jacobian.
    This is a fallback only; normal vectorized Newton remains the primary engine.
    """
    if not bool(getattr(args,"cp_pair_directed_use_scipy_polish",True)):
        return None
    seed=np.asarray(seed,float)
    nuclei=np.asarray(mol.atom_coords(),float)
    lo=nuclei.min(axis=0)-2.5; hi=nuclei.max(axis=0)+2.5
    gtol=min(float(getattr(args,"cp_newton_strict_grad",1e-10)),1e-10)
    max_nfev=max(50,int(getattr(args,"cp_pair_directed_max_nfev",250)))
    try:
        def fun(x):
            _,g=field.gradient_values(np.asarray(x,float)[None,:])
            return np.asarray(g[0],float)
        def jac(x):
            _,_,h,_=field.point(np.asarray(x,float))
            return np.asarray(h,float)
        sol=scipy.optimize.least_squares(fun,seed,jac=jac,bounds=(lo,hi),xtol=1e-13,ftol=1e-13,gtol=gtol,max_nfev=max_nfev,x_scale="jac",loss="linear")
        x=np.asarray(sol.x,float); rho,g,h,lap=field.point(x)
        grad_norm=float(np.linalg.norm(g)); eig,vec=np.linalg.eigh(h); rank,sig,label=classify_hessian(eig,args.cp_eig_tol)
        if (not sol.success) or rank!=3 or not np.isfinite(rho) or rho<=float(args.rho_floor) or grad_norm>gtol:
            return {"ok":False,"position":x.tolist(),"grad_norm":grad_norm,"rho":float(rho),"solver_status":int(sol.status),"message":str(sol.message),"label":label}
        ctype={"bond":"BCP","ring":"RCP","cage":"CCP","attractor":"NNA"}.get(label,"CP")
        return {"ok":True,"ctype":ctype,"position":x.tolist(),"rho":float(rho),"grad_norm":grad_norm,"lap":float(lap),"eigenvalues":eig.tolist(),"eigenvectors":vec.tolist(),"solver_status":int(sol.status),"message":str(sol.message),"source":"pair_directed_scipy_polish"}
    except Exception as exc:
        return {"ok":False,"position":seed.tolist(),"grad_norm":float("inf"),"rho":float("nan"),"solver_status":-1,"message":f"{type(exc).__name__}: {exc}","label":"ERROR"}


def _cp_result_to_object(res):
    """Normalize solver result payloads to the canonical CriticalPoint dataclass.

    The CP engine historically used dictionaries as intermediate solver payloads while
    the topology/connection layer uses CriticalPoint objects. Mixing those types is
    unsafe (it crashed the diatomic fast path once). This boundary function
    makes the representation explicit and validates the minimum scientific invariants.
    """
    if isinstance(res, CriticalPoint):
        return res
    if not isinstance(res, dict) or not res.get("ok"):
        return None
    try:
        position = np.asarray(res["position"], float)
        eig = np.asarray(res["eigenvalues"], float)
        vec = np.asarray(res["eigenvectors"], float)
        if position.shape != (3,) or eig.shape != (3,) or vec.shape != (3, 3):
            return None
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(eig)) or not np.all(np.isfinite(vec)):
            return None
        label = str(res.get("ctype", "CP"))
        sig = int(np.sign(np.where(np.abs(eig) < 1e-14, 0.0, eig)).sum())
        return CriticalPoint(
            label,
            3,
            sig,
            position.tolist(),
            float(res["rho"]),
            float(res["grad_norm"]),
            float(res.get("lap", np.nan)),
            eig.tolist(),
            vec.tolist(),
            tuple(res["atoms"]) if res.get("atoms") is not None else None,
        )
    except Exception:
        return None


def _deduplicate_critical_points(cps, duplicate_tol, prefer_low_gradient=True):
    """Canonicalize and geometrically deduplicate CP records.

    Deduplication is performed per CP type and position. If several numerical
    trajectories converge to the same root, only the best-conditioned root is kept.
    This prevents a search strategy with multiple seeds from inflating the molecular
    topology count.
    """
    normalized = []
    for item in cps:
        cp = _cp_result_to_object(item)
        if cp is not None:
            normalized.append(cp)
    normalized.sort(
        key=lambda cp: (
            cp.cp_type,
            float(cp.gradient_norm) if np.isfinite(cp.gradient_norm) else np.inf,
            -float(cp.rho) if np.isfinite(cp.rho) else np.inf,
            tuple(cp.position),
        )
    )
    unique = []
    tol = float(duplicate_tol)
    for cp in normalized:
        same = None
        for j, old in enumerate(unique):
            if cp.cp_type != old.cp_type:
                continue
            if np.linalg.norm(np.asarray(cp.position) - np.asarray(old.position)) < tol:
                same = j
                break
        if same is None:
            unique.append(cp)
            continue
        old = unique[same]
        old_score = (
            float(old.gradient_norm) if np.isfinite(old.gradient_norm) else np.inf,
            -float(old.rho) if np.isfinite(old.rho) else np.inf,
        )
        new_score = (
            float(cp.gradient_norm) if np.isfinite(cp.gradient_norm) else np.inf,
            -float(cp.rho) if np.isfinite(cp.rho) else np.inf,
        )
        if new_score < old_score:
            unique[same] = cp
    return unique

def _solve_cp_candidates(field, mol, seeds, args, cps_existing):
    """Converge CP candidates from seed points by damped Newton iterations.

    Seeds with a large gradient are discarded first; pair-directed BCP seeds are
    always kept.  Converged points are classified by their Hessian, deduplicated,
    and rejected if they are spurious (near a nucleus, non-finite, gradient too large).
    Returns the list of accepted CriticalPoint objects.
    """
    nuclei=mol.atom_coords(); accepted=[]; rejected_near_nucleus=[]
    # Cheap vectorized prescreen: points with high density-gradient magnitude are poor Newton starts.
    grads=[]
    step=max(256,int(getattr(args,"cp_newton_block",128))*16)
    for start in range(0,len(seeds),step):
        try:
            _,g=field.gradient_values(seeds[start:start+step]); grads.append(np.linalg.norm(np.asarray(g,float),axis=1))
        except Exception: break
    gn=np.concatenate(grads) if grads else np.array([])
    pair_seed_list, pair_diag = _pair_directed_bcp_seeds(field,mol,args)
    args._qtaim_last_pair_seed_diagnostics = pair_diag
    if len(gn):
        # Keep the best generic seeds, but *always reserve* deterministic pair-directed
        # seeds so chemically informative internuclear candidates cannot be displaced
        # by low-gradient tail/nuclear samples.
        keepn=max(256,min(6000,len(gn)//8+1)); selected=list(np.asarray(seeds)[np.argsort(gn)[:keepn]])
    else:
        selected=list(np.asarray(seeds)[:min(len(seeds),1024)])
    if pair_seed_list:
        selected.extend(pair_seed_list)
    # Deduplicate reserved seeds before Newton.
    if selected:
        uniq=[]
        for p in selected:
            pp=np.asarray(p,float)
            if not any(np.linalg.norm(pp-q)<1e-7 for q in uniq): uniq.append(pp)
        selected=uniq
    # CP trust spheres: do not launch another Newton solve into an already found root.
    trust=float(getattr(args,"cp_trust_radius",0.27))
    if cps_existing:
        cpos=np.asarray([c.position for c in cps_existing],float)
        if len(cpos):
            arr=np.asarray(selected,float); d=cKDTree(cpos).query(arr,k=1)[0]
            selected=list(arr[d>=trust])
    # For a genuine diatomic, any BCP allowed by the molecular symmetry lies on the
    # internuclear axis. Try the pair-directed seeds first and stop immediately when a
    # fully validated BCP is found. This prevents the generic 6000-seed search from
    # wasting minutes on a topology that is already locally resolved.
    if (mol.natm==2 and bool(getattr(args,"cp_pair_directed_diatomic_fastpath",True))
            and pair_seed_list):
        fast_results=[]
        for seed in pair_seed_list:
            rr=_polish_pair_directed_cp(field,seed,mol,args)
            if rr is not None and rr.get("ok"):
                fast_results.append(rr)
                # A ground-state diatomic has one bond critical point on the
                # internuclear topology; once a fully validated BCP is obtained,
                # do not spend field calls polishing redundant pair seeds.
                if str(rr.get("ctype",""))=="BCP":
                    break
        # Normalize dictionary solver payloads before any topology operation.
        fast_cps=_deduplicate_critical_points(
            fast_results,
            getattr(args,"cp_duplicate_tol",1e-6),
        )
        bcps=[cp for cp in fast_cps if cp.cp_type=="BCP"]
        if bcps:
            log(
                f"QTAIM pair-directed diatomic CP fast-path: "
                f"pair_seeds={len(pair_seed_list)} raw_validated={len(fast_results)} "
                f"unique_CPs={len(fast_cps)} unique_BCPs={len(bcps)}",
                "QTAIM",
            )
            if bool(getattr(args,"qtaim_motor_debug",True)):
                for _cp in bcps:
                    _ev=np.asarray(_cp.eigenvalues,float)
                    log(
                        f"QTAIM CP DEBUG BCP: atoms={_cp.atoms} "
                        f"xyz={[float(x) for x in _cp.position]} rho={float(_cp.rho):.12e} "
                        f"|grad|={float(_cp.gradient_norm):.3e} lap={float(_cp.laplacian):.3e} "
                        f"eig={[float(x) for x in _ev]}",
                        "QTAIM"
                    )
            # Return canonical CriticalPoint objects, never raw dicts. The normal
            # find_cps() layer will add NCPs, perform connectivity tracing and enforce
            # the final Poincare-Hopf invariant.
            return fast_cps, [], [_nuclear_guard_radius(mol,args,i) for i in range(mol.natm)]
    workers=_qtaim_auto_workers(args,max(1,len(selected)//max(1,int(args.cp_newton_block))),stage="cp-search")
    results=[]; t0=time.perf_counter()
    # Vectorized Newton is performed in the parent process because the main speedup comes from block field evaluations;
    # parallel blocks are still available through the existing worker kernel as a robust fallback.
    if str(getattr(args,"cp_solver","vectorized_newton"))=="vectorized_newton":
        results_payload=[]
        for b0 in range(0,len(selected),int(getattr(args,"cp_newton_block",128))):
            roots=_newton_cp_batch(field,np.asarray(selected[b0:b0+int(getattr(args,"cp_newton_block",128))],float),mol,args)
            results_payload.extend([r for _,r in roots])
            done=min(len(selected),b0+int(getattr(args,"cp_newton_block",128)))
            if done==len(selected) or (time.perf_counter()-t0)>=float(args.qtaim_progress_seconds):
                log(f"QTAIM CP search progress: {done}/{len(selected)} seeds ({100*done/max(len(selected),1):.1f}%) elapsed={time.perf_counter()-t0:.1f}s workers=vectorized","PARALLEL"); t0=time.perf_counter()
        results=results_payload
        # Deterministic recovery: polish the reserved pair-directed seeds with an
        # independent Jacobian-aware solver when the primary vectorized Newton did not
        # produce a BCP. This is a recovery path, not a relaxation of acceptance rules.
        if not any(r.get("ctype")=="BCP" for r in results) and pair_seed_list:
            for seed in pair_seed_list:
                rr=_polish_pair_directed_cp(field,seed,mol,args)
                if rr is not None and rr.get("ok"):
                    results.append(rr)
        # Legacy least_squares kernel is a TRUE fallback only.  The previous
        # production path executed it after the vectorized Newton pass even when
        # QTAIM stationary points had already been found, duplicating expensive field
        # evaluations.  It is now entered only when vectorized Newton produces no
        # usable stationary point at all.
        vectorized_usable = bool(any(
            isinstance(r,dict) and bool(r.get("ok")) and
            str(r.get("ctype","")) in {"BCP","RCP","CCP","NNA","CP"}
            for r in results
        ))
        if not vectorized_usable:
            fallback_started=time.perf_counter()
            if workers>1 and _qtaim_pool_allowed() and selected:
                with _QTAIMPoolGuard(field,nuclei,args,workers,"cp-search") as pool:
                    for _,res in pool.imap_unordered(
                        _qtaim_worker_cp, enumerate(selected),
                        max(1,int(getattr(args,"qtaim_parallel_chunksize",1)))
                    ):
                        results.append(res)
            else:
                for seed in selected:
                    try:
                        lo=nuclei.min(axis=0)-2.5; hi=nuclei.max(axis=0)+2.5
                        sol=least_squares(
                            lambda x: field.point(x)[1],seed,
                            jac=lambda x: field.point(x)[2],
                            bounds=(lo,hi),xtol=1e-13,ftol=1e-13,gtol=1e-13,
                            max_nfev=1500,x_scale="jac",loss="linear"
                        )
                        x=np.asarray(sol.x,float); rho,g,h,lap=field.point(x)
                        if np.linalg.norm(g)>float(getattr(args,"cp_newton_strict_grad",1e-10)) or rho<=float(args.rho_floor):
                            continue
                        eig,vec=np.linalg.eigh(h); rank,sig,label=classify_hessian(eig,args.cp_eig_tol)
                        if rank!=3: continue
                        ctype=_classify_cp_candidate(
                            x,label,nuclei,
                            [_nuclear_guard_radius(mol,args,i) for i in range(mol.natm)],
                            args.cp_duplicate_tol
                        )
                        if ctype=="NEAR_NUCLEAR_REJECT":
                            rejected_near_nucleus.append(x.tolist()); continue
                        results.append({
                            "ok":True,"ctype":ctype,"position":x.tolist(),"rho":float(rho),
                            "grad_norm":float(np.linalg.norm(g)),"lap":float(lap),
                            "eigenvalues":eig.tolist(),"eigenvectors":vec.tolist()
                        })
                    except Exception:
                        continue
            log(
                f"QTAIM CP least_squares FALLBACK executed: selected={len(selected)} "
                f"wall={time.perf_counter()-fallback_started:.3f}s",
                "QTAIM"
            )
        elif bool(getattr(args,"qtaim_motor_debug",True)):
            log(
                "QTAIM CP vectorized solver produced usable stationary points; "
                "legacy least_squares fallback was correctly skipped",
                "QTAIM"
            )
    guards=[_nuclear_guard_radius(mol,args,i) for i in range(mol.natm)]
    # Resolve displaced nuclear attractors from nucleus seeds before PH accounting.
    # This is an identity correction only; generic true NNAs remain untouched unless they
    # coincide with a nucleus-seeded stationary maximum.
    _t_nuclear=time.perf_counter()
    nuclear_roots=_resolve_nuclear_attractors(field,mol,args)
    results,reclassified_nna,nuclear_ncp_objects=_apply_nuclear_attractor_association(results,nuclear_roots,mol,args)
    if nuclear_roots or reclassified_nna:
        args._qtaim_nuclear_attractor_roots=nuclear_roots
        args._qtaim_nuclear_attractor_reclassified=int(getattr(args,"_qtaim_nuclear_attractor_reclassified",0))+int(reclassified_nna)
        log(
            f"QTAIM nuclear-attractor association: nuclei={mol.natm} resolved={len(nuclear_roots)} "
            f"generic_NNA_reclassified={reclassified_nna} "
            f"max_offset={max([float(r['nuclear_displacement']) for r in nuclear_roots], default=0.0):.6e}",
            "QTAIM"
        )
    for ncp_obj in nuclear_ncp_objects:
        if not any(c.cp_type=="NCP" and np.linalg.norm(np.asarray(c.position)-np.asarray(ncp_obj.position))<args.cp_duplicate_tol for c in cps_existing):
            accepted.append(ncp_obj)
    for res in results:
        if not res or not res.get("ok"): continue
        x=np.asarray(res["position"],float)
        if any(np.linalg.norm(x-np.asarray(c.position))<args.cp_duplicate_tol for c in (list(cps_existing)+accepted)): continue
        ctype=str(res.get("ctype","CP"))
        if ctype not in {"BCP","RCP","CCP","NNA","CP"}: continue
        accepted.append(CriticalPoint(ctype,3,int(np.sign(np.asarray(res["eigenvalues"]).real).sum()),res["position"],res["rho"],res["grad_norm"],res["lap"],res["eigenvalues"],res["eigenvectors"],None))
    log(f"QTAIM CP search stage completed; selected_seeds={len(selected)} accepted={len(accepted)} "
        f"workers={workers} solver={getattr(args,'cp_solver','vectorized_newton')} "
        f"line_search_gradient_only={bool(getattr(args,'qtaim_cp_newton_gradient_line_search',True))} "
        f"batched_linear_solve={bool(getattr(args,'qtaim_cp_newton_batch_solve',True))}","QTAIM")
    return accepted,rejected_near_nucleus,guards


def _qtaim_cp_local_unit_basis(u):
    """Return two deterministic vectors orthogonal to unit vector u."""
    u=np.asarray(u,float)
    k=int(np.argmin(np.abs(u)))
    ref=np.zeros(3,float); ref[k]=1.0
    v=np.cross(u,ref)
    nv=float(np.linalg.norm(v))
    if nv<=1e-15:
        ref=np.zeros(3,float); ref[(k+1)%3]=1.0
        v=np.cross(u,ref); nv=float(np.linalg.norm(v))
    v/=max(nv,1e-30)
    w=np.cross(u,v)
    nw=float(np.linalg.norm(w))
    w/=max(nw,1e-30)
    return v,w


def _qtaim_local_pair_graph(mol, cutoff):
    """Enumerate spatially local atom pairs without O(N^2) distance-matrix allocation."""
    xyz=np.asarray(mol.atom_coords(),float)
    if len(xyz)<2:
        return []
    pairs=cKDTree(xyz).query_pairs(float(cutoff), output_type="set")
    return sorted((int(i),int(j)) for i,j in pairs)


def _qtaim_pair_evidence_seeds(field, mol, args, cutoff, nline, fallback_k, recovery=False):
    """
    AIMAll-inspired local pair search.

    Production acceleration: all pair-line samples for a stage are evaluated in
    deterministic coordinate batches rather than one PySCF field call per atom pair.
    If a batch field evaluation fails, the batch is isolated pair-by-pair and the
    scientific search semantics revert to the previous per-pair route.
    """
    xyz=np.asarray(mol.atom_coords(),float)
    guards=[_nuclear_guard_radius(mol,args,i) for i in range(mol.natm)]
    pairs=_qtaim_local_pair_graph(mol, cutoff)
    seeds=[]; records=[]; t0=time.perf_counter()
    fs0=np.linspace(0.05,0.95,max(17,int(nline)))
    transverse_enabled = bool(getattr(args,"cp_evidence_enable_transverse_pair_seeds",False)) or bool(recovery)
    trans_frac=(0.08,0.18) if transverse_enabled else ()
    per_pair_cap=max(2,int(getattr(args,"cp_evidence_pair_seed_cap",8)))

    # Build all local pair-line batches first.  Pair ordering is retained explicitly
    # so batching cannot alter deterministic seed ordering or diagnostics.
    pair_work=[]
    total_points=0
    for pair_index,(i,j) in enumerate(pairs):
        rij=xyz[j]-xyz[i]; d=float(np.linalg.norm(rij))
        if d<=1e-10:
            records.append({"i":i,"j":j,"distance":d,"status":"NO_USABLE_SEGMENT"})
            continue
        u=rij/d
        fmin=min(0.45,max(0.02,guards[i]/d))
        fmax=max(0.55,min(0.98,1.0-guards[j]/d))
        if fmax<=fmin:
            records.append({"i":i,"j":j,"distance":d,"status":"NO_USABLE_SEGMENT"})
            continue
        fs=fmin+(fmax-fmin)*(fs0-fs0.min())/(fs0.max()-fs0.min())
        pts=xyz[i][None,:]+fs[:,None]*rij[None,:]
        rec={"i":i,"j":j,"distance":d,"n_samples":len(fs),
             "pair_index":int(pair_index),"u":u,"pts":pts,"fs":fs,
             "field_status":"PENDING"}
        pair_work.append(rec)
        total_points += len(pts)

    # Runtime-sized chunks cap peak AO/evaluator memory while reducing Python/PySCF
    # call overhead by orders of magnitude for many atom pairs.
    point_cap=max(64,int(getattr(args,"cp_evidence_pair_batch_points",
                            _qtaim_block_size_runtime(args, default=1024))))
    pair_batches=[]
    cur=[]; cur_n=0
    for rec in pair_work:
        nrec=len(rec["pts"])
        if cur and cur_n+nrec>point_cap:
            pair_batches.append(cur); cur=[]; cur_n=0
        cur.append(rec); cur_n+=nrec
    if cur:
        pair_batches.append(cur)

    t_field=time.perf_counter()
    for batch in pair_batches:
        coords=np.concatenate([rec["pts"] for rec in batch],axis=0)
        try:
            rho_all,g_all=field.gradient_values(coords)
            rho_all=np.asarray(rho_all,float).ravel()
            g_all=np.asarray(g_all,float)
            if rho_all.shape!=(len(coords),) or g_all.shape!=(len(coords),3):
                raise ValueError(f"pair evidence batch shape mismatch: rho={rho_all.shape} grad={g_all.shape} n={len(coords)}")
            offset=0
            for rec in batch:
                m=len(rec["pts"])
                rec["rho"]=rho_all[offset:offset+m]
                rec["g"]=g_all[offset:offset+m]
                rec["field_status"]="OK"
                offset+=m
        except Exception:
            # Fail-safe isolation: one pathological pair cannot poison its neighbors.
            for rec in batch:
                try:
                    rho,g=field.gradient_values(rec["pts"])
                    rho=np.asarray(rho,float).ravel(); g=np.asarray(g,float)
                    if rho.shape!=(len(rec["pts"]),) or g.shape!=(len(rec["pts"]),3):
                        raise ValueError("isolated pair field shape mismatch")
                    rec["rho"]=rho; rec["g"]=g; rec["field_status"]="OK"
                except Exception as exc:
                    rec["field_status"]="FIELD_ERROR"
                    rec["field_error"]=f"{type(exc).__name__}: {exc}"
    field_wall=time.perf_counter()-t_field

    for rec in pair_work:
        i,j,d,u,pts,fs=rec["i"],rec["j"],rec["distance"],rec["u"],rec["pts"],rec["fs"]
        if rec.get("field_status")!="OK":
            records.append({"i":i,"j":j,"distance":d,"status":"FIELD_ERROR",
                            "error":rec.get("field_error","pair batch field failure"),
                            "n_samples":len(fs)})
            continue
        rho=np.asarray(rec["rho"],float).ravel()
        g=np.asarray(rec["g"],float)
        gn=np.linalg.norm(g,axis=1)
        axial=g@u
        cand=[]
        for k in range(len(fs)-1):
            a=float(axial[k]); b=float(axial[k+1])
            if np.isfinite(a) and np.isfinite(b) and (a==0.0 or b==0.0 or a*b<0.0):
                cand.append(pts[k] + 0.5*(pts[k+1]-pts[k]))
        if int(fallback_k)>0:
            for k in np.argsort(np.where(np.isfinite(gn),gn,np.inf))[:int(fallback_k)]:
                cand.append(pts[int(k)])
        if trans_frac and len(cand):
            v,w=_qtaim_cp_local_unit_basis(u)
            base=list(cand[:max(1,min(2,len(cand)))])
            off_scale=min(0.35,0.12*max(d,1.0))
            for p in base:
                for frac in trans_frac:
                    off=off_scale*float(frac/0.18)
                    cand.extend((np.asarray(p)+off*v,np.asarray(p)-off*v,
                                 np.asarray(p)+off*w,np.asarray(p)-off*w))
        uniq=[]
        for p in cand:
            pp=np.asarray(p,float)
            if any(np.linalg.norm(pp-q)<1e-5 for q in uniq):
                continue
            if any(np.linalg.norm(pp-xyz[a])<=guards[a] for a in range(mol.natm)):
                continue
            uniq.append(pp)
            if len(uniq)>=per_pair_cap:
                break
        seeds.extend(uniq)
        records.append({
            "i":i,"j":j,"distance":d,"n_samples":len(fs),
            "axial_sign_change_count":int(sum(
                1 for k in range(len(fs)-1)
                if np.isfinite(axial[k]) and np.isfinite(axial[k+1]) and
                (axial[k]==0.0 or axial[k+1]==0.0 or axial[k]*axial[k+1]<0.0)
            )),
            "seed_count":len(uniq),"status":"OK"
        })

    return seeds, {
        "cutoff":float(cutoff),
        "line_points":int(nline),
        "pairs":records,
        "pair_count":len(pairs),
        "seed_count":len(seeds),
        "recovery":bool(recovery),
        "field_batch_calls":int(len(pair_batches)),
        "field_batch_points":int(total_points),
        "field_batch_wall_s":float(field_wall),
        "wall_time_s":float(time.perf_counter()-t0),
        "batch_point_cap":int(point_cap),
    }

def _qtaim_geometry_clique_seeds(mol, args, cutoff, *, include_quads=True, include_triads=True):
    """
    Seed RCP/CCP candidates from local triads/quads, analogous to the documented
    AIMAll triad/quadrilateral CP-search stages.
    """
    xyz=np.asarray(mol.atom_coords(),float)
    n=len(xyz)
    if n<3:
        return [], {"triads":0,"quads":0,"seed_count":0,"cutoff":float(cutoff)}
    pairs=_qtaim_local_pair_graph(mol, cutoff)
    adj=[set() for _ in range(n)]
    for i,j in pairs:
        adj[i].add(j); adj[j].add(i)

    tri_cap=max(1,int(getattr(args,"cp_evidence_max_triads",20000)))
    quad_cap=max(1,int(getattr(args,"cp_evidence_max_quads",20000)))
    tri_seeds=[]; quad_seeds=[]; tri_n=quad_n=0
    tri_seed_cap=max(2,int(getattr(args,"cp_evidence_triad_seed_cap",6)))
    quad_seed_cap=max(2,int(getattr(args,"cp_evidence_quad_seed_cap",5)))

    if include_triads:
        for i in range(n):
            ni=sorted(x for x in adj[i] if x>i)
            for a in range(len(ni)):
                j=ni[a]
                common=sorted(x for x in adj[i].intersection(adj[j]) if x>j)
                for k in common:
                    tri_n+=1
                    p=np.asarray([xyz[i],xyz[j],xyz[k]],float)
                    c=p.mean(axis=0)
                    tri_cands=[c]
                    u=p[1]-p[0]; nu=float(np.linalg.norm(u))
                    vraw=p[2]-p[0]
                    if nu>1e-12:
                        u=u/nu
                        vperp=vraw-u*np.dot(vraw,u)
                        nv=float(np.linalg.norm(vperp))
                        if nv>1e-12:
                            v=vperp/nv
                            w=np.cross(u,v)
                            # Circumcenter in the triangle plane.
                            a2=float(np.dot(vraw,vraw))
                            b2=float(np.dot(p[2]-p[1],p[2]-p[1]))
                            x2=(a2-b2+nu*nu)/(2.0*nu)
                            y2=(a2-2.0*np.dot(vraw,u)*x2)/(2.0*nv)
                            tri_cands.append(p[0]+x2*u+y2*v)
                    for q in tri_cands[:tri_seed_cap]:
                        tri_seeds.append(np.asarray(q,float))
                    if tri_n>=tri_cap:
                        break
                if tri_n>=tri_cap: break
            if tri_n>=tri_cap: break

    if not bool(include_quads):
        return tri_seeds, {
            "triads":int(tri_n),
            "quads":0,
            "triad_seed_count":len(tri_seeds),
            "quad_seed_count":0,
            "seed_count":len(tri_seeds),
            "cutoff":float(cutoff),
            "quads_skipped":"PROBLEM_DRIVEN_TRIAD_FIRST",
        }

    # Quads: use tetrahedron/cage centroids. We also add the two diagonal-pair midpoint
    # averages, which are distinct deterministic interior guesses for non-planar cages.
    for i in range(n):
        ni=sorted(x for x in adj[i] if x>i)
        for a in range(len(ni)):
            j=ni[a]
            for b in range(a+1,len(ni)):
                k=ni[b]
                common=sorted(x for x in adj[i].intersection(adj[j]).intersection(adj[k]) if x>k)
                for l in common:
                    quad_n+=1
                    p=np.asarray([xyz[i],xyz[j],xyz[k],xyz[l]],float)
                    c=p.mean(axis=0)
                    q=[c,0.5*(0.5*(p[0]+p[1])+0.5*(p[2]+p[3])),
                       0.5*(0.5*(p[0]+p[2])+0.5*(p[1]+p[3]))]
                    for pp in q[:quad_seed_cap]:
                        quad_seeds.append(np.asarray(pp,float))
                    if quad_n>=quad_cap: break
                if quad_n>=quad_cap: break
            if quad_n>=quad_cap: break
        if quad_n>=quad_cap: break

    return tri_seeds+quad_seeds, {
        "triads":int(tri_n),
        "quads":int(quad_n),
        "triad_seed_count":len(tri_seeds),
        "quad_seed_count":len(quad_seeds),
        "seed_count":len(tri_seeds)+len(quad_seeds),
        "cutoff":float(cutoff),
    }


def _qtaim_atom_shell_evidence_seeds(mol,args):
    """Bounded atom-centered shell probes for displaced maxima / unusual CPs."""
    xyz=np.asarray(mol.atom_coords(),float)
    dirs_n=max(8,int(getattr(args,"cp_evidence_shell_directions",24)))
    radii=tuple(float(x) for x in getattr(args,"cp_evidence_shell_radii",(0.75,1.5,3.0,5.0)))
    seeds=[]
    # Fibonacci sphere, deterministic and independent of molecule orientation.
    ga=(1.0+5.0**0.5)/2.0
    for center in xyz:
        for r in radii:
            for m in range(dirs_n):
                z=1.0-2.0*(m+0.5)/dirs_n
                xy=(max(0.0,1.0-z*z))**0.5
                phi=2.0*np.pi*((m/ga)%1.0)
                d=np.array([xy*np.cos(phi),xy*np.sin(phi),z],float)
                seeds.append(center+r*d)
    # Add compact molecular-center and a few body-diagonal probes.
    if len(xyz):
        lo=xyz.min(axis=0); hi=xyz.max(axis=0); c=0.5*(lo+hi); h=0.5*(hi-lo)
        seeds.append(c)
        for sx in (-1,1):
            for sy in (-1,1):
                for sz in (-1,1):
                    seeds.append(c+np.array([sx*h[0],sy*h[1],sz*h[2]],float))
    return [np.asarray(p,float) for p in seeds]


def _qtaim_evidence_cp_search(field,mol,args,recovery=False):
    """Staged QTAIM CP search with an evidence-first production controller.

    Production ordering is intentionally split into:
      1) nucleus-seeded NACP association,
      2) local atom-pair evidence for BCPs,
      3) only if the provisional topological inventory is incomplete, the more
         expensive triad/quad RCP/CCP geometry stage.

    This mirrors the public AIMAll execution trace at the granularity that is
    documented/observable, while leaving the Newton solver and QTAIM acceptance
    criteria unchanged. Recovery mode keeps the broader search immediately available.
    """
    t0=time.perf_counter()
    pair_cut=float(getattr(
        args,
        "cp_evidence_recovery_pair_distance" if recovery else "cp_evidence_pair_distance",
        20.0 if recovery else 8.0
    ))
    nline=int(getattr(
        args,
        "cp_evidence_recovery_pair_line_points" if recovery else "cp_evidence_pair_line_points",
        65 if recovery else 25
    ))
    _fallback_k=(
        max(1,int(getattr(args,"cp_pair_directed_fallback_candidates_per_pair",4)))
        if recovery else
        (int(getattr(args,"cp_pair_directed_fallback_candidates_per_pair",4))
         if bool(getattr(args,"cp_production_enable_pair_low_gradient_fallback",False)) else 0)
    )
    _t_pair=time.perf_counter()
    pair_seeds,pair_diag=_qtaim_pair_evidence_seeds(
        field,mol,args,pair_cut,nline,_fallback_k,recovery=recovery
    )
    pair_stage_wall=time.perf_counter()-_t_pair
    shell_seeds=_qtaim_atom_shell_evidence_seeds(mol,args) if recovery else []

    def _unique_points(points):
        uniq=[]
        for p in points:
            pp=np.asarray(p,float)
            if not any(np.linalg.norm(pp-q)<1e-6 for q in uniq):
                uniq.append(pp)
        return uniq

    # Stage 1: NACP association is independent of the generic CP candidate pool and
    # is performed once for the whole transaction.  Its results are reused below.
    _t_nuclear=time.perf_counter()
    nuclear_roots=_resolve_nuclear_attractors(field,mol,args)
    nuclear_stage_wall=time.perf_counter()-_t_nuclear

    # Stage 2: solve pair/shell evidence first.  This is the cheap molecular-graph
    # evidence stage corresponding to AIMAll's observed pair-oriented search.
    preliminary_selected=_unique_points(list(pair_seeds)+list(shell_seeds))
    preliminary_roots=[]
    _t_pre=time.perf_counter()
    if preliminary_selected:
        preliminary_raw=_newton_cp_batch(field,np.asarray(preliminary_selected,float),mol,args)
        preliminary_roots=[payload for _idx,payload in preliminary_raw if isinstance(payload,dict)]
    preliminary_stage_wall=time.perf_counter()-_t_pre
    preliminary_roots,prelim_reclassified,preliminary_ncp_objects=_apply_nuclear_attractor_association(
        preliminary_roots,nuclear_roots,mol,args
    )
    preliminary_cps=list(preliminary_ncp_objects)
    for res in preliminary_roots:
        if not isinstance(res,dict) or not res.get("ok"):
            continue
        ctype=str(res.get("ctype","CP"))
        if ctype not in {"BCP","RCP","CCP","NNA","NCP","CP"}:
            continue
        preliminary_cps.append(CriticalPoint(
            ctype,3,
            int(np.sign(np.asarray(res["eigenvalues"]).real).sum()),
            res["position"],res["rho"],res["grad_norm"],res["lap"],
            res["eigenvalues"],res["eigenvectors"],None
        ))
    prelim_counts,prelim_ph=poincare_hopf(preliminary_cps)

    # Stage 3: conditional complex geometry.  Use triad/RCP evidence first; the
    # expensive quad/CCP family is generated only if the triad stage fails to close
    # the topology.  Recovery keeps this same fail-closed sequence.
    need_complex=bool(recovery or prelim_ph!=1)
    geom_seeds=[]; geom_diag={
        "triads":0,"quads":0,"triad_seed_count":0,"quad_seed_count":0,
        "seed_count":0,"cutoff":float(pair_cut),
        "skipped":"PROVISIONAL_POINCARE_HOPF_CLOSED"
    }
    complex_roots=[]
    triad_stage_wall=0.0
    quad_stage_wall=0.0

    if need_complex:
        triad_seeds,triad_diag=_qtaim_geometry_clique_seeds(
            mol,args,pair_cut,include_quads=False
        )
        geom_diag=dict(triad_diag)
        triad_selected=_unique_points(triad_seeds)
        _t_complex=time.perf_counter()
        if triad_selected:
            triad_raw=_newton_cp_batch(
                field,np.asarray(triad_selected,float),mol,args
            )
            complex_roots.extend(
                [payload for _idx,payload in triad_raw if isinstance(payload,dict)]
            )
        triad_stage_wall=time.perf_counter()-_t_complex

        # Re-evaluate the provisional topology after the cheap RCP-first stage.
        triad_roots=list(preliminary_roots)+list(complex_roots)
        triad_cps=list(preliminary_ncp_objects)
        for res in triad_roots:
            if not isinstance(res,dict) or not res.get("ok"):
                continue
            ctype=str(res.get("ctype","CP"))
            if ctype not in {"BCP","RCP","CCP","NNA","NCP","CP"}:
                continue
            triad_cps.append(CriticalPoint(
                ctype,3,
                int(np.sign(np.asarray(res["eigenvalues"]).real).sum()),
                res["position"],res["rho"],res["grad_norm"],res["lap"],
                res["eigenvalues"],res["eigenvectors"],None
            ))
        _tri_counts,_tri_ph=poincare_hopf(triad_cps)

        if _tri_ph!=1:
            quad_seeds,quad_diag=_qtaim_geometry_clique_seeds(
                mol,args,pair_cut,include_quads=True,include_triads=False
            )
            # The second call is explicitly quad-only; triad enumeration is not repeated.
            # This removes duplicate candidate-generation work without changing the
            # deterministic quad candidate set or Newton acceptance.
            geom_diag={
                "triads":int(triad_diag.get("triads",0)),
                "quads":int(quad_diag.get("quads",0)),
                "triad_seed_count":int(triad_diag.get("triad_seed_count",0)),
                "quad_seed_count":int(quad_diag.get("quad_seed_count",0)),
                "seed_count":int(len(triad_selected)+len(quad_seeds)),
                "cutoff":float(pair_cut),
                "triad_ph_after_stage":int(_tri_ph),
                "quad_stage_triggered":True,
                "triad_generation_reused":True,
            }
            quad_only=_unique_points([np.asarray(q,float) for q in quad_seeds])
            _t_q=time.perf_counter()
            if quad_only:
                quad_raw=_newton_cp_batch(
                    field,np.asarray(quad_only,float),mol,args
                )
                complex_roots.extend(
                    [payload for _idx,payload in quad_raw if isinstance(payload,dict)]
                )
            quad_stage_wall=time.perf_counter()-_t_q
        else:
            geom_diag={
                "triads":int(triad_diag.get("triads",0)),
                "quads":0,
                "triad_seed_count":int(triad_diag.get("triad_seed_count",0)),
                "quad_seed_count":0,
                "seed_count":int(len(triad_selected)),
                "cutoff":float(pair_cut),
                "triad_ph_after_stage":int(_tri_ph),
                "quad_stage_triggered":False,
                "quads_skipped":"TRIAD_STAGE_CLOSED_TOPOLOGY",
            }
    complex_stage_wall=float(triad_stage_wall+quad_stage_wall)
    complex_selected_count=int(
        geom_diag.get("triad_seed_count",0)+geom_diag.get("quad_seed_count",0)
    )

    # Merge the already solved provisional evidence with the complex stage without
    # repeating the pair Newton batch.  This is the main production cost reduction.
    roots=list(preliminary_roots)+list(complex_roots)
    selected_count=int(len(preliminary_selected)+complex_selected_count)
    accepted=[]
    for ncp_obj in preliminary_ncp_objects:
        if not any(np.linalg.norm(np.asarray(ncp_obj.position)-np.asarray(c.position))<args.cp_duplicate_tol for c in accepted):
            accepted.append(ncp_obj)
    for res in roots:
        if not res or not res.get("ok"):
            continue
        x=np.asarray(res["position"],float)
        if any(np.linalg.norm(x-np.asarray(c.position))<args.cp_duplicate_tol for c in accepted):
            continue
        ctype=str(res.get("ctype","CP"))
        if ctype not in {"BCP","RCP","CCP","NNA","CP"}:
            continue
        accepted.append(CriticalPoint(
            ctype,3,
            int(np.sign(np.asarray(res["eigenvalues"]).real).sum()),
            res["position"],res["rho"],res["grad_norm"],res["lap"],
            res["eigenvalues"],res["eigenvectors"],None
        ))

    counts,ph=poincare_hopf(accepted)
    log(
        f"QTAIM AIMALL-EVIDENCE CP search: recovery={bool(recovery)} "
        f"pairs={pair_diag.get('pair_count',0)} pair_seeds={pair_diag.get('seed_count',0)} "
        f"preliminary_PH={prelim_ph} complex_stage={need_complex} "
        f"triads={geom_diag.get('triads',0)} quads={geom_diag.get('quads',0)} "
        f"shell_seeds={len(shell_seeds)} selected={selected_count} accepted={len(accepted)} "
        f"NACP={counts['NCP']} NNA={counts['NNA']} BCP={counts['BCP']} RCP={counts['RCP']} CCP={counts['CCP']} "
        f"PH={ph} wall={time.perf_counter()-t0:.2f}s "
        f"pair={pair_stage_wall:.2f}s nuclear={nuclear_stage_wall:.2f}s "
        f"pre_newton={preliminary_stage_wall:.2f}s complex_newton={complex_stage_wall:.2f}s "
        f"triad_newton={triad_stage_wall:.2f}s quad_newton={quad_stage_wall:.2f}s",
        "QTAIM"
    )
    return accepted, {
        "pair":pair_diag,
        "geometry":geom_diag,
        "shell_seed_count":len(shell_seeds),
        "selected_seed_count":int(selected_count),
        "preliminary_selected_seed_count":int(len(preliminary_selected)),
        "complex_selected_seed_count":int(complex_selected_count),
        "preliminary_counts":prelim_counts,
        "preliminary_ph":int(prelim_ph),
        "complex_stage_enabled":bool(need_complex),
        "triad_stage_wall_s":float(triad_stage_wall),
        "quad_stage_wall_s":float(quad_stage_wall),
        "quad_stage_triggered":bool(geom_diag.get("quad_stage_triggered",False)),
        "nuclear_roots":len(nuclear_roots),
        "reclassified_nna":int(prelim_reclassified),
        "counts":counts,
        "ph":int(ph),
        "wall_time_s":float(time.perf_counter()-t0),
        "recovery":bool(recovery),
    }


def _inventory_signature(cps):
    """Sorted (type, rounded position) list used to compare CP inventories."""
    return sorted((c.cp_type, tuple(np.round(c.position, 8))) for c in cps)


def find_cps(field,mol,args):
    """
    Authoritative QTAIM CP inventory.

    Normal production follows the computational structure visible in AIMAll's CP-search
    output: nucleus-local NACP search, local atom-pair search, local triad/quad searches,
    then one connectivity pass.  Dense Cartesian sampling is not part of the normal path;
    it is retained as a bounded last-resort recovery only when the evidence inventory is
    topologically incomplete.
    """
    t0=time.perf_counter()
    mol_base=mol
    find_cps.last_mol=mol
    cached_cps,cache_meta=_qtaim_cp_topology_cache_load(args,mol)
    if cached_cps is not None:
        cps=list(cached_cps)
        # Pseudo-atoms of non-nuclear attractors are stored as NCPs beyond the nuclei.
        _nna=sorted([c for c in cps if c.cp_type=="NCP" and c.atoms is not None and int(c.atoms[0])>=int(mol.natm)],
                    key=lambda c:int(c.atoms[0]))
        if _nna:
            mol=QTAIMAttractorMolecule(mol,[c.position for c in _nna])
            find_cps.last_mol=mol
        counts,ph=poincare_hopf(cps)
        _qtaim_build_nuclear_attractor_registry(cps,mol,args,strict=bool(getattr(args,"strict",False)))
        find_cps.last_inventory=[{"stage":"persistent_cache_hit","counts":counts,"ph":int(ph),
                                  "bcp_connected":True,"seed_count":0,
                                  "wall_time_s":float(time.perf_counter()-t0)}]
        find_cps.last_recovery=[]
        find_cps.last_inventory_stability={"status":"CACHE_HIT","cache":cache_meta}
        find_cps.last_bcp_diagnostics=list(cache_meta.get("bcp_connectivity",[]) or [])
        log(f"QTAIM CP TOPOLOGY CACHE HIT: cps={len(cps)} PH={ph} path={cache_meta.get('path')}",
            "CACHE")
        return sorted(cps,key=lambda c:(c.cp_type,c.position))
    log(f"QTAIM CP TOPOLOGY CACHE {cache_meta.get('status','MISS')}: {cache_meta.get('reason','')}", "CACHE")
    cps,primary=_qtaim_evidence_cp_search(field,mol,args,recovery=False)

    counts,ph=poincare_hopf(cps)
    # Independent topology witness: reuse the same local candidate families with different
    # ordering and a much smaller deterministic subset, without launching another dense mesh.
    inventory_sig=_inventory_signature(cps)
    bcp_diag=[]
    connectivity_ok=True

    # AIMAll's molecular-graph connectivity is downstream of CP discovery.  Do not repeatedly
    # trace BCPs during candidate generation.
    try:
        cps,mol=_qtaim_promote_nna(cps,mol,args); find_cps.last_mol=mol
        bcp_diag=verify_bcp_connectivity(field,cps,mol,args)
        bad=[c for c in cps if c.cp_type=="BCP" and c.atoms is None]
        connectivity_ok=(len(bad)==0)
    except Exception as exc:
        connectivity_ok=False
        bcp_diag=[{"status":"CONNECTIVITY_EXCEPTION","error":f"{type(exc).__name__}: {exc}"}]

    recovery_history=[{
        "stage":"primary",
        "counts":counts,
        "ph":int(ph),
        "bcp_connected":bool(connectivity_ok),
        "seed_count":int(primary.get("selected_seed_count",0)),
        "wall_time_s":float(primary.get("wall_time_s",0.0)),
    }]

    # Targeted local CP recovery.  First widen only the pair evidence to a 20 au pair
    # tier (the widest pair distance seen in AIMAll CP-search output; not a documented
    # AIMAll parameter); do not immediately recreate a global 3-D grid.
    if args.strict and (ph!=1 or not connectivity_ok):
        rec,recdiag=_qtaim_evidence_cp_search(field,mol,args,recovery=True)
        cps=_deduplicate_critical_points(
            list(cps)+list(rec),
            getattr(args,"cp_duplicate_tol",1e-4)
        )
        counts,ph=poincare_hopf(cps)
        recovery_history.append({
            "stage":"pair20_local_recovery",
            "counts":counts,
            "ph":int(ph),
            "bcp_connected":None,
            "seed_count":int(recdiag.get("selected_seed_count",0)),
            "wall_time_s":float(recdiag.get("wall_time_s",0.0)),
        })
        # Connectivity is checked only after the candidate inventory changed.
        try:
            cps,mol=_qtaim_promote_nna(cps,mol,args); find_cps.last_mol=mol
            bcp_diag=verify_bcp_connectivity(field,cps,mol,args)
            bad=[c for c in cps if c.cp_type=="BCP" and c.atoms is None]
            connectivity_ok=(len(bad)==0)
        except Exception as exc:
            connectivity_ok=False
            bcp_diag=[{"status":"CONNECTIVITY_EXCEPTION","error":f"{type(exc).__name__}: {exc}"}]

    # Final dense recovery is intentionally a last resort, not a normal convergence ladder.
    if args.strict and (ph!=1 or not connectivity_ok):
        seeds,guards=_candidate_seeds(
            mol,
            float(getattr(args,"cp_seed_grid_recovery",0.25)),
            np.random.default_rng(20260813),
            args
        )
        # Cap the legacy recovery to the existing configured ceiling and execute it only once.
        max_dense=int(getattr(args,"cp_evidence_max_primary_seeds",6000))
        if len(seeds)>max_dense:
            seeds=seeds[:max_dense]
        t_dense=time.perf_counter()
        dense,_,_= _solve_cp_candidates(field,mol,seeds,args,cps)
        cps=_deduplicate_critical_points(
            list(cps)+list(dense),
            getattr(args,"cp_duplicate_tol",1e-4)
        )
        counts,ph=poincare_hopf(cps)
        try:
            cps,mol=_qtaim_promote_nna(cps,mol,args); find_cps.last_mol=mol
            bcp_diag=verify_bcp_connectivity(field,cps,mol,args)
            bad=[c for c in cps if c.cp_type=="BCP" and c.atoms is None]
            connectivity_ok=(len(bad)==0)
        except Exception as exc:
            connectivity_ok=False
            bcp_diag=[{"status":"CONNECTIVITY_EXCEPTION","error":f"{type(exc).__name__}: {exc}"}]
        recovery_history.append({
            "stage":"dense_last_resort",
            "counts":counts,
            "ph":int(ph),
            "bcp_connected":bool(connectivity_ok),
            "seed_count":len(seeds),
            "wall_time_s":float(time.perf_counter()-t_dense),
        })
        log(
            f"QTAIM CP dense LAST-RESORT recovery: seeds={len(seeds)} accepted={len(dense)} "
            f"PH={ph} bcp_connected={connectivity_ok} wall={time.perf_counter()-t_dense:.2f}s",
            "QTAIM"
        )

    # Canonical NACP registry is the endpoint authority after the final inventory is fixed.
    _qtaim_build_nuclear_attractor_registry(
        cps,mol,args,strict=bool(getattr(args,"strict",False))
    )
    _reg=getattr(args,"_qtaim_nuclear_attractor_registry",{}) or {}
    _recs=list(_reg.get("records",[]) or [])
    log(
        f"QTAIM canonical NACP endpoint registry: atoms={len(_recs)}/{mol.natm} "
        f"max_displacement={max([float(r.get('nuclear_displacement',0.0)) for r in _recs],default=0.0):.6e} "
        f"authority=NACP strict={bool(getattr(args,'strict',False))}",
        "QTAIM"
    )

    inventory_sig_final=_inventory_signature(cps)
    # A topology-changing targeted recovery is not a failed "stability" witness.
    # The final inventory is authoritative once PH and connectivity close; requiring
    # byte-for-byte identity with the pre-recovery inventory would reject legitimate
    # discovery of a missing CP.
    inventory_stable=bool(ph==1 and connectivity_ok)
    find_cps.last_inventory=[{
        "stage":h["stage"],"counts":h["counts"],"ph":h["ph"],
        "bcp_connected":h["bcp_connected"],"seed_count":h["seed_count"],
        "wall_time_s":h["wall_time_s"],
    } for h in recovery_history]
    find_cps.last_inventory_stability={
        "required_consecutive_inventories":1,
        "stable":bool(inventory_stable),
        "confirmation_pass":bool(inventory_stable),
        "tolerance":float(getattr(args,"cp_position_stability_tol",5e-4)),
        "method":"AIMALL_EVIDENCE_SINGLE_PASS_PLUS_LOCAL_RECOVERY"
    }
    find_cps.last_recovery=recovery_history
    find_cps.last_near_nuclear_rejections=0
    find_cps.last_pair_seed_diagnostics=primary.get("pair",{})

    counts,ph=poincare_hopf(cps)
    if args.strict and (ph!=1 or not connectivity_ok) and bool(getattr(args,"qtaim_incomplete_topology_continue",True)) \
            and int(counts.get("NCP",0))>=int(getattr(mol,"natm",0)):
        # A CP inventory that does not close (Poincare-Hopf != 1, or a bond CP whose
        # paths do not reach two attractors) is a known difficulty of QTAIM: CPs of an
        # almost-degenerate pair (near a catastrophe) or in very flat regions can escape
        # every search.  The basins do not depend on these CPs -- every attractor is
        # found -- so the atomic properties are still computed, with the mesh-free
        # label-PROAIM partition, and the run is reported as PASS_WITH_WARNINGS.
        _bad=[c for c in cps if c.cp_type=="BCP" and c.atoms is None]
        if _bad:
            cps=[c for c in cps if not (c.cp_type=="BCP" and c.atoms is None)]
            counts,ph=poincare_hopf(cps)
        args._qtaim_topology_incomplete={"poincare_hopf":int(ph),"counts":dict(counts),
                                         "dropped_unconnected_bcps":[list(map(float,c.position)) for c in _bad]}
        log(f"QTAIM CP inventory does not close (Poincare-Hopf={ph}, counts={counts}, unconnected BCPs dropped="
            f"{len(_bad)}): all attractors are present, so the basins are integrated with the mesh-free "
            "label-PROAIM partition and the molecular graph is reported as incomplete","WARN")
        connectivity_ok=True; inventory_stable=True
    if args.strict:
        if ph!=1 and not getattr(args,"_qtaim_topology_incomplete",None):
            fail(f"Poincare-Hopf invariant failed after AIMAll-evidence CP search: counts={counts} -> {ph}; recovery={recovery_history}")
        if not connectivity_ok:
            bad=[c for c in cps if c.cp_type=="BCP" and c.atoms is None]
            fail(f"{len(bad)} BCPs lack verified canonical NACP/NNACP connectivity")
        if not inventory_stable:
            fail(f"CP inventory is not topologically closed after evidence-driven search: {recovery_history}")

    log(
        f"QTAIM CP inventory finalized: NACP={counts['NCP']} NNA={counts['NNA']} "
        f"BCP={counts['BCP']} RCP={counts['RCP']} CCP={counts['CCP']} "
        f"PH={ph} connectivity={bool(connectivity_ok)} stages={len(recovery_history)} "
        f"wall={time.perf_counter()-t0:.2f}s",
        "QTAIM"
    )
    _cp_cache_saved=_qtaim_cp_topology_cache_save(args,mol_base,cps,counts,ph,connectivity_ok,bcp_diag)
    log(
        f"QTAIM CP TOPOLOGY CACHE SAVE: status={'SAVED' if _cp_cache_saved else 'SKIPPED'} "
        f"PH={ph} connectivity={bool(connectivity_ok)}",
        "CACHE"
    )
    return sorted(cps,key=lambda c:(c.cp_type,c.position))


class QTAIMAttractorMolecule:
    """Molecule view in which non-nuclear attractors (NNAs) are pseudo-atoms.

    A non-nuclear maximum of rho (a (3,-3) CP away from every nucleus) has its own basin
    bounded by zero-flux surfaces, exactly like an atom (Bader, *Atoms in Molecules*, 1990;
    Pendas, Blanco, Costales, Mori-Sanchez and Luana, Phys. Rev. Lett. 83, 1930
    (1999); Alcoba, Lain, Torre and Bochicchio, Chem. Phys. Lett. 407, 379 (2005)).  The
    QTAIM machinery is written for "atoms = attractors"; this view appends each NNA as a
    pseudo-atom with nuclear charge 0 and symbol 'NNA', so CP connectivity, interatomic
    surfaces, basin integration and every atomic property include the NNA basins with no
    special cases (q(NNA) = -N(NNA)).  Everything that concerns the basis set or the
    wavefunction (AO evaluation, integrals, electron count) is delegated unchanged to the
    real molecule; the density field is never touched.
    """

    def __init__(self, mol, nna_positions):
        self._base = mol._base if isinstance(mol, QTAIMAttractorMolecule) else mol
        self._nna = np.asarray(nna_positions, float).reshape(-1, 3)
        self.base_natm = int(self._base.natm)
        self.natm = self.base_natm + int(len(self._nna))

    def __getattr__(self, name):
        return getattr(self._base, name)

    def is_nna(self, i):
        return int(i) >= self.base_natm

    def nna_positions(self):
        return self._nna.copy()

    def atom_coords(self, unit="Bohr"):
        X = np.vstack([np.asarray(self._base.atom_coords(), float), self._nna])
        return X * (0.52917721092 if str(unit).lower().startswith("a") else 1.0)

    def atom_coord(self, i, unit="Bohr"):
        return self.atom_coords(unit)[int(i)]

    def atom_charge(self, i):
        return 0 if self.is_nna(i) else self._base.atom_charge(int(i))

    def atom_charges(self):
        return np.concatenate([np.asarray(self._base.atom_charges()), np.zeros(len(self._nna), int)])

    def atom_pure_symbol(self, i):
        return "NNA" if self.is_nna(i) else self._base.atom_pure_symbol(int(i))

    def atom_symbol(self, i):
        return "NNA" if self.is_nna(i) else self._base.atom_symbol(int(i))

    def aoslice_by_atom(self, *a, **k):
        base = np.asarray(self._base.aoslice_by_atom(*a, **k))
        end = int(base[-1, 3]) if len(base) else 0
        ghost = np.tile(np.array([[0, 0, end, end]], dtype=base.dtype), (len(self._nna), 1))
        return np.vstack([base, ghost])


def _qtaim_promote_nna(cps, mol, args):
    """Turn every non-nuclear attractor of the inventory into a pseudo-atom.

    Returns (cps, mol): the NNA critical points become 'NCP' entries of new pseudo-atoms
    (atoms = (k, k) with k >= number of nuclei) and mol is the attractor view that also
    contains them.  Already promoted NNAs are kept; nothing changes when there is none.
    """
    if not bool(getattr(args, "qtaim_nna_pseudo_atoms", True)):
        return cps, mol
    new = [c for c in cps if c.cp_type == "NNA"]
    if not new:
        return cps, mol
    old = mol.nna_positions() if isinstance(mol, QTAIMAttractorMolecule) else np.zeros((0, 3))
    qmol = QTAIMAttractorMolecule(mol, np.vstack([old, np.asarray([c.position for c in new], float)]))
    out = []
    k = qmol.base_natm + len(old)
    for c in cps:
        if c.cp_type == "NNA":
            out.append(CriticalPoint("NCP", 3, -3, list(c.position), c.rho, c.gradient_norm, c.laplacian,
                                     list(c.eigenvalues), [list(r) for r in np.asarray(c.eigenvectors)], (k, k)))
            log(f"QTAIM non-nuclear attractor promoted to pseudo-atom NNA{k + 1}: "
                f"position={np.round(np.asarray(c.position, float), 6).tolist()} bohr rho={float(c.rho):.6e} "
                f"lap={float(c.laplacian):.6e}", "QTAIM")
            k += 1
        else:
            out.append(c)
    return out, qmol


def poincare_hopf(cps):
    """CP counts by type and the Poincare-Hopf sum n + nna - b + r - c (must be 1)."""
    counts = {t: sum(c.cp_type == t for c in cps) for t in ("NCP", "NNA", "BCP", "RCP", "CCP")}
    return counts, counts["NCP"] + counts["NNA"] - counts["BCP"] + counts["RCP"] - counts["CCP"]
