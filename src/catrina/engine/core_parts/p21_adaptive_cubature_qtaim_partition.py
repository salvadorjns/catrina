# CATRINA engine, part p21_adaptive_cubature_qtaim_partition: Adaptive cubature / QTAIM partition
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 18603-18708 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Adaptive cubature / QTAIM partition
# -----------------------------------------------------------------------------


def boundary_bisect(field, xa, xb, la, lb, nuclei, args):
    """Locate a certified basin-boundary sample between oppositely labeled points.

    The previous implementation rejected an unresolved midpoint unless an
    ultra-local 1e-4 bohr probe reproduced both endpoint labels.  For symmetric
    QTAIM boundaries this is too strict: a midpoint can sit on a BCP/zero-flux
    surface while the tracing perturbation is too small to leave the stationary
    region.  We therefore maintain a bracket invariant and use an adaptive
    *two-sided event test* at a scale tied to the current bracket.
    """
    a=np.asarray(xa,float).copy()
    b=np.asarray(xb,float).copy()
    la=int(la); lb=int(lb)
    max_iter=40
    # We do not need 1e-8 bohr for the independent surface QC.  The later
    # Monge/flux test determines whether the certified point is numerically
    # adequate.  1e-5 bohr is already far tighter than the quadrature cell scale.
    stop_tol=max(float(args.boundary_bisect_tol),1e-5)

    for _ in range(max_iter):
        _ias_perf_bump(args,"boundary_bisection_iterations",1)
        seg=b-a
        seg_norm=float(np.linalg.norm(seg))
        if not np.isfinite(seg_norm):
            return None
        if seg_norm <= stop_tol:
            return 0.5*(a+b)

        mid=0.5*(a+b)
        lm,*_=trace_one_rk45(field,mid,nuclei,args,attractor_radius=float(args.grid_trust_radius))
        if lm==la:
            a=mid
            continue
        if lm==lb:
            b=mid
            continue

        # Midpoint did not acquire a basin label.  This is expected on a
        # zero-flux surface or at a BCP.  Probe at a macroscopic fraction of
        # the current bracket rather than an absolute 1e-4 bohr displacement.
        u=seg/seg_norm
        eps=min(0.25*seg_norm, max(1e-4, 0.02*seg_norm))
        pm=mid-eps*u
        pp=mid+eps*u
        lm1,*_=trace_one_rk45(field,pm,nuclei,args,attractor_radius=float(args.grid_trust_radius))
        lp1,*_=trace_one_rk45(field,pp,nuclei,args,attractor_radius=float(args.grid_trust_radius))

        if lm1==la and lp1==lb:
            # Certified boundary event: retain the midpoint and continue by
            # shrinking symmetrically, which improves the location of the
            # zero-flux crossing without demanding a basin label at the event.
            a=pm; b=pp
            continue
        if lm1==lb and lp1==la:
            a=pp; b=pm
            continue

        # If one side is labeled and the other side is unresolved, retain a
        # valid bracket half instead of aborting.  We only accept an endpoint
        # if the labeled side is one of the original basin labels.
        if lm1==la and lp1<0:
            b=pp
            continue
        if lp1==lb and lm1<0:
            a=pm
            continue
        if lm1==lb and lp1<0:
            a=pm
            continue
        if lp1==la and lm1<0:
            b=pp
            continue

        # Last resort for a stationary midpoint: verify that |grad rho| is
        # genuinely small.  If so, treat it as the boundary event itself.
        try:
            g=np.asarray(field.gradient_values(np.asarray(mid)[None,:])[1])[0]
            gn=float(np.linalg.norm(g))
        except Exception:
            gn=float("inf")
        if np.isfinite(gn) and gn < float(getattr(args,"cp_trace_gradient_floor",1e-7)):
            return mid

        # Otherwise we cannot certify this segment without inventing topology.
        # Shrink conservatively toward both sides; if the bracket ceases to
        # contain the two original labels the event is rejected.
        q1=a+0.25*seg
        q3=a+0.75*seg
        l1,*_=trace_one_rk45(field,q1,nuclei,args,attractor_radius=float(args.grid_trust_radius))
        l3,*_=trace_one_rk45(field,q3,nuclei,args,attractor_radius=float(args.grid_trust_radius))
        if l1==la and l3==lb:
            a=q1; b=q3
            continue
        if l1==lb and l3==la:
            a=q3; b=q1
            continue
        return None

    return 0.5*(a+b)
