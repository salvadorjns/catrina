# CATRINA engine, part p40_catrina_analysis_services_build_bcp_seeded_ias_meshes_serial: CATRINA analysis services: property grids on planes, cube files, atomic Laplacian | _build_bcp_seeded_ias_meshes_serial
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 54653-57099 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_rcp_hole_fill_paths(field, args, center, u, v, paths, launch_angles, rcp_guidance,
                               envelope, step, maxsteps, target_radius, pair_nuclei, r0, drop_out=None):
    """close the hole that every RCP-bearing IAS has around its RCP.

    The interatomic surface of a ring bond is bounded by the RCP seam: the gradient
    path BCP->RCP (separatrix) followed by the two unstable lines of the RCP.  BCP-
    launched lanes approach the RCP only as delta**(a/(a+b)) of their launch-angle
    offset from the separatrix, so the lanes next to the seam leave an untriangulated
    hole around the RCP (0.5-0.7 bohr in cyclopropane, 0.04-0.07 in benzene); rays
    through it saw no crossing and overcounted the ring atoms.

    Construction (no integration toward the BCP, which is ill-conditioned when the RCP
    in-plane Hessian is nearly isotropic, e.g. benzene):
      1. the separatrix is located by bisection of the BCP launch angle between the
         two lanes that leave the RCP on opposite sides (+/- e3); every bisection lane
         is a genuine BCP gradient lane and those that are angularly distinct are kept;
      2. the residual hole on each side (bounded by the closest lane on that side) is
         filled with lanes whose outer part is the exact descent from points on the
         outbound arc of a circle around the RCP in the sheet tangent plane, and whose
         inner part is the separatrix rotated about the BCP axis by the lane's launch
         offset (the sheet is the BCP tangent plane to first order there);
      3. two seam lanes (separatrix + RCP unstable line on each side) bound the sheet,
         unless a lane already passes within ias_rcp_seam_skip_radius of the RCP on
         that side (it is then itself the seam lane).
    Lanes are returned as (launch_angle, path, record) and ordered by the existing
    triangulation/seam selector like any other lane.

    launch-circle resolvability.  Near the separatrix the whole RCP hole maps
    back to an angular sliver of width ~|theta_B-theta*| at the BCP; when r0*|dtheta|
    is only a few 1e-8 bohr the fill lanes cannot be separated there (the mesh rounds
    vertices to 1e-8).  Every inserted lane must therefore keep a launch-circle gap
    >= ias_rcp_fill_min_launch_separation (2.5e-8 bohr, > sqrt(3)*1e-8 so the rounded
    vertices are always distinct).  An existing lane closer to theta* than the band
    that the fill needs, r0*|theta-theta*| < 2(K+1)*sep, and that does not itself pass
    within the seam radius of the RCP, lies inside the region the fill reconstructs
    (its exact outer part is reproduced by the descents from the circle); its index is
    returned through ``drop_out`` and the next lane outward bounds the hole."""
    out=[]
    if not isinstance(rcp_guidance,dict) or not paths or len(paths)<3:
        return out
    if not bool(getattr(args,"ias_rcp_hole_fill",True)):
        return out
    K=max(2,int(getattr(args,"ias_rcp_hole_fill_lanes_per_side",12)))
    min_hole=float(getattr(args,"ias_rcp_hole_fill_min_hole",0.03))
    seam_skip=float(getattr(args,"ias_rcp_seam_skip_radius",1.0e-3))
    center=np.asarray(center,float); u=np.asarray(u,float); v=np.asarray(v,float)
    wax=np.cross(u,v); wax=wax/max(float(np.linalg.norm(wax)),1e-30)
    ang=np.mod(np.asarray(launch_angles,float),2.0*np.pi)
    P=[np.asarray(p,float) for p in paths]
    # launch-point separation >= 1e-6 bohr keeps vertices distinct (duplicate tol 1e-8)
    dth_min=max(1.0e-6/max(float(r0),1e-12),1.0e-9)

    def _trace(thetas,starts=None):
        if starts is None:
            starts=np.asarray([center+float(r0)*(np.cos(t)*u+np.sin(t)*v) for t in thetas],float)
        pp,rr=_ias_trace_paths_batch_outward(field,np.asarray(starts,float),args,envelope,step,maxsteps,
                                             target_radius=target_radius,target_nuclei=pair_nuclei)
        return [np.asarray(x,float) for x in pp],[dict(x) if isinstance(x,dict) else {} for x in rr]

    def _rot(points,alpha):
        X=np.asarray(points,float)-center[None,:]
        ca=np.cos(alpha); sa=np.sin(alpha)
        if np.ndim(alpha)==0:
            ca=np.full(len(X),ca); sa=np.full(len(X),sa)
        kx=np.cross(np.broadcast_to(wax,X.shape),X); kd=(X@wax)[:,None]*wax[None,:]
        return center[None,:]+X*ca[:,None]+kx*sa[:,None]+kd*(1.0-ca)[:,None]

    for item in (rcp_guidance.get("associated_rcps") or []):
        try:
            if item.get("position") is None:
                continue
            c=np.asarray(item["position"],float)
            if float(item.get("distance",1e9))>float(getattr(args,"ias_rcp_hole_fill_max_rcp_distance",4.5)):
                continue
            dmins=np.asarray([float(np.min(np.linalg.norm(p-c[None,:],axis=1))) for p in P])
            if float(dmins.min())>1.5:
                continue      # this RCP does not bound this sheet
            dcb=c-center
            th_rcp=float(np.arctan2(float(dcb@v),float(dcb@u)))%(2.0*np.pi)
            _,_,hc,_=field.derivatives(np.asarray([c],float))
            ev,evec=np.linalg.eigh(np.asarray(hc[0],float))
            if not (ev[0]<0.0<ev[1]):
                continue      # not a (3,+1) point
            e3=evec[:,0]
            e_in=(center-c)-float((center-c)@e3)*e3
            if float(np.linalg.norm(e_in))<1e-8:
                continue
            e_in=e_in/float(np.linalg.norm(e_in))
            sig=np.asarray([float(np.sign(float((p[-1]-c)@e3))) for p in P])
            rel=(ang-th_rcp+np.pi)%(2.0*np.pi)-np.pi
            order=np.argsort(rel)
            # adjacent pair (in launch angle) whose lanes leave on opposite sides, nearest the RCP direction
            brk=None; best_cost=np.inf
            for a_i,b_i in zip(order[:-1],order[1:]):
                if sig[a_i]*sig[b_i]<0.0:
                    cost=abs(float(rel[a_i]))+abs(float(rel[b_i]))
                    if cost<best_cost:
                        best_cost=cost; brk=(int(a_i),int(b_i))
            if brk is None or best_cost>0.5:
                log("IAS RCP hole fill: no opposite-side lane bracket near the RCP direction; using legacy route","WARN")
                out.extend(_qtaim_rcp_hole_fill_paths_ascent_legacy(
                    field,args,center,u,v,paths,launch_angles,{"associated_rcps":[item]},
                    envelope,step,maxsteps,target_radius,pair_nuclei,r0))
                continue
            ia,ib=brk
            ta=th_rcp+float(rel[ia]); tb=th_rcp+float(rel[ib]); sa=float(sig[ia])
            # candidate lanes: (theta, path, record, closest approach, side)
            cand=[(ta,P[ia],None,float(dmins[ia]),sa,"EXISTING"),(tb,P[ib],None,float(dmins[ib]),-sa,"EXISTING")]
            nbis=int(getattr(args,"ias_rcp_separatrix_bisection_steps",40))
            for _it in range(max(0,nbis)):
                if abs(tb-ta)<1e-13:
                    break
                tm=0.5*(ta+tb)
                pp,rr=_trace([tm])
                pm=pp[0]
                if pm.ndim!=2 or len(pm)<2 or not np.all(np.isfinite(pm)):
                    break
                sm=float(np.sign(float((pm[-1]-c)@e3)))
                dm=float(np.min(np.linalg.norm(pm-c[None,:],axis=1)))
                cand.append((tm,pm,rr[0],dm,sm,"BISECTION"))
                if sm==sa:
                    ta=tm
                elif sm==-sa:
                    tb=tm
                else:
                    break
                if dm<1.0e-4:
                    break
            th_star=0.5*(ta+tb)
            best=min(cand,key=lambda x:x[3])
            bp=best[1]; kb=int(np.argmin(np.linalg.norm(bp-c[None,:],axis=1)))
            S_in=np.vstack([bp[:kb+1],c[None,:]])
            s_in=np.concatenate(([0.0],np.cumsum(np.linalg.norm(np.diff(S_in,axis=0),axis=1))))
            log(f"IAS RCP separatrix bisection: rcp={item.get('rcp_index')} bracket_sides={sa:+.0f}/{-sa:+.0f} "
                f"lanes_traced={sum(1 for x in cand if x[5]=='BISECTION')} closest_approach={best[3]:.3e} "
                f"theta_star={th_star%(2*np.pi):.9f}","QTAIM")
            # keep angularly distinct genuine bisection lanes
            kept_thetas=[float(x) for x in (ang-0.0)]
            _ok_terms={"RHO_ENVELOPE","INTEGRATION_RADIUS","CCP_TERMINAL"}
            sep_min=float(getattr(args,"ias_rcp_fill_min_launch_separation",2.5e-8))
            band=2.0*(K+1.0)*sep_min/max(float(r0),1e-12)
            for (tm,pm,rr,dm,sm,kind) in sorted([x for x in cand if x[5]=="BISECTION"],key=lambda x:-abs(x[0]-th_star)):
                if str((rr or {}).get("termination","")) not in _ok_terms:
                    continue      # stalled at the RCP: used only to locate the separatrix
                if abs(tm-th_star)<band and dm>=seam_skip:
                    continue      # inside the fill band: reconstructed by the fill lanes
                if min(abs(((tm-t+np.pi)%(2*np.pi))-np.pi) for t in kept_thetas)<dth_min:
                    continue
                rec=dict(rr or {}); rec.update({"trajectory_origin":"RCP_SEPARATRIX_BISECTION","rcp_index":int(item.get("rcp_index",-1)),
                                                "rcp_closest_distance":float(dm),"adaptive_generation":98,
                                                "arc":float(np.sum(np.linalg.norm(np.diff(pm,axis=0),axis=1))),"steps":int(len(pm)-1)})
                out.append((float(tm)%(2*np.pi),pm,rec)); kept_thetas.append(float(tm))
            # residual holes and seam lanes, side by side
            seeds=[]; meta=[]
            pos_in_order={int(k):j for j,k in enumerate(order)}
            for side in (sa,-sa):
                # existing lanes on this side, from the bracket lane outward in launch angle
                i_br=ia if side==sa else ib
                step_dir=-1 if side==sa else 1
                ex=[]; j=pos_in_order[int(i_br)]
                while 0<=j<len(order) and len(ex)<64:
                    k=int(order[j]); ex.append((th_rcp+float(rel[k]),P[k],None,float(dmins[k]),side,"EXISTING",k)); j+=step_dir
                bis=[x+(-1,) for x in cand if x[4]==side and x[5]=="BISECTION"
                     and min(abs(((x[0]-t+np.pi)%(2*np.pi))-np.pi) for t in kept_thetas)<1e-15]
                side_c=sorted(ex+bis,key=lambda x:abs(x[0]-th_star))
                if not side_c:
                    continue
                seam_present=False; B=None
                for x in side_c:
                    if abs(x[0]-th_star)>=band:
                        B=x; break
                    if x[3]<seam_skip:
                        seam_present=True; break
                    if x[5]=="EXISTING" and drop_out is not None:
                        drop_out.append(int(x[6]))
                        log(f"IAS RCP hole fill: existing lane {int(x[6])} lies inside the unresolvable launch band "
                            f"(r0*dtheta={float(r0)*abs(x[0]-th_star):.2e} bohr, rcp_distance={x[3]:.3e}); "
                            f"replaced by the fill construction","QTAIM")
                    elif x[5]=="EXISTING":
                        B=x; break
                if seam_present:
                    log(f"IAS RCP seam lane not needed on side {side:+.0f}: a lane passes {x[3]:.2e} bohr from the RCP","QTAIM")
                    continue
                if B is None:
                    continue
                tB,pB,_,dB,_,_,_=B
                dth=float(tB-th_star)
                if dB>=min_hole:
                    relB=pB-c[None,:]; rB=np.linalg.norm(relB,axis=1); k0=int(np.argmin(rB))
                    rho_c=min(1.15*dB,0.85*float(np.linalg.norm(dcb)))
                    ko=[k for k in range(k0,len(rB)) if rB[k]>=rho_c]
                    # Circle fill for ordinary holes (benzene 0.04-0.07 bohr, cyclopropane
                    # ~0.55 of the BCP-RCP distance); segment fill when the hole spans most
                    # of the BCP-RCP distance, where the circle construction leaves the
                    # zero-flux surface (Al3: 0.8-1.0 of it).
                    seg_ratio=float(getattr(args,"ias_rcp_segment_fill_ratio",0.7))
                    if rho_c>1.02*dB and ko and dB<=seg_ratio*float(np.linalg.norm(dcb)):
                        k1=ko[0]; t=(rho_c-rB[k1-1])/max(rB[k1]-rB[k1-1],1e-30)
                        Q=relB[k1-1]+t*(relB[k1]-relB[k1-1])
                        phi_out=float(np.arctan2(side*float(Q@e3),float(Q@e_in)))
                        log(f"IAS RCP hole fill side: sigma={side:+.0f} hole={dB:.4f} rho_c={rho_c:.4f} phi_out={phi_out:.6f}","QTAIM")
                        if 0.0<phi_out<0.5*np.pi:
                            for k in range(1,K+1):
                                g=10.0**(-3.0*k/K)
                                phi=0.5*np.pi-(0.5*np.pi-phi_out)*g
                                seeds.append(c+rho_c*(np.cos(phi)*e_in+side*np.sin(phi)*e3))
                                meta.append({"kind":"FILL","theta":th_star+dth*(1.0-k/(K+1.0)),"g":g,
                                             "sigma":side,"rho_c":rho_c,"r_hole":dB})
                    elif dB>=seam_skip:
                        # The hole is as wide as the BCP-RCP distance (nearly coalescing BCP
                        # and RCP, e.g. the long bond of symmetry-broken Al3): no circle
                        # around the RCP fits inside the sheet.  Fill instead from a
                        # segment that joins the RCP unstable line (the seam) to the point
                        # of closest approach of the bounding lane B; points cluster
                        # geometrically towards the seam, where the descents diverge fastest.
                        QB=pB[k0]
                        S0=c+float(getattr(args,"ias_rcp_seam_lane_offset",1.0e-3))*side*e3
                        s0=1.0/(2.0*(K+1.0))
                        # As many lanes as the launch circle can separate (>= 1.2 sep_min
                        # apart), at most 4K: the endpoints of these descents spread over
                        # the whole seam neighbourhood of the outer envelope.
                        Ks=int(np.clip(np.floor(abs(dth)*float(r0)*(1.0-s0)/(1.2*sep_min))-1,K,4*K))
                        for k in range(1,Ks+1):
                            # two decades: descents that start closer to the seam converge
                            # onto the seam lane itself (the RCP unstable line attracts them)
                            pk=0.95*10.0**(-2.0*(Ks-k)/max(Ks-1.0,1.0))
                            seeds.append(S0+pk*(QB-S0))
                            meta.append({"kind":"FILL","theta":th_star+dth*(s0+(1.0-s0)*k/(Ks+1.0)),"g":pk,
                                         "sigma":side,"rho_c":float(np.linalg.norm(S0+pk*(QB-S0)-c)),"r_hole":dB})
                        log(f"IAS RCP hole fill side (segment): sigma={side:+.0f} hole={dB:.4f} "
                            f"bcp_rcp_distance={float(np.linalg.norm(dcb)):.4f} lanes={Ks}","QTAIM")
                if dB>=seam_skip:
                    seeds.append(c+float(getattr(args,"ias_rcp_seam_lane_offset",1.0e-3))*side*e3)
                    meta.append({"kind":"SEAM","theta":th_star+dth/(2.0*(K+1.0)),"g":0.0,"sigma":side,
                                 "rho_c":0.0,"r_hole":dB})
                else:
                    log(f"IAS RCP seam lane not needed on side {side:+.0f}: a lane passes {dB:.2e} bohr from the RCP","QTAIM")
            if not seeds:
                continue
            desc,drec=_trace(None,starts=np.asarray(seeds,float))
            for md,dp,dr in zip(meta,desc,drec):
                if dp.ndim!=2 or len(dp)<2 or not np.all(np.isfinite(dp)):
                    continue
                th=float(md["theta"])
                if md["kind"]=="SEAM":
                    _sh=float(md["sigma"])*float(getattr(args,"ias_rcp_seam_lane_split",1.0e-5))*e3
                    inner=_rot(S_in,th-float(best[0]))+_sh[None,:]
                    lane=np.vstack([inner,dp])
                else:
                    rho_c=float(md["rho_c"])
                    dS=np.linalg.norm(S_in-c[None,:],axis=1)
                    kE=[k for k in range(len(S_in)) if dS[k]<=rho_c]
                    kE=int(kE[0]) if kE else len(S_in)-1
                    kE=max(kE,1)
                    sE=float(s_in[kE]) if s_in[kE]>0 else 1.0
                    alpha=(th-float(best[0]))*(1.0-0.9*np.clip(s_in[:kE+1]/sE,0.0,1.0))
                    inner=_rot(S_in[:kE+1],alpha)
                    E=inner[-1]; q=dp[0]
                    chord=E[None,:]+np.linspace(0.0,1.0,8)[1:-1,None]*(q-E)[None,:]
                    lane=np.vstack([inner,chord,dp])
                lane[0]=center+float(r0)*(np.cos(th)*u+np.sin(th)*v)
                rec=dict(dr) if isinstance(dr,dict) else {}
                rec.update({"trajectory_origin":("RCP_SEAM_LANE" if md["kind"]=="SEAM" else "RCP_HOLE_FILL"),
                            "rcp_index":int(item.get("rcp_index",-1)),"rcp_hole_fill_g":float(md["g"]),
                            "rcp_hole_radius_before":float(md["r_hole"]),"rcp_circle_radius":float(md["rho_c"]),
                            "rcp_closest_distance":float(np.min(np.linalg.norm(lane-c[None,:],axis=1))),
                            "arc":float(np.sum(np.linalg.norm(np.diff(lane,axis=0),axis=1))),"steps":int(len(lane)-1),
                            "adaptive_generation":99})
                out.append((th%(2.0*np.pi),lane,rec))
        except Exception as exc:
            log(f"IAS RCP hole fill skipped for one RCP: {type(exc).__name__}: {exc}","WARN")
    return out


def _qtaim_rcp_hole_fill_paths_ascent_legacy(field, args, center, u, v, paths, launch_angles, rcp_guidance,
                               envelope, step, maxsteps, target_radius, pair_nuclei, r0):
    """close the hole that every RCP-bearing IAS has around its RCP.

    The C--C interatomic surface of a ring is bounded by the RCP seam: the gradient
    path BCP->RCP followed by the two RCP->(+/-)infinity unstable lines.  BCP-launched
    lanes approach the RCP only as delta**(a/(a+b)) of their launch-angle offset delta
    (a, b = in-plane and out-of-plane RCP curvatures), so the lanes adjacent to the
    seam turn away 0.4-0.5 bohr from the RCP (cyclopropane) and leave an untriangulated
    hole in the densest part of the ring.  Rays through it were classified as having no
    IAS crossing, which overcounted the carbon populations by 5.6 e.

    Every lane in the hole crosses a circle of radius rho_c > r_hole around the RCP,
    in the sheet tangent plane span(e_in, e3), on its outbound arc (phi_out(L), pi/2).
    Lanes are therefore seeded on that arc and traced both ways with the exact field:
    ascent back to the BCP and descent to the IAS domain.  They are ordinary QTAIM
    gradient lanes of the surface; only their launch angles (between the adjacent
    BCP lane and the RCP direction) are assigned so the existing triangulation and
    seam selector order them correctly."""
    out=[]
    if not isinstance(rcp_guidance,dict) or not paths or len(paths)<3:
        return out
    if not bool(getattr(args,"ias_rcp_hole_fill",True)):
        return out
    K=max(2,int(getattr(args,"ias_rcp_hole_fill_lanes_per_side",12)))
    center=np.asarray(center,float); u=np.asarray(u,float); v=np.asarray(v,float)
    ang=np.mod(np.asarray(launch_angles,float),2.0*np.pi)
    P=[np.asarray(p,float) for p in paths]
    for item in (rcp_guidance.get("associated_rcps") or []):
        try:
            if item.get("position") is None:
                continue
            c=np.asarray(item["position"],float)
            if float(item.get("distance",1e9))>float(getattr(args,"ias_rcp_hole_fill_max_rcp_distance",4.5)):
                continue
            dmins=np.asarray([float(np.min(np.linalg.norm(p-c[None,:],axis=1))) for p in P])
            if float(dmins.min())>1.5:
                continue      # this RCP does not bound this sheet
            dcb=c-center
            th_rcp=float(np.arctan2(float(dcb@v),float(dcb@u)))%(2.0*np.pi)
            _,_,hc,_=field.derivatives(np.asarray([c],float))
            ev,evec=np.linalg.eigh(np.asarray(hc[0],float))
            if not (ev[0]<0.0<ev[1]):
                continue      # not a (3,+1) point
            e3=evec[:,0]
            e_in=(center-c)-float((center-c)@e3)*e3
            if float(np.linalg.norm(e_in))<1e-8:
                continue
            e_in=e_in/float(np.linalg.norm(e_in))
            rel_ang=(ang-th_rcp+np.pi)%(2.0*np.pi)-np.pi
            neigh=[]
            below=np.flatnonzero(rel_ang<0.0); above=np.flatnonzero(rel_ang>0.0)
            if len(below): neigh.append(int(below[np.argmax(rel_ang[below])]))
            if len(above): neigh.append(int(above[np.argmin(rel_ang[above])]))
            seeds=[]; meta=[]; seam_sides=[]
            for li in neigh:
                L=P[li]; rel=L-c[None,:]; r=np.linalg.norm(rel,axis=1)
                k0=int(np.argmin(r)); r_hole=float(r[k0])
                _dbg=f"lane={li} theta={float(ang[li]):.6f} rel={float(rel_ang[li]):.3e} r_hole={r_hole:.4f}"
                sigma=float(np.sign(float(rel[-1]@e3)))
                if sigma==0.0:
                    log(f"IAS RCP hole fill side skipped (sigma=0): {_dbg}","WARN"); continue
                seam_sides.append((sigma,float(rel_ang[li])))
                if r_hole<float(getattr(args,"ias_rcp_hole_fill_min_hole",0.03)):
                    log(f"IAS RCP hole fill side: no synthetic lanes needed: {_dbg}","QTAIM"); continue
                rho_c=min(1.15*r_hole,0.85*float(np.linalg.norm(dcb)))
                if rho_c<=1.02*r_hole:
                    log(f"IAS RCP hole fill side skipped (rho_c={rho_c:.4f}): {_dbg}","WARN"); continue
                ko=[k for k in range(k0,len(r)) if r[k]>=rho_c]
                if not ko:
                    log(f"IAS RCP hole fill side skipped (no outbound crossing): {_dbg}","WARN"); continue
                k1=ko[0]; t=(rho_c-r[k1-1])/max(r[k1]-r[k1-1],1e-30)
                Q=rel[k1-1]+t*(rel[k1]-rel[k1-1])
                phi_out=float(np.arctan2(sigma*float(Q@e3),float(Q@e_in)))
                log(f"IAS RCP hole fill side: {_dbg} sigma={sigma:+.0f} rho_c={rho_c:.4f} phi_out={phi_out:.6f} "
                    f"end_e3={float(rel[-1]@e3):.3f}","QTAIM")
                if not (0.0<phi_out<0.5*np.pi):
                    continue
                dth=float(rel_ang[li])     # signed angle lane - rcp
                for k in range(1,K+1):
                    g=10.0**(-3.0*k/K)
                    phi=0.5*np.pi-(0.5*np.pi-phi_out)*g
                    seeds.append(c+rho_c*(np.cos(phi)*e_in+sigma*np.sin(phi)*e3))
                    meta.append({"lane":li,"phi":phi,"g":g,"theta":(th_rcp+dth*g*(1.0-1e-6))%(2.0*np.pi),
                                 "r_hole":r_hole,"rho_c":rho_c,"sigma":sigma})
            # Exact seam lanes: BCP->RCP separatrix (ascent from c + delta*e_in) joined to the
            # RCP unstable line on each side (descent from c + delta*sigma*e3).  Neighbouring
            # sheets of the ring then share the seam line itself and leave no gap along it.
            _dlt=float(getattr(args,"ias_rcp_seam_lane_offset",1.0e-3))
            for _sg,_dth in seam_sides:
                seeds.append(c+_dlt*_sg*e3)
                meta.append({"lane":-1,"phi":0.5*np.pi,"g":0.0,"theta":(th_rcp+_dth*1.0e-6)%(2.0*np.pi),
                             "r_hole":0.0,"rho_c":0.0,"sigma":_sg,"seam_lane":True})
            if not seeds:
                continue
            S=np.asarray(seeds,float)
            desc,drec=_ias_trace_paths_batch_outward(field,S,args,envelope,step,maxsteps,
                                                     target_radius=target_radius,target_nuclei=pair_nuclei)
            # ascent (normalized-gradient RK4) back to the BCP
            h=float(getattr(args,"ias_rcp_hole_fill_ascent_step",0.005))
            X=S.copy()
            for _j,_md in enumerate(meta):
                if _md.get("seam_lane"):
                    X[_j]=c+_dlt*e_in
            trails=[[x.copy()] for x in X]; active=np.ones(len(X),bool)
            dprev=np.linalg.norm(X-center[None,:],axis=1); grow=np.zeros(len(X),int)
            stop_r=max(2.0*float(r0),0.01)
            def _dir(Y):
                _,gg=_ias_gradient_values(field,Y,args); gg=np.asarray(gg,float)
                return gg/np.maximum(np.linalg.norm(gg,axis=1)[:,None],1e-300)
            for _it in range(int(getattr(args,"ias_rcp_hole_fill_ascent_max_steps",2000))):
                ia=np.flatnonzero(active)
                if not len(ia):
                    break
                Y=X[ia]
                k1=_dir(Y); k2=_dir(Y+0.5*h*k1); k3=_dir(Y+0.5*h*k2); k4=_dir(Y+h*k3)
                Y=Y+h*(k1+2*k2+2*k3+k4)/6.0
                X[ia]=Y
                dn=np.linalg.norm(Y-center[None,:],axis=1)
                for jj,gi in enumerate(ia):
                    trails[gi].append(Y[jj].copy())
                grow[ia]=np.where(dn>dprev[ia],grow[ia]+1,0); dprev[ia]=dn
                done=(dn<stop_r)|(grow[ia]>=20)
                active[ia[done]]=False
            for j,(md,dp,dr) in enumerate(zip(meta,desc,drec)):
                tr=np.asarray(trails[j],float)
                dend=float(np.linalg.norm(tr[-1]-center))
                if dend>float(getattr(args,"ias_rcp_hole_fill_join_tol",0.15)):
                    log(f"IAS RCP hole fill lane rejected: join_distance={dend:.4f} phi={md['phi']:.6f}","WARN")
                    continue      # left the sheet before reaching the BCP
                dp=np.asarray(dp,float)
                if dp.ndim!=2 or len(dp)<2 or not np.all(np.isfinite(dp)):
                    continue
                th=float(md["theta"])
                launch=center+float(r0)*(np.cos(th)*u+np.sin(th)*v)
                if md.get("seam_lane"):
                    # The two seam lanes coincide up to the RCP; a 1e-5 bohr shift along
                    # +/-e3 keeps their vertices distinct (mesh duplicate tolerance 1e-8)
                    # without moving the represented surface measurably.
                    _sh=float(md["sigma"])*float(getattr(args,"ias_rcp_seam_lane_split",1.0e-5))*e3
                    lane=np.vstack([launch[None,:]+_sh,tr[::-1]+_sh,(c+_sh)[None,:],dp])
                else:
                    lane=np.vstack([launch[None,:],tr[::-1],dp[1:]])
                rec=dict(dr) if isinstance(dr,dict) else {}
                arc=float(np.sum(np.linalg.norm(np.diff(lane,axis=0),axis=1)))
                rec.update({"trajectory_origin":("RCP_SEAM_LANE" if md.get("seam_lane") else "RCP_HOLE_FILL"),"rcp_index":int(item.get("rcp_index",-1)),
                            "rcp_hole_fill_phi":float(md["phi"]),"rcp_hole_fill_g":float(md["g"]),
                            "rcp_hole_radius_before":float(md["r_hole"]),"rcp_circle_radius":float(md["rho_c"]),
                            "rcp_closest_distance":float(np.min(np.linalg.norm(lane-c[None,:],axis=1))),
                            "ascent_join_distance":dend,"arc":arc,"steps":int(len(lane)-1),
                            "adaptive_base_sector":int(md["lane"]),"adaptive_generation":99})
                out.append((th,lane,rec))
                log(f"IAS RCP hole fill lane: theta={th:.6f} g={md['g']:.3e} end_e3={float((lane[-1]-c)@e3):.3f} "
                    f"rcp_closest={rec['rcp_closest_distance']:.4f} join={dend:.4f} term={rec.get('termination')}","QTAIM")
        except Exception as exc:
            log(f"IAS RCP hole fill skipped for one RCP: {type(exc).__name__}: {exc}","WARN")
    return out


def _qtaim_spline_densify_path(path, nmin):
    """densify an error-controlled (DP54) gradient path to at least ``nmin``
    nodes with a not-a-knot cubic spline in arclength (O(h^4); every ODE node kept).
    DP54 takes large accurate steps, so the raw node count can be far below the
    finite-domain radial sampling target that was written for fixed-step RK2."""
    arr=np.asarray(path,float)
    if arr.ndim!=2 or len(arr)>=int(nmin) or len(arr)<2:
        return arr
    ss=np.concatenate(([0.0],np.cumsum(np.linalg.norm(np.diff(arr,axis=0),axis=1))))
    keep=np.concatenate(([True],np.diff(ss)>1.0e-12))
    if int(np.count_nonzero(keep))<4 or ss[-1]<=1.0e-12:
        return arr
    from scipy.interpolate import CubicSpline as _CSpl
    cs=_CSpl(ss[keep],arr[keep],axis=0,bc_type="not-a-knot")
    snew=np.union1d(ss[keep],np.linspace(0.0,float(ss[keep][-1]),int(nmin)))
    snew=snew[np.concatenate(([True],np.diff(snew)>1.0e-12))]
    out=cs(snew)
    out[0]=arr[0]; out[-1]=arr[keep][-1]
    return out


def _qtaim_dp54_spline_densify_paths(paths, nlev, args):
    """Resample short DP54 gradient paths to a common number of levels with a spline.

    The IAS triangulation joins point k of neighbouring paths, so all paths need the
    same number of samples; DP54 takes adaptive steps and is resampled here.
    """
    if (str(getattr(args,"ias_gradient_path_integrator","")).lower()=="dp54"
            and bool(getattr(args,"ias_path_spline_resampling",True))
            and paths and min(len(q) for q in paths)<int(nlev)):
        return [_qtaim_spline_densify_path(q,int(nlev)) for q in paths]
    return paths


def _qtaim_rcp_seam_excluded_gap_intervals(terminals, launch_angles, max_spacing, remaining_budget,
                                           rcp_guidance=None, exclusion_cells=1.5, fixed_mask=None,
                                           seam_fraction=0.25):
    """over-spaced IAS intervals on exactly the domain measured by
    ``_qtaim_rcp_adaptive_endpoint_gap_metric`` (same ordering, same RCP-seam exclusion),
    worst first, at most ``remaining_budget``.  Indices refer to the input arrays."""
    E=np.asarray(terminals,float)
    A=np.mod(np.asarray(launch_angles,float).reshape(-1),2.0*np.pi)
    n=min(len(E),len(A))
    budget=max(0,int(remaining_budget))
    if n<3 or budget==0:
        return []
    E=E[:n]; A=A[:n]
    order=np.argsort(A,kind="mergesort")
    As=A[order]; Es=E[order]
    gaps=np.linalg.norm(Es-np.roll(Es,-1,axis=0),axis=1)
    mids=(As+0.5*((np.roll(As,-1)-As)%(2.0*np.pi)))%(2.0*np.pi)
    gids=[]
    if isinstance(rcp_guidance,dict):
        for x in (rcp_guidance.get("guidance_angles") or []):
            try:
                xx=float(x)%(2.0*np.pi)
                if np.isfinite(xx): gids.append(xx)
            except Exception:
                pass
    excluded=np.zeros(n,dtype=bool)
    if gids:
        sigma=max(1.0,float(exclusion_cells))*2.0*np.pi/max(n,1)
        # Inside the guidance window of each RCP only seam-like intervals are excluded:
        # the widest one (the seam, i.e. the cut edge of the final mesh) and any other
        # interval at least seam_fraction as wide (the second gap around a lane that runs
        # into the RCP, or a second seam of a cage sheet).  Moderately over-spaced
        # neighbours are ordinary surface intervals that the final spacing gate measures,
        # so they remain eligible for refinement.
        for g in gids:
            win=[i for i,mid in enumerate(mids) if abs(((float(mid)-g+np.pi)%(2.0*np.pi))-np.pi)<=sigma]
            if win:
                gw=np.asarray([float(gaps[i]) if np.isfinite(gaps[i]) else np.inf for i in win])
                for i,gi in zip(win,gw):
                    if gi>=float(seam_fraction)*float(np.max(gw)):
                        excluded[i]=True
    lim=float(max_spacing)
    # Intervals that end on an RCP hole-fill or seam lane (fixed_mask) cannot be bisected
    # in launch angle: those lanes are constructed, and their launch angle is only an
    # ordering label.
    if fixed_mask is not None:
        fm=np.asarray(fixed_mask,bool)[:n][order]
        excluded=excluded|fm|np.roll(fm,-1)
    bad=[int(i) for i in np.flatnonzero(np.isfinite(gaps)&(~excluded)&(gaps>lim+max(1.0e-12,1.0e-10*lim)))]
    bad=sorted(bad,key=lambda i:(-float(gaps[i]),i))[:budget]
    return [{"left_index":int(order[i]),"right_index":int(order[(i+1)%n]),"ordered_interval_index":int(i),
             "gap_before":float(gaps[i]),"left_angle":float(As[i]),
             "delta_angle":float((As[(i+1)%n]-As[i])%(2.0*np.pi))} for i in bad]


def _qtaim_ias_adaptive_interval_plan(
    launch_angles, path_lengths, *,
    rcp_guidance=None, sector_ids=None, sector_insertion_counts=None,
    budget_remaining=0, round_batch=16, max_per_interval=8,
    select_percentile=65.0, guidance_weight=0.20,
    first_weight=0.35, second_weight=0.45, enforce_budget=False,
    exclude_rcp_seam=False, rcp_seam_exclusion_cells=1.5,
    endpoint_positions=None, endpoint_gap_priority=False,
):
    """Cheap deterministic local controller for Proaim-like IAS insertion."""
    ang=np.asarray(launch_angles,float).reshape(-1)
    L=np.asarray(path_lengths,float).reshape(-1)
    n=int(min(len(ang),len(L)))
    if n<2 or int(budget_remaining)<=0:
        return {"status":"EMPTY","selected":[],"scores":[],"order":[],"diagnostics":{}}
    sector=np.arange(n,dtype=np.int64) if sector_ids is None else np.asarray(sector_ids,np.int64).reshape(-1)[:n]
    if len(sector)!=n:
        sector=np.arange(n,dtype=np.int64)
    counts={int(k):int(v) for k,v in (sector_insertion_counts or {}).items()}
    order=np.argsort(np.mod(ang,2.0*np.pi),kind="mergesort")
    a=np.mod(ang[order],2.0*np.pi); l=L[order]; s=sector[order]
    endpoint_gap=np.full(n,np.nan,float)
    if endpoint_positions is not None:
        try:
            EP=np.asarray(endpoint_positions,float)
            if EP.ndim==2 and EP.shape[0]>=n and EP.shape[1]==3 and np.all(np.isfinite(EP[:n])):
                EP=EP[:n][order]
                endpoint_gap=np.linalg.norm(EP-np.roll(EP,-1,axis=0),axis=1)
        except Exception:
            endpoint_gap=np.full(n,np.nan,float)
    d1=np.abs(np.roll(l,-1)-l)
    d2=0.5*(np.abs(np.roll(l,1)-2.0*l+np.roll(l,-1))
            +np.abs(l-2.0*np.roll(l,-1)+np.roll(l,-2)))
    def robust_scale(x):
        med=float(np.median(x)); mad=float(np.median(np.abs(x-med)))
        return max(mad*1.4826, med*0.10, 1e-12)
    sc1=robust_scale(d1); sc2=robust_scale(d2)
    z1=np.tanh(d1/sc1); z2=np.tanh(d2/sc2)
    gids=[]
    if isinstance(rcp_guidance,dict):
        gids=[float(x)%(2.0*np.pi) for x in (rcp_guidance.get("guidance_angles") or [])
              if x is not None and np.isfinite(float(x))]
    rcp_score=np.zeros(n,float)
    if gids:
        mids=(a+0.5*((np.roll(a,-1)-a)%(2.0*np.pi)))%(2.0*np.pi)
        sigma=max(4.0*np.pi/max(n,1),1e-12)
        for q,mid in enumerate(mids):
            dd=min(abs(((mid-ga+np.pi)%(2.0*np.pi))-np.pi) for ga in gids)
            rcp_score[q]=np.exp(-0.5*(dd/sigma)**2)
    gw=float(np.clip(float(guidance_weight),0.0,1.0))
    w1=max(float(first_weight),0.0); w2=max(float(second_weight),0.0)
    nw=max(w1+w2,1e-12)
    base_difficulty=((1.0-gw)*w1/nw)*z1+((1.0-gw)*w2/nw)*z2+gw*rcp_score
    endpoint_gap_score=np.zeros(n,float)
    endpoint_gap_scale=None
    if bool(endpoint_gap_priority) and np.any(np.isfinite(endpoint_gap)):
        finite_gap=endpoint_gap[np.isfinite(endpoint_gap)]
        gmed=float(np.median(finite_gap)); gmad=float(np.median(np.abs(finite_gap-gmed)))
        endpoint_gap_scale=max(gmad*1.4826,gmed*0.10,1e-12)
        # Do not use tanh(gap/scale): with a 2.21-bohr defect and ~0.02-bohr
        # local spacing that map saturates and loses the rank ordering.  A logarithmic
        # ratio preserves the distinction while remaining dimensionless and bounded in
        # practice by the observed finite gap range.
        gap_den=max(gmed,endpoint_gap_scale,1e-12)
        endpoint_gap_score=np.log1p(np.maximum(endpoint_gap,0.0)/gap_den)
    difficulty=base_difficulty.copy()
    pct=float(np.clip(float(select_percentile),0.0,100.0))
    candidates=[]
    excluded_count=0
    seam_exclusion=[]
    if bool(exclude_rcp_seam) and gids:
        cells=max(1.0,float(rcp_seam_exclusion_cells))
        sigma=cells*2.0*np.pi/max(n,1)
        mids0=(a+0.5*((np.roll(a,-1)-a)%(2.0*np.pi)))%(2.0*np.pi)
        for _k,_mid in enumerate(mids0):
            dd=min(abs(((float(_mid)-ga+np.pi)%(2.0*np.pi))-np.pi) for ga in gids)
            if dd <= sigma:
                seam_exclusion.append(int(_k))
    seam_exclusion_set=set(seam_exclusion)
    if bool(endpoint_gap_priority) and endpoint_gap_scale is not None:
        eligible_mask=np.ones(n,dtype=bool)
        if seam_exclusion_set:
            eligible_mask[np.asarray(sorted(seam_exclusion_set),dtype=np.int64)]=False
        difficulty=(0.25*base_difficulty)+(0.75*endpoint_gap_score)
        difficulty[~eligible_mask]=-np.inf
    finite=difficulty[np.isfinite(difficulty)]
    threshold=float(np.percentile(finite,pct)) if len(finite) else 0.0
    for k in range(n):
        j=(k+1)%n
        if k in seam_exclusion_set:
            excluded_count += 1
            continue
        ls=int(s[k]); rs=int(s[j])
        available=[x for x in (ls,rs) if counts.get(x,0)<int(max_per_interval)]
        if not available:
            continue
        chosen=min(available,key=lambda x:(counts.get(x,0),x))
        mids=(a[k]+0.5*((a[j]-a[k])%(2.0*np.pi)))%(2.0*np.pi)
        candidates.append({
            "i":int(order[k]),"j":int(order[j]),"ordered_i":int(k),"ordered_j":int(j),
            "angle_left":float(a[k]),"angle_right":float(a[j]),"angle_mid":float(mids),
            "score":float(difficulty[k]),"first_jump":float(d1[k]),
            "second_variation":float(d2[k]),
            "endpoint_gap":(float(endpoint_gap[k]) if np.isfinite(endpoint_gap[k]) else None),
            "endpoint_gap_score":float(endpoint_gap_score[k]),
            "base_sector":int(chosen),
        })
    candidates.sort(key=lambda x:(-x["score"],x["angle_mid"],x["ordered_i"]))
    selected=[c for c in candidates if c["score"]>=threshold]
    if enforce_budget and len(selected)<min(int(round_batch),int(budget_remaining)):
        seen={(c["i"],c["j"]) for c in selected}
        for c in candidates:
            key=(c["i"],c["j"])
            if key not in seen:
                selected.append(c); seen.add(key)
                if len(selected)>=min(int(round_batch),int(budget_remaining)):
                    break
    selected=selected[:min(int(round_batch),int(budget_remaining))]
    return {
        "status":"PASS" if selected else "STOP",
        "selected":selected,
        "scores":[float(x) for x in difficulty.tolist()],
        "order":[int(x) for x in order.tolist()],
        "diagnostics":{
            "difficulty_threshold":threshold,"first_scale":float(sc1),"second_scale":float(sc2),
            "rcp_guidance_count":len(gids),"candidate_count":len(candidates),
            "eligible_count":len(selected),"n_paths":n,
            "endpoint_gap_priority_enabled":bool(endpoint_gap_priority and endpoint_gap_scale is not None),
            "endpoint_gap_scale":(float(endpoint_gap_scale) if endpoint_gap_scale is not None else None),
            "endpoint_gap_max":(float(np.nanmax(endpoint_gap)) if np.any(np.isfinite(endpoint_gap)) else None),
            "endpoint_gap_nonfinite_count":int(np.count_nonzero(~np.isfinite(endpoint_gap))),
            "rcp_seam_exclusion_enabled":bool(exclude_rcp_seam),
            "rcp_seam_exclusion_cells":float(rcp_seam_exclusion_cells),
            "rcp_seam_excluded_intervals":int(excluded_count),
        },
    }


def _qtaim_repair_degenerate_side_quad_diagonals(
    vertices, triangles, ntheta, nlev, periodic_closed=True, cut_edge_index=None,
    zero_tol=1e-14,
):
    """Repair only demonstrably valid degenerate side-strip quads.

    This is a topology-preserving numerical repair, not an acceptance relaxation.
    The BCP fan is never modified.  Only the diagonal of an existing side quad may
    change, and only when both replacement triangles are finite, strictly above the
    same zero-area tolerance, and consistently oriented.

    The function is deliberately forensic: every candidate and every failed reason
    is recorded so a downstream topology failure cannot hide the actual local root
    cause.  Python work is limited to the small candidate set; candidate detection
    remains vectorized.
    """
    V=np.asarray(vertices,float)
    T=np.asarray(triangles,np.int32).copy()
    n=int(max(0,ntheta)); levels=int(max(0,nlev))
    edges=_ias_ring_edge_indices(n,bool(periodic_closed),cut_edge_index)
    fan_count=len(edges)
    base={
        "status":"INVALID_INPUT","repaired":0,"candidates":0,"unresolved":0,
        "records":[],"unresolved_records":[],"candidate_records":[],
        "fan_candidates":0,"side_candidates":0,"repair_revision":"v2"
    }
    if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3:
        return T,base
    if n<2 or levels<2 or not edges:
        base["status"]="NO_SIDE_QUADS"
        return T,base

    qcount=min((levels-1)*len(edges), max(0,(len(T)-fan_count)//2))
    if qcount<=0:
        base["status"]="NO_SIDE_QUADS"
        return T,base

    side=T[fan_count:fan_count+2*qcount].reshape(qcount,2,3)
    P=V[side]
    cr=np.cross(P[:,:,1]-P[:,:,0],P[:,:,2]-P[:,:,0])
    area2=np.linalg.norm(cr,axis=2)
    bad=(~np.isfinite(area2)) | (area2<=float(zero_tol))
    candidate_q=np.flatnonzero(np.any(bad,axis=1))

    repaired=0
    unresolved=0
    records=[]
    unresolved_records=[]
    candidate_records=[]

    for qnp in candidate_q.tolist():
        q=int(qnp)
        i0=fan_count+2*q
        i1=i0+1
        t1=T[i0].copy(); t2=T[i1].copy()
        rec={
            "side_quad":q,
            "radial_level":int(q//len(edges)),
            "ring_edge_position":int(q%len(edges)),
            "triangle_indices":[int(i0),int(i1)],
            "old_triangles":[t1.astype(int).tolist(),t2.astype(int).tolist()],
            "old_area2":[float(area2[q,0]),float(area2[q,1])],
        }
        candidate_records.append(rec)

        if int(t1[0])!=int(t2[0]) or int(t1[2])!=int(t2[1]):
            rec["reason"]="CONNECTIVITY_PATTERN_MISMATCH"
            unresolved+=1
            unresolved_records.append(rec)
            continue

        a,b,c=int(t1[0]),int(t1[1]),int(t1[2])
        d=int(t2[2])
        cur1=float(area2[q,0]); cur2=float(area2[q,1])

        if not (np.isfinite(cur1) and np.isfinite(cur2)):
            rec["reason"]="NONFINITE_CURRENT_AREA"
            unresolved+=1
            unresolved_records.append(rec)
            continue

        alt1=np.asarray([a,b,d],np.int32)
        alt2=np.asarray([b,c,d],np.int32)

        def tri_cross_idx(tr):
            p0,p1,p2=V[int(tr[0])],V[int(tr[1])],V[int(tr[2])]
            return np.cross(p1-p0,p2-p0)

        n_alt=np.asarray([tri_cross_idx(alt1),tri_cross_idx(alt2)],float)
        alt_area2=np.linalg.norm(n_alt,axis=1)
        rec["replacement_triangles"]=[alt1.astype(int).tolist(),alt2.astype(int).tolist()]
        rec["replacement_area2"]=[float(x) if np.isfinite(x) else None for x in alt_area2]

        if (not np.all(np.isfinite(alt_area2)) or
            np.any(alt_area2<=float(zero_tol))):
            rec["reason"]="ALTERNATIVE_DIAGONAL_DEGENERATE"
            unresolved+=1
            unresolved_records.append(rec)
            continue

        ref=cr[q,0] if cur1>float(zero_tol) else cr[q,1]
        refn=float(np.linalg.norm(ref))
        if refn<=float(zero_tol):
            rec["reason"]="NO_NONDEGENERATE_ORIENTATION_REFERENCE"
            unresolved+=1
            unresolved_records.append(rec)
            continue

        align1=float(np.dot(n_alt[0],ref)/(alt_area2[0]*refn))
        align2=float(np.dot(n_alt[1],ref)/(alt_area2[1]*refn))
        rec["normal_alignment"]=[align1,align2]

        if not (np.isfinite(align1) and np.isfinite(align2) and
                align1>1e-8 and align2>1e-8):
            rec["reason"]="ALTERNATIVE_ORIENTATION_INCONSISTENT"
            unresolved+=1
            unresolved_records.append(rec)
            continue

        T[i0]=alt1; T[i1]=alt2
        repaired+=1
        rec["reason"]="REPAIRED_TOPOLOGY_PRESERVING_DIAGONAL_FLIP"
        rec["diagonal_flip"]=True
        records.append(rec)

    status="PASS" if unresolved==0 else "PARTIAL"
    side_candidates=int(len(candidate_q))
    return T,{
        "status":status,
        "repaired":int(repaired),
        "candidates":int(len(candidate_q)),
        "unresolved":int(unresolved),
        "records":records,
        "unresolved_records":unresolved_records,
        "candidate_records":candidate_records,
        "fan_candidates":0,
        "side_candidates":side_candidates,
        "repair_revision":"v2",
        "zero_tol":float(zero_tol),
    }


def _build_bcp_seeded_ias_meshes_serial(field,mol,cps,args):
    """Construct initial IAS patches from BCP-centered normalized-gradient paths.

    QTAIM-only acceleration: the historical implementation followed every BCP-ring
    path with scalar field calls.  The mathematical path definition and the final
    BCP-fan/strip topology are unchanged; the existing vectorized geometric-RK2 IAS
    engine is used for the 32 (or configured) ring lanes as one batch.
    """
    meshes=[]; bpts=[]; bpairs=[]; blo=[]; bhi=[]
    fidelity=bool(getattr(args,'qtaim_aimall_observable_fidelity',True))
    envelope=float(getattr(args,'ias_proaim_infinite_density_rho_cutoff',1e-10) if fidelity else getattr(args,'ias_envelope_rho_tol',1e-3))
    seed_theta=int(getattr(args,'ias_proaim_initial_trajectories',83)) if fidelity else int(getattr(args,'ias_bcp_ring_points',32))
    nlevels=max(8,int(getattr(args,'ias_min_growth_levels',12)))
    maxlevels=max(seed_theta,int(getattr(args,'ias_proaim_surface_path_max_points',600) if fidelity else getattr(args,'ias_max_growth_levels',48)))
    step=float(getattr(args,'ias_proaim_surface_path_step',2.5e-2) if fidelity else getattr(args,'grid_rk_step',0.20))
    maxsteps=max(50,int(getattr(args,'grid_max_steps',4000)))

    for cp in cps:
        if str(cp.cp_type)!='BCP' or cp.atoms is None:
            continue
        # IMMUTABLE FAMILY CARDINALITY: reset from the configured seed contract for
        # every BCP.  Never inherit the previous family's refined trajectory count.
        ntheta=max(8,seed_theta)
        pair=tuple(map(int,cp.atoms))
        center=np.asarray(cp.position,float)
        eig=np.asarray(cp.eigenvalues,float)
        vec=np.asarray(cp.eigenvectors,float)
        if eig.shape!=(3,) or vec.shape!=(3,3):
            continue

        pos=int(np.argsort(eig)[-1])
        neg=[k for k in range(3) if k!=pos]
        w=vec[:,pos]/max(np.linalg.norm(vec[:,pos]),1e-30)
        u=vec[:,neg[0]]/max(np.linalg.norm(vec[:,neg[0]]),1e-30)
        v=vec[:,neg[1]]/max(np.linalg.norm(vec[:,neg[1]]),1e-30)
        r0=min(
            max(2.5e-3,float(getattr(args,'ias_bcp_ring_radius',0.0025) if fidelity else getattr(args,'ias_bcp_ring_radius',0.05))),
            0.25*float(getattr(args,'ias_target_spacing',0.35))
        )
        angular=_ias_bcp_angular_parameters(np.asarray(eig)[neg],args)
        starts=np.asarray([
            center+r0*(np.cos(th)*u+np.sin(th)*v)
            for th in _ias_bcp_angles(ntheta,angular)
        ],float)

        pair_nuclei=np.asarray(
            [np.asarray(mol.atom_coord(int(pair[0])),float),
             np.asarray(mol.atom_coord(int(pair[1])),float)],
            float,
        )
        _domain_contract=_qtaim_authoritative_domain_contract(args)
        ias_target_input_radius=float(_domain_contract["R_IAS_target"])
        r_work_radius=float(_domain_contract["R_work"])
        path_target_radius=_qtaim_ias_path_target_policy(args,ias_target_input_radius,mol)
        t0=time.perf_counter()
        paths,trace_records=_ias_trace_paths_batch_outward(
            field,starts,args,envelope,step,maxsteps,
            target_radius=path_target_radius,target_nuclei=pair_nuclei
        )
        trace_wall=time.perf_counter()-t0

        if len(paths)!=len(starts):
            raise RuntimeError(
                f"IAS BCP batched path cardinality failure: pair={pair} "
                f"starts={len(starts)} paths={len(paths)}"
            )
        if len(paths)==0:
            continue

        # Keep path records paired with their trajectory for every subsequent
        # reorder/insertion.  Coverage certificates are scientific records, not
        # merely aggregate counters; losing this pairing makes an 83->166
        # observable refinement appear uncovered even when every new lane reached
        # a valid natural terminal event.
        valid_paths=[]
        valid_records=[]
        invalid_indices=[]
        for k,path in enumerate(paths):
            arr=np.asarray(path,float)
            rec=trace_records[k] if k < len(trace_records) else {
                "path_index": int(k+1),
                "termination": "UNKNOWN",
            }
            if arr.ndim==2 and arr.shape[1]==3 and len(arr)>=2 and np.all(np.isfinite(arr)):
                valid_paths.append(arr)
                valid_records.append(dict(rec))
            else:
                invalid_indices.append(int(k))
                valid_paths.append(None)
                valid_records.append(dict(rec))

        # Rare lane-local failure: use the existing scalar QTAIM reference integrator
        # ONLY for the failed lanes.  Never fabricate an IAS segment from a direction
        # guess, because a synthetic lane could create a false separatrix.
        if invalid_indices:
            retry_starts=starts[np.asarray(invalid_indices,np.int32)]
            retry_paths,retry_records=_ias_trace_paths_scalar_reference(
                field,retry_starts,args,envelope,step,maxsteps,
                target_radius=path_target_radius,target_nuclei=pair_nuclei
            )
            for ridx,(kk,pp) in enumerate(zip(invalid_indices,retry_paths)):
                arr=np.asarray(pp,float)
                if arr.ndim==2 and arr.shape[1]==3 and len(arr)>=2 and np.all(np.isfinite(arr)):
                    valid_paths[kk]=arr
                    if ridx < len(retry_records):
                        valid_records[kk]=dict(retry_records[ridx])
            for kk in invalid_indices:
                if valid_paths[kk] is None:
                    raise RuntimeError(
                        f"IAS BCP path lane unresolved after vectorized+scalar fallback: "
                        f"pair={pair} lane={kk}"
                    )
            log(
                f"IAS BCP path batch scalar recovery: pair={pair} "
                f"lanes={len(invalid_indices)}/{len(starts)}",
                "QTAIM"
            )
        invalid_lanes=len(invalid_indices)

        inserted_total=0
        insertion_rounds=0
        insertion_before=0.0
        insertion_after=0.0
        adaptive_interval_counts={}
        adaptive_selected_intervals=[]
        adaptive_round_diagnostics=[]
        adaptive_trace_wall=0.0
        insertion_mode="NONE"
        path_family_forensics={"schema":"qtaim-ias-path-family-forensics-v1","status":"NOT_RUN","diagnostic_only":True}
        _guidance_cps=getattr(args,"_qtaim_ias_global_cps",None)
        if not isinstance(_guidance_cps,(list,tuple)) or not _guidance_cps:
            _guidance_cps=cps
        rcp_guidance=_qtaim_ias_rcp_bcp_guidance(_guidance_cps,cp,u,v,w)
        rcp_conditioned=bool(rcp_guidance.get("rcp_conditioned",False))
        rcp_special_guidance=_qtaim_ias_rcp_special_guidance_records(rcp_guidance,ntheta)
        rcp_special_geometry=[]
        rcp_special_geometry_summary={"status":"NOT_REQUESTED","requested":0,"returned":0}
        # Bind before any adaptive ordering logic can inspect the mode. The special
        # closed-seam mode becomes active only after the unique special paths have
        # been merged below.
        rcp_special_seam_mode="NONE"
        if fidelity and rcp_conditioned and rcp_special_guidance:
            _rcp_lookup={}
            for _ci,_cpcp in enumerate(_guidance_cps or []):
                if str(getattr(_cpcp,"cp_type",""))=="RCP":
                    try:
                        _rcp_lookup[int(_ci)]=np.asarray(getattr(_cpcp,"position"),float)
                    except Exception:
                        pass
            rcp_special_geometry,rcp_special_geometry_summary=_qtaim_ias_trace_rcp_special_geometry(
                field,rcp_special_guidance,center,u,v,args,envelope,step,maxsteps,
                target_radius=path_target_radius,target_nuclei=pair_nuclei,rcp_lookup=_rcp_lookup
            )
            log(
                f"IAS RCP-special geometry: pair={pair} records={len(rcp_special_geometry)} "
                f"requested={len(rcp_special_guidance)} "
                f"closest_rcp_min={rcp_special_geometry_summary.get('closest_rcp_distance_min')} "
                f"closest_rcp_max={rcp_special_geometry_summary.get('closest_rcp_distance_max')} "
                f"status={rcp_special_geometry_summary.get('status')} ",
                "QTAIM" if rcp_special_geometry_summary.get("status")=="PASS" else "WARN",
            )
        adaptive_enabled=bool(
            fidelity and
            getattr(args,"ias_proaim_adaptive_refinement_enabled",True)
        )
        if fidelity and len(valid_paths)==ntheta:
            target_surface_spacing=float(getattr(args,'ias_proaim_max_surface_trajectory_spacing',0.30))
            insertion_limit=int(getattr(args,'ias_proaim_micro_insertion_limit',167))
            if ntheta>insertion_limit:
                raise RuntimeError(
                    f"AIMAll observable Proaim seed family exceeds micro-insertion safety ceiling "
                    f"pair={pair}: initial={ntheta} limit={insertion_limit}"
                )
            launch_vec=np.asarray([p[0]-center for p in valid_paths],float)
            launch_ang=np.arctan2(launch_vec@v,launch_vec@u)
            if rcp_special_seam_mode=="AIMALL_RCP_SPECIAL_3PATH_CLOSED_SEAM":
                # Re-order all paths in one unwrapped coordinate centered on the RCP.
                # This preserves the 2pi seam neighborhood instead of splitting it by a
                # modulo sort. Special paths are physical here; the serialized duplicate
                # is deliberately not included in valid_paths.
                seam_theta=float(next(iter(rcp_guidance.get("guidance_angles") or [0.0])))
                _unwrapped=[]
                for j,(p,a0,rrec) in enumerate(zip(valid_paths,launch_ang,valid_records)):
                    aa=seam_theta+((float(a0)%(2.0*np.pi)-seam_theta)%(2.0*np.pi))
                    _unwrapped.append((aa,j,p,rrec))
                _unwrapped.sort(key=lambda x:(float(x[0]),str(x[3].get("record_type","")) if isinstance(x[3],dict) else "",int(x[1])))
                valid_paths=[x[2] for x in _unwrapped]
                valid_records=[x[3] for x in _unwrapped]
                launch_ang=np.asarray([float(np.mod(x[0],2.0*np.pi)) for x in _unwrapped],float)
                launch_order=np.arange(len(valid_paths),dtype=np.int32)
            else:
                launch_order=np.argsort(np.mod(launch_ang,2.0*np.pi),kind='mergesort')
                valid_paths=[valid_paths[int(i)] for i in launch_order]
                valid_records=[valid_records[int(i)] for i in launch_order]
            # IMPORTANT: launch_angles are indexed by the final path order.  The
            # previous implementation sorted paths/records but left launch_ang in
            # the pre-sort order, so RCP guidance could be compared against the
            # wrong trajectory index.  Preserve the exact path-angle permutation.
            launch_ang=np.asarray(launch_ang[launch_order],float)
            for _si,_rec in enumerate(valid_records):
                _rec["trajectory_origin"]="SEED"
                _rec["adaptive_base_sector"]=int(_si)
                _rec["adaptive_generation"]=0
            path_family_forensics=_qtaim_ias_path_family_forensics(
                valid_paths, center, launch_angles=launch_ang, rcp_conditioned=rcp_conditioned
            )
            if path_family_forensics.get("suspects"):
                log(
                    f"IAS path-family suspect: pair={pair} "
                    f"status={path_family_forensics.get('status')} "
                    f"suspects={path_family_forensics.get('suspects')} "
                    f"endpoint_gap={path_family_forensics.get('endpoint_gap',{})}",
                    "WARN",
                )
            terminals=np.asarray([p[-1] for p in valid_paths],float)
            insertion_before,_insertion_before_meta=_qtaim_rcp_adaptive_endpoint_gap_metric(
                terminals,launch_ang,rcp_guidance=rcp_guidance,
                exclusion_cells=float(getattr(args,"ias_proaim_rcp_seam_exclusion_cells",1.5))
            )

            if adaptive_enabled and rcp_conditioned:
                insertion_mode="ADAPTIVE_SELECTED_INTERVALS"
                # RCP-bearing surfaces are refined directly from the 83 seed intervals.
                # The observable 96 insertion budget is a calibrated benchmark target;
                # the controller remains local, sparse and bounded rather than imposing 166.
                budget=int(getattr(args,"ias_proaim_rcp_adaptive_insert_budget",96))
                # ``insertion_limit`` is an insertion-count ceiling, not a total-path
                # ceiling.  With the benzene oracle the physical fan is 83+96=179
                # trajectories, plus 4 non-triangulated RCP seam/guidance records
                # giving the observable total 183.  Clamping by (limit-len(seed))
                # would incorrectly reduce the 96 benchmark budget to 84.
                budget=max(0,min(budget,insertion_limit))
                round_batch=max(1,int(getattr(args,"ias_proaim_rcp_adaptive_round_batch",16)))
                max_per_interval=max(1,int(getattr(args,"ias_proaim_rcp_adaptive_max_per_interval",8)))
                percentile=float(getattr(args,"ias_proaim_rcp_adaptive_select_percentile",65.0))
                guidance_weight=float(getattr(args,"ias_proaim_rcp_adaptive_guidance_weight",0.20))
                first_weight=float(getattr(args,"ias_proaim_rcp_adaptive_difficulty_weight_first",0.35))
                second_weight=float(getattr(args,"ias_proaim_rcp_adaptive_difficulty_weight_second",0.45))
                enforce_budget=bool(
                    getattr(args,"ias_proaim_rcp_adaptive_enforce_observable_budget",True)
                    and fidelity
                    and bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
                )
                sector_counts={}
                rcp_no_progress_stop=False
                rcp_last_gap=float(insertion_before)
                while inserted_total<budget:
                    launch_vec=np.asarray([p[0]-center for p in valid_paths],float)
                    launch_ang=np.arctan2(launch_vec@v,launch_vec@u)
                    path_arcs=np.asarray([
                        float(rec.get("arc",np.sum(np.linalg.norm(np.diff(np.asarray(path,float),axis=0),axis=1))))
                        for path,rec in zip(valid_paths,valid_records)
                    ],float)
                    sector_ids=np.asarray([
                        int(rec.get("adaptive_base_sector",idx))
                        for idx,rec in enumerate(valid_records)
                    ],np.int64)
                    plan=_qtaim_ias_adaptive_interval_plan(
                        launch_ang,path_arcs,rcp_guidance=rcp_guidance,
                        sector_ids=sector_ids,sector_insertion_counts=sector_counts,
                        budget_remaining=int(budget-inserted_total),
                        round_batch=round_batch,max_per_interval=max_per_interval,
                        select_percentile=percentile,guidance_weight=guidance_weight,
                        first_weight=first_weight,second_weight=second_weight,
                        enforce_budget=enforce_budget,
                        exclude_rcp_seam=bool(rcp_conditioned),
                        rcp_seam_exclusion_cells=float(getattr(args,"ias_proaim_rcp_seam_exclusion_cells",1.5)),
                        endpoint_positions=np.asarray([p[-1] for p in valid_paths],float),
                        endpoint_gap_priority=bool(
                            rcp_conditioned and
                            fidelity and
                            bool(getattr(args,"ias_proaim_rcp_adaptive_endpoint_gap_priority",True))
                        ),
                    )
                    selected=list(plan.get("selected",[]))
                    adaptive_round_diagnostics.append(dict(plan.get("diagnostics",{})))
                    if not selected:
                        if enforce_budget and inserted_total < budget:
                            raise RuntimeError(
                                f"AIMAll-observable Proaim insertion controller exhausted eligible intervals "
                                f"before its benchmark budget: pair={pair} inserted={inserted_total} budget={budget}"
                            )
                        break
                    new_starts=[]
                    candidate_meta=[]
                    for cand in selected:
                        i=int(cand["i"]); j=int(cand["j"])
                        d=(valid_paths[i][0]-center)+(valid_paths[j][0]-center)
                        nd=float(np.linalg.norm(d))
                        if nd<=1e-14:
                            raise RuntimeError(
                                f"AIMAll observable Proaim adaptive midpoint unresolved "
                                f"pair={pair} lanes={i},{j}"
                            )
                        new_starts.append(center+r0*d/nd)
                        candidate_meta.append(cand)
                    t_ad=time.perf_counter()
                    new_paths,new_records=_ias_trace_paths_batch_outward(
                        field,np.asarray(new_starts,float),args,envelope,step,maxsteps,
                        target_radius=path_target_radius,target_nuclei=pair_nuclei
                    )
                    adaptive_trace_wall+=time.perf_counter()-t_ad
                    if len(new_paths)!=len(selected):
                        raise RuntimeError(
                            f"AIMAll observable Proaim adaptive batch cardinality failure "
                            f"pair={pair}: requested={len(selected)} returned={len(new_paths)}"
                        )
                    invalid_new=[]
                    accepted_new=[None]*len(new_paths)
                    accepted_new_records=[None]*len(new_paths)
                    for ridx,(pp,rr) in enumerate(zip(new_paths,new_records)):
                        arr=np.asarray(pp,float)
                        if arr.ndim==2 and arr.shape[1]==3 and len(arr)>=2 and np.all(np.isfinite(arr)):
                            accepted_new[ridx]=arr
                            accepted_new_records[ridx]=dict(rr) if isinstance(rr,dict) else {"path_index":int(ridx+1)}
                        else:
                            invalid_new.append(int(ridx))
                    if invalid_new:
                        retry_starts=np.asarray([new_starts[i] for i in invalid_new],float)
                        retry_paths,retry_records=_ias_trace_paths_scalar_reference(
                            field,retry_starts,args,envelope,step,maxsteps,
                            target_radius=path_target_radius,target_nuclei=pair_nuclei
                        )
                        for rridx,local_idx in enumerate(invalid_new):
                            if rridx<len(retry_paths):
                                arr=np.asarray(retry_paths[rridx],float)
                                if arr.ndim==2 and arr.shape[1]==3 and len(arr)>=2 and np.all(np.isfinite(arr)):
                                    accepted_new[local_idx]=arr
                                    accepted_new_records[local_idx]=(
                                        dict(retry_records[rridx])
                                        if rridx<len(retry_records) and isinstance(retry_records[rridx],dict)
                                        else {"path_index":int(local_idx+1)}
                                    )
                    unresolved=[i for i,x in enumerate(accepted_new) if x is None]
                    if unresolved:
                        raise RuntimeError(
                            f"AIMAll observable Proaim adaptive path lane unresolved after "
                            f"RK2+scalar fallback: pair={pair} lanes={unresolved}"
                        )
                    for ridx,cand in enumerate(candidate_meta):
                        rec=dict(accepted_new_records[ridx] or {})
                        rec["trajectory_origin"]="ADAPTIVE_INSERTION"
                        rec["adaptive_generation"]=int(insertion_rounds+1)
                        rec["adaptive_parent_interval"]=[int(cand["i"]),int(cand["j"])]
                        rec["adaptive_parent_angle"]=[float(cand["angle_left"]),float(cand["angle_right"])]
                        rec["adaptive_score"]=float(cand["score"])
                        rec["adaptive_first_jump"]=float(cand["first_jump"])
                        rec["adaptive_second_variation"]=float(cand["second_variation"])
                        rec["adaptive_base_sector"]=int(cand["base_sector"])
                        accepted_new_records[ridx]=rec
                        sid=int(cand["base_sector"])
                        sector_counts[sid]=int(sector_counts.get(sid,0))+1
                        adaptive_interval_counts[sid]=int(adaptive_interval_counts.get(sid,0))+1
                        adaptive_selected_intervals.append({
                            "round":int(insertion_rounds+1),
                            "ordered_i":int(cand["ordered_i"]),
                            "ordered_j":int(cand["ordered_j"]),
                            "base_sector":sid,
                            "score":float(cand["score"]),
                            "endpoint_gap":cand.get("endpoint_gap"),
                            "endpoint_gap_score":float(cand.get("endpoint_gap_score",0.0)),
                        })
                    valid_paths.extend([np.asarray(x,float) for x in accepted_new])
                    valid_records.extend(accepted_new_records)
                    inserted_total+=len(accepted_new)
                    insertion_rounds+=1
                    _round_launch_vec=np.asarray([p[0]-center for p in valid_paths],float)
                    _round_launch_ang=np.arctan2(_round_launch_vec@v,_round_launch_vec@u)
                    _round_terminals=np.asarray([p[-1] for p in valid_paths],float)
                    _round_gap,_round_gap_meta=_qtaim_rcp_adaptive_endpoint_gap_metric(
                        _round_terminals,_round_launch_ang,rcp_guidance=rcp_guidance,
                        exclusion_cells=float(getattr(args,"ias_proaim_rcp_seam_exclusion_cells",1.5))
                    )
                    _round_tol=max(1.0e-8,1.0e-3*max(abs(rcp_last_gap),1.0))
                    _round_improved=bool(_round_gap < rcp_last_gap-_round_tol)
                    _diag=adaptive_round_diagnostics[-1] if adaptive_round_diagnostics else {}
                    _diag.update({"endpoint_gap_before":float(rcp_last_gap),"endpoint_gap_after":float(_round_gap),
                                  "endpoint_gap_metric":"SEAM_EXCLUDED_RCP_ANGULAR_INTERVALS",
                                  "endpoint_gap_metric_meta":dict(_round_gap_meta),
                                  "endpoint_gap_improved":_round_improved,"no_progress_tolerance":float(_round_tol)})
                    rcp_last_gap=_round_gap
                    # The supplied AIMAll benzene C--C .int/.iasviz fixtures report 96
                    # inserted trajectories on each RCP-bearing surface. In observable-
                    # fidelity mode the configured insertion budget is therefore an observed
                    # benchmark cardinality, not a convergence heuristic. A non-improving
                    # endpoint-gap diagnostic cannot truncate that benchmark budget.
                    if not _round_improved:
                        if enforce_budget and inserted_total < budget:
                            _diag["no_progress_action"]="CONTINUE_TO_OBSERVABLE_BUDGET"
                        else:
                            rcp_no_progress_stop=True; _diag["stop_reason"]="NO_ENDPOINT_GAP_PROGRESS"
                    # Fail closed if the controller ever exceeds either the requested
                    # budget or the independent insertion-count safety ceiling.
                    if inserted_total>budget or inserted_total>insertion_limit:
                        raise RuntimeError(
                            f"AIMAll observable Proaim adaptive insertion budget violated "
                            f"pair={pair}: inserted={inserted_total} final_paths={len(valid_paths)} "
                            f"budget={budget} micro_limit={insertion_limit}"
                        )
                    if rcp_no_progress_stop:
                        break
                if inserted_total<budget and enforce_budget and not rcp_no_progress_stop:
                    raise RuntimeError(
                        f"AIMAll observable Proaim adaptive refinement stopped before its "
                        f"calibrated benchmark budget: pair={pair} inserted={inserted_total} budget={budget}"
                    )
                # the 96-insertion benchmark budget (calibrated on benzene C--C)
                # does not guarantee the AIMAll maximum-spacing rule on other rings
                # (cyclopropane C--C: 0.588 bohr after 96 insertions, gate 0.33), and the
                # final gate then aborted the run.  Non-RCP surfaces already had targeted
                # midpoint refinement of over-spaced endpoint intervals; RCP surfaces now get
                # the same bounded repair on the seam-excluded domain that the gate measures.
                # Targeted spacing refinement runs twice: before the RCP hole fill and
                # again after it, because the hole fill replaces paths next to the RCP and
                # can re-open intervals that the final spacing gate measures.
                for _rcp_pass in range(2):
                    if _rcp_pass==1:
                        _hf_lv=np.asarray([p[0]-center for p in valid_paths],float)
                        _hf_drop=[]
                        _hf=_qtaim_rcp_hole_fill_paths(
                            field,args,center,u,v,valid_paths,np.arctan2(_hf_lv@v,_hf_lv@u),rcp_guidance,
                            envelope,step,maxsteps,path_target_radius,pair_nuclei,r0,drop_out=_hf_drop
                        )
                        if _hf and _hf_drop:
                            for _di in sorted(set(int(x) for x in _hf_drop),reverse=True):
                                del valid_paths[_di]; del valid_records[_di]
                            inserted_total-=len(set(_hf_drop))
                        for _th,_lane,_rec in _hf:
                            valid_paths.append(np.asarray(_lane,float)); valid_records.append(dict(_rec))
                        inserted_total+=len(_hf)
                        if _hf:
                            log(f"IAS RCP hole fill: pair={pair} lanes={len(_hf)} "
                                f"closest_rcp_distance_min={min(r.get('rcp_closest_distance',float('inf')) for _,_,r in _hf):.3e} "
                                f"hole_radius_before={max(r.get('rcp_hole_radius_before',0.0) for _,_,r in _hf):.3e}","QTAIM")
                    if bool(getattr(args,"ias_proaim_rcp_targeted_spacing_refinement",True)):
                        _rcp_max_allowed=target_surface_spacing*QTAIM_PROAIM_OBSERVABLE_MAX_SPACING_FACTOR
                        _rcp_extra_limit=int(getattr(args,"ias_proaim_rcp_targeted_spacing_max_insertions",256))
                        # Ridge-like directions (a path family that splits exponentially on
                        # either side of one symmetric path, e.g. the in-plane outward path of a
                        # long metal-metal bond with out-of-plane open-shell density) need many
                        # halvings before the endpoint gap shrinks; the insertion ceiling below
                        # stays the hard bound.
                        _rcp_rounds=int(getattr(args,"ias_proaim_rcp_targeted_spacing_rounds",40))
                        if _rcp_pass==0:
                            _rcp_extra=0
                        for _gap_round in range(max(0,_rcp_rounds)):
                            _remaining=_rcp_extra_limit-_rcp_extra
                            if _remaining<=0:
                                break
                            _glv=np.asarray([p[0]-center for p in valid_paths],float)
                            _gla=np.arctan2(_glv@v,_glv@u)
                            _gE=np.asarray([p[-1] for p in valid_paths],float)
                            # 3% margin: the gate measures the resampled outer ring of the
                            # final mesh, whose spacing can exceed the path-endpoint spacing
                            # by ~1% next to the seam ribbon.
                            _gint=_qtaim_rcp_seam_excluded_gap_intervals(
                                _gE,_gla,0.97*_rcp_max_allowed,_remaining,rcp_guidance=rcp_guidance,
                                exclusion_cells=float(getattr(args,"ias_proaim_rcp_seam_exclusion_cells",1.5)),
                                fixed_mask=[str((r or {}).get("trajectory_origin","")) in
                                            ("RCP_HOLE_FILL","RCP_SEAM_LANE") for r in valid_records],
                            )
                            if not _gint:
                                break
                            # Progress rule: the first 8 rounds of the first pass are
                            # unconditional (as in v116); further rounds, and every round
                            # after the hole fill, continue only while the widest selected
                            # gap keeps shrinking.  A ridge shrinks monotonically and is
                            # resolved; a second seam (cage sheets) does not and stops here.
                            _gmax=max(float(x["gap_before"]) for x in _gint)
                            if _gap_round==0:
                                _rcp_gap_hist=[]
                            _rcp_gap_hist.append(_gmax)
                            _free_rounds=8 if _rcp_pass==0 else 1
                            if len(_rcp_gap_hist)>_free_rounds and _rcp_gap_hist[-1]>=0.999*_rcp_gap_hist[-2]:
                                log(f"IAS RCP targeted refinement stopped (no progress): pair={pair} "
                                    f"largest_gap={_gmax:.4e}","QTAIM")
                                break
                            _gstarts=[]
                            for _g in _gint:
                                _amid=float(_g["left_angle"])+0.5*float(_g["delta_angle"])
                                _gstarts.append(center+r0*(np.cos(_amid)*u+np.sin(_amid)*v))
                            _gt0=time.perf_counter()
                            _gpaths,_grecs=_ias_trace_paths_batch_outward(
                                field,np.asarray(_gstarts,float),args,envelope,step,maxsteps,
                                target_radius=path_target_radius,target_nuclei=pair_nuclei
                            )
                            adaptive_trace_wall+=time.perf_counter()-_gt0
                            if len(_gpaths)!=len(_gint):
                                raise RuntimeError(
                                    f"RCP targeted IAS spacing-refinement cardinality failure pair={pair}: "
                                    f"requested={len(_gint)} returned={len(_gpaths)}"
                                )
                            for _gi,(_gp,_gr,_ginfo) in enumerate(zip(_gpaths,_grecs,_gint)):
                                _ga=np.asarray(_gp,float)
                                if _ga.ndim!=2 or _ga.shape[1]!=3 or len(_ga)<2 or not np.all(np.isfinite(_ga)):
                                    raise RuntimeError(
                                        f"RCP targeted IAS spacing-refinement path invalid pair={pair} "
                                        f"interval={_ginfo.get('ordered_interval_index')}"
                                    )
                                _gm=dict(_gr) if isinstance(_gr,dict) else {"path_index":int(_gi+1)}
                                _gm.update({
                                    "trajectory_origin":"RCP_TARGETED_MAX_SPACING_REFINEMENT",
                                    "adaptive_generation":int(insertion_rounds+1),
                                    "adaptive_base_sector":int(_ginfo["ordered_interval_index"]),
                                    "targeted_spacing_gap_before_bohr":float(_ginfo["gap_before"]),
                                })
                                valid_paths.append(_ga); valid_records.append(_gm)
                            _rcp_extra+=len(_gint)
                            inserted_total+=len(_gint)
                            insertion_rounds+=1
                            log(
                                f"IAS RCP targeted endpoint-spacing refinement: pair={pair} round={_gap_round+1} "
                                f"inserted={len(_gint)} cumulative_extra={_rcp_extra} "
                                f"max_allowed={_rcp_max_allowed:.6e} "
                                f"largest_gap_before={max(float(x['gap_before']) for x in _gint):.6e}",
                                "QTAIM",
                            )
            elif adaptive_enabled and not rcp_conditioned:
                insertion_mode="UNIFORM_NON_RCP_MIDPOINTS"
                # AIMAll hydrogen/non-ring benchmark surfaces remain the observed 83->166
                # family.  This is the only uniform insertion path: RCP surfaces never use it.
                new_starts=[]
                for k in range(ntheta):
                    j=(k+1)%ntheta
                    d=(valid_paths[k][0]-center)+(valid_paths[j][0]-center)
                    nd=float(np.linalg.norm(d))
                    if nd<=1e-14:
                        raise RuntimeError(
                            f"AIMAll observable Proaim uniform midpoint unresolved pair={pair} lane={k}"
                        )
                    new_starts.append(center+r0*d/nd)
                t_ad=time.perf_counter()
                new_paths,new_records=_ias_trace_paths_batch_outward(
                    field,np.asarray(new_starts,float),args,envelope,step,maxsteps,
                    target_radius=path_target_radius,target_nuclei=pair_nuclei
                )
                adaptive_trace_wall+=time.perf_counter()-t_ad
                if len(new_paths)!=ntheta:
                    raise RuntimeError(
                        f"AIMAll observable Proaim non-RCP midpoint cardinality failure "
                        f"pair={pair}: expected={ntheta} accepted={len(new_paths)}"
                    )
                accepted_new=[]; accepted_new_records=[]
                for ridx,pp in enumerate(new_paths):
                    arr=np.asarray(pp,float)
                    if arr.ndim!=2 or arr.shape[1]!=3 or len(arr)<2 or not np.all(np.isfinite(arr)):
                        raise RuntimeError(
                            f"AIMAll observable Proaim non-RCP inserted path invalid pair={pair} lane={ridx}"
                        )
                    accepted_new.append(arr)
                    rec=dict(new_records[ridx]) if ridx<len(new_records) and isinstance(new_records[ridx],dict) else {"path_index":ridx+1}
                    rec["trajectory_origin"]="UNIFORM_INSERTION"
                    rec["adaptive_generation"]=1
                    rec["adaptive_base_sector"]=int(ridx)
                    accepted_new_records.append(rec)
                valid_paths.extend(accepted_new)
                valid_records.extend(accepted_new_records)
                inserted_total=len(accepted_new)
                insertion_rounds=1

                # The historical 83->166 insertion is retained as the first pass, but it
                # is no longer allowed to certify a family whose measured boundary spacing
                # remains too large. Add midpoint paths only in over-spaced endpoint sectors;
                # never spend the remaining insertion budget uniformly across already-resolved
                # sectors. This keeps the repair bounded and prevents a known bad IAS mesh from
                # reaching the expensive basin-volume integration.
                spacing_factor=QTAIM_PROAIM_OBSERVABLE_MAX_SPACING_FACTOR
                max_allowed_spacing=target_surface_spacing*spacing_factor
                # Each round halves the over-spaced intervals.  Strongly anisotropic
                # surfaces (e.g. the C=C surface of ethylene, whose paths bunch towards
                # the pi plane) start with endpoint gaps of several bohr, so the round
                # count must allow log2(gap/max_allowed) halvings; the insertion budget
                # remains the hard bound.
                max_gap_refinement_rounds=int(getattr(args,"ias_proaim_gap_refinement_rounds",10))
                for _gap_round in range(max_gap_refinement_rounds):
                    remaining_insertions=insertion_limit-inserted_total
                    if remaining_insertions<=0:
                        break
                    _gap_launch_vec=np.asarray([p[0]-center for p in valid_paths],float)
                    _gap_launch_ang=np.arctan2(_gap_launch_vec@v,_gap_launch_vec@u)
                    _gap_endpoints=np.asarray([p[-1] for p in valid_paths],float)
                    _gap_intervals=_qtaim_select_ias_gap_refinement_intervals(
                        _gap_endpoints,_gap_launch_ang,max_allowed_spacing,remaining_insertions
                    )
                    if not _gap_intervals:
                        break
                    _gap_starts=[]
                    for _g in _gap_intervals:
                        _li=int(_g['left_index']); _ri=int(_g['right_index'])
                        _a0=float(np.mod(_gap_launch_ang[_li],2.0*np.pi))
                        _a1=float(np.mod(_gap_launch_ang[_ri],2.0*np.pi))
                        _delta=float(np.mod(_a1-_a0,2.0*np.pi))
                        _amid=_a0+0.5*_delta
                        _gap_starts.append(center+r0*(np.cos(_amid)*u+np.sin(_amid)*v))
                    _gap_t0=time.perf_counter()
                    _gap_paths,_gap_records=_ias_trace_paths_batch_outward(
                        field,np.asarray(_gap_starts,float),args,envelope,step,maxsteps,
                        target_radius=path_target_radius,target_nuclei=pair_nuclei
                    )
                    adaptive_trace_wall+=time.perf_counter()-_gap_t0
                    if len(_gap_paths)!=len(_gap_intervals) or len(_gap_records)!=len(_gap_intervals):
                        raise RuntimeError(
                            f"targeted IAS spacing-refinement cardinality failure pair={pair}: "
                            f"requested={len(_gap_intervals)} paths={len(_gap_paths)} records={len(_gap_records)}"
                        )
                    _accepted_gap_paths=[]; _accepted_gap_records=[]
                    for _gi,(_gpath,_grec,_ginfo) in enumerate(zip(_gap_paths,_gap_records,_gap_intervals)):
                        _garr=np.asarray(_gpath,float)
                        if _garr.ndim!=2 or _garr.shape[1]!=3 or len(_garr)<2 or not np.all(np.isfinite(_garr)):
                            raise RuntimeError(
                                f"targeted IAS spacing-refinement path invalid pair={pair} "
                                f"interval={_ginfo.get('ordered_interval_index')}"
                            )
                        _gmeta=dict(_grec) if isinstance(_grec,dict) else {"path_index":int(_gi+1)}
                        _gmeta.update({
                            "trajectory_origin":"TARGETED_MAX_SPACING_REFINEMENT",
                            "adaptive_generation":int(_gap_round+2),
                            "adaptive_base_sector":int(_ginfo['ordered_interval_index']),
                            "targeted_spacing_gap_before_bohr":float(_ginfo['gap_before']),
                        })
                        _accepted_gap_paths.append(_garr); _accepted_gap_records.append(_gmeta)
                    valid_paths.extend(_accepted_gap_paths)
                    valid_records.extend(_accepted_gap_records)
                    inserted_total+=len(_accepted_gap_paths)
                    insertion_rounds+=1
                    log(
                        f"IAS targeted endpoint-spacing refinement: pair={pair} round={_gap_round+1} "
                        f"inserted={len(_accepted_gap_paths)} cumulative_inserted={inserted_total} "
                        f"max_allowed={max_allowed_spacing:.6e} "
                        f"largest_gap_before={max(float(x['gap_before']) for x in _gap_intervals):.6e} "
                        f"remaining_budget={insertion_limit-inserted_total}",
                        "QTAIM",
                    )

            launch_vec=np.asarray([p[0]-center for p in valid_paths],float)
            launch_ang=np.arctan2(launch_vec@v,launch_vec@u)
            order=np.argsort(np.mod(launch_ang,2.0*np.pi),kind='mergesort')
            valid_paths=[valid_paths[int(i)] for i in order]
            valid_records=[valid_records[int(i)] for i in order]
            # Keep launch-angle indexing synchronized with the sorted trajectory family.
            launch_ang=np.asarray(launch_ang[order],float)
            for _ri,_rec in enumerate(valid_records,1):
                if "source_path_index" not in _rec:
                    try:
                        _rec["source_path_index"]=int(_rec.get("path_index",_ri))
                    except Exception:
                        _rec["source_path_index"]=int(_ri)
                _rec["path_index"]=int(_ri)
            trace_records=list(valid_records)
            terminals=np.asarray([p[-1] for p in valid_paths],float)
            insertion_after,_insertion_after_meta=_qtaim_rcp_adaptive_endpoint_gap_metric(
                terminals,launch_ang,rcp_guidance=rcp_guidance,
                exclusion_cells=float(getattr(args,"ias_proaim_rcp_seam_exclusion_cells",1.5))
            )
            log(
                f"IAS observable Proaim adaptive insertion: pair={pair} initial={seed_theta} "
                f"rcp_conditioned={rcp_conditioned} insertion_mode={insertion_mode} "
                f"inserted={inserted_total} final={len(valid_paths)} "
                f"rounds={insertion_rounds} selected_intervals={len(adaptive_selected_intervals)} "
                f"adaptive_trace_wall={adaptive_trace_wall:.6f}s "
                f"endpoint_spacing_before={insertion_before:.6e} endpoint_spacing_after={insertion_after:.6e} "
                f"before_max_ordered_index={_insertion_before_meta.get('max_ordered_index')} "
                f"before_max_original_index_pair={_insertion_before_meta.get('max_original_index_pair')} "
                f"after_max_ordered_index={_insertion_after_meta.get('max_ordered_index')} "
                f"after_max_original_index_pair={_insertion_after_meta.get('max_original_index_pair')} "
                f"spacing_target={target_surface_spacing:.6e} spacing_max_allowed={target_surface_spacing*max(1.0,float(getattr(args,'ias_max_edge_factor',1.10))):.6e} "
                f"micro_limit={insertion_limit} no_progress_stop={bool(locals().get('rcp_no_progress_stop',False))}",
                "QTAIM"
            )

        # AIMAll RCP-special records are OBSERVABLE GUIDANCE/BOOKKEEPING ONLY.
        # The real .iasviz benchmark contains four local records (left, periodic-center
        # duplicate, center, right) around the RCP.  Exactly three are unique records,
        # but NONE is a conforming trajectory lane for the production triangle fan.
        # This distinction is mandatory: the runtime log from the prior R37 attempt
        # showed that injecting the three records into ``valid_paths`` produced systematic
        # SIDE_QUAD zero-area damage at the seam.  Keep the physical family at 179 and
        # carry the four records separately for provenance/guidance.
        rcp_special_triangulated=[]
        rcp_special_duplicate_records=0
        rcp_special_seam_mode="NONE"
        rcp_special_bookkeeping_status="NOT_APPLICABLE"
        if fidelity and rcp_conditioned and rcp_special_geometry_summary.get("status")=="PASS" and len(rcp_guidance.get("associated_rcps",[]) or [])==1:
            if len(rcp_special_guidance)!=4 or len(rcp_special_geometry)!=4:
                raise RuntimeError(
                    f"IAS RCP-special observable bookkeeping cardinality mismatch: pair={pair} "
                    f"guidance={len(rcp_special_guidance)} geometry={len(rcp_special_geometry)}"
                )
            unique_labels={str(g.get("record_type")) for g in rcp_special_guidance}
            required_labels={"RCP_GUIDANCE_LEFT","RCP_GUIDANCE_CENTER","RCP_GUIDANCE_RIGHT","RCP_GUIDANCE_PERIODIC_CENTER_DUPLICATE"}
            if unique_labels != required_labels:
                raise RuntimeError(
                    f"IAS RCP-special observable record schema mismatch: pair={pair} labels={sorted(unique_labels)}"
                )
            if not all(bool(x.get("geometry_status")=="PASS") for x in rcp_special_geometry):
                raise RuntimeError(
                    f"IAS RCP-special auxiliary geometry not certified: pair={pair} summary={rcp_special_geometry_summary}"
                )
            # Resolve uniqueness only for metadata.  The returned paths are deliberately
            # NOT appended to the production family.
            _rcp_unique,_rcp_umeta=_qtaim_ias_rcp_unique_special_paths(
                rcp_special_guidance,rcp_special_geometry
            )
            if _rcp_umeta.get("status")!="PASS" or int(_rcp_umeta.get("unique_count",-1))!=3 or int(_rcp_umeta.get("duplicate_count",-1))!=1:
                raise RuntimeError(
                    f"IAS RCP-special observable uniqueness contract failed: pair={pair} meta={_rcp_umeta}"
                )
            # IMPORTANT: no path injection.  The physical IAS family remains exactly
            # the 83 + observable adaptive insertion family.
            rcp_special_triangulated=[]
            rcp_special_duplicate_records=1
            rcp_special_seam_mode="AIMALL_RCP_SPECIAL_3PATH_BOOKKEEPING_ONLY"
            rcp_special_bookkeeping_status="PASS"
            path_family_forensics=_qtaim_ias_path_family_forensics(
                valid_paths,center,launch_angles=launch_ang,rcp_conditioned=rcp_conditioned
            )
            log(
                f"IAS RCP-special bookkeeping: pair={pair} unique_observed=3 "
                f"duplicate_bookkeeping={rcp_special_duplicate_records} base_paths={len(valid_paths)} "
                f"physical_paths_unchanged={len(valid_paths)} triangulated_special=0 "
                f"observed_records={len(rcp_special_geometry)} mode={rcp_special_seam_mode}",
                "QTAIM"
            )

        ntheta=len(valid_paths)

        # FINITE-DOMAIN HANDOFF CONTRACT: the seed builder is itself the producer of the
        # path family consumed by downstream topology/triangulation.  Outside the compact
        # diatomic open-ray lane, unresolved tail paths must be continued to the finite IAS
        # target before the producer may emit a PASS certificate.  Reuse the existing bounded
        # continuation engine and touch only unresolved lanes; do not invent geometry.
        if path_target_radius is not None:
            _effective_open_mode=bool(_qtaim_ias_small_system_open_ray_mode(args,mol))
            if not _effective_open_mode:
                _remaining_idx=[
                    int(_i) for _i,_r in enumerate(trace_records)
                    if str(_r.get("termination","")) in {
                        "STEP_FLOOR","STEP_REJECT_LIMIT","MAX_STEPS","MAX_ARCLENGTH",
                        "LOW_GRADIENT","TAIL_GRADIENT_STOP","GRADIENT_FLOOR",
                        "TAIL_DIRECTION_UNRESOLVED","TAIL_DIRECTION_HANDOFF"
                    }
                ]
                if _remaining_idx:
                    _sub_paths=[valid_paths[int(_i)] for _i in _remaining_idx]
                    _sub_records=[trace_records[int(_i)] for _i in _remaining_idx]
                    _sub_starts=np.asarray([p[0] for p in _sub_paths],float)
                    _sub_paths2,_sub_records2,_cont_meta=_ias_recover_failed_path_family(
                        field,_sub_starts,args,envelope,step,maxsteps,
                        target_radius=path_target_radius,target_nuclei=pair_nuclei,
                        paths=_sub_paths,records=_sub_records
                    )
                    for _j,_gi in enumerate(_remaining_idx):
                        valid_paths[int(_gi)]=np.asarray(_sub_paths2[_j],float)
                        trace_records[int(_gi)]=dict(_sub_records2[_j])
                    log(
                        f"IAS BCP seed finite-domain continuation: pair={pair} "
                        f"attempted={len(_remaining_idx)} recovered={int(_cont_meta.get('recovered',0))} "
                        f"remaining={len(_cont_meta.get('remaining',[]))}",
                        "QTAIM"
                    )
                    if _cont_meta.get("remaining"):
                        raise RuntimeError(
                            f"IAS BCP finite-domain continuation unresolved: pair={pair} "
                            f"remaining={len(_cont_meta.get('remaining',[]))} "
                            f"meta={_cont_meta}"
                        )
                    # Continuation updates the canonical trace records. Keep the paired
                    # production record list synchronized before the final family gate.
                    valid_records=list(trace_records)

        if len(trace_records)!=len(valid_paths) or len(valid_records)!=len(valid_paths):
            raise RuntimeError(
                f"IAS final path-family dataflow cardinality mismatch: pair={pair} "
                f"paths={len(valid_paths)} records={len(valid_records)} traces={len(trace_records)}"
            )
        launch_vec=np.asarray([p[0]-center for p in valid_paths],float)
        launch_ang=np.arctan2(launch_vec@v,launch_vec@u)
        if len(launch_ang)!=len(valid_paths) or not np.all(np.isfinite(launch_ang)):
            raise RuntimeError(
                f"IAS final launch-angle dataflow mismatch: pair={pair} "
                f"paths={len(valid_paths)} launch_angles={len(launch_ang)}"
            )
        for _ri,_rec in enumerate(trace_records,1):
            if isinstance(_rec,dict):
                _rec["path_index"]=int(_ri)
        for _ri,_rec in enumerate(valid_records,1):
            if isinstance(_rec,dict):
                _rec["path_index"]=int(_ri)

        # AUTHORITATIVE FINAL PATH-FAMILY CERTIFICATE: after the observable local
        # insertion controller, certify the actual final trajectory family and its paired
        # termination records.  The previous implementation certified the seed
        # family but then built a larger final mesh, leaving the mesh without a
        # production coverage flag and causing a false fail-closed FATAL.
        _final_starts_for_coverage=np.asarray([p[0] for p in valid_paths],float)
        # This initial-family builder has no runtime ``level`` argument.
        # ``level`` is audit provenance only in _ias_dp54_domain_coverage_audit;
        # passing None is explicit and avoids inventing a scientific level.
        path_coverage_certificate=_ias_dp54_domain_coverage_audit(
            valid_paths, trace_records, _final_starts_for_coverage,
            path_target_radius, pair_nuclei, args, level=None, pair=pair
        )
        _unres=[int(x) for x in (path_coverage_certificate.get("unresolved_path_indices") or [])]
        _nlanes=len(valid_paths)
        if (not bool(path_coverage_certificate.get("PASS",False)) and _unres
                and bool(getattr(args,"ias_unresolved_lane_label_band",True))
                and len(_unres)<=max(2,int(float(getattr(args,"ias_unresolved_lane_max_fraction",0.03))*_nlanes))
                and _nlanes-len(_unres)>=8):
            # A few lanes whose descent stalled (e.g. step rejection next to a cage CP,
            # where |grad rho| -> 0 and the lane hesitates between sheets) are removed from
            # the triangulated family; their neighbours become label-band lanes: every ray
            # through the triangles that bridge the gap is classified by gradient-path labels,
            # and the spacing gate and the zero-flux screen do not measure those triangles.
            _drop=set(i-1 for i in _unres if 1<=i<=_nlanes)
            _ord=list(np.argsort(np.mod(launch_ang,2.0*np.pi),kind="mergesort"))
            _pos={int(k):j for j,k in enumerate(_ord)}
            _band=set()
            for d in _drop:
                for step in (-1,1):
                    j=_pos[d]
                    for _ in range(_nlanes):
                        j=(j+step)%_nlanes
                        if int(_ord[j]) not in _drop:
                            _band.add(int(_ord[j])); break
            _keep=[i for i in range(_nlanes) if i not in _drop]
            valid_paths=[valid_paths[i] for i in _keep]
            trace_records=[trace_records[i] for i in _keep]
            valid_records=[valid_records[i] for i in _keep]
            for _j,_i in enumerate(_keep):
                for _rr in (trace_records[_j],valid_records[_j]):
                    if isinstance(_rr,dict):
                        _rr["path_index"]=int(_j+1)
                        if _i in _band:
                            _rr["label_band"]=True
            launch_vec=np.asarray([p[0]-center for p in valid_paths],float)
            launch_ang=np.arctan2(launch_vec@v,launch_vec@u)
            ntheta=len(valid_paths)
            # family bookkeeping (angular_points = initial + inserted): charge removed lanes
            # to the inserted count, as the coalescing-lane pruning does
            inserted_total-=len(_drop)
            _final_starts_for_coverage=np.asarray([p[0] for p in valid_paths],float)
            path_coverage_certificate=_ias_dp54_domain_coverage_audit(
                valid_paths, trace_records, _final_starts_for_coverage,
                path_target_radius, pair_nuclei, args, level=None, pair=pair
            )
            log(f"IAS final path family pair={pair}: {len(_drop)} stalled lane(s) "
                f"{sorted(i+1 for i in _drop)} removed; {len(_band)} neighbour lanes form a label band "
                f"(rays through it are classified by gradient-path labels); coverage "
                f"{'PASS' if path_coverage_certificate.get('PASS') else 'FAIL'}","WARN")
        if not bool(path_coverage_certificate.get("PASS",False)):
            _us=path_coverage_certificate.get("unresolved_endpoint_summary") or {}
            _why=""
            if isinstance(_us,dict) and _us.get("classification"):
                _fmt=lambda v,f: "/".join(format(float(x),f) for x in v) if isinstance(v,(list,tuple)) else "n/a"
                _why=(f"[{_us.get('classification')}: {_us.get('lanes')} lane(s) end at recorded "
                      f"rho min/p50/max={_fmt(_us.get('rho_end_recorded_min_p50_max'),'.2e')} "
                      f"r={_fmt(_us.get('endpoint_radius_min_p50_max_bohr'),'.1f')} bohr; "
                      f"envelope rho={float(_us.get('envelope_rho',float('nan'))):.0e}"
                      +("; the lanes met critical structure of the low-density tail (typical of diffuse "
                        "Gaussian functions), not a bonding-region failure" if _us.get("classification")==
                        "LOW_DENSITY_STALL_ABOVE_ENVELOPE" else "")+"] ")
            raise RuntimeError(
                f"IAS final path-family coverage certification failed: pair={pair} {_why}"
                f"paths={len(valid_paths)} records={len(trace_records)} "
                f"certificate={path_coverage_certificate}"
            )
        if fidelity:
            tri_spacing=float(getattr(args,'ias_proaim_triangulation_spacing',2.5e-2))
            max_path_arclen=max(
                float(np.sum(np.linalg.norm(np.diff(np.asarray(p,float),axis=0),axis=1)))
                for p in valid_paths
            )
            required_levels=int(np.ceil(max_path_arclen/max(tri_spacing,1.0e-12)))+1
            # The AIMAll .iasviz files examined earlier hold at most 600 triangulation points
            # per IAS path (an observation, not a documented AIMAll parameter).  If the
            # configured path is exactly 15 bohr, 600 points imply ~0.02504 bohr spacing,
            # consistent with the observed 0.025 target to printed precision.
            nlev=min(maxlevels,600,max(8,required_levels))
            if nlev<required_levels:
                log(f"IAS Proaim triangulation cap active: pair={pair} required_levels={required_levels} cap={nlev} max_path_arclen={max_path_arclen:.6f} target_spacing={tri_spacing:.6e}","QTAIM")
        else:
            nlev=min(maxlevels,max(nlevels,min(len(p) for p in valid_paths)))
        # Adaptive ODE nodes are not uniformly spaced once the RK2 controller is
        # allowed to grow h.  The IAS representation nevertheless requires the
        # observable 0.025-bohr longitudinal sampling.  Resample each trajectory by
        # normalized physical arclength, not by node index, before triangulation.
        # Vectorized longitudinal resampling: each adaptive path is interpolated in
        # physical arclength using NumPy's C-level interpolation, replacing the old
        # nlev*ntheta Python searchsorted loop. The represented geometry is identical
        # to linear interpolation between the same neighboring ODE nodes.
        path_s_cache=[]
        rings=np.empty((int(nlev),int(ntheta),3),float)
        tgrid=np.linspace(0.0,1.0,int(nlev))
        for ipath,(path,ss) in enumerate(
            zip(valid_paths,[
                np.concatenate(
                    ([0.0],np.cumsum(np.linalg.norm(np.diff(np.asarray(p,float),axis=0),axis=1)))
                ) if len(p)>1 else np.asarray([0.0],float)
                for p in valid_paths
            ])
        ):
            arr=np.asarray(path,float)
            path_s_cache.append(ss)
            if len(arr)<=1 or ss[-1]<=1.0e-15:
                rings[:,ipath,:]=arr[0]
                continue
            target_s=tgrid*float(ss[-1])
            # linear interpolation between ODE nodes up to 0.15 bohr apart put
            # the IAS vertices on chords of the curved gradient path (sagitta h^2*k/8,
            # 1e-4..1e-3 bohr), a systematic shift of the zero-flux surface that moved
            # N(C) in CH4 by ~8e-4 e.  A not-a-knot cubic spline in arclength is O(h^4)
            # and still reproduces every ODE node exactly.
            _keep=np.concatenate(([True],np.diff(ss)>1.0e-12))
            if bool(getattr(args,"ias_path_spline_resampling",True)) and int(np.count_nonzero(_keep))>=4:
                from scipy.interpolate import CubicSpline as _CSpl
                _cs=_CSpl(ss[_keep],arr[_keep],axis=0,bc_type="not-a-knot")
                rings[:,ipath,:]=_cs(np.clip(target_s,0.0,float(ss[_keep][-1])))
            else:
                rings[:,ipath,0]=np.interp(target_s,ss,arr[:,0])
                rings[:,ipath,1]=np.interp(target_s,ss,arr[:,1])
                rings[:,ipath,2]=np.interp(target_s,ss,arr[:,2])
        if rcp_conditioned:
            rings,_kept,_removed=_qtaim_ias_prune_coalescing_lanes(rings,valid_records,args,pair=pair,label="one-shot",
                                                                   paths=valid_paths,rcp_guidance=rcp_guidance,field=field)
            if _removed:
                valid_paths=[valid_paths[i] for i in _kept]
                valid_records=[valid_records[i] for i in _kept]
                launch_ang=np.asarray(launch_ang,float)[_kept]
                path_s_cache=[path_s_cache[i] for i in _kept]
                for _ri,_rec in enumerate(valid_records,1):
                    _rec["path_index"]=int(_ri)
                trace_records=list(valid_records)
                ntheta=len(valid_paths)
                # family bookkeeping: angular_points = initial + inserted is preserved by
                # charging every removed lane (seed or inserted) to the inserted count
                inserted_total-=len(_removed)
                path_coverage_certificate=_ias_dp54_domain_coverage_audit(
                    valid_paths, trace_records, np.asarray([p[0] for p in valid_paths],float),
                    path_target_radius, pair_nuclei, args, level=None, pair=pair
                )
                if not bool(path_coverage_certificate.get("PASS",False)):
                    raise RuntimeError(
                        f"IAS path-family coverage certification failed after lane pruning: pair={pair} "
                        f"certificate={path_coverage_certificate}"
                    )
        rings=list(rings)

        V=np.vstack([center[None,:],*rings])
        seam_policy=_qtaim_ias_periodic_seam_policy(
            V[1+(nlev-1)*ntheta:1+nlev*ntheta],
            float(getattr(args,'ias_proaim_max_surface_trajectory_spacing',0.30) if fidelity else getattr(args,'ias_target_spacing',0.15)),
            float(getattr(args,'ias_max_edge_factor',1.10)),
            launch_angles=launch_ang,
            rcp_guidance=rcp_guidance,
            rcp_conditioned=rcp_conditioned,
        )
        if rcp_special_seam_mode=="AIMALL_RCP_SPECIAL_3PATH_BOOKKEEPING_ONLY":
            # The special .iasviz records certify an RCP-local guidance family but do NOT
            # dictate a closed production seam and do NOT add vertices to the ring.  The
            # actual seam remains the result of the existing geometric policy + validated
            # 3-D cut selector below.  This prevents the previous R37 architecture from
            # bypassing the seam validator and from triangulating auxiliary bookkeeping paths.
            special_geometry_pass=bool(
                rcp_special_bookkeeping_status=="PASS"
                and len(rcp_special_geometry)==len(rcp_special_guidance)==4
                and len(rcp_special_triangulated)==0
                and int(rcp_special_duplicate_records)==1
                and int(ntheta)==int(seed_theta+inserted_total)
            )
            if not special_geometry_pass:
                raise RuntimeError(
                    f"IAS_RCP_SPECIAL_BOOKKEEPING_CONTRACT_FAILED pair={pair} "
                    f"summary={rcp_special_geometry_summary} special_tri={rcp_special_triangulated} "
                    f"duplicates={rcp_special_duplicate_records} ntheta={ntheta} "
                    f"expected_physical={seed_theta+inserted_total}"
                )
            seam_policy=dict(seam_policy)
            seam_policy.update({
                "reason":str(seam_policy.get("reason",""))+";aimall_rcp_guidance_bookkeeping_only",
                "seam_mode":"AIMALL_RCP_SPECIAL_3PATH_BOOKKEEPING_ONLY",
                "rcp_guided":bool(seam_policy.get("rcp_guided",False)),
                "special_unique_triangulated":0,
                "special_duplicate_bookkeeping":1,
                "special_path_geometry_validation_status":"PASS_METADATA_ONLY",
                "special_paths_injected":False,
            })
        # RCP-guided classifier is necessary but not sufficient: validate the selected
        # cut against the actual 3-D IAS strip before constructing production triangles.
        # This catches one-cell seam misplacement caused by path-order/trajectory geometry.
        if bool(seam_policy.get("rcp_guided",False)) and seam_policy.get("cut_edge_index") is not None:
            seam_policy=_qtaim_ias_geometry_validated_seam_cut(
                V,ntheta,nlev,seam_policy,launch_angles=launch_ang,
                rcp_guidance=rcp_guidance,zero_tol=float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14)),
                search_radius=3,
            )
            if seam_policy.get("geometry_validation_status")=="NO_GEOMETRICALLY_VALID_CANDIDATE":
                _dbg=os.environ.get("QTAIM_DEBUG_HOLEFILL_DIR")
                if _dbg:
                    try:
                        Path(_dbg).mkdir(parents=True,exist_ok=True)
                        np.savez(Path(_dbg)/f"seamfail_oneshot_{int(pair[0])}_{int(pair[1])}.npz",V=np.asarray(V,float),
                                 ntheta=int(ntheta),nlev=int(nlev),angles=np.asarray(launch_ang,float),
                                 paths=np.asarray([np.asarray(q,float) for q in valid_paths],dtype=object),
                                 origins=np.asarray([str(r.get('trajectory_origin','')) for r in valid_records]))
                    except Exception as _e:
                        log(f"seam debug dump failed: {_e}","WARN")
                raise RuntimeError(
                    f"IAS_RCP_SEAM_GEOMETRY_UNRESOLVED pair={pair} "
                    f"candidates={seam_policy.get('geometry_validation_candidates',[])}"
                )
            if seam_policy.get("geometry_validation_adjusted_cut"):
                log(
                    f"IAS RCP seam geometry selector adjusted cut: pair={pair} "
                    f"from={int(seam_policy.get('geometry_validation_base_cut'))} "
                    f"to={int(seam_policy.get('cut_edge_index'))} "
                    f"selected={seam_policy.get('geometry_validation_selected',{})}",
                    "QTAIM",
                )
        if rcp_conditioned:
            seam_policy=_qtaim_ias_multi_rcp_seam_override(
                field,valid_paths,rcp_guidance,seam_policy,V,ntheta,nlev,args,pair)
        periodic_closed=bool(seam_policy.get('periodic_closed',True))
        cut_edge_index=_qtaim_seam_policy_cut_spec(seam_policy)
        if bool(seam_policy.get("rcp_guided",False)):
            if seam_policy.get("cut_edge_index") is None:
                raise RuntimeError(
                    f"IAS_RCP_SEAM_GEOMETRY_UNCERTIFIED pair={pair}: rcp-guided policy has no cut edge"
                )
            if seam_policy.get("geometry_validation_status")!="PASS":
                raise RuntimeError(
                    f"IAS_RCP_SEAM_GEOMETRY_UNCERTIFIED pair={pair} seam_policy={seam_policy}"
                )
        # Vectorized construction preserves the exact legacy fan/side triangle
        # ordering while removing the Python O(nlevels*ntheta) loop.
        T=_ias_build_bcp_triangle_connectivity(
            ntheta,nlev,periodic_closed,cut_edge_index
        )
        # Very rare numerical near-collinearity can make one side-strip triangle
        # fail the strict zero-area topology gate even though the surrounding quad
        # is valid.  Perform only the local, topology-preserving diagonal flip above;
        # never delete a triangle, relax the area tolerance, or alter the BCP fan.
        zero_tol=float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14))
        T,local_quad_repair=_qtaim_repair_degenerate_side_quad_diagonals(
            V,T,ntheta,nlev,periodic_closed,cut_edge_index,zero_tol=zero_tol
        )
        if int(local_quad_repair.get("candidates",0))>0:
            log(
                f"IAS local degenerate-quad audit: pair={pair} "
                f"candidates={local_quad_repair.get('candidates',0)} "
                f"repaired={local_quad_repair.get('repaired',0)} "
                f"unresolved={local_quad_repair.get('unresolved',0)} "
                f"status={local_quad_repair.get('status')}",
                "QTAIM"
            )
            if int(local_quad_repair.get("unresolved",0))>0:
                log(
                    f"IAS local degenerate-quad unresolved detail: pair={pair} "
                    f"records={local_quad_repair.get('unresolved_records',[])[:8]}",
                    "QTAIM"
                )

        # Cheap complete mesh forensics BEFORE normals/properties.  This does not
        # relax any acceptance rule; it converts a generic later topology failure
        # into a local, reproducible geometry diagnosis.
        _mesh_forensics=_qtaim_ias_mesh_degeneracy_forensics(
            V,T,ntheta,nlev,periodic_closed,cut_edge_index,zero_tol=zero_tol
        )
        if _mesh_forensics.get("outer_endpoint_gap",{}).get("max") is not None:
            _gap=_mesh_forensics["outer_endpoint_gap"]
            log(
                f"IAS geometry forensic: pair={pair} zero_area={_mesh_forensics.get('zero_area_triangles',0)} "
                f"fan_zero={_mesh_forensics.get('fan_zero_area_triangles',0)} "
                f"side_zero={_mesh_forensics.get('side_zero_area_triangles',0)} "
                f"endpoint_gap_max={float(_gap.get('max')):.6e} "
                f"endpoint_gap_median={float(_gap.get('median')):.6e} "
                f"endpoint_gap_ratio={float(_gap.get('max_over_median',0.0)):.6e} "
                f"max_edge_index={_gap.get('max_edge_index')} second_max_edge_index={_gap.get('second_max_edge_index')}",
                "QTAIM",
            )
        if int(_mesh_forensics.get("zero_area_triangles",0))>0:
            raise RuntimeError(
                f"IAS_LOCAL_GEOMETRY_PREFLIGHT_FAILED pair={pair} "
                f"details={_mesh_forensics}"
            )

        _rib=0
        if rcp_conditioned:
            T,_rib=_qtaim_close_coincident_seam_ribbon(V,T,ntheta,nlev,periodic_closed,cut_edge_index)
            if _rib:
                log(f"IAS RCP seam ribbon closed up to the RCP: pair={pair} triangles={_rib}","QTAIM")
        eps=max(1e-4,min(2e-2,0.25*r0))
        # Reuse the independently tested vectorized implementation of the exact
        # legacy unit-face-normal accumulation.  This removes ~1.7M Python-loop
        # iterations for the benzene production mesh without changing the mathematical
        # definition of the vertex normals.
        N=_mesh_vertex_normals({"vertices":V,"triangles":T})
        nr=np.linalg.norm(N,axis=1)
        good=nr>1e-15
        N[~good]=w
        LO=V-eps*N; HI=V+eps*N

        term_counts={}
        for rec in trace_records:
            term=str(rec.get("termination","UNKNOWN"))
            term_counts[term]=term_counts.get(term,0)+1
        total_trace_wall=float(trace_wall+adaptive_trace_wall)

        meshes.append({
            'pair':pair,
            'component_id':len(meshes),
            'source':'BCP_gradient_growth_BCP_fan_batched_RK2_open_or_finite',
            'ias_common_start':'BCP',
            'bcp_center_vertex':0,
            'bcp_fan_triangles':int(len(_ias_ring_edge_indices(ntheta,periodic_closed,cut_edge_index))),
            'origin_bcp':center.tolist(),
            'vertices':V.tolist(),
            'triangles':T.tolist(),
            'side_probe_eps':float(eps),
            'side_lo':LO.tolist(),
            'side_hi':HI.tolist(),
            'angular_points':int(ntheta),
            # lanes built from the RCP hole fill / seam construction (ring order): their
            # launch angle is only an ordering label, so gaps next to them cannot be refined
            # by bisection; they form the seam band (classified by gradient-path labels)
            'lane_constructed':[str((r or {}).get("trajectory_origin","")) in ("RCP_HOLE_FILL","RCP_SEAM_LANE")
                                or bool((r or {}).get("label_band",False))
                                for r in valid_records] if len(valid_records)==int(ntheta) else [],
            'growth_levels':int(nlev),
            'path_length_min':int(min(len(p) for p in valid_paths)),
            'path_length_max':int(max(len(p) for p in valid_paths)),
            'path_termination_counts':term_counts,
            'ias_path_coverage_certificate':dict(path_coverage_certificate),
            'ias_path_coverage_pass':bool(path_coverage_certificate.get('PASS',False)),
            'ias_open_ray_natural_termination_pass':bool(path_coverage_certificate.get('natural_open_termination_pass',False)),
            # Canonical family counts are duplicated at mesh level so downstream
            # intersection certification does not have to guess alternate schema names.
            'path_records_count':int(len(trace_records)),
            'path_family_expected':int(len(valid_paths)),
            'path_family_returned':int(len(valid_paths)),
            'path_invalid_lanes':int(invalid_lanes),
            # ``angular_points`` is the conforming triangulated IAS fan.  For the
            # narrow one-RCP special contract, no unique special trajectory is
            # physically merged into that fan; the fourth .iasviz record remains only
            # duplicate bookkeeping/observable metadata.
            'proaim_initial_trajectories':int(seed_theta),
            'proaim_inserted_trajectories':int(inserted_total),
            'proaim_rcp_special_triangulated_count':0,  # special RCP records are NEVER conforming triangle lanes
            'proaim_rcp_special_duplicate_record_count':int(rcp_special_duplicate_records) if rcp_conditioned and fidelity else 0,
            'proaim_triangulated_trajectories':int(ntheta),
            'proaim_rcp_special_seed_count':int(len(rcp_special_geometry)) if rcp_conditioned and fidelity else 0,
            'proaim_observed_total_trajectory_records':int(ntheta + len(rcp_special_geometry)) if rcp_conditioned and fidelity else int(ntheta),
            'proaim_total_trajectories':int(ntheta),
            'proaim_rcp_special_seam_mode':str(rcp_special_seam_mode),
            'proaim_rcp_special_guidance_records':list(rcp_special_guidance),
            'proaim_rcp_special_path_geometry':list(rcp_special_geometry),
            'proaim_rcp_special_geometry_summary':dict(rcp_special_geometry_summary),
            'proaim_rcp_special_path_geometry_verified':bool(
                fidelity and rcp_conditioned and len(rcp_special_geometry)==len(rcp_special_guidance)
                and all(bool(x.get("geometry_status")=="PASS") for x in rcp_special_geometry)
            ),
            'proaim_terminal_spacing_before':float(insertion_before),
            'growth_ring_radius':float(r0),
            'growth_step':float(step),
            'growth_basis_u':np.asarray(u,float).tolist(),
            'growth_basis_v':np.asarray(v,float).tolist(),
            'growth_basis_w':np.asarray(w,float).tolist(),
            'bcp_negative_eigenvalues':np.asarray(eig)[neg].astype(float).tolist(),
            'generation_span':float(max_path_arclen),
            'proaim_terminal_spacing_after':float(insertion_after),
            'proaim_terminal_spacing_pass':bool(_qtaim_observable_ias_spacing_gate(insertion_after, float(getattr(args,'ias_proaim_max_surface_trajectory_spacing',0.30)), QTAIM_PROAIM_OBSERVABLE_MAX_SPACING_FACTOR).get('PASS',False)) if fidelity else None,
            'proaim_terminal_spacing_target':float(getattr(args,'ias_proaim_max_surface_trajectory_spacing',0.30)) if fidelity else None,
            'proaim_terminal_spacing_gate':'MAX_ALLOWED_SPACING_1P10X_TARGET' if fidelity else None,
            'proaim_micro_insertion_limit':int(getattr(args,'ias_proaim_micro_insertion_limit',167)) if fidelity else None,
            'ias_adaptive_refinement_revision':QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION if fidelity else None,
            'proaim_adaptive_refinement_enabled':bool(adaptive_enabled) if fidelity else False,
            'proaim_rcp_conditioned':bool(rcp_conditioned) if fidelity else False,
            'proaim_rcp_guidance':dict(rcp_guidance) if fidelity else None,
            'proaim_adaptive_insertion_rounds':int(insertion_rounds),
            'proaim_adaptive_selected_intervals':list(adaptive_selected_intervals),
            'proaim_adaptive_interval_counts':{str(k):int(v) for k,v in sorted(adaptive_interval_counts.items())},
            'proaim_adaptive_round_diagnostics':list(adaptive_round_diagnostics),
            'proaim_rcp_adaptive_budget_mode':('FIXED_OBSERVABLE_BENCHMARK' if (fidelity and rcp_conditioned and enforce_budget) else 'HEURISTIC'),
            'proaim_adaptive_trace_wall_seconds':float(adaptive_trace_wall),
            'path_trace_wall_seconds':total_trace_wall,
            'ias_target_radius':(float(path_target_radius) if path_target_radius is not None else None),
            'ias_outer_work_radius':float(r_work_radius),
            'ias_domain_contract':dict(_qtaim_authoritative_domain_contract(args)),
            'ias_finite_domain_targeted':bool(path_target_radius is not None),
            'periodic_closed':bool(periodic_closed),
            'periodic_cut_edge_index':(int(seam_policy.get('cut_edge_index')) if seam_policy.get('cut_edge_index') is not None else None),
            'periodic_extra_cut_edge_indices':[int(x) for x in (seam_policy.get('extra_cut_edge_indices') or [])],
            'periodic_seam_policy':dict(seam_policy),
            'local_degenerate_quad_repair':dict(local_quad_repair),
            'ias_mesh_forensics':dict(_mesh_forensics),
            'ias_path_family_forensics':dict(path_family_forensics),
            'path_integrator':'_ias_trace_paths_batch_outward/geometric_rk2'
        })
        try:
            _rs=getattr(args,"_qtaim_ias_last_path_resume_states",None)
            _isrc=_qtaim_ias_integrator_source_fingerprint(str(getattr(args,"ias_gradient_path_integrator","geometric_rk2")).lower())
            _resume_source_is_finite=bool(
                path_target_radius is not None
                and isinstance(_rs,list) and len(_rs)==len(starts)
                and all(isinstance(st,dict) for st in _rs)
                and all(str(st.get("termination",""))=="INTEGRATION_RADIUS" for st in _rs)
            )
            if _resume_source_is_finite:
                # Resume states originate from the seed family and therefore have
                # the seed cardinality, even when the observable production mesh has
                # subsequently been locally refined. Canonical target_radius is the
                # explicit IAS path target; R_work is separate.
                _source_ntheta=int(len(starts))
                _rid=_qtaim_ias_path_resume_identity(args,pair,center,starts,r0,_source_ntheta,_isrc,path_step=step,target_nuclei=pair_nuclei)
                _qtaim_ias_path_resume_registry(args)[_rid]={"state_fp":str(getattr(args,"_qtaim_active_state_fp","unknown-state")),"pair":tuple(map(int,pair)),
                    "center":np.asarray(center,float).copy(),"starts_fp":_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(np.asarray(starts,float)),12),
                    "starts":np.asarray(starts,float).copy(),"r0":float(r0),"ntheta":_source_ntheta,"integrator_source_fp":_isrc,
                    "controller_fp":_qtaim_ias_path_controller_fingerprint(args),"base_h":float(step),
                    "target_nuclei_fp":_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(np.asarray(pair_nuclei,float)),12),
                    "target_radius":float(path_target_radius),"R_work":float(r_work_radius),"states":_rs}
                log(f"IAS endpoint-continuation source REGISTERED: pair={pair} ntheta={ntheta} path_target={float(path_target_radius):.6f} R_work={r_work_radius:.6f}","CACHE")
            else:
                log(
                    f"IAS endpoint-continuation source NOT REGISTERED: pair={pair} "
                    f"mode={'NATURAL_ENVELOPE' if path_target_radius is None else 'FINITE_TARGET_WITH_UNCERTIFIED_SOURCE'}",
                    "CACHE"
                )
        except Exception as exc:
            log(f"IAS endpoint-continuation source registration skipped: {type(exc).__name__}: {exc}","WARN")
        _final_starts=np.asarray([p[0] for p in valid_paths],float)
        bpts.extend(_final_starts.tolist())
        bpairs.extend([pair]*len(_final_starts))
        # Reuse the already-computed vectorized vertex normals. The former implementation
        # traversed every triangle again in Python solely to reconstruct these side-probe
        # normals, duplicating O(N_triangle) work after _mesh_vertex_normals had already
        # produced the mathematically identical accumulation. The center vertex is excluded
        # and the final launch ring starts at V[1:1+len(valid_paths)].
        _final_probe_eps=max(1e-4,min(2e-2,0.25*r0))
        _final_normals=np.asarray(N[1:1+len(_final_starts)],float)
        if _final_normals.shape!=(len(_final_starts),3):
            _final_normals=np.tile(w,(len(_final_starts),1))
        blo.extend((_final_starts-_final_probe_eps*_final_normals).tolist())
        bhi.extend((_final_starts+_final_probe_eps*_final_normals).tolist())

        log(
            f"IAS BCP seed paths: pair={pair} ntheta={ntheta} nlevels={nlev} "
            f"steps=[{min(int(r.get('steps',0)) for r in trace_records) if trace_records else 0},"
            f"{max(int(r.get('steps',0)) for r in trace_records) if trace_records else 0}] "
            f"termination={term_counts} invalid={invalid_lanes} batch_wall={trace_wall:.3f}s",
            "QTAIM"
        )

    result=(
        meshes,
        np.asarray(bpts,float),
        np.asarray(bpairs,np.int32),
        np.asarray(blo,float),
        np.asarray(bhi,float)
    )
    args._qtaim_bcp_ias_seed_cache=result
    return result


def _qtaim_resolve_ias_domain_contract_for_ray_stage(args, meshes, state_dir=None):
    """Resolve the IAS construction-domain contract without silently falling back.

    The ray stage may execute on a runtime namespace that has lost the molecular
    geometry binding even though the exact IAS mesh was built from that geometry.
    In that case the mesh/state checkpoint is the provenance authority for the
    *IAS construction target*.  The current ray-stage ``R_work`` remains owned by
    the current stage contract when it is available.  We never invent a new
    3.50-bohr target merely because a worker namespace lacks coordinates.
    """
    def _valid_contract(obj):
        if not isinstance(obj, dict):
            return None
        try:
            rias=float(obj.get("R_IAS_target"))
        except Exception:
            return None
        if not (np.isfinite(rias) and rias>0.0):
            return None
        out=dict(obj)
        out["R_IAS_target"]=rias
        return out

    # Prefer an explicitly propagated runtime contract when it is complete.
    for attr in ("_qtaim_authoritative_domain_contract",
                 "_qtaim_ias_authoritative_domain_contract",
                 "_qtaim_primary_ias_domain_contract"):
        got=_valid_contract(getattr(args,attr,None))
        if got is not None:
            return got, "runtime_contract"

    # Exact mesh metadata is stronger than a recomputation from incomplete args.
    # Because R_IAS_target/R_work are global stage contracts, heterogeneous mesh
    # contracts are a provenance failure rather than something to resolve by taking
    # the first mesh encountered.
    mesh_contracts=[]
    for m in (meshes or []):
        if isinstance(m,dict):
            got=_valid_contract(m.get("ias_domain_contract"))
            if got is not None:
                mesh_contracts.append(got)
    if mesh_contracts:
        ref=mesh_contracts[0]
        for got in mesh_contracts[1:]:
            for key in ("R_IAS_target","R_work"):
                try:
                    if not np.isclose(float(got.get(key)),float(ref.get(key)),rtol=0.0,atol=1.0e-12):
                        raise RuntimeError(
                            f"Inconsistent IAS domain contract across mesh families: {key} "
                            f"{got.get(key)!r} != {ref.get(key)!r}"
                        )
                except (TypeError,ValueError):
                    if got.get(key)!=ref.get(key):
                        raise RuntimeError(
                            f"Invalid/inconsistent IAS domain contract across mesh families: {key}"
                        )
        return ref, "mesh_contract"

    # Persisted IAS metadata survives namespace cloning/restart.
    root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"state_dir",".")))
    for name in ("ias_mesh_meta.json","ias_manifest.json","qtaim_production_execution_spine.json","basin_meta.json"):
        p=root/name
        if not p.exists():
            continue
        try:
            obj=json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        candidates=[]
        if isinstance(obj,dict):
            candidates.append(obj.get("domain_contract"))
            candidates.append(obj.get("qtaim_authoritative_domain_contract"))
            # Historical/manifest nesting.
            if isinstance(obj.get("artifacts"),dict):
                a=obj["artifacts"]
                if isinstance(a.get("ias_mesh_meta.json"),dict):
                    candidates.append(a["ias_mesh_meta.json"].get("domain_contract"))
        for cand in candidates:
            got=_valid_contract(cand)
            if got is not None:
                return got, f"persisted:{name}"

    # Last resort: recompute only from a namespace that still carries the geometry.
    # In auto mode, an explicit/stale 3.50-bohr argument is NOT sufficient evidence:
    # without the geometry or an exact persisted/runtime contract we cannot prove that
    # the ray stage is consuming the same IAS construction target as the mesh.
    coords=np.asarray(getattr(args,"_qtaim_mol_coords",np.empty((0,3))),float)
    geometry_bound=bool(coords.ndim==2 and coords.shape[1]==3 and len(coords))
    auto=bool(getattr(args,"qtaim_ray_domain_auto_select",True))
    if auto and not geometry_bound:
        raise RuntimeError(
            "IAS ray-stage domain contract unavailable: molecular geometry is not "
            "bound in this runtime namespace and no runtime/mesh/persisted IAS contract "
            "carries the authoritative construction target"
        )
    try:
        return dict(_qtaim_authoritative_domain_contract(args)), "recomputed"
    except Exception as exc:
        raise RuntimeError(
            "IAS ray-stage domain contract recomputation failed after provenance "
            "fallbacks were exhausted"
        ) from exc


def _qtaim_authoritative_domain_contract(args):
    """Single owner of QTAIM radial-domain semantics.

    Auto mode is geometry-driven.  The finite work sphere is chosen from the
    molecular bounding box rather than from a hard-coded 6 bohr radius.

    Definitions in auto mode
    -------------------------
    R_geom(A) = max distance from nucleus A to any corner of the molecular
                Cartesian bounding box.
    R_geom   = max_A R_geom(A)
    margin   = max(configured minimum, factor * molecular-box diagonal)

    R_work   = max(R_geom + margin, geometry_minimum)
    R_IAS    = an explicit finite IAS construction target used to resolve boundary intersections.

    The finite IAS frontier and the finite ray/quadrature work radius are
    deliberately distinct. ``qtaim_ias_initial_target_radius`` controls the finite IAS
    representation; the work-domain clearance parameter is compatibility metadata only.
    The legacy
    ``qtaim_ias_integration_radius_margin`` is retained only for compatibility
    and does not define the IAS target.

    An explicitly positive qtaim_ray_domain_initial_radius remains an explicit
    user override.  qtaim_ray_outer_max_radius is retained only as the
    compatibility fallback when auto mode is disabled.
    """
    initial_raw=getattr(args,"qtaim_ray_domain_initial_radius",None)
    compat_raw=getattr(args,"qtaim_ray_outer_max_radius",0.0)
    auto=bool(getattr(args,"qtaim_ray_domain_auto_select",True))
    margin=float(getattr(args,"qtaim_ias_integration_radius_margin",0.30))
    hard_cfg=float(getattr(args,"qtaim_ray_outer_hard_max_radius",DEFAULTS["qtaim_ray_outer_hard_max_radius"]))
    auto_min=float(getattr(args,"qtaim_ray_domain_auto_min_radius",1.5))
    auto_max_cfg=float(getattr(args,"qtaim_ray_domain_auto_max_radius",hard_cfg))
    geom_factor=float(getattr(args,"qtaim_ray_domain_geometry_margin_factor",0.35))
    geom_margin_min=float(getattr(args,"qtaim_ray_domain_geometry_margin_min",2.0))
    if not np.isfinite(margin) or margin<0:
        raise RuntimeError(f"Invalid QTAIM IAS margin: {margin!r}")
    if not np.isfinite(geom_factor) or geom_factor<0:
        raise RuntimeError(f"Invalid QTAIM geometry margin factor: {geom_factor!r}")
    if not np.isfinite(geom_margin_min) or geom_margin_min<0:
        raise RuntimeError(f"Invalid QTAIM geometry minimum margin: {geom_margin_min!r}")
    if not np.isfinite(auto_min) or auto_min<=0:
        raise RuntimeError(f"Invalid QTAIM domain auto minimum: {auto_min!r}")

    explicit_initial=None
    try:
        v=float(initial_raw) if initial_raw is not None else float("nan")
        if np.isfinite(v) and v>0:
            explicit_initial=v
    except Exception:
        explicit_initial=None

    coords=np.asarray(getattr(args,"_qtaim_mol_coords",np.empty((0,3))),float)
    geometry={}
    if auto and explicit_initial is None and coords.ndim==2 and coords.shape[1]==3 and len(coords):
        cmin=np.min(coords,axis=0)
        cmax=np.max(coords,axis=0)
        span=cmax-cmin
        diag=float(np.linalg.norm(span))
        center=0.5*(cmin+cmax)
        # Enumerate the 8 box corners.  This exactly uses molecular min/max
        # extents and gives a sphere guaranteed to contain the molecular box.
        corners=np.asarray([
            [x,y,z]
            for x in (cmin[0],cmax[0])
            for y in (cmin[1],cmax[1])
            for z in (cmin[2],cmax[2])
        ],float)
        atom_rgeom=[]
        for O in coords:
            atom_rgeom.append(float(np.max(np.linalg.norm(corners-O[None,:],axis=1))))
        R_geom=max(atom_rgeom) if atom_rgeom else 0.0
        geom_margin=max(geom_margin_min,geom_factor*diag)
        R_geom_plus_margin=R_geom+geom_margin
        basin=max(auto_min,R_geom_plus_margin)
        geometry={
            "bbox_min":cmin.tolist(),"bbox_max":cmax.tolist(),
            "bbox_span_xyz":span.tolist(),"bbox_diagonal":diag,
            "bbox_center":center.tolist(),"atom_to_bbox_corner_max":atom_rgeom,
            "R_geom":R_geom,"geometry_margin":geom_margin,
            "R_geom_plus_margin":R_geom_plus_margin,
        }
    elif explicit_initial is not None:
        basin=explicit_initial
        geometry={"mode":"EXPLICIT_INITIAL_RADIUS"}
    elif not auto:
        basin=float(compat_raw)
        geometry={"mode":"COMPATIBILITY_FIXED_RADIUS"}
    else:
        raise RuntimeError(
            "QTAIM dynamic domain requested but molecular coordinates are unavailable; "
            "provide an explicit --qtaim-ray-domain-initial-radius"
        )

    if not (np.isfinite(basin) and basin>0.0):
        raise RuntimeError(f"Invalid QTAIM basin work radius: {basin!r}")

    # Safety ceiling: explicit positive value remains authoritative.  In auto mode,
    # a 12-bohr default is allowed to act only as a ceiling; the work radius itself
    # is geometry-derived.  If a user supplies a smaller positive ceiling, honor it.
    hard=hard_cfg
    if auto and hard_cfg>0 and hard_cfg < basin:
        hard=basin + max(4.0,1.5*float(geometry.get("bbox_diagonal",0.0)))
    if hard<=0:
        hard=basin + max(4.0,1.5*float(geometry.get("bbox_diagonal",0.0)))
    auto_max=max(auto_max_cfg if auto_max_cfg>0 else 0.0, hard if auto else 0.0)
    if auto and auto_max < basin:
        auto_max=hard
    if not (np.isfinite(hard) and hard>=basin):
        raise RuntimeError(f"Invalid QTAIM domain ceiling: {hard!r} < {basin!r}")
    if not (np.isfinite(auto_max) and auto_max>=basin):
        raise RuntimeError(f"Invalid QTAIM domain auto maximum: {auto_max!r}")

    fidelity=bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
    # AIMAll exposes -mir=auto; do not convert the documented historical default
    # radius into a mandatory production constant. Explicit user radii remain intact.
    if fidelity and auto and explicit_initial is None:
        basin=max(float(basin), float(auto_min))

    ias_target_raw=getattr(args,"qtaim_ias_initial_target_radius",None)
    if ias_target_raw is None:
        # previously this fell back to a fixed 3.50 bohr constant
        # for EVERY molecule regardless of size (see the now-corrected
        # "ias_target_is_explicit_parameter" self-tests, which pinned this to a
        # magic literal). AIMAll's published .iasviz behavior is documented as
        # writing IAS paths to a density cutoff of 1.0E-10 a.u.; that output
        # truncation is an observable file-format behavior and must not be confused
        # with a proprietary internal Proaim stopping rule.  Therefore no universal
        # internal IAS radius is inferred from that cutoff.
        # (https://aim.tkgristmill.com/, image caption). A fixed 3.50 bohr guess
        # is fine for a diatomic but is measurably too small once the molecule
        # has more than one bonded neighbor around a central atom: for CH4 the
        # "COMPACT-OPEN IAS GEOMETRY PREFLIGHT" loop had to crawl the
        # IAS extent outward in ~1 bohr full-mesh-rebuild passes (3.5 -> 4.5 ->
        # 5.5 -> 6.5 bohr, 4 passes, each re-running full path-family
        # integration + mesh assembly + geometry certification + all-atom ray
        # classification) before mismatches reached zero -- roughly 100+ of the
        # observed ~240s IAS-first basin wall time, and the same fixed-radius
        # crawl only gets more expensive for larger systems such as the
        # metallocene benchmark set.
        #
        # geometry["R_geom_plus_margin"] is already computed above (a few lines
        # up) from the real molecular bounding box whenever real coordinates are
        # available (auto mode, no explicit radius override) -- it is the same
        # quantity R_work's own auto-selected radius is built from. Reusing it as
        # the default *starting* IAS construction target means the initial guess
        # scales with the actual molecule instead of being one constant for
        # every system, while the existing preflight loop remains the fail-closed
        # empirical verification: if this new starting guess still leaves any
        # different-atom witnesses, the loop still runs and still corrects it --
        # this change only reduces how often that loop has to run, it does not
        # remove or weaken the check. Never go smaller than the historical 3.50
        # bohr value, so molecules where 3.50 already worked (H2, LiH, H2O) are
        # unaffected. Whenever real geometry is unavailable (explicit-radius
        # callers, unit tests with synthetic namespaces) geometry has no
        # "R_geom_plus_margin" key and behavior is byte-for-byte unchanged.
        _geom_ias_candidate=geometry.get("R_geom_plus_margin") if isinstance(geometry,dict) else None
        if (_geom_ias_candidate is not None and np.isfinite(float(_geom_ias_candidate))
                and float(_geom_ias_candidate)>0.0):
            ias_target_raw=max(3.50,min(float(_geom_ias_candidate),float(hard)))
        else:
            ias_target_raw=3.50
    try:
        ias_target=float(ias_target_raw)
    except Exception:
        ias_target=float("nan")
    if not (np.isfinite(ias_target) and ias_target>0.0):
        raise RuntimeError(f"Invalid finite IAS construction target radius: {ias_target_raw!r}")

    # IAS geometry and the radial work domain are independent numerical objects.
    # The authoritative ray classifier uses exact IAS intersections when present and
    # permits clean open intervals when no IAS crossing occurs. Therefore Auto does
    # not force IAS construction out to R_work merely because the molecule is
    # polyatomic. Explicit IAS-radius overrides remain authoritative.
    auto_ias_domain_binding=False
    ias_target_auto_promoted=False

    legacy_basin=getattr(args,"qtaim_ias_integration_radius",None)
    legacy_drift=None
    try:
        if legacy_basin is not None and np.isfinite(float(legacy_basin)):
            legacy_drift=float(legacy_basin)-basin
    except Exception:
        pass
    contract={
        "schema":"qtaim-authoritative-domain-contract-v5",
        "input_parameter":"qtaim_ray_domain_initial_radius",
        "compatibility_input_parameter":"qtaim_ray_outer_max_radius",
        "R_work":float(basin),
        "R_basin":float(basin),
        "R_IAS_target":float(ias_target),
        "R_IAS_target_requested":float(float(ias_target_raw)),
        "R_IAS_target_auto_promoted_to_work_domain":bool(ias_target_auto_promoted),
        "auto_ias_domain_binding":bool(auto_ias_domain_binding),
        "R_IAS_clearance":float(getattr(args,"qtaim_ray_domain_ias_clearance",0.50)),
        "R_IAS_legacy_margin_compatibility":float(margin),
        "R_domain_hard_ceiling":float(hard),
        "R_auto_min":float(auto_min),
        "R_auto_max":float(auto_max),
        "domain_role":"current finite ray/quadrature work domain; geometry-derived in auto mode",
        "ias_role":"finite IAS path-generation/intersection target; independent of radial work-domain extent",
        "ias_clearance_role":"legacy compatibility metadata only; does not define R_IAS_target",
        "extension_role":"one-time finite-IAS continuation to the selected compact domain when required; no per-shell global rebuild",
        "open_ray_role":"ordinary zero-crossing ray stays open; angular-frontier endpoint/capture audits protect against finite-IAS misses",
        "auto_selected":bool(auto and explicit_initial is None),
        "geometry_basis":geometry,
        "explicit_initial_radius":initial_raw,
        "compatibility_outer_max_radius":compat_raw,
        "legacy_internal_qtaim_ias_integration_radius":legacy_basin,
        "legacy_radius_drift_from_canonical":legacy_drift,
        "R_tail_probe":(max(float(basin),min(float(hard),float(getattr(args,"qtaim_ray_tail_probe_radius",DEFAULTS["qtaim_ray_tail_probe_radius"])))) if hard>0 else float(basin)),
        "tail_gradient_stop":float(getattr(args,"ias_dp54_tail_gradient_stop",1e-9)),
    }
    return contract


def _qtaim_ray_tail_probe_domain_consistency_selftest(strict=True):
    """Regression for the strict tail-probe/work-domain contract."""
    try:
        common=dict(
            qtaim_ray_domain_auto_select=True,
            qtaim_ray_domain_initial_radius=None,
            qtaim_ray_outer_max_radius=0.0,
            qtaim_ias_initial_target_radius=None,
            qtaim_ias_integration_radius=None,
            qtaim_ray_domain_auto_min_radius=1.5,
            qtaim_ray_domain_auto_max_radius=40.0,
            qtaim_ray_outer_hard_max_radius=13.0,
            qtaim_ray_domain_geometry_margin_factor=0.35,
            qtaim_ray_domain_geometry_margin_min=2.0,
            qtaim_ias_integration_radius_margin=0.30,
            qtaim_ray_domain_ias_clearance=0.50,
            qtaim_ray_tail_probe_radius=13.0,
            ias_dp54_tail_gradient_stop=1e-9,
        )
        compact=SimpleNamespace(**common, _qtaim_mol_coords=np.asarray([
            [0.0,0.0,0.0],[1.4,0.0,0.0]
        ],float))
        extended=SimpleNamespace(**common, _qtaim_mol_coords=np.asarray([
            [-8.0,-8.0,-8.0],[8.0,8.0,8.0],[0.0,0.0,0.0]
        ],float))
        c=_qtaim_authoritative_domain_contract(compact)
        e=_qtaim_authoritative_domain_contract(extended)
        checks={
            "compact_probe_reaches_work": float(c["R_tail_probe"]) >= float(c["R_work"]) - 1e-12,
            "compact_nominal_probe_preserved": abs(float(c["R_tail_probe"])-13.0) <= 1e-12,
            "extended_probe_reaches_work": float(e["R_tail_probe"]) >= float(e["R_work"]) - 1e-12,
            "extended_probe_within_hard_ceiling": float(e["R_tail_probe"]) <= float(e["R_domain_hard_ceiling"]) + 1e-12,
            "extended_probe_is_promoted_when_needed": (
                float(e["R_work"]) > 13.0
                and abs(float(e["R_tail_probe"])-float(e["R_work"])) <= 1e-12
            ),
        }
        failures=[k for k,v in checks.items() if not bool(v)]
        out={
            "schema":"qtaim-ray-tail-probe-domain-consistency-v1",
            "status":"PASS" if not failures else "FAIL",
            "checks":checks,
            "failures":failures,
            "compact":{"R_work":float(c["R_work"]),"R_tail_probe":float(c["R_tail_probe"])},
            "extended":{
                "R_work":float(e["R_work"]),
                "R_tail_probe":float(e["R_tail_probe"]),
                "R_domain_hard_ceiling":float(e["R_domain_hard_ceiling"]),
            },
        }
    except Exception as exc:
        out={
            "schema":"qtaim-ray-tail-probe-domain-consistency-v1",
            "status":"FAIL",
            "checks":{},
            "failures":[f"exception:{type(exc).__name__}: {exc}"],
        }
    if strict and out["status"]!="PASS":
        raise RuntimeError(f"QTAIM ray tail-probe domain consistency self-test failed: {out}")
    return out
