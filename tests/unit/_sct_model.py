"""Two-dimensional model with a curved reaction path, V = V0 sech^2(x/a) + k/2 (y - c x^2)^2 (helper of test_vtst)."""
import numpy as np, math
from catrina import vtst as VT
AM=VT.AMU_ME
def model(c, k=0.6, V0=0.02, a=0.6):
    def V(q): x,y=q; return V0/np.cosh(x/a)**2+0.5*k*(y-c*x*x)**2
    def G(q):
        x,y=q; sech2=1/np.cosh(x/a)**2; dVb=-2*V0*sech2*np.tanh(x/a)/a; u=y-c*x*x
        return np.array([dVb-2*k*c*x*u, k*u])
    def H(q):
        x,y=q; t=np.tanh(x/a); sech2=1/np.cosh(x/a)**2; u=y-c*x*x
        return np.array([[V0*(2/a**2)*sech2*(3*t*t-1)-2*k*c*u+4*k*c*c*x*x,-2*k*c*x],[-2*k*c*x,k]])
    return V,G,H
def mep(G, ds=0.001, smax=2.0):
    out=[np.zeros(2)]
    for sign in (1,-1):
        q=np.array([sign*1e-5,0.0]); pts=[]
        f=lambda q: -G(q)/np.linalg.norm(G(q))
        for _ in range(int(smax/ds)):
            if np.linalg.norm(G(q))<1e-12: break
            k1=f(q); k2=f(q+ds/2*k1); k3=f(q+ds/2*k2); k4=f(q+ds*k3); q=q+ds/6*(k1+2*k2+2*k3+k4); pts.append(q.copy())
        out=(out+pts) if sign==1 else (pts[::-1]+out)
    P=np.array(out); s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]); s-=s[np.argmin(np.linalg.norm(P,axis=1))]
    return P,s
def points(c, every=20):
    V,G,H=model(c); P,s=mep(G); pts=[]
    for j in range(0,len(s),every):
        F=H(P[j]); g=G(P[j]); n=np.linalg.norm(g)
        if n>1e-10: t=g/n; L=np.array([-t[1],t[0]]); km=[-(L@F@g)/(g@g)]; w2=L@F@L
        else: w,U=np.linalg.eigh(F); km=None; w2=w[1]
        pts.append({"s":s[j],"V":V(P[j]),"omega_au":[math.sqrt(w2/AM)],"kappa_m":km,"gradient_norm":n})
    return pts
if __name__ == "__main__":
    for c in (0.0,0.15,0.3,0.6):
        r=VT.tunnelling_kappa(points(c),[200,300])
        print("c",c,"ZCT",{T:round(v,2) for T,v in r["kappa_ZCT"].items()},"SCT",{T:round(v,2) for T,v in r["kappa_SCT"].items()},"min mu_eff/mu %.3f"%min(r["mu_eff_over_mu"]))
