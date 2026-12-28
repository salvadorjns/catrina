# CATRINA engine, part p14_spatial_density_and_derivatives: Spatial density and derivatives
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 11346-11644 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations



class DHFPhysicalDensity4C:
    """Physical 4c DHF density using PySCF spinor AO evaluators."""
    def __init__(self, mol, dm4):
        """Field of the raw 4c DHF density in PySCF's native j-adapted spinor basis.

        Used for the optional DHF-state QTAIM run and for audits against the decoupled
        density; D must be Hermitian and of dimension 2 * nao_2c.
        """
        self.mol=mol
        dm=np.asarray(dm4,complex)
        self.n2c=int(mol.nao_2c())
        self.nnr=int(mol.nao_nr())
        self.n4c=2*self.n2c
        self.c=float(lib.param.LIGHT_SPEED)
        if dm.shape!=(self.n4c,self.n4c):
            raise ValueError(f"DHF density shape {dm.shape} incompatible with 4c spinor dimension {self.n4c}")
        herm=np.linalg.norm(dm-dm.conj().T)/max(1.0,np.linalg.norm(dm))
        if herm>1e-9:
            raise ValueError(f"DHF density is not Hermitian: defect={herm:.3e}")
        self.dm=0.5*(dm+dm.conj().T)

    def _spinor_value(self, coords, non0tab=None):
        """Large and small 4c spinor basis values from PySCF spinor evaluators.

        The small component of PySCF's RKB basis is (sigma.p) chi evaluated by
        'GTOval_sp_spinor' and scaled by 1/(2c).
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        L=self.mol.eval_gto('GTOval_spinor',arr,non0tab=non0tab)
        S=self.mol.eval_gto('GTOval_sp_spinor',arr,non0tab=non0tab)
        expected=(2,len(arr),self.n2c)
        if L.shape != expected or S.shape != expected:
            raise ValueError(f"Unexpected spinor evaluator shapes L={L.shape}, S={S.shape}; expected {expected}")
        F=np.zeros((len(arr),4,self.n4c),complex)
        F[:,0,:self.n2c]=L[0]
        F[:,1,:self.n2c]=L[1]
        sc=0.5/self.c
        F[:,2,self.n2c:]=sc*S[0]
        F[:,3,self.n2c:]=sc*S[1]
        return F

    def _spinor_deriv1(self, coords, non0tab=None):
        """First Cartesian derivatives of the 4c spinor basis (PySCF evaluators)."""
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        L=self.mol.eval_gto('GTOval_spinor_deriv1',arr,non0tab=non0tab)
        dS=self.mol.eval_gto('GTOval_ipsp_spinor',arr,non0tab=non0tab)
        expected_L=(2,4,len(arr),self.n2c)
        expected_dS=(2,3,len(arr),self.n2c)
        if L.shape != expected_L:
            raise ValueError(f"Unexpected GTOval_spinor_deriv1 shape {L.shape}; expected {expected_L}")
        if dS.shape != expected_dS:
            raise ValueError(f"Unexpected GTOval_ipsp_spinor shape {dS.shape}; expected {expected_dS}")
        sc=0.5/self.c
        dF=np.zeros((len(arr),3,4,self.n4c),complex)
        # PySCF spinor evaluator convention is (spin, component, point, AO).
        # GTOval_spinor_deriv1 components are [value, x, y, z].
        # GTOval_ipsp_spinor components are [x, y, z].
        for a in range(3):
            dF[:,a,0,:self.n2c]=L[0,a+1]
            dF[:,a,1,:self.n2c]=L[1,a+1]
            dF[:,a,2,self.n2c:]=sc*dS[0,a]
            dF[:,a,3,self.n2c:]=sc*dS[1,a]
        return dF

    def _spinor_deriv2(self, coords, non0tab=None):
        """Second Cartesian derivatives of the 4c spinor basis (PySCF evaluators)."""
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        L2=self.mol.eval_gto('GTOval_spinor_deriv2',arr,non0tab=non0tab)
        S2=self.mol.eval_gto('GTOval_ipipsp_spinor',arr,non0tab=non0tab)
        expected_L2=(2,10,len(arr),self.n2c)
        expected_S2=(2,9,len(arr),self.n2c)
        if L2.shape != expected_L2:
            raise ValueError(f"Unexpected GTOval_spinor_deriv2 shape {L2.shape}; expected {expected_L2}")
        if S2.shape != expected_S2:
            raise ValueError(f"Unexpected GTOval_ipipsp_spinor shape {S2.shape}; expected {expected_S2}")
        sc=0.5/self.c
        d2F=np.zeros((len(arr),6,4,self.n4c),complex)
        # GTOval_spinor_deriv2 components: [v,x,y,z,xx,xy,xz,yy,yz,zz].
        # GTOval_ipipsp_spinor components are ordered [xx,xy,xz,yx,yy,yz,zx,zy,zz].
        hidx=(4,5,6,7,8,9)
        sidx=(0,1,2,4,5,8)
        for k in range(6):
            d2F[:,k,0,:self.n2c]=L2[0,hidx[k]]
            d2F[:,k,1,:self.n2c]=L2[1,hidx[k]]
            d2F[:,k,2,self.n2c:]=sc*S2[0,sidx[k]]
            d2F[:,k,3,self.n2c:]=sc*S2[1,sidx[k]]
        return d2F

    def basis_values(self,coords,non0tab=None): return self._spinor_value(coords,non0tab=non0tab)
    def basis_derivatives(self,coords,non0tab=None): return self._spinor_deriv1(coords,non0tab=non0tab)
    def dirac_kinetic_matrix(self,coords,weights):
        """Weighted Dirac kinetic matrix of the basis on a quadrature (audit use)."""
        return _dirac_kinetic_from_physical_basis(self._spinor_value(coords),self._spinor_deriv1(coords),np.asarray(weights,float),self.c)

    @staticmethod
    def _rho_from_basis(F,D):
        """Re sum_p F_p^H D F_p for a spinor basis block."""
        if F.ndim!=3 or D.ndim!=2 or F.shape[2]!=D.shape[0] or D.shape[0]!=D.shape[1]:
            raise ValueError(f"Spinor contraction dimensions invalid: F={F.shape}, D={D.shape}")
        if F.shape[0] <= 8:
            G=np.matmul(F,D)
            return np.real(np.sum(G*F.conj(),axis=(1,2)))
        return np.real(np.einsum('pab,bc,pac->p',F,D,F.conj(),optimize=_cached_einsum_path(F,D,F)))

    @staticmethod
    def _cross_from_basis(Fi,D,Fj):
        """Cross-contraction <Fi|D|Fj> for DHF gradient/Laplacian evaluation."""
        Fi=np.asarray(Fi); Fj=np.asarray(Fj); D=np.asarray(D)
        if Fi.shape!=Fj.shape or Fi.ndim!=3 or D.ndim!=2 or Fi.shape[2]!=D.shape[0] or D.shape[0]!=D.shape[1]:
            raise ValueError(f"Spinor cross contraction dimensions invalid: Fi={Fi.shape}, D={D.shape}, Fj={Fj.shape}")
        if Fi.shape[0] <= 8:
            G=np.matmul(Fi,D)
            return np.sum(G*Fj.conj(),axis=(1,2))
        return np.einsum('pab,bc,pac->p',Fi,D,Fj.conj(),optimize=_cached_einsum_path(Fi,D,Fj))

    def derivatives(self,coords):
        """rho, grad rho, Hessian and Laplacian of the DHF density at the points."""
        coords=np.asarray(coords,float)
        if coords.ndim==1: coords=coords[None,:]
        F=self._spinor_value(coords); dF=self._spinor_deriv1(coords); d2F=self._spinor_deriv2(coords)
        rho=self._rho_from_basis(F,self.dm)
        grad=np.empty((len(coords),3),float)
        for a in range(3):
            grad[:,a]=2*np.real(np.einsum('pab,bc,pac->p',dF[:,a],self.dm,F.conj(),optimize=True))
        h=np.zeros((len(coords),3,3),float)
        pair_to_k={(0,0):0,(0,1):1,(0,2):2,(1,1):3,(1,2):4,(2,2):5}
        for (i,j),k in pair_to_k.items():
            term=np.einsum('pab,bc,pac->p',d2F[:,k],self.dm,F.conj(),optimize=True)
            term+=np.einsum('pab,bc,pac->p',dF[:,i],self.dm,dF[:,j].conj(),optimize=True)
            term+=np.einsum('pab,bc,pac->p',dF[:,j],self.dm,dF[:,i].conj(),optimize=True)
            term+=np.einsum('pab,bc,pac->p',F,self.dm,d2F[:,k].conj(),optimize=True)
            h[:,i,j]=h[:,j,i]=np.real(term)
        lap=np.trace(h,axis1=1,axis2=2)
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-10):
            raise FloatingPointError("Non-finite or strongly negative physical 4c DHF density")
        return rho,grad,h,lap

    def property_field_values(self, coords, rho_threshold=0.0, non0tab=None, return_kinetic=False):
        """Fused DHF property-field evaluator returning rho, Laplacian and physical basis."""
        coords=np.asarray(coords,float)
        if coords.ndim==1: coords=coords[None,:]
        F=self._spinor_value(coords,non0tab=non0tab)
        dF=self._spinor_deriv1(coords,non0tab=non0tab)
        d2F=self._spinor_deriv2(coords,non0tab=non0tab)
        rho=self._rho_from_basis(F,self.dm)
        lap=np.zeros(len(coords),float)
        for hidx,sidx,la,sa in ((4,0,1,0),(7,4,2,1),(9,8,3,2)):
            second=self._cross_from_basis(d2F[:,hidx],self.dm,F)
            gradgrad=self._cross_from_basis(dF[:,la],self.dm,dF[:,la])
            lap += 2.0*np.real(second + gradgrad)
        tau=None
        if return_kinetic:
            G=np.zeros(len(coords),float)
            for a in range(3):
                G += 0.5*np.real(self._cross_from_basis(dF[:,a],self.dm,dF[:,a]))
            # Dirac kinetic density (see PhysicalDensity4C._kinetic_columns): the
            # small-component spinor basis evaluated with large-component coefficients.
            n2c=self.n2c; S0=np.zeros((len(coords),2,n2c),complex)
            S0[:,0,:]=F[:,2,n2c:]; S0[:,1,:]=F[:,3,n2c:]
            x_ls=self._cross_from_basis(S0,self.dm[:n2c,n2c:],S0)
            rho_S=np.real(self._cross_from_basis(S0,self.dm[n2c:,n2c:],S0))
            TD=4.0*self.c*self.c*np.real(x_ls)-2.0*self.c*self.c*rho_S
            tau=np.column_stack([G,TD])
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-10):
            raise FloatingPointError("Non-finite or strongly negative physical 4c DHF density")
        return (rho,lap,F,tau) if return_kinetic else (rho,lap,F)

    def _rho_grad_reference(self, coords, non0tab=None):
        """Independent 4c DHF density/gradient reference kernel.

        This intentionally uses separate PySCF evaluations for the large/small
        component values and derivatives. It is a regression oracle for the
        optimized three-driver kernel and must remain logically independent.
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        Lval=self.mol.eval_gto('GTOval_spinor',arr,non0tab=non0tab)
        Sval=self.mol.eval_gto('GTOval_sp_spinor',arr,non0tab=non0tab)
        L1=self.mol.eval_gto('GTOval_spinor_deriv1',arr,non0tab=non0tab)
        S=self.mol.eval_gto('GTOval_ipsp_spinor',arr,non0tab=non0tab)
        n=len(arr)
        exp_val=(2,n,self.n2c); exp_L1=(2,4,n,self.n2c); exp_S=(2,3,n,self.n2c)
        if Lval.shape!=exp_val or Sval.shape!=exp_val:
            raise ValueError(f"Reference spinor value shape mismatch: L={Lval.shape}, S={Sval.shape}, expected={exp_val}")
        if L1.shape!=exp_L1:
            raise ValueError(f"Reference GTOval_spinor_deriv1 shape mismatch: {L1.shape}, expected={exp_L1}")
        if S.shape!=exp_S:
            raise ValueError(f"Reference GTOval_ipsp_spinor shape mismatch: {S.shape}, expected={exp_S}")
        sc=0.5/self.c
        dll=self.dm[:self.n2c,:self.n2c]; dss=self.dm[self.n2c:,self.n2c:]
        L0=np.empty((n,2,self.n2c),complex); S0=np.empty((n,2,self.n2c),complex)
        L0[:,0,:]=Lval[0]; L0[:,1,:]=Lval[1]
        S0[:,0,:]=sc*Sval[0]; S0[:,1,:]=sc*Sval[1]
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        grad=[]
        for a in range(3):
            La=np.empty((n,2,self.n2c),complex); Sa=np.empty((n,2,self.n2c),complex)
            La[:,0,:]=L1[0,a+1]; La[:,1,:]=L1[1,a+1]
            Sa[:,0,:]=sc*S[0,a]; Sa[:,1,:]=sc*S[1,a]
            grad.append(2*np.real(self._cross_from_basis(La,dll,L0)+self._cross_from_basis(Sa,dss,S0)))
        grad=np.column_stack(grad)
        return rho,grad

    def _rho_grad_fast(self, coords, non0tab=None):
        """Fused DHF density+gradient evaluation.

        The previous implementation issued four independent libcint/PySCF
        evaluations per RK2 gradient call (value, small-component value,
        large-component first derivative, small-component first derivative).
        For the same coordinate block, the value+gradient information is already
        available from GTOval_spinor_deriv1 plus GTOval_ipsp_spinor, so we reduce
        this to two AO-driver calls without changing the mathematical density or
        gradient.  PySCF documents the derivative component layout and non0tab
        screening for these evaluators.
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        # One large-component call returns value + x/y/z derivatives.
        L1=self.mol.eval_gto('GTOval_spinor_deriv1',arr,non0tab=non0tab)
        # One small-component kinetic-balance derivative call supplies sigma.p
        # and its Cartesian derivatives.
        S=self.mol.eval_gto('GTOval_ipsp_spinor',arr,non0tab=non0tab)
        expected_L1=(2,4,len(arr),self.n2c)
        expected_S=(2,3,len(arr),self.n2c)
        if L1.shape != expected_L1:
            raise ValueError(f"Unexpected GTOval_spinor_deriv1 shape {L1.shape}; expected {expected_L1}")
        if S.shape != expected_S:
            raise ValueError(f"Unexpected GTOval_ipsp_spinor shape {S.shape}; expected {expected_S}")
        sc=0.5/self.c
        dll=self.dm[:self.n2c,:self.n2c]
        dss=self.dm[self.n2c:,self.n2c:]
        L0=np.zeros((len(arr),2,self.n2c),complex); L0[:,0,:]=L1[0,0]; L0[:,1,:]=L1[1,0]
        S0=np.empty((len(arr),2,self.n2c),complex)
        # GTOval_ipsp_spinor contains only Cartesian derivatives; obtain the
        # small-component value from GTOval_sp_spinor.
        Sval=self.mol.eval_gto('GTOval_sp_spinor',arr,non0tab=non0tab)
        expected_Sval=(2,len(arr),self.n2c)
        if Sval.shape != expected_Sval:
            raise ValueError(f"Unexpected GTOval_sp_spinor shape {Sval.shape}; expected {expected_Sval}")
        S0[:,0,:]=sc*Sval[0]; S0[:,1,:]=sc*Sval[1]
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        grad=[]
        for a in range(3):
            La=np.zeros((len(arr),2,self.n2c),complex); La[:,0,:]=L1[0,a+1]; La[:,1,:]=L1[1,a+1]
            Sa=np.zeros((len(arr),2,self.n2c),complex)
            # Build the two spin components explicitly; ipsp_spinor is indexed by
            # Cartesian derivative component.
            Sa[:,0,:]=sc*S[0,a]; Sa[:,1,:]=sc*S[1,a]
            grad.append(2*np.real(self._cross_from_basis(La,dll,L0)+self._cross_from_basis(Sa,dss,S0)))
        grad=np.column_stack(grad)
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-10):
            raise FloatingPointError("Non-finite or strongly negative physical 4c DHF density")
        return rho,grad

    def laplacian_values(self,coords,non0tab=None):
        """rho and lap rho of the DHF density at the points."""
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        L=self.mol.eval_gto('GTOval_spinor',arr,non0tab=non0tab); S=self.mol.eval_gto('GTOval_sp_spinor',arr,non0tab=non0tab)
        dL=self.mol.eval_gto('GTOval_spinor_deriv1',arr,non0tab=non0tab); dS=self.mol.eval_gto('GTOval_ipsp_spinor',arr,non0tab=non0tab)
        L2=self.mol.eval_gto('GTOval_spinor_deriv2',arr,non0tab=non0tab); S2=self.mol.eval_gto('GTOval_ipipsp_spinor',arr,non0tab=non0tab)
        sc=0.5/self.c; dll=self.dm[:self.n2c,:self.n2c]; dss=self.dm[self.n2c:,self.n2c:]
        L0=np.zeros((len(arr),2,self.n2c),complex); L0[:,0,:]=L[0]; L0[:,1,:]=L[1]
        S0=np.zeros((len(arr),2,self.n2c),complex); S0[:,0,:]=sc*S[0]; S0[:,1,:]=sc*S[1]
        lap=np.zeros(len(arr),float)
        for hidx,sidx,la,sa in ((4,0,1,0),(7,4,2,1),(9,8,3,2)):
            Ld=np.zeros((len(arr),2,self.n2c),complex); Ld[:,0,:]=L2[0,hidx]; Ld[:,1,:]=L2[1,hidx]
            Sd=np.zeros((len(arr),2,self.n2c),complex); Sd[:,0,:]=sc*S2[0,sidx]; Sd[:,1,:]=sc*S2[1,sidx]
            Lg=np.zeros((len(arr),2,self.n2c),complex); Lg[:,0,:]=dL[0,la]; Lg[:,1,:]=dL[1,la]
            Sg=np.zeros((len(arr),2,self.n2c),complex); Sg[:,0,:]=sc*dS[0,sa]; Sg[:,1,:]=sc*dS[1,sa]
            second=self._cross_from_basis(Ld,dll,L0)+self._cross_from_basis(Sd,dss,S0)
            gradgrad=self._cross_from_basis(Lg,dll,Lg)+self._cross_from_basis(Sg,dss,Sg)
            lap += 2*np.real(second + gradgrad)
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-10): raise FloatingPointError("Non-finite or strongly negative physical 4c DHF density")
        return rho,lap

    def gradient_values(self,coords,non0tab=None): return self._rho_grad_fast(coords,non0tab=non0tab)
    def point(self,x):
        """rho, gradient, Hessian and Laplacian at a single point."""
        rho,grad,h,lap=self.derivatives(np.asarray(x)[None,:]); return float(rho[0]),grad[0],h[0],float(lap[0])
    def scalar_value(self,coords,non0tab=None):
        """rho of the DHF density at the points (large + small component)."""
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        L=self.mol.eval_gto('GTOval_spinor',arr,non0tab=non0tab); S=self.mol.eval_gto('GTOval_sp_spinor',arr,non0tab=non0tab); sc=0.5/self.c
        L0=np.zeros((len(arr),2,self.n2c),complex); L0[:,0,:]=L[0]; L0[:,1,:]=L[1]
        S0=np.zeros((len(arr),2,self.n2c),complex); S0[:,0,:]=sc*S[0]; S0[:,1,:]=sc*S[1]
        dll=self.dm[:self.n2c,:self.n2c]; dss=self.dm[self.n2c:,self.n2c:]
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-10): raise FloatingPointError("Non-finite or strongly negative physical 4c DHF density")
        return rho
