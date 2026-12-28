# CATRINA engine, part p15_density_reference_contract_backstop: DENSITY-REFERENCE CONTRACT BACKSTOP
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 11645-11716 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# ---------------------------------------------------------------------------
# DENSITY-REFERENCE CONTRACT BACKSTOP
# ---------------------------------------------------------------------------
# The field interface contract requires BOTH 4c density implementations
# to expose an independent gradient reference oracle.  In a source-integrated
# release this method lives directly on DHFPhysicalDensity4C.  Keep a defensive
# class-level backstop here so a merge/cherry-pick that accidentally drops the
# method body cannot make the executable fail at startup after expensive work.
# The numerical implementation is intentionally identical to the independent
# reference oracle defined for DHFPhysicalDensity4C above; this backstop only
# restores the class attribute when it is absent/non-callable.
if not callable(getattr(DHFPhysicalDensity4C, "_rho_grad_reference", None)):
    def _dhf_reference_backstop(self, coords, non0tab=None):
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        Lval=self.mol.eval_gto('GTOval_spinor',arr,non0tab=non0tab)
        Sval=self.mol.eval_gto('GTOval_sp_spinor',arr,non0tab=non0tab)
        L1=self.mol.eval_gto('GTOval_spinor_deriv1',arr,non0tab=non0tab)
        S=self.mol.eval_gto('GTOval_ipsp_spinor',arr,non0tab=non0tab)
        n=len(arr)
        exp_val=(2,n,self.n2c)
        exp_L1=(2,4,n,self.n2c)
        exp_S=(2,3,n,self.n2c)
        if Lval.shape != exp_val or Sval.shape != exp_val:
            raise ValueError(
                f"Reference spinor value shape mismatch: "
                f"L={Lval.shape}, S={Sval.shape}, expected={exp_val}"
            )
        if L1.shape != exp_L1:
            raise ValueError(
                f"Reference GTOval_spinor_deriv1 shape mismatch: "
                f"{L1.shape}, expected={exp_L1}"
            )
        if S.shape != exp_S:
            raise ValueError(
                f"Reference GTOval_ipsp_spinor shape mismatch: "
                f"{S.shape}, expected={exp_S}"
            )
        sc=0.5/self.c
        dll=self.dm[:self.n2c,:self.n2c]
        dss=self.dm[self.n2c:,self.n2c:]
        L0=np.empty((n,2,self.n2c),complex)
        S0=np.empty((n,2,self.n2c),complex)
        L0[:,0,:]=Lval[0]
        L0[:,1,:]=Lval[1]
        S0[:,0,:]=sc*Sval[0]
        S0[:,1,:]=sc*Sval[1]
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        grad=[]
        for a in range(3):
            La=np.empty((n,2,self.n2c),complex)
            Sa=np.empty((n,2,self.n2c),complex)
            La[:,0,:]=L1[0,a+1]
            La[:,1,:]=L1[1,a+1]
            Sa[:,0,:]=sc*S[0,a]
            Sa[:,1,:]=sc*S[1,a]
            grad.append(2*np.real(
                self._cross_from_basis(La,dll,L0)
                + self._cross_from_basis(Sa,dss,S0)
            ))
        grad=np.column_stack(grad)
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-10):
            raise FloatingPointError(
                "Non-finite or strongly negative physical 4c DHF reference density"
            )
        return rho,grad

    DHFPhysicalDensity4C._rho_grad_reference = _dhf_reference_backstop
    DHFPhysicalDensity4C._rho_grad_reference.__name__ = "_rho_grad_reference"
