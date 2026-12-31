"""Four-component Dirac-Kohn-Sham NMR shielding (restricted magnetic balance, London orbitals).

PySCF's four-component NMR (pyscf.prop.nmr.dhf) is written for Dirac-Hartree-Fock: its first-order Fock matrix has
the full exchange and no exchange-correlation term, and its response applies get_veff to the response density,
which for DKS is not the exchange-correlation kernel. This module keeps PySCF's one-electron derivative integrals,
its Coulomb and exchange derivative builds (vj, vk separately) and its response solver, and replaces the parts that
are wrong for DKS:

* first-order Fock matrix: h1 + vj - a_x vk + h10_xc, where a_x is the exact-exchange fraction and h10_xc is the
  derivative of the exchange-correlation matrix through the field-dependent basis at fixed density matrix. On the
  DFT grid: large components get the London phase factor, derivative (i/2)[(R_mu - R_nu) x r]_k; small
  components get the same factor and the magnetic-balance term sigma.A_k chi with A_k = 1/2 e_k x (r - R_mu)
  (both conventions checked against libcint's int1e_govlp, int1e_spgsp and int1e_giao_sa10sp to 1e-10);
* response: PySCF's DHF/DKS response function (mf.gen_response), whose exchange-correlation part is r_fxc, with
  the multicollinear kernel (Li, Pu, Zhang & Truhlar), so that the spin magnetization induced through spin-orbit
  coupling responds in every direction (a collinear kernel would not let m_x, m_y respond).

Closed shells, LDA and GGA functionals (hybrids included). Checks (tests/unit/test_nmr4c_dks.py): with the exact
exchange fraction 1 and no XC the result is PySCF's DHF NMR; for c -> large it tends to the nonrelativistic GIAO
RKS shielding of PySCF; atoms are isotropic; the shielding is independent of the molecule's position.
"""
from __future__ import annotations

import numpy as np

SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def _centres(mol):
    loc = mol.ao_loc_2c()
    cen = np.zeros((loc[-1], 3))
    for b in range(mol.nbas):
        cen[loc[b]:loc[b + 1]] = mol.atom_coord(mol.bas_atom(b))
    return cen


def h10_xc(mf, dm0=None, block=20000):
    """Derivative of the four-component XC matrix with respect to B through the GIAO/RMB basis at fixed dm0
    (the scalar XC potential of the closed-shell ground state; its magnetization is zero)."""
    from pyscf import lib
    mol = mf.mol
    c = lib.param.LIGHT_SPEED
    dm0 = mf.make_rdm1() if dm0 is None else dm0
    ni = mf._numint
    n2c = mol.nao_2c()
    # scalar XC potential on the grid from the 4c density (rho only: m = 0 for a closed shell)
    grids = mf.grids
    cen = _centres(mol)
    out = np.zeros((3, 2 * n2c, 2 * n2c), complex)
    xctype = ni._xc_type(mf.xc)
    deriv = 1 if xctype == "GGA" else 0
    for p0 in range(0, grids.weights.size, block):
        r = grids.coords[p0:p0 + block]
        w = grids.weights[p0:p0 + block]
        aoL = mol.eval_gto("GTOval_spinor_deriv%d" % deriv, r)              # (2, comp, ng, n2c) or (2, ng, n2c)
        aoS = mol.eval_gto("GTOval_ipsp_spinor" if deriv else "GTOval_sp_spinor", r)
        if deriv:
            aoS0 = mol.eval_gto("GTOval_sp_spinor", r)
            aoS = np.concatenate([aoS0[:, None], aoS], axis=1)               # (2, 4, ng, n2c)
            L0, S0 = aoL[:, 0], aoS[:, 0]
        else:
            L0, S0 = aoL, aoS
        DLL, DSS = dm0[:n2c, :n2c], dm0[n2c:, n2c:]
        # density and (for GGA) its gradient, large + small (small scaled by 1/(4c^2))
        def dens(a0, D, scale, ad=None):
            t = np.einsum("sgi,ij,sgj->g", a0.conj(), D, a0).real * scale
            if ad is None:
                return t
            g = np.array([2 * np.einsum("sgi,ij,sgj->g", a0.conj(), D, ad[:, x]).real for x in range(3)]) * scale
            return t, g
        if deriv:
            rL, gL = dens(L0, DLL, 1.0, aoL[:, 1:4])
            rS, gS = dens(S0, DSS, 0.25 / c ** 2, aoS[:, 1:4])
            rho = np.vstack([rL + rS, gL + gS])
        else:
            rho = dens(L0, DLL, 1.0) + dens(S0, DSS, 0.25 / c ** 2)
        from pyscf.dft import numint as _numint
        exc, vxc = _numint.NumInt().eval_xc_eff(mf.xc, rho, deriv=1, xctype=xctype)[:2]
        vxc = np.atleast_2d(vxc)
        if deriv:
            vrho, vgrad = vxc[0], vxc[1:4]
        else:
            vrho, vgrad = vxc[0], None
        Rxr = np.cross(cen[None, :, :], r[:, None, :])                     # (ng, n2c, 3)
        for k in range(3):
            # London phase on large and small components: (i/2)[(R_mu - R_nu) x r]_k v
            for blk, a0, ad, sc in (((slice(0, n2c), slice(0, n2c)), L0, aoL[:, 1:4] if deriv else None, 1.0),
                                    ((slice(n2c, None), slice(n2c, None)), S0, aoS[:, 1:4] if deriv else None,
                                     0.25 / c ** 2)):
                a = np.einsum("sgi,g,gi,sgj->ij", a0.conj(), w * vrho, Rxr[:, :, k], a0)
                if deriv:
                    # GGA: v_sigma terms 2 vgrad . grad(phi_mu^+ phi_nu), with the same phase factor
                    for x in range(3):
                        t = np.einsum("sgi,g,gi,sgj->ij", ad[:, x].conj(), w * vgrad[x], Rxr[:, :, k], a0)
                        t += np.einsum("sgi,g,gi,sgj->ij", a0.conj(), w * vgrad[x], Rxr[:, :, k], ad[:, x])
                        a += t
                    # derivative of the phase factor itself inside the gradient: grad of (R_mu x r)_k
                    for x in range(3):
                        e = np.zeros(3)
                        e[x] = 1.0
                        dRxr = np.cross(cen, e)[None, :, k]                       # d/dr_x (R_mu x r)_k
                        a += np.einsum("sgi,g,gi,sgj->ij", a0.conj(), w * vgrad[x], np.broadcast_to(
                            dRxr, (len(w), n2c)), a0)
                out[k][blk] += sc * 0.5j * (a - a.conj().T)
            # magnetic balance: <sigma.A_k chi_mu | v | sigma.p chi_nu> + h.c. (small-small, 1/(4c^2))
            e = np.zeros(3)
            e[k] = 1.0
            A = 0.5 * np.cross(e[None, None, :], r[:, None, :] - cen[None, :, :])
            sAchi = np.einsum("xst,gix,tgi->sgi", SIGMA, A, L0)
            m = np.einsum("sgi,g,sgj->ij", sAchi.conj(), w * vrho, S0)
            if deriv:
                for x in range(3):
                    # gradient of (sigma.A chi): sigma.(dA/dx) chi + sigma.A dchi/dx
                    dA = 0.5 * np.cross(e, np.eye(3)[x])
                    gs = np.einsum("xst,x,tgi->sgi", SIGMA, dA, L0) + np.einsum("xst,gix,tgi->sgi", SIGMA, A,
                                                                                aoL[:, 1 + x])
                    m += np.einsum("sgi,g,sgj->ij", gs.conj(), w * vgrad[x], S0)
                    m += np.einsum("sgi,g,sgj->ij", sAchi.conj(), w * vgrad[x], aoS[:, 1 + x])
            out[k][n2c:, n2c:] += (m + m.conj().T) * 0.25 / c ** 2
    return out


class DKSNMR:
    """NMR shielding of a closed-shell PySCF four-component DKS (or DHF) object, GIAO + RMB."""

    def __init__(self, mf):
        from pyscf.prop.nmr import dhf as N
        self.mf, self.N = mf, N
        self.obj = N.NMR(mf)
        self.obj.verbose = 0
        self.obj.mb = "RMB"
        self.obj.cphf = True
        self.is_ks = hasattr(mf, "xc") and mf.xc not in (None, "", "HF", "hf")
        if self.is_ks:
            ni = mf._numint
            omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
            if omega != 0:
                raise NotImplementedError("range-separated hybrids are not supported in the DKS NMR")
            self.hyb = hyb
        else:
            self.hyb = 1.0

    def h10(self):
        from pyscf import lib
        N = self.N
        mol, mf = self.mf.mol, self.mf
        dm0 = mf.make_rdm1()
        n2c = mol.nao_2c()
        c = lib.param.LIGHT_SPEED
        t1 = mol.intor("int1e_giao_sa10sp_spinor", 3)
        v1 = mol.intor("int1e_giao_sa10nucsp_spinor", 3)
        vj, vk = N._call_rmb_vhf1(mol, dm0, "giao")
        h1 = vj - self.hyb * vk
        for i in range(3):
            t1cc = t1[i] + t1[i].conj().T
            h1[i, :n2c, n2c:] += t1cc * .5
            h1[i, n2c:, :n2c] += t1cc * .5
            h1[i, n2c:, n2c:] += -t1cc * .5 + (v1[i] + v1[i].conj().T) * (.25 / c ** 2)
        tg = mol.intor("int1e_spgsp_spinor", 3)
        vg = mol.intor("int1e_gnuc_spinor", 3)
        wg = mol.intor("int1e_spgnucsp_spinor", 3)
        vj, vk = N._call_giao_vhf1(mol, dm0)
        h1 += vj - self.hyb * vk
        for i in range(3):
            h1[i, :n2c, :n2c] += vg[i]
            h1[i, n2c:, :n2c] += tg[i] * .5
            h1[i, :n2c, n2c:] += tg[i].conj().T * .5
            h1[i, n2c:, n2c:] += wg[i] * (.25 / c ** 2) - tg[i] * .5
        if self.is_ks:
            h1 += h10_xc(mf, dm0)
        return h1

    def shielding(self):
        from functools import reduce
        N, obj, mf = self.N, self.obj, self.mf
        mol = mf.mol
        C, occ = mf.mo_coeff, mf.mo_occ
        h1 = self.h10()
        h1mo = np.asarray([reduce(np.dot, (C.conj().T, x, C[:, occ > 0])) for x in h1])
        s1 = N.make_s10(mol, None, "RMB")
        s1mo = np.asarray([reduce(np.dot, (C.conj().T, x, C[:, occ > 0])) for x in s1])
        orbo = C[:, occ > 0]
        nmo, nocc = C.shape[1], orbo.shape[1]
        vresp = mf.gen_response(hermi=1)

        def vind(mo1):
            dm1 = np.asarray([reduce(np.dot, (C, x, orbo.conj().T)) for x in mo1.reshape(-1, nmo, nocc)])
            dm1 = dm1 + dm1.transpose(0, 2, 1).conj()
            v1 = vresp(dm1)
            return np.asarray([reduce(np.dot, (C.conj().T, x, orbo)) for x in v1]).ravel()
        from pyscf.prop.nmr import rhf as RN
        mo10, mo_e10 = RN.solve_mo1(obj, mf.mo_energy, C, occ, h1mo, s1mo, vind)
        obj.mo10, obj.mo_e10 = mo10, mo_e10
        self.mo10 = mo10
        dia = obj.dia(mol, mf.make_rdm1())
        para = obj.para(mol, mo10, C, occ)[0]
        e11 = dia + para
        from pyscf.data import nist
        return e11 * nist.ALPHA ** 2 * 1e6


class DKSCurrentDensity:
    """J(r)[gamma, tau] = d j_gamma / d B_tau of a closed-shell 4c DKS state (RMB, London orbitals, coupled XC
    response by multicollinear mcfun): the 4c current operator c alpha is field independent, so only the
    first-order spinors change from the DHF case (catrina.nmr4c.current_density). Biot-Savart of it equals the DKS
    shielding (test_nmr4c_dks)."""

    label = "four-component DKS (Dirac-Coulomb), RMB London orbitals, spin-orbit coupling included"

    def __init__(self, mf):
        if getattr(mf, "collinear", "col") != "mcol" and hasattr(mf, "xc"):
            mf.collinear = "mcol"
        self.mf = mf
        n = DKSNMR(mf)
        self.shielding_ppm = n.shielding()
        self.mo10 = n.mo10

    def tensor(self, P, block=4000):
        from catrina.nmr4c import current_density
        J = current_density(self.mf, np.asarray(P, float).reshape(-1, 3), "giao", self.mo10, block=block)
        return np.transpose(J, (1, 2, 0))
