"""HDF5 store of factorized two-electron integrals (Cholesky or density-fitting vectors) with out-of-core use.

The vectors L^P (scalar AO pairs, (M, n, n), real) or the four-component spinor vectors V^P (M, 2, n2c, n2c),
complex) are written in chunks of `chunk` vectors with gzip compression. Every chunk carries a SHA-256
checksum that is verified on reading; the file records the decomposition (method, tau or auxiliary basis),
the basis and geometry fingerprints and the shapes. All consumers read the vectors chunk by chunk, so the peak
memory is one chunk plus the result:

* Coulomb and exchange matrices (scalar AO, and four-component in the PySCF DHF layout);
* the half-transformed MO vectors B^P_ij = C1^+ L^P C2 (written back to the same file, again in chunks);
* MO integrals (ij|kl) of any block, assembled from the stored B vectors without the full four-index tensor
  of the other blocks.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

SCHEMA = "catrina-integral-store-v1"


def _fingerprint(mol):
    """Geometry, nuclear charges, basis, and what else changes the integrals or their order: Cartesian or
    spherical functions, the nuclear model (point / Gaussian / finite nuclei and their exponents), ECPs, the
    number of AOs and the PySCF/libcint version that computed them."""
    import pyscf
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mol.atom_coords()).tobytes())
    h.update(np.ascontiguousarray(mol.atom_charges()).tobytes())
    h.update(repr(sorted((k, repr(v)) for k, v in mol._basis.items())).encode())
    h.update(repr((bool(mol.cart), repr(getattr(mol, "nucmod", None)), repr(sorted((mol._ecp or {}).items())),
                   int(mol.nao_nr()), pyscf.__version__)).encode())
    try:
        h.update(np.ascontiguousarray(mol._env[mol._atm[:, 3] if mol._atm.shape[1] > 3 else []]).tobytes())
    except Exception:                         # noqa: BLE001 - the nuclear-model slots of _env are optional
        pass
    return h.hexdigest()


class IntegralStore:
    def __init__(self, path, mode="r"):
        import h5py
        self.path = path
        self.h = h5py.File(path, mode)

    # ------------------------------------------------------------ writing
    @classmethod
    def create(cls, path, mol, vectors, kind, info, chunk=64):
        """kind: 'scalar' (L (M, n, n)) or 'spinor4c' (V (M, 2, n2c, n2c))."""
        st = cls(path, "w")
        h = st.h
        h.attrs["schema"] = SCHEMA
        h.attrs["kind"] = kind
        h.attrs["info"] = json.dumps(info, default=str)
        h.attrs["fingerprint"] = _fingerprint(mol)
        h.attrs["n_vectors"] = int(len(vectors))
        h.attrs["chunk"] = int(chunk)
        g = h.create_group("vectors")
        sums = []
        for k, i0 in enumerate(range(0, len(vectors), chunk)):
            blk = np.ascontiguousarray(vectors[i0:i0 + chunk])
            g.create_dataset(f"{k:06d}", data=blk, compression="gzip", compression_opts=4)
            sums.append(hashlib.sha256(blk.tobytes()).hexdigest())
        h.attrs["checksums"] = json.dumps(sums)
        h.flush()
        return st

    # ------------------------------------------------------------ reading
    @property
    def kind(self):
        return str(self.h.attrs["kind"])

    @property
    def info(self):
        return json.loads(self.h.attrs["info"])

    def check(self, mol):
        if self.h.attrs.get("schema") != SCHEMA:
            raise ValueError(f"{self.path}: not a {SCHEMA} file")
        if self.h.attrs["fingerprint"] != _fingerprint(mol):
            raise ValueError(f"{self.path}: the stored integrals belong to another molecule or basis")
        return True

    def chunks(self, verify=True):
        sums = json.loads(self.h.attrs["checksums"])
        names = sorted(self.h["vectors"])
        if len(names) != len(sums):
            raise IOError(f"{self.path}: {len(names)} vector chunks stored, {len(sums)} checksums (incomplete file)")
        for k, name in enumerate(names):
            blk = np.asarray(self.h["vectors"][name])
            if verify and hashlib.sha256(np.ascontiguousarray(blk).tobytes()).hexdigest() != sums[k]:
                raise IOError(f"{self.path}: checksum mismatch in vector chunk {name}")
            yield blk

    def close(self):
        self.h.close()

    # ------------------------------------------------------------ out-of-core consumers
    def jk_scalar(self, dm):
        """J and K of a (real or complex) AO density from scalar vectors, chunk by chunk."""
        from catrina.integrals_lowrank import jk_gemm
        J = K = 0
        dm = np.asarray(dm)
        for L in self.chunks():
            j, k = jk_gemm(np.asarray(L), dm)
            J = J + j
            K = K + k
        return J, K

    def jk_4c(self, dm):
        """Dirac-Coulomb J and K in PySCF's DHF layout ([L; S] spinor basis) from 4c spinor vectors:
        (pq|rs) = sum_P A_P[q, p] conj(A_P[r, s]) with A_P = blockdiag(V_P[LL], V_P[SS]), hence
        J = sum_P A_P^T Tr(conj(A_P) D) and K = sum_P A_P^T D conj(A_P)."""
        J = K = 0
        for V in self.chunks():
            n2c = V.shape[-1]
            A = np.zeros((len(V), 2 * n2c, 2 * n2c), complex)
            A[:, :n2c, :n2c] = V[:, 0]
            if V.shape[1] == 2:
                A[:, n2c:, n2c:] = V[:, 1]
            M, N = A.shape[0], A.shape[1]
            Ac = A.conj()
            tr = Ac.reshape(M, N * N) @ np.ascontiguousarray(np.asarray(dm).T).reshape(N * N)
            J = J + (tr @ np.ascontiguousarray(A.transpose(0, 2, 1)).reshape(M, N * N)).reshape(N, N)
            T = np.matmul(A.transpose(0, 2, 1), dm)                     # A_P^T D
            K = K + np.ascontiguousarray(T.transpose(1, 0, 2)).reshape(N, M * N) @ Ac.reshape(M * N, N)
        return J, K

    def write_mo_vectors(self, name, C1, C2, chunk=None):
        """B^P_ij = C1^+ L^P C2 (scalar vectors) written chunk by chunk under mo/<name>."""
        g = self.h.require_group("mo")
        if name in g:
            del g[name]
        out = g.create_group(name)
        sums = []
        for k, L in enumerate(self.chunks()):
            B = np.einsum("pi,Ppq,qj->Pij", C1.conj(), L, C2, optimize=True)
            out.create_dataset(f"{k:06d}", data=B, compression="gzip", compression_opts=4)
            sums.append(hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest())
        out.attrs["checksums"] = json.dumps(sums)
        self.h.flush()

    def mo_eri(self, name1, name2):
        """(ij|kl) = sum_P B1^P_ij B2^P_kl from two stored MO vector sets (only the requested block)."""
        g = self.h["mo"]
        out = 0
        for a, b in zip(self._mo_blocks(name1), self._mo_blocks(name2)):
            out = out + np.einsum("Pij,Pkl->ijkl", a, b, optimize=True)
        return out

    def _mo_blocks(self, name, verify=True):
        """The stored MO vector chunks, each checked against the checksum written with it."""
        g = self.h["mo"][name]
        sums = json.loads(g.attrs["checksums"])
        names = sorted(g)
        if len(names) != len(sums):
            raise IOError(f"{self.path}: mo/{name} has {len(names)} chunks and {len(sums)} checksums")
        for k, nm in enumerate(names):
            blk = np.asarray(g[nm])
            if verify and hashlib.sha256(np.ascontiguousarray(blk).tobytes()).hexdigest() != sums[k]:
                raise IOError(f"{self.path}: checksum mismatch in mo/{name}/{nm}")
            yield blk
