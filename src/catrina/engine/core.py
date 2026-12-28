#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CATRINA engine -- relativistic QTAIM analysis of a four-component Dirac-Coulomb-Breit density
=============================================================================================

CATRINA: Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis.
This module is the computational engine of CATRINA 1.0 (engine revision 118.2.2, the
former qtaim_soc.py).  The graphical interface (``catrina``) drives it as a subprocess
(batch runs) and as a local analysis server (maps, cubes, Laplacian critical points).

Layout
------
This file is the master of ceremonies of the engine: imports, the functions whose source text is the
identity of the persistent 4c SCF cache, the part loader, the stages of the pipeline and the entry point.
The rest of the engine lives in ``core_parts/pNN_<section>.py`` (index: ``core_parts/INDEX.md``), executed in
order into this module's namespace. ``catrina-engine --parts`` lists the parts and their load times,
``catrina-engine --where NAME`` says in which file and line a function is defined, and every run ends with
the table of the stages it went through (time, calls, part, and the exceptions a stage raised).

Purpose
-------
This program performs a Quantum Theory of Atoms in Molecules (QTAIM) analysis of the
electron density of a molecule computed with the four-component (4c) Dirac-Hartree-Fock
method and the Dirac-Coulomb-Breit (DCB) Hamiltonian.  The density that is partitioned
is the *electronic* (positive-energy) part of the converged 4c state, isolated by a
molecular-mean-field exact two-component (MMF-X2C) decoupling and reconstructed as a
physical 4c charge density rho = rho_L + rho_S.  Spin-orbit coupling (SOC) is therefore
contained in every QTAIM quantity reported (critical points, basins, atomic populations,
localization/delocalization indices, kinetic energies, dipoles).

The starting point is an ordinary ORCA calculation (any Hamiltonian: non-relativistic,
ZORA, DKH2 or X2C).  ORCA provides the geometry, the basis set and converged orbitals;
the orbitals are used only as the initial guess of the new 4c calculation.

Usage
-----
    catrina-engine molecule.gbw                 # full workflow (DCB -> X2C -> QTAIM)
    catrina-engine molecule.gbw --dhf-interaction coulomb   # Dirac-Coulomb only
    catrina-engine molecule.gbw --analysis-server  # serve maps/cubes/Laplacian CPs to the GUI
    catrina-engine --self-test                  # numerical self-test suite
    catrina-engine --compare-molecular-graphs A.json B.json # compare two graphs
    catrina-engine --help                       # every option
    (``python3 -m catrina.engine`` is equivalent to ``catrina-engine``.)

Requirements: Python >= 3.10, numpy, scipy, pyscf (>= 2.5, with the zquatev
eigensolver recommended), psutil, h5py; optional: threadpoolctl, orjson, matplotlib.
The ORCA utility ``orca_2json`` must be on PATH (or a pre-exported <base>.json must be
present next to the .gbw file).

Scientific pipeline (one call of main_workflow)
-----------------------------------------------
 1. ORCA extraction.  ``orca_2json`` exports <base>.json/.bson from <base>.gbw with the
    basis set, geometry, MO coefficients/energies/occupations and the one-electron
    integrals S, T, V, H (non-relativistic and, when present, relativistic) of the
    source calculation.  The integrals are cached in an HDF5 store.
 2. Molecule and basis.  The ORCA basis is converted shell by shell to a PySCF Mole;
    the ORCA AO ordering, sign and normalization conventions are mapped onto PySCF
    and certified by comparing the ORCA and PySCF overlap matrices.
 3. Initial guess.  The source occupied orbitals (orthonormal in the source metric) are
    written into a PySCF checkpoint and projected onto the 4c restricted-kinetic-balance
    (RKB) spinor basis by PySCF's DHF checkpoint projection.
 4. Four-component SCF.  A Kramers-restricted Dirac-Hartree-Fock (RDHF) calculation with
    the DCB Hamiltonian (Coulomb + Gaunt + Breit gauge term, (SS|SS) integrals included)
    is converged in three stages: (LL|LL) only, + (SS|LL), + (SS|SS).  The converged
    density, Fock matrix and orbitals are stored in a persistent cache (<base>_calc/SCF)
    that is reused by later runs of any program version.
    Open-shell references (Kramers-unrestricted DHF) use a convergence ladder (plain
    DIIS, a second-order SCF restricted to no-pair rotations with an MOM polish, then
    damped/level-shifted DIIS) and an electronic (no-pair) stability analysis that
    excludes rotations into the negative-energy branch; genuine instabilities are
    followed.  DIIS is abandoned early when it stagnates; the second-order step uses the
    exact DCB gradient with a Dirac-Coulomb Hessian (quasi-Newton); a cache of an older
    SCF engine with the same molecule and Hamiltonian seeds a warm restart.
 5. Decoupling.  The converged 4c Fock matrix is diagonalized in the 4c metric; its upper
    half of eigenvectors spans the electronic (positive-energy) space.  The MMF-X2C
    embedding U (U^H S4 U = S2) and the projector P+ = U S2^-1 U^H S4 are built from them.
    The 4c density is projected (D+ = P+ D P+^H), carried to the 2c picture and
    reconstructed as the physical 4c density of the positive-energy state.  The
    retention of the density and the negative-energy occupation are certified in the
    basis-invariant S4^(1/2) metric.
 6. Density field.  ``PhysicalDensity4C`` evaluates rho, grad rho, the Hessian and
    kinetic-energy densities of that 4c density on arbitrary points.  The density is
    factored as D = C C^H with occupied spinors C; Kramers pairs (psi, T psi) halve the
    work exactly.  Large-component spinors use the scalar AOs, small-component spinors
    the kinetic-balance functions (-i/2c) sigma.grad chi.
 7. Topology.  All critical points (CPs) of rho are located by damped Newton iterations
    from nuclear, pair, triad, quadruple and shell seeds; the inventory must satisfy the
    Poincare-Hopf relation n - b + r - c = 1.  Every BCP is connected to its two nuclear
    attractors by gradient paths.  A CP is converged when |grad rho| < 1e-10 or when the
    Newton step |H^-1 grad rho| < 1e-11 bohr (needed near heavy nuclei, where the
    curvature reaches 1e5-1e9 au); a heavy nucleus whose decoupled density has a tiny
    core dip (local minimum) is taken as its own attractor.  Non-nuclear attractors
    (NNA, e.g. metal clusters) become pseudo-atoms NNA1, NNA2, ... with their own basins
    (QTAIMAttractorMolecule); CP pairs close to annihilation (BCP-RCP, RCP-CCP, NNA-BCP)
    are reported by their persistence |d rho| (qtaim_structural_stability.json).
 8. Interatomic surfaces (IAS).  Each zero-flux surface is the stable manifold of a BCP.
    It is traced as a family of gradient paths launched from a small ring around the
    BCP in the plane of its two negative-curvature eigenvectors (Dormand-Prince 5(4)
    integration, arclength or radial parametrization), triangulated, and repaired near
    ring and cage CPs (RCP seams, CCP-terminated lanes).  Over-spaced endpoint
    intervals are halved until the AIMAll spacing rule holds (ridges of the path family
    included); the hole around an RCP is filled from a circle or, for nearly
    coalescing BCP/RCP pairs, from a segment.
 9. Basin integration (PROAIM-type).  Each atom is integrated over a beta sphere (no
    surface search) plus rays outside it.  Every ray is intersected with the IAS meshes;
    its segments are assigned by crossing parity, by local side witnesses, or by
    gradient-path labels when the geometry alone is ambiguous.  Radial Gauss-Legendre
    panels integrate rho r^2 along the owned segments.  Outer shells extend the domain
    (adaptively beyond the default 13 bohr for diffuse densities) until the omitted
    electron mass is below tolerance.  If only the electron closure fails, the basin is
    rebuilt with 2x/4x more ray directions (closure-driven angular escalation).
    When the surface construction fails, the mesh-free label-PROAIM backend integrates
    the basins from gradient-path labels along Lebedev rays (escalated 1202...5810);
    basins that rays leave and re-enter (NNAs, cage atoms) are rebuilt on an adaptive
    spherical-triangle rule refined towards the kink curves of their angular integrand.
    An isolated atom (one nucleus) is reported directly: its basin is all space.
10. Properties.  On the basin quadrature points the program integrates N(A), the
    Laplacian L(A), the kinetic energies K(A), G(A) and the Dirac kinetic energy T(A),
    first moments (atomic dipoles, split into intra-atomic and bond-charge-flow parts),
    and the atomic overlap matrices Q_A of the occupied spinors, which give the
    localization (LI) and delocalization (DI) indices.  Gauss's theorem replaces the
    volume Laplacian inside the beta spheres.
11. Molecular graph.  CP descriptors (rho, Laplacian, Hessian eigenvalues, ellipticity,
    G, K, T_D, virial-based V and H, ...) are tabulated, bond paths are traced, and the
    graph is exported as JSON, an interactive 3D HTML viewer, an XYZ file and a PNG.
    The viewer also shows atomic basin paths, interatomic-surface paths and the
    rho = 0.001 envelopes of selected atoms (--qtaim-flow-atoms); 2D maps of rho and of
    the Laplacian with gradient paths, IAS traces and filled basins, and a gradient-field
    portrait (dense field lines of grad rho, IAS traces and bond paths) are written for the
    molecular plane, a mirror plane or chosen planes (--qtaim-plane "auto;1,2,3").  Every
    BCP is classified (covalent, intermediate, ionic, hydrogen bond, weak closed shell,
    NNA bond); hydrogen bonds and weak contacts are drawn as dashed bond paths.  The CP
    coordinates are written to critical_points.xyz and critical_point_coordinates.csv.

Units: atomic units throughout (bohr, hartree, e, e/bohr^3); molecular-graph files also
list positions in angstrom.  Speed of light c = 137.0359895 a.u.  Nuclear model:
Gaussian (finite) nucleus for the 4c Hamiltonian.

Output layout
-------------
<base>_calc/SCF/DCB/            persistent converged 4c state (density, Fock, orbitals)
<base>_calc/SCF/ORCA/           orca_2json export and HDF5 integral cache
<base>_calc/QTAIM/INPUT/        persistent decoupled positive-energy density
<base>_qtaim_v<version>_artifacts/
    <base>_execution.log        complete log of the run
    qtaim_x2c_projected_dhf/    QTAIM results of the authoritative density:
        atomic_properties.csv/.json, qtaim_properties_summary.csv, pair_DI.csv,
        critical_point_properties.csv/.json, molecular_graph.html/.json/.xyz/.png,
        critical_points.xyz, critical_point_coordinates.csv,
        qtaim_plane_density.png, qtaim_plane_laplacian.png,
        qtaim_plane_gradient_portrait.png, qtaim_structural_stability.json,
        ias_mesh.npz, basin_checkpoint.npz and all certificates
<base>_qtaim_properties.csv     summary table copied next to the input

Spinor-basis conventions
------------------------
4c spin-orbital basis of dimension 4n (n scalar AOs): [L_alpha, L_beta, S_alpha, S_beta].
Small-component basis functions: chi_S = (-i/2c) (sigma . grad) chi_L (kinetic balance).
Density matrix D4 (4n x 4n, complex Hermitian), metric S4 = blockdiag(S, S, T/2c^2, T/2c^2).
Charge density rho(r) = Re sum_{pq} F_p(r)^H D_pq F_q(r) = rho_L(r) + rho_S(r).

Code map (search for these names)
---------------------------------
Configuration ............ DEFAULTS, parser(), QTAIMRuntimeNamespace
Logging/resources ........ log(), fail(), _qtaim_resource_target(), _threadpool_limits
ORCA interface ........... load_orca_json(), run_orca_2json(), build_orca_integral_store(),
                           convert_orca_basis(), build_molecule(), parse_source_orbitals()
AO transfer .............. build_source_shell_layout(), validate_orca_and_pyscf_overlap(),
                           transfer_source_orbitals()
4c SCF ................... _configure_4c_solver(), _run_dhf_stage(), build_dhf(),
                           _qtaim_load_dcb_cache(), _qtaim_write_dcb_cache(),
                           _relativistic_density_completeness_gate()
X2C decoupling ........... _reconstruct_mmf_positive_energy_transform_from_4c_fock(),
                           project_dhf_density_to_x2c(), DensityRepresentation
Density field ............ PhysicalDensity4C, DHFPhysicalDensity4C, _qtaim_occupied_spinor_factor()
Critical points .......... find_cps(), _solve_cp_candidates(), poincare_hopf(),
                           verify_bcp_connectivity()
Interatomic surfaces ..... _build_bcp_seeded_ias_meshes(), _ias_regenerate_bcp_gradient_surface(),
                           _run_adaptive_ias_refinement()
Basin integration ........ _qtaim_build_ray_basin(), _qtaim_build_ray_basin_once(),
                           _qtaim_ray_segments_for_atom(), _qtaim_extend_basin_outer_shell()
Atomic properties ........ compute_properties(), _parallel_streaming_properties(),
                           _qtaim_property_block_core()
Molecular graph .......... _qtaim_export_molecular_graph(), _qtaim_trace_bond_paths(),
                           _qtaim_critical_point_properties(), _qtaim_compare_molecular_graphs()
Gradient-field pictures .. _qtaim_viz_flow_layers(), _qtaim_viz_atomic_envelope(), _qtaim_viz_plane_maps()
Open-shell DHF ........... _run_dhf_stage_open_shell(), _dhf_no_pair_soscf(), _dhf_no_pair_stability()
Isolated atom ............ _qtaim_isolated_atom_state()
Driver ................... main(), main_workflow(), run_qtaim_state (inside main_workflow)

Quality control
---------------
Every stage is guarded by explicit numerical certificates (electron counts, metric and
idempotency residuals, Kramers symmetry, Poincare-Hopf, BCP connectivity, IAS geometry,
mass closure, kinetic-energy sum rules).  A run ends with FINAL SCIENTIFIC STATUS:
PASS_INTERNAL_QC only when all mandatory gates pass; failures stop the run with a
diagnostic artifact instead of producing silently wrong numbers.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
from datetime import datetime, timezone
import glob
import hashlib
import inspect
import json
import math
import os
import multiprocessing as mp
import threading
import queue
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import textwrap
import gc
import functools
import contextlib
import copy
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from collections import OrderedDict
try:
    import resource                # POSIX only
except ImportError:                # Windows: peak memory comes from psutil instead
    resource = None
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================================================
# THE PARTS OF THE ENGINE
# =============================================================================================================
# core.py is the master of ceremonies: it holds the imports, the functions that define the identity of the
# persistent 4c SCF cache (verbatim, so that cached SCF solutions stay valid), the registry of the stages of
# the scientific pipeline and the entry point. Everything else lives in core_parts/pNN_*.py, executed here in
# their original order into this module's namespace (one module, one namespace: pickling, multiprocessing and
# inspect.getsource behave as before; tracebacks name the part). The bytecode of each part is cached in
# core_parts/__pycache__ like any imported module. ``catrina-engine --parts`` lists the parts, what each one
# defines and how long it took to load; ``catrina-engine --where NAME`` says where a function lives.
import importlib.machinery as _qtaim_importlib_machinery

_ENGINE_PARTS_DIR = Path(__file__).resolve().with_name("core_parts")
ENGINE_PARTS = []          # [{"name", "file", "seconds", "defines"}] in load order


def _load_part(name):
    path = _ENGINE_PARTS_DIR / f"{name}.py"
    loader = _qtaim_importlib_machinery.SourceFileLoader(f"{__name__}.{name}", str(path))
    before = set(globals())
    t0 = time.perf_counter()
    exec(loader.get_code(loader.name), globals())
    ENGINE_PARTS.append({"name": name, "file": str(path), "seconds": time.perf_counter() - t0,
                         "defines": sorted(set(globals()) - before)})

_load_part("p01_runtime_environment_libraries_and_constants")
_load_part("p02_scientific_basis_citation_ledger")
_load_part("p03_orca_6_0_integral_provider")
_load_part("p04_orca_extraction")
_load_part("p05_kinetic_balance_of_the_4c")

# --- kept in core.py: its source text is part of a cache identity (inspect.getsource) ---
def _dhf_spin_rotated_guess(mol, mf, target):
    """4c guess density: the occupied spinors of ``mf`` with their spin rotated so that the
    magnetization points along ``target``.

    The rotation acts on the large component only, through the spin-orbital form of the
    spinor AOs.  The small component is set to zero, as in the transferred source guess, and
    regenerated by the first Fock build.  The large components are then orthonormalized in
    the LL metric."""
    n2=int(mol.nao_2c()); nao=int(mol.nao_nr())
    C=np.asarray(mf.mo_coeff,complex); occ=np.asarray(mf.mo_occ,float)
    CL=C[:n2,occ>0.5]
    ca,cb=mol.sph2spinor_coeff(); Tsp=np.vstack([ca,cb])
    psi=Tsp@CL; pa,pb=psi[:nao],psi[nao:]
    S=mol.intor("int1e_ovlp")
    ab=np.trace(pa.conj().T@S@pb)
    M=np.array([2.0*np.real(ab),2.0*np.imag(ab),float(np.real(np.trace(pa.conj().T@S@pa)-np.trace(pb.conj().T@S@pb)))])
    n=M/max(float(np.linalg.norm(M)),1e-300); t=np.asarray(target,float); t=t/np.linalg.norm(t)
    k=np.cross(n,t); sk=float(np.linalg.norm(k)); th=float(np.arctan2(sk,float(n@t)))
    if sk<1e-12:
        k=np.array([1.0,0.0,0.0]) if abs(n[0])<0.9 else np.array([0.0,1.0,0.0]); k=k-(k@n)*n
    k=k/np.linalg.norm(k)
    sx=np.array([[0,1],[1,0]],complex); sy=np.array([[0,-1j],[1j,0]]); sz=np.diag([1.0,-1.0]).astype(complex)
    U=np.cos(th/2)*np.eye(2)-1j*np.sin(th/2)*(k[0]*sx+k[1]*sy+k[2]*sz)
    pa2=U[0,0]*pa+U[0,1]*pb; pb2=U[1,0]*pa+U[1,1]*pb
    CL2=np.linalg.solve(Tsp,np.vstack([pa2,pb2]))
    SLL=np.asarray(mol.intor("int1e_ovlp_spinor"),complex)
    w,v=np.linalg.eigh(CL2.conj().T@SLL@CL2)
    CL2=CL2@((v/np.sqrt(w))@v.conj().T)
    C4=np.vstack([CL2,np.zeros_like(CL2)])
    return C4@C4.conj().T


def _dhf_open_shell_orientation_check(mol, args, artifacts, mf):
    """Linear open-shell molecule: converge the other magnetization orientation as well, and
    keep the lower energy.

    A Kramers-unrestricted determinant has a family of nearly degenerate solutions that
    differ by the direction of the magnetization M, and the SCF settles on one of them.
    HgH (x2c-SVPall, Hg s, p, d decontracted, Dirac-Coulomb), from the transferred guess:
      M perpendicular to the axis (89.1 deg), E = -19647.9497853, rho not axially symmetric
      (5.5e-4).
    Started from that solution with its spin rotated onto the axis:
      M along the axis, E = -19647.9499300, i.e. 1.45e-4 hartree lower (Omega conserved).
    For the O2 triplet the perpendicular orientation is the one that corresponds to Omega = 0.
    No orientation is therefore assumed.  When M lies more than 5 deg off the axis, the
    alternative is the axis; otherwise it is a direction perpendicular to the axis.  Each
    alternative is converged from the rotated spinors with the full staged SCF and stability
    analysis, and the lower energy wins (--dhf-open-shell-orientation-check)."""
    if int(getattr(mol,"spin",0))==0 or str(getattr(args,"dhf_open_shell_orientation_check","linear")).lower()=="off":
        return mf
    rep=_dhf_open_shell_magnetization_report(mol,mf.make_rdm1(),None,args)
    if not rep.get("linear") or rep.get("angle_to_axis_deg") is None:
        return mf
    axis=np.asarray(rep["axis"],float); ang=float(rep["angle_to_axis_deg"])
    if ang>5.0:
        target=axis*np.sign(float(np.asarray(rep["magnetization"])@axis) or 1.0); kind="along the axis"
    else:
        perp=np.cross(axis,[1.0,0.0,0.0])
        if np.linalg.norm(perp)<1e-3:
            perp=np.cross(axis,[0.0,1.0,0.0])
        target=perp/np.linalg.norm(perp); kind="perpendicular to the axis"
    log(f"4c open-shell orientation check (linear molecule): converged with M {ang:.1f} deg from the axis, "
        f"E={float(mf.e_tot):.10f}; converging the alternative with M {kind}","SCF")
    try:
        Dg=_dhf_spin_rotated_guess(mol,mf,target)
    except Exception as exc:
        log(f"4c open-shell orientation check: rotated guess unavailable ({type(exc).__name__}: {exc}); "
            "the first solution is kept","WARN")
        return mf
    global _QTAIM_FAIL_LOG_LEVEL
    saved=getattr(args,"dhf_checkpoint_restart",True); args.dhf_checkpoint_restart=False
    args._qtaim_dhf_given_guess_only=True; _QTAIM_FAIL_LOG_LEVEL="WARN"
    try:
        mf2=build_dhf(mol,args,artifacts,Dg)
    except BaseException as exc:
        # build_dhf ends in fail() (RuntimeError) when its only guess does not converge: the
        # alternative orientation is then no separate minimum (OH: the lagged loop drifted
        # back towards the first orientation for 8 outer steps)
        if isinstance(exc,KeyboardInterrupt):
            raise
        log(f"4c open-shell orientation check: the alternative did not converge ({type(exc).__name__}: "
            f"{str(exc)[:160]}); the first solution is kept","WARN")
        args._qtaim_open_shell_orientation={"schema":"qtaim-open-shell-orientation-check-v1",
            "first":{"energy":float(mf.e_tot),"angle_to_axis_deg":ang},"alternative":{"converged":False,"target":kind},
            "kept":"first"}
        return mf
    finally:
        args.dhf_checkpoint_restart=saved
        args._qtaim_dhf_given_guess_only=False; _QTAIM_FAIL_LOG_LEVEL="FATAL"
    rep2=_dhf_open_shell_magnetization_report(mol,mf2.make_rdm1(),None,args)
    e1=float(mf.e_tot); e2=float(mf2.e_tot)
    keep2=bool(getattr(mf2,"converged",False) and e2<e1-1e-9)
    record={"schema":"qtaim-open-shell-orientation-check-v1","first":{"energy":e1,"angle_to_axis_deg":ang},
            "alternative":{"energy":e2,"angle_to_axis_deg":rep2.get("angle_to_axis_deg"),"target":kind},
            "kept":"alternative" if keep2 else "first","energy_difference":e2-e1}
    args._qtaim_open_shell_orientation=record
    try:
        write_json(Path(artifacts)/"open_shell_orientation_check.json",record)
    except Exception:
        pass
    log(f"4c open-shell orientation check: alternative E={e2:.10f} (M {rep2.get('angle_to_axis_deg',float('nan')):.1f} deg "
        f"from the axis), difference {e2-e1:+.2e} hartree -> keeping the {'alternative' if keep2 else 'first'} solution","SCF")
    return mf2 if keep2 else mf


def _dhf_kinetic_balance_selftest(strict=True):
    """Kinetic-balance audit on PySCF's bundled dzp-dkh basis (no external data).

    Hg: the contracted s set must fail (contracted 1s level below the primitive one and
    the exact Dirac value), and decontraction must leave every set within tolerance.  O:
    nothing to do.  The 4c embedding of a contracted density into the decontracted basis
    must conserve the electron count and the density at random points."""
    from types import SimpleNamespace
    lib_c=float(lib.param.LIGHT_SPEED)
    try:
        lib.param.LIGHT_SPEED=137.0359895
        args=SimpleNamespace(dhf_kinetic_balance="auto",dhf_kinetic_balance_tol=1e-4)
        def mk(basis):
            m=gto.Mole(); m.atom=[["Hg",(0,0,0)],["O",(0,0,3.6)]]; m.unit="Bohr"; m.basis=basis
            m.charge=0; m.spin=0; m.nucmod={"Hg":2,"O":2}; m.verbose=0; m.build(); return m
        mol=mk({"Hg":gto.basis.load("dzp-dkh","Hg"),"O":gto.basis.load("dzp-dkh","O")})
        rep=_dhf_kinetic_balance_plan(mol,args)
        hg_s=[r for r in rep["rows"] if r["label"]=="Hg" and r["l"]==0][0]
        o_rows=[r for r in rep["rows"] if r["label"]=="O"]
        Z=80; c=lib.param.LIGHT_SPEED; exact=c*c*(np.sqrt(1-(Z/c)**2)-1)
        ok1=bool(hg_s["decontract"] and hg_s["E_contracted"]<exact<hg_s["E_primitive"]+5.0
                 and hg_s["relative_error"]>1e-2 and hg_s["minimax_order_ok"])
        ok2=bool(not any(r["decontract"] for r in o_rows) and "O" not in rep["plan"])
        mol2=mk(_dhf_kinetic_balance_basis(mol,rep["plan"]))
        rep2=_dhf_kinetic_balance_plan(mol2,args)
        ok3=bool(not rep2["plan"] and mol2.nao_nr()>mol.nao_nr())
        T,defect=_dhf_basis_embedding_2c(mol2,mol)
        rng=np.random.default_rng(3); n4=2*mol.nao_2c()
        A=rng.standard_normal((n4,6))+1j*rng.standard_normal((n4,6))
        D=A@A.conj().T
        T4=scipy.linalg.block_diag(T,T); D2=T4@D@T4.conj().T
        S4a=dhf_mod.DHF(mol).get_ovlp(); S4b=dhf_mod.DHF(mol2).get_ovlp()
        ne_a=float(np.real(np.trace(S4a@D))); ne_b=float(np.real(np.trace(S4b@D2)))
        from pyscf.dft import r_numint as _rn
        P=rng.uniform(-1.5,1.5,(40,3))
        ra=np.asarray(_rn.eval_rho(mol,_rn.eval_ao(mol,P,with_s=True),D,xctype="LDA",hermi=1)).real.ravel()[:40]
        rb=np.asarray(_rn.eval_rho(mol2,_rn.eval_ao(mol2,P,with_s=True),D2,xctype="LDA",hermi=1)).real.ravel()[:40]
        ok4=bool(defect<1e-9 and abs(ne_a-ne_b)<=1e-8*max(1.0,abs(ne_a))
                 and float(np.max(np.abs(ra-rb)/np.maximum(np.abs(ra),1e-8)))<1e-8)
        res={"status":"PASS" if (ok1 and ok2 and ok3 and ok4) else "FAIL",
             "hg_s_relative_error":hg_s["relative_error"],"hg_s_contracted":hg_s["E_contracted"],
             "hg_s_primitive":hg_s["E_primitive"],"exact_point_dirac_1s":exact,
             "plan":rep["plan"],"after_plan":rep2["plan"],"embedding_defect":defect,
             "electrons":[ne_a,ne_b],"checks":[ok1,ok2,ok3,ok4]}
    finally:
        lib.param.LIGHT_SPEED=lib_c
    if strict and res["status"]!="PASS":
        raise AssertionError(f"kinetic-balance self-test failed: {res}")
    return res


# -----------------------------------------------------------------------------
# AO ordering / source-orbital transfer
# -----------------------------------------------------------------------------

_load_part("p06_orca_pyscf_ao_identity_contract")
_load_part("p07_dhf_x2c")

# --- kept in core.py: its source text is part of a cache identity (inspect.getsource) ---
def _run_dhf_stage(mf, dm, label, conv_tol, conv_tol_grad, max_cycle, coulomb_level, args, artifacts, enforce_time_reversal=True):
    """Run one official DHF SCF stage using the upstream HF kernel.

    PySCF's DHF kernel itself is a three-stage wrapper around hf.kernel.  When a
    caller supplies dm0 directly to mf.kernel(), the wrapper does not execute the
    LLLL/SSLL warm-up stages.  We reproduce those stages explicitly here so that a
    transferred ORCA density receives the same stabilization protocol as a native
    PySCF DHF guess.
    """
    if not hasattr(mf, '_coulomb_level'):
        return mf, False, np.nan, dm, RuntimeError('PySCF DHF object lacks required _coulomb_level staging attribute')
    mf._coulomb_level = str(coulomb_level).upper()
    mf.conv_tol = float(conv_tol)
    mf.conv_tol_grad = float(conv_tol_grad)
    mf.max_cycle = int(max_cycle)
    if hasattr(mf, 'diis_space'):
        mf.diis_space = max(int(mf.diis_space), 12)
    if hasattr(mf, 'diis_start_cycle'):
        mf.diis_start_cycle = 2
    if hasattr(mf, 'damp'):
        mf.damp = 0.0
    if hasattr(mf, 'level_shift'):
        mf.level_shift = 0.0

    tr = _dhf_time_reversal_residual(mf.mol, dm)
    if enforce_time_reversal and np.isfinite(tr) and tr > 5e-9 and mf.mol.spin == 0:
        log(f"{label}: symmetrizing transferred DHF density under time reversal; defect={tr:.3e}", "WARN")
        dm = _symmetrize_dhf_time_reversal(mf.mol, dm)
        tr = _dhf_time_reversal_residual(mf.mol, dm)
    if enforce_time_reversal and mf.mol.spin == 0 and np.isfinite(tr) and tr > 1e-7:
        return mf, False, np.nan, dm, RuntimeError(f"time-reversal defect {tr:.3e} after symmetrization")

    try:
        result = scf_hf.kernel(
            mf, float(conv_tol), float(conv_tol_grad), False,
            dm0=dm, conv_check=False
        )
        # IMPORTANT: pyscf.scf.hf.kernel is the module-level driver and returns
        # (converged, e_tot, mo_energy, mo_coeff, mo_occ).  Unlike mf.kernel(), it
        # does not populate the SCF object's public results by itself.  The old
        # code treated this 5-tuple as if it were a scalar energy, which produced
        # the exact ValueError seen in the H2 run.
        if isinstance(result, tuple) and len(result) == 5:
            scf_conv, e_tot, mo_energy, mo_coeff, mo_occ = result
        else:
            # Defensive compatibility path for nonstandard builds.
            scf_conv = bool(getattr(mf, 'converged', False))
            e_tot = result
            mo_energy = getattr(mf, 'mo_energy', None)
            mo_coeff = getattr(mf, 'mo_coeff', None)
            mo_occ = getattr(mf, 'mo_occ', None)
        mf.converged = bool(scf_conv)
        mf.e_tot = float(np.real(e_tot)) if np.isscalar(e_tot) and np.isfinite(e_tot) else np.nan
        if mo_energy is not None:
            mf.mo_energy = np.asarray(mo_energy)
        if mo_coeff is not None:
            mf.mo_coeff = np.asarray(mo_coeff)
        if mo_occ is not None:
            mf.mo_occ = np.asarray(mo_occ)

        ok = bool(mf.converged) and np.isfinite(mf.e_tot)
        if ok:
            if mo_coeff is not None and mo_occ is not None:
                dm_out = np.asarray(mf.make_rdm1(mf.mo_coeff, mf.mo_occ), complex)
            else:
                dm_out = np.asarray(dm, complex)
            err_ne = _dhf_electron_error(mf, dm_out)
            herm = np.linalg.norm(dm_out-dm_out.conj().T)/max(1.0,np.linalg.norm(dm_out))
            finite = bool(np.all(np.isfinite(dm_out)))
            log(f"{label}: converged E={mf.e_tot:.12f} Ha cycles={getattr(mf,'cycles',-1)} ne_err={err_ne:.3e} herm={herm:.3e}", "OK")
            if not finite: return mf, False, mf.e_tot, dm_out, RuntimeError("non-finite converged DHF density")
            if herm > 1e-9: return mf, False, mf.e_tot, dm_out, RuntimeError(f"Hermiticity defect {herm:.3e}")
            if err_ne > 1e-8: return mf, False, mf.e_tot, dm_out, RuntimeError(f"electron-number error {err_ne:.3e}")
            return mf, True, mf.e_tot, dm_out, None
        msg = f"SCF not converged after {getattr(mf,'cycles',-1)} cycles"
        log(f"{label}: not converged; converged_flag={bool(mf.converged)} E={result!r} cycles={getattr(mf,'cycles',-1)}", "WARN")
        return mf, False, (mf.e_tot if np.isfinite(mf.e_tot) else np.nan), dm, RuntimeError(msg)
    except Exception as exc:
        log(f"{label}: exception: {type(exc).__name__}: {exc}", "WARN")
        return mf, False, np.nan, dm, exc

_load_part("p08_dhf_x2c")

# --- kept in core.py: its source text is part of a cache identity (inspect.getsource) ---
def _configure_4c_solver(mol, args, interaction):
    mf, solver_name, kramers = _select_4c_solver(mol, args)
    mf.with_gaunt = interaction in {"gaunt", "breit"}
    mf.with_breit = interaction == "breit"
    # PySCF enables SSSS by default, but the production DCB contract must not
    # depend on an implicit backend default. Make the short-short channel explicit.
    mf.with_ssss = True
    return mf, solver_name, kramers


def _dhf_no_pair_stability(mf, args, nroots=3):
    """Electronic (no-pair) internal stability analysis of a converged DHF solution.

    Physics.  The Dirac-Hartree-Fock energy is a minimax functional: it is a minimum
    with respect to rotations of the occupied spinors into *positive-energy* virtual
    spinors and a maximum with respect to rotations into the *negative-energy*
    (positronic) branch.  PySCF's general ``mf.stability()`` diagonalizes the orbital
    Hessian over all virtuals, so every DHF solution looks "unstable": a rotation of one
    electron into the Dirac sea lowers the energy by about 2c^2 (~3.7e4 hartree).  That is
    the variational collapse that the no-pair approximation forbids, not a physical
    instability.  The meaningful test is therefore restricted to occupied -> electronic
    virtual rotations, which is what this function does.

    Method.  PySCF's DHF gradient/Hessian-vector generator (newton_ah.gen_g_hop_dhf) is
    used unchanged; the Davidson solver works in the subspace of rotation parameters whose
    virtual index belongs to the positive-energy branch (orbital energy > -c^2).  As in
    PySCF's own stability code, real rotation parameters are used (hop(x).real * 2).

    Returns a dict with the lowest eigenvalue, the corresponding full-length rotation
    vector (for instability following), the subspace dimensions and the wall time.
    """
    from pyscf.soscf import newton_ah
    t0 = time.perf_counter()
    mo, occ, eps = mf.mo_coeff, np.asarray(mf.mo_occ), np.asarray(mf.mo_energy)
    c = float(lib.param.LIGHT_SPEED)
    occidx = np.where(occ > 0)[0]
    viridx = np.where(occ == 0)[0]
    # (nvir, nocc) row-major layout of the rotation vector, as in gen_g_hop_ghf.
    keep = np.repeat(eps[viridx] > -c * c, len(occidx))
    # The Fock matrix (orbital-energy part of the Hessian and its diagonal) is always
    # the full converged operator.  The two-electron response kernel can be evaluated
    # at the Dirac-Coulomb level (--dhf-stability-hessian coulomb, default): Gaunt and
    # Breit are small (relative size ~1e-3) and do not decide the sign of the lowest
    # electronic eigenvalue, while each Breit response build is several times more
    # expensive than a Coulomb build.  "full" uses the complete DCB kernel.
    # The lagged DCB stage already holds the full mean field of its final density
    # (mf._qtaim_lag_final): reuse it instead of a full Gaunt + Breit build, which for HgH
    # (x2c-SVPall) took about an hour.
    fock_full = None
    lag_final = getattr(mf, "_qtaim_lag_final", None)
    if lag_final is not None:
        try:
            dm_now = np.asarray(mf.make_rdm1(mo, occ), complex)
            d_lag, v_lag = np.asarray(lag_final[0], complex), np.asarray(lag_final[1], complex)
            if d_lag.shape == dm_now.shape and float(np.max(np.abs(d_lag - dm_now))) <= 1e-10:
                fock_full = np.asarray(mf.get_hcore(), complex) + v_lag
        except Exception:
            fock_full = None
    if fock_full is None:
        fock_full = np.asarray(mf.get_fock(), complex)
    level = str(getattr(args, "dhf_stability_hessian", "coulomb")).lower()
    saved = (getattr(mf, "with_gaunt", False), getattr(mf, "with_breit", False))
    if level == "coulomb":
        mf.with_gaunt = False
        mf.with_breit = False
    try:
        g, hop, hdiag = newton_ah.gen_g_hop_dhf(mf, mo, occ, fock_ao=fock_full)
    except Exception:
        mf.with_gaunt, mf.with_breit = saved
        raise
    nfull = int(np.asarray(g).size)
    hd = (np.asarray(hdiag).real * 2.0)[keep]

    def hessian_x(xs):
        x = np.zeros(nfull, dtype=np.asarray(g).dtype)
        x[keep] = xs
        return (hop(x).real * 2.0)[keep]

    def precond(dx, e, x0):
        d = hd - e
        d[np.abs(d) < 1e-8] = 1e-8
        return dx / d

    x0 = np.zeros(int(keep.sum()))
    x0[int(np.argmin(hd))] = 1.0
    nroots = max(1, min(int(nroots), int(keep.sum())))
    try:
        ev, vec = lib.davidson(hessian_x, x0, precond, tol=float(getattr(args, "stability_tol", 1e-6)),
                               nroots=nroots, max_cycle=int(getattr(args, "dhf_no_pair_stability_max_cycle", 40)))
    finally:
        mf.with_gaunt, mf.with_breit = saved
    ev = np.atleast_1d(np.asarray(ev, float))
    vec = [vec] if nroots == 1 else list(vec)
    k = int(np.argmin(ev))
    xfull = np.zeros(nfull, dtype=np.asarray(g).dtype)
    xfull[keep] = np.asarray(vec[k])
    return {"lowest_eigenvalue": float(ev[k]), "eigenvalues": [float(x) for x in ev], "hessian_kernel": level,
            "rotation": xfull, "electronic_parameters": int(keep.sum()),
            "all_parameters": nfull, "wall_seconds": float(time.perf_counter() - t0)}

_load_part("p09_dhf_x2c")

# --- kept in core.py: its source text is part of a cache identity (inspect.getsource) ---
def _run_dhf_stage_open_shell(mf, dm, label, conv_tol, conv_tol_grad, max_cycle, coulomb_level, args, artifacts,
                              soscf_first=False, mo_start=None):
    """One open-shell (Kramers-unrestricted) DHF stage with a convergence ladder.

    Open-shell atoms and molecules (e.g. a transition-metal atom with a partly filled
    d shell) often make plain DIIS oscillate or creep: near-degenerate spinors swap
    between the occupied and virtual sets, or the energy surface is very flat.  The
    ladder is
      rung 0   plain DIIS (``--dhf-open-shell-plain-cycles``);
      SOSCF    second-order SCF restricted to no-pair rotations (quadratic
               convergence on flat surfaces), followed by a DIIS polish;
      rungs 1-3  DIIS with density damping and a virtual level shift
               (damp, shift) = (0.3, 0.3), (0.5, 0.8), (0.7, 1.5), each followed by an
               unshifted polish.
    Every rung restarts from the best density obtained so far.  Level shift and
    damping change only the path: the accepted density always satisfies the unshifted
    SCF equations, which the final unshifted step verifies.

    The plain DIIS rung stops early when its orbital gradient stagnates
    (``--dhf-diis-stagnation-window`` cycles without a 30 % improvement), so no cycles
    are wasted before the second-order rung.  ``soscf_first=True`` (instability
    following) starts with the second-order rung from the rotated orbitals
    ``mo_start``: a state displaced along a negative-curvature direction is an
    energy-minimisation problem, while aufbau DIIS tends to rotate back to the saddle.

    The closed-shell runner ``_run_dhf_stage`` is deliberately left unchanged because its
    source text is part of the persistent SCF cache identity.
    Returns (mf, ok, energy, dm, error) like ``_run_dhf_stage``.
    """
    plain = (0.0, 0.0, min(int(max_cycle), int(getattr(args, "dhf_open_shell_plain_cycles", 60))))
    use_soscf = bool(getattr(args, "dhf_open_shell_soscf", True))
    if soscf_first and use_soscf:
        ladder = ["SOSCF", plain]
        if mo_start is not None:
            mf.mo_coeff, mf.mo_occ = np.asarray(mo_start[0]), np.asarray(mo_start[1])
    else:
        ladder = [plain] + (["SOSCF"] if use_soscf else [])
    for damp, shift in ((0.3, 0.3), (0.5, 0.8), (0.7, 1.5)):
        ladder.append((damp, shift, int(max_cycle)))
    best_dm = np.asarray(dm, complex)
    last_err = None

    def _accept(rung_name):
        mf.converged = True
        err_ne = _dhf_electron_error(mf, best_dm)
        herm = np.linalg.norm(best_dm - best_dm.conj().T) / max(1.0, np.linalg.norm(best_dm))
        log(f"{label}: converged E={mf.e_tot:.12f} Ha rung={rung_name} ne_err={err_ne:.3e} herm={herm:.3e}", "OK")
        if err_ne > 1e-8 or herm > 1e-9:
            return mf, False, mf.e_tot, best_dm, RuntimeError(f"density defect ne={err_ne:.3e} herm={herm:.3e}")
        return mf, True, mf.e_tot, best_dm, None

    for rung, step in enumerate(ladder):
        mf._coulomb_level = str(coulomb_level).upper()
        mf.conv_tol = float(conv_tol)
        mf.conv_tol_grad = float(conv_tol_grad)
        if step == "SOSCF":
            if getattr(mf, "mo_coeff", None) is None:
                continue
            mf.damp = 0.0; mf.level_shift = 0.0
            try:
                conv, _ = _dhf_no_pair_soscf(mf, label, conv_tol, conv_tol_grad,
                                             int(getattr(args, "dhf_open_shell_soscf_cycles", 30)),
                                             hessian=str(getattr(args, "dhf_soscf_hessian", "coulomb")))
            except Exception as exc:
                conv = False
                last_err = exc
                log(f"{label} no-pair second-order SCF: exception {type(exc).__name__}: {exc}", "WARN")
            dm_new = np.asarray(mf.make_rdm1(mf.mo_coeff, mf.mo_occ), complex)
            if np.all(np.isfinite(dm_new)):
                best_dm = dm_new
            if conv:
                return _accept("SOSCF")
            last_err = last_err or RuntimeError("no-pair second-order SCF did not converge")
            continue
        damp, shift, ncyc = step
        mf.max_cycle = int(ncyc)
        mf.diis_space = max(int(getattr(mf, "diis_space", 8)), 12)
        mf.diis_start_cycle = 2
        mf.damp = float(damp)
        mf.level_shift = float(shift)
        monitor, mstate = (None, None)
        if damp == 0.0 and shift == 0.0 and use_soscf:
            monitor, mstate = _scf_stagnation_monitor(int(getattr(args, "dhf_diis_stagnation_window", 10)), 0.7)
        try:
            conv, e_tot, mo_e, mo_c, mo_o = scf_hf.kernel(mf, float(conv_tol), float(conv_tol_grad), False,
                                                          dm0=best_dm, callback=monitor, conv_check=False)
        except _SCFStagnation as exc:
            env = mstate.get("env") or {}
            if env.get("mo_coeff") is not None:
                mf.mo_coeff, mf.mo_occ = np.asarray(env["mo_coeff"]), np.asarray(env["mo_occ"])
                if env.get("mo_energy") is not None:
                    mf.mo_energy = np.asarray(env["mo_energy"])
                mf.e_tot = float(np.real(env.get("e_tot", np.nan)))
                dm_new = np.asarray(mf.make_rdm1(mf.mo_coeff, mf.mo_occ), complex)
                if np.all(np.isfinite(dm_new)):
                    best_dm = dm_new
            log(f"{label} rung {rung} (plain DIIS): stopped after {mstate.get('cycles')} cycles, {exc}; "
                f"switching to the second-order rung", "WARN")
            last_err = RuntimeError(f"DIIS stagnation at rung {rung}")
            continue
        except Exception as exc:
            last_err = exc
            log(f"{label} rung {rung} (damp={damp}, shift={shift}): exception {type(exc).__name__}: {exc}", "WARN")
            continue
        mf.mo_energy, mf.mo_coeff, mf.mo_occ = np.asarray(mo_e), np.asarray(mo_c), np.asarray(mo_o)
        mf.e_tot = float(np.real(e_tot))
        dm_new = np.asarray(mf.make_rdm1(mf.mo_coeff, mf.mo_occ), complex)
        if np.all(np.isfinite(dm_new)):
            best_dm = dm_new
        if not conv:
            log(f"{label} rung {rung} (damp={damp}, shift={shift}): not converged in {ncyc} cycles, "
                f"E={mf.e_tot:.10f}; next rung", "WARN")
            last_err = RuntimeError(f"not converged at rung {rung}")
            continue
        if shift != 0.0 or damp != 0.0:
            # Polish without shift/damping so that the stationarity certificate refers to
            # the true (unshifted) Fock operator.
            mf.damp = 0.0; mf.level_shift = 0.0; mf.max_cycle = 30
            conv, e_tot, mo_e, mo_c, mo_o = scf_hf.kernel(mf, float(conv_tol), float(conv_tol_grad), False,
                                                          dm0=best_dm, conv_check=False)
            mf.mo_energy, mf.mo_coeff, mf.mo_occ = np.asarray(mo_e), np.asarray(mo_c), np.asarray(mo_o)
            mf.e_tot = float(np.real(e_tot))
            if not conv:
                last_err = RuntimeError("unshifted polish did not converge")
                log(f"{label} rung {rung}: unshifted polish did not converge; next rung", "WARN")
                continue
            best_dm = np.asarray(mf.make_rdm1(mf.mo_coeff, mf.mo_occ), complex)
        return _accept(f"{rung} (damp={damp}, shift={shift})")
    return mf, False, np.nan, best_dm, (last_err or RuntimeError("open-shell ladder exhausted"))

_load_part("p10_dhf_x2c")
_load_part("p11_4c_full_space_native_pyscf")

# --- kept in core.py: its source text is part of a cache identity (inspect.getsource) ---
def build_dhf(mol, args, artifacts: Path, dm4_guess):
    """Run exactly one authoritative full-S native PySCF 4C transaction.

    The production correction identified by the CH4 regression is the 4C overlap
    policy.  Once the native staged PySCF controller has been entered, a post-SCF
    certificate failure must not launch an identical DCB/RDHF calculation again.
    Failures are recorded and propagated fail-closed.
    """
    interaction = str(args.dhf_interaction).lower()
    if interaction not in {"coulomb", "gaunt", "breit"}:
        fail(f"Unknown DHF interelectronic interaction: {interaction}")

    with _qtaim_dhf_fullspace_policy(enabled=True):
        try:
            mf = _qtaim_dhf_native_fullspace_route(mol, args, artifacts, dm4_guess)
        except Exception as exc:
            payload = {
                "schema": "qtaim-4c-single-transaction-failure-v1",
                "status": "FAIL",
                "exception": f"{type(exc).__name__}: {exc}",
                "interaction": interaction,
                "policy": "FULL_4C_SPACE",
                "duplicate_retry": False,
            }
            write_json(artifacts / "dhf_4c_canonical_controller_failure.json", payload)
            log(
                "4c full-space native DCB transaction FAILED; no redundant DCB/RDHF retry: "
                f"{type(exc).__name__}: {exc}",
                _QTAIM_FAIL_LOG_LEVEL,
            )
            raise
    log(
        "4c reference accepted by single authoritative full-space native PySCF controller; "
        "no duplicate historical DCB fallback was used",
        "STATE",
    )
    return mf

_load_part("p12_4c_full_space_native_pyscf")
_load_part("p13_spatial_density_and_derivatives")

# --- kept in core.py: its source text is part of a cache identity (inspect.getsource) ---
class PhysicalDensity4C:
    """Scalar electron density of a reconstructed 4c state.

    The large component uses ordinary scalar AOs. The small component is not
    evaluated with the same AO values. Instead, its basis matrix is generated
    from the kinetic-balance operator

        chi_S = -i/(2c) (sigma . grad) chi_L,

    and its derivatives are generated analytically from the corresponding
    second/third derivatives of the large-component scalar basis. This avoids
    the fatal v80 error in which D_SS was contracted with the large-component
    AO values.
    """
    def __init__(self, rep: DensityRepresentation, args=None):
        """Bind the field to a decoupled representation.

        Stores the 4c density D4 (4n x 4n, layout [L_alpha, L_beta, S_alpha, S_beta]), the
        scalar AO count n, the speed of light, an optional occupied factor C (D4 = C C^H)
        passed through ``args._qtaim_scalar_occupied_factor``, a bounded point cache and
        the forensic counters of complex contractions.
        """
        self.rep = rep
        self.mol = rep.xmol
        self.n = int(rep.nao_u)  # scalar NR AO count
        self.n2 = 2 * self.n  # 2c spinor AO count
        self.n4 = 2 * self.n2
        self.dm = np.asarray(rep.dm4, complex)
        # Hard representation invariant: nao_u is the scalar NR-AO count.
        _n_scalar = int(self.mol.nao_nr())
        if self.n != _n_scalar:
            raise RuntimeError(
                f"4c QTAIM representation invariant violated: nao_u={self.n} "
                f"but mol.nao_nr()={_n_scalar}"
            )
        if self.dm.shape != (4*_n_scalar, 4*_n_scalar):
            raise RuntimeError(
                f"4c QTAIM density representation invariant violated: dm4={self.dm.shape} "
                f"expected={(4*_n_scalar, 4*_n_scalar)}"
            )
        self.args = args
        self.c = float(lib.param.LIGHT_SPEED)
        self._occupied_scalar_factor = None
        try:
            _occ_fac = getattr(args, "_qtaim_scalar_occupied_factor", None) if args is not None else None
            if _occ_fac is not None:
                _occ_fac = np.asarray(_occ_fac, complex)
                if _occ_fac.ndim == 2 and _occ_fac.shape[0] == self.n4 and _occ_fac.shape[1] > 0:
                    self._occupied_scalar_factor = np.ascontiguousarray(_occ_fac)
        except Exception:
            self._occupied_scalar_factor = None

        # Bounded exact-block cache for repeated endpoint/boundary field probes.
        # The cache is intentionally bounded so memoization cannot become a hidden
        # production RAM sink.
        self._field_cache = OrderedDict()
        self._field_cache_bytes = 0
        self._field_cache_max_bytes = int(
            max(0.0, float(getattr(args, "qtaim_density_cache_max_mb", 128.0))) * 2**20
        ) if args is not None else 0

        # Forensic contraction ledger.  The complex D4 matrix is retained intact;
        # only the final scalar observable is projected with Re(...).
        self._density_forensic = {
            "schema": "qtaim-density-contraction-forensics-v1",
            "field_class": self.__class__.__name__,
            "rho_calls": 0,
            "cross_calls": 0,
            "rho_max_imag_abs": 0.0,
            "cross_max_imag_abs": 0.0,
            "rho_imag_by_label": {},
            "cross_imag_by_label": {},
            "warning_count": 0,
            "dump_count": 0,
            "warning_examples": [],
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_entries": 0,
            "cache_bytes": 0,
            "cache_max_bytes": self._field_cache_max_bytes,
            "real_projection_contract": "Re(full complex contraction; never Re(D4))",
        }
        self._density_debug_dir = None
        self._density_debug_log = None
        if args is not None:
            root = getattr(args, "artifacts_dir", None)
            if root:
                self._density_debug_dir = Path(root) / "qtaim_density_forensics"
                self._density_debug_dir.mkdir(parents=True, exist_ok=True)
                self._density_debug_log = self._density_debug_dir / "complex_contraction_audit.jsonl"

    def _density_cache_key(self, kind, coords):
        """Cache key of a point block: exact float tuple for <= 8 points, SHA-256 otherwise."""
        arr = np.asarray(coords, dtype=np.float64)
        # Tiny point/ray evaluations dominate CP/IAS hot loops.  Avoid SHA-256 and
        # byte-buffer allocation for <= 8 points while preserving exact float identity.
        # Larger blocks retain content-addressed hashing to keep cache semantics unchanged.
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] <= 8 and arr.shape[1:] == (3,):
            return (str(kind), tuple(map(float, arr.reshape(-1))))
        h = hashlib.sha256()
        h.update(str(kind).encode())
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()

    def _density_cache_get(self, key):
        """Return a cached evaluation (LRU order is refreshed) or None."""
        if not self._field_cache_max_bytes or key not in self._field_cache:
            self._density_forensic["cache_misses"] += 1
            return None
        value, nbytes = self._field_cache.pop(key)
        self._field_cache[key] = (value, nbytes)
        self._density_forensic["cache_hits"] += 1
        return value

    def _density_cache_put(self, key, value):
        """Store an evaluation in the bounded LRU cache (oversized results are not cached)."""
        if not self._field_cache_max_bytes:
            return
        arrays = []
        if isinstance(value, tuple):
            arrays = [v for v in value if isinstance(v, np.ndarray)]
        elif isinstance(value, np.ndarray):
            arrays = [value]
        # Count the Python object overhead of an entry too (key tuple, value tuple, ndarray
        # headers, OrderedDict node: ~0.7 kB).  Single-point evaluations (gradient-path
        # tracing) store ~40 bytes of array data each; counting only the data allowed
        # millions of entries and several GB of real memory (Al3 outer shell, v118 test).
        nbytes = sum(int(v.nbytes) for v in arrays) + 768
        if nbytes > self._field_cache_max_bytes:
            return
        if key in self._field_cache:
            _, old = self._field_cache.pop(key)
            self._field_cache_bytes -= old
        while self._field_cache and self._field_cache_bytes + nbytes > self._field_cache_max_bytes:
            _, (_, old) = self._field_cache.popitem(last=False)
            self._field_cache_bytes -= old
        self._field_cache[key] = (value, nbytes)
        self._field_cache_bytes += nbytes
        self._density_forensic["cache_entries"] = int(len(self._field_cache))
        self._density_forensic["cache_bytes"] = int(self._field_cache_bytes)

    def _density_real_projection(self, raw, coords=None, label="contraction"):
        """Return the real part of a complex contraction and record its imaginary residue.

        The charge density and its derivatives are real by construction; the largest
        imaginary part per contraction label is kept in the forensic ledger as a check of
        the complex spinor algebra (never Re(D4) is taken: the full complex D4 is used).
        """
        arr = np.asarray(raw)
        imag = float(np.max(np.abs(np.imag(arr)))) if arr.size else 0.0
        real = np.asarray(np.real(arr), dtype=float)
        if str(label).startswith("rho"):
            self._density_forensic["rho_calls"] += 1
            self._density_forensic["rho_max_imag_abs"] = max(
                float(self._density_forensic["rho_max_imag_abs"]), imag
            )
            ledger = self._density_forensic["rho_imag_by_label"]
        else:
            self._density_forensic["cross_calls"] += 1
            self._density_forensic["cross_max_imag_abs"] = max(
                float(self._density_forensic["cross_max_imag_abs"]), imag
            )
            ledger = self._density_forensic["cross_imag_by_label"]
        ledger[str(label)] = max(float(ledger.get(str(label), 0.0)), imag)

        # A physical Hermitian expectation value is real.  A residual imaginary
        # component is therefore diagnostic numerical evidence, not a new field.
        threshold = 1e-12
        if imag > threshold:
            self._density_forensic["warning_count"] += 1
            rec = {
                "label": str(label),
                "points": int(len(arr)),
                "max_imag_abs": imag,
                "max_real_abs": float(np.max(np.abs(np.real(arr)))) if arr.size else 0.0,
            }
            rec["relative_imag"] = imag / max(1.0, rec["max_real_abs"])
            # Production must not perform per-field-call disk I/O.  Keep a tiny bounded
            # witness in memory; full NPZ/JSONL forensic dumps are explicit-profile only.
            examples=self._density_forensic.setdefault("warning_examples",[])
            if len(examples)<16:
                examples.append(dict(rec))
            forensic_profile=(str(getattr(self.args,"qtaim_execution_profile","production")).lower()=="forensic")
            if forensic_profile and coords is not None and self._density_debug_dir is not None:
                carr = np.asarray(coords, float)
                if carr.ndim == 2 and len(carr) == len(arr):
                    try:
                        fp = self._density_debug_dir / f"complex_{label}_{time.time_ns()}.npz"
                        np.savez_compressed(fp, coords=carr, raw_complex=arr)
                        rec["dump_file"] = str(fp)
                        self._density_forensic["dump_count"] += 1
                    except Exception as exc:
                        rec["dump_error"] = f"{type(exc).__name__}: {exc}"
            if forensic_profile and self._density_debug_log is not None:
                try:
                    with self._density_debug_log.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                except Exception:
                    pass
        return real

    def density_forensic_snapshot(self):
        """Copy of the forensic counters (imaginary residues, cache statistics)."""
        out = dict(self._density_forensic)
        out["cache_entries"] = int(len(self._field_cache))
        out["cache_bytes"] = int(self._field_cache_bytes)
        return out

    def _ao(self, coords, deriv=3, non0tab=None):
        """Scalar AO values and Cartesian derivatives up to ``deriv`` (PySCF eval_ao).

        Returns an array (n_derivative_slots, n_points, n) in PySCF slot order:
        v; x, y, z; xx, xy, xz, yy, yz, zz; xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz.
        """
        arr = np.asarray(coords, float)
        if arr.ndim == 1:
            arr = arr[None, :]
        return dft.numint.eval_ao(self.mol, arr, deriv=deriv, non0tab=non0tab)

    # ------------------------------------------------------------------------------
    # Fused occupied-spinor kernels (AIMAll-style MO-basis evaluation).
    #
    # (1) Real-AO x complex-coefficient products are formed as ONE real GEMM per AO
    #     derivative slot against an interleaved [Re, Im] coefficient matrix; the
    #     row-major result *is* the complex product (zero-copy complex128 view).  The old
    #     route promoted every real AO slab to complex and issued ~46 complex GEMMs.
    # (2) Kramers pairing.  For a time-reversal-symmetric (closed-shell RDHF/DCB) density
    #     the occupied space is spanned by pairs (psi, T psi) with
    #     T psi = (-psi_Lb*, psi_La*, -psi_Sb*, psi_Sa*) pointwise, because T commutes with
    #     the kinetic-balance operator -i/(2c) sigma.grad.  rho, grad rho, Hess rho, G(r)
    #     and T_D(r) of a pair are exactly twice those of its representative, so only N/2
    #     spinors are evaluated.  Basin overlap matrices are rebuilt exactly in the
    #     original occupied basis (psi_C = [psi_V, T psi_V] U^H).  The pairing is
    #     certified algebraically (W W* = -1, unitarity) and pointwise against the full
    #     factor; any failure silently keeps the full N-spinor evaluation.
    # ------------------------------------------------------------------------------
    _OCC_SMALL_TRIPLETS = {
        "v": (1, 2, 3),
        "x": (4, 5, 6), "y": (5, 7, 8), "z": (6, 8, 9),
        "xx": (10, 11, 12), "xy": (11, 13, 14), "xz": (12, 14, 15),
        "yy": (13, 16, 17), "yz": (14, 17, 18), "zz": (15, 18, 19),
    }
    _OCC_LARGE_SLOT = {"v": 0, "x": 1, "y": 2, "z": 3, "xx": 4, "xy": 5, "xz": 6, "yy": 7, "yz": 8, "zz": 9}

    @staticmethod
    def _occ_time_reverse_coefficients(C, n):
        """Apply time reversal T to 4c coefficient vectors (columns).

        T acts on each 2-spinor block as (c_alpha, c_beta) -> (-c_beta*, c_alpha*); because T
        commutes with the kinetic-balance operator the small block transforms the same way.
        """
        C = np.asarray(C, complex)
        out = np.empty_like(C)
        out[:n] = -C[n:2*n].conj(); out[n:2*n] = C[:n].conj()
        out[2*n:3*n] = -C[3*n:].conj(); out[3*n:] = C[2*n:3*n].conj()
        return out

    @staticmethod
    def _occ_time_reverse_spinors(psi):
        """Apply time reversal to spinor values (p, 4, m): rows [L_a, L_b, S_up, S_down]."""
        psi = np.asarray(psi, complex)
        out = np.empty_like(psi)
        out[:, 0] = -psi[:, 1].conj(); out[:, 1] = psi[:, 0].conj()
        out[:, 2] = -psi[:, 3].conj(); out[:, 3] = psi[:, 2].conj()
        return out

    def _occ_kramers_pairing(self, C):
        """Return (V, U, meta): C U = [V, T V] with U unitary, or (None, None, meta)."""
        n = self.n
        C = np.asarray(C, complex)
        N = int(C.shape[1])
        meta = {"status": "FAIL", "occupied": N}
        tol = float(getattr(self.args, "qtaim_occupied_kramers_tol", 1e-9)) if self.args is not None else 1e-9
        if self.args is not None and not bool(getattr(self.args, "qtaim_occupied_kramers_pairing", True)):
            meta["reason"] = "disabled"; return None, None, meta
        if N % 2:
            meta["reason"] = "odd_occupied_count"; return None, None, meta
        S4 = getattr(self.rep, "overlap4", None)
        if S4 is None or np.shape(S4) != (self.n4, self.n4):
            meta["reason"] = "overlap4_unavailable"; return None, None, meta
        S4 = np.asarray(S4, complex)
        W = C.conj().T @ (S4 @ self._occ_time_reverse_coefficients(C, n))
        eye = np.eye(N)
        meta["W_unitarity"] = float(np.linalg.norm(W.conj().T @ W - eye) / np.sqrt(N))
        meta["W_kramers"] = float(np.linalg.norm(W @ W.conj() + eye) / np.sqrt(N))
        if not (meta["W_unitarity"] <= tol and meta["W_kramers"] <= tol):
            meta["reason"] = "occupied_space_not_time_reversal_closed"; return None, None, meta
        basis = np.zeros((N, 0), complex); reps = []
        for _k in range(N // 2):
            R = np.eye(N, dtype=complex) - basis @ basis.conj().T
            norms = np.linalg.norm(R, axis=0)
            j = int(np.argmax(norms))
            x = R[:, j] / norms[j]
            for _ in range(2):
                x = x - basis @ (basis.conj().T @ x); x = x / np.linalg.norm(x)
            y = W @ x.conj()
            y = y - basis @ (basis.conj().T @ y); y = y / np.linalg.norm(y)
            basis = np.column_stack([basis, x, y]); reps.append(x)
        X = np.column_stack(reps); Y = W @ X.conj()
        U = np.column_stack([X, Y])
        meta["pair_unitarity"] = float(np.linalg.norm(U.conj().T @ U - eye) / np.sqrt(N))
        if not meta["pair_unitarity"] <= tol:
            meta["reason"] = "pair_basis_not_unitary"; return None, None, meta
        V = np.ascontiguousarray(C @ X)
        # Pointwise certificate against the full factor (deterministic probe points).
        try:
            R0 = np.asarray(self.mol.atom_coords(), float)
            offs = np.array([[0.11, 0.0, 0.0], [0.0, -0.37, 0.21], [0.53, 0.29, -0.61], [-1.3, 0.7, 0.9]])
            probe = (R0[:, None, :] + offs[None, :, :]).reshape(-1, 3)
            ao = np.asarray(self._ao(probe, deriv=3), float)
            full = self._occ_eval_slots(ao, C, ("v", "x", "xx"))
            half = self._occ_eval_slots(ao, V, ("v", "x", "xx"))
            T_half = {k: self._occ_time_reverse_spinors(v) for k, v in half.items()}
            def _rd(a, b):
                return np.real(np.sum(a.conj() * b, axis=(1, 2)))
            dev = 0.0
            for key in ("v", "x", "xx"):
                ref = _rd(full["v"], full[key]); got = 2.0 * _rd(half["v"], half[key])
                dev = max(dev, float(np.max(np.abs(ref - got)) / max(1e-300, float(np.max(np.abs(ref))))))
            rebuilt = np.concatenate([half["v"], T_half["v"]], axis=2) @ U.conj().T
            dev_psi = float(np.max(np.abs(rebuilt - full["v"])) / max(1e-300, float(np.max(np.abs(full["v"])))))
            meta["pointwise_density_rel_dev"] = dev
            meta["pointwise_spinor_rebuild_rel_dev"] = dev_psi
            ptol = float(getattr(self.args, "qtaim_occupied_kramers_pointwise_tol", 1e-10)) if self.args is not None else 1e-10
            if not (dev <= ptol and dev_psi <= ptol):
                meta["reason"] = "pointwise_certificate_failed"; return None, None, meta
        except Exception as exc:
            meta["reason"] = f"pointwise_certificate_error:{type(exc).__name__}:{exc}"; return None, None, meta
        meta["status"] = "PASS"; meta["kramers_pairs"] = N // 2
        return V, U, meta

    def _occ_eval_plan(self, Cocc):
        """(Ceval, weight, U or None, meta) for an occupied factor, memoized per factor."""
        cache = getattr(self, "_occ_plan_cache", None)
        if cache is not None:
            if cache[0] is Cocc:
                return cache[1]
            C = np.asarray(Cocc, complex)
            if cache[2].shape == C.shape and np.array_equal(cache[2], C):
                self._occ_plan_cache = (Cocc, cache[1], cache[2])
                return cache[1]
        C = np.ascontiguousarray(np.asarray(Cocc, complex))
        V, U, meta = self._occ_kramers_pairing(C)
        plan = (V, 2.0, U, meta) if V is not None else (C, 1.0, None, meta)
        self._occ_plan_cache = (Cocc, plan, C)
        self._occ_kramers_meta = dict(meta)
        return plan

    def _occ_interleaved_blocks(self, Ceval):
        """Real interleaved [Re, Im] coefficient blocks of the large and small channels.

        With A real, A @ [Re c_1, Im c_1, Re c_2, ...] laid out row-major is the complex
        product A @ C viewed as complex128, so one real GEMM gives the complex result.
        Returns (large block, small block, number of spinors); cached per factor.
        """
        cache = getattr(self, "_occ_block_cache", None)
        if cache is not None and cache[0] is Ceval:
            return cache[1]
        n = self.n
        C = np.asarray(Ceval, complex)
        def _inter(X):
            out = np.empty((X.shape[0], 2 * X.shape[1]), float)
            out[:, 0::2] = X.real; out[:, 1::2] = X.imag
            return out
        blocks = (_inter(np.concatenate([C[:n], C[n:2*n]], axis=1)),
                  _inter(np.concatenate([C[2*n:3*n], C[3*n:]], axis=1)),
                  int(C.shape[1]))
        self._occ_block_cache = (Ceval, blocks)
        return blocks

    def _occ_eval_slots(self, ao, Ceval, keys):
        """Occupied 4c spinors and their derivatives for the requested derivative keys.

        ``ao`` is a PySCF eval_ao stack (slots, p, n). Returns {key: (p, 4, m) complex}
        with rows [L_alpha, L_beta, S_up, S_down]; algebraically identical to the
        reference kernels (same kinetic-balance construction)."""
        CL, CS, m = self._occ_interleaved_blocks(Ceval)
        if ao.ndim != 3 or ao.shape[-1] != self.n or CL.shape[0] != self.n:
            # Native scalar-AO contract: n-column AO slabs against n-row coefficient
            # blocks; a padded 2n spin tensor must never reach this contraction.
            raise RuntimeError(f"Occupied fused kernel scalar-AO shape mismatch: ao={ao.shape} n={self.n} C_block={CL.shape}")
        p = int(ao.shape[1])
        lslots = sorted({self._OCC_LARGE_SLOT[k] for k in keys})
        sslots = sorted({s for k in keys for s in self._OCC_SMALL_TRIPLETS[k]})
        li = {s: i for i, s in enumerate(lslots)}; si = {s: i for i, s in enumerate(sslots)}
        ML = np.empty((len(lslots), p, 4 * m), float)
        MS = np.empty((len(sslots), p, 4 * m), float)
        try:
            from catrina import accel as _accel        # CPU (NumPy) unless a validated GPU is enabled
            _accel.matmul_slots(ao, lslots, CL, ML)
            _accel.matmul_slots(ao, sslots, CS, MS)
        except ImportError:
            for k, s in enumerate(lslots):
                np.matmul(ao[s], CL, out=ML[k])
            for k, s in enumerate(sslots):
                np.matmul(ao[s], CS, out=MS[k])
        ML = ML.view(np.complex128).reshape(len(lslots), p, 2, m)
        MS = MS.view(np.complex128).reshape(len(sslots), p, 2, m)
        fac = -1j / (2.0 * self.c)
        out = {}
        for key in keys:
            i, j, kk = self._OCC_SMALL_TRIPLETS[key]
            psi = np.empty((p, 4, m), complex)
            psi[:, 0:2, :] = ML[li[self._OCC_LARGE_SLOT[key]]]
            S0i, S0j, S0k = MS[si[i], :, 0, :], MS[si[j], :, 0, :], MS[si[kk], :, 0, :]
            S1i, S1j, S1k = MS[si[i], :, 1, :], MS[si[j], :, 1, :], MS[si[kk], :, 1, :]
            psi[:, 2, :] = fac * (S0k + S1i - 1j * S1j)
            psi[:, 3, :] = fac * (S0i + 1j * S0j - S1k)
            out[key] = psi
        return out

    @staticmethod
    def _occ_rdot(a, b):
        """Per-point real part of sum_{c,m} conj(a) b over components and spinors."""
        return np.einsum("pcm,pcm->p", a.conj(), b).real

    def _scalar_value_occupied_exact(self, coords, Cocc):
        """Exact scalar density from the occupied factor (fused real GEMM, Kramers-halved)."""
        arr = np.asarray(coords, float)
        if arr.ndim == 1:
            arr = arr[None, :]
        Ceval, wgt, _U, _meta = self._occ_eval_plan(Cocc)
        ao = np.asarray(self._ao(arr, deriv=1, non0tab=None))
        psi = self._occ_eval_slots(ao, Ceval, ("v",))["v"]
        raw = wgt * np.einsum("pcm,pcm->p", psi.conj(), psi)
        val = np.asarray(self._density_real_projection(raw, arr, label="rho_occupied_scalar"), float)
        if np.any(~np.isfinite(val)) or np.any(val < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative occupied-factor 4c electron density")
        return val

    def _rho_grad_occupied_exact(self, coords, Cocc):
        """Exact rho/gradient from the occupied factor (fused real GEMM, Kramers-halved)."""
        arr = np.asarray(coords, float)
        if arr.ndim == 1:
            arr = arr[None, :]
        C = np.asarray(Cocc)
        if C.ndim != 2 or C.shape[0] != self.n4 or C.shape[1] <= 0:
            raise ValueError(f"Occupied gradient factor shape {C.shape} incompatible with n4={self.n4}")
        Ceval, wgt, _U, _meta = self._occ_eval_plan(Cocc)
        ao = np.asarray(self._ao(arr, deriv=2, non0tab=None))
        ps = self._occ_eval_slots(ao, Ceval, ("v", "x", "y", "z"))
        p0 = ps["v"]
        rho_raw = wgt * np.einsum("pcm,pcm->p", p0.conj(), p0)
        rho = self._density_real_projection(rho_raw, arr, label="rho_occupied_gradient")
        grad = np.column_stack([2.0 * wgt * self._occ_rdot(p0, ps[k]) for k in ("x", "y", "z")])
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8) or np.any(~np.isfinite(grad)):
            raise FloatingPointError("Non-finite occupied-factor 4c density/gradient")
        return np.asarray(rho, float), np.asarray(grad, float)

    def _derivatives_occupied_exact(self, coords, Cocc, laplacian_only=False):
        """Exact rho/gradient/Hessian from the occupied factor (fused real GEMM, Kramers-halved).

        rho = w sum|psi|^2, d_i rho = 2w Re sum psi^* d_i psi,
        d_ij rho = 2w Re sum (psi^* d_ij psi + d_i psi^* d_j psi), w = 2 for Kramers pairs."""
        arr = np.asarray(coords, float)
        if arr.ndim == 1:
            arr = arr[None, :]
        C = np.asarray(Cocc)
        if C.ndim != 2 or C.shape[0] != self.n4 or C.shape[1] <= 0:
            raise ValueError(f"Occupied derivative factor shape {C.shape} incompatible with n4={self.n4}")
        Ceval, wgt, _U, _meta = self._occ_eval_plan(Cocc)
        ao = np.asarray(self._ao(arr, deriv=3, non0tab=None))
        keys = ("v", "x", "y", "z", "xx", "yy", "zz") if laplacian_only else \
               ("v", "x", "y", "z", "xx", "xy", "xz", "yy", "yz", "zz")
        ps = self._occ_eval_slots(ao, Ceval, keys)
        p0 = ps["v"]
        rd = self._occ_rdot
        rho = np.asarray(self._density_real_projection(wgt * np.einsum("pcm,pcm->p", p0.conj(), p0), arr,
                                                       label="rho_occupied_derivatives"), float)
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative occupied-factor 4c electron density")
        hxx = 2.0 * wgt * (rd(p0, ps["xx"]) + rd(ps["x"], ps["x"]))
        hyy = 2.0 * wgt * (rd(p0, ps["yy"]) + rd(ps["y"], ps["y"]))
        hzz = 2.0 * wgt * (rd(p0, ps["zz"]) + rd(ps["z"], ps["z"]))
        if laplacian_only:
            return rho, hxx + hyy + hzz
        grad = np.column_stack([2.0 * wgt * rd(p0, ps[k]) for k in ("x", "y", "z")])
        h = np.zeros((len(arr), 3, 3), dtype=float)
        h[:, 0, 0] = hxx; h[:, 1, 1] = hyy; h[:, 2, 2] = hzz
        h[:, 0, 1] = h[:, 1, 0] = 2.0 * wgt * (rd(p0, ps["xy"]) + rd(ps["x"], ps["y"]))
        h[:, 0, 2] = h[:, 2, 0] = 2.0 * wgt * (rd(p0, ps["xz"]) + rd(ps["x"], ps["z"]))
        h[:, 1, 2] = h[:, 2, 1] = 2.0 * wgt * (rd(p0, ps["yz"]) + rd(ps["y"], ps["z"]))
        return rho, grad, h, np.trace(h, axis1=1, axis2=2)

    def property_field_values_occupied(self, coords, Cocc, rho_threshold=0.0, return_kinetic=False, return_occupied_spinors=False):
        """Fused occupied-spinor property kernel (rho, Laplacian, G/T_D, occupied spinors).

        Identical outputs to ``property_field_values_occupied_reference``; the returned
        occupied spinors are expressed in the ORIGINAL basis of ``Cocc`` so basin overlap
        matrices Q_A = sum w psi^H psi are unchanged downstream."""
        if not return_occupied_spinors:
            return self.property_field_values_occupied_reference(
                coords, Cocc, rho_threshold=rho_threshold, return_kinetic=return_kinetic,
                return_occupied_spinors=return_occupied_spinors)
        arr = np.asarray(coords, float)
        if arr.ndim == 1:
            arr = arr[None, :]
        C = np.asarray(Cocc)
        if C.ndim != 2 or C.shape[0] != self.n4 or C.shape[1] <= 0:
            raise ValueError(f"Occupied coefficient shape {C.shape} incompatible with n4={self.n4}")
        if self.n2 != 2 * self.n or self.n4 != 4 * self.n:
            raise RuntimeError(f"Occupied-MO 4c block dimensions inconsistent: n={self.n} n2={self.n2} n4={self.n4}")
        Ceval, wgt, U, _meta = self._occ_eval_plan(Cocc)
        ao = np.asarray(self._ao(arr, deriv=3, non0tab=None))
        ps = self._occ_eval_slots(ao, Ceval, ("v", "x", "y", "z", "xx", "yy", "zz"))
        p0 = ps["v"]
        rd = self._occ_rdot
        rho = self._density_real_projection(wgt * np.einsum("pcm,pcm->p", p0.conj(), p0), arr, label="rho_occupied_mo")
        g2 = wgt * (rd(ps["x"], ps["x"]) + rd(ps["y"], ps["y"]) + rd(ps["z"], ps["z"]))
        lap_raw = 2.0 * wgt * (rd(p0, ps["xx"]) + rd(p0, ps["yy"]) + rd(p0, ps["zz"])) + 2.0 * g2
        lap = self._density_real_projection(lap_raw.astype(complex), arr, label="lap_occupied_mo")
        tau = None
        if return_kinetic:
            # chi = (1/2c) sigma.p psi_L: the small-component construction applied to the
            # large-component coefficients (see _kinetic_columns for T_D).
            CL, _CS, m = self._occ_interleaved_blocks(Ceval)
            p = len(arr)
            MC = np.empty((3, p, 4 * m), float)
            for k, s in enumerate((1, 2, 3)):
                np.matmul(ao[s], CL, out=MC[k])
            MC = MC.view(np.complex128).reshape(3, p, 2, m)
            fac = -1j / (2.0 * self.c)
            dxc, dyc, dzc = MC[0], MC[1], MC[2]
            chi0 = fac * (dzc[:, 0, :] + dxc[:, 1, :] - 1j * dyc[:, 1, :])
            chi1 = fac * (dxc[:, 0, :] + 1j * dyc[:, 0, :] - dzc[:, 1, :])
            cc = float(self.c)
            x_ls = wgt * np.sum(p0[:, 2, :].conj() * chi0 + p0[:, 3, :].conj() * chi1, axis=1)
            rho_S = wgt * np.real(np.einsum("pcm,pcm->p", p0[:, 2:, :].conj(), p0[:, 2:, :]))
            TD = 4.0 * cc * cc * np.real(x_ls) - 2.0 * cc * cc * rho_S
            tau = np.column_stack([0.5 * g2, TD])
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")
        if rho_threshold and np.any(~np.isfinite(lap)):
            raise FloatingPointError("Non-finite property-field Laplacian")
        if U is not None:
            full = np.concatenate([p0, self._occ_time_reverse_spinors(p0)], axis=2)
            psi_out = np.ascontiguousarray(full @ U.conj().T)
        else:
            psi_out = p0
        return (rho, lap, psi_out, tau) if return_kinetic else (rho, lap, psi_out)

    def _spin_large(self, phi):
        """Large-component spinor basis: scalar AO values placed in the alpha and beta columns."""
        phi=np.asarray(phi)
        if phi.ndim!=2 or phi.shape[1]!=self.n:
            raise ValueError(f"Large-component AO array shape {phi.shape} incompatible with n={self.n}")
        out=np.zeros((len(phi),2,2*self.n),dtype=complex)
        out[:,0,:self.n]=phi
        out[:,1,self.n:]=phi
        return out

    def _small_basis(self, dx, dy, dz):
        """Kinetic-balance small-component spinor basis.

        Shape is (points, 2 spinor rows, 2N large-component spin-AO columns).
        This is the explicit −i/(2c) sigma.grad action on the large scalar AO basis.
        """
        dx,dy,dz=[np.asarray(v) for v in (dx,dy,dz)]
        if not (dx.shape==dy.shape==dz.shape) or dx.ndim!=2 or dx.shape[1]!=self.n:
            raise ValueError("Small-component derivative arrays have inconsistent dimensions")
        fac=-1j/(2.0*self.c)
        B=np.zeros((len(dx),2,2*self.n),dtype=complex)
        B[:,0,:self.n]=fac*dz
        B[:,1,:self.n]=fac*(dx+1j*dy)
        B[:,0,self.n:]=fac*(dx-1j*dy)
        B[:,1,self.n:]=-fac*dz
        return B

    def _rho_from_basis(self, F, D, label="rho"):
        """Re sum_p F_p^H D F_p for a spinor basis block F (points, rows, columns)."""
        if F.ndim!=3 or D.ndim!=2 or F.shape[2]!=D.shape[0] or D.shape[0]!=D.shape[1]:
            raise ValueError(f"Spinor contraction dimensions invalid: F={F.shape}, D={D.shape}")
        if F.shape[0] <= 8:
            G=np.matmul(F,D)
            raw=np.sum(G*F.conj(),axis=(1,2))
        else:
            raw=np.einsum("pab,bc,pac->p", F, D, F.conj(), optimize=_cached_einsum_path(F,D,F))
        return self._density_real_projection(raw, getattr(self, "_active_forensic_coords", None), label=label)

    def _cross_from_basis(self, Fi, D, Fj, label="cross"):
        """Re sum_p Fj_p^H D Fi_p (cross term used by gradients and Hessians)."""
        if Fi.shape!=Fj.shape or Fi.ndim!=3 or D.ndim!=2 or Fi.shape[2]!=D.shape[0] or D.shape[0]!=D.shape[1]:
            raise ValueError(f"Spinor cross contraction dimensions invalid: Fi={Fi.shape}, D={D.shape}, Fj={Fj.shape}")
        if Fi.shape[0] <= 8:
            G=np.matmul(Fi,D)
            raw=np.sum(G*Fj.conj(),axis=(1,2))
        else:
            raw=np.einsum("pab,bc,pac->p", Fi, D, Fj.conj(), optimize=_cached_einsum_path(Fi,D,Fj))
        return self._density_real_projection(raw, getattr(self, "_active_forensic_coords", None), label=label)

    def _all_component_basis(self, ao):
        """All large/small spinor basis blocks and their derivatives up to second order.

        Small-component blocks use the kinetic-balance construction: the derivative of
        (sigma.grad) chi needs the next-higher scalar AO derivative.
        """
        # PySCF derivative ordering: v; x,y,z; xx,xy,xz,yy,yz,zz;
        # xxx,xxy,xxz,xyy,xyz,xzz,yyy,yyz,yzz,zzz.
        L0 = self._spin_large(ao[0])
        Lx, Ly, Lz = (self._spin_large(ao[i]) for i in (1, 2, 3))
        Lxx,Lxy,Lxz,Lyy,Lyz,Lzz = (self._spin_large(ao[i]) for i in (4,5,6,7,8,9))
        S0 = self._small_basis(ao[1], ao[2], ao[3])
        Sx = self._small_basis(ao[4], ao[5], ao[6])
        Sy = self._small_basis(ao[5], ao[7], ao[8])
        Sz = self._small_basis(ao[6], ao[8], ao[9])
        xxx,xxy,xxz,xyy,xyz,xzz,yyy,yyz,yzz,zzz = ao[10:20]
        Sxx = self._small_basis(xxx, xxy, xxz)
        Sxy = self._small_basis(xxy, xyy, xyz)
        Sxz = self._small_basis(xxz, xyz, xzz)
        Syy = self._small_basis(xyy, yyy, yyz)
        Syz = self._small_basis(xyz, yyz, yzz)
        Szz = self._small_basis(xzz, yzz, zzz)
        return (L0,Lx,Ly,Lz,Lxx,Lxy,Lxz,Lyy,Lyz,Lzz,
                S0,Sx,Sy,Sz,Sxx,Sxy,Sxz,Syy,Syz,Szz)

    def basis_values(self, coords):
        """Return the physical 4c basis tensor F(r).

        Shape: (npoints, 4, n4), with the large component in channels 0/1
        and the kinetic-balanced small component in channels 2/3. This is the
        same physical basis used by rho/gradient/Hessian evaluation and is
        therefore safe for basin overlap integrals.
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        ao=self._ao(arr,deriv=1)
        L0=self._spin_large(ao[0])
        S0=self._small_basis(ao[1],ao[2],ao[3])
        F=np.zeros((len(arr),4,self.n4),dtype=complex)
        F[:,0,:self.n2]=L0[:,0,:]
        F[:,1,:self.n2]=L0[:,1,:]
        F[:,2,self.n2:]=S0[:,0,:]
        F[:,3,self.n2:]=S0[:,1,:]
        return F

    def basis_derivatives(self, coords, non0tab=None):
        """Return spatial derivatives of the physical 4c basis.

        The kinetic-balanced small component is built from first derivatives of
        the scalar AO basis; therefore its spatial derivative requires second scalar
        AO derivatives. This reuses the same deriv=2/component construction as the
        validated production _rho_grad_fast() path.
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        ao=self._ao(arr,deriv=2,non0tab=non0tab)
        Lx,Ly,Lz=(self._spin_large(ao[i]) for i in (1,2,3))
        Sx=self._small_basis(ao[4],ao[5],ao[6])
        Sy=self._small_basis(ao[5],ao[7],ao[8])
        Sz=self._small_basis(ao[6],ao[8],ao[9])
        dF=np.empty((len(arr),3,4,self.n4),complex)
        for a,(La,Sa) in enumerate(((Lx,Sx),(Ly,Sy),(Lz,Sz))):
            dF[:,a,0,:self.n2]=La[:,0,:]
            dF[:,a,1,:self.n2]=La[:,1,:]
            dF[:,a,2,self.n2:]=Sa[:,0,:]
            dF[:,a,3,self.n2:]=Sa[:,1,:]
        return dF

    def dirac_kinetic_matrix(self, coords, weights):
        """Disabled: the Dirac kinetic matrix route is not part of the validated production path."""
        raise RuntimeError(
            "PhysicalDensity4C.dirac_kinetic_matrix is quarantined: "
            "basis_derivatives() is not yet independently validated against "
            "basis_values() finite differences. It is not part of the QTAIM "
            "density/gradient production contract."
        )

    def _derivatives_occupied_exact_reference(self, coords, Cocc, laplacian_only=False):
        """exact rho/gradient/Hessian from the validated occupied 4c factor.

        Algebraically identical to the dense route (D4 = Cocc Cocc^dagger):
        rho = sum|psi|^2, d_i rho = 2 Re sum psi^* d_i psi,
        d_ij rho = 2 Re sum (psi^* d_ij psi + d_i psi^* d_j psi), with the same
        kinetic-balance small-component construction used by the dense route.
        All 20 AO derivative slots are contracted with the four occupied channel
        blocks in ONE real GEMM pair, instead of ~30 dense 2N x 2N contractions.
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        C=np.asarray(Cocc,complex)
        if C.ndim!=2 or C.shape[0]!=self.n4 or C.shape[1]<=0:
            raise ValueError(f"Occupied derivative factor shape {C.shape} incompatible with n4={self.n4}")
        n=self.n; nocc=int(C.shape[1]); p=int(len(arr))
        ao=np.asarray(self._ao(arr,deriv=3,non0tab=None))
        if ao.shape!=(20,p,n):
            raise RuntimeError(f"Occupied derivative scalar-AO shape mismatch: ao={ao.shape} expected=(20,{p},{n})")
        Cst=np.ascontiguousarray(np.concatenate([C[:n,:],C[n:2*n,:],C[2*n:3*n,:],C[3*n:4*n,:]],axis=1))
        A=ao.reshape(20*p,n)
        M=(A@np.ascontiguousarray(Cst.real)+1j*(A@np.ascontiguousarray(Cst.imag))).reshape(20,p,4,nocc)
        ML0=M[:,:,0,:]; ML1=M[:,:,1,:]; MS0=M[:,:,2,:]; MS1=M[:,:,3,:]
        fac=-1j/(2.0*self.c)
        def comp(l,i,j,k):
            out=np.empty((p,4,nocc),dtype=complex)
            out[:,0,:]=ML0[l]; out[:,1,:]=ML1[l]
            out[:,2,:]=fac*(MS0[k]+MS1[i]-1j*MS1[j])
            out[:,3,:]=fac*(MS0[i]+1j*MS0[j]-MS1[k])
            return out
        def rdot(a,b):
            return np.real(np.sum(a.conj()*b,axis=(1,2)))
        psi0=comp(0,1,2,3)
        px=comp(1,4,5,6); py=comp(2,5,7,8); pz=comp(3,6,8,9)
        rho=np.asarray(self._density_real_projection(np.sum(psi0.conj()*psi0,axis=(1,2)),arr,
                                                     label="rho_occupied_derivatives"),float)
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative occupied-factor 4c electron density")
        pxx=comp(4,10,11,12); pyy=comp(7,13,16,17); pzz=comp(9,15,18,19)
        hxx=2.0*(rdot(psi0,pxx)+rdot(px,px))
        hyy=2.0*(rdot(psi0,pyy)+rdot(py,py))
        hzz=2.0*(rdot(psi0,pzz)+rdot(pz,pz))
        if laplacian_only:
            return rho, hxx+hyy+hzz
        grad=np.column_stack([2.0*rdot(psi0,px),2.0*rdot(psi0,py),2.0*rdot(psi0,pz)])
        pxy=comp(5,11,13,14); pxz=comp(6,12,14,15); pyz=comp(8,14,17,18)
        h=np.zeros((p,3,3),dtype=float)
        h[:,0,0]=hxx; h[:,1,1]=hyy; h[:,2,2]=hzz
        h[:,0,1]=h[:,1,0]=2.0*(rdot(psi0,pxy)+rdot(px,py))
        h[:,0,2]=h[:,2,0]=2.0*(rdot(psi0,pxz)+rdot(px,pz))
        h[:,1,2]=h[:,2,1]=2.0*(rdot(psi0,pyz)+rdot(py,pz))
        return rho, grad, h, np.trace(h,axis1=1,axis2=2)

    def derivatives(self, coords):
        """rho, grad rho, Hessian and Laplacian of the 4c density at the points.

        Uses the occupied-spinor kernel when an occupied factor is attached (exact, fast),
        otherwise the dense D4 contraction:
          rho = Re F^H D F,  d_i rho = 2 Re (d_i F)^H D F,
          d_ij rho = 2 Re [(d_ij F)^H D F + (d_i F)^H D (d_j F)].
        Returns (rho (p,), grad (p,3), hessian (p,3,3), laplacian (p,)).
        """
        self._active_forensic_coords=np.asarray(coords,float)
        if getattr(self,"_occupied_scalar_factor",None) is not None and bool(getattr(self,"_occupied_derivatives_enabled",True)):
            return self._derivatives_occupied_exact(coords,self._occupied_scalar_factor)
        ao = self._ao(coords, deriv=3)
        (L0,Lx,Ly,Lz,Lxx,Lxy,Lxz,Lyy,Lyz,Lzz,
         S0,Sx,Sy,Sz,Sxx,Sxy,Sxz,Syy,Syz,Szz) = self._all_component_basis(ao)
        dll = self.dm[:self.n2, :self.n2]
        dss = self.dm[self.n2:, self.n2:]

        rho_L = self._rho_from_basis(L0, dll)
        rho_S = self._rho_from_basis(S0, dss)
        rho = rho_L + rho_S
        if np.any(rho < -1e-8) or np.any(~np.isfinite(rho)):
            raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")

        grad = np.column_stack([
            2*np.real(self._cross_from_basis(Lx,dll,L0)
                      + self._cross_from_basis(Sx,dss,S0)),
            2*np.real(self._cross_from_basis(Ly,dll,L0)
                      + self._cross_from_basis(Sy,dss,S0)),
            2*np.real(self._cross_from_basis(Lz,dll,L0)
                      + self._cross_from_basis(Sz,dss,S0)),
        ])

        h = np.zeros((len(L0),3,3),dtype=float)
        h[:,0,0] = 2*np.real(
            self._cross_from_basis(Lxx,dll,L0)
            + self._cross_from_basis(Lx,dll,Lx)
            + self._cross_from_basis(Sxx,dss,S0)
            + self._cross_from_basis(Sx,dss,Sx))
        h[:,0,1] = h[:,1,0] = 2*np.real(
            self._cross_from_basis(Lxy,dll,L0)
            + self._cross_from_basis(Lx,dll,Ly)
            + self._cross_from_basis(Sxy,dss,S0)
            + self._cross_from_basis(Sx,dss,Sy))
        h[:,0,2] = h[:,2,0] = 2*np.real(
            self._cross_from_basis(Lxz,dll,L0)
            + self._cross_from_basis(Lx,dll,Lz)
            + self._cross_from_basis(Sxz,dss,S0)
            + self._cross_from_basis(Sx,dss,Sz))
        h[:,1,1] = 2*np.real(
            self._cross_from_basis(Lyy,dll,L0)
            + self._cross_from_basis(Ly,dll,Ly)
            + self._cross_from_basis(Syy,dss,S0)
            + self._cross_from_basis(Sy,dss,Sy))
        h[:,1,2] = h[:,2,1] = 2*np.real(
            self._cross_from_basis(Lyz,dll,L0)
            + self._cross_from_basis(Ly,dll,Lz)
            + self._cross_from_basis(Syz,dss,S0)
            + self._cross_from_basis(Sy,dss,Sz))
        h[:,2,2] = 2*np.real(
            self._cross_from_basis(Lzz,dll,L0)
            + self._cross_from_basis(Lz,dll,Lz)
            + self._cross_from_basis(Szz,dss,S0)
            + self._cross_from_basis(Sz,dss,Sz))
        return rho, grad, h, np.trace(h,axis1=1,axis2=2)

    def _rho_grad_occupied_exact_reference(self, coords, Cocc):
        """Exact rho/gradient from the validated occupied 4c factor.

        Uses the same physical kinetic-balance small-component construction as the
        authoritative dense route. No density approximation or renormalization is
        introduced; D4 = Cocc Cocc^† is the only algebraic replacement.
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        C=np.asarray(Cocc,complex)
        if C.ndim!=2 or C.shape[0]!=self.n4 or C.shape[1]<=0:
            raise ValueError(f"Occupied gradient factor shape {C.shape} incompatible with n4={self.n4}")
        n=self.n
        CL0=np.ascontiguousarray(C[:n,:]); CL1=np.ascontiguousarray(C[n:2*n,:])
        CS0=np.ascontiguousarray(C[2*n:3*n,:]); CS1=np.ascontiguousarray(C[3*n:4*n,:])
        ao=self._ao(arr,deriv=2,non0tab=None)
        # Same representation rule as the scalar occupied kernel: derivative
        # arrays are native scalar-AO (points, nao_u).  Padding them to 2*nao_u
        # would create the same 240-vs-120 mismatch on the gradient path.
        L0,Lx,Ly,Lz=(np.asarray(ao[i]) for i in (0,1,2,3))
        expected_native=(len(arr),n)
        if any(v.ndim!=2 or v.shape!=expected_native for v in (L0,Lx,Ly,Lz)):
            raise RuntimeError(
                "Occupied gradient scalar-AO shape mismatch: "
                f"L0={L0.shape} Lx={Lx.shape} Ly={Ly.shape} Lz={Lz.shape} "
                f"expected={expected_native}"
            )
        S0=self._small_basis(ao[1],ao[2],ao[3])
        Sx=self._small_basis(ao[4],ao[5],ao[6])
        Sy=self._small_basis(ao[5],ao[7],ao[8])
        Sz=self._small_basis(ao[6],ao[8],ao[9])
        psi0=np.empty((len(arr),4,C.shape[1]),dtype=complex)
        psi0[:,0,:]=L0@CL0
        psi0[:,1,:]=L0@CL1
        psi0[:,2,:]=S0[:,0,:n]@CS0 + S0[:,0,n:]@CS1
        psi0[:,3,:]=S0[:,1,:n]@CS0 + S0[:,1,n:]@CS1
        psi1x=np.empty_like(psi0); psi1y=np.empty_like(psi0); psi1z=np.empty_like(psi0)
        for out,LD,SD in ((psi1x,Lx,Sx),(psi1y,Ly,Sy),(psi1z,Lz,Sz)):
            out[:,0,:]=LD@CL0; out[:,1,:]=LD@CL1
            out[:,2,:]=SD[:,0,:n]@CS0 + SD[:,0,n:]@CS1
            out[:,3,:]=SD[:,1,:n]@CS0 + SD[:,1,n:]@CS1
        rho_raw=np.sum(psi0.conj()*psi0,axis=(1,2))
        rho=self._density_real_projection(rho_raw,arr,label="rho_occupied_gradient")
        grad=np.column_stack([
            2.0*np.real(np.sum(psi0.conj()*psi1x,axis=(1,2))),
            2.0*np.real(np.sum(psi0.conj()*psi1y,axis=(1,2))),
            2.0*np.real(np.sum(psi0.conj()*psi1z,axis=(1,2))),
        ])
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8) or np.any(~np.isfinite(grad)):
            raise FloatingPointError("Non-finite occupied-factor 4c density/gradient")
        return np.asarray(rho,float),np.asarray(grad,float)

    def _rho_grad_fast(self, coords, non0tab=None):
        """rho and grad rho only (occupied-spinor kernel or dense D4 contraction)."""
        self._active_forensic_coords=np.asarray(coords,float)
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        if non0tab is None and self._occupied_scalar_factor is not None:
            return self._rho_grad_occupied_exact(arr,self._occupied_scalar_factor)
        ao=self._ao(arr,deriv=2, non0tab=non0tab)
        L0,Lx,Ly,Lz=(self._spin_large(ao[i]) for i in (0,1,2,3))
        S0=self._small_basis(ao[1],ao[2],ao[3])
        Sx=self._small_basis(ao[4],ao[5],ao[6]); Sy=self._small_basis(ao[5],ao[7],ao[8]); Sz=self._small_basis(ao[6],ao[8],ao[9])
        dll=self.dm[:self.n2,:self.n2]; dss=self.dm[self.n2:,self.n2:]
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        grad=np.column_stack([
            2*np.real(self._cross_from_basis(Lx,dll,L0)+self._cross_from_basis(Sx,dss,S0)),
            2*np.real(self._cross_from_basis(Ly,dll,L0)+self._cross_from_basis(Sy,dss,S0)),
            2*np.real(self._cross_from_basis(Lz,dll,L0)+self._cross_from_basis(Sz,dss,S0)),
        ])
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8): raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")
        return rho,grad

    def _rho_grad_reference(self, coords, non0tab=None):
        """Independent reference gradient path for the generic 4c density class.

        This deliberately routes through the full derivative implementation rather
        than the optimized fast kernel, providing a true regression oracle for
        PhysicalDensity4C as well as for specialized DHFPhysicalDensity4C.
        The non0tab argument is accepted for interface compatibility; the full
        derivative path controls its own AO evaluation strategy.
        """
        rho, grad, _hess, _lap = self.derivatives(coords)
        return np.asarray(rho), np.asarray(grad)

    def laplacian_values(self, coords, non0tab=None):
        """rho and lap rho only (occupied-spinor kernel or dense D4 contraction)."""
        self._active_forensic_coords=np.asarray(coords,float)
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        if (non0tab is None and getattr(self,"_occupied_scalar_factor",None) is not None
                and bool(getattr(self,"_occupied_derivatives_enabled",True))):
            return self._derivatives_occupied_exact(arr,self._occupied_scalar_factor,laplacian_only=True)
        ao=self._ao(arr,deriv=3,non0tab=non0tab)
        L0=self._spin_large(ao[0]); Lx,Ly,Lz=(self._spin_large(ao[i]) for i in (1,2,3))
        Lxx,Lyy,Lzz=(self._spin_large(ao[i]) for i in (4,7,9))
        S0=self._small_basis(ao[1],ao[2],ao[3])
        Sx=self._small_basis(ao[4],ao[5],ao[6]); Sy=self._small_basis(ao[5],ao[7],ao[8]); Sz=self._small_basis(ao[6],ao[8],ao[9])
        Sxx=self._small_basis(ao[10],ao[11],ao[12])
        Syy=self._small_basis(ao[13],ao[16],ao[17])
        Szz=self._small_basis(ao[15],ao[18],ao[19])
        dll=self.dm[:self.n2,:self.n2]; dss=self.dm[self.n2:,self.n2:]
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        lap=2*np.real(
            self._cross_from_basis(Lxx,dll,L0)+self._cross_from_basis(Lx,dll,Lx)+
            self._cross_from_basis(Lyy,dll,L0)+self._cross_from_basis(Ly,dll,Ly)+
            self._cross_from_basis(Lzz,dll,L0)+self._cross_from_basis(Lz,dll,Lz)+
            self._cross_from_basis(Sxx,dss,S0)+self._cross_from_basis(Sx,dss,Sx)+
            self._cross_from_basis(Syy,dss,S0)+self._cross_from_basis(Sy,dss,Sy)+
            self._cross_from_basis(Szz,dss,S0)+self._cross_from_basis(Sz,dss,Sz))
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8): raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")
        return rho,lap

    def _kinetic_columns(self, L0, Lx, Ly, Lz, S0, Sx, Sy, Sz):
        """Kinetic-energy densities of the full 4c density (dense AO route).

        Column 0: G(r) = 1/2 sum_i n_i |grad psi_i|^2 over all four spinor components
                  (Lagrangian / gradient form; K(r) = G(r) - 1/4 lap rho exactly).
        Column 1: T_D(r) = 2c Re sum_i psi_S,i^dagger (sigma.p psi_L,i) - 2c^2 rho_S(r),
                  the Dirac electron kinetic-energy density c alpha.p + (beta-1)c^2 in
                  its first-derivative (Hermitian) form; its all-space integral is
                  Re Tr[D (0 T; T -T)] with T the scalar kinetic matrix (kinetic balance).
        With chi_S = (1/2c) sigma.p chi_L, the L-coefficient field (1/2c) sigma.p psi_L
        has exactly the basis S0 placed in the large-coefficient columns."""
        n2=self.n2
        dll=self.dm[:n2,:n2]; dss=self.dm[n2:,n2:]; dls=self.dm[:n2,n2:]
        G=0.5*np.real(
            self._cross_from_basis(Lx,dll,Lx,label="kin_G")+self._cross_from_basis(Ly,dll,Ly,label="kin_G")+
            self._cross_from_basis(Lz,dll,Lz,label="kin_G")+self._cross_from_basis(Sx,dss,Sx,label="kin_G")+
            self._cross_from_basis(Sy,dss,Sy,label="kin_G")+self._cross_from_basis(Sz,dss,Sz,label="kin_G"))
        c=float(self.c)
        x_ls=np.asarray(np.einsum("pab,bc,pac->p",S0,dls,S0.conj(),optimize=True),complex)
        rho_S=self._rho_from_basis(S0,dss,label="rho_S_kin")
        TD=4.0*c*c*np.real(x_ls)-2.0*c*c*np.asarray(rho_S,float)
        return np.column_stack([np.asarray(G,float),np.asarray(TD,float)])

    _PAULI=(np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]],complex),np.array([[1,0],[0,-1]],complex))

    @staticmethod
    def _pauli_bilinear(Fa, D, Fb):
        """Q_k = sum_st sigma_k[t,s] sum_bc Fa[p,s,b] D[b,c] conj(Fb[p,t,c]) = psi_b^+ sigma_k psi_a (k=0..2)
        and the charge-like Q_ident = psi_b^+ psi_a, for 2-spinor basis blocks (points, 2, cols)."""
        G=np.einsum("psb,bc->psc",Fa,D,optimize=True)
        A=np.einsum("psc,ptc->pst",G,Fb.conj(),optimize=True)
        q0=A[:,0,0]+A[:,1,1]
        qx=A[:,0,1]+A[:,1,0]
        qy=1j*A[:,0,1]-1j*A[:,1,0]
        qz=A[:,0,0]-A[:,1,1]
        return q0,np.stack([qx,qy,qz],axis=1)

    def spin_fields(self, coords, gradients=False):
        """Spin magnetization density of the 4c state, m(r) = psi^+ Sigma psi (Sigma = diag(sigma, sigma)),
        summed over the large and small components; for a single determinant and in the nonrelativistic
        limit m_z = rho_alpha - rho_beta.  With gradients=True also grad m (points, 3 derivatives, 3
        components), the spin kinetic vector t_k = 1/2 sum_d (d psi)^+ sigma_k (d psi), rho, grad rho and
        G = 1/2 sum_d |d psi|^2 (the quantities of the spin-polarized ELF)."""
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        ao=self._ao(arr,deriv=2 if gradients else 1)
        L0=self._spin_large(ao[0]); S0=self._small_basis(ao[1],ao[2],ao[3])
        n2=self.n2; dll=self.dm[:n2,:n2]; dss=self.dm[n2:,n2:]
        q0L,mL=self._pauli_bilinear(L0,dll,L0); q0S,mS=self._pauli_bilinear(S0,dss,S0)
        out={"m":np.real(mL+mS),"rho":np.real(q0L+q0S)}
        if not gradients:
            return out
        Ld=[self._spin_large(ao[i]) for i in (1,2,3)]
        Sd=[self._small_basis(ao[4],ao[5],ao[6]),self._small_basis(ao[5],ao[7],ao[8]),self._small_basis(ao[6],ao[8],ao[9])]
        gm=np.zeros((len(arr),3,3)); gr=np.zeros((len(arr),3)); t=np.zeros((len(arr),3)); G=np.zeros(len(arr))
        for d in range(3):
            a0,am=self._pauli_bilinear(Ld[d],dll,L0); b0,bm=self._pauli_bilinear(Sd[d],dss,S0)
            gr[:,d]=2.0*np.real(a0+b0); gm[:,d,:]=2.0*np.real(am+bm)
            c0,cm=self._pauli_bilinear(Ld[d],dll,Ld[d]); e0,em=self._pauli_bilinear(Sd[d],dss,Sd[d])
            G+=0.5*np.real(c0+e0); t+=0.5*np.real(cm+em)
        out.update(grad_m=gm,grad_rho=gr,t=t,G=G)
        return out

    def kinetic_density_values(self, coords, non0tab=None):
        """Standalone (reference-route) evaluation of the two kinetic densities."""
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        ao=self._ao(arr,deriv=2,non0tab=non0tab)
        L0,Lx,Ly,Lz=(self._spin_large(ao[i]) for i in (0,1,2,3))
        S0=self._small_basis(ao[1],ao[2],ao[3])
        Sx=self._small_basis(ao[4],ao[5],ao[6]); Sy=self._small_basis(ao[5],ao[7],ao[8]); Sz=self._small_basis(ao[6],ao[8],ao[9])
        return self._kinetic_columns(L0,Lx,Ly,Lz,S0,Sx,Sy,Sz)

    def property_field_values(self, coords, rho_threshold=0.0, non0tab=None, return_kinetic=False):
        """Fused property-field evaluator: one AO deriv=3 pass yields rho/laplacian/F.

        Atomic-property accumulation needs rho, Laplacian, dipole coordinates and the
        physical 4c basis tensor for basin overlap matrices. It does not need the full
        gradient/Hessian tensor. This method therefore avoids a second AO evaluation and
        avoids constructing the full 3x3 Hessian for every property block.
        """
        self._active_forensic_coords=np.asarray(coords,float)
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        ao=self._ao(arr,deriv=3,non0tab=non0tab)
        L0=self._spin_large(ao[0])
        Lx,Ly,Lz=(self._spin_large(ao[i]) for i in (1,2,3))
        Lxx,Lyy,Lzz=(self._spin_large(ao[i]) for i in (4,7,9))
        S0=self._small_basis(ao[1],ao[2],ao[3])
        Sx=self._small_basis(ao[4],ao[5],ao[6])
        Sy=self._small_basis(ao[5],ao[7],ao[8])
        Sz=self._small_basis(ao[6],ao[8],ao[9])
        Sxx=self._small_basis(ao[10],ao[11],ao[12])
        Syy=self._small_basis(ao[13],ao[16],ao[17])
        Szz=self._small_basis(ao[15],ao[18],ao[19])
        dll=self.dm[:self.n2,:self.n2]; dss=self.dm[self.n2:,self.n2:]
        rho=self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss)
        lap=2*np.real(
            self._cross_from_basis(Lxx,dll,L0)+self._cross_from_basis(Lx,dll,Lx)+
            self._cross_from_basis(Lyy,dll,L0)+self._cross_from_basis(Ly,dll,Ly)+
            self._cross_from_basis(Lzz,dll,L0)+self._cross_from_basis(Lz,dll,Lz)+
            self._cross_from_basis(Sxx,dss,S0)+self._cross_from_basis(Sx,dss,Sx)+
            self._cross_from_basis(Syy,dss,S0)+self._cross_from_basis(Sy,dss,Sy)+
            self._cross_from_basis(Szz,dss,S0)+self._cross_from_basis(Sz,dss,Sz))
        tau=None
        if return_kinetic:
            tau=self._kinetic_columns(L0,Lx,Ly,Lz,S0,Sx,Sy,Sz)
        F=np.zeros((len(arr),4,self.n4),dtype=complex)
        F[:,0,:self.n2]=L0[:,0,:]
        F[:,1,:self.n2]=L0[:,1,:]
        F[:,2,self.n2:]=S0[:,0,:]
        F[:,3,self.n2:]=S0[:,1,:]
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")
        if rho_threshold and np.any(~np.isfinite(lap)):
            raise FloatingPointError("Non-finite property-field Laplacian")
        return (rho,lap,F,tau) if return_kinetic else (rho,lap,F)

    def property_field_values_occupied_reference(self, coords, Cocc, rho_threshold=0.0, return_kinetic=False, return_occupied_spinors=False):
        """Exact occupied-spinor property kernel without padded 4c derivative tensors.

        The physical 4c basis is organized as two 2c coefficient blocks:
          large coefficients C_L = C[0:2n]  = (alpha,beta) scalar-AO blocks,
          small coefficients C_S = C[2n:4n] = (alpha,beta) scalar-AO blocks.
        The scalar AO evaluator itself has only ``n`` columns.  The native kernel
        therefore splits each 2c block into its two n-column spin channels and
        contracts the scalar AO derivatives directly into the occupied space.

        This is algebraically identical to the padded 4c representation, but
        avoids materializing p x 4 x n4 derivative arrays.
        """
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        C=np.asarray(Cocc,complex)
        if C.ndim!=2 or C.shape[0]!=self.n4 or C.shape[1]<=0:
            raise ValueError(f"Occupied coefficient shape {C.shape} incompatible with n4={self.n4}")
        p=len(arr); n=self.n; n2=self.n2
        if n2 != 2*n or self.n4 != 4*n:
            raise RuntimeError(
                f"Occupied-MO 4c block dimensions inconsistent: n={n} n2={n2} n4={self.n4}"
            )

        # Physical 4c coefficient layout is exactly:
        #   C = [L_alpha(n), L_beta(n), S_alpha(n), S_beta(n)].
        # The scalar AO evaluator has only n columns, so each channel contracts
        # directly against one n-column coefficient block.
        CL0=np.ascontiguousarray(C[:n,:])
        CL1=np.ascontiguousarray(C[n:2*n,:])
        CS0=np.ascontiguousarray(C[2*n:3*n,:])
        CS1=np.ascontiguousarray(C[3*n:4*n,:])
        if any(block.shape != (n,C.shape[1]) for block in (CL0,CL1,CS0,CS1)):
            raise RuntimeError(
                "Occupied 4c scalar-AO channel split failed: "
                f"C={C.shape} n={n} n2={n2}"
            )

        ao=self._ao(arr,deriv=3,non0tab=None)
        # PySCF deriv=3 ordering: v;x,y,z;xx,xy,xz,yy,yz,zz;xxx,...
        L0=ao[0]
        Lx=ao[1]; Ly=ao[2]; Lz=ao[3]
        Lxx=ao[4]; Lyy=ao[7]; Lzz=ao[9]
        fac=-1j/(2.0*self.c)

        # The small-component first derivatives are needed by BOTH production
        # occupied-spinor construction and the optional dense-F audit route.
        # Keep these bindings unconditional so return_occupied_spinors=True cannot
        # leave dx/dy/dz undefined.
        dx,dy,dz=Lx,Ly,Lz

        # Dense 4c F is only needed by the explicit AO cross-check/reference route.
        F=None
        if not return_occupied_spinors:
            F=np.zeros((p,4,self.n4),dtype=complex)
            F[:,0,:n]=L0; F[:,1,n:2*n]=L0
            F[:,2,2*n:3*n]=fac*dz
            F[:,2,3*n:4*n]=fac*(dx-1j*dy)
            F[:,3,2*n:3*n]=fac*(dx+1j*dy)
            F[:,3,3*n:4*n]=-fac*dz

        # Occupied physical spinors at a point, directly in the four native
        # scalar-AO coefficient channels. No padded 4c tensor is built.
        psi0=np.empty((p,4,C.shape[1]),dtype=complex)
        psi0[:,0,:]=L0@CL0
        psi0[:,1,:]=L0@CL1
        psi0[:,2,:]=(fac*dz)@CS0 + (fac*(dx-1j*dy))@CS1
        psi0[:,3,:]=(fac*(dx+1j*dy))@CS0 + (-fac*dz)@CS1
        rho_raw=np.sum(psi0.conj()*psi0,axis=(1,2))
        rho=self._density_real_projection(rho_raw,arr,label="rho_occupied_mo")

        lap_raw=np.zeros(p,dtype=complex)
        grad_norm_sq=np.zeros(p,dtype=float)

        def small_from_derivs(dx_,dy_,dz_):
            return (
                (fac*dz_)@CS0 + (fac*(dx_-1j*dy_))@CS1,
                (fac*(dx_+1j*dy_))@CS0 + (-fac*dz_)@CS1,
            )

        # For each Cartesian derivative, evaluate only native n-column scalar
        # derivative arrays and project immediately into the occupied space.
        first_triplets, second_triplets = _qtaim_occupied_small_derivative_triplets(ao)
        for D1,D2,(dx1,dy1,dz1),(dx2,dy2,dz2) in (
            (Lx,Lxx,first_triplets[0],second_triplets[0]),
            (Ly,Lyy,first_triplets[1],second_triplets[1]),
            (Lz,Lzz,first_triplets[2],second_triplets[2]),
        ):
            psi1=np.empty((p,4,C.shape[1]),dtype=complex)
            psi1[:,0,:]=D1@CL0
            psi1[:,1,:]=D1@CL1
            s10,s11=small_from_derivs(dx1,dy1,dz1)
            psi1[:,2,:]=s10; psi1[:,3,:]=s11

            psi2=np.empty((p,4,C.shape[1]),dtype=complex)
            psi2[:,0,:]=D2@CL0
            psi2[:,1,:]=D2@CL1
            s20,s21=small_from_derivs(dx2,dy2,dz2)
            psi2[:,2,:]=s20; psi2[:,3,:]=s21

            lap_raw += 2.0*np.sum(psi0.conj()*psi2,axis=(1,2))
            grad_norm_sq += np.real(np.sum(psi1.conj()*psi1,axis=(1,2)))

        lap_raw += 2.0*grad_norm_sq
        lap=self._density_real_projection(lap_raw,arr,label="lap_occupied_mo")
        tau=None
        if return_kinetic:
            # G(r) and the Dirac kinetic density T_D(r) (see _kinetic_columns).
            # chi = (1/2c) sigma.p psi_L is the small-component construction applied to
            # the large-component coefficients.
            chi0=(fac*dz)@CL0 + (fac*(dx-1j*dy))@CL1
            chi1=(fac*(dx+1j*dy))@CL0 + (-fac*dz)@CL1
            cc=float(self.c)
            x_ls=np.sum(psi0[:,2,:].conj()*chi0 + psi0[:,3,:].conj()*chi1,axis=1)
            rho_S=np.real(np.sum(psi0[:,2:,:].conj()*psi0[:,2:,:],axis=(1,2)))
            TD=4.0*cc*cc*np.real(x_ls)-2.0*cc*cc*rho_S
            tau=np.column_stack([0.5*grad_norm_sq,TD])
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")
        if rho_threshold and np.any(~np.isfinite(lap)):
            raise FloatingPointError("Non-finite property-field Laplacian")
        third=psi0 if return_occupied_spinors else F
        return (rho,lap,third,tau) if return_kinetic else (rho,lap,third)

    def gradient_values(self, coords, non0tab=None):
        """Public (rho, grad rho) evaluator with the bounded point cache."""
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        key=self._density_cache_key("gradient",arr)
        cached=self._density_cache_get(key)
        if cached is not None:
            return cached
        val=self._rho_grad_fast(arr, non0tab=non0tab)
        self._density_cache_put(key, val)
        return val
    def point(self, x):
        """rho, gradient, Hessian and Laplacian at a single point."""
        rho, grad, h, lap = self.derivatives(np.asarray(x)[None,:])
        return float(rho[0]), grad[0], h[0], float(lap[0])
    def component_values(self, coords, non0tab=None):
        """Return the physical positive-energy 4c charge-density components.

        The production scalar density is exactly rho_L + rho_S.  There is no LS/SL
        interference term for the Dirac charge operator in this component-separated
        basis: upper and lower basis channels have disjoint support in the coefficient
        vector.  The off-diagonal density blocks are retained in ``dm`` and audited,
        but they do not enter the scalar charge density.
        """
        self._active_forensic_coords=np.asarray(coords,float)
        arr=np.asarray(coords,float)
        if arr.ndim==1: arr=arr[None,:]
        ao=self._ao(arr,deriv=1,non0tab=non0tab)
        L0=self._spin_large(ao[0]); S0=self._small_basis(ao[1],ao[2],ao[3])
        dll=self.dm[:self.n2,:self.n2]; dss=self.dm[self.n2:,self.n2:]
        rho_L=self._rho_from_basis(L0,dll)
        rho_S=self._rho_from_basis(S0,dss)
        rho=rho_L+rho_S
        if np.any(~np.isfinite(rho)) or np.any(rho < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")
        return {
            "rho_total":np.asarray(rho,float),
            "rho_large":np.asarray(np.real(rho_L),float),
            "rho_small":np.asarray(np.real(rho_S),float),
            "rho_cross":np.zeros_like(np.asarray(rho,float)),
        }

    def _scalar_value_occupied_exact_reference(self, coords, Cocc):
        """Exact scalar density via a validated occupied-spinor factor."""
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        C=np.asarray(Cocc,complex)
        if C.ndim!=2 or C.shape[0]!=self.n4 or C.shape[1]<=0:
            raise ValueError(f"Occupied scalar factor shape {C.shape} incompatible with n4={self.n4}")
        n=self.n
        CL0=np.ascontiguousarray(C[:n,:]); CL1=np.ascontiguousarray(C[n:2*n,:])
        CS0=np.ascontiguousarray(C[2*n:3*n,:]); CS1=np.ascontiguousarray(C[3*n:4*n,:])
        if any(x.shape!=(n,C.shape[1]) for x in (CL0,CL1,CS0,CS1)):
            raise RuntimeError(f"Occupied scalar channel split failed: C={C.shape} n={n}")
        ao=self._ao(arr,deriv=1,non0tab=None)
        # IMPORTANT: occupied Cocc is already split into four scalar-AO channels
        # [L_alpha, L_beta, S_alpha, S_beta].  ao[0] is therefore the native
        # (points, nao_u) scalar AO matrix.  _spin_large(ao[0]) would pad it to
        # (points, 2*nao_u) and makes the contraction dimensionally invalid.
        L0=np.asarray(ao[0])
        if L0.ndim!=2 or L0.shape[1]!=n:
            raise RuntimeError(
                f"Occupied scalar AO shape mismatch: L0={L0.shape} expected=({len(arr)},{n})"
            )
        fac=-1j/(2.0*self.c)
        dx,dy,dz=ao[1],ao[2],ao[3]
        psi=np.empty((len(arr),4,C.shape[1]),dtype=complex)
        psi[:,0,:]=L0@CL0
        psi[:,1,:]=L0@CL1
        psi[:,2,:]=(fac*dz)@CS0 + (fac*(dx-1j*dy))@CS1
        psi[:,3,:]=(fac*(dx+1j*dy))@CS0 + (-fac*dz)@CS1
        raw=np.sum(psi.conj()*psi,axis=(1,2))
        val=np.asarray(self._density_real_projection(raw,arr,label="rho_occupied_scalar"),float)
        if np.any(~np.isfinite(val)) or np.any(val < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative occupied-factor 4c electron density")
        return val

    def scalar_value(self, coords, non0tab=None):
        """Public rho evaluator (occupied-spinor kernel when available; cached)."""
        arr=np.asarray(coords,float)
        if arr.ndim==1:
            arr=arr[None,:]
        key=self._density_cache_key("scalar",arr)
        cached=self._density_cache_get(key)
        if cached is not None:
            return cached
        # Scalar evaluation is on the QTAIM hot path. Once the exact occupied-spinor
        # factor contract has passed, use the algebraically identical compact contraction.
        if non0tab is None and self._occupied_scalar_factor is not None:
            val=self._scalar_value_occupied_exact(arr,self._occupied_scalar_factor)
            self._density_cache_put(key,val)
            return val
        ao=self._ao(arr,deriv=1,non0tab=non0tab)
        L0=self._spin_large(ao[0])
        S0=self._small_basis(ao[1],ao[2],ao[3])
        dll=self.dm[:self.n2,:self.n2]
        dss=self.dm[self.n2:,self.n2:]
        val=np.asarray(self._rho_from_basis(L0,dll)+self._rho_from_basis(S0,dss),float)
        if np.any(~np.isfinite(val)) or np.any(val < -1e-8):
            raise FloatingPointError("Non-finite or strongly negative reconstructed 4c electron density")
        self._density_cache_put(key, val)
        return val

_load_part("p14_spatial_density_and_derivatives")
_load_part("p15_density_reference_contract_backstop")
_load_part("p16_relativistic_qtaim_density_provenance_real")
_load_part("p17_authoritative_qtaim_field_injection_witness")
_load_part("p18_qtaim_field_evaluator_contract")
_load_part("p19_persistent_deterministic_acceleration_caches")
_load_part("p20_critical_points_and_topology")
_load_part("p21_adaptive_cubature_qtaim_partition")
_load_part("p22_published_grid_based_qtaim_basin")
_load_part("p23_qtaim_multiprocessing_linux_1")
_load_part("p24_qtaim_multiprocessing_linux_2")
_load_part("p25_qtaim_multiprocessing_linux_3")
_load_part("p26_qtaim_multiprocessing_linux_4")
_load_part("p27_qtaim_multiprocessing_linux_5")
_load_part("p28_qtaim_multiprocessing_linux_qtaim_build_ray_basin_once")
_load_part("p29_qtaim_multiprocessing_linux_7")
_load_part("p30_qtaim_multiprocessing_linux_qtaim_build_ray_basin")
_load_part("p31_qtaim_multiprocessing_linux_grid_attractor_cubature")
_load_part("p32_mesh_free_label_proaim_basin")
_load_part("p33_basin_properties_and_1")
_load_part("p34_basin_properties_and_2")
_load_part("p35_main")
_load_part("p36_critical_point_properties_bond_paths")
_load_part("p37_qtaim_visualisation_gradient_path_families")
_load_part("p38_laplacian_contour_maps_in_a")
_load_part("p39_catrina_analysis_services_1")
_load_part("p40_catrina_analysis_services_build_bcp_seeded_ias_meshes_serial")
_load_part("p41_catrina_analysis_services_3")
_load_part("p42_catrina_analysis_services_ias_recover_failed_path_family")
_load_part("p43_catrina_analysis_services_5")
_load_part("p44_catrina_analysis_services_6")
_load_part("p45_persistent_calculation_state_cache")
_load_part("p46_correlated_relativistic_states_1")
_load_part("p47_correlated_relativistic_states_main_workflow")
_load_part("p48_correlated_relativistic_states_3")
_load_part("p49_aimall_behavioral_reference_iasviz_audit")
_load_part("p50_unified_qtaim_ray_event_engine")
_load_part("p51_wavefunction_export_anderson_gks_component")

# =============================================================================================================
# THE STAGES OF THE SCIENTIFIC PIPELINE (master of ceremonies)
# =============================================================================================================
# Each stage names the functions that carry it out. At start-up every listed function that exists is wrapped
# by a timer (functools.wraps: inspect.getsource, inspect.signature and pickling see the original function);
# the functions whose source text is part of the 4c SCF cache identity are never wrapped. At the end of a run
# the engine prints which stages ran, how often, for how long and in which part they live, and writes the
# record into <base>_engine_stages.json next to the input when a run directory is known. A failing stage is
# named in the record with its exception, so a crash report says *where* in the pipeline it happened. The
# pinned SCF functions are timed where main_workflow calls them (_stage_clock), never wrapped.
ENGINE_STAGES = (
    ("source", "ORCA/Molden/WFX source: orbitals, basis, integrals",
     ("parse_source_orbitals", "source_integral_audit", "audit_input_basis_provenance",
      "validate_orca_and_pyscf_overlap", "_orca_reference_eri_audit")),
    ("guess", "initial guess: source orbitals onto the 4c RKB basis", ("transfer_source_orbitals",
                                                                      "_dhf_kinetic_balance_plan")),
    ("scf", "four-component DHF/DKS SCF (timed at its call site: its source is the cache identity)",
     ("build_dhf",)),
    ("x2c", "X2C decoupling of the converged 4c state and the physical 4c density",
     ("project_dhf_density_to_x2c", "build_x2c_ghf_from_dhf", "reconstruct_x2c_density",
      "_qtaim_x2c_density_provenance_audit", "_qtaim_x2c_property_representation_audit",
      "_relativistic_density_completeness_gate")),
    ("correlation", "no-pair correlated states (CASSCF/CC/CI on the DCB reference)",
     ("_run_nopair_correlated_states",)),
    ("topology", "critical points, bond paths and the molecular graph", ("find_cps", "_qtaim_export_molecular_graph")),
    ("basins", "atomic basins: IAS surfaces, ray basins, cubature",
     ("_run_adaptive_ias_refinement", "grid_attractor_cubature", "_qtaim_production_ias_surface_flux_certificate",
      "_qtaim_independent_ias_flux_audit")),
    ("properties", "atomic properties, delocalization indices, tables",
     ("compute_properties", "_atomic_property_tables", "_qtaim_requested_property_summary")),
    ("validation", "quadrature convergence, zero-flux and QTAIM invariants",
     ("quadrature_convergence", "zero_flux_validation", "validate_qtaim", "_qtaim_authoritative_domain_contract")),
    ("export", "wave function, maps and results", ("_qtaim_export_wavefunction", "_qtaim_finalize_state_results")),
)
STAGE_RECORD = []          # [{"stage", "function", "seconds", "calls", "status", "error"}]


def _stage_part_of(name):
    for p in ENGINE_PARTS:
        if name in p["defines"]:
            return p["name"]
    return "core.py"


_STAGE_INDEX = {}


def _stage_rec(stage, fname):
    rec = _STAGE_INDEX.get(fname)
    if rec is None:
        rec = _STAGE_INDEX[fname] = {"stage": stage, "function": fname, "part": _stage_part_of(fname),
                                     "seconds": 0.0, "calls": 0, "raised": 0, "error": None}
        STAGE_RECORD.append(rec)
    return rec


@contextlib.contextmanager
def _stage_clock(stage, fname):
    """Times a call made at its call site (used for the pinned SCF functions, which are never wrapped)."""
    rec = _stage_rec(stage, fname)
    t0 = time.perf_counter()
    try:
        yield rec
    except BaseException as exc:
        if not isinstance(exc, (SystemExit, KeyboardInterrupt)):
            rec["raised"] += 1
            rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
        raise
    finally:
        rec["seconds"] += time.perf_counter() - t0
        rec["calls"] += 1


def _instrument_stages():
    import functools as _ft
    pinned = set(_qtaim_scf_critical_functions()) | {"_run_dhf_stage_open_shell", "_dhf_no_pair_stability",
                                                       "_dhf_open_shell_orientation_check", "_dhf_spin_rotated_guess"}
    for stage, _desc, fns in ENGINE_STAGES:
        for fname in fns:
            fn = globals().get(fname)
            if fname in pinned or not callable(fn) or getattr(fn, "__catrina_stage__", None):
                continue

            def make(fn=fn, stage=stage, fname=fname):
                @_ft.wraps(fn)
                def timed(*a, **k):
                    with _stage_clock(stage, fname):
                        return fn(*a, **k)
                timed.__catrina_stage__ = stage
                return timed
            globals()[fname] = make()


def stage_report_lines():
    if not STAGE_RECORD:
        return []
    L = ["ENGINE STAGES (master of ceremonies): stage / function / part / calls / wall time"]
    order = {s: i for i, (s, _d, _f) in enumerate(ENGINE_STAGES)}
    for r in sorted(STAGE_RECORD, key=lambda r: (order.get(r["stage"], 99), r["function"])):
        L.append(f"  {r['stage']:11s} {r['function']:52s} {r['part']:48s} {r['calls']:5d} {r['seconds']:10.2f} s"
                 + (f"  raised {r['raised']}x (handled by its caller unless the run stopped there): "
                    f"{r['error']}" if r["raised"] else ""))
    return L


def parts_report_lines():
    L = [f"catrina.engine.core: {len(ENGINE_PARTS)} parts in {_ENGINE_PARTS_DIR}",
         f"{'part':66s} {'load (s)':>9s} {'names':>6s}"]
    for p in ENGINE_PARTS:
        L.append(f"{p['name']:66s} {p['seconds']:9.3f} {len(p['defines']):6d}")
    L.append("stages: " + ", ".join(f"{s} ({d})" for s, d, _f in ENGINE_STAGES))
    return L


def where(name):
    """Part file (or core.py) and line where a name of the engine is defined."""
    obj = globals().get(name)
    code = getattr(inspect.unwrap(obj), "__code__", None) if callable(obj) else None
    if code is not None:
        return f"{name}: {code.co_filename}:{code.co_firstlineno}"
    part = _stage_part_of(name)
    return f"{name}: {part}" if name in globals() else f"{name}: not defined in the engine"


_instrument_stages()
_engine_main = main


def main():
    """catrina-engine: the engine's own entry point, plus --parts, --stages and --where NAME (diagnosis)."""
    argv = sys.argv[1:]
    if argv[:1] in (["--parts"], ["--stages"]):
        print("\n".join(parts_report_lines()))
        return 0
    if argv[:1] == ["--where"] and len(argv) > 1:
        for n in argv[1:]:
            print(where(n))
        return 0
    try:
        return _engine_main()
    finally:
        lines = stage_report_lines() if "--self-test" not in argv else []   # self-tests probe failures on purpose
        if lines:
            try:
                for ln in lines:
                    log(ln)
                base = None
                for a in argv:
                    if not a.startswith("-") and Path(a).exists():
                        base = Path(a).resolve()
                        break
                if base is not None:
                    out = base.with_name(base.stem + "_engine_stages.json")
                    out.write_text(json.dumps({"stages": STAGE_RECORD,
                                               "parts": [{k: p[k] for k in ("name", "seconds")} for p in ENGINE_PARTS]},
                                              indent=1))
            except Exception:
                pass

if __name__=="__main__":
    sys.exit(main())
