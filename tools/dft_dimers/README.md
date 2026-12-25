# CATRINA DFT bond formation/breaking campaign (Nibi, Slurm)

The question it answers: which density functional, with which basis and which relativistic Hamiltonian,
describes the chemical bond best as it forms and breaks, and which population scheme gives the most
meaningful atomic charges.

## What runs

- **Systems:** the same 23 as the Miztli campaign: N2, CO, C2, O2, P2, As2, Sb2, Bi2, V2, Nb2, Cr2, Mo2, W2,
  Tc2, Re2, Ce2, Th2, Pa2, U2, ThO, ethane, ethene and ethyne.
- **Geometries:** the equilibrium distance comes from the 4c Dirac-Coulomb CCSD(T) optimization of each system
  (ANO-RCC QZP; TZP if QZP does not fit), the same reference as on Miztli. The points are R_e, then +0.4,
  +0.8 … +2.8 Å. Each point is frozen: a single point, no optimization. For the hydrocarbons the C-C bond is
  stretched and the CH fragments stay rigid.
- **Functionals:** 120 in total.
  - 100 functionals, from the LDA (Slater, Wigner, VWN, PZ81, PW92) through GGAs, meta-GGAs, global hybrids and
    meta-hybrids to range-separated hybrids (CAM-B3LYP, ωB97X, ωB97M-V, MN12-SX, revM11, …).
  - 20 variants with empirical dispersion: Grimme D3 with zero or Becke-Johnson damping, and D4.
  - `./catrina-dft-dimers.sh plan` prints the list with years; `lib/functionals.py` has the references.
- **Hamiltonians:** the same 12 as on Miztli.
  - Scalar: NR, sfX2C, DKH2, DKH4, ZORA (RKS, or UKS for open shells).
  - Two-component: X2C, X2C-SNSO, ZORA-SO (GKS).
  - Four-component: Dirac-Coulomb, Dirac-Coulomb-Gaunt, Dirac-Coulomb-Breit (DKS).
  - Dirac-Coulomb-Breit + QED (vacuum polarization and self-energy) with a Fermi nucleus.
- **Bases:** ANO-RCC DZP and TZP.
- **At every point:**
  - the Kohn-Sham SCF and the wave-function file (WFX; in 4c the Anderson folder);
  - the atomic charges by the seven schemes of Barrera & Anderson, J. Comput. Chem. 45, 1152 (2024): Mulliken,
    NPA, Hirshfeld, VDD, CHELPG, Merz-Singh-Kollman and QTAIM;
  - the bond analysis: BCP descriptors, σ/π/δ decomposition, QTAIM basins, localization and delocalization
    indices, and the complete AIMAll property set for homonuclear dimers;
  - ELF basins;
  - IQA (NR only);
  - planes of ρ, ∇ρ, ∇²ρ, G, K, V, H, ELF, LOL, RDG and ESP in the bond plane;
  - cubes of ρ, ∇²ρ and ELF;
  - the induced current density (scalar Hamiltonians except ZORA);
  - magnetic properties at scalar-nr: NMR shieldings, magnetizability and NICS at the bond midpoint for closed
    shells, hyperfine tensors for open shells;
  - 3D images rendered by Blender with the engine of ALEBRIJE (cite it): the orbitals HOMO−5 … LUMO+5, the
    cube properties and the current. They are 4K at R_e and Full HD at the stretched points. A film of the
    current is made at R_e in the TZ basis at scalar-nr;
  - the wave functions (`.cchk`, `.molden`, `.wfx`/`.wfn`, the 4c folders), gzip-compressed in
    `results/<job>/wavefunctions/`.

What is not available:
- The VV10 nonlocal functionals (B97M-V, ωB97X-V, ωB97M-V) are not available with the four-component
  Hamiltonians. Those jobs are listed as `not_available`.
- Dispersion is a function of the geometry only. It changes the energies of the curves, not the density.

## Install and start (Nibi login node)

1. Install or update CATRINA with the build of this package. A new install takes about 3 GB. An update takes
   seconds; the Python and the libraries stay, and D3/D4 is installed from the package.

       # new
       bash CATRINA_v1.0_cluster.sh --dir $PROJECT/$USER/catrina-cluster
       # update
       cp CATRINA_v1.0_cluster.sh $PROJECT/$USER/catrina-cluster/ && (cd $PROJECT/$USER/catrina-cluster && bash CATRINA_v1.0_cluster.sh)

2. Unpack the campaign where you have room. Use `$PROJECT`: `$SCRATCH` is purged after 60 days.

       cd $PROJECT/$USER && unzip catrina-dft-dimers-nibi.zip && cd catrina-dft-dimers

3. Optional: bring the reference geometries from Miztli. Copy the `results/` folder of the Miztli campaign, or
   only its `*/*-opt/optimization/reference.json` files, then:

       ./catrina-dft-dimers.sh import-references /path/to/miztli/results

   A system without an imported reference gets its 4c CCSD(T) optimization on Nibi first, with the same algorithm.
   If its reference arrives from Miztli later, import it: the optimization on Nibi is cancelled.

4. Start:

       ./catrina-dft-dimers.sh start --account def-yourprof --max-jobs 64

You can close the terminal. A loop on the login node checks every 10 minutes. A 1-core keeper job does the
same: it runs one check and sends the next keeper to start 10 minutes later. The keeper survives logouts and
reboots of the login node.

## Order, memory and time

- **Order:** jobs go in order. First the references. Then system by system (N2 first, U2 and the hydrocarbons
  last), Hamiltonian by Hamiltonian (scalar, then 2c, then 4c), and the functionals in the order of the list.
- **Concurrency:** at most `--max-jobs` DFT jobs (default 32; 64 when the cluster is quiet) are in Slurm at a
  time. The reference optimizations do not count against it.
- **Systems still optimizing do not wait.** Their DFT jobs start from the best geometry known: the last
  converged level of the optimization, else the literature value. When the 4c CCSD(T) reference arrives:
  - if it moved at most `provisional_tolerance_A` (0.01 Å), the jobs are kept;
  - otherwise the jobs in Slurm are cancelled, the finished ones go to `superseded/`, and all of them are sent
    again at the reference.
- **Optimizations at the time limit** are sent again, up to 30 times. They go on from their last geometry and
  the energies already computed.
- `./catrina-dft-dimers.sh redo-references [REGEX]`: optimize again the systems whose reference fell back to the
  starting value.
- **One job:** one system × one functional × one Hamiltonian, with both bases and all 8 points.
- **Resources:** 8 cores and 8 GB per core. The time limit is 7 days (`--time=7-00:00:00`).
- **Out of memory:** a step can run out of memory (MemoryError, or Slurm's OUT_OF_MEMORY). The job then stops and
  is sent again with 16, then 24, then 32 GB per core (256 GB in total). The attempt is not counted. Steps that
  were already done are not repeated.
- **Time limit or node failure:** the job is sent again and goes on from its last finished step, up to 10
  submissions.
- **Failed steps:** a step that fails twice for another reason is marked failed and its logs are kept.
  `./catrina-dft-dimers.sh retry` sends the failed jobs again.

## Follow it

- `./catrina-dft-dimers.sh status`: summary by system; the reference of each one; jobs done, failed and not
  available.
- `./catrina-dft-dimers.sh watch`: live view.
- `REPORT.txt`, `INVENTORY.csv`: every job, its memory, submissions, failed steps and last reason.
- `results/<system>/<functional>/<hamiltonian>/`: the small files of every point (`*_scf.json` with energies,
  the dispersion energy, the charges, QTAIM and bond analysis; `history.log`).
- `archive/<system>/<functional>/<hamiltonian>.tar.xz`: everything of a finished job (wave functions, planes,
  cubes, logs).
- `state/controller.log`: the diary of the checks.
- `"mirror_dir": "~/projects/def-xxx/USER/catrina-dft-results"` in `settings.json` copies `results/`,
  `archive/`, `references/` and the reports there after every check. Use it if the campaign lives in
  `$SCRATCH`, which is purged after 60 days.

## Upgrading CATRINA while it runs

1. Install the new `CATRINA_v1.0_cluster.sh` (update, step 1 above).
2. Run `unzip -o catrina-dft-dimers-nibi.zip` in the folder that contains `catrina-dft-dimers/`. Your `state/`,
   `results/`, `archive/` and `settings.json` are not touched.
3. Run `./catrina-dft-dimers.sh upgrade`.

What `upgrade` does:
- Jobs already in Slurm are left alone. If one ends unfinished, its failed steps get one new chance with the new
  build.
- Failed jobs are unpacked if needed and sent again.
- Functionals that the new build supports for a Hamiltonian become available.
- Once, with the build that repairs kinetic balance in the four-component basis (49d9f84 and later): the 4c
  DFT jobs of the systems beyond Zn are made again, and their optimizations in Slurm start again. Contracted
  ANO-RCC put their core tens of hartree too low. The old results go to `superseded/kb1-*/`.

## Size of the campaign (honest numbers)

23 systems × 120 functionals × 12 Hamiltonians = 33 120 jobs. Each job has 16 Kohn-Sham calculations and their
analyses. 276 of them are `not_available`: the 3 VV10 functionals × the 4 four-component Hamiltonians × 23
systems. At 64 jobs at a time this
is months of Nibi time. The order above means usable sets come early: all functionals × all Hamiltonians for N2,
then CO, and so on. `settings.json` can narrow it without touching the code:

- `"only_functionals"`, `"only_levels"`: regular expressions on the functional and Hamiltonian ids;
- `"stretches"`: the points;
- `"cubes": false`: no cubes. The cubes are the largest files; they compress about 5-10× in the archives.

`--only REGEX` at start limits the systems.
