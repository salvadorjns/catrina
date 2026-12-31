# CATRINA bond formation/breaking campaign (Miztli, LSF)

Twenty diatomics with a high bond order (experimental, or predicted by theory for the heavy elements), from the
second period to the actinides, plus ethane, ethene and ethyne. Every bond is first optimized at the
four-component Dirac-Coulomb CCSD(T) level. The bond is then stretched in frozen steps up to +2.8 Å, and every
point is recomputed with every Hamiltonian, correlation method and analysis that CATRINA has.

## Use

```
cp CATRINA_v1.0_cluster.sh /tmpu/<group>/<user>/catrina-cluster/
(cd /tmpu/<group>/<user>/catrina-cluster && bash CATRINA_v1.0_cluster.sh)   # same build as this package
unzip catrina-dimers-miztli.zip -d /tmpu/<group>/<user>/
cd /tmpu/<group>/<user>/catrina-dimers
./catrina-dimers.sh selftest     # about one minute, on the login node: the controller with a simulated LSF
./catrina-dimers.sh plan         # systems, levels, number of jobs
./catrina-dimers.sh start        # starts the campaign; the terminal can be closed
./catrina-dimers.sh watch        # live view (Ctrl+C leaves; the campaign goes on)
./catrina-dimers.sh status
./catrina-dimers.sh retry        # sends the failed jobs again
./catrina-dimers.sh redo-references [REGEX]   # optimize again the systems left at the starting geometry
./catrina-dimers.sh rebalance    # pending optimizations and high-level jobs to their queues again (below)
./catrina-dimers.sh stop [--kill]
```

Settings are environment variables given before the first `start`:

| Variable | Default | Meaning |
|---|---|---|
| `QUEUE` | q_residual | LSF queue |
| `CORES` | 8 | cores per job |
| `MAX_ACTIVE` | 16 | most jobs in LSF at one time |
| `MEM_MB` | detected | memory per job: the queue's MEMLIMIT, otherwise 90 % of its smallest node |
| `POLL` | 600 | seconds between checks |
| `WALL_MINUTES` | 0 | run limit per job (0 = none) |
| `ONLY` | | regular expression: only these systems |

To change the bases, the stretches, the optimization levels or the virtual cutoff, write `settings.json` before
the first start (see `settings.example.json`).

### Queues of the heavy jobs

- The reference optimizations go to `opt_queue` (q_16p_256g, 16 cores, 235 GB) or to the 256 GB hosts of
  q_residual (`bigmem`), whichever has fewer of them waiting. They do not count against `MAX_ACTIVE`.
- The four-component points in the TZ basis (`bigmem_levels`, `bigmem_bases`) always go to the 256 GB hosts.
- A job for those hosts asks LSF for `-R "select[maxmem>200000] rusage[mem=235000] span[ptile=8]"`: a host with
  at least 200 GB, with the memory reserved for it.
- Check first with `lshosts -w` that q_residual has such hosts (`maxmem`). `"bigmem": {}` in `settings.json`
  turns the routing off.
- `rebalance` takes back the jobs still pending (nothing is lost) and sends them again with this routing.

### Provisional points

A system still optimizing gets its points from the best geometry known: the last converged level, else the
literature value. When its reference arrives:
- if it moved at most `provisional_tolerance_A` (0.01 Å), the points are kept;
- otherwise they are made again from it, and the old ones go to `superseded/`.

## What runs

**Reference geometry.** The bond is optimized at 4c Dirac-Coulomb CCSD(T), with frozen noble-gas cores. The
optimizer is Newton on the symmetric internal coordinates: R for the diatomics; for the hydrocarbons, r(CC),
r(CH) and the HCC angle (ethyne has no angle). Every energy is cached, so an interrupted optimization goes on
from the energies it already has. The basis levels are tried in this order:

1. contracted QZ (ANO-RCC-VQZP);
2. QZ with a 20 Eh virtual cutoff;
3. TZ (ANO-RCC-VTZP);
4. TZ with the cutoff.

A level is abandoned after two failed energies, or after three returns in a row that add no new energy (for
example, memory or time kills). If every level fails, the starting value from the literature is used, and
`reference.json` records this (`"fallback": true`). `status` then shows the system as NOT OPTIMIZED, and
`analyze` writes it at the top of the system in SUMMARY.md and as a WARN line in CHECKS.txt: the energies and
properties at the point `opt` are then at the literature geometry, not at a 4c CCSD(T) minimum.

**Points.** These points are written as soon as the optimization finishes: `SYS/SYS-opt`, `SYS-0.4`, `SYS-0.8`,
…, `SYS-2.8` (Å added to the reference bond, with all other coordinates frozen). In the hydrocarbons, the CH3,
CH2 or CH fragments stay rigid.

**Jobs.** Each point gets 2 bases (ANO-RCC-VDZP and VTZP) × 12 levels:

| Level | Hamiltonian | Steps |
|---|---|---|
| scalar-nr, -sfx2c1e, -dkh2, -dkh4, -zora | scalar relativistic (RHF/UHF, RKS/UKS) | HF + WFX + QTAIM (`--aim-all`, bond analysis); MP2, CCSD, CCSD(T); PBE0 + WFX + QTAIM; CASSCF, NEVPT2, CASPT2 (DMRG above 2·10⁶ determinants); planes (rho, grad, Laplacian, G, K, V, H, ELF, LOL, RDG) and cubes of the HF and DFT densities. nr, sfx2c1e, dkh2 and dkh4 (not ZORA) also get the induced-current plane: scalar-relativistic orbitals with nonrelativistic magnetic operators (no picture change, no spin-orbit). nr also gets IQA and the magnetic properties. |
| 2c-x2c1e, -x2c1e-snso, -zora-so | two-component with spin-orbit (GHF/GKS) | the same steps; WFX in the Anderson GKS-component convention; spinor correlation with a 20 Eh virtual cutoff; spinor CAS of twice the orbitals |
| 4c-coulomb, -gaunt, -breit | Dirac-Coulomb, Dirac-Coulomb-Gaunt, Dirac-Coulomb-Breit | catrina-engine: relativistic QTAIM, Laplacian and QTAIM planes, cubes; GMP2, GCCSD and GCCSD(T) with QTAIM of the correlated densities; CASSCF or DMRG. catrina-scf: DHF and DKS (PBE0) + `--aim-all` + the Anderson wave-function folder. Planes and cubes of the 4c densities. 4c-coulomb, closed shells: the four-component induced current (`--method dhf --current-density`, step `current-4c`: restricted magnetic balance, London spinors, spin-orbit coupling to all orders; its Biot-Savart integral equals the 4c shielding). No current with Gaunt or Breit, for open shells or two-component. |
| 4c-qed | Dirac-Coulomb-Breit + QED (vacuum polarization, self-energy), Fermi nucleus | DHF + QTAIM + Anderson folder; MP2, CCSD, CCSD(T); CASSCF or DMRG; planes and cubes |

Every step that computes a state writes its wave-function file:

- scalar: `.wfx`, `.wfn` and `.molden`;
- 2c: `.wfx`;
- 4c: the folder `*_wavefunction/` of the Anderson script, which holds `*_4c.wfx`, `*_4c.molden`,
  `*_large.molden`, `*_monorm.txt`, `*_overlap.txt` and `*_spinors.npz`.

Every SCF also writes a `.cchk` restart file, and every correlated step the natural orbitals of its density
(`*_natorb.wfx` and `.molden`). `results/<job>/wavefunctions/` keeps a gzip-compressed copy of all of them.

**3D images (Blender, engine of ALEBRIJE: cite it).** The images are rendered by Blender (`catrina-render`):

- the orbitals HOMO−5 … LUMO+5 of every SCF step;
- ρ, ∇²ρ, ELF, LOL and NCI of every cube step;
- a still of the induced current (scalar levels and closed-shell 4c-coulomb, see the table), with a Full-HD film of it at the reference point in the TZ basis.

They are 4K at the reference point and Full HD at the stretched points, at 32 samples (block `render` of
`settings.json`; `"resolution_stretched": "4k"` for 4K everywhere). If Blender is missing the jobs keep matplotlib
images; `upgrade` or `renders` brings the Blender ones once it is installed. Only the render steps run again:
each SCF from its checkpoint, the cubes already written, and the current.

**Magnetic step (scalar-nr).**

- Closed shells: GIAO NMR shieldings, magnetizability, NICS at the bond midpoint and spin–spin couplings.
- Open shells: spin–spin couplings and hyperfine tensors.

`analyze` lists these values with the current flux and the number of diatropic and paratropic streamlines.

## The controller

It runs on the login node with nohup, and cron restarts it every 10 minutes if it stopped. It remembers every
job it has sent (`state/jobs.json`). On every check it does the following:

1. A job that left LSF is classified:
   - **preempted** (`TERM_PREEMPT`, since q_residual is preemptable): sent again, and the interrupted step does not
     lose an attempt;
   - **killed** by the memory or time limit, a node failure, or removal: sent again, and it goes on from its last
     finished step and from CATRINA's checkpoints;
   - **failed**: a step that failed twice is not tried again. Its logs stay, and the job is marked failed.
2. A finished optimization writes the points of its system and their jobs.
3. A point whose jobs have all finished is compressed. First, the small result files (JSON, `.sum`, histories)
   are copied to `results/`. Then the whole folder, failed jobs included, goes into
   `archive/SYS/SYS-<point>.tar.xz` (xz -9e). The archive is checked before the folder is removed.
4. The next jobs are sent, while fewer than `MAX_ACTIVE` are in LSF: first the optimizations, then the lighter
   systems.
5. `INVENTORY.csv` (every job: state, LSF job, submissions, preemptions, steps done and failed, last reason,
   archive) and `REPORT.txt` are rewritten.

The first job is a 15-minute probe. It checks that the compute nodes see CATRINA-cluster and this folder (on
Miztli, put both under /tmpu, not /baul1). `start` refuses an installed CATRINA build that differs from the one in
`BUILD`.

## Upgrading CATRINA while the campaign runs

1. Install the new CATRINA: `bash CATRINA_v1.0_cluster.sh` (same prefix as before).
2. Unpack the new campaign package over the old one: `unzip -o catrina-dimers-miztli.zip` in the folder that holds
   `catrina-dimers/`. Results and the controller state are not in the zip and are not touched.
3. `./catrina-dimers.sh upgrade`

What `upgrade` does:
- It stops the controller, checks the new build, and starts the controller again.
- Jobs in LSF (pending or running) are left alone. Each keeps the build it was submitted with. If one ends
  without finishing, its failed steps are reset and the job is sent again once with the new build.
- Finished jobs are kept as they are.
- Failed jobs are unarchived, their failed steps are reset, their cards are regenerated with the new build, and
  they go back to the queue.
- Waiting jobs get new cards.
- Once, with the build that repairs kinetic balance in the four-component basis (49d9f84 and later): every 4c
  job of the systems beyond Zn is made again, and their optimizations in LSF start again. Contracted ANO-RCC put
  their core tens of hartree too low. The old results go to `superseded/kb1-*/`.

Every job writes its integral and temporary files to a `catrina_scratch_*` folder and deletes it at the end,
also after a time-limit kill.

## Systems and starting values

`./catrina-dimers.sh plan` prints the list with the source of every starting bond length and bond order:

- **Experimental:** N2, CO, C2, O2, P2, As2, Sb2 and Bi2 (Huber & Herzberg); V2, Nb2, Cr2 and Mo2 (spectroscopy);
  ThO.
- **Theoretical:** W2 (Roos, Borin, Gagliardi 2007), Tc2 and Re2 (Borin, Gobbo, Roos 2009), Ce2 (bond order above
  3 is a hypothesis), Th2, Pa2 and U2 (Roos, Malmqvist, Gagliardi 2006; Gagliardi & Roos 2005).

The optimized 4c CCSD(T) geometry, not the starting value, is the reference of every curve.

## Expected cost and limits

The campaign has 23 optimizations and 4416 point jobs (23 × 8 × 2 × 12). Single-reference CCSD(T) is not reliable
for Cr2, the stretched points or the f-element dimers; the CASSCF, NEVPT2, CASPT2 and DMRG steps are there for
those cases. 4c CCSD(T) of the actinide dimers in QZ may exceed the memory of a node; the optimization then falls
back to TZ, as described above. Spinor correlation and the 4c post-HF steps use the 20 Eh virtual cutoff.

Python ≥ 3.6 and the standard library are enough for the controller. The jobs use CATRINA-cluster.
