# Clean install, build dde2d5f (2026-12-31)

- Installer: CATRINA_v1.0_desktop.sh into an empty HOME (cgroup-v1 container, 6 GB limit, 2 cores); exit 0.
- catrina-engine --self-test: 59/59 PASS.
- catrina-atlas --verify: 269 entries, 0 problems.
- catrina-scf H2O+ (doublet) ROHF-CCSD(T)/cc-pVDZ: E = -75.803413990 Eh (PySCF with Gaussian nuclei: same to 5e-9);
  memory guard reported installed with the cgroup-aware budget.
- Unit tests test_cgroups, test_rohf_native, test_memguard with the installed interpreter: 19 passed.
- Not run here: the full test suite, Windows, macOS; the 8 GB cgroup case (the container has 6 GB).
