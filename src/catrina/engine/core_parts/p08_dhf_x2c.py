# CATRINA engine, part p08_dhf_x2c: DHF / X2C
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 5423-5551 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations



def _zquatev_environment_report() -> dict:
    """Inspect the exact interpreter/environment used by this process.

    PySCF imports zquatev at module import time. A common failure mode is that
    zquatev exists in a different Python environment, or PySCF was configured
    with zquatev loading disabled. This report distinguishes those cases.
    """
    import importlib.util
    pycfg = getattr(pyscf, "__config__", None)
    toggle = getattr(pycfg, "scf_dhf_SCF_zquatev", True) if pycfg is not None else True
    try:
        spec = importlib.util.find_spec("zquatev")
        importable = spec is not None
        spec_origin = getattr(spec, "origin", None) if spec is not None else None
    except Exception as exc:
        importable = False
        spec_origin = None
        find_spec_error = f"{type(exc).__name__}: {exc}"
    else:
        find_spec_error = None
    zq = getattr(dhf_mod, "zquatev", None)
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "python_prefix": sys.prefix,
        "pyscf_version": getattr(pyscf, "__version__", "unknown"),
        "pyscf_file": getattr(pyscf, "__file__", None),
        "pyscf_dhf_file": getattr(dhf_mod, "__file__", None),
        "pyscf_scf_dhf_SCF_zquatev": bool(toggle),
        "zquatev_importable_by_find_spec": bool(importable),
        "zquatev_spec_origin": spec_origin,
        "zquatev_find_spec_error": find_spec_error,
        "pyscf_dhf_zquatev_object": bool(zq is not None),
        "pyscf_dhf_zquatev_file": getattr(zq, "__file__", None) if zq is not None else None,
        "pip_command": [sys.executable, "-m", "pip", "install", "--no-cache-dir", "git+https://github.com/sunqm/zquatev"],
    }

def _bootstrap_zquatev_same_interpreter(artifacts: Optional[Path] = None) -> dict:
    """Explicitly install zquatev into the interpreter running this script.

    This is opt-in only. After installation, a fresh Python process is required
    because pyscf.scf.dhf caches the optional import at module import time.
    """
    cmd=[sys.executable,"-m","pip","install","--no-cache-dir","git+https://github.com/sunqm/zquatev"]
    log("Bootstrapping zquatev with the active Python interpreter: " + " ".join(cmd), "DEPENDENCY")
    proc=subprocess.run(cmd,capture_output=True,text=True,check=False)
    report={"command":cmd,"returncode":int(proc.returncode),"stdout":proc.stdout[-12000:],"stderr":proc.stderr[-12000:],"restart_required":True}
    if artifacts is not None:
        write_json(Path(artifacts)/"zquatev_bootstrap.json", report)
    if proc.returncode != 0:
        raise RuntimeError("zquatev bootstrap failed with the active Python interpreter. See zquatev_bootstrap.json for the complete pip output.")
    raise RuntimeError("zquatev was installed successfully into the active Python environment. Restart the CATRINA engine in a NEW Python process so PySCF imports zquatev before continuing.")

def _relativistic_backend_preflight(mol, args, artifacts: Optional[Path] = None) -> dict:
    """Audit the 4c/X2C backend before any production DHF iteration."""
    nelec=int(mol.nelectron)
    spin=int(mol.spin)
    closed_shell=bool(spin==0 and nelec%2==0)
    env=_zquatev_environment_report()
    zq=getattr(dhf_mod, "zquatev", None)
    rdhf_cls=getattr(dhf_mod, "RDHF", None)
    report={
        "schema":"qtaim-relativistic-backend-preflight-v2",
        **env,
        "electron_count":nelec,
        "spin":spin,
        "closed_shell_candidate":closed_shell,
        "zquatev_available":bool(zq is not None),
        "zquatev_module":getattr(zq,"__file__",None) if zq is not None else None,
        "rdhf_class_available":bool(rdhf_cls is not None),
        "scf_dhf_factory_available":bool(hasattr(scf,"DHF")),
        "spinorbital_x2c_available":bool(callable(x2c1e_ghf)),
        "production_rdhf_ready":bool(closed_shell and zq is not None and rdhf_cls is not None) if closed_shell else True,
    }
    if artifacts is not None:
        write_json(Path(artifacts)/"relativistic_backend_preflight.json", report)
    if closed_shell and bool(getattr(args,"require_zquatev",True)) and not report["production_rdhf_ready"]:
        if bool(getattr(args,"bootstrap_zquatev",False)):
            _bootstrap_zquatev_same_interpreter(artifacts)
        raise RuntimeError(
            "Relativistic backend preflight failed for the closed-shell 4c production reference. "
            f"Python={sys.executable}; PySCF={getattr(pyscf,'__version__','unknown')}; "
            f"zquatev importable={env['zquatev_importable_by_find_spec']}; "
            f"PySCF zquatev object={env['pyscf_dhf_zquatev_object']}; "
            f"PySCF zquatev toggle={env['pyscf_scf_dhf_SCF_zquatev']}. "
            "Install with this exact interpreter using `" + " ".join(env["pip_command"]) + "` "
            "and rerun the CATRINA engine in a NEW Python process. "
            "Do not use the unrestricted diagnostic fallback for production results."
        )
    if closed_shell and rdhf_cls is None and bool(getattr(args,"require_zquatev",True)):
        raise RuntimeError(
            "PySCF reports zquatev availability but pyscf.scf.dhf.RDHF is missing; "
            "the PySCF installation is internally inconsistent and cannot be used for strict RDHF production."
        )
    return report


def _select_4c_solver(mol, args):
    """Select RDHF/UDHF from explicit electronic-state evidence."""
    nelec = int(mol.nelectron)
    spin = int(mol.spin)
    closed_shell_candidate = (spin == 0 and nelec % 2 == 0)
    requested = str(args.dhf_solver).lower()
    zquatev_available = getattr(dhf_mod, "zquatev", None) is not None

    if requested == "rdhf" and not closed_shell_candidate:
        raise RuntimeError(
            f"RDHF explicitly requested for incompatible state: nelectron={nelec}, spin={spin}"
        )

    if requested in {"rdhf", "auto"} and closed_shell_candidate:
        if not zquatev_available:
            msg = (
                "Closed-shell even-electron production requires Kramers-restricted RDHF, "
                "but zquatev is unavailable."
            )
            if requested == "auto" and getattr(args, "allow_unrestricted_closed_shell_dhf", False):
                log(msg + " Falling back to unrestricted DHF in diagnostic mode.", "WARN")
                return scf.DHF(mol), "DHF-unrestricted-closed-shell-diagnostic", False
            raise RuntimeError(msg + " Install: python -m pip install --no-cache-dir git+https://github.com/sunqm/zquatev")
        rdhf_cls = getattr(dhf_mod, "RDHF", None)
        if rdhf_cls is None:
            raise RuntimeError("zquatev is present but pyscf.scf.dhf.RDHF is unavailable")
        return rdhf_cls(mol), "RDHF", True

    return scf.DHF(mol), "DHF", False
