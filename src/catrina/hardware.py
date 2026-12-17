"""What computer CATRINA is running on, and how to use it without ever making it unresponsive.

``profile()`` describes the processor, the memory and the graphics cards; ``lower_priority()``
puts the calculation below the desktop in the scheduler, so that the computer stays usable (a
low priority costs nothing when the computer is otherwise idle); ``pyscf_memory_mb()`` is the
memory PySCF may plan with: what is available now minus a reserve for the desktop, never more
than 80 % of the total.  None of this changes a number of a result.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys


def _run(cmd, timeout=6.0) -> str:
    try:
        kw = {}
        if sys.platform == "win32":
            kw["creationflags"] = 0x08000000          # CREATE_NO_WINDOW
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        return out.stdout if out.returncode == 0 else ""
    except Exception:
        return ""


def cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or platform.processor()
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def gpus() -> list[dict]:
    """Graphics cards found (NVIDIA through nvidia-smi, AMD through rocm-smi, others by name)."""
    out = []
    if shutil.which("nvidia-smi"):
        txt = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                    "--format=csv,noheader,nounits"])
        if not txt:
            txt = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
        for line in txt.strip().splitlines():
            t = [x.strip() for x in line.split(",")]
            if t and t[0]:
                d = {"vendor": "NVIDIA", "name": t[0], "memory_mb": _num(t[1] if len(t) > 1 else None),
                     "driver": t[2] if len(t) > 2 else "", "compute_capability": t[3] if len(t) > 3 else ""}
                out.append(d)
    if shutil.which("rocm-smi"):
        txt = _run(["rocm-smi", "--showproductname"])
        for line in txt.splitlines():
            if "Card series" in line or "Card SKU" in line:
                out.append({"vendor": "AMD", "name": line.split(":", 1)[-1].strip(), "memory_mb": None})
    if not out and sys.platform == "win32":
        txt = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"], timeout=10)
        for line in txt.splitlines():
            if line.strip():
                v = "NVIDIA" if "nvidia" in line.lower() else ("AMD" if ("amd" in line.lower() or "radeon" in line.lower())
                                                               else ("Intel" if "intel" in line.lower() else "other"))
                out.append({"vendor": v, "name": line.strip(), "memory_mb": None})
    return out


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def memory_mb() -> tuple[float, float]:
    """(total, available) memory in MB."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / 2 ** 20, vm.available / 2 ** 20
    except Exception:
        return 8192.0, 4096.0


def cores() -> tuple[int, int]:
    """(physical, logical) processors usable by this process."""
    logical = os.cpu_count() or 1
    try:
        logical = len(os.sched_getaffinity(0))
    except Exception:
        pass
    phys = logical
    try:
        import psutil
        phys = psutil.cpu_count(logical=False) or logical
    except Exception:
        pass
    return max(1, min(phys, logical)), max(1, logical)


def tier(phys: int, total_mb: float) -> str:
    if phys <= 2 or total_mb < 6000:
        return "modest"
    if phys >= 16 and total_mb >= 60000:
        return "workstation"
    return "standard"


def desktop_reserve_mb(total_mb: float) -> float:
    """Memory left to the operating system and the desktop: 1.5 GB, or 15 % of a large machine."""
    return max(1536.0, 0.15 * total_mb if total_mb > 16384 else 1536.0)


def pyscf_memory_mb() -> int:
    """Memory PySCF may plan with: available minus the desktop reserve, between 512 MB and 80 % of
    the total.  (Only the batching of PySCF's integral loops depends on it, never a result.)"""
    total, avail = memory_mb()
    return int(max(512.0, min(0.80 * total, avail - desktop_reserve_mb(total))))


def lower_priority(level: str = "low") -> str:
    """Run this process below the desktop: 'low' = Windows BELOW_NORMAL / Unix nice 10 and lowest
    best-effort I/O class on Linux.  Returns what was done."""
    if level not in ("low", "idle"):
        return "normal priority"
    try:
        import psutil
        p = psutil.Process()
        if sys.platform == "win32":
            p.nice(psutil.IDLE_PRIORITY_CLASS if level == "idle" else psutil.BELOW_NORMAL_PRIORITY_CLASS)
            done = "Windows priority " + ("IDLE" if level == "idle" else "BELOW_NORMAL")
        else:
            target = 19 if level == "idle" else 10
            if p.nice() < target:
                p.nice(target)
            done = f"nice {p.nice()}"
        try:
            if sys.platform.startswith("linux"):
                p.ionice(psutil.IOPRIO_CLASS_BE, 7)
                done += ", I/O best-effort 7"
        except Exception:
            pass
        return done
    except Exception as exc:
        return f"priority unchanged ({type(exc).__name__})"


def profile() -> dict:
    phys, logical = cores()
    total, avail = memory_mb()
    g = gpus()
    return {"os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python": platform.python_version(), "cpu": cpu_model(), "physical_cores": phys,
            "logical_cores": logical, "ram_total_mb": round(total), "ram_available_mb": round(avail),
            "tier": tier(phys, total), "gpus": g, "pyscf_memory_mb": pyscf_memory_mb()}


def describe(p: dict | None = None) -> str:
    p = p or profile()
    g = "; ".join(f"{d['vendor']} {d['name']}" + (f" {d['memory_mb'] / 1024:.0f} GB" if d.get("memory_mb") else "")
                  for d in p["gpus"]) or "none found"
    return (f"{p['cpu']}, {p['physical_cores']} cores / {p['logical_cores']} threads; RAM "
            f"{p['ram_total_mb'] / 1024:.1f} GB ({p['ram_available_mb'] / 1024:.1f} GB free); GPU: {g}; "
            f"{p['os']}; class '{p['tier']}'")


if __name__ == "__main__":
    import json
    pr = profile()
    print(describe(pr))
    print(json.dumps(pr, indent=1))
