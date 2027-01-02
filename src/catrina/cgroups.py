"""Control-group accounting (Linux): the memory and CPU this process may really use.

A container, a systemd service, a scheduler job or a nested session limits a process through its cgroup, not
through the machine's size: psutil's "available" describes the host. This module resolves the cgroup of the
process from /proc/self/cgroup (v2 unified "0::/path" or the v1 "memory"/"cpu" controllers), walks from it to the
root, and at every level reads the limit and the current use. The usable memory is the smallest headroom over
the levels,

    headroom = min over levels (limit - (usage - reclaimable page cache)),

with memory.max / memory.high and memory.current (v2) or memory.limit_in_bytes and memory.usage_in_bytes (v1);
the reclaimable cache is inactive_file of memory.stat (what the kernel drops before it kills). OOM events come from
memory.events (v2: oom, oom_kill) or memory.oom_control (v1: oom_kill). The CPU quota is cpu.max (v2) or
cpu.cfs_quota_us / cpu.cfs_period_us (v1), the smallest over the levels.

Every function takes root ("/" in production) so that the tests can build a fake tree; nothing raises: missing
files mean "no limit at that level"."""
from __future__ import annotations

import os

MB = 2.0 ** 20
_UNLIMITED = 2 ** 60            # v1 writes ~2^63 for "no limit"


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _int(s):
    if s is None:
        return None
    s = s.strip()
    if s in ("", "max"):
        return None
    try:
        v = int(s.split()[0])
    except ValueError:
        return None
    return None if v <= 0 or v >= _UNLIMITED else v


def _stat(path):
    out = {}
    raw = _read(path)
    for line in (raw or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def membership(root="/"):
    """{'v2': path or None, 'memory': v1 path or None, 'cpu': v1 path or None} from /proc/self/cgroup."""
    raw = _read(os.path.join(root, "proc/self/cgroup")) or ""
    m = {"v2": None, "memory": None, "cpu": None}
    for line in raw.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hid, ctrls, path = parts
        if hid == "0" and ctrls == "":
            m["v2"] = path
        for c in ctrls.split(","):
            if c == "memory":
                m["memory"] = path
            if c in ("cpu", "cpu,cpuacct"):
                m["cpu"] = path
    return m


def _levels(base, path):
    """Directories from the cgroup of the process up to the controller root (those that exist)."""
    path = (path or "/").strip("/")
    parts = path.split("/") if path else []
    out = []
    for k in range(len(parts), -1, -1):
        d = os.path.join(base, *parts[:k]) if k else base
        if os.path.isdir(d):
            out.append(d)
    return out


def memory(root="/"):
    """{'version', 'path', 'limit_mb', 'usage_mb', 'headroom_mb', 'high_mb', 'oom_kills', 'levels'} (MB; None
    when there is no cgroup limit). headroom_mb is the smallest limit - (usage - reclaimable file cache) over the
    levels: the memory this process can still take before some cgroup on its path reaches its limit."""
    m = membership(root)
    res = {"version": None, "path": None, "limit_mb": None, "usage_mb": None, "headroom_mb": None,
           "high_mb": None, "oom_kills": 0, "levels": []}
    v2base = os.path.join(root, "sys/fs/cgroup")
    if m["v2"] is not None and os.path.exists(os.path.join(v2base, "cgroup.controllers")):
        res["version"], res["path"] = 2, m["v2"]
        for d in _levels(v2base, m["v2"]):
            lim = _int(_read(os.path.join(d, "memory.max")))
            high = _int(_read(os.path.join(d, "memory.high")))
            cur = _int(_read(os.path.join(d, "memory.current")))
            st = _stat(os.path.join(d, "memory.stat"))
            ev = _stat(os.path.join(d, "memory.events"))
            res["oom_kills"] = max(res["oom_kills"], ev.get("oom_kill", 0))
            _level(res, d, lim, high, cur, _reclaimable(st, 2))
        return res
    v1 = m["memory"]
    if v1 is not None:
        base = os.path.join(root, "sys/fs/cgroup/memory")
        if os.path.isdir(base):
            res["version"], res["path"] = 1, v1
            for d in _levels(base, v1):
                lim = _int(_read(os.path.join(d, "memory.limit_in_bytes")))
                soft = _int(_read(os.path.join(d, "memory.soft_limit_in_bytes")))
                cur = _int(_read(os.path.join(d, "memory.usage_in_bytes")))
                st = _stat(os.path.join(d, "memory.stat"))
                oc = _stat(os.path.join(d, "memory.oom_control"))
                res["oom_kills"] = max(res["oom_kills"], oc.get("oom_kill", 0))
                _level(res, d, lim, None, cur, _reclaimable(st, 1), soft=soft)
    return res


def _reclaimable(st, version):
    """Page cache the kernel can drop or write back before the cgroup hits its limit: all file cache except
    shared memory and file pages mapped by processes (libraries, memory-mapped arrays). Counting only the
    inactive part (as kubelet does) treats a scratch file that was just written (HDF5 fitted integrals: 2.8 GB
    of active file cache) as memory in use; the guard then stopped a run whose resident size was 2.9 GB."""
    if version == 1:
        cache = st.get("total_cache", st.get("cache", 0))
        keep = st.get("total_shmem", st.get("shmem", 0)) + st.get("total_mapped_file", st.get("mapped_file", 0))
        if not cache:
            return st.get("total_inactive_file", st.get("inactive_file", 0))
    else:
        cache = st.get("file", 0)
        keep = st.get("shmem", 0) + st.get("file_mapped", 0)
        if not cache:
            return st.get("inactive_file", 0)
    return max(cache - keep, st.get("inactive_file", 0) if version == 2 else st.get("total_inactive_file", 0), 0)


def _level(res, d, lim, high, cur, inactive, soft=None):
    used = None if cur is None else max(cur - (inactive or 0), 0)
    row = {"dir": d, "limit_mb": None if lim is None else lim / MB, "usage_mb": None if used is None else used / MB}
    res["levels"].append(row)
    if lim is None:
        return
    head = (lim - (used or 0)) / MB
    if res["headroom_mb"] is None or head < res["headroom_mb"]:
        res["headroom_mb"], res["limit_mb"] = head, lim / MB
        res["usage_mb"] = None if used is None else used / MB
    if high is not None:
        res["high_mb"] = high / MB if res["high_mb"] is None else min(res["high_mb"], high / MB)


def cpu_quota(root="/"):
    """Cores the CPU quota allows (float), the smallest over the cgroup levels, or None (no quota)."""
    m = membership(root)
    best = None
    v2base = os.path.join(root, "sys/fs/cgroup")
    if m["v2"] is not None and os.path.exists(os.path.join(v2base, "cgroup.controllers")):
        for d in _levels(v2base, m["v2"]):
            raw = _read(os.path.join(d, "cpu.max"))
            if raw:
                q, _, p = raw.partition(" ")
                if q != "max":
                    try:
                        c = int(q) / int(p or 100000)
                        best = c if best is None else min(best, c)
                    except ValueError:
                        pass
        return best
    if m["cpu"] is not None:
        for base in ("sys/fs/cgroup/cpu", "sys/fs/cgroup/cpu,cpuacct"):
            b = os.path.join(root, base)
            if not os.path.isdir(b):
                continue
            for d in _levels(b, m["cpu"]):
                q = _read(os.path.join(d, "cpu.cfs_quota_us"))
                p = _read(os.path.join(d, "cpu.cfs_period_us"))
                try:
                    q, p = int(q), int(p)
                except (TypeError, ValueError):
                    continue
                if q > 0 and p > 0:
                    best = q / p if best is None else min(best, q / p)
            break
    return best
