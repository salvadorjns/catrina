"""cgroup limits read from fake /proc and /sys trees (v1 and v2, nested), and the memory guard's use of them."""
import os

from catrina import cgroups

GB = 2 ** 30


def _w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def test_v2_nested_smallest_headroom(tmp_path):
    r = str(tmp_path)
    _w(f"{r}/proc/self/cgroup", "0::/user.slice/job/step\n")
    _w(f"{r}/sys/fs/cgroup/cgroup.controllers", "cpu memory\n")
    # outer level: 8 GB limit, 7 GB used -> 1 GB left; inner: 4 GB limit, 1 GB used (0.5 GB of it cache) -> 3.5 GB
    _w(f"{r}/sys/fs/cgroup/user.slice/job/memory.max", str(8 * GB))
    _w(f"{r}/sys/fs/cgroup/user.slice/job/memory.current", str(7 * GB))
    _w(f"{r}/sys/fs/cgroup/user.slice/job/step/memory.max", str(4 * GB))
    _w(f"{r}/sys/fs/cgroup/user.slice/job/step/memory.current", str(1 * GB))
    _w(f"{r}/sys/fs/cgroup/user.slice/job/step/memory.stat", f"anon 1\ninactive_file {GB // 2}\n")
    _w(f"{r}/sys/fs/cgroup/user.slice/job/step/memory.events", "oom 0\noom_kill 2\n")
    _w(f"{r}/sys/fs/cgroup/user.slice/job/step/cpu.max", "200000 100000\n")
    _w(f"{r}/sys/fs/cgroup/user.slice/memory.max", "max\n")
    m = cgroups.memory(r)
    assert m["version"] == 2
    assert abs(m["headroom_mb"] - 1024) < 1e-6           # the outer level is the one that binds
    assert abs(m["limit_mb"] - 8192) < 1e-6
    assert m["oom_kills"] == 2
    assert abs(cgroups.cpu_quota(r) - 2.0) < 1e-12


def test_v1_limit_and_cache(tmp_path):
    r = str(tmp_path)
    _w(f"{r}/proc/self/cgroup", "4:memory:/a/b\n3:cpu,cpuacct:/a/b\n")
    base = f"{r}/sys/fs/cgroup/memory/a/b"
    _w(f"{base}/memory.limit_in_bytes", str(6 * GB))
    _w(f"{base}/memory.usage_in_bytes", str(2 * GB))
    _w(f"{base}/memory.stat", f"total_inactive_file {GB}\n")
    _w(f"{base}/memory.oom_control", "oom_kill_disable 0\nunder_oom 0\noom_kill 1\n")
    _w(f"{r}/sys/fs/cgroup/memory/a/memory.limit_in_bytes", str(2 ** 63 - 4096))     # "unlimited"
    _w(f"{r}/sys/fs/cgroup/cpu,cpuacct/a/b/cpu.cfs_quota_us", "150000")
    _w(f"{r}/sys/fs/cgroup/cpu,cpuacct/a/b/cpu.cfs_period_us", "100000")
    m = cgroups.memory(r)
    assert m["version"] == 1
    assert abs(m["limit_mb"] - 6144) < 1e-6
    assert abs(m["headroom_mb"] - 5120) < 1e-6            # inactive file cache is reclaimable
    assert m["oom_kills"] == 1
    assert abs(cgroups.cpu_quota(r) - 1.5) < 1e-12


def test_no_cgroup(tmp_path):
    m = cgroups.memory(str(tmp_path))
    assert m["limit_mb"] is None and m["headroom_mb"] is None
    assert cgroups.cpu_quota(str(tmp_path)) is None


def test_floor():
    from catrina import memguard
    assert memguard.floor_mb(1024) == 256
    assert memguard.floor_mb(8192) == 819.2
    assert memguard.floor_mb(64 * 1024) == 2048


def test_iqa_memory_estimate_shrinks():
    from pyscf import gto
    from catrina import iqa
    mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", basis="6-31g", verbose=0)
    g = iqa.MolecularGrid(mol, "coarse")
    big = iqa.iqa_memory_mb(g, 13)
    small = iqa.iqa_memory_mb(g, 13, block_mb=25, cache=False)
    assert small < 0.3 * big
