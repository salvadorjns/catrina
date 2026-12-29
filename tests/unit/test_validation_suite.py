"""catrina-validate: finds the shipped suite, maps test files to atlas entries, and keeps 'ran', 'internal
identity' and 'independent reference' apart; a skipped test never counts as reproduced."""
from catrina import validation_suite as V


def test_source_root_and_files():
    root = V.source_root()
    assert root is not None and (root / "tests" / "unit").is_dir()
    assert V.test_file(root, "test_soc") is not None and V.test_file(root, "no_such_test") is None


def test_judge_levels():
    e3 = {"status": "native", "evidence": "E3", "tests": ["a"]}
    ok = {"a": {"passed": 3, "failed": 0, "skipped": 0, "skips": [], "failures": []}}
    v = V.judge(e3, ["a.py"], ok, True)
    assert v["verdict"].startswith("reproduced") and v["reference"] is True and v["identity"] is True
    part = {"a": {"passed": 1, "failed": 0, "skipped": 2, "skips": ["needs ORCA"], "failures": []}}
    assert V.judge(e3, ["a.py"], part, True)["verdict"].startswith("partly")
    skip = {"a": {"passed": 0, "failed": 0, "skipped": 2, "skips": ["slow"], "failures": []}}
    v = V.judge(e3, ["a.py"], skip, True)
    assert v["verdict"].startswith("not reproduced") and v["reference"] is False
    bad = {"a": {"passed": 2, "failed": 1, "skipped": 0, "skips": [], "failures": ["t"]}}
    assert V.judge(e3, ["a.py"], bad, True)["verdict"].startswith("FAILED")
    e2 = {"status": "native", "evidence": "E2", "tests": ["a"]}
    v = V.judge(e2, ["a.py"], ok, True)
    assert v["identity"] is True and v["reference"] is None
    assert V.judge(e3, [None], ok, True)["verdict"].startswith("test file missing")
    assert V.judge({"status": "absent", "evidence": "E0", "tests": []}, [], {}, None)["verdict"].startswith("absent")


def test_environment_lists_differences():
    env = V.environment(V.source_root())
    assert "libraries" in env and isinstance(env["differences_from_tested_set"], list)
    assert env["catrina"].startswith("1.")
