"""catrina-platform-check: the archive holds SUMMARY.md, the environment and every step, and a local scheduler
round trip finds the job's result."""
import json
import zipfile


def test_platform_check_local(tmp_path, monkeypatch):
    from catrina import platform_check as P
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "pc"
    code = P.main(["--no-self-test", "--family", "ml", "--scheduler", "local", "--out", str(out)])
    steps = json.loads((out / "steps.json").read_text())
    assert [s["step"] for s in steps] == ["atlas_verify", "validate", "scheduler_submit", "scheduler_result"]
    assert steps[0]["ok"] and steps[-1]["ok"], steps
    names = zipfile.ZipFile(out.with_suffix(".zip")).namelist()
    assert any(n.endswith("SUMMARY.md") for n in names) and any(n.endswith("environment.json") for n in names)
    assert code in (0, 1)
