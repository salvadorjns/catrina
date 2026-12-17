"""Build identity of this copy of CATRINA (filled in by `git archive`; see .gitattributes).

The version number alone does not tell two packages of the same version apart; the commit does.
The engine writes it on the first line of every run ("Starting CATRINA 1.0.0 (build ...)"), so a log
shows which copy produced it.
"""
_COMMIT = "$Format:%h$"
_DATE = "$Format:%cs$"


def build() -> str:
    if not _COMMIT.startswith("$"):
        return f"{_COMMIT} {_DATE}"
    try:                                              # a git checkout
        import subprocess
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%h %cs"], capture_output=True,
                             text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip() + " (working tree)"
    except Exception:
        pass
    return "unknown"


FEATURES = ("native-gbw-reader",)
