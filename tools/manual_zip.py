"""Pack the manual as CATRINA_manual.zip: the LaTeX sources (every chapter, the generated chapters, the compendium
notes), the figures and data they use, the PDF, the validation reports and a README with the build command.

    python tools/manual_zip.py OUT_DIR
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_SUFFIX = {".aux", ".log", ".fls", ".fdb_latexmk", ".out", ".toc", ".listing", ".synctex.gz", ".pyc"}

README = """CATRINA manual, build {build}
===========================

Contents
  CATRINA_manual.pdf          the manual ({pages} pages)
  latex/                      the complete LaTeX source:
    CATRINA_manual.tex        main file
    *.tex, guide/, theory/,   the chapters (guide, program, theory, reference)
    reference/, frontier/
    generated/                chapters written by CATRINA's own tools (atlas, compendium, counts, examples, CLI);
                              regenerate with tools/sync_docs.py, catrina-atlas --latex and tools/compendium.py
    methods/                  the notes of the compendium of methods (equations, how CATRINA computes each method,
                              advantages, limits), one Python file per family
    figures/, data/           every figure and data file the chapters include
  validation/                 the validation reports: clean-install validations, smoke runs on 2 cores / 8 GB,
                              the capability dossier, the correlation matrix, benchmark and tunnelling checks

Build the PDF (TeX Live 2023 or later; pdflatex, three passes for the cross-references):
  cd latex
  pdflatex CATRINA_manual.tex && pdflatex CATRINA_manual.tex && pdflatex CATRINA_manual.tex
The document is large: if pdflatex runs out of main memory, set
  extra_mem_bot=20000000 extra_mem_top=20000000
in the environment for the three runs.
"""


def build_id():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else ".").resolve()
    out.mkdir(parents=True, exist_ok=True)
    docs = ROOT / "docs"
    pdf = docs / "CATRINA_manual.pdf"
    pages = "?"
    try:
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        pages = next(l.split()[-1] for l in info.splitlines() if l.startswith("Pages:"))
    except (OSError, StopIteration):
        pass
    z = out / "CATRINA_manual.zip"
    n = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("CATRINA_manual/README.txt", README.format(build=build_id(), pages=pages))
        if pdf.exists():
            zf.write(pdf, "CATRINA_manual/CATRINA_manual.pdf")
            n += 1
        for f in sorted(docs.rglob("*")):
            if f.is_dir() or f.suffix in SKIP_SUFFIX or "__pycache__" in f.parts or f == pdf:
                continue
            zf.write(f, "CATRINA_manual/latex/" + str(f.relative_to(docs)))
            n += 1
        for rel in ("src/catrina/resources/catrina_512.png",):         # files outside docs/ that the source includes
            if (ROOT / rel).exists():
                zf.write(ROOT / rel, "CATRINA_manual/" + rel)
                n += 1
        for f in sorted((ROOT / "validation").rglob("*")):
            if f.is_dir() or "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            zf.write(f, "CATRINA_manual/validation/" + str(f.relative_to(ROOT / "validation")))
            n += 1
    print(f"{z} ({n} files, {z.stat().st_size / 2 ** 20:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
