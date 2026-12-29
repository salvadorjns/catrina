"""Write the manual part "Worked examples" from catrina.examples and the outputs recorded by run_examples.py.

    python tools/make_examples_chapter.py

Writes docs/generated/examples_part.tex (included by CATRINA_manual.tex) and copies the recorded outputs to
src/catrina/resources/examples_recorded.json, where the GUI examples gallery shows them.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catrina import examples as X  # noqa: E402
from catrina import scf_cli  # noqa: E402

REC = ROOT / "docs" / "generated" / "examples"
OUT = ROOT / "docs" / "generated" / "examples_part.tex"

INTRO = {
    "scf": "Every calculation of \\cli{catrina-scf} starts with a self-consistent field: Hartree--Fock or Kohn--Sham, "
           "restricted (closed shell), unrestricted (collinear open shell) or generalized (spinor, needed with "
           "spin--orbit coupling). These examples show the basic runs; every later example adds options to them.",
    "rel": "The same molecule, gold hydride, with each one-electron Hamiltonian: nonrelativistic, scalar "
           "(sfX2C-1e, DKH2, ZORA) and with spin--orbit coupling (X2C-1e). The energies form a ladder whose steps "
           "are the relativistic effects; the table at the end of the chapter collects them from the recorded runs.",
    "dirac": "Four-component calculations solve the Dirac equation with large and small components. They are the "
             "reference for the approximate Hamiltonians and the only way to include the Breit interaction "
             "variationally. Magnetic properties of Kramers doublets (g and hyperfine tensors) are computed from "
             "these states.",
    "geom": "Geometry optimization and harmonic vibrational analysis use finite-difference gradients and Hessians "
            "of the energy of whatever state is chosen, so they work with every Hamiltonian; they cost many SCF "
            "runs (a few minutes for these small examples).",
    "spectra": "Excited states by linear response (TDHF/TDDFT, or TDA/CIS) and the broadened electronic "
               "spectrum. Open-shell and two-component references use the matrix-free spin-orbital solver.",
    "props": "Response and expectation-value properties of the SCF state.",
    "analysis": "Chemical descriptors computed from the density and the orbitals of the SCF state. What each "
                "descriptor can and cannot establish is discussed in Chapter~\\ref{ch:interpretation}.",
    "iqa": "Interacting quantum atoms divides the energy into atomic self energies and pair interactions "
           "(Section~\\ref{sec:iqa}). Nonrelativistic states and four-component Dirac--Coulomb DHF are accepted; other relativistic states are refused.",
    "env": "The molecule in an environment: a dielectric continuum, external fields and charges, or another "
           "quantum subsystem through frozen-density embedding.",
    "md": "Born--Oppenheimer molecular dynamics on the SCF potential-energy surface.",
    "qtaim": "\\cli{catrina-engine} runs the relativistic QTAIM analysis: four-component Dirac--Coulomb--Breit "
             "Hartree--Fock, X2C decoupling, topology, basins and atomic properties, with the certification "
             "gates of Chapter~\\ref{ch:numerics}. The run dialog of the GUI builds the same commands; the results "
             "open in the 3D viewer, the maps and the tables.",
    "corr": "Static and dynamic correlation on every reference: several methods on one SCF, selected CI, double "
            "hybrids, and benchmark matrices of Hamiltonians, methods and basis sets along a bond "
            "(Chapter~\\ref{ch:benchmark}).",
    "react": "Transition states, reaction paths and their verification (catrina-ts, Chapter~\\ref{ch:ts}), and the "
             "global searches of catrina-ga and catrina-dock (Chapter~\\ref{ch:ga}): a guess, two minima or a "
             "composition in, a verified structure out.",
    "tools": "Figures for papers, renderings and animations, and sets of jobs.",
}

QUESTIONS = [
    ("the energy and orbitals of a molecule", "rhf-water, rks-b3lyp, uhf-oh"),
    ("how large relativistic effects are", "auh-nr \\textrightarrow{} auh-sfx2c1e \\textrightarrow{} auh-x2c1e \\textrightarrow{} dhf-water"),
    ("a fast calculation of a large molecule", "cholesky-integrals"),
    ("a minimum-energy structure and its IR spectrum", "opt-freq, isotopes-d2o, raman"),
    ("colours, absorption bands, excited states", "uvvis-h2co, tda-triplets, excited-open-shell"),
    ("NMR, EPR or hyperfine parameters", "nmr, gtensor-li, hyperfine-li"),
    ("quadrupole couplings, polarizabilities, field effects", "efg, polarizability, electric-field"),
    ("atomic charges and bonds from the topology of the density", "qtaim-water, qtaim-scf-states, qtaim-ccsd"),
    ("lone pairs and valence-shell charge concentrations", "qtaim-maps-cubes, elf-basins, ibo"),
    ("reactive sites", "fukui"),
    ("whether a ring is aromatic", "aromaticity"),
    ("which atoms attract or repel each other, and how much", "iqa-qtaim, iqa-dft-becke, iqa-fci"),
    ("the molecule in a solvent or a crystal environment", "pcm-water, point-charges, fde-dimer"),
    ("thermal motion", "md-bussi"),
    ("figures, animations and job sets", "plot-uvvis, view-mode, campaign-ladder"),
]


def tex(s: str) -> str:
    rep = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_", "{": "\\{",
           "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}
    s = "".join(rep.get(c, c) for c in s)
    s = s.replace("--", "-{}-")
    s = s.replace("->", "$\\rightarrow$").replace("<S^2>", "$\\langle S^2\\rangle$")
    for a, b in (("α", "$\\alpha$"), ("·", "$\\cdot$"), ("±", "$\\pm$"), ("≈", "$\\approx$"), ("−", "-")):
        s = s.replace(a, b)
    return s


def ascii(s: str) -> str:
    table = {"α": "alpha", "β": "beta", "→": "->", "·": ".", "±": "+/-", "≈": "~", "−": "-", "–": "-", "—": "-",
             "²": "^2", "³": "^3", "⁻": "^-", "¹": "^1", "Å": "A", "μ": "mu", "ρ": "rho", "∇": "nabla", "Δ": "Delta",
             "λ": "lambda", "σ": "sigma", "η": "eta", "χ": "chi", "×": "x", "°": " deg", "…": "...", "✓": "ok",
             "≤": "<=", "≥": ">=", "√": "sqrt"}
    return "".join(table.get(c, c if ord(c) < 128 else "?") for c in s)


def listing(lines):
    return "\\begin{lstlisting}[columns=flexible,keepspaces=true,basicstyle=\\ttfamily\\scriptsize]\n" + "\n".join(ascii(l) for l in lines) + "\n\\end{lstlisting}\n"


CSV_COLS = ["Atom", "q(A)", "N(A)", "LI(A)", "%Loc(A)", "DI(A,A')/2", "|Mu(A)|", "T(A)"]


def csv_table(lines):
    """A QTAIM properties CSV as a LaTeX table of its main columns."""
    import csv
    rows = list(csv.reader(lines))
    head = rows[0]
    idx = [head.index(c) for c in CSV_COLS if c in head]
    def nonzero(i):
        vals = [r[i] for r in rows[1:] if len(r) > i and r[i] not in ("", "Total")]
        try:
            return any(abs(float(v)) > 0 for v in vals)
        except ValueError:
            return True
    idx = [i for i in idx if i == idx[0] or nonzero(i)]          # columns not computed for this state
    def cell(v):
        try:
            return f"{float(v):.4f}"
        except ValueError:
            return tex(v)
    out = ["\\begin{center}\\small\\begin{tabular}{@{}l" + "r" * (len(idx) - 1) + "@{}}\\toprule",
           " & ".join(tex(head[i]) for i in idx) + "\\\\\\midrule"]
    for r in rows[1:]:
        if len(r) < len(head):
            continue
        if r[0] == "Total":
            out.append("\\midrule")
        out.append(" & ".join(cell(r[i]) if r[i] != "" else "" for i in idx) + "\\\\")
    out.append("\\bottomrule\\end{tabular}\\end{center}")
    return "\n".join(out) + "\n"


def final_energy(rec):
    for l in reversed(rec.get("excerpt", [])):
        m = re.search(r"^E = (-?\d+\.\d+) Eh", l)
        if m:
            return float(m.group(1))
    return None


def HEAD(t):
    """A run-in heading that is followed by a listing (\\paragraph would run into the frame)."""
    return f"\\par\\medskip\\noindent\\textbf{{{t}}}\\par\\nopagebreak"


def example_section(e, rec):
    out = [f"\\section{{{tex(e.title)}}}\\label{{ex:{e.id}}}",
           f"\\noindent\\textbf{{Example}} \\cli{{{tex(e.id)}}}"
           + (f" \\quad\\textbf{{Recorded run}} {rec['seconds']:.0f}\\,s on 2 CPU cores" if rec else "")
           + ("" if not e.needs else f" \\quad\\textbf{{Uses}} " + ", ".join(f"\\cli{{{tex(n)}}}" for n in e.needs)),
           "", f"\\paragraph{{What it computes.}} {tex(e.computes)}", "", HEAD("Command.")]
    out.append(listing([e.command]))
    if e.files:
        out.append("\\noindent Input files: " + ", ".join(f"\\cli{{{tex(f)}}}" for f in e.files)
                   + " (written by \\cli{catrina-examples write " + tex(e.id) + " DIR}; their contents are in "
                   "Section~\\ref{sec:exinputs}).")
    out.append(f"\\paragraph{{In the GUI.}} {tex(e.gui)}")
    if rec and rec.get("returncode") == 0:
        out.append(HEAD("Output (recorded)."))
        out.append(listing(rec["excerpt"]))
        for name, lines in rec.get("shown", {}).items():
            out.append(f"\\noindent\\cli{{{tex(name)}}} (selected columns):" if name.endswith(".csv")
                       else f"\\noindent\\cli{{{tex(name)}}}:")
            out.append(csv_table(lines) if name.endswith(".csv") else listing(lines))
    elif rec:
        out.append(f"\\paragraph{{Output.}} The recorded run ended with return code {rec['returncode']}; see "
                   "the note below.")
    else:
        out.append("\\paragraph{Output.} Not recorded in this build of the manual.")
    out.append(f"\\paragraph{{How to read it.}} {tex(e.read)}")
    if e.outputs:
        out.append("\\paragraph{Files.}\\begin{itemize}[nosep]" + "".join(
            f"\\item \\cli{{{tex(a)}}}: {tex(b)}" for a, b in e.outputs) + "\\end{itemize}")
    return "\n".join(out) + "\n"


def scf_options_table():
    p = scf_cli.build_parser()
    rows = []
    for a in p._actions:
        if not a.option_strings or a.option_strings[0] == "-h":
            continue
        name = ", ".join(a.option_strings)
        meta = ""
        if a.choices:
            meta = "{" + ",".join(str(c) for c in a.choices if c != "") + "}"
        elif a.nargs != 0 and not isinstance(a.default, bool):
            meta = (a.metavar or a.dest.upper())
        default = "" if a.default in (None, "", False) else str(a.default)
        ex = [e.id for e in X.EXAMPLES if e.program == "catrina-scf" and a.option_strings[0] in e.args]
        rows.append(f"\\cli{{{tex(name)}}} {tex(meta)} & {tex(default)} & {tex(a.help or '')}"
                    + (f" \\emph{{Examples:}} {', '.join(tex(x) for x in ex[:3])}." if ex else "") + "\\\\")
    return ("{\\footnotesize\\begin{longtable}{@{}p{0.30\\linewidth}p{0.10\\linewidth}p{0.55\\linewidth}@{}}\n"
            "\\toprule Option & Default & Meaning\\\\ \\midrule\\endhead\n" + "\n".join(rows)
            + "\n\\bottomrule\\end{longtable}}\n")


def tool_help(module):
    r = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg",
                            "QT_QPA_PLATFORM": "offscreen"})
    return r.stdout.splitlines()


def main():
    recs = {p.stem: json.loads(p.read_text()) for p in sorted(REC.glob("*.json"))}
    res = ROOT / "src" / "catrina" / "resources" / "examples_recorded.json"
    res.write_text(json.dumps({k: {kk: v[kk] for kk in ("seconds", "date", "excerpt", "shown", "returncode")}
                               for k, v in recs.items()}, indent=0))
    L = ["% generated by tools/make_examples_chapter.py from catrina.examples and the recorded runs -- do not edit",
         "\\part{Worked examples}\\label{part:examples}",
         "\\chapter{How to use the examples}\\label{ch:examples}",
         f"This part shows every kind of calculation CATRINA performs as a small, complete example: what it "
         f"computes, the command, where to find it in the GUI, the output it printed when this manual was built "
         f"(real runs of CATRINA {tex(__import__('catrina').__version__)} on two CPU cores, not edited), and how "
         f"to read that output. There are {len(X.EXAMPLES)} examples in {len(X.CATEGORIES)} groups.",
         "\\paragraph{In the GUI.} \\ui{Help \\textrightarrow{} Examples gallery} (\\ui{F2}, the \\ui{Examples} "
         "button of the toolbar or of the home page) lists the same examples (Fig.~\\ref{fig:gallery}). Select one "
         "to read what it computes and how to read the result; edit the command if you want other options; "
         "\\ui{Use my structure\\ldots} replaces the example molecule by your own file; \\ui{Run} executes it in "
         "the folder shown (default \\cli{\\textasciitilde/CATRINA\\_examples/<id>}) with the output in the lower "
         "pane. The tab \\ui{Output recorded for the manual} shows what the run printed here, to compare. "
         "\\ui{Plot Studio} opens a \\cli{catrina-scf} result for figures; \\ui{Open QTAIM results} opens an "
         "engine result in the 3D viewer.",
         "\\begin{figure}[h]\\centering\\includegraphics[width=\\linewidth]{figures/18_examples_gallery.png}"
         "\\caption{The examples gallery.}\\label{fig:gallery}\\end{figure}",
         "\\paragraph{On the command line.}",
         listing(["catrina-examples list                     # every example, by group",
                  "catrina-examples show iqa-qtaim           # what it computes, the command, how to read it",
                  "catrina-examples write iqa-qtaim mydir    # only write its input files",
                  "catrina-examples run iqa-qtaim mydir      # write the inputs and run it"]),
         "Examples that use the result of another one (marked \\emph{Uses}) read it from the sibling folder "
         "\\cli{../<id>}; run them in the same parent folder. The commands are ordinary CATRINA commands: change "
         "the molecule, basis or options freely.",
         "\\section{Which example answers my question?}",
         "\\begin{center}\\small\\begin{tabularx}{\\linewidth}{@{}Xl@{}}\\toprule I want to know \\ldots & "
         "Examples\\\\\\midrule"]
    L += [f"{tex(q)} & \\cli{{{a}}}\\\\" for q, a in QUESTIONS]
    L += ["\\bottomrule\\end{tabularx}\\end{center}",
          "\\section{Input files of the examples}\\label{sec:exinputs}",
          "Structures are in \\AA{}ngstr\\\"om (XYZ: number of atoms, a comment line, then element and x, y, z)."]
    for name, text in X.FILES.items():
        L.append(f"\\noindent\\cli{{{tex(name)}}}:")
        L.append(listing(text.rstrip("\n").splitlines()))
    for key, title, exs in X.by_category():
        L.append(f"\\chapter{{{tex(title)}}}\\label{{exch:{key}}}")
        L.append(INTRO[key] + "\n")
        for e in exs:
            L.append(example_section(e, recs.get(e.id)))
        if key == "rel":
            rows = []
            for i in ("auh-nr", "auh-sfx2c1e", "auh-dkh2", "auh-zora", "auh-x2c1e", "finite-nucleus-qed"):
                en = final_energy(recs.get(i, {}))
                if en is not None:
                    rows.append((X.BY_ID[i].title, en))
            if rows:
                e0 = rows[0][1]
                L.append("\\section{The ladder, collected}")
                L.append("Energies of AuH (dyall-v2z, HF except the X2C row, which is PBE0) from the recorded "
                         "runs above, and their difference to the nonrelativistic energy. DFT and HF energies are "
                         "not comparable with each other; compare rows of the same method.")
                L.append("\\begin{center}\\small\\begin{tabular}{@{}lrr@{}}\\toprule Example & $E$ / E$_h$ & "
                         "$E-E_{\\rm NR}$ / E$_h$\\\\\\midrule")
                L += [f"{tex(t)} & {v:.6f} & {v - e0:+.6f}\\\\" for t, v in rows]
                L.append("\\bottomrule\\end{tabular}\\end{center}")
    L.append("\\chapter{Every option of catrina-scf and the tools}\\label{ch:scfoptions}")
    L.append("Generated from the programs. The last column names the worked examples that use each option.")
    L.append(scf_options_table())
    for prog, mod in (("catrina-plot", "catrina.plot_studio"), ("catrina-view", "catrina.viewer_vtk"),
                      ("catrina-campaign", "catrina.campaign"), ("catrina-examples", "catrina.examples")):
        L.append(f"\\section{{\\cli{{{prog}}}}}")
        L.append(listing(tool_help(mod)))
    L.append("The engine options are listed in Chapter~\\ref{ch:cli}.")
    OUT.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT} ({len(recs)} recorded examples) and {res}")


if __name__ == "__main__":
    main()
