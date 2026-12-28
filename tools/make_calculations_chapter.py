"""Writes docs/generated/calculations_part.tex (the Calculate hub chapter: one row per calculation, from
catrina.calculations) and docs/generated/scientists.tex (the appendix of the calaveritas)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catrina import calculations as K  # noqa: E402
from catrina.gui.calavera import CROWNS, EYES, FLAVORS, SOURCES  # noqa: E402
from catrina.gui.cientificas_mx import scientists  # noqa: E402


def tex(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
           ">": r"\textgreater{}", "²": r"\textsuperscript{2}", "⁺": r"\textsuperscript{+}",
           "⁻": r"\textsuperscript{$-$}", "⁰": r"\textsuperscript{0}", "α": r"$\alpha$", "Δ": r"$\Delta$",
           "η": r"$\eta$", "→": r"$\rightarrow$", "±": r"$\pm$", "ş": r"\c{s}"}
    return "".join(rep.get(ch, ch) for ch in str(s))


def asks(calc):
    if calc.action:
        return "opens a window"
    if calc.program == "catrina-engine" and not calc.fixed:
        return "structures or \\cli{.gbw} files, basis; then the Run QTAIM dialog"
    out = []
    for f in calc.fields:
        if f.kind in ("file", "files", "smiles") or f.required:
            if f.filter == K.STRUCTURES:
                out.append(tex(f.label) + " (structure, or file of another program, Chapter~\\ref{ch:otherprograms})")
                continue
            ext = f" ({tex(f.filter.split('(')[1].rstrip(')'))})" if f.filter and "(" in f.filter else ""
            out.append(tex(f.label) + ext)
    return "; ".join(out) or "nothing"


L = [r"\chapter{The Calculate hub: every calculation from one button}\label{ch:hub}",
     r"Everything CATRINA computes is one click away from the button \ui{Calculate} --- the first button of "
     r"the toolbar, the large button of the home page, the menu \ui{Calculate} and the shortcut \ui{Ctrl+K}. "
     r"The hub (Fig.~\ref{fig:hub}) shows one card per calculation, grouped by subject and coloured by "
     r"group; type in the search field (\ui{Ctrl+F}) to find one by name, method or program. The menu "
     r"\ui{Calculate} has the same calculations as submenus, so each one also opens directly from the menu bar.",
     r"\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/19_calculate_hub.png}"
     r"\caption{The Calculate hub: one card per calculation.}\label{fig:hub}\end{figure}",
     r"\paragraph{The form.} A card opens a form (Fig.~\ref{fig:hubform}) that asks for exactly what that "
     r"calculation needs. Fields marked with * are required; files are chosen with \ui{Browse\ldots}, which "
     r"shows only the accepted formats (for example \cli{.xyz}, \cli{.mol}, \cli{.sdf}, \cli{.pdb} for a "
     r"molecule, \cli{.cube} for a cube file, \cli{*\_scf.json} for results). Hover over any field for an "
     r"explanation. The line under the form tells what is still missing, or \emph{Ready to run}; \ui{Run} "
     r"(\ui{Ctrl+Enter}) is enabled only then. \ui{Use the example molecule} and \ui{Fill with the example} "
     r"load the worked example of Part~\ref{part:examples}, so every form can be tried at once.",
     r"\paragraph{What runs.} The field \ui{Command} shows the exact command that will run, and "
     r"\ui{Copy command} copies it for a terminal or a batch script. \ui{More options} adds any other option: "
     r"\ui{All options\ldots} lists every option of \cli{catrina-scf} with its explanation (double-click to add "
     r"it), and \ui{Run folder} sets where the run happens. Each run works in its own folder (by default "
     r"\cli{\textasciitilde/CATRINA\_runs/<calculation>-<date>-<time>}) into which the input files are "
     r"copied, so runs never overwrite each other and can be repeated. The output appears live in the lower "
     r"pane; when the run ends the files it produced are listed on the right: double-click a "
     r"\cli{*\_scf.json} to open it in Plot Studio, a QTAIM results folder to open it in the 3D viewer, and "
     r"any other file to open it with the program of the system. \ui{Esc} or \ui{All calculations} goes back "
     r"to the cards.",
     r"\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/20_calculate_form.png}"
     r"\caption{The form of a calculation (IQA of a Hartree--Fock density), filled with the worked example.}"
     r"\label{fig:hubform}\end{figure}",
     r"\paragraph{QTAIM calculations} (group \emph{Relativistic QTAIM}) ask for the structures or \cli{.gbw} "
     r"files and continue in the \ui{Run QTAIM} dialog (Chapter~\ref{ch:native}) with the right options "
     r"already set (other SCF states, post-HF densities, Laplacian and cube files); there every engine "
     r"option can be changed, and the runs join the queue of the progress window.",
     r"\section{All the calculations}",
     f"Table~\\ref{{tab:hub}} lists the {len(K.CALCS)} entries of the hub, the program that runs each one and "
     r"what its form asks for.",
     r"{\small\begin{longtable}{@{}p{0.27\linewidth}p{0.17\linewidth}p{0.50\linewidth}@{}}",
     r"\caption{The calculations of the hub (menu \ui{Calculate}).}\label{tab:hub}\\\toprule",
     r"Calculation & Program & The form asks for\\\midrule\endfirsthead",
     r"\toprule Calculation & Program & The form asks for\\\midrule\endhead"]
for key, title, desc, colour, calcs in K.by_category():
    L.append(r"\multicolumn{3}{@{}l}{\textbf{" + tex(title) + r"} --- \emph{" + tex(desc) + r"}}\\")
    for c in calcs:
        prog = r"\cli{" + tex(c.program) + "}" if c.program else "interface"
        L.append(f"{tex(c.title)} & {prog} & {asks(c)}\\\\")
    L.append(r"\addlinespace")
L += [r"\bottomrule\end{longtable}}"]

L += [r"\section{The calaveritas}\label{sec:calaveritas}",
      r"While CATRINA starts, the window shows one \emph{calaverita}, a decorated skull of the "
      r"Mexican Día de Muertos (Fig.~\ref{fig:splash}), in honour of one scientist: a different one at every "
      r"start, in a shuffled order that goes through the whole list before anybody appears twice (kept in "
      r"\cli{\textasciitilde/.config/catrina/splash.json}), next to the badge \emph{Hecho en México}. Each "
      r"calaverita is drawn from the CATRINA logo with a "
      f"different flavour ({len(FLAVORS)}: sugar, dark, milk and white chocolate, amaranth, tamarind with chile, "
      r"pepita, strawberry, marzipan, cajeta, coconut, mango with chile, hibiscus, horchata, lime, mint, "
      f"blackberry, café de olla), eye colour ({len(EYES)}), crown ({len(CROWNS)}: "
      + tex(", ".join(CROWNS)) +
      r"), forehead flower and icing (Fig.~\ref{fig:sheet}). As the names written on the sugar skulls, each "
      r"calaverita carries below it the name of a Mexican scientist with an important contribution to science, "
      r"with the field and the contribution or recognition. Click the window, or press a key, to go to the "
      r"program as soon as it is ready. \ui{Help \textrightarrow{} Calaveritas: Mexican scientists} shows "
      r"the whole parade at any time, with the searchable list of all the names; selecting a name dresses a new "
      r"calaverita for that person. The splash can be turned off with the environment variable "
      r"\cli{CATRINA\_NO\_SPLASH=1}.",
      r"\begin{figure}[h]\centering\includegraphics[width=0.55\linewidth]{figures/21_calaveritas_splash.png}"
      r"\caption{The start-up window.}\label{fig:splash}\end{figure}",
      r"\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/22_calaveritas_sheet.png}"
      r"\caption{One calaverita of each flavour.}\label{fig:sheet}\end{figure}",
      f"The list has {len(scientists())} names (Appendix~\\ref{{app:scientists}})."]
(ROOT / "docs" / "generated" / "calculations_part.tex").write_text("\n".join(L) + "\n")

S = scientists()
counts = {k: sum(s["source"] == k for s in S) for k in SOURCES}
A = [r"\chapter{The Mexican scientists of the calaveritas}\label{app:scientists}",
     f"The {len(S)} scientists honoured by the calaveritas of the start-up window "
     r"(Section~\ref{sec:calaveritas}), in alphabetical order, with their field and a contribution or "
     r"recognition (in Spanish, as shown by the program). The letter after each name tells how the entry was "
     r"obtained: \textbf{P} Premio Nacional de Ciencias (year and discipline from the published list of "
     r"winners; " + str(counts["P"]) + r" names), \textbf{E} emeritus researcher of the SNII or of the "
     r"institution (" + str(counts["E"]) + r"), \textbf{W} biography in Wikipedia (" + str(counts["W"]) +
     r"), \textbf{C} curated by the authors from general knowledge (" + str(counts["C"]) + r"); descriptions "
     r"of curated entries are kept at the level of the field. Several of them were born abroad and built "
     r"their scientific careers in Mexico. Corrections and additions are welcome.",
     r"\begingroup\footnotesize\setlength{\parindent}{0pt}\setlength{\parskip}{1pt}"]
for s in sorted(S, key=lambda s: s["name"]):
    A.append(r"\textbf{" + tex(s["name"]) + r"} \textsf{[" + s["source"] + r"]} --- " + tex(s["field"]) + "; "
             + tex(s["note"]) + r"\par")
A.append(r"\endgroup")
(ROOT / "docs" / "generated" / "scientists.tex").write_text("\n".join(A) + "\n")
print(len(K.CALCS), len(S))
