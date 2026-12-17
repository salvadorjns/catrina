"""How to cite CATRINA (and the programs it is built on).

Every citation shown or written by CATRINA (Help > How to cite, the home page, HOW_TO_CITE.txt in every
results folder, the end of every engine log) comes from this module.

Only the software release is cited. No journal article about CATRINA has been published yet: a reference
supplied earlier (J. Chem. Theory Comput. 21(24), 12508) belongs to a different article (Barrera et al.,
"The Grand Canonical General-Purpose Reactivity Indicator", DOI 10.1021/acs.jctc.5c00849) and was removed.
When the CATRINA article exists, add it as ARTICLE with its verified DOI. The author list is the one given by
the project and must be confirmed by the authors before a public release (CITATION.cff).
"""
from __future__ import annotations

SOFTWARE = {
    "key": "CATRINA2026",
    "authors": [("Rosas", "S."), ("Anderson", "J. S.")],
    "year": 2026,
    "title": "CATRINA: Chemical Atoms via Topology—Relativistic Integration and Numerical Analysis",
    "version": "1.0.0",
    "license": "BSD-3-Clause",
    "doi": "",            # software DOI (e.g. Zenodo) once the release is archived
    "url": "",
}
ARTICLE = None            # no verified article yet

# programs and methods CATRINA relies on (cite them too)
ALSO = [
    {"key": "Sun2020PySCF", "type": "article", "author": "Sun, Qiming and others",
     "title": "Recent developments in the {PySCF} program package", "journal": "J. Chem. Phys.",
     "volume": "153", "pages": "024109", "year": "2020", "doi": "10.1063/5.0006074",
     "apa": "Sun, Q., et al. (2020). Recent developments in the PySCF program package. The Journal of Chemical "
            "Physics, 153(2), 024109. https://doi.org/10.1063/5.0006074"},
    {"key": "Sun2015Libcint", "type": "article", "author": "Sun, Qiming",
     "title": "Libcint: An efficient general integral library for {G}aussian basis functions",
     "journal": "J. Comput. Chem.", "volume": "36", "pages": "1664--1671", "year": "2015", "doi": "10.1002/jcc.23981",
     "apa": "Sun, Q. (2015). Libcint: An efficient general integral library for Gaussian basis functions. Journal of "
            "Computational Chemistry, 36(22), 1664-1671. https://doi.org/10.1002/jcc.23981"},
    {"key": "Shiozaki2017zquatev", "type": "article", "author": "Shiozaki, Toru",
     "title": "An efficient solver for large structured eigenvalue problems in relativistic quantum chemistry",
     "journal": "Mol. Phys.", "volume": "115", "pages": "5--12", "year": "2017",
     "doi": "10.1080/00268976.2016.1158423",
     "apa": "Shiozaki, T. (2017). An efficient solver for large structured eigenvalue problems in relativistic "
            "quantum chemistry. Molecular Physics, 115(1-2), 5-12. https://doi.org/10.1080/00268976.2016.1158423"},
    {"key": "Sikkema2009MMF", "type": "article", "author": "Sikkema, Jetze and Visscher, Lucas and Saue, Trond and Ilia{\\v{s}}, Miroslav",
     "title": "The molecular mean-field approach for correlated relativistic calculations",
     "journal": "J. Chem. Phys.", "volume": "131", "pages": "124116", "year": "2009", "doi": "10.1063/1.3239505",
     "apa": "Sikkema, J., Visscher, L., Saue, T., & Iliaš, M. (2009). The molecular mean-field approach for "
            "correlated relativistic calculations. The Journal of Chemical Physics, 131(12), 124116. "
            "https://doi.org/10.1063/1.3239505"},
    {"key": "Bader1990AIM", "type": "book", "author": "Bader, Richard F. W.",
     "title": "Atoms in Molecules: A Quantum Theory", "publisher": "Oxford University Press", "address": "Oxford",
     "year": "1990",
     "apa": "Bader, R. F. W. (1990). Atoms in molecules: A quantum theory. Oxford University Press."},
    {"key": "Lehtola2018Libxc", "type": "article", "author": "Lehtola, Susi and Steigemann, Conrad and Oliveira, Micael J. T. and Marques, Miguel A. L.",
     "title": "Recent developments in {L}ibxc---A comprehensive library of functionals for density functional theory",
     "journal": "SoftwareX", "volume": "7", "pages": "1--5", "year": "2018", "doi": "10.1016/j.softx.2017.11.002",
     "apa": "Lehtola, S., Steigemann, C., Oliveira, M. J. T., & Marques, M. A. L. (2018). Recent developments in "
            "Libxc—A comprehensive library of functionals for density functional theory. SoftwareX, 7, 1-5. "
            "https://doi.org/10.1016/j.softx.2017.11.002"},
    # ORCA: only when its optional route was used (ORCA input files)
    {"key": "Neese2022ORCA", "type": "article", "author": "Neese, Frank",
     "title": "Software update: The {ORCA} program system---Version 5.0", "journal": "WIREs Comput. Mol. Sci.",
     "volume": "12", "pages": "e1606", "year": "2022", "doi": "10.1002/wcms.1606",
     "apa": "Neese, F. (2022). Software update: The ORCA program system—Version 5.0. WIREs Computational Molecular "
            "Science, 12(5), e1606. https://doi.org/10.1002/wcms.1606"},
]


def _apa_authors(auth):
    names = [f"{last}, {ini}" for last, ini in auth]
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + ", & " + names[-1]


def apa() -> str:
    p = SOFTWARE
    s = f"{_apa_authors(p['authors'])} ({p['year']}). {p['title']} (Version {p['version']}) [Computer software]."
    if p.get("doi"):
        s += f" https://doi.org/{p['doi']}"
    elif p.get("url"):
        s += f" {p['url']}"
    return s


def apa_html() -> str:
    """APA reference of the software with the title in italics (pastes formatted into Word)."""
    p = SOFTWARE
    s = f"{_apa_authors(p['authors'])} ({p['year']}). <i>{p['title']}</i> (Version {p['version']}) [Computer software]."
    if p.get("doi"):
        s += f" https://doi.org/{p['doi']}"
    return s


def bibtex(include_also: bool = False) -> str:
    p = SOFTWARE
    authors = " and ".join(f"{last}, {ini}" for last, ini in p["authors"])
    title = p["title"].replace("CATRINA", "{CATRINA}").replace("—", "---")
    lines = [f"@software{{{p['key']},", f"  author  = {{{authors}}},", f"  title   = {{{title}}},",
             f"  version = {{{p['version']}}},", f"  year    = {{{p['year']}}},", f"  license = {{{p['license']}}},"]
    if p.get("doi"):
        lines.append(f"  doi     = {{{p['doi']}}},")
    lines.append("}")
    out = "\n".join(lines)
    if include_also:
        for e in ALSO:
            fields = [f"  {k:7s} = {{{e[k]}}}," for k in ("author", "title", "journal", "publisher", "address",
                                                          "volume", "pages", "year", "doi") if e.get(k)]
            out += f"\n\n@{e['type']}{{{e['key']},\n" + "\n".join(fields) + "\n}"
    return out


def apa_also() -> list[str]:
    return [e["apa"] for e in ALSO]


def text_file() -> str:
    """Contents of HOW_TO_CITE.txt."""
    return ("If you publish results obtained with CATRINA, please cite the software release:\n\n  " + apa() + "\n\nBibTeX:\n\n" +
            bibtex() + "\n\nCATRINA is built on the following programs and methods; please cite them as well (ORCA only if ORCA "
            "files were used):\n\n" +
            "\n".join("  " + a for a in apa_also()) + "\n\nBibTeX of all of them:\n\n" + bibtex(True) + "\n")
