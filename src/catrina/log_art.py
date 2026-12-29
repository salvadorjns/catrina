"""The look of CATRINA's output files: banner, wordmark, section headers and boxes (80 columns).

Every .log of CATRINA (catrina-scf, the electronic-structure and QTAIM logs of the engine, cluster jobs) starts
with the same banner. Since December 2026 it is drawn by catrina.log_beauty from the art of Mesoamerica before
1521 (the xicalcoliuhqui stepped fret, a talud-tablero pyramid under the sun, block lettering) in UTF-8;
CATRINA_ASCII=1 gives the same layout in plain ASCII. The earlier Day-of-the-Dead banner (a Catrina with a crown
of marigolds) is kept below as CATRINA_ART for the ASCII-only legacy mode CATRINA_LOG_STYLE=legacy.
"""
from __future__ import annotations

W = 80

CATRINA_ART = r"""
                         .-.     .-.     .-.     .-.     .-.
                        ( @ )---( * )---( @ )---( * )---( @ )
                         '-'  _.-'-'~~~~~~~~~~~~~'-'-._  '-'
                           .-'                         '-.
                          /     .-~~~-.       .-~~~-.     \
                         |     /  .-.  \     /  .-.  \     |
                         |    |  ( @ )  |   |  ( @ )  |    |
                         |     \  '-'  /     \  '-'  /     |
                          \     '-...-'   _   '-...-'     /
                           \    ~  *     / \     *  ~    /
                            '.          '---'          .'
                              '.    |_|_|_|_|_|_|    .'
                                '-._|_|_|_|_|_|_|_.-'
                                    '-..______..-'
""".strip("\n")

WORDMARK = r"""
     ######     ###    ######## ########  #### ##    ##    ###
    ##    ##   ## ##      ##    ##     ##  ##  ###   ##   ## ##
    ##        ##   ##     ##    ##     ##  ##  ####  ##  ##   ##
    ##       ##     ##    ##    ########   ##  ## ## ## ##     ##
    ##       #########    ##    ##   ##    ##  ##  #### #########
    ##    ## ##     ##    ##    ##    ##   ##  ##   ### ##     ##
     ######  ##     ##    ##    ##     ## #### ##    ## ##     ##
""".strip("\n")

TAGLINE = "Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis"


def _frame(lines, char="#", width=78, indent=1):
    top = " " * indent + char * width
    out = [top, " " * indent + char + " " * (width - 2) + char]
    for t in lines:
        out.append(" " * indent + char + t.center(width - 2) + char)
    out += [" " * indent + char + " " * (width - 2) + char, top]
    return out


def _legacy():
    import os
    return os.environ.get("CATRINA_LOG_STYLE", "") == "legacy"


def banner(program, job, version, build, cites=None):
    """Lines of the banner at the top of every output file."""
    if not _legacy():
        from catrina import log_beauty
        return log_beauty.banner(program, job, version, build, cites)
    L = [CATRINA_ART, "", WORDMARK, ""]
    L += _frame(["Chemical Atoms via Topology:", "Relativistic Integration and Numerical Analysis", "",
                 f"Program version {version}   -   build {build}",
                 f"Module: {program}", f"({job})" if job else ""])
    L.append("")
    if cites:
        L.append(" Built on (please cite them too; the full list is at the end of this file):")
        for name, what in cites:
            L.append(f"   {name:<44s}: {what}")
        L.append("")
    return L


def section(title, char="="):
    """A major section: a double rule with the title centred between bars (like ORCA's headers)."""
    if not _legacy():
        from catrina import log_beauty
        return log_beauty.section(title.strip())
    t = f" {title.strip().upper()} "
    return ["", char * W, ("||" + t.center(W - 4) + "||"), char * W, ""]


def subsection(title):
    if not _legacy():
        from catrina import log_beauty
        return log_beauty.subsection(title) + [""]
    return ["", title, "-" * len(title), ""]


def box(lines, char="*"):
    if not _legacy():
        from catrina import log_beauty
        lines = list(lines)
        width = min(W - 2, max(len(x) for x in lines) + 8)
        return [""] + log_beauty.frame(lines, width=width, indent=max(1, (W - width) // 2), center=True) + [""]
    width = min(W - 6, max(len(x) for x in lines) + 10)
    pad = max(0, (W - width) // 2)
    out = ["", " " * pad + char * width]
    for x in lines:
        out.append(" " * pad + char + x.center(width - 2) + char)
    out += [" " * pad + char * width, ""]
    return out


def closing(status_ok=True, elapsed=""):
    """The last lines of a log: the outcome in a frame, like ORCA's '****ORCA TERMINATED NORMALLY****'."""
    if not _legacy():
        from catrina import log_beauty
        return log_beauty.closing(status_ok, elapsed)
    msg = "CATRINA TERMINATED NORMALLY" if status_ok else "CATRINA TERMINATED WITH ERRORS"
    L = ["", " " * 18 + "*" * 44, " " * 18 + "*" + msg.center(42) + "*", " " * 18 + "*" * 44]
    if elapsed:
        L.append(("TOTAL RUN TIME: " + elapsed).center(W))
    return L
