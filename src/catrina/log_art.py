"""The look of CATRINA's output files: banner, wordmark, section headers and boxes (plain ASCII, 80 columns).

Every .log of CATRINA (catrina-scf, the electronic-structure and QTAIM logs of the engine, cluster jobs) starts
with the same banner: a Catrina, the sugar-skull lady of the Day of the Dead with her crown of marigolds, the
CATRINA wordmark, and a framed block with the program, version, build and module, in the tradition of the
headers of Gaussian and ORCA.  The art is CATRINA's own.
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


def banner(program, job, version, build, cites=None):
    """Lines of the banner at the top of every output file."""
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
    t = f" {title.strip().upper()} "
    return ["", char * W, ("||" + t.center(W - 4) + "||"), char * W, ""]


def subsection(title):
    return ["", title, "-" * len(title), ""]


def box(lines, char="*"):
    width = min(W - 6, max(len(x) for x in lines) + 10)
    pad = max(0, (W - width) // 2)
    out = ["", " " * pad + char * width]
    for x in lines:
        out.append(" " * pad + char + x.center(width - 2) + char)
    out += [" " * pad + char * width, ""]
    return out


def closing(status_ok=True, elapsed=""):
    """The last lines of a log: the outcome in a frame, like ORCA's '****ORCA TERMINATED NORMALLY****'."""
    msg = "CATRINA TERMINATED NORMALLY" if status_ok else "CATRINA TERMINATED WITH ERRORS"
    L = ["", " " * 18 + "*" * 44, " " * 18 + "*" + msg.center(42) + "*", " " * 18 + "*" * 44]
    if elapsed:
        L.append(("TOTAL RUN TIME: " + elapsed).center(W))
    return L
