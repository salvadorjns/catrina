"""catrina-job: run a CATRINA input file - short, ORCA/Gaussian style, one or many chained steps.

    catrina-job h2.cin                 # or:  catrina h2.cin
    catrina-job h2.cin --check         # read and check only: shows the commands each step will run
    catrina-submit --cluster nibi --account def-me -- catrina-job h2.cin      # on a cluster (cores/RAM from %pal)

An input file::

    # H2: optimize with PBE0, then MP2 natural orbitals and QTAIM at the optimized geometry
    ! PBE0 cc-pVDZ Opt Freq
    %pal nprocs 4 end
    %maxcore 2000                       # MB per core, like ORCA
    * xyz 0 1
      H  0.0  0.0  0.00
      H  0.0  0.0  0.74
    *

    $new_job                            # (or --Link1--) next step: geometry and orbitals of the previous one
    ! HF MP2 NatOrbs QTAIM cc-pVTZ
    * read

Three spellings of the same card, which give the same commands (``catrina-job x --check``):

* ORCA style, the ``!`` line above;
* CATRINA keywords, the catrina-scf options themselves, one per line in ``%options`` (``conv 1e-9``,
  ``charges lowdin``; the option names of ``catrina-scf --help`` without the dashes, or with them);
* YAML or JSON (``.yaml``, ``.yml``, ``.json``; ``catrina-job x.cin --convert yaml`` writes it)::

    pal: 2
    maxcore: 1000
    steps:
      - keywords: PBE0 cc-pVDZ Opt Freq TightSCF
        options: {charges: lowdin}
        geometry: {charge: 0, multiplicity: 1, xyz: ["H 0 0 0", "H 0 0 0.74"]}
      - keywords: [HF, MP2, NatOrbs, QTAIM, cc-pVTZ]
        blocks: {qtaim: {integration: promega1}}
        geometry: read

Lines: ``!`` keywords (any order, any case), ``%block ... end`` (or one line: ``%maxcore 2000``,
``%moinp "x.cchk"``), geometry ``* xyz C M`` ... ``*``, ``* xyzfile C M file`` (any structure or file of another
program), ``* smiles C M CCO``, ``* read [C M]`` (previous step). ``#`` starts a comment. Every step writes a
checkpoint ``<name>_stepN_<method>.cchk`` (restart file) and the job writes ``<name>.out``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

BOHR = 0.529177210903


class InputError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ keywords
METHOD_KEYS = {"hf": "hf", "rhf": "rhf", "uhf": "uhf", "ghf": "ghf", "rks": "rks", "uks": "uks", "gks": "gks",
               "dhf": "dhf", "dks": "dks", "dft": "ks", "ks": "ks"}
HAMILTONIAN_KEYS = {"nr": "nr", "nonrel": "nr", "sfx2c": "sfx2c1e", "sfx2c1e": "sfx2c1e", "x2c": "x2c1e",
                    "x2c1e": "x2c1e", "x2c-snso": "x2c1e-snso", "x2c1e-snso": "x2c1e-snso", "dkh": "dkh2",
                    "dkh2": "dkh2", "dkh1": "dkh1", "dkh3": "dkh3", "dkh4": "dkh4", "dkh5": "dkh5", "zora": "zora", "zora-so": "zora-so", "dc": "dc",
                    "dirac-coulomb": "dc", "4c": "dc", "dcg": "dc", "dcb": "dc", "dirac-coulomb-gaunt": "dc",
                    "dirac-coulomb-breit": "dc"}
ERI_KEYS = {"ri": "df", "rijk": "df", "rijcosx": "df", "df": "df", "cd": "cd", "cholesky": "cd", "nori": "exact",
            "exact": "exact"}
SCF_CONV = {"loosescf": 1e-6, "sloppyscf": 1e-5, "normalscf": 1e-8, "strongscf": 1e-9, "tightscf": 1e-10,
            "verytightscf": 1e-11, "extremescf": 1e-12}
FLAGS = {"recoil": "--recoil", "nuclearrecoil": "--recoil", "massshift": "--recoil", "qed": "--qed",
         "wk": "--wichmann-kroll", "wichmannkroll": "--wichmann-kroll",
         "vp": "--uehling", "vacuumpolarization": "--uehling", "opt": "--optimize", "freq": "--frequencies", "numfreq": "--frequencies", "raman": "--raman",
         "nmr": "--nmr", "polar": "--polarizability", "polarizability": "--polarizability", "efg": "--efg",
         "gtensor": "--gtensor", "epr": "--gtensor", "ibo": "--ibo", "fukui": "--fukui", "elf": "--elf-basins",
         "pauli": "--pauli", "tda": "--tda", "uehling": "--uehling", "pointnucleus": "--point-nucleus",
         "point-nucleus": "--point-nucleus", "freezethaw": "--freeze-thaw",
         "currentdensity": "--current-density", "gimic": "--current-density", "bondanalysis": "--bond-analysis",
         "aimproperties": "--aim-properties", "aimall": "--aim-all", "aimehrenfest": "--aim-ehrenfest",
         "aimfeynman": "--aim-feynman", "aimias": "--aim-ias", "aimids": "--aim-ids",
         "magnetizability": "--magnetizability", "chi": "--magnetizability", "wfx": "--wfx", "aim-wfx": "--wfx",
         "wfn": "--wfx", "noscf": "--no-scf", "no-scf": "--no-scf"}
FLAG_VALUES = {"selfenergy": ("--self-energy", "fg"), "fgse": ("--self-energy", "fg"), "pzse": ("--self-energy", "pz"),
               "fermi": ("--nucleus", "fermi"), "gaunt": ("--interaction", "gaunt"),
               "breit": ("--interaction", "breit"), "iqa": ("--iqa", "qtaim"), "sp": None, "energy": None,
               "moread": None, "noautostart": None, "natorbs": None, "naturalorbitals": None, "uno": None,
               "qtaim": None, "aim": None, "bohrs": None, "angs": None, "largeprint": None, "miniprint": None, "smallprint": None, "normalprint": None,
               "printbasis": None, "keepdens": None, "nopop": None}
CORRELATED = {"mp2": "mp2", "ri-mp2": "mp2", "scs-mp2": "scs-mp2", "sos-mp2": "sos-mp2", "mp2.5": "mp2.5",
              "mp3": "mp3", "mp4(dq)": "mp4(dq)", "mp4(sdq)": "mp4(sdq)", "mp4": "mp4", "mp4(sdtq)": "mp4",
              "cisd": "cisd", "cisd+q": "cisd+q", "qcisd": "qcisd", "qcisd(t)": "qcisd(t)", "lccd": "lccd",
              "lccsd": "lccsd", "cepa(0)": "lccsd", "cepa/0": "lccsd", "cepa(1)": "cepa(1)", "cepa/1": "cepa(1)",
              "cepa(3)": "cepa(3)", "cepa/3": "cepa(3)", "acpf": "acpf", "aqcc": "aqcc", "ccd": "ccd",
              "ccsd": "ccsd", "ccsd(t)": "ccsd(t)", "bccd": "bccd", "bd": "bccd", "bccd(t)": "bccd(t)",
              "bd(t)": "bccd(t)", "ccsdt": "ccsdt", "ccsdt(q)": "ccsdt(q)", "ccsdtq": "ccsdtq", "fci": "fci",
              "hci": "hci", "shci": "hci"}
CAS_RE = re.compile(r"^(casci|casscf|nevpt2|sc-nevpt2|caspt2|mrcisd|mrci|dmrg)\((\d+),(\d+)\)$")
QED_FLAGS = {"qed": "--qed", "selfenergy": "--self-energy", "fgse": "--self-energy", "pzse": "--self-energy",
             "wk": "--wichmann-kroll", "wichmannkroll": "--wichmann-kroll", "vp": "--uehling", "uehling": "--uehling", "vacuumpolarization": "--uehling",
             "recoil": "--recoil", "nuclearrecoil": "--recoil", "massshift": "--recoil"}
GRID_RE = re.compile(r"^(?:def)?grid(\d)$")
SOLV_RE = re.compile(r"^(cpcm|cosmo|pcm|iefpcm|ief-pcm|ssvpe)\((.+)\)$")
SOLV_MODEL = {"cpcm": "C-PCM", "cosmo": "COSMO", "pcm": "IEF-PCM", "iefpcm": "IEF-PCM", "ief-pcm": "IEF-PCM",
              "ssvpe": "SS(V)PE"}
TD_RE = re.compile(r"^(td|tddft|cis|tda)\((?:nroots=)?(\d+)\)$")
KNOWN_BLOCKS = ("benchmark", "orca", "gaussian", "corr", "mdci", "casscf", "nucleus", "rel", "pal", "maxcore", "resources", "cluster", "basis", "scf", "method", "tddft", "freq", "eprnmr", "epr",
                "elprop", "cpcm", "solvation", "fde", "embedding", "pointcharges", "aromaticity", "iqa", "md", "qtaim", "current", "bond", "nics",
                "options", "moinp", "output", "geom", "natorbs")


def _is_functional(tok):
    t = tok.lower()
    if t in METHOD_KEYS or t in HAMILTONIAN_KEYS or t in FLAGS or t in CORRELATED:
        return False
    from catrina.correlation import DOUBLE_HYBRIDS
    if t in DOUBLE_HYBRIDS:                       # double hybrids: catrina-scf expands them (SCF part + PT2)
        return True
    try:
        from pyscf.dft import libxc
        libxc.parse_xc(t)
        return True
    except Exception:
        return False


def _is_basis(tok):
    try:
        import basis_set_exchange as bse
        name = tok.split(":")[0]
        for pre in ("unc-", "decontracted-"):              # decontracted basis: unc-def2-SVP (as cc-pVDZ:unc)
            if name.lower().startswith(pre):
                name = name[len(pre):]
        key = bse.misc.transform_basis_name(name)
        return key in _bse_names()
    except Exception:
        return False


_BSE = None


def _bse_names():
    global _BSE
    if _BSE is None:
        import basis_set_exchange as bse
        _BSE = set(bse.get_metadata())
    return _BSE


# ------------------------------------------------------------------------------------------------ data
@dataclass
class Step:
    number: int
    keywords: list = field(default_factory=list)
    blocks: dict = field(default_factory=dict)          # name -> list of (key, value-text) or raw lines
    geometry: dict | None = None                        # kind, charge, mult, atoms/file/smiles
    line: int = 0

    # resolved
    method: str = ""
    xc: str | None = None
    basis: str = ""
    scf_args: list = field(default_factory=list)
    engine_args: list | None = None
    natorbs: str = ""


def _strip(line):
    out, q = [], None
    for ch in line:
        if q:
            out.append(ch)
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out).rstrip()


def _unq(s):
    s = s.strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'" else s


def parse(text, origin="input"):
    """Text of an input file -> list of Step (keywords, blocks and geometry, not yet resolved)."""
    raw = text.splitlines()
    steps, cur = [], Step(1)
    i = 0

    def err(n, msg):
        raise InputError(f"{origin}, line {n}: {msg}")

    while i < len(raw):
        n = i + 1
        s = _strip(raw[i]).strip()
        i += 1
        if not s:
            continue
        low = s.lower()
        if low in ("$new_job", "--link1--", "$new_step", "$step", "%compound step", "new_job"):
            steps.append(cur)
            cur = Step(len(steps) + 1, line=n)
            continue
        if s.startswith("!"):
            cur.keywords += [(t, n) for t in s[1:].split()]
            continue
        if s.startswith("%"):
            parts = s[1:].split(None, 1)
            name = parts[0].lower()
            rest = parts[1] if len(parts) > 1 else ""
            if name not in KNOWN_BLOCKS:
                close = difflib.get_close_matches(name, KNOWN_BLOCKS, 1)
                err(n, f"unknown block %{name}" + (f" (did you mean %{close[0]}?)" if close else
                                                    f"; blocks: {', '.join('%' + b for b in KNOWN_BLOCKS)}"))
            body = []
            if name in ("maxcore", "moinp", "pointcharges") and rest and not rest.lower().endswith(" end"):
                body = [rest]                      # one-line blocks
            else:
                if rest:
                    if rest.lower().endswith(" end") or rest.lower() == "end":
                        r = rest[:-3].strip()
                        if r:
                            body.append(r)
                        cur.blocks.setdefault(name, []).extend(body)
                        continue
                    body.append(rest)
                depth = 0
                raw_block = name in ("orca", "gaussian")
                while True:
                    if i >= len(raw):
                        err(n, f"%{name} is not closed with 'end'")
                    t = _strip(raw[i]).strip()
                    rl = raw[i].strip()
                    i += 1
                    # Gaussian's route line starts with '#': it is kept (not a comment) when it reads like one,
                    # '# HF/6-31G* Opt', '#p B3LYP/def2SVP', '#n ...', '#t ...' (a comment there: '## ...')
                    if name == "gaussian" and rl.startswith("#") and not rl.startswith("##") and \
                            re.match(r"#[pnt]?\s+\S", rl, re.I) and ("/" in rl or re.match(r"#[pnt]\s", rl, re.I)):
                        t = rl
                    if not t:
                        continue
                    tl = t.lower()
                    if tl.startswith("newgto"):
                        depth += 1
                    if raw_block and tl.startswith("%") and not tl.endswith(" end") and \
                            tl.split()[0] not in ("%maxcore", "%moinp", "%base", "%pointcharges", "%nprocshared",
                                                  "%mem", "%chk", "%oldchk", "%nproc") and "=" not in tl.split()[0]:
                        depth += 1
                    if tl == "end":
                        if depth:
                            depth -= 1
                            body.append(t)
                            continue
                        break
                    body.append(t)
            cur.blocks.setdefault(name, []).extend(body)
            continue
        if s.startswith("*"):
            t = s[1:].split()
            if not t:
                err(n, "geometry line '*' without a type (xyz, xyzfile, smiles, read)")
            kind = t[0].lower()
            if kind == "xyz":
                if len(t) < 3:
                    err(n, "'* xyz' needs the charge and the multiplicity: * xyz 0 1")
                atoms = []
                while True:
                    if i >= len(raw):
                        err(n, "the '* xyz' block is not closed with '*'")
                    a = _strip(raw[i]).strip()
                    i += 1
                    if not a:
                        continue
                    if a == "*":
                        break
                    at = a.split()
                    if len(at) < 4:
                        err(i, f"atom line needs a symbol and x y z: '{a}'")
                    try:
                        atoms.append((at[0], *(float(x) for x in at[1:4])))
                    except ValueError:
                        err(i, f"coordinates are not numbers: '{a}'")
                cur.geometry = {"kind": "xyz", "charge": int(t[1]), "mult": int(t[2]), "atoms": atoms, "line": n}
            elif kind in ("xyzfile", "file", "gzmtfile"):
                if len(t) < 4:
                    err(n, "'* xyzfile' needs charge, multiplicity and the file: * xyzfile 0 1 h2.xyz")
                cur.geometry = {"kind": "file", "charge": int(t[1]), "mult": int(t[2]), "file": " ".join(t[3:]),
                                "line": n}
            elif kind == "smiles":
                if len(t) < 4:
                    err(n, "'* smiles' needs charge, multiplicity and the SMILES: * smiles 0 1 CCO")
                cur.geometry = {"kind": "smiles", "charge": int(t[1]), "mult": int(t[2]), "smiles": t[3], "line": n}
            elif kind in ("read", "previous"):
                g = {"kind": "read", "line": n}
                if len(t) >= 3:
                    g.update(charge=int(t[1]), mult=int(t[2]))
                cur.geometry = g
            else:
                err(n, f"unknown geometry type '* {kind}' (xyz, xyzfile, smiles, read)")
            continue
        err(n, f"cannot read this line: '{s}' (keywords start with '!', blocks with '%', geometry with '*')")
    steps.append(cur)
    steps = [st for st in steps if st.keywords or st.blocks or st.geometry]
    for k, st in enumerate(steps, 1):
        st.number = k
    if not steps:
        raise InputError(f"{origin}: no keywords, blocks or geometry")
    return steps


# ------------------------------------------------------------------------------------- writing aids
COMMON_FUNCTIONALS = ("PBE", "PBE0", "B3LYP", "BLYP", "BP86", "TPSS", "TPSSh", "SCAN", "r2SCAN", "M06", "M06-2X",
                      "CAM-B3LYP", "wB97X", "wB97X-D", "LC-wPBE", "B2PLYP", "PWPB95", "HSE06")
COMMON_BASES = ("STO-3G", "6-31G*", "6-311G**", "def2-SVP", "def2-TZVP", "def2-QZVP", "cc-pVDZ", "cc-pVTZ",
                "cc-pVQZ", "aug-cc-pVDZ", "aug-cc-pVTZ", "cc-pVTZ-DK", "x2c-SVPall", "x2c-TZVPall", "dyall-v2z",
                "dyall-v3z", "ANO-RCC")
# what the keys of the common blocks mean (shown by the completer and the tooltips of the card editor)
BLOCK_KEYS = {
    "pal": ("nprocs",),
    "scf": ("maxiter", "conv", "hamiltonian", "guess", "interaction", "nucleus", "eri", "cdtau", "grid"),
    "tddft": ("nroots", "tda", "triplets", "fwhm"),
    "freq": ("isotopes", "raman", "temperature", "pressure", "symmetrynumber"),
    "corr": ("method", "cas", "nel", "norb", "frozencore", "nroots", "bonddim", "natorbs", "casguess", "hcieps1"),
    "qtaim": ("quality", "integration", "correlated", "cas", "roots", "frozen", "interaction", "cubes", "plane",
              "planes", "planegrid", "spacing", "stopafter", "states", "laplacian"),
    "cluster": ("cluster", "account", "queue", "partition", "time", "email", "name", "cores", "memory"),
    "resources": ("cores", "memory"),
    "cpcm": ("model", "solvent", "epsilon"),
    "fde": ("environment", "charge", "kinetic", "xc", "freezethaw"),
}


def completion_words():
    """Every word the card understands, by kind: keywords of the '!' line, blocks, catrina-scf options."""
    kw = set()
    for d in (METHOD_KEYS, HAMILTONIAN_KEYS, ERI_KEYS, SCF_CONV, FLAGS, FLAG_VALUES, CORRELATED, QED_FLAGS):
        kw.update(d)
    pretty = {k: k.upper() if len(k) <= 4 or k in CORRELATED else k for k in kw}
    for k, v in {"tightscf": "TightSCF", "verytightscf": "VeryTightSCF", "loosescf": "LooseSCF",
                 "natorbs": "NatOrbs", "frozencore": "FrozenCore", "opt": "Opt", "freq": "Freq",
                 "qtaim": "QTAIM", "raman": "Raman", "fukui": "Fukui", "recoil": "Recoil", "gaunt": "Gaunt",
                 "breit": "Breit", "fermi": "Fermi", "decontract": "Decontract", "rijcosx": "RIJCOSX"}.items():
        pretty[k] = v
    words = sorted(set(pretty.values()) | set(COMMON_FUNCTIONALS) | set(COMMON_BASES)
                   | {"CASSCF(2,2)", "NEVPT2(2,2)", "MRCISD(2,2)", "TD(10)", "CPCM(water)", "DefGrid3"},
                   key=str.lower)
    try:
        from catrina import scf_cli
        opts = sorted({o for a in scf_cli.build_parser()._actions for o in a.option_strings
                       if o.startswith("--") and o != "--help"})
    except Exception:
        opts = []
    return {"keywords": words, "blocks": ["%" + b for b in KNOWN_BLOCKS], "options": opts,
            "geometry": ["* xyz 0 1", "* xyzfile 0 1 ", "* smiles 0 1 ", "* read"], "steps": ["$new_job"]}


def suggestions(text, line_no, prefix=""):
    """Words to offer at ``line_no`` (0-based) of a .cin card that start with ``prefix`` (case-insensitive):
    '!' line -> keywords; '%' at the start -> blocks; inside %options -> catrina-scf options; inside another
    block -> its keys; '*' -> geometry lines."""
    W = completion_words()
    lines = text.splitlines()
    cur = lines[line_no] if 0 <= line_no < len(lines) else ""
    s = cur.lstrip()
    block = None
    for l in lines[:line_no]:
        t = _strip(l).strip()
        tl = t.lower()
        if tl.startswith("%") and not tl.endswith(" end") and t[1:].split()[:1] and \
                t[1:].split()[0].lower() not in ("maxcore", "moinp", "pointcharges"):
            block = t[1:].split()[0].lower()
        elif tl == "end":
            block = None
    if s.startswith("!"):
        pool = W["keywords"]
    elif s.startswith("%") or (not s and block is None and prefix.startswith("%")):
        pool = W["blocks"]
    elif s.startswith("*"):
        pool = W["geometry"]
    elif block == "options":
        pool = W["options"]
    elif block is not None:
        pool = list(BLOCK_KEYS.get(block, ())) + ["end"]
    else:
        pool = W["keywords"] + W["blocks"] + W["steps"]
    p = prefix.lower()
    return [w for w in pool if w.lower().startswith(p)]


# ------------------------------------------------------------------------------------- structured cards
STRUCTURED_SUFFIXES = (".yaml", ".yml", ".json")


def _scalar(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(_scalar(x) for x in v)
    s_ = str(v)
    return shlex.quote(s_) if (not s_ or any(c.isspace() for c in s_) or "#" in s_) else s_


def _option_lines(opts, origin, n):
    if isinstance(opts, str):
        return [opts]
    if isinstance(opts, (list, tuple)):
        return [str(x) for x in opts]
    if not isinstance(opts, dict):
        raise InputError(f"{origin}, step {n}: 'options' must be a mapping (option: value), a list or a string")
    out = []
    for k, v in opts.items():
        key = str(k) if str(k).startswith("-") else "--" + str(k).replace("_", "-")
        if v is True or v is None:
            out.append(key)
        elif v is False:
            continue
        else:
            out.append(f"{key} {_scalar(v)}")
    return out


def structured_to_text(data, origin="input"):
    """A YAML/JSON card (a mapping with 'steps', or one step) -> the text of the equivalent .cin card. Every
    key maps onto one line of the card, so both spellings are read by the same parser and resolver."""
    if isinstance(data, list):
        data = {"steps": data}
    if not isinstance(data, dict):
        raise InputError(f"{origin}: a YAML/JSON card is a mapping with 'steps' (or the keys of one step)")
    known_top = {"steps", "title", "pal", "nprocs", "cores", "maxcore", "memory_per_core_mb"}
    steps = data.get("steps")
    if steps is None:
        steps = [{k: v for k, v in data.items() if k not in known_top}]
    known_step = {"keywords", "options", "blocks", "geometry", "orca", "gaussian"}
    L = []
    if data.get("title"):
        L.append(f"# {data['title']}")
    for k, st in enumerate(steps, 1):
        if not isinstance(st, dict):
            raise InputError(f"{origin}: step {k} is not a mapping")
        bad = set(st) - known_step
        if bad:
            close = difflib.get_close_matches(sorted(bad)[0], sorted(known_step), 1)
            raise InputError(f"{origin}, step {k}: unknown key '{sorted(bad)[0]}'"
                             + (f" (did you mean '{close[0]}'?)" if close else
                                f"; keys: {', '.join(sorted(known_step))}"))
        if k > 1:
            L.append("$new_job")
        elif any(data.get(x) for x in ("pal", "nprocs", "cores")):
            L.append(f"%pal nprocs {int(data.get('pal') or data.get('nprocs') or data.get('cores'))} end")
        if k == 1 and (data.get("maxcore") or data.get("memory_per_core_mb")):
            L.append(f"%maxcore {int(data.get('maxcore') or data.get('memory_per_core_mb'))}")
        kw = st.get("keywords", "")
        kw = " ".join(str(x) for x in kw) if isinstance(kw, (list, tuple)) else str(kw)
        if kw.strip():
            L.append("! " + kw.strip().lstrip("!").strip())
        for name, body in (st.get("blocks") or {}).items():
            name = str(name).lower().lstrip("%")
            if name not in KNOWN_BLOCKS:
                close = difflib.get_close_matches(name, KNOWN_BLOCKS, 1)
                raise InputError(f"{origin}, step {k}: unknown block '{name}'"
                                 + (f" (did you mean '{close[0]}'?)" if close else ""))
            L.append(f"%{name}")
            if isinstance(body, dict):
                L += [f"  {kk} {_scalar(vv)}" for kk, vv in body.items()]
            elif isinstance(body, (list, tuple)):
                L += [f"  {x}" for x in body]
            elif body not in (None, ""):
                L += [f"  {x}" for x in str(body).splitlines()]
            L.append("end")
        if st.get("options"):
            L.append("%options")
            L += [f"  {x}" for x in _option_lines(st["options"], origin, k)]
            L.append("end")
        for raw in ("orca", "gaussian"):
            if st.get(raw):
                L += [f"%{raw}"] + [f"  {x}" for x in str(st[raw]).splitlines()] + ["end"]
        g = st.get("geometry")
        if g is None:
            continue
        if isinstance(g, str):
            if g.strip().lower() in ("read", "previous"):
                L.append("* read")
                continue
            g = {"file": g}
        q, m = int(g.get("charge", 0)), int(g.get("multiplicity", g.get("mult", 1)))
        if g.get("read"):
            L.append(f"* read {q} {m}" if ("charge" in g or "multiplicity" in g) else "* read")
        elif g.get("smiles"):
            L.append(f"* smiles {q} {m} {g['smiles']}")
        elif g.get("file"):
            L.append(f"* xyzfile {q} {m} {g['file']}")
        elif g.get("xyz") or g.get("atoms"):
            atoms = g.get("xyz") or g.get("atoms")
            if isinstance(atoms, str):
                atoms = [a for a in atoms.splitlines() if a.strip()]
            L.append(f"* xyz {q} {m}")
            for a in atoms:
                L.append("  " + (" ".join(str(x) for x in a) if isinstance(a, (list, tuple)) else str(a)))
            L.append("*")
        else:
            raise InputError(f"{origin}, step {k}: geometry needs xyz/atoms, file, smiles or read")
    return "\n".join(L) + "\n"


def load_structured(text, origin="input"):
    t = text.lstrip()
    if t.startswith("{") or t.startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputError(f"{origin}: JSON error at line {exc.lineno}: {exc.msg}")
    else:
        import yaml
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise InputError(f"{origin}: YAML error: {exc}")
    return structured_to_text(data, origin)


def card_text(path):
    """Text of a card in the .cin syntax, whatever the spelling of the file."""
    p = Path(path)
    text = p.read_text(errors="replace")
    if p.suffix.lower() in STRUCTURED_SUFFIXES:
        return load_structured(text, p.name)
    return text


def steps_to_structured(steps, res=None):
    """The parsed steps of a .cin card -> the equivalent YAML/JSON card (for --convert)."""
    out = {}
    if res and res.get("cores"):
        out["pal"] = int(res["cores"])
    if res and res.get("maxcore_mb"):
        out["maxcore"] = int(res["maxcore_mb"])
    S = []
    for st in steps:
        d = {}
        if st.keywords:
            d["keywords"] = " ".join(t for t, _ in st.keywords)
        blocks = {k: v for k, v in st.blocks.items() if k not in ("pal", "maxcore", "options")}
        if blocks:
            d["blocks"] = {k: list(v) for k, v in blocks.items()}
        if st.blocks.get("options"):
            d["options"] = list(st.blocks["options"])
        g = st.geometry
        if g:
            if g["kind"] == "read":
                d["geometry"] = "read" if "charge" not in g else {"read": True, "charge": g["charge"],
                                                                  "multiplicity": g["mult"]}
            elif g["kind"] == "xyz":
                d["geometry"] = {"charge": g["charge"], "multiplicity": g["mult"],
                                 "xyz": [f"{a[0]} {a[1]:.8f} {a[2]:.8f} {a[3]:.8f}" for a in g["atoms"]]}
            elif g["kind"] == "file":
                d["geometry"] = {"charge": g["charge"], "multiplicity": g["mult"], "file": g["file"]}
            elif g["kind"] == "smiles":
                d["geometry"] = {"charge": g["charge"], "multiplicity": g["mult"], "smiles": g["smiles"]}
        S.append(d)
    out["steps"] = S
    return out


def _kv(lines):
    """'key value' lines of a block -> list of (key, value)."""
    out = []
    for l in lines:
        t = shlex.split(l) if l.count('"') % 2 == 0 and l.count("'") % 2 == 0 else l.split()
        if len(t) > 2 and len(t) % 2 == 0:                  # one-line form: %tddft nroots 3 tda true end
            out += [(t[k].lower(), t[k + 1]) for k in range(0, len(t), 2)]
            continue
        p = l.split(None, 1)
        out.append((p[0].lower(), _unq(p[1]) if len(p) > 1 else ""))
    return out


def _truthy(v):
    return str(v).strip().lower() in ("", "true", "yes", "on", "1")


ENGINE_ALIASES = {"integration": "--qtaim-integration", "correlated": "--post-hf", "posthf": "--post-hf",
                  "post-hf": "--post-hf", "cas": "--post-hf-cas", "roots": "--post-hf-roots", "frozen": "--post-hf-frozen",
                  "interaction": "--dhf-interaction", "cubes": "--cube-properties", "plane": "--laplacian-plane",
                  "planes": "--qtaim-plane", "planegrid": "--qtaim-plane-grid",
                  "spacing": "--cube-spacing", "stopafter": "--stop-after",
                  "states": "--scf-states", "laplacian": "--laplacian-cps-atoms"}


BENCHMARK_KEYS = {"dimer": "--dimer", "distances": "--distances", "hamiltonians": "--hamiltonians",
                  "methods": "--methods", "basis": "--basis", "contraction": "--contraction", "cas": "--cas",
                  "frozencore": "--frozen-core", "frozen": "--frozen-core", "reference": "--reference",
                  "nucleus": "--nucleus", "asymptote": "--asymptote", "dynamic": "--dynamic-on-cas",
                  "workdir": "--workdir", "workers": "--workers", "scheduler": "--scheduler",
                  "resources": "--resources", "name": "--name", "charge": "--charge",
                  "multiplicity": "--multiplicity", "mult": "--multiplicity"}


def _resolve_benchmark(st):
    """A %benchmark step: catrina-benchmark over the step's geometry or a dimer curve."""
    st.kind = "benchmark"
    st.method, st.xc, st.natorbs, st.engine_args = "benchmark", None, "", None
    args, dimer = [], None
    for k, v in _kv(st.blocks["benchmark"]):
        if k == "dryrun" or k == "dry-run":
            if _truthy(v):
                args.append("--dry-run")
            continue
        if k == "submit":
            if _truthy(v):
                args.append("--submit")
            continue
        if k not in BENCHMARK_KEYS:
            raise InputError(f"%benchmark: unknown key '{k}' ({', '.join(sorted(BENCHMARK_KEYS))}, dryrun, submit)")
        args += [BENCHMARK_KEYS[k], _unq(v)]
        if k == "dimer":
            dimer = _unq(v)
    st.basis = next((args[i + 1] for i in range(len(args) - 1) if args[i] == "--basis"), "(benchmark)")
    if dimer is None and st.geometry is None:
        raise InputError(f"step {st.number}: %benchmark needs 'dimer A,B' with 'distances', or a geometry")
    if st.geometry is None:
        a_, b_ = [x.strip() for x in dimer.split(",")]
        st.geometry = {"kind": "xyz", "charge": 0, "mult": 1, "atoms": [(a_, 0.0, 0.0, 0.0), (b_, 0.0, 0.0, 2.0)],
                       "benchmark_dimer": True}
    st.scf_args = args


def resolve(steps, base: Path, name: str):
    """Turn keywords and blocks into the catrina-scf / catrina-engine options of every step."""
    res = {"cores": None, "memory_mb": None, "cluster": {}}
    prev = None
    for st in steps:
        st.kind = "catrina"
        if "benchmark" in st.blocks:
            _resolve_benchmark(st)
            prev = st
            continue
        ext = [k for k in ("orca", "gaussian") if k in st.blocks]
        if ext:
            raise InputError(
                f"step {st.number}: %{ext[0]} blocks are no longer run: CATRINA uses only open-source software, so it "
                f"does not launch ORCA or Gaussian. Run that program yourself and give CATRINA its files (ORCA .gbw "
                f"with catrina-gbw / catrina-engine, Gaussian .fchk/.wfn/.wfx with catrina-engine or "
                f"'* xyzfile ... file.fchk'), or replace the step by a CATRINA method.")
        if False:
            if len(ext) > 1:
                raise InputError(f"step {st.number}: one external program per step (%orca or %gaussian)")
            st.kind = ext[0]
            extra = [t for t, _ in st.keywords if t.lower() not in ("qtaim", "aim")]
            if extra:
                raise InputError(f"step {st.number}: the keywords of an %{ext[0]} step go inside its block "
                                 f"(outside only QTAIM is allowed): {' '.join(extra)}")
            for k, v in _kv(st.blocks.get("pal", [])):
                if k in ("nprocs", "cores", "nproc"):
                    res["cores"] = int(v)
            if st.blocks.get("maxcore"):
                res["maxcore_mb"] = float(st.blocks["maxcore"][0].split()[0])
            if st.geometry is None:
                if prev is None:
                    raise InputError(f"step {st.number}: no geometry")
                st.geometry = {"kind": "read"}
            if st.geometry["kind"] == "read" and "mult" not in st.geometry and prev is not None:
                st.geometry.update({k: prev.geometry[k] for k in ("charge", "mult") if k in prev.geometry})
            st.method, st.xc, st.basis, st.natorbs = ext[0], None, "(" + ext[0] + ")", ""
            blk = base / f"{name}_step{st.number}_{ext[0]}.block"
            blk.write_text("\n".join(st.blocks[ext[0]]) + "\n")
            st.scf_args = [ext[0], blk.name]
            qt = any(t.lower() in ("qtaim", "aim") for t, _ in st.keywords) or bool(st.blocks.get("qtaim"))
            st.engine_args = None
            if qt:
                e = []
                for l in st.blocks.get("qtaim", []):
                    p_ = l.split(None, 1)
                    opt = ENGINE_ALIASES.get(p_[0].lower(), p_[0] if p_[0].startswith("--") else "--" + p_[0])
                    e += [opt] + ([_unq(p_[1])] if len(p_) > 1 else [])
                st.engine_args = e
            prev = st
            continue
        kw = [(t, n) for t, n in st.keywords]
        method = xc = ham = eri = None
        basis = None
        args = []
        conv = grid = None
        qtaim = False
        natorbs = ""
        corr, cas, natflag, decontract, frozen = None, None, False, False, None
        for tok, n in kw:
            t = tok.lower()
            if t in METHOD_KEYS:
                method = METHOD_KEYS[t]
            elif t in CORRELATED:
                corr = CORRELATED[t] if corr is None else f"{corr},{CORRELATED[t]}"     # several: one reference
            elif CAS_RE.match(t):
                m_ = CAS_RE.match(t)
                c_ = {"sc-nevpt2": "nevpt2", "mrci": "mrcisd"}.get(m_.group(1), m_.group(1))
                corr = c_ if corr is None else f"{corr},{c_}"
                cas_ = (int(m_.group(2)), int(m_.group(3)))
                if cas is not None and cas != cas_:
                    raise InputError(f"step {st.number}: one active space per step ({cas} and {cas_})")
                cas = cas_
            elif t in ("decontract", "decontracted", "uncontracted"):
                decontract = True
            elif t in ("frozencore", "fc"):
                frozen = "auto"
            elif t in ("nofrozencore", "nofc", "allelectron"):
                frozen = "0"
            elif t in HAMILTONIAN_KEYS:
                ham = HAMILTONIAN_KEYS[t]
                if t in ("dcg", "dirac-coulomb-gaunt"):
                    args += ["--interaction", "gaunt"]
                elif t in ("dcb", "dirac-coulomb-breit"):
                    args += ["--interaction", "breit"]
            elif t in ERI_KEYS:
                eri = ERI_KEYS[t]
            elif t in SCF_CONV:
                conv = SCF_CONV[t]
            elif GRID_RE.match(t):
                g = int(GRID_RE.match(t).group(1))
                grid = {1: 3, 2: 4, 3: 6}.get(g, g) if t.startswith("defgrid") else g
            elif t in FLAGS:
                args.append(FLAGS[t])
            elif t in FLAG_VALUES:
                if FLAG_VALUES[t]:
                    args += list(FLAG_VALUES[t])
                if t in ("qtaim", "aim"):
                    qtaim = True
                if t == "uno":
                    natorbs = "uno"
                if t in ("natorbs", "naturalorbitals"):
                    natflag = True
            elif SOLV_RE.match(t):
                m = SOLV_RE.match(t)
                args += ["--pcm", SOLV_MODEL[m.group(1)], "--solvent", m.group(2)]
            elif TD_RE.match(t):
                m = TD_RE.match(t)
                args += ["--excited", m.group(2)] + (["--tda"] if m.group(1) in ("cis", "tda") else [])
            elif _is_functional(t):
                xc = t
            elif _is_basis(tok):
                basis = tok
            elif t in ("filebasis", "basisfromfile", "readbasis"):
                basis = "file"
            else:
                vocab = (list(METHOD_KEYS) + list(HAMILTONIAN_KEYS) + list(ERI_KEYS) + list(SCF_CONV) + list(FLAGS)
                         + list(FLAG_VALUES) + list(CORRELATED) + ["b3lyp", "pbe0", "cc-pvdz", "def2-svp"])
                close = difflib.get_close_matches(t, vocab, 3)
                raise InputError(f"line {n}: unknown keyword '{tok}'" +
                                 (f" (did you mean {', '.join(close)}?)" if close else
                                  " (not a method, functional, basis set in the Basis Set Exchange, or job keyword)"))
        B = {k: v for k, v in st.blocks.items()}
        if st.geometry is None and prev is not None:
            st.geometry = {"kind": "read"}
        # ---- resources
        for k, v in _kv(B.get("pal", [])):
            if k in ("nprocs", "cores", "nproc"):
                res["cores"] = int(v)
        if B.get("maxcore"):
            res["maxcore_mb"] = float(B["maxcore"][0].split()[0])
        for blk in ("resources", "cluster"):
            for k, v in _kv(B.get(blk, [])):
                if k in ("cores", "nprocs"):
                    res["cores"] = int(v)
                elif k in ("memory", "ram"):
                    from catrina.resources import parse_memory
                    res["memory_mb"] = parse_memory(v, "MB")
                else:
                    res["cluster"][k] = v
        # ---- basis
        bblock = B.get("basis", [])
        per, aux = {}, None
        if bblock:
            from catrina import userbasis
            text = "\n".join(bblock)
            gto_blocks = userbasis.newgto_blocks(text)
            if gto_blocks:
                f = base / f"{name}_step{st.number}_basis.nw"
                f.write_text("".join(f"newgto {el}\n" + _nw_to_newgto(t) + "end\n" for el, t in gto_blocks.items()))
                for el in gto_blocks:
                    per[el] = f"file:{f}"
            skip = 0
            for l in bblock:
                ll = l.lower().split()
                if ll and ll[0] == "newgto":
                    skip = 1
                    continue
                if skip:
                    if ll == ["end"]:
                        skip = 0
                    continue
                p = l.split(None, 1)
                if len(p) < 2:
                    continue
                k, v = p[0], _unq(p[1])
                if k.lower() == "decontract":
                    continue
                if k.lower() == "basis":
                    basis = v
                elif k.lower() in ("auxjk", "auxj", "auxc", "aux"):
                    aux = v
                else:
                    from catrina.molecule import normalize_symbol
                    try:
                        per[normalize_symbol(k)] = v if not Path(v).suffix else f"file:{(base / v)}"
                    except Exception:
                        raise InputError(f"%basis: '{k}' is not an element or a keyword (basis, auxjk, newgto)")
        # CATRINA keywords: the catrina-scf options in %options may carry the level itself (--method, --xc,
        # --basis, --hamiltonian); they then play the role of the '!' keywords
        if B.get("options"):
            toks, keep = [], []
            for l in B["options"]:
                toks += shlex.split(l)
            j = 0
            while j < len(toks):
                t_ = toks[j]
                k_, v_ = (t_.split("=", 1) + [None])[:2] if t_.startswith("--") and "=" in t_ else (t_, None)
                if k_ in ("--basis", "--method", "--xc", "--hamiltonian") and (v_ is not None or j + 1 < len(toks)):
                    if v_ is None:
                        v_ = toks[j + 1]
                        j += 1
                    if k_ == "--basis" and basis is None:
                        basis = v_
                    elif k_ == "--method" and method is None:
                        method = METHOD_KEYS.get(v_.lower(), v_.lower())
                    elif k_ == "--xc" and xc is None:
                        xc = v_
                    elif k_ == "--hamiltonian" and ham is None:
                        ham = HAMILTONIAN_KEYS.get(v_.lower(), v_.lower())
                    else:
                        keep += [k_, v_]
                else:
                    keep.append(t_)
                j += 1
            B["options"] = [" ".join(shlex.quote(x) for x in keep)] if keep else []
        if basis is None:
            basis = prev.basis.split(";")[0] if prev is not None else None
        if basis is None and not per:
            raise InputError(f"step {st.number}: no basis set (write one in the '!' line, e.g. ! PBE0 cc-pVDZ)")
        for k, v in _kv([l for l in bblock if l.split()[0].lower() == "decontract"]):
            decontract = decontract or _truthy(v)
        if decontract:
            unc = lambda b: b if b.lower().endswith((":unc", ":uncontracted", ":decontracted")) else b + ":unc"
            basis = unc(basis) if basis else basis
            per = {el: unc(b) for el, b in per.items()}
        spec = "; ".join(([basis] if basis else []) + [f"{el}={b}" for el, b in per.items()])
        # ---- method
        if st.geometry is not None and st.geometry["kind"] == "read" and "mult" not in st.geometry and prev is not None:
            st.geometry.update({k: prev.geometry[k] for k in ("charge", "mult") if k in prev.geometry})
        mult = (st.geometry or {}).get("mult")
        if mult is None and prev is not None:
            mult = prev.geometry.get("mult")
        open_shell = (mult or 1) > 1
        for k, v in _kv(B.get("method", [])):
            if k in ("method",):
                method = METHOD_KEYS.get(v.lower(), v.lower())
            elif k in ("functional", "xc"):
                xc = v
        if method is None:
            method = "ks" if xc else "hf"
        if method == "hf":
            method = "uhf" if open_shell else "rhf"
        if method == "ks":
            method = "uks" if open_shell else "rks"
        if method in ("rks", "uks", "gks", "dks") and not xc:
            raise InputError(f"step {st.number}: {method.upper()} needs a functional (e.g. ! {method.upper()} PBE0)")
        if xc and method in ("rhf", "uhf", "ghf", "dhf"):
            method = {"rhf": "rks", "uhf": "uks", "ghf": "gks", "dhf": "dks"}[method]
        if ham in ("x2c1e", "x2c1e-snso", "zora-so") and method in ("rhf", "uhf", "rks", "uks"):
            method = "g" + method[1:]                      # spin-orbit Hamiltonians need spinors
        if ham == "dc" and method not in ("dhf", "dks"):
            method = "dks" if xc else "dhf"
        for k, v in _kv(B.get("corr", []) + B.get("mdci", []) + B.get("casscf", [])):
            if k == "method":
                corr = CORRELATED.get(v.lower(), v.lower())
            elif k in ("cas", "active"):
                cas = tuple(int(x) for x in v.replace("(", "").replace(")", "").split(","))
            elif k in ("nel", "nelec"):
                cas = (int(v), cas[1] if cas else 0)
            elif k in ("norb", "norbs"):
                cas = (cas[0] if cas else 0, int(v))
            elif k in ("frozencore", "frozen", "fc"):
                frozen = "auto" if _truthy(v) and not v.strip().isdigit() else v
            elif k in ("nroots", "roots"):
                args += ["--corr-roots", v]
            elif k in ("bonddim", "maxm", "bond_dim"):
                args += ["--dmrg-bond-dim", v]
            elif k == "natorbs":
                if _truthy(v):
                    natflag = True
            elif k in ("casguess", "guess"):
                args += ["--cas-guess", v.lower()]
            elif k in ("hcieps1", "eps1"):
                args += ["--hci-eps1", v]
            elif k == "methods":
                corr = ",".join(CORRELATED.get(x.strip().lower(), x.strip().lower()) for x in v.split(",") if x.strip())
            else:
                raise InputError(f"%corr: unknown key '{k}' (method, methods, cas, frozencore, nroots, bonddim, "
                                 f"natorbs, casguess, hcieps1)")
        if natflag and natorbs != "uno":
            natorbs = corr if corr in ("mp2", "cisd", "ccsd") else ("uno" if method in ("uhf", "uks") and not corr
                                                                   else "mp2" if not corr else "ccsd")
        if corr and corr != natorbs:
            if method in ("rks", "uks", "gks", "dks"):
                raise InputError(f"step {st.number}: {corr.upper()} needs a Hartree-Fock reference (write HF, not a "
                                 f"functional)")
            need = [c_ for c_ in corr.split(",") if c_ in ("casci", "casscf", "nevpt2", "caspt2", "mrcisd", "dmrg")]
            if need and not cas:
                raise InputError(f"step {st.number}: {need[0].upper()} needs an active space: {need[0].upper()}(2,2)")
            args += ["--correlation", corr]
            if cas:
                args += ["--cas", f"{cas[0]},{cas[1]}"]
        if frozen is not None and (corr or natorbs):
            args += ["--frozen-core", frozen]
        if natorbs and natorbs != "uno" and method not in ("rhf", "uhf"):
            raise InputError(f"step {st.number}: {natorbs.upper()} natural orbitals are computed on HF orbitals "
                             f"(! HF {natorbs.upper()} ...)")
        a = ["--method", method, "--basis", spec]
        if xc:
            a += ["--xc", xc]
        if ham and ham != "dc":
            a += ["--hamiltonian", ham]
        if eri:
            a += ["--eri", eri]
        if aux:
            a += ["--auxbasis", aux]
        if conv:
            a += ["--conv", f"{conv:g}"]
        if grid is not None:
            a += ["--grid-level", str(grid)]
        if natorbs:
            a += ["--natural-orbitals", natorbs]
        a += args
        # ---- other blocks
        for k, v in _kv(B.get("scf", [])):
            opt = {"maxiter": "--max-iter", "conv": "--conv", "tole": "--conv", "hamiltonian": "--hamiltonian",
                   "guess": "--guess-from", "interaction": "--interaction", "nucleus": "--nucleus", "eri": "--eri",
                   "cdtau": "--cd-tau", "grid": "--grid-level"}.get(k)
            if not opt:
                raise InputError(f"%scf: unknown key '{k}' (maxiter, conv, hamiltonian, guess, interaction, nucleus, "
                                 f"eri, cdtau, grid)")
            a += [opt, v]
        for k, v in _kv(B.get("tddft", [])):
            if k == "nroots":
                a += ["--excited", v]
            elif k == "tda":
                if _truthy(v):
                    a.append("--tda")
            elif k == "triplets":
                if _truthy(v):
                    a.append("--triplets")
            elif k == "fwhm":
                a += ["--fwhm", v]
            else:
                raise InputError(f"%tddft: unknown key '{k}' (nroots, tda, triplets, fwhm)")
        for k, v in _kv(B.get("freq", [])):
            if k == "isotopes":
                a += ["--isotopes", v]
            elif k == "raman":
                if _truthy(v):
                    a.append("--raman")
            elif k in ("temp", "temperature"):
                a += ["--thermo-temperature", v]
            elif k == "pressure":
                a += ["--pressure", v]
            elif k in ("symmetrynumber", "sn", "sigma"):
                a += ["--symmetry-number", v]
        for blk in ("eprnmr", "epr"):
            for k, v in _kv(B.get(blk, [])):
                if k in ("hyperfine", "nuclei"):
                    a += ["--hyperfine", v]
                elif k in ("ssc", "spinspin", "jcoupling"):
                    a += ["--ssc", "all" if v.strip().lower() in ("", "true", "yes", "on", "all")
                          else ",".join(v.replace(",", " ").split())]
                elif k in ("magnetizability", "chi"):
                    if _truthy(v):
                        a.append("--magnetizability")
                elif k == "nmr":
                    if _truthy(v):
                        a.append("--nmr")
                elif k in ("gnuclear", "g_nuclear"):
                    a += ["--g-nuclear", v]
                elif k == "gtensor":
                    if _truthy(v):
                        a.append("--gtensor")
        for k, v in _kv(B.get("elprop", [])):
            if k in ("field", "efield"):
                a += ["--field", v]
            elif k in ("polar", "polarizability"):
                if _truthy(v):
                    a.append("--polarizability")
            elif k == "efg":
                if _truthy(v):
                    a.append("--efg")
        for blk in ("cpcm", "solvation"):
            for k, v in _kv(B.get(blk, [])):
                opt = {"model": "--pcm", "solvent": "--solvent", "epsilon": "--eps", "eps": "--eps"}.get(k)
                if opt:
                    a += [opt, SOLV_MODEL.get(v.lower(), v) if k == "model" else v]
            if B.get(blk) and "--pcm" not in a:
                a += ["--pcm", "C-PCM"]
        for blk in ("fde", "embedding"):
            for k, v in _kv(B.get(blk, [])):
                opt = {"environment": "--fde", "env": "--fde", "charge": "--fde-charge", "kinetic": "--fde-kinetic",
                       "xc": "--fde-xc"}.get(k)
                if k == "freezethaw" and _truthy(v):
                    a.append("--freeze-thaw")
                elif opt:
                    a += [opt, v]
        if B.get("pointcharges"):
            a += ["--point-charges", _unq(B["pointcharges"][0])]
        for k, v in _kv(B.get("nics", [])):
            if k in ("ring", "points", "atoms", "point", "bond"):
                kind = {"point": "points", "bond": "atoms"}.get(k, k)
                nspec = f"{kind}:{v.replace(' ', '')}"
                if "--nics" in a:
                    j = a.index("--nics"); a[j + 1] += "|" + nspec
                else:
                    a += ["--nics", nspec]
            elif k == "plane":
                a += ["--nics-plane", v.strip()]
            elif k in ("height", "size", "points_plane", "gridpoints"):
                a += [{"height": "--nics-height", "size": "--nics-size"}.get(k, "--nics-points"), v]
            else:
                raise InputError(f"%nics: unknown key '{k}' (ring, points, atoms, plane, height, size, gridpoints)")
        for k, v in _kv(B.get("aromaticity", [])):
            a += {"ring": ["--aromaticity", v], "partition": ["--partition", v]}.get(k, [])
        for k, v in _kv(B.get("current", [])):
            opt = {"field": "--current-field", "height": "--current-height", "ring": "--ring-current",
                   "ringcurrent": "--ring-current", "bond": "--ring-current", "plane": "--current-plane",
                   "size": "--current-size", "points": "--current-points", "cube": "--current-cube"}.get(k)
            if k in ("relativistic", "noanimation", "animation"):
                if k == "relativistic" and _truthy(v):
                    a.append("--current-relativistic")
                elif (k == "noanimation" and _truthy(v)) or (k == "animation" and not _truthy(v)):
                    a.append("--no-current-animation")
            elif opt == "--ring-current" and "--ring-current" in a:
                j = a.index("--ring-current"); a[j + 1] += ";" + v.replace(" ", "")
            elif opt == "--current-plane":
                a += [opt, v.strip()]
            elif opt:
                a += [opt, v.replace(" ", "") if opt not in ("--current-height", "--current-size") else v]
            else:
                raise InputError(f"%current: unknown key '{k}' (ring, plane, height, size, points, cube, field, "
                                 "relativistic, animation)")
        if B.get("current") and "--current-density" not in a:
            a.append("--current-density")
        for k, v in _kv(B.get("bond", [])):
            if k in ("atoms", "pair"):
                a += ["--bond-analysis", v.replace(" ", ",").replace(",,", ",")]
            elif k == "scan":
                a += ["--scan", v.replace(" ", "")]
            elif k in ("aim", "aimproperties"):
                if _truthy(v):
                    a.append("--aim-properties")
            elif k in ("ehrenfest", "feynman", "ias", "ids", "all"):
                if _truthy(v):
                    a.append(f"--aim-{k}")
            else:
                raise InputError(f"%bond: unknown key '{k}' (atoms, scan, aim, ehrenfest, feynman, ias, ids, all)")
        if any(x in a for x in ("--aim-properties", "--aim-all", "--aim-ehrenfest", "--aim-feynman", "--aim-ias",
                                "--aim-ids")) and "--bond-analysis" not in a and "--scan" not in a:
            a.append("--bond-analysis")
        if B.get("bond") and "--bond-analysis" not in a and "--scan" not in a:
            a.append("--bond-analysis")
        for k, v in _kv(B.get("iqa", [])):
            opt = {"partition": "--iqa", "grid": "--iqa-grid", "wavefunction": "--iqa-wavefunction",
                   "cas": "--iqa-cas"}.get(k)
            if opt:
                if opt == "--iqa" and "--iqa" in a:
                    j = a.index("--iqa"); a[j + 1] = v
                else:
                    a += [opt, v]
        if B.get("iqa") and "--iqa" not in a:
            a += ["--iqa", "qtaim"]
        for k, v in _kv(B.get("md", [])):
            opt = {"steps": "--md", "dt": "--dt", "temperature": "--temperature", "tau": "--tau"}.get(k)
            if k == "thermostat":
                a += ["--thermostat", v]
            elif opt:
                a += [opt, v]
        geom_lines = B.get("geom", [])
        if geom_lines:
            frozen = []
            for l in geom_lines:
                # ORCA form, 0-based atoms: Constraints {C 0 C} {C 2:4 C} end
                for m_ in re.finditer(r"\{\s*C\s+(\d+)(?:\s*:\s*(\d+))?\s+C\s*\}", l, re.I):
                    a0 = int(m_.group(1)); a1 = int(m_.group(2)) if m_.group(2) else a0
                    frozen += [str(k + 1) for k in range(a0, a1 + 1)]
                if re.search(r"\{\s*[BAD]\s+\d", l, re.I):
                    raise InputError("%geom: bond/angle/dihedral constraints ({B ...}, {A ...}, {D ...}) are not available"
                                     " yet; freeze atoms with {C i C} or 'freeze 1,2', or use a %scan block")
                m_ = re.search(r"scan\s+b\s+(\d+)\s+(\d+)\s*=\s*([-+.\deE]+)\s*,\s*([-+.\deE]+)\s*,\s*(\d+)", l, re.I)
                if m_:
                    a += ["--scan", f"{int(m_.group(1)) + 1},{int(m_.group(2)) + 1},{m_.group(3)},{m_.group(4)},"
                                    f"{m_.group(5)}"]
                    continue
                t = l.split(None, 1)
                if t and t[0].lower() in ("freeze", "frozen", "fix", "fixatoms") and len(t) > 1:
                    frozen += [x.strip() for x in t[1].replace(" ", ",").split(",") if x.strip()]
            if frozen:
                a += ["--freeze", ",".join(frozen)]
        for blk in ("natorbs",):
            for k, v in _kv(B.get(blk, [])):
                if k in ("kind", "method"):
                    a += ["--natural-orbitals", v.lower()]
        for blk in ("nucleus", "rel"):
            for k, v in _kv(B.get(blk, [])):
                if k in ("model", "nucleus"):
                    a += ["--point-nucleus"] if v.lower() == "point" else ["--nucleus", v.lower()]
                elif k in ("uehling", "vp"):
                    if _truthy(v):
                        a.append("--uehling")
                elif k == "qed":
                    if _truthy(v):
                        a.append("--qed")
                elif k in ("selfenergy", "se"):
                    if v.lower() in ("fg", "flambaum", "flambaum-ginges", "true", "yes", "on"):
                        a += ["--self-energy", "fg"]
                    elif v.lower() in ("pz", "pyykko", "pyykko-zhao"):
                        a += ["--self-energy", "pz"]
                    elif not v.lower() in ("false", "no", "off", "none"):
                        raise InputError(f"%{blk}: selfenergy must be fg or pz, not {v!r}")
                elif k in ("wichmannkroll", "wk"):
                    if _truthy(v):
                        a.append("--wichmann-kroll")
                elif k in ("magnetic", "semagnetic") and not _truthy(v):
                    a.append("--no-se-magnetic")
                elif k in ("recoil", "massshift"):
                    if _truthy(v):
                        a.append("--recoil")
                elif k in ("masses", "massnumbers", "isotopes"):
                    a += ["--nuclear-mass-numbers", v]
                elif k == "interaction":
                    a += ["--interaction", v.lower()]
                elif k == "hamiltonian":
                    a += ["--hamiltonian", v.lower()]
                else:
                    raise InputError(f"%{blk}: unknown key '{k}' (model, uehling, qed, selfenergy, wichmannkroll, "
                                     f"magnetic, recoil, masses, interaction, hamiltonian)")
        mo = B.get("moinp")
        if mo:
            a += ["--guess-from", _unq(mo[0])]
        for l in B.get("options", []):              # any catrina-scf option, written as on the command line
            a += shlex.split(l)
        st.method, st.xc, st.basis, st.scf_args, st.natorbs = method, xc, spec, a, natorbs
        # ---- QTAIM step
        if qtaim or B.get("qtaim"):
            e = ["--basis", spec]
            for l in B.get("qtaim", []):
                p = l.split(None, 1)
                k = p[0]
                v = _unq(p[1]) if len(p) > 1 else ""
                if k.lower() == "quality":           # the presets of the Run QTAIM dialog (catrina.jobs)
                    from catrina.qtaim_presets import QUALITY_PRESETS
                    if v.lower() not in QUALITY_PRESETS:
                        raise InputError(f"%qtaim quality {v}: one of {', '.join(QUALITY_PRESETS)}")
                    e += list(QUALITY_PRESETS[v.lower()]["args"])
                    continue
                opt = ENGINE_ALIASES.get(k.lower(), k if k.startswith("--") else "--" + k)
                e += [opt] + ([v] if v != "" else [])
            st.engine_args = e
        # ---- geometry
        if st.geometry is None:
            if prev is None:
                raise InputError(f"step {st.number}: no geometry (* xyz 0 1 ... *, * xyzfile 0 1 file, * smiles ...)")
            st.geometry = {"kind": "read"}
        if st.geometry["kind"] == "read" and prev is None:
            raise InputError("'* read' in the first step: there is no previous step to read from")
        if st.geometry["kind"] == "file":
            f = Path(st.geometry["file"])
            if not f.is_absolute():
                f = base / f
            made_earlier = prev is not None and f.name.startswith(f"{name}_step")   # an output of an earlier step
            if not f.exists() and not made_earlier:
                raise InputError(f"step {st.number}: geometry file {st.geometry['file']} not found")
        prev = st
    if res.get("maxcore_mb") and res.get("memory_mb") is None:
        res["memory_mb"] = res["maxcore_mb"] * (res["cores"] or 1)
    return res


def _nw_to_newgto(nw):
    """NWChem shells -> the inside of a newgto block (to keep a readable copy of the user's functions)."""
    out, cur = [], []

    def flush():
        if cur:
            L, prims = cur[0], cur[1:]
            out.append(f" {L} {len(prims)}")
            out.extend(f"  {i} {'  '.join(p)}" for i, p in enumerate(prims, 1))
    for l in nw.splitlines():
        t = l.split()
        if not t:
            continue
        if t[0].isalpha() and len(t) == 2 and t[1].isalpha():
            flush()
            cur = [t[1]]
        else:
            cur.append(t)
    flush()
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ run
def _write_xyz(path, symbols, coords_A, title):
    path.write_text(f"{len(symbols)}\n{title}\n" + "".join(
        f"{s:<3s} {x:16.10f} {y:16.10f} {z:16.10f}\n" for s, (x, y, z) in zip(symbols, coords_A)))


def _file_basis_name(st, name):
    """'! ... filebasis' with '* xyzfile C M file.wfx': the step runs on a copy of the wave-function file (the
    basis and the starting orbitals come from it), named like the step."""
    g = st.geometry
    if getattr(st, "basis", "") != "file" or g.get("kind") != "file":
        return None
    from catrina import wavefunction_io as W
    if not W.is_wavefunction_file(g["file"]):
        raise InputError(f"step {st.number}: 'filebasis' needs a wave-function file (WFX, WFN, Molden, fchk, gbw, "
                         f"...) in '* xyzfile', not {g['file']}")
    return f"{name}_step{st.number}{W.suffix(g['file'])}"


def geometry_file(st, prev_ck, base, name):
    """Write the geometry of a step as <name>_stepN.xyz; returns (path, charge, multiplicity)."""
    from catrina import molecule as M
    g = st.geometry
    xyz = base / f"{name}_step{st.number}.xyz"
    fb = _file_basis_name(st, name)
    if fb:
        import shutil
        src = Path(g["file"]) if Path(g["file"]).is_absolute() else base / g["file"]
        if src.resolve() != (base / fb).resolve():
            shutil.copyfile(src, base / fb)
    if g["kind"] == "xyz":
        _write_xyz(xyz, [a[0] for a in g["atoms"]], [a[1:] for a in g["atoms"]], f"{name} step {st.number}")
        return xyz, g["charge"], g["mult"]
    if g["kind"] == "smiles":
        m = M.load("smiles:" + g["smiles"], charge=g["charge"], multiplicity=g["mult"])
    elif g["kind"] == "file":
        f = Path(g["file"]) if Path(g["file"]).is_absolute() else base / g["file"]
        m = M.load(str(f), charge=g["charge"], multiplicity=g["mult"])
    else:
        m = M.load(str(prev_ck), charge=g.get("charge"), multiplicity=g.get("mult"))
    import numpy as np
    _write_xyz(xyz, list(m.symbols), np.asarray(m.coords_bohr) * BOHR, f"{name} step {st.number} (from {g['kind']})")
    return xyz, m.charge, m.multiplicity


def commands(steps, base, name, nprocs=None, memory_mb=None, prev_ck_of=None):
    """The commands of every step (with placeholders for the previous checkpoint when not yet known)."""
    out = []
    methods = {st.number: st.method for st in steps}
    for st in steps:
        xyz = _file_basis_name(st, name) or f"{name}_step{st.number}.xyz"
        g = st.geometry
        cm = ["--charge", str(g.get("charge", "<prev>")), "--multiplicity", str(g.get("mult", "<prev>"))]
        res = []
        if nprocs:
            res += ["--nprocs", str(nprocs)]
        if memory_mb:
            res += ["--memory", f"{int(memory_mb)}MB"]
        if getattr(st, "kind", "catrina") == "benchmark":
            c = ["catrina-benchmark", *st.scf_args]
            if not g.get("benchmark_dimer"):
                c += ["--structures", xyz]
                if "--charge" not in st.scf_args:
                    c += ["--charge", cm[1], "--multiplicity", cm[3]]
            out.append([c])
            continue
        if getattr(st, "kind", "catrina") != "catrina":
            stem = f"{name}_step{st.number}_{st.kind}"
            cmds = [["catrina-external", st.scf_args[0], st.scf_args[1], xyz, *cm, *res, "--name", stem]]
            if st.engine_args is not None:
                wf = f"{stem}.gbw" if st.kind == "orca" else f"{stem}.fchk"
                cmds.append(["catrina-engine", wf, *st.engine_args, *res])
            out.append(cmds)
            continue
        scf = ["catrina-scf", xyz, *st.scf_args, *cm, *res]
        prev_kind = getattr(steps[st.number - 2], "kind", "catrina") if st.number > 1 else None
        if st.number > 1 and "--guess-from" not in st.scf_args and prev_kind == "catrina":
            scf += ["--guess-from", f"{name}_step{st.number - 1}_{methods[st.number - 1]}.cchk"]
        cmds = [scf]
        if st.engine_args is not None:
            cmds.append(["catrina-engine", xyz, *st.engine_args, *cm, *res])
        out.append(cmds)
    return out


def run(path, *, check=False, nprocs=None, memory=None, log_path=None, fresh=False):
    from catrina import log_art, resources
    p = Path(path).resolve()
    base, name = p.parent, p.stem
    if p.suffix.lower() in STRUCTURED_SUFFIXES and name.lower().endswith(".cin"):
        name = name[:-4]
    text = card_text(p)
    steps = parse(text, p.name)
    res = resolve(steps, base, name)
    from catrina.resources import parse_memory
    nprocs = nprocs or res.get("cores")
    mem_mb = parse_memory(memory, "MB") if memory else res.get("memory_mb")
    import os
    cap = os.environ.get("CATRINA_MEMORY_MB") or (parse_memory(os.environ["CATRINA_MEMORY"], "MB")
                                                   if os.environ.get("CATRINA_MEMORY") else None)
    if cap and mem_mb and float(mem_mb) > float(cap):
        mem_mb = float(cap)                                  # inside a batch job: never more than the job has
    r = resources.resolve(nprocs, f"{int(mem_mb)}MB" if mem_mb else None)
    cmds = commands(steps, base, name, nprocs=r["cores"], memory_mb=r["memory_mb"] if mem_mb else None)
    if check:
        print(f"{p.name}: {len(steps)} step(s); cores {r['cores']}, memory "
              f"{(str(int(r['memory_mb'])) + ' MB') if mem_mb else 'automatic'}")
        for st, cs in zip(steps, cmds):
            print(f"step {st.number}: {st.method}{'/' + st.xc if st.xc else ''}  basis {st.basis}")
            for c in cs:
                print("   " + " ".join(shlex.quote(x) for x in c))
        _validate(cmds)
        print("input OK")
        return 0
    _validate(cmds)
    out = Path(log_path) if log_path else base / f"{name}.out"
    # print level: by default the log carries everything (the full report of every step); '! MiniPrint',
    # '%output printlevel mini end' or CATRINA_PRINT=mini keep it to the live progress and the summary lines
    import os as _osv
    import re as _rev
    low_text = text.lower()
    verbose = not (_rev.search(r"^\s*!.*\b(miniprint|smallprint|normalprint)\b", low_text, _rev.M)
                   or _rev.search(r"%output[^%]*printlevel\s+(mini|small|normal)", low_text)
                   or _osv.environ.get("CATRINA_PRINT", "").lower() in ("mini", "small", "normal", "brief"))
    t0 = time.time()
    L = []

    # 'catrina h2.cin > h2.log' (as with ORCA): the redirected file is the output, no second copy in h2.out
    import os as _os
    import stat as _stat
    try:
        to_file = (_stat.S_ISREG(_os.fstat(sys.stdout.fileno()).st_mode) and not log_path
                   and Path(_os.readlink(f"/proc/self/fd/{sys.stdout.fileno()}")).stem == name)
    except (OSError, ValueError, AttributeError):
        to_file = False

    outfh = None if to_file else open(out, "w", encoding="utf-8")

    def w(s=""):
        # every line reaches the output at once (tail -f h2.log while the job runs, as with ORCA or Gaussian)
        L.append(s)
        if outfh is not None:
            outfh.write(s + "\n")
            outfh.flush()
        print(s, flush=True)

    import catrina
    try:
        from catrina._build import build as _b
        bid = _b()
    except Exception:
        bid = "source"
    for line in log_art.banner("catrina-job", f"{p.name} - {len(steps)} step(s)", catrina.__version__, bid):
        w(line)
    for line in log_art.section("INPUT FILE"):
        w(line)
    for k, l in enumerate(text.splitlines(), 1):
        w(f"| {k:3d}> {l}")
    w(f"| {len(text.splitlines()) + 1:3d}> ****END OF INPUT****")
    w("")
    w(f"Resources: {r['cores']} cores, " + (f"{r['memory_mb'] / 1024:.3g} GB" if r["memory_mb"] else "automatic memory")
      + f" ({r['source']})")
    prev_ck, summary, ok = None, [], True
    import hashlib
    state_path = base / f"{name}.job.json"
    try:
        old_state = {d["step"]: d for d in json.loads(state_path.read_text()).get("steps", [])} if not fresh else {}
    except Exception:
        old_state = {}
    prev_sig = ""

    def save_state(extra_ok=None):
        state_path.write_text(json.dumps({"input": str(p), "steps": summary, "ok": ok if extra_ok is None else extra_ok},
                                         indent=1))
    running = {"child": None}
    import signal as _sig

    def interrupted(signum, _frame):
        ch = running["child"]
        if ch is not None and ch.poll() is None:
            ch.terminate()
            try:
                ch.wait(timeout=30)
            except Exception:
                ch.kill()
        w("")
        w(f"INTERRUPTED by {_sig.Signals(signum).name} (time limit or cancel). Run the same input again to continue: "
          f"finished steps are reused and an optimization continues from its last geometry.")
        dt_ = time.time() - t0
        for line in log_art.closing(False, f"{int(dt_ // 3600)} hours {int(dt_ % 3600 // 60)} minutes {dt_ % 60:.1f} seconds"):
            w(line)
        save_state(False)
        sys.stdout.flush()
        import os as _os
        _os._exit(143)
    for sg in (_sig.SIGTERM, _sig.SIGUSR1, _sig.SIGINT):
        try:
            _sig.signal(sg, interrupted)
        except (ValueError, OSError):
            pass
    for st, cs in zip(steps, cmds):
        for line in log_art.section(f"STEP {st.number} OF {len(steps)}: {st.method.upper()}"
                                    f"{'/' + st.xc.upper() if st.xc else ''} / {st.basis}"):
            w(line)
        try:
            xyz, ch, mu = geometry_file(st, prev_ck, base, name)
        except Exception as exc:
            w(f"ERROR: geometry of step {st.number}: {exc}")
            ok = False
            break
        for c in cs:
            if "--charge" in c and c[0] != "catrina-benchmark":
                c[c.index("--charge") + 1] = str(ch)
                c[c.index("--multiplicity") + 1] = str(mu)
        stem = f"{name}_step{st.number}_{st.method}"
        external = getattr(st, "kind", "catrina") != "catrina"
        sig = hashlib.sha256((prev_sig + json.dumps(cs) + xyz.read_text()).encode()).hexdigest()[:20]
        prev_sig = sig
        done = old_state.get(st.number, {})
        js0, ck0 = base / f"{stem}_scf.json", base / f"{stem}.cchk"
        if external and js0.exists():
            try:
                ck0 = base / json.loads(js0.read_text())["geometry"]["optimized_xyz"]
            except Exception:
                pass
        if done.get("signature") == sig and done.get("ok") and js0.exists() and ck0.exists():
            # AutoStart: this step already finished with exactly these commands - reuse it
            w(f"  step already finished with the same input ({done.get('finished')}): results reused "
              f"(catrina-job --fresh computes it again)")
            prev_ck = ck0
            summary.append(done)
            continue
        if "--optimize" in cs[0] and ck0.exists():
            from catrina import checkpoint as CK
            try:
                c0 = CK.load(ck0)
                if str(c0.header.get("geometry_kind", "")).startswith("optimization step"):
                    m0 = CK.molecule(ck0, ch, mu)
                    import numpy as np
                    _write_xyz(xyz, list(m0.symbols), np.asarray(m0.coords_bohr) * BOHR,
                               f"{name} step {st.number} (restart: {c0.header['geometry_kind']})")
                    w(f"  the optimization of this step was interrupted at {c0.header['geometry_kind']}: it "
                      f"continues from that geometry (E = {c0.header['e_tot']:.10f} Eh)")
            except Exception as exc:
                w(f"  restart checkpoint {ck0.name} not usable ({exc}); the optimization starts again")
        for c in cs:
            from catrina import programs
            tag = c[0].replace("catrina-", "")
            so = base / f"{name}_step{st.number}.{tag}.out"
            w(f"$ {' '.join(shlex.quote(x) for x in c)}")
            ts = time.time()
            import os as _os2
            env = dict(_os2.environ, PYTHONUNBUFFERED="1")
            with open(so, "w") as fh:
                # the program's output is copied line by line, as it is produced, to its own file and to this log
                child = subprocess.Popen(programs.command(c[0], c[1:]), cwd=str(base), stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, text=True, errors="replace", bufsize=1)
                running["child"] = child
                for line in child.stdout:
                    fh.write(line)
                    fh.flush()
                    w("  " + line.rstrip("\n"))
                rc = child.wait()
                running["child"] = None
            w(f"  -> return code {rc} in {time.time() - ts:.1f} s; output {so.name}")
            if rc == 0 and verbose and c[0] == "catrina-scf":
                _embed_detailed(w, base / f"{stem}.log", f"DETAILED OUTPUT OF STEP {st.number} ({stem}.log)")
            if rc != 0:
                tail = so.read_text(errors="replace").strip().splitlines()[-6:]
                for t in tail:
                    w("  | " + t)
                ok = False
                break
        if not ok:
            break
        js = base / f"{stem}_scf.json"
        prev_ck = base / f"{stem}.cchk"
        if external and js.exists():
            ex = json.loads(js.read_text()).get("external", {})
            prev_ck = base / (ex.get("geometry_file") or xyz.name)
            w(f"  {ex.get('program', '').upper()} ({' '.join(ex.get('modules') or []) or 'from PATH'}): "
              f"{'terminated normally' if ex.get('normal_termination') else 'did NOT terminate normally'}; "
              f"output {ex.get('output')}; wave function {ex.get('wavefunction')}")
        info = {"step": st.number, "method": st.method, "xc": st.xc, "basis": st.basis, "signature": sig,
                "ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoint": prev_ck.name}
        if js.exists():
            d = json.loads(js.read_text())
            info["e_tot"] = d.get("e_tot")
            geo = d.get("geometry") or {}
            if geo.get("optimization"):
                info["e_opt"] = geo["optimization"].get("energy")
            if d.get("e_tot") is not None:
                w(f"  {'FINAL ENERGY (' + st.method.upper() + ')' if external else 'SCF ENERGY'}"
                  f"{' (input geometry)' if geo.get('optimization') else ''}".ljust(34)
                  + f"{d.get('e_tot'):20.12f} Eh   (converged: {d.get('converged')})")
            if info.get("e_opt") is not None:
                w(f"  OPTIMIZED ENERGY            {info['e_opt']:20.12f} Eh   -> {geo.get('optimized_xyz')}")
            if geo.get("frequencies_cm1"):
                w("  FREQUENCIES (cm-1)          " + ", ".join(f"{f:.1f}" for f in geo["frequencies_cm1"]))
            fo = (geo.get("frontier_orbitals") or d.get("frontier_orbitals"))
            if fo:
                from catrina import thermo as _TH
                w(f"  FRONTIER ORBITALS{' (final geometry)' if geo.get('frontier_orbitals') else ''}")
                for ln in _TH.frontier_lines(fo):
                    w("  " + ln)
                info["homo"], info["lumo"] = fo.get("homo"), fo.get("lumo")
            th = geo.get("thermochemistry")
            if th:
                w(f"  THERMOCHEMISTRY ({th['temperature_K']:.2f} K, {th['pressure_atm']:g} atm)   ZPE {th['zpe']:.10f} Eh"
                  f"   H {th['enthalpy']:.10f} Eh   G {th['gibbs_free_energy']:.10f} Eh")
                info["zpe"], info["enthalpy"], info["gibbs"] = th["zpe"], th["enthalpy"], th["gibbs_free_energy"]
            no = d.get("natural_orbitals")
            if no:
                if "e_tot_correlated" in no:
                    info["e_correlated"] = no["e_tot_correlated"]
                w(f"  NATURAL ORBITALS ({no['kind']})      occupations " + ", ".join(f"{x:.5f}" for x in no["occupations"][:8])
                  + (f"; E(corr) = {no['e_corr']:.10f} Eh" if "e_corr" in no else ""))
            for m_, c_ in (d.get("correlation_methods") or {}).items():
                if "error" in c_:
                    w(f"  {m_.upper():<12s} FAILED: {c_['error'][:150]}")
                else:
                    ch_ = c_.get("correlation_character", {})
                    w(f"  {m_.upper():<12s} E(corr) {c_['e_corr']:18.12f} Eh   E {c_['e_total']:20.12f} Eh"
                      + (f"   I_ND {ch_['I_ND']:.4f}  I_D {ch_['I_D']:.4f}" if "I_ND" in ch_ else ""))
            co = d.get("correlation")
            if co:
                w(f"  {co['method'].upper():<12s} ({co['route'].split(' ')[0]}, {co['hamiltonian']})")
                w(f"    E(reference) {co['e_reference']:20.12f} Eh   E(corr) {co['e_corr']:18.12f} Eh"
                  + (f"   (T) {co['e_triples']:.10f}" if "e_triples" in co else ""))
                w(f"    FINAL CORRELATED ENERGY     {co['e_total']:20.12f} Eh")
                info["e_correlated"] = co["e_total"]
            rc_ = d.get("nuclear_recoil")
            if rc_:
                for nu in rc_["nuclei"]:
                    if "DBOC" in nu:
                        w(f"  NUCLEAR RECOIL {nu['symbol']}{nu['atom']}: DBOC contribution {nu['DBOC']:.10f} Eh")
                    else:
                        w(f"  NUCLEAR RECOIL {nu['symbol']}{nu['atom']}: NMS {nu['NMS']:.10f}  SMS {nu['SMS']:.10f}  "
                          f"total {nu['total']:.10f} Eh")
                if "DBOC" in rc_:
                    w(f"  NUCLEAR RECOIL (DBOC) total {rc_['DBOC']:.10f} Eh = {rc_['DBOC_cm-1']:.3f} cm-1")
            nq = d.get("nuclear_model_qed")
            if nq:
                txt = json.dumps(nq, default=str)
                w(f"  NUCLEI / QED: {txt[:200]}{' ...' if len(txt) > 200 else ''}")
            for key, lab in (("nmr_shielding_ppm", "NMR isotropic shieldings (ppm)"),):
                if key in d:
                    w(f"  {lab}  " + ", ".join(f"{x:.3f}" for x in d[key]["isotropic"]))
            if d.get("excited_states"):
                w("  EXCITED STATES (eV)         " + ", ".join(f"{x:.4f}" for x in d["excited_states"]["energies_ev"]))
            eo = base / f"{name}_step{st.number}.engine.out"
            if eo.exists():
                stat = [l for l in eo.read_text(errors="replace").splitlines() if "FINAL SCIENTIFIC STATUS" in l]
                if stat:
                    w("  QTAIM: " + stat[-1].split("FINAL SCIENTIFIC STATUS:")[-1].strip()
                      + f"   results: {name}_step{st.number}_catrina_v*_artifacts, {name}_step{st.number}_qtaim.log")
            if external:
                w(f"  geometry for the next step: {prev_ck.name}   results: {js.name}")
            else:
                w(f"  checkpoint: {prev_ck.name}   log: {stem}.log   results: {js.name}")
        summary.append(info)
        save_state()
    for line in log_art.section("SUMMARY OF THE STEPS"):
        w(line)
    for s in summary:
        e = s.get("e_correlated", s.get("e_opt", s.get("e_tot")))
        w(f"  step {s['step']:2d}  {s['method']:>4s}{('/' + s['xc']) if s['xc'] else '':<10s} {s['basis'][:30]:<30s} "
          f"E = {e:.12f} Eh" if e is not None else f"  step {s['step']}")
        extra = []
        if s.get("homo") is not None:
            extra.append(f"HOMO {s['homo']:.6f}" + (f"  LUMO {s['lumo']:.6f}" if s.get("lumo") is not None else ""))
        if s.get("gibbs") is not None:
            extra.append(f"ZPE {s['zpe']:.6f}  H {s['enthalpy']:.10f}  G {s['gibbs']:.10f}")
        for x_ in extra:
            w(" " * 22 + x_ + " Eh")
    save_state()
    dt = time.time() - t0
    for line in log_art.closing(ok, f"{int(dt // 3600)} hours {int(dt % 3600 // 60)} minutes {dt % 60:.1f} seconds"):
        w(line)
    return 0 if ok else 1


def _embed_detailed(w, path, title):
    """Copy the full report of a step (everything after its live progress: input, basis, SCF settings and cycles,
    energy components, orbital energies, populations, dipole, properties, timings) into the job's log."""
    from catrina import log_art
    if not path.exists():
        return
    lines = path.read_text(errors="replace").splitlines()
    start = 0
    for k, l in enumerate(lines):
        if "PROGRESS OF THE CALCULATION" in l:
            start = k
    # the report proper starts at the first section header after the live progress
    for k in range(start + 2, len(lines)):
        if lines[k].startswith("||") and "PROGRESS" not in lines[k]:
            start = k - 1
            break
    end = len(lines)
    for k in range(len(lines) - 1, start, -1):          # the step's own closing box would look like the end of the job
        if "TERMINATED NORMALLY" in lines[k] or "TERMINATED WITH ERRORS" in lines[k]:
            end = k - 1
            while end > start and not lines[end - 1].strip():
                end -= 1
            break
    for line in log_art.section(title):
        w(line)
    for l in lines[start:end]:
        w(l)
    w(f"  (end of the detailed output of {path.name})")


def _validate(cmds):
    """Every option of every step is accepted by its program (fails before anything runs)."""
    import contextlib
    import io
    from catrina import cluster
    for k, cs in enumerate(cmds, 1):
        for c in cs:
            p = cluster._parser_for(c[0])
            if p is None:
                continue
            args = [("x.cchk" if "<method>" in a else a) for a in c[1:]]
            args = [("0" if a == "<prev>" else a) for a in args]
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err):
                    p.parse_args(args)
            except SystemExit:
                msg = err.getvalue().strip().splitlines()
                raise InputError(f"step {k} ({c[0]}): {msg[-1] if msg else 'invalid options'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-job", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="CATRINA input file (.cin or any name)")
    ap.add_argument("--check", action="store_true", help="read and check only; print the commands of every step")
    ap.add_argument("--nprocs", "--cores", type=int, default=None, help="cores (default: %%pal, else the job/machine)")
    ap.add_argument("--memory", "--ram", default=None, help="memory, e.g. 8GB (default: %%maxcore x cores)")
    ap.add_argument("--fresh", action="store_true",
                    help="compute every step again (by default steps that already finished with the same input are "
                         "reused and an interrupted optimization continues from its last geometry)")
    ap.add_argument("--example", action="store_true", help="print an example input and exit")
    ap.add_argument("--convert", choices=("cin", "yaml", "json"), default=None,
                    help="print the card in another spelling (.cin with ! keywords, YAML or JSON) and exit")
    a = ap.parse_args(argv)
    if a.example:
        print(EXAMPLE)
        return 0
    if a.convert and a.input:
        try:
            text = card_text(a.input)
            steps = parse(text, Path(a.input).name)
            if a.convert == "cin":
                print(text, end="")
                return 0
            res = resolve(parse(text, Path(a.input).name), Path(a.input).resolve().parent, Path(a.input).stem)
            data = steps_to_structured(steps, res)
            if a.convert == "json":
                print(json.dumps(data, indent=2))
            else:
                import yaml
                print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), end="")
            return 0
        except InputError as exc:
            print(f"catrina-job: {exc}", file=sys.stderr)
            return 2
    if not a.input:
        ap.error("give an input file (catrina-job --example prints one)")
    try:
        return run(a.input, check=a.check, nprocs=a.nprocs, memory=a.memory, fresh=a.fresh)
    except InputError as exc:
        print(f"catrina-job: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"catrina-job: {exc}", file=sys.stderr)
        return 2


EXAMPLE = """# H2: optimize with PBE0, then MP2 natural orbitals and QTAIM at the optimized geometry
! PBE0 cc-pVDZ Opt Freq TightSCF
%pal nprocs 2 end
%maxcore 1000
* xyz 0 1
  H  0.0  0.0  0.00
  H  0.0  0.0  0.74
*

$new_job
! HF MP2 NatOrbs QTAIM cc-pVTZ
%qtaim
  integration promega1
end
* read
"""

if __name__ == "__main__":
    sys.exit(main())
