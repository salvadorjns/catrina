"""One calculation, three spellings of the card: ORCA-style '!' keywords, CATRINA keywords (%options, the
catrina-scf options themselves) and YAML/JSON. All must give the same commands, step by step."""
import json
from pathlib import Path

import pytest

from catrina import inputfile as I

CIN = """# H2: PBE0 optimization with Lowdin charges, then MP2 natural orbitals and QTAIM
! PBE0 cc-pVDZ Opt TightSCF
%pal nprocs 2 end
%maxcore 1000
%options
  --charges lowdin
end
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

YAML = """
pal: 2
maxcore: 1000
steps:
  - keywords: PBE0 cc-pVDZ Opt TightSCF
    options: {charges: lowdin}
    geometry:
      charge: 0
      multiplicity: 1
      xyz: ["H 0.0 0.0 0.00", "H 0.0 0.0 0.74"]
  - keywords: [HF, MP2, NatOrbs, QTAIM, cc-pVTZ]
    blocks: {qtaim: {integration: promega1}}
    geometry: read
"""

# the CATRINA-keyword spelling of step 1: no method keywords, the catrina-scf options themselves
KEYWORDS = """%pal nprocs 2 end
%maxcore 1000
%options
  --method rks
  --xc pbe0
  --basis cc-pVDZ
  --optimize
  --conv 1e-10
  --charges lowdin
end
* xyz 0 1
  H  0.0  0.0  0.00
  H  0.0  0.0  0.74
*
"""


def _cmds(path):
    text = I.card_text(path)
    steps = I.parse(text, path.name)
    name = path.name.split(".")[0]
    I.resolve(steps, path.parent, name)
    cmds = I.commands(steps, path.parent, name, nprocs=2, memory_mb=2000)
    return [[[str(x) for x in c] for c in cs] for cs in cmds]


def _norm(cmds):
    """Commands as sets of (option, value) pairs per step: the order of options is free."""
    out = []
    for cs in cmds:
        step = []
        for c in cs:
            toks, pairs, i = c[1:], set(), 0
            while i < len(toks):
                if toks[i].startswith("--") and i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                    pairs.add((toks[i], toks[i + 1])); i += 2
                else:
                    pairs.add((toks[i], None)); i += 1
            step.append(pairs)
        out.append(step)
    return out


def test_yaml_json_and_bang_line_give_the_same_commands(tmp_path):
    (tmp_path / "h2.cin").write_text(CIN)
    (tmp_path / "h2.cin.yaml").write_text(YAML)
    import yaml
    (tmp_path / "h2.cin.json").write_text(json.dumps(yaml.safe_load(YAML)))
    a, b, c = (_cmds(tmp_path / n) for n in ("h2.cin", "h2.cin.yaml", "h2.cin.json"))
    assert a == b == c
    assert any("--charges" in x for x in a[0][0])


def test_catrina_keywords_equal_the_bang_line(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    (tmp_path / "a" / "h2.cin").write_text(CIN.split("$new_job")[0])
    (tmp_path / "b" / "h2.cin").write_text(KEYWORDS)
    a, b = _norm(_cmds(tmp_path / "a" / "h2.cin")), _norm(_cmds(tmp_path / "b" / "h2.cin"))
    assert a == b, (a, b)


def test_convert_round_trip(tmp_path, capsys):
    (tmp_path / "h2.cin").write_text(CIN)
    assert I.main([str(tmp_path / "h2.cin"), "--convert", "yaml"]) == 0
    (tmp_path / "y").mkdir(); (tmp_path / "j").mkdir()
    (tmp_path / "y" / "h2.cin.yaml").write_text(capsys.readouterr().out)
    assert I.main([str(tmp_path / "h2.cin"), "--convert", "json"]) == 0
    (tmp_path / "j" / "h2.cin.json").write_text(capsys.readouterr().out)
    ref = _cmds(tmp_path / "h2.cin")
    for n in ("y/h2.cin.yaml", "j/h2.cin.json"):
        got = _cmds(tmp_path / n)
        assert [[c[1:] for c in cs] for cs in got] == [[c[1:] for c in cs] for cs in ref], n


def test_structured_errors_point_to_the_fix():
    with pytest.raises(I.InputError, match="did you mean 'keywords'"):
        I.structured_to_text({"steps": [{"keywords_": "HF"}]})
    with pytest.raises(I.InputError, match="did you mean 'qtaim'"):
        I.structured_to_text({"steps": [{"keywords": "HF", "blocks": {"qtaimm": {}}}]})
    with pytest.raises(I.InputError, match="JSON error"):
        I.load_structured('{"steps": [', "x.json")


def test_suggestions_follow_the_context():
    t = "! PBE0 cc\n%options\n  --cha\nend\n%qtaim\n  in\nend\n"
    assert "cc-pVTZ" in I.suggestions(t, 0, "cc")
    assert I.suggestions(t, 2, "--cha") == ["--charge", "--charges"]
    assert I.suggestions(t, 5, "in") == ["integration", "interaction"]
    assert I.suggestions("%qt", 0, "%qt") == ["%qtaim"]


@pytest.mark.parametrize("block", sorted(I.BLOCK_KEYS))
def test_every_suggested_block_key_is_accepted(block, tmp_path):
    """The completer offers only keys the resolver knows (a value is chosen per key so that it resolves)."""
    vals = {"nprocs": "2", "maxiter": "50", "conv": "1e-8", "hamiltonian": "nr", "guess": "minao",
            "interaction": "coulomb", "nucleus": "point", "eri": "exact", "cdtau": "1e-6", "grid": "3",
            "nroots": "3", "tda": "true", "triplets": "false", "fwhm": "0.3", "isotopes": "1",
            "raman": "true", "temperature": "298.15", "pressure": "1", "symmetrynumber": "2", "method": "ccsd",
            "cas": "2,2", "nel": "2", "norb": "2", "frozencore": "true", "bonddim": "100", "natorbs": "mp2",
            "casguess": "hf", "hcieps1": "1e-4", "quality": "fast", "integration": "promega1", "correlated": "mp2",
            "roots": "1", "frozen": "0", "cubes": "rho", "plane": "1,2,3", "planes": "1", "planegrid": "40",
            "spacing": "0.2", "stopafter": "scf", "states": "rhf", "laplacian": "1", "cluster": "nibi",
            "account": "def-x", "queue": "q", "partition": "p", "time": "1:00:00", "email": "x", "name": "n",
            "cores": "2", "memory": "2GB", "model": "cpcm", "solvent": "water", "epsilon": "78.4",
            "environment": "env.xyz", "charge": "0", "kinetic": "tf", "xc": "pbe", "freezethaw": "true",
            "force_memory": "false"}
    (tmp_path / "env.xyz").write_text("1\n\nHe 0 0 5\n")
    for key in I.BLOCK_KEYS[block]:
        card = f"! HF STO-3G\n%{block}\n  {key} {vals[key]}\nend\n* xyz 0 1\n  H 0 0 0\n  H 0 0 0.74\n*\n"
        steps = I.parse(card)
        try:
            I.resolve(steps, tmp_path, "t")
        except I.InputError as exc:
            assert "unknown key" not in str(exc), (block, key, exc)
