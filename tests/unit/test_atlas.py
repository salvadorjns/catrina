"""The capability atlas must tell the truth about the code: every route parses, every claimed test exists."""
from catrina import atlas


def test_atlas_verifies():
    problems, _ = atlas.verify(log=lambda *a, **k: None)
    assert problems == [], problems


def test_atlas_statuses_and_evidence():
    s = atlas.summary()
    assert sum(v["total"] for v in s.values()) == len(atlas.A) >= 150
    for x in atlas.A:
        assert x["status"] in atlas.STATUSES and x["evidence"] in atlas.EVIDENCE, x["item"]
        if x["status"] == "absent":
            assert not x["route"], x["item"]
        if x["evidence"] in ("E2", "E3"):
            assert x["tests"], x["item"]


def test_examples_programs_are_known():
    from catrina import examples
    for ex in examples.EXAMPLES:
        assert ex.program in examples.MODULE, ex.id
