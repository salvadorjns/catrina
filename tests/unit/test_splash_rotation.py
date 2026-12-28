"""One scientist per launch, everybody once before anybody twice; the Hecho en México badge."""
from catrina.gui import calavera, cientificas_mx, hecho_en_mexico


def test_rotation_visits_everyone_once(tmp_path):
    r = calavera.Rotation(tmp_path / "splash.json")
    n = len(cientificas_mx.scientists())
    names = [r.next()["name"] for _ in range(n)]
    assert len(set(names)) == n
    assert r.next()["name"] == names[0]                 # the next cycle starts again with the same order


def test_historical_scientists_and_badge():
    names = {p["name"] for p in cientificas_mx.scientists()}
    for who in ("Fausto de Elhuyar", "Luis Rivera Terrazas", "Paris Pişmiş", "Mario Molina Pasquel y Henríquez",
                "Matilde Montoya"):
        assert who in names or any(who.split()[0] in x and who.split()[-1] in x for x in names), who
    s = hecho_en_mexico.svg()
    assert "MÉXICO" in s and s.startswith("<svg")
