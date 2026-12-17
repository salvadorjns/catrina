"""Plot Studio figures (spectra with broadening, convergence, MD) and the GUI windows (offscreen Qt)."""
import json
import os

import numpy as np
import pytest

from catrina import plot_studio as ps

RES = {"history": [{"iteration": i, "energy": -76 - 1e-3 / i, "dE": (1e-3 / i if i > 1 else None),
                    "max_gradient": 10.0 ** (-i)} for i in range(1, 8)],
       "excited_states": {"energies_ev": [7.1, 9.3, 9.9], "oscillator_strengths": [0.05, 0.0, 0.11]},
       "geometry": {"frequencies_cm1": [1776.0, 4114.0, 4212.0], "ir_intensities_km_mol": [80.0, 20.0, 60.0],
                    "raman_activities_A4_amu": [5.0, 90.0, 40.0], "symbols": ["O", "H", "H"],
                    "coords_angstrom": [[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]],
                    "modes_cartesian": np.eye(9)[:, :3].tolist()},
       "md": {"dt_au": 10.0, "epot": [-76.0, -76.001, -76.002], "ekin": [0.002, 0.003, 0.004],
              "etot": [-75.998, -75.998, -75.998]}}


def test_broadening_preserves_area():
    g = np.linspace(-50, 50, 20001)
    y = ps.broaden([0.0], [1.0], g, 4.0)
    s = 4.0 / (2 * np.sqrt(2 * np.log(2)))
    assert abs(np.trapezoid(y, g) - s * np.sqrt(2 * np.pi)) < 1e-6 and abs(y.max() - 1) < 1e-6


@pytest.mark.parametrize("kind", ["uvvis", "ir", "raman", "convergence", "md"])
def test_cli_figures(tmp_path, kind):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(RES))
    out = tmp_path / f"{kind}.svg"
    assert ps.main([str(p), "--kind", kind, "--out", str(out), "--style", "journal-2col"]) == 0
    assert out.stat().st_size > 1000


def test_gui_windows(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from catrina.gui.plot_studio import PlotStudio
    from catrina.gui.vtk_view import VTKViewerWindow
    p = tmp_path / "r.json"
    p.write_text(json.dumps(RES))
    w = PlotStudio(); w.open(str(p))
    for k in range(len(w.KINDS)):
        w.kind.setCurrentIndex(k)
    assert w.export(str(tmp_path / "f.pdf"))
    v = VTKViewerWindow(offscreen=True)
    v.open_freq(str(p))
    assert v.mode.count() == 3
    png = v.save_png(str(tmp_path / "v.png"))
    assert png and os.path.getsize(png) > 1000
    app.processEvents()


@pytest.mark.parametrize("mode,kind", [("--panels", "uvvis"), ("--overlay", "ir"), ("--panels", "md")])
def test_multipanel_and_overlay_with_metadata(tmp_path, mode, kind):
    import hashlib
    from PIL import Image
    files = []
    for k in range(3):
        r = json.loads(json.dumps(RES))
        r["excited_states"]["energies_ev"] = [e + 0.2 * k for e in r["excited_states"]["energies_ev"]]
        p = tmp_path / f"r{k}.json"
        p.write_text(json.dumps(r))
        files.append(str(p))
    out = tmp_path / "fig.png"
    assert ps.main(files + ["--kind", kind, mode, "--labels", "a,b,c", "--out", str(out)]) == 0
    meta = json.loads((tmp_path / "fig.png.meta.json").read_text())
    assert [i["sha256"] for i in meta["inputs"]] == [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files]
    assert meta["settings"]["mode"] == mode[2:] and meta["settings"]["labels"] == ["a", "b", "c"]
    assert meta["software"]["matplotlib"] and meta["axes"]["x"]
    if kind in ("uvvis", "ir", "raman"):
        assert meta["spectrum_treatment"]["fwhm"] > 0 and meta["spectrum_treatment"]["frequency_scale_factor"] == 1.0
    im = Image.open(out)
    assert json.loads(im.text["Description"]) == meta and im.text["Software"].startswith("CATRINA Plot Studio")
    if mode == "--panels":
        assert im.size[1] > im.size[0] * 0.6                      # stacked panels are taller than one panel


def test_pdf_metadata(tmp_path):
    p = tmp_path / "r.json"; p.write_text(json.dumps(RES))
    out = tmp_path / "f.pdf"
    assert ps.main([str(p), "--kind", "uvvis", "--out", str(out)]) == 0
    raw = out.read_bytes()
    assert b"CATRINA Plot Studio" in raw and (tmp_path / "f.pdf.meta.json").exists()
