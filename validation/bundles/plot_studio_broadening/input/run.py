"""Plot Studio spectral broadening: area and height of a Gaussian line."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from catrina import plot_studio as ps
g = np.linspace(-50, 50, 20001)
y = ps.broaden([0.0], [1.0], g, 4.0)
s = 4.0 / (2 * np.sqrt(2 * np.log(2)))
area = float(np.trapezoid(y, g))
fig = ps.plot_spectrum({"geometry": {"frequencies_cm1": [1600.0, 3700.0], "ir_intensities_km_mol": [50.0, 20.0]}}, "ir")
ps.save(fig, "ir.svg")
emit("unit Gaussian line, FWHM 4", "area and peak height", {"area": area, "height": float(y.max())},
     {"values": {"area": s * np.sqrt(2 * np.pi), "height": 1.0}, "source": "analytic Gaussian", "independence": "E3: analytic"},
     [{"name": "area", "value": area, "reference": s * np.sqrt(2 * np.pi), "tol": 1e-6, "unit": "1"},
      {"name": "height", "value": float(y.max()), "reference": 1.0, "tol": 1e-9, "unit": "1"}])
