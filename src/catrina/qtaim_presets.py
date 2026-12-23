"""Quality presets of the QTAIM step (the Run QTAIM dialog and the input-file keyword %qtaim quality), with no
Qt dependence so that the cluster programs can read them."""

QUALITY_PRESETS = {
    "topology": {"label": "Topology only (fast)",
                 "help": "Critical points, molecular graph, maps and Laplacian critical points; no basin integration.",
                 "args": ["--stop-after", "topology"]},
    "standard": {"label": "Standard (certified)",
                 "help": "Production integration with the engine's adaptive, certified grids (recommended).",
                 "args": []},
    "fine": {"label": "Fine",
             "help": "Starts on a finer grid and allows two more refinement levels (slower).",
             "args": ["--grid-level", "7", "--grid-convergence-max-level", "11", "--grid-convergence-auto-extend"]},
}
