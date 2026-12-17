#!/usr/bin/env python3
"""Turn SUITE_DIR/validation_report.json (from check_suite.py) into a LaTeX table.

usage: python3 report_to_tex.py SUITE_DIR > results.tex
"""
import json, sys
from pathlib import Path


def num(ck, key="value"):
    """Formatted value of one check ('--' when the check was not run)."""
    if not ck:
        return "--"
    v = ck.get(key)
    mark = "" if ck.get("pass") else r"$^{\times}$"
    if isinstance(v, float):
        return f"{v:.1e}{mark}".replace("e-0", "e-").replace("e+0", "e+")
    return ("ok" if ck.get("pass") else "fail") + mark


def main():
    rep = json.loads((Path(sys.argv[1]) / "validation_report.json").read_text())
    print(r"\begin{tabular}{lllllll}")
    print(r"\toprule")
    print(r"molecule & status & closure & $\max\lvert L(A)\rvert$ & topology & equiv. & LI/DI rule\\")
    print(r"\midrule")
    for r in rep["molecules"]:
        c = r["checks"]
        status = r["status"].replace("_", r"\_")
        print(f"{r['name']} & {status} & {num(c.get('B_closure'))} & {num(c.get('C_laplacian'))} & "
              f"{num(c.get('D_topology'), 'x')} & {num(c.get('E_equivalence'))} & {num(c.get('F_LI_DI_sum_rule'))}\\\\")
    print(r"\midrule")
    for v in rep["variants"]:
        res = v.get("H_rotation") or v.get("J_breit_effect")
        txt = "--" if not res else (f"$\\max\\lvert\\Delta q\\rvert$={res['max_dq']:.1e}, "
                                    f"$\\max\\lvert\\Delta\\rho_{{\\rm BCP}}\\rvert$={res['max_drho_bcp']:.1e}")
        print(f"{v['name'].replace('_', chr(92) + '_')} & {v['status'].replace('_', chr(92) + '_')} & \\multicolumn{{5}}{{l}}{{{txt}}}\\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
