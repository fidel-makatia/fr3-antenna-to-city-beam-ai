"""Probe how far-field data comes back from PyAEDT 1.11 (on the solved smoke project)."""
from pathlib import Path

import numpy as np
from ansys.aedt.core import Hfss

WORK = Path.home() / "hfss_p1"
hfss = Hfss(project=str(WORK / "smoke.aedt"), design="smoke", version="2025.2", non_graphical=True,
            new_desktop=True, close_on_exit=True)
try:
    d = hfss.post.get_solution_data(expressions=["dB(S(P1,P1))"], setup_sweep_name="Setup1 : Sweep")
    f, s = d.get_expression_data("dB(S(P1,P1))")
    i = int(np.argmin(s))
    print("S11 min", s[i], "at", f[i], "| sweep shape", np.shape(f), np.shape(s))
    ff = hfss.insert_infinite_sphere(phi_start=-180, phi_stop=176, phi_step=4, theta_start=0, theta_stop=180,
                                     theta_step=4, name="ff4")
    sd = hfss.post.get_solution_data(expressions=["rETheta", "rEPhi"], setup_sweep_name="Setup1 : LastAdaptive",
                                     report_category="Far Fields", context="ff4",
                                     variations={"Theta": ["All"], "Phi": ["All"], "Freq": ["7.5GHz"]},
                                     primary_sweep_variable="Theta")
    print("primary", sd.primary_sweep, "intrinsics keys", list(sd.intrinsics.keys()))
    for formula in ("real", "imag"):
        sw, v = sd.get_expression_data("rETheta", formula=formula)
        print(formula, np.shape(sw), np.shape(v), np.asarray(sw)[:3], np.asarray(v)[:3])
    print("full_matrix_real_imag type", type(sd.full_matrix_real_imag))
    try:
        fr = sd.full_matrix_real_imag
        print([type(x) for x in fr], {k: np.shape(v) for k, v in fr[0].items()} if isinstance(fr[0], dict) else np.shape(fr[0]))
    except Exception as e:  # noqa: BLE001
        print("full matrix err", e)
finally:
    hfss.release_desktop(close_projects=True, close_desktop=True)
