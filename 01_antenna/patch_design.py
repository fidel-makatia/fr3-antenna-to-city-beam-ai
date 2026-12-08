"""Starting dimensions for the HFSS patch element (transmission-line model, Balanis ch. 14).

These are a first guess only: HFSS (probe position, aperture coupling, dual-slant feed,
the array environment and the radome) will move the resonance; tune in HFSS.

Run:  python 01_antenna/patch_design.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import save_json  # noqa: E402

C0 = 299_792_458.0


def patch(f0_hz: float, eps_r: float, h_m: float):
    w = C0 / (2 * f0_hz) * np.sqrt(2 / (eps_r + 1))
    eps_eff = (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 12 * h_m / w) ** -0.5
    dl = 0.412 * h_m * ((eps_eff + 0.3) * (w / h_m + 0.264)) / ((eps_eff - 0.258) * (w / h_m + 0.8))
    l_eff = C0 / (2 * f0_hz * np.sqrt(eps_eff))
    l = l_eff - 2 * dl
    return dict(W_mm=w * 1e3, L_mm=l * 1e3, eps_eff=eps_eff, dL_mm=dl * 1e3)


if __name__ == "__main__":
    f0 = 7.5e9
    lam = C0 / f0
    out = {"f0_GHz": f0 / 1e9, "lambda0_mm": lam * 1e3, "spacing_half_lambda_mm": lam / 2 * 1e3,
           "array_aperture_8x8_mm": 8 * lam / 2 * 1e3, "substrates": {}}
    for name, er, h in [("RO4350B_0.508mm", 3.66, 0.508e-3),
                        ("RO4350B_0.762mm", 3.66, 0.762e-3),
                        ("RO4003C_0.813mm", 3.55, 0.813e-3)]:
        out["substrates"][name] = patch(f0, er, h)
    for k, v in out.items():
        print(k, v)
    print("\nNote: W must stay below the lambda/2 element spacing; if not, use a higher-eps substrate or a narrower patch.")
    save_json(out, "01_antenna/patch_start_dimensions.json")
