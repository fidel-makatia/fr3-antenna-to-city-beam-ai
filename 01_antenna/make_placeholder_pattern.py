"""Write an ANALYTIC PLACEHOLDER far-field table in the HFSS export format.

!!! This is NOT an HFSS result. !!!
It lets the whole pipeline run before the real HFSS export exists. It models a
probe-fed rectangular patch (cavity / two-slot model) on a finite ground plane,
plus a crude radome (insertion loss, angular ripple, small squint).
Replace the CSV with the real HFSS export (01_antenna/HFSS_GUIDE.md) and set
`antenna.placeholder: false` in config.yaml. Every figure made from the placeholder
is watermarked "PLACEHOLDER PATTERN".

Frame of the written table = Sionna antenna frame: boresight +x, z up, vertical polarisation.
Run:  python 01_antenna/make_placeholder_pattern.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import load_config, p  # noqa: E402

C0 = 299_792_458.0


def patch_field_patch_frame(th, ph, k0, w, l, back_db=-18.0):
    """E_theta, E_phi in the patch frame (z = normal, x = resonant length / E-plane)."""
    upper = th <= np.pi / 2
    th_m = np.where(upper, th, np.pi - th)           # mirror shape into the back hemisphere
    u = k0 * w / 2 * np.sin(th_m) * np.sin(ph)
    v = k0 * l / 2 * np.sin(th_m) * np.cos(ph)
    sinc = np.sinc(u / np.pi)
    et = sinc * np.cos(v) * np.cos(ph)
    ep = -sinc * np.cos(v) * np.cos(th_m) * np.sin(ph)
    # finite-ground envelope: about -12 dB at grazing, smooth roll-off to the back lobe
    back = 10 ** (back_db / 20)
    graze = 0.25
    env_up = graze + (1 - graze) * np.cos(th_m)
    env_back = back + (graze - back) * np.exp(-((th - np.pi / 2) / np.deg2rad(18)) ** 2)
    scale = np.where(upper, env_up, env_back)
    return et * scale, ep * scale


def sionna_dirs(th_s, ph_s):
    return np.stack([np.sin(th_s) * np.cos(ph_s), np.sin(th_s) * np.sin(ph_s), np.cos(th_s)], -1)


def field_in_sionna_frame(th_s, ph_s, k0, w, l, squint_deg=0.0, ripple=0.0, loss_db=0.0):
    d = sionna_dirs(th_s, ph_s)
    # radome squint: evaluate the element at a direction rotated by `squint` in elevation
    a = np.deg2rad(squint_deg)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    d_eval = d @ ry.T
    # patch frame: z_p = x_s, x_p = z_s, y_p = -y_s
    dp = np.stack([d_eval[..., 2], -d_eval[..., 1], d_eval[..., 0]], -1)
    thp = np.arccos(np.clip(dp[..., 2], -1, 1))
    php = np.arctan2(dp[..., 1], dp[..., 0])
    etp, epp = patch_field_patch_frame(thp, php, k0, w, l)
    th_hat = np.stack([np.cos(thp) * np.cos(php), np.cos(thp) * np.sin(php), -np.sin(thp)], -1)
    ph_hat = np.stack([-np.sin(php), np.cos(php), np.zeros_like(php)], -1)
    e_p = etp[..., None] * th_hat + epp[..., None] * ph_hat
    e_s = np.stack([e_p[..., 2], -e_p[..., 1], e_p[..., 0]], -1)
    th_hat_s = np.stack([np.cos(th_s) * np.cos(ph_s), np.cos(th_s) * np.sin(ph_s), -np.sin(th_s)], -1)
    ph_hat_s = np.stack([-np.sin(ph_s), np.cos(ph_s), np.zeros_like(ph_s)], -1)
    et = np.sum(e_s * th_hat_s, -1)
    ep = np.sum(e_s * ph_hat_s, -1)
    off = np.arccos(np.clip(d[..., 0], -1, 1))     # angle off boresight
    # ripple is zero at boresight and grows off-axis (multiple reflections inside the radome)
    rad = 10 ** (-loss_db / 20) * (1 + ripple * np.sin(5 * off)) * np.exp(1j * 0.3 * ripple * np.sin(3 * off))
    return et * rad, ep * rad


def write(csv_path, th_deg, ph_deg, et, ep):
    tt, pp = np.meshgrid(th_deg, ph_deg, indexing="ij")
    df = pd.DataFrame({
        "Phi[deg]": pp.ravel(), "Theta[deg]": tt.ravel(),
        "re(rETheta) [V]": et.real.ravel(), "im(rETheta) [V]": et.imag.ravel(),
        "re(rEPhi) [V]": ep.real.ravel(), "im(rEPhi) [V]": ep.imag.ravel(),
    })
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


if __name__ == "__main__":
    cfg = load_config()
    f0 = cfg["bands"]["fr3_7p5"]["frequency_hz"]
    k0 = 2 * np.pi * f0 / C0
    w, l = 13.1e-3, 9.9e-3       # from patch_design.py (RO4350B 0.762 mm), rounded
    th = np.arange(0, 180.0 + 1e-9, 2.0)
    ph = np.arange(-180, 180.0, 2.0)
    tt, pp = np.meshgrid(np.deg2rad(th), np.deg2rad(ph), indexing="ij")

    et0, ep0 = field_in_sionna_frame(tt, pp, k0, w, l)
    write(p("01_antenna/hfss/element_pattern_7p5GHz_noradome_PLACEHOLDER.csv"), th, ph, et0, ep0)
    # radome loss is carried by `antenna.efficiency` in config.yaml, so loss_db = 0 here
    et1, ep1 = field_in_sionna_frame(tt, pp, k0, w, l, squint_deg=2.0, ripple=0.08, loss_db=0.0)
    out = p(cfg["antenna"]["hfss_far_field_csv"])
    write(out, th, ph, et1, ep1)
    print("Wrote PLACEHOLDER patterns:\n ", out)
