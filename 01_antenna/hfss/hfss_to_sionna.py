"""Convert the HFSS embedded far fields into the Sionna antenna frame and write the CSVs the pipeline reads.

Calibration: HFSS reports the centre port's peak RealizedGainTotal (1 W incident on that port, all other
ports terminated in 50 ohm). All ports' rE are scaled by the same factor, so |c|^2 = realized gain.
Realized gain therefore includes mismatch, ohmic / dielectric loss and power coupled into neighbours.

Frames: HFSS x = up (E-plane), HFSS z = boresight, HFSS y = -Sionna y.  Sionna: x = boresight, z = up.

Writes
  01_antenna/hfss/element_pattern_7p5GHz_radome.csv    (centre element, with radome)   <- used by Sionna
  01_antenna/hfss/element_pattern_7p5GHz_noradome.csv  (centre element, bare)
  01_antenna/hfss/export/{design}_calibrated.npz        (all ports, HFSS frame, |c|^2 = realized gain)
Run:  python 01_antenna/hfss/hfss_to_sionna.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
EXPORT = HERE / "export"
ETA0 = 376.730313668


def calibrate(d):
    et, ep = d["Et"], d["Ep"]
    n = et.shape[0]
    c = n // 2
    u = np.abs(et[c]) ** 2 + np.abs(ep[c]) ** 2
    s = np.sqrt(float(d["centre_realized_gain_peak"]) / u.max())
    return et * s, ep * s


def to_cartesian(th_deg, ph_deg, et, ep):
    th, ph = np.deg2rad(th_deg)[:, None], np.deg2rad(ph_deg)[None, :]
    th_hat = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th) * np.ones_like(ph)], -1)
    ph_hat = np.stack([-np.sin(ph) * np.ones_like(th), np.cos(ph) * np.ones_like(th), np.zeros_like(th * ph)], -1)
    return et[..., None] * th_hat + ep[..., None] * ph_hat         # (nt, np, 3) complex, HFSS frame


def interpolator(th_deg, ph_deg, vec):
    """Periodic-in-phi interpolator of a complex Cartesian field."""
    ph_ext = np.r_[ph_deg, ph_deg[0] + 360.0]
    v_ext = np.concatenate([vec, vec[:, :1]], axis=1)
    fs = [RegularGridInterpolator((th_deg, ph_ext), part, method="linear")
          for part in (v_ext.real, v_ext.imag)]
    return lambda pts: fs[0](pts) + 1j * fs[1](pts)


def sionna_grid_field(th_h, ph_h, et, ep, step=2.0):
    """Sample the HFSS-frame pattern on a Sionna-frame (theta, phi) grid; return Sionna E_theta, E_phi."""
    vec = to_cartesian(th_h, ph_h, et, ep)
    f = interpolator(th_h, ph_h, vec)
    th_s = np.arange(0, 180 + 1e-9, step)
    ph_s = np.arange(-180, 180, step)
    T, P = np.meshgrid(np.deg2rad(th_s), np.deg2rad(ph_s), indexing="ij")
    d_s = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    d_h = np.stack([d_s[..., 2], -d_s[..., 1], d_s[..., 0]], -1)            # HFSS = (z_s, -y_s, x_s)
    th_hd = np.rad2deg(np.arccos(np.clip(d_h[..., 2], -1, 1)))
    ph_hd = np.rad2deg(np.arctan2(d_h[..., 1], d_h[..., 0]))
    ph_hd = (ph_hd - ph_h[0]) % 360.0 + ph_h[0]
    v_h = f(np.stack([th_hd.ravel(), ph_hd.ravel()], -1)).reshape(T.shape + (3,))
    v_s = np.stack([v_h[..., 2], -v_h[..., 1], v_h[..., 0]], -1)            # back to Sionna axes
    th_hat = np.stack([np.cos(T) * np.cos(P), np.cos(T) * np.sin(P), -np.sin(T)], -1)
    ph_hat = np.stack([-np.sin(P), np.cos(P), np.zeros_like(P)], -1)
    return th_s, ph_s, np.sum(v_s * th_hat, -1), np.sum(v_s * ph_hat, -1)


def write_csv(path, th, ph, et, ep):
    k = np.sqrt(ETA0 / (2 * np.pi))          # rE such that 2*pi*|rE|^2/(eta0*1W) = |c|^2
    tt, pp = np.meshgrid(th, ph, indexing="ij")
    pd.DataFrame({"Phi[deg]": pp.ravel(), "Theta[deg]": tt.ravel(),
                  "re(rETheta) [V]": (k * et).real.ravel(), "im(rETheta) [V]": (k * et).imag.ravel(),
                  "re(rEPhi) [V]": (k * ep).real.ravel(), "im(rEPhi) [V]": (k * ep).imag.ravel()}).to_csv(path, index=False)


def main():
    for design, out in (("array_radome", "element_pattern_7p5GHz_radome.csv"),
                        ("array_bare", "element_pattern_7p5GHz_noradome.csv")):
        f = EXPORT / f"{design}_farfield.npz"
        if not f.exists():
            print("missing", f)
            continue
        d = np.load(f)
        et, ep = calibrate(d)
        np.savez_compressed(EXPORT / f"{design}_calibrated.npz", theta=d["theta"], phi=d["phi"], Et=et, Ep=ep,
                            centres=d["centres"])
        c = et.shape[0] // 2
        th, ph, ets, eps = sionna_grid_field(d["theta"], d["phi"], et[c], ep[c])
        write_csv(HERE / out, th, ph, ets, eps)
        g = np.abs(ets) ** 2 + np.abs(eps) ** 2
        i = np.unravel_index(np.argmax(g), g.shape)
        j0 = int(np.argmin(np.abs(ph)))
        print(f"{design}: peak realized gain {10*np.log10(g.max()):.2f} dBi at theta={th[i[0]]:.0f}, phi={ph[i[1]]:.0f} "
              f"(Sionna frame); boresight {10*np.log10(g[45, j0]):.2f} dBi -> {out}")


if __name__ == "__main__":
    main()
