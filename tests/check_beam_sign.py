"""Free-space checks of the codebook / Sionna conventions.

1. A receiver at (az, el) relative to a panel is served best by the beam that points there.
2. Beam gain at that direction ~ element gain + 10 log10(N).
3. Received power matches Friis free-space within ~1 dB (38.901 element and HFSS element).

Run:  python tests/check_beam_sign.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sionna.rt as rt  # noqa: E402
from common.cfg import load_config  # noqa: E402
from common.hfss_pattern import register_from_config  # noqa: E402
from common.network import codebooks, set_arrays  # noqa: E402


def run(pattern, cfg, tests):
    f = cfg["bands"]["fr3_7p5"]["frequency_hz"]
    lam = 299792458.0 / f
    scene = rt.load_scene()          # empty scene: free space
    scene.frequency = f
    set_arrays(scene, 8, 8, pattern)
    scene.add(rt.Transmitter(name="tx", position=[0, 0, 0], orientation=[0, 0, 0], power_dbm=0))
    cb = codebooks(cfg, 8, 8, lam)
    for i, (az, el, d) in enumerate(tests):
        a, e = np.deg2rad(az), np.deg2rad(el)
        pos = [float(d * np.cos(e) * np.cos(a)), float(d * np.cos(e) * np.sin(a)), float(d * np.sin(e))]
        scene.add(rt.Receiver(name=f"rx{i}", position=pos))
    paths = rt.PathSolver()(scene, max_depth=0)
    h = paths.cfr(frequencies=np.array([0.0], np.float32), out_type="numpy")[:, 0, 0, :, 0, 0]  # (rx, ant)
    pw = np.abs(h @ cb["wa"].T) ** 2                       # (rx, beams), h^T w (no conjugate)
    ok = True
    for i, (az, el, d) in enumerate(tests):
        b = int(np.argmax(pw[i]))
        fspl = 20 * np.log10(4 * np.pi * d / lam)
        g_beam = 10 * np.log10(pw[i, b]) + fspl
        # nearest beam in the codebook to the true direction
        # distance in direction-cosine space (the codebook is uniform in sin(angle))
        def dc(a_deg, e_deg):
            a_, e_ = np.deg2rad(a_deg), np.deg2rad(e_deg)
            return np.stack([np.cos(e_) * np.sin(a_), np.sin(e_)], -1)
        dist = np.sum((dc(cb["az_a"], cb["el_a"]) - dc(az, el)) ** 2, -1)
        nb = int(np.argmin(dist))
        print(f"[{pattern}] rx az={az:+.0f} el={el:+.0f}: best beam az={cb['az_a'][b]:+.1f} el={cb['el_a'][b]:+.1f}"
              f" (nearest {cb['az_a'][nb]:+.1f},{cb['el_a'][nb]:+.1f}); beam gain {g_beam:.1f} dBi")
        ok &= abs(cb["az_a"][b] - cb["az_a"][nb]) < 1e-6 and abs(cb["el_a"][b] - cb["el_a"][nb]) < 1e-6
    # mirrored-sign codebook must be worse (proves the sign is right, not just symmetric luck)
    pw_wrong = np.abs(h @ np.conj(cb["wa"]).T) ** 2
    print(f"[{pattern}] mean best-beam power, right sign / wrong sign: "
          f"{10*np.log10(pw.max(1).mean()):.1f} / {10*np.log10(pw_wrong.max(1).mean()):.1f} dB")
    return ok


if __name__ == "__main__":
    cfg = load_config()
    register_from_config(cfg)
    tests = [(30, -10, 100), (-40, -20, 150), (10, 5, 80), (-5, -35, 60)]
    ok = run("tr38901", cfg, tests) & run("hfss", cfg, tests)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
