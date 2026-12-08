"""Sanity checks for the element pattern used in Sionna, and the antenna figure.

- peak gain, half-power beamwidths (azimuth / elevation cuts), efficiency
- the pattern Sionna evaluates (Dr.Jit interpolation) matches the table at boresight
- 38.901 element vs HFSS element (with / without radome) cuts
- 8x8 array factor x element pattern at 0 / 30 / 60 deg scan (cross-check also in MATLAB)

Run:  python 01_antenna/check_pattern.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mitsuba as mi  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sionna.rt  # noqa: E402,F401  (sets the Mitsuba variant)
from common.cfg import load_config, p, save_json  # noqa: E402
from common.hfss_pattern import HfssPattern, radiated_fraction, register_from_config  # noqa: E402
from common.plotstyle import ACCENT, GREY, DARK, style, watermark  # noqa: E402


def tr38901_gain_db(th, ph):
    a_v = -np.minimum(12 * ((th - np.pi / 2) / np.deg2rad(65)) ** 2, 30)
    a_h = -np.minimum(12 * (ph / np.deg2rad(65)) ** 2, 30)
    return -np.minimum(-(a_v + a_h), 30) + 8


def hpbw(angles_deg, g_db):
    pk = g_db.max()
    above = angles_deg[g_db >= pk - 3]
    return float(above.max() - above.min())


def main():
    cfg = load_config()
    style()
    fn = register_from_config(cfg)
    pat_radome = fn
    a = cfg["antenna"]
    if a["placeholder"]:
        noradome_csv = p("01_antenna/hfss/element_pattern_7p5GHz_noradome_PLACEHOLDER.csv")
        pat_bare = HfssPattern(noradome_csv, a["efficiency"] / 10 ** (-0.6 / 10)) if noradome_csv.exists() else None
    else:
        noradome_csv = p("01_antenna/hfss/element_pattern_7p5GHz_noradome.csv")
        pat_bare = (HfssPattern(noradome_csv, a.get("efficiency", 1.0), a.get("normalisation", "efficiency"),
                                a.get("input_power_w", 1.0)) if noradome_csv.exists() else None)

    report = {"placeholder": cfg["antenna"]["placeholder"]}
    az = np.arange(-180, 180.5, 0.5)
    el = np.arange(-90, 90.5, 0.5)

    def cut_db(pat, which):
        if which == "az":
            th = np.full_like(az, 90.0); ph = az
        else:
            th = 90.0 - el; ph = np.zeros_like(el)
        ct, cp = pat(mi.Float(np.deg2rad(th)), mi.Float(np.deg2rad(ph)))
        g = (np.array(ct.real) ** 2 + np.array(ct.imag) ** 2 + np.array(cp.real) ** 2 + np.array(cp.imag) ** 2)
        return 10 * np.log10(g + 1e-12)

    for name, pat in [("radome", pat_radome), ("no_radome", pat_bare)]:
        if pat is None:
            continue
        g_az, g_el = cut_db(pat, "az"), cut_db(pat, "el")
        i0 = np.argmin(np.abs(az))
        tab_peak = 10 * np.log10((np.abs(pat.et) ** 2 + np.abs(pat.ep) ** 2).max())
        report[name] = {
            "peak_gain_dBi_table": round(float(tab_peak), 2),
            "boresight_gain_dBi_sionna": round(float(g_az[i0]), 2),
            "hpbw_az_deg": hpbw(az, g_az), "hpbw_el_deg": hpbw(el, g_el),
            "efficiency_from_table": round(radiated_fraction(pat.thetas, pat.phis, pat.et, pat.ep), 3),
            "front_to_back_dB": round(float(g_az[i0] - g_az[np.argmin(np.abs(np.abs(az) - 180))]), 1),
        }
    g38 = tr38901_gain_db(np.full_like(az, np.pi / 2), np.deg2rad(az))
    report["tr38901"] = {"peak_gain_dBi": 8.0, "hpbw_az_deg": hpbw(az, g38), "hpbw_el_deg": 65.0}
    for k, v in report.items():
        print(k, v)
    save_json(report, "01_antenna/pattern_report.json")

    # ---- figure: element cuts + scanned array
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axs[0]
    ax.plot(az, g38, color=GREY, lw=1.6, ls="--", label="3GPP 38.901 element")
    if pat_bare is not None:
        ax.plot(az, cut_db(pat_bare, "az"), color=DARK, lw=1.4, label="Patch element, no radome")
    ax.plot(az, cut_db(pat_radome, "az"), color=ACCENT, lw=2.0, label="Patch element + radome")
    ax.set(xlim=(-180, 180), ylim=(-30, 12), xlabel="Azimuth (deg)", ylabel="Gain (dBi)", title="Element pattern, horizontal cut")
    ax.legend(loc="lower center")

    ax = axs[1]
    g38e = tr38901_gain_db(np.deg2rad(90 - el), np.zeros_like(el))
    ax.plot(el, g38e, color=GREY, lw=1.6, ls="--", label="3GPP 38.901 element")
    if pat_bare is not None:
        ax.plot(el, cut_db(pat_bare, "el"), color=DARK, lw=1.4, label="Patch element, no radome")
    ax.plot(el, cut_db(pat_radome, "el"), color=ACCENT, lw=2.0, label="Patch element + radome")
    ax.set(xlim=(-90, 90), ylim=(-30, 12), xlabel="Elevation (deg)", ylabel="Gain (dBi)", title="Element pattern, vertical cut")
    ax.legend(loc="lower center")

    # array factor (8 columns, lambda/2) x element, horizontal cut
    ax = axs[2]
    n = np.arange(8)
    shades = [DARK, ACCENT, GREY]
    for s, scan in enumerate([0, 30, 60]):
        u = np.sin(np.deg2rad(az)) - np.sin(np.deg2rad(scan))
        af = np.abs(np.exp(1j * np.pi * np.outer(u, n)).sum(1)) ** 2 / 8      # 8 columns
        af_db = 10 * np.log10(af + 1e-12) + 10 * np.log10(8)                  # + 8 rows (broadside in elevation)
        tot = af_db + cut_db(pat_radome, "az")
        ax.plot(az, tot, color=shades[s], lw=1.8, label=f"Scan {scan} deg")
    ax.set(xlim=(-90, 90), ylim=(-10, 28), xlabel="Azimuth (deg)", ylabel="Gain (dBi)", title="8x8 array, element x array factor")
    ax.legend(loc="lower center")
    src = "analytic placeholder" if cfg["antenna"]["placeholder"] else "Ansys HFSS embedded element, 5x5 array"
    fig.suptitle(f"7.5 GHz patch array (simulated: {src})", x=0.01, ha="left", fontsize=13, fontweight="bold")
    if cfg["antenna"]["placeholder"]:
        watermark(fig)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(p(f"06_figures/fig1_antenna.{ext}"), dpi=180)
    print("saved 06_figures/fig1_antenna.png")


if __name__ == "__main__":
    main()
