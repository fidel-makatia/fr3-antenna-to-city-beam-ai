"""HFSS figures (full-wave 5x5 array, AEDT 2025 R2). Everything here comes from the HFSS solve; nothing analytic.

figA_hfss_s11            centre element: passive S11 (others terminated) and active S11 at broadside, bare vs radome
figB_hfss_patterns       embedded element cuts (bare / radome / 3GPP 38.901) + full-wave scanned beams of the 5x5
figC_hfss_scan           active reflection coefficient of the centre element vs scan angle (azimuth / elevation)
figD_hfss_coupling       |S(centre, n)| across the array
figE_hfss_3d             3D realized-gain beams of the 5x5 array: broadside and steered
hero_antenna             one-image summary for LinkedIn

Mounted orientation: HFSS x = up, HFSS z = boresight, horizontal = HFSS y (Sionna y = -HFSS y).
Run:  python 06_figures/hfss_figures.py
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "01_antenna" / "hfss"))
from common.plotstyle import ACCENT, DARK, GREY, LIGHT, caption, style  # noqa: E402
from hfss_to_sionna import interpolator, to_cartesian  # noqa: E402

EXPORT = ROOT / "01_antenna" / "hfss" / "export"
F0 = 7.5e9
K = 2 * np.pi * F0 / 299_792_458.0 / 1000.0      # rad per mm
CMAP = LinearSegmentedColormap.from_list("acc", ["#FFF7ED", "#FDBA74", ACCENT, "#431407"])
SRC = "Ansys HFSS 2025 R2 full-wave simulation, 5x5 probe-fed patches, RO4350B 1.524 mm, lambda/2 pitch. Simulation, not measured."


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(ROOT / "06_figures" / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("saved", name)


# ----------------------------------------------------------------------------- data
def load(design):
    d = np.load(EXPORT / f"{design}_calibrated.npz")
    raw = np.load(EXPORT / f"{design}_farfield.npz")
    vec = np.stack([to_cartesian(d["theta"], d["phi"], d["Et"][n], d["Ep"][n]) for n in range(d["Et"].shape[0])])
    return {"theta": d["theta"], "phi": d["phi"], "vec": vec, "centres": d["centres"], "raw": raw}


def read_touchstone(path):
    """Return freqs [Hz], S [F, N, N] complex, port names in file order (HFSS Touchstone, any format)."""
    txt = Path(path).read_text(errors="ignore").splitlines()
    names = {}
    fmt, unit = "MA", "GHZ"
    nums = []
    for line in txt:
        m = re.match(r"!\s*Port\[(\d+)\]\s*=\s*(\S+)", line)
        if m:
            names[int(m.group(1))] = m.group(2).split(":")[0]
            continue
        if line.startswith("#"):
            t = line[1:].upper().split()
            unit = t[0]
            fmt = t[2]
            continue
        line = line.split("!")[0].strip()
        if line:
            nums += [float(x) for x in line.split()]
    n = len(names) if names else int(round(np.sqrt((len(nums)) / 1)))
    rec = 1 + 2 * n * n
    arr = np.array(nums).reshape(-1, rec)
    scale = {"HZ": 1, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}[unit]
    f = arr[:, 0] * scale
    a, b = arr[:, 1::2].reshape(-1, n, n), arr[:, 2::2].reshape(-1, n, n)
    if fmt == "RI":
        s = a + 1j * b
    elif fmt == "MA":
        s = a * np.exp(1j * np.deg2rad(b))
    else:   # DB
        s = 10 ** (a / 20) * np.exp(1j * np.deg2rad(b))
    order = [names[i + 1] for i in range(n)] if names else [f"P{i+1}" for i in range(n)]
    return f, s, order


def dir_hfss(az_deg, el_deg):
    """Mounted (Sionna) azimuth / elevation -> unit vector in the HFSS frame."""
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    ds = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el) * np.ones_like(az)], -1)
    return np.stack([ds[..., 2], -ds[..., 1], ds[..., 0]], -1)


def weights(centres, az, el, sign):
    d = dir_hfss(np.array(az), np.array(el))
    r = np.c_[centres, np.zeros(len(centres))]
    w = np.exp(sign * 1j * K * (r @ d))
    return w / np.sqrt(len(w))


def beam_gain_on_grid(D, w):
    v = np.tensordot(w, D["vec"], axes=(0, 0))          # (nt, np, 3)
    return np.sum(np.abs(v) ** 2, -1)


def gain_at(D, w, dirs_h):
    th = np.rad2deg(np.arccos(np.clip(dirs_h[..., 2], -1, 1)))
    ph = np.rad2deg(np.arctan2(dirs_h[..., 1], dirs_h[..., 0]))
    ph = (ph - D["phi"][0]) % 360 + D["phi"][0]
    v = np.tensordot(w, D["vec"], axes=(0, 0))
    f = interpolator(D["theta"], D["phi"], v)
    out = f(np.stack([th.ravel(), ph.ravel()], -1))
    return np.sum(np.abs(out) ** 2, -1).reshape(th.shape)


def steering_sign(D):
    """Pick the phase convention that actually steers the beam to the target (checked, not assumed)."""
    target = dir_hfss(np.array([30.0]), np.array([0.0]))
    g = {s: gain_at(D, weights(D["centres"], 30.0, 0.0, s), target)[0] for s in (+1, -1)}
    s = max(g, key=g.get)
    print(f"steering sign {s:+d} (gain toward 30 deg: {10*np.log10(g[s]):.1f} vs {10*np.log10(g[-s]):.1f} dBi)")
    return s


def tr38901_db(az, el):
    a_v = -np.minimum(12 * (el / 65.0) ** 2, 30)
    a_h = -np.minimum(12 * (az / 65.0) ** 2, 30)
    return -np.minimum(-(a_v + a_h), 30) + 8


# ----------------------------------------------------------------------------- figures
def fig_s11(designs):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axvspan(7.4, 7.6, color=LIGHT, label="200 MHz channel")
    styles = {"array_bare": (DARK, "Bare array"), "array_radome": (ACCENT, "With radome")}
    for name, D in designs.items():
        col, lab = styles[name]
        raw = D["raw"]
        ax.plot(np.asarray(raw["f_s11"], float), raw["s11_centre_db"], color=col, lw=2.2,
                label=f"{lab}: centre element, neighbours terminated")
        f, S, order = read_touchstone(EXPORT / f"{name}.s25p")
        c = order.index(str(raw["ports"][len(raw["ports"]) // 2]))
        act = 20 * np.log10(np.abs(S[:, c, :].sum(1)))           # broadside: all ports equal amplitude / phase
        ax.plot(f / 1e9, act, color=col, lw=1.6, ls="--", label=f"{lab}: active S11, broadside beam")
    ax.axhline(-10, color=GREY, lw=1, ls=":")
    ax.set(xlabel="Frequency (GHz)", ylabel="Reflection (dB)", ylim=(-35, 0), xlim=(6.5, 8.5),
           title="Matching of the centre element (HFSS, 5x5 array)")
    ax.legend(loc="lower left", fontsize=9)
    caption(fig, SRC)
    fig.tight_layout()
    save(fig, "figA_hfss_s11")


def fig_patterns(designs, sign):
    az = np.arange(-90, 90.5, 0.5)
    el = np.arange(-90, 90.5, 0.5)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for name, col, lab in (("array_bare", DARK, "HFSS element, bare"), ("array_radome", ACCENT, "HFSS element + radome")):
        if name not in designs:
            continue
        D = designs[name]
        e = np.zeros(D["vec"].shape[0]); e[len(e) // 2] = 1.0
        g_az = gain_at(D, e, dir_hfss(az, np.zeros_like(az)))
        g_el = gain_at(D, e, dir_hfss(np.zeros_like(el), el))
        axs[0].plot(az, 10 * np.log10(g_az), color=col, lw=2.2, label=lab)
        axs[1].plot(el, 10 * np.log10(g_el), color=col, lw=2.2, label=lab)
    axs[0].plot(az, tr38901_db(az, 0), color=GREY, ls="--", lw=1.6, label="3GPP 38.901 model")
    axs[1].plot(el, tr38901_db(0, el), color=GREY, ls="--", lw=1.6, label="3GPP 38.901 model")
    axs[0].set(xlabel="Azimuth (deg)", ylabel="Realized gain (dBi)", ylim=(-20, 12), title="Embedded element, horizontal cut")
    axs[1].set(xlabel="Elevation (deg)", ylabel="Realized gain (dBi)", ylim=(-20, 12), title="Embedded element, vertical cut")
    for a in axs[:2]:
        a.legend(loc="lower center", fontsize=9)
    key = "array_radome" if "array_radome" in designs else next(iter(designs))
    D = designs[key]
    tag = "with radome" if key == "array_radome" else "bare"
    shades = [DARK, ACCENT, GREY, "#7C2D12"]
    for i, scan in enumerate((0, 20, 40, 60)):
        w = weights(D["centres"], scan, 0.0, sign)
        g = gain_at(D, w, dir_hfss(az, np.zeros_like(az)))
        axs[2].plot(az, 10 * np.log10(g + 1e-9), color=shades[i], lw=2, label=f"Steered to {scan} deg")
    axs[2].set(xlabel="Azimuth (deg)", ylabel="Realized gain (dBi)", ylim=(-10, 22),
               title=f"5x5 array beams (full-wave, {tag})")
    axs[2].legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.95)
    fig.suptitle("7.5 GHz patch array: radiation patterns from HFSS", x=0.01, ha="left", fontsize=14, fontweight="bold")
    caption(fig, SRC + " Beams = sum of the 25 embedded element patterns with steering weights (mutual coupling included).")
    fig.tight_layout()
    save(fig, "figB_hfss_patterns")


def fig_scan(designs, sign):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, col, lab in (("array_bare", DARK, "Bare"), ("array_radome", ACCENT, "With radome")):
        if name not in designs:
            continue
        D = designs[name]
        f, S, order = read_touchstone(EXPORT / f"{name}.s25p")
        k = int(np.argmin(np.abs(f - F0)))
        ports = [str(p) for p in D["raw"]["ports"]]
        idx = [order.index(p) for p in ports]
        Sk = S[k][np.ix_(idx, idx)]
        c = len(ports) // 2
        for plane, ls in (("azimuth", "-"), ("elevation", "--")):
            angles = np.arange(-60, 61, 2)
            gam = []
            for a in angles:
                w = weights(D["centres"], a, 0.0, sign) if plane == "azimuth" else weights(D["centres"], 0.0, a, sign)
                gam.append(np.abs(Sk[c] @ w / w[c]))
            ax.plot(angles, 20 * np.log10(gam), ls, color=col, lw=2.2, label=f"{lab}, scan in {plane}")
    ax.axhline(-10, color=GREY, lw=1, ls=":")
    ax.set(xlabel="Scan angle (deg)", ylabel="Active reflection, centre element (dB)", ylim=(-30, 0),
           title="How matching changes as the beam steers (7.5 GHz)")
    ax.legend(loc="upper center", fontsize=9, ncol=2)
    caption(fig, SRC + " Active reflection = sum_n S(c,n) a_n / a_c for the steering excitation a.")
    fig.tight_layout()
    save(fig, "figC_hfss_scan")


def fig_coupling(designs):
    name = "array_bare" if "array_bare" in designs else next(iter(designs))
    D = designs[name]
    f, S, order = read_touchstone(EXPORT / f"{name}.s25p")
    k = int(np.argmin(np.abs(f - F0)))
    ports = [str(p) for p in D["raw"]["ports"]]
    idx = [order.index(p) for p in ports]
    c = len(ports) // 2
    row = 20 * np.log10(np.abs(S[k][idx[c], idx]))
    cen = np.asarray(D["centres"], float)          # HFSS (x, y) of each port, mm
    pitch = np.min(np.abs(np.diff(np.unique(np.round(cen[:, 0], 3)))))
    up = np.round((cen[:, 0] - cen[:, 0].mean()) / pitch).astype(int)       # HFSS x = up (feed / E-plane axis)
    right = np.round(-(cen[:, 1] - cen[:, 1].mean()) / pitch).astype(int)  # mounted horizontal = -HFSS y
    img = np.full((5, 5), np.nan)
    img[2 - up, right + 2] = row
    e_nb = np.mean([img[1, 2], img[3, 2]]); h_nb = np.mean([img[2, 1], img[2, 3]])
    print(f"coupling to nearest neighbours: E-plane (vertical) {e_nb:.1f} dB, H-plane (horizontal) {h_nb:.1f} dB")
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(img, cmap=CMAP.reversed(), vmin=-45, vmax=-10)
    for (r, q), v in np.ndenumerate(img):
        ax.text(q, r, "self" if (r == 2 and q == 2) else f"{v:.0f}", ha="center", va="center", fontsize=10,
                color="white" if v > -22 else DARK)
    ax.set(xticks=[], yticks=[], title="Coupling from the centre element (dB)\nfront view, 7.5 GHz, bare array")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="|S(centre, n)| (dB)")
    which = "vertical (E-plane)" if e_nb > h_nb else "horizontal (H-plane)"
    caption(fig, f"Ansys HFSS full-wave. Strongest coupling to the {which} neighbours "
                 f"({max(e_nb, h_nb):.0f} vs {min(e_nb, h_nb):.0f} dB). Simulation.")
    save(fig, "figD_hfss_coupling")


def surface(ax, D, w, title, floor=-15):
    g = beam_gain_on_grid(D, w)
    gdb = 10 * np.log10(g + 1e-12)
    r = np.clip(gdb - floor, 0, None)
    th, ph = np.deg2rad(D["theta"])[:, None], np.deg2rad(D["phi"])[None, :]
    xh, yh, zh = r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th) * np.ones_like(ph)
    xs, ys, zs = zh, -yh, xh                        # mounted: x = boresight, y = left, z = up
    norm = (gdb - floor) / (gdb.max() - floor)
    ax.plot_surface(xs, ys, zs, facecolors=CMAP(np.clip(norm, 0, 1)), rstride=1, cstride=1, linewidth=0,
                    antialiased=True, shade=False)
    lim = r.max()
    ax.set(xlim=(-lim * 0.3, lim), ylim=(-lim * 0.65, lim * 0.65), zlim=(-lim * 0.65, lim * 0.65))
    ax.set_box_aspect((1.3, 1.3, 1.3))
    ax.view_init(elev=18, azim=-128)
    ax.set_axis_off()
    ax.set_title(f"{title}\npeak {gdb.max():.1f} dBi", fontsize=12)


def fig_3d(designs, sign):
    D = designs.get("array_radome", next(iter(designs.values())))
    fig = plt.figure(figsize=(13, 6))
    for i, (az, el, t) in enumerate(((0, 0, "Broadside"), (35, -15, "Steered: 35 deg az, 15 deg down"))):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        surface(ax, D, weights(D["centres"], az, el, sign), t)
    fig.suptitle("5x5 array at 7.5 GHz, realized gain (HFSS, with radome)", x=0.02, ha="left",
                 fontsize=14, fontweight="bold")
    caption(fig, SRC)
    save(fig, "figE_hfss_3d")


def fig_hero(designs, sign):
    D = designs.get("array_radome", next(iter(designs.values())))
    pic = EXPORT / "array_bare_model.png"            # bare render shows the patches; radome hides them
    fig = plt.figure(figsize=(17, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.22)
    ax0 = fig.add_subplot(gs[0, 0])
    if pic.exists():
        img = plt.imread(pic)
        h, w = img.shape[:2]
        ax0.imshow(img[int(0.15 * h):int(0.86 * h), int(0.26 * w):int(0.74 * w)])
    ax0.set_axis_off()
    ax0.set_title("HFSS model: 5x5 probe-fed patches\nRO4350B, lambda/2 pitch (radome shell not shown)", fontsize=12)
    ax1 = fig.add_subplot(gs[0, 1])
    az = np.arange(-90, 90.5, 0.5)
    for scan, col in ((0, DARK), (30, ACCENT), (55, GREY)):
        g = gain_at(D, weights(D["centres"], scan, 0.0, sign), dir_hfss(az, np.zeros_like(az)))
        ax1.plot(az, 10 * np.log10(g + 1e-9), color=col, lw=2.2, label=f"Steered to {scan} deg")
    ax1.set(xlabel="Azimuth (deg)", ylabel="Realized gain (dBi)", ylim=(-10, 22), xlim=(-90, 90),
            title="Full-wave beams, with radome")
    ax1.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.95)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axvspan(7.4, 7.6, color=LIGHT, label="200 MHz channel")
    for name, col, lab in (("array_bare", DARK, "Bare"), ("array_radome", ACCENT, "With radome")):
        if name in designs:
            raw = designs[name]["raw"]
            ax2.plot(np.asarray(raw["f_s11"], float), raw["s11_centre_db"], color=col, lw=2.4, label=lab)
    ax2.axhline(-10, color=GREY, lw=1, ls=":")
    ax2.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", ylim=(-35, 0), xlim=(6.5, 8.5), title="Centre element match")
    ax2.legend(loc="lower left", fontsize=9)
    fig.suptitle("Designing a 7.5 GHz (FR3) 6G antenna array in Ansys HFSS", x=0.01, ha="left", fontsize=15,
                 fontweight="bold")
    caption(fig, SRC)
    save(fig, "hero_antenna")


def main():
    style()
    designs = {}
    for name in ("array_bare", "array_radome"):
        if (EXPORT / f"{name}_calibrated.npz").exists():
            designs[name] = load(name)
    if not designs:
        raise SystemExit("run run_hfss.py --stage array and hfss_to_sionna.py first")
    sign = steering_sign(next(iter(designs.values())))
    fig_s11(designs)
    fig_patterns(designs, sign)
    fig_scan(designs, sign)
    fig_coupling(designs)
    fig_3d(designs, sign)
    fig_hero(designs, sign)


if __name__ == "__main__":
    main()
