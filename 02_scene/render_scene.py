"""Pick the 3 rooftop sites and make the scene check images.

- 02_scene/render_birdseye.png : Sionna/Mitsuba render of the ray-tracing scene with the 9 sector antennas
- 06_figures/fig0_scene_plan.png : plan view, buildings coloured by height and source, streets, sites

Run:  python 02_scene/render_scene.py
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sionna.rt as rt  # noqa: E402
from common.cfg import load_config, p  # noqa: E402
from common.network import add_transmitters, choose_sites, sectors, set_arrays  # noqa: E402
from common.plotstyle import ACCENT, DARK, GREY, caption, style  # noqa: E402


def main():
    cfg = load_config()
    style()
    sd = p(cfg["scene"]["dir"])
    sites = choose_sites(cfg)
    secs = sectors(cfg, sites)
    for s in sites:
        print(f"site {s['id']}: {s['kind']} at ({s['x']:.0f}, {s['y']:.0f}) m, antenna height {s['z']:.1f} m")

    scene = rt.load_scene(str(sd / "austin.xml"))
    set_arrays(scene, 8, 8, "tr38901")
    add_transmitters(scene, cfg, secs, 46)
    hs = cfg["area"]["half_size_m"]
    cam = rt.Camera(position=[-hs * 1.1, -hs * 1.5, hs * 1.3], look_at=[0, 0, 0])
    scene.render_to_file(camera=cam, filename=str(sd / "render_birdseye.png"), resolution=(1400, 900),
                         num_samples=128)
    cam2 = rt.Camera(position=[0, 0, hs * 3.2], look_at=[0, 0, 0])
    scene.render_to_file(camera=cam2, filename=str(sd / "render_top.png"), resolution=(1000, 1000),
                         num_samples=64)

    fp = gpd.read_file(sd / "buildings.geojson")
    st = gpd.read_file(sd / "streets.geojson")
    fig, ax = plt.subplots(figsize=(8.5, 8))
    measured = fp[fp.height_src != "default"]
    default = fp[fp.height_src == "default"]
    measured.plot(ax=ax, column="height_m", cmap="Greys", vmin=0, vmax=120, edgecolor="white", linewidth=0.4,
                  legend=True, legend_kwds={"label": "Building height (m)", "shrink": 0.6})
    if len(default):
        default.plot(ax=ax, facecolor="none", edgecolor=GREY, hatch="///", linewidth=0.6)
    st.plot(ax=ax, color=ACCENT, linewidth=0.8, alpha=0.6)
    for s in sites:
        ax.plot(s["x"], s["y"], marker="^", ms=13, color=ACCENT, mec=DARK, mew=1.2, zorder=5)
        ax.annotate(f"Site {s['id']+1}\n{s['z']:.0f} m", (s["x"], s["y"]), xytext=(8, 8),
                    textcoords="offset points", fontsize=10, color=DARK, fontweight="bold")
        for sec in [x for x in secs if x["site"] == s["id"]]:
            a = np.deg2rad(sec["az_deg"])
            ax.arrow(sec["x"], sec["y"], 45 * np.cos(a), 45 * np.sin(a), width=1.5, color=DARK, alpha=0.8, zorder=4)
    ax.set(xlim=(-hs, hs), ylim=(-hs, hs), xlabel="East (m)", ylabel="North (m)", aspect="equal",
           title="Downtown Austin twin: buildings, streets, 3 sites x 3 sectors")
    ax.grid(False)
    caption(fig, "Heights: City of Austin Building Footprints 2013 + OpenStreetMap (hatched = no height data, 12 m assumed). "
                 "Streets: OpenStreetMap. Simulation geometry, approximate.")
    for ext in ("png", "svg"):
        fig.savefig(p(f"06_figures/fig0_scene_plan.{ext}"), dpi=170)
    print("saved renders and 06_figures/fig0_scene_plan.png")


if __name__ == "__main__":
    main()
