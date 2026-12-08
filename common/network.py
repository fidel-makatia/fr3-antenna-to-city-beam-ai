"""Sites, sectors, antenna arrays and beam codebooks shared by coverage and dataset steps.

Conventions
- Local scene frame: x = east, y = north, z = up (metres), origin = area centre.
- Sector azimuth: degrees counter-clockwise from east (x axis).
- Downtilt: positive = pointing below the horizon (Sionna orientation pitch).
- Array frame (Sionna): boresight +x, elements in the y-z plane.
"""
from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point

from common.cfg import p, save_json

C0 = 299_792_458.0
# footprints / streets are stored in local metres without a CRS; geopandas assumes WGS84 on read and warns
warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")


# ----------------------------------------------------------------------------- sites
def choose_sites(cfg: dict) -> list[dict]:
    s = cfg["sites"]
    fp = gpd.read_file(p(cfg["scene"]["dir"]) / "buildings.geojson")
    sites = []
    for i, (tx, ty) in enumerate(s["targets_xy"]):
        pt = Point(tx, ty)
        cand = fp[(fp.height_m >= s["min_roof_m"]) & (fp.height_m <= s["max_roof_m"])].copy()
        cand["d"] = cand.geometry.distance(pt)
        cand = cand[cand.d <= s["snap_radius_m"]].sort_values("d")
        if len(cand):
            b = cand.iloc[0]
            rp = b.geometry.representative_point()
            # each sector panel goes on the roof edge it faces (0.5 m inside), as operators mount them,
            # otherwise the roof itself shadows the street below
            sec_xy = []
            for az in s["sector_azimuths_deg"]:
                a = np.deg2rad(az)
                ray = LineString([(rp.x, rp.y), (rp.x + 1000 * np.cos(a), rp.y + 1000 * np.sin(a))])
                hit = ray.intersection(b.geometry.exterior)
                pts = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", []))
                pts = [q for q in pts if q.geom_type == "Point"]
                if pts:
                    e = min(pts, key=lambda q: q.distance(rp))
                    sec_xy.append([e.x - 0.5 * np.cos(a), e.y - 0.5 * np.sin(a)])
                else:
                    sec_xy.append([rp.x, rp.y])
            sites.append({"id": i, "x": rp.x, "y": rp.y, "z": float(b.height_m) + s["mast_above_roof_m"],
                          "kind": "rooftop", "roof_m": float(b.height_m), "sector_xy": sec_xy})
        else:
            sites.append({"id": i, "x": float(tx), "y": float(ty), "z": s["fallback_pole_height_m"],
                          "kind": "pole", "roof_m": 0.0})
    save_json(sites, "03_coverage/sites.json")
    return sites


def sectors(cfg: dict, sites: list[dict]) -> list[dict]:
    out = []
    for st in sites:
        for k, az in enumerate(cfg["sites"]["sector_azimuths_deg"]):
            a = np.deg2rad(az)
            if "sector_xy" in st:
                x, y = st["sector_xy"][k]
            else:   # pole: panels 0.3 m off the pole
                x, y = st["x"] + 0.3 * np.cos(a), st["y"] + 0.3 * np.sin(a)
            out.append({"name": f"s{st['id']}_{k}", "site": st["id"], "az_deg": az,
                        "x": float(x), "y": float(y), "z": st["z"],
                        "yaw": a, "pitch": np.deg2rad(cfg["sites"]["downtilt_deg"])})
    return out


def add_transmitters(scene, cfg, secs, power_dbm):
    from sionna.rt import Transmitter
    for t in list(scene.transmitters):
        scene.remove(t)
    for s in secs:
        scene.add(Transmitter(name=s["name"], position=[float(s["x"]), float(s["y"]), float(s["z"])],
                              orientation=[float(s["yaw"]), float(s["pitch"]), 0.0], power_dbm=float(power_dbm)))


def set_arrays(scene, rows, cols, pattern):
    from sionna.rt import PlanarArray
    kw = {"polarization": "V"} if pattern != "hfss" else {}
    scene.tx_array = PlanarArray(num_rows=rows, num_cols=cols, vertical_spacing=0.5,
                                 horizontal_spacing=0.5, pattern=pattern, **kw)
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")


# ----------------------------------------------------------------------------- codebooks
def element_positions(rows, cols, wavelength):
    """(N, 3) element positions in the array frame, in the same order Sionna uses.

    Taken from Sionna itself so the codebook can never disagree with the simulator's ordering."""
    from sionna.rt import PlanarArray
    arr = PlanarArray(num_rows=rows, num_cols=cols, vertical_spacing=0.5, horizontal_spacing=0.5,
                      pattern="iso", polarization="V")
    pos = arr.positions(wavelength)
    return np.stack([np.array(pos.x), np.array(pos.y), np.array(pos.z)], -1)


def steering(pos, wavelength, az, el):
    """Unit-norm steering vectors (B, N) towards (az, el) [rad] in the array frame."""
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)   # (B, 3)
    k = 2 * np.pi / wavelength
    return np.exp(1j * k * d @ pos.T)


def grid_codebook(pos, wavelength, n_az, n_el, az_max_deg, el_lo_deg, el_hi_deg, mask=None):
    """Grid of beams uniform in sin(angle). Returns weights (B, N) with ||w|| = 1, and beam angles."""
    u_az = np.linspace(-np.sin(np.deg2rad(az_max_deg)), np.sin(np.deg2rad(az_max_deg)), n_az)
    u_el = np.linspace(np.sin(np.deg2rad(el_lo_deg)), np.sin(np.deg2rad(el_hi_deg)), n_el)
    el = np.arcsin(u_el)
    ee, aa = np.meshgrid(el, np.arcsin(np.clip(u_az, -1, 1)), indexing="ij")   # beam index = i_el * n_az + i_az
    a = steering(pos, wavelength, aa.ravel(), ee.ravel())
    w = np.conj(a)        # transmit weights; sign checked by tests/check_beam_sign.py
    if mask is not None:
        w = w * mask[None, :]
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    return w, np.rad2deg(aa.ravel()), np.rad2deg(ee.ravel())


def codebooks(cfg, rows, cols, wavelength):
    """Set A (narrow, full array) and Set B (wide, sub-array) codebooks for one array.

    Elevation angles are relative to the (already mechanically down-tilted) panel boresight."""
    pos = element_positions(rows, cols, wavelength)
    ca, cb = cfg["codebook"]["set_a"], cfg["codebook"]["set_b"]
    n_az_a = ca["az"] if cols >= ca["az"] else cols
    n_el_a = ca["el"] if rows >= ca["el"] else rows
    wa, az_a, el_a = grid_codebook(pos, wavelength, n_az_a, n_el_a, 60, -40, 15)
    # Set B: centred sub-array (sub_rows x sub_cols)
    yy = np.round(pos[:, 1] / (wavelength / 2), 3)
    zz = np.round(pos[:, 2] / (wavelength / 2), 3)
    ys, zs = np.unique(yy), np.unique(zz)
    c0 = (len(ys) - cb["sub_cols"]) // 2
    r0 = (len(zs) - cb["sub_rows"]) // 2
    mask = (np.isin(yy, ys[c0:c0 + cb["sub_cols"]]) & np.isin(zz, zs[r0:r0 + cb["sub_rows"]])).astype(float)
    wb, az_b, el_b = grid_codebook(pos, wavelength, cb["az"], cb["el"], 45, -30, 5, mask=mask)
    return {"pos": pos, "wa": wa, "az_a": az_a, "el_a": el_a, "wb": wb, "az_b": az_b, "el_b": el_b}


def children_of_wide_beams(cb, wavelength):
    """For hierarchical search: narrow beams grouped under the wide beam that covers them best."""
    a = steering(cb["pos"], wavelength, np.deg2rad(cb["az_a"]), np.deg2rad(cb["el_a"]))   # dir of each narrow beam
    g_wide = np.abs(a @ cb["wb"].T) ** 2          # (A, B): wide-beam gain towards each narrow-beam direction
    parent = np.argmax(g_wide, axis=1)
    return [np.where(parent == j)[0] for j in range(cb["wb"].shape[0])]
