"""Visual context for the photoreal clip (not used by the ray tracing).

1. Aerial imagery: USDA NAIP via the USGS National Map image service (public domain), in the scene's UTM frame.
   inner: +-800 m at 4000 px (0.4 m/px); outer: +-3000 m at 4000 px (1.5 m/px).
2. Skyline: OpenStreetMap buildings within +-1500 m that lie outside the ray-traced square, extruded to their
   tagged height (height, or building:levels x 3.5 m, else 12 m). Split into tall (>= 45 m) and low meshes.

Writes 07_video/context/{naip_inner.jpg, naip_outer.jpg, context_tall.ply, context_low.ply, context_meta.json}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import osmnx as ox
import requests
import trimesh
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "context"
OUT.mkdir(exist_ok=True)
META = json.load(open(ROOT / "02_scene/austin/scene_meta.json"))
E0, N0 = META["origin_utm"]
HALF_RT = META["half_size_m"]
LAT, LON = META["center_latlon"]
NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"


def naip(name, half, px=4000):
    p = OUT / f"{name}.jpg"
    if p.exists() and "--force" not in sys.argv:
        return
    bbox = f"{E0 - half},{N0 - half},{E0 + half},{N0 + half}"
    r = requests.get(NAIP, params={"bbox": bbox, "bboxSR": 32614, "imageSR": 32614, "size": f"{px},{px}",
                                   "format": "jpg", "compressionQuality": 92, "f": "image"}, timeout=300)
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"NAIP {name}: unexpected response {r.headers.get('content-type')}")
    p.write_bytes(r.content)
    print(f"{name}: {len(r.content) / 1e6:.1f} MB, +-{half} m, {2 * half / px:.2f} m/px")


def height_of(row):
    for key in ("height", "building:height"):
        v = row.get(key)
        if isinstance(v, str):
            try:
                return float(v.lower().replace("m", "").replace("'", "").strip().split()[0]), "osm_height"
            except ValueError:
                pass
    v = row.get("building:levels")
    if isinstance(v, str):
        try:
            return 3.5 * float(v.split(";")[0]), "osm_levels"
        except ValueError:
            pass
    return 12.0, "default"


def skyline(half=1500):
    gdf = ox.features_from_point((LAT, LON), tags={"building": True}, dist=half)
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(32614)
    rt_square = box(E0 - HALF_RT - 15, N0 - HALF_RT - 15, E0 + HALF_RT + 15, N0 + HALF_RT + 15)
    tall, low, src, kept, tallest = [], [], {}, 0, []
    for _, row in gdf.iterrows():
        g = row.geometry
        if g.intersects(rt_square):
            continue                                     # the ray-traced twin already has this block
        h, s = height_of(row)
        h = float(np.clip(h, 3.0, 330.0))
        src[s] = src.get(s, 0) + 1
        g = transform(lambda x, y, z=None: (x - E0, y - N0), g)
        polys = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
        for p in polys:
            p = p.buffer(0)
            if not isinstance(p, Polygon) or p.area < 12:
                continue
            try:
                m = trimesh.creation.extrude_polygon(p.simplify(0.3), h)
            except Exception:  # noqa: BLE001
                continue
            (tall if h >= 45 else low).append(m)
        kept += 1
        if h >= 80:
            tallest.append((round(h), str(row.get("name")) if isinstance(row.get("name"), str) else ""))
    for name, ms in (("context_tall", tall), ("context_low", low)):
        trimesh.util.concatenate(ms).export(OUT / f"{name}.ply")
    meta = {"buildings": kept, "tall_meshes": len(tall), "low_meshes": len(low), "height_sources": src,
            "tallest": sorted(tallest, reverse=True)[:15],
            "data": ["(c) OpenStreetMap contributors, ODbL",
                     "USDA NAIP orthoimagery via USGS The National Map (public domain)"]}
    json.dump(meta, open(OUT / "context_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    naip("naip_inner", 800)
    naip("naip_outer", 3000)
    skyline()
