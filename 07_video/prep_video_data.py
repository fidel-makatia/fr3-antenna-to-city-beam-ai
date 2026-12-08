"""Export everything the Blender clip needs, from the real simulation results (no invented beams).

- the same street-segment split and boosted-tree model as 05_beam_ai/train_eval.py (HFSS antenna)
- one held-out test street: users ordered along it, serving sector, ray-traced best beam, AI top-2, loss
- world-frame direction of every Set A / Set B beam for every sector (codebook angles + panel yaw / downtilt)
- the SINR map (HFSS case) as an RGBA texture

Run:  python 07_video/prep_video_data.py      -> 07_video/video_data.json, 07_video/sinr_map.png
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "05_beam_ai"))
from common.cfg import load_config, p  # noqa: E402
from common.network import sectors  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from train_eval import GBTModel, build  # noqa: E402

OUT = ROOT / "07_video"


def world_dir(sec, az_deg, el_deg):
    """Beam direction in the panel frame (az, el) -> world, using the Sionna orientation [yaw, pitch, 0]."""
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    v = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    b = sec["pitch"]
    v = np.array([np.cos(b) * v[0] + np.sin(b) * v[2], v[1], -np.sin(b) * v[0] + np.cos(b) * v[2]])   # Ry(pitch)
    a = sec["yaw"]
    return [float(np.cos(a) * v[0] - np.sin(a) * v[1]), float(np.sin(a) * v[0] + np.cos(a) * v[1]), float(v[2])]


def main():
    cfg = load_config()
    seed = cfg["seed"]
    d = dict(np.load(p("04_dataset/beams_7p5GHz.npz")))
    noise = float(d["noise_dbm"])
    ideal, real = build(d, "tr38901", noise), build(d, "hfss", noise)
    keep = np.where((ideal["snr"] >= cfg["dataset"]["min_snr_db"]) & (real["snr"] >= cfg["dataset"]["min_snr_db"]))[0]
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg["dataset"]["test_fraction"], random_state=seed)
    tr_i, te_i = next(gss.split(keep, groups=d["segment"][keep]))
    tr, te = keep[tr_i], keep[te_i]

    model = GBTModel(seed).fit(real["f_setb"][tr], real["label"][tr])
    sc = model.scores(real["f_setb"][te])
    top2 = np.argsort(-sc, 1)[:, :2]
    pa = real["pa"][te]
    best = real["label"][te]
    got = np.take_along_axis(pa, top2, 1).max(1)
    loss = pa.max(1) - got
    hit = (top2 == best[:, None]).any(1)
    print(f"test users {len(te)}: top-2 hit {hit.mean():.3f}, mean loss {loss.mean():.2f} dB (matches results.json)")

    # pick a held-out street: long, mostly one serving sector, accuracy close to the overall figure
    segs = d["segment"][te]
    cands = []
    for s in np.unique(segs):
        m = segs == s
        xy = np.c_[d["x"][te][m], d["y"][te][m]]
        if m.sum() < 40:
            continue
        span = np.ptp(xy @ np.linalg.svd(xy - xy.mean(0))[2][0])
        n_beams = len(np.unique(best[m]))
        cands.append((s, int(m.sum()), float(span), float(hit[m].mean()), n_beams))
    for c in sorted(cands, key=lambda c: -c[2])[:8]:
        print("segment %d: %d users, %.0f m, top-2 hit %.2f, %d distinct best beams" % c)
    # streets over 100 m: take the one where the best beam changes most (hardest, includes AI misses; not cherry-picked)
    good = [c for c in cands if c[2] >= 100] or cands
    seg = max(good, key=lambda c: c[4])[0]
    m = np.where(segs == seg)[0]
    xy = np.c_[d["x"][te][m], d["y"][te][m]]
    axis = np.linalg.svd(xy - xy.mean(0))[2][0]
    along = (xy - xy.mean(0)) @ axis
    across = (xy - xy.mean(0)) @ np.array([-axis[1], axis[0]])
    # one user per 3 m of street, the one closest to the centre line -> a smooth walk
    pts = []
    for b0 in np.arange(along.min(), along.max(), 3.0):
        inb = np.where((along >= b0) & (along < b0 + 3.0))[0]
        if len(inb):
            pts.append(m[inb[np.argmin(np.abs(across[inb]))]])
    secs = sectors(cfg, json.load(open(p("03_coverage/sites.json"))))
    users = []
    for i in pts:
        u = te[i]
        users.append({"x": float(d["x"][u]), "y": float(d["y"][u]), "sector": int(real["serv"][u]),
                      "best": int(best[i]), "ai": [int(top2[i, 0]), int(top2[i, 1])],
                      "hit": bool(hit[i]), "loss_db": float(loss[i]), "los": bool(real["los"][u])})
    print(f"chosen segment {seg}: {len(users)} path points, top-2 hit {np.mean([u['hit'] for u in users]):.2f}")

    beams = []
    for s in secs:
        beams.append({"name": s["name"], "pos": [s["x"], s["y"], float(s["z"])], "yaw_deg": float(np.rad2deg(s["yaw"])),
                      "a": [world_dir(s, az, el) for az, el in zip(d["az_a"], d["el_a"])],
                      "b": [world_dir(s, az, el) for az, el in zip(d["az_b"], d["el_b"])]})

    # SINR texture
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cov = np.load(p("03_coverage/c3_7p5_hfss.npz"))
    cmap = LinearSegmentedColormap.from_list("acc", ["#1E3A8A", "#0EA5E9", "#FDE68A", "#F97316", "#C2410C"])
    z = np.clip((cov["sinr_db"] + 10) / 50, 0, 1)
    rgba = cmap(z)
    rgba[..., 3] = np.where(cov["outdoor"], 0.85, 0.0)
    img = np.flipud(rgba)          # grid is [iy, ix] (meshgrid xy); image row 0 = max y
    plt.imsave(OUT / "sinr_map.png", img)
    xs, ys = cov["xs"], cov["ys"]
    cell = float(xs[1] - xs[0])
    extent = [float(xs.min() - cell / 2), float(xs.max() + cell / 2), float(ys.min() - cell / 2), float(ys.max() + cell / 2)]

    sites = json.load(open(p("03_coverage/sites.json")))
    meta = {"users": users, "sectors": beams, "sinr_extent": extent, "segment": int(seg),
            "sites": [{"x": s["x"], "y": s["y"], "z": s["z"], "roof": s["roof_m"]} for s in sites],
            "stats": {"top2_hit": float(hit.mean()), "mean_loss_db": float(loss.mean())}}
    json.dump(meta, open(OUT / "video_data.json", "w"), indent=1)
    print("wrote 07_video/video_data.json, sinr_map.png")


if __name__ == "__main__":
    main()
