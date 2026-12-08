"""Beam dataset at 7.5 GHz for both antenna models (38.901 element and HFSS element + radome).

Users: outdoor positions at 1.5 m along OSM street centre lines (+/- lateral offset), never inside buildings.
For each user, sector and beam: wideband received power  P = P_tx * mean_f |h(f)^T w|^2
(Set A: 64 narrow beams, Set B: 8 wide sub-array beams), from Sionna RT PathSolver channels.
The two antenna models use the SAME users and the SAME ray-tracing seed.

Output: 04_dataset/beams_7p5GHz.npz
Run:    python 04_dataset/make_dataset.py [--num-users N]
"""
import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely import contains_xy
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sionna.rt as rt  # noqa: E402
from common.cfg import load_config, load_json, p, save_json, seed_everything, thermal_noise_dbm  # noqa: E402
from common.hfss_pattern import register_from_config  # noqa: E402
from common.network import add_transmitters, codebooks, sectors, set_arrays  # noqa: E402

C0 = 299_792_458.0


def sample_users(cfg, n, rng):
    sd = p(cfg["scene"]["dir"])
    st = gpd.read_file(sd / "streets.geojson")
    fp = gpd.read_file(sd / "buildings.geojson")
    blds = unary_union(list(fp.geometry)).buffer(0.5)
    lim = cfg["area"]["half_size_m"] - 20.0          # stay away from the box edge (no geometry beyond it)
    lengths = st.geometry.length.to_numpy()
    prob = lengths / lengths.sum()
    xs, ys, seg = [], [], []
    off = cfg["dataset"]["lateral_offset_m"]
    while len(xs) < n:
        k = rng.choice(len(st), size=2 * n, p=prob)
        t = rng.uniform(0, 1, size=2 * n)
        o = rng.uniform(-off, off, size=2 * n)
        for ki, ti, oi in zip(k, t, o):
            line = st.geometry.iloc[ki]
            d = ti * line.length
            a = line.interpolate(d)
            b = line.interpolate(min(d + 1.0, line.length)) if d + 1.0 <= line.length else line.interpolate(d - 1.0)
            tx, ty = b.x - a.x, b.y - a.y
            nrm = np.hypot(tx, ty) + 1e-9
            x, y = a.x - oi * ty / nrm, a.y + oi * tx / nrm
            if abs(x) > lim or abs(y) > lim:
                continue
            xs.append(x); ys.append(y); seg.append(int(st.segment_id.iloc[ki]))
            if len(xs) >= n:
                break
    xs, ys, seg = np.array(xs), np.array(ys), np.array(seg)
    ok = ~contains_xy(blds, xs, ys)
    return xs[ok], ys[ok], seg[ok]


def beam_powers(scene, solver, cfg, pos_xy, cb, p_tx_mw, freqs):
    from sionna.rt import Receiver
    names = []
    for i, (x, y) in enumerate(pos_xy):
        nm = f"u{i}"
        scene.add(Receiver(name=nm, position=[float(x), float(y), float(cfg["ue_height_m"])]))
        names.append(nm)
    rtc = cfg["ray_tracing"]
    paths = solver(scene, max_depth=rtc["max_depth"], samples_per_src=int(rtc["samples_per_tx"] // 2),
                   max_num_paths_per_src=int(2e6), diffraction=rtc["diffraction"],
                   refraction=rtc["refraction"], synthetic_array=True, seed=cfg["seed"])
    h = paths.cfr(frequencies=freqs, normalize_delays=True, out_type="numpy")   # (rx, 1, tx, ant, 1, F)
    h = h[:, 0, :, :, 0, :]                                                       # (rx, tx, ant, F)
    pa = p_tx_mw * np.mean(np.abs(np.einsum("rtnf,bn->rtbf", h, cb["wa"])) ** 2, -1)
    pb = p_tx_mw * np.mean(np.abs(np.einsum("rtnf,bn->rtbf", h, cb["wb"])) ** 2, -1)
    # LOS flag per (user, sector): a valid path with no interaction
    try:
        inter = np.array(paths.interactions)          # (depth, rx, tx, paths)
        valid = np.array(paths.valid)                 # (rx, tx, paths)
        los = np.any(valid & np.all(inter == 0, axis=0), axis=-1)
    except Exception as e:  # noqa: BLE001
        print("  LOS flag unavailable:", repr(e)[:200])
        los = np.zeros(pa.shape[:2], bool)
    for nm in names:
        scene.remove(nm)
    return pa.astype(np.float32), pb.astype(np.float32), los


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-users", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    register_from_config(cfg)
    dcfg = cfg["dataset"]
    n = args.num_users or dcfg["num_users"]

    band = cfg["bands"]["fr3_7p5"]
    f, bw = band["frequency_hz"], band["bandwidth_hz"]
    lam = C0 / f
    rows, cols = band["array"]["rows"], band["array"]["cols"]
    cb = codebooks(cfg, rows, cols, lam)
    p_tx_mw = 10 ** (band["tx_power_dbm"] / 10)
    freqs = np.linspace(-bw / 2, bw / 2, dcfg["num_subcarriers"]).astype(np.float32)

    xs, ys, seg = sample_users(cfg, n, rng)
    print(f"{len(xs)} users on {len(np.unique(seg))} street segments")

    sites = load_json("03_coverage/sites.json")
    secs = sectors(cfg, sites)
    scene = rt.load_scene(str(p(cfg["scene"]["dir"]) / "austin.xml"))
    scene.frequency = f
    solver = rt.PathSolver()
    out = {}
    for model in ("tr38901", "hfss"):
        set_arrays(scene, rows, cols, model)
        add_transmitters(scene, cfg, secs, band["tx_power_dbm"])
        pa_all, pb_all, los_all = [], [], []
        t0 = time.time()
        bs = dcfg["batch_users"]
        for i in range(0, len(xs), bs):
            pa, pb, los = beam_powers(scene, solver, cfg, np.c_[xs[i:i + bs], ys[i:i + bs]], cb, p_tx_mw, freqs)
            pa_all.append(pa); pb_all.append(pb); los_all.append(los)
            print(f"  [{model}] {min(i + bs, len(xs))}/{len(xs)} users, {time.time() - t0:.0f} s", flush=True)
        out[f"pa_{model}"] = np.concatenate(pa_all)     # (U, 9, 64) mW
        out[f"pb_{model}"] = np.concatenate(pb_all)     # (U, 9, 8)  mW
        out[f"los_{model}"] = np.concatenate(los_all)   # (U, 9)

    noise_dbm = thermal_noise_dbm(bw, cfg["noise_figure_db"])
    np.savez_compressed(p("04_dataset/beams_7p5GHz.npz"), x=xs, y=ys, segment=seg, noise_dbm=noise_dbm,
                        az_a=cb["az_a"], el_a=cb["el_a"], az_b=cb["az_b"], el_b=cb["el_b"], **out)
    best = {m: 10 * np.log10(out[f"pa_{m}"].reshape(len(xs), -1).max(1) + 1e-30) - noise_dbm for m in ("tr38901", "hfss")}
    meta = {"num_users": int(len(xs)), "num_segments": int(len(np.unique(seg))),
            "frequency_hz": f, "bandwidth_hz": bw, "noise_dbm": noise_dbm,
            "num_sectors": len(secs), "set_a_beams": int(cb["wa"].shape[0]), "set_b_beams": int(cb["wb"].shape[0]),
            "median_best_snr_db": {m: round(float(np.median(v)), 1) for m, v in best.items()},
            "pct_outage(best SNR < min_snr)": {m: round(float(100 * np.mean(v < dcfg["min_snr_db"])), 1) for m, v in best.items()},
            "los_fraction_serving": {m: round(float(np.mean(out[f"los_{m}"].any(1))), 3) for m in ("tr38901", "hfss")}}
    save_json(meta, "04_dataset/dataset_meta.json")
    print(meta)


if __name__ == "__main__":
    main()
