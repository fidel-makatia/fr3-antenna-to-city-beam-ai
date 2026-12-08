"""Beam-aware SINR coverage maps for the three cases (Sionna RT RadioMapSolver).

For every case and every Set A beam b, one radio map is computed with all 9 sectors transmitting
beam b (precoding applied per sector). That gives path gain PG[b, sector, cell].

SINR model (full load, stated in README):
  serving  = argmax over (sector, beam) of P_tx * PG          -> best-beam RSRP
  interference = sum over all other sectors of the beam-averaged power (each interferer serves a random user)
  SINR = S / (I + N),  N = kTB * NF
Cells inside buildings are masked. 'Street' cells are outdoor cells within 10 m of an OSM street centre line.

Run:  python 03_coverage/coverage.py [--quick]
"""
import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import mitsuba as mi
import numpy as np
from shapely import contains_xy
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sionna.rt as rt  # noqa: E402
from common.cfg import load_config, load_json, p, save_json, seed_everything, thermal_noise_dbm  # noqa: E402
from common.hfss_pattern import register_from_config  # noqa: E402
from common.network import add_transmitters, codebooks, sectors, set_arrays  # noqa: E402

C0 = 299_792_458.0


def masks(cfg, xs, ys):
    sd = p(cfg["scene"]["dir"])
    fp = gpd.read_file(sd / "buildings.geojson")
    st = gpd.read_file(sd / "streets.geojson")
    xx, yy = np.meshgrid(xs, ys)
    inside = contains_xy(unary_union(list(fp.geometry)), xx, yy)
    near = contains_xy(unary_union(list(st.geometry)).buffer(10.0), xx, yy)
    return ~inside, (~inside) & near


def run_case(case, cfg, scene, secs, quick=False):
    band = cfg["bands"][case["band"]]
    f = band["frequency_hz"]
    lam = C0 / f
    rows, cols = band["array"]["rows"], band["array"]["cols"]
    scene.frequency = f
    set_arrays(scene, rows, cols, case["pattern"])
    add_transmitters(scene, cfg, secs, band["tx_power_dbm"])
    cb = codebooks(cfg, rows, cols, lam)
    wa = cb["wa"]
    if quick:
        wa = wa[:: max(1, len(wa) // 8)]
    n_tx = len(secs)
    rtc = cfg["ray_tracing"]
    hs = cfg["area"]["half_size_m"]
    solver = rt.RadioMapSolver()
    pg = []
    t0 = time.time()
    for b, w in enumerate(wa):
        re = mi.TensorXf(np.tile(w.real, (n_tx, 1)).astype(np.float32))
        im = mi.TensorXf(np.tile(w.imag, (n_tx, 1)).astype(np.float32))
        rm = solver(scene, center=[0.0, 0.0, float(cfg["ue_height_m"])], orientation=[0.0, 0.0, 0.0],
                    size=[2.0 * hs, 2.0 * hs], cell_size=[rtc["cell_size_m"], rtc["cell_size_m"]],
                    precoding_vec=(re, im), samples_per_tx=int(rtc["samples_per_tx"] // (4 if quick else 1)),
                    max_depth=rtc["max_depth"], diffraction=rtc["diffraction"], refraction=rtc["refraction"],
                    seed=cfg["seed"] + b)
        pg.append(np.array(rm.path_gain))            # (n_tx, ny, nx)
        if b == 0:
            centers = np.array(rm.cell_centers)       # (ny, nx, 3)
    pg = np.stack(pg)                                 # (B, n_tx, ny, nx)
    print(f"  {case['id']}: {len(wa)} beams x {n_tx} sectors in {time.time() - t0:.0f} s")

    p_tx_mw = 10 ** (band["tx_power_dbm"] / 10)
    rx = p_tx_mw * pg                                 # mW
    n_mw = 10 ** (thermal_noise_dbm(band["bandwidth_hz"], cfg["noise_figure_db"]) / 10)
    best_per_tx = rx.max(0)                           # (n_tx, ny, nx) best beam per sector
    serv = best_per_tx.argmax(0)                      # (ny, nx)
    s = best_per_tx.max(0)
    avg_per_tx = rx.mean(0)                           # beam-averaged power per sector
    i_tot = avg_per_tx.sum(0) - np.take_along_axis(avg_per_tx, serv[None], 0)[0]
    sinr = s / (i_tot + n_mw)
    snr = s / n_mw
    with np.errstate(divide="ignore"):
        out = {"sinr_db": 10 * np.log10(sinr), "snr_db": 10 * np.log10(snr),
               "rsrp_dbm": 10 * np.log10(s), "serving": serv, "centers": centers}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="8 beams, fewer rays: pipeline test only")
    args = ap.parse_args()
    cfg = load_config()
    seed_everything(cfg["seed"])
    register_from_config(cfg)
    sites = load_json("03_coverage/sites.json")
    secs = sectors(cfg, sites)
    scene = rt.load_scene(str(p(cfg["scene"]["dir"]) / "austin.xml"))

    stats = {"model": "full-load, best-beam serving, beam-averaged interference from all other sectors",
             "quick": args.quick, "cases": {}}
    for case in cfg["cases"]:
        r = run_case(case, cfg, scene, secs, args.quick)
        xs = r["centers"][0, :, 0]
        ys = r["centers"][:, 0, 1]
        outdoor, street = masks(cfg, xs, ys)
        np.savez_compressed(p(f"03_coverage/{case['id']}.npz"), xs=xs, ys=ys, outdoor=outdoor, street=street,
                            **{k: v for k, v in r.items() if k != "centers"})
        cs = {"label": case["label"]}
        for name, m in [("outdoor", outdoor), ("street", street)]:
            v = r["sinr_db"][m]
            v = np.where(np.isfinite(v), v, -50)
            snr_v = np.where(np.isfinite(r["snr_db"][m]), r["snr_db"][m], -50)
            cs[name] = {"cells": int(m.sum()), "median_sinr_db": round(float(np.median(v)), 1),
                        "p5_sinr_db": round(float(np.percentile(v, 5)), 1), "median_snr_db": round(float(np.median(snr_v)), 1),
                        "p5_snr_db": round(float(np.percentile(snr_v, 5)), 1),
                        **{f"pct_sinr_ge_{t}dB": round(float(100 * np.mean(v >= t)), 1)
                           for t in cfg["coverage"]["sinr_thresholds_db"]},
                        "pct_snr_ge_0dB": round(float(100 * np.mean(r["snr_db"][m] >= 0)), 1)}
        stats["cases"][case["id"]] = cs
        print("   ", cs)
    save_json(stats, "03_coverage/coverage_stats.json")


if __name__ == "__main__":
    main()
