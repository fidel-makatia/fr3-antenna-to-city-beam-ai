"""Full-wave HFSS (AEDT 2025 R2, PyAEDT) model of the 7.5 GHz probe-fed patch array.

Stages
  tune    single element on a 40x40 mm ground: sweep patch length L and feed offset, pick the best match at 7.5 GHz
  array   5x5 array, lambda/2 spacing, every element fed by its own 50-ohm port (25 ports). Two designs:
          'array_bare' and 'array_radome' (2.5 mm polycarbonate shell). Exports:
            - Touchstone S-matrix over 6.5-8.5 GHz
            - embedded far field of every port (others terminated in 50 ohm) on a 2-deg sphere
            - realized gain of the centre port (absolute calibration)
            - model picture

Geometry frame (HFSS): patches in the XY plane, boresight +z, resonant length / E-plane along x.
Mounted on the mast: HFSS x = up. The Sionna conversion is in hfss_to_sionna.py.

The AEDT project lives in %USERPROFILE%\\hfss_p1 (outside OneDrive); exports are written to 01_antenna/hfss/export.
Run:  python 01_antenna/hfss/run_hfss.py --stage tune
      python 01_antenna/hfss/run_hfss.py --stage array [--L 9.3 --x0 2.0]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ansys.aedt.core import Hfss

WORK = Path.home() / "hfss_p1"
EXPORT = Path(__file__).resolve().parent / "export"
F0 = 7.5                      # GHz
H = 1.524                     # RO4350B thickness, mm
W = 13.1                      # patch width, mm
R_PIN, R_PORT = 0.30, 0.69    # probe and annular port radii (~50 ohm coax ratio for PTFE)
PITCH = 20.0                  # lambda/2 at 7.5 GHz, mm
N = 5
CORES = 12


def add_materials(hfss):
    if "ro4350b" not in [m.lower() for m in hfss.materials.material_keys]:
        m = hfss.materials.add_material("RO4350B")
        m.permittivity = 3.66
        m.dielectric_loss_tangent = 0.0037
    if "polycarbonate_rf" not in [m.lower() for m in hfss.materials.material_keys]:
        m = hfss.materials.add_material("polycarbonate_rf")
        m.permittivity = 2.9
        m.dielectric_loss_tangent = 0.01


def build(hfss, L, x0, centres, size, radome=False):
    """Substrate + ground + patches + pins + one annular lumped port per element."""
    add_materials(hfss)
    mdl = hfss.modeler
    half = size / 2
    mdl.create_box([-half, -half, 0], [size, size, H], name="substrate", material="RO4350B")
    gnd = mdl.create_rectangle("XY", [-half, -half, 0], [size, size], name="ground")
    pecs = [gnd.name]
    ports = []
    for i, (cx, cy) in enumerate(centres):
        fx = cx + x0
        hole = mdl.create_circle("XY", [fx, cy, 0], R_PORT, name=f"hole{i+1}")
        mdl.subtract(gnd, hole, keep_originals=False)
        p = mdl.create_rectangle("XY", [cx - L / 2, cy - W / 2, H], [L, W], name=f"patch{i+1}")
        pecs.append(p.name)
        mdl.create_cylinder("Z", [fx, cy, 0], R_PIN, H, name=f"pin{i+1}", material="pec")
        ring = mdl.create_circle("XY", [fx, cy, 0], R_PORT, name=f"P{i+1}")
        cut = mdl.create_circle("XY", [fx, cy, 0], R_PIN, name=f"cut{i+1}")
        mdl.subtract(ring, cut, keep_originals=False)
        ports.append((ring.name, [[fx + R_PIN, cy, 0], [fx + R_PORT, cy, 0]]))
    hfss.assign_perfect_e(assignment=pecs, name="PEC_sheets")
    for name, line in ports:
        hfss.lumped_port(assignment=name, integration_line=line, impedance=50, name=name)
    top = 20.0
    if radome:
        t, gap, hin = 2.5, 2.0, 18.0          # wall thickness, side clearance, inner height above ground
        outer = mdl.create_box([-half - gap - t, -half - gap - t, -t], [size + 2 * (gap + t)] * 2 + [hin + 2 * t],
                               name="radome", material="polycarbonate_rf")
        inner = mdl.create_box([-half - gap, -half - gap, -t], [size + 2 * gap] * 2 + [hin + t], name="radome_in")
        mdl.subtract(outer, inner, keep_originals=False)
        top = hin + t + 20.0
    region = mdl.create_region([20, 20, 20, 20, 20, top], "Absolute Offset")
    hfss.assign_radiation_boundary_to_objects(region)
    return [p[0] for p in ports]


def setup_and_sweep(hfss, passes, start, stop, count, delta=0.02):
    setup = hfss.create_setup("Setup1", Frequency=f"{F0}GHz", MaximumPasses=passes, MaxDeltaS=delta,
                              MinimumConvergedPasses=2)
    sweep = setup.add_sweep("Sweep", sweep_type="Interpolating")
    sweep.props["RangeType"] = "LinearCount"
    sweep.props["RangeStart"], sweep.props["RangeEnd"], sweep.props["RangeCount"] = f"{start}GHz", f"{stop}GHz", count
    sweep.update()
    return setup


def s11_curve(hfss, port="P1"):
    d = hfss.post.get_solution_data(expressions=[f"dB(S({port},{port}))"], setup_sweep_name="Setup1 : Sweep")
    f, s = d.get_expression_data(f"dB(S({port},{port}))")
    return np.asarray(f, float), np.asarray(s, float)


# ----------------------------------------------------------------------------- stage: tune
def stage_tune():
    results = []
    for L in (9.15, 9.3, 9.45):
        for x0 in (1.7, 2.1):
            name = f"tune_L{L}_x{x0}".replace(".", "p")
            hfss = Hfss(project=str(WORK / "p1_tune.aedt"), design=name, solution_type="Modal",
                        version="2025.2", non_graphical=True, new_desktop=True, close_on_exit=True)
            try:
                build(hfss, L, x0, [(0.0, 0.0)], 40.0)
                setup_and_sweep(hfss, 10, 6.5, 8.5, 81, 0.02)
                t0 = time.time()
                hfss.analyze(cores=CORES)
                f, s = s11_curve(hfss, "P1")
                i = int(np.argmin(s))
                j = int(np.argmin(np.abs(f - F0)))
                bw = f[s <= -10]
                r = {"L": L, "x0": x0, "f_res": float(f[i]), "s11_min": float(s[i]), "s11_at_f0": float(s[j]),
                     "bw10_GHz": [float(bw.min()), float(bw.max())] if len(bw) else None,
                     "solve_s": round(time.time() - t0)}
                print(r, flush=True)
                results.append(r)
                hfss.save_project()
            finally:
                hfss.release_desktop(close_projects=True, close_desktop=True)
    best = min(results, key=lambda r: r["s11_at_f0"])
    EXPORT.mkdir(parents=True, exist_ok=True)
    json.dump({"runs": results, "best": best}, open(EXPORT / "tune.json", "w"), indent=2)
    print("BEST", best)


# ----------------------------------------------------------------------------- far-field extraction
def farfield(hfss, ports, sphere="ff2"):
    """Embedded far field of each port (1 W on that port, 0 W elsewhere). Returns theta, phi, Et, Ep [port, th, ph]."""
    out_t, out_p = [], []
    th_u = ph_u = None
    for k, port in enumerate(ports):
        src = {f"{p}:1": ("1W" if p == port else "0W", "0deg") for p in ports}
        hfss.edit_sources(src)
        sd = hfss.post.get_solution_data(expressions=["rETheta", "rEPhi"], setup_sweep_name="Setup1 : LastAdaptive",
                                         report_category="Far Fields", context=sphere,
                                         variations={"Theta": ["All"], "Phi": ["All"], "Freq": [f"{F0}GHz"]},
                                         primary_sweep_variable="Theta")
        re_d, im_d = sd.full_matrix_real_imag
        comps = []
        for expr in ("rETheta", "rEPhi"):
            a_re, a_im = np.asarray(re_d[expr], float), np.asarray(im_d[expr], float)
            # identify columns: theta (0..180 or 0..pi), phi (-180..180 or rad), value = last
            cols = a_re.shape[1]
            th_c = ph_c = None
            for c in range(cols - 1):
                u = np.unique(np.round(a_re[:, c], 6))
                if len(u) > 1 and u.min() >= -1e-6 and u.max() <= 180.0 + 1e-6 and (u.max() > 100 or u.max() <= np.pi + 1e-6) and th_c is None and u.min() >= 0:
                    th_c = c
                elif len(u) > 1:
                    ph_c = c
            th = a_re[:, th_c]
            ph = a_re[:, ph_c]
            if th.max() <= np.pi + 1e-6:
                th, ph = np.rad2deg(th), np.rad2deg(ph)
            th_u, ph_u = np.unique(np.round(th, 4)), np.unique(np.round(ph, 4))
            it = np.searchsorted(th_u, np.round(th, 4))
            ip = np.searchsorted(ph_u, np.round(ph, 4))
            grid = np.zeros((len(th_u), len(ph_u)), complex)
            grid[it, ip] = a_re[:, -1] + 1j * a_im[:, -1]
            comps.append(grid)
        out_t.append(comps[0])
        out_p.append(comps[1])
        print(f"  far field {port} ({k+1}/{len(ports)})", flush=True)
    return th_u, ph_u, np.stack(out_t), np.stack(out_p)


def realized_gain_centre(hfss, ports, centre, sphere="ff2"):
    src = {f"{p}:1": ("1W" if p == centre else "0W", "0deg") for p in ports}
    hfss.edit_sources(src)
    sd = hfss.post.get_solution_data(expressions=["RealizedGainTotal", "rETotal"], setup_sweep_name="Setup1 : LastAdaptive",
                                     report_category="Far Fields", context=sphere,
                                     variations={"Theta": ["All"], "Phi": ["All"], "Freq": [f"{F0}GHz"]},
                                     primary_sweep_variable="Theta")
    re_d, _ = sd.full_matrix_real_imag
    g = np.asarray(re_d["RealizedGainTotal"], float)[:, -1]
    e = np.asarray(re_d["rETotal"], float)[:, -1]
    i = int(np.argmax(g))
    return float(g[i]), float(e[i])


# ----------------------------------------------------------------------------- stage: array
def stage_array(L, x0, radome):
    design = "array_radome" if radome else "array_bare"
    centres = [((i - (N - 1) / 2) * PITCH, (j - (N - 1) / 2) * PITCH) for j in range(N) for i in range(N)]  # row-major, x fastest
    size = N * PITCH + 20.0
    hfss = Hfss(project=str(WORK / "p1_array.aedt"), design=design, solution_type="Modal",
                version="2025.2", non_graphical=True, new_desktop=True, close_on_exit=True)
    try:
        ports = build(hfss, L, x0, centres, size, radome=radome)
        setup_and_sweep(hfss, 14, 6.5, 8.5, 21, 0.02)
        hfss.insert_infinite_sphere(phi_start=-180, phi_stop=178, phi_step=2, theta_start=0, theta_stop=180,
                                    theta_step=2, name="ff2")
        hfss.save_project()
        t0 = time.time()
        # one frequency task at a time: two parallel sweep tasks need ~23 GB on this laptop
        hfss.analyze(cores=CORES, tasks=1, use_auto_settings=False)
        solve_s = round(time.time() - t0)
        print(f"{design}: solved in {solve_s} s", flush=True)
        EXPORT.mkdir(parents=True, exist_ok=True)
        try:
            hfss.post.export_model_picture(full_name=str(EXPORT / f"{design}_model.png"), show_axis=True,
                                           show_grid=False, show_ruler=True, width=1600, height=1000)
        except Exception as e:  # noqa: BLE001
            print("model picture failed:", e)
        ts = hfss.export_touchstone(setup="Setup1", sweep="Sweep", output_file=str(EXPORT / f"{design}.s{len(ports)}p"))
        print("touchstone:", ts)
        centre = ports[(N * N) // 2]
        f, s = s11_curve(hfss, centre)
        th, ph, et, ep = farfield(hfss, ports)
        g_peak, e_peak = realized_gain_centre(hfss, ports, centre)
        try:
            conv = hfss.setups[0].get_solution_data  # noqa: F841
        except Exception:  # noqa: BLE001
            pass
        np.savez_compressed(EXPORT / f"{design}_farfield.npz", theta=th, phi=ph, Et=et, Ep=ep,
                            centres=np.array(centres), ports=np.array(ports), f_s11=f, s11_centre_db=s,
                            centre_realized_gain_peak=g_peak, centre_rEtotal_at_peak=e_peak,
                            L=L, x0=x0, W=W, h=H, pitch=PITCH, solve_s=solve_s)
        print(f"{design}: centre realized gain peak {10*np.log10(g_peak):.2f} dBi; saved far fields", flush=True)
        hfss.save_project()
    finally:
        hfss.release_desktop(close_projects=True, close_desktop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "array"], required=True)
    ap.add_argument("--L", type=float, default=None)
    ap.add_argument("--x0", type=float, default=None)
    ap.add_argument("--radome", action="store_true")
    ap.add_argument("--cores", type=int, default=CORES)
    a = ap.parse_args()
    CORES = a.cores
    WORK.mkdir(exist_ok=True)
    if a.stage == "tune":
        stage_tune()
    else:
        L, x0 = a.L, a.x0
        if L is None:
            best = json.load(open(EXPORT / "tune.json"))["best"]
            L, x0 = best["L"], best["x0"]
        stage_array(L, x0, a.radome)
