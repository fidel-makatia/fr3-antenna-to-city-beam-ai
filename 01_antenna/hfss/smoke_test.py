"""Launch AEDT non-graphically, solve a tiny probe-fed patch, print S11 at a few frequencies. Licence / API check."""
import sys
import time
from pathlib import Path

from ansys.aedt.core import Hfss

WORK = Path.home() / "hfss_p1"
WORK.mkdir(exist_ok=True)
t0 = time.time()
hfss = Hfss(project=str(WORK / "smoke.aedt"), design="smoke", solution_type="Modal",
            version="2025.2", non_graphical=True, new_desktop=True, close_on_exit=True)
print("AEDT up in", round(time.time() - t0), "s")
try:
    m = hfss.materials.add_material("RO4350B_s")
    m.permittivity = 3.66
    m.dielectric_loss_tangent = 0.0037
    h, W, L, x0 = 1.524, 13.1, 9.6, 2.0
    hfss.modeler.create_box([-20, -20, 0], [40, 40, h], name="sub", material="RO4350B_s")
    gnd = hfss.modeler.create_rectangle("XY", [-20, -20, 0], [40, 40], name="gnd")
    hole = hfss.modeler.create_circle("XY", [x0, 0, 0], 0.65, name="hole")
    hfss.modeler.subtract(gnd, hole, keep_originals=True)
    patch = hfss.modeler.create_rectangle("XY", [-L / 2, -W / 2, h], [L, W], name="patch")
    hfss.assign_perfect_e(assignment=[gnd.name, patch.name], name="PEC")
    pin = hfss.modeler.create_cylinder("Z", [x0, 0, 0], 0.25, h, name="pin", material="pec")
    ring = hfss.modeler.create_circle("XY", [x0, 0, 0], 0.65, name="port1")
    inner = hfss.modeler.create_circle("XY", [x0, 0, 0], 0.25, name="pin_cut")
    hfss.modeler.subtract(ring, inner, keep_originals=False)
    hfss.lumped_port(assignment=ring.name, integration_line=[[x0 + 0.25, 0, 0], [x0 + 0.65, 0, 0]],
                     impedance=50, name="P1")
    region = hfss.modeler.create_region([15, 15, 15, 15, 15, 15], "Absolute Offset")
    hfss.assign_radiation_boundary_to_objects(region)
    setup = hfss.create_setup("Setup1", Frequency="7.5GHz", MaximumPasses=8, MaxDeltaS=0.03)
    sweep = setup.add_sweep("Sweep", sweep_type="Interpolating")
    sweep.props["RangeStart"], sweep.props["RangeEnd"], sweep.props["RangeCount"] = "6GHz", "9GHz", 61
    sweep.props["RangeType"] = "LinearCount"
    sweep.update()
    t1 = time.time()
    hfss.analyze(cores=12)
    print("solved in", round(time.time() - t1), "s")
    d = hfss.post.get_solution_data(expressions=["dB(S(P1,P1))"], setup_sweep_name="Setup1 : Sweep")
    f = d.primary_sweep_values
    s = d.data_real()
    i = min(range(len(s)), key=lambda k: s[k])
    print(f"min S11 {s[i]:.1f} dB at {f[i]} GHz; S11 at 7.5: {s[min(range(len(f)), key=lambda k: abs(float(f[k]) - 7.5))]:.1f} dB")
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    sys.exit(1)
finally:
    hfss.save_project()
    hfss.release_desktop(close_projects=True, close_desktop=True)
