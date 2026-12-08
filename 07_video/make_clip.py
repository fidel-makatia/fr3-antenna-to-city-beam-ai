"""60 s Blender clip: how AI beam selection works in the Austin digital twin. Driven by real simulation data.

Scenes (30 fps, 1800 frames):
  1   0- 6 s  flyover of the ray-traced downtown Austin twin
  2   6-13 s  rooftop panel: 8x8 array of the HFSS-designed patch element
  3  13-25 s  today: exhaustive sweep of all 64 narrow beams toward a user
  4  25-43 s  AI: 8 wide beams -> model picks 2 narrow beams; user walks a held-out street, real AI decisions
  5  43-52 s  SINR coverage map (HFSS antenna)
  6  52-60 s  results card

Every beam direction is a real codebook beam of the serving sector; best beams, AI picks and losses come from
07_video/video_data.json (prep_video_data.py, same model and split as 05_beam_ai). Panels are enlarged for visibility.

Run (Blender 5.x):
  blender -b -P 07_video/make_clip.py -- --preview      # a few stills at half resolution -> renders/preview_*.png
  blender -b -P 07_video/make_clip.py                   # all frames -> renders/frame_####.png (resumable)
"""
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = json.load(open(HERE / "video_data.json"))
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in ARGS
FPS, N_FRAMES = 30, 1800
ORANGE, CYAN, WHITE = (1.0, 0.42, 0.08), (0.15, 0.75, 1.0), (0.95, 0.97, 1.0)
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"

# timeline (frames)
S2, S3, SWEEP0, S4, AI_PICK, WALK0, S5, S6 = 181, 391, 421, 761, 831, 871, 1291, 1561
SWEEP_STEP, WIDE_STEP, WALK_STEP = 5, 8, 10

# ----------------------------------------------------------------------------- helpers
def set_interp(kind):
    bpy.context.preferences.edit.keyframe_new_interpolation_type = kind


def emission_mat(name, color, strength=4.0, alpha=1.0, fade=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    val = nt.nodes.new("ShaderNodeValue")
    val.name = "alpha"
    val.outputs[0].default_value = alpha
    if fade:   # fade along the cone (generated z = 0 at apex, 1 at the far end)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.15
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
        nt.links.new(tc.outputs["Generated"], sep.inputs[0])
        nt.links.new(sep.outputs["Z"], inv.inputs[1])
        nt.links.new(inv.outputs[0], mul.inputs[0])
        nt.links.new(val.outputs[0], mul.inputs[1])
        fac = mul.outputs[0]
    else:
        fac = val.outputs[0]
    nt.links.new(fac, mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    for attr, v in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        if hasattr(m, attr):
            try:
                setattr(m, attr, v)
            except Exception:
                pass
    m.use_backface_culling = False
    return m


def key_alpha(mat, frame, value):
    node = mat.node_tree.nodes["alpha"]
    node.outputs[0].default_value = value
    node.outputs[0].keyframe_insert("default_value", frame=frame)


def principled(name, color, rough=0.8, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    return m


def import_ply(name, mat):
    bpy.ops.wm.ply_import(filepath=str(ROOT / "02_scene/austin/meshes" / f"{name}.ply"))
    ob = bpy.context.selected_objects[0]
    ob.name = name
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    return ob


def cone(name, tan_h, tan_v, mat, segs=40):
    """Apex at origin, opening along +Z, elliptical section tan_h (local x) by tan_v (local y) at z = 1."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    apex = bm.verts.new((0, 0, 0))
    ring = [bm.verts.new((tan_h * math.cos(a), tan_v * math.sin(a), 1.0))
            for a in (2 * math.pi * i / segs for i in range(segs))]
    for i in range(segs):
        bm.faces.new((apex, ring[i], ring[(i + 1) % segs]))
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    me.materials.append(mat)
    ob.rotation_mode = "QUATERNION"
    return ob


def aim(direction):
    """Quaternion that turns local +Z to `direction`, local x horizontal (so beam width is az x el)."""
    z = Vector(direction).normalized()
    x = Vector((0, 0, 1)).cross(z)
    x = x.normalized() if x.length > 1e-6 else Vector((1, 0, 0))
    y = z.cross(x)
    return Matrix((x, y, z)).transposed().to_quaternion()


def key_beam(ob, frame, origin, direction, length, show=True):
    ob.location = origin
    ob.rotation_quaternion = aim(direction)
    ob.scale = (length, length, length)
    ob.hide_render = not show
    ob.hide_viewport = not show
    for path in ("location", "rotation_quaternion", "scale", "hide_render", "hide_viewport"):
        ob.keyframe_insert(path, frame=frame)


def key_hidden(ob, frame, hidden):
    ob.hide_render = hidden
    ob.hide_viewport = hidden
    ob.keyframe_insert("hide_render", frame=frame)
    ob.keyframe_insert("hide_viewport", frame=frame)


def text_obj(name, size, color, bold=False, align="LEFT"):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = ""
    cu.size = size
    cu.align_x = align
    try:
        cu.font = bpy.data.fonts.load(FONT_B if bold else FONT, check_existing=True)
    except Exception:
        pass
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    cu.materials.append(emission_mat(name + "_m", color, strength=1.6))
    return ob


# ----------------------------------------------------------------------------- scene
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, N_FRAMES
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    try:
        sc.eevee.taa_render_samples = 16
    except Exception:
        pass
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = 50 if PREVIEW else 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass

    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.012, 0.02, 0.045, 1)
    bg.inputs["Strength"].default_value = 1.0

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.data.color = (1.0, 0.93, 0.85)
    sun.rotation_euler = (math.radians(48), 0, math.radians(-35))
    sc.collection.objects.link(sun)
    fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "SUN"))
    fill.data.energy = 0.8
    fill.data.color = (0.6, 0.75, 1.0)
    fill.rotation_euler = (math.radians(60), 0, math.radians(150))
    sc.collection.objects.link(fill)

    import_ply("buildings", principled("bld", (0.42, 0.48, 0.58), 0.85, emit=0.03))
    import_ply("ground", principled("gnd", (0.035, 0.045, 0.06), 0.95))
    water = import_ply("water", principled("wat", (0.03, 0.11, 0.22), 0.25))
    water.location.z = 0.05

    # streets: thin light lines from the OSM street centre lines
    streets = json.load(open(ROOT / "02_scene/austin/streets.geojson"))
    me = bpy.data.meshes.new("streets")
    bm = bmesh.new()
    for f in streets["features"]:
        g = f["geometry"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for ln in lines:
            for (x0, y0), (x1, y1) in zip(ln[:-1], ln[1:]):
                d = Vector((x1 - x0, y1 - y0, 0))
                if d.length < 1e-3:
                    continue
                n = Vector((-d.y, d.x, 0)).normalized() * 0.6
                a, b = Vector((x0, y0, 0.12)), Vector((x1, y1, 0.12))
                bm.faces.new([bm.verts.new(v) for v in (a - n, b - n, b + n, a + n)])
    bm.to_mesh(me); bm.free()
    st = bpy.data.objects.new("streets", me)
    sc.collection.objects.link(st)
    me.materials.append(emission_mat("street_m", (0.35, 0.45, 0.6), strength=0.6, alpha=0.7))

    # SINR coverage overlay
    x0, x1, y0, y1 = DATA["sinr_extent"]
    bpy.ops.mesh.primitive_plane_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, 0.35))
    cov = bpy.context.active_object
    cov.name = "sinr"
    cov.scale = (x1 - x0, y1 - y0, 1)
    m = bpy.data.materials.new("sinr_m")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(HERE / "sinr_map.png"))
    tex.interpolation = "Closest"
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.3
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
    val = nt.nodes.new("ShaderNodeValue"); val.name = "alpha"; val.outputs[0].default_value = 0.0
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mul.inputs[0])
    nt.links.new(val.outputs[0], mul.inputs[1])
    nt.links.new(mul.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    for attr, v in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        if hasattr(m, attr):
            try:
                setattr(m, attr, v)
            except Exception:
                pass
    cov.data.materials.append(m)
    return sc, m


def panels(sc):
    """One enlarged 8x8 patch panel per sector (2.6 m square, not to scale) + a mast per site."""
    body = principled("panel_body", (0.85, 0.87, 0.9), 0.4)
    patch = principled("patch", (0.95, 0.55, 0.2), 0.3, emit=0.6)
    out = {}
    for s in DATA["sectors"]:
        me = bpy.data.meshes.new(s["name"])
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((0.25, 2.6, 2.6, 1)))
        for f in bm.faces:
            f.material_index = 0
        pitch = 2.6 / 8
        for i in range(8):
            for j in range(8):
                c = Vector((0.14, (i - 3.5) * pitch, (j - 3.5) * pitch))
                r = bmesh.ops.create_cube(bm, size=1.0,
                                          matrix=Matrix.Translation(c) @ Matrix.Diagonal((0.04, 0.17, 0.17, 1)))
                for v in r["verts"]:
                    for f in v.link_faces:
                        f.material_index = 1
        bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new(s["name"], me)
        me.materials.append(body); me.materials.append(patch)
        sc.collection.objects.link(ob)
        ob.location = s["pos"]
        ob.rotation_euler = (0, math.radians(8), math.radians(s["yaw_deg"]))   # yaw, then 8 deg downtilt
        out[s["name"]] = ob
    mast = principled("mast", (0.6, 0.62, 0.66), 0.5)
    for st in DATA["sites"]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=st["z"] - st["roof"] + 1.5,
                                            location=(st["x"], st["y"], (st["z"] + st["roof"]) / 2))
        bpy.context.active_object.data.materials.append(mast)
    return out


# ----------------------------------------------------------------------------- animation
def animate(sc, cov_mat):
    users = DATA["users"]
    secs = DATA["sectors"]
    u0 = users[0]
    s0 = secs[u0["sector"]]

    # camera with a target empty
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 32
    cam.data.clip_end = 6000
    sc.collection.objects.link(cam)
    sc.camera = cam
    tgt = bpy.data.objects.new("tgt", None)
    sc.collection.objects.link(tgt)
    tc = cam.constraints.new("TRACK_TO")
    tc.target = tgt
    tc.track_axis, tc.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"

    set_interp("BEZIER")

    def key_cam(f, loc, look):
        cam.location = loc; cam.keyframe_insert("location", frame=f)
        tgt.location = look; tgt.keyframe_insert("location", frame=f)

    # 1. flyover: orbit from south-west to south-east, descending
    for i, f in enumerate(range(1, S2, 30)):
        a = math.radians(-140 + 60 * i / 6)
        key_cam(f, (560 * math.cos(a), 560 * math.sin(a), 420 - 25 * i), (0, -20, 20))
    # 2. close on the serving panel of the first user
    p0 = Vector(s0["pos"])
    yaw = math.radians(s0["yaw_deg"])
    bore = Vector((math.cos(yaw), math.sin(yaw), -0.14))
    side = Vector((-math.sin(yaw), math.cos(yaw), 0))
    key_cam(S2 + 40, p0 + bore * 30 + side * 14 + Vector((0, 0, 9)), p0 + Vector((0, 0, -2)))
    key_cam(S2 + 150, p0 + bore * 11 + side * 6 + Vector((0, 0, 2.5)), p0)
    key_cam(S3 - 5, p0 + bore * 12 + side * 7 + Vector((0, 0, 3)), p0)
    # 3-4. steep elevated view framing the site and the whole street (fixed, slow drift)
    upos = [Vector((u["x"], u["y"], 1.5)) for u in users]
    cen = (sum(upos, Vector()) / len(upos)) * 0.65 + p0 * 0.35
    cen.z = 5
    view = Vector((-35, 165, 250))
    key_cam(S3 + 30, cen + view * 0.8, cen)
    key_cam(S4, cen + view * 0.85 + Vector((15, 0, 0)), cen)
    key_cam(WALK0, cen + view * 0.95, cen)
    key_cam(S5 - 1, cen + view * 1.0 + Vector((40, 0, 0)), cen + Vector((10, 0, 0)))
    # 5. rise to an overview for the coverage map
    key_cam(S5 + 90, Vector((-60, -420, 640)), Vector((0, -10, 0)))
    key_cam(S6, Vector((40, -380, 660)), Vector((10, 0, 0)))
    key_cam(N_FRAMES, Vector((120, -330, 640)), Vector((20, 10, 0)))

    # user marker
    set_interp("LINEAR")
    bpy.ops.mesh.primitive_uv_sphere_add(radius=2.2, location=upos[0])
    user = bpy.context.active_object
    user.name = "user"
    user.data.materials.append(emission_mat("user_m", WHITE, strength=6.0))
    key_hidden(user, 1, True)
    key_hidden(user, S3, False)
    user.location = upos[0]; user.keyframe_insert("location", frame=S3)
    for k, pos in enumerate(upos):
        user.location = pos
        user.keyframe_insert("location", frame=WALK0 + k * WALK_STEP)
    key_hidden(user, S5 + 60, True)

    # beams
    set_interp("CONSTANT")
    narrow_m = emission_mat("narrow_m", ORANGE, strength=5.0, alpha=0.55, fade=True)
    cand_m = emission_mat("cand_m", (1.0, 0.8, 0.4), strength=3.0, alpha=0.25, fade=True)
    wide_m = emission_mat("wide_m", CYAN, strength=3.0, alpha=0.32, fade=True)
    NT, WT_H, WT_V = 0.12, 0.24, 0.45
    main = cone("beam_main", NT, NT, narrow_m)
    cand = cone("beam_cand", NT, NT, cand_m)
    wide = cone("beam_wide", WT_H, WT_V, wide_m)
    for ob in (main, cand, wide):
        key_hidden(ob, 1, True)

    o0 = Vector(s0["pos"])
    L0 = (upos[0] - o0).length * 1.05
    # 3. exhaustive sweep, 64 beams, then show the best one
    for b in range(64):
        key_beam(main, SWEEP0 + b * SWEEP_STEP, o0, s0["a"][b], L0)
    key_beam(main, SWEEP0 + 64 * SWEEP_STEP, o0, s0["a"][u0["best"]], L0)
    key_hidden(main, S4, True)
    # 4. eight wide beams, then the AI's 2 narrow candidates
    for b in range(8):
        key_beam(wide, S4 + b * WIDE_STEP, o0, s0["b"][b], L0 * 0.9)
    key_hidden(wide, AI_PICK, True)
    key_beam(main, AI_PICK, o0, s0["a"][u0["ai"][0]], L0)
    key_beam(cand, AI_PICK, o0, s0["a"][u0["ai"][1]], L0)
    # walk: serve the better of the AI's top-2 (that is what a 2-beam refinement sweep returns)
    for k, u in enumerate(users):
        s = secs[u["sector"]]
        o = Vector(s["pos"])
        L = (upos[k] - o).length * 1.05
        pa_pick = u["best"] if u["hit"] else u["ai"][0]
        other = u["ai"][1] if pa_pick == u["ai"][0] else u["ai"][0]
        f = WALK0 + k * WALK_STEP
        key_beam(main, f, o, s["a"][pa_pick], L)
        key_beam(cand, f, o, s["a"][other], L)
    key_hidden(main, S5 + 60, True)
    key_hidden(cand, S5 + 60, True)

    # coverage fade
    set_interp("LINEAR")
    key_alpha(cov_mat, S5 + 20, 0.0)
    key_alpha(cov_mat, S5 + 80, 1.0)
    return cam


def overlays(sc, cam):
    """Text parented to the camera; content set per frame by a handler."""
    d = -3.0
    w = 3.0 * 36 / 32 / 2      # half width at distance 3 (lens 32, 36 mm sensor)
    h = w * 9 / 16
    band_m = emission_mat("band_m", (0.0, 0.0, 0.0), strength=0.0, alpha=0.55)
    for name, y0, y1 in (("band_top", h - 0.42, h + 0.05), ("band_bot", -h - 0.05, -h + 0.3)):
        bpy.ops.mesh.primitive_plane_add(size=1)
        b = bpy.context.active_object
        b.name = name
        b.scale = (2 * w + 0.2, y1 - y0, 1)
        b.location = (0, (y0 + y1) / 2, d + 0.01)
        b.parent = cam
        b.data.materials.append(band_m)
    card_m = emission_mat("card_m", (0.0, 0.0, 0.0), strength=0.0, alpha=0.0)
    bpy.ops.mesh.primitive_plane_add(size=1)
    card = bpy.context.active_object
    card.name = "card"
    card.scale = (2 * w + 0.4, 2 * h + 0.4, 1)
    card.location = (0, 0, d + 0.02)
    card.parent = cam
    card.data.materials.append(card_m)
    set_interp("LINEAR")
    key_alpha(card_m, S6, 0.0)
    key_alpha(card_m, S6 + 30, 0.86)

    T = {}
    spec = {"head": (0.11, WHITE, True, (-w + 0.08, h - 0.17)),
            "sub": (0.062, (0.75, 0.82, 0.92), False, (-w + 0.08, h - 0.33)),
            "count": (0.1, ORANGE, True, (-w + 0.08, -h + 0.1)),
            "status": (0.068, WHITE, False, (w - 0.08, -h + 0.11)),
            "c1": (0.2, ORANGE, True, (0, 0.42)), "c2": (0.2, ORANGE, True, (0, 0.05)),
            "c3": (0.2, ORANGE, True, (0, -0.32)), "c4": (0.06, (0.75, 0.82, 0.92), False, (0, -0.68))}
    for k, (size, col, bold, (x, y)) in spec.items():
        align = "RIGHT" if k == "status" else ("CENTER" if k in ("c1", "c2", "c3", "c4") else "LEFT")
        ob = text_obj("t_" + k, size, col, bold, align)
        ob.parent = cam
        ob.location = (x, y, d + 0.03)
        T[k] = ob
    return T


def text_for(f):
    users = DATA["users"]
    st = DATA["stats"]
    t = dict(head="", sub="", count="", status="", c1="", c2="", c3="", c4="")
    if f < S2:
        t["head"] = "Downtown Austin, as a 6G digital twin"
        t["sub"] = "Real building footprints, ray-traced with NVIDIA Sionna RT  |  7.5 GHz (FR3) network, 3 rooftop sites"
    elif f < S3:
        t["head"] = "Each panel: an 8x8 phased array"
        t["sub"] = "Patch element designed full-wave in Ansys HFSS (with radome)  |  panel enlarged for visibility"
    elif f < S4:
        t["head"] = "Today: try every beam"
        t["sub"] = "The base station sweeps all 64 narrow beams to find the best one for this user"
        if f >= SWEEP0:
            n = min(64, (f - SWEEP0) // SWEEP_STEP + 1)
            t["count"] = f"Beams measured: {n} / 64"
            if f >= SWEEP0 + 64 * SWEEP_STEP:
                t["status"] = "Best beam found, after 64 measurements"
    elif f < S5:
        t["head"] = "With AI: measure 8 wide beams, predict the best narrow one"
        t["sub"] = "A model trained in the twin picks 2 candidate beams from the 8 wide-beam powers"
        if f < AI_PICK:
            t["count"] = f"Wide beams measured: {min(8, (f - S4) // WIDE_STEP + 1)} / 8"
        elif f < WALK0:
            t["count"] = "Beams measured: 8 wide + 2 narrow = 10 (not 64)"
            t["status"] = "AI picks its top-2 beams"
        else:
            k = min(len(users) - 1, (f - WALK0) // WALK_STEP)
            u = users[k]
            t["sub"] = "Walking a street the model never saw in training  |  real ray-traced beams, real AI decisions"
            t["count"] = "10 beams per decision instead of 64"
            t["status"] = ("AI found the best beam" if u["hit"]
                           else f"AI missed the best beam: {u['loss_db']:.1f} dB lost")
    elif f < S6:
        t["head"] = "Coverage with the HFSS antenna"
        t["sub"] = "Downlink SINR at street level, 200 MHz at 7.5 GHz  |  blue = weak, orange = strong"
        t["count"] = "70% of streets above 20 dB SINR (68% at today's 3.6 GHz)"
    else:
        t["c1"] = f"{100 * st['top2_hit']:.0f}% best beam found"
        t["c2"] = "6.4x fewer beam measurements"
        t["c3"] = f"{st['mean_loss_db']:.2f} dB average loss"
        t["c4"] = ("Ansys HFSS  |  NVIDIA Sionna RT  |  scikit-learn  |  "
                   "Simulation: held-out Austin streets, no field measurements")
    return t


def install_handler(T):
    def upd(scene, depsgraph=None):
        t = text_for(scene.frame_current)
        for k, ob in T.items():
            if ob.data.body != t[k]:
                ob.data.body = t[k]
    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(upd)
    upd(bpy.context.scene)


def main():
    sc, cov_mat = build()
    panels(sc)
    cam = animate(sc, cov_mat)
    T = overlays(sc, cam)
    install_handler(T)
    renders = HERE / "renders"
    renders.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "clip.blend"))
    sc.render.image_settings.file_format = "PNG"
    if PREVIEW:
        for f in (90, 300, 560, 760, 800, 850, 1000, 1200, 1450, 1700):
            sc.frame_set(f)
            sc.render.filepath = str(renders / f"preview_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
        return
    sc.render.filepath = str(renders / "frame_")
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)


main()
