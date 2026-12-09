"""60 s Blender clip, photoreal version (Cycles): how AI beam selection works in the Austin digital twin.

Same data and storyline as make_clip.py; realistic look: procedural building facades with window grids (some lit),
asphalt roads with lane markings, sidewalks, street trees, golden-hour sky. Renders to renders_real/.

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
STILL = int(ARGS[ARGS.index("--still") + 1]) if "--still" in ARGS else None
SAMPLES = int(ARGS[ARGS.index("--samples") + 1]) if "--samples" in ARGS else 40
PCT = int(ARGS[ARGS.index("--pct") + 1]) if "--pct" in ARGS else 100
FSTEP = int(ARGS[ARGS.index("--fstep") + 1]) if "--fstep" in ARGS else 1
RENDERS = HERE / "renders_real"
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


# ----------------------------------------------------------------------------- realistic materials
CTX = HERE / "context"            # prep_context.py: NAIP aerial imagery + OSM skyline (visual only)
NAIP_INNER, NAIP_OUTER = 800.0, 3000.0


def naip_color(nt, which="auto"):
    """Colour of the USDA NAIP aerial photo under the shading point (world x, y in the scene's UTM frame).
    'auto' uses the 0.4 m/px inner tile inside +-800 m and the 1.5 m/px outer tile elsewhere."""
    N_, L_ = nt.nodes, nt.links
    geo = N_.new("ShaderNodeNewGeometry")

    def tile(name, half):
        mp = N_.new("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (0.5, 0.5, 0)
        mp.inputs["Scale"].default_value = (0.5 / half, 0.5 / half, 1)
        L_.new(geo.outputs["Position"], mp.inputs["Vector"])
        tx = N_.new("ShaderNodeTexImage")
        tx.image = bpy.data.images.load(str(CTX / f"{name}.jpg"), check_existing=True)
        tx.extension = "EXTEND"
        tx.interpolation = "Cubic"
        L_.new(mp.outputs[0], tx.inputs["Vector"])
        return tx.outputs["Color"]
    if which == "inner":
        return tile("naip_inner", NAIP_INNER)
    if which == "outer":
        return tile("naip_outer", NAIP_OUTER)
    sep = N_.new("ShaderNodeSeparateXYZ"); L_.new(geo.outputs["Position"], sep.inputs[0])
    fac = None
    for ax in ("X", "Y"):
        ab = N_.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; L_.new(sep.outputs[ax], ab.inputs[0])
        lt = N_.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = NAIP_INNER - 5
        L_.new(ab.outputs[0], lt.inputs[0])
        if fac is None:
            fac = lt.outputs[0]
        else:
            mu = N_.new("ShaderNodeMath"); mu.operation = "MULTIPLY"
            L_.new(fac, mu.inputs[0]); L_.new(lt.outputs[0], mu.inputs[1]); fac = mu.outputs[0]
    mix = N_.new("ShaderNodeMix"); mix.data_type = "RGBA"
    L_.new(fac, mix.inputs["Factor"])
    L_.new(tile("naip_outer", NAIP_OUTER), mix.inputs["A"])
    L_.new(tile("naip_inner", NAIP_INNER), mix.inputs["B"])
    return mix.outputs["Result"]


def photo_mat(name, which, rough=0.9, gloss=False):
    """Ground / water from the aerial photo."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    col = naip_color(nt, which)
    if gloss:   # water: darker photo colour, smooth, small ripples
        dk = nt.nodes.new("ShaderNodeMix"); dk.data_type = "RGBA"; dk.blend_type = "MULTIPLY"
        dk.inputs["Factor"].default_value = 1.0
        dk.inputs["B"].default_value = (0.55, 0.6, 0.6, 1)
        nt.links.new(col, dk.inputs["A"]); col = dk.outputs["Result"]
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.6
        nz.inputs["Detail"].default_value = 8
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.08
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    nt.links.new(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    return m


def glass_mat(name="curtain_wall"):
    """Glass curtain wall for towers: reflective glass with mullions and spandrel bands, tint varies per building,
    a few lit floors; rooftops from the aerial photo."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N_, L_ = nt.nodes, nt.links
    out = N_["Material Output"]
    N_.remove(N_["Principled BSDF"])
    geo = N_.new("ShaderNodeNewGeometry")

    def math(op, a, v=None, b=None):
        n = N_.new("ShaderNodeMath"); n.operation = op
        L_.new(a, n.inputs[0])
        if b is not None:
            L_.new(b, n.inputs[1])
        elif v is not None:
            n.inputs[1].default_value = v
        return n.outputs[0]
    up = N_.new("ShaderNodeCombineXYZ"); up.inputs[2].default_value = 1.0
    cr = N_.new("ShaderNodeVectorMath"); cr.operation = "CROSS_PRODUCT"
    L_.new(geo.outputs["Normal"], cr.inputs[0]); L_.new(up.outputs[0], cr.inputs[1])
    nm = N_.new("ShaderNodeVectorMath"); nm.operation = "NORMALIZE"; L_.new(cr.outputs[0], nm.inputs[0])
    dt = N_.new("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"
    L_.new(nm.outputs[0], dt.inputs[0]); L_.new(geo.outputs["Position"], dt.inputs[1])
    sep = N_.new("ShaderNodeSeparateXYZ"); L_.new(geo.outputs["Position"], sep.inputs[0])
    sepn = N_.new("ShaderNodeSeparateXYZ"); L_.new(geo.outputs["Normal"], sepn.inputs[0])
    fu = math("FRACT", math("DIVIDE", dt.outputs["Value"], v=3.0))
    fw = math("FRACT", math("DIVIDE", sep.outputs["Z"], v=4.0))
    mull = math("LESS_THAN", fu, v=0.04)                 # vertical mullions
    span = math("GREATER_THAN", fw, v=0.86)              # floor-slab spandrel band
    frame = math("MAXIMUM", mull, b=span)
    # per-building tint
    bpos = N_.new("ShaderNodeVectorMath"); bpos.operation = "SNAP"
    L_.new(geo.outputs["Position"], bpos.inputs[0]); bpos.inputs[1].default_value = (60, 60, 1000)
    bn = N_.new("ShaderNodeTexWhiteNoise"); bn.noise_dimensions = "3D"; L_.new(bpos.outputs[0], bn.inputs["Vector"])
    ramp = N_.new("ShaderNodeValToRGB"); ramp.color_ramp.interpolation = "CONSTANT"
    tints = [(0.10, 0.17, 0.22), (0.07, 0.12, 0.13), (0.16, 0.15, 0.13), (0.20, 0.22, 0.24), (0.05, 0.09, 0.15)]
    els = ramp.color_ramp.elements
    els[0].position = 0.0; els[0].color = (*tints[0], 1)
    els[1].position = 0.2; els[1].color = (*tints[1], 1)
    for k, c in enumerate(tints[2:]):
        e = els.new(0.4 + 0.2 * k); e.color = (*c, 1)
    L_.new(bn.outputs["Value"], ramp.inputs["Fac"])
    glass = N_.new("ShaderNodeBsdfPrincipled")
    L_.new(ramp.outputs["Color"], glass.inputs["Base Color"])
    glass.inputs["Metallic"].default_value = 0.9
    glass.inputs["Roughness"].default_value = 0.05
    # a few lit floors behind the glass
    cell = N_.new("ShaderNodeCombineXYZ")
    L_.new(math("FLOOR", math("DIVIDE", dt.outputs["Value"], v=3.0)), cell.inputs[0])
    L_.new(math("FLOOR", math("DIVIDE", sep.outputs["Z"], v=4.0)), cell.inputs[1])
    wn = N_.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "3D"; L_.new(cell.outputs[0], wn.inputs["Vector"])
    glass.inputs["Emission Color"].default_value = (1.0, 0.78, 0.5, 1)
    L_.new(math("MULTIPLY", math("GREATER_THAN", wn.outputs["Value"], v=0.97), v=1.0),
           glass.inputs["Emission Strength"])
    metal = N_.new("ShaderNodeBsdfPrincipled")
    metal.inputs["Base Color"].default_value = (0.32, 0.33, 0.34, 1)
    metal.inputs["Metallic"].default_value = 0.7
    metal.inputs["Roughness"].default_value = 0.35
    mix = N_.new("ShaderNodeMixShader")
    L_.new(frame, mix.inputs[0]); L_.new(glass.outputs[0], mix.inputs[1]); L_.new(metal.outputs[0], mix.inputs[2])
    roof = N_.new("ShaderNodeBsdfPrincipled")
    L_.new(naip_color(nt), roof.inputs["Base Color"])
    roof.inputs["Roughness"].default_value = 0.9
    vert = math("LESS_THAN", math("ABSOLUTE", sepn.outputs["Z"]), v=0.5)
    mix2 = N_.new("ShaderNodeMixShader")
    L_.new(vert, mix2.inputs[0]); L_.new(roof.outputs[0], mix2.inputs[1]); L_.new(mix.outputs[0], mix2.inputs[2])
    L_.new(mix2.outputs[0], out.inputs["Surface"])
    return m


def split_by_height(ob, tall_mat, low_mat, h_tall=45.0):
    """Separate a merged building mesh into loose parts, glass for towers, masonry for the rest."""
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts = list(bpy.context.selected_objects)
    for p in parts:
        zs = [v.co.z for v in p.data.vertices]
        p.data.materials.clear()
        p.data.materials.append(tall_mat if zs and max(zs) - min(zs) >= h_tall else low_mat)
    return parts


def import_ctx(name, mat):
    bpy.ops.wm.ply_import(filepath=str(CTX / f"{name}.ply"))
    ob = bpy.context.selected_objects[0]
    ob.name = name
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    return ob


def facade_mat():
    """Window grid on every vertical wall (tangent coordinate from the face normal), per-building wall colour,
    random lit windows, gravel roofs."""
    m = bpy.data.materials.new("facade")
    m.use_nodes = True
    nt = m.node_tree
    N_, L_ = nt.nodes, nt.links
    out = N_["Material Output"]
    N_.remove(N_["Principled BSDF"])
    geo = N_.new("ShaderNodeNewGeometry")
    up = N_.new("ShaderNodeCombineXYZ"); up.inputs[2].default_value = 1.0
    cr = N_.new("ShaderNodeVectorMath"); cr.operation = "CROSS_PRODUCT"
    L_.new(geo.outputs["Normal"], cr.inputs[0]); L_.new(up.outputs[0], cr.inputs[1])
    nm = N_.new("ShaderNodeVectorMath"); nm.operation = "NORMALIZE"; L_.new(cr.outputs[0], nm.inputs[0])
    dt = N_.new("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"
    L_.new(nm.outputs[0], dt.inputs[0]); L_.new(geo.outputs["Position"], dt.inputs[1])
    sep = N_.new("ShaderNodeSeparateXYZ"); L_.new(geo.outputs["Position"], sep.inputs[0])
    sepn = N_.new("ShaderNodeSeparateXYZ"); L_.new(geo.outputs["Normal"], sepn.inputs[0])

    def math(op, a, b=None, v=None):
        n = N_.new("ShaderNodeMath"); n.operation = op
        (L_.new(a, n.inputs[0]) if not isinstance(a, float) else n.inputs[0].__setattr__("default_value", a))
        if b is not None:
            L_.new(b, n.inputs[1])
        elif v is not None:
            n.inputs[1].default_value = v
        return n.outputs[0]
    u = math("DIVIDE", dt.outputs["Value"], v=2.6)
    w = math("DIVIDE", sep.outputs["Z"], v=3.7)
    fu, fw = math("FRACT", u), math("FRACT", w)
    win = math("MULTIPLY", math("GREATER_THAN", fu, v=0.14), math("LESS_THAN", fu, v=0.86))
    win = math("MULTIPLY", win, math("GREATER_THAN", fw, v=0.24))
    win = math("MULTIPLY", win, math("LESS_THAN", fw, v=0.88))
    vert = math("LESS_THAN", math("ABSOLUTE", sepn.outputs["Z"]), v=0.5)
    win = math("MULTIPLY", win, vert)
    win = math("MULTIPLY", win, math("GREATER_THAN", sep.outputs["Z"], v=1.5))
    # per-window random (lit or not) and per-building random (wall colour)
    cell = N_.new("ShaderNodeCombineXYZ")
    L_.new(math("FLOOR", u), cell.inputs[0]); L_.new(math("FLOOR", w), cell.inputs[1])
    wn = N_.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "3D"; L_.new(cell.outputs[0], wn.inputs["Vector"])
    lit = math("GREATER_THAN", wn.outputs["Value"], v=0.93)
    bpos = N_.new("ShaderNodeVectorMath"); bpos.operation = "SNAP"
    L_.new(geo.outputs["Position"], bpos.inputs[0]); bpos.inputs[1].default_value = (45, 45, 1000)
    bn = N_.new("ShaderNodeTexWhiteNoise"); bn.noise_dimensions = "3D"; L_.new(bpos.outputs[0], bn.inputs["Vector"])
    ramp = N_.new("ShaderNodeValToRGB"); ramp.color_ramp.interpolation = "CONSTANT"
    els = ramp.color_ramp.elements
    cols = [(0.44, 0.40, 0.34), (0.27, 0.26, 0.26), (0.38, 0.20, 0.14), (0.50, 0.48, 0.45), (0.15, 0.17, 0.19)]
    els[0].position = 0.0; els[0].color = (*cols[0], 1)
    els[1].position = 0.2; els[1].color = (*cols[1], 1)
    for k, c in enumerate(cols[2:]):
        e = els.new(0.4 + 0.2 * k); e.color = (*c, 1)
    L_.new(bn.outputs["Value"], ramp.inputs["Fac"])
    wall = N_.new("ShaderNodeBsdfPrincipled")
    L_.new(ramp.outputs["Color"], wall.inputs["Base Color"])
    wall.inputs["Roughness"].default_value = 0.85
    nz = N_.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.0
    bp = N_.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.15
    L_.new(nz.outputs["Fac"], bp.inputs["Height"]); L_.new(bp.outputs["Normal"], wall.inputs["Normal"])
    glass = N_.new("ShaderNodeBsdfPrincipled")
    glass.inputs["Base Color"].default_value = (0.16, 0.20, 0.24, 1)
    glass.inputs["Roughness"].default_value = 0.08
    glass.inputs["Metallic"].default_value = 0.75
    glass.inputs["Emission Color"].default_value = (1.0, 0.72, 0.42, 1)
    L_.new(math("MULTIPLY", lit, v=2.5), glass.inputs["Emission Strength"])
    mix = N_.new("ShaderNodeMixShader")
    L_.new(win, mix.inputs[0]); L_.new(wall.outputs[0], mix.inputs[1]); L_.new(glass.outputs[0], mix.inputs[2])
    # roofs: the real rooftop from the aerial photo
    roof = N_.new("ShaderNodeBsdfPrincipled")
    L_.new(naip_color(nt), roof.inputs["Base Color"])
    roof.inputs["Roughness"].default_value = 0.9
    mix2 = N_.new("ShaderNodeMixShader")
    L_.new(vert, mix2.inputs[0]); L_.new(roof.outputs[0], mix2.inputs[1]); L_.new(mix.outputs[0], mix2.inputs[2])
    L_.new(mix2.outputs[0], out.inputs["Surface"])
    return m


def noisy_mat(name, color, rough, scale=20.0, var=0.25, bump=0.2):
    m = principled(name, color, rough)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*(c * (1 - var) for c in color), 1)
    ramp.color_ramp.elements[1].color = (*(min(1, c * (1 + var)) for c in color), 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"]); nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def roads_and_trees(sc, roads=True):
    if roads:
        _roads(sc)
    _trees(sc)


def _roads(sc):
    streets = json.load(open(ROOT / "02_scene/austin/streets.geojson"))
    me = bpy.data.meshes.new("roads")
    bm = bmesh.new()
    dash = bmesh.new()
    for f in streets["features"]:
        g = f["geometry"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for ln in lines:
            for (x0, y0, *_), (x1, y1, *_) in zip(ln[:-1], ln[1:]):
                d = Vector((x1 - x0, y1 - y0, 0))
                L = d.length
                if L < 1e-3:
                    continue
                n = Vector((-d.y, d.x, 0)).normalized()
                a, b = Vector((x0, y0, 0.06)), Vector((x1, y1, 0.06))
                bm.faces.new([bm.verts.new(v) for v in (a - n * 7, b - n * 7, b + n * 7, a + n * 7)])
                u = d.normalized()
                s = 0.0
                while s + 3 < L:
                    p, q = a + u * s + Vector((0, 0, 0.02)), a + u * (s + 3) + Vector((0, 0, 0.02))
                    dash.faces.new([dash.verts.new(v) for v in (p - n * 0.08, q - n * 0.08, q + n * 0.08, p + n * 0.08)])
                    s += 9
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("roads", me); sc.collection.objects.link(ob)
    me.materials.append(noisy_mat("asphalt", (0.035, 0.036, 0.04), 0.8, scale=60, var=0.35, bump=0.3))
    me2 = bpy.data.meshes.new("lane_dashes"); dash.to_mesh(me2); dash.free()
    ob2 = bpy.data.objects.new("lane_dashes", me2); sc.collection.objects.link(ob2)
    me2.materials.append(principled("lane_paint", (0.85, 0.82, 0.7), 0.5))


def _trees(sc):
    # trees: trunk + two overlapping canopy blobs, instanced
    trunk_m = principled("bark", (0.12, 0.08, 0.05), 0.9)
    leaf_m = noisy_mat("leaves", (0.07, 0.16, 0.05), 0.85, scale=4, var=0.4, bump=0.6)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.22, depth=3.2, location=(0, 0, 1.6), vertices=8)
    tr = bpy.context.active_object; tr.data.materials.append(trunk_m)
    bpy.ops.mesh.primitive_ico_sphere_add(radius=2.6, subdivisions=2, location=(0, 0, 5.0))
    c1 = bpy.context.active_object; c1.scale = (1, 1, 0.85); c1.data.materials.append(leaf_m)
    bpy.ops.mesh.primitive_ico_sphere_add(radius=1.9, subdivisions=2, location=(0.9, 0.5, 6.0))
    c2 = bpy.context.active_object; c2.data.materials.append(leaf_m)
    for o in (tr, c1, c2):
        o.select_set(True)
    bpy.context.view_layer.objects.active = tr
    bpy.ops.object.join()
    proto = bpy.context.active_object
    proto.name = "tree_proto"
    proto.hide_render = True
    proto.location = (0, 0, -1000)
    for i, (x, y, s) in enumerate(json.load(open(HERE / "trees.json"))):
        t_ = bpy.data.objects.new(f"tree{i}", proto.data)
        t_.location = (x, y, 0)
        t_.scale = (s, s, s)
        t_.rotation_euler = (0, 0, (i * 2.399) % 6.283)
        sc.collection.objects.link(t_)


# ----------------------------------------------------------------------------- scene
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, N_FRAMES
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev
            prefs.get_devices()
            ok = False
            for d_ in prefs.devices:
                d_.use = d_.type == dev
                ok = ok or d_.use
            if ok:
                break
        except Exception:
            continue
    sc.cycles.device = "GPU"
    sc.cycles.samples = 16 if PREVIEW else SAMPLES
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = 50 if PREVIEW else PCT
    sc.frame_step = FSTEP
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass

    sc.view_settings.exposure = -0.7
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    sky = world.node_tree.nodes.new("ShaderNodeTexSky")
    for st_ in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
        try:
            sky.sky_type = st_
            break
        except Exception:
            continue
    try:
        sky.sun_elevation = math.radians(16)
        sky.sun_rotation = math.radians(235)
    except Exception:
        pass
    world.node_tree.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.3

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.2
    sun.data.angle = math.radians(1.0)
    sun.data.color = (1.0, 0.78, 0.55)                 # golden hour
    sun.rotation_euler = (math.radians(74), 0, math.radians(235 - 180))
    sc.collection.objects.link(sun)
    fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "SUN"))
    fill.data.energy = 0.25
    fill.data.color = (0.6, 0.75, 1.0)
    fill.rotation_euler = (math.radians(60), 0, math.radians(150))
    sc.collection.objects.link(fill)

    # ray-traced twin buildings (same geometry as the radio simulation): glass towers, masonry low-rise
    glass, masonry = glass_mat(), facade_mat()
    split_by_height(import_ply("buildings", masonry), glass, masonry)
    # surrounding skyline from OpenStreetMap (visual context only, not ray-traced)
    import_ctx("context_tall", glass)
    import_ctx("context_low", masonry)
    # ground: real aerial photo (USDA NAIP), 0.4 m/px inside +-800 m, 1.5 m/px out to +-3 km, plain beyond
    bpy.ops.mesh.primitive_plane_add(size=2 * NAIP_INNER, location=(0, 0, 0.0))
    bpy.context.active_object.data.materials.append(photo_mat("ground_photo", "inner"))
    bpy.ops.mesh.primitive_plane_add(size=2 * NAIP_OUTER, location=(0, 0, -0.12))
    bpy.context.active_object.data.materials.append(photo_mat("ground_photo_outer", "outer"))
    bpy.ops.mesh.primitive_plane_add(size=40000, location=(0, 0, -0.4))
    bpy.context.active_object.data.materials.append(
        noisy_mat("far_ground", (0.13, 0.14, 0.10), 0.9, scale=0.002, var=0.4, bump=0.0))
    water = import_ply("water", photo_mat("lake", "inner", rough=0.07, gloss=True))
    water.location.z = 0.08
    roads_and_trees(sc, roads=False)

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
    band_m = emission_mat("band_m", (0.0, 0.0, 0.0), strength=0.0, alpha=0.0)
    for name, y0, y1 in (("band_top", h - 0.36, h + 0.05), ("band_bot", -h - 0.05, -h + 0.24)):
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
    key_alpha(card_m, S6, 0.0)                     # results card is drawn in 2D by composite_real.py

    T = {}
    spec = {"head": (0.11, WHITE, True, (-w + 0.08, h - 0.17)),
            "sub": (0.068, (0.85, 0.89, 0.95), False, (-w + 0.08, h - 0.29)),
            "count": (0.09, ORANGE, True, (-w + 0.08, -h + 0.08)),
            "status": (0.064, WHITE, False, (w - 0.08, -h + 0.09)),
            "c1": (0.2, ORANGE, True, (0, 0.42)), "c2": (0.2, ORANGE, True, (0, 0.05)),
            "c3": (0.2, ORANGE, True, (0, -0.32)), "c4": (0.06, (0.75, 0.82, 0.92), False, (0, -0.68))}
    for k, (size, col, bold, (x, y)) in spec.items():
        align = "RIGHT" if k == "status" else ("CENTER" if k in ("c1", "c2", "c3", "c4") else "LEFT")
        ob = text_obj("t_" + k, size, col, bold, align)
        ob.parent = cam
        ob.location = (x, y, d + 0.03)
        T[k] = ob
        ob.hide_render = True                      # captions are drawn in 2D by composite_real.py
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
            t["count"] = "Beams measured: 8 wide + 2 narrow = 10 (not 64), in the serving sector"
            t["status"] = "AI picks its top-2 beams"
        else:
            k = min(len(users) - 1, (f - WALK0) // WALK_STEP)
            u = users[k]
            t["sub"] = "Walking a street the model never saw in training  |  real ray-traced beams, real AI decisions"
            t["count"] = "10 beams per decision instead of 64 (within the serving sector)"
            t["status"] = ("AI found the best beam" if u["hit"]
                           else f"AI missed the best beam: {u['loss_db']:.1f} dB lost")
    elif f < S6:
        t["head"] = "Coverage with the HFSS antenna"
        t["sub"] = "Downlink SINR at street level, 200 MHz at 7.5 GHz  |  blue = weak, orange = strong"
        t["count"] = "70% of streets above 20 dB SINR (68% at today's 3.6 GHz)"
    else:
        t["c1"] = f"{100 * st['top2_hit']:.0f}% best beam found"
        t["c2"] = "6.4x fewer narrow-beam measurements"
        t["c3"] = f"{st['mean_loss_db']:.2f} dB average loss"
        t["c4"] = ("Within the serving sector  |  Ansys HFSS  |  NVIDIA Sionna RT  |  scikit-learn  |  "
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
    json.dump({f: text_for(f) for f in range(1, N_FRAMES + 1)}, open(HERE / "captions.json", "w"))
    renders = RENDERS
    renders.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "clip_real.blend"))
    sc.render.image_settings.file_format = "PNG"
    if PREVIEW or STILL:
        for f in ([STILL] if STILL else (90, 300, 560, 850, 1000, 1450, 1700)):
            sc.frame_set(f)
            sc.render.filepath = str(renders / f"preview_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
        return
    sc.render.filepath = str(renders / "frame_")
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)


main()
