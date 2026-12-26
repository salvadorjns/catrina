"""CATRINA scenes for Blender (runs INSIDE Blender: the bpy module of a Python with `pip install bpy`, or
`blender --background --python blender_scene.py -- job.json`). It imports nothing from CATRINA: the job file
(JSON) and its arrays (NPZ) written by catrina.render describe every scene, and this script only builds them
and renders them with Cycles.

The look is the one of ALEBRIJE 5.2 (Barrera, Jimenez-Rosas, Salazar-Barrientos, Rocha-Rinza, Anderson, J.
Comput. Chem., submitted 2026): ball-and-stick molecules drawn by blmol (C. S. Hartley; ALEBRIJE version),
Principled surfaces with roughness 0.2 and metallic 0.5, positive lobes teal (#008E94) and negative lobes wine,
a ring of point lights around the molecule and Cycles with OpenImageDenoise when the build has it.

Works with Blender 3.3 LTS and newer (tested with the bpy module 5.3.1). Version differences handled here:
node socket names of the Principled BSDF (3.x / 4.x), material.use_nodes (removed in 6.0), mesh polygon
loop_total (read-only since 4.0), colour attributes (3.2+).
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

import bpy                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _say(*a):
    print("[catrina-render]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ the scene
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        import addon_utils
        addon_utils.enable("cycles", default_set=True)
    except Exception as exc:                    # a Blender executable has Cycles built in
        _say("cycles add-on:", exc)
    return bpy.context.scene


def setup_render(scene, sc, threads):
    r = scene.render
    r.engine = "CYCLES"
    c = scene.cycles
    c.device = "CPU"
    c.samples = int(sc.get("samples", 64))
    try:
        c.use_adaptive_sampling = True
        c.adaptive_threshold = float(sc.get("noise_threshold", 0.02))
    except Exception:
        pass
    den = False
    try:
        import _cycles
        den = bool(getattr(_cycles, "with_openimagedenoise", False))
    except Exception:
        pass
    if den:
        c.use_denoising = True
        try:
            c.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
    else:
        c.use_denoising = False
    c.max_bounces = 8
    c.diffuse_bounces = 3
    c.glossy_bounces = 4
    c.transmission_bounces = 8
    c.transparent_max_bounces = 24
    try:
        c.caustics_reflective = False
        c.caustics_refractive = False
    except Exception:
        pass
    r.threads_mode = "FIXED"
    r.threads = max(1, int(threads))
    w, h = sc["resolution"]
    r.resolution_x, r.resolution_y, r.resolution_percentage = int(w), int(h), 100
    r.film_transparent = sc.get("background", "white") == "transparent"
    im = r.image_settings
    im.file_format = "PNG"
    im.color_mode = "RGBA" if r.film_transparent else "RGB"
    im.color_depth = "8"
    im.compression = 15
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except Exception:
        pass
    scene.view_settings.exposure = float(sc.get("exposure", 0.0))
    return den


def world(scene, sc):
    """Background seen by the camera (white, black or a colour) and a soft ambient light that is not."""
    w = bpy.data.worlds.new("catrina_world")
    scene.world = w
    if hasattr(w, "use_nodes"):
        w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    amb = nt.nodes.new("ShaderNodeBackground")
    amb.inputs["Color"].default_value = (1, 1, 1, 1)
    amb.inputs["Strength"].default_value = float(sc.get("ambient", 0.35))
    bg = sc.get("background", "white")
    col = {"white": (1, 1, 1), "black": (0, 0, 0), "transparent": (1, 1, 1)}.get(bg, None)
    if col is None:
        col = tuple(float(x) for x in bg)
    cam = nt.nodes.new("ShaderNodeBackground")
    cam.inputs["Color"].default_value = (*col, 1)
    cam.inputs["Strength"].default_value = 1.0
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(amb.outputs[0], mix.inputs[1])
    nt.links.new(cam.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def lights(scene, sc):
    """The point lights of ALEBRIJE (13 at +-2..3 units around the origin, 100 W) scaled to the size and the
    centre of the scene, so that a 2 A diatomic and a 15 A cluster are lit alike."""
    c = np.asarray(sc.get("center", (0, 0, 0)), float)
    s = max(1.0, float(sc.get("size", 3.0)) / 3.0)
    e = float(sc.get("light_energy", 100.0)) * s * s
    pts = [(0, -2, 3), (0, 2, 3), (0, 0, -3), (0, 3, 0), (0, -3, 0), (3, 0, 0), (-3, 0, 0), (-2, 0, 3), (2, 0, 3),
           (2, -2, 3), (2, 2, 3), (-2, -2, 3), (2, 2, 3)]
    for k, p in enumerate(pts):
        ld = bpy.data.lights.new(f"light{k}", "POINT")
        ld.energy = e
        try:
            ld.shadow_soft_size = float(sc.get("light_size", 0.6)) * s
        except Exception:
            pass
        ob = bpy.data.objects.new(f"light{k}", ld)
        scene.collection.objects.link(ob)
        ob.location = tuple(c + s * np.asarray(p, float))


def camera(scene, sc):
    cd = bpy.data.cameras.new("camera")
    cd.lens = float(sc.get("lens", 70.0))
    cd.sensor_width = 36.0
    cd.sensor_fit = "HORIZONTAL"
    cd.clip_start = 0.01
    cd.clip_end = 10000.0
    ob = bpy.data.objects.new("camera", cd)
    scene.collection.objects.link(ob)
    scene.camera = ob
    set_camera(ob, sc["camera"])
    return ob


def set_camera(ob, M):
    import mathutils
    ob.matrix_world = mathutils.Matrix([list(map(float, row)) for row in M])


# ------------------------------------------------------------------------------------------------ materials
def _input(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return None


def material(name, spec):
    """Principled material: colour (linear RGB), alpha, roughness, metallic, emission, vertex colours."""
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    col = list(spec.get("color", (0.0, 0.556, 0.580)))[:3]
    _input(bsdf, "Base Color").default_value = (*col, 1.0)
    _input(bsdf, "Roughness").default_value = float(spec.get("roughness", 0.2))
    _input(bsdf, "Metallic").default_value = float(spec.get("metallic", 0.5))
    a = float(spec.get("alpha", 1.0))
    if a < 1.0:
        _input(bsdf, "Alpha").default_value = a
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass
    tr = float(spec.get("transmission", 0.0))
    if tr > 0:
        s = _input(bsdf, "Transmission Weight", "Transmission")
        if s is not None:
            s.default_value = tr
    em = spec.get("emission")
    if em:
        s = _input(bsdf, "Emission Color", "Emission")
        if s is not None:
            s.default_value = (*list(em)[:3], 1.0)
        s = _input(bsdf, "Emission Strength")
        if s is not None:
            s.default_value = float(spec.get("emission_strength", 1.0))
    if spec.get("vertex_colors"):
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "Col"
        nt.links.new(at.outputs["Color"], _input(bsdf, "Base Color"))
        if em:
            s = _input(bsdf, "Emission Color", "Emission")
            if s is not None:
                nt.links.new(at.outputs["Color"], s)
    mat.diffuse_color = (*col, a)
    return mat


# ------------------------------------------------------------------------------------------------ geometry
def mesh(scene, name, verts, faces, mat, colors=None):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32).reshape(-1, 3)
    faces = np.asarray(faces, np.int32).reshape(-1, 3)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    try:
        me.polygons.foreach_set("loop_total", np.full(len(faces), 3, np.int32))
    except Exception:
        pass                                      # 4.0+: loop_total follows loop_start
    me.update(calc_edges=True)
    me.validate(verbose=False)
    try:
        me.shade_smooth()
    except Exception:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    if colors is not None:
        c = np.asarray(colors, np.float32).reshape(-1, 4)
        try:
            at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
            at.data.foreach_set("color", c.ravel())
        except Exception as exc:
            _say("vertex colours not set:", exc)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def curves(scene, name, lines, closed, radius, mat):
    """Polylines as tubes (streamlines)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = float(radius)
    cu.bevel_resolution = 3
    try:
        cu.use_fill_caps = True
    except Exception:
        pass
    for L, cl in zip(lines, closed):
        L = np.asarray(L, float)
        sp = cu.splines.new("POLY")
        sp.points.add(len(L) - 1)
        co = np.hstack([L, np.ones((len(L), 1))]).astype(np.float32)
        sp.points.foreach_set("co", co.ravel())
        sp.use_cyclic_u = bool(cl)
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    scene.collection.objects.link(ob)
    return ob


def sphere_mesh(name, r, seg=24):
    import bmesh
    bm = bmesh.new()
    try:
        bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=r)
    except TypeError:
        bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, diameter=2 * r)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def instancer(scene, name, n, radius, mat):
    """n spheres placed at the vertices of a point mesh (one object; the points move frame by frame)."""
    pm = bpy.data.meshes.new(name + "_pts")
    pm.vertices.add(n)
    po = bpy.data.objects.new(name + "_pts", pm)
    scene.collection.objects.link(po)
    sm = sphere_mesh(name + "_bead", radius)
    sm.materials.append(mat)
    so = bpy.data.objects.new(name + "_bead", sm)
    scene.collection.objects.link(so)
    so.parent = po
    po.instance_type = "VERTS"
    return po


def molecule(scene, spec):
    """Ball and stick through blmol (ALEBRIJE): bonds radius 0.05 A white, atoms 0.2 of their radius."""
    import blmol
    M = blmol.Molecule(name="molecule")
    for i, (z, x, y, w) in enumerate(spec["atoms"]):
        M.add_atom(blmol.Atom(int(z), np.array((x, y, w), float), i + 1))
    for i, j, o in spec.get("bonds", []):
        M.add_bond(int(i) + 1, int(j) + 1, int(o))
    st = spec.get("style", {})
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):              # blmol prints every bond it adds
        if M.bonds:
            M.draw_bonds(units="A", radius=float(st.get("bond_radius", 0.05)), color=st.get("bond_color", "white"))
        M.draw_atoms(units="A", scale=float(st.get("atom_scale", 0.2)), color="by_element")
    # blmol materials keep their colour in diffuse_color: move it to the Principled node (as ALEBRIJE does)
    for ob in list(scene.collection.objects) + list(bpy.data.objects):
        if ob.type != "MESH" or not ob.name.startswith(("molecule", "atom", "bond")):
            continue
        for slot in ob.material_slots:
            m = slot.material
            if m is None:
                continue
            if hasattr(m, "use_nodes"):
                m.use_nodes = True
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if b is None:
                continue
            _input(b, "Base Color").default_value = tuple(m.diffuse_color[:4])
            _input(b, "Roughness").default_value = float(st.get("roughness", 0.2))
            _input(b, "Metallic").default_value = float(st.get("metallic", 0.5))


# ------------------------------------------------------------------------------------------------ one scene
def build(scene, sc, arrays):
    world(scene, sc)
    lights(scene, sc)
    if sc.get("molecule"):
        molecule(scene, sc["molecule"])
    for k, m in enumerate(sc.get("meshes", [])):
        mat = material(f"surf{k}", m)
        cols = arrays[m["colors"]] if m.get("colors") else None
        mesh(scene, m.get("name", f"surf{k}"), arrays[m["verts"]], arrays[m["faces"]], mat, cols)
    for k, c in enumerate(sc.get("curves", [])):
        mat = material(f"curve{k}", c)
        flat = arrays[c["points"]]
        cnt = arrays[c["counts"]]
        cl = arrays[c["closed"]] if c.get("closed") else np.zeros(len(cnt), bool)
        lines, i0 = [], 0
        for n in cnt:
            lines.append(flat[i0:i0 + int(n)])
            i0 += int(n)
        curves(scene, c.get("name", f"curve{k}"), lines, cl, c.get("radius", 0.02), mat)
    beads = []
    for k, p in enumerate(sc.get("particles", [])):
        mat = material(f"bead{k}", p)
        beads.append((instancer(scene, f"beads{k}", int(p["n"]), float(p["radius"]), mat), p["positions"]))
    cam = camera(scene, sc)
    return cam, beads


def _png_complete(path):
    """Whole PNG: signature at the start, IEND chunk at the end (same test as catrina.render.png_complete)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            fh.seek(0, 2)
            n = fh.tell()
            if n < 57:
                return False
            fh.seek(n - 12)
            tail = fh.read(12)
    except OSError:
        return False
    return head == b"\x89PNG\r\n\x1a\n" and tail[4:8] == b"IEND"


def render_still(scene, path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def run(job_path):
    job = json.load(open(job_path))
    arrays = dict(np.load(job["arrays"])) if job.get("arrays") else {}
    report = {"blender": bpy.app.version_string, "scenes": []}
    for sc in job["scenes"]:
        t0 = time.time()
        scene = reset()
        den = setup_render(scene, sc, job.get("threads", 1))
        cam, beads = build(scene, sc, arrays)
        rec = {"name": sc["name"], "denoiser": "OpenImageDenoise" if den else "none"}
        if sc.get("blend"):
            try:
                bpy.ops.wm.save_as_mainfile(filepath=sc["blend"])
                rec["blend_saved"] = os.path.exists(sc["blend"])
            except Exception as exc:
                rec["blend_saved"] = False
                rec["blend_error"] = f"{type(exc).__name__}: {exc}"
                _say("blend file not written:", exc)
        film = sc.get("film")
        if film:
            try:
                scene.render.use_persistent_data = True       # keep the BVH of the static objects between frames
            except Exception:
                pass
            os.makedirs(film["frames"], exist_ok=True)
            # frames of an earlier, cut run are reused only for the same scene (hash) and only when whole
            hp = os.path.join(film["frames"], "scene.sha256")
            old = open(hp).read().strip() if os.path.exists(hp) else None
            if film.get("hash") and old != film["hash"]:
                for fn in os.listdir(film["frames"]):
                    if fn.endswith(".png"):
                        os.remove(os.path.join(film["frames"], fn))
                with open(hp, "w") as fh:
                    fh.write(film["hash"] + "\n")
            cams = arrays[film["cameras"]] if film.get("cameras") else None
            nf = int(film["n"])
            done = reused = 0
            for f in range(nf):
                fp = os.path.join(film["frames"], "%05d.png" % f)
                if _png_complete(fp):
                    reused += 1
                    continue                           # a film cut by a time limit goes on from here
                for po, key in beads:
                    P = arrays[key][f].astype(np.float32)
                    po.data.vertices.foreach_set("co", P.ravel())
                    po.data.update()
                if cams is not None:
                    set_camera(cam, cams[f])
                scene.frame_set(f + 1)
                tmp = os.path.join(film["frames"], "%05d.tmp.png" % f)
                render_still(scene, tmp)
                if not _png_complete(tmp):
                    raise RuntimeError(f"frame {f}: Blender wrote no complete PNG")
                os.replace(tmp, fp)                    # atomic: a frame under its final name is always whole
                done += 1
                if done == 1 or f % 12 == 0:
                    _say(f"{sc['name']}: frame {f + 1}/{nf} ({time.time() - t0:.0f} s)")
            rec["frames"] = nf
            rec["frames_rendered"] = done
            rec["frames_reused"] = reused
        else:
            render_still(scene, sc["output"])
        rec["seconds"] = round(time.time() - t0, 2)
        _say(f"{sc['name']}: {rec['seconds']} s")
        report["scenes"].append(rec)
        with open(job["report"] + ".tmp", "w") as fh:
            json.dump(report, fh, indent=1)
        os.replace(job["report"] + ".tmp", job["report"])
    return report


def _job_argument():
    a = sys.argv
    if "--" in a:
        return a[a.index("--") + 1]
    return a[-1]


if __name__ == "__main__":
    run(_job_argument())
