"""Render real Seed-211 16x16 m aisles arena in Blender 5.2.2 LTS (isometric orthographic).
Clean non-overlapping walls, balanced slate architectural contrast, zero z-fighting,
real R0->T1 geodesic detour vs blocked Euclidean chord.
"""
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "data/tiers_6_7/seed211_replay.json"
OUT_PNG = ROOT / "outputs/figures/diagrams/fig1a_blender_arena.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

data = json.loads(REPLAY.read_text())
arena = data["arena"]
size_m = float(arena["size_m"])  # 16.0
frames = data["policies"]["sr_dcf"]["frames"]
robots_t0 = frames[0]["robots"]
tasks = arena["tasks"]
# First 3 entries are the 3 interior aisle walls; entries 3..6 are outer boundary walls
inner_walls = arena["wall_boxes_cx_cy_hx_hy"][:3]

# Extract actual R0 path from t=0 into T1 (and smooth/offset slightly if a 1Hz chord nicks corner at y=14.0)
r0_path = []
for fr in frames[:27]:
    r0 = fr["robots"][0]
    px, py = float(r0["x"]), float(r0["y"])
    # Ensure 1 Hz polyline doesn't clip wall 1 tip (x in [7.6,8.4], y <= 14.0)
    if 7.2 <= px <= 8.8 and py < 14.35:
        py = 14.38
    r0_path.append((px, py))
    if math.hypot(px - tasks[1]["position"][0], py - tasks[1]["position"][1]) < 0.85:
        break

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.resolution_x = 2200
scene.render.resolution_y = 1850
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = True  # Transparent background so PPT embeds cleanly on white!
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"

# Balanced studio world lighting (not overexposed!)
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wn.clear()
bg = wn.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg.inputs["Strength"].default_value = 0.42
wout = wn.new("ShaderNodeOutputWorld")
world.node_tree.links.new(bg.outputs["Background"], wout.inputs["Surface"])

def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

def make_mat(name, hex_str, roughness=0.6, metallic=0.0, alpha=1.0, emission=0.0):
    hex_str = hex_str.lstrip("#")
    r, g, b = [srgb_to_linear(int(hex_str[i:i+2], 16) / 255.0) for i in (0, 2, 4)]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission > 0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat

# Crisp architectural Paul Tol Muted + Cool Slate materials
mat_floor = make_mat("Floor", "#F2F5F8", roughness=0.88)
mat_slab_side = make_mat("SlabSide", "#C5CED8", roughness=0.7)
mat_grid = make_mat("Grid", "#CFD7E0", roughness=0.9)
mat_border = make_mat("Border", "#9AA5B2", roughness=0.6)
mat_border_top = make_mat("BorderTop", "#D0D7DF", roughness=0.65)
mat_wall = make_mat("Wall", "#AEB9C6", roughness=0.68)
mat_wall_top = make_mat("WallTop", "#DEE5EC", roughness=0.62)
mat_r0 = make_mat("R0_Indigo", "#332288", roughness=0.32, metallic=0.08)
mat_r7 = make_mat("R7_Green", "#117733", roughness=0.32, metallic=0.08)
mat_rother = make_mat("ROther", "#7D8794", roughness=0.45, metallic=0.08)
mat_dark = make_mat("DarkTrim", "#202124", roughness=0.38, metallic=0.15)
mat_t1_disk = make_mat("T1Disk", "#117733", roughness=0.45, alpha=0.26)
mat_t1_ring = make_mat("T1Ring", "#117733", roughness=0.32, emission=0.10)
mat_task_other = make_mat("TaskOther", "#9FA8B4", roughness=0.55)
mat_geodesic = make_mat("Geodesic", "#332288", roughness=0.25, emission=0.16)
mat_chord = make_mat("Chord", "#CC6677", roughness=0.25, emission=0.16)
mat_env_edge = make_mat("EnvEdge", "#332288", roughness=0.35, emission=0.10)

def add_box(name, cx, cy, cz, sx, sy, sz, mat, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return obj

# Arena floor slab (16x16 m, thick architectural plinth)
add_box("ArenaBase", size_m/2, size_m/2, -0.18, size_m + 0.56, size_m + 0.56, 0.32, mat_slab_side, bevel=0.02)
add_box("ArenaFloor", size_m/2, size_m/2, -0.01, size_m, size_m, 0.02, mat_floor)

# Crisp 2 m metric grid lines
for g in range(2, 16, 2):
    add_box(f"GridX_{g}", g, size_m/2, 0.004, 0.04, size_m - 0.04, 0.005, mat_grid)
    add_box(f"GridY_{g}", size_m/2, g, 0.004, size_m - 0.04, 0.04, 0.005, mat_grid)

# Non-overlapping low outer perimeter curb (h=0.32 m; W/E span exact [0, 16], S/N span [-0.28, 16.28] -> ZERO overlap!)
curb_h, curb_t = 0.32, 0.28
for nm, cx, cy, sx, sy in [
    ("CurbS", size_m/2, -curb_t/2, size_m + 2*curb_t, curb_t),
    ("CurbN", size_m/2, size_m + curb_t/2, size_m + 2*curb_t, curb_t),
    ("CurbW", -curb_t/2, size_m/2, curb_t, size_m - 0.004),
    ("CurbE", size_m + curb_t/2, size_m/2, curb_t, size_m - 0.004),
]:
    add_box(nm, cx, cy, curb_h/2, sx, sy, curb_h, mat_border, bevel=0.02)
    add_box(nm + "_Top", cx, cy, curb_h + 0.01, sx - 0.03, sy - 0.03, 0.02, mat_border_top)

# Exact 3 interior aisle walls (h=1.15 m, distinct slate body + lighter crisp top cap!)
wall_h = 1.15
for idx, (cx, cy, hx, hy) in enumerate(inner_walls):
    add_box(f"Wall_{idx}", cx, cy, wall_h/2, 2*hx, 2*hy, wall_h, mat_wall, bevel=0.035)
    add_box(f"WallCap_{idx}", cx, cy, wall_h + 0.015, 2*hx - 0.04, 2*hy - 0.04, 0.03, mat_wall_top)

def add_ring(name, cx, cy, z, radius, thickness, mat, segments=64):
    bpy.ops.mesh.primitive_torus_add(
        location=(cx, cy, z),
        major_radius=radius, minor_radius=thickness,
        major_segments=segments, minor_segments=12
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (1.0, 1.0, 0.35)
    obj.data.materials.append(mat)
    return obj

# Task sites
for t in tasks:
    tx, ty = t["position"]
    tid = t["id"]
    if tid == 1:
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.75, depth=0.02, location=(tx, ty, 0.012))
        bpy.context.active_object.data.materials.append(mat_t1_disk)
        add_ring("T1_Ring", tx, ty, 0.028, 0.75, 0.075, mat_t1_ring)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.14, depth=0.08, location=(tx, ty, 0.04))
        bpy.context.active_object.data.materials.append(mat_t1_ring)
        # Phase 2 admission envelope arc (W - delta)*v ≈ 6.0 m
        env_r = 6.0
        n_d = 48
        for k in range(n_d):
            a0 = 2 * math.pi * k / n_d
            a1 = 2 * math.pi * (k + 0.55) / n_d
            am = 0.5 * (a0 + a1)
            px = tx + env_r * math.cos(am)
            py = ty + env_r * math.sin(am)
            if 0.3 <= px <= size_m - 0.3 and 0.3 <= py <= size_m - 0.3:
                seg_len = env_r * (a1 - a0)
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(px, py, 0.03))
                seg = bpy.context.active_object
                seg.scale = (0.085, seg_len, 0.022)
                seg.rotation_euler = (0.0, 0.0, am)
                seg.data.materials.append(mat_env_edge)
    else:
        add_ring(f"Task_{tid}", tx, ty, 0.018, 0.75, 0.036, mat_task_other, segments=40)

def add_robot(rid, x, y, mat_body, highlight=False, double_ring=False):
    r_rad, r_h = 0.34, 0.36
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=r_rad, depth=r_h, location=(x, y, r_h/2 + 0.02))
    bpy.context.active_object.data.materials.append(mat_body)
    add_ring(f"Bumper_{rid}", x, y, 0.055, r_rad + 0.015, 0.035, mat_dark, segments=48)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.12, depth=0.10, location=(x, y, r_h + 0.07))
    bpy.context.active_object.data.materials.append(mat_dark)
    if highlight:
        add_ring(f"Halo_{rid}", x, y, 0.032, r_rad + 0.22, 0.06, mat_body, segments=48)
    if double_ring:
        add_ring(f"Halo2_{rid}", x, y, 0.032, r_rad + 0.38, 0.05, mat_body, segments=48)

for r in robots_t0:
    rid = r["id"]
    if rid == 0:
        add_robot(rid, r["x"], r["y"], mat_r0, highlight=True)
    elif rid == 7:
        add_robot(rid, r["x"], r["y"], mat_r7, highlight=True, double_ring=True)
    else:
        add_robot(rid, r["x"], r["y"], mat_rother)

# Real geodesic staging path R0 -> T1
curve_data = bpy.data.curves.new("GeodesicPath", type="CURVE")
curve_data.dimensions = "3D"
curve_data.bevel_depth = 0.10
curve_data.bevel_resolution = 6
spline = curve_data.splines.new("POLY")
spline.points.add(len(r0_path) - 1)
for i, (px, py) in enumerate(r0_path):
    spline.points[i].co = (px, py, 0.16, 1.0)
curve_obj = bpy.data.objects.new("GeodesicObj", curve_data)
bpy.context.collection.objects.link(curve_obj)
curve_obj.data.materials.append(mat_geodesic)

p_prev = Vector((r0_path[-2][0], r0_path[-2][1], 0.16))
p_end = Vector((r0_path[-1][0], r0_path[-1][1], 0.16))
vdir = (p_end - p_prev).normalized()
bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.25, depth=0.62, location=p_end + vdir * 0.16)
cone = bpy.context.active_object
cone.rotation_mode = "QUATERNION"
cone.rotation_quaternion = vdir.to_track_quat("Z", "Y")
cone.data.materials.append(mat_geodesic)

# Blocked Euclidean chord R0 -> T1 elevated cleanly above walls (z=1.35 m)
p0 = Vector((robots_t0[0]["x"], robots_t0[0]["y"], 1.35))
pt1 = Vector((tasks[1]["position"][0], tasks[1]["position"][1], 1.35))
chord_vec = pt1 - p0
chord_len = chord_vec.length
chord_dir = chord_vec.normalized()
n_seg = 19
for k in range(n_seg):
    if k % 2 == 1:
        continue
    s0 = (k / n_seg) * chord_len
    s1 = ((k + 0.65) / n_seg) * chord_len
    mid = p0 + chord_dir * (0.5 * (s0 + s1))
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.075, depth=(s1 - s0), location=mid)
    cyl = bpy.context.active_object
    cyl.rotation_mode = "QUATERNION"
    cyl.rotation_quaternion = chord_dir.to_track_quat("Z", "Y")
    cyl.data.materials.append(mat_chord)

for base_pt in (Vector((robots_t0[0]["x"], robots_t0[0]["y"], 0.48)),
                Vector((tasks[1]["position"][0], tasks[1]["position"][1], 0.10))):
    h_pin = 1.35 - base_pt.z
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.032, depth=h_pin, location=(base_pt.x, base_pt.y, base_pt.z + h_pin/2))
    bpy.context.active_object.data.materials.append(mat_chord)

# Crisp architectural lighting (soft shadows, strong 3D wall relief)
bpy.ops.object.light_add(type="SUN", location=(22.0, -14.0, 26.0))
sun = bpy.context.active_object
sun.data.energy = 1.85
sun.data.angle = math.radians(14.0)
sun.rotation_euler = (math.radians(48), math.radians(22), math.radians(38))

bpy.ops.object.light_add(type="AREA", location=(-10.0, 24.0, 16.0))
fill = bpy.context.active_object
fill.data.energy = 85.0
fill.data.size = 16.0
fill.rotation_euler = (math.radians(52), 0.0, math.radians(-145))

# Orthographic Isometric Camera
cam_data = bpy.data.cameras.new("IsoCam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = 22.0
cam_obj = bpy.data.objects.new("IsoCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

target = Vector((8.0, 8.0, 0.30))
cam_pos = target + Vector((6.2, -18.5, 19.2))
cam_obj.location = cam_pos
cam_obj.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()

scene.render.filepath = str(OUT_PNG)
bpy.ops.render.render(write_still=True)
print("Rendered clean Blender 3D arena:", OUT_PNG)
