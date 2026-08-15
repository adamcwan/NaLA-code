
import os
import json
import math
import numpy as np
import pybullet as p
import trimesh
from PIL import Image
from copy import deepcopy
from collections import defaultdict

Image.MAX_IMAGE_PIXELS = None


WALL_THICKNESS = 0.3
WALL_HEIGHT_PADDING = 0.3

LARGE_OBJ_VOLUME_THRESHOLD = 0.08  # m^3


OVERLAP_PUSH_ITERATIONS_LARGE = 80
OVERLAP_PUSH_ITERATIONS_SMALL = 40
BOUNDARY_SHRINK_MARGIN = 0.03


PHYSICS_STEPS_PHASE_A = 80
PHYSICS_STEPS_PHASE_B = 200
Z_VELOCITY_CLAMP_UP = 0.2
Z_VELOCITY_CLAMP_DOWN = -3.0


VOXEL_PITCH_LARGE = 0.05
VOXEL_PITCH_SMALL = 0.02


MIN_OVERLAP_TOLERANCE_XY = 0.02
MIN_VOXEL_OVERLAP_RATIO = 0.02


MAX_STEP_PER_ITER = 0.03  # m
MAX_DISP_PHASE1_LARGE = 0.40
MAX_DISP_PHASE1_SMALL = 0.25  # m


ANCHOR_PULL_K = 0.04


MAX_DISPLACEMENT_LARGE = 1.0
MAX_DISPLACEMENT_SMALL = 0.6


SUPPORT_OVERLAP_RATIO = 0.20
SUPPORT_TOP_GAP_TOL = 0.10


def compute_floor_z(scene_height):
    return -scene_height / 2.0


def compute_ceiling_z(scene_height):
    return scene_height / 2.0


def compute_aabb_2d(center_xy, extents_xy):
    half = np.array(extents_xy[:2]) / 2.0
    return center_xy[:2] - half, center_xy[:2] + half


def aabb_overlap_2d(min1, max1, min2, max2):
    ox = min(max1[0], max2[0]) - max(min1[0], min2[0])
    oy = min(max1[1], max2[1]) - max(min1[1], min2[1])
    if ox > 0 and oy > 0:
        return ox, oy
    return 0, 0


def aabb_overlap_3d(pos_a, ext_a, pos_b, ext_b):
    overlaps = []
    for d in range(3):
        lo = max(pos_a[d] - ext_a[d] / 2, pos_b[d] - ext_b[d] / 2)
        hi = min(pos_a[d] + ext_a[d] / 2, pos_b[d] + ext_b[d] / 2)
        if hi > lo:
            overlaps.append(hi - lo)
        else:
            return 0, 0, 0
    return tuple(overlaps)


def clamp_position_to_boundary(pos_2d, extents_2d, boundary_points, margin=0.03):
    from shapely.geometry import Polygon, Point

    poly = Polygon(boundary_points)
    if not poly.is_valid:
        poly = poly.buffer(0)

    max_half = max(extents_2d[0], extents_2d[1]) / 2.0 + margin
    inset_poly = poly.buffer(-max_half)

    if inset_poly.is_empty:
        centroid = poly.centroid
        return np.array([centroid.x, centroid.y])

    if inset_poly.geom_type == "MultiPolygon":
        inset_poly = max(inset_poly.geoms, key=lambda g: g.area)

    pt = Point(pos_2d[0], pos_2d[1])
    if inset_poly.contains(pt):
        return pos_2d.copy()

    nearest = inset_poly.exterior.interpolate(inset_poly.exterior.project(pt))
    return np.array([nearest.x, nearest.y])


def clamp_step_length(delta_xy, max_step=MAX_STEP_PER_ITER):
    """Clamp a 2-vector to have magnitude <= max_step."""
    norm = np.linalg.norm(delta_xy)
    if norm > max_step and norm > 1e-9:
        return delta_xy * (max_step / norm)
    return delta_xy


class VoxelCollisionSystem:
    def __init__(self, pitch=0.03):
        self.pitch = pitch
        self.object_voxels = {}

    def voxelize_box(self, node_name, center, extents, pitch=None):
        if pitch is None:
            pitch = self.pitch

        half = np.array(extents) / 2.0
        min_corner = np.array(center) - half
        max_corner = np.array(center) + half

        ix_min = int(np.floor(min_corner[0] / pitch))
        iy_min = int(np.floor(min_corner[1] / pitch))
        iz_min = int(np.floor(min_corner[2] / pitch))
        ix_max = int(np.ceil(max_corner[0] / pitch))
        iy_max = int(np.ceil(max_corner[1] / pitch))
        iz_max = int(np.ceil(max_corner[2] / pitch))

        voxels = set()
        for ix in range(ix_min, ix_max + 1):
            for iy in range(iy_min, iy_max + 1):
                for iz in range(iz_min, iz_max + 1):
                    voxels.add((ix, iy, iz))

        self.object_voxels[node_name] = voxels
        return voxels

    def voxelize_mesh(self, node_name, mesh, center, pitch=None):
        if pitch is None:
            pitch = self.pitch

        try:
            voxel_grid = mesh.voxelized(pitch)
            filled_points = voxel_grid.points

            voxels = set()
            for pt in filled_points:
                ix = int(np.floor(pt[0] / pitch))
                iy = int(np.floor(pt[1] / pitch))
                iz = int(np.floor(pt[2] / pitch))
                voxels.add((ix, iy, iz))

            self.object_voxels[node_name] = voxels
            return voxels
        except Exception as e:
            print(
                f"    [Info] Mesh voxelization failed for {node_name}: {e}, using box fallback"
            )
            extents = mesh.bounding_box.extents
            return self.voxelize_box(node_name, center, extents, pitch)

    def check_overlap(self, name_a, name_b):
        va = self.object_voxels.get(name_a, set())
        vb = self.object_voxels.get(name_b, set())
        return len(va & vb)

    def get_voxel_count(self, name):
        return len(self.object_voxels.get(name, set()))

    def get_overlap_centroid(self, name_a, name_b):
        va = self.object_voxels.get(name_a, set())
        vb = self.object_voxels.get(name_b, set())
        overlap = va & vb
        if not overlap:
            return None
        overlap_arr = np.array(list(overlap), dtype=float) * self.pitch
        return overlap_arr.mean(axis=0)

    def update_object_position(self, node_name, old_center, new_center, pitch=None):
        if pitch is None:
            pitch = self.pitch
        delta = np.array(new_center) - np.array(old_center)
        dix = int(round(delta[0] / pitch))
        diy = int(round(delta[1] / pitch))
        diz = int(round(delta[2] / pitch))
        old_voxels = self.object_voxels.get(node_name, set())
        new_voxels = {(ix + dix, iy + diy, iz + diz) for (ix, iy, iz) in old_voxels}
        self.object_voxels[node_name] = new_voxels

    def remove_object(self, node_name):
        self.object_voxels.pop(node_name, None)


def classify_objects(objects):
    large = []
    small = []
    for obj in objects:
        ext = obj["extents"]
        volume = ext[0] * ext[1] * ext[2]
        obj["_volume"] = volume
        obj["_is_large"] = volume > LARGE_OBJ_VOLUME_THRESHOLD
        if obj["_is_large"]:
            large.append(obj)
        else:
            small.append(obj)

    large.sort(key=lambda o: o["_volume"], reverse=True)
    small.sort(key=lambda o: o["initial_pos"][2] - o["extents"][2] / 2.0)

    print(
        f"    Large objects ({len(large)}): "
        + ", ".join(f"{o['node_name']}({o['_volume']:.3f}m³)" for o in large)
    )
    print(
        f"    Small objects ({len(small)}): "
        + ", ".join(f"{o['node_name']}({o['_volume']:.4f}m³)" for o in small)
    )

    return large, small


def build_support_graph(large_objects, small_objects, floor_z):
    """"""
    supporter_of = {}
    supportees_of = defaultdict(list)

    for s in small_objects:
        pos_s = np.array(s["initial_pos"], dtype=float)
        ext_s = np.array(s["extents"], dtype=float)
        bottom_s = pos_s[2] - ext_s[2] / 2.0

        best = None
        best_top = floor_z
        best_overlap_ratio = 0.0

        for l in large_objects:
            pos_l = np.array(l["initial_pos"], dtype=float)
            ext_l = np.array(l["extents"], dtype=float)
            top_l = pos_l[2] + ext_l[2] / 2.0

            if top_l > bottom_s + 0.02:
                continue

            if bottom_s - top_l > SUPPORT_TOP_GAP_TOL:
                continue

            min_s, max_s = compute_aabb_2d(pos_s, ext_s)
            min_l, max_l = compute_aabb_2d(pos_l, ext_l)
            ox, oy = aabb_overlap_2d(min_s, max_s, min_l, max_l)
            if ox <= 0 or oy <= 0:
                continue

            small_area = ext_s[0] * ext_s[1] + 1e-10
            ratio = (ox * oy) / small_area
            if ratio < SUPPORT_OVERLAP_RATIO:
                continue

            if (top_l > best_top + 1e-4) or (
                abs(top_l - best_top) < 1e-4 and ratio > best_overlap_ratio
            ):
                best = l
                best_top = top_l
                best_overlap_ratio = ratio

        if best is not None:
            rel_xy = pos_s[:2] - np.array(best["initial_pos"][:2], dtype=float)
            supporter_of[s["node_name"]] = {
                "supporter": best["node_name"],
                "rel_xy": rel_xy,
                "support_top": best_top,
            }
            supportees_of[best["node_name"]].append(s["node_name"])
        else:
            supporter_of[s["node_name"]] = {
                "supporter": None,  # floor
                "rel_xy": pos_s[:2].copy(),
                "support_top": floor_z,
            }

    n_on_furniture = sum(1 for v in supporter_of.values() if v["supporter"] is not None)
    print(
        f"    Support graph: {n_on_furniture}/{len(small_objects)} small objects on furniture"
    )
    for large_name, kids in supportees_of.items():
        if kids:
            print(f"      {large_name} carries: {kids}")

    return supporter_of, supportees_of


def resolve_overlaps_xy_voxel_preserving(
    large_objects,
    small_objects,
    supporter_of,
    supportees_of,
    boundary_points,
    voxel_system,
    iterations=80,
    pitch=0.05,
):
    """"""
    n = len(large_objects)
    if n < 1:
        return

    positions = [np.array(obj["initial_pos"], dtype=float) for obj in large_objects]
    extents_list = [np.array(obj["extents"], dtype=float) for obj in large_objects]
    volumes = [obj["_volume"] for obj in large_objects]
    anchors = [np.array(obj["_orig_pos"], dtype=float) for obj in large_objects]
    cumdisp = np.zeros(n)
    frozen = [False] * n

    name_to_idx = {obj["node_name"]: i for i, obj in enumerate(large_objects)}
    small_lookup = {s["node_name"]: s for s in small_objects}

    for i, obj in enumerate(large_objects):
        voxel_system.voxelize_box(
            obj["node_name"], positions[i], extents_list[i], pitch
        )

    def translate_supportees(large_idx, dx, dy):
        """"""
        large_name = large_objects[large_idx]["node_name"]
        for sname in supportees_of.get(large_name, []):
            s = small_lookup.get(sname)
            if s is None:
                continue
            old_pos = list(s["initial_pos"])
            s["initial_pos"][0] = old_pos[0] + dx
            s["initial_pos"][1] = old_pos[1] + dy

    for iteration in range(iterations):
        any_overlap = False
        max_overlap_count = 0

        for i in range(n):
            if frozen[i]:
                continue
            for j in range(i + 1, n):
                if frozen[j] and frozen[i]:
                    continue

                min_i, max_i = compute_aabb_2d(positions[i], extents_list[i])
                min_j, max_j = compute_aabb_2d(positions[j], extents_list[j])
                ox_2d, oy_2d = aabb_overlap_2d(min_i, max_i, min_j, max_j)
                if ox_2d <= 0 or oy_2d <= 0:
                    continue

                    # 3D AABB
                ox3, oy3, oz3 = aabb_overlap_3d(
                    positions[i],
                    extents_list[i],
                    positions[j],
                    extents_list[j],
                )
                if ox3 <= 0:
                    continue

                penetration = min(ox3, oy3)
                name_i = large_objects[i]["node_name"]
                name_j = large_objects[j]["node_name"]
                voxel_overlap = voxel_system.check_overlap(name_i, name_j)
                vc_i = voxel_system.get_voxel_count(name_i)
                vc_j = voxel_system.get_voxel_count(name_j)
                ratio = voxel_overlap / max(1, min(vc_i, vc_j))

                if (
                    penetration < MIN_OVERLAP_TOLERANCE_XY
                    and ratio < MIN_VOXEL_OVERLAP_RATIO
                ):
                    continue
                if voxel_overlap < 1:
                    continue

                any_overlap = True
                max_overlap_count = max(max_overlap_count, voxel_overlap)

                overlap_center = voxel_system.get_overlap_centroid(name_i, name_j)
                if overlap_center is not None:
                    dir_i = positions[i][:2] - overlap_center[:2]
                    dir_j = positions[j][:2] - overlap_center[:2]
                    li, lj = np.linalg.norm(dir_i), np.linalg.norm(dir_j)
                    if li < 1e-6 or lj < 1e-6:
                        d = positions[j][:2] - positions[i][:2]
                        dn = np.linalg.norm(d)
                        if dn < 1e-6:
                            d = np.array([1.0, 0.0])
                        else:
                            d = d / dn
                        dir_i, dir_j = -d, d
                    else:
                        dir_i = dir_i / li
                        dir_j = dir_j / lj
                else:
                    d = positions[j][:2] - positions[i][:2]
                    dn = np.linalg.norm(d)
                    if dn < 1e-6:
                        ang = np.random.uniform(0, 2 * np.pi)
                        d = np.array([np.cos(ang), np.sin(ang)])
                    else:
                        d = d / dn
                    dir_i, dir_j = -d, d

                push_amount = penetration / 2.0 + 0.001

                total_vol = volumes[i] + volumes[j] + 1e-10
                weight_i = volumes[j] / total_vol
                weight_j = volumes[i] / total_vol

                step_i = clamp_step_length(
                    dir_i * push_amount * weight_i, MAX_STEP_PER_ITER
                )
                step_j = clamp_step_length(
                    dir_j * push_amount * weight_j, MAX_STEP_PER_ITER
                )

                if frozen[i]:
                    step_i[:] = 0
                if frozen[j]:
                    step_j[:] = 0

                old_pos_i = positions[i][:2].copy()
                old_pos_j = positions[j][:2].copy()

                positions[i][:2] += step_i
                positions[j][:2] += step_j

                if boundary_points:
                    positions[i][:2] = clamp_position_to_boundary(
                        positions[i][:2],
                        extents_list[i][:2],
                        boundary_points,
                        BOUNDARY_SHRINK_MARGIN,
                    )
                    positions[j][:2] = clamp_position_to_boundary(
                        positions[j][:2],
                        extents_list[j][:2],
                        boundary_points,
                        BOUNDARY_SHRINK_MARGIN,
                    )

                actual_step_i = positions[i][:2] - old_pos_i
                actual_step_j = positions[j][:2] - old_pos_j

                cumdisp[i] += np.linalg.norm(actual_step_i)
                cumdisp[j] += np.linalg.norm(actual_step_j)

                if not frozen[i] and np.linalg.norm(actual_step_i) > 1e-6:
                    translate_supportees(i, actual_step_i[0], actual_step_i[1])
                if not frozen[j] and np.linalg.norm(actual_step_j) > 1e-6:
                    translate_supportees(j, actual_step_j[0], actual_step_j[1])

                voxel_system.update_object_position(
                    name_i,
                    [old_pos_i[0], old_pos_i[1], positions[i][2]],
                    [positions[i][0], positions[i][1], positions[i][2]],
                    pitch=pitch,
                )
                voxel_system.update_object_position(
                    name_j,
                    [old_pos_j[0], old_pos_j[1], positions[j][2]],
                    [positions[j][0], positions[j][1], positions[j][2]],
                    pitch=pitch,
                )

                if cumdisp[i] > MAX_DISP_PHASE1_LARGE and not frozen[i]:
                    frozen[i] = True
                    print(
                        f"    [freeze] {name_i} reached cumulative {cumdisp[i]:.3f}m, frozen"
                    )
                if cumdisp[j] > MAX_DISP_PHASE1_LARGE and not frozen[j]:
                    frozen[j] = True
                    print(
                        f"    [freeze] {name_j} reached cumulative {cumdisp[j]:.3f}m, frozen"
                    )

        if ANCHOR_PULL_K > 0:
            for i in range(n):
                if frozen[i]:
                    continue
                pull = (anchors[i][:2] - positions[i][:2]) * ANCHOR_PULL_K
                pull = clamp_step_length(pull, MAX_STEP_PER_ITER * 0.5)
                if np.linalg.norm(pull) < 1e-5:
                    continue
                old_pos = positions[i][:2].copy()
                positions[i][:2] += pull

                if boundary_points:
                    positions[i][:2] = clamp_position_to_boundary(
                        positions[i][:2],
                        extents_list[i][:2],
                        boundary_points,
                        BOUNDARY_SHRINK_MARGIN,
                    )

                actual = positions[i][:2] - old_pos
                voxel_system.update_object_position(
                    large_objects[i]["node_name"],
                    [old_pos[0], old_pos[1], positions[i][2]],
                    [positions[i][0], positions[i][1], positions[i][2]],
                    pitch=pitch,
                )

                if np.linalg.norm(actual) > 1e-6:
                    translate_supportees(i, actual[0], actual[1])

        if not any_overlap:
            print(
                f"    ✓ Voxel overlap resolved in {iteration + 1} iterations (max disp: {cumdisp.max():.3f}m)"
            )
            break

        if iteration == iterations - 1:
            print(
                f"    ⚠ Not fully resolved after {iterations} iters "
                f"(max overlap: {max_overlap_count} voxels, max disp: {cumdisp.max():.3f}m)"
            )

    for i, obj in enumerate(large_objects):
        obj["initial_pos"][0] = float(positions[i][0])
        obj["initial_pos"][1] = float(positions[i][1])


def reseat_small_on_supports(
    small_objects,
    large_objects,
    supporter_of,
    scene_height,
    boundary_points,
    voxel_system,
    glb_scene=None,
):
    """"""
    floor_z = compute_floor_z(scene_height)
    large_lookup = {l["node_name"]: l for l in large_objects}

    for s in small_objects:
        rel = supporter_of.get(s["node_name"])
        if rel is None:
            continue

        if rel["supporter"] is None:
            support_top = floor_z
        else:
            l = large_lookup.get(rel["supporter"])
            if l is None:
                support_top = floor_z
            else:
                support_top = l["initial_pos"][2] + l["extents"][2] / 2.0

        new_z = support_top + s["extents"][2] / 2.0
        old_z = s["initial_pos"][2]
        s["initial_pos"][2] = float(new_z)
        if abs(new_z - old_z) > 0.005:
            print(
                f"    [reseat] {s['node_name']} on {rel['supporter'] or 'floor'}: z {old_z:.3f} → {new_z:.3f}"
            )

    for s in small_objects:
        node_name = s["node_name"]
        pos = s["initial_pos"]
        ext = s["extents"]
        if glb_scene and node_name in glb_scene.geometry:
            try:
                mesh = glb_scene.geometry[node_name].copy()
                voxel_system.voxelize_mesh(
                    node_name, mesh, pos, pitch=VOXEL_PITCH_SMALL
                )
                continue
            except Exception:
                pass
        voxel_system.voxelize_box(node_name, pos, ext, pitch=VOXEL_PITCH_SMALL)

    n = len(small_objects)
    if n < 2:
        return

    positions = [np.array(s["initial_pos"], dtype=float) for s in small_objects]
    extents_list = [np.array(s["extents"], dtype=float) for s in small_objects]
    anchors = [np.array(s["_orig_pos"], dtype=float) for s in small_objects]
    cumdisp = np.zeros(n)
    frozen = [False] * n

    for iteration in range(OVERLAP_PUSH_ITERATIONS_SMALL):
        any_overlap = False

        for i in range(n):
            if frozen[i]:
                continue
            for j in range(i + 1, n):

                rel_i = supporter_of.get(small_objects[i]["node_name"])
                rel_j = supporter_of.get(small_objects[j]["node_name"])
                if rel_i and rel_j and rel_i["supporter"] != rel_j["supporter"]:
                    continue

                ox3, oy3, oz3 = aabb_overlap_3d(
                    positions[i],
                    extents_list[i],
                    positions[j],
                    extents_list[j],
                )
                if ox3 <= 0:
                    continue

                penetration = min(ox3, oy3)
                name_i = small_objects[i]["node_name"]
                name_j = small_objects[j]["node_name"]
                voxel_overlap = voxel_system.check_overlap(name_i, name_j)
                vc_i = voxel_system.get_voxel_count(name_i)
                vc_j = voxel_system.get_voxel_count(name_j)
                ratio = voxel_overlap / max(1, min(vc_i, vc_j))
                if (
                    penetration < MIN_OVERLAP_TOLERANCE_XY
                    and ratio < MIN_VOXEL_OVERLAP_RATIO
                ):
                    continue
                if voxel_overlap < 1:
                    continue

                any_overlap = True

                d = positions[j][:2] - positions[i][:2]
                dn = np.linalg.norm(d)
                if dn < 1e-6:
                    ang = np.random.uniform(0, 2 * np.pi)
                    d = np.array([np.cos(ang), np.sin(ang)])
                else:
                    d = d / dn

                push = penetration / 2.0 + 0.001
                step_i = clamp_step_length(-d * push * 0.5, MAX_STEP_PER_ITER)
                step_j = clamp_step_length(d * push * 0.5, MAX_STEP_PER_ITER)

                old_i = positions[i][:2].copy()
                old_j = positions[j][:2].copy()
                positions[i][:2] += step_i
                positions[j][:2] += step_j

                if boundary_points:
                    positions[i][:2] = clamp_position_to_boundary(
                        positions[i][:2],
                        extents_list[i][:2],
                        boundary_points,
                        BOUNDARY_SHRINK_MARGIN,
                    )
                    positions[j][:2] = clamp_position_to_boundary(
                        positions[j][:2],
                        extents_list[j][:2],
                        boundary_points,
                        BOUNDARY_SHRINK_MARGIN,
                    )

                cumdisp[i] += np.linalg.norm(positions[i][:2] - old_i)
                cumdisp[j] += np.linalg.norm(positions[j][:2] - old_j)

                voxel_system.update_object_position(
                    name_i,
                    [old_i[0], old_i[1], positions[i][2]],
                    [positions[i][0], positions[i][1], positions[i][2]],
                    pitch=VOXEL_PITCH_SMALL,
                )
                voxel_system.update_object_position(
                    name_j,
                    [old_j[0], old_j[1], positions[j][2]],
                    [positions[j][0], positions[j][1], positions[j][2]],
                    pitch=VOXEL_PITCH_SMALL,
                )

                if cumdisp[i] > MAX_DISP_PHASE1_SMALL:
                    frozen[i] = True
                if cumdisp[j] > MAX_DISP_PHASE1_SMALL:
                    frozen[j] = True

        if ANCHOR_PULL_K > 0:
            for i in range(n):
                if frozen[i]:
                    continue
                pull = (anchors[i][:2] - positions[i][:2]) * ANCHOR_PULL_K
                pull = clamp_step_length(pull, MAX_STEP_PER_ITER * 0.5)
                if np.linalg.norm(pull) < 1e-5:
                    continue
                old_pos = positions[i][:2].copy()
                positions[i][:2] += pull
                if boundary_points:
                    positions[i][:2] = clamp_position_to_boundary(
                        positions[i][:2],
                        extents_list[i][:2],
                        boundary_points,
                        BOUNDARY_SHRINK_MARGIN,
                    )
                voxel_system.update_object_position(
                    small_objects[i]["node_name"],
                    [old_pos[0], old_pos[1], positions[i][2]],
                    [positions[i][0], positions[i][1], positions[i][2]],
                    pitch=VOXEL_PITCH_SMALL,
                )

        if not any_overlap:
            print(f"    ✓ Small object overlap resolved in {iteration + 1} iterations")
            break

    for i, s in enumerate(small_objects):
        s["initial_pos"][0] = float(positions[i][0])
        s["initial_pos"][1] = float(positions[i][1])


def create_boundary_walls(boundary_points, scene_height, thickness=None):
    if thickness is None:
        thickness = WALL_THICKNESS
    if len(boundary_points) < 3:
        return

    floor_z = compute_floor_z(scene_height)
    ceil_z = compute_ceiling_z(scene_height)
    half_height = (ceil_z - floor_z) / 2.0 + WALL_HEIGHT_PADDING
    center_z = (floor_z + ceil_z) / 2.0

    for i in range(len(boundary_points)):
        p1 = np.array(boundary_points[i], dtype=float)
        p2 = np.array(boundary_points[(i + 1) % len(boundary_points)], dtype=float)
        vec = p2 - p1
        length = np.linalg.norm(vec)
        if length < 1e-4:
            continue

        center_2d = (p1 + p2) / 2.0
        angle = math.atan2(vec[1], vec[0])

        normal = np.array([-vec[1], vec[0]]) / length
        poly_center = np.mean(boundary_points, axis=0)
        to_center = poly_center - center_2d
        if np.dot(normal, to_center) > 0:
            normal = -normal

        wall_center = center_2d + normal * (thickness / 2.0)

        col_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[length / 2.0 + thickness, thickness / 2.0, half_height],
        )
        wall_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_shape,
            basePosition=[wall_center[0], wall_center[1], center_z],
            baseOrientation=p.getQuaternionFromEuler([0, 0, angle]),
        )
        p.changeDynamics(wall_id, -1, lateralFriction=0.8, restitution=0.0)


def get_collision_shape(obj, glb_scene=None):
    extents = obj["extents"]
    volume = obj.get("_volume", extents[0] * extents[1] * extents[2])

    if volume > LARGE_OBJ_VOLUME_THRESHOLD or glb_scene is None:
        return p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[e / 2.0 for e in extents]
        )

    node_name = obj.get("node_name", "")
    if node_name in glb_scene.geometry:
        geom = glb_scene.geometry[node_name]
        try:
            convex = geom.convex_hull
            vertices = convex.vertices.tolist()
            indices = convex.faces.flatten().tolist()
            return p.createCollisionShape(
                p.GEOM_MESH, vertices=vertices, indices=indices, meshScale=[1, 1, 1]
            )
        except Exception as e:
            print(f"    [Info] Convex hull failed for {node_name}: {e}")

    return p.createCollisionShape(p.GEOM_BOX, halfExtents=[e / 2.0 for e in extents])


def run_two_tier_physics_preserving(
    large_objects,
    small_objects,
    supporter_of,
    supportees_of,
    scene_height,
    boundary_points,
    glb_scene=None,
):
    """"""
    physics_id = p.connect(p.DIRECT)
    p.resetSimulation()
    p.setPhysicsEngineParameter(
        numSolverIterations=50, numSubSteps=4, contactBreakingThreshold=0.001
    )

    floor_z = compute_floor_z(scene_height)
    ceil_z = compute_ceiling_z(scene_height)

    floor_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[200, 200, 0.05])
    floor_id = p.createMultiBody(0, floor_col, basePosition=[0, 0, floor_z - 0.05])
    p.changeDynamics(floor_id, -1, lateralFriction=1.0, restitution=0.0)

    ceil_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[200, 200, 0.05])
    p.createMultiBody(0, ceil_col, basePosition=[0, 0, ceil_z + 0.05])

    if boundary_points:
        create_boundary_walls(boundary_points, scene_height)

    results = {}

    # ===== Stage 1 =====
    print("    Stage 1: Large objects simulation")
    large_body_map = {}
    pre_phys_pos = {}

    for obj in large_objects:
        ext = obj["extents"]
        col_shape = get_collision_shape(obj, glb_scene)

        init_pos = list(obj["initial_pos"])
        if init_pos[2] - ext[2] / 2.0 < floor_z:
            init_pos[2] = floor_z + ext[2] / 2.0 + 0.005

        pre_phys_pos[obj["node_name"]] = list(init_pos)

        mass = max(30.0, obj["_volume"] * 500.0)
        body_id = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=col_shape,
            basePosition=init_pos,
            baseOrientation=obj["initial_quat"],
        )
        p.changeDynamics(
            body_id,
            -1,
            linearDamping=0.95,
            angularDamping=1.0,
            restitution=0.0,
            lateralFriction=0.8,
            localInertiaDiagonal=[1e18, 1e18, 1e18],
        )
        large_body_map[body_id] = obj

        # Phase A
    p.setGravity(0, 0, -0.5)
    for _ in range(PHYSICS_STEPS_PHASE_A):
        for bid in large_body_map:
            vel, _ = p.getBaseVelocity(bid)
            vz = np.clip(vel[2], Z_VELOCITY_CLAMP_DOWN, Z_VELOCITY_CLAMP_UP)
            vx = np.clip(vel[0], -1.5, 1.5)
            vy = np.clip(vel[1], -1.5, 1.5)
            p.resetBaseVelocity(bid, [vx, vy, vz], [0, 0, 0])
        p.stepSimulation()

        # Phase B
    p.setGravity(0, 0, -9.8)
    for _ in range(PHYSICS_STEPS_PHASE_B):
        for bid in large_body_map:
            vel, _ = p.getBaseVelocity(bid)
            vz = np.clip(vel[2], -5.0, Z_VELOCITY_CLAMP_UP)
            p.resetBaseVelocity(bid, [vel[0], vel[1], vz], [0, 0, 0])
        p.stepSimulation()

    large_post_pos = {}
    for body_id, obj_info in large_body_map.items():
        new_pos, new_orn = p.getBasePositionAndOrientation(body_id)
        results[obj_info["node_name"]] = {
            "final_pos": list(new_pos),
            "final_quat": list(new_orn),
            "original_pos": list(obj_info["initial_pos"]),
        }
        large_post_pos[obj_info["node_name"]] = list(new_pos)
        p.changeDynamics(body_id, -1, mass=0)
        p.resetBaseVelocity(body_id, [0, 0, 0], [0, 0, 0])

    print(f"    Stage 1 done. {len(large_objects)} large objects stabilized.")

    large_lookup = {l["node_name"]: l for l in large_objects}
    for s in small_objects:
        rel = supporter_of.get(s["node_name"])
        if rel is None or rel["supporter"] is None:
            continue
        sup_name = rel["supporter"]
        pre = pre_phys_pos.get(sup_name)
        post = large_post_pos.get(sup_name)
        if pre is None or post is None:
            continue
        dx = post[0] - pre[0]
        dy = post[1] - pre[1]
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:

            l = large_lookup[sup_name]
            new_top = post[2] + l["extents"][2] / 2.0
            s["initial_pos"][2] = float(new_top + s["extents"][2] / 2.0)
            continue
        s["initial_pos"][0] = float(s["initial_pos"][0] + dx)
        s["initial_pos"][1] = float(s["initial_pos"][1] + dy)
        l = large_lookup[sup_name]
        new_top = post[2] + l["extents"][2] / 2.0
        s["initial_pos"][2] = float(new_top + s["extents"][2] / 2.0)
        print(
            f"    [sync] {s['node_name']} follows {sup_name}: shift=({dx:+.3f},{dy:+.3f})"
        )

        # ===== Stage 2 =====
    if small_objects:
        print("    Stage 2: Small objects simulation")
        small_body_map = {}

        for obj in small_objects:
            ext = obj["extents"]
            col_shape = get_collision_shape(obj, glb_scene)

            init_pos = list(obj["initial_pos"])
            if init_pos[2] - ext[2] / 2.0 < floor_z:
                init_pos[2] = floor_z + ext[2] / 2.0 + 0.005

            mass = max(1.0, obj["_volume"] * 300.0)
            body_id = p.createMultiBody(
                baseMass=mass,
                baseCollisionShapeIndex=col_shape,
                basePosition=init_pos,
                baseOrientation=obj["initial_quat"],
            )
            p.changeDynamics(
                body_id,
                -1,
                linearDamping=0.9,
                angularDamping=1.0,
                restitution=0.0,
                lateralFriction=0.6,
                localInertiaDiagonal=[1e18, 1e18, 1e18],
            )
            small_body_map[body_id] = obj

        p.setGravity(0, 0, -2.0)
        for _ in range(80):
            for bid in small_body_map:
                vel, _ = p.getBaseVelocity(bid)
                vz = np.clip(vel[2], -2.0, 0.2)
                vx = np.clip(vel[0], -1.0, 1.0)
                vy = np.clip(vel[1], -1.0, 1.0)
                p.resetBaseVelocity(bid, [vx, vy, vz], [0, 0, 0])
            p.stepSimulation()

        p.setGravity(0, 0, -9.8)
        for _ in range(120):
            for bid in small_body_map:
                vel, _ = p.getBaseVelocity(bid)
                vz = np.clip(vel[2], -3.0, 0.2)
                p.resetBaseVelocity(bid, [vel[0], vel[1], vz], [0, 0, 0])
            p.stepSimulation()

        for body_id, obj_info in small_body_map.items():
            new_pos, new_orn = p.getBasePositionAndOrientation(body_id)
            results[obj_info["node_name"]] = {
                "final_pos": list(new_pos),
                "final_quat": list(new_orn),
                "original_pos": list(obj_info["initial_pos"]),
            }

        print(f"    Stage 2 done. {len(small_objects)} small objects placed.")

    p.disconnect()
    return results


def post_validate(results, all_objects, boundary_points, scene_height):
    floor_z = compute_floor_z(scene_height)
    ceil_z = compute_ceiling_z(scene_height)
    obj_lookup = {obj["node_name"]: obj for obj in all_objects}

    for node_name, result in results.items():
        obj = obj_lookup.get(node_name)
        if obj is None:
            continue

        pos = np.array(result["final_pos"])
        ext = obj["extents"]

        if boundary_points:
            pos[:2] = clamp_position_to_boundary(
                pos[:2], ext[:2], boundary_points, BOUNDARY_SHRINK_MARGIN
            )

        min_z = floor_z + ext[2] / 2.0
        max_z = ceil_z - ext[2] / 2.0
        if min_z > max_z:
            pos[2] = (floor_z + ceil_z) / 2.0
        else:
            pos[2] = np.clip(pos[2], min_z, max_z)

        result["final_pos"] = pos.tolist()

    return results


def displacement_sanity_check(results, all_objects, data_objects):
    """"""
    obj_lookup_adjusted = {obj["node_name"]: obj for obj in all_objects}
    obj_lookup_original = {obj["node_name"]: obj for obj in data_objects}

    for node_name, result in results.items():
        obj = obj_lookup_adjusted.get(node_name)
        if obj is None:
            continue

        is_large = obj.get("_is_large", True)
        max_disp = MAX_DISPLACEMENT_LARGE if is_large else MAX_DISPLACEMENT_SMALL

        orig_pos = np.array(obj_lookup_original[node_name]["initial_pos"])
        final_pos = np.array(result["final_pos"])
        displacement = np.linalg.norm(final_pos - orig_pos)

        if displacement > max_disp:
            print(
                f"    ⚠ {node_name} displaced {displacement:.3f}m > {max_disp}m, reverting to ORIGINAL"
            )
            result["final_pos"] = list(orig_pos)
            result["_reverted_to_original"] = True

    return results


def create_floor_mesh(boundary_points, scene_height):
    try:
        from shapely.geometry import Polygon as ShapelyPolygon

        poly = ShapelyPolygon(boundary_points)
        if not poly.is_valid:
            poly = poly.buffer(0)

        try:
            result = trimesh.creation.triangulate_polygon(poly)
            if isinstance(result, tuple):
                mesh = trimesh.Trimesh(vertices=result[0], faces=result[1])
            else:
                mesh = result
        except (AttributeError, Exception):
            try:
                import triangle

                coords = np.array(poly.exterior.coords[:-1])
                n_pts = len(coords)
                segments = [(i, (i + 1) % n_pts) for i in range(n_pts)]
                tri_input = {"vertices": coords, "segments": np.array(segments)}
                tri_result = triangle.triangulate(tri_input, "p")
                mesh = trimesh.Trimesh(
                    vertices=tri_result["vertices"], faces=tri_result["triangles"]
                )
            except ImportError:
                from scipy.spatial import ConvexHull

                coords = np.array(boundary_points)
                hull = ConvexHull(coords)
                center = coords.mean(axis=0)
                verts = [center.tolist()]
                for idx in hull.vertices:
                    verts.append(coords[idx].tolist())
                faces = []
                for k in range(1, len(verts) - 1):
                    faces.append([0, k, k + 1])
                faces.append([0, len(verts) - 1, 1])
                mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces))

        if mesh.vertices.shape[1] == 2:
            mesh.vertices = np.hstack(
                [mesh.vertices, np.zeros((len(mesh.vertices), 1))]
            )

        floor_z = compute_floor_z(scene_height)
        mesh.apply_transform(
            trimesh.transformations.translation_matrix([0, 0, floor_z])
        )
        mesh.visual.face_colors = [200, 200, 200, 255]
        return mesh
    except Exception as e:
        print(f"    [Warn] Failed to create floor mesh: {e}")
        return None


def process_scene_physics(scene_dir):
    json_path = os.path.join(scene_dir, "layout_physics_info.json")
    glb_path = os.path.join(scene_dir, "layout_wt_scene.glb")
    output_glb_path = os.path.join(scene_dir, "layout_fixed.glb")
    output_json_path = os.path.join(scene_dir, "layout_adjusted.json")

    if not os.path.exists(json_path) or not os.path.exists(glb_path):
        return

    print(f"\n{'=' * 60}")
    print(f"🔧 Processing (v3): {scene_dir}")
    print(f"{'=' * 60}")

    with open(json_path, "r") as f:
        data = json.load(f)

    scene_h = data.get("scene_height", 2.8)
    if isinstance(scene_h, list):
        scene_h = scene_h[0]

    boundary = data.get("boundary", [])
    objects = deepcopy(data["objects"])

    for obj in objects:
        obj["_orig_pos"] = list(obj["initial_pos"])

    floor_z = compute_floor_z(scene_h)
    ceil_z = compute_ceiling_z(scene_h)
    print(f"  Scene: height={scene_h:.2f}, floor_z={floor_z:.2f}, ceil_z={ceil_z:.2f}")
    print(f"  Objects: {len(objects)}, Boundary vertices: {len(boundary)}")

    glb_scene = None
    try:
        glb_scene = trimesh.load(glb_path, force="scene")
    except Exception as e:
        print(f"    [Warn] Could not load GLB: {e}")

    print("\n  Classifying objects...")
    large_objects, small_objects = classify_objects(objects)

    voxel_system = VoxelCollisionSystem(pitch=VOXEL_PITCH_LARGE)

    print("\n  Phase 0: Z-axis pre-correction")
    for obj in objects:
        pos = obj["initial_pos"]
        ext = obj["extents"]
        obj_bottom = pos[2] - ext[2] / 2.0
        if obj_bottom < floor_z - 0.01:
            old_z = pos[2]
            pos[2] = floor_z + ext[2] / 2.0
            print(f"    Fixed {obj['node_name']}: z {old_z:.3f} → {pos[2]:.3f}")

    print("\n  Phase 0.5: Build support graph (frozen reference)")
    supporter_of, supportees_of = build_support_graph(
        large_objects, small_objects, floor_z
    )

    print("\n  Phase 1A: Large objects - boundary clamping + preserving XY separation")
    if boundary:
        for obj in large_objects:
            pos = np.array(obj["initial_pos"], dtype=float)
            old_xy = pos[:2].copy()
            pos[:2] = clamp_position_to_boundary(
                pos[:2], obj["extents"][:2], boundary, BOUNDARY_SHRINK_MARGIN
            )
            shift = pos[:2] - old_xy
            if np.linalg.norm(shift) > 0.001:

                for sname in supportees_of.get(obj["node_name"], []):
                    s = next(
                        (x for x in small_objects if x["node_name"] == sname), None
                    )
                    if s is not None:
                        s["initial_pos"][0] += shift[0]
                        s["initial_pos"][1] += shift[1]
                print(
                    f"    Clamped {obj['node_name']}: ({old_xy[0]:.3f},{old_xy[1]:.3f}) "
                    f"→ ({pos[0]:.3f},{pos[1]:.3f})"
                )
            obj["initial_pos"] = pos.tolist()

    resolve_overlaps_xy_voxel_preserving(
        large_objects,
        small_objects,
        supporter_of,
        supportees_of,
        boundary,
        voxel_system,
        iterations=OVERLAP_PUSH_ITERATIONS_LARGE,
        pitch=VOXEL_PITCH_LARGE,
    )

    print("\n  Phase 1B: Small objects - reseat on fixed supporters")
    if boundary:
        for obj in small_objects:
            pos = np.array(obj["initial_pos"], dtype=float)
            pos[:2] = clamp_position_to_boundary(
                pos[:2], obj["extents"][:2], boundary, BOUNDARY_SHRINK_MARGIN
            )
            obj["initial_pos"] = pos.tolist()

    reseat_small_on_supports(
        small_objects,
        large_objects,
        supporter_of,
        scene_h,
        boundary,
        voxel_system,
        glb_scene,
    )

    print("\n  Phase 2: Two-tier physics simulation (with supportee sync)")
    all_objects = large_objects + small_objects
    sim_results = run_two_tier_physics_preserving(
        large_objects,
        small_objects,
        supporter_of,
        supportees_of,
        scene_h,
        boundary,
        glb_scene,
    )

    print("\n  Phase 3: Post-validation")
    sim_results = post_validate(sim_results, all_objects, boundary, scene_h)

    print("\n  Phase 4: Displacement sanity check (fallback to ORIGINAL)")
    sim_results = displacement_sanity_check(sim_results, all_objects, data["objects"])

    print("\n  Phase 5: Updating GLB")
    glb_scene = trimesh.load(glb_path, force="scene")

    adjusted_record = []
    preservation_report = []
    original_lookup = {obj["node_name"]: obj for obj in data["objects"]}

    for node_name, result in sim_results.items():
        orig_obj = original_lookup.get(node_name)
        if orig_obj is None:
            continue

        original_pos = np.array(orig_obj["initial_pos"])
        final_pos = np.array(result["final_pos"])
        translation = final_pos - original_pos
        displacement_mag = float(np.linalg.norm(translation))

        ext = orig_obj["extents"]
        volume = ext[0] * ext[1] * ext[2]
        is_large = volume > LARGE_OBJ_VOLUME_THRESHOLD

        preservation_report.append(
            {
                "node_name": node_name,
                "is_large": is_large,
                "volume": volume,
                "original_pos": original_pos.tolist(),
                "final_pos": final_pos.tolist(),
                "displacement": translation.tolist(),
                "displacement_xy": float(np.linalg.norm(translation[:2])),
                "displacement_z": float(translation[2]),
                "displacement_magnitude": displacement_mag,
                "reverted_to_original": result.get("_reverted_to_original", False),
                "supporter": (
                    supporter_of.get(node_name, {}).get("supporter")
                    if not is_large
                    else None
                ),
            }
        )

        if displacement_mag < 1e-5:
            continue

        delta_matrix = trimesh.transformations.translation_matrix(translation)
        if node_name in glb_scene.geometry:
            geom = glb_scene.geometry[node_name]
            geom.apply_transform(delta_matrix)

            adjusted_record.append(
                {
                    "node_name": node_name,
                    "is_large": is_large,
                    "volume": volume,
                    "original_pos": original_pos.tolist(),
                    "final_pos": final_pos.tolist(),
                    "displacement": translation.tolist(),
                    "displacement_magnitude": displacement_mag,
                }
            )

    if boundary:
        floor_mesh = create_floor_mesh(boundary, scene_h)
        if floor_mesh:
            glb_scene.add_geometry(floor_mesh, geom_name="generated_floor")

    matrix_y_up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    glb_scene.apply_transform(matrix_y_up)

    glb_scene.export(output_glb_path)
    print(f"\n  ✅ Saved: {output_glb_path}")

    if adjusted_record:
        large_adj = [r for r in adjusted_record if r["is_large"]]
        small_adj = [r for r in adjusted_record if not r["is_large"]]

        print(f"\n  📊 Summary:")
        print(f"     Total adjusted: {len(adjusted_record)}/{len(data['objects'])}")
        if large_adj:
            disps = [r["displacement_magnitude"] for r in large_adj]
            print(
                f"     Large objects: {len(large_adj)} adjusted, "
                f"mean={np.mean(disps):.4f}m, max={np.max(disps):.4f}m"
            )
            for r in large_adj:
                print(f"       {r['node_name']}: {r['displacement_magnitude']:.4f}m")
        if small_adj:
            disps = [r["displacement_magnitude"] for r in small_adj]
            print(
                f"     Small objects: {len(small_adj)} adjusted, "
                f"mean={np.mean(disps):.4f}m, max={np.max(disps):.4f}m"
            )
            for r in small_adj:
                print(f"       {r['node_name']}: {r['displacement_magnitude']:.4f}m")
    else:
        print(f"  📊 No objects needed adjustment")

    all_disps = [r["displacement_magnitude"] for r in preservation_report]
    n_reverted = sum(1 for r in preservation_report if r["reverted_to_original"])
    avg_disp = float(np.mean(all_disps)) if all_disps else 0.0
    max_disp = float(np.max(all_disps)) if all_disps else 0.0
    print(
        f"\n  🎯 Preservation: mean disp = {avg_disp:.4f}m, max = {max_disp:.4f}m, "
        f"reverted = {n_reverted}"
    )

    with open(output_json_path, "w") as f:
        json.dump(
            {
                "scene_dir": scene_dir,
                "scene_height": scene_h,
                "floor_z": floor_z,
                "ceiling_z": ceil_z,
                "boundary": boundary,
                "num_objects_total": len(data["objects"]),
                "num_large": len(large_objects),
                "num_small": len(small_objects),
                "num_adjusted": len(adjusted_record),
                "adjustments": adjusted_record,
                "preservation_report": preservation_report,
                "preservation_summary": {
                    "mean_displacement_m": avg_disp,
                    "max_displacement_m": max_disp,
                    "num_reverted_to_original": n_reverted,
                    "support_graph": {
                        k: v["supporter"] for k, v in supporter_of.items()
                    },
                },
                "v3_config": {
                    "MIN_OVERLAP_TOLERANCE_XY": MIN_OVERLAP_TOLERANCE_XY,
                    "MIN_VOXEL_OVERLAP_RATIO": MIN_VOXEL_OVERLAP_RATIO,
                    "MAX_STEP_PER_ITER": MAX_STEP_PER_ITER,
                    "MAX_DISP_PHASE1_LARGE": MAX_DISP_PHASE1_LARGE,
                    "MAX_DISP_PHASE1_SMALL": MAX_DISP_PHASE1_SMALL,
                    "ANCHOR_PULL_K": ANCHOR_PULL_K,
                    "MAX_DISPLACEMENT_LARGE": MAX_DISPLACEMENT_LARGE,
                    "MAX_DISPLACEMENT_SMALL": MAX_DISPLACEMENT_SMALL,
                },
            },
            f,
            indent=4,
        )


if __name__ == "__main__":
    OUTPUT_ROOT = os.environ.get("NALA_POSTPROCESS_ROOT", "outputs/postprocess_demo")

    processed = 0
    failed = 0

    for root, dirs, files in os.walk(OUTPUT_ROOT):
        if "layout_physics_info.json" in files:
            try:
                process_scene_physics(root)
                processed += 1
            except Exception as e:
                print(f"  ❌ Failed: {root}: {e}")
                import traceback

                traceback.print_exc()
                failed += 1

    print(f"\n{'=' * 60}")
    print(f"🎉 Done (v3)! Processed: {processed}, Failed: {failed}")
