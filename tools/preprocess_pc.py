import os
import torch
import numpy as np
import trimesh
import argparse
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from typing import Optional, Dict

# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------


def empty_point_cloud(num_points: int = 1):
    return {
        "points": torch.zeros((num_points, 3), dtype=torch.float32),
        "colors": torch.zeros((num_points, 3), dtype=torch.float32),
        "scene_size": torch.zeros((3,), dtype=torch.float32),
    }


def numpy_voxel_downsample(points, colors, voxel_size):
    if len(points) == 0:
        return points, colors
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)
    view = np.ascontiguousarray(voxel_indices).view(
        np.dtype((np.void, voxel_indices.dtype.itemsize * voxel_indices.shape[1]))
    )
    _, unique_idx = np.unique(view, return_index=True)
    down_points = points[unique_idx]
    down_colors = colors[unique_idx] if colors is not None else None
    return down_points, down_colors


def process_single_asset_logic(
    glb_path: str, num_points: int = 4096, centralized=True
) -> Optional[Dict]:
    """"""
    mesh = None
    try:
        mesh = trimesh.load(glb_path, force="mesh")
    except Exception:
        try:
            mesh = trimesh.load(glb_path, force="mesh", skip_materials=True)
        except Exception:
            return None

    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            return None
        mesh = mesh.dump(concatenate=True)

    try:
        original_bbox_min, original_bbox_max = mesh.bounds
        center = (original_bbox_min + original_bbox_max) / 2
        mesh.vertices -= center

        max_extent = np.max(mesh.extents)
        if max_extent < 1e-6:
            max_extent = 1.0
        norm_scale = 1.0 / max_extent
        mesh.apply_scale(norm_scale)

        points = np.array([])
        try:
            points, _ = trimesh.sample.sample_surface(mesh, count=100000)
            points = points.astype(np.float32)
        except:
            points = mesh.vertices.astype(np.float32)

        if points.shape[0] == 0:
            return None

        # Colors logic
        colors = None
        try:
            visual = mesh.visual
            if hasattr(visual, "to_color"):
                try:
                    visual = visual.to_color()
                except:
                    visual = None
            raw_colors = getattr(visual, "vertex_colors", None)
            if raw_colors is None:
                colors = np.full((points.shape[0], 3), 0.5, dtype=np.float32)
            elif raw_colors.ndim == 1 and raw_colors.shape[0] == 4:
                single_color = raw_colors[:3].astype(np.float32) / 255.0
                colors = np.tile(single_color, (points.shape[0], 1))
            else:
                if raw_colors.shape[1] >= 3:
                    colors = raw_colors[:, :3].astype(np.float32) / 255.0
                else:
                    colors = np.full((points.shape[0], 3), 0.5, dtype=np.float32)
        except:
            colors = np.full((points.shape[0], 3), 0.5, dtype=np.float32)

        if colors is None or len(colors) != len(points):
            colors = np.full((points.shape[0], 3), 0.5, dtype=np.float32)

        norm_voxel_size = 0.02
        down_points, down_colors = numpy_voxel_downsample(
            points, colors, norm_voxel_size
        )

        if down_points.shape[0] == 0:
            return None

        if down_points.shape[0] > num_points:
            choice_idx = np.random.choice(
                down_points.shape[0], num_points, replace=False
            )
            down_points = down_points[choice_idx]
            down_colors = down_colors[choice_idx]
        elif down_points.shape[0] < num_points:
            choice_idx = np.random.choice(
                down_points.shape[0], num_points, replace=True
            )
            down_points = down_points[choice_idx]
            down_colors = down_colors[choice_idx]

        down_points = down_points / norm_scale
        if not centralized:
            down_points += center

        points_tensor = torch.from_numpy(down_points)
        colors_tensor = torch.from_numpy(down_colors)

        scene_min = points_tensor.min(0)[0]
        scene_max = points_tensor.max(0)[0]
        scene_size = scene_max - scene_min

        return {
            "points": points_tensor,
            "colors": colors_tensor,
            "scene_size": scene_size,
        }

    except Exception as e:
        return None

        # -----------------------------------------------------------------------------
        # Worker Function
        # -----------------------------------------------------------------------------


def worker_func(args):
    """"""
    obj_path, save_path = args

    if os.path.exists(save_path):
        return "skipped"

    target_load_path = obj_path
    if not os.path.exists(obj_path):
        glb_alternative = obj_path.replace(".obj", ".glb")
        if os.path.exists(glb_alternative):
            target_load_path = glb_alternative
        else:
            return "missing_source"

    data_dict = process_single_asset_logic(
        target_load_path, num_points=4096, centralized=True
    )

    if data_dict is None:
        return "failed"

    try:
        torch.save(data_dict, save_path)
        return "success"
    except Exception as e:
        print(f"Error saving {save_path}: {e}")
        return "error_save"

        # -----------------------------------------------------------------------------
        # Main
        # -----------------------------------------------------------------------------


if __name__ == "__main__":

    ROOT_DIR = "data/3Dfront_cleaned/3D-FUTURE-model"

    print(f"Scanning directory: {ROOT_DIR}")

    tasks = []

    for root, dirs, files in os.walk(ROOT_DIR):
        for file in files:
            if file == "raw_model.obj" or file == "raw_model.glb":

                source_path = os.path.join(root, file)

                save_path = os.path.join(root, "raw_model_points.pt")

                tasks.append((source_path, save_path))

    unique_tasks = {}
    for src, dst in tasks:
        if dst not in unique_tasks:
            unique_tasks[dst] = src

    final_tasks = [(v, k) for k, v in unique_tasks.items()]

    print(f"Found {len(final_tasks)} assets to process.")

    num_workers = max(1, int(cpu_count() * 0.7))
    print(f"Starting pool with {num_workers} workers...")

    results = {
        "success": 0,
        "skipped": 0,
        "failed": 0,
        "missing_source": 0,
        "error_save": 0,
    }

    with Pool(num_workers) as pool:
        for res in tqdm(
            pool.imap_unordered(worker_func, final_tasks), total=len(final_tasks)
        ):
            results[res] += 1

    print("\nProcessing Complete!")
    print(f"Success (New): {results['success']}")
    print(f"Skipped (Exist): {results['skipped']}")
    print(f"Failed (Bad Mesh): {results['failed']}")
    print(f"Missing Source: {results['missing_source']}")
