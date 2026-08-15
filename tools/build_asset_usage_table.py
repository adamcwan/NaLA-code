"""
Build offline Asset Usage Table: for each jid, record all observed subtree
configurations (direct children + relative poses) across the dataset.

Usage:
    python build_asset_usage_table.py --dataset both
    python build_asset_usage_table.py --dataset imaginarium
"""

import json
import os
import sys
import numpy as np
from collections import defaultdict
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from build_support_graph import (
    build_support_graph_typed,
    EDGE_SUPPORT, EDGE_CONTAINMENT, EDGE_REPLACEABLE_OVERLAP,
    EDGE_NON_REPLACEABLE_OVERLAP, EDGE_TYPE_NAMES,
    compute_volume,
)


# ─────────────────────────────────────────────────────────────────────────────
# Relative pose computation
# ─────────────────────────────────────────────────────────────────────────────

def rotation_matrix_z(angle_deg):
    """2D rotation matrix around Z-axis (yaw)."""
    rad = np.radians(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float64)


def compute_relative_pose(root_obj, child_obj):
    """
    Compute child's pose relative to root in root-local coordinate frame.
    Returns: rel_pos_norm, rel_euler, size_ratio  (all lists for JSON)
    """
    pos_r = np.array(root_obj['pos'], dtype=np.float64)
    pos_c = np.array(child_obj['pos'], dtype=np.float64)
    size_r = np.array(root_obj['size'], dtype=np.float64)
    size_c = np.array(child_obj['size'], dtype=np.float64)
    euler_r = np.array(root_obj['euler'], dtype=np.float64)
    euler_c = np.array(child_obj['euler'], dtype=np.float64)

    R_mat = rotation_matrix_z(euler_r[2])
    offset_world = pos_c - pos_r
    offset_local = R_mat.T @ offset_world

    safe_size_r = np.where(np.abs(size_r) < 1e-8, 1e-8, size_r)
    rel_pos_norm = offset_local / safe_size_r

    rel_euler = euler_c - euler_r
    size_ratio = size_c / safe_size_r

    return rel_pos_norm.tolist(), rel_euler.tolist(), size_ratio.tolist()


def compute_object_aabb(obj):
    """Compute AABB corners (min, max) for an object from pos + size."""
    pos = np.array(obj['pos'], dtype=np.float64)
    half = np.abs(np.array(obj['size'], dtype=np.float64)) / 2.0
    return pos - half, pos + half


def compute_subtree_aabb_world(root_obj, child_objects):
    """Compute the merged AABB of root + children in world space."""
    r_min, r_max = compute_object_aabb(root_obj)
    all_min = r_min.copy()
    all_max = r_max.copy()
    for cobj in child_objects:
        c_min, c_max = compute_object_aabb(cobj)
        all_min = np.minimum(all_min, c_min)
        all_max = np.maximum(all_max, c_max)
    return all_min, all_max


def compute_subtree_aabb_standard(root_size, children_config):
    """
    Compute the AABB of a subtree in *standard pose* (root at origin, no rotation).
    This is used to know the intrinsic extent of a subtree configuration.
    Returns (aabb_min, aabb_max, aabb_size) as lists.
    """
    root_half = np.abs(np.array(root_size, dtype=np.float64)) / 2.0
    all_min = -root_half.copy()
    all_max = root_half.copy()

    root_sz = np.array(root_size, dtype=np.float64)
    for cc in children_config:
        rel_pos_norm = np.array(cc['rel_pos_norm'], dtype=np.float64)
        size_ratio = np.array(cc['size_ratio'], dtype=np.float64)
        child_pos = rel_pos_norm * root_sz
        child_sz = np.abs(size_ratio * root_sz)
        child_half = child_sz / 2.0
        c_min = child_pos - child_half
        c_max = child_pos + child_half
        all_min = np.minimum(all_min, c_min)
        all_max = np.maximum(all_max, c_max)

    aabb_size = all_max - all_min
    return all_min.tolist(), all_max.tolist(), aabb_size.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Build usage table for one dataset
# ─────────────────────────────────────────────────────────────────────────────

def build_usage_table(scene_dir, category_to_model_path):
    """
    Scan all scenes, build DAGs, extract direct-children configurations per jid.

    Returns:
        usage_table: {jid: {"category": str, "subtrees": [...]}}
        jid_to_cat: {jid: category_name}
    """
    with open(category_to_model_path, 'r', encoding='utf-8') as f:
        cat_to_models = json.load(f)
    jid_to_cat = {}
    for cat, jids in cat_to_models.items():
        for j in jids:
            jid_to_cat[j] = cat

    scene_files = sorted(f for f in os.listdir(scene_dir) if f.endswith('.json'))
    print(f"Scanning {len(scene_files)} scenes in {scene_dir}")

    # usage_table[jid] = {"category": ..., "subtrees": [...]}
    usage_table = defaultdict(lambda: {"category": "", "subtrees": []})
    non_replaceable_records = defaultdict(list)

    for si, fname in enumerate(scene_files):
        scene_path = os.path.join(scene_dir, fname)
        with open(scene_path, 'r', encoding='utf-8') as f:
            scene = json.load(f)
        objects = scene.get('objects', [])
        if not objects:
            continue

        scene_id = scene.get('scene_id', fname.replace('.json', ''))
        graph = build_support_graph_typed(objects)
        children_typed = graph['children_typed']
        parents_map = graph['parents_map']
        flat_ground = graph['flat_ground']
        non_replaceable = graph['non_replaceable']
        edge_types = graph['edge_types']

        for idx, obj in enumerate(objects):
            jid = obj['jid']
            cat = jid_to_cat.get(jid, "")
            usage_table[jid]["category"] = cat

            if idx in non_replaceable:
                non_replaceable_records[jid].append(scene_id)

        # Extract subtree configurations for nodes that have children
        for parent_idx, typed_kids in children_typed.items():
            if parent_idx in flat_ground:
                continue
            if parent_idx in non_replaceable:
                continue

            root_obj = objects[parent_idx]
            root_jid = root_obj['jid']
            root_size = root_obj['size']
            root_euler = root_obj['euler']

            has_non_replaceable_child = False
            children_config = []
            child_objects_for_aabb = []
            for child_idx, etype in typed_kids:
                if etype == EDGE_NON_REPLACEABLE_OVERLAP:
                    has_non_replaceable_child = True
                    break
                child_obj = objects[child_idx]
                child_jid = child_obj['jid']
                child_cat = jid_to_cat.get(child_jid, "")

                rel_pos, rel_euler, size_ratio = compute_relative_pose(root_obj, child_obj)

                children_config.append({
                    "jid": child_jid,
                    "category": child_cat,
                    "edge_type": etype,
                    "rel_pos_norm": [round(x, 6) for x in rel_pos],
                    "rel_euler": [round(x, 4) for x in rel_euler],
                    "size_ratio": [round(x, 6) for x in size_ratio],
                })
                child_objects_for_aabb.append(child_obj)

            if has_non_replaceable_child:
                continue

            if children_config:
                st_min, st_max, st_size = compute_subtree_aabb_standard(
                    root_size, children_config)
                w_min, w_max = compute_subtree_aabb_world(
                    root_obj, child_objects_for_aabb)
                w_size = (np.array(w_max) - np.array(w_min)).tolist()

                usage_table[root_jid]["subtrees"].append({
                    "source_scene": scene_id,
                    "root_idx": parent_idx,
                    "root_size": [round(x, 4) for x in root_size],
                    "root_euler": [round(x, 4) for x in root_euler],
                    "children": children_config,
                    "subtree_aabb_std_min": [round(x, 4) for x in st_min],
                    "subtree_aabb_std_max": [round(x, 4) for x in st_max],
                    "subtree_aabb_std_size": [round(x, 4) for x in st_size],
                    "subtree_aabb_world_size": [round(x, 4) for x in w_size],
                })

        if (si + 1) % 200 == 0:
            print(f"  Processed {si+1}/{len(scene_files)}")

    # Add non_replaceable_in_scenes info
    for jid, scenes in non_replaceable_records.items():
        usage_table[jid]["non_replaceable_in_scenes"] = list(set(scenes))

    # Stats
    total_jids = len(usage_table)
    jids_with_subtrees = sum(1 for v in usage_table.values() if v["subtrees"])
    total_configs = sum(len(v["subtrees"]) for v in usage_table.values())
    print(f"  Total JIDs: {total_jids}, with subtrees: {jids_with_subtrees}, "
          f"total configs: {total_configs}")

    return dict(usage_table), jid_to_cat


def main():
    parser = argparse.ArgumentParser(description='Build asset usage table')
    parser.add_argument('--dataset', choices=['imaginarium', '3dfront', 'both'],
                        default='both')
    args = parser.parse_args()

    datasets = {}
    if args.dataset in ('imaginarium', 'both'):
        datasets['imaginarium'] = {
            'scene_dir': 'data/Imaginarium/centralized_scene',
            'cat_path': 'data/Imaginarium/category_to_model_ids.json',
            'usage_out': 'data/Imaginarium/usage_table.json',
            'jid_out': 'data/Imaginarium/jid_to_category.json',
        }
    if args.dataset in ('3dfront', 'both'):
        datasets['3dfront'] = {
            'scene_dir': 'data/3Dfront_cleaned/centralized_scene',
            'cat_path': 'data/3Dfront_cleaned/category_to_model_ids.json',
            'usage_out': 'data/3Dfront_cleaned/usage_table.json',
            'jid_out': 'data/3Dfront_cleaned/jid_to_category.json',
        }

    for ds_key, conf in datasets.items():
        print(f"\n>>> Building usage table for {ds_key}...")
        usage_table, jid_to_cat = build_usage_table(conf['scene_dir'], conf['cat_path'])

        out_path = conf['usage_out']
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(usage_table, f, indent=2, ensure_ascii=False)
        print(f"  Saved to {out_path}")

        cat_path = conf['jid_out']
        with open(cat_path, 'w', encoding='utf-8') as f:
            json.dump(jid_to_cat, f, indent=2, ensure_ascii=False)
        print(f"  Saved jid->category mapping to {cat_path}")


if __name__ == '__main__':
    main()
