"""
Subtree-aware asset replacement module.

When replacing an asset, also replace its support/containment subtree
to prevent interpenetration.

Key improvement: the new subtree is treated as a single rigid body,
rescaled uniformly to match the original subtree's AABB, then
translated to align centers.
"""

import json
import os
import random
import numpy as np
from collections import defaultdict, deque

import sys
_tools_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'tools')
sys.path.insert(0, os.path.abspath(_tools_dir))

from build_support_graph import (
    build_support_graph_typed, sample_topological_orders,
    compute_volume,
    EDGE_SUPPORT, EDGE_CONTAINMENT,
    EDGE_REPLACEABLE_OVERLAP, EDGE_NON_REPLACEABLE_OVERLAP,
)


def rotation_matrix_z(angle_deg):
    rad = np.radians(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float64)


def compute_object_aabb(obj):
    """Compute AABB (min, max) for an object from pos + size."""
    pos = np.array(obj['pos'], dtype=np.float64)
    half = np.abs(np.array(obj['size'], dtype=np.float64)) / 2.0
    return pos - half, pos + half


def compute_subtree_aabb_world(root_obj, child_objects):
    """Compute merged AABB of root + children in world space."""
    r_min, r_max = compute_object_aabb(root_obj)
    all_min = r_min.copy()
    all_max = r_max.copy()
    for cobj in child_objects:
        c_min, c_max = compute_object_aabb(cobj)
        all_min = np.minimum(all_min, c_min)
        all_max = np.maximum(all_max, c_max)
    return all_min, all_max


def recover_children_in_standard_pose(root_size, children_configs):
    """
    Given a root size and children configs (with rel_pos_norm, size_ratio),
    compute each child's position and size in standard pose (root at origin, no rotation).
    Returns list of (child_pos, child_size) in standard frame.
    """
    root_sz = np.array(root_size, dtype=np.float64)
    results = []
    for cc in children_configs:
        rel_pos_norm = np.array(cc['rel_pos_norm'], dtype=np.float64)
        size_ratio = np.array(cc['size_ratio'], dtype=np.float64)
        child_pos = rel_pos_norm * root_sz
        child_sz = np.abs(size_ratio * root_sz)
        results.append((child_pos, child_sz))
    return results


def compute_standard_subtree_aabb(root_size, children_configs):
    """
    Compute the AABB of a subtree in standard pose (root at origin).
    Returns (aabb_min, aabb_max, aabb_center, aabb_extent).
    """
    root_half = np.abs(np.array(root_size, dtype=np.float64)) / 2.0
    all_min = -root_half.copy()
    all_max = root_half.copy()

    children_std = recover_children_in_standard_pose(root_size, children_configs)
    for (cp, cs) in children_std:
        c_half = cs / 2.0
        all_min = np.minimum(all_min, cp - c_half)
        all_max = np.maximum(all_max, cp + c_half)

    center = (all_min + all_max) / 2.0
    extent = all_max - all_min
    return all_min, all_max, center, extent


def subtree_swap_scene(objects, usage_table, jid_to_cat, cat_to_models,
                       max_depth=3, rng=None):
    """
    Apply subtree-aware asset replacement to ALL eligible roots.

    Args:
        objects: list of dicts with keys jid, pos, size, euler, rot, short_desc, ...
        usage_table: {jid: {"category":..., "subtrees":[...]}}
        jid_to_cat: {jid: category}
        cat_to_models: {category: [jid, ...]}
        max_depth: recursion depth limit
        rng: random.Random instance

    Returns:
        new_objects: modified objects list (removed objects filtered out)
        new_graph: result of build_support_graph_typed on new objects
    """
    if rng is None:
        rng = random.Random()

    graph = build_support_graph_typed(objects)
    children_typed = graph['children_typed']
    parents_map = graph['parents_map']
    roots = graph['roots']
    non_replaceable = graph['non_replaceable']
    flat_ground = graph['flat_ground']

    objects = [dict(o) for o in objects]

    eligible_roots = [r for r in roots
                      if r not in non_replaceable and r not in flat_ground]

    processed = set()
    for r in eligible_roots:
        if r in processed:
            continue
        _do_subtree_swap(objects, r, children_typed, usage_table,
                         jid_to_cat, cat_to_models, non_replaceable,
                         flat_ground, 0, max_depth, rng, processed)

    new_objects = [o for o in objects if not o.get('_removed', False)]

    # Rebuild DAG on new scene
    new_graph = build_support_graph_typed(new_objects)
    volumes = [compute_volume(o) for o in new_objects]

    # Sample topological orders for new scene
    children_plain = {p: [c for c, _ in kids]
                      for p, kids in new_graph['children_typed'].items()}
    topo_paths = sample_topological_orders(
        children_plain, new_graph['parents_map'], new_graph['roots'],
        volumes, len(new_objects), num_samples=5
    )

    return new_objects, new_graph, topo_paths


def _do_subtree_swap(objects, root_idx, children_typed, usage_table,
                     jid_to_cat, cat_to_models, non_replaceable, flat_ground,
                     depth, max_depth, rng, processed):
    if depth > max_depth or root_idx in processed:
        return
    processed.add(root_idx)

    if root_idx in non_replaceable or root_idx in flat_ground:
        return
    if root_idx >= len(objects):
        return

    root_obj = objects[root_idx]
    if root_obj.get('_removed'):
        return

    root_jid = root_obj['jid']
    root_cat = jid_to_cat.get(root_jid, '')
    if not root_cat or root_cat not in cat_to_models:
        return

    same_cat_jids = cat_to_models[root_cat]
    if len(same_cat_jids) <= 1:
        return

    candidates = [j for j in same_cat_jids if j != root_jid]
    if not candidates:
        return
    new_jid = rng.choice(candidates)

    new_info = usage_table.get(new_jid, {})
    new_subtrees = new_info.get('subtrees', [])
    non_empty_configs = [s for s in new_subtrees if s['children']]

    old_children_idxs = [c for c, _ in children_typed.get(root_idx, [])]

    # Collect the old child objects before marking them removed
    old_child_objs = []
    for ci in old_children_idxs:
        if ci < len(objects) and not objects[ci].get('_removed', False):
            old_child_objs.append(objects[ci])

    # Compute original subtree AABB in world space
    orig_st_min, orig_st_max = compute_subtree_aabb_world(root_obj, old_child_objs)
    orig_st_center = (orig_st_min + orig_st_max) / 2.0
    orig_st_extent = orig_st_max - orig_st_min

    chosen_config = rng.choice(non_empty_configs) if non_empty_configs else {'children': []}
    children_cfgs = chosen_config.get('children', [])

    # Replace root JID (keep original root pos/euler/size initially)
    root_pos = np.array(root_obj['pos'], dtype=np.float64)
    root_euler = np.array(root_obj['euler'], dtype=np.float64)
    root_size = np.array(root_obj['size'], dtype=np.float64)

    objects[root_idx] = dict(root_obj)
    objects[root_idx]['jid'] = new_jid
    objects[root_idx]['short_desc'] = f'[swapped]{new_jid[:30]}'

    # Mark old children as removed
    for ci in old_children_idxs:
        if ci < len(objects):
            objects[ci]['_removed'] = True

    if not children_cfgs:
        # No children in new config: just replace root, keep its slot
        return

    # --- Whole-subtree bbox matching ---
    # 1. Compute new subtree AABB in standard pose (root at origin, root_size)
    new_st_min, new_st_max, new_st_center, new_st_extent = \
        compute_standard_subtree_aabb(root_size.tolist(), children_cfgs)

    # 2. If the original subtree has children, compute scale to match extents
    safe_new_extent = np.where(np.abs(new_st_extent) < 1e-6, 1e-6, new_st_extent)
    safe_orig_extent = np.where(np.abs(orig_st_extent) < 1e-6, 1e-6, orig_st_extent)

    # Always scale to fit: min ratio across XYZ preserves aspect ratio
    axis_ratios = safe_orig_extent / safe_new_extent
    uniform_scale = float(np.clip(np.min(axis_ratios), 0.3, 3.0))

    # 3. Apply uniform scale to root size
    scaled_root_size = root_size * uniform_scale
    objects[root_idx]['size'] = np.abs(scaled_root_size).tolist()

    # 4. Recompute new subtree AABB with scaled dimensions
    scaled_new_st_min, scaled_new_st_max, scaled_new_center, scaled_new_extent = \
        compute_standard_subtree_aabb(scaled_root_size.tolist(), children_cfgs)

    # 5. Translation offset: align new subtree center to original subtree center
    R_root = rotation_matrix_z(root_euler[2])
    new_center_world = root_pos + R_root @ scaled_new_center
    center_offset = orig_st_center - new_center_world

    # Shift root position to align subtree centers
    objects[root_idx]['pos'] = (root_pos + center_offset).tolist()
    shifted_root_pos = root_pos + center_offset

    # 6. Place children using scaled root
    new_child_indices = []
    for child_cfg in children_cfgs:
        rel_pos_norm = np.array(child_cfg['rel_pos_norm'], dtype=np.float64)
        rel_euler = np.array(child_cfg['rel_euler'], dtype=np.float64)
        size_ratio = np.array(child_cfg['size_ratio'], dtype=np.float64)

        R_new = rotation_matrix_z(root_euler[2])
        child_pos = shifted_root_pos + R_new @ (rel_pos_norm * scaled_root_size)
        child_euler = root_euler + rel_euler
        child_size = np.abs(size_ratio * scaled_root_size)

        new_obj = {
            'jid': child_cfg['jid'],
            'category': child_cfg.get('category', ''),
            'short_desc': f'[child]{child_cfg["jid"][:25]}',
            'pos': child_pos.tolist(),
            'euler': child_euler.tolist(),
            'size': child_size.tolist(),
            'rot': [1, 0, 0, 0],
        }
        new_idx = len(objects)
        objects.append(new_obj)
        new_child_indices.append(new_idx)

    # Recurse into new children (but they don't have children_typed entries
    # since they are newly created - recursion only matters for pre-existing nodes)
    for ni in new_child_indices:
        _do_subtree_swap(objects, ni, children_typed, usage_table,
                         jid_to_cat, cat_to_models, non_replaceable,
                         flat_ground, depth + 1, max_depth, rng, processed)
