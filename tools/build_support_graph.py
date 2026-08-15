"""
Build Support/Containment DAG for scene layout assets and sample topological orderings.

Enhanced with edge type classification:
  SUPPORT (1), CONTAINMENT (2), REPLACEABLE_OVERLAP (3), NON_REPLACEABLE_OVERLAP (4)

Usage:
    python build_support_graph.py --mode demo
    python build_support_graph.py --mode batch
    python build_support_graph.py --mode single --scene_path /path/to/scene.json
"""

import json
import os
import sys
import numpy as np
from collections import defaultdict, deque
import random
import argparse
import copy


# ─────────────────────────────────────────────────────────────────────────────
# 0. Edge Type Constants
# ─────────────────────────────────────────────────────────────────────────────

EDGE_UNRELATED = 0
EDGE_SUPPORT = 1
EDGE_CONTAINMENT = 2
EDGE_REPLACEABLE_OVERLAP = 3
EDGE_NON_REPLACEABLE_OVERLAP = 4

EDGE_TYPE_NAMES = {
    EDGE_UNRELATED: "unrelated",
    EDGE_SUPPORT: "support",
    EDGE_CONTAINMENT: "containment",
    EDGE_REPLACEABLE_OVERLAP: "replaceable_overlap",
    EDGE_NON_REPLACEABLE_OVERLAP: "non_replaceable_overlap",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. AABB & Volume Helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_aabb(obj):
    pos = np.array(obj['pos'], dtype=np.float64)
    size = np.array(obj['size'], dtype=np.float64)
    bbox_min = pos - size / 2.0
    bbox_max = pos + size / 2.0
    return bbox_min, bbox_max


def compute_volume(obj):
    s = obj['size']
    return abs(s[0] * s[1] * s[2])


def xy_overlap_area(min_a, max_a, min_b, max_b):
    ox = max(0.0, min(max_a[0], max_b[0]) - max(min_a[0], min_b[0]))
    oy = max(0.0, min(max_a[1], max_b[1]) - max(min_a[1], min_b[1]))
    return ox * oy


def xy_footprint_area(bmin, bmax):
    return max(0.0, bmax[0] - bmin[0]) * max(0.0, bmax[1] - bmin[1])


def bbox_overlap_3d(min_a, max_a, min_b, max_b):
    """Fraction of B's volume that lies inside A."""
    overlap_min = np.maximum(min_a, min_b)
    overlap_max = np.minimum(max_a, max_b)
    dims = np.maximum(0.0, overlap_max - overlap_min)
    overlap_vol = dims[0] * dims[1] * dims[2]
    b_vol = np.prod(np.maximum(1e-12, max_b - min_b))
    return overlap_vol / b_vol


def merged_aabb_volume(min_a, max_a, min_b, max_b):
    """Volume of the AABB enclosing both boxes."""
    merged_min = np.minimum(min_a, min_b)
    merged_max = np.maximum(max_a, max_b)
    dims = np.maximum(0.0, merged_max - merged_min)
    return dims[0] * dims[1] * dims[2]


def is_flat_ground_object(obj, aabb, floor_z, height_thresh=0.08, floor_margin=0.1):
    """Detect carpets / mats: very flat and sitting on the floor."""
    size = np.array(obj['size'])
    height = size[2]
    bbox_bottom = aabb[0][2]
    return height < height_thresh and bbox_bottom < floor_z + floor_margin


# ─────────────────────────────────────────────────────────────────────────────
# 2. Classify pairwise relationship between two objects
# ─────────────────────────────────────────────────────────────────────────────

def classify_edge(min_i, max_i, vol_i, min_j, max_j, vol_j,
                  support_gap_threshold=0.15,
                  xy_overlap_threshold=0.15,
                  containment_threshold=0.40,
                  merge_volume_ratio=1.2,
                  child_overlap_min=0.50):
    """
    Classify the relationship where i is candidate parent, j is candidate child.
    Returns (edge_type, relation_score) or (EDGE_UNRELATED, 0).
    """
    gap = min_j[2] - max_i[2]
    xy_area = xy_overlap_area(min_i, max_i, min_j, max_j)
    j_footprint = xy_footprint_area(min_j, max_j)
    xy_ratio = xy_area / j_footprint if j_footprint > 1e-8 else 0.0

    contain_ratio = bbox_overlap_3d(min_i, max_i, min_j, max_j)

    # Support: j sits on top of i
    is_support = (
        -support_gap_threshold <= gap <= support_gap_threshold
        and xy_ratio >= xy_overlap_threshold
    )
    if is_support:
        directness = 1.0 / (vol_i + 1e-6)
        score = max(xy_ratio, contain_ratio) * directness
        return EDGE_SUPPORT, score

    # Containment: j is substantially inside i
    if contain_ratio >= containment_threshold:
        directness = 1.0 / (vol_i + 1e-6)
        score = contain_ratio * directness
        return EDGE_CONTAINMENT, score

    # Overlap: partial spatial intersection
    has_overlap = (
        xy_ratio >= xy_overlap_threshold
        and -support_gap_threshold * 3 <= gap <= support_gap_threshold * 3
        and contain_ratio >= 0.15
    )
    if has_overlap:
        m_vol = merged_aabb_volume(min_i, max_i, min_j, max_j)
        larger_vol = max(vol_i, vol_j)
        # Stricter replaceable overlap: merged vol check AND child must have
        # >= 50% of its bbox overlapping with parent
        if (larger_vol > 1e-12
                and m_vol <= merge_volume_ratio * larger_vol
                and contain_ratio >= child_overlap_min):
            directness = 1.0 / (vol_i + 1e-6)
            score = max(xy_ratio, contain_ratio) * directness
            return EDGE_REPLACEABLE_OVERLAP, score
        else:
            directness = 1.0 / (vol_i + 1e-6)
            score = max(xy_ratio, contain_ratio) * directness
            return EDGE_NON_REPLACEABLE_OVERLAP, score

    return EDGE_UNRELATED, 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 3. Build Support / Containment DAG (Enhanced)
# ─────────────────────────────────────────────────────────────────────────────

def build_support_graph(objects,
                        support_gap_threshold=0.15,
                        xy_overlap_threshold=0.15,
                        containment_threshold=0.40):
    """
    Build a DAG where edge (i -> j) means "i must be placed before j".

    Returns:
        children : dict  parent_idx -> [child_idx, ...]
        parents  : dict  child_idx  -> [parent_idx, ...]
        roots    : list  indices with no parents (floor-supported)
    """
    result = build_support_graph_typed(
        objects, support_gap_threshold, xy_overlap_threshold, containment_threshold
    )
    children_typed = result['children_typed']
    parents_map = result['parents_map']
    roots = result['roots']

    # Convert typed children to plain list for backward compat
    children_map = {}
    for parent, typed_kids in children_typed.items():
        children_map[parent] = [child for child, etype in typed_kids]

    return children_map, parents_map, roots


def build_support_graph_typed(objects,
                              support_gap_threshold=0.15,
                              xy_overlap_threshold=0.15,
                              containment_threshold=0.40):
    """
    Enhanced DAG builder that returns edge types.

    Returns dict with:
        children_typed : {parent_idx: [(child_idx, edge_type), ...]}
        parents_map    : {child_idx: [parent_idx, ...]}
        roots          : [indices with no parents]
        flat_ground    : set of indices that are flat ground objects
        non_replaceable: set of indices involved in NON_REPLACEABLE_OVERLAP
        edge_types     : {(parent, child): edge_type}
    """
    n = len(objects)
    if n == 0:
        return {
            'children_typed': {}, 'parents_map': {}, 'roots': [],
            'flat_ground': set(), 'non_replaceable': set(), 'edge_types': {}
        }

    aabbs = [compute_aabb(o) for o in objects]
    volumes = [compute_volume(o) for o in objects]
    floor_z = min(bb[0][2] for bb in aabbs)

    flat_ground = set()
    for i in range(n):
        if is_flat_ground_object(objects[i], aabbs[i], floor_z):
            flat_ground.add(i)

    # Phase 1: Collect ALL candidate edges with types
    # edge_candidates[child] = [(parent, score, parent_vol, edge_type), ...]
    edge_candidates = defaultdict(list)
    non_replaceable = set()

    for i in range(n):
        min_i, max_i = aabbs[i]
        for j in range(n):
            if i == j:
                continue
            min_j, max_j = aabbs[j]

            if volumes[i] < volumes[j] * 0.8:
                continue

            vol_ratio = volumes[j] / (volumes[i] + 1e-12)
            pos_dist = np.linalg.norm(
                np.array(objects[i]['pos']) - np.array(objects[j]['pos']))
            if vol_ratio > 0.8 and pos_dist < 0.1:
                continue

            # Skip flat ground objects as parents (carpets shouldn't "support")
            if i in flat_ground:
                continue

            etype, score = classify_edge(
                min_i, max_i, volumes[i],
                min_j, max_j, volumes[j],
                support_gap_threshold, xy_overlap_threshold, containment_threshold
            )

            if etype == EDGE_UNRELATED:
                continue

            if etype == EDGE_NON_REPLACEABLE_OVERLAP:
                non_replaceable.add(i)
                non_replaceable.add(j)

            edge_candidates[j].append((i, score, volumes[i], etype))

    # Phase 2: For each child pick the best direct parent(s)
    children_typed = defaultdict(list)
    parents_map = defaultdict(list)
    edge_types = {}

    def _would_create_cycle(parent, child, c_map):
        visited = {child}
        queue = deque([c for c, _ in c_map.get(child, [])])
        while queue:
            cur = queue.popleft()
            if cur == parent:
                return True
            if cur not in visited:
                visited.add(cur)
                queue.extend([c for c, _ in c_map.get(cur, [])])
        return False

    for child, cands in edge_candidates.items():
        if not cands:
            continue
        cands.sort(key=lambda c: c[2])
        best_parent_vol = cands[0][2]

        for parent, score, pvol, etype in cands:
            if pvol > best_parent_vol * 3.0:
                break
            if _would_create_cycle(parent, child, children_typed):
                continue
            children_typed[parent].append((child, etype))
            parents_map[child].append(parent)
            edge_types[(parent, child)] = etype

    # Phase 3: Transitive reduction
    children_typed, parents_map, edge_types = _transitive_reduction_typed(
        children_typed, parents_map, edge_types, n
    )

    # Phase 4: Roots = nodes with no parents
    roots = [i for i in range(n) if i not in parents_map or len(parents_map[i]) == 0]
    if not roots:
        floor_thresh = floor_z + 0.2
        roots = [i for i in range(n) if aabbs[i][0][2] <= floor_thresh]
    if not roots:
        roots = list(range(n))

    return {
        'children_typed': dict(children_typed),
        'parents_map': dict(parents_map),
        'roots': roots,
        'flat_ground': flat_ground,
        'non_replaceable': non_replaceable,
        'edge_types': edge_types,
    }


def _transitive_reduction_typed(children_typed, parents_map, edge_types, n):
    """Remove edge u->v if there exists another path u->...->v of length >= 2."""
    edges_to_remove = set()

    for u in list(children_typed.keys()):
        child_list = [c for c, _ in children_typed[u]]
        for v in child_list:
            visited = set()
            queue = deque()
            for w, _ in children_typed.get(u, []):
                if w != v:
                    queue.append(w)
                    visited.add(w)
            while queue:
                cur = queue.popleft()
                if cur == v:
                    edges_to_remove.add((u, v))
                    break
                for nxt, _ in children_typed.get(cur, []):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

    for u, v in edges_to_remove:
        children_typed[u] = [(c, e) for c, e in children_typed.get(u, []) if c != v]
        if u in parents_map.get(v, []):
            parents_map[v].remove(u)
        edge_types.pop((u, v), None)

    children_typed = {k: v for k, v in children_typed.items() if v}
    parents_map = {k: v for k, v in parents_map.items() if v}

    return children_typed, parents_map, edge_types


# ─────────────────────────────────────────────────────────────────────────────
# 4. DAG Topological Sampling
# ─────────────────────────────────────────────────────────────────────────────

def sample_topological_orders(children_map, parents_map, roots, volumes,
                              num_objects, num_samples=30):
    """
    Sample `num_samples` topological orderings from the DAG.
    children_map can be plain {p: [c,...]} or typed {p: [(c, etype),...]}
    """
    # Normalize to plain children list
    plain_children = {}
    for p, kids in children_map.items():
        if kids and isinstance(kids[0], (list, tuple)):
            plain_children[p] = [c for c, _ in kids]
        else:
            plain_children[p] = list(kids)

    all_paths = []
    for _ in range(num_samples):
        in_deg = defaultdict(int)
        for parent, kids in plain_children.items():
            for kid in kids:
                in_deg[kid] += 1

        available = list(roots)
        placed = set()
        path = []

        while available:
            weights = np.array([volumes[i] for i in available], dtype=np.float64)
            w_sum = weights.sum()
            if w_sum < 1e-12:
                weights = np.ones_like(weights)
                w_sum = weights.sum()
            probs = weights / w_sum

            idx = np.random.choice(len(available), p=probs)
            node = available.pop(idx)
            path.append(node)
            placed.add(node)

            for child in plain_children.get(node, []):
                in_deg[child] -= 1
                if in_deg[child] <= 0 and child not in placed:
                    available.append(child)

        remaining = set(range(num_objects)) - placed
        if remaining:
            path.extend(sorted(remaining, key=lambda x: -volumes[x]))

        all_paths.append(path)
    return all_paths


# ─────────────────────────────────────────────────────────────────────────────
# 5. Process a Single Scene
# ─────────────────────────────────────────────────────────────────────────────

def process_scene(scene_path, num_samples=30):
    """Load scene JSON, build DAG, sample paths. Returns a result dict."""
    with open(scene_path, 'r', encoding='utf-8') as f:
        scene = json.load(f)

    objects = scene.get('objects', [])
    if not objects:
        return None

    volumes = [compute_volume(o) for o in objects]
    graph = build_support_graph_typed(objects)
    children_typed = graph['children_typed']
    parents_map = graph['parents_map']
    roots = graph['roots']

    # Plain children for topo sampling
    children_plain = {p: [c for c, _ in kids] for p, kids in children_typed.items()}

    paths = sample_topological_orders(
        children_plain, parents_map, roots, volumes,
        num_objects=len(objects), num_samples=num_samples
    )

    dag_edges = {}
    for parent, typed_kids in children_typed.items():
        p_name = objects[parent].get('short_desc', objects[parent].get('jid', str(parent)))
        for child, etype in typed_kids:
            c_name = objects[child].get('short_desc', objects[child].get('jid', str(child)))
            key = f"{parent}:{p_name}"
            if key not in dag_edges:
                dag_edges[key] = []
            dag_edges[key].append(f"{child}:{c_name}[{EDGE_TYPE_NAMES[etype]}]")

    root_names = [f"{r}:{objects[r].get('short_desc', objects[r].get('jid',''))}" for r in roots]

    return {
        'scene_id': scene.get('scene_id', os.path.basename(scene_path)),
        'scene_type': scene.get('scene_type', ''),
        'num_objects': len(objects),
        'dag_edges': dag_edges,
        'roots': root_names,
        'sampled_paths': paths,
        'object_names': [o.get('short_desc', o.get('jid', '')) for o in objects],
        'object_volumes': volumes,
        'flat_ground': list(graph['flat_ground']),
        'non_replaceable': list(graph['non_replaceable']),
        'edge_types': {f"{k[0]},{k[1]}": v for k, v in graph['edge_types'].items()},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. Visualization (text-based)
# ─────────────────────────────────────────────────────────────────────────────

def visualize_result(result, max_paths=5):
    scene_id = result['scene_id']
    names = result['object_names']
    vols = result['object_volumes']
    n = result['num_objects']

    print(f"\n{'='*80}")
    print(f"  Scene: {scene_id}  |  Type: {result['scene_type']}  |  Objects: {n}")
    print(f"{'='*80}")

    print(f"\n  [DAG Structure]")
    print(f"  Roots (floor-supported):")
    for r in result['roots']:
        print(f"    * {r}")

    if result.get('flat_ground'):
        print(f"\n  Flat ground objects (carpets/mats): {result['flat_ground']}")
    if result.get('non_replaceable'):
        print(f"  Non-replaceable overlap objects: {result['non_replaceable']}")

    if result['dag_edges']:
        print(f"\n  Edges (parent -> children [type]):")
        for parent_str, children_strs in result['dag_edges'].items():
            for c in children_strs:
                print(f"    {parent_str}  ->  {c}")
    else:
        print(f"\n  No support/containment edges (all objects are independent)")

    num_show = min(max_paths, len(result['sampled_paths']))
    print(f"\n  [Sampled Paths] (showing {num_show}/{len(result['sampled_paths'])})")
    for pi, path in enumerate(result['sampled_paths'][:num_show]):
        steps = [f"({rank+1}) {names[idx]} [vol={vols[idx]:.4f}]"
                 for rank, idx in enumerate(path)]
        print(f"\n  Path {pi+1}:")
        for s in steps:
            print(f"    {s}")

    print(f"\n{'_'*80}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Batch Processing
# ─────────────────────────────────────────────────────────────────────────────

def batch_process(scene_dir, output_path, num_samples=30, verbose=False):
    """Process all scene JSONs in a directory and save results."""
    scene_files = sorted([f for f in os.listdir(scene_dir) if f.endswith('.json')])
    print(f"Found {len(scene_files)} scenes in {scene_dir}")

    all_results = {}
    failed = 0

    for i, fname in enumerate(scene_files):
        scene_path = os.path.join(scene_dir, fname)
        try:
            result = process_scene(scene_path, num_samples=num_samples)
            if result is None:
                failed += 1
                continue
            scene_id = result['scene_id']

            # Store typed edges: {str(parent): [[child, edge_type], ...]}
            typed_edges = {}
            with open(scene_path, 'r', encoding='utf-8') as f:
                scene_data = json.load(f)
            graph = build_support_graph_typed(scene_data.get('objects', []))
            for parent, typed_kids in graph['children_typed'].items():
                typed_edges[str(parent)] = [[c, e] for c, e in typed_kids]

            all_results[scene_id] = {
                'scene_file': fname,
                'num_objects': result['num_objects'],
                'sampled_paths': result['sampled_paths'],
                'dag_edges_raw': typed_edges,
                'flat_ground': list(graph['flat_ground']),
                'non_replaceable': list(graph['non_replaceable']),
            }
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")
            failed += 1
            continue

        if verbose and (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(scene_files)}...")

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"Done. {len(all_results)} scenes saved to {output_path}  (failed: {failed})")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main Entry
# ─────────────────────────────────────────────────────────────────────────────

def demo_mode():
    datasets = {
        'Imaginarium': 'data/Imaginarium/centralized_scene',
        '3D-Front': 'data/3Dfront_cleaned/centralized_scene',
    }
    for ds_name, scene_dir in datasets.items():
        print(f"\n{'#'*80}")
        print(f"#  Dataset: {ds_name}")
        print(f"{'#'*80}")
        scene_files = sorted([f for f in os.listdir(scene_dir) if f.endswith('.json')])
        if len(scene_files) > 5:
            step = len(scene_files) // 5
            selected = [scene_files[i * step] for i in range(5)]
        else:
            selected = scene_files[:5]
        for fname in selected:
            scene_path = os.path.join(scene_dir, fname)
            result = process_scene(scene_path, num_samples=5)
            if result:
                visualize_result(result, max_paths=5)


def main():
    parser = argparse.ArgumentParser(description='Build support graph and sample placement orders')
    parser.add_argument('--mode', choices=['demo', 'batch', 'single'], default='demo')
    parser.add_argument('--scene_path', type=str, default=None)
    parser.add_argument('--num_samples', type=int, default=30)
    parser.add_argument('--dataset', choices=['imaginarium', '3dfront', 'both'], default='both')
    args = parser.parse_args()

    if args.mode == 'demo':
        demo_mode()
    elif args.mode == 'single':
        assert args.scene_path, "--scene_path required for single mode"
        result = process_scene(args.scene_path, num_samples=args.num_samples)
        if result:
            visualize_result(result, max_paths=min(10, args.num_samples))
    elif args.mode == 'batch':
        datasets = {}
        if args.dataset in ('imaginarium', 'both'):
            datasets['imaginarium'] = (
                'data/Imaginarium/centralized_scene',
                'data/Imaginarium/sampled_orders.json',
            )
        if args.dataset in ('3dfront', 'both'):
            datasets['3dfront'] = (
                'data/3Dfront_cleaned/centralized_scene',
                'data/3Dfront_cleaned/sampled_orders.json',
            )
        for ds_key, (scene_dir, out_path) in datasets.items():
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            print(f"\n>>> Processing {ds_key}...")
            batch_process(scene_dir, out_path,
                          num_samples=args.num_samples, verbose=True)


if __name__ == '__main__':
    main()
