"""Optional, bounded repair of small STL defects. All distances are in mm."""
import numpy as np
from scipy.spatial.distance import pdist


def repair_small_defects(source, limit=0.5):
    """Repair a copy; refuse ambiguous flaps and non-simple or large openings."""
    mesh = source.copy()
    unique = mesh.unique_faces()
    duplicates = int(np.count_nonzero(~unique))
    mesh.update_faces(unique)
    removed = 0
    while True:
        counts = np.bincount(mesh.edges_unique_inverse)
        crowded = np.flatnonzero(counts > 2)
        if not len(crowded):
            break
        edge = crowded[0]
        candidates = np.flatnonzero((mesh.faces_unique_edges == edge).any(axis=1))
        scores = (counts[mesh.faces_unique_edges[candidates]] == 1).sum(axis=1)
        best = candidates[scores == scores.max()]
        if len(candidates) != 3 or not scores.max() or len(best) != 1:
            raise ValueError("共有過多の辺から除去すべき面を特定できません。")
        if pdist(mesh.vertices[mesh.faces[best[0]]]).max() > limit:
            raise ValueError("除去候補の面が局所修復の上限を超えています。")
        keep = np.ones(len(mesh.faces), dtype=bool)
        keep[best[0]] = False
        mesh.update_faces(keep)
        removed += 1

    # Boundary edges follow face winding. Reverse each loop when capping it.
    boundary = mesh.edges[counts[mesh.edges_unique_inverse] == 1]
    successor = dict(boundary)
    if len(successor) != len(boundary) or set(successor) != set(successor.values()):
        raise ValueError("境界が単純な閉ループになっていません。")
    added = []
    existing = set(map(tuple, mesh.edges_unique))
    sizes = []
    while successor:
        start = next(iter(successor))
        loop = [start]
        v = successor.pop(start)
        while v != start:
            loop.append(v)
            v = successor.pop(v)
        if len(loop) not in (3, 4):
            raise ValueError("3辺または4辺の開口だけを局所修復できます。")
        diameter = float(pdist(mesh.vertices[loop]).max())
        if diameter > limit:
            raise ValueError("開口の直径が局所修復の上限を超えています。")
        sizes.append(diameter)
        loop.reverse()
        if len(loop) == 4:
            # Avoid reusing an edge that already belongs to another pair of faces.
            options = [k for k in (0, 1) if tuple(sorted((loop[k], loop[k+2]))) not in existing]
            if not options:
                raise ValueError("開口を安全に三角形へ分割できません。")
            k = min(options, key=lambda k: np.linalg.norm(mesh.vertices[loop[k]] -
                                                           mesh.vertices[loop[k+2]]))
            loop = loop[k:] + loop[:k]
            added.append([loop[0], loop[2], loop[3]])
        added.append(loop[:3])
    if added:
        mesh.faces = np.vstack((mesh.faces, added))
    mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight or not mesh.is_winding_consistent or np.any(mesh.area_faces <= 0):
        raise ValueError("局所修復後も閉じた整合的なメッシュになりません。")
    return mesh, f"重複面 {duplicates}、余分な面 {removed} を除去、{len(sizes)} 開口に {len(added)} 面を追加（最大開口径 {max(sizes, default=0):.4f} mm）"
