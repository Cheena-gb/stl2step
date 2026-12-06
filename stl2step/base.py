"""Construct one bounded convex body from outward-facing support planes."""
import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError


def automatic_selection(planes, candidates, percentage):
    """Provisional Q2 definition: cover this percentage of eligible candidate area."""
    ordered = sorted(candidates, key=lambda i: -planes[i].area)
    target = sum(planes[i].area for i in ordered) * percentage / 100
    selected = []
    total = 0.
    for i in ordered:
        if total >= target:
            break
        selected.append(i)
        total += planes[i].area
    return selected


def convex_body(planes, origin, scale):
    """Solve n·(p - centre) <= offset; offsets are positive towards the exterior."""
    if len(planes) < 4:
        raise ValueError("閉じた基礎形状には少なくとも4平面が必要です。")
    normals = np.array([n for n, _, _ in planes])
    distances = np.array([n @ (c - origin) + offset for n, c, offset in planes]) / scale
    try:
        # If zero is outside/on the normal hull, some ray can escape to infinity.
        hull = ConvexHull(normals)
        if np.max(hull.equations[:, -1]) >= -1e-6:
            raise ValueError("選んだ平面に閉じていない方向があります。面を追加してください。")
        centre = linprog([0, 0, 0, -1], A_ub=np.column_stack((normals, np.ones(len(planes)))),
                         b_ub=distances, bounds=[(None, None)] * 4, method="highs")
        if not centre.success or centre.x[3] <= 1e-9:
            raise ValueError("平面の内側に厚みのある共通領域がありません。")
        vertices = HalfspaceIntersection(np.column_stack((normals, -distances)),
                                         centre.x[:3]).intersections
        boundary = ConvexHull(vertices)
    except QhullError as exc:
        raise ValueError("平面から有限な立体を構成できません。面の向きと位置を確認してください。") from exc
    faces = boundary.simplices.copy()
    t = vertices[faces]
    flip = np.einsum("ij,ij->i", np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]),
                     boundary.equations[:, :3]) < 0
    faces[flip] = faces[flip, ::-1]
    mesh = trimesh.Trimesh(vertices=vertices * scale + origin, faces=faces, process=True)
    if not mesh.is_volume:
        raise ValueError("平面の交差から閉じた基礎形状を作れません。")
    return mesh


def reconstruct_base(index, reference, entities, selection):
    if reference is None or selection is None:
        raise ValueError("基準面と、基礎形状に使う平面を指定してください。")
    sign = 1 if index.surface.mesh.volume >= 0 else -1
    ref = index.patches[reference]
    planes = [(sign * ref.normal, ref.centre, 0.)]
    for i, offset in selection[1]:
        plane = entities[i]
        if reference not in plane.patches:
            planes.append((sign * plane.normal, plane.centre, offset))
    return convex_body(planes, ref.centre, index.surface.mesh.scale)
