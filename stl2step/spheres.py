"""Fit spherical surfaces to connected STL patches in millimetres."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Sphere:
    patches: tuple
    centre: np.ndarray
    radius: float
    inward: bool
    radial_rms: float
    radial_max: float


def fit_sphere(index, patches):
    patches = tuple(patches)
    remaining = set(patches)
    if not remaining or len(remaining) != len(patches):
        raise ValueError("連結した球面の面片を選択してください。")
    pending = [remaining.pop()]
    while pending:
        neighbours = index.neighbours[pending.pop()] & remaining
        remaining.difference_update(neighbours)
        pending.extend(neighbours)
    if remaining:
        raise ValueError("離れた領域は一つの球面として測定できません。")
    cells = np.concatenate([index.cells[p] for p in patches])
    mesh = index.surface.mesh
    if len(cells) < 8:
        raise ValueError("球面を測定するには8三角形以上が必要です。")
    normals = mesh.face_normals[cells]
    weights = mesh.area_faces[cells]
    centered = normals - np.average(normals, axis=0, weights=weights)
    eigen = np.linalg.eigvalsh((centered.T * weights) @ centered)
    if eigen[0] <= max(1e-4 * eigen[2], weights.sum() * 1e-10):
        raise ValueError("法線の分布が平面・円筒・円錐と区別できません。")
    points = mesh.vertices[np.unique(mesh.faces[cells])]
    origin = points.mean(axis=0)
    xyz = points - origin
    solution, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2*xyz, np.ones(len(xyz)))), (xyz*xyz).sum(axis=1), rcond=None)
    if rank != 4:
        raise ValueError("球の中心を特定できません。")
    centre = origin + solution[:3]
    radii = np.linalg.norm(points-centre, axis=1)
    radius = float(radii.mean())
    # A narrow strip of a fillet can fit many large-radius spheres equally
    # well. Require meaningful angular extent in two independent directions.
    spread = np.linalg.svd(xyz, compute_uv=False) / np.sqrt(len(xyz))
    if spread[1] < .05 * radius:
        raise ValueError("球の中心を絞り込むには二方向に広がった面片が必要です。")
    error = radii-radius
    vectors = mesh.triangles_center[cells] - centre
    norms = np.linalg.norm(vectors, axis=1)
    if radius <= 1e-7 or norms.min() <= 1e-7 or abs(error).max() > min(.02, .01*radius):
        raise ValueError("頂点の半径誤差が球面の許容範囲を超えています。")
    alignment = np.einsum("ij,ij->i", vectors, normals) / norms
    inward = np.average(alignment, weights=weights) < 0
    if (alignment * (-1 if inward else 1)).min() < np.cos(np.deg2rad(15)):
        raise ValueError("面の法線が球の半径方向に整合しません。")
    return Sphere(patches, centre, radius, bool(inward), float(np.sqrt(np.mean(error**2))),
                  float(abs(error).max()))


def detect_spheres(index, available):
    mesh = index.surface.mesh
    ids = index.surface.patch_ids
    active = np.isin(ids, available)
    a, b = mesh.face_adjacency.T
    adjacent = active[a] & active[b]
    dots = np.einsum("ij,ij->i", mesh.face_normals[a], mesh.face_normals[b])
    candidates = []
    seen = set()
    for turn in (40, 20, 10):
        mask = adjacent & (dots >= np.cos(np.deg2rad(turn)))
        graph = coo_matrix((np.ones(mask.sum(), bool), (a[mask], b[mask])), shape=(len(ids),)*2)
        _, labels = connected_components(graph, directed=False)
        cells = np.flatnonzero(active)
        order = cells[np.argsort(labels[cells], kind="stable")]
        for region in np.split(order, np.flatnonzero(np.diff(labels[order]))+1):
            if len(region) < 8:
                continue
            group = tuple(map(int, np.unique(ids[region])))
            if group in seen or len(group) < 4:
                continue
            seen.add(group)
            try:
                candidates.append(fit_sphere(index, group))
            except ValueError:
                continue
    picked = []
    used = set()
    for sphere in sorted(candidates, key=lambda s: -index.surface.areas[list(s.patches)].sum()):
        if used.isdisjoint(sphere.patches):
            picked.append(sphere)
            used.update(sphere.patches)
    return picked
