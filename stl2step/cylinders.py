"""Fit analytic cylinders to connected regions using normals and STL vertices."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Cylinder:
    patches: tuple
    centre: np.ndarray       # midpoint of the observed axial span
    axis: np.ndarray
    radius: float
    height: float
    coverage: float          # degrees around the fitted axis
    radial_rms: float
    radial_max: float
    inward: bool


def fit_cylinder(index, patches, tolerance=.02):
    if not patches:
        raise ValueError("円筒の側面を選択してください。")
    remaining = set(patches)
    pending = [remaining.pop()]
    while pending:
        adjacent = index.neighbours[pending.pop()] & remaining
        remaining.difference_update(adjacent)
        pending.extend(adjacent)
    if remaining:
        raise ValueError("連結した円筒側面を選択してください。")
    mesh = index.surface.mesh
    cells = np.concatenate([index.cells[i] for i in patches])
    if len(cells) < 6:
        raise ValueError("円筒判定には複数方向にまたがる6三角形以上が必要です。")
    normals = mesh.face_normals[cells]
    weights = mesh.area_faces[cells]
    eigen, basis = np.linalg.eigh((normals.T * weights) @ normals)
    if eigen[1] <= eigen[2] * 1e-3:
        raise ValueError("円筒軸を決めるだけの法線の広がりがありません。")
    axis = basis[:, 0].copy()
    if axis[np.argmax(abs(axis))] < 0:
        axis *= -1
    if np.max(np.abs(normals @ axis)) > np.sin(np.deg2rad(1.0)):
        raise ValueError("選択面の法線が一定の円筒軸に直交しません。")

    vertices = mesh.vertices[np.unique(mesh.faces[cells])]
    origin = vertices.mean(axis=0)
    local = vertices - origin
    uv = local @ basis[:, 1:]
    rhs = (uv * uv).sum(axis=1)
    solution, _, rank, _ = np.linalg.lstsq(np.column_stack((2*uv, np.ones(len(uv)))), rhs, rcond=None)
    if rank < 3:
        raise ValueError("円を決める断面点が不足しています。")
    radial = uv - solution[:2]
    radii = np.linalg.norm(radial, axis=1)
    radius = radii.mean()
    error = np.abs(radii - radius)
    axial = local @ axis
    height = float(np.ptp(axial))
    angles = np.sort(np.arctan2(radial[:, 1], radial[:, 0]))
    coverage = float(360 - np.rad2deg(np.max(np.diff(np.r_[angles, angles[0]+2*np.pi]))))
    if (height <= 1e-7 or radius <= 1e-7 or coverage < 30 or
            error.max() > min(tolerance, radius * .01)):
        raise ValueError("頂点の半径誤差・角度範囲が円筒の判定条件を満たしません。")
    centre = origin + basis[:, 1:] @ solution[:2] + axis * (axial.min()+height/2)
    centres = mesh.triangles_center[cells] - centre
    directions = centres - (centres @ axis)[:, None] * axis
    length = np.linalg.norm(directions, axis=1)
    if np.any(length <= 0):
        raise ValueError("円筒側面を指定してください。")
    alignment = (directions * normals).sum(axis=1) / length
    inward = np.average(alignment, weights=weights) < 0
    if np.min(alignment * (-1 if inward else 1)) < np.cos(np.deg2rad(15)):
        raise ValueError("面の法線が円筒の半径方向と整合しません。")
    return Cylinder(tuple(patches), centre, axis, float(radius), height, coverage,
                    float(np.sqrt(np.mean(error**2))), float(error.max()), bool(inward))


def detect_cylinders(index, available, frame, tolerance=.02):
    """Find smooth connected bands perpendicular to frequent crease axes."""
    surface = index.surface
    mesh = surface.mesh
    active = np.isin(surface.patch_ids, available)
    left, right = mesh.face_adjacency.T
    normals = mesh.face_normals
    dots = np.einsum("ij,ij->i", normals[left], normals[right])
    smooth = active[left] & active[right] & (dots >= np.cos(np.deg2rad(45.01)))
    left, right, dots = left[smooth], right[smooth], dots[smooth]
    bent = dots < np.cos(np.deg2rad(1))
    turns = np.cross(normals[left[bent]], normals[right[bent]])
    axes = list(frame.T) if frame is not None else list(np.eye(3))
    if len(turns):
        turns /= np.linalg.norm(turns, axis=1)[:, None]
        signs = np.sign(turns[np.arange(len(turns)), np.argmax(np.abs(turns), axis=1)])
        turns *= signs[:, None]
        _, ids, counts = np.unique(np.round(turns, 2), axis=0, return_inverse=True, return_counts=True)
        for i in np.argsort(-counts)[:12]:
            direction = turns[ids == i].mean(axis=0)
            direction /= np.linalg.norm(direction)
            if all(abs(direction @ other) < .99995 for other in axes):
                axes.append(direction)
    candidates = {}
    for axis in axes:
        eligible = active & (np.abs(normals @ axis) <= np.sin(np.deg2rad(1)))
        mask = eligible[left] & eligible[right]
        a, b = left[mask], right[mask]
        if not len(a):
            continue
        graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(len(active),)*2)
        _, labels = connected_components(graph, directed=False)
        cells = np.flatnonzero(eligible)
        order = cells[np.argsort(labels[cells], kind="stable")]
        for region in np.split(order, np.flatnonzero(np.diff(labels[order]))+1):
            if len(region) < 6:
                continue
            patches = tuple(map(int, np.unique(surface.patch_ids[region])))
            if len(patches) < 3 or patches in candidates:
                continue
            try:
                candidates[patches] = fit_cylinder(index, patches, tolerance)
            except ValueError:
                continue
    result = []
    used = set()
    for c in sorted(candidates.values(), key=lambda c: (-c.coverage, c.radial_max)):
        if used.isdisjoint(c.patches):
            result.append(c)
            used.update(c.patches)
    return result
