"""Import STL coordinates in millimetres and group connected planar triangles."""
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import trimesh


@dataclass
class Surface:
    mesh: trimesh.Trimesh
    patch_ids: np.ndarray  # triangle index -> area-sorted patch index
    areas: np.ndarray      # mm² in descending order

    def visible(self, method: str, threshold: float) -> range:
        if method == "area":
            count = np.count_nonzero(self.areas >= threshold)
        elif method == "coverage":
            cumulative = np.cumsum(self.areas)
            count = (np.searchsorted(cumulative, cumulative[-1] * threshold / 100) + 1
                     if threshold > 0 else 0)
        elif method == "percent":
            count = int(np.ceil(len(self.areas) * threshold / 100))
        else:
            raise ValueError(f"Unknown filter: {method}")
        return range(min(len(self.areas), count))


def read_surface(path: Path | BinaryIO, unit: str) -> Surface:
    scale = {"mm": 1.0, "inch": 25.4}[unit]
    raw = trimesh.load_mesh(path, file_type="stl", process=False)
    if not len(raw.faces) or not np.isfinite(raw.vertices).all():
        raise ValueError("有限な座標を持つ三角形が必要です。")
    vertices, indices = np.unique(raw.vertices * scale, axis=0, return_inverse=True)
    faces = indices.reshape(-1)[raw.faces]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if np.any(mesh.area_faces <= 0):
        raise ValueError("面積がゼロの三角形があります。STLを修復してください。")

    neighbours = [[] for _ in faces]
    for a, b in mesh.face_adjacency:
        neighbours[a].append(b)
        neighbours[b].append(a)
    ids = np.full(len(faces), -1, dtype=int)
    areas = mesh.area_faces
    normals = mesh.face_normals
    # Compare every neighbour to the seed plane to avoid drift along curved bands.
    cosine = np.cos(np.deg2rad(0.1))
    distance = max(mesh.scale * 1e-6, 1e-10)
    patch = 0
    for seed in np.argsort(-areas, kind="stable"):
        if ids[seed] >= 0:
            continue
        origin, normal = vertices[faces[seed, 0]], normals[seed]
        ids[seed] = patch
        pending = [seed]
        while pending:
            for other in neighbours[pending.pop()]:
                if ids[other] >= 0 or normals[other] @ normal < cosine:
                    continue
                if np.max(np.abs((vertices[faces[other]] - origin) @ normal)) > distance:
                    continue
                ids[other] = patch
                pending.append(other)
        patch += 1
    totals = np.bincount(ids, weights=areas)
    order = np.argsort(-totals, kind="stable")
    return Surface(mesh, np.argsort(order)[ids], totals[order])


def visible_preview_edges(surface: Surface, groups=()):
    """Return unique mesh edges excluding shared edges inside a patch or confirmed group."""
    mesh = surface.mesh
    edges = mesh.edges_unique
    if not len(edges):
        return edges
    region = np.arange(len(surface.areas), dtype=int)
    for group_idx, group in enumerate(groups, 1):
        for patch in group:
            region[patch] = -group_idx
    edge_ids = mesh.faces_unique_edges.ravel()
    tri_regions = np.repeat(region[surface.patch_ids], 3)
    counts = np.bincount(edge_ids, minlength=len(edges))
    min_reg = np.full(len(edges), len(surface.areas) + 1, dtype=int)
    max_reg = np.full(len(edges), -len(groups) - 2, dtype=int)
    np.minimum.at(min_reg, edge_ids, tri_regions)
    np.maximum.at(max_reg, edge_ids, tri_regions)
    return edges[~((counts == 2) & (min_reg == max_reg))]
