"""Area-weighted planes and a local coordinate system for inspecting STL patches."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Plane:
    patches: tuple
    area: float
    centre: np.ndarray
    normal: np.ndarray
    angle_error: float
    distance_error: float


class PlaneIndex:
    def __init__(self, surface):
        self.surface = surface
        order = np.argsort(surface.patch_ids, kind="stable")
        self.cells = np.split(order, np.cumsum(np.bincount(surface.patch_ids))[:-1])
        self.neighbours = [set() for _ in self.cells]
        for left, right in surface.patch_ids[surface.mesh.face_adjacency]:
            if left != right:
                self.neighbours[left].add(right)
                self.neighbours[right].add(left)
        self.patches = [self.fit((i,)) for i in range(len(self.cells))]
        self.normals = np.stack([p.normal for p in self.patches])
        self.centres = np.stack([p.centre for p in self.patches])

    def fit(self, patches):
        """Least-squares fit to the area of the triangles, including their interiors."""
        mesh = self.surface.mesh
        cells = np.concatenate([self.cells[i] for i in patches])
        triangles = mesh.triangles[cells]
        areas = mesh.area_faces[cells]
        centre = np.average(triangles.mean(axis=1), axis=0, weights=areas)
        points = triangles - centre
        if len(cells) == 1:
            normal = mesh.face_normals[cells[0]].copy()
        else:
            sums = points.sum(axis=1)
            covariance = (np.einsum("i,ijk,ijl->kl", areas, points, points)
                          + np.einsum("i,ik,il->kl", areas, sums, sums))
            normal = np.linalg.eigh(covariance)[1][:, 0]
            if normal @ mesh.face_normals[cells[areas.argmax()]] < 0:
                normal = -normal
        cosines = np.abs(mesh.face_normals[cells] @ normal)
        angle = np.rad2deg(np.arccos(np.clip(cosines.min(), 0, 1)))
        return Plane(tuple(patches), float(areas.sum()), centre, normal,
                     float(angle), float(np.max(np.abs(points @ normal))))

    def detect(self, available, angle, distance):
        """Seed largest first. Compare candidates with the seed, never chain neighbours."""
        if not 0 <= angle < 90 or not np.isfinite(distance) or distance < 0:
            raise ValueError("平面判定の許容値が無効です。")
        free = np.zeros(len(self.cells), dtype=bool)
        free[available] = True
        cosine = np.cos(np.deg2rad(angle))
        groups = []
        for i in np.flatnonzero(free):
            if not free[i]:
                continue
            plane = self.patches[i]
            # Opposing material faces represent different sides of a part.
            candidates = np.flatnonzero(free & ((self.normals @ plane.normal) >= cosine - 1e-14)
                                        & (np.abs((self.centres - plane.centre) @ plane.normal) <= distance))
            group = [int(i)]
            for j in candidates:
                if j != i:
                    vertices = self.surface.mesh.triangles[self.cells[j]]
                    if np.max(np.abs((vertices - plane.centre) @ plane.normal)) <= distance:
                        group.append(int(j))
            free[group] = False
            groups.append(group)
        return groups

    def axes(self, patch, degrees):
        plane = self.patches[patch]
        # Use the longest boundary edge projected onto the fitted reference plane.
        mesh = self.surface.mesh
        edges, counts = np.unique(mesh.faces_unique_edges[self.cells[patch]], return_counts=True)
        pairs = mesh.edges_unique[edges[counts == 1]]
        if not len(pairs):
            raise ValueError("基準面の境界辺を取得できません。")
        vectors = mesh.vertices[pairs[:, 1]] - mesh.vertices[pairs[:, 0]]
        z = plane.normal
        projected = vectors - (vectors @ z)[:, None] * z
        x = projected[np.argmax(np.linalg.norm(projected, axis=1))]
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        theta = np.deg2rad(degrees)
        x = np.cos(theta) * x + np.sin(theta) * y
        return np.column_stack((x, np.cross(z, x), z))


def base_candidates(planes, reference_normal, min_area, tolerance, include_oblique=False):
    candidates = []
    for i, plane in enumerate(planes):
        angle = np.rad2deg(np.arccos(np.clip(abs(plane.normal @ reference_normal), 0, 1)))
        if plane.area >= min_area and (include_oblique or min(angle, 90-angle) <= tolerance):
            candidates.append(i)
    return sorted(candidates, key=lambda i: -planes[i].area)
