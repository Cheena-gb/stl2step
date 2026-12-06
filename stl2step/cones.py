"""Fit right circular cones to connected mesh regions, in millimetres."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class ConeSettings:
    min_angle: float = 5.
    min_faces: int = 8
    tolerance: float = .02
    chord_factor: float = 1.

    def __post_init__(self):
        numbers = (self.min_angle, self.tolerance, self.chord_factor)
        if (any(type(v) not in (int, float) or not np.isfinite(v) for v in numbers)
                or type(self.min_faces) is not int or self.min_faces < 4 or
                not 0 < self.min_angle < 90 or not 0 < self.tolerance < np.inf or
                not 0 < self.chord_factor < np.inf):
            raise ValueError("円錐判定の設定値が無効です。")


@dataclass
class Cone:
    patches: tuple
    settings: ConeSettings
    centre: np.ndarray
    axis: np.ndarray           # points toward increasing radius
    height: float
    small_radius: float
    large_radius: float
    half_angle: float
    coverage: float
    inward: bool
    radial_max: float
    radial_rms: float

    @property
    def kind(self):
        return "円錐" if self.half_angle + 1e-8 >= self.settings.min_angle else "円筒近似"

    @property
    def mean_radius(self):
        return (self.small_radius + self.large_radius) / 2

    @property
    def apex(self):
        if self.kind != "円錐":
            return None
        return self.centre - self.axis * (self.height / 2 + self.small_radius /
                                          np.tan(np.deg2rad(self.half_angle)))


def fit_cone(index, patches, settings=ConeSettings()):
    patches = tuple(patches)
    remaining = set(patches)
    if not remaining or len(remaining) != len(patches):
        raise ValueError("円錐の側面を選択してください。")
    pending = [remaining.pop()]
    while pending:
        neighbours = index.neighbours[pending.pop()] & remaining
        remaining.difference_update(neighbours)
        pending.extend(neighbours)
    if remaining:
        raise ValueError("連結した側面を選択してください。")
    mesh = index.surface.mesh
    cells = np.concatenate([index.cells[i] for i in patches])
    if len(cells) < settings.min_faces:
        raise ValueError("選択領域の三角形数が判定下限未満です。")

    # Plane in Gauss space: all ideal lateral normals have the same axial component.
    normals = mesh.face_normals[cells]
    weights = mesh.area_faces[cells]
    centred = normals - np.average(normals, axis=0, weights=weights)
    eig, basis = np.linalg.eigh((centred.T * weights) @ centred)
    if eig[2] < 1e-12 * weights.sum() or eig[1] <= .001 * eig[2]:
        raise ValueError("軸の判定には周方向に広がった面が必要です。")
    axis = basis[:, 0].copy()
    ids, inverse = np.unique(mesh.faces[cells], return_inverse=True)
    vertices = mesh.vertices[ids]
    origin = vertices.mean(axis=0)
    local = (vertices - origin) @ basis
    z, u, v = local.T
    height = float(np.ptp(z))
    scale = float(np.max(np.ptp(local, axis=0)))
    if height < 1e-7 * max(scale, 1):
        raise ValueError("軸方向の高さが不足しています。")

    # r(z)^2 is quadratic. Project its nuisance terms out first: for two-ring
    # meshes 1,z,z² are dependent, but the transverse centre is still identifiable.
    axial = z / height
    terms = np.column_stack((np.ones(len(z)), axial, axial**2))
    design = np.column_stack((2*u, 2*v, u*u + v*v))
    residual = design - terms @ np.linalg.lstsq(terms, design, rcond=1e-6)[0]
    xy, _, rank, _ = np.linalg.lstsq(residual[:, :2], residual[:, 2], rcond=1e-8)
    if rank < 2:
        raise ValueError("断面の中心を一意に求められません。")
    radial = local[:, 1:]  # columns 1,2 span the plane perpendicular to the axis
    radii = np.linalg.norm(radial - xy, axis=1)
    slope, intercept = np.linalg.lstsq(np.column_stack((z, np.ones(len(z)))), radii, rcond=None)[0]
    predicted = intercept + slope * z
    error = np.abs(radii - predicted)
    if predicted.min() < -settings.tolerance or error.max() > settings.tolerance:
        raise ValueError("頂点が一定のテーパーを持つ側面に収まりません。")
    mid = origin + basis[:, 1:] @ xy + axis * ((z.min()+z.max()) / 2)
    if slope < 0:
        axis *= -1
    half = float(np.rad2deg(np.arctan(abs(slope))))
    offsets = radial - xy
    non_apex = radii > max(radii.max() * 1e-6, 1e-8)
    polar = np.arctan2(offsets[:, 1], offsets[:, 0])
    angles = np.sort(polar[non_apex])
    if len(angles) < 3:
        raise ValueError("円周上の頂点が不足しています。")
    coverage = float(360 - np.rad2deg(np.diff(np.r_[angles, angles[0]+2*np.pi]).max()))
    if coverage < 30:
        raise ValueError("観測された円弧が短すぎます。")

    centres = mesh.triangles_center[cells] - mid
    directions = centres - (centres @ axis)[:, None] * axis
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("側面以外の面が含まれています。")
    radial_dot = np.sum(normals * directions, axis=1) / lengths
    inward = np.average(radial_dot, weights=weights) < 0
    sign = -1 if inward else 1
    if np.min(radial_dot * sign) < np.cos(np.deg2rad(half)) * .9:
        raise ValueError("側面法線と半径方向が一致しません。")

    # A faceted cone has slightly shallower normals than the vertex cone.
    # Use each triangle's azimuthal chord to allow that discretisation bias.
    corners = inverse.reshape(-1, 3)
    other = np.roll(corners, 1, axis=1)
    delta = np.abs(np.angle(np.exp(1j * (polar[corners] - polar[other]))))
    delta[~(non_apex[corners] & non_apex[other])] = 0
    sagitta = radii[corners].max(axis=1) * (1 - np.cos(delta.max(axis=1)/2))
    axial_error = np.abs(sign * (normals @ axis) + np.sin(np.deg2rad(half)))
    if np.any(axial_error * radii[corners].max(axis=1) >
              settings.tolerance + settings.chord_factor * sagitta):
        raise ValueError("法線の小円からのずれが弦誤差の許容範囲を超えています。")
    return Cone(patches, settings, mid, axis, height, max(0., float(predicted.min())),
                float(predicted.max()), half, coverage, bool(inward),
                float(error.max()), float(np.sqrt(np.mean(error**2))))


def detect_cones(index, available, settings=ConeSettings(), frame=None):
    """Separate bands at sharp transitions, then fit without assuming a world axis."""
    mesh = index.surface.mesh
    active = np.isin(index.surface.patch_ids, available)
    a, b = mesh.face_adjacency.T
    dots = np.einsum("ij,ij->i", mesh.face_normals[a], mesh.face_normals[b])
    connected = active[a] & active[b]
    accepted = []
    seen = set()

    def search(mask):
        graph = coo_matrix((np.ones(mask.sum(), bool), (a[mask], b[mask])),
                           shape=(len(active), len(active)))
        _, labels = connected_components(graph, directed=False)
        cells = np.flatnonzero(active)
        order = cells[np.argsort(labels[cells], kind="stable")]
        for region in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
            if len(region) < settings.min_faces:
                continue
            group = tuple(map(int, np.unique(index.surface.patch_ids[region])))
            if len(group) < 3 or group in seen:
                continue
            seen.add(group)
            try:
                candidate = fit_cone(index, group, settings)
            except ValueError:
                continue
            # Suppress short arcs and thin latitudinal bands on roundovers.
            # A countersink normally terminates at a distinct shoulder or rim.
            if candidate.coverage < 60 or candidate.large_radius - candidate.small_radius <= settings.tolerance:
                continue
            in_region = np.zeros(len(active), bool)
            in_region[region] = True
            rim = in_region[a] ^ in_region[b]
            edges = mesh.vertices[mesh.face_adjacency_edges[rim]]
            z = (edges - candidate.centre) @ candidate.axis
            lengths = np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)
            sharp = dots[rim] < np.cos(np.deg2rad(min(12., .6*candidate.half_angle)))
            smooth_rim = False
            for end in (-.5*candidate.height, .5*candidate.height):
                same_end = np.max(abs(z-end), axis=1) < max(1e-5, candidate.height * .02)
                if same_end.any() and lengths[same_end & sharp].sum() < .6*lengths[same_end].sum():
                    smooth_rim = True
                    break
            if smooth_rim:
                continue
            accepted.append(candidate)
    for turn in (32, 16, 8, 48):
        search(connected & (dots >= np.cos(np.deg2rad(turn))))
    # When a cylinder meets a shallow taper, the dihedral angle alone may
    # leave them connected. Look for bands of constant normal inclination.
    axes = list(frame.T) if frame is not None else list(np.eye(3))
    for axis in index.normals[:16]:
        if all(abs(axis @ other) < .9999 for other in axes):
            axes.append(axis)
    for axis in axes:
        inclination = np.rad2deg(np.arcsin(np.clip(mesh.face_normals @ axis, -1, 1)))
        sloping = (np.abs(inclination) > .1) & (np.abs(inclination) < 88)
        search(connected & sloping[a] & sloping[b] & (dots >= .65)
               & (np.abs(inclination[a] - inclination[b]) < 1.))
    used = set()
    result = []
    for candidate in sorted(accepted, key=lambda c: (-c.coverage, c.radial_max)):
        if used.isdisjoint(candidate.patches):
            result.append(candidate)
            used.update(candidate.patches)
    return result
