"""Compare source STL vertices to the trimmed boundary faces of a reconstructed solid."""
from dataclasses import dataclass

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.gp import gp_Pnt


def boundary_distances(vertices, shape, progress=None):
    # A solid distance query returns zero for an interior point. Measure against
    # the union of its bounded faces so holes, trims, and inside vertices count.
    faces, bounds = [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = explorer.Current()
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(face, box, False, True)
        faces.append(face)
        bounds.append(box.Get())
        explorer.Next()
    if not faces:
        raise ValueError("検査対象に面がありません。")
    low, high = np.split(np.asarray(bounds), 2, axis=1)
    query = BRepExtrema_DistShapeShape()

    def distance_to(face):
        query.LoadS2(face)
        if not query.Perform() or not query.IsDone():
            raise ValueError("頂点と境界面の距離を測定できません。")
        return query.Value()

    distances = np.empty(len(vertices))
    for i, coords in enumerate(vertices):
        if progress and i % 32 == 0:
            progress(i)
        query.LoadS1(BRepBuilderAPI_MakeVertex(gp_Pnt(*coords)).Vertex())
        # A face cannot be closer than its enclosing box. An exact distance
        # to the first face bounds the set of other trimmed faces to evaluate.
        gap = np.maximum(0., np.maximum(low-coords, coords-high))
        lower_sq = np.einsum("ij,ij->i", gap, gap)
        first = lower_sq.argmin()
        best = distance_to(faces[first])
        for candidate in np.flatnonzero(lower_sq < best**2):
            if candidate != first and lower_sq[candidate] < best**2:
                best = min(best, distance_to(faces[candidate]))
        distances[i] = best
    if progress:
        progress(len(vertices))
    return distances


@dataclass
class Region:
    label: str
    vertices: np.ndarray
    allowance: float


def curve_chord(mesh, cells, feature, kind):
    """Maximum sagitta of observed triangle edges, using transverse arcs for cones/cylinders."""
    edges = mesh.edges_unique[np.unique(mesh.faces_unique_edges[cells])]
    vectors = mesh.vertices[edges] - feature.centre
    if kind != "spheres":
        vectors = vectors - (vectors @ feature.axis)[..., None] * feature.axis
    radii = np.linalg.norm(vectors, axis=2)
    valid = radii.min(axis=1) > max(1e-8, float(radii.max()) * 1e-6)
    if not valid.any():
        return 0.
    a, b = np.moveaxis(vectors[valid] / radii[valid, :, None], 1, 0)
    cos_angle = np.clip((a*b).sum(axis=1), -1, 1)
    half_cosine = np.sqrt((1+cos_angle)/2)
    if kind == "cones":
        radius = radii[valid].max(axis=1)
    else:
        radius = feature.radius
    return float(np.max(radius * (1-half_cosine)))


def regions_for(project):
    index = project.graph.get("plane_index")
    mesh = project.surface.mesh
    precision = max(float(np.max(np.abs(mesh.vertices))) * float(np.finfo(np.float32).eps), 1e-9)
    regions = []
    allowances = []
    for kind, title in (("cylinders", "円筒"), ("cones", "円錐"), ("spheres", "球面")):
        for i, feature in enumerate(project.graph.get(kind)):
            cells = np.concatenate([index.cells[p] for p in feature.patches])
            chord = curve_chord(mesh, cells, feature, kind)
            allowance = max(precision, chord)
            if chord > 0:
                allowances.append(allowance)
            regions.append(Region(f"{title} {i+1}", np.unique(mesh.faces[cells]), allowance))
    plane_ids = {p for plane in project.graph.get("planes") for p in plane.patches}
    if project.reference is not None:
        plane_ids.add(project.reference)
    if plane_ids:
        cells = np.concatenate([index.cells[p] for p in plane_ids])
        regions.append(Region("確定平面（全体）", np.unique(mesh.faces[cells]), precision))
    if allowances:
        return regions, max(allowances), "認識した曲面の最大弦誤差（座標精度を下限とする）"
    return regions, max(mesh.scale*1e-5, precision), "曲面の推定なし・対角長×10⁻⁵（座標精度を下限とする）"


def validate_tolerance(value):
    if value is not None and (type(value) not in (float, int) or not np.isfinite(value) or value < 0):
        raise ValueError("検査の許容誤差には0以上の有限なmm値を指定してください。")
    return value


def matched_count(distances, tolerance):
    if validate_tolerance(tolerance) is None:
        raise ValueError("一致率の計算には許容誤差が必要です。")
    return int(np.count_nonzero(distances <= tolerance))


def region_stats(distances, region):
    local = distances[region.vertices]
    excess = np.maximum(0., local-region.allowance)
    return float(excess.mean()), float(np.sqrt(np.mean(local**2))), float(local.max())


def deviation_histogram(distances, tolerance, bins=20):
    """Compute histogram bins and match summary from the same vertex distances."""
    if validate_tolerance(tolerance) is None:
        raise ValueError("ヒストグラムの計算には許容誤差が必要です。")
    values = np.asarray(distances, dtype=float)
    if not len(values):
        raise ValueError("偏差データが空です。")
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        high = low + max(float(tolerance), 1e-6)
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    matched = matched_count(values, tolerance)
    total = len(values)
    return counts, edges, matched, total, 100.0 * matched / total
