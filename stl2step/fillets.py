"""Detect and reconstruct G1 fillets and chamfers on solid edges."""
from dataclasses import dataclass, replace

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.ChFi3d import ChFi3d_Rational
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS

from .features import apply_operations
from .inspection import boundary_distances, matched_count
from .units import GRIDS, dimensions as measure_dimensions


@dataclass(frozen=True)
class EdgeInfo:
    index: int
    edge: object
    face1: object
    face2: object
    start: np.ndarray
    end: np.ndarray
    direction: np.ndarray
    length: float
    normal1: np.ndarray
    normal2: np.ndarray
    tangent1: np.ndarray
    tangent2: np.ndarray
    convex: bool


@dataclass
class EdgeCandidate:
    edge_index: int
    kind: str                  # "fillet", "chamfer", "unknown", "g2"
    patches: tuple
    applied_kind: str          # "g1_fillet" or "chamfer"
    radius: float | None = None
    width: float | None = None
    distance1: float | None = None
    distance2: float | None = None
    error_rms: float = 0.0
    error_max: float = 0.0
    fallback_reason: str | None = None


@dataclass
class EdgeResult:
    edge_index: int
    requested_kind: str
    applied_kind: str
    success: bool
    error: str | None = None
    fallback_reason: str | None = None


@dataclass
class EdgeBuildResult:
    shape: object
    results: list

    @property
    def succeeded(self):
        return [r for r in self.results if r.success]

    @property
    def failed(self):
        return [r for r in self.results if not r.success]


def _face_normal(face):
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() != GeomAbs_Plane:
        return None
    normal = np.array(surface.Plane().Axis().Direction().Coord(), dtype=float)
    if face.Orientation() == TopAbs_REVERSED:
        normal = -normal
    return normal


def _face_centre(face):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return np.array(props.CentreOfMass().Coord(), dtype=float)


def _inward_tangent(direction, normal, midpoint, face_centre):
    tangent = np.cross(direction, normal)
    norm = np.linalg.norm(tangent)
    if norm <= 1e-12:
        return None
    tangent /= norm
    if tangent @ (face_centre - midpoint) < 0:
        tangent = -tangent
    return tangent


def shape_edges(shape):
    """Extract unique straight edges between planar faces with outward normals."""
    links = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, links)
    edges = []
    for idx in range(1, links.Extent() + 1):
        edge = TopoDS.Edge_s(links.FindKey(idx))
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() != GeomAbs_Line:
            continue
        start = np.array(curve.Value(curve.FirstParameter()).Coord(), dtype=float)
        end = np.array(curve.Value(curve.LastParameter()).Coord(), dtype=float)
        vec = end - start
        length = float(np.linalg.norm(vec))
        if length <= 1e-7:
            continue
        direction = vec / length
        faces = links.FindFromIndex(idx)
        if faces.Extent() != 2:
            continue
        face1, face2 = (TopoDS.Face_s(f) for f in faces)
        n1, n2 = _face_normal(face1), _face_normal(face2)
        if n1 is None or n2 is None or n1 @ n2 > np.cos(np.deg2rad(1.0)):
            continue
        mid = (start + end) / 2
        t1 = _inward_tangent(direction, n1, mid, _face_centre(face1))
        t2 = _inward_tangent(direction, n2, mid, _face_centre(face2))
        if t1 is None or t2 is None:
            continue
        edges.append(EdgeInfo(
            index=len(edges), edge=edge, face1=face1, face2=face2,
            start=start, end=end, direction=direction, length=length,
            normal1=n1, normal2=n2, tangent1=t1, tangent2=t2,
            convex=bool(n1 @ t2 < 0),
        ))
    return edges


def _perpendicular_basis(axis):
    trial = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, trial)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return u, v


def _fit_circle_along(vertices, axis):
    u_axis, v_axis = _perpendicular_basis(axis)
    origin = vertices.mean(axis=0)
    uv = (vertices - origin) @ np.column_stack((u_axis, v_axis))
    rhs = (uv * uv).sum(axis=1)
    sol, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * uv, np.ones(len(uv)))), rhs, rcond=None)
    if rank < 3:
        return None, None, None
    radii = np.linalg.norm(uv - sol[:2], axis=1)
    radius = float(radii.mean())
    if not np.isfinite(radius) or radius <= 1e-7:
        return None, None, None
    err = np.abs(radii - radius)
    return radius, float(np.sqrt(np.mean(err ** 2))), float(err.max())


def _connected_groups(index, patch_ids):
    remaining = set(patch_ids)
    groups = []
    while remaining:
        seed = remaining.pop()
        group = [seed]
        pending = [seed]
        while pending:
            adj = index.neighbours[pending.pop()] & remaining
            remaining.difference_update(adj)
            group.extend(adj)
            pending.extend(adj)
        groups.append(tuple(sorted(group)))
    return groups


def _classify_strip(index, info, patches, chamfer_angle_tol, fillet_tol):
    plane = index.fit(patches)
    mesh = index.surface.mesh
    cells = np.concatenate([index.cells[p] for p in patches])
    vertices = mesh.vertices[np.unique(mesh.faces[cells])]
    if plane.angle_error <= chamfer_angle_tol:
        d1_denom = float(info.tangent1 @ plane.normal)
        d2_denom = float(info.tangent2 @ plane.normal)
        if abs(d1_denom) > 1e-6 and abs(d2_denom) > 1e-6:
            d1 = float(((plane.centre - info.start) @ plane.normal) / d1_denom)
            d2 = float(((plane.centre - info.start) @ plane.normal) / d2_denom)
            if d1 > 0 and d2 > 0:
                width = float(np.linalg.norm(d1 * info.tangent1 - d2 * info.tangent2))
                rms = float(np.sqrt(np.mean(((vertices - plane.centre) @ plane.normal) ** 2)))
                return EdgeCandidate(
                    edge_index=info.index, kind="chamfer", patches=patches,
                    applied_kind="chamfer", width=width, distance1=d1, distance2=d2,
                    error_rms=rms, error_max=plane.distance_error,
                )
    radius, err_rms, err_max = _fit_circle_along(vertices, info.direction)
    if radius is not None and err_max <= max(fillet_tol, radius * 0.02):
        return EdgeCandidate(
            edge_index=info.index, kind="fillet", patches=patches,
            applied_kind="g1_fillet", radius=radius, error_rms=err_rms, error_max=err_max,
        )
    if radius is None:
        proj = (plane.centre - info.start) @ info.direction
        radius = float(np.linalg.norm(plane.centre - (info.start + proj * info.direction)))
    return EdgeCandidate(
        edge_index=info.index, kind="unknown", patches=patches,
        applied_kind="g1_fillet", radius=radius,
        error_rms=0.0 if err_rms is None else err_rms,
        error_max=plane.distance_error if err_max is None else err_max,
        fallback_reason="種類不明のためG1を試行",
    )


def detect_edge_candidates(index, shape, available=None, chamfer_angle_tol=1.5, fillet_tol=0.02):
    """Match unconsumed STL strips to solid edges and distinguish fillets from chamfers."""
    edges = [e for e in shape_edges(shape) if e.convex]
    if not edges:
        return []
    if available is None:
        available = range(len(index.cells))
    assigned = {e.index: [] for e in edges}
    sin_axis = np.sin(np.deg2rad(5.0))
    cos_face = np.cos(np.deg2rad(1.0))
    sin_face = -np.sin(np.deg2rad(1.0))
    for p in available:
        patch = index.patches[p]
        best_edge, best_dist = None, np.inf
        for e in edges:
            if abs(patch.normal @ e.direction) > sin_axis:
                continue
            dot1, dot2 = patch.normal @ e.normal1, patch.normal @ e.normal2
            if dot1 < sin_face or dot2 < sin_face or max(dot1, dot2) >= cos_face:
                continue
            s = (patch.centre - e.start) @ e.direction
            if not -0.05 * e.length <= s <= 1.05 * e.length:
                continue
            dist = float(np.linalg.norm(patch.centre - (e.start + s * e.direction)))
            if dist < best_dist:
                best_dist = dist
                best_edge = e
        if best_edge is not None:
            assigned[best_edge.index].append(int(p))
    candidates = []
    for e in edges:
        ids = assigned[e.index]
        if not ids:
            continue
        groups = _connected_groups(index, ids)
        main_group = max(groups, key=lambda g: sum(index.patches[p].area for p in g))
        candidates.append(_classify_strip(index, e, main_group, chamfer_angle_tol, fillet_tol))
    return candidates


def _find_matching_edge(shape, target: EdgeInfo):
    best_edge, best_face1, best_gap = None, None, np.inf
    for current in shape_edges(shape):
        if abs(current.direction @ target.direction) < 0.999:
            continue
        mid = (current.start + current.end) / 2
        s = (mid - target.start) @ target.direction
        if not -1e-4 <= s <= target.length + 1e-4:
            continue
        gap = float(np.linalg.norm(mid - (target.start + s * target.direction)))
        if gap < 1e-3 and gap < best_gap:
            best_gap = gap
            best_edge = current.edge
            if abs(current.normal1 @ target.normal1) > 0.999:
                best_face1 = current.face1
            elif abs(current.normal2 @ target.normal1) > 0.999:
                best_face1 = current.face2
            else:
                best_face1 = current.face1
    return best_edge, best_face1


def _extract_valid_solid(result):
    if result.IsNull():
        return None
    parts = TopExp_Explorer(result, TopAbs_SOLID)
    if not parts.More():
        return None
    solid = TopoDS.Solid_s(parts.Current())
    parts.Next()
    if parts.More() or not BRepCheck_Analyzer(solid).IsValid():
        return None
    return solid


def apply_edge_details(shape, candidates, reference_shape=None):
    """Apply G1 fillets and chamfers per edge, recording successes and failures."""
    reference = shape if reference_shape is None else reference_shape
    base_edges = {e.index: e for e in shape_edges(reference)}
    current = shape
    results = []
    for item in candidates:
        requested = item.kind
        fallback = item.fallback_reason
        if requested == "g2":
            applied = "g1_fillet"
            fallback = fallback or "G2不適用時はG1を試行"
        elif requested == "unknown":
            applied = "g1_fillet"
            fallback = fallback or "種類不明のためG1を試行"
        elif requested == "fillet":
            applied = "g1_fillet"
        elif requested == "chamfer":
            applied = "chamfer"
        else:
            results.append(EdgeResult(
                edge_index=item.edge_index, requested_kind=requested, applied_kind=requested,
                success=False, error=f"未対応の細部種別です: {requested}", fallback_reason=fallback,
            ))
            continue

        target = base_edges.get(item.edge_index)
        if target is None:
            results.append(EdgeResult(
                edge_index=item.edge_index, requested_kind=requested, applied_kind=applied,
                success=False, error="対象辺が見つかりません。", fallback_reason=fallback,
            ))
            continue
        edge, face1 = _find_matching_edge(current, target)
        if edge is None:
            results.append(EdgeResult(
                edge_index=item.edge_index, requested_kind=requested, applied_kind=applied,
                success=False, error="現在の形状に対象辺が存在しません。", fallback_reason=fallback,
            ))
            continue

        try:
            if applied == "chamfer":
                d1, d2 = item.distance1, item.distance2
                if d1 is None and d2 is None and item.width is not None:
                    cos_half = np.cos(np.arccos(np.clip(target.normal1 @ target.normal2, -1, 1)) / 2)
                    d1 = d2 = item.width / (2 * cos_half)
                if d1 is None or d1 <= 0 or (d2 is not None and d2 <= 0):
                    raise ValueError("面取り寸法が正の値ではありません。")
                builder = BRepFilletAPI_MakeChamfer(current)
                if d2 is None or abs(d1 - d2) <= max(1e-3, 0.02 * max(d1, d2)):
                    dist = d1 if d2 is None else (d1 + d2) / 2
                    builder.Add(float(dist), edge)
                else:
                    builder.Add(float(d1), float(d2), edge, face1)
            else:
                if item.radius is None or item.radius <= 0:
                    raise ValueError("フィレット半径が正の値ではありません。")
                builder = BRepFilletAPI_MakeFillet(current, ChFi3d_Rational)
                builder.Add(float(item.radius), edge)
            builder.Build()
            if not builder.IsDone():
                raise ValueError("OCCTの辺加工に失敗しました。")
            solid = _extract_valid_solid(builder.Shape())
            if solid is None:
                raise ValueError("加工後の形状が単一の有効なソリッドではありません。")
            current = solid
            results.append(EdgeResult(
                edge_index=item.edge_index, requested_kind=requested, applied_kind=applied,
                success=True, fallback_reason=fallback,
            ))
        except Exception as exc:
            results.append(EdgeResult(
                edge_index=item.edge_index, requested_kind=requested, applied_kind=applied,
                success=False, error=str(exc), fallback_reason=fallback,
            ))
    return EdgeBuildResult(shape=current, results=results)


@dataclass(frozen=True)
class GridEvaluation:
    value: float
    pitch: float
    rms: float
    max_distance: float
    success: bool
    error: str | None = None


@dataclass
class GridSelection:
    selected_value: float
    selected_pitch: float
    selected_rms: float
    evaluations: list


def grid_steps_for(unit="mm", steps=None):
    """Return validated grid pitches (mm), defaulting to 1/0.5/0.1 mm or 1/8..1/32 inch."""
    if steps is not None:
        cleaned = tuple(float(s) for s in steps)
        if not cleaned or any(not np.isfinite(s) or s <= 0 for s in cleaned):
            raise ValueError("格子の刻み幅には正の有限値を指定してください。")
        return tuple(sorted(cleaned, reverse=True))
    if unit == "mm":
        return GRIDS[0]
    if unit == "inch":
        return GRIDS[1]
    raise ValueError("設計単位系は mm または inch を指定してください。")


def grid_candidates_for(estimate, unit="mm", steps=None):
    """Generate unique positive grid multiples near estimate, keeping the coarsest pitch."""
    if not np.isfinite(estimate) or estimate <= 0:
        raise ValueError("推定寸法は正の有限値である必要があります。")
    pitches = grid_steps_for(unit, steps)
    by_value = {}
    for pitch in pitches:
        base_k = max(1, int(round(estimate / pitch)))
        for k in (base_k - 1, base_k, base_k + 1):
            if k < 1:
                continue
            value = k * pitch
            key = round(value, 9)
            if key not in by_value or pitch > by_value[key][1]:
                by_value[key] = (value, pitch)
    return sorted(by_value.values(), key=lambda pair: (-pair[1], abs(pair[0] - estimate)))


def _candidate_with_dimension(candidate: EdgeCandidate, value: float) -> EdgeCandidate:
    if candidate.applied_kind == "chamfer":
        return replace(candidate, distance1=value, distance2=value, width=None)
    return replace(candidate, radius=value)


def snap_edge_candidate(index, shape, candidate: EdgeCandidate, unit="mm", steps=None,
                        tie_tolerance=1e-3):
    """Evaluate grid candidates by local STL vertex RMS and prefer coarser grids on ties."""
    if not candidate.patches:
        raise ValueError("局所RMSを評価するには対象の面片が必要です。")
    mesh = index.surface.mesh
    cells = np.concatenate([index.cells[p] for p in candidate.patches])
    vertices = mesh.vertices[np.unique(mesh.faces[cells])]
    sample_points = np.vstack((vertices, mesh.triangles_center[cells]))
    if candidate.applied_kind == "chamfer":
        estimate = (candidate.distance1 if candidate.distance1 is not None
                    else candidate.width / np.sqrt(2))
    else:
        estimate = candidate.radius
    trials = grid_candidates_for(estimate, unit=unit, steps=steps)
    evaluations = []
    for value, pitch in trials:
        trial_cand = _candidate_with_dimension(candidate, value)
        built = apply_edge_details(shape, [trial_cand])
        res = built.results[0]
        if not res.success:
            evaluations.append(GridEvaluation(value, pitch, np.inf, np.inf, False, res.error))
            continue
        dists = boundary_distances(sample_points, built.shape)
        rms = float(np.sqrt(np.mean(dists ** 2)))
        evaluations.append(GridEvaluation(value, pitch, rms, float(dists.max()), True))

    valid = [ev for ev in evaluations if ev.success]
    if not valid:
        raise ValueError("格子候補から有効な辺形状を生成できません。")
    best_rms = min(ev.rms for ev in valid)
    comparable = [ev for ev in valid if ev.rms <= best_rms + tie_tolerance]
    winner = min(comparable, key=lambda ev: (-ev.pitch, ev.rms))
    snapped = _candidate_with_dimension(candidate, winner.value)
    if snapped.applied_kind == "chamfer":
        edge = next(e for e in shape_edges(shape) if e.index == candidate.edge_index)
        cos_half = np.cos(np.arccos(np.clip(edge.normal1 @ edge.normal2, -1, 1)) / 2)
        snapped = replace(snapped, width=float(2 * winner.value * cos_half))
    return snapped, GridSelection(winner.value, winner.pitch, winner.rms, evaluations)


@dataclass(frozen=True)
class OrderTrial:
    scope: str                 # "model" or f"feature:{i}"
    order: str                 # "before" / "after" / "fillets_first" / "machining_first"
    matched: int
    total: int
    rms: float
    success: bool
    error: str | None = None


@dataclass
class OrderComparison:
    mode: str
    shape: object
    placements: tuple          # "before" or "after" machining per edge candidate
    trials: list
    matched: int
    total: int
    rms: float


def _evaluate_sequence(base_solid, cylinders, cones, spheres, operations,
                       before_edges, after_edges, vertices, tolerance):
    solid = base_solid
    if before_edges:
        built = apply_edge_details(solid, before_edges)
        if built.failed:
            raise ValueError(built.failed[0].error or "前段の辺加工に失敗しました。")
        solid = built.shape
    if operations:
        solid = apply_operations(solid, cylinders, cones, spheres, operations)
    if after_edges:
        built = apply_edge_details(solid, after_edges, base_solid)
        if built.failed:
            raise ValueError(built.failed[0].error or "後段の辺加工に失敗しました。")
        solid = built.shape
    dists = boundary_distances(vertices, solid)
    return solid, matched_count(dists, tolerance), float(np.sqrt(np.mean(dists ** 2)))


def _run_trial(scope, order, base_solid, cylinders, cones, spheres, operations,
               before_edges, after_edges, vertices, tolerance):
    try:
        solid, matched, rms = _evaluate_sequence(
            base_solid, cylinders, cones, spheres, operations,
            before_edges, after_edges, vertices, tolerance,
        )
        return solid, OrderTrial(scope, order, matched, len(vertices), rms, True)
    except ValueError as exc:
        return None, OrderTrial(scope, order, -1, len(vertices), np.inf, False, str(exc))


def select_operation_order(base_solid, cylinders, cones, spheres, operations,
                           edge_candidates, vertices, tolerance, mode="feature"):
    """Compare machining-vs-edge-detail orders by vertex match rate and RMS."""
    if mode not in ("feature", "model"):
        raise ValueError("順序比較モードは feature または model を指定してください。")
    if not edge_candidates:
        solid, matched, rms = _evaluate_sequence(
            base_solid, cylinders, cones, spheres, operations, (), (), vertices, tolerance,
        )
        return OrderComparison(mode, solid, (), [], matched, len(vertices), rms)

    trials = []
    if mode == "model":
        options = [
            ("fillets_first", "before", edge_candidates, ()),
            ("machining_first", "after", (), edge_candidates),
        ]
        evaluated = []
        for label, placement, before_e, after_e in options:
            solid, trial = _run_trial(
                "model", label, base_solid, cylinders, cones, spheres, operations,
                before_e, after_e, vertices, tolerance,
            )
            trials.append(trial)
            if trial.success:
                evaluated.append((solid, placement, trial))
        if not evaluated:
            raise ValueError("前後どちらの加工順序でも有効なソリッドを生成できません。")
        best_solid, best_place, best_trial = max(
            evaluated, key=lambda item: (item[2].matched, -item[2].rms),
        )
        return OrderComparison(
            mode, best_solid, (best_place,) * len(edge_candidates),
            trials, best_trial.matched, best_trial.total, best_trial.rms,
        )

    placements = ["after"] * len(edge_candidates)
    best_solid = None
    best_trial = None
    for i in range(len(edge_candidates)):
        candidates_for_i = []
        for order in ("before", "after"):
            trial_places = list(placements)
            trial_places[i] = order
            before_e = [c for c, p in zip(edge_candidates, trial_places) if p == "before"]
            after_e = [c for c, p in zip(edge_candidates, trial_places) if p == "after"]
            solid, trial = _run_trial(
                f"feature:{i}", order, base_solid, cylinders, cones, spheres, operations,
                before_e, after_e, vertices, tolerance,
            )
            trials.append(trial)
            if trial.success:
                candidates_for_i.append((solid, order, trial))
        if not candidates_for_i:
            raise ValueError(f"辺細部 {i} は前後どちらの順序でも有効なソリッドを生成できません。")
        best_solid, best_order, best_trial = max(
            candidates_for_i, key=lambda item: (item[2].matched, -item[2].rms),
        )
        placements[i] = best_order
    return OrderComparison(
        mode, best_solid, tuple(placements), trials,
        best_trial.matched, best_trial.total, best_trial.rms,
    )


def round_to_design_grid(value, unit="mm", steps=None, pitch=None):
    """Round a positive dimension to the selected unit system's finest (or given) grid."""
    if not np.isfinite(value) or value <= 0:
        raise ValueError("丸め対象の寸法には正の有限値を指定してください。")
    if pitch is None:
        step = grid_steps_for(unit, steps)[-1]
    else:
        if not np.isfinite(pitch) or pitch <= 0:
            raise ValueError("丸め刻み幅には正の有限値を指定してください。")
        step = float(pitch)
    return float(max(1, int(round(value / step))) * step)


def adjust_edge_detail(candidate: EdgeCandidate, kind=None, radius=None,
                       distance1=None, distance2=None, width=None,
                       unit="mm", steps=None, round_to_grid=False):
    """Manually adjust G1 fillet / chamfer kind and dimensions, optionally rounding to grid."""
    if kind is None:
        new_kind = candidate.kind
    elif kind in ("fillet", "g1_fillet"):
        new_kind = "fillet"
    elif kind == "chamfer":
        new_kind = "chamfer"
    else:
        raise ValueError("手動調整では G1フィレット (fillet) または面取り (chamfer) を指定してください。")

    if new_kind == "chamfer":
        d1 = distance1 if distance1 is not None else candidate.distance1
        d2 = distance2 if distance2 is not None else candidate.distance2
        w = width if width is not None else candidate.width
        if d1 is None and w is not None:
            d1 = d2 = w / np.sqrt(2)
        if d1 is None or d1 <= 0:
            raise ValueError("面取り寸法は正の値である必要があります。")
        if d2 is None:
            d2 = d1
        if d2 <= 0:
            raise ValueError("面取り寸法は正の値である必要があります。")
        if round_to_grid:
            d1 = round_to_design_grid(d1, unit=unit, steps=steps)
            d2 = round_to_design_grid(d2, unit=unit, steps=steps)
        return replace(
            candidate, kind="chamfer", applied_kind="chamfer",
            radius=None, distance1=float(d1), distance2=float(d2),
            width=float(width) if width is not None and not round_to_grid else float((d1 + d2) / np.sqrt(2)),
            fallback_reason=None,
        )

    r = radius if radius is not None else candidate.radius
    if r is None or r <= 0:
        raise ValueError("フィレット半径は正の値である必要があります。")
    if round_to_grid:
        r = round_to_design_grid(r, unit=unit, steps=steps)
    return replace(
        candidate, kind="fillet", applied_kind="g1_fillet",
        radius=float(r), distance1=None, distance2=None, width=None,
        fallback_reason=None,
    )


def round_base_offsets(index, reference, planes, selection, unit_rules=("auto", ()), steps=None):
    """Round outer parallel-plane dimensions to the selected design unit grid."""
    if selection is None:
        raise ValueError("基礎平面の選択が必要です。")
    percentage, entries = selection
    offsets = {int(i): float(off) for i, off in entries}
    dims = measure_dimensions(index, reference, planes, selection)
    mode, overrides_list = unit_rules
    overrides = dict(overrides_list)
    sign = 1 if index.surface.mesh.volume >= 0 else -1

    # Map triangle anchor -> plane index in selection.
    anchor_to_plane = {}
    for i, _ in entries:
        for p in planes[i].patches:
            anchor_to_plane[int(index.cells[p][0])] = int(i)

    for d in dims:
        eff_unit = overrides.get(d.key)
        if eff_unit is None:
            eff_unit = mode if mode in ("mm", "inch") else ("mm" if d.probability >= 0.5 else "inch")
        target_length = round_to_design_grid(d.length, unit=eff_unit, steps=steps)
        delta = target_length - d.length
        if abs(delta) <= 1e-12:
            continue
        a, b = map(int, d.key.split("/"))
        # Move the non-reference plane (prefer higher anchor if both movable).
        for anchor in (b, a):
            if anchor in anchor_to_plane:
                p_idx = anchor_to_plane[anchor]
                plane = planes[p_idx]
                direction = 1.0 if (plane.normal @ d.axis) * sign >= 0 else -1.0
                # Check whether this plane is at d.high or d.low.
                pos = float((plane.centre + sign * offsets[p_idx] * plane.normal) @ d.axis)
                if abs(pos - d.high) < abs(pos - d.low):
                    offsets[p_idx] += direction * delta
                else:
                    offsets[p_idx] -= direction * delta
                break
    return [percentage, [[i, offsets[i]] for i, _ in entries]]
