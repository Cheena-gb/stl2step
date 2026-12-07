"""Design-unit evidence from independent distances between parallel support planes."""
from dataclasses import dataclass
import re

import numpy as np


GRIDS = ((1., .5, .1), (25.4/8, 25.4/16, 25.4/32))
MODES = ("auto", "mm", "inch")
DEFAULT_COLORS = ("#007cff", "#ff8a00")


@dataclass(frozen=True)
class Appearance:
    theme: str = "system"
    metric: str = DEFAULT_COLORS[0]
    imperial: str = DEFAULT_COLORS[1]
    wire: bool = False

    def __post_init__(self):
        if (self.theme not in ("system", "light", "carbon") or type(self.wire) is not bool
                or not all(isinstance(c, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", c)
                           for c in (self.metric, self.imperial))):
            raise ValueError("単位色またはテーマが無効です。")


@dataclass
class Dimension:
    key: str
    label: str
    length: float
    axis: np.ndarray
    low: float
    high: float
    probability: float


def grid_probability(length):
    # Use a fixed physical tolerance for both systems; a fine grid must not
    # win just because its nearest multiple is always closer.
    support = []
    for steps in GRIDS:
        score = 0.
        for weight, pitch in zip((1., .8, .6), steps):
            multiple = round(length/pitch)
            if multiple > 0:
                miss = abs(length - multiple*pitch)
                score = max(score, weight * max(0., 1. - miss/.025))
        support.append(score)
    if min(support) > .5:  # both systems explain the observation
        return .5
    return .5 + .5*(support[0] - support[1])


def dimensions(index, reference, planes, selection):
    """Use adjacent distinct levels on each axis; an outer span is not an extra vote."""
    chosen = [(i, 0.) for i in range(len(planes))] if selection is None else selection[1]
    sign = 1 if index.surface.mesh.volume >= 0 else -1
    supports = []
    if reference is not None:
        supports.append((index.patches[reference], 0., "基準面"))
    for i, offset in chosen:
        if reference not in planes[i].patches:
            supports.append((planes[i], offset, f"平面 {i+1}"))
    families = []
    cosine = np.cos(np.deg2rad(.1))
    for plane, offset, label in sorted(supports, key=lambda entry: -entry[0].area):
        normal = plane.normal
        # Original triangle anchors survive changes to list sorting and display filters.
        anchor = min(int(index.cells[p][0]) for p in plane.patches)
        for axis, levels in families:
            if abs(axis @ normal) >= cosine:
                break
        else:
            axis = normal
            levels = []
            families.append((axis, levels))
        level = float((plane.centre + sign * offset * normal) @ axis)
        levels.append((level, anchor, label))
    result = []
    epsilon = max(index.surface.mesh.scale * 1e-6, 1e-6)
    for axis, levels in families:
        levels.sort()
        last = levels[0]
        for level in levels[1:]:
            length = level[0] - last[0]
            if length <= epsilon:
                continue
            a, b = sorted((last[1], level[1]))
            result.append(Dimension(f"{a}/{b}", f"{last[2]} ↔ {level[2]}", length, axis,
                                    last[0], level[0], grid_probability(length)))
            last = level
    return result


def global_probability(dims):
    # Repeated pitches should not dominate a part simply because a pattern repeats.
    scores = {}
    for d in dims:
        scores.setdefault(round(d.length, 3), []).append(d.probability)
    return float(np.mean([np.mean(s) for s in scores.values()])) if scores else .5


def inferred(p):
    return "mm" if p >= .65 else "inch" if p <= .35 else "auto"


def validate_rules(value, triangle_count):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("設計単位の指定が無効です。")
    mode, overrides = value
    if mode not in MODES or not isinstance(overrides, (list, tuple)):
        raise ValueError("設計単位の指定が無効です。")
    result = {}
    for key, unit in overrides:
        if (not isinstance(key, str) or not re.fullmatch(r"\d+/\d+", key)
                or unit not in MODES[1:] or key in result):
            raise ValueError("寸法単位の上書きが無効です。")
        a, b = map(int, key.split("/"))
        if not 0 <= a < b < triangle_count or key != f"{a}/{b}":
            raise ValueError("寸法の参照が無効です。")
        result[key] = unit
    return mode, tuple(sorted(result.items()))


def displayed_probability(d, mode, overrides):
    choice = overrides.get(d.key, mode)
    return {"mm": 1., "inch": 0.}.get(choice, d.probability)


def colors(probabilities, endpoints):
    """Mix orange to blue and fade saturation to zero at the midpoint."""
    p = np.asarray(probabilities, dtype=float).reshape(-1, 1)
    blue, orange = [np.array(list(bytes.fromhex(c[1:])), float)
                    for c in endpoints]
    mixed = p*blue + (1-p)*orange
    value = mixed.max(axis=1, keepdims=True)
    return np.rint(value + abs(2*p-1)*(mixed-value)).astype(np.uint8)


def wire_scores(vertices, edges, dims, rules, tolerance):
    """Associate spans with parallel edges terminating on both planes; leave others neutral."""
    p = np.full(len(edges), .5)
    if not dims:
        return p
    mode, pairs = rules
    overrides = dict(pairs)
    ends = vertices[edges]
    lengths = np.linalg.norm(ends[:, 1]-ends[:, 0], axis=1)
    for d in dims:
        relevant = np.flatnonzero(np.abs(lengths-d.length) <= tolerance)
        if len(relevant):
            coords = ends[relevant] @ d.axis
            displacement = ends[relevant, 1] - ends[relevant, 0]
            transverse = np.linalg.norm(np.cross(displacement, d.axis), axis=1)
            hit = ((transverse <= tolerance) & (abs(coords.min(axis=1)-d.low) <= tolerance)
                   & (abs(coords.max(axis=1)-d.high) <= tolerance))
            p[relevant[hit]] = displayed_probability(d, mode, overrides)
    return p
