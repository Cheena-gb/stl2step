"""Versioned JSON projects referencing the original STL by path and digest."""
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from .base import reconstruct_base
from .box import reconstruct_box
from .cones import ConeSettings, fit_cone
from .cylinders import fit_cylinder
from .faceted import build_solid
from .features import apply_operations, construct
from .fillets import EdgeBuildResult, EdgeCandidate, apply_edge_details
from .spheres import fit_sphere
from .graph import ModelGraph
from .inspection import validate_tolerance
from .mesh import read_surface
from .units import Appearance, dimensions, validate_rules
from .planes import PlaneIndex, base_candidates


FILTERS = ("percent", "coverage", "area")


def _patch(surface, triangle):
    return None if triangle is None else int(surface.patch_ids[triangle])


# Trial defaults for Q1. Distances and areas use mm and mm².
DEFAULT_SETTINGS = (0.1, 0.01, 10.0, 1.0, False)
V1_NODES = {"surface": [], "reference_triangle": [],
            "reference_patch": ["surface", "reference_triangle"], "box": ["surface", "reference_patch"]}


def _planes(index, groups):
    return [index.fit(group) if len(group) > 1 else index.patches[group[0]] for group in groups]


class Project:
    def __init__(self, path, unit, expected_digest=None):
        self.source = Path(path).resolve()
        data = self.source.read_bytes()
        self.digest = hashlib.sha256(data).hexdigest()
        if expected_digest is not None and expected_digest != self.digest:
            raise ValueError("参照STLのSHA-256が保存時と一致しません。")
        if unit not in ("mm", "inch"):
            raise ValueError("入力単位が無効です。")
        self.unit = unit
        self.graph = ModelGraph()
        self.graph.source("surface", read_surface(io.BytesIO(data), unit))
        self.graph.source("reference_triangle", None)
        self.graph.derived("reference_patch", ("surface", "reference_triangle"), _patch)
        surface = self.surface
        box_cache = lru_cache(maxsize=3)(lambda patch: reconstruct_box(surface, patch))
        self.graph.derived("box", ("surface", "reference_patch"), lambda _, patch: box_cache(patch))
        self.graph.source("rotation", 0.0)
        self.graph.source("groups", ())
        self.graph.source("settings", DEFAULT_SETTINGS)
        self.graph.derived("plane_index", ("surface",), PlaneIndex)
        self.graph.derived("axes", ("plane_index", "reference_patch", "rotation"),
                           lambda index, patch, deg: None if patch is None else index.axes(patch, deg))
        self.graph.derived("planes", ("plane_index", "groups"), _planes)
        self.graph.derived("candidates", ("planes", "plane_index", "reference_patch", "settings"),
                           lambda planes, index, ref, opts: [] if ref is None else base_candidates(
                               planes, index.patches[ref].normal, *opts[2:]))
        self.graph.source("base_selection", None)
        self.graph.derived("dimensions", ("plane_index", "reference_patch", "planes", "base_selection"),
                           dimensions)
        self.graph.source("unit_rules", ("auto", ()))
        self.appearance = Appearance()
        self.inspection_tolerance = None

        @lru_cache(maxsize=3)
        def cached_base(reference, groups, selection):
            index = self.graph.get("plane_index")
            return reconstruct_base(index, reference, _planes(index, groups), selection)

        self.graph.derived("base", ("reference_patch", "groups", "base_selection"), cached_base)
        self.graph.source("cylinder_groups", ())
        self._cylinder = lru_cache(maxsize=256)(
            lambda patches: fit_cylinder(self.graph.get("plane_index"), patches))
        self.graph.derived("cylinders", ("cylinder_groups",),
                           lambda groups: [self._cylinder(group) for group in groups])
        self.graph.source("cone_settings", ConeSettings())
        self.graph.source("cone_regions", ())
        self._cone = lru_cache(maxsize=256)(
            lambda patches, settings: fit_cone(self.graph.get("plane_index"), patches, settings))
        self.graph.derived("cones", ("cone_regions",),
                           lambda regions: [self._cone(*region) for region in regions])
        self.graph.source("sphere_groups", ())
        self._sphere = lru_cache(maxsize=256)(
            lambda patches: fit_sphere(self.graph.get("plane_index"), patches))
        self.graph.derived("spheres", ("sphere_groups",),
                           lambda groups: [self._sphere(group) for group in groups])
        self.graph.source("operations", ())
        self.graph.derived("machined", ("base", "cylinders", "cones", "spheres", "operations"), construct)
        self.graph.source("edge_details", ())

        def build_detailed(base, cylinders, cones, spheres, operations, edge_details):
            base_solid = build_solid(base)
            solid = base_solid
            results = []
            before = [EdgeCandidate(edge_index=e[0], kind=e[1], patches=(),
                                    applied_kind="chamfer" if e[1] == "chamfer" else "g1_fillet",
                                    radius=e[2], distance1=e[3], distance2=e[4], width=e[5])
                      for e in edge_details if e[6] == "before"]
            after = [EdgeCandidate(edge_index=e[0], kind=e[1], patches=(),
                                   applied_kind="chamfer" if e[1] == "chamfer" else "g1_fillet",
                                   radius=e[2], distance1=e[3], distance2=e[4], width=e[5])
                     for e in edge_details if e[6] == "after"]
            if before:
                built = apply_edge_details(solid, before)
                solid = built.shape
                results.extend(built.results)
            if operations:
                solid = apply_operations(solid, cylinders, cones, spheres, operations)
            if after:
                built = apply_edge_details(solid, after, base_solid)
                solid = built.shape
                results.extend(built.results)
            return EdgeBuildResult(shape=solid, results=results)

        self.graph.derived("detailed",
                           ("base", "cylinders", "cones", "spheres", "operations", "edge_details"),
                           build_detailed)
        self.commands = []
        self.cursor = 0
        self.history_limit = 0
        self.checkpoints = {0: self._initial_state()}
        self.view_filter = ("percent", 30.0)

    @property
    def surface(self):
        return self.graph.get("surface")

    @property
    def reference(self):
        return self.graph.get("reference_patch")

    def select_patch(self, patch):
        if not 0 <= patch < len(self.surface.areas):
            raise ValueError("面片番号が範囲外です。")
        if self.reference == patch:
            return
        triangle = int((self.surface.patch_ids == patch).nonzero()[0][0])
        self._record("reference_triangle", triangle)

    def rotate(self, degrees):
        self._record("rotation", degrees)

    def configure(self, settings):
        self._record("settings", list(settings))

    def accept_planes(self, groups):
        if groups:
            # Persist input triangle identifiers, independent of list ordering.
            index = self.graph.get("plane_index")
            self._record("add_planes", [[int(index.cells[p][0]) for p in group] for group in groups])

    def accept_cylinders(self, cylinders):
        if cylinders:
            cells = self.graph.get("plane_index").cells
            self._record("add_cylinders", [[int(cells[p][0]) for p in c.patches] for c in cylinders])

    def configure_cones(self, settings):
        self._record("cone_settings", asdict(settings))

    def accept_cones(self, candidates):
        if candidates:
            cells = self.graph.get("plane_index").cells
            self._record("add_cones", [
                {"triangles": [int(cells[p][0]) for p in c.patches], "settings": asdict(c.settings)}
                for c in candidates])

    def accept_spheres(self, spheres):
        if spheres:
            cells = self.graph.get("plane_index").cells
            self._record("add_spheres", [[int(cells[p][0]) for p in s.patches] for s in spheres])

    def set_operations(self, operations):
        self._record("operations", [list(op) for op in operations])

    def set_edge_details(self, details):
        self._record("edge_details", [list(d) for d in details])

    def set_units(self, mode, overrides):
        self._record("unit_rules", [mode, [list(pair) for pair in overrides]])

    def set_base(self, percentage, entries):
        self._record("base_selection", [percentage, entries])

    def _record(self, node, value):
        command = {"node": node, "value": value}
        state = self._state()
        self._apply(state, command)
        if state == self._state():
            return
        self.commands[self.cursor:] = [command]
        self.checkpoints = {i: cp for i, cp in self.checkpoints.items() if i <= self.cursor}
        self.cursor += 1
        if self.cursor % 32 == 0:
            self.checkpoints[self.cursor] = state.copy()
        self._install(state)
        self._trim_history()

    def _state(self):
        return {k: self.graph.get(k) for k in ("reference_triangle", "groups", "rotation", "settings", "base_selection", "cylinder_groups",
                                              "cone_settings", "cone_regions", "sphere_groups", "operations", "edge_details", "unit_rules")}

    def _install(self, state):
        for key, value in state.items():
            if self.graph.get(key) != value:
                self.graph.replace(key, value)

    def _apply(self, state, command):
        node, value = command["node"], command["value"]
        size = len(self.surface.patch_ids)
        if node == "reference_triangle" and type(value) is int and 0 <= value < size:
            state[node] = value
            state["base_selection"] = None
            state["rotation"] = 0.0
        elif node == "rotation" and type(value) in (float, int) and -180 <= value <= 180:
            state[node] = value
        elif node == "settings" and isinstance(value, list) and len(value) == 5:
            if (not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in value[:4])
                    or value[0] >= 90 or value[3] > 90 or type(value[4]) is not bool):
                raise ValueError("平面判定の設定が無効です。")
            state[node] = tuple(value)
        elif node == "base_selection" and isinstance(value, list) and len(value) == 2:
            percentage, entries = value
            if (state["reference_triangle"] is None or type(percentage) is not int
                    or not 0 <= percentage <= 100 or not isinstance(entries, list)):
                raise ValueError("基礎平面の選択が無効です。")
            selected = {}
            for index, offset in entries:
                if (type(index) is not int or not 0 <= index < len(state["groups"])
                        or index in selected or type(offset) not in (int, float) or not math.isfinite(offset)):
                    raise ValueError("基礎平面の参照または移動量が無効です。")
                selected[index] = offset
            state[node] = (percentage, tuple(selected.items()))
        elif node == "unit_rules":
            state[node] = validate_rules(value, size)
        elif node == "edge_details" and isinstance(value, list):
            parsed = []
            for entry in value:
                if not isinstance(entry, (list, tuple)) or len(entry) != 7:
                    raise ValueError("辺細部の指定が無効です。")
                idx, kind, radius, d1, d2, width, order = entry
                if (type(idx) is not int or idx < 0 or kind not in ("fillet", "chamfer", "g2", "unknown")
                        or order not in ("before", "after")):
                    raise ValueError("辺細部の種別または順序が無効です。")
                nums = []
                for num in (radius, d1, d2, width):
                    if num is not None and (type(num) not in (int, float) or not math.isfinite(num) or num <= 0):
                        raise ValueError("辺細部の寸法には正の有限値を指定してください。")
                    nums.append(None if num is None else float(num))
                parsed.append((idx, kind, *nums, order))
            state[node] = tuple(parsed)
        elif node == "operations" and isinstance(value, list):
            sources = {"spheres": "sphere_groups", "cones": "cone_regions", "cylinders": "cylinder_groups"}
            ops = []
            for mode, kind, index in value:
                if (mode not in ("cut", "fuse") or kind not in sources or type(index) is not int
                        or not 0 <= index < len(state[sources[kind]])):
                    raise ValueError("加工方法または参照する曲面が無効です。")
                ops.append((mode, kind, index))
            state[node] = tuple(ops)
        elif node == "cone_settings":
            state[node] = ConeSettings(**value)
        elif node in {"add_planes", "add_cylinders", "add_cones", "add_spheres"} and isinstance(value, list) and value:
            key = {"add_planes": "groups", "add_cylinders": "cylinder_groups", "add_cones": "cone_regions",
                   "add_spheres": "sphere_groups"}[node]
            groups = list(state[key])
            used = {patch for g in state["groups"] + state["cylinder_groups"] + state["sphere_groups"] for patch in g}
            used.update(p for patches, _ in state["cone_regions"] for p in patches)
            for entry in value:
                triangles = entry["triangles"] if node == "add_cones" else entry
                if not isinstance(triangles, list) or not triangles:
                    raise ValueError("空の面グループです。")
                group = []
                for tri in triangles:
                    if type(tri) is not int or not 0 <= tri < size:
                        raise ValueError("三角形番号が無効です。")
                    patch = int(self.surface.patch_ids[tri])
                    if patch in used:
                        raise ValueError("面片が複数の確定面に含まれています。")
                    group.append(patch)
                    used.add(patch)
                if node == "add_spheres":
                    self._sphere(tuple(group))
                if node == "add_cylinders":
                    self._cylinder(tuple(group))
                if node == "add_cones":
                    region = (tuple(group), ConeSettings(**entry["settings"]))
                    self._cone(*region)
                    groups.append(region)
                else:
                    groups.append(tuple(group))
            state[key] = tuple(groups)
        else:
            raise ValueError("編集操作の種類または値が無効です。")

    @staticmethod
    def _initial_state():
        return {"reference_triangle": None, "rotation": 0.0, "groups": (), "settings": DEFAULT_SETTINGS, "base_selection": None, "cylinder_groups": (),
                "cone_settings": ConeSettings(), "cone_regions": (), "sphere_groups": (), "operations": (),
                "edge_details": (), "unit_rules": ("auto", ())}

    def seek(self, cursor):
        if type(cursor) is not int or not 0 <= cursor <= len(self.commands):
            raise ValueError("操作履歴の位置が無効です。")
        self._install(self._state_at(cursor))
        self.cursor = cursor
        self._trim_history()

    def _state_at(self, cursor):
        start = max(i for i in self.checkpoints if i <= cursor)
        state = self.checkpoints[start].copy()
        for i in range(start, cursor):
            self._apply(state, self.commands[i])
            if (i + 1) % 32 == 0:
                self.checkpoints[i + 1] = state.copy()
        return state

    def set_history_limit(self, limit):
        if type(limit) is not int or limit < 0:
            raise ValueError("履歴上限は0以上の整数で指定してください。")
        self.history_limit = limit
        self._trim_history()

    def _trim_history(self):
        if not self.history_limit or self.cursor <= self.history_limit:
            return
        skip = self.cursor - self.history_limit
        baseline = self._state_at(skip)
        self.checkpoints = {i-skip: cp for i, cp in self.checkpoints.items() if i > skip}
        self.checkpoints[0] = baseline
        del self.commands[:skip]
        self.cursor -= skip

    def _baseline_commands(self):
        state = self.checkpoints[0]
        ops = []
        for key in ("reference_triangle", "rotation", "settings", "unit_rules"):
            if state[key] != self._initial_state()[key]:
                ops.append({"node": key, "value": state[key]})
        for key, node in (("groups", "add_planes"), ("cylinder_groups", "add_cylinders"),
                          ("sphere_groups", "add_spheres")):
            if state[key]:
                cells = self.graph.get("plane_index").cells
                ids = [[int(cells[p][0]) for p in group] for group in state[key]]
                ops.append({"node": node, "value": ids})
        if state["cone_settings"] != ConeSettings():
            ops.append({"node": "cone_settings", "value": asdict(state["cone_settings"])})
        if state["cone_regions"]:
            cells = self.graph.get("plane_index").cells
            ops.append({"node": "add_cones", "value": [
                {"triangles": [int(cells[p][0]) for p in patches], "settings": asdict(settings)}
                for patches, settings in state["cone_regions"]]})
        if state["base_selection"] is not None:
            ops.append({"node": "base_selection", "value": state["base_selection"]})
        if state["operations"]:
            ops.append({"node": "operations", "value": state["operations"]})
        if state["edge_details"]:
            ops.append({"node": "edge_details", "value": state["edge_details"]})
        return ops

    def save(self, path):
        path = Path(path).resolve()
        if path.suffix.lower() != ".json" or path == self.source:
            raise ValueError("プロジェクトの保存先には.jsonを指定してください。")
        if hashlib.sha256(self.source.read_bytes()).hexdigest() != self.digest:
            raise ValueError("作業中に参照STLが変更されました。")
        doc = {
            "schema_version": 7,
            "source": {"path": Path(os.path.relpath(self.source, path.parent)).as_posix(),
                       "sha256": self.digest, "unit": self.unit},
            "nodes": self.graph.dependencies,
            "commands": self.commands,
            "baseline": self._baseline_commands(),
            "history_limit": self.history_limit,
            "cursor": self.cursor,
            "view": {"method": self.view_filter[0], "threshold": self.view_filter[1],
                     "appearance": asdict(self.appearance), "inspection_tolerance": self.inspection_tolerance},
        }
        with TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / "project.json"
            staged.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                              encoding="utf-8")
            staged.replace(path)

    @classmethod
    def open(cls, path):
        path = Path(path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        try:
            if type(doc["schema_version"]) is not int or doc["schema_version"] not in (1, 2, 3, 4, 5, 6, 7):
                raise ValueError("未対応のプロジェクト形式です。")
            source = doc["source"]
            relative = source["path"]
            if not relative or PureWindowsPath(relative).anchor or Path(relative).is_absolute():
                raise ValueError("参照STLには相対パスが必要です。")
            digest = source["sha256"]
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("参照STLのSHA-256が無効です。")
            project = cls(path.parent / relative, source["unit"], digest)
            nodes = {k: list(v) for k, v in project.graph.dependencies.items()}
            if doc["schema_version"] < 7:
                for node in ("edge_details", "detailed"):
                    nodes.pop(node)
            if doc["schema_version"] < 6:
                for node in ("dimensions", "unit_rules"):
                    nodes.pop(node)
            if doc["schema_version"] < 5:
                for node in ("sphere_groups", "spheres", "operations", "machined"):
                    nodes.pop(node)
            if doc["schema_version"] < 4:
                for node in ("cone_regions", "cone_settings", "cones"):
                    nodes.pop(node)
            if doc["schema_version"] == 1:
                nodes = V1_NODES
            elif doc["schema_version"] == 2:
                for node in ("cylinders", "cylinder_groups"):
                    nodes.pop(node)
            if doc["nodes"] != nodes:
                raise ValueError("ノード間の依存参照が無効です。")

            def apply_command(state, cmd):
                if doc["schema_version"] < 7 and cmd["node"] == "edge_details":
                    raise ValueError("旧形式に辺細部の指定が含まれています。")
                if doc["schema_version"] < 6 and cmd["node"] == "unit_rules":
                    raise ValueError("旧形式に設計単位の指定が含まれています。")
                if doc["schema_version"] < 5 and cmd["node"] in ("add_spheres", "operations"):
                    raise ValueError("旧形式に球面または加工操作が含まれています。")
                if doc["schema_version"] < 4 and cmd["node"] in ("add_cones", "cone_settings"):
                    raise ValueError("旧形式に円錐操作が含まれています。")
                if doc["schema_version"] == 1 and cmd["node"] != "reference_triangle":
                    raise ValueError("旧形式の操作履歴が無効です。")
                project._apply(state, cmd)

            commands = doc["commands"]
            if not isinstance(commands, list):
                raise ValueError("操作履歴が無効です。")
            state = project._initial_state()
            if doc["schema_version"] >= 2:
                baseline = doc.get("baseline", [])
                if not isinstance(baseline, list):
                    raise ValueError("履歴の開始状態が無効です。")
                for cmd in baseline:
                    apply_command(state, cmd)
                project.checkpoints[0] = state.copy()
                project.set_history_limit(doc.get("history_limit", 0))
            for i, cmd in enumerate(commands, 1):
                apply_command(state, cmd)
                if i % 32 == 0:
                    project.checkpoints[i] = state.copy()
            project.commands = commands
            project.seek(doc["cursor"])
            method, value = doc["view"]["method"], doc["view"]["threshold"]
            if (method not in FILTERS or type(value) not in (float, int) or not math.isfinite(value)
                    or not 0 <= value <= (1e15 if method == "area" else 100)):
                raise ValueError("保存された絞り込み条件が無効です。")
            project.view_filter = (method, value)
            if doc["schema_version"] >= 6:
                project.appearance = Appearance(**doc["view"]["appearance"])
                project.inspection_tolerance = validate_tolerance(doc["view"].get("inspection_tolerance"))
            return project
        except (KeyError, TypeError) as exc:
            raise ValueError("プロジェクトの必須項目または型が無効です。") from exc
