"""Versioned JSON projects referencing the original STL by path and digest."""
import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from .box import reconstruct_box
from .graph import ModelGraph
from .mesh import read_surface


FILTERS = ("percent", "coverage", "area")


def _patch(surface, triangle):
    return None if triangle is None else int(surface.patch_ids[triangle])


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
        self.graph.derived("box", ("surface", "reference_patch"), reconstruct_box)
        self.commands = []
        self.cursor = 0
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
        self.commands[self.cursor:] = [{"node": "reference_triangle", "value": triangle}]
        self.cursor += 1
        self.graph.replace("reference_triangle", triangle)

    def seek(self, cursor):
        if type(cursor) is not int or not 0 <= cursor <= len(self.commands):
            raise ValueError("操作履歴の位置が無効です。")
        self.cursor = cursor
        value = self.commands[cursor-1]["value"] if cursor else None
        self.graph.replace("reference_triangle", value)

    def save(self, path):
        path = Path(path).resolve()
        if path.suffix.lower() != ".json" or path == self.source:
            raise ValueError("プロジェクトの保存先には.jsonを指定してください。")
        if hashlib.sha256(self.source.read_bytes()).hexdigest() != self.digest:
            raise ValueError("作業中に参照STLが変更されました。")
        doc = {
            "schema_version": 1,
            "source": {"path": Path(os.path.relpath(self.source, path.parent)).as_posix(),
                       "sha256": self.digest, "unit": self.unit},
            "nodes": self.graph.dependencies,
            "commands": self.commands,
            "cursor": self.cursor,
            "view": {"method": self.view_filter[0], "threshold": self.view_filter[1]},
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
            if type(doc["schema_version"]) is not int or doc["schema_version"] != 1:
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
            if doc["nodes"] != nodes:
                raise ValueError("ノード間の依存参照が無効です。")
            commands = doc["commands"]
            if not isinstance(commands, list):
                raise ValueError("操作履歴が無効です。")
            for cmd in commands:
                if (cmd["node"] != "reference_triangle" or type(cmd["value"]) is not int
                        or not 0 <= cmd["value"] < len(project.surface.patch_ids)):
                    raise ValueError("基準面の操作履歴が無効です。")
            project.commands = commands
            project.seek(doc["cursor"])
            method, value = doc["view"]["method"], doc["view"]["threshold"]
            if (method not in FILTERS or type(value) not in (float, int) or not math.isfinite(value)
                    or not 0 <= value <= (1e15 if method == "area" else 100)):
                raise ValueError("保存された絞り込み条件が無効です。")
            project.view_filter = (method, value)
            return project
        except (KeyError, TypeError) as exc:
            raise ValueError("プロジェクトの必須項目または型が無効です。") from exc
