import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import trimesh

from stl2step.graph import ModelGraph
from stl2step.project import Project


class ProjectTest(unittest.TestCase):
    def test_invalidate_only_descendants(self):
        graph = ModelGraph()
        graph.source("origin", 3)
        graph.source("radius", 2)
        graph.derived("plane", ("origin",), lambda x: x + 1)
        graph.derived("hole", ("radius",), lambda r: [r])
        graph.derived("result", ("plane", "hole"), lambda x, r: x * r[0])
        hole = graph.get("hole")
        self.assertEqual(graph.get("result"), 8)
        graph.replace("origin", 6)
        self.assertEqual(graph.get("result"), 14)
        self.assertIs(hole, graph.get("hole"))

    def test_resume_history_and_verify_source(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "before"
            folder.mkdir()
            source = folder / "part.stl"
            trimesh.creation.box([2, 3, 4]).export(source)
            project = Project(source, "inch")
            project.select_patch(2)
            first_shape = project.graph.get("box")
            project.select_patch(3)
            self.assertIsNot(first_shape, project.graph.get("box"))
            project.seek(1)
            project.view_filter = ("area", 1000)
            target = folder / "work.json"
            project.save(target)
            data = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(data["source"]["path"], "part.stl")
            moved = folder.rename(Path(tmp) / "移動後")
            project = Project.open(moved / target.name)
            self.assertEqual((project.unit, project.reference, project.view_filter),
                             ("inch", 2, ("area", 1000)))
            project.seek(2)
            self.assertEqual(project.reference, 3)
            project.seek(1)
            project.select_patch(0)
            self.assertEqual(len(project.commands), 2)
            (moved / source.name).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Project.open(moved / target.name)
            original = (moved / target.name).read_bytes()
            with self.assertRaisesRegex(ValueError, "変更"):
                project.save(moved / target.name)
            self.assertEqual(original, (moved / target.name).read_bytes())

    def test_reject_invalid_references(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            source = path.with_suffix(".stl")
            trimesh.creation.box().export(source)
            project = Project(source, "mm")
            project.select_patch(1)
            for invalid in ({"schema_version": 99}, {"cursor": -1}, {"nodes": {}},
                            {"commands": [{"node": "reference_triangle", "value": 99}]}):
                project.save(path)
                doc = json.loads(path.read_text())
                path.write_text(json.dumps(doc | invalid))
                with self.assertRaises(ValueError):
                    Project.open(path)
