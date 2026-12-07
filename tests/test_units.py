import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from stl2step.project import Project
from stl2step.units import (Appearance, DEFAULT_COLORS, colors, global_probability,
                            grid_probability, inferred, validate_rules, wire_scores)


class DesignUnits(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def box(self, sizes, unit):
        mesh = trimesh.creation.box(sizes)
        mesh.apply_transform(trimesh.transformations.euler_matrix(.3, -.7, .2))
        mesh.apply_translation([4, 10, -7])
        path = self.root / "part.stl"
        mesh.export(path)
        project = Project(path, unit)
        self.assertEqual(project.graph.get("dimensions"), [])
        project.select_patch(0)
        project.accept_planes([[i] for i in range(6)])
        project.set_base(100, [[i, 0] for i in range(1, 6)])
        return project

    def test_design_grids_and_import_scale(self):
        for sizes, input_unit, design_unit in (([20, 30, 40], "mm", "mm"),
                                               ([.25, .375, .625], "inch", "inch"),
                                               ([6.35, 9.525, 15.875], "mm", "inch")):
            with self.subTest(sizes=sizes):
                project = self.box(sizes, input_unit)
                dims = project.graph.get("dimensions")
                scale = 25.4 if input_unit == "inch" else 1
                np.testing.assert_allclose(sorted(d.length for d in dims),
                                           np.array(sizes)*scale, atol=2e-5)
                self.assertEqual(inferred(global_probability(dims)), design_unit)
                project.set_base(100, [[i, 1 if i == 1 else 0] for i in range(1, 6)])
                self.assertAlmostEqual(sum(d.length for d in project.graph.get("dimensions"))
                                       - sum(d.length for d in dims), 1, places=5)

    def test_ambiguous_unknown_and_repeated_dimensions(self):
        self.assertEqual(global_probability([]), .5)
        self.assertEqual(grid_probability(25.4), .5)
        self.assertEqual(grid_probability(.037), .5)
        d = self.box([20, 30, 40], "mm").graph.get("dimensions")[0]
        other = replace(d, length=6.35, probability=0)
        self.assertEqual(global_probability([d, other]), global_probability([d]*25 + [other]))
        self.assertEqual(inferred(global_probability([d, other])), "auto")

    def test_edit_history_and_migration(self):
        original = Path(__file__).resolve().parents[1] / "examples/analytic-demo/plate.json"
        p = Project.open(original)
        dims = p.graph.get("dimensions")
        np.testing.assert_allclose(sorted(d.length for d in dims), [8, 20, 20], atol=1e-5)
        base = p.graph.get("base")
        p.set_units("mm", [(dims[0].key, "inch")])
        self.assertIs(p.graph.get("base"), base)
        p.set_history_limit(1)
        p.set_units("auto", [])
        p.seek(0)
        p.appearance = Appearance("carbon", "#0088dd", "#ff9944", True)
        path = self.root / "work.json"
        p.save(path)
        restored = Project.open(path)
        self.assertEqual(restored.unit, "mm")
        self.assertEqual(restored.appearance, p.appearance)
        self.assertEqual(restored.graph.get("unit_rules"), ("mm", ((dims[0].key, "inch"),)))
        restored.seek(1)
        self.assertEqual(restored.graph.get("unit_rules"), ("auto", ()))
        bad = json.loads(path.read_text())
        bad["view"]["appearance"]["imperial"] = "orange"
        path.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            Project.open(path)
        for pairs in ([["7/6", "inch"]], [["1/12", "inch"]], [["1/2", "m"]],
                      [["0/1", "mm"], ["0/1", "inch"]]):
            with self.assertRaises(ValueError):
                validate_rules(["auto", pairs], 12)

    def test_wire_associations_and_saturation(self):
        p = self.box([20, 30, 40], "mm")
        mesh = p.graph.get("base")
        edges = mesh.edges_unique
        dims = p.graph.get("dimensions")
        scores = wire_scores(mesh.vertices, edges, dims, ("mm", ((dims[0].key, "inch"),)), .001)
        self.assertEqual((sum(scores == 0), sum(scores == 1), sum(scores == .5)), (4, 8, 6))
        for endpoints in (DEFAULT_COLORS, ("#1234ab", "#ffaa10")):
            rgb = colors([0, .5, 1], endpoints)
            self.assertEqual(bytes(rgb[0]).hex(), endpoints[1][1:])
            self.assertEqual(bytes(rgb[2]).hex(), endpoints[0][1:])
            self.assertTrue(np.all(rgb[1] == rgb[1, 0]))
        np.testing.assert_array_equal(colors([.25], ("#0000ff", "#ff8800")), [[191, 147, 128]])
