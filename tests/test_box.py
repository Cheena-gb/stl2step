"""Round-trip regression for unit conversion, orientation and unsupported input."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from stl2step.box import reconstruct_box
from stl2step.mesh import read_surface
from stl2step.step import write_step


class BoxConversion(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "part.stl"
        self.box = trimesh.creation.box([20, 30, 40])
        self.box.apply_transform(trimesh.transformations.euler_matrix(0.23, 0.54, 0.19))
        self.box.apply_translation([31, 15, -9])

    def test_round_trip(self):
        for unit, scale in [("mm", 1), ("inch", 1 / 25.4)]:
            with self.subTest(unit=unit):
                mesh = self.box.copy()
                mesh.apply_scale(scale)
                mesh.export(self.source)
                surface = read_surface(self.source, unit)
                self.assertEqual(len(surface.mesh.vertices), 8)
                np.testing.assert_allclose(surface.areas, [1200, 1200, 800, 800, 600, 600],
                                           rtol=1e-6)
                for method, threshold in [("percent", 30), ("coverage", 40), ("area", 1000)]:
                    self.assertEqual(len(surface.visible(method, threshold)), 2)
                shape = reconstruct_box(surface, reference=3)
                solid = write_step(shape, self.source.with_suffix(".step"))
                self.assertEqual(solid.ShapeType(), TopAbs_SOLID)
                props = GProp_GProps()
                BRepGProp.VolumeProperties_s(solid, props)
                self.assertAlmostEqual(props.Mass(), 24000, delta=0.02)
                explorer = TopExp_Explorer(solid, TopAbs_VERTEX)
                corners = []
                while explorer.More():
                    vertex = TopoDS.Vertex_s(explorer.Current())
                    corners.append(BRep_Tool.Pnt_s(vertex).Coord())
                    explorer.Next()
                for point in self.box.vertices:
                    self.assertLess(np.linalg.norm(corners - point, axis=1).min(), 1e-4)

    def test_reject_other_shapes(self):
        open_box = self.box.submesh([list(range(11))], append=True)
        skew_box = self.box.copy()
        skew_box.vertices[:, 0] += 0.3 * skew_box.vertices[:, 1]
        for mesh in [open_box, trimesh.creation.icosphere(), skew_box]:
            mesh.export(self.source)
            with self.assertRaises(ValueError):
                reconstruct_box(read_surface(self.source, "mm"), reference=0)
