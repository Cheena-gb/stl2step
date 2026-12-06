from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from stl2step.cylinders import detect_cylinders, fit_cylinder
from stl2step.project import Project


class CylinderFitting(unittest.TestCase):
    def test_rotated_hole_and_outer_wall(self):
        with TemporaryDirectory() as directory:
            stl = Path(directory) / "ring.stl"
            ring = trimesh.creation.annulus(r_min=2.5, r_max=6, height=8, sections=36)
            transform = trimesh.transformations.euler_matrix(.2, -.47, 1.1)
            ring.apply_transform(transform)
            ring.apply_translation([40, 20, 120])
            ring.export(stl)
            p = Project(stl, "mm")
            index = p.graph.get("plane_index")
            found = detect_cylinders(index, list(range(len(index.cells))), None)
            self.assertEqual(len(found), 2)
            for c in found:
                manual = fit_cylinder(index, c.patches)
                self.assertAlmostEqual(manual.radius, 2.5 if c.inward else 6., places=4)
                self.assertAlmostEqual(c.height, 8., places=4)
                self.assertGreater(abs(c.axis @ transform[:3, 2]), .99999)
                np.testing.assert_allclose(c.centre, [40, 20, 120], atol=1e-4)
                self.assertLess(c.radial_max, .0001)
            self.assertEqual({c.inward for c in found}, {False, True})
            with self.assertRaises(ValueError):
                fit_cylinder(index, [*found[0].patches, *found[1].patches])
            p.accept_cylinders(found)
            p.set_history_limit(1)
            p.rotate(2)
            target = stl.with_suffix(".json")
            p.save(target)
            loaded = Project.open(target)
            loaded.seek(0)
            self.assertEqual(len(loaded.graph.get("cylinders")), 2)
            with self.assertRaises(ValueError):
                loaded.accept_planes([found[0].patches])

    def test_flat_sides_not_auto_cylinders(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "box.stl"
            trimesh.creation.box().export(source)
            index = Project(source, "mm").graph.get("plane_index")
            self.assertFalse(detect_cylinders(index, list(range(6)), None))
            with self.assertRaises(ValueError):
                fit_cylinder(index, [0])
