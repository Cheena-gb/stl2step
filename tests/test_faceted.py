"""Regressions for strict solid export, bounded repairs and atomic publication."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from stl2step.faceted import build_solid, export_faceted, measure
from stl2step.mesh import read_surface
from stl2step.repair import repair_small_defects
from stl2step.step import write_step


class FacetedExport(unittest.TestCase):
    def test_round_trip_inverted_prism(self):
        mesh = trimesh.creation.cylinder(radius=2, height=5, sections=16)
        mesh.invert()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prism.stl"
            mesh.export(path)
            target = path.with_suffix(".step")
            (volume, bounds, faces), _ = export_faceted(read_surface(path, "inch"), target)
            self.assertAlmostEqual(volume, abs(mesh.volume) * 25.4**3, delta=0.1)
            np.testing.assert_allclose(bounds, mesh.bounds * 25.4, atol=1e-4)
            self.assertEqual(faces, 18)

    def test_repair_stays_local(self):
        box = trimesh.creation.box([0.1, 0.2, 0.3])
        box.update_faces(np.arange(11))
        with self.assertRaises(ValueError):
            build_solid(box)
        repaired, _ = repair_small_defects(box)
        self.assertTrue(repaired.is_watertight)
        self.assertEqual(len(box.faces), 11)
        self.assertAlmostEqual(measure(build_solid(repaired))[0], 0.006)
        box.apply_scale(10)
        with self.assertRaises(ValueError):
            repair_small_defects(box)

    def test_separate_shells_and_failed_validation(self):
        box = trimesh.creation.box()
        second = box.copy()
        second.apply_translation([4, 0, 0])
        with self.assertRaises(ValueError):
            build_solid(trimesh.util.concatenate([box, second]))

        def reject(_shape):
            raise ValueError("verification failed")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "existing.step"
            path.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                write_step(build_solid(box), path, verify=reject)
            self.assertEqual(path.read_bytes(), b"previous")

    def test_unify_float32_jittered_coplanar_facets(self):
        # Subdivide a box and apply float32-scale Z jitter (~1e-5 mm) on top vertices.
        box = trimesh.creation.box(extents=(20, 20, 10)).subdivide().subdivide()
        vertices = box.vertices.copy()
        top = vertices[:, 2] > 4.99
        vertices[top, 2] += np.linspace(-1e-5, 1e-5, np.count_nonzero(top))
        mesh = trimesh.Trimesh(vertices=vertices, faces=box.faces, process=False)
        solid = build_solid(mesh)
        with TemporaryDirectory() as directory:
            out = Path(directory) / "unified.step"
            (volume, _, faces), _ = export_faceted(
                type("Surf", (), {"mesh": mesh})(), out, repair=False
            )
            self.assertEqual(faces, 6)
            self.assertAlmostEqual(volume, 4000.0, delta=1e-2)
