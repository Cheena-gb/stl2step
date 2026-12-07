from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from stl2step.cones import ConeSettings, detect_cones, fit_cone
from stl2step.project import Project


class CountersinkTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def countersink(self, angle):
        # Solid ring with a straight bore below a countersink, plus two planar rims.
        r0 = 2.
        r1 = r0 + 2*np.tan(np.deg2rad(angle))
        profile = [[r0, 0], [9, 0], [9, 5], [r1, 5], [r0, 3], [r0, 0]]
        mesh = trimesh.creation.revolve(profile, sections=32)
        transform = trimesh.transformations.euler_matrix(.23, -.51, .76)
        axis = transform[:3, 2]
        mesh.apply_transform(transform)
        origin = np.array([25., -13., 70.])
        mesh.apply_translation(origin)
        path = self.folder / "ring.stl"
        mesh.export(path)
        p = Project(path, "mm")
        i = p.graph.get("plane_index")
        levels = (i.centres-origin) @ axis
        slopes = (levels > 3.01) & (levels < 4.99) & (np.abs(i.normals @ axis) > .01)
        return p, np.flatnonzero(slopes).tolist(), origin, axis

    def test_manual_and_automatic_countersinks(self):
        for half in (41., 45.):
            with self.subTest(half=half):
                p, ids, origin, axis = self.countersink(half)
                index = p.graph.get("plane_index")
                result = detect_cones(index, range(len(index.cells)))
                self.assertEqual(len(result), 1)
                for fit in (result[0], fit_cone(index, ids)):
                    self.assertTrue(fit.inward)
                    self.assertEqual(fit.kind, "円錐")
                    self.assertAlmostEqual(fit.half_angle, half, places=4)
                    self.assertAlmostEqual(fit.small_radius, 2., places=4)
                    self.assertAlmostEqual(fit.large_radius, 2.+2*np.tan(np.deg2rad(half)), places=4)
                    np.testing.assert_allclose(fit.axis, axis, atol=1e-5)
                    np.testing.assert_allclose(fit.apex, origin + axis*(3-2/np.tan(np.deg2rad(half))), atol=1e-4)
                    self.assertLess(fit.radial_max, 1e-4)

    def test_classification_and_saved_settings(self):
        p, ids, _, _ = self.countersink(4.)
        index = p.graph.get("plane_index")
        shallow = fit_cone(index, ids)
        self.assertEqual(shallow.kind, "円筒近似")
        self.assertIsNone(shallow.apex)
        with self.assertRaises(ValueError):
            fit_cone(index, ids, replace(shallow.settings, min_faces=100))
        tuned = replace(shallow.settings, min_angle=3.)
        p.configure_cones(tuned)
        p.accept_cones([fit_cone(index, ids, tuned)])
        p.configure_cones(ConeSettings())
        p.set_history_limit(1)
        target = self.folder / "case.json"
        p.save(target)
        q = Project.open(target)
        self.assertEqual(q.graph.get("cones")[0].kind, "円錐")
        q.seek(0)
        self.assertEqual(q.graph.get("cone_settings"), tuned)
        q.seek(1)
        self.assertEqual(q.graph.get("cone_settings"), ConeSettings())
        with self.assertRaises(ValueError):
            q.accept_planes([ids])

    def test_reject_wrong_regions_and_restore_v3(self):
        p, ids, _, _ = self.countersink(45.)
        idx = p.graph.get("plane_index")
        with self.assertRaises(ValueError):
            fit_cone(idx, [0])
        with self.assertRaises(ValueError):
            fit_cone(idx, list(range(len(idx.cells))))
        p.accept_cones([fit_cone(idx, ids)])
        p.seek(0)
        target = self.folder / "case.json"
        p.save(target)
        loaded = Project.open(target)
        self.assertFalse(loaded.graph.get("cones"))
        loaded.seek(1)
        self.assertEqual(len(loaded.graph.get("cones")), 1)
        doc = json.loads(target.read_text())
        doc.update(schema_version=3, commands=[], cursor=0)
        for key in ("cone_settings", "cone_regions", "cones", "sphere_groups", "spheres", "operations", "machined", "dimensions", "unit_rules", "edge_details", "detailed"):
            del doc["nodes"][key]
        target.write_text(json.dumps(doc))
        self.assertFalse(Project.open(target).graph.get("cones"))

    def test_cylinder_and_pointed_cone(self):
        path = self.folder / "solid.stl"
        for r_tip in (2., 0.):
            profile = [[0, 0], [2, 0], [r_tip, 4]]
            if r_tip:
                profile.append([0, 4])
            trimesh.creation.revolve(profile, sections=24).export(path)
            idx = Project(path, "mm").graph.get("plane_index")
            side = np.flatnonzero(abs(idx.normals[:, 2]) < .99).tolist()
            c = fit_cone(idx, side)
            if r_tip:
                self.assertEqual(c.kind, "円筒近似")
                self.assertAlmostEqual(c.mean_radius, 2., places=5)
                self.assertFalse(detect_cones(idx, range(len(idx.cells))))
            else:
                np.testing.assert_allclose(c.apex, [0, 0, 4], atol=1e-5)
                self.assertEqual(len(detect_cones(idx, range(len(idx.cells)))), 1)
