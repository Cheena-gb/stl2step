from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Pnt

from stl2step.cylinders import fit_cylinder
from stl2step.inspection import (boundary_distances, deviation_histogram, matched_count,
                                 regions_for, region_stats, validate_tolerance)
from stl2step.project import Project
from stl2step.step import read_step


class SurfaceInspection(unittest.TestCase):
    def test_boundary_and_known_translation(self):
        vertices = np.array([[x, y, z] for x in (0, 2) for y in (0, 4) for z in (0, 6)])
        shape = BRepPrimAPI_MakeBox(2, 4, 6).Shape()
        actual = boundary_distances(vertices, shape)
        np.testing.assert_allclose(actual, 0, atol=1e-10)
        def cancel(count):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            boundary_distances(vertices, shape, cancel)
        shifted = BRepPrimAPI_MakeBox(gp_Pnt(.25, 0, 0), 2, 4, 6).Shape()
        distances = boundary_distances(vertices, shifted)
        np.testing.assert_allclose(distances, [.25]*4 + [0]*4, atol=1e-10)
        self.assertEqual(matched_count(distances, .249), 4)
        self.assertEqual(matched_count(distances, .25), 8)
        probe = np.array([[1, 1, 1], [3, 5, 7], [0, 2, 3]])
        np.testing.assert_allclose(boundary_distances(probe, shape), [1, np.sqrt(3), 0])

    def test_trimmed_cap_and_curved_surface(self):
        shape = BRepPrimAPI_MakeCylinder(2., 5.).Shape()
        probe = np.array([[1, 0, 2], [3, 0, 6], [0, 0, 5], [2.5, 0, 2.5]])
        np.testing.assert_allclose(boundary_distances(probe, shape), [1, np.sqrt(2), 0, .5], atol=1e-7)

    def test_curve_and_plane_region_counts_and_excess(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"ring.stl"
            mesh = trimesh.creation.cylinder(3, 5, sections=32)
            mesh.export(path)
            p = Project(path, "mm")
            index = p.graph.get("plane_index")
            caps = [i for i, plane in enumerate(index.patches) if abs(plane.normal[2]) > .99]
            band = [i for i in range(len(index.patches)) if i not in caps]
            p.select_patch(caps[0])
            p.accept_planes([[i] for i in caps])
            planar, fallback, _ = regions_for(p)
            self.assertEqual(len(planar), 1)
            self.assertAlmostEqual(fallback, mesh.scale*1e-5)
            p.accept_cylinders([fit_cylinder(index, band)])
            regions, estimated, _ = regions_for(p)
            self.assertEqual([r.label for r in regions], ["円筒 1", "確定平面（全体）"])
            self.assertEqual([len(r.vertices) for r in regions], [64, 66])
            self.assertAlmostEqual(estimated, 3*(1-np.cos(np.pi/32)), places=7)
            d = np.zeros(len(p.surface.mesh.vertices))
            d[regions[0].vertices[:32]] = estimated+.1
            avg, rms, maximum = region_stats(d, regions[0])
            self.assertAlmostEqual(avg, .05)
            self.assertAlmostEqual(rms, (estimated+.1)/np.sqrt(2))
            self.assertAlmostEqual(maximum, estimated+.1)
            expected_flat = 32*(estimated+.1-regions[1].allowance)/66
            self.assertAlmostEqual(region_stats(d, regions[1])[0], expected_flat)
            p.inspection_tolerance = .002
            target = Path(tmp)/"ring.json"
            p.save(target)
            self.assertEqual(Project.open(target).inspection_tolerance, .002)
        for invalid in (-.001, True, float("inf"), float("nan"), "1"):
            with self.assertRaises(ValueError):
                validate_tolerance(invalid)

    def test_analytic_demo_published_step(self):
        example = Path(__file__).resolve().parents[1]/"examples/analytic-demo"
        project = Project.open(example/"plate.json")
        regions, estimated, _ = regions_for(project)
        distances = boundary_distances(project.surface.mesh.vertices, read_step(example/"plate.step"))
        self.assertEqual(len(regions), 5)
        self.assertLess(distances.max(), .00001)
        self.assertEqual(matched_count(distances, estimated), len(distances))

    def test_deviation_histogram_and_widget_consistency(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets as qt
        from stl2step.inspection_dialog import HistogramWidget

        mesh = trimesh.creation.box((2, 4, 6))
        shifted = BRepPrimAPI_MakeBox(gp_Pnt(-1, -2, -3), 1.75, 4, 6).Solid()
        distances = boundary_distances(mesh.vertices, shifted)
        counts, edges, matched, total, rate = deviation_histogram(distances, tolerance=0.1, bins=10)
        self.assertEqual(total, 8)
        self.assertEqual(matched, 4)
        self.assertEqual(matched, matched_count(distances, 0.1))
        self.assertAlmostEqual(rate, 50.0, places=6)
        self.assertEqual(int(counts.sum()), total)
        self.assertTrue(np.all(distances[mesh.vertices[:, 0] > 0] > 0.24))
        self.assertTrue(np.all(distances[mesh.vertices[:, 0] < 0] < 1e-6))

        app = qt.QApplication.instance() or qt.QApplication([])
        widget = HistogramWidget()
        widget.set_data(distances, 0.1)
        widget.resize(320, 160)
        pixmap = widget.grab()
        self.assertFalse(pixmap.isNull())
        widget.close()
