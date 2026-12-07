import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Sphere
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from stl2step.cones import detect_cones
from stl2step.cylinders import detect_cylinders
from stl2step.faceted import measure
from stl2step.features import export_features, preview_mesh, surface_types
from stl2step.project import Project
from stl2step.spheres import detect_spheres, fit_sphere


def stock_fixture(path):
    stock = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 0), 20, 20, 8).Solid()
    def at(x, y, z):
        return gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1))
    hole = BRepPrimAPI_MakeCylinder(at(-4, 0, 0), 2, 6).Solid()
    countersink = BRepPrimAPI_MakeCone(at(-4, 0, 6), 2, 4, 2).Solid()
    boss = BRepPrimAPI_MakeCylinder(at(4, 4, 8), 1.5, 3).Solid()
    cap = BRepPrimAPI_MakeSphere(gp_Pnt(5, -4, 8), 2.5).Solid()
    part = BRepAlgoAPI_Cut(stock, hole).Shape()
    part = BRepAlgoAPI_Cut(part, countersink).Shape()
    part = BRepAlgoAPI_Fuse(part, boss).Shape()
    part = BRepAlgoAPI_Fuse(part, cap).Shape()
    points, cells = preview_mesh(part)
    mesh = trimesh.Trimesh(points, cells[:, 1:])
    mesh.update_faces(mesh.nondegenerate_faces())  # OCCT sphere pole padding
    mesh.export(path)
    return Project(path, "mm")


def assemble(project):
    index = project.graph.get("plane_index")
    available = list(range(len(index.cells)))
    spheres = detect_spheres(index, available)
    used = {i for s in spheres for i in s.patches}
    cylinders = detect_cylinders(index, sorted(set(available) - used), None)
    used.update(i for c in cylinders for i in c.patches)
    cones = detect_cones(index, sorted(set(available) - used))
    assert len(spheres) == 1 and len(cylinders) == 2 and len(cones) == 1
    project.accept_spheres(spheres)
    project.accept_cylinders(cylinders)
    project.accept_cones(cones)
    sides = [i for i, p in enumerate(index.patches) if p.area > 140]
    assert len(sides) == 6
    project.select_patch(sides[0])
    project.accept_planes([[p] for p in sides])
    project.set_base(100, [[i, 0.] for i in range(1, 6)])
    ops = [("cut" if c.inward else "fuse", "cylinders", i) for i, c in enumerate(cylinders)]
    ops.extend([("cut", "cones", 0), ("fuse", "spheres", 0)])
    project.set_operations(ops)
    return ops


class AnalyticFeatures(unittest.TestCase):
    def test_recognize_rebuild_reload_and_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            p = stock_fixture(path / "source.stl")
            ops = assemble(p)
            sphere = p.graph.get("spheres")[0]
            self.assertFalse(sphere.inward)
            self.assertAlmostEqual(sphere.radius, 2.5, places=4)
            np.testing.assert_allclose(sphere.centre, [5, -4, 8], atol=1e-4)
            raw = fit_sphere(p.graph.get("plane_index"), sphere.patches)
            self.assertLess(raw.radial_max, 1e-4)
            # Save at an undo position; re-open and redo the machining recipe.
            p.seek(p.cursor-1)
            target = path / "part.json"
            p.save(target)
            p = Project.open(target)
            p.seek(p.cursor+1)
            shape = p.graph.get("machined")
            restored = export_features(shape, path / "part.step")
            kinds = surface_types(restored)
            for kind, count in [(GeomAbs_Cone, 1), (GeomAbs_Cylinder, 2), (GeomAbs_Sphere, 1)]:
                self.assertEqual(kinds[kind], count)
            expected = 3200 + np.pi * (1.5**2 * 3 + 2*2.5**3/3 - 2**2 * 6 - 2*(4+8+16)/3)
            self.assertAlmostEqual(measure(restored)[0], expected, delta=.002)
            # Moving an outward side by 1 mm rebuilds the stock and all four operations.
            index = p.graph.get("plane_index")
            side = next(i for i, group in enumerate(p.graph.get("groups")) if i and
                        abs(index.patches[group[0]].normal[0]) > .99)
            p.set_base(100, [[i, float(i == side)] for i in range(1, 6)])
            self.assertAlmostEqual(measure(p.graph.get("machined"))[0], expected + 160, delta=.002)
            p.set_operations(ops + [ops[-1]])
            with self.assertRaisesRegex(ValueError, "加工"):
                p.graph.get("machined")

    def test_inward_sphere_and_other_primitives(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sphere.stl"
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=3.5)
            mesh.apply_translation([42, -18, .3])
            mesh.invert()
            mesh.export(path)
            p = Project(path, "mm")
            i = p.graph.get("plane_index")
            found = detect_spheres(i, range(len(i.cells)))
            self.assertEqual(len(found), 1)
            self.assertTrue(found[0].inward)
            self.assertAlmostEqual(found[0].radius, 3.5, places=5)
            with self.assertRaises(ValueError):
                fit_sphere(i, [0])
            cylinder = trimesh.creation.cylinder(radius=2, height=6, sections=32)
            cylinder.export(path)
            i = Project(path, "mm").graph.get("plane_index")
            self.assertFalse(detect_spheres(i, range(len(i.cells))))
            for other in (trimesh.creation.cone(radius=2, height=3, sections=32),
                          trimesh.creation.box()):
                other.export(path)
                i = Project(path, "mm").graph.get("plane_index")
                self.assertFalse(detect_spheres(i, range(len(i.cells))))

    def test_migrate_v4(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cube.stl"
            trimesh.creation.box().export(path)
            p = Project(path, "mm")
            p.select_patch(0)
            target = path.with_suffix(".json")
            p.save(target)
            doc = json.loads(target.read_text())
            doc["schema_version"] = 4
            for node in ("sphere_groups", "spheres", "operations", "machined", "dimensions", "unit_rules", "edge_details", "detailed"):
                doc["nodes"].pop(node)
            target.write_text(json.dumps(doc))
            reopened = Project.open(target)
            self.assertEqual(reopened.reference, 0)
            self.assertEqual(reopened.graph.get("operations"), ())
