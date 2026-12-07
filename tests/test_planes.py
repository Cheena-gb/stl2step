import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from stl2step.base import automatic_selection
from stl2step.faceted import build_solid, measure
from stl2step.mesh import read_surface, visible_preview_edges
from stl2step.project import Project, V1_NODES
from stl2step.step import write_step


class PlanarWorkbench(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "work.stl"

    def test_split_and_tilted_planes(self):
        tiles = []
        for x, z, slope in [(0, 0, 0), (2, 0, 0), (4, 1, 0), (6, 0, .01)]:
            t = trimesh.Trimesh(vertices=[[x, 0, z], [x+1, 0, z+slope], [x, 1, z]],
                                faces=[[0, 1, 2]], process=False)
            tiles.append(t)
        trimesh.util.concatenate(tiles).export(self.source)
        project = Project(self.source, "mm")
        index = project.graph.get("plane_index")
        groups = index.detect([0, 1, 2, 3], .1, .001)
        self.assertEqual(sorted(map(len, groups)), [1, 1, 2])
        paired = next(group for group in groups if len(group) == 2)
        self.assertTrue(np.allclose(index.centres[paired, 2], 0))
        fit = index.fit([0, *paired])
        self.assertGreater(fit.angle_error, .01)
        self.assertGreater(fit.distance_error, .0001)
        project.accept_planes([paired])
        project.seek(0)
        self.assertFalse(project.graph.get("groups"))
        project.seek(1)
        self.assertEqual(len(project.graph.get("planes")), 1)

    def test_rotated_base_roundtrip_and_offset(self):
        m = trimesh.creation.box([20, 30, 40])
        m.apply_transform(trimesh.transformations.euler_matrix(.21, .32, .43))
        m.apply_translation([40, -70, 16])
        m.export(self.source)
        project = Project(self.source, "mm")
        project.select_patch(0)
        axes = project.graph.get("axes")
        project.rotate(90)
        rotated = project.graph.get("axes")
        np.testing.assert_allclose(rotated[:, 0], axes[:, 1], atol=1e-10)
        np.testing.assert_allclose(rotated.T @ rotated, np.eye(3), atol=1e-10)
        index = project.graph.get("plane_index")
        project.accept_planes(index.detect(list(range(6)), .1, .01))
        planes = project.graph.get("planes")
        self.assertEqual(len(project.graph.get("candidates")), 6)
        project.configure([.1, .01, 1000, 1, False])
        self.assertEqual(len(project.graph.get("candidates")), 2)
        candidates = [1, 2, 3, 4, 5]
        auto = automatic_selection(planes, candidates, 75)
        self.assertTrue(0 < len(auto) < len(candidates))
        project.set_base(75, [[i, 0] for i in auto])
        with self.assertRaises(ValueError):
            project.graph.get("base")
        project.set_base(75, [[i, 0] for i in candidates])
        mesh = project.graph.get("base")
        self.assertAlmostEqual(mesh.volume, 24000, delta=.03)
        project.set_base(75, [[i, 1 if i == 1 else 0] for i in candidates])
        target = self.root / "p.json"
        project.save(target)
        restored = Project.open(target)
        solid = build_solid(restored.graph.get("base"))
        volume, _, faces = measure(write_step(solid, self.root / "p.step"))
        self.assertAlmostEqual(volume, 25200, delta=.03)
        self.assertEqual(faces, 6)
        restored.seek(restored.cursor-1)
        self.assertAlmostEqual(restored.graph.get("base").volume, 24000, delta=.03)

    def test_read_version_one(self):
        trimesh.creation.box().export(self.source)
        p = Project(self.source, "mm")
        p.select_patch(2)
        target = self.root / "project.json"
        p.save(target)
        doc = json.loads(target.read_text())
        doc.update(schema_version=1, nodes=V1_NODES)
        target.write_text(json.dumps(doc))
        restored = Project.open(target)
        self.assertEqual(restored.reference, 2)
        self.assertEqual(restored.graph.get("rotation"), 0)

    def test_checkpoints_compaction_and_cache(self):
        trimesh.creation.box([4, 5, 6]).export(self.source)
        p = Project(self.source, "mm")
        for i in range(75):
            p.select_patch(i % 6)
            p.graph.get("box")
        current = p.graph.get("box")
        p.seek(74)
        p.seek(75)
        self.assertIs(current, p.graph.get("box"))
        self.assertIn(64, p.checkpoints)
        p.seek(1)  # older than the three cached boxes
        self.assertEqual(p.reference, 0)
        self.assertAlmostEqual(measure(p.graph.get("box"))[0], 120)
        p.seek(75)
        p.set_history_limit(2)
        self.assertEqual((p.cursor, len(p.commands)), (2, 2))
        p.seek(0)
        self.assertEqual(p.reference, 0)
        p.rotate(12)  # branch at the folded baseline
        target = self.root / "p.json"
        p.save(target)
        reopened = Project.open(target)
        reopened.seek(0)
        self.assertEqual((reopened.reference, reopened.history_limit), (0, 2))
        reopened.seek(1)
        self.assertEqual(reopened.graph.get("rotation"), 12)

    def test_version_two_project_with_redo(self):
        trimesh.creation.box().export(self.source)
        p = Project(self.source, "mm")
        p.select_patch(0)
        p.rotate(20)
        p.seek(1)
        target = self.root / "v2.json"
        p.save(target)
        doc = json.loads(target.read_text())
        doc["schema_version"] = 2
        for node in ("cylinders", "cylinder_groups", "cones", "cone_settings", "cone_regions", "spheres", "sphere_groups", "machined", "operations", "dimensions", "unit_rules", "edge_details", "detailed"):
            del doc["nodes"][node]
        target.write_text(json.dumps(doc))
        loaded = Project.open(target)
        self.assertEqual(loaded.reference, 0)
        loaded.seek(2)
        self.assertEqual(loaded.graph.get("rotation"), 20)

    def test_preview_edges_hide_unified_interior_and_preserve_holes(self):
        # Two triangles forming a quad with a slight fold so read_surface splits them into 2 patches.
        quad = trimesh.Trimesh(
            vertices=[[0, 0, 0], [10, 0, 0], [10, 10, 0.05], [0, 10, 0]],
            faces=[[0, 1, 2], [0, 2, 3]],
            process=False,
        )
        quad.export(self.source)
        p = Project(self.source, "mm")
        self.assertEqual(len(p.surface.areas), 2)
        self.assertEqual(len(visible_preview_edges(p.surface, p.graph.get("groups"))), 5)

        p.accept_planes([[0, 1]])
        edges_unified = visible_preview_edges(p.surface, p.graph.get("groups"))
        self.assertEqual(len(edges_unified), 4)
        self.assertEqual(len(p.surface.mesh.faces), 2)

        # Undo restores the diagonal; Redo + Save/Open hides it again.
        p.seek(p.cursor - 1)
        self.assertEqual(len(visible_preview_edges(p.surface, p.graph.get("groups"))), 5)
        p.seek(p.cursor + 1)
        target = self.root / "unified.json"
        p.save(target)
        reopened = Project.open(target)
        self.assertEqual(len(visible_preview_edges(reopened.surface, reopened.graph.get("groups"))), 4)

        # Coplanar top face around a hole: internal diagonals hidden, hole rim edges visible.
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
        from stl2step.features import preview_mesh
        plate = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 0), 20, 20, 4).Solid()
        hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 3, 4).Solid()
        pts, cells = preview_mesh(BRepAlgoAPI_Cut(plate, hole).Shape())
        plate_stl = self.root / "hole_plate.stl"
        trimesh.Trimesh(pts, cells[:, 1:]).export(plate_stl)
        surf = read_surface(plate_stl, "mm")
        edges = visible_preview_edges(surf, ())
        verts = surf.mesh.vertices[np.unique(edges)]
        top_rim = verts[(verts[:, 2] > 3.99) & (np.hypot(verts[:, 0], verts[:, 1]) < 3.1)]
        self.assertGreater(len(top_rim), 8)
