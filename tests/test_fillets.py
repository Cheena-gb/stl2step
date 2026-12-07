from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from stl2step.base import reconstruct_base
from stl2step.cylinders import Cylinder
from stl2step.faceted import build_solid, measure
from stl2step.features import export_features, preview_mesh, surface_types
from stl2step.fillets import (
    EdgeCandidate, adjust_edge_detail, apply_edge_details, detect_edge_candidates,
    grid_candidates_for, round_base_offsets, round_to_design_grid,
    select_operation_order, shape_edges, snap_edge_candidate,
)
from stl2step.inspection import boundary_distances
from stl2step.project import Project


def _one_solid(shape):
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    solid = TopoDS.Solid_s(exp.Current())
    exp.Next()
    assert not exp.More()
    return solid


def _rotated_box_with_fillet_and_chamfer(path):
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 16, 10).Solid()
    edges = shape_edges(box)
    # Pick two non-adjacent X-parallel edges of length 20: (y=0,z=10) and (y=16,z=0).
    x_edges = [e for e in edges if abs(e.direction[0]) > 0.99]
    fillet_edge = next(e for e in x_edges if e.start[1] < 1 and e.start[2] > 9)
    chamfer_edge = next(e for e in x_edges if e.start[1] > 15 and e.start[2] < 1)

    f = BRepFilletAPI_MakeFillet(box)
    f.Add(2.0, fillet_edge.edge)
    f.Build()
    part = _one_solid(f.Shape())

    # Re-find the chamfer edge on the filleted solid.
    c_edge = next(e.edge for e in shape_edges(part)
                  if abs(e.direction[0]) > 0.99 and e.start[1] > 15 and e.start[2] < 1)
    c = BRepFilletAPI_MakeChamfer(part)
    c.Add(1.5, c_edge)
    c.Build()
    part = _one_solid(c.Shape())

    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 2, 3)), 0.45)
    trsf.SetTranslationPart(gp_Vec(12, -7, 5))
    moved = _one_solid(BRepBuilderAPI_Transform(part, trsf, True).Shape())

    points, cells = preview_mesh(moved)
    mesh = trimesh.Trimesh(points, cells[:, 1:])
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.export(path)
    return Project(path, "mm")


class EdgeDetailsTest(unittest.TestCase):
    def test_distinguish_and_build_fillet_and_chamfer(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p = _rotated_box_with_fillet_and_chamfer(tmp_dir / "part.stl")
            index = p.graph.get("plane_index")
            # The 6 outer box faces are the largest patches (area >= 120 mm²).
            sides = [i for i, patch in enumerate(index.patches) if patch.area > 120]
            self.assertEqual(len(sides), 6)
            p.select_patch(sides[0])
            p.accept_planes([[s] for s in sides])
            p.set_base(100, [[i, 0.0] for i in range(1, 6)])
            base_solid = build_solid(p.graph.get("base"))

            available = sorted(set(range(len(index.cells))) - set(sides))
            candidates = detect_edge_candidates(index, base_solid, available)
            self.assertEqual(len(candidates), 2)
            by_kind = {c.kind: c for c in candidates}
            self.assertIn("fillet", by_kind)
            self.assertIn("chamfer", by_kind)
            self.assertAlmostEqual(by_kind["fillet"].radius, 2.0, places=3)
            self.assertAlmostEqual(by_kind["chamfer"].width, 1.5 * np.sqrt(2), places=3)
            self.assertAlmostEqual(by_kind["chamfer"].distance1, 1.5, places=3)
            self.assertAlmostEqual(by_kind["chamfer"].distance2, 1.5, places=3)

            built = apply_edge_details(base_solid, candidates)
            self.assertEqual(len(built.succeeded), 2)
            self.assertEqual(len(built.failed), 0)

            restored = export_features(built.shape, tmp_dir / "out.step")
            types = surface_types(restored)
            self.assertEqual(types[GeomAbs_Cylinder], 1)
            self.assertEqual(types[GeomAbs_Plane], 7)
            expected_volume = 20 * 16 * 10 - 20 * (1.5 ** 2 / 2) - 20 * (2.0 ** 2 * (1 - np.pi / 4))
            self.assertAlmostEqual(measure(restored)[0], expected_volume, delta=0.002)

    def test_unknown_and_g2_fallback_to_g1_and_record_failures(self):
        box = BRepPrimAPI_MakeBox(10, 10, 10).Solid()
        edges = [e for e in shape_edges(box) if abs(e.direction[0]) > 0.99]
        specs = [
            EdgeCandidate(edge_index=edges[0].index, kind="g2", patches=(),
                          applied_kind="g1_fillet", radius=1.0),
            EdgeCandidate(edge_index=edges[1].index, kind="unknown", patches=(),
                          applied_kind="g1_fillet", radius=0.8),
            # Impossible radius on a 10x10x10 box -> must fail and record edge_index.
            EdgeCandidate(edge_index=edges[2].index, kind="fillet", patches=(),
                          applied_kind="g1_fillet", radius=50.0),
            EdgeCandidate(edge_index=edges[3].index, kind="chamfer", patches=(),
                          applied_kind="chamfer", width=1.0 * np.sqrt(2)),
        ]
        built = apply_edge_details(box, specs)
        self.assertEqual(len(built.succeeded), 3)
        self.assertEqual(len(built.failed), 1)
        self.assertEqual(built.failed[0].edge_index, edges[2].index)
        self.assertIn("失敗", built.failed[0].error)

        by_idx = {r.edge_index: r for r in built.results}
        self.assertEqual(by_idx[edges[0].index].applied_kind, "g1_fillet")
        self.assertIsNotNone(by_idx[edges[0].index].fallback_reason)
        self.assertEqual(by_idx[edges[1].index].applied_kind, "g1_fillet")
        self.assertIsNotNone(by_idx[edges[1].index].fallback_reason)
        self.assertEqual(by_idx[edges[3].index].applied_kind, "chamfer")

        types = surface_types(built.shape)
        self.assertEqual(types[GeomAbs_Cylinder], 2)
        self.assertEqual(types[GeomAbs_Plane], 7)

    def test_grid_snap_mm_and_inch_local_rms(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p = _rotated_box_with_fillet_and_chamfer(tmp_dir / "part.stl")
            index = p.graph.get("plane_index")
            sides = [i for i, patch in enumerate(index.patches) if patch.area > 120]
            p.select_patch(sides[0])
            p.accept_planes([[s] for s in sides])
            p.set_base(100, [[i, 0.0] for i in range(1, 6)])
            base_solid = build_solid(p.graph.get("base"))
            available = sorted(set(range(len(index.cells))) - set(sides))
            candidates = detect_edge_candidates(index, base_solid, available)
            by_kind = {c.kind: c for c in candidates}

            snapped_fillet, f_sel = snap_edge_candidate(index, base_solid, by_kind["fillet"], unit="mm")
            self.assertAlmostEqual(snapped_fillet.radius, 2.0, places=6)
            self.assertAlmostEqual(f_sel.selected_pitch, 1.0, places=6)
            self.assertLess(f_sel.selected_rms, 5e-3)

            snapped_chamfer, c_sel = snap_edge_candidate(index, base_solid, by_kind["chamfer"], unit="mm")
            self.assertAlmostEqual(snapped_chamfer.distance1, 1.5, places=6)
            self.assertAlmostEqual(c_sel.selected_pitch, 0.5, places=6)
            self.assertLess(c_sel.selected_rms, 1e-3)

            # Custom grid & coarse-grid preference on ties.
            custom_cands = grid_candidates_for(1.005, steps=(1.0, 0.01))
            self.assertTrue(any(abs(v - 1.0) < 1e-9 and abs(pitch - 1.0) < 1e-9 for v, pitch in custom_cands))
            with self.assertRaises(ValueError):
                grid_candidates_for(1.0, steps=(0.0,))

            # Imperial 1/16 inch fillet on a 10x10x10 box.
            box = BRepPrimAPI_MakeBox(10, 10, 10).Solid()
            target_edge = shape_edges(box)[0]
            f = BRepFilletAPI_MakeFillet(box)
            f.Add(25.4 / 16, target_edge.edge)
            f.Build()
            pts, cells = preview_mesh(_one_solid(f.Shape()))
            mesh = trimesh.Trimesh(pts, cells[:, 1:])
            mesh.update_faces(mesh.nondegenerate_faces())
            inch_stl = tmp_dir / "inch_fillet.stl"
            mesh.export(inch_stl)
            p_inch = Project(inch_stl, "mm")
            idx_inch = p_inch.graph.get("plane_index")
            box_sides = [i for i, patch in enumerate(idx_inch.patches) if patch.area > 50]
            avail_inch = sorted(set(range(len(idx_inch.cells))) - set(box_sides))
            inch_cands = detect_edge_candidates(idx_inch, box, avail_inch)
            self.assertEqual(len(inch_cands), 1)
            snapped_inch, i_sel = snap_edge_candidate(idx_inch, box, inch_cands[0], unit="inch")
            self.assertAlmostEqual(snapped_inch.radius, 25.4 / 16, places=6)
            self.assertAlmostEqual(i_sel.selected_pitch, 25.4 / 16, places=6)
            self.assertLess(i_sel.selected_rms, 5e-3)

    def test_operation_order_feature_and_model_modes(self):
        box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 16, 10).Solid()
        edges = shape_edges(box)
        fillet_edge = next(e for e in edges
                           if abs(e.direction[0]) > 0.99 and e.start[1] < 1 and e.start[2] > 9)
        chamfer_edge = next(e for e in edges
                            if abs(e.direction[0]) > 0.99 and e.start[1] > 15 and e.start[2] < 1)

        # Ground truth: fillet R=3.0 first, then cut a hole that overlaps the fillet band.
        f = BRepFilletAPI_MakeFillet(box)
        f.Add(3.0, fillet_edge.edge)
        f.Build()
        true_shape = _one_solid(f.Shape())
        hole_tool = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(10, 2.5, 0), gp_Dir(0, 0, 1)), 2.0, 10.0,
        ).Solid()
        true_shape = _one_solid(BRepAlgoAPI_Cut(true_shape, hole_tool).Shape())
        c_edge = next(e.edge for e in shape_edges(true_shape)
                      if abs(e.direction[0]) > 0.99 and e.start[1] > 15 and e.start[2] < 1)
        c = BRepFilletAPI_MakeChamfer(true_shape)
        c.Add(1.5, c_edge)
        c.Build()
        true_shape = _one_solid(c.Shape())

        pts, cells = preview_mesh(true_shape)
        vertices = np.unique(pts[cells[:, 1:].ravel()], axis=0)
        cyl = Cylinder(
            patches=(0,), centre=np.array([10.0, 2.5, 5.0]), axis=np.array([0.0, 0.0, 1.0]),
            radius=2.0, height=10.0, coverage=360.0, radial_rms=0.0, radial_max=0.0, inward=True,
        )
        edge_cands = [
            EdgeCandidate(edge_index=fillet_edge.index, kind="fillet", patches=(),
                          applied_kind="g1_fillet", radius=3.0),
            EdgeCandidate(edge_index=chamfer_edge.index, kind="chamfer", patches=(),
                          applied_kind="chamfer", distance1=1.5, distance2=1.5),
        ]
        ops = [("cut", "cylinders", 0)]

        feat_res = select_operation_order(
            box, [cyl], [], [], ops, edge_cands, vertices, tolerance=0.05, mode="feature",
        )
        self.assertEqual(feat_res.mode, "feature")
        self.assertEqual(len(feat_res.trials), 4)
        self.assertEqual(feat_res.placements[0], "before")
        self.assertEqual(feat_res.matched, len(vertices))

        model_res = select_operation_order(
            box, [cyl], [], [], ops, edge_cands, vertices, tolerance=0.05, mode="model",
        )
        self.assertEqual(model_res.mode, "model")
        self.assertEqual(len(model_res.trials), 2)
        self.assertEqual(model_res.placements, ("before", "before"))
        self.assertEqual(model_res.matched, len(vertices))

        with self.assertRaises(ValueError):
            select_operation_order(
                box, [cyl], [], [], ops, edge_cands, vertices, tolerance=0.05, mode="invalid",
            )

    def test_manual_adjustment_unit_rounding_and_project_propagation(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p = _rotated_box_with_fillet_and_chamfer(tmp_dir / "part.stl")
            index = p.graph.get("plane_index")
            sides = [i for i, patch in enumerate(index.patches) if patch.area > 120]
            p.select_patch(sides[0])
            p.accept_planes([[s] for s in sides])
            # Slightly perturb one outer plane by -0.03 mm and round back to 0.1 mm grid.
            entries = [[i, -0.03 if i == 1 else 0.0] for i in range(1, 6)]
            p.set_base(100, entries)
            rounded_sel = round_base_offsets(
                index, p.reference, p.graph.get("planes"), p.graph.get("base_selection"),
                unit_rules=("mm", ()),
            )
            p.set_base(*rounded_sel)
            base_solid = build_solid(p.graph.get("base"))
            available = sorted(set(range(len(index.cells))) - set(sides))
            cands = {c.kind: c for c in detect_edge_candidates(index, base_solid, available)}

            # Manual adjustment + grid rounding.
            adj_fillet = adjust_edge_detail(
                cands["fillet"], kind="fillet", radius=2.04, unit="mm", round_to_grid=True,
            )
            self.assertAlmostEqual(adj_fillet.radius, 2.0, places=6)
            adj_chamfer = adjust_edge_detail(
                cands["chamfer"], kind="chamfer", distance1=1.53, unit="inch", round_to_grid=True,
            )
            self.assertAlmostEqual(adj_chamfer.distance1, round_to_design_grid(1.53, "inch"), places=6)

            # Propagate overridden edge_details through Project v7 save/open, rebuild, inspection, export.
            p.set_edge_details([
                [adj_fillet.edge_index, "fillet", 2.5, None, None, None, "after"],
                [adj_chamfer.edge_index, "chamfer", None, 1.5, 1.5, None, "after"],
            ])
            json_path = tmp_dir / "part.json"
            p.save(json_path)
            reopened = Project.open(json_path)
            detailed = reopened.graph.get("detailed")
            self.assertFalse(detailed.failed)
            restored = export_features(detailed.shape, tmp_dir / "overridden.step")
            types = surface_types(restored)
            self.assertEqual(types[GeomAbs_Cylinder], 1)
            self.assertEqual(types[GeomAbs_Plane], 7)
            # Overriding fillet radius from 2.0 to 2.5 must show measurable deviation on fillet vertices.
            fillet_cells = np.concatenate([index.cells[patch] for patch in cands["fillet"].patches])
            fillet_verts = index.surface.mesh.vertices[np.unique(index.surface.mesh.faces[fillet_cells])]
            self.assertGreater(float(boundary_distances(fillet_verts, detailed.shape).max()), 0.1)

            # Verify initial UI excludes G2 and rounds to selected unit.
            import os
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6 import QtWidgets as qt
            from stl2step.fillet_dialog import DETAIL_KINDS, EdgeDetailDialog
            app = qt.QApplication.instance() or qt.QApplication([])
            dlg = EdgeDetailDialog(None, reopened.graph.get("edge_details"), unit="mm")
            kind_box = dlg.table.cellWidget(0, 1)
            items = [kind_box.itemText(i) for i in range(kind_box.count())]
            self.assertEqual(len(DETAIL_KINDS), 2)
            self.assertFalse(any("G2" in text for text in items))
            dlg.table.cellWidget(0, 2).setValue(2.04)
            dlg.round_all()
            self.assertAlmostEqual(dlg.details()[0][2], 2.0, places=6)
            dlg.close()
