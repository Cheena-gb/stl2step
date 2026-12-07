"""Single-shell, planar B-rep export for CAD-derived STL cases."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeShapeOnMesh,
    BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeWire,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.Poly import Poly_Triangle, Poly_Triangulation
from OCP.ShapeFix import ShapeFix_Shape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shell
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

from .repair import repair_small_defects
from .step import write_step


def restore_omitted_faces(compound, shell, builder, vertices, faces, missing):
    """OCCT can skip near-collinear facets. Reuse boundary edges and the input plane."""
    links = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(compound, TopAbs_EDGE, TopAbs_FACE, links)
    vertex_ids = {tuple(point): idx for idx, point in enumerate(vertices)}
    boundary = {}
    for i in range(1, links.Extent() + 1):
        if links.FindFromIndex(i).Size() != 1:
            continue
        edge = TopoDS.Edge_s(links.FindKey(i))
        start = vertex_ids[BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge, True)).Coord()]
        end = vertex_ids[BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge, True)).Coord()]
        boundary[start, end] = edge
        boundary[end, start] = TopoDS.Edge_s(edge.Reversed())
    restored = 0
    for a, b, c in faces:
        keys = [(a, b), (b, c), (c, a)]
        if all(k in boundary for k in keys):
            wire = BRepBuilderAPI_MakeWire(*(boundary[k] for k in keys)).Wire()
            normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            plane = gp_Pln(gp_Pnt(*vertices[a]), gp_Dir(*normal))
            face = BRepBuilderAPI_MakeFace(plane, wire, True).Face()
            builder.Add(shell, face)
            restored += 1
    if restored != missing:
        raise ValueError("欠落した三角形を共有辺から再構成できません。")


def build_solid(mesh):
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("境界辺、共有過多の辺、または面の向きの不整合があります。")
    a, b = mesh.face_adjacency.T
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(len(mesh.faces), len(mesh.faces)))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("この出力は1個の連結した閉じた殻に対応しています。")
    if not np.isfinite(mesh.volume) or mesh.volume == 0:
        raise ValueError("メッシュの体積が無効です。")
    faces = mesh.faces if mesh.volume > 0 else mesh.faces[:, ::-1]
    triangulation = Poly_Triangulation(len(mesh.vertices), len(faces), False)
    for index, point in enumerate(mesh.vertices, 1):
        triangulation.SetNode(index, gp_Pnt(*point))
    for index, face in enumerate(faces + 1, 1):
        triangulation.SetTriangle(index, Poly_Triangle(*face))
    compound = BRepBuilderAPI_MakeShapeOnMesh(triangulation).Shape()
    shell = TopoDS_Shell()
    builder = BRep_Builder()
    builder.MakeShell(shell)
    explorer = TopExp_Explorer(compound, TopAbs_FACE)
    face_count = 0
    while explorer.More():
        face_count += 1
        builder.Add(shell, explorer.Current())
        explorer.Next()
    if face_count != len(faces):
        restore_omitted_faces(compound, shell, builder, mesh.vertices, faces, len(faces) - face_count)
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    if not BRepCheck_Analyzer(solid).IsValid():
        raise ValueError("三角形から有効なソリッドを構築できません。")
    unify = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
    unify.SetAngularTolerance(np.deg2rad(0.1))
    unify.SetLinearTolerance(max(float(mesh.scale) * 1e-6, 1e-10))
    unify.Build()
    merged = unify.Shape()
    if not merged.IsNull():
        fix = ShapeFix_Shape(merged)
        fix.Perform()
        fixed = fix.Shape()
        if not fixed.IsNull() and fixed.ShapeType() == TopAbs_SOLID and BRepCheck_Analyzer(fixed).IsValid():
            return fixed
    fallback = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
    fallback.Build()
    merged = fallback.Shape()
    if not merged.IsNull() and merged.ShapeType() == TopAbs_SOLID and BRepCheck_Analyzer(merged).IsValid():
        return merged
    return solid


def measure(shape):
    if shape.ShapeType() != TopAbs_SOLID:
        raise ValueError("STEPの再読込結果が単一ソリッドではありません。")
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, bounds, False, False)
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    faces = 0
    while explorer.More():
        faces += 1
        explorer.Next()
    return props.Mass(), np.array(bounds.Get()).reshape(2, 3), faces


def export_faceted(surface, target: Path, repair=False):
    mesh = surface.mesh
    note = "修復なし"
    if repair:
        mesh, note = repair_small_defects(mesh)
    solid = build_solid(mesh)
    volume = abs(mesh.volume)

    def verify(shape):
        measured, bounds, _ = measure(shape)
        if (not np.isclose(measured, volume, rtol=1e-5, atol=1e-9)
                or not np.allclose(bounds, mesh.bounds, rtol=0, atol=1e-4)):
            raise ValueError("STEP再読込後の体積または座標範囲がメッシュと一致しません。")

    verified = write_step(solid, target, verify=verify)
    return measure(verified), note
