"""Apply explicitly selected analytic tools to one convex base solid."""
from collections import Counter

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopTools import TopTools_ListOfShape
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from .faceted import build_solid, measure
from .step import write_step


def primitive(kind, feature):
    if kind == "spheres":
        return BRepPrimAPI_MakeSphere(gp_Pnt(*feature.centre), feature.radius).Solid()
    origin = feature.centre - feature.axis * feature.height / 2
    placement = gp_Ax2(gp_Pnt(*origin), gp_Dir(*feature.axis))
    if kind == "cones" and feature.kind == "円錐":
        return BRepPrimAPI_MakeCone(placement, feature.small_radius, feature.large_radius,
                                    feature.height).Solid()
    radius = feature.mean_radius if kind == "cones" else feature.radius
    return BRepPrimAPI_MakeCylinder(placement, radius, feature.height).Solid()


def apply_operations(solid, cylinders, cones, spheres, operations):
    """Apply boolean cut/fuse operations in sequence to an existing valid solid."""
    entities = {"cylinders": cylinders, "cones": cones, "spheres": spheres}
    scale = float(np.linalg.norm(np.ptp(measure(solid)[1], axis=0)))
    volume = measure(solid)[0]
    for number, (mode, kind, index) in enumerate(operations, 1):
        tool = primitive(kind, entities[kind][index])
        operation = BRepAlgoAPI_Cut() if mode == "cut" else BRepAlgoAPI_Fuse()
        arguments, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
        arguments.Append(solid)
        tools.Append(tool)
        operation.SetArguments(arguments)
        operation.SetTools(tools)
        # Independent fits of matching STL rims differ at float32 precision.
        operation.SetFuzzyValue(float(np.clip(scale * 4e-7, 1e-7, 1e-4)))
        operation.SetNonDestructive(True)
        operation.Build()
        if not operation.IsDone():
            raise ValueError(f"加工 {number} のブーリアン演算に失敗しました。")
        result = operation.Shape()
        if result.IsNull():
            raise ValueError(f"加工 {number} で形状が消失しました。")
        parts = TopExp_Explorer(result, TopAbs_SOLID)
        if not parts.More():
            raise ValueError(f"加工 {number} の結果にソリッドがありません。")
        solid = TopoDS.Solid_s(parts.Current())
        parts.Next()
        if parts.More() or not BRepCheck_Analyzer(solid).IsValid():
            raise ValueError(f"加工 {number} で単一の有効なソリッドを維持できません。")
        new_volume = measure(solid)[0]
        change = volume - new_volume if mode == "cut" else new_volume - volume
        if change <= max(1e-10, volume*1e-12):
            raise ValueError(f"加工 {number} で体積が変化しません。位置と加工方法を確認してください。")
        volume = new_volume
    return solid


def construct(base, cylinders, cones, spheres, operations):
    return apply_operations(build_solid(base), cylinders, cones, spheres, operations)


def surface_types(shape):
    counts = Counter()
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        counts[BRepAdaptor_Surface(TopoDS.Face_s(faces.Current())).GetType()] += 1
        faces.Next()
    return counts


def export_features(shape, path):
    volume, bounds, _ = measure(shape)
    types = surface_types(shape)

    def verify(restored):
        actual, box, _ = measure(restored)
        if (not np.isclose(actual, volume, rtol=1e-7, atol=1e-9)
                or not np.allclose(box, bounds, rtol=0, atol=1e-4)
                or types != surface_types(restored)):
            raise ValueError("STEP再読込後の寸法・体積または曲面の種類が一致しません。")
    return write_step(shape, path, verify=verify)


def preview_mesh(shape):
    mesher = BRepMesh_IncrementalMesh(shape, .05, False, .2, False)
    if not mesher.IsDone():
        raise ValueError("加工結果を表示用に分割できません。")
    points = []
    cells = []
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            raise ValueError("加工結果に表示できない面があります。")
        transform = location.Transformation()
        offset = len(points) - 1
        points.extend(mesh.Node(i).Transformed(transform).Coord() for i in range(1, mesh.NbNodes()+1))
        for i in range(1, mesh.NbTriangles()+1):
            a, b, c = mesh.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            cells.append((3, offset+a, offset+b, offset+c))
        faces.Next()
    return np.asarray(points), np.asarray(cells)
