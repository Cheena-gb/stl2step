"""Local signed errors at visible STL vertices, measured against a solid boundary."""
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_OUT, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt

from .inspection import boundary_distances


def signed_errors(shape, points, distances):
    solids = TopExp_Explorer(shape, TopAbs_SOLID)
    if not solids.More():
        raise ValueError("符号付き検査には閉じたソリッドが必要です。")
    classifier = BRepClass3d_SolidClassifier(solids.Current())
    solids.Next()
    if solids.More():
        raise ValueError("局所検査は単一ソリッドを対象にします。")
    signed = distances.copy()
    for i, point in enumerate(points):
        classifier.Perform(gp_Pnt(*point), 1e-7)
        state = classifier.State()
        if state == TopAbs_IN:
            signed[i] *= -1
        elif state == TopAbs_ON:
            signed[i] = 0
        elif state != TopAbs_OUT:
            raise ValueError("内外を判定できない頂点があります。")
    return signed


def radius_deltas(shape, points, distances):
    """Mean radial offset relative to each trimmed cylindrical face (including straight fillets)."""
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    result = []
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        faces.Next()
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        axis = np.array(cylinder.Axis().Direction().Coord())
        xyz = points - cylinder.Location().Coord()
        radii = np.linalg.norm(np.cross(xyz, axis), axis=1)
        delta = radii - cylinder.Radius()
        # Only attribute a sample to a wall if its radial projection reaches
        # the trimmed face and that face is a closest boundary of the model.
        near = np.flatnonzero(np.isclose(abs(delta), distances, atol=1e-6, rtol=0))
        if len(near):
            local = boundary_distances(points[near], face)
            on_wall = np.isclose(local, distances[near], atol=1e-6, rtol=0)
            if on_wall.any():
                result.append((cylinder.Radius(), float(delta[near[on_wall]].mean())))
    return result
