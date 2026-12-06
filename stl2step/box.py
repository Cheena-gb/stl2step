"""Reconstruct a solid when the input has exactly six rectangular planar sides."""
import numpy as np
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from .mesh import Surface


def reconstruct_box(surface: Surface, reference: int):
    mesh = surface.mesh
    if len(surface.areas) != 6 or not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("直方体の変換には、6つの面片からなる閉じたSTLが必要です。")
    if reference is None or not 0 <= reference < len(surface.areas):
        raise ValueError("基準面を選択してください。")
    normals = np.array([
        np.average(mesh.face_normals[surface.patch_ids == i], axis=0,
                   weights=mesh.area_faces[surface.patch_ids == i])
        for i in range(6)
    ])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    z = normals[reference]
    candidate = normals[np.argmin(np.abs(normals @ z))]
    y = np.cross(z, candidate)
    if np.linalg.norm(y) < 0.99:
        raise ValueError("直交する側面を検出できません。")
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    frame = np.column_stack((x, y, z))
    # Centre locally before projecting to preserve accuracy for translated meshes.
    centre = mesh.vertices.mean(axis=0)
    coords = (mesh.vertices - centre) @ frame
    low, high = coords.min(axis=0), coords.max(axis=0)
    lengths = high - low
    tolerance = max(mesh.scale * 1e-6, 1e-10)
    sides = set()
    for i, normal in enumerate(normals):
        components = normal @ frame
        axis = int(np.argmax(np.abs(components)))
        positions = coords[mesh.faces[surface.patch_ids == i], axis]
        for side, limit in enumerate((low[axis], high[axis])):
            if np.max(np.abs(positions - limit)) <= tolerance:
                sides.add((axis, side))
                break
    if len(sides) != 6 or not np.isclose(abs(mesh.volume), np.prod(lengths), rtol=1e-5, atol=0):
        raise ValueError("6面が直方体の境界に一致しません。")
    placement = gp_Ax2(gp_Pnt(*(centre + frame @ low)), gp_Dir(*z), gp_Dir(*x))
    return BRepPrimAPI_MakeBox(placement, *lengths).Solid()
