import unittest

import numpy as np
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder

from stl2step.inspection import boundary_distances
from stl2step.fillets import shape_edges
from stl2step.local_inspection import signed_errors, radius_deltas


class LocalInspection(unittest.TestCase):
    def test_cylinder_wall_and_cap(self):
        shape = BRepPrimAPI_MakeCylinder(2, 5).Shape()
        points = np.array([[1.8, 0, 2], [2.6, 0, 2], [0, 0, 5.2]])
        distances = boundary_distances(points, shape)
        np.testing.assert_allclose(signed_errors(shape, points, distances), [-.2, .6, .2])
        np.testing.assert_allclose(radius_deltas(shape, points, distances), [[2., .2]])
        self.assertFalse(radius_deltas(shape, points[2:], distances[2:]))

    def test_straight_fillet_radius_offset(self):
        box = BRepPrimAPI_MakeBox(20, 16, 10).Solid()
        edge = next(e for e in shape_edges(box) if abs(e.direction[0]) > .99
                    and e.start[1] < 1 and e.start[2] > 9)
        builder = BRepFilletAPI_MakeFillet(box)
        builder.Add(2., edge.edge)
        builder.Build()
        shape = builder.Shape()
        points = np.array([[10., 2.-1.8/np.sqrt(2), 8.+1.8/np.sqrt(2)]])
        distances = boundary_distances(points, shape)
        np.testing.assert_allclose(signed_errors(shape, points, distances), [-.2])
        np.testing.assert_allclose(radius_deltas(shape, points, distances), [[2., -.2]])
