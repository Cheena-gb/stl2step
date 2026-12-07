"""A fixed-size screen-space probe for the deviation tab."""
import numpy as np
from PySide6 import QtCore, QtGui
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkSelectVisiblePoints
from vtkmodules.util.numpy_support import vtk_to_numpy


class InspectionView(QtInteractor):
    sample_requested = QtCore.Signal(object)
    radius = 24

    def __init__(self, parent):
        super().__init__(parent)
        self.samples = None
        cursor = QtGui.QPixmap(2*self.radius+3, 2*self.radius+3)
        cursor.fill(QtCore.Qt.GlobalColor.transparent)
        paint = QtGui.QPainter(cursor)
        for color, width in (("black", 3), ("white", 1)):
            paint.setPen(QtGui.QPen(QtGui.QColor(color), width))
            paint.drawEllipse(1, 1, 2*self.radius, 2*self.radius)
        paint.end()
        self.probe_cursor = QtGui.QCursor(cursor, self.radius+1, self.radius+1)

    def mousePressEvent(self, event):
        if self.samples is None or event.button() != QtCore.Qt.MouseButton.RightButton:
            return super().mousePressEvent(event)
        pos = event.position()
        width, height = self.render_window.GetSize()
        sx, sy = width/self.width(), height/self.height()
        cx, cy = pos.x()*sx, height-1-pos.y()*sy
        rx, ry = self.radius*sx, self.radius*sy
        selected = visible_circle(self.renderer, self.samples, cx, cy, rx, ry, width, height)
        self.sample_requested.emit(selected)
        event.accept()

    def mouseReleaseEvent(self, event):
        if self.samples is not None and event.button() == QtCore.Qt.MouseButton.RightButton:
            event.accept()
        else:
            super().mouseReleaseEvent(event)


def visible_circle(renderer, samples, cx, cy, rx, ry, width, height):
    visible = vtkSelectVisiblePoints()
    visible.SetRenderer(renderer)
    visible.SetInputData(samples)
    visible.SelectionWindowOn()
    visible.SetSelection(max(0, int(cx-rx)), min(width-1, int(cx+rx+1)),
                         max(0, int(cy-ry)), min(height-1, int(cy+ry+1)))
    visible.Update()
    ids = visible.GetOutput().GetPointData().GetArray("source_id")
    selected = []
    if ids is not None:
        for i in vtk_to_numpy(ids):
            renderer.SetWorldPoint(*samples.points[i], 1.)
            renderer.WorldToDisplay()
            x, y, _ = renderer.GetDisplayPoint()
            if ((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1:
                selected.append(i)
    return np.asarray(selected, dtype=int)
