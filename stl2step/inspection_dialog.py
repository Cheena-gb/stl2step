"""Report accuracy at source vertices, with a live tolerance control."""
from PySide6 import QtCore, QtGui, QtWidgets as qt
from PySide6.QtCore import Qt

from .inspection import deviation_histogram, matched_count, region_stats


class HistogramWidget(qt.QWidget):
    """Draw vertex-to-boundary deviation distribution and tolerance threshold."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._data = None

    def clear_data(self):
        self._data = None
        self.update()

    def set_data(self, distances, tolerance):
        self._data = (*deviation_histogram(distances, tolerance), float(tolerance))
        self.update()

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        if self._data is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "偏差検査を実行するとヒストグラムを表示します")
            return
        counts, edges, _matched, _total, _rate, tolerance = self._data
        rect = self.rect().adjusted(12, 12, -12, -24)
        if rect.width() <= 0 or rect.height() <= 0 or not len(counts):
            return
        peak = max(int(counts.max()), 1)
        span = max(float(edges[-1] - edges[0]), 1e-12)
        bar_w = rect.width() / len(counts)
        for i, count in enumerate(counts):
            h = rect.height() * int(count) / peak
            x = rect.left() + i * bar_w
            y = rect.bottom() - h
            color = QtGui.QColor("#2b8cbe") if edges[i + 1] <= tolerance else QtGui.QColor("#e34a33")
            painter.fillRect(QtCore.QRectF(x, y, max(bar_w - 1, 1.0), h), color)
        if edges[0] <= tolerance <= edges[-1]:
            tx = rect.left() + rect.width() * (tolerance - edges[0]) / span
            painter.setPen(QtGui.QPen(QtGui.QColor("#fdae61"), 2, Qt.PenStyle.DashLine))
            painter.drawLine(QtCore.QLineF(tx, rect.top(), tx, rect.bottom()))
        painter.setPen(self.palette().text().color())
        painter.drawText(rect.left(), self.height() - 6, f"{edges[0]:.4g} mm")
        painter.drawText(rect.right() - 70, self.height() - 6, f"{edges[-1]:.4g} mm")


def show_report(parent, distances, regions, estimated, reason, saved, target):
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("再構成形状と元STLの一致率")
    layout = qt.QVBoxLayout(dialog)
    heading = qt.QLabel()
    heading.setTextFormat(Qt.TextFormat.PlainText)
    heading.setText(f"比較対象  {target}\n元STLの重複を除いた各頂点から、対象の境界面までの最短距離を測定。")
    layout.addWidget(heading)
    layout.addWidget(qt.QLabel(f"自動許容値  {estimated:.6g} mm　　{reason}"))
    form = qt.QFormLayout()
    layout.addLayout(form)
    manual = qt.QCheckBox("許容誤差を手動指定")
    manual.setChecked(saved is not None)
    spin = qt.QDoubleSpinBox()
    spin.setDecimals(10)
    spin.setRange(0, max(1e9, estimated, saved or 0.))
    spin.setSuffix(" mm")
    spin.setValue(estimated if saved is None else saved)
    spin.setEnabled(manual.isChecked())
    form.addRow(manual, spin)
    result = qt.QLabel()
    layout.addWidget(result)

    def update():
        spin.setEnabled(manual.isChecked())
        tolerance = spin.value() if manual.isChecked() else estimated
        count = matched_count(distances, tolerance)
        result.setText(f"一致率  {100*count/len(distances):.3f}%　　許容内  {count} / {len(distances)} 頂点"
                       f"　　最大偏差  {distances.max():.6g} mm")

    manual.toggled.connect(update)
    spin.valueChanged.connect(update)
    update()
    layout.addWidget(qt.QLabel("領域別の偏差 (mm)　　突出分は各頂点で基準を超えた量の平均"))
    table = qt.QTableWidget(len(regions), 6)
    table.setHorizontalHeaderLabels(["領域", "頂点数", "基準", "突出分の平均", "距離のRMS", "最大距離"])
    table.setEditTriggers(qt.QAbstractItemView.EditTrigger.NoEditTriggers)
    for row, region in enumerate(regions):
        values = (region.label, str(len(region.vertices)), f"{region.allowance:.6g}",
                  *(f"{x:.6g}" for x in region_stats(distances, region)))
        for column, value in enumerate(values):
            table.setItem(row, column, qt.QTableWidgetItem(value))
    table.resizeColumnsToContents()
    layout.addWidget(table)
    buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok |
                                  qt.QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.resize(710, 400)
    accepted = bool(dialog.exec())
    return accepted, spin.value() if manual.isChecked() else None
