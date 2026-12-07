"""Report accuracy at source vertices, with a live tolerance control."""
from PySide6 import QtWidgets as qt
from PySide6.QtCore import Qt

from .inspection import matched_count, region_stats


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
