"""Edit G1 fillet and chamfer kinds/dimensions without exposing G2 in initial UI."""
from PySide6 import QtCore, QtWidgets as qt

from .fillets import round_to_design_grid


DETAIL_KINDS = (("G1フィレット", "fillet"), ("面取り", "chamfer"))


class EdgeDetailDialog(qt.QDialog):
    """Modal editor for edge detail kind (G1 fillet / chamfer) and dimensions."""

    def __init__(self, parent, details, unit="mm", enabled=None, preview=None):
        super().__init__(parent)
        self.setWindowTitle("G1フィレット・面取りの調整")
        self.original = details
        self.unit = unit
        layout = qt.QVBoxLayout(self)
        info = qt.QLabel("辺番号を選んで対象を確認し、加工する辺にチェックを付けてください。")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.table = qt.QTableWidget(len(details), 5)
        self.table.setHorizontalHeaderLabels(["採用／辺番号", "種類", "半径／距離1 (mm)", "加工順", "距離2 (mm)"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)

        for row, entry in enumerate(details):
            edge_idx, kind, radius, d1, _d2, _width, order = entry
            idx_item = qt.QTableWidgetItem(str(edge_idx))
            idx_item.setFlags(idx_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            idx_item.setCheckState(QtCore.Qt.CheckState.Checked if enabled is None or edge_idx in enabled
                                   else QtCore.Qt.CheckState.Unchecked)
            if kind in ("unknown", "g2"):
                idx_item.setToolTip("G1フィレットとして試行する候補")
            self.table.setItem(row, 0, idx_item)

            kind_box = qt.QComboBox()
            for label, code in DETAIL_KINDS:
                kind_box.addItem(label, code)
            target_kind = "chamfer" if kind == "chamfer" else "fillet"
            kind_box.setCurrentIndex(1 if target_kind == "chamfer" else 0)
            self.table.setCellWidget(row, 1, kind_box)

            dim_spin = qt.QDoubleSpinBox()
            dim_spin.setRange(0.001, 10000.0)
            dim_spin.setDecimals(8)
            dim_spin.setValue(float(d1 if target_kind == "chamfer" and d1 is not None else (radius or 1.0)))
            self.table.setCellWidget(row, 2, dim_spin)

            second = qt.QDoubleSpinBox()
            second.setDecimals(8)
            second.setRange(dim_spin.minimum(), dim_spin.maximum())
            second.setValue(float(_d2 or dim_spin.value()))
            second.setEnabled(target_kind == "chamfer")
            kind_box.currentIndexChanged.connect(lambda i, field=second: field.setEnabled(i == 1))
            self.table.setCellWidget(row, 4, second)

            order_box = qt.QComboBox()
            order_box.addItem("穴加工の前", "before")
            order_box.addItem("穴加工の後", "after")
            order_box.setCurrentIndex(0 if order == "before" else 1)
            self.table.setCellWidget(row, 3, order_box)

        if preview is not None:
            self.table.currentCellChanged.connect(
                lambda row, *_: preview(details[row][0]) if row >= 0 else None)
            self.table.setCurrentCell(0, 0)
        self.table.resizeColumnsToContents()
        round_btn = qt.QPushButton(f"設計単位（{unit}）の格子に丸める")
        round_btn.clicked.connect(self.round_all)
        layout.addWidget(round_btn)

        buttons = qt.QDialogButtonBox(
            qt.QDialogButtonBox.StandardButton.Ok | qt.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(740, 360)

    def round_all(self):
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).checkState() == QtCore.Qt.CheckState.Checked:
                for col in (2, 4):
                    spin = self.table.cellWidget(row, col)
                    if spin.isEnabled():
                        spin.setValue(round_to_design_grid(spin.value(), unit=self.unit))

    def details(self):
        result = []
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).checkState() != QtCore.Qt.CheckState.Checked:
                continue
            edge_idx = int(self.table.item(row, 0).text())
            kind = self.table.cellWidget(row, 1).currentData()
            val = float(self.table.cellWidget(row, 2).value())
            order = self.table.cellWidget(row, 3).currentData()
            old = self.original[row]
            original_kind = "chamfer" if old[1] == "chamfer" else "fillet"
            initial = float((old[3] if original_kind == "chamfer" else old[2]) or 1.)
            second = self.table.cellWidget(row, 4).value()
            if (kind == original_kind and val == round(initial, 8)
                    and (kind != "chamfer" or second == round(old[4] or initial, 8))):
                result.append([*old[:6], order])
            elif kind == "chamfer":
                result.append([edge_idx, "chamfer", None, val, second, None, order])
            else:
                result.append([edge_idx, "fillet", val, None, None, None, order])
        return result


def edit_edge_details(parent, details, unit="mm"):
    dialog = EdgeDetailDialog(parent, details, unit=unit)
    if dialog.exec():
        return dialog.details()
    return None
