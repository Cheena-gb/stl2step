"""Edit G1 fillet and chamfer kinds/dimensions without exposing G2 in initial UI."""
from PySide6 import QtCore, QtWidgets as qt

from .fillets import round_to_design_grid


DETAIL_KINDS = (("G1フィレット", "fillet"), ("面取り", "chamfer"))


class EdgeDetailDialog(qt.QDialog):
    """Modal editor for edge detail kind (G1 fillet / chamfer) and dimensions."""

    def __init__(self, parent, details, unit="mm"):
        super().__init__(parent)
        self.setWindowTitle("G1フィレット・面取りの調整")
        self.unit = unit
        layout = qt.QVBoxLayout(self)
        info = qt.QLabel(f"現在の設計単位系（{unit}）に合わせて種類と寸法を調整・丸めできます。")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.table = qt.QTableWidget(len(details), 4)
        self.table.setHorizontalHeaderLabels(["辺番号", "種類", "寸法 (mm)", "加工順"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)

        for row, entry in enumerate(details):
            edge_idx, kind, radius, d1, _d2, _width, order = entry
            idx_item = qt.QTableWidgetItem(str(edge_idx))
            idx_item.setFlags(idx_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 0, idx_item)

            kind_box = qt.QComboBox()
            for label, code in DETAIL_KINDS:
                kind_box.addItem(label, code)
            target_kind = "chamfer" if kind == "chamfer" else "fillet"
            kind_box.setCurrentIndex(1 if target_kind == "chamfer" else 0)
            self.table.setCellWidget(row, 1, kind_box)

            dim_spin = qt.QDoubleSpinBox()
            dim_spin.setRange(0.001, 10000.0)
            dim_spin.setDecimals(4)
            dim_spin.setValue(float(d1 if target_kind == "chamfer" and d1 is not None else (radius or 1.0)))
            self.table.setCellWidget(row, 2, dim_spin)

            order_box = qt.QComboBox()
            order_box.addItem("穴加工の前", "before")
            order_box.addItem("穴加工の後", "after")
            order_box.setCurrentIndex(0 if order == "before" else 1)
            self.table.setCellWidget(row, 3, order_box)

        round_btn = qt.QPushButton(f"設計単位（{unit}）の格子に丸める")
        round_btn.clicked.connect(self.round_all)
        layout.addWidget(round_btn)

        buttons = qt.QDialogButtonBox(
            qt.QDialogButtonBox.StandardButton.Ok | qt.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(520, 320)

    def round_all(self):
        for row in range(self.table.rowCount()):
            spin = self.table.cellWidget(row, 2)
            spin.setValue(round_to_design_grid(spin.value(), unit=self.unit))

    def details(self):
        result = []
        for row in range(self.table.rowCount()):
            edge_idx = int(self.table.item(row, 0).text())
            kind = self.table.cellWidget(row, 1).currentData()
            val = float(self.table.cellWidget(row, 2).value())
            order = self.table.cellWidget(row, 3).currentData()
            if kind == "chamfer":
                result.append([edge_idx, "chamfer", None, val, val, None, order])
            else:
                result.append([edge_idx, "fillet", val, None, None, None, order])
        return result


def edit_edge_details(parent, details, unit="mm"):
    dialog = EdgeDetailDialog(parent, details, unit=unit)
    if dialog.exec():
        return dialog.details()
    return None
