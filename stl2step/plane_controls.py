"""Plane fitting and construction settings for the workbench."""
from PySide6 import QtWidgets as qt


def settings_dialog(parent, values):
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("平面判定の設定")
    form = qt.QFormLayout(dialog)
    fields = []
    for name, value, maximum in zip(
        ("同一面の法線角度 (°)", "同一面の最大距離 (mm)", "基礎平面の最小面積 (mm²)",
         "平行・垂直の許容角度 (°)"), values[:4], (89.99, 1e6, 1e12, 90)
    ):
        spin = qt.QDoubleSpinBox()
        spin.setDecimals(5)
        spin.setRange(0, maximum)
        spin.setValue(value)
        fields.append(spin)
        form.addRow(name, spin)
    oblique = qt.QCheckBox("斜面も基礎平面候補に含める")
    oblique.setChecked(values[4])
    form.addRow(oblique)
    buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok |
                                  qt.QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if dialog.exec():
        return [field.value() for field in fields] + [oblique.isChecked()]


def base_dialog(parent, project):
    from .base import automatic_selection

    ref = project.reference
    planes = project.graph.get("planes")
    # Always include the exact user-selected reference at its original position.
    ordered = sorted((i for i, plane in enumerate(planes) if ref not in plane.patches),
                     key=lambda i: -planes[i].area)
    eligible = set(project.graph.get("candidates")).intersection(ordered)
    previous = project.graph.get("base_selection")
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("凸の基礎形状を組み立てる")
    layout = qt.QVBoxLayout(dialog)
    layout.addWidget(qt.QLabel("基準面は常に使用します。外側へ移動する量を正のmmで指定します。"))
    controls = qt.QHBoxLayout()
    layout.addLayout(controls)
    percentage = qt.QSpinBox()
    percentage.setRange(0, 100)
    percentage.setSuffix(" %")
    percentage.setValue(previous[0] if previous else 75)
    controls.addWidget(qt.QLabel("候補面積の自動選択率"))
    controls.addWidget(percentage)
    auto = qt.QPushButton("面積順に選び直す")
    controls.addWidget(auto)
    table = qt.QTableWidget(len(ordered), 3)
    table.setHorizontalHeaderLabels(["使用する平面", "面積 (mm²)", "移動 (mm)"])
    layout.addWidget(table)
    from PySide6.QtCore import Qt
    check = Qt.CheckState
    saved = dict(previous[1]) if previous else {}
    for row, i in enumerate(ordered):
        label = f"平面 {i+1}" + ("（基礎候補）" if i in eligible else "")
        item = qt.QTableWidgetItem(label)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(check.Checked if i in saved else check.Unchecked)
        table.setItem(row, 0, item)
        area = qt.QTableWidgetItem(f"{planes[i].area:.6g}")
        area.setFlags(Qt.ItemFlag.ItemIsEnabled)
        table.setItem(row, 1, area)
        table.setItem(row, 2, qt.QTableWidgetItem(str(saved.get(i, 0.0))))

    def select_auto():
        selected = set(automatic_selection(planes, sorted(eligible), percentage.value()))
        for row, i in enumerate(ordered):
            table.item(row, 0).setCheckState(check.Checked if i in selected else check.Unchecked)
    auto.clicked.connect(select_auto)
    if not previous:
        select_auto()
    table.resizeColumnsToContents()
    buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok |
                                  qt.QDialogButtonBox.StandardButton.Cancel)
    layout.addWidget(buttons)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    dialog.resize(540, 480)
    if dialog.exec():
        return percentage.value(), [[i, float(table.item(row, 2).text())] for row, i in enumerate(ordered)
                                    if table.item(row, 0).checkState() == check.Checked]


def choose_cylinders(parent, candidates, preview):
    """Return only the candidates explicitly selected for the entity list."""
    from PySide6.QtCore import Qt
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("確定する円筒候補")
    layout = qt.QVBoxLayout(dialog)
    layout.addWidget(qt.QLabel("法線の向き・半径・誤差を確認し、採用する候補にチェックしてください。"))
    listing = qt.QListWidget()
    for c in candidates:
        direction = "内向き" if c.inward else "外向き"
        text = (f"面片 {c.patches[0]+1} 他 | {direction} | R {c.radius:.5g} mm | "
                f"高さ {c.height:.5g} mm | 範囲 {c.coverage:.1f}° | 最大誤差 {c.radial_max:.3g} mm")
        item = qt.QListWidgetItem(text)
        item.setCheckState(Qt.CheckState.Unchecked)
        listing.addItem(item)
    listing.currentRowChanged.connect(lambda i: preview(candidates[i]) if i >= 0 else None)
    listing.setCurrentRow(0)
    layout.addWidget(listing)
    buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok |
                                  qt.QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.resize(670, 380)
    if dialog.exec():
        return [c for i, c in enumerate(candidates)
                if listing.item(i).checkState() == Qt.CheckState.Checked]
    return []
