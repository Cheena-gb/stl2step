"""Inspect measured spans, choose design units, and configure their display."""
from dataclasses import replace

from PySide6 import QtGui, QtWidgets as qt

from .units import MODES, global_probability, inferred


def _buttons(dialog):
    buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok |
                                  qt.QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


def unit_dialog(parent, project):
    dims = project.graph.get("dimensions")
    mode, pairs = project.graph.get("unit_rules")
    overrides = dict(pairs)
    probability = global_probability(dims)
    estimate = inferred(probability)
    names = {"auto": "判定保留", "mm": "mm系", "inch": "inch系"}
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("設計単位")
    layout = qt.QVBoxLayout(dialog)
    layout.addWidget(qt.QLabel(f"STL取込単位  {project.unit}　　全体の推定  {names[estimate]}"
                               f"　　mm系のスコア  {probability:.2f}"))
    default = qt.QComboBox()
    default.addItems(["自動（全体の推定を使用）", "mm", "inch"])
    default.setCurrentIndex(MODES.index(mode))
    form = qt.QFormLayout()
    form.addRow("全体の既定", default)
    layout.addLayout(form)
    table = qt.QTableWidget(len(dims), 5)
    table.setHorizontalHeaderLabels(["平行面", "距離 (mm)", "mm系のスコア", "寸法の単位", "適用値"])
    table.setEditTriggers(qt.QAbstractItemView.EditTrigger.NoEditTriggers)
    layout.addWidget(table)
    choices = []
    for row, d in enumerate(dims):
        for col, label in enumerate((d.label, f"{d.length:.6g}", f"{d.probability:.2f}")):
            table.setItem(row, col, qt.QTableWidgetItem(label))
        choice = qt.QComboBox()
        choice.addItems(["全体を継承", "mm", "inch"])
        choice.setCurrentIndex(MODES.index(overrides.get(d.key, "auto")))
        table.setCellWidget(row, 3, choice)
        table.setItem(row, 4, qt.QTableWidgetItem())
        choices.append(choice)

    def update_values():
        inherited = MODES[default.currentIndex()] if default.currentIndex() else estimate
        for row, (d, choice) in enumerate(zip(dims, choices)):
            unit = MODES[choice.currentIndex()] if choice.currentIndex() else inherited
            value = d.length / 25.4 if unit == "inch" else d.length
            label = f"{value:.6g} {unit}" if unit != "auto" else "判定保留"
            table.item(row, 4).setText(label)

    for choice in choices:
        choice.currentIndexChanged.connect(update_values)
    default.currentIndexChanged.connect(update_values)
    update_values()
    table.resizeColumnsToContents()
    if not dims:
        layout.addWidget(qt.QLabel("間隔を測るには、平行な2面を確定してください。"))
    layout.addWidget(_buttons(dialog))
    dialog.resize(650, 420)
    if dialog.exec():
        for d, choice in zip(dims, choices):
            if choice.currentIndex():
                overrides[d.key] = MODES[choice.currentIndex()]
            else:
                overrides.pop(d.key, None)
        return MODES[default.currentIndex()], overrides.items()


def appearance_dialog(parent, prefs):
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("テーマと単位色")
    form = qt.QFormLayout(dialog)
    theme = qt.QComboBox()
    themes = ("system", "light", "carbon")
    theme.addItems(["OSに合わせる", "ライト", "Carbon Black"])
    theme.setCurrentIndex(themes.index(prefs.theme))
    form.addRow("テーマ", theme)

    def pick(button):
        color = qt.QColorDialog.getColor(QtGui.QColor(button.text()), dialog)
        if color.isValid():
            button.setText(color.name())

    buttons = []
    for label, color in (("mm系", prefs.metric), ("inch系", prefs.imperial)):
        button = qt.QPushButton(color)
        button.clicked.connect(lambda checked=False, b=button: pick(b))
        form.addRow(label, button)
        buttons.append(button)
    form.addRow(_buttons(dialog))
    if dialog.exec():
        return replace(prefs, theme=themes[theme.currentIndex()],
                       metric=buttons[0].text(), imperial=buttons[1].text())


def apply_theme(window, theme):
    palette = qt.QApplication.palette()
    role = QtGui.QPalette.ColorRole
    if theme == "system":
        window.setPalette(palette)
        dark = palette.color(role.Window).lightness() < 128
    else:
        dark = theme == "carbon"
        panel, base, text, accent = (("#262626", "#161616", "#f4f4f4", "#274c80") if dark
                                     else ("#f3f3f3", "#ffffff", "#181818", "#1066ae"))
        for r, c in ((role.Window, panel), (role.Button, panel), (role.Base, base),
                     (role.AlternateBase, panel), (role.WindowText, text), (role.Text, text),
                     (role.ButtonText, text), (role.Highlight, accent), (role.HighlightedText, "#ffffff")):
            palette.setColor(r, QtGui.QColor(c))
        palette.setColor(QtGui.QPalette.ColorGroup.Disabled, role.ButtonText, QtGui.QColor("#808080"))
        window.setPalette(palette)
    window.view.set_background("#161616" if dark else "#eef1f4")
