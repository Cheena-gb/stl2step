"""Edit the ordered boolean operations without changing the project on Cancel."""
from PySide6 import QtCore, QtWidgets as qt


def edit_operations(parent, project):
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("基礎形状に曲面を加工")
    layout = qt.QVBoxLayout(dialog)
    info = qt.QLabel("円筒・円錐は観測した高さの全周、球は球全体を工具に使います。上から順に適用します。")
    info.setWordWrap(True)
    layout.addWidget(info)
    selector = qt.QComboBox()
    labels = {}
    for kind, title in (("cylinders", "円筒"), ("cones", "テーパー"), ("spheres", "球")):
        for i, f in enumerate(project.graph.get(kind)):
            size = f"R {f.radius:.4g} mm" if kind != "cones" else f"全角 {2*f.half_angle:.4g}°"
            label = f"{title} {i+1}（面片 {f.patches[0]+1}、{size}）"
            labels[kind, i] = label
            selector.addItem(label, (kind, i))
    layout.addWidget(selector)
    listing = qt.QListWidget()

    def append(mode, kind, i):
        title = "切削" if mode == "cut" else "結合"
        item = qt.QListWidgetItem(f"{title}　{labels[kind, i]}")
        item.setData(QtCore.Qt.ItemDataRole.UserRole, [mode, kind, i])
        listing.addItem(item)
        listing.setCurrentItem(item)

    for args in project.graph.get("operations"):
        append(*args)
    bar = qt.QHBoxLayout()
    layout.addLayout(bar)
    for mode, label in (("cut", "切削を追加"), ("fuse", "結合を追加")):
        button = qt.QPushButton(label)
        button.setEnabled(selector.count() > 0)
        button.clicked.connect(lambda _, m=mode: append(m, *selector.currentData()))
        bar.addWidget(button)
    layout.addWidget(listing)
    bar = qt.QHBoxLayout()
    layout.addLayout(bar)

    def move(delta):
        row = listing.currentRow()
        dest = row + delta
        if row >= 0 and 0 <= dest < listing.count():
            listing.insertItem(dest, listing.takeItem(row))
            listing.setCurrentRow(dest)

    for label, handler in (("上へ", lambda: move(-1)), ("下へ", lambda: move(1)),
                           ("削除", lambda: listing.takeItem(listing.currentRow()))):
        button = qt.QPushButton(label)
        button.clicked.connect(handler)
        bar.addWidget(button)
    buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok |
                                  qt.QDialogButtonBox.StandardButton.Cancel)
    layout.addWidget(buttons)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    dialog.resize(520, 350)
    if dialog.exec():
        return [listing.item(i).data(QtCore.Qt.ItemDataRole.UserRole) for i in range(listing.count())]
