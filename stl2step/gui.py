"""Qt workbench for inspecting STL patches and exporting STEP solids."""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets as qt
from pyvistaqt import QtInteractor

from .faceted import export_faceted
from .project import FILTERS, Project
from .step import write_step


class ExportJob(QtCore.QThread):
    def __init__(self, surface, path, repair, parent):
        super().__init__(parent)
        self.surface, self.path, self.repair = surface, path, repair
        self.error = ""
        self.summary = ""

    def run(self):
        try:
            (_, _, faces), note = export_faceted(self.surface, self.path, self.repair)
            self.summary = f"{self.path.name} を保存しました（{faces} 面）。{note}"
        except Exception as exc:
            self.error = str(exc)


class Window(qt.QMainWindow):
    def __init__(self):
        super().__init__()
        self.surface = None
        self.project = None
        self.project_path = None
        self.dirty = False
        self.setWindowTitle("STL → STEP")
        self.resize(1100, 720)
        tools = qt.QToolBar("操作", self)
        self.addToolBar(QtCore.Qt.ToolBarArea.LeftToolBarArea, tools)
        self.tools = tools
        self.job = None
        tools.addAction("STLを開く", self.open_stl)
        self.case_action = tools.addAction("面を保ってSTEP出力", self.export_case)
        self.case_action.setEnabled(False)
        self.reference_action = tools.addAction("基準面に指定", self.set_reference)
        self.export_action = tools.addAction("直方体をSTEP出力", self.export)
        self.reference_action.setEnabled(False)
        self.export_action.setEnabled(False)

        file_menu = self.menuBar().addMenu("ファイル")
        file_menu.addAction("プロジェクトを開く…", self.open_project)
        self.save_action = file_menu.addAction("プロジェクトを保存", self.save_project)
        self.save_action.setShortcut("Ctrl+S")
        self.save_as_action = file_menu.addAction("名前を付けて保存…", lambda: self.save_project(True))
        edit_menu = self.menuBar().addMenu("編集")
        self.undo_action = edit_menu.addAction("元に戻す", lambda: self.step_history(-1))
        self.undo_action.setShortcut("Ctrl+Z")
        self.redo_action = edit_menu.addAction("やり直す", lambda: self.step_history(1))
        self.redo_action.setShortcuts(["Ctrl+Y", "Ctrl+Shift+Z"])
        for action in (self.save_action, self.save_as_action, self.undo_action, self.redo_action):
            action.setEnabled(False)

        split = qt.QSplitter()
        self.setCentralWidget(split)
        self.view = QtInteractor(split)
        split.addWidget(self.view.interactor)
        panel = qt.QWidget()
        layout = qt.QVBoxLayout(panel)
        self.method = qt.QComboBox()
        self.method.addItems(["上位割合 (%)", "累積面積 (%)", "最小面積 (mm²)"])
        self.threshold = qt.QDoubleSpinBox()
        self.threshold.setRange(0, 100)
        self.threshold.setValue(30)
        layout.addWidget(self.method)
        layout.addWidget(self.threshold)
        lists = qt.QHBoxLayout()
        layout.addLayout(lists)
        self.patches = qt.QListWidget()
        self.entities = qt.QListWidget()
        for title, widget in [("面片", self.patches), ("確定要素", self.entities)]:
            column = qt.QVBoxLayout()
            lists.addLayout(column)
            column.addWidget(qt.QLabel(title))
            column.addWidget(widget)
        split.addWidget(panel)
        split.setStretchFactor(0, 3)

        self.method.currentIndexChanged.connect(self.change_method)
        self.threshold.valueChanged.connect(self.refresh)
        self.patches.currentRowChanged.connect(self.highlight)
        self.view.enable_surface_point_picking(
            callback=self.pick, picker="cell", use_picker=True,
            show_message=False, show_point=False,
        )
        self.statusBar().showMessage("STLを開き、リストまたは3D表示の右クリックで面片を選択")

    def change_method(self, mode):
        self.threshold.setMaximum(1e15 if mode == 2 else 100)
        self.threshold.setValue((30, 75, 0)[mode])
        self.refresh()

    def refresh(self):
        if self.surface is None:
            return
        self.patches.clear()
        mode = FILTERS[self.method.currentIndex()]
        current = (mode, self.threshold.value())
        if current != self.project.view_filter:
            self.project.view_filter = current
            self.dirty = True
        for i in self.surface.visible(mode, self.threshold.value()):
            self.patches.addItem(f"{i+1}   {self.surface.areas[i]:.6g} mm²")

    def open_stl(self):
        name, _ = qt.QFileDialog.getOpenFileName(self, "STLを開く", "", "STL (*.stl *.STL)")
        if not name:
            return
        unit, ok = qt.QInputDialog.getItem(self, "入力単位", "STLの長さ単位", ["mm", "inch"], 0, False)
        if not ok:
            return
        if not self.allow_replace():
            return
        try:
            self.load(Path(name), unit)
        except Exception as exc:
            qt.QMessageBox.warning(self, "取込エラー", str(exc))

    def load(self, path, unit):
        self.display_project(Project(path, unit), None)

    def display_project(self, project, path):
        surface = project.surface
        mesh = surface.mesh
        cells = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
        self.poly = pv.PolyData(mesh.vertices, cells)
        self.view.clear()
        self.view.add_mesh(self.poly, show_edges=True, color="lightgray")
        self.surface = surface
        self.case_action.setEnabled(True)
        self.project = project
        self.project_path = path
        self.save_action.setEnabled(True)
        self.save_as_action.setEnabled(True)
        method, value = project.view_filter
        with QtCore.QSignalBlocker(self.method), QtCore.QSignalBlocker(self.threshold):
            self.method.setCurrentIndex(FILTERS.index(method))
            self.threshold.setMaximum(1e15 if method == "area" else 100)
            self.threshold.setValue(value)
        self.reference_action.setEnabled(False)
        self.export_action.setEnabled(False)
        self.refresh()
        self.view.reset_camera()
        self.sync_reference()
        self.dirty = False
        self.setWindowTitle(f"{(path or project.source).name} — STL → STEP")

    def allow_replace(self):
        if not self.dirty:
            return True
        buttons = qt.QMessageBox.StandardButton
        answer = qt.QMessageBox.question(self, "プロジェクト", "作業内容を保存しますか？",
                                        buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save)
        return answer == buttons.Discard or (answer == buttons.Save and self.save_project())

    def open_project(self):
        name, _ = qt.QFileDialog.getOpenFileName(self, "プロジェクトを開く", "", "JSON (*.json)")
        if name and self.allow_replace():
            try:
                project = Project.open(Path(name))
                self.display_project(project, Path(name))
            except Exception as exc:
                qt.QMessageBox.warning(self, "プロジェクトを開けません", str(exc))

    def save_project(self, save_as=False):
        path = self.project_path
        if path is None or save_as:
            name, _ = qt.QFileDialog.getSaveFileName(self, "プロジェクトを保存",
                        str(path or self.project.source.with_suffix(".json")), "JSON (*.json)")
            if not name:
                return False
            path = Path(name)
        try:
            self.project.save(path)
        except Exception as exc:
            qt.QMessageBox.warning(self, "保存できません", str(exc))
            return False
        self.project_path = path
        self.dirty = False
        self.setWindowTitle(f"{path.name} — STL → STEP")
        self.statusBar().showMessage(f"{path.name} を保存しました。")
        return True

    def pick(self, point, picker):
        cell = picker.GetCellId()
        if self.surface is None or cell < 0:
            return
        i = int(self.surface.patch_ids[cell])
        if i >= self.patches.count():
            self.statusBar().showMessage(f"面片 {i+1} は絞り込み対象外です。表示条件を変更してください。")
            return
        self.patches.setCurrentRow(i)

    def highlight(self, row):
        self.view.remove_actor("selection", render=False)
        self.reference_action.setEnabled(row >= 0)
        if row >= 0:
            cells = np.flatnonzero(self.surface.patch_ids == row)
            self.view.add_mesh(self.poly.extract_cells(cells), name="selection",
                               color="gold", pickable=False, reset_camera=False)
        self.view.render()

    def set_reference(self):
        row = self.patches.currentRow()
        if row >= 0 and self.project.reference != row:
            self.project.select_patch(row)
            self.dirty = True
            self.sync_reference()

    def step_history(self, delta):
        self.project.seek(self.project.cursor + delta)
        self.dirty = True
        self.sync_reference()

    def sync_reference(self):
        reference = self.project.reference
        self.entities.clear()
        if reference is not None:
            self.entities.addItem(f"基準平面：面片 {reference + 1}")
        self.export_action.setEnabled(reference is not None)
        self.undo_action.setEnabled(self.project.cursor > 0)
        self.redo_action.setEnabled(self.project.cursor < len(self.project.commands))

    def export(self):
        try:
            shape = self.project.graph.get("box")
            filename, _ = qt.QFileDialog.getSaveFileName(self, "STEP出力", "", "STEP (*.step *.stp)")
            if filename:
                write_step(shape, Path(filename))
                self.statusBar().showMessage(f"STEPを保存しました：{filename}")
        except Exception as exc:
            qt.QMessageBox.warning(self, "STEP出力", str(exc))

    def export_case(self):
        repair = not self.surface.mesh.is_watertight
        if repair:
            answer = qt.QMessageBox.question(
                self, "局所修復", "境界または共有過多の辺があります。コピー上で重複面や余分な面を除き、"
                "直径0.5 mm以内の三角形・四角形の開口を塞いで出力しますか？",
                qt.QMessageBox.StandardButton.Yes | qt.QMessageBox.StandardButton.No,
                qt.QMessageBox.StandardButton.No)
            if answer != qt.QMessageBox.StandardButton.Yes:
                return
        filename, _ = qt.QFileDialog.getSaveFileName(self, "面を保ってSTEP出力", "", "STEP (*.step *.stp)")
        if filename:
            path = Path(filename)
            if path.suffix.lower() not in {".step", ".stp"}:
                qt.QMessageBox.warning(self, "出力名", "拡張子.stepまたは.stpを指定してください。")
                return
            self.job = ExportJob(self.surface, path, repair, self)
            self.job.finished.connect(self.finish_export)
            self.menuBar().setEnabled(False)
            self.tools.setEnabled(False)
            self.statusBar().showMessage("STEPを生成し、ソリッド・体積・外寸を確認しています…")
            self.job.start()

    def finish_export(self):
        job = self.job
        self.job = None
        self.menuBar().setEnabled(True)
        self.tools.setEnabled(True)
        if job.error:
            self.statusBar().showMessage("STEP出力に失敗しました。")
            qt.QMessageBox.warning(self, "STEP出力", job.error)
        else:
            self.statusBar().showMessage(job.summary)
        job.deleteLater()

    def closeEvent(self, event):
        if self.job is not None or not self.allow_replace():
            event.ignore()
            return
        self.view.close()
        super().closeEvent(event)


def main():
    app = qt.QApplication(sys.argv)
    window = Window()
    window.show()
    return app.exec()
