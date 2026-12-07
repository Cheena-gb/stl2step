"""Qt workbench for inspecting STL patches and exporting STEP solids."""
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets as qt
from pyvistaqt import QtInteractor

from .cones import detect_cones, fit_cone
from .cylinders import detect_cylinders, fit_cylinder
from .fillet_dialog import EdgeDetailDialog
from .fillets import detect_edge_candidates, shape_edges
from .feature_dialog import edit_operations
from .features import export_features, preview_mesh
from .inspection import boundary_distances, matched_count, regions_for
from .local_inspection import radius_deltas, signed_errors
from .inspection_view import InspectionView
from .inspection_dialog import HistogramWidget, show_report
from .mesh import visible_preview_edges
from .spheres import detect_spheres, fit_sphere
from .faceted import build_solid, export_faceted
from .plane_controls import (base_dialog, choose_cylinders, choose_surfaces,
                             cone_settings_dialog, settings_dialog)
from .project import FILTERS, Project
from .step import read_step, write_step
from .unit_dialog import appearance_dialog, apply_theme, unit_dialog
from .units import colors, global_probability, inferred, wire_scores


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
        self.base_action = tools.addAction("凸の基礎形状を組立…", self.edit_base)
        self.save_base_action = tools.addAction("基礎形状をSTEP出力", self.export_base)
        self.detail_action = tools.addAction("フィレット・面取り…", self.edit_details)
        self.detail_action.setEnabled(False)
        self.machine_action = tools.addAction("曲面の加工順…", self.edit_machining)
        self.machine_action.setEnabled(False)
        self.machine_export = tools.addAction("加工結果をSTEP出力", self.export_machined)
        self.machine_export.setEnabled(False)
        self.base_action.setEnabled(False)
        self.save_base_action.setEnabled(False)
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
        self.units_action = edit_menu.addAction("設計単位…", self.edit_units)
        view_menu = self.menuBar().addMenu("表示")
        inspect_menu = self.menuBar().addMenu("検査")
        self.inspect_action = inspect_menu.addAction("一致率と領域別偏差…", lambda: self.inspect_model())
        self.inspect_action.setEnabled(False)
        self.inspect_file = inspect_menu.addAction("STEPファイルと比較…", self.inspect_step)
        self.inspect_file.setEnabled(False)
        self.wire_action = view_menu.addAction("設計単位でワイヤーを色分け")
        self.wire_action.setCheckable(True)
        self.wire_action.toggled.connect(self.toggle_wire)
        self.appearance_action = view_menu.addAction("テーマと単位色…", self.edit_appearance)
        for action in (self.units_action, self.wire_action, self.appearance_action):
            action.setEnabled(False)
        self.legend = qt.QLabel()
        self.statusBar().addPermanentWidget(self.legend)
        self.cone_opts = edit_menu.addAction("円錐判定の条件…", self.configure_cones)
        self.cone_opts.setEnabled(False)
        self.limit_action = edit_menu.addAction("Undo履歴の上限…", self.set_history_limit)
        self.limit_action.setEnabled(False)
        self.undo_action = edit_menu.addAction("元に戻す", lambda: self.step_history(-1))
        self.undo_action.setShortcut("Ctrl+Z")
        self.redo_action = edit_menu.addAction("やり直す", lambda: self.step_history(1))
        self.redo_action.setShortcuts(["Ctrl+Y", "Ctrl+Shift+Z"])
        for action in (self.save_action, self.save_as_action, self.undo_action, self.redo_action):
            action.setEnabled(False)

        split = qt.QSplitter()
        self.setCentralWidget(split)
        self.tabs = qt.QTabWidget()
        self.view = QtInteractor(self.tabs)
        self.tabs.addTab(self.view.interactor, "3D編集")
        inspect_tab = qt.QWidget()
        inspect_layout = qt.QVBoxLayout(inspect_tab)
        self.inspect_view = InspectionView(inspect_tab)
        self.inspect_view.sample_requested.connect(self.inspect_circle)
        inspect_layout.addWidget(self.inspect_view.interactor, 3)
        self.inspect_summary = qt.QLabel("「検査」メニューから形状比較を実行してください。")
        inspect_layout.addWidget(self.inspect_summary)
        self.local_summary = qt.QLabel()
        self.local_summary.setWordWrap(True)
        inspect_layout.addWidget(self.local_summary)
        self.histogram = HistogramWidget(inspect_tab)
        inspect_layout.addWidget(self.histogram, 1)
        self.tabs.addTab(inspect_tab, "偏差検査")
        split.addWidget(self.tabs)
        panel = qt.QWidget()
        layout = qt.QVBoxLayout(panel)
        self.method = qt.QComboBox()
        self.method.addItems(["上位割合 (%)", "累積面積 (%)", "最小面積 (mm²)"])
        self.threshold = qt.QDoubleSpinBox()
        self.threshold.setRange(0, 100)
        self.threshold.setValue(30)
        layout.addWidget(self.method)
        layout.addWidget(self.threshold)
        self.plane_tools = qt.QGroupBox("平面の編集")
        commands = qt.QGridLayout(self.plane_tools)
        self.rotation = qt.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.rotation.setRange(-180, 180)
        self.angle_label = qt.QLabel()
        self.rotation.setTracking(False)
        self.rotation.sliderMoved.connect(self.preview_rotation)
        self.rotation.valueChanged.connect(self.set_rotation)
        commands.addWidget(self.angle_label, 0, 0)
        commands.addWidget(self.rotation, 0, 1)
        for k, (text, handler) in enumerate([
            ("表示中の面を自動判定", self.detect_planes), ("選択面を確定", self.confirm_plane),
            ("許容値・基礎平面…", self.configure_planes), ("選択から許容値を取得", self.use_tolerance),
            ("選択から円筒を測定", self.fit_selection), ("円筒候補を探す…", self.find_cylinders),
            ("選択から円錐を測定", self.fit_selected_cone), ("円錐候補を探す…", self.find_cones),
            ("選択から球面を測定", self.fit_selected_sphere), ("球面候補を探す…", self.find_spheres),
        ]):
            button = qt.QPushButton(text)
            button.clicked.connect(handler)
            commands.addWidget(button, 1 + k // 2, k % 2)
        self.fit_info = qt.QLabel()
        self.fit_info.setWordWrap(True)
        commands.addWidget(self.fit_info, 6, 0, 1, 2)
        layout.addWidget(self.plane_tools)
        self.plane_tools.setEnabled(False)
        lists = qt.QHBoxLayout()
        layout.addLayout(lists)
        self.patches = qt.QListWidget()
        self.patches.setSelectionMode(qt.QAbstractItemView.SelectionMode.ExtendedSelection)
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
        self.patches.itemSelectionChanged.connect(self.highlight)
        self.entities.currentItemChanged.connect(self.highlight_entity)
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
        used = {i for group in self.project.graph.get("groups") for i in group}
        used.update(p for g in self.project.graph.get("cylinder_groups") for p in g)
        used.update(p for group, _ in self.project.graph.get("cone_regions") for p in group)
        used.update(p for group in self.project.graph.get("sphere_groups") for p in group)
        self.patch_rows = {}
        for i in self.surface.visible(mode, self.threshold.value()):
            if i not in used:
                item = qt.QListWidgetItem(f"{i+1}   {self.surface.areas[i]:.6g} mm²")
                item.setData(QtCore.Qt.ItemDataRole.UserRole, i)
                self.patch_rows[i] = self.patches.count()
                self.patches.addItem(item)
        self.highlight()
        self.refresh_source_edges()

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
        self.clear_inspection()
        self.source_actor = self.view.add_mesh(self.poly, show_edges=False, color="lightgray")
        self.surface = surface
        self.case_action.setEnabled(True)
        self.project = project
        self.last_inspection = None
        self.inspect_file.setEnabled(True)
        for action in (self.units_action, self.wire_action, self.appearance_action):
            action.setEnabled(True)
        with QtCore.QSignalBlocker(self.wire_action):
            self.wire_action.setChecked(project.appearance.wire)
        apply_theme(self, project.appearance.theme)
        self.project_path = path
        self.save_action.setEnabled(True)
        self.save_as_action.setEnabled(True)
        self.limit_action.setEnabled(True)
        self.cone_opts.setEnabled(True)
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
        if i in self.patch_rows:
            # Accumulate source patches with Ctrl + right click.
            item = self.patches.item(self.patch_rows[i])
            if qt.QApplication.keyboardModifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                item.setSelected(not item.isSelected())
            else:
                self.patches.setCurrentItem(item)
        elif i in self.entity_rows:
            self.entities.setCurrentRow(self.entity_rows[i])
        else:
            self.statusBar().showMessage(f"面片 {i+1} は絞り込み対象外です。")

    def selected_ids(self):
        return sorted(item.data(QtCore.Qt.ItemDataRole.UserRole) for item in self.patches.selectedItems())

    def show_cells(self, ids):
        self.view.remove_actor("cylinder-axis", render=False)
        self.view.remove_actor("selection", render=False)
        if ids:
            cells = np.flatnonzero(np.isin(self.surface.patch_ids, ids))
            self.view.add_mesh(self.poly.extract_cells(cells), name="selection",
                               color="gold", pickable=False, reset_camera=False)
        self.view.render()

    def highlight(self):
        ids = self.selected_ids()
        self.reference_action.setEnabled(len(ids) == 1)
        self.show_cells(ids)
        self.view.remove_actor("fit", render=False)
        self.fit_info.clear()
        if len(ids) >= 2:
            plane = self.project.graph.get("plane_index").fit(ids)
            self.fit_info.setText(f"平均面：最大法線差 {plane.angle_error:.5g}°、"
                                  f"最大距離 {plane.distance_error:.5g} mm")
            size = max(np.sqrt(plane.area), 1e-5)
            preview = pv.Plane(center=plane.centre, direction=plane.normal, i_size=size, j_size=size)
            self.view.add_mesh(preview, name="fit", color="cyan", opacity=0.35,
                               pickable=False, reset_camera=False)
        self.view.render()

    def highlight_entity(self, item, previous):
        if item is None:
            return
        ids = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if ids:
            self.patches.clearSelection()
            self.show_cells(ids)
            c_index = item.data(QtCore.Qt.ItemDataRole.UserRole + 1)
            self.reference_action.setEnabled(c_index is None)
            if c_index is not None:
                kind = item.data(QtCore.Qt.ItemDataRole.UserRole + 2) or "cylinders"
                feature = self.project.graph.get(kind)[c_index]
                if kind == "spheres":
                    self.preview_sphere(feature)
                else:
                    self.preview_axis(feature)

    def set_reference(self):
        ids = self.selected_ids()
        if not ids and self.entities.currentItem():
            ids = self.entities.currentItem().data(QtCore.Qt.ItemDataRole.UserRole)
        if ids and self.project.reference != ids[0]:
            self.project.select_patch(ids[0])
            self.edited()

    def edited(self):
        self.dirty = True
        self.sync_reference()

    def fit_selection(self):
        try:
            fitted = fit_cylinder(self.project.graph.get("plane_index"), self.selected_ids())
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.accept_cylinder_candidates([fitted])

    def find_cylinders(self):
        used = set(self.entity_rows)
        available = [i for i in range(len(self.surface.areas)) if i not in used]
        found = detect_cylinders(self.project.graph.get("plane_index"), available,
                                 self.project.graph.get("axes"))
        if found:
            self.accept_cylinder_candidates(found)
        else:
            self.statusBar().showMessage("未確定の面片に条件を満たす円筒候補はありません。")

    def accept_cylinder_candidates(self, candidates):
        chosen = choose_cylinders(self, candidates, self.preview_axis)
        self.highlight()
        self.refresh_source_edges()
        if chosen:
            self.project.accept_cylinders(chosen)
            self.edited()

    def preview_axis(self, cylinder):
        self.show_cells(cylinder.patches)
        half_axis = cylinder.axis * cylinder.height / 2
        line = pv.Line(cylinder.centre - half_axis, cylinder.centre + half_axis)
        self.view.add_mesh(line, name="cylinder-axis", color="deepskyblue", line_width=4,
                           pickable=False, reset_camera=False)

    def configure_cones(self):
        settings = cone_settings_dialog(self, self.project.graph.get("cone_settings"))
        if settings is not None:
            self.project.configure_cones(settings)
            self.edited()

    def fit_selected_cone(self):
        try:
            candidate = fit_cone(self.project.graph.get("plane_index"), self.selected_ids(),
                                 self.project.graph.get("cone_settings"))
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.review_cones([candidate])

    def find_cones(self):
        available = [i for i in range(len(self.surface.areas)) if i not in self.entity_rows]
        candidates = detect_cones(self.project.graph.get("plane_index"), available,
                                  self.project.graph.get("cone_settings"), self.project.graph.get("axes"))
        if candidates:
            self.review_cones(candidates)
        else:
            self.statusBar().showMessage("条件を満たす円錐候補はありません。側面を選んで手動測定もできます。")

    def review_cones(self, candidates):
        def label(c):
            return (f"{c.kind} | 全角 {2*c.half_angle:.3f}° | R {c.small_radius:.4g} → "
                    f"{c.large_radius:.4g} mm | 高さ {c.height:.4g} mm | "
                    f"テーパー最大誤差 {c.radial_max:.3g} mm")
        chosen = choose_surfaces(self, candidates, self.preview_axis, "確定する円錐候補", label)
        self.highlight()
        self.refresh_source_edges()
        if chosen:
            self.project.accept_cones(chosen)
            self.edited()

    def fit_selected_sphere(self):
        try:
            candidate = fit_sphere(self.project.graph.get("plane_index"), self.selected_ids())
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.review_spheres([candidate])

    def find_spheres(self):
        available = [i for i in range(len(self.surface.areas)) if i not in self.entity_rows]
        candidates = detect_spheres(self.project.graph.get("plane_index"), available)
        if candidates:
            self.review_spheres(candidates)
        else:
            self.statusBar().showMessage("条件を満たす球面候補はありません。")

    def preview_sphere(self, sphere):
        self.show_cells(sphere.patches)
        overlay = pv.Sphere(radius=sphere.radius, center=sphere.centre, theta_resolution=16, phi_resolution=12)
        self.view.add_mesh(overlay, name="cylinder-axis", style="wireframe", opacity=.35,
                           color="deepskyblue", pickable=False, reset_camera=False)

    def review_spheres(self, candidates):
        def label(s):
            return (f"面片 {s.patches[0]+1} 他 | R {s.radius:.5g} mm | 中心 {s.centre.round(4)} | "
                    f"最大半径誤差 {s.radial_max:.4g} mm")
        chosen = choose_surfaces(self, candidates, self.preview_sphere, "確定する球面候補", label)
        self.highlight()
        self.refresh_source_edges()
        if chosen:
            self.project.accept_spheres(chosen)
            self.edited()

    def configure_planes(self):
        values = settings_dialog(self, self.project.graph.get("settings"))
        if values is not None:
            self.project.configure(values)
            self.edited()

    def use_tolerance(self):
        ids = self.selected_ids()
        if len(ids) < 2:
            self.statusBar().showMessage("許容値を測る面片を2つ以上選択してください。")
            return
        index = self.project.graph.get("plane_index")
        seed = index.patches[ids[0]]
        # Match the detector: measure deviations from its largest seed.
        angle = np.rad2deg(np.arccos(np.clip((index.normals[ids] @ seed.normal).min(), -1, 1)))
        if angle >= 90:
            self.statusBar().showMessage("同じ向きの面片を選択してください。")
            return
        points = self.surface.mesh.triangles[np.concatenate([index.cells[i] for i in ids])]
        distance = float(np.max(np.abs((points - seed.centre) @ seed.normal)))
        settings = self.project.graph.get("settings")
        self.project.configure([float(angle), distance, *settings[2:]])
        self.edited()
        self.statusBar().showMessage(f"自動判定の許容値：{angle:.5g}° / {distance:.5g} mm")

    def confirm_plane(self):
        ids = self.selected_ids()
        if ids:
            self.project.accept_planes([ids])
            self.edited()

    def detect_planes(self):
        if self.patch_rows:
            groups = self.project.graph.get("plane_index").detect(
                list(self.patch_rows), *self.project.graph.get("settings")[:2])
            self.project.accept_planes(groups)
            self.edited()
            self.statusBar().showMessage(f"{sum(map(len, groups))}面片から{len(groups)}平面を確定しました。")

    def draw_axes(self, axes):
        for j, color in enumerate(("red", "limegreen", "royalblue")):
            name = f"axis-{j}"
            self.view.remove_actor(name, render=False)
            if axes is not None:
                centre = self.project.graph.get("plane_index").patches[self.project.reference].centre
                arrow = pv.Arrow(start=centre, direction=axes[:, j], scale=self.surface.mesh.scale * 0.12)
                self.view.add_mesh(arrow, color=color, name=name, pickable=False,
                                   reset_camera=False, render=False)
        self.view.render()

    def preview_rotation(self, angle):
        if self.project.reference is not None:
            self.angle_label.setText(f"面内回転 {angle}°")
            self.draw_axes(self.project.graph.get("plane_index").axes(self.project.reference, angle))

    def set_rotation(self, angle):
        if self.project.reference is not None:
            self.project.rotate(angle)
            self.edited()

    def set_history_limit(self):
        limit, ok = qt.QInputDialog.getInt(self, "Undo履歴", "残す操作数（0は無制限）。超過分は開始状態に畳み込みます。",
                                            self.project.history_limit, 0, 10000000)
        if ok and limit != self.project.history_limit:
            self.project.set_history_limit(limit)
            self.edited()

    def step_history(self, delta):
        self.project.seek(self.project.cursor + delta)
        self.dirty = True
        self.sync_reference()

    def sync_reference(self):
        if self.inspect_view.samples is not None:
            self.clear_inspection()
        reference = self.project.reference
        self.refresh()
        self.entities.clear()
        self.entity_rows = {}
        self.plane_tools.setEnabled(True)
        self.rotation.setEnabled(reference is not None)
        angle = self.project.graph.get("rotation")
        with QtCore.QSignalBlocker(self.rotation):
            self.rotation.setValue(int(angle))
        self.angle_label.setText(f"面内回転 {angle}°")
        if reference is not None:
            item = qt.QListWidgetItem(f"基準平面：面片 {reference + 1}")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, [reference])
            self.entities.addItem(item)
        axes = self.project.graph.get("axes")
        planes = self.project.graph.get("planes")
        base = set(self.project.graph.get("candidates"))
        for i in sorted(range(len(planes)), key=lambda i: -planes[i].area):
            plane = planes[i]
            prefix = "基礎候補" if i in base else "平面"
            item = qt.QListWidgetItem(f"{prefix} {i+1}   {plane.area:.6g} mm²（{len(plane.patches)}片）")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, list(plane.patches))
            if axes is not None:
                local = plane.normal @ axes
                item.setToolTip("作業座標系の法線：(" + ", ".join(f"{v:.5f}" for v in local) + ")")
            for patch in plane.patches:
                self.entity_rows[patch] = self.entities.count()
            self.entities.addItem(item)
        for c_index, c in enumerate(self.project.graph.get("cylinders")):
            item = qt.QListWidgetItem(f"円筒 R {c.radius:.6g} mm（{len(c.patches)}片）")
            item.setToolTip(f"軸 {c.axis.round(6)}、中心 {c.centre.round(5)} mm、"
                            f"高さ {c.height:.6g} mm、半径RMS {c.radial_rms:.6g} mm")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, list(c.patches))
            item.setData(QtCore.Qt.ItemDataRole.UserRole + 1, c_index)
            for patch in c.patches:
                self.entity_rows[patch] = self.entities.count()
            self.entities.addItem(item)
        for i, c in enumerate(self.project.graph.get("cones")):
            name = (f"円錐 全角 {2*c.half_angle:.4g}°" if c.kind == "円錐"
                    else f"円筒近似 R {c.mean_radius:.5g} mm")
            item = qt.QListWidgetItem(name)
            vertex = "" if c.apex is None else f"、頂点 {c.apex.round(5)} mm"
            item.setToolTip(f"半頂角 {c.half_angle:.4g}°、軸 {c.axis.round(6)}{vertex}、"
                            f"小端R {c.small_radius:.5g}、大端R {c.large_radius:.5g}、"
                            f"高さ {c.height:.5g} mm、テーパー半径RMS {c.radial_rms:.3g} mm")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, list(c.patches))
            item.setData(QtCore.Qt.ItemDataRole.UserRole + 1, i)
            item.setData(QtCore.Qt.ItemDataRole.UserRole + 2, "cones")
            for patch in c.patches:
                self.entity_rows[patch] = self.entities.count()
            self.entities.addItem(item)
        for i, sphere in enumerate(self.project.graph.get("spheres")):
            item = qt.QListWidgetItem(f"球面 R {sphere.radius:.5g} mm")
            item.setToolTip(f"中心 {sphere.centre.round(5)} mm、半径RMS {sphere.radial_rms:.5g} mm")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, list(sphere.patches))
            item.setData(QtCore.Qt.ItemDataRole.UserRole + 1, i)
            item.setData(QtCore.Qt.ItemDataRole.UserRole + 2, "spheres")
            for patch in sphere.patches:
                self.entity_rows[patch] = self.entities.count()
            self.entities.addItem(item)
        self.draw_axes(self.project.graph.get("axes"))
        self.preview_base()
        self.refresh_wire()
        has_details = self.project.graph.get("operations") or self.project.graph.get("edge_details")
        self.inspect_action.setEnabled(self.machine_export.isEnabled() if has_details else self.save_base_action.isEnabled())
        self.export_action.setEnabled(reference is not None)
        self.undo_action.setEnabled(self.project.cursor > 0)
        self.redo_action.setEnabled(self.project.cursor < len(self.project.commands))

    def inspect_step(self):
        path, _ = qt.QFileDialog.getOpenFileName(self, "比較するSTEP", "", "STEP (*.step *.stp *.STEP *.STP)")
        if path:
            try:
                shape = read_step(Path(path))
            except (ValueError, RuntimeError, OSError) as exc:
                qt.QMessageBox.warning(self, "STEP読込", str(exc))
                return
            self.inspect_model(shape, Path(path).name)

    def inspect_model(self, shape=None, label="プロジェクトの再構成形状"):
        project = self.project
        vertices = project.surface.mesh.vertices
        try:
            if shape is None:
                shape = project.graph.get("detailed").shape
            if self.last_inspection is None or self.last_inspection[0] is not shape:
                progress = qt.QProgressDialog("元STLの頂点から境界面まで測定中…", "中止", 0, len(vertices), self)
                progress.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
                progress.setMinimumDuration(200)
                progress.setAutoReset(False)

                def advance(count):
                    progress.setValue(count)
                    if progress.wasCanceled():
                        raise InterruptedError

                try:
                    distances = boundary_distances(vertices, shape, advance)
                finally:
                    progress.close()
                    progress.deleteLater()
                self.last_inspection = shape, distances
            regions, estimated, reason = regions_for(project)
            accepted, value = show_report(self, self.last_inspection[1], regions, estimated, reason,
                                          project.inspection_tolerance, label)
            if accepted and value != project.inspection_tolerance:
                project.inspection_tolerance = value
                self.dirty = True
            tolerance = project.inspection_tolerance if project.inspection_tolerance is not None else estimated
            self.update_inspection_tab(shape, self.last_inspection[1], tolerance)
        except InterruptedError:
            self.statusBar().showMessage("一致率の測定を中止しました。")
        except Exception as exc:
            qt.QMessageBox.warning(self, "一致率の検査", str(exc))

    def clear_inspection(self):
        self.inspect_view.clear()
        self.inspect_view.samples = None
        self.inspect_view.unsetCursor()
        self.last_inspection = None
        self.inspection_snapshot = None
        self.local_summary.clear()
        self.inspect_summary.setText("「検査」メニューから形状比較を実行してください。")
        self.histogram.clear_data()

    def inspect_circle(self, ids):
        if not len(ids):
            self.local_summary.setText("円内に見えている元STL頂点がありません。")
            return
        shape, distances = self.inspection_snapshot
        points = self.surface.mesh.vertices[ids]
        try:
            signed = signed_errors(shape, points, distances[ids])
            radii = radius_deltas(shape, points, distances[ids])
        except (ValueError, RuntimeError) as exc:
            self.local_summary.setText(str(exc))
            return
        summary = (f"{len(ids)}頂点　符号付き最大 {signed.max():+.6g} mm　平均 {signed.mean():+.6g} mm　"
                   f"RMS {np.sqrt(np.mean(signed**2)):.6g} mm")
        for radius, delta in radii:
            summary += f"　R{radius:.5g} の半径差 {delta:+.5g} mm"
        self.local_summary.setText(summary)

    def update_inspection_tab(self, shape, distances, tolerance):
        self.inspect_view.clear()
        points, cells = preview_mesh(shape)
        self.inspect_view.add_mesh(
            pv.PolyData(points, cells), color="white", opacity=0.35, show_edges=True,
            name="occt-tessellation", pickable=False,
        )
        heatmap = self.poly.copy()
        heatmap.point_data["deviation_mm"] = distances
        self.inspect_view.add_mesh(
            heatmap, scalars="deviation_mm", cmap="turbo", show_scalar_bar=True,
            scalar_bar_args={"title": "偏差 (mm)"}, name="deviation-heatmap", pickable=False,
        )
        heatmap.point_data["source_id"] = np.arange(heatmap.n_points)
        self.inspection_snapshot = shape, distances
        self.inspect_view.samples = heatmap
        self.inspect_view.setCursor(self.inspect_view.probe_cursor)
        self.local_summary.setText("円を合わせて右クリックすると、円内の頂点を測定します。")
        self.inspect_view.reset_camera()
        self.histogram.set_data(distances, tolerance)
        matched = matched_count(distances, tolerance)
        self.inspect_summary.setText(
            f"一致率 {100*matched/len(distances):.3f}%（{matched} / {len(distances)} 頂点、許容誤差 {tolerance:.6g} mm、"
            f"最大偏差 {distances.max():.6g} mm）"
        )

    def edit_units(self):
        result = unit_dialog(self, self.project)
        if result is not None:
            self.project.set_units(*result)
            self.edited()

    def toggle_wire(self, enabled):
        self.project.appearance = replace(self.project.appearance, wire=enabled)
        self.dirty = True
        self.refresh_wire()

    def edit_appearance(self):
        prefs = appearance_dialog(self, self.project.appearance)
        if prefs is not None and prefs != self.project.appearance:
            self.project.appearance = prefs
            self.dirty = True
            apply_theme(self, prefs.theme)
            self.refresh_wire()

    def refresh_source_edges(self):
        if self.surface is None or self.project is None:
            return
        self.view.remove_actor("source-edges", render=False)
        if self.project.appearance.wire:
            return
        edges = visible_preview_edges(self.surface, self.project.graph.get("groups"))
        if len(edges):
            wire = pv.PolyData()
            wire.points = self.surface.mesh.vertices
            wire.lines = np.column_stack((np.full(len(edges), 2), edges)).ravel()
            self.view.add_mesh(wire, name="source-edges", color="black", line_width=1,
                               lighting=False, pickable=False, reset_camera=False)

    def refresh_wire(self):
        prefs = self.project.appearance
        self.source_actor.prop.show_edges = False
        self.refresh_source_edges()
        self.view.remove_actor("unit-wire", render=False)
        base_actor = self.view.renderer.actors.get("base")
        if base_actor is not None:
            base_actor.prop.show_edges = not prefs.wire and not self.machine_export.isEnabled()
        self.legend.clear()
        if prefs.wire:
            mesh = (self.project.graph.get("base") if self.save_base_action.isEnabled()
                    else self.surface.mesh)
            edges = (visible_preview_edges(self.surface, self.project.graph.get("groups"))
                     if mesh is self.surface.mesh else mesh.edges_unique)
            probabilities = wire_scores(mesh.vertices, edges, self.project.graph.get("dimensions"),
                                        self.project.graph.get("unit_rules"), max(mesh.scale * 1e-6, .001))
            wire = pv.PolyData()
            wire.points = mesh.vertices
            wire.lines = np.column_stack((np.full(len(edges), 2), edges)).ravel()
            endpoints = (prefs.metric, prefs.imperial)
            wire.cell_data["unit_rgb"] = colors(probabilities, endpoints)
            self.view.add_mesh(wire, name="unit-wire", scalars="unit_rgb", rgb=True, lighting=False,
                               line_width=2, pickable=False, reset_camera=False, show_scalar_bar=False)
            middle = bytes(colors([.5], endpoints)[0]).hex()
            self.legend.setText(f'<font color="{prefs.metric}">■</font> mm　'
                                f'<font color="#{middle}">■</font> 不明　'
                                f'<font color="{prefs.imperial}">■</font> inch')
        self.view.render()

    def edit_base(self):
        try:
            choice = base_dialog(self, self.project)
            if choice is not None:
                self.project.set_base(*choice)
                self.edited()
        except (ValueError, RuntimeError) as exc:
            qt.QMessageBox.warning(self, "基礎形状", str(exc))

    def preview_base(self):
        self.view.remove_actor("base", render=False)
        self.machine_export.setEnabled(False)
        self.machine_action.setEnabled(False)
        self.detail_action.setEnabled(False)
        self.base_action.setEnabled(self.project.reference is not None and bool(self.project.graph.get("groups")))
        self.save_base_action.setEnabled(False)
        if self.project.graph.get("base_selection") is None:
            self.view.render()
            return
        try:
            mesh = self.project.graph.get("base")
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            self.view.render()
            return
        self.save_base_action.setEnabled(True)
        self.detail_action.setEnabled(True)
        self.machine_action.setEnabled(any(self.project.graph.get(key) for key in ("cones", "spheres", "cylinders")))
        if self.project.graph.get("operations") or self.project.graph.get("edge_details"):
            try:
                built = self.project.graph.get("detailed")
                points, cells = preview_mesh(built.shape)
                self.view.add_mesh(pv.PolyData(points, cells), color="lightgreen", opacity=.6,
                                   name="base", pickable=False, reset_camera=False)
                if built.failed:
                    errors = " / ".join(f"辺 {r.edge_index}：{r.error}" for r in built.failed)
                    self.statusBar().showMessage(f"成功した加工のみ表示中。未適用 {errors}")
                    return
                self.machine_export.setEnabled(True)
                self.statusBar().showMessage("加工済みソリッドを表示中")
                return
            except Exception as exc:
                self.statusBar().showMessage(f"加工結果を表示できません：{exc}")
                self.view.render()
                return
        cells = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
        poly = pv.PolyData(mesh.vertices, cells)
        self.view.add_mesh(poly, color="lightgreen", opacity=0.45, show_edges=True, name="base",
                           pickable=False, reset_camera=False)
        self.save_base_action.setEnabled(True)
        self.statusBar().showMessage(f"基礎形状の体積：{mesh.volume:.6g} mm³")

    def edit_details(self):
        graph = self.project.graph
        try:
            solid = build_solid(graph.get("base"))
            edges = {edge.index: edge for edge in shape_edges(solid)}
            index = graph.get("plane_index")
            available = sorted(set(range(len(index.cells))) - set(self.entity_rows))
            found = detect_edge_candidates(index, solid, available)
            saved = graph.get("edge_details")
            rows = {entry[0]: entry for entry in saved}
            for c in found:
                rows.setdefault(c.edge_index, (c.edge_index, c.kind, c.radius, c.distance1,
                                               c.distance2, c.width, "before"))
            if not rows:
                self.statusBar().showMessage("未確定の面片に辺加工の候補がありません。")
                return

            def preview(edge_id):
                self.view.remove_actor("detail-edge", render=False)
                if edge_id in edges:
                    edge = edges[edge_id]
                    self.view.add_mesh(pv.Line(edge.start, edge.end), name="detail-edge",
                                       color="magenta", line_width=5, pickable=False, reset_camera=False)

            unit = graph.get("unit_rules")[0]
            if unit == "auto":
                unit = inferred(global_probability(graph.get("dimensions")))
            dialog = EdgeDetailDialog(self, list(rows.values()), "inch" if unit == "inch" else "mm",
                                      enabled={e[0] for e in saved}, preview=preview)
            if dialog.exec():
                self.project.set_edge_details(dialog.details())
                self.edited()
        except (ValueError, RuntimeError) as exc:
            qt.QMessageBox.warning(self, "辺加工", str(exc))
        finally:
            self.view.remove_actor("detail-edge")

    def edit_machining(self):
        operations = edit_operations(self, self.project)
        if operations is not None:
            self.project.set_operations(operations)
            self.edited()

    def export_machined(self):
        filename, _ = qt.QFileDialog.getSaveFileName(self, "加工結果を保存", "", "STEP (*.step *.stp)")
        if filename:
            try:
                path = Path(filename)
                if path.suffix.lower() not in {".step", ".stp"}:
                    raise ValueError("保存先には.stepまたは.stpを指定してください。")
                export_features(self.project.graph.get("detailed").shape, path)
                self.statusBar().showMessage(f"曲面を確認して {path.name} を保存しました。")
            except Exception as exc:
                qt.QMessageBox.warning(self, "加工結果の出力", str(exc))

    def export_base(self):
        filename, _ = qt.QFileDialog.getSaveFileName(self, "基礎形状を保存", "", "STEP (*.step *.stp)")
        if filename:
            try:
                path = Path(filename)
                if path.suffix.lower() not in {".step", ".stp"}:
                    raise ValueError("保存先には.stepまたは.stpを指定してください。")
                shape = build_solid(self.project.graph.get("base"))
                write_step(shape, path)
                self.statusBar().showMessage(f"{path.name} を保存しました。")
            except Exception as exc:
                qt.QMessageBox.warning(self, "基礎形状の出力", str(exc))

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
