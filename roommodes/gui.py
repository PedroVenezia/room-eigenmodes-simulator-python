"""PySide6 desktop GUI for the Room Eigenmodes Simulator (Python edition).

A minimal but complete interface, inspired by the original COMSOL
application: import a room model, build a volumetric mesh, compute the
acoustic eigenfrequencies and visualise/export the results.
"""
from __future__ import annotations

import os
import sys
import traceback
from datetime import date

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from .export import export_table_txt
from .geometry import (
    UNIT_SCALES,
    GeometryError,
    VolumeMesh,
    load_stl_and_mesh,
)
from .report import ReportMetadata, generate_report
from .solver import SPEED_OF_SOUND_DEFAULT, ModeResult, SolveResult, solve_eigenmodes
from .visualize import (
    PRESSURE_CMAP,
    SPL_MAX_DB,
    SPL_MIN_DB,
    build_grid,
    relative_spl_db,
)

MESH_RESOLUTION_FACTORS = {
    "Baja": 1.8,
    "Normal": 1.0,
    "Alta": 0.6,
    "Muy alta": 0.35,
}

SUPPORTED_FORMATS = "Modelos 3D (*.stl *.step *.stp *.brep)"


class MeshWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, path: str, mesh_size: float | None, unit_scale: float | None = None):
        super().__init__()
        self.path = path
        self.mesh_size = mesh_size
        self.unit_scale = unit_scale

    def run(self):
        try:
            mesh = load_stl_and_mesh(
                self.path, mesh_size=self.mesh_size, unit_scale=self.unit_scale
            )
            self.finished_ok.emit(mesh)
        except GeometryError as exc:
            self.failed.emit(str(exc))
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())


class SolveWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        mesh: VolumeMesh,
        n_modes: int,
        f_min: float,
        c: float,
        f_max: float | None = None,
    ):
        super().__init__()
        self.mesh = mesh
        self.n_modes = n_modes
        self.f_min = f_min
        self.f_max = f_max
        self.c = c

    def run(self):
        try:
            result = solve_eigenmodes(
                self.mesh,
                n_modes=self.n_modes,
                f_min_hz=self.f_min,
                f_max_hz=self.f_max,
                speed_of_sound=self.c,
            )
            self.finished_ok.emit(result)
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())


class ReportWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, result: SolveResult, output_path: str, metadata: ReportMetadata):
        super().__init__()
        self.result = result
        self.output_path = output_path
        self.metadata = metadata

    def run(self):
        try:
            path = generate_report(
                self.result,
                self.output_path,
                self.metadata,
                progress_callback=lambda d, t: self.progress.emit(d, t),
            )
            self.finished_ok.emit(path)
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())


class ReportDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generar reporte")
        layout = QFormLayout(self)

        self.title_edit = QLineEdit("Reporte de modos propios de sala")
        self.author_edit = QLineEdit()
        self.company_edit = QLineEdit()
        self.version_edit = QLineEdit("1.0")
        self.summary_edit = QTextEdit()
        self.summary_edit.setFixedHeight(80)

        layout.addRow("Titulo", self.title_edit)
        layout.addRow("Autor", self.author_edit)
        layout.addRow("Empresa", self.company_edit)
        layout.addRow("Version", self.version_edit)
        layout.addRow("Resumen", self.summary_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def metadata(self) -> ReportMetadata:
        return ReportMetadata(
            title=self.title_edit.text() or "Reporte de modos propios de sala",
            author=self.author_edit.text(),
            company=self.company_edit.text(),
            report_date=date.today(),
            version=self.version_edit.text(),
            summary=self.summary_edit.toPlainText(),
        )


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Room Eigenmodes Simulator (Python)")
        self.resize(1200, 800)

        self.mesh: VolumeMesh | None = None
        self.result: SolveResult | None = None
        self.grid = None
        self.current_path: str | None = None
        self._current_mode: ModeResult | None = None
        self._clip_plane_origin: np.ndarray | None = None
        self._clip_plane_normal: np.ndarray | None = None

        self._build_ui()
        self.statusBar().showMessage("Listo. Importe un modelo para comenzar.")

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter)

        # --- left: controls ---
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)

        import_group = QGroupBox("Modelo")
        import_layout = QVBoxLayout(import_group)
        self.import_button = QPushButton("Importar modelo (.stl/.step)")
        self.import_button.clicked.connect(self.on_import)
        self.path_label = QLabel("(ningun modelo importado)")
        self.path_label.setWordWrap(True)
        import_layout.addWidget(self.import_button)
        import_layout.addWidget(self.path_label)

        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(list(MESH_RESOLUTION_FACTORS.keys()))
        self.resolution_combo.setCurrentText("Normal")
        res_row = QFormLayout()
        res_row.addRow("Resolucion de malla", self.resolution_combo)
        import_layout.addLayout(res_row)

        self.unit_combo = QComboBox()
        self.unit_combo.addItem("Automático (detectar)")
        self.unit_combo.addItems(list(UNIT_SCALES.keys()))
        self.unit_combo.setCurrentIndex(0)
        unit_row = QFormLayout()
        unit_row.addRow("Unidades del modelo", self.unit_combo)
        import_layout.addLayout(unit_row)
        controls_layout.addWidget(import_group)

        calc_group = QGroupBox("Calcular")
        calc_layout = QFormLayout(calc_group)
        self.n_modes_spin = QSpinBox()
        self.n_modes_spin.setRange(1, 2000)
        self.n_modes_spin.setValue(20)
        self.f_min_spin = QDoubleSpinBox()
        self.f_min_spin.setRange(0.0, 1000.0)
        self.f_min_spin.setValue(20.0)
        self.f_max_check = QCheckBox("Calcular todos los modos hasta (Hz)")
        self.f_max_check.setChecked(False)
        self.f_max_check.toggled.connect(
            lambda checked: self.f_max_spin.setEnabled(checked)
        )
        self.f_max_spin = QDoubleSpinBox()
        self.f_max_spin.setRange(1.0, 5000.0)
        self.f_max_spin.setValue(250.0)
        self.f_max_spin.setEnabled(False)
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(100.0, 500.0)
        self.speed_spin.setValue(SPEED_OF_SOUND_DEFAULT)
        calc_layout.addRow("Cantidad minima de frecuencias", self.n_modes_spin)
        calc_layout.addRow("Calcular desde (Hz)", self.f_min_spin)
        calc_layout.addRow(self.f_max_check, self.f_max_spin)
        calc_layout.addRow("Velocidad del sonido (m/s)", self.speed_spin)
        self.calculate_button = QPushButton("Calcular")
        self.calculate_button.clicked.connect(self.on_calculate)
        self.calculate_button.setEnabled(False)
        calc_layout.addRow(self.calculate_button)
        controls_layout.addWidget(calc_group)

        results_group = QGroupBox("Resultados")
        results_layout = QVBoxLayout(results_group)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Modo", "Frecuencia (Hz)"])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        self.table.itemSelectionChanged.connect(self.on_mode_selected)
        results_layout.addWidget(self.table)

        self.clip_plane_check = QCheckBox("Plano de corte interactivo (ver interior)")
        self.clip_plane_check.setChecked(False)
        self.clip_plane_check.toggled.connect(self.on_clip_plane_toggled)
        results_layout.addWidget(self.clip_plane_check)

        export_row = QHBoxLayout()
        self.export_button = QPushButton("Exportar tabla")
        self.export_button.clicked.connect(self.on_export_table)
        self.export_button.setEnabled(False)
        self.report_button = QPushButton("Generar reporte")
        self.report_button.clicked.connect(self.on_generate_report)
        self.report_button.setEnabled(False)
        export_row.addWidget(self.export_button)
        export_row.addWidget(self.report_button)
        results_layout.addLayout(export_row)
        controls_layout.addWidget(results_group, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        controls_layout.addWidget(self.progress_bar)

        splitter.addWidget(controls)

        # --- right: 3D viewer ---
        self.plotter = QtInteractor(self)
        self.plotter.set_background("white")
        splitter.addWidget(self.plotter.interactor)
        splitter.setStretchFactor(1, 1)

        self.setStatusBar(QStatusBar())

    # ------------------------------------------------------------- actions
    def on_import(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Importar modelo", "", SUPPORTED_FORMATS
        )
        if not path:
            return
        self.current_path = path
        self.path_label.setText(os.path.basename(path))
        self.statusBar().showMessage("Generando malla volumetrica...")
        self.import_button.setEnabled(False)

        factor = MESH_RESOLUTION_FACTORS[self.resolution_combo.currentText()]
        unit_label = self.unit_combo.currentText()
        self._unit_scale = UNIT_SCALES.get(unit_label)  # None if "Automático"
        self._mesh_worker = MeshWorker(path, None, self._unit_scale)
        self._mesh_scale_factor = factor
        self._mesh_worker.finished_ok.connect(self._on_mesh_ready_auto)
        self._mesh_worker.failed.connect(self.on_mesh_failed)
        self._mesh_worker.start()

    def _on_mesh_ready_auto(self, mesh: VolumeMesh):
        # the first pass used the auto mesh size; if the user picked a
        # non-"Normal" resolution, remesh at the scaled size.
        factor = self._mesh_scale_factor
        if abs(factor - 1.0) < 1e-9:
            self.on_mesh_ready(mesh)
            return

        bbox_diag = np.linalg.norm(mesh.points.max(axis=0) - mesh.points.min(axis=0))
        auto_size = bbox_diag / 40.0
        self._mesh_worker2 = MeshWorker(
            self.current_path, auto_size * factor, self._unit_scale
        )
        self._mesh_worker2.finished_ok.connect(self.on_mesh_ready)
        self._mesh_worker2.failed.connect(self.on_mesh_failed)
        self._mesh_worker2.start()

    def on_mesh_ready(self, mesh: VolumeMesh):
        self.mesh = mesh
        self.grid = build_grid(mesh)
        self._clip_plane_origin = None
        self._clip_plane_normal = None
        self.result = None
        self._current_mode = None
        self.table.setRowCount(0)
        self.export_button.setEnabled(False)
        self.report_button.setEnabled(False)
        self.calculate_button.setEnabled(True)
        self.import_button.setEnabled(True)
        self.statusBar().showMessage(
            f"Malla generada: {mesh.n_nodes} nodos, {mesh.n_tets} tetraedros."
        )
        if mesh.unit_warning:
            QMessageBox.warning(self, "Posible problema de unidades", mesh.unit_warning)
        self._render_geometry_preview()

    def _add_origin_axes(self):
        """Draw the STL's coordinate-system origin (0,0,0) and X/Y/Z axes."""
        axes_actor = self.plotter.add_axes_at_origin(
            x_color="red", y_color="green", z_color="blue", line_width=2
        )
        if self.grid is not None:
            bounds = self.grid.bounds
            diag = (
                (bounds[1] - bounds[0]) ** 2
                + (bounds[3] - bounds[2]) ** 2
                + (bounds[5] - bounds[4]) ** 2
            ) ** 0.5
            length = max(diag * 0.2, 1e-3)
            axes_actor.SetTotalLength(length, length, length)
        # The default caption size (25% x 10% of the viewport) makes the
        # X/Y/Z letters huge; shrink them to a small, readable label.
        for caption in (
            axes_actor.GetXAxisCaptionActor2D(),
            axes_actor.GetYAxisCaptionActor2D(),
            axes_actor.GetZAxisCaptionActor2D(),
        ):
            caption.SetWidth(0.025)
            caption.SetHeight(0.025)

    def _update_clip_plane_text(self, normal, origin):
        self.plotter.add_text(
            "Plano de corte  "
            f"origen=({origin[0]:.2f}, {origin[1]:.2f}, {origin[2]:.2f}) m   "
            f"normal=({normal[0]:.2f}, {normal[1]:.2f}, {normal[2]:.2f})",
            position="lower_left",
            font_size=10,
            color="black",
            name="clip_plane_coords",
        )

    def _add_interactive_clip(self, grid, **mesh_kwargs):
        """Add a movable/rotatable plane that clips `grid`, with live
        on-screen coordinates (origin + normal) of the plane."""
        bounds = grid.bounds
        initial_origin = (
            grid.center
            if self._clip_plane_origin is None
            else self._clip_plane_origin.copy()
        )
        initial_normal = (
            "x"
            if self._clip_plane_normal is None
            else self._clip_plane_normal.copy()
        )

        def callback(plane_normal, plane_origin):
            self._clip_plane_normal = np.asarray(plane_normal, dtype=float).copy()
            self._clip_plane_origin = np.asarray(plane_origin, dtype=float).copy()
            clipped = grid.clip(normal=plane_normal, origin=plane_origin, crinkle=False)
            self.plotter.add_mesh(clipped, name="clip_plane_result", **mesh_kwargs)
            self._update_clip_plane_text(plane_normal, plane_origin)

        self.plotter.add_plane_widget(
            callback,
            normal=initial_normal,
            origin=initial_origin,
            bounds=bounds,
            interaction_event="always",
        )

    def _render_geometry_preview(self):
        self.plotter.clear_plane_widgets()
        self.plotter.clear()
        self._add_origin_axes()
        if self.clip_plane_check.isChecked():
            self._add_interactive_clip(
                self.grid, color="lightgray", show_edges=True
            )
        else:
            surface = self.grid.extract_surface(algorithm="dataset_surface")
            self.plotter.add_mesh(surface, color="lightgray", show_edges=True)
        self.plotter.reset_camera()

    def on_mesh_failed(self, message: str):
        self.import_button.setEnabled(True)
        self.statusBar().showMessage("Error al generar la malla.")
        QMessageBox.critical(self, "Error de geometria", message)

    def on_calculate(self):
        if self.mesh is None:
            return
        self.calculate_button.setEnabled(False)
        self.statusBar().showMessage("Calculando autofrecuencias...")
        f_max = self.f_max_spin.value() if self.f_max_check.isChecked() else None
        self._solve_worker = SolveWorker(
            self.mesh,
            self.n_modes_spin.value(),
            self.f_min_spin.value(),
            self.speed_spin.value(),
            f_max,
        )
        self._solve_worker.finished_ok.connect(self.on_solve_ready)
        self._solve_worker.failed.connect(self.on_solve_failed)
        self._solve_worker.start()

    def on_solve_ready(self, result: SolveResult):
        self.result = result
        self.calculate_button.setEnabled(True)
        self.export_button.setEnabled(bool(result.modes))
        self.report_button.setEnabled(bool(result.modes))
        self.table.setRowCount(len(result.modes))
        for row, mode in enumerate(result.modes):
            self.table.setItem(row, 0, QTableWidgetItem(str(mode.index)))
            self.table.setItem(
                row, 1, QTableWidgetItem(f"{mode.frequency_hz:.2f}")
            )
        self.statusBar().showMessage(
            f"Se calcularon {len(result.modes)} modos."
        )
        if result.modes:
            self.table.selectRow(0)
        else:
            QMessageBox.warning(
                self,
                "No se encontraron modos",
                "Se calcularon 0 modos en el rango de frecuencia indicado.\n\n"
                "Causas comunes:\n"
                "- Las unidades del modelo no son metros (revise el aviso de "
                "unidades al importar, o elija manualmente la unidad correcta).\n"
                "- El rango 'Calcular desde (Hz)' / 'hasta (Hz)' no contiene "
                "ningun modo de esta sala (pruebe bajar el minimo o subir el "
                "maximo).",
            )

    def on_solve_failed(self, message: str):
        self.calculate_button.setEnabled(True)
        self.statusBar().showMessage("Error en el calculo.")
        QMessageBox.critical(self, "Error de calculo", message)

    def on_mode_selected(self):
        if self.result is None or self.grid is None:
            return
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        index = rows[0].row()
        mode: ModeResult = self.result.modes[index]
        self._plot_mode(mode)

    def _plot_mode(self, mode: ModeResult):
        self._current_mode = mode
        self.plotter.clear_plane_widgets()
        self.plotter.clear()
        self._add_origin_axes()
        grid = self.grid.copy()
        grid.point_data["spl_db"] = relative_spl_db(mode)

        if self.clip_plane_check.isChecked():
            self._add_interactive_clip(
                grid,
                scalars="spl_db",
                cmap=PRESSURE_CMAP,
                clim=(SPL_MIN_DB, SPL_MAX_DB),
                show_scalar_bar=True,
                scalar_bar_args={"title": "SPL relativo (dB)"},
            )
        else:
            surface = grid.extract_surface(algorithm="dataset_surface")
            self.plotter.add_mesh(
                surface,
                scalars="spl_db",
                cmap=PRESSURE_CMAP,
                clim=(SPL_MIN_DB, SPL_MAX_DB),
                show_scalar_bar=True,
                scalar_bar_args={"title": "SPL relativo (dB)"},
            )
            try:
                contours = surface.contour(isosurfaces=20, scalars="spl_db")
                if contours.n_points:
                    self.plotter.add_mesh(contours, color="black", line_width=1.0)
            except ValueError:
                pass

        self.plotter.add_text(
            f"Modo {mode.index}: {mode.frequency_hz:.2f} Hz", font_size=12
        )
        self.plotter.reset_camera()

    def on_clip_plane_toggled(self, _checked: bool):
        if self._current_mode is not None:
            self._plot_mode(self._current_mode)
        elif self.grid is not None:
            self._render_geometry_preview()

    def on_export_table(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar tabla", "frecuencias.txt", "Texto (*.txt)"
        )
        if not path:
            return
        export_table_txt(self.result, path)
        self.statusBar().showMessage(f"Tabla exportada a {path}")

    def on_generate_report(self):
        if self.result is None:
            return
        dialog = ReportDialog(self)
        if dialog.exec() != QDialog.Accepted:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Generar reporte", "reporte_modos.pdf", "PDF (*.pdf)"
        )
        if not path:
            return
        metadata = dialog.metadata()
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(self.result.modes))
        self.progress_bar.setValue(0)
        self.report_button.setEnabled(False)
        self._report_worker = ReportWorker(self.result, path, metadata)
        self._report_worker.progress.connect(
            lambda d, t: self.progress_bar.setValue(d)
        )
        self._report_worker.finished_ok.connect(self.on_report_ready)
        self._report_worker.failed.connect(self.on_report_failed)
        self._report_worker.start()

    def on_report_ready(self, path: str):
        self.progress_bar.setVisible(False)
        self.report_button.setEnabled(True)
        self.statusBar().showMessage(f"Reporte generado: {path}")
        QMessageBox.information(self, "Reporte generado", f"Reporte guardado en:\n{path}")

    def on_report_failed(self, message: str):
        self.progress_bar.setVisible(False)
        self.report_button.setEnabled(True)
        self.statusBar().showMessage("Error al generar el reporte.")
        QMessageBox.critical(self, "Error de reporte", message)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
