from __future__ import annotations

import time

from pathlib import Path
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

from oh_behave_pypi.camera_io import CameraController
from oh_behave_pypi.config import ExperimentConfig, load_config_file, save_default_config
from oh_behave_pypi.task_runner import TaskRunner
from oh_behave_pypi.teensy_io import TeensyController


class OhBehaveWindow(QMainWindow):
    def __init__(
        self,
        cfg: ExperimentConfig,
        teensy: TeensyController,
        camera: CameraController | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.teensy = teensy
        self.camera = camera or CameraController(cfg)
        self.runner = TaskRunner(cfg, teensy, camera=self.camera)
        self.selected_run_type = 1
        self._base_lores_w: int = cfg.cam_lores_res[0]
        self._cam_ui_override: bool = False

        self.setWindowTitle("oh_behave — Teensy 4.1 Behavioral Controller")
        self.resize(1380, 780)

        self._apply_dark_theme()
        self._build_ui()
        self._populate_ports()

        self._last_trace_seq: int = -1
        self._was_running: bool = False
        self._last_title: str = "Waiting to start"
        self._last_highlight: int = 0
        self._last_cam_seq: int = -1
        self._last_cam_status: tuple[bool, bool, str, tuple[int, int], int] | None = None

        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(33)
        self.ui_timer.timeout.connect(self._refresh_ui)
        self.ui_timer.start()

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #000000;
                color: #FFFFFF;
                font-family: 'DejaVu Sans', 'Segoe UI', sans-serif;
                font-size: 12px;
            }
            QPushButton {
                background-color: #111111;
                color: #FFFFFF;
                border: 1px solid #444444;
                padding: 5px 10px;
                border-radius: 3px;
            }
            QPushButton:hover {
                background-color: #222222;
                border-color: #75f5f3;
            }
            QPushButton:disabled {
                color: #666666;
                border-color: #222222;
            }
            QLineEdit, QComboBox {
                background-color: #0d0d0d;
                color: #FFFFFF;
                border: 1px solid #444444;
                padding: 4px 6px;
            }
            QLineEdit:disabled, QComboBox:disabled {
                color: #666666;
                border-color: #222222;
                background-color: #070707;
            }
            QCheckBox {
                spacing: 6px;
                color: #FFFFFF;
            }
            QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border: 1px solid #666666;
                background-color: #0d0d0d;
                border-radius: 2px;
            }
            QCheckBox::indicator:checked {
                background-color: #157e0b;
                border-color: #8ff575;
            }
            QTextEdit {
                background-color: #050505;
                color: #f9fcf9ff;
                border: 1px solid #333333;
                font-family: monospace;
            }
            QTabWidget::pane {
                border: 1px solid #333333;
            }
            QTabBar::tab {
                background: #111111;
                color: #CCCCCC;
                padding: 6px 14px;
            }
            QTabBar::tab:selected {
                background: #222222;
                color: #FFFFFF;
            }
            """
        )

    def _build_ui(self) -> None:
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        data_tab = QWidget()
        self.tabs.addTab(data_tab, "Data")

        grid = QGridLayout(data_tab)
        grid.setSpacing(6)

        conn_box = QHBoxLayout()
        conn_box.addWidget(QLabel("Port:"))
        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(120)
        conn_box.addWidget(self.port_combo)

        refresh_btn = QPushButton("↻")
        refresh_btn.setMaximumWidth(30)
        refresh_btn.clicked.connect(self._populate_ports)
        conn_box.addWidget(refresh_btn)

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self.toggle_serial)
        conn_box.addWidget(self.connect_btn)
        grid.addLayout(conn_box, 0, 0, 1, 4)

        id_box = QHBoxLayout()
        id_box.addWidget(QLabel("Run ID:"))
        self.id_edit = QLineEdit("NA")
        id_box.addWidget(self.id_edit)
        grid.addLayout(id_box, 1, 0, 1, 4)

        path_btn = QPushButton("Set Path")
        path_btn.clicked.connect(self._choose_save_path)
        grid.addWidget(path_btn, 0, 4, 1, 1)

        self.path_label = QLabel(str(Path.home() / "Desktop"))
        self.path_label.setStyleSheet("font-size: 14px; color: #FFFFFF;")
        grid.addWidget(self.path_label, 0, 5, 1, 15)

        outcome_box = QHBoxLayout()
        self.outcome_labels: dict[int, QLabel] = {}
        outcome_specs = [(1, "Hit"), (2, "Miss"), (3, "CW"), (4, "FA"), (5, "EL")]
        for idx, (code, name) in enumerate(outcome_specs):
            lbl = QLabel(name)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("font-size: 26px; font-weight: bold; color: #808080;")
            self.outcome_labels[code] = lbl
            outcome_box.addWidget(lbl)
            if idx < len(outcome_specs) - 1:
                sep = QLabel("|")
                sep.setAlignment(Qt.AlignCenter)
                sep.setStyleSheet("font-size: 26px; color: #FFFFFF;")
                outcome_box.addWidget(sep)
        grid.addLayout(outcome_box, 1, 5, 1, 10)

        run_type_box = QHBoxLayout()
        run_type_box.addWidget(QLabel("Run Type:"))
        self.detect_btn = QPushButton("Detect")
        self.pair_btn = QPushButton("Pair")
        self.live_btn = QPushButton("Live")
        self.detect_btn.clicked.connect(lambda: self._select_run_type(1))
        self.pair_btn.clicked.connect(lambda: self._select_run_type(2))
        self.live_btn.clicked.connect(lambda: self._select_run_type(4))
        run_type_box.addWidget(self.detect_btn)
        run_type_box.addWidget(self.pair_btn)
        run_type_box.addWidget(self.live_btn)
        grid.addLayout(run_type_box, 2, 0, 1, 4)
        self._select_run_type(1)

        flow_box = QHBoxLayout()
        self.begin_btn = QPushButton("Begin")
        self.end_btn = QPushButton("End")
        self.end_btn.setEnabled(False)
        self.begin_btn.clicked.connect(self.start_run)
        self.end_btn.clicked.connect(self.stop_run)
        self.save_video_cb = QCheckBox("Save Video")
        self.save_video_cb.setChecked(self.cfg.cam_enabled)
        self.save_video_cb.toggled.connect(self._on_save_video_toggled)
        flow_box.addWidget(self.begin_btn)
        flow_box.addWidget(self.end_btn)
        flow_box.addWidget(self.save_video_cb)
        grid.addLayout(flow_box, 3, 0, 1, 4)

        cfg_box = QHBoxLayout()
        cfg_box.addWidget(QLabel("Config:"))
        self.select_cfg_btn = QPushButton("Select File")
        self.create_cfg_btn = QPushButton("Create Default")
        self.select_cfg_btn.clicked.connect(self._select_config_file)
        self.create_cfg_btn.clicked.connect(self._create_default_config)
        cfg_box.addWidget(self.select_cfg_btn)
        cfg_box.addWidget(self.create_cfg_btn)
        grid.addLayout(cfg_box, 4, 0, 1, 4)

        self.config_path_edit = QLineEdit()
        self.config_path_edit.setPlaceholderText("Using startup defaults (no config file)")
        grid.addWidget(self.config_path_edit, 5, 0, 1, 4)

        self.notes_edit = QTextEdit()
        self.notes_edit.setPlainText("Notes Here ...")
        grid.addWidget(self.notes_edit, 6, 0, 3, 4)

        grid.addWidget(QLabel("Reward Port:"), 9, 0, 1, 2)
        rew_btn = QPushButton("Give Reward")
        rew_btn.clicked.connect(lambda: self.teensy.send("<S,8>"))
        grid.addWidget(rew_btn, 9, 2, 1, 2)

        grid.addWidget(QLabel("Valve 1:"), 10, 0, 1, 2)
        v1_open = QPushButton("Open")
        v1_close = QPushButton("Close")
        v1_open.clicked.connect(lambda: self.teensy.send("<S,5>"))
        v1_close.clicked.connect(lambda: self.teensy.send("<S,6>"))
        grid.addWidget(v1_open, 10, 2, 1, 1)
        grid.addWidget(v1_close, 10, 3, 1, 1)

        grid.addWidget(QLabel("Valve 2:"), 11, 0, 1, 2)
        v2_open = QPushButton("Open")
        v2_close = QPushButton("Close")
        v2_open.clicked.connect(lambda: self.teensy.send("<S,13>"))
        v2_close.clicked.connect(lambda: self.teensy.send("<S,14>"))
        grid.addWidget(v2_open, 11, 2, 1, 1)
        grid.addWidget(v2_close, 11, 3, 1, 1)

        pg.setConfigOptions(antialias=False)
        self.main_plot = pg.PlotWidget()
        self.main_plot.setBackground("#000000")
        self.main_plot.setTitle("Waiting to start", color="#FFFFFF", size="14pt")
        self.main_plot.setYRange(-1, 15, padding=0)
        self.main_plot.setXRange(0, self.cfg.n_sec_disp, padding=0)
        self.main_plot.setLabel("bottom", "SECS")
        self.main_plot.getAxis("left").setTicks(
            [
                [
                    (0, "Bar Code"),
                    (3, "Frames"),
                    (5, "Reward Valve"),
                    (7, "Remove Valve"),
                    (9, "Wheel"),
                    (11, "Opto"),
                    (13, "Piezo"),
                    (14, "Licks"),
                ]
            ]
        )

        palette = ["#75f5f3", "#75f5a7", "#f49234", "#5af434", "#f674e6", "#e8f028"]
        self.curves = [
            self.main_plot.plot(pen=pg.mkPen(palette[4], width=1)),
            self.main_plot.plot(pen=pg.mkPen(palette[0], width=1)),
            self.main_plot.plot(pen=pg.mkPen(palette[1], width=1)),
            self.main_plot.plot(pen=pg.mkPen(palette[2], width=1)),
            self.main_plot.plot(pen=pg.mkPen(palette[3], width=1)),
            self.main_plot.plot(pen=pg.mkPen(palette[4], width=1)),
            self.main_plot.plot(pen=pg.mkPen(palette[1], width=1)),
            self.main_plot.plot(
                pen=None,
                symbol="o",
                symbolSize=4,
                symbolBrush=pg.mkBrush(palette[5]),
                symbolPen=None,
            ),
        ]
        for curve in self.curves:
            curve.setClipToView(True)
            curve.setSkipFiniteCheck(True)
        grid.addWidget(self.main_plot, 2, 4, 10, 11)

        self.perf_plot = pg.PlotWidget()
        self.perf_plot.setBackground("#000000")
        self.perf_plot.setTitle("Performance", color="#FFFFFF", size="12pt")
        self.perf_plot.setYRange(0.3, 4.7, padding=0)
        self.perf_plot.setXRange(0, 10, padding=0)
        self.perf_plot.getAxis("left").setTicks(
            [[(1, "Hits"), (2, "Misses"), (3, "CWs"), (4, "FAs")]]
        )
        bar_brushes = [
            QColor(17, 138, 178),
            QColor(6, 214, 160),
            QColor(255, 209, 102),
            QColor(239, 71, 111),
        ]
        self.perf_bars = pg.BarGraphItem(
            x0=[0, 0, 0, 0],
            y=[1, 2, 3, 4],
            height=0.6,
            width=[0, 0, 0, 0],
            brushes=bar_brushes,
        )
        self.perf_plot.addItem(self.perf_bars)
        grid.addWidget(self.perf_plot, 1, 15, 4, 5)

        self.psych_plot = pg.PlotWidget()
        self.psych_plot.setBackground("#000000")
        self.psych_plot.setLabel("bottom", "Stimulus Amplitude")
        self.psych_plot.setLabel("left", "P(hit)")
        self.psych_plot.setYRange(0, 1.05, padding=0)
        x_ticks = [0.0] + list(self.cfg.sig_amps)
        self.psych_plot.setXRange(0, max(x_ticks) if max(x_ticks) > 0 else 1.0, padding=0.05)
        self.psych_plot.getAxis("bottom").setTicks([[(v, str(v)) for v in x_ticks]])
        self.psych_curve = self.psych_plot.plot(
            x_ticks,
            [0.0] * len(x_ticks),
            pen=pg.mkPen(QColor(131, 56, 236), width=2),
            symbol="o",
            symbolSize=8,
            symbolBrush=QColor(131, 56, 236),
        )
        grid.addWidget(self.psych_plot, 5, 15, 6, 5)

        quit_btn = QPushButton("Quit")
        quit_btn.setStyleSheet("font-size: 16px; font-weight: bold;")
        quit_btn.clicked.connect(self.close)
        grid.addWidget(quit_btn, 11, 18, 1, 2)

        for col in range(4, 15):
            grid.setColumnStretch(col, 2)
        for col in range(15, 20):
            grid.setColumnStretch(col, 2)

        cam_tab = QWidget()
        cam_layout = QVBoxLayout(cam_tab)
        cam_layout.setContentsMargins(10, 10, 10, 10)
        cam_layout.setSpacing(8)

        cam_controls = QHBoxLayout()
        self.cam_preview_btn = QPushButton("Start Preview")
        self.cam_preview_btn.setMinimumWidth(130)
        self.cam_preview_btn.clicked.connect(self._toggle_camera_preview)
        cam_controls.addWidget(self.cam_preview_btn)

        cam_controls.addWidget(QLabel("Zoom:"))
        self.cam_zoom_combo = QComboBox()
        for pct in range(25, 201, 25):
            self.cam_zoom_combo.addItem(f"{pct}%", pct)
        self.cam_zoom_combo.addItem("Fit", None)
        self.cam_zoom_combo.setCurrentText("100%")
        self.cam_zoom_combo.currentIndexChanged.connect(self._on_camera_zoom_changed)
        cam_controls.addWidget(self.cam_zoom_combo)

        cam_controls.addWidget(QLabel("Size:"))
        self.cam_res_combo = QComboBox()
        for res in (
            (320, 240),
            (640, 480),
            (800, 600),
            (1024, 768),
            (1280, 720),
            (1440, 1080),
            (1920, 1080),
        ):
            self.cam_res_combo.addItem(f"{res[0]}x{res[1]}", res)
        self.cam_res_combo.currentIndexChanged.connect(self._on_camera_stream_params_changed)
        cam_controls.addWidget(self.cam_res_combo)

        cam_controls.addWidget(QLabel("FPS:"))
        self.cam_fps_combo = QComboBox()
        for fps in (15, 30, 45, 60, 90, 120):
            self.cam_fps_combo.addItem(f"{fps}", fps)
        self.cam_fps_combo.currentIndexChanged.connect(self._on_camera_stream_params_changed)
        cam_controls.addWidget(self.cam_fps_combo)
        self._sync_camera_controls_from_cfg()

        self.cam_status_label = QLabel("Camera idle")
        self.cam_status_label.setStyleSheet("font-size: 13px; color: #CCCCCC; padding-left: 8px;")
        cam_controls.addWidget(self.cam_status_label, stretch=1)
        cam_layout.addLayout(cam_controls)

        self.cam_preview_label = QLabel("Preview stopped — click 'Start Preview' to view camera")
        self.cam_preview_label.setAlignment(Qt.AlignCenter)
        self.cam_preview_label.setMinimumSize(1, 1)
        self.cam_preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.cam_preview_label.setStyleSheet(
            "background-color: #050505; border: 1px solid #333333; color: #808080; font-size: 14px;"
        )
        cam_layout.addWidget(self.cam_preview_label, stretch=1)

        self.cam_tab_index = self.tabs.addTab(cam_tab, "Camera")
        self.tabs.currentChanged.connect(self._on_tab_changed)

    def _populate_ports(self) -> None:
        current = self.port_combo.currentText()
        self.port_combo.clear()
        ports = self.teensy.list_ports()
        self.port_combo.addItems(ports)
        if self.cfg.serial_port and self.cfg.serial_port in ports:
            self.port_combo.setCurrentText(self.cfg.serial_port)
        elif current in ports:
            self.port_combo.setCurrentText(current)

    def toggle_serial(self) -> None:
        if self.teensy.is_connected:
            self.stop_run()
            self.teensy.disconnect()
            self.connect_btn.setText("Connect")
            self.port_combo.setEnabled(True)
        else:
            port = self.port_combo.currentText().strip()
            if not port:
                QMessageBox.warning(self, "No Serial Port", "No serial port selected.")
                return
            try:
                self.teensy.connect(port)
            except Exception as exc:
                QMessageBox.critical(self, "Serial Connection Failed", str(exc))
                return
            self.connect_btn.setText("Disconnect")
            self.port_combo.setEnabled(False)
            time.sleep(0.2)
            print("Stream stats:", self.teensy.get_stream_stats())

    def _choose_save_path(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", self.path_label.text()
        )
        if folder:
            self.path_label.setText(folder)

    def _update_plot_axes(self) -> None:
        self.main_plot.setXRange(0, self.cfg.n_sec_disp, padding=0)
        x_ticks = [0.0] + list(self.cfg.sig_amps)
        self.psych_plot.setXRange(0, max(x_ticks) if max(x_ticks) > 0 else 1.0, padding=0.05)
        self.psych_plot.getAxis("bottom").setTicks([[(v, str(v)) for v in x_ticks]])
        self.psych_curve.setData(x_ticks, [0.0] * len(x_ticks))

    def _sync_camera_controls_from_cfg(self) -> None:
        self.cam_res_combo.blockSignals(True)
        res_idx = self.cam_res_combo.findData(self.cfg.cam_res)
        if res_idx < 0:
            w, h = self.cfg.cam_res
            self.cam_res_combo.addItem(f"{w}x{h}", self.cfg.cam_res)
            res_idx = self.cam_res_combo.count() - 1
        self.cam_res_combo.setCurrentIndex(res_idx)
        self.cam_res_combo.blockSignals(False)

        self.cam_fps_combo.blockSignals(True)
        fps_idx = self.cam_fps_combo.findData(self.cfg.cam_fps)
        if fps_idx < 0:
            self.cam_fps_combo.addItem(f"{self.cfg.cam_fps}", self.cfg.cam_fps)
            fps_idx = self.cam_fps_combo.count() - 1
        self.cam_fps_combo.setCurrentIndex(fps_idx)
        self.cam_fps_combo.blockSignals(False)

    def _on_camera_stream_params_changed(self, _index: int) -> None:
        if self.camera.get_status()["recording"]:
            self._sync_camera_controls_from_cfg()
            return
        new_res = self.cam_res_combo.currentData()
        new_fps = self.cam_fps_combo.currentData()
        if not new_res or not new_fps:
            return
        w, h = int(new_res[0]), int(new_res[1])
        lores_w = max(2, (min(self._base_lores_w, w) // 2) * 2)
        lores_h = max(2, min(h, (int(round(lores_w * h / w)) // 2) * 2))

        self.cfg.cam_res = (w, h)
        self.cfg.cam_lores_res = (lores_w, lores_h)
        self.cfg.cam_fps = int(new_fps)
        self.runner.cfg.cam_res = (w, h)
        self.runner.cfg.cam_lores_res = (lores_w, lores_h)
        self.runner.cfg.cam_fps = int(new_fps)
        self._cam_ui_override = True
        self._last_cam_seq = -1
        self._last_cam_status = None
        self.camera.apply_config(self.cfg)

    def _on_save_video_toggled(self, checked: bool) -> None:
        self.cfg.cam_enabled = checked
        self.runner.cfg.cam_enabled = checked
        self._last_cam_status = None

    def _load_and_apply_config(
        self,
        file_path: str,
        sync_teensy: bool = True,
        sync_video_cb: bool = True,
        sync_cam_controls: bool = True,
    ) -> bool:
        try:
            new_cfg = load_config_file(file_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Configuration Error", f"Failed to load configuration:\n{exc}"
            )
            return False

        if not sync_video_cb:
            new_cfg.cam_enabled = self.save_video_cb.isChecked()
        else:
            self.save_video_cb.blockSignals(True)
            self.save_video_cb.setChecked(new_cfg.cam_enabled)
            self.save_video_cb.blockSignals(False)

        if sync_cam_controls:
            self._base_lores_w = new_cfg.cam_lores_res[0]
            self._cam_ui_override = False
        elif self._cam_ui_override:
            new_cfg.cam_res = self.cfg.cam_res
            new_cfg.cam_lores_res = self.cfg.cam_lores_res
            new_cfg.cam_fps = self.cfg.cam_fps

        self.cfg = new_cfg
        self.teensy.apply_config(new_cfg, sync_teensy=sync_teensy)
        self.runner.apply_config(new_cfg)
        self.camera.apply_config(new_cfg)
        self._sync_camera_controls_from_cfg()
        self._last_trace_seq = -1
        self._last_cam_seq = -1
        self._last_cam_status = None
        self._update_plot_axes()

        if not self.teensy.is_connected and new_cfg.serial_port:
            ports = [self.port_combo.itemText(i) for i in range(self.port_combo.count())]
            if new_cfg.serial_port in ports:
                self.port_combo.setCurrentText(new_cfg.serial_port)
        return True

    def _select_config_file(self) -> None:
        current = self.config_path_edit.text().strip()
        start_dir = str(Path(current).parent) if current else self.path_label.text()
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Configuration File",
            start_dir,
            "TOML Config (*.toml);;All Files (*)",
        )
        if not file_path:
            return
        if self._load_and_apply_config(file_path, sync_teensy=self.teensy.is_connected):
            self.config_path_edit.setText(file_path)

    def _create_default_config(self) -> None:
        current = self.config_path_edit.text().strip()
        base_dir = str(Path(current).parent) if current else self.path_label.text()
        default_target = str(Path(base_dir) / "oh_behave_config.toml")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Create Default Configuration File",
            default_target,
            "TOML Config (*.toml);;All Files (*)",
        )
        if not file_path:
            return
        if not Path(file_path).suffix:
            file_path += ".toml"
        try:
            saved_path = save_default_config(file_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Save Error", f"Failed to create configuration file:\n{exc}"
            )
            return
        self.config_path_edit.setText(str(saved_path))
        self._load_and_apply_config(str(saved_path), sync_teensy=self.teensy.is_connected)

    def _on_tab_changed(self, index: int) -> None:
        is_cam_tab = index == self.cam_tab_index
        self.camera.set_preview_tab_visible(is_cam_tab)
        if is_cam_tab:
            self._last_cam_seq = -1

    def _on_camera_zoom_changed(self, _index: int) -> None:
        self._last_cam_seq = -1
        self._refresh_camera_tab()

    def _toggle_camera_preview(self) -> None:
        status = self.camera.get_status()
        if status["previewing"]:
            self.camera.stop_preview()
            self.cam_preview_btn.setText("Start Preview")
            self.cam_preview_label.setPixmap(QPixmap())
            self.cam_preview_label.setText("Preview stopped — click 'Start Preview' to view camera")
        else:
            ok, err = self.camera.start_preview()
            if not ok:
                QMessageBox.warning(
                    self, "Camera Preview Error", f"Could not start camera preview:\n{err}"
                )
                return
            self.cam_preview_btn.setText("Stop Preview")
            self.cam_preview_label.setText("Waiting for frames...")
        self._last_cam_status = None

    def _refresh_camera_tab(self) -> None:
        status = self.camera.get_status()
        previewing = bool(status["previewing"])
        recording = bool(status["recording"])
        err = str(status["last_error"])
        status_key = (previewing, recording, err, self.cfg.cam_res, self.cfg.cam_fps)

        if status_key != self._last_cam_status:
            self._last_cam_status = status_key
            self.cam_preview_btn.setText("Stop Preview" if previewing else "Start Preview")
            self.cam_res_combo.setEnabled(not recording)
            self.cam_fps_combo.setEnabled(not recording)
            rec_w, rec_h = self.cfg.cam_res
            if err:
                self.cam_status_label.setText(f"Camera error: {err}")
                self.cam_status_label.setStyleSheet("font-size: 13px; color: #EF476F; padding-left: 8px;")
            elif recording and previewing:
                self.cam_status_label.setText(
                    f"● REC + Preview | {rec_w}x{rec_h} @ {self.cfg.cam_fps} fps (H.264)"
                )
                self.cam_status_label.setStyleSheet(
                    "font-size: 13px; font-weight: bold; color: #EF476F; padding-left: 8px;"
                )
            elif recording:
                self.cam_status_label.setText(
                    f"● REC | {rec_w}x{rec_h} @ {self.cfg.cam_fps} fps (H.264)"
                )
                self.cam_status_label.setStyleSheet(
                    "font-size: 13px; font-weight: bold; color: #EF476F; padding-left: 8px;"
                )
            elif previewing:
                self.cam_status_label.setText(
                    f"Previewing ({self.cfg.cam_preview_hz} Hz) | Record target: {rec_w}x{rec_h} @ {self.cfg.cam_fps} fps"
                )
                self.cam_status_label.setStyleSheet("font-size: 13px; color: #75F5F3; padding-left: 8px;")
            else:
                state_str = "Enabled for runs" if self.cfg.cam_enabled else "Disabled in config"
                self.cam_status_label.setText(
                    f"Idle ({state_str}) | {rec_w}x{rec_h} @ {self.cfg.cam_fps} fps"
                )
                self.cam_status_label.setStyleSheet("font-size: 13px; color: #CCCCCC; padding-left: 8px;")

        if self.tabs.currentIndex() == self.cam_tab_index and previewing:
            frame_pkt = self.camera.get_latest_frame(self._last_cam_seq)
            if frame_pkt is not None:
                seq, frame = frame_pkt
                self._last_cam_seq = seq
                h, w = frame.shape
                img = QImage(frame.data, w, h, w, QImage.Format.Format_Grayscale8)
                pixmap = QPixmap.fromImage(img)
                zoom_pct = self.cam_zoom_combo.currentData()
                if zoom_pct is None:
                    target_sz = self.cam_preview_label.contentsRect().size()
                    if target_sz.width() > 10 and target_sz.height() > 10:
                        pixmap = pixmap.scaled(
                            target_sz, Qt.KeepAspectRatio, Qt.FastTransformation
                        )
                elif zoom_pct != 100:
                    target_w = max(1, (w * int(zoom_pct)) // 100)
                    target_h = max(1, (h * int(zoom_pct)) // 100)
                    pixmap = pixmap.scaled(
                        target_w, target_h, Qt.KeepAspectRatio, Qt.FastTransformation
                    )
                self.cam_preview_label.setPixmap(pixmap)

    def _select_run_type(self, run_type: int) -> None:
        self.selected_run_type = run_type
        active_style = "background-color: #1f4e5f; border-color: #75f5f3; font-weight: bold;"
        self.detect_btn.setStyleSheet(active_style if run_type == 1 else "")
        self.pair_btn.setStyleSheet(active_style if run_type == 2 else "")
        self.live_btn.setStyleSheet(active_style if run_type == 4 else "")
        self.runner.set_idle_title_for_mode(run_type)

    def start_run(self) -> None:
        cfg_path = self.config_path_edit.text().strip()
        if cfg_path:
            if not self._load_and_apply_config(
                cfg_path,
                sync_teensy=self.teensy.is_connected,
                sync_video_cb=False,
                sync_cam_controls=False,
            ):
                return
        else:
            self.cfg.cam_enabled = self.save_video_cb.isChecked()

        self._cam_ui_override = False
        self.teensy.clear_traces()
        self._last_trace_seq = -1
        if not self.teensy.is_connected:
            QMessageBox.warning(self, "Not Connected", "Connect to the Teensy serial port first.")
            return
        self.begin_btn.setEnabled(False)
        self.end_btn.setEnabled(True)
        self.detect_btn.setEnabled(False)
        self.pair_btn.setEnabled(False)
        self.live_btn.setEnabled(False)
        self.select_cfg_btn.setEnabled(False)
        self.create_cfg_btn.setEnabled(False)
        self.config_path_edit.setEnabled(False)
        self.save_video_cb.setEnabled(False)
        if self.cfg.cam_enabled and self.selected_run_type != 4:
            self.cam_res_combo.setEnabled(False)
            self.cam_fps_combo.setEnabled(False)
        self.runner.start(
            run_type=self.selected_run_type,
            base_save_dir=self.path_label.text(),
            run_id_prefix=self.id_edit.text(),
            get_notes_text=self.notes_edit.toPlainText,
            config_path=cfg_path,
        )

    def stop_run(self) -> None:
        self.runner.stop()
        self._set_idle_buttons()

    def _set_idle_buttons(self) -> None:
        self.begin_btn.setEnabled(True)
        self.end_btn.setEnabled(False)
        self.detect_btn.setEnabled(True)
        self.pair_btn.setEnabled(True)
        self.live_btn.setEnabled(True)
        self.select_cfg_btn.setEnabled(True)
        self.create_cfg_btn.setEnabled(True)
        self.config_path_edit.setEnabled(True)
        self.save_video_cb.setEnabled(True)
        if not self.camera.get_status()["recording"]:
            self.cam_res_combo.setEnabled(True)
            self.cam_fps_combo.setEnabled(True)

    def _refresh_ui(self) -> None:
        state = self.runner.snapshot_ui_state()
        is_running = state["is_running"]

        if is_running:
            self._was_running = True
            display_data = self.teensy.get_display_traces(self._last_trace_seq)
            if display_data is not None:
                seq, x_lines, y_lines, x_licks, y_licks = display_data
                self._last_trace_seq = seq
                if x_lines.size > 0:
                    for idx in range(7):
                        self.curves[idx].setData(x_lines, y_lines[idx])
                    self.curves[7].setData(x_licks, y_licks)
                else:
                    for curve in self.curves:
                        curve.setData([], [])
        else:
            if self._was_running:
                self._was_running = False
                self._last_trace_seq = -1
                for curve in self.curves:
                    curve.setData([], [])
            if self.end_btn.isEnabled():
                self._set_idle_buttons()

        title_text = state["title_text"]
        if title_text != self._last_title:
            self._last_title = title_text
            self.main_plot.setTitle(title_text, color="#FFFFFF", size="14pt")

        hi = state["highlight"]
        if hi != self._last_highlight:
            prev_hi = self._last_highlight
            self._last_highlight = hi
            if prev_hi in self.outcome_labels:
                self.outcome_labels[prev_hi].setStyleSheet(
                    "font-size: 26px; font-weight: bold; color: #808080;"
                )
            if hi in self.outcome_labels:
                self.outcome_labels[hi].setStyleSheet(
                    "font-size: 26px; font-weight: bold; color: #00FFFF;"
                )

        if state["perf_dirty"]:
            self.runner.clear_perf_dirty()
            counts = state["counts"]
            p_hit_counts = state["p_hit_counts"]

            self.perf_bars.setOpts(width=counts)
            self.perf_plot.setXRange(0, max(counts) + 1.0, padding=0)

            fa_denom = counts[3] + counts[2]
            fa_rate = (counts[3] / fa_denom) if fa_denom > 0 else 0.0

            hit_rates = []
            for j in range(len(self.cfg.sig_amps)):
                denom = p_hit_counts[0, j] + p_hit_counts[1, j]
                hit_rates.append((p_hit_counts[0, j] / denom) if denom > 0 else 0.0)

            self.psych_curve.setData([0.0] + list(self.cfg.sig_amps), [fa_rate] + hit_rates)

        self._refresh_camera_tab()

    def closeEvent(self, event) -> None:
        self.ui_timer.stop()
        self.runner.stop()
        self.camera.shutdown()
        self.teensy.shutdown()
        event.accept()