from __future__ import annotations

import copy
from pathlib import Path
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

from oh_behave_pypi.camera_io import CameraController
from oh_behave_pypi.config import ExperimentConfig
from oh_behave_pypi.config_window import ConfigWindow
from oh_behave_pypi.preview import copy_config_into
from oh_behave_pypi.task_runner import TaskRunner
from oh_behave_pypi.teensy_io import TeensyController


_OUTCOME_SPECS: list[tuple[int, str, str, str]] = [
    # (code, short_label, active_bg, active_fg_border)
    (1, "HIT", "#083d2e", "#06d6a0"),
    (2, "MISS", "#3b2e07", "#ffd166"),
    (3, "CW", "#093247", "#38bdf8"),
    (4, "FA", "#451020", "#ef476f"),
    (5, "EL", "#42210b", "#fb923c"),
]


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
        self.config_window: ConfigWindow | None = None
        self._config_source_path: Path | None = None
        self._config_source_baseline = copy.deepcopy(cfg)

        self._base_lores_w: int = cfg.cam_lores_res[0]
        self._last_trace_seq: int = -1
        self._was_running: bool = False
        self._last_title: str = ""
        self._last_highlight: int = -1
        self._last_cam_seq: int = -1
        self._last_cam_status: tuple | None = None

        self.setWindowTitle("oh_behave — Teensy 4.1 Behavioral Controller")
        self.resize(1460, 860)
        self.setMinimumSize(1120, 680)

        self._apply_dark_theme()
        self._build_ui()
        self._populate_ports()
        self._update_config_summary()

        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(33)
        self.ui_timer.timeout.connect(self._refresh_ui)
        self.ui_timer.start()

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget#workspaceBg, QSplitter {
                background-color: #090c10;
            }
            QWidget {
                background-color: transparent;
                color: #e6edf3;
                font-family: 'Inter', 'SF Pro Display', 'DejaVu Sans', 'Segoe UI', sans-serif;
                font-size: 12px;
            }
            QTabWidget#mainTabs::pane {
                background-color: #090c10;
                border: none;
            }
            QTabWidget#mainTabs QTabBar {
                background-color: #0d1118;
            }
            QTabWidget#mainTabs QTabBar::tab {
                background-color: #10151e;
                color: #94a3b8;
                padding: 7px 18px;
                margin-right: 3px;
                border-top-left-radius: 7px;
                border-top-right-radius: 7px;
                border: 1px solid #1e293b;
                border-bottom: none;
                font-weight: 600;
            }
            QTabWidget#mainTabs QTabBar::tab:hover {
                color: #e2e8f0;
                background-color: #161e2b;
            }
            QTabWidget#mainTabs QTabBar::tab:selected {
                background-color: #152233;
                color: #f8fafc;
                border-color: #38bdf8;
                border-bottom: 2px solid #38bdf8;
                font-weight: 700;
            }
            QFrame#topBar {
                background-color: #10151e;
                border-bottom: 1px solid #1e293b;
            }
            QFrame#card {
                background-color: #10151e;
                border: 1px solid #1e293b;
                border-radius: 10px;
            }
            QFrame#configCard {
                background-color: #101926;
                border: 1px solid #1e425e;
                border-radius: 10px;
            }
            QFrame#kpiTile {
                background-color: #151c28;
                border: 1px solid #243044;
                border-radius: 8px;
            }
            QLabel#appTitle {
                color: #f8fafc;
                font-size: 16px;
                font-weight: 700;
                letter-spacing: 0.4px;
            }
            QLabel#appSub {
                color: #7d8da3;
                font-size: 11px;
            }
            QLabel#sectionTitle {
                color: #7dd3fc;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.8px;
            }
            QLabel#fieldLabel {
                color: #94a3b8;
                font-size: 11px;
                font-weight: 600;
            }
            QLabel#pathLabel {
                color: #cbd5e1;
                background-color: #0b0f16;
                border: 1px solid #1e293b;
                border-radius: 6px;
                padding: 5px 10px;
                font-size: 12px;
            }
            QLabel#plotHeaderTitle {
                color: #f1f5f9;
                font-size: 14px;
                font-weight: 700;
            }
            QLabel#pillBadge {
                background-color: #162030;
                color: #93c5fd;
                border: 1px solid #23344d;
                border-radius: 10px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QLabel#statusDisconnected {
                background-color: #21151a;
                color: #fda4af;
                border: 1px solid #4c1d2a;
                border-radius: 10px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QLabel#statusConnected {
                background-color: #092e25;
                color: #34d399;
                border: 1px solid #145a47;
                border-radius: 10px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QLabel#kpiLabel {
                color: #7d8da3;
                font-size: 10px;
                font-weight: 600;
                letter-spacing: 0.5px;
            }
            QCheckBox {
                spacing: 7px;
                color: #cbd5e1;
                font-weight: 600;
            }
            QCheckBox::indicator {
                width: 15px;
                height: 15px;
                border: 1px solid #475569;
                border-radius: 4px;
                background-color: #0b0f16;
            }
            QCheckBox::indicator:hover {
                border-color: #38bdf8;
            }
            QCheckBox::indicator:checked {
                background-color: #38bdf8;
                border: 3px solid #15384d;
            }
            QCheckBox:disabled {
                color: #475569;
            }
            QPushButton {
                background-color: #172030;
                color: #e2e8f0;
                border: 1px solid #2a374c;
                padding: 6px 12px;
                border-radius: 6px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #1f2b3f;
                border-color: #38bdf8;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #131b29;
            }
            QPushButton:disabled {
                background-color: #10151e;
                color: #475569;
                border-color: #1b2433;
            }
            QPushButton#connectBtn {
                background-color: #123347;
                border-color: #276e96;
                color: #e0f2fe;
            }
            QPushButton#connectBtn:hover {
                background-color: #18445e;
                border-color: #38bdf8;
            }
            QPushButton#disconnectBtn {
                background-color: #3d1822;
                border-color: #8f2d47;
                color: #fecdd3;
            }
            QPushButton#disconnectBtn:hover {
                background-color: #521f2d;
                border-color: #fb7185;
            }
            QPushButton#configBtn {
                background-color: #0e4a69;
                border: 1.5px solid #38bdf8;
                color: #f0f9ff;
                font-size: 13px;
                font-weight: 700;
                padding: 10px 14px;
                border-radius: 7px;
            }
            QPushButton#configBtn:hover {
                background-color: #14638c;
                border-color: #7dd3fc;
                color: #ffffff;
            }
            QPushButton#configBtn:disabled {
                background-color: #111b24;
                border-color: #1f3344;
                color: #4f677a;
            }
            QPushButton#beginBtn {
                background-color: #0b5d47;
                border: 1px solid #10b981;
                color: #ecfdf5;
                font-size: 13px;
                font-weight: 700;
                padding: 9px 14px;
            }
            QPushButton#beginBtn:hover {
                background-color: #0e7559;
                border-color: #34d399;
            }
            QPushButton#beginBtn:disabled {
                background-color: #101d1b;
                border-color: #1c312d;
                color: #47665e;
            }
            QPushButton#endBtn {
                background-color: #6b1d2e;
                border: 1px solid #f43f5e;
                color: #fff1f2;
                font-size: 13px;
                font-weight: 700;
                padding: 9px 14px;
            }
            QPushButton#endBtn:hover {
                background-color: #882339;
                border-color: #fb7185;
            }
            QPushButton#endBtn:disabled {
                background-color: #17141a;
                border-color: #28212b;
                color: #564a54;
            }
            QPushButton#rewardBtn {
                background-color: #1a2d42;
                border-color: #3b82f6;
                color: #dbeafe;
                padding: 7px 12px;
            }
            QPushButton#rewardBtn:hover {
                background-color: #223b57;
                border-color: #60a5fa;
            }
            QPushButton#quitBtn {
                background-color: #1c1922;
                border-color: #3b2d3c;
                color: #cbd5e1;
            }
            QPushButton#quitBtn:hover {
                background-color: #451520;
                border-color: #ef476f;
                color: #ffe4e6;
            }
            QPushButton#modeBtn {
                background-color: #131a26;
                border: 1px solid #243044;
                color: #94a3b8;
                padding: 6px 8px;
                border-radius: 6px;
            }
            QPushButton#modeBtn:hover {
                background-color: #1a2434;
                color: #e2e8f0;
            }
            QPushButton#modeBtnActive {
                background-color: #15384d;
                border: 1px solid #38bdf8;
                color: #e0f2fe;
                font-weight: 700;
                padding: 6px 8px;
                border-radius: 6px;
            }
            QLineEdit, QComboBox {
                background-color: #0b0f16;
                color: #f1f5f9;
                border: 1px solid #243044;
                border-radius: 6px;
                padding: 5px 8px;
            }
            QLineEdit:focus, QComboBox:focus {
                border-color: #38bdf8;
            }
            QLineEdit:disabled, QComboBox:disabled {
                color: #475569;
                border-color: #1b2433;
                background-color: #0d121a;
            }
            QComboBox::drop-down {
                border: none;
                width: 22px;
            }
            QComboBox QAbstractItemView {
                background-color: #10151e;
                color: #f1f5f9;
                border: 1px solid #334155;
                selection-background-color: #1d4e68;
            }
            QTextEdit {
                background-color: #0b0f16;
                color: #d1fae5;
                border: 1px solid #243044;
                border-radius: 6px;
                padding: 6px;
                font-family: 'JetBrains Mono', 'Menlo', 'DejaVu Sans Mono', monospace;
                font-size: 11.5px;
            }
            QTextEdit:focus {
                border-color: #38bdf8;
            }
            QSplitter::handle {
                background-color: #141b26;
                border-radius: 2px;
            }
            QSplitter::handle:hover {
                background-color: #38bdf8;
            }
            """
        )

    def _make_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        return card

    def _make_section_title(self, text: str) -> QLabel:
        lbl = QLabel(text.upper())
        lbl.setObjectName("sectionTitle")
        return lbl

    def _build_ui(self) -> None:
        pg.setConfigOptions(antialias=False)

        central = QWidget()
        central.setObjectName("workspaceBg")
        central.setAutoFillBackground(True)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- TOP HEADER BAR ----
        root.addWidget(self._build_top_bar())

        # ---- TABBED WORKSPACE (Data | Camera) ----
        tabs_wrap = QWidget()
        tabs_wrap.setObjectName("workspaceBg")
        tabs_lay = QVBoxLayout(tabs_wrap)
        tabs_lay.setContentsMargins(10, 8, 10, 10)
        tabs_lay.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")
        tabs_lay.addWidget(self.tabs, 1)

        # Tab 1: Data
        data_tab = QWidget()
        data_tab.setObjectName("workspaceBg")
        data_lay = QVBoxLayout(data_tab)
        data_lay.setContentsMargins(0, 8, 0, 0)
        data_lay.setSpacing(8)

        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.setHandleWidth(6)

        left_sidebar = self._build_left_sidebar()
        center_panel = self._build_center_panel()
        right_sidebar = self._build_right_sidebar()

        main_splitter.addWidget(left_sidebar)
        main_splitter.addWidget(center_panel)
        main_splitter.addWidget(right_sidebar)
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 5)
        main_splitter.setStretchFactor(2, 2)
        main_splitter.setSizes([275, 810, 355])

        data_lay.addWidget(main_splitter, 1)
        self.tabs.addTab(data_tab, "Data")

        # Tab 2: Camera
        cam_tab = self._build_camera_tab()
        self.cam_tab_index = self.tabs.addTab(cam_tab, "Camera")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        root.addWidget(tabs_wrap, 1)

        self._select_run_type(1)
        self._update_outcome_badges(0)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 9, 14, 9)
        lay.setSpacing(10)

        # Brand block
        brand_box = QVBoxLayout()
        brand_box.setSpacing(0)
        title = QLabel("oh_behave")
        title.setObjectName("appTitle")
        sub = QLabel("Teensy 4.1 Behavioral Controller")
        sub.setObjectName("appSub")
        brand_box.addWidget(title)
        brand_box.addWidget(sub)
        lay.addLayout(brand_box)

        lay.addWidget(self._make_vsep())

        # Serial connection controls
        self.conn_status_badge = QLabel("● Disconnected")
        self.conn_status_badge.setObjectName("statusDisconnected")
        lay.addWidget(self.conn_status_badge)

        port_lbl = QLabel("Port")
        port_lbl.setObjectName("fieldLabel")
        lay.addWidget(port_lbl)

        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(145)
        self.port_combo.setMaximumWidth(210)
        lay.addWidget(self.port_combo)

        refresh_btn = QPushButton("↻")
        refresh_btn.setFixedWidth(32)
        refresh_btn.setToolTip("Refresh serial ports")
        refresh_btn.clicked.connect(self._populate_ports)
        lay.addWidget(refresh_btn)

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setObjectName("connectBtn")
        self.connect_btn.setMinimumWidth(92)
        self.connect_btn.clicked.connect(self.toggle_serial)
        lay.addWidget(self.connect_btn)

        lay.addWidget(self._make_vsep())

        # Save directory controls
        path_btn = QPushButton("Save Folder...")
        path_btn.clicked.connect(self._choose_save_path)
        lay.addWidget(path_btn)

        default_path = str(Path.home() / "Desktop")
        self.path_label = QLabel(default_path)
        self.path_label.setObjectName("pathLabel")
        self.path_label.setToolTip(default_path)
        self.path_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay.addWidget(self.path_label, 1)

        quit_btn = QPushButton("Quit")
        quit_btn.setObjectName("quitBtn")
        quit_btn.setMinimumWidth(68)
        quit_btn.clicked.connect(self.close)
        lay.addWidget(quit_btn)

        return bar

    @staticmethod
    def _make_vsep() -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #1e293b;")
        sep.setFixedHeight(26)
        return sep

    def _build_left_sidebar(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("workspaceBg")
        panel.setMinimumWidth(250)
        panel.setMaximumWidth(360)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # 0. Configuration Card (Prominent Entry Point + Loaded Config Display)
        cfg_card = QFrame()
        cfg_card.setObjectName("configCard")
        cfg_lay = QVBoxLayout(cfg_card)
        cfg_lay.setContentsMargins(12, 11, 12, 11)
        cfg_lay.setSpacing(8)

        cfg_lay.addWidget(self._make_section_title("Configuration"))

        self.config_btn = QPushButton("⚙   Configure Experiment...")
        self.config_btn.setObjectName("configBtn")
        self.config_btn.setToolTip("Open Experiment Configuration & Preview GUI")
        self.config_btn.clicked.connect(self.open_config_window)
        cfg_lay.addWidget(self.config_btn)

        self.config_file_label = QLabel("Default parameters loaded")
        self.config_file_label.setWordWrap(True)
        self.config_file_label.setAlignment(Qt.AlignCenter)
        self._set_config_file_badge(
            "Default parameters loaded",
            "Using default experiment parameters",
            "default",
        )
        cfg_lay.addWidget(self.config_file_label)

        lay.addWidget(cfg_card)

        # 1. Session Control Card
        sess_card = self._make_card()
        sess_lay = QVBoxLayout(sess_card)
        sess_lay.setContentsMargins(12, 12, 12, 12)
        sess_lay.setSpacing(9)

        sess_lay.addWidget(self._make_section_title("Session Control"))

        id_col = QVBoxLayout()
        id_col.setSpacing(4)
        id_lbl = QLabel("Run ID Prefix")
        id_lbl.setObjectName("fieldLabel")
        self.id_edit = QLineEdit("NA")
        self.id_edit.setPlaceholderText("e.g. M01_session1")
        id_col.addWidget(id_lbl)
        id_col.addWidget(self.id_edit)
        sess_lay.addLayout(id_col)

        mode_col = QVBoxLayout()
        mode_col.setSpacing(4)
        mode_lbl = QLabel("Run Type")
        mode_lbl.setObjectName("fieldLabel")
        mode_col.addWidget(mode_lbl)

        run_type_box = QHBoxLayout()
        run_type_box.setSpacing(6)
        self.detect_btn = QPushButton("Detect")
        self.pair_btn = QPushButton("Pair")
        self.live_btn = QPushButton("Live")
        self.detect_btn.setToolTip("Go/No-Go Detection task (reward on Hits)")
        self.pair_btn.setToolTip("Pairing/Shaping task (reward on all Go trials)")
        self.live_btn.setToolTip("Live telemetry streaming only (does not save to disk)")
        self.detect_btn.clicked.connect(lambda: self._select_run_type(1))
        self.pair_btn.clicked.connect(lambda: self._select_run_type(2))
        self.live_btn.clicked.connect(lambda: self._select_run_type(4))
        run_type_box.addWidget(self.detect_btn)
        run_type_box.addWidget(self.pair_btn)
        run_type_box.addWidget(self.live_btn)
        mode_col.addLayout(run_type_box)
        sess_lay.addLayout(mode_col)

        self.save_video_cb = QCheckBox("Record Pi Camera Video")
        self.save_video_cb.setChecked(self.cfg.cam_enabled)
        self.save_video_cb.setToolTip("Record hardware H.264 video + timestamps during Detect/Pair runs")
        self.save_video_cb.toggled.connect(self._on_save_video_toggled)
        sess_lay.addWidget(self.save_video_cb)

        flow_box = QHBoxLayout()
        flow_box.setSpacing(8)
        self.begin_btn = QPushButton("▶  Begin")
        self.begin_btn.setObjectName("beginBtn")
        self.end_btn = QPushButton("■  End")
        self.end_btn.setObjectName("endBtn")
        self.end_btn.setEnabled(False)
        self.begin_btn.clicked.connect(self.start_run)
        self.end_btn.clicked.connect(self.stop_run)
        flow_box.addWidget(self.begin_btn, 1)
        flow_box.addWidget(self.end_btn, 1)
        sess_lay.addLayout(flow_box)

        lay.addWidget(sess_card)

        # 2. Manual Hardware Controls Card
        hw_card = self._make_card()
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(12, 12, 12, 12)
        hw_lay.setSpacing(8)

        hw_lay.addWidget(self._make_section_title("Manual Controls"))

        rew_btn = QPushButton("💧  Give Reward Pulse")
        rew_btn.setObjectName("rewardBtn")
        rew_btn.setToolTip("Trigger timed reward delivery (<S,8>)")
        rew_btn.clicked.connect(lambda: self.teensy.send("<S,8>"))
        hw_lay.addWidget(rew_btn)

        v1_row = QHBoxLayout()
        v1_row.setSpacing(6)
        v1_lbl = QLabel("Valve 1 (Reward)")
        v1_lbl.setObjectName("fieldLabel")
        v1_open = QPushButton("Open")
        v1_close = QPushButton("Close")
        v1_open.clicked.connect(lambda: self.teensy.send("<S,5>"))
        v1_close.clicked.connect(lambda: self.teensy.send("<S,6>"))
        v1_row.addWidget(v1_lbl, 1)
        v1_row.addWidget(v1_open)
        v1_row.addWidget(v1_close)
        hw_lay.addLayout(v1_row)

        v2_row = QHBoxLayout()
        v2_row.setSpacing(6)
        v2_lbl = QLabel("Valve 2 (Vacuum)")
        v2_lbl.setObjectName("fieldLabel")
        v2_open = QPushButton("Open")
        v2_close = QPushButton("Close")
        v2_open.clicked.connect(lambda: self.teensy.send("<S,13>"))
        v2_close.clicked.connect(lambda: self.teensy.send("<S,14>"))
        v2_row.addWidget(v2_lbl, 1)
        v2_row.addWidget(v2_open)
        v2_row.addWidget(v2_close)
        hw_lay.addLayout(v2_row)

        lay.addWidget(hw_card)

        # 3. Session Notes Card
        notes_card = self._make_card()
        notes_lay = QVBoxLayout(notes_card)
        notes_lay.setContentsMargins(12, 12, 12, 12)
        notes_lay.setSpacing(6)

        notes_lay.addWidget(self._make_section_title("Session Notes"))
        self.notes_edit = QTextEdit()
        self.notes_edit.setPlaceholderText("Notes saved to data_notes.csv when the run finishes...")
        notes_lay.addWidget(self.notes_edit, 1)

        lay.addWidget(notes_card, 1)
        return panel

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("workspaceBg")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # Outcome Status Strip Card
        outcome_card = self._make_card()
        outcome_lay = QHBoxLayout(outcome_card)
        outcome_lay.setContentsMargins(12, 10, 12, 10)
        outcome_lay.setSpacing(8)

        self.outcome_labels: dict[int, QLabel] = {}
        for code, name, _, _ in _OUTCOME_SPECS:
            lbl = QLabel(name)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumHeight(38)
            self.outcome_labels[code] = lbl
            outcome_lay.addWidget(lbl, 1)

        lay.addWidget(outcome_card)

        # Live Telemetry Plot Card
        trace_card = self._make_card()
        trace_lay = QVBoxLayout(trace_card)
        trace_lay.setContentsMargins(12, 10, 12, 10)
        trace_lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self.trace_title_label = QLabel("Waiting to start")
        self.trace_title_label.setObjectName("plotHeaderTitle")
        hdr.addWidget(self.trace_title_label, 1)

        self.cfg_summary_badge = QLabel("")
        self.cfg_summary_badge.setObjectName("pillBadge")
        hdr.addWidget(self.cfg_summary_badge)
        trace_lay.addLayout(hdr)

        self.main_plot = pg.PlotWidget()
        self.main_plot.setBackground("#0b0f16")
        self.main_plot.showGrid(x=True, y=True, alpha=0.14)
        self.main_plot.setYRange(-0.8, 16.0, padding=0)
        self.main_plot.setXRange(0, self.cfg.n_sec_disp, padding=0)
        self.main_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.main_plot.setLabel("bottom", "Time (s)", color="#94a3b8")
        self.main_plot.getAxis("bottom").setTextPen("#94a3b8")
        self.main_plot.getAxis("bottom").setPen("#243044")

        left_axis = self.main_plot.getAxis("left")
        left_axis.setWidth(98)
        left_axis.setTextPen("#cbd5e1")
        left_axis.setPen("#243044")
        left_axis.setStyle(autoReduceTextSpace=False, tickTextOffset=8)
        left_axis.setTicks(
            [
                [
                    (0, "Bar Code"),
                    (3, "Frames"),
                    (5, "Reward Valve"),
                    (7, "Remove Valve"),
                    (9, "Wheel"),
                    (11, "Opto"),
                    (13, "Piezo"),
                    (15, "Licks"),
                ]
            ]
        )

        # Subtle baseline reference lines for each trace lane
        for y_base in (0, 3, 5, 7, 9, 11, 13):
            self.main_plot.addItem(
                pg.InfiniteLine(
                    pos=y_base,
                    angle=0,
                    pen=pg.mkPen(255, 255, 255, 22, width=1, style=Qt.DotLine),
                )
            )

        trace_colors = [
            "#c084fc",  # Bar Code (lavender)
            "#38bdf8",  # Frames (sky)
            "#34d399",  # Reward Valve (emerald)
            "#fb923c",  # Remove Valve (orange)
            "#a3e635",  # Wheel (lime)
            "#f472b6",  # Opto (pink)
            "#2dd4bf",  # Piezo (teal)
            "#fde047",  # Licks (bright yellow dots)
        ]
        self.curves = [
            self.main_plot.plot(pen=pg.mkPen(trace_colors[0], width=1.4)),
            self.main_plot.plot(pen=pg.mkPen(trace_colors[1], width=1.4)),
            self.main_plot.plot(pen=pg.mkPen(trace_colors[2], width=1.4)),
            self.main_plot.plot(pen=pg.mkPen(trace_colors[3], width=1.4)),
            self.main_plot.plot(pen=pg.mkPen(trace_colors[4], width=1.4)),
            self.main_plot.plot(pen=pg.mkPen(trace_colors[5], width=1.4)),
            self.main_plot.plot(pen=pg.mkPen(trace_colors[6], width=1.4)),
            self.main_plot.plot(
                pen=None,
                symbol="o",
                symbolSize=5,
                symbolBrush=pg.mkBrush(trace_colors[7]),
                symbolPen=None,
            ),
        ]
        for curve in self.curves:
            curve.setClipToView(True)
            curve.setSkipFiniteCheck(True)

        trace_lay.addWidget(self.main_plot, 1)

        lay.addWidget(trace_card, 1)
        return panel

    def _build_right_sidebar(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("workspaceBg")
        panel.setMinimumWidth(290)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # Quick KPI Summary Strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_trials_val = self._add_kpi_tile(kpi_row, "TRIALS", "0", "#f8fafc")
        self.kpi_hit_val = self._add_kpi_tile(kpi_row, "HIT RATE", "—", "#06d6a0")
        self.kpi_fa_val = self._add_kpi_tile(kpi_row, "FA RATE", "—", "#ef476f")
        lay.addLayout(kpi_row)

        # Vertical splitter for Performance & Psychometric cards
        right_split = QSplitter(Qt.Vertical)
        right_split.setHandleWidth(6)

        # Performance Card
        perf_card = self._make_card()
        perf_lay = QVBoxLayout(perf_card)
        perf_lay.setContentsMargins(12, 10, 12, 10)
        perf_lay.setSpacing(6)
        perf_lay.addWidget(self._make_section_title("Performance Breakdown"))

        self.perf_plot = pg.PlotWidget()
        self.perf_plot.setBackground("#0b0f16")
        self.perf_plot.showGrid(x=True, y=False, alpha=0.16)
        self.perf_plot.setYRange(0.3, 4.7, padding=0)
        self.perf_plot.setXRange(0, 10, padding=0)
        self.perf_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.perf_plot.getAxis("bottom").setTextPen("#94a3b8")
        self.perf_plot.getAxis("bottom").setPen("#243044")
        self.perf_plot.setLabel("bottom", "Count", color="#94a3b8")

        perf_left = self.perf_plot.getAxis("left")
        perf_left.setWidth(56)
        perf_left.setTextPen("#cbd5e1")
        perf_left.setPen("#243044")
        perf_left.setStyle(autoReduceTextSpace=False, tickTextOffset=6)
        perf_left.setTicks([[(1, "Hits"), (2, "Misses"), (3, "CWs"), (4, "FAs")]])

        bar_brushes = [
            QColor("#06d6a0"),  # Hits
            QColor("#ffd166"),  # Misses
            QColor("#38bdf8"),  # CWs
            QColor("#ef476f"),  # FAs
        ]
        self.perf_bars = pg.BarGraphItem(
            x0=[0, 0, 0, 0],
            y=[1, 2, 3, 4],
            height=0.58,
            width=[0, 0, 0, 0],
            brushes=bar_brushes,
            pen=pg.mkPen(None),
        )
        self.perf_plot.addItem(self.perf_bars)
        perf_lay.addWidget(self.perf_plot, 1)
        right_split.addWidget(perf_card)

        # Psychometric Card
        psych_card = self._make_card()
        psych_lay = QVBoxLayout(psych_card)
        psych_lay.setContentsMargins(12, 10, 12, 10)
        psych_lay.setSpacing(6)
        psych_lay.addWidget(self._make_section_title("Psychometric Curve"))

        self.psych_plot = pg.PlotWidget()
        self.psych_plot.setBackground("#0b0f16")
        self.psych_plot.showGrid(x=True, y=True, alpha=0.16)
        self.psych_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.psych_plot.getAxis("left").enableAutoSIPrefix(False)
        self.psych_plot.getAxis("bottom").setTextPen("#94a3b8")
        self.psych_plot.getAxis("bottom").setPen("#243044")
        self.psych_plot.getAxis("left").setTextPen("#94a3b8")
        self.psych_plot.getAxis("left").setPen("#243044")
        self.psych_plot.setLabel("bottom", "Stimulus Amplitude (V)", color="#94a3b8")
        self.psych_plot.setLabel("left", "P(hit)", color="#94a3b8")
        self.psych_plot.setYRange(-0.02, 1.06, padding=0)
        self.psych_plot.addItem(
            pg.InfiniteLine(
                pos=0.5,
                angle=0,
                pen=pg.mkPen(148, 163, 184, 65, width=1, style=Qt.DashLine),
            )
        )

        self.psych_curve = self.psych_plot.plot(
            [],
            [],
            pen=pg.mkPen(QColor("#a78bfa"), width=2.2),
            symbol="o",
            symbolSize=9,
            symbolBrush=QColor("#38bdf8"),
            symbolPen=pg.mkPen("#f8fafc", width=1.2),
        )
        self._update_psych_axes()
        psych_lay.addWidget(self.psych_plot, 1)
        right_split.addWidget(psych_card)

        right_split.setSizes([310, 380])
        lay.addWidget(right_split, 1)
        return panel

    def _build_camera_tab(self) -> QWidget:
        cam_tab = QWidget()
        cam_tab.setObjectName("workspaceBg")
        cam_layout = QVBoxLayout(cam_tab)
        cam_layout.setContentsMargins(0, 8, 0, 0)
        cam_layout.setSpacing(10)

        # Controls card
        ctrl_card = self._make_card()
        cam_controls = QHBoxLayout(ctrl_card)
        cam_controls.setContentsMargins(14, 10, 14, 10)
        cam_controls.setSpacing(10)

        self.cam_preview_btn = QPushButton("▶  Start Preview")
        self.cam_preview_btn.setObjectName("connectBtn")
        self.cam_preview_btn.setMinimumWidth(140)
        self.cam_preview_btn.clicked.connect(self._toggle_camera_preview)
        cam_controls.addWidget(self.cam_preview_btn)

        cam_controls.addWidget(self._make_vsep())

        zoom_lbl = QLabel("Zoom")
        zoom_lbl.setObjectName("fieldLabel")
        cam_controls.addWidget(zoom_lbl)
        self.cam_zoom_combo = QComboBox()
        for pct in range(25, 201, 25):
            self.cam_zoom_combo.addItem(f"{pct}%", pct)
        self.cam_zoom_combo.addItem("Fit", None)
        self.cam_zoom_combo.setCurrentText("100%")
        self.cam_zoom_combo.currentIndexChanged.connect(self._on_camera_zoom_changed)
        cam_controls.addWidget(self.cam_zoom_combo)

        size_lbl = QLabel("Record Size")
        size_lbl.setObjectName("fieldLabel")
        cam_controls.addWidget(size_lbl)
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

        fps_lbl = QLabel("FPS")
        fps_lbl.setObjectName("fieldLabel")
        cam_controls.addWidget(fps_lbl)
        self.cam_fps_combo = QComboBox()
        for fps in (15, 30, 45, 60, 90, 120):
            self.cam_fps_combo.addItem(f"{fps}", fps)
        self.cam_fps_combo.currentIndexChanged.connect(self._on_camera_stream_params_changed)
        cam_controls.addWidget(self.cam_fps_combo)
        self._sync_camera_controls_from_cfg()

        cam_controls.addStretch(1)

        self.cam_status_label = QLabel("Camera idle")
        self.cam_status_label.setObjectName("pillBadge")
        cam_controls.addWidget(self.cam_status_label)

        cam_layout.addWidget(ctrl_card)

        # Viewport card
        view_card = self._make_card()
        view_lay = QVBoxLayout(view_card)
        view_lay.setContentsMargins(12, 12, 12, 12)

        self.cam_preview_label = QLabel("Preview stopped — click 'Start Preview' to view camera")
        self.cam_preview_label.setAlignment(Qt.AlignCenter)
        self.cam_preview_label.setMinimumSize(1, 1)
        self.cam_preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.cam_preview_label.setStyleSheet(
            "background-color: #0b0f16; border: 1px solid #1e293b; border-radius: 8px; "
            "color: #64748b; font-size: 14px;"
        )
        view_lay.addWidget(self.cam_preview_label, 1)
        cam_layout.addWidget(view_card, 1)

        return cam_tab

    def _add_kpi_tile(
        self, parent_layout: QHBoxLayout, label: str, initial: str, accent: str
    ) -> QLabel:
        tile = QFrame()
        tile.setObjectName("kpiTile")
        tlay = QVBoxLayout(tile)
        tlay.setContentsMargins(10, 8, 10, 8)
        tlay.setSpacing(2)

        lbl = QLabel(label)
        lbl.setObjectName("kpiLabel")
        val = QLabel(initial)
        val.setStyleSheet(f"color: {accent}; font-size: 17px; font-weight: 700;")

        tlay.addWidget(lbl)
        tlay.addWidget(val)
        parent_layout.addWidget(tile, 1)
        return val

    def _set_config_file_badge(self, text: str, tooltip: str, kind: str) -> None:
        self.config_file_label.setText(text)
        self.config_file_label.setToolTip(tooltip)
        if kind == "json":
            self.config_file_label.setStyleSheet(
                "background-color: #092e25; color: #34d399; "
                "border: 1px solid #145a47; border-radius: 6px; "
                "padding: 5px 8px; font-size: 11.5px; font-weight: 600;"
            )
        elif kind == "modified":
            self.config_file_label.setStyleSheet(
                "background-color: #2b2108; color: #ffd166; "
                "border: 1px solid #6b5314; border-radius: 6px; "
                "padding: 5px 8px; font-size: 11.5px; font-weight: 600;"
            )
        else:
            self.config_file_label.setStyleSheet(
                "background-color: #0b0f16; color: #94a3b8; "
                "border: 1px solid #243044; border-radius: 6px; "
                "padding: 5px 8px; font-size: 11.5px; font-weight: 600;"
            )

    def _update_config_summary(self) -> None:
        lo, hi = self.cfg.iti_len
        iti_str = f"{lo:g}s" if lo == hi else f"{lo:g}–{hi:g}s"
        cam_str = f"Cam {self.cfg.cam_fps}fps" if self.cfg.cam_enabled else "Cam off"
        self.cfg_summary_badge.setText(
            f"{self.cfg.n_trials} trials  ·  ITI {iti_str}  ·  "
            f"{self.cfg.teensy_fs / 1000:g} kHz  ·  {cam_str}"
        )

    def _update_psych_axes(self) -> None:
        x_ticks = [0.0] + list(self.cfg.sig_amps)
        x_max = max(x_ticks) if max(x_ticks) > 0 else 1.0
        self.psych_plot.setXRange(-0.04 * x_max, x_max * 1.06, padding=0)
        self.psych_plot.getAxis("bottom").setTicks(
            [[(v, "0" if v == 0 else f"{v:g}") for v in x_ticks]]
        )
        self.psych_curve.setData(x_ticks, [0.0] * len(x_ticks))

    def _update_outcome_badges(self, active_code: int) -> None:
        if active_code == self._last_highlight:
            return
        self._last_highlight = active_code
        for code, _, bg, fg in _OUTCOME_SPECS:
            lbl = self.outcome_labels[code]
            if code == active_code:
                lbl.setStyleSheet(
                    f"background-color: {bg}; color: {fg}; "
                    f"border: 1.5px solid {fg}; border-radius: 8px; "
                    "font-size: 16px; font-weight: 800; letter-spacing: 1px;"
                )
            else:
                lbl.setStyleSheet(
                    "background-color: #141a24; color: #52627a; "
                    "border: 1px solid #1f2a3c; border-radius: 8px; "
                    "font-size: 16px; font-weight: 700; letter-spacing: 1px;"
                )

    # ------------------------------------------------------------------
    # Serial & Save Path
    # ------------------------------------------------------------------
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
            self.connect_btn.setObjectName("connectBtn")
            self.connect_btn.style().unpolish(self.connect_btn)
            self.connect_btn.style().polish(self.connect_btn)
            self.conn_status_badge.setText("● Disconnected")
            self.conn_status_badge.setToolTip("")
            self.conn_status_badge.setObjectName("statusDisconnected")
            self.conn_status_badge.style().unpolish(self.conn_status_badge)
            self.conn_status_badge.style().polish(self.conn_status_badge)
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
            self.connect_btn.setObjectName("disconnectBtn")
            self.connect_btn.style().unpolish(self.connect_btn)
            self.connect_btn.style().polish(self.connect_btn)
            self.conn_status_badge.setText("● Connected")
            self.conn_status_badge.setToolTip(f"Connected to {port} @ {self.cfg.baud_rate} baud")
            self.conn_status_badge.setObjectName("statusConnected")
            self.conn_status_badge.style().unpolish(self.conn_status_badge)
            self.conn_status_badge.style().polish(self.conn_status_badge)
            self.port_combo.setEnabled(False)
            time.sleep(0.2)
            print("Stream stats:", self.teensy.get_stream_stats())

    def _choose_save_path(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", self.path_label.text()
        )
        if folder:
            self.path_label.setText(folder)
            self.path_label.setToolTip(folder)

    # ------------------------------------------------------------------
    # Camera Controls & Preview
    # ------------------------------------------------------------------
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
        self._last_cam_seq = -1
        self._last_cam_status = None
        self.camera.apply_config(self.cfg)
        self._update_config_summary()

    def _on_save_video_toggled(self, checked: bool) -> None:
        self.cfg.cam_enabled = checked
        self._last_cam_status = None
        self._update_config_summary()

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
            self.cam_preview_btn.setText("▶  Start Preview")
            self.cam_preview_label.setPixmap(QPixmap())
            self.cam_preview_label.setText(
                "Preview stopped — click 'Start Preview' to view camera"
            )
        else:
            ok, err = self.camera.start_preview()
            if not ok:
                QMessageBox.warning(
                    self, "Camera Preview Error", f"Could not start camera preview:\n{err}"
                )
                return
            self.cam_preview_btn.setText("■  Stop Preview")
            self.cam_preview_label.setText("Waiting for frames...")
        self._last_cam_status = None

    def _refresh_camera_tab(self) -> None:
        status = self.camera.get_status()
        previewing = bool(status["previewing"])
        recording = bool(status["recording"])
        err = str(status["last_error"])
        stalled = bool(status.get("stalled", False))
        model = str(status.get("model", ""))
        eff_fps = float(status.get("effective_fps", self.cfg.cam_fps))
        status_key = (
            previewing,
            recording,
            err,
            stalled,
            model,
            round(eff_fps, 1),
            self.cfg.cam_res,
            self.cfg.cam_fps,
            self.cfg.cam_enabled,
        )

        if status_key != self._last_cam_status:
            self._last_cam_status = status_key
            self.cam_preview_btn.setText("■  Stop Preview" if previewing else "▶  Start Preview")
            self.cam_res_combo.setEnabled(not recording)
            self.cam_fps_combo.setEnabled(not recording)
            rec_w, rec_h = self.cfg.cam_res
            model_tag = f"[{model}]  " if model else ""
            fps_tag = f"{eff_fps:g} fps"
            if err:
                self.cam_status_label.setText(f"{model_tag}Error: {err}")
                self.cam_status_label.setStyleSheet(
                    "background-color: #3d1420; color: #fda4af; border: 1px solid #8f2d47; "
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
                )
            elif stalled and previewing:
                self.cam_status_label.setText(
                    f"{model_tag}⚠ No frames (stalled)  ·  try lower FPS (e.g. 30)"
                )
                self.cam_status_label.setStyleSheet(
                    "background-color: #3b2a06; color: #ffd166; border: 1px solid #996600; "
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
            elif recording and previewing:
                self.cam_status_label.setText(
                    f"{model_tag}● REC + Preview  ·  {rec_w}x{rec_h} @ {fps_tag} (H.264)"
                )
                self.cam_status_label.setStyleSheet(
                    "background-color: #451020; color: #fb7185; border: 1px solid #ef476f; "
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
            elif recording:
                self.cam_status_label.setText(
                    f"{model_tag}● REC  ·  {rec_w}x{rec_h} @ {fps_tag} (H.264)"
                )
                self.cam_status_label.setStyleSheet(
                    "background-color: #451020; color: #fb7185; border: 1px solid #ef476f; "
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
            elif previewing:
                self.cam_status_label.setText(
                    f"{model_tag}Previewing ({self.cfg.cam_preview_hz} Hz)  ·  "
                    f"Target {rec_w}x{rec_h} @ {fps_tag}"
                )
                self.cam_status_label.setStyleSheet(
                    "background-color: #092e25; color: #34d399; border: 1px solid #145a47; "
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
                )
            else:
                state_str = "Enabled for runs" if self.cfg.cam_enabled else "Disabled"
                self.cam_status_label.setText(
                    f"{model_tag}Idle ({state_str})  ·  {rec_w}x{rec_h} @ {self.cfg.cam_fps} fps"
                )
                self.cam_status_label.setStyleSheet(
                    "background-color: #162030; color: #93c5fd; border: 1px solid #23344d; "
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
                )

        if self.tabs.currentIndex() == self.cam_tab_index and previewing:
            frame_pkt = self.camera.get_latest_frame(self._last_cam_seq)
            if frame_pkt is not None:
                seq, frame = frame_pkt
                self._last_cam_seq = seq
                h, w = frame.shape
                img = QImage(
                    frame.data, w, h, int(frame.strides[0]), QImage.Format.Format_Grayscale8
                )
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

    # ------------------------------------------------------------------
    # Run Lifecycle & Config Window Integration
    # ------------------------------------------------------------------
    def _select_run_type(self, run_type: int) -> None:
        self.selected_run_type = run_type
        for btn, code in (
            (self.detect_btn, 1),
            (self.pair_btn, 2),
            (self.live_btn, 4),
        ):
            btn.setObjectName("modeBtnActive" if run_type == code else "modeBtn")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.runner.set_idle_title_for_mode(run_type)

    def start_run(self) -> None:
        self.cfg.cam_enabled = self.save_video_cb.isChecked()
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
        self.config_btn.setEnabled(False)
        self.save_video_cb.setEnabled(False)
        if self.cfg.cam_enabled and self.selected_run_type != 4:
            self.cam_res_combo.setEnabled(False)
            self.cam_fps_combo.setEnabled(False)
        self.runner.start(
            run_type=self.selected_run_type,
            base_save_dir=self.path_label.text(),
            run_id_prefix=self.id_edit.text(),
            get_notes_text=self.notes_edit.toPlainText,
            config_path=str(self._config_source_path) if self._config_source_path else "",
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
        self.config_btn.setEnabled(True)
        self.save_video_cb.setEnabled(True)
        if not self.camera.get_status()["recording"]:
            self.cam_res_combo.setEnabled(True)
            self.cam_fps_combo.setEnabled(True)

    def open_config_window(self) -> None:
        if self.config_window is None:
            self.config_window = ConfigWindow(self.cfg, parent=self)
            self.config_window.config_applied.connect(self.apply_config)
        else:
            self.config_window.set_config_source(
                self._config_source_path, self._config_source_baseline
            )
            self.config_window.load_from_config(self.cfg)
        self.config_window.show()
        self.config_window.raise_()
        self.config_window.activateWindow()

    def apply_config(self, new_cfg: ExperimentConfig) -> None:
        if self.runner.is_running:
            QMessageBox.warning(
                self,
                "Run Active",
                "Stop the current run before applying configuration changes.",
            )
            return

        prev_baud = self.cfg.baud_rate
        copy_config_into(self.cfg, new_cfg)
        self._base_lores_w = self.cfg.cam_lores_res[0]

        if self.config_window is not None:
            text, tip, kind = self.config_window.config_source_label(new_cfg)
            self._config_source_path = self.config_window.current_config_path
            if kind != "modified":
                self._config_source_baseline = copy.deepcopy(new_cfg)
            self._set_config_file_badge(text, tip, kind)

        self.save_video_cb.blockSignals(True)
        self.save_video_cb.setChecked(self.cfg.cam_enabled)
        self.save_video_cb.blockSignals(False)

        self.teensy.apply_config(self.cfg, sync_teensy=self.teensy.is_connected)
        self.runner.apply_config(self.cfg)
        self.camera.apply_config(self.cfg)
        self._sync_camera_controls_from_cfg()

        self._last_trace_seq = -1
        self._last_cam_seq = -1
        self._last_cam_status = None
        self.main_plot.setXRange(0, self.cfg.n_sec_disp, padding=0)
        self._update_psych_axes()
        self._update_config_summary()

        if self.teensy.is_connected:
            if self.cfg.baud_rate != prev_baud:
                QMessageBox.information(
                    self,
                    "Reconnect Required",
                    "Baud rate changed. Disconnect and reconnect the serial port to use the new baud rate.",
                )
        else:
            self._populate_ports()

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
            self.trace_title_label.setText(title_text)

        self._update_outcome_badges(state["highlight"])

        if state["perf_dirty"]:
            self.runner.clear_perf_dirty()
            counts = state["counts"]
            p_hit_counts = state["p_hit_counts"]

            self.perf_bars.setOpts(width=counts)
            self.perf_plot.setXRange(0, max(max(counts) + 1.0, 5.0), padding=0)

            total_trials = sum(counts)
            self.kpi_trials_val.setText(str(total_trials))

            go_denom = counts[0] + counts[1]
            if go_denom > 0:
                self.kpi_hit_val.setText(f"{100.0 * counts[0] / go_denom:.0f}%")
            else:
                self.kpi_hit_val.setText("—")

            fa_denom = counts[3] + counts[2]
            fa_rate = (counts[3] / fa_denom) if fa_denom > 0 else 0.0
            if fa_denom > 0:
                self.kpi_fa_val.setText(f"{100.0 * fa_rate:.0f}%")
            else:
                self.kpi_fa_val.setText("—")

            hit_rates = []
            for j in range(len(self.cfg.sig_amps)):
                denom = p_hit_counts[0, j] + p_hit_counts[1, j]
                hit_rates.append((p_hit_counts[0, j] / denom) if denom > 0 else 0.0)

            self.psych_curve.setData([0.0] + list(self.cfg.sig_amps), [fa_rate] + hit_rates)

        self._refresh_camera_tab()

    def closeEvent(self, event) -> None:
        if self.config_window is not None:
            self.config_window.close()
        self.ui_timer.stop()
        self.runner.stop()
        self.camera.shutdown()
        self.teensy.shutdown()
        event.accept()
