from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from oh_behave_pypi.config import (
    ExperimentConfig,
    TeensyParams,
    load_config_file,
    save_config_file,
)
from oh_behave_pypi.preview import (
    WAVE_TYPE_NAMES,
    config_from_dict,
    config_to_dict,
    dac_bits_for_volt,
    generate_pulse_train,
    generate_single_pulse,
    simulate_session,
)
from oh_behave_pypi.teensy_io import TeensyController


def _make_range_row(
    min_spin: QDoubleSpinBox, max_spin: QDoubleSpinBox, unit: str = ""
) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    lay.addWidget(QLabel("Min:"))
    lay.addWidget(min_spin, 1)
    lay.addWidget(QLabel("Max:"))
    lay.addWidget(max_spin, 1)
    if unit:
        lay.addWidget(QLabel(unit))
    return w


def _condition_color(code: int, opto_idx_colors: list[str]) -> str:
    if code == 0:
        return "#ffd166"  # Full catch: amber/yellow
    if code == 100:
        return "#f674e6"  # Opto alone: magenta
    if code < 10:
        return "#75f5a7"  # Piezo alone: green
    opto_idx = max(0, (code // 10) - 1)
    return opto_idx_colors[opto_idx % len(opto_idx_colors)]


class ConfigWindow(QMainWindow):
    """Separate configuration & preview GUI for all ExperimentConfig & TeensyParams fields."""

    config_applied = Signal(object)  # emits ExperimentConfig

    def __init__(
        self,
        cfg: ExperimentConfig,
        parent: QWidget | None = None,
        standalone: bool = False,
    ) -> None:
        super().__init__(parent)
        self._initial_cfg = copy.deepcopy(cfg)
        self._standalone = standalone
        self._loading = False
        self.current_config_path: Path | None = None
        self._baseline_snapshot = config_to_dict(cfg)
        self._preview_seed = random.randint(1, 1_000_000)
        self._last_sim = None
        self._last_cond_x = np.array([], dtype=np.float64)
        self._last_cond_y = np.array([], dtype=np.float64)
        self._last_cond_codes: list[int] = []
        self._last_cond_iti = np.array([], dtype=np.float64)
        self._last_cond_times_s = np.array([], dtype=np.float64)
        self._last_ttype_dict: dict[int, str] = {}

        self.setWindowTitle("oh_behave — Experiment Configuration & Preview")
        self.resize(1460, 880)

        self._apply_dark_theme()
        self._build_ui()

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(40)
        self._preview_timer.timeout.connect(self._update_visualizations)

        self.load_from_config(cfg)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #090c10;
            }
            QWidget {
                background-color: #090c10;
                color: #e6edf3;
                font-family: 'Inter', 'SF Pro Display', 'DejaVu Sans', 'Segoe UI', sans-serif;
                font-size: 12px;
            }
            QGroupBox {
                background-color: #10151e;
                border: 1px solid #1e293b;
                border-radius: 8px;
                margin-top: 12px;
                padding: 10px 8px 8px 8px;
                font-weight: 700;
                color: #7dd3fc;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                background-color: #090c10;
            }
            QGroupBox QWidget, QGroupBox QLabel, QGroupBox QCheckBox {
                background-color: transparent;
            }
            QCheckBox {
                spacing: 7px;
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
            QPushButton {
                background-color: #172030;
                color: #e2e8f0;
                border: 1px solid #2a374c;
                padding: 5px 11px;
                border-radius: 6px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #1f2b3f;
                border-color: #38bdf8;
                color: #ffffff;
            }
            QPushButton:disabled {
                background-color: #10151e;
                color: #475569;
                border-color: #1b2433;
            }
            QPushButton#primaryBtn {
                background-color: #0b5d47;
                border-color: #10b981;
                color: #ecfdf5;
                font-weight: 700;
            }
            QPushButton#primaryBtn:hover {
                background-color: #0e7559;
                border-color: #34d399;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #0b0f16;
                color: #f1f5f9;
                border: 1px solid #243044;
                padding: 4px 6px;
                border-radius: 5px;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                border-color: #38bdf8;
            }
            QTableWidget {
                background-color: #0b0f16;
                gridline-color: #1e293b;
                border: 1px solid #243044;
                border-radius: 5px;
                selection-background-color: #15384d;
            }
            QHeaderView::section {
                background-color: #151c28;
                color: #cbd5e1;
                padding: 4px;
                border: 1px solid #1e293b;
            }
            QTabWidget::pane {
                background-color: #090c10;
                border: 1px solid #1e293b;
                border-radius: 6px;
            }
            QTabBar::tab {
                background: #10151e;
                color: #94a3b8;
                padding: 7px 13px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: #172030;
                color: #f8fafc;
                border-bottom: 2px solid #38bdf8;
                font-weight: 700;
            }
            QScrollArea {
                border: none;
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

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, 1)

        # ---- LEFT PANEL: Parameter Editor ----
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        self.param_tabs = QTabWidget()
        left_layout.addWidget(self.param_tabs, 1)

        self.param_tabs.addTab(self._build_trials_tab(), "Experiment && Trials")
        self.param_tabs.addTab(self._build_waveforms_tab(), "Waveforms")
        self.param_tabs.addTab(self._build_teensy_tab(), "Teensy Params")
        self.param_tabs.addTab(self._build_hardware_tab(), "Hardware && Display")

        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setVisible(False)
        self.warning_label.setStyleSheet(
            "background-color: #2a1c00; color: #ffd166; border: 1px solid #996600; "
            "padding: 6px 8px; border-radius: 3px;"
        )
        left_layout.addWidget(self.warning_label)

        splitter.addWidget(left_panel)

        # ---- RIGHT PANEL: Live Visualizations ----
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(4)

        plots_splitter = QSplitter(Qt.Vertical)
        right_layout.addWidget(plots_splitter, 1)

        plots_splitter.addWidget(self._build_waveform_plot_card())
        plots_splitter.addWidget(self._build_iti_plot_card())
        plots_splitter.addWidget(self._build_condition_plot_card())
        plots_splitter.setSizes([225, 240, 365])

        splitter.addWidget(right_panel)
        splitter.setSizes([600, 860])

        # ---- BOTTOM ACTION BAR ----
        bar_frame = QFrame()
        bar_frame.setStyleSheet("border-top: 1px solid #333333; padding-top: 6px;")
        bar = QHBoxLayout(bar_frame)
        bar.setContentsMargins(0, 4, 0, 0)
        bar.setSpacing(8)

        load_btn = QPushButton("Load Config...")
        load_btn.setToolTip("Load a .json or .toml configuration file")
        load_btn.clicked.connect(self._load_json)
        bar.addWidget(load_btn)

        save_btn = QPushButton("Save Config...")
        save_btn.setToolTip("Save current configuration as .json or .toml")
        save_btn.clicked.connect(self._save_json)
        bar.addWidget(save_btn)

        reset_btn = QPushButton("Reset Defaults")
        reset_btn.clicked.connect(self._reset_defaults)
        bar.addWidget(reset_btn)

        reseed_btn = QPushButton("Reseed Preview")
        reseed_btn.clicked.connect(self._reseed_preview)
        bar.addWidget(reseed_btn)

        self.source_status_lbl = QLabel("Default parameters loaded")
        self.source_status_lbl.setStyleSheet(
            "color: #94a3b8; background-color: #10151e; border: 1px solid #1e293b; "
            "border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;"
        )
        bar.addWidget(self.source_status_lbl)

        bar.addStretch(1)

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        bar.addWidget(self.close_btn)

        if not self._standalone:
            self.apply_btn = QPushButton("Apply")
            self.apply_btn.clicked.connect(self._on_apply)
            bar.addWidget(self.apply_btn)

            self.apply_close_btn = QPushButton("Apply && Close")
            self.apply_close_btn.setObjectName("primaryBtn")
            self.apply_close_btn.clicked.connect(self._on_apply_and_close)
            bar.addWidget(self.apply_close_btn)
        else:
            self.apply_btn = None
            self.apply_close_btn = None

        root.addWidget(bar_frame)

    # ------------------------------------------------------------------
    # Parameter Editor Tabs
    # ------------------------------------------------------------------
    def _wrap_scroll(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _build_trials_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)

        # Experiment structure
        struct_grp = QGroupBox("Experiment Structure")
        struct_form = QFormLayout(struct_grp)

        self.n_trials_spin = QSpinBox()
        self.n_trials_spin.setRange(1, 100000)
        self.n_trials_spin.setToolTip("config.n_trials: Maximum number of trials to execute")
        self.n_trials_spin.valueChanged.connect(self._schedule_preview)
        struct_form.addRow("Trials (n_trials):", self.n_trials_spin)

        self.baseln_spin = QDoubleSpinBox()
        self.baseln_spin.setRange(0.0, 3600.0)
        self.baseln_spin.setDecimals(2)
        self.baseln_spin.setSingleStep(0.5)
        self.baseln_spin.setSuffix(" s")
        self.baseln_spin.setToolTip("config.baseln: Pre-task baseline duration (seconds)")
        self.baseln_spin.valueChanged.connect(self._schedule_preview)
        struct_form.addRow("Baseline (baseln):", self.baseln_spin)

        layout.addWidget(struct_grp)

        # ITI & Timeouts
        iti_grp = QGroupBox("ITI && Timeouts (Uniform Range)")
        iti_form = QFormLayout(iti_grp)

        self.iti_min_spin = self._make_sec_spin(0.0, 600.0, "config.iti_len[0]")
        self.iti_max_spin = self._make_sec_spin(0.0, 600.0, "config.iti_len[1]")
        iti_form.addRow("ITI (iti_len):", _make_range_row(self.iti_min_spin, self.iti_max_spin))

        self.fa_to_min_spin = self._make_sec_spin(0.0, 600.0, "config.fa_timeout_len[0]")
        self.fa_to_max_spin = self._make_sec_spin(0.0, 600.0, "config.fa_timeout_len[1]")
        iti_form.addRow(
            "FA Timeout (fa_timeout_len):",
            _make_range_row(self.fa_to_min_spin, self.fa_to_max_spin),
        )

        self.err_to_min_spin = self._make_sec_spin(0.0, 600.0, "config.error_timeout_len[0]")
        self.err_to_max_spin = self._make_sec_spin(0.0, 600.0, "config.error_timeout_len[1]")
        iti_form.addRow(
            "Error Timeout:",
            _make_range_row(self.err_to_min_spin, self.err_to_max_spin),
        )

        layout.addWidget(iti_grp)

        # Trial probabilities & opto times
        dist_grp = QGroupBox("Trial Distribution && Opto Timing")
        dist_form = QFormLayout(dist_grp)

        self.prcnt_opto_spin = self._make_prob_spin("config.prcnt_opto: Fraction of trials with opto")
        dist_form.addRow("Opto Fraction (prcnt_opto):", self.prcnt_opto_spin)

        self.prcnt_go_p_opto_spin = self._make_prob_spin(
            "config.prcnt_go_p_opto: Fraction of opto trials that also include piezo (Go)"
        )
        dist_form.addRow("Go w/ Opto (prcnt_go_p_opto):", self.prcnt_go_p_opto_spin)

        self.prcnt_go_p_alone_spin = self._make_prob_spin(
            "config.prcnt_go_p_alone: Fraction of non-opto trials with piezo (Go)"
        )
        dist_form.addRow("Go Piezo Alone (prcnt_go_p_alone):", self.prcnt_go_p_alone_spin)

        self.opto_times_edit = QLineEdit()
        self.opto_times_edit.setPlaceholderText("e.g. -200, -75, -50, -25")
        self.opto_times_edit.setToolTip(
            "config.opto_times: Comma-separated integer offsets (ms) relative to piezo onset"
        )
        self.opto_times_edit.textChanged.connect(self._schedule_preview)
        dist_form.addRow("Opto Offsets ms (opto_times):", self.opto_times_edit)

        layout.addWidget(dist_grp)

        # Stimulus amplitudes & proportions table
        amps_grp = QGroupBox("Stimulus Amplitudes && Weights (sig_amps / prcnt_amps)")
        amps_lay = QVBoxLayout(amps_grp)

        self.amps_table = QTableWidget(0, 2)
        self.amps_table.setHorizontalHeaderLabels(["Amplitude (V)", "Proportion"])
        self.amps_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.amps_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.amps_table.setMinimumHeight(110)
        self.amps_table.setMaximumHeight(170)
        self.amps_table.itemChanged.connect(self._schedule_preview)
        amps_lay.addWidget(self.amps_table)

        amp_btns = QHBoxLayout()
        add_amp_btn = QPushButton("+ Add Amplitude")
        add_amp_btn.clicked.connect(self._add_amp_row)
        amp_btns.addWidget(add_amp_btn)

        rem_amp_btn = QPushButton("- Remove Selected")
        rem_amp_btn.clicked.connect(self._remove_amp_row)
        amp_btns.addWidget(rem_amp_btn)

        eq_amp_btn = QPushButton("Equalize Weights")
        eq_amp_btn.clicked.connect(self._equalize_amp_weights)
        amp_btns.addWidget(eq_amp_btn)
        amp_btns.addStretch(1)
        amps_lay.addLayout(amp_btns)

        layout.addWidget(amps_grp)

        # Sequencing & Resets
        seq_grp = QGroupBox("Trial Sequencing && Early-Lick Resets")
        seq_form = QFormLayout(seq_grp)

        self.n_start_gomax_spin = QSpinBox()
        self.n_start_gomax_spin.setRange(0, 10000)
        self.n_start_gomax_spin.setToolTip(
            "config.n_start_gomax: Number of initial max-amplitude piezo-alone warm-up trials"
        )
        self.n_start_gomax_spin.valueChanged.connect(self._schedule_preview)
        seq_form.addRow("Start GoMax (n_start_gomax):", self.n_start_gomax_spin)

        self.limit_repeats_chk = QCheckBox("Limit repeats (limit_repeats)")
        self.limit_repeats_chk.stateChanged.connect(self._on_limit_repeats_toggled)
        self.limit_repeats_chk.stateChanged.connect(self._schedule_preview)
        seq_form.addRow("", self.limit_repeats_chk)

        self.n_repeats_spin = QSpinBox()
        self.n_repeats_spin.setRange(2, 1000)
        self.n_repeats_spin.setToolTip(
            "config.n_repeats: Disallow consecutive runs of length >= n_repeats"
        )
        self.n_repeats_spin.valueChanged.connect(self._schedule_preview)
        seq_form.addRow("Max Repeat Streak (n_repeats):", self.n_repeats_spin)

        resets_row = QWidget()
        resets_lay = QHBoxLayout(resets_row)
        resets_lay.setContentsMargins(0, 0, 0, 0)
        self.n_resets_spin = QDoubleSpinBox()
        self.n_resets_spin.setRange(0.0, 100000.0)
        self.n_resets_spin.setDecimals(0)
        self.n_resets_spin.setToolTip("config.n_resets: Max early-lick resets before override")
        self.n_resets_spin.valueChanged.connect(self._schedule_preview)
        self.n_resets_inf_chk = QCheckBox("Infinite (∞)")
        self.n_resets_inf_chk.stateChanged.connect(self._on_resets_inf_toggled)
        self.n_resets_inf_chk.stateChanged.connect(self._schedule_preview)
        resets_lay.addWidget(self.n_resets_spin, 1)
        resets_lay.addWidget(self.n_resets_inf_chk)
        seq_form.addRow("Resets Limit (n_resets):", resets_row)

        self.just_go_after_reset_chk = QCheckBox("Just Go after reset (just_go_after_reset)")
        self.just_go_after_reset_chk.setToolTip(
            "config.just_go_after_reset: Disable early-lick check on next trial after hitting n_resets"
        )
        self.just_go_after_reset_chk.stateChanged.connect(self._schedule_preview)
        seq_form.addRow("", self.just_go_after_reset_chk)

        layout.addWidget(seq_grp)
        layout.addStretch(1)
        return self._wrap_scroll(page)

    def _build_waveforms_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        # Piezo group
        piezo_grp = QGroupBox("Piezo Waveform Parameters")
        piezo_form = QFormLayout(piezo_grp)

        self.piezo_chan_spin = QSpinBox()
        self.piezo_chan_spin.setRange(0, 3)
        self.piezo_chan_spin.setToolTip("config.piezo_chan: Teensy DAC channel (0–3)")
        self.piezo_chan_spin.valueChanged.connect(self._schedule_preview)
        piezo_form.addRow("DAC Channel (piezo_chan):", self.piezo_chan_spin)

        self.pulse_type_combo = QComboBox()
        for code, name in WAVE_TYPE_NAMES.items():
            self.pulse_type_combo.addItem(f"{code}: {name}", code)
        self.pulse_type_combo.setToolTip("config.pulse_type: Piezo waveform shape")
        self.pulse_type_combo.currentIndexChanged.connect(self._schedule_preview)
        piezo_form.addRow("Pulse Shape (pulse_type):", self.pulse_type_combo)

        self.pulse_len_spin = QSpinBox()
        self.pulse_len_spin.setRange(1, 60000)
        self.pulse_len_spin.setSuffix(" ms")
        self.pulse_len_spin.setToolTip("config.pulse_len: Single piezo pulse duration (ms)")
        self.pulse_len_spin.valueChanged.connect(self._schedule_preview)
        piezo_form.addRow("Pulse Length (pulse_len):", self.pulse_len_spin)

        self.pulse_intrvl_spin = QSpinBox()
        self.pulse_intrvl_spin.setRange(0, 60000)
        self.pulse_intrvl_spin.setSuffix(" ms")
        self.pulse_intrvl_spin.setToolTip("config.pulse_intrvl: Inter-pulse interval (ms)")
        self.pulse_intrvl_spin.valueChanged.connect(self._schedule_preview)
        piezo_form.addRow("Inter-Pulse Interval (pulse_intrvl):", self.pulse_intrvl_spin)

        self.pulse_reps_spin = QSpinBox()
        self.pulse_reps_spin.setRange(1, 1000)
        self.pulse_reps_spin.setToolTip("config.pulse_reps: Number of pulses per piezo train")
        self.pulse_reps_spin.valueChanged.connect(self._schedule_preview)
        piezo_form.addRow("Pulse Repeats (pulse_reps):", self.pulse_reps_spin)

        layout.addWidget(piezo_grp)

        # Opto group
        opto_grp = QGroupBox("Opto Waveform Parameters")
        opto_form = QFormLayout(opto_grp)

        self.opto_chan_spin = QSpinBox()
        self.opto_chan_spin.setRange(0, 3)
        self.opto_chan_spin.setToolTip("config.opto_chan: Teensy DAC channel (0–3)")
        self.opto_chan_spin.valueChanged.connect(self._schedule_preview)
        opto_form.addRow("DAC Channel (opto_chan):", self.opto_chan_spin)

        self.opto_pulse_type_combo = QComboBox()
        for code, name in WAVE_TYPE_NAMES.items():
            self.opto_pulse_type_combo.addItem(f"{code}: {name}", code)
        self.opto_pulse_type_combo.setToolTip("config.opto_pulse_type: Opto waveform shape")
        self.opto_pulse_type_combo.currentIndexChanged.connect(self._schedule_preview)
        opto_form.addRow("Pulse Shape (opto_pulse_type):", self.opto_pulse_type_combo)

        self.opto_amp_spin = QDoubleSpinBox()
        self.opto_amp_spin.setRange(-20.0, 20.0)
        self.opto_amp_spin.setDecimals(3)
        self.opto_amp_spin.setSingleStep(0.1)
        self.opto_amp_spin.setSuffix(" V")
        self.opto_amp_spin.setToolTip("config.opto_amp: Opto pulse amplitude (Volts)")
        self.opto_amp_spin.valueChanged.connect(self._schedule_preview)
        opto_form.addRow("Amplitude (opto_amp):", self.opto_amp_spin)

        self.opto_len_spin = QSpinBox()
        self.opto_len_spin.setRange(1, 60000)
        self.opto_len_spin.setSuffix(" ms")
        self.opto_len_spin.setToolTip("config.opto_len: Opto pulse duration (ms)")
        self.opto_len_spin.valueChanged.connect(self._schedule_preview)
        opto_form.addRow("Pulse Length (opto_len):", self.opto_len_spin)

        layout.addWidget(opto_grp)
        layout.addStretch(1)
        return self._wrap_scroll(page)

    def _build_teensy_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        beh_grp = QGroupBox("Teensy State Machine Behavior (cfg.tp)")
        beh_form = QFormLayout(beh_grp)

        self.tp_enforce_early_chk = QCheckBox("Enforce early-lick abort (enforceEarlyLick)")
        self.tp_enforce_early_chk.stateChanged.connect(self._schedule_preview)
        beh_form.addRow("", self.tp_enforce_early_chk)

        self.tp_lick_max_spin = QSpinBox()
        self.tp_lick_max_spin.setRange(0, 1000)
        self.tp_lick_max_spin.setToolTip("tp.lickMax: Maximum allowed pre-stimulus licks")
        self.tp_lick_max_spin.valueChanged.connect(self._schedule_preview)
        beh_form.addRow("Max Early Licks (lickMax):", self.tp_lick_max_spin)

        self.tp_wait_frame_chk = QCheckBox("Wait for next camera frame (waitForNextFrame)")
        self.tp_wait_frame_chk.stateChanged.connect(self._schedule_preview)
        beh_form.addRow("", self.tp_wait_frame_chk)

        self.tp_contingent_stim_spin = QSpinBox()
        self.tp_contingent_stim_spin.setRange(0, 3)
        self.tp_contingent_stim_spin.setToolTip(
            "tp.contingentStim: Analog channel index the animal responds to (0–3)"
        )
        self.tp_contingent_stim_spin.valueChanged.connect(self._schedule_preview)
        beh_form.addRow("Contingent Stim Ch (contingentStim):", self.tp_contingent_stim_spin)

        layout.addWidget(beh_grp)

        timing_grp = QGroupBox("Teensy Timing Windows (ms)")
        timing_form = QFormLayout(timing_grp)

        self.tp_trig_len_spin = self._make_ms_spin("tp.trigLen: Start trigger pulse length (ms)")
        timing_form.addRow("Trigger Length (trigLen):", self.tp_trig_len_spin)

        self.tp_resp_len_spin = self._make_ms_spin("tp.respLen: Valid response window after onset (ms)")
        timing_form.addRow("Response Window (respLen):", self.tp_resp_len_spin)

        self.tp_valve_len_spin = self._make_ms_spin("tp.valveLen: Reward valve open duration (ms)")
        timing_form.addRow("Reward Valve Open (valveLen):", self.tp_valve_len_spin)

        self.tp_consume_len_spin = self._make_ms_spin(
            "tp.consumeLen: Reward consumption window (ms)"
        )
        timing_form.addRow("Consume Window (consumeLen):", self.tp_consume_len_spin)

        self.tp_out_len_spin = self._make_ms_spin(
            "tp.outLen: Trial-end outcome transmit duration (ms)"
        )
        timing_form.addRow("Outcome Transmit (outLen):", self.tp_out_len_spin)

        self.tp_remove_len_spin = self._make_ms_spin(
            "tp.removeLen: Vacuum reward-removal valve duration (ms)"
        )
        timing_form.addRow("Remove Reward (removeLen):", self.tp_remove_len_spin)

        layout.addWidget(timing_grp)
        layout.addStretch(1)
        return self._wrap_scroll(page)

    def _build_hardware_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        comms_grp = QGroupBox("Serial Communication && Display")
        comms_form = QFormLayout(comms_grp)

        port_row = QWidget()
        port_lay = QHBoxLayout(port_row)
        port_lay.setContentsMargins(0, 0, 0, 0)
        self.serial_port_combo = QComboBox()
        self.serial_port_combo.setEditable(True)
        self.serial_port_combo.setToolTip("config.serial_port: Preferred serial port device path")
        self.serial_port_combo.currentTextChanged.connect(self._schedule_preview)
        refresh_ports_btn = QPushButton("↻")
        refresh_ports_btn.setMaximumWidth(32)
        refresh_ports_btn.setToolTip("Refresh detected serial ports")
        refresh_ports_btn.clicked.connect(self._refresh_serial_ports)
        port_lay.addWidget(self.serial_port_combo, 1)
        port_lay.addWidget(refresh_ports_btn)
        comms_form.addRow("Serial Port (serial_port):", port_row)

        self.baud_rate_combo = QComboBox()
        self.baud_rate_combo.setEditable(True)
        for rate in (9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600, 1000000):
            self.baud_rate_combo.addItem(str(rate))
        self.baud_rate_combo.setToolTip("config.baud_rate: Serial baud rate")
        self.baud_rate_combo.currentTextChanged.connect(self._schedule_preview)
        comms_form.addRow("Baud Rate (baud_rate):", self.baud_rate_combo)

        self.teensy_fs_spin = QSpinBox()
        self.teensy_fs_spin.setRange(100, 200000)
        self.teensy_fs_spin.setSingleStep(1000)
        self.teensy_fs_spin.setSuffix(" Hz")
        self.teensy_fs_spin.setToolTip("config.teensy_fs: Teensy sampling rate (Hz)")
        self.teensy_fs_spin.valueChanged.connect(self._schedule_preview)
        comms_form.addRow("Sampling Rate (teensy_fs):", self.teensy_fs_spin)

        self.n_sec_disp_spin = QSpinBox()
        self.n_sec_disp_spin.setRange(1, 300)
        self.n_sec_disp_spin.setSuffix(" s")
        self.n_sec_disp_spin.setToolTip("config.n_sec_disp: Live scrolling trace window (seconds)")
        self.n_sec_disp_spin.valueChanged.connect(self._schedule_preview)
        comms_form.addRow("Display Window (n_sec_disp):", self.n_sec_disp_spin)

        self.max_plot_points_spin = QSpinBox()
        self.max_plot_points_spin.setRange(100, 100000)
        self.max_plot_points_spin.setSingleStep(500)
        self.max_plot_points_spin.setToolTip(
            "config.max_plot_points: Max decimated points plotted per channel"
        )
        self.max_plot_points_spin.valueChanged.connect(self._schedule_preview)
        comms_form.addRow("Max Plot Points (max_plot_points):", self.max_plot_points_spin)

        layout.addWidget(comms_grp)

        dac_grp = QGroupBox("DAC Voltage-to-Bit Scaling")
        dac_form = QFormLayout(dac_grp)

        self.dac_v_min_spin = self._make_volt_spin(-20.0, 20.0, "config.dac_volt_range[0]")
        self.dac_v_max_spin = self._make_volt_spin(-20.0, 20.0, "config.dac_volt_range[1]")
        dac_form.addRow(
            "DAC Volt Range (dac_volt_range):",
            _make_range_row(self.dac_v_min_spin, self.dac_v_max_spin, "V"),
        )

        self.dac_b_min_spin = self._make_volt_spin(0.0, 65535.0, "config.dac_bit_range[0]", dec=1)
        self.dac_b_max_spin = self._make_volt_spin(0.0, 65535.0, "config.dac_bit_range[1]", dec=1)
        dac_form.addRow(
            "DAC Bit Range (dac_bit_range):",
            _make_range_row(self.dac_b_min_spin, self.dac_b_max_spin, "bits"),
        )

        layout.addWidget(dac_grp)

        cam_grp = QGroupBox("Pi Camera Recording && Preview")
        cam_form = QFormLayout(cam_grp)

        self.cam_enabled_chk = QCheckBox("Record video during runs (cam_enabled)")
        self.cam_enabled_chk.stateChanged.connect(self._schedule_preview)
        cam_form.addRow("", self.cam_enabled_chk)

        self.cam_fps_spin = QSpinBox()
        self.cam_fps_spin.setRange(1, 240)
        self.cam_fps_spin.setSuffix(" fps")
        self.cam_fps_spin.setToolTip("config.cam_fps: Camera recording frame rate")
        self.cam_fps_spin.valueChanged.connect(self._schedule_preview)
        cam_form.addRow("Frame Rate (cam_fps):", self.cam_fps_spin)

        cam_res_row = QWidget()
        cam_res_lay = QHBoxLayout(cam_res_row)
        cam_res_lay.setContentsMargins(0, 0, 0, 0)
        cam_res_lay.setSpacing(6)
        self.cam_res_w_spin = QSpinBox()
        self.cam_res_w_spin.setRange(64, 4096)
        self.cam_res_w_spin.setSingleStep(16)
        self.cam_res_w_spin.setToolTip("config.cam_res[0]: Recording width (px)")
        self.cam_res_w_spin.valueChanged.connect(self._schedule_preview)
        self.cam_res_h_spin = QSpinBox()
        self.cam_res_h_spin.setRange(64, 4096)
        self.cam_res_h_spin.setSingleStep(16)
        self.cam_res_h_spin.setToolTip("config.cam_res[1]: Recording height (px)")
        self.cam_res_h_spin.valueChanged.connect(self._schedule_preview)
        cam_res_lay.addWidget(self.cam_res_w_spin, 1)
        cam_res_lay.addWidget(QLabel("×"))
        cam_res_lay.addWidget(self.cam_res_h_spin, 1)
        cam_res_lay.addWidget(QLabel("px"))
        cam_form.addRow("Record Size (cam_res):", cam_res_row)

        lores_row = QWidget()
        lores_lay = QHBoxLayout(lores_row)
        lores_lay.setContentsMargins(0, 0, 0, 0)
        lores_lay.setSpacing(6)
        self.cam_lores_w_spin = QSpinBox()
        self.cam_lores_w_spin.setRange(32, 4096)
        self.cam_lores_w_spin.setSingleStep(16)
        self.cam_lores_w_spin.setToolTip("config.cam_lores_res[0]: Preview width (px)")
        self.cam_lores_w_spin.valueChanged.connect(self._schedule_preview)
        self.cam_lores_h_spin = QSpinBox()
        self.cam_lores_h_spin.setRange(32, 4096)
        self.cam_lores_h_spin.setSingleStep(16)
        self.cam_lores_h_spin.setToolTip("config.cam_lores_res[1]: Preview height (px)")
        self.cam_lores_h_spin.valueChanged.connect(self._schedule_preview)
        lores_lay.addWidget(self.cam_lores_w_spin, 1)
        lores_lay.addWidget(QLabel("×"))
        lores_lay.addWidget(self.cam_lores_h_spin, 1)
        lores_lay.addWidget(QLabel("px"))
        cam_form.addRow("Preview Size (cam_lores_res):", lores_row)

        self.cam_preview_hz_spin = QSpinBox()
        self.cam_preview_hz_spin.setRange(1, 120)
        self.cam_preview_hz_spin.setSuffix(" Hz")
        self.cam_preview_hz_spin.setToolTip("config.cam_preview_hz: GUI preview polling rate (Hz)")
        self.cam_preview_hz_spin.valueChanged.connect(self._schedule_preview)
        cam_form.addRow("Preview Rate (cam_preview_hz):", self.cam_preview_hz_spin)

        self.cam_bitrate_spin = QSpinBox()
        self.cam_bitrate_spin.setRange(100_000, 50_000_000)
        self.cam_bitrate_spin.setSingleStep(500_000)
        self.cam_bitrate_spin.setSuffix(" bps")
        self.cam_bitrate_spin.setToolTip("config.cam_bitrate: H.264 hardware encoder bitrate")
        self.cam_bitrate_spin.valueChanged.connect(self._schedule_preview)
        cam_form.addRow("H.264 Bitrate (cam_bitrate):", self.cam_bitrate_spin)

        layout.addWidget(cam_grp)
        layout.addStretch(1)
        return self._wrap_scroll(page)

    # ------------------------------------------------------------------
    # Visualization Cards (Right Panel)
    # ------------------------------------------------------------------
    def _build_waveform_plot_card(self) -> QWidget:
        card = QWidget()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        title = QLabel("Waveform Shapes (Piezo & Opto)")
        title.setStyleSheet("font-weight: bold; color: #75f5f3; font-size: 13px;")
        hdr.addWidget(title)
        hdr.addSpacing(4)

        self.wave_mode_combo = QComboBox()
        self.wave_mode_combo.addItems(["Full Trial Train", "Single Pulse Overlay"])
        self.wave_mode_combo.currentIndexChanged.connect(lambda _: self._update_visualizations())
        hdr.addWidget(self.wave_mode_combo)

        self.show_resp_win_chk = QCheckBox("Resp Window")
        self.show_resp_win_chk.setChecked(True)
        self.show_resp_win_chk.setToolTip(
            "Overlay the valid response window (0 to tp.respLen ms) in Full Trial Train view"
        )
        self.show_resp_win_chk.toggled.connect(lambda _: self._update_visualizations())
        hdr.addWidget(self.show_resp_win_chk)

        hdr.addStretch(1)

        self.wave_stats_lbl = QLabel("")
        self.wave_stats_lbl.setStyleSheet("color: #BBBBBB; font-size: 11px;")
        hdr.addWidget(self.wave_stats_lbl)
        lay.addLayout(hdr)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)

        self.wave_plot = pg.PlotWidget()
        self.wave_plot.setBackground("#0b0f16")
        self.wave_plot.showGrid(x=True, y=True, alpha=0.2)
        self.wave_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.wave_plot.getAxis("left").enableAutoSIPrefix(False)
        self.wave_plot.setLabel("bottom", "Time Relative to Piezo Onset (ms)")
        self.wave_plot.setLabel("left", "Amplitude (V)")
        body.addWidget(self.wave_plot, 1)

        # External legend panel to the right of the plot (never overlaps curves)
        legend_frame = QFrame()
        legend_frame.setFixedWidth(210)
        legend_frame.setStyleSheet(
            "QFrame { background-color: #10151e; border: 1px solid #1e293b; border-radius: 6px; }"
        )
        legend_outer = QVBoxLayout(legend_frame)
        legend_outer.setContentsMargins(8, 6, 8, 6)
        legend_outer.setSpacing(4)

        leg_title = QLabel("LEGEND")
        leg_title.setStyleSheet(
            "color: #7dd3fc; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; "
            "background: transparent; border: none;"
        )
        legend_outer.addWidget(leg_title)

        leg_scroll = QScrollArea()
        leg_scroll.setWidgetResizable(True)
        leg_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        leg_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._wave_legend_container = QWidget()
        self._wave_legend_container.setStyleSheet("background: transparent;")
        self._wave_legend_layout = QVBoxLayout(self._wave_legend_container)
        self._wave_legend_layout.setContentsMargins(0, 0, 0, 0)
        self._wave_legend_layout.setSpacing(5)
        self._wave_legend_layout.addStretch(1)
        leg_scroll.setWidget(self._wave_legend_container)
        legend_outer.addWidget(leg_scroll, 1)

        body.addWidget(legend_frame)
        lay.addLayout(body, 1)
        return card

    def _set_wave_legend(self, entries: list[tuple[str, str, str]]) -> None:
        """Rebuild external legend rows: each entry is (color_hex, style, text)."""
        while self._wave_legend_layout.count():
            item = self._wave_legend_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        for color_hex, style, text in entries:
            row = QWidget()
            row.setStyleSheet("background: transparent;")
            rlay = QHBoxLayout(row)
            rlay.setContentsMargins(0, 1, 0, 1)
            rlay.setSpacing(7)

            swatch = QFrame()
            if style == "band":
                swatch.setFixedSize(16, 11)
                swatch.setStyleSheet(
                    f"background-color: rgba(139, 92, 246, 95); "
                    f"border: 1.5px dashed {color_hex}; border-radius: 2px;"
                )
            elif style == "dashed":
                swatch.setFixedSize(16, 4)
                swatch.setStyleSheet(
                    f"background: transparent; border: none; border-top: 2px dashed {color_hex};"
                )
            else:
                swatch.setFixedSize(16, 3)
                swatch.setStyleSheet(f"background-color: {color_hex}; border: none; border-radius: 1px;")

            lbl = QLabel(text)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(
                "color: #cbd5e1; font-size: 11px; background: transparent; border: none;"
            )
            rlay.addWidget(swatch, 0, Qt.AlignVCenter)
            rlay.addWidget(lbl, 1)
            self._wave_legend_layout.addWidget(row)

        self._wave_legend_layout.addStretch(1)

    def _build_iti_plot_card(self) -> QWidget:
        card = QWidget()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(3)

        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        title = QLabel("ITI Distribution")
        title.setStyleSheet("font-weight: bold; color: #75f5f3; font-size: 13px;")
        hdr.addWidget(title)
        hdr.addSpacing(4)

        self.show_timeouts_chk = QCheckBox("Show Timeouts")
        self.show_timeouts_chk.setChecked(True)
        self.show_timeouts_chk.toggled.connect(lambda _: self._update_visualizations())
        hdr.addWidget(self.show_timeouts_chk)

        hdr.addStretch(1)

        self.iti_stats_lbl = QLabel("")
        self.iti_stats_lbl.setStyleSheet("color: #BBBBBB; font-size: 11px;")
        hdr.addWidget(self.iti_stats_lbl)
        lay.addLayout(hdr)

        self.iti_plot = pg.PlotWidget()
        self.iti_plot.setBackground("#0b0f16")
        self.iti_plot.showGrid(x=True, y=True, alpha=0.2)
        self.iti_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.iti_plot.getAxis("left").enableAutoSIPrefix(False)
        self.iti_plot.setLabel("bottom", "Inter-Trial Interval (s)")
        self.iti_plot.setLabel("left", "Trial Count")
        self.iti_legend = self.iti_plot.addLegend(offset=(8, 8))
        lay.addWidget(self.iti_plot, 1)
        return card

    def _build_condition_plot_card(self) -> QWidget:
        card = QWidget()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(3)

        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        title = QLabel("Condition ID Across Time")
        title.setStyleSheet("font-weight: bold; color: #75f5f3; font-size: 13px;")
        hdr.addWidget(title)
        hdr.addSpacing(4)

        hdr.addWidget(QLabel("X-Axis:"))
        self.cond_xaxis_combo = QComboBox()
        self.cond_xaxis_combo.addItems(["Est. Time (min)", "Est. Time (s)", "Trial #"])
        self.cond_xaxis_combo.currentIndexChanged.connect(lambda _: self._update_visualizations())
        hdr.addWidget(self.cond_xaxis_combo)

        reseed_mini = QPushButton("↻")
        reseed_mini.setMaximumWidth(28)
        reseed_mini.setToolTip("Reseed simulated trial order and ITIs")
        reseed_mini.clicked.connect(self._reseed_preview)
        hdr.addWidget(reseed_mini)

        hdr.addStretch(1)

        self.cond_stats_lbl = QLabel("")
        self.cond_stats_lbl.setStyleSheet("color: #BBBBBB; font-size: 11px;")
        hdr.addWidget(self.cond_stats_lbl)
        lay.addLayout(hdr)

        self.cond_plot = pg.PlotWidget()
        self.cond_plot.setBackground("#0b0f16")
        self.cond_plot.showGrid(x=True, y=True, alpha=0.2)
        self.cond_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.cond_plot.setLabel("bottom", "Estimated Time (min)")
        self.cond_plot.setLabel("left", "Condition ID")
        self.cond_plot.getAxis("left").setWidth(145)
        self.cond_plot.scene().sigMouseMoved.connect(self._on_cond_mouse_moved)
        lay.addWidget(self.cond_plot, 1)

        self.cond_hover_lbl = QLabel("Hover over trials to inspect Condition ID, time, and ITI.")
        self.cond_hover_lbl.setStyleSheet("color: #999999; font-size: 11px;")
        lay.addWidget(self.cond_hover_lbl)
        return card

    # ------------------------------------------------------------------
    # Widget factory helpers
    # ------------------------------------------------------------------
    def _make_sec_spin(self, lo: float, hi: float, tip: str) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(2)
        s.setSingleStep(0.25)
        s.setSuffix(" s")
        s.setToolTip(tip)
        s.valueChanged.connect(self._schedule_preview)
        return s

    def _make_prob_spin(self, tip: str) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(0.0, 1.0)
        s.setDecimals(3)
        s.setSingleStep(0.05)
        s.setToolTip(tip)
        s.valueChanged.connect(self._schedule_preview)
        return s

    def _make_ms_spin(self, tip: str) -> QSpinBox:
        s = QSpinBox()
        s.setRange(0, 600000)
        s.setSingleStep(50)
        s.setSuffix(" ms")
        s.setToolTip(tip)
        s.valueChanged.connect(self._schedule_preview)
        return s

    def _make_volt_spin(
        self, lo: float, hi: float, tip: str, dec: int = 2
    ) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setSingleStep(0.5 if dec > 1 else 100.0)
        s.setToolTip(tip)
        s.valueChanged.connect(self._schedule_preview)
        return s

    # ------------------------------------------------------------------
    # Table / dynamic controls callbacks
    # ------------------------------------------------------------------
    def _add_amp_row(self) -> None:
        self.amps_table.blockSignals(True)
        row = self.amps_table.rowCount()
        self.amps_table.insertRow(row)
        default_amp = 1.0 if row == 0 else round(self._read_table_amps()[-1] + 1.0, 2)
        self.amps_table.setItem(row, 0, QTableWidgetItem(f"{default_amp:g}"))
        self.amps_table.setItem(row, 1, QTableWidgetItem("0.0"))
        self.amps_table.blockSignals(False)
        self._equalize_amp_weights()

    def _remove_amp_row(self) -> None:
        rows = sorted({idx.row() for idx in self.amps_table.selectedIndexes()}, reverse=True)
        if not rows:
            if self.amps_table.rowCount() > 1:
                rows = [self.amps_table.rowCount() - 1]
            else:
                return
        if self.amps_table.rowCount() - len(rows) < 1:
            QMessageBox.warning(
                self, "At Least One Amplitude", "At least one stimulus amplitude is required."
            )
            return
        self.amps_table.blockSignals(True)
        for r in rows:
            self.amps_table.removeRow(r)
        self.amps_table.blockSignals(False)
        self._schedule_preview()

    def _equalize_amp_weights(self) -> None:
        n = self.amps_table.rowCount()
        if n <= 0:
            return
        w = 1.0 / n
        self.amps_table.blockSignals(True)
        for r in range(n):
            self.amps_table.setItem(r, 1, QTableWidgetItem(f"{w:.4f}".rstrip("0").rstrip(".")))
        self.amps_table.blockSignals(False)
        self._schedule_preview()

    def _on_limit_repeats_toggled(self) -> None:
        self.n_repeats_spin.setEnabled(self.limit_repeats_chk.isChecked())

    def _on_resets_inf_toggled(self) -> None:
        self.n_resets_spin.setEnabled(not self.n_resets_inf_chk.isChecked())

    def _refresh_serial_ports(self) -> None:
        current = self.serial_port_combo.currentText()
        self.serial_port_combo.blockSignals(True)
        self.serial_port_combo.clear()
        self.serial_port_combo.addItem("")
        for p in TeensyController.list_ports():
            self.serial_port_combo.addItem(p)
        self.serial_port_combo.setCurrentText(current)
        self.serial_port_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Loading / Building ExperimentConfig
    # ------------------------------------------------------------------
    def load_from_config(self, cfg: ExperimentConfig) -> None:
        self._loading = True
        try:
            self._refresh_serial_ports()
            self.serial_port_combo.setCurrentText(cfg.serial_port)
            self.baud_rate_combo.setCurrentText(str(cfg.baud_rate))
            self.teensy_fs_spin.setValue(int(cfg.teensy_fs))
            self.n_sec_disp_spin.setValue(int(cfg.n_sec_disp))
            self.max_plot_points_spin.setValue(int(cfg.max_plot_points))

            self.dac_v_min_spin.setValue(float(cfg.dac_volt_range[0]))
            self.dac_v_max_spin.setValue(float(cfg.dac_volt_range[1]))
            self.dac_b_min_spin.setValue(float(cfg.dac_bit_range[0]))
            self.dac_b_max_spin.setValue(float(cfg.dac_bit_range[1]))

            self.baseln_spin.setValue(float(cfg.baseln))
            self.n_trials_spin.setValue(int(cfg.n_trials))

            self.piezo_chan_spin.setValue(int(cfg.piezo_chan))
            self._set_combo_by_data(self.pulse_type_combo, int(cfg.pulse_type))
            self.pulse_len_spin.setValue(int(cfg.pulse_len))
            self.pulse_intrvl_spin.setValue(int(cfg.pulse_intrvl))
            self.pulse_reps_spin.setValue(int(cfg.pulse_reps))

            self.opto_chan_spin.setValue(int(cfg.opto_chan))
            self.opto_amp_spin.setValue(float(cfg.opto_amp))
            self._set_combo_by_data(self.opto_pulse_type_combo, int(cfg.opto_pulse_type))
            self.opto_len_spin.setValue(int(cfg.opto_len))

            self.iti_min_spin.setValue(float(cfg.iti_len[0]))
            self.iti_max_spin.setValue(float(cfg.iti_len[1]))
            self.prcnt_go_p_alone_spin.setValue(float(cfg.prcnt_go_p_alone))
            self.prcnt_go_p_opto_spin.setValue(float(cfg.prcnt_go_p_opto))
            self.prcnt_opto_spin.setValue(float(cfg.prcnt_opto))

            self.amps_table.blockSignals(True)
            self.amps_table.setRowCount(0)
            n_rows = max(len(cfg.sig_amps), len(cfg.prcnt_amps))
            for i in range(n_rows):
                amp = cfg.sig_amps[i] if i < len(cfg.sig_amps) else 0.0
                pct = cfg.prcnt_amps[i] if i < len(cfg.prcnt_amps) else 0.0
                self.amps_table.insertRow(i)
                self.amps_table.setItem(i, 0, QTableWidgetItem(f"{amp:g}"))
                self.amps_table.setItem(i, 1, QTableWidgetItem(f"{pct:g}"))
            self.amps_table.blockSignals(False)

            self.opto_times_edit.setText(", ".join(str(x) for x in cfg.opto_times))

            self.n_start_gomax_spin.setValue(int(cfg.n_start_gomax))
            self.limit_repeats_chk.setChecked(bool(cfg.limit_repeats))
            self.n_repeats_spin.setValue(max(2, int(cfg.n_repeats)))
            self._on_limit_repeats_toggled()

            if math.isinf(cfg.n_resets):
                self.n_resets_inf_chk.setChecked(True)
                self.n_resets_spin.setValue(3.0)
            else:
                self.n_resets_inf_chk.setChecked(False)
                self.n_resets_spin.setValue(float(cfg.n_resets))
            self._on_resets_inf_toggled()

            self.just_go_after_reset_chk.setChecked(bool(cfg.just_go_after_reset))

            self.err_to_min_spin.setValue(float(cfg.error_timeout_len[0]))
            self.err_to_max_spin.setValue(float(cfg.error_timeout_len[1]))
            self.fa_to_min_spin.setValue(float(cfg.fa_timeout_len[0]))
            self.fa_to_max_spin.setValue(float(cfg.fa_timeout_len[1]))

            # Pi Camera
            self.cam_enabled_chk.setChecked(bool(cfg.cam_enabled))
            self.cam_fps_spin.setValue(int(cfg.cam_fps))
            self.cam_res_w_spin.setValue(int(cfg.cam_res[0]))
            self.cam_res_h_spin.setValue(int(cfg.cam_res[1]))
            self.cam_lores_w_spin.setValue(int(cfg.cam_lores_res[0]))
            self.cam_lores_h_spin.setValue(int(cfg.cam_lores_res[1]))
            self.cam_preview_hz_spin.setValue(int(cfg.cam_preview_hz))
            self.cam_bitrate_spin.setValue(int(cfg.cam_bitrate))

            # TeensyParams
            self.tp_enforce_early_chk.setChecked(bool(cfg.tp.enforceEarlyLick))
            self.tp_lick_max_spin.setValue(int(cfg.tp.lickMax))
            self.tp_wait_frame_chk.setChecked(bool(cfg.tp.waitForNextFrame))
            self.tp_contingent_stim_spin.setValue(int(cfg.tp.contingentStim))
            self.tp_trig_len_spin.setValue(int(cfg.tp.trigLen))
            self.tp_resp_len_spin.setValue(int(cfg.tp.respLen))
            self.tp_valve_len_spin.setValue(int(cfg.tp.valveLen))
            self.tp_consume_len_spin.setValue(int(cfg.tp.consumeLen))
            self.tp_out_len_spin.setValue(int(cfg.tp.outLen))
            self.tp_remove_len_spin.setValue(int(cfg.tp.removeLen))
        finally:
            self._loading = False
        self._update_visualizations()

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value: int) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _read_table_amps(self) -> list[float]:
        vals: list[float] = []
        for r in range(self.amps_table.rowCount()):
            item = self.amps_table.item(r, 0)
            try:
                vals.append(float(item.text().strip()) if item else 0.0)
            except ValueError:
                vals.append(0.0)
        return vals

    def _parse_amps_table(self) -> tuple[list[float], list[float], list[str]]:
        amps: list[float] = []
        pcts: list[float] = []
        errs: list[str] = []
        for r in range(self.amps_table.rowCount()):
            a_item = self.amps_table.item(r, 0)
            p_item = self.amps_table.item(r, 1)
            a_txt = a_item.text().strip() if a_item else ""
            p_txt = p_item.text().strip() if p_item else ""
            try:
                a_val = float(a_txt)
            except ValueError:
                errs.append(f"Row {r + 1}: invalid amplitude '{a_txt}'.")
                continue
            try:
                p_val = float(p_txt)
            except ValueError:
                errs.append(f"Row {r + 1}: invalid proportion '{p_txt}'.")
                continue
            amps.append(a_val)
            pcts.append(p_val)
        return amps, pcts, errs

    def _parse_opto_times(self) -> tuple[list[int], str | None]:
        raw = self.opto_times_edit.text().strip()
        if not raw:
            self.opto_times_edit.setStyleSheet("")
            return [], None
        parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
        parsed: list[int] = []
        try:
            for p in parts:
                parsed.append(int(p))
            self.opto_times_edit.setStyleSheet("")
            return parsed, None
        except ValueError:
            self.opto_times_edit.setStyleSheet("border: 1px solid #ef476f;")
            return [], "opto_times must be comma-separated integers (ms)."

    def build_config(self) -> tuple[ExperimentConfig, list[str]]:
        """Read all widgets into a new ExperimentConfig plus any input parse errors."""
        parse_errors: list[str] = []

        sig_amps, prcnt_amps, table_errs = self._parse_amps_table()
        parse_errors.extend(table_errs)

        opto_times, opto_err = self._parse_opto_times()
        if opto_err:
            parse_errors.append(opto_err)

        try:
            baud = int(self.baud_rate_combo.currentText().strip())
        except ValueError:
            baud = 115200
            parse_errors.append("baud_rate must be an integer.")

        n_resets = (
            float("inf")
            if self.n_resets_inf_chk.isChecked()
            else float(self.n_resets_spin.value())
        )

        tp = TeensyParams(
            enforceEarlyLick=1 if self.tp_enforce_early_chk.isChecked() else 0,
            lickMax=int(self.tp_lick_max_spin.value()),
            waitForNextFrame=1 if self.tp_wait_frame_chk.isChecked() else 0,
            contingentStim=int(self.tp_contingent_stim_spin.value()),
            trigLen=int(self.tp_trig_len_spin.value()),
            respLen=int(self.tp_resp_len_spin.value()),
            valveLen=int(self.tp_valve_len_spin.value()),
            consumeLen=int(self.tp_consume_len_spin.value()),
            outLen=int(self.tp_out_len_spin.value()),
            removeLen=int(self.tp_remove_len_spin.value()),
        )

        cfg = ExperimentConfig(
            baud_rate=baud,
            serial_port=self.serial_port_combo.currentText().strip(),
            teensy_fs=int(self.teensy_fs_spin.value()),
            n_sec_disp=int(self.n_sec_disp_spin.value()),
            max_plot_points=int(self.max_plot_points_spin.value()),
            dac_volt_range=(
                float(self.dac_v_min_spin.value()),
                float(self.dac_v_max_spin.value()),
            ),
            dac_bit_range=(
                float(self.dac_b_min_spin.value()),
                float(self.dac_b_max_spin.value()),
            ),
            baseln=float(self.baseln_spin.value()),
            n_trials=int(self.n_trials_spin.value()),
            piezo_chan=int(self.piezo_chan_spin.value()),
            pulse_type=int(self.pulse_type_combo.currentData()),
            pulse_len=int(self.pulse_len_spin.value()),
            pulse_intrvl=int(self.pulse_intrvl_spin.value()),
            pulse_reps=int(self.pulse_reps_spin.value()),
            opto_chan=int(self.opto_chan_spin.value()),
            opto_amp=float(self.opto_amp_spin.value()),
            opto_pulse_type=int(self.opto_pulse_type_combo.currentData()),
            opto_len=int(self.opto_len_spin.value()),
            iti_len=(float(self.iti_min_spin.value()), float(self.iti_max_spin.value())),
            prcnt_go_p_alone=float(self.prcnt_go_p_alone_spin.value()),
            prcnt_go_p_opto=float(self.prcnt_go_p_opto_spin.value()),
            prcnt_opto=float(self.prcnt_opto_spin.value()),
            sig_amps=sig_amps,
            prcnt_amps=prcnt_amps,
            opto_times=opto_times,
            n_start_gomax=int(self.n_start_gomax_spin.value()),
            limit_repeats=bool(self.limit_repeats_chk.isChecked()),
            n_repeats=int(self.n_repeats_spin.value()),
            n_resets=n_resets,
            just_go_after_reset=bool(self.just_go_after_reset_chk.isChecked()),
            error_timeout_len=(
                float(self.err_to_min_spin.value()),
                float(self.err_to_max_spin.value()),
            ),
            fa_timeout_len=(
                float(self.fa_to_min_spin.value()),
                float(self.fa_to_max_spin.value()),
            ),
            cam_enabled=bool(self.cam_enabled_chk.isChecked()),
            cam_fps=int(self.cam_fps_spin.value()),
            cam_res=(int(self.cam_res_w_spin.value()), int(self.cam_res_h_spin.value())),
            cam_lores_res=(
                int(self.cam_lores_w_spin.value()),
                int(self.cam_lores_h_spin.value()),
            ),
            cam_preview_hz=int(self.cam_preview_hz_spin.value()),
            cam_bitrate=int(self.cam_bitrate_spin.value()),
            tp=tp,
        )
        return cfg, parse_errors

    # ------------------------------------------------------------------
    # Live Visualization Rendering
    # ------------------------------------------------------------------
    def _schedule_preview(self) -> None:
        if self._loading:
            return
        self._preview_timer.start()

    def _reseed_preview(self) -> None:
        self._preview_seed = random.randint(1, 1_000_000)
        self._update_visualizations()

    def _update_visualizations(self) -> None:
        cfg, parse_errors = self.build_config()
        sim = simulate_session(cfg, seed=self._preview_seed)
        self._last_sim = sim

        all_warnings = parse_errors + sim.warnings
        if all_warnings:
            self.warning_label.setText("⚠ " + " | ".join(all_warnings))
            self.warning_label.setVisible(True)
        else:
            self.warning_label.setVisible(False)

        self._render_waveforms(cfg)
        self._render_iti(cfg, sim)
        self._render_conditions(cfg, sim)
        self._refresh_source_label(cfg)

    def set_config_source(self, path: Path | None, baseline_cfg: ExperimentConfig) -> None:
        self.current_config_path = path
        self._baseline_snapshot = config_to_dict(baseline_cfg)
        self._refresh_source_label(baseline_cfg)

    def config_source_label(self, cfg: ExperimentConfig | None = None) -> tuple[str, str, str]:
        """Return (display_text, tooltip, status_kind) where status_kind is default|json|modified."""
        if cfg is None:
            cfg, _ = self.build_config()
        is_modified = config_to_dict(cfg) != self._baseline_snapshot
        if self.current_config_path is None:
            if not is_modified:
                return (
                    "Default parameters loaded",
                    "Using default experiment parameters",
                    "default",
                )
            return (
                "Custom parameters (unsaved)",
                "Default parameters modified in GUI (not saved to a JSON file)",
                "modified",
            )
        if not is_modified:
            return (
                self.current_config_path.name,
                str(self.current_config_path),
                "json",
            )
        return (
            f"{self.current_config_path.name} (modified)",
            f"{self.current_config_path} (unsaved edits)",
            "modified",
        )

    def _refresh_source_label(self, cfg: ExperimentConfig | None = None) -> None:
        text, tip, kind = self.config_source_label(cfg)
        self.source_status_lbl.setText(text)
        self.source_status_lbl.setToolTip(tip)
        if kind == "json":
            self.source_status_lbl.setStyleSheet(
                "color: #34d399; background-color: #092e25; border: 1px solid #145a47; "
                "border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;"
            )
        elif kind == "modified":
            self.source_status_lbl.setStyleSheet(
                "color: #ffd166; background-color: #2b2108; border: 1px solid #6b5314; "
                "border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;"
            )
        else:
            self.source_status_lbl.setStyleSheet(
                "color: #94a3b8; background-color: #10151e; border: 1px solid #1e293b; "
                "border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;"
            )

    def _render_waveforms(self, cfg: ExperimentConfig) -> None:
        self.wave_plot.clear()
        legend_entries: list[tuple[str, str, str]] = []

        single_mode = self.wave_mode_combo.currentIndex() == 1
        self.show_resp_win_chk.setEnabled(not single_mode)

        amps = sorted(set(cfg.sig_amps)) if cfg.sig_amps else [0.0]
        max_amp = max(amps) if amps else 0.0
        peak_y = max(max_amp, cfg.opto_amp, 0.5)

        piezo_shape = WAVE_TYPE_NAMES.get(cfg.pulse_type, str(cfg.pulse_type))
        opto_shape = WAVE_TYPE_NAMES.get(cfg.opto_pulse_type, str(cfg.opto_pulse_type))

        if single_mode:
            self.wave_plot.setLabel("bottom", "Single Pulse Time (ms)")
            # Plot piezo single pulse(s)
            for idx, amp in enumerate(amps):
                t_ms, y_v = generate_single_pulse(
                    cfg.pulse_type, cfg.pulse_len, amp, fs=cfg.teensy_fs
                )
                is_max = idx == len(amps) - 1
                color = QColor(117, 245, 167, 255 if is_max else 110)
                pen = pg.mkPen(color, width=2.2 if is_max else 1.2)
                self.wave_plot.plot(t_ms, y_v, pen=pen)
                if is_max:
                    legend_entries.append(
                        (
                            "#75f5a7",
                            "solid",
                            f"Piezo ({piezo_shape}, {amp:g}V / {dac_bits_for_volt(cfg, amp)}b)",
                        )
                    )

            # Plot opto single pulse starting at 0 ms for shape comparison
            t_o, y_o = generate_single_pulse(
                cfg.opto_pulse_type, cfg.opto_len, cfg.opto_amp, fs=cfg.teensy_fs
            )
            self.wave_plot.plot(
                t_o,
                y_o,
                pen=pg.mkPen("#75f5f3", width=2.2, style=Qt.DashLine),
            )
            legend_entries.append(
                (
                    "#75f5f3",
                    "dashed",
                    f"Opto ({opto_shape}, {cfg.opto_amp:g}V / "
                    f"{dac_bits_for_volt(cfg, cfg.opto_amp)}b)",
                )
            )
            self.wave_stats_lbl.setText(
                f"Piezo: {cfg.pulse_len} ms ({piezo_shape}) | "
                f"Opto: {cfg.opto_len} ms ({opto_shape})"
            )
            self.wave_plot.enableAutoRange()
        else:
            self.wave_plot.setLabel("bottom", "Time Relative to Piezo Onset (ms)")

            train_ms = (
                cfg.pulse_reps * cfg.pulse_len
                + max(0, cfg.pulse_reps - 1) * cfg.pulse_intrvl
            )

            # Optional response window shaded band + top label
            show_resp = self.show_resp_win_chk.isChecked() and cfg.tp.respLen > 0
            if show_resp:
                resp_region = pg.LinearRegionItem(
                    values=[0.0, float(cfg.tp.respLen)],
                    movable=False,
                    brush=pg.mkBrush(139, 92, 246, 75),
                    pen=pg.mkPen("#a78bfa", width=1.8, style=Qt.DashLine),
                )
                resp_region.setZValue(-10)
                self.wave_plot.addItem(resp_region)

                resp_label = pg.TextItem(
                    text=f"Resp Window ({cfg.tp.respLen} ms)",
                    color="#ddd6fe",
                    anchor=(0.5, 0.0),
                    fill=pg.mkBrush(30, 20, 58, 190),
                    border=pg.mkPen("#a78bfa", width=1.0),
                )
                resp_label.setPos(float(cfg.tp.respLen) * 0.5, peak_y * 1.15)
                resp_label.setZValue(20)
                self.wave_plot.addItem(resp_label)
                legend_entries.append(
                    ("#a78bfa", "band", f"Response Window (0–{cfg.tp.respLen} ms)")
                )

            # Piezo onset marker at t = 0 ms
            onset_line = pg.InfiniteLine(
                pos=0.0,
                angle=90,
                pen=pg.mkPen("#94a3b8", width=1.2, style=Qt.DashLine),
            )
            onset_line.setZValue(-5)
            self.wave_plot.addItem(onset_line)

            # Piezo trains for each sig_amp (max highlighted)
            for idx, amp in enumerate(amps):
                t_ms, y_v = generate_pulse_train(
                    cfg.pulse_type,
                    cfg.pulse_len,
                    cfg.pulse_intrvl,
                    cfg.pulse_reps,
                    amp,
                    offset_ms=0.0,
                    fs=cfg.teensy_fs,
                )
                is_max = idx == len(amps) - 1
                color = QColor(117, 245, 167, 255 if is_max else 100)
                pen = pg.mkPen(color, width=2.0 if is_max else 1.1)
                self.wave_plot.plot(t_ms, y_v, pen=pen)
                if is_max:
                    legend_entries.append(
                        (
                            "#75f5a7",
                            "solid",
                            f"Piezo Ch{cfg.piezo_chan} ({piezo_shape}, {len(amps)} amp"
                            f"{'s' if len(amps) != 1 else ''}, max {max_amp:g}V)",
                        )
                    )

            # Opto pulses for each offset in opto_times (or at 0 ms if opto_alone only)
            opto_offsets = cfg.opto_times if cfg.opto_times else ([0] if cfg.prcnt_opto > 0 else [])
            opto_palette = ["#75f5f3", "#f674e6", "#f49234", "#ffd166", "#5af434", "#9d7bff"]
            x_min = 0.0
            x_max = float(train_ms)
            for idx, offset in enumerate(opto_offsets):
                t_o, y_o = generate_pulse_train(
                    cfg.opto_pulse_type,
                    cfg.opto_len,
                    0,
                    1,
                    cfg.opto_amp,
                    offset_ms=float(offset),
                    fs=cfg.teensy_fs,
                )
                col = opto_palette[idx % len(opto_palette)]
                self.wave_plot.plot(t_o, y_o, pen=pg.mkPen(col, width=1.8))
                legend_entries.append((col, "solid", f"Opto Ch{cfg.opto_chan} ({offset:+d} ms)"))
                x_min = min(x_min, float(offset))
                x_max = max(x_max, float(offset) + float(cfg.opto_len))

            if show_resp:
                x_max = max(x_max, float(cfg.tp.respLen))

            x_span = max(100.0, x_max - x_min)
            self.wave_plot.setXRange(x_min - 0.04 * x_span, x_max + 0.04 * x_span, padding=0)
            y_top = peak_y * (1.22 if show_resp else 1.10)
            self.wave_plot.setYRange(-0.05 * peak_y, y_top, padding=0)

            self.wave_stats_lbl.setText(
                f"Train: {train_ms} ms ({cfg.pulse_reps}×{cfg.pulse_len}ms, IPI {cfg.pulse_intrvl}ms) "
                f"| Resp: {cfg.tp.respLen} ms"
            )

        self._set_wave_legend(legend_entries)

    def _render_iti(self, cfg: ExperimentConfig, sim) -> None:
        self.iti_plot.clear()
        self.iti_legend.clear()

        itis = sim.iti_seconds
        lo, hi = sorted(cfg.iti_len)
        n = len(itis)

        if n == 0:
            self.iti_stats_lbl.setText("No trials generated.")
            return

        if math.isclose(lo, hi, abs_tol=1e-6):
            # Constant ITI: show a single bar centered at lo
            bar_w = max(0.08, lo * 0.08 if lo > 0 else 0.1)
            bars = pg.BarGraphItem(
                x=[lo],
                height=[n],
                width=bar_w,
                brush=pg.mkBrush(117, 245, 243, 180),
                pen=pg.mkPen("#75f5f3", width=1.2),
            )
            self.iti_plot.addItem(bars)
            self.iti_plot.plot([], [], pen=pg.mkPen("#75f5f3", width=4), name=f"Fixed ITI ({lo:.2f} s)")
            pad = max(0.5, lo * 0.25)
            self.iti_plot.setXRange(max(0.0, lo - pad), lo + pad, padding=0.05)
            self.iti_plot.setYRange(0, n * 1.15, padding=0)
        else:
            n_bins = min(30, max(8, int(round(math.sqrt(n)))))
            counts, edges = np.histogram(itis, bins=n_bins, range=(lo, hi))
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = edges[1] - edges[0]

            bars = pg.BarGraphItem(
                x=centers,
                height=counts,
                width=bin_w * 0.9,
                brush=pg.mkBrush(117, 245, 243, 150),
                pen=pg.mkPen("#75f5f3", width=1.0),
            )
            self.iti_plot.addItem(bars)

            # Expected uniform count per bin
            expected = n / float(n_bins)
            self.iti_plot.plot(
                [lo, lo, hi, hi],
                [0.0, expected, expected, 0.0],
                pen=pg.mkPen("#ffd166", width=2.0, style=Qt.DashLine),
                name="Expected Uniform",
            )
            self.iti_plot.enableAutoRange()

        # Optional timeout range markers
        if self.show_timeouts_chk.isChecked():
            if cfg.fa_timeout_len[1] > 0:
                f_lo, f_hi = sorted(cfg.fa_timeout_len)
                if math.isclose(f_lo, f_hi, abs_tol=1e-6):
                    self.iti_plot.addItem(
                        pg.InfiniteLine(
                            pos=f_lo,
                            angle=90,
                            pen=pg.mkPen("#ef476f", width=1.6, style=Qt.DashLine),
                        )
                    )
                else:
                    self.iti_plot.addItem(
                        pg.LinearRegionItem(
                            values=[f_lo, f_hi],
                            movable=False,
                            brush=pg.mkBrush(239, 71, 111, 35),
                            pen=pg.mkPen("#ef476f", width=1.2, style=Qt.DashLine),
                        )
                    )
                self.iti_plot.plot(
                    [],
                    [],
                    pen=pg.mkPen("#ef476f", width=2.0, style=Qt.DashLine),
                    name=f"FA Timeout [{f_lo:g}, {f_hi:g}] s",
                )
            if cfg.error_timeout_len[1] > 0:
                e_lo, e_hi = sorted(cfg.error_timeout_len)
                if math.isclose(e_lo, e_hi, abs_tol=1e-6):
                    self.iti_plot.addItem(
                        pg.InfiniteLine(
                            pos=e_lo,
                            angle=90,
                            pen=pg.mkPen("#f49234", width=1.6, style=Qt.DotLine),
                        )
                    )
                else:
                    self.iti_plot.addItem(
                        pg.LinearRegionItem(
                            values=[e_lo, e_hi],
                            movable=False,
                            brush=pg.mkBrush(244, 146, 52, 35),
                            pen=pg.mkPen("#f49234", width=1.2, style=Qt.DotLine),
                        )
                    )
                self.iti_plot.plot(
                    [],
                    [],
                    pen=pg.mkPen("#f49234", width=2.0, style=Qt.DotLine),
                    name=f"Error Timeout [{e_lo:g}, {e_hi:g}] s",
                )

        dur_min = sim.estimated_duration_s / 60.0
        self.iti_stats_lbl.setText(
            f"n={n} | Mean: {float(np.mean(itis)):.2f} s | "
            f"Range: [{lo:.2f}, {hi:.2f}] s | Est. Session: {dur_min:.1f} min"
        )

    def _render_conditions(self, cfg: ExperimentConfig, sim) -> None:
        self.cond_plot.clear()

        codes = sim.trial_codes
        n = len(codes)
        self._last_cond_codes = codes
        self._last_cond_iti = sim.iti_seconds
        self._last_cond_times_s = sim.trial_onset_times_s
        self._last_ttype_dict = sim.ttype_dict

        if n == 0:
            self._last_cond_x = np.array([], dtype=np.float64)
            self._last_cond_y = np.array([], dtype=np.float64)
            self.cond_stats_lbl.setText("Pool: 0 | Trials: 0")
            return

        x_mode = self.cond_xaxis_combo.currentIndex()
        if x_mode == 0:  # Est. Time (min)
            x_vals = sim.trial_onset_times_s / 60.0
            self.cond_plot.setLabel("bottom", "Estimated Time (min)")
        elif x_mode == 1:  # Est. Time (s)
            x_vals = sim.trial_onset_times_s
            self.cond_plot.setLabel("bottom", "Estimated Time (s)")
        else:  # Trial #
            x_vals = np.arange(1, n + 1, dtype=np.float64)
            self.cond_plot.setLabel("bottom", "Trial Number")

        # Map unique condition codes in sorted order to evenly spaced rows
        unique_codes = sorted(set(codes))
        code_to_row = {c: idx for idx, c in enumerate(unique_codes)}
        y_vals = np.array([code_to_row[c] for c in codes], dtype=np.float64)

        self._last_cond_x = x_vals
        self._last_cond_y = y_vals

        # Highlight initial n_start_gomax warm-up trials if present
        if sim.n_start_gomax_applied > 0 and n > 0:
            gm_end_idx = min(sim.n_start_gomax_applied, n) - 1
            x_start = float(x_vals[0])
            x_end = float(x_vals[gm_end_idx])
            if x_end == x_start:
                x_end = x_start + (0.1 if x_mode == 0 else 1.0)
            gm_region = pg.LinearRegionItem(
                values=[x_start, x_end],
                movable=False,
                brush=pg.mkBrush(117, 245, 167, 28),
                pen=pg.mkPen(117, 245, 167, 110, style=Qt.DashLine),
            )
            self.cond_plot.addItem(gm_region)

        # Subtle connecting line so sequence transitions are visible
        self.cond_plot.plot(
            x_vals,
            y_vals,
            pen=pg.mkPen(255, 255, 255, 45, width=1.0),
        )

        # Color-coded scatter points per condition ID
        opto_palette = ["#75f5f3", "#38b6ff", "#9d7bff", "#f49234", "#5af434", "#ff7597"]
        brushes = [pg.mkBrush(_condition_color(c, opto_palette)) for c in codes]
        scatter = pg.ScatterPlotItem(
            x=x_vals,
            y=y_vals,
            size=7 if n <= 400 else 5,
            brush=brushes,
            pen=pg.mkPen(None),
        )
        self.cond_plot.addItem(scatter)

        ticks = [
            (row, f"{code}: {sim.ttype_dict.get(code, str(code))}")
            for code, row in code_to_row.items()
        ]
        self.cond_plot.getAxis("left").setTicks([ticks])
        self.cond_plot.setYRange(-0.6, len(unique_codes) - 0.4, padding=0)
        self.cond_plot.enableAutoRange(axis="x")

        self.cond_stats_lbl.setText(
            f"Pool: {sim.pool_size} | Shown: {n} | Conds: {len(unique_codes)} | "
            f"Max Streak: {sim.max_repeat_streak}"
        )

    def _on_cond_mouse_moved(self, pos) -> None:
        if len(self._last_cond_x) == 0:
            return
        vb = self.cond_plot.plotItem.vb
        if not self.cond_plot.sceneBoundingRect().contains(pos):
            return
        mouse_pt = vb.mapSceneToView(pos)
        mx = mouse_pt.x()
        idx = int(np.argmin(np.abs(self._last_cond_x - mx)))
        code = self._last_cond_codes[idx]
        desc = self._last_ttype_dict.get(code, str(code))
        t_s = self._last_cond_times_s[idx]
        iti_s = self._last_cond_iti[idx]
        self.cond_hover_lbl.setText(
            f"Trial {idx + 1} | t ≈ {t_s / 60.0:.2f} min ({t_s:.1f} s) | "
            f"Condition ID {code} ({desc}) | ITI: {iti_s:.2f} s"
        )

    # ------------------------------------------------------------------
    # JSON Import / Export & Apply Actions
    # ------------------------------------------------------------------
    def _save_json(self) -> None:
        cfg, errs = self.build_config()
        if errs:
            QMessageBox.warning(
                self, "Invalid Input", "Fix input errors before saving:\n" + "\n".join(errs)
            )
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Experiment Config",
            str(Path.home() / "oh_behave_config.json"),
            "JSON Config (*.json);;TOML Config (*.toml);;All Files (*)",
        )
        if not path:
            return
        save_path = Path(path)
        if not save_path.suffix:
            save_path = save_path.with_suffix(".toml" if "TOML" in selected_filter else ".json")
        try:
            if save_path.suffix.lower() == ".toml":
                save_config_file(cfg, save_path)
            else:
                with open(save_path, "w", encoding="utf-8") as fh:
                    json.dump(config_to_dict(cfg), fh, indent=2)
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))
            return
        self.current_config_path = save_path
        self._baseline_snapshot = config_to_dict(cfg)
        self._refresh_source_label(cfg)

    def _load_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Experiment Config",
            str(Path.home()),
            "Config Files (*.json *.toml);;JSON Files (*.json);;TOML Files (*.toml);;All Files (*)",
        )
        if not path:
            return
        cfg_path = Path(path)
        try:
            if cfg_path.suffix.lower() == ".toml":
                cfg = load_config_file(cfg_path)
            else:
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                cfg = config_from_dict(raw)
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", f"Could not load config file:\n{exc}")
            return
        self.current_config_path = cfg_path
        self._baseline_snapshot = config_to_dict(cfg)
        self.load_from_config(cfg)

    def _reset_defaults(self) -> None:
        default_cfg = ExperimentConfig()
        self.current_config_path = None
        self._baseline_snapshot = config_to_dict(default_cfg)
        self.load_from_config(default_cfg)

    def _validate_before_apply(self) -> ExperimentConfig | None:
        cfg, errs = self.build_config()
        if errs:
            QMessageBox.warning(
                self, "Invalid Parameters", "Please fix the following errors:\n" + "\n".join(errs)
            )
            return None
        if len(cfg.sig_amps) == 0:
            QMessageBox.warning(
                self, "Invalid Parameters", "At least one stimulus amplitude (sig_amps) is required."
            )
            return None
        if cfg.dac_volt_range[0] >= cfg.dac_volt_range[1]:
            QMessageBox.warning(
                self, "Invalid Parameters", "DAC volt range min must be less than max."
            )
            return None
        if cfg.dac_bit_range[0] >= cfg.dac_bit_range[1]:
            QMessageBox.warning(
                self, "Invalid Parameters", "DAC bit range min must be less than max."
            )
            return None
        if cfg.iti_len[0] > cfg.iti_len[1]:
            QMessageBox.warning(
                self, "Invalid Parameters", "ITI min cannot exceed ITI max."
            )
            return None
        if cfg.cam_lores_res[0] > cfg.cam_res[0] or cfg.cam_lores_res[1] > cfg.cam_res[1]:
            QMessageBox.warning(
                self,
                "Invalid Parameters",
                "Camera preview resolution (cam_lores_res) cannot exceed recording resolution (cam_res).",
            )
            return None
        return cfg

    def _on_apply(self) -> bool:
        cfg = self._validate_before_apply()
        if cfg is None:
            return False
        self.config_applied.emit(cfg)
        return True

    def _on_apply_and_close(self) -> None:
        if self._on_apply():
            self.close()


def main() -> None:
    app = QApplication(sys.argv)
    win = ConfigWindow(ExperimentConfig(), standalone=True)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
