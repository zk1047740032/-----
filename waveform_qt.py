"""Windows desktop frontend for square-wave evaluation and adjustment."""

from concurrent.futures import CancelledError
from contextlib import suppress
from datetime import datetime
from ipaddress import ip_address
from itertools import count
import json
from math import ceil, isfinite
from pathlib import Path
import socket
import sys
from threading import Event, Lock
from time import monotonic

import pyqtgraph as pg
from PySide6.QtCore import QEvent, QIODevice, QObject, QPointF, QRectF, QSaveFile, QStandardPaths, QThread, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QIcon, QIntValidator, QPainter, QPen,
                          QPolygonF, QTextCharFormat, QTextCursor)
from PySide6 import QtWidgets as W
from serial.tools.list_ports import comports

from main_board_port import MainBoardPort
from pulse_board_port import SHAPE_INDEX_D, SHAPE_REGISTER_MAX, PulseBoardPort
from scope_capture import SCOPE_CHANNEL, SCOPE_PORT, SCOPE_TIMEOUT_S, ScopeConnection
from single_adjustment import SingleAdjustmentOutcome, SingleAdjustmentSettings, run_single_adjustment
from waveform_core.hold_comparison import validate_phase_window
from waveform_core.reference_alignment import (ALIGNMENT_TOLERANCE_EPS, AXIS_LABELS,
                                               DEFAULT_ALIGNMENT_TOLERANCE_PCT, OBSERVATION_WINDOWS,
                                               validate_alignment_tolerance)
from waveform_simulation import (
    DEFAULT_FREQUENCY,
    DEFAULT_RAW_LIMIT,
    DEFAULT_WIDTH,
    FileEvaluationSettings,
    ScopeEvaluationSettings,
    SimulationSettings,
    run_evaluation,
    scan_axis,
)


ALGORITHM_CONFIG_PATH = Path(__file__).resolve().with_name("config.json")
PULSE_TIME_LABEL = "相对上升 50% 交点"
PULSE_LEGEND = "保持期 · 红区 y0–y2 · 蓝区参考"
PREVIEW_RED = "#b04a64"
PREVIEW_BLUE = "#7c9fe9"
EXAMPLE_PULSE = (
    (-10, .08), (-4, .08), (-2, .22), (0, .50), (2, .77), (4, .90), (6, .95),
    (8, .93), (10, .96), (12, .93), (16, .95), (20, .93), (24, .956),
    (28, .94), (32, .966), (36, .94), (40, .956), (44, .934), (48, .948),
    (52, .93), (56, .955), (60, .945), (64, .961), (68, .947), (72, .957),
    (76, .938), (80, .947), (84, .933), (88, .941), (92, .897), (96, .84),
    (98, .71), (100, .50), (102, .24), (104, .09), (110, .08),
)


STYLE = """
QMainWindow { background: #f4f6f9; }
QWidget { color: #2c3e50; font-size: 13px; }
QWidget#controlFields, QWidget#resultFields { background: #ffffff; }
QFrame[card="true"] {
    background: #ffffff; border: 1px solid #e3e7ec; border-radius: 12px;
}
QLabel { background: transparent; }
QLabel[role="heading"] { color: #34495e; font-size: 16px; font-weight: 700; }
QLabel[role="section"] { color: #2c3e50; font-weight: 700; }
QLabel[role="muted"] { color: #6b7280; }
QLabel[role="error"] { color: #c0392b; }
QLabel[role="value"] { color: #34495e; font-size: 14px; font-weight: 700; }
QLabel[role="value"][state="fail"] { color: #c0392b; }
QLabel[role="verdict"] {
    color: #6b7280; background: #eef0f1; border-radius: 9px; padding: 5px 10px;
    font-weight: 700;
}
QLabel[role="verdict"][state="pass"] { color: #1e8449; background: #e9f6ef; }
QLabel[role="verdict"][state="fail"] { color: #c0392b; background: #fdf2f0; }
QLabel[role="verdict"][state="review"], QLabel[role="adjustment"][state="review"] {
    color: #9b640b; background: #fef6ec;
}
QLabel[role="adjustment"] {
    color: #6b7280; background: #eef0f1; border-radius: 6px; padding: 2px 8px; font-weight: 700;
}
QLabel[role="adjustment"][state="trial"] { color: #ffffff; background: #2d6cdf; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton {
    background: #ffffff; border: 1px solid #cbd2dc; border-radius: 6px;
    padding: 4px 8px; min-height: 22px;
    selection-background-color: #2d6cdf;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPushButton:focus {
    border-color: #2d6cdf;
}
QPushButton:hover { color: #2d6cdf; border-color: #2d6cdf; }
QPushButton[primary="true"] { background: #2d6cdf; color: white; border-color: #2d6cdf; font-weight: 700; }
QPushButton[primary="true"]:hover { background: #1f5bc0; }
QPushButton#stopButton { background: #fdedec; border-color: #f5c6cb; color: #c0392b; }
QPushButton#stopButton:hover { background: #f9d7da; color: #922b21; }
QPushButton:disabled, QPushButton[primary="true"]:disabled, QPushButton#stopButton:disabled {
    background: #f7f9fb; color: #8994a2; border-color: #eceff3;
}
QProgressBar { background: #eef0f1; border: none; border-radius: 3px; }
QProgressBar::chunk { background: #2d6cdf; border-radius: 3px; }
QPlainTextEdit { background: #ffffff; border: 1px solid #e3e7ec; border-radius: 7px; padding: 5px; }
QScrollArea { background: transparent; border: none; }
QSplitter::handle { background: #f4f6f9; height: 10px; }
QDialog#redRegionDialog { background: #f1f4f8; }
QDialog#redRegionDialog QFrame[card="true"] { border-color: #d1dcea; }
QDialog#redRegionDialog QLabel[role="heading"] { color: #173450; }
QFrame#redRegionFields { background: #f4f7fb; border: 1px solid #d1dcea; border-radius: 8px; }
QFrame#redRegionPreviewRule { background: #2868d8; }
QDialog#redRegionDialog QDoubleSpinBox { border-color: #cedbe9; border-radius: 7px; }
QDialog#redRegionDialog QDoubleSpinBox:focus { border-color: #2868d8; }
QDialog#redRegionDialog QDoubleSpinBox::up-button,
QDialog#redRegionDialog QDoubleSpinBox::down-button {
    subcontrol-origin: padding; width: 17px; border: none; background: transparent;
}
QDialog#redRegionDialog QDoubleSpinBox::up-button { subcontrol-position: top right; }
QDialog#redRegionDialog QDoubleSpinBox::down-button { subcontrol-position: bottom right; }
QDialog#redRegionDialog QDoubleSpinBox::up-button:hover,
QDialog#redRegionDialog QDoubleSpinBox::down-button:hover { background: #e9f1fc; }
QDialog#redRegionDialog QDoubleSpinBox::up-arrow,
QDialog#redRegionDialog QDoubleSpinBox::down-arrow { width: 0px; height: 0px; image: none; }
"""

LOG_COLORS = {
    "info": "#2c3e50",
    "system": "#2d6cdf",
    "success": "#27ae60",
    "warning": "#9b640b",
    "error": "#e74c3c",
}


def label(text, role=None):
    widget = W.QLabel(text)
    if role:
        widget.setProperty("role", role)
    return widget


def card():
    frame = W.QFrame()
    frame.setProperty("card", True)
    return frame


class AlgorithmParameterSpinBox(W.QDoubleSpinBox):
    def __init__(self, value, *, minimum=0., maximum=999_999, suffix=""):
        super().__init__(decimals=2, minimum=minimum, maximum=maximum,
                         singleStep=0.5, value=value, suffix=suffix)
        self.lineEdit().setTextMargins(8, 0, 2, 0)
        self.setMinimumWidth(69)
        self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)

    def paintEvent(self, event):
        super().paintEvent(event)
        option = W.QStyleOptionSpinBox()
        self.initStyleOption(option)
        control = W.QStyle.ComplexControl.CC_SpinBox
        sub = W.QStyle.SubControl
        steps = W.QAbstractSpinBox.StepEnabledFlag
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        for button, direction, step in ((sub.SC_SpinBoxUp, -1, steps.StepUpEnabled),
                                        (sub.SC_SpinBoxDown, 1, steps.StepDownEnabled)):
            rect = self.style().subControlRect(control, option, button, self)
            center = rect.center()
            x, y = center.x(), center.y()
            painter.setBrush(QColor("#667487" if self.isEnabled() and option.stepEnabled & step else "#b9c3cf"))
            painter.drawPolygon(QPolygonF([
                QPointF(x - 3.5, y - direction * 2.2),
                QPointF(x + 3.5, y - direction * 2.2),
                QPointF(x, y + direction * 2.2),
            ]))
        painter.end()


class ScopeTimeAxis(pg.AxisItem):
    division_ns = None

    def set_scope_division(self, division_ns):
        self.division_ns = division_ns
        self.picture = None
        self.update()

    def tickSpacing(self, minVal, maxVal, size):
        spacing = self.division_ns
        span = maxVal - minVal
        if spacing is None or span < 2 * spacing:
            return super().tickSpacing(minVal, maxVal, size)
        metrics = QFontMetricsF(self.style["tickFont"] or W.QApplication.font())
        labels = self.tickStrings([minVal, maxVal], 1, spacing)
        label_width = max(metrics.horizontalAdvance(value) for value in labels)
        # Skip full divisions as needed to leave room for the time labels.
        label_spacing = span * (label_width + 10) / max(1, size)
        step = max(1, ceil(label_spacing / spacing))
        return [(spacing * step, 0)]


class ScopeVoltageAxis(pg.AxisItem):
    division_v = None
    grid_origin_v = 0.

    def set_scope_division(self, division_v, origin_v=0.):
        self.division_v = division_v
        self.grid_origin_v = origin_v
        self.picture = None
        self.update()

    def tickSpacing(self, minVal, maxVal, size):
        spacing = self.division_v
        if spacing is not None and 2 * spacing <= maxVal - minVal <= 16 * spacing:
            return [(spacing, self.grid_origin_v)]
        return super().tickSpacing(minVal, maxVal, size)

    def tickStrings(self, values, scale, spacing):
        if self.division_v is None:
            return super().tickStrings(values, scale, spacing)
        return [f"{0. if abs(value) < spacing * 1e-9 else value * scale:.8g}" for value in values]


class SimulationSwitch(W.QAbstractButton):
    def __init__(self):
        super().__init__()
        self.setCheckable(True)
        self.setFixedSize(56, 36)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("模拟模式")

    def paintEvent(self, _event):
        checked = self.isChecked()
        enabled = self.isEnabled()
        if enabled:
            fill, border = ("#23a653", "#168540") if checked else ("#d9dfe7", "#b5bfcb")
        else:
            fill, border = ("#b1d5bf", "#9dbfac") if checked else ("#edf0f4", "#d5dde6")
        track = QRectF(4, 6, 48, 24)
        knob_x = track.right() - 22 if checked else track.left() + 2
        knob = QRectF(knob_x, track.top() + 2, 20, 20)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.hasFocus():
            painter.setPen(QPen(QColor("#2d6cdf"), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(track.adjusted(-2.5, -2.5, 2.5, 2.5), 15, 15)
        painter.setPen(QPen(QColor(border)))
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(track, 12, 12)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 27))
        painter.drawEllipse(knob.translated(0, 1))
        painter.setPen(QPen(QColor("#d7dfe8")))
        painter.setBrush(QColor("#ffffff" if enabled else "#f6f8fa"))
        painter.drawEllipse(knob)
        painter.end()


class EvaluationThread(QThread):
    measurement_ready = Signal(object)

    def __init__(self, settings, parent):
        super().__init__(parent)
        self.settings = settings
        self.cancelled = Event()
        self.outcome = None

    def run(self):
        self.outcome = run_evaluation(self.settings, self.cancelled, self.measurement_ready.emit)


class SingleAdjustmentTask(QObject):
    progress = Signal(str)
    y_confirmed = Signal(object)
    measurement_ready = Signal(object, object)
    finished = Signal()

    def __init__(self, settings, pulse_board, main_board, screenshot_directory, parent):
        super().__init__(parent)
        self.settings = settings
        self.pulse_board = pulse_board
        self.main_board = main_board
        self.screenshot_directory = screenshot_directory
        self.cancelled = Event()
        self.outcome = None

    def run(self, scope):
        self.outcome = run_single_adjustment(
            self.settings, self.pulse_board, self.main_board, scope.capture_fresh_frame, self.cancelled,
            on_progress=self.progress.emit, on_y_confirmed=self.y_confirmed.emit,
            on_measurement=self.measurement_ready.emit,
            on_passed=lambda timing, y_values: self.save_screenshot(scope, timing, y_values),
        )
        self.finished.emit()

    def save_screenshot(self, scope, timing, y_values):
        frequency_hz, width_ns = timing
        frequency_khz = f"{frequency_hz / 1000:.3f}".rstrip("0").rstrip(".")
        directory = self.screenshot_directory / f"{width_ns}ns_{frequency_khz}kHz"
        directory.mkdir(parents=True, exist_ok=True)
        image = scope.read_screenshot()
        if self.cancelled.is_set():
            raise CancelledError
        stem = "_".join(map(str, y_values))
        for index in count(1):
            suffix = "" if index == 1 else f"_{index}"
            path = directory / f"{stem}{suffix}.png"
            try:
                output = path.open("xb")
            except FileExistsError:
                continue
            try:
                with output:
                    output.write(image)
            except OSError:
                path.unlink(missing_ok=True)
                raise
            return path

    def fail(self, message):
        self.outcome = SingleAdjustmentOutcome("failed", message, y_values=self.settings.initial_y)
        self.finished.emit()


class ScopeThread(QThread):
    identified = Signal(str)
    frame_ready = Signal()
    frame_period_s = 1 / 60

    def __init__(self, address, live, parent):
        super().__init__(parent)
        self.address = address
        self.live = live
        self.cancelled = Event()
        self.connection = None
        self.identity = ""
        self._frame_lock = Lock()
        self._latest_frame = None
        self._frame_pending = False
        self._task_lock = Lock()
        self._task_ready = False
        self._adjustment_task = None
        self.error = ""

    def run(self):
        try:
            with socket.create_connection((self.address, SCOPE_PORT), timeout=SCOPE_TIMEOUT_S) as connection:
                self.connection = connection
                if self.cancelled.is_set():
                    return
                with connection.makefile("rb") as stream:
                    scope = ScopeConnection(connection, stream)
                    self.identity = scope.identify()
                    self.identified.emit(self.identity)
                    if not self.live or self.cancelled.is_set():
                        return
                    scope.configure_waveform()
                    with self._task_lock:
                        self._task_ready = True
                    while not self.cancelled.is_set():
                        with self._task_lock:
                            task, self._adjustment_task = self._adjustment_task, None
                        if task is not None:
                            task.run(scope)
                            if not scope.stream_usable:
                                raise ConnectionError("新采集的通信中断，请重新连接示波器。")
                            continue
                        started = monotonic()
                        self._publish_frame(scope.read_frame())
                        self.cancelled.wait(max(0., self.frame_period_s - (monotonic() - started)))
        except (OSError, ValueError) as error:
            if not self.cancelled.is_set():
                self.error = str(error) or type(error).__name__
        finally:
            with self._task_lock:
                self._task_ready = False
                pending, self._adjustment_task = self._adjustment_task, None
            if pending is not None:
                pending.fail("示波器连接已结束，未能开始单次调整。")
            self.connection = None

    def submit_adjustment(self, task):
        # The live reader and the single-sequence task must share one socket owner.
        with self._task_lock:
            if not self._task_ready or self.cancelled.is_set() or self._adjustment_task is not None:
                raise ConnectionError("示波器尚未就绪，请确认实时连接。")
            self._adjustment_task = task

    def _publish_frame(self, frame):
        with self._frame_lock:
            self._latest_frame = frame
            if self._frame_pending:
                return
            self._frame_pending = True
        self.frame_ready.emit()

    def take_latest_frame(self):
        with self._frame_lock:
            self._frame_pending = False
            return self._latest_frame

    def stop(self):
        self.cancelled.set()
        connection = self.connection
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class BoardPortThread(QThread):
    def __init__(self, port, driver, parent, *, verify=False):
        super().__init__(parent)
        self.port = port
        self.driver = driver
        self.verify = verify
        self.connection = None
        self.error = ""

    def run(self):
        connection = None
        try:
            connection = self.driver(self.port)
            if self.verify:
                connection.read_state()
        except (OSError, ValueError) as error:
            self.error = str(error)
            if connection is not None:
                with suppress(OSError):
                    connection.close()
        else:
            self.connection = connection


class BoardShapeThread(QThread):
    def __init__(self, connection, main_board, values, parent):
        super().__init__(parent)
        self.connection = connection
        self.main_board = main_board
        self.values = values
        self.state = None
        self.error = None

    def run(self):
        try:
            state = self.main_board.read_state()
            if not state.drivers_match(0) or state.total_current_centiamp != 0:
                raise OSError(f"设置 y 前须确认主控板关使能且三路电流均为 0 A。0x44 回读 {state.describe()}。")
            self.state = self.connection.set_shape(*self.values)
        except (OSError, ValueError) as error:
            self.error = error


class WaveformWindow(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("方波自动化")
        self.worker = None
        self.scope_thread = None
        self.board_thread = None
        self.board_connection = None
        self.main_board_thread = None
        self.main_board_connection = None
        self.confirmed_y = None
        self.scope_frozen = False
        self.scope_evaluation_items = []
        self.scope_preview_range = None
        self.displayed_frame = None
        self.scope_curve = None
        self.scope_rendered = (None, None)
        self.closing = False
        self.waveform_directory = ""
        self.auto_y0 = True
        self.red_windows = {axis: OBSERVATION_WINDOWS[axis] for axis in AXIS_LABELS}
        self.red_tolerances_pct = dict.fromkeys(AXIS_LABELS, DEFAULT_ALIGNMENT_TOLERANCE_PCT)
        self.raw_limit_pct = DEFAULT_RAW_LIMIT
        self.setStyleSheet(STYLE)
        self.setMinimumSize(820, 520)

        central = W.QWidget()
        self.setCentralWidget(central)
        root = W.QVBoxLayout(central)
        root.setContentsMargins(18, 12, 18, 14)

        splitter = W.QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)
        upper = W.QWidget()
        grid = W.QHBoxLayout(upper)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)
        grid.addWidget(self.build_controls())
        grid.addWidget(self.build_waveform(), 1)
        splitter.addWidget(upper)
        splitter.addWidget(self.build_log())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([530, 197])

        screen = self.screen().availableGeometry()
        self.resize(min(1240, screen.width() - 36), min(790, screen.height() - 52))
        self.load_algorithm_config()
        self.clear_measurement()
        self.update_controls()
        self.append_log("可连接示波器、打开波形文件，或开启模拟模式。")

    def build_controls(self):
        panel = card()
        panel.setFixedWidth(348)
        layout = W.QVBoxLayout(panel)
        layout.setContentsMargins(13, 12, 13, 12)
        layout.setSpacing(8)

        header = W.QHBoxLayout()
        header.addWidget(label("控制面板", "heading"))
        header.addStretch()
        header.addWidget(label("模拟", "section"))
        self.simulation_toggle = SimulationSwitch()
        self.simulation_toggle.setToolTip("关闭模拟模式后可连接示波器，实时显示并单次评价。")
        self.simulation_toggle.toggled.connect(self.toggle_simulation)
        header.addWidget(self.simulation_toggle)
        layout.addLayout(header)

        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(scroll, 1)

        self.form = W.QWidget()
        self.form.setObjectName("controlFields")
        scroll.setWidget(self.form)
        fields = W.QVBoxLayout(self.form)
        fields.setContentsMargins(1, 2, 3, 3)
        fields.setSpacing(7)
        fields.addWidget(label("连接与地址", "section"))

        connection = W.QFormLayout()
        connection.setHorizontalSpacing(9)
        connection.setVerticalSpacing(6)
        self.scope_ip = W.QLineEdit("192.168.7.12")
        self.scope_ip.setAccessibleName("示波器 IP")
        self.scope_button = W.QPushButton("连接")
        self.scope_button.clicked.connect(self.connect_scope)
        connection.addRow("示波器 IP", self.field_with_buttons(self.scope_ip, self.scope_button))
        self.board_port, self.board_refresh_button, self.board_button = self.add_board_row(
            connection, "脉冲板", lambda: self.connect_serial_board(main=False))
        self.main_board_port, self.main_board_refresh_button, self.main_board_button = self.add_board_row(
            connection, "主控板", lambda: self.connect_serial_board(main=True))
        self.refresh_ports()
        documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        self.screenshot_directory = W.QLineEdit(str((Path(documents) if documents else Path.home()) / "示波器截图"))
        self.screenshot_directory.setAccessibleName("截图目录")
        self.screenshot_directory.setToolTip("单次调整达标后，按工况保存示波器截图的目录。")
        browse = W.QPushButton("浏览")
        browse.clicked.connect(self.choose_screenshot_directory)
        connection.addRow("截图目录", self.field_with_buttons(self.screenshot_directory, browse))
        fields.addLayout(connection)

        algorithm_header = W.QHBoxLayout()
        algorithm_header.addWidget(label("算法参数", "section"))
        algorithm_header.addStretch()
        self.red_region_button = W.QPushButton("算法参数...")
        self.red_region_button.clicked.connect(self.edit_red_parameters)
        algorithm_header.addWidget(self.red_region_button)
        fields.addLayout(algorithm_header)

        fields.addWidget(label("测试参数", "section"))
        test_grid = W.QGridLayout()
        test_grid.setHorizontalSpacing(8)
        test_grid.setVerticalSpacing(5)
        test_grid.setColumnStretch(1, 1)
        test_grid.setColumnStretch(2, 1)
        test_grid.addWidget(label("脉宽 (ns)", "muted"), 0, 1)
        test_grid.addWidget(label("重频 (kHz)", "muted"), 0, 2)
        self.frequencies, self.widths = [], []
        for row, name in enumerate(("起始", "终止", "步进"), 1):
            test_grid.addWidget(label(name), row, 0)
            for column, (axis, defaults, widgets) in enumerate((
                ("脉宽", DEFAULT_WIDTH, self.widths), ("重频", DEFAULT_FREQUENCY, self.frequencies)
            ), 1):
                spin = W.QSpinBox(minimum=1, maximum=999_999, value=defaults[row - 1])
                spin.setAccessibleName(f"{name}{axis}")
                test_grid.addWidget(spin, row, column)
                widgets.append(spin)
        fields.addLayout(test_grid)
        fields.addStretch()

        actions = W.QHBoxLayout()
        actions.setSpacing(7)
        self.start_button = W.QPushButton("开始")
        self.start_button.setProperty("primary", True)
        self.start_button.clicked.connect(lambda: self.start_run(single=False))
        self.stop_button = W.QPushButton("停止")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.clicked.connect(self.stop_run)
        self.single_button = W.QPushButton("单次评价")
        self.single_button.clicked.connect(self.single_evaluation)
        for button in (self.start_button, self.stop_button, self.single_button):
            actions.addWidget(button, 1)
        layout.addLayout(actions)

        secondary_actions = W.QHBoxLayout()
        secondary_actions.setSpacing(7)
        self.single_adjust_button = W.QPushButton("单次调整")
        self.single_adjust_button.clicked.connect(self.start_single_adjustment)
        self.open_button = W.QPushButton("打开波形文件…")
        self.open_button.clicked.connect(self.open_waveform)
        secondary_actions.addWidget(self.single_adjust_button, 1)
        secondary_actions.addWidget(self.open_button, 1)
        layout.addLayout(secondary_actions)
        return panel

    def add_board_row(self, form, name, connect):
        port = W.QComboBox()
        port.setAccessibleName(f"{name}口")
        port.setMinimumWidth(0)
        port.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
        port.addItem("未选择", "")
        refresh = W.QPushButton("刷新")
        refresh.setAccessibleName(f"刷新{name}串口列表")
        refresh.clicked.connect(self.refresh_ports)
        button = W.QPushButton("连接")
        button.clicked.connect(connect)
        form.addRow(f"{name}口", self.field_with_buttons(port, refresh, button))
        return port, refresh, button

    @staticmethod
    def field_with_buttons(field, *buttons):
        widget = W.QWidget()
        row = W.QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        row.addWidget(field, 1)
        for button in buttons:
            row.addWidget(button)
        return widget

    def load_algorithm_config(self):
        try:
            config = json.loads(ALGORITHM_CONFIG_PATH.read_text(encoding="utf-8-sig"))
            windows = {axis: validate_phase_window(config["red_windows"][axis]) for axis in AXIS_LABELS}
            auto_y0 = config.get("auto_y0", True)
            if not isinstance(auto_y0, bool):
                raise ValueError("y0 自动选区须为布尔值。")
            tolerances = validate_alignment_tolerance(config["alignment_tolerance_pct"])
            if not isinstance(tolerances, dict):
                raise ValueError("红蓝允许偏差须按 y0、y1、y2 设置。")
            raw_limit = float(config["raw_limit_pct"])
            if not isfinite(raw_limit) or raw_limit <= 0:
                raise ValueError("不平度上限须为大于 0 的有限百分比。")
        except FileNotFoundError:
            return
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            self.append_log(f"读取 config.json 失败，使用默认算法参数。{error}", level="warning")
            return

        self.red_windows, self.red_tolerances_pct = windows, tolerances
        self.auto_y0 = auto_y0
        self.raw_limit_pct = raw_limit

    def edit_red_parameters(self):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("红区参数")
        dialog.setObjectName("redRegionDialog")
        layout = W.QVBoxLayout(dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        panels = W.QHBoxLayout()
        panels.setSpacing(10)
        layout.addLayout(panels, 1)

        editor = card()
        editor_layout = W.QVBoxLayout(editor)
        editor_layout.setContentsMargins(12, 11, 12, 11)
        editor_layout.setSpacing(9)
        editor_layout.addWidget(label("算法参数", "heading"))
        table = W.QFrame()
        table.setObjectName("redRegionFields")
        table_layout = W.QVBoxLayout(table)
        table_layout.setContentsMargins(9, 9, 9, 9)
        table_layout.setSpacing(8)
        table_layout.addWidget(label("红区参数", "section"))
        editor_layout.addWidget(table)
        auto_y0 = W.QCheckBox("自动定位 y0 左肩")
        auto_y0.setChecked(self.auto_y0)
        table_layout.addWidget(auto_y0)
        editor_layout.addWidget(label("手动端点按半高宽填写，自动 y0 红框随评价更新。", "muted"))

        raw_limit = AlgorithmParameterSpinBox(self.raw_limit_pct, minimum=0.01, suffix=" %")
        raw_limit.setAccessibleName("原始不平度上限")
        raw_limit.setFixedWidth(118)
        raw_limit.setSizePolicy(W.QSizePolicy.Policy.Fixed, W.QSizePolicy.Policy.Fixed)
        raw_row = W.QHBoxLayout()
        raw_row.addWidget(label("原始不平度上限 <"))
        raw_row.addStretch()
        raw_row.addWidget(raw_limit)
        editor_layout.addLayout(raw_row)
        panels.addWidget(editor, 1)

        grid = W.QGridLayout()
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(7)
        headers = ("左端点", "右端点", "允许偏差")
        grid.addWidget(label("红区", "muted"), 0, 0)
        for column, title in enumerate(headers, 1):
            unit = "（±%）" if column == 3 else "（%）"
            grid.addWidget(label(f"{title}\n{unit}", "muted"), 0, column)
            grid.setColumnStretch(column, 1)

        inputs = {}
        for row, (axis, name) in enumerate(AXIS_LABELS.items(), 1):
            left, right = self.red_windows[axis]
            spins = (AlgorithmParameterSpinBox(left * 100, maximum=100),
                     AlgorithmParameterSpinBox(right * 100, maximum=100),
                     AlgorithmParameterSpinBox(self.red_tolerances_pct[axis]))
            axis_labels = W.QVBoxLayout()
            axis_labels.setSpacing(0)
            axis_labels.addWidget(label(axis, "section"))
            axis_labels.addWidget(label(name, "muted"))
            grid.addLayout(axis_labels, row, 0)
            for column, (spin, title) in enumerate(zip(spins, headers, strict=True), 1):
                spin.setAccessibleName(f"{axis} {title}")
                grid.addWidget(spin, row, column)
            inputs[axis] = spins
        table_layout.addLayout(grid)
        error = label("", "error")
        error.hide()
        editor_layout.addWidget(error)
        editor_layout.addStretch()

        preview, regions = self.build_red_region_preview()
        panels.addWidget(preview, 1)

        def update_preview():
            for axis, (left, right, _) in inputs.items():
                automatic = axis == "y0" and auto_y0.isChecked()
                left.setEnabled(not automatic)
                right.setEnabled(not automatic)
                interval = None
                if automatic:
                    if self.evaluated_y0_ns is not None:
                        scale = 100 / self.evaluated_pulse["width50_ns"]
                        interval = tuple(value * scale for value in self.evaluated_y0_ns)
                elif left.value() < right.value():
                    interval = left.value(), right.value()
                regions[axis].setVisible(interval is not None)
                if interval is not None:
                    regions[axis].setRegion(interval)

        for left, right, _ in inputs.values():
            left.valueChanged.connect(update_preview)
            right.valueChanged.connect(update_preview)
        auto_y0.toggled.connect(update_preview)
        update_preview()

        def apply():
            windows, tolerances = {}, {}
            automatic = auto_y0.isChecked()
            for axis, (left, right, tolerance) in inputs.items():
                tolerances[axis] = tolerance.value()
                if axis == "y0" and automatic:
                    windows[axis] = self.red_windows[axis]
                    continue
                if left.value() >= right.value():
                    error.setText(f"{axis} 左端点须小于右端点。")
                    error.show()
                    left.setFocus()
                    return
                windows[axis] = (left.value() / 100, right.value() / 100)
            raw_limit_pct = raw_limit.value()
            parameters = dict(red_windows=windows, alignment_tolerance_pct=tolerances,
                              raw_limit_pct=raw_limit_pct, auto_y0=automatic)
            content = (json.dumps(parameters, indent=2, allow_nan=False) + "\n").encode("utf-8")
            config = QSaveFile(str(ALGORITHM_CONFIG_PATH))
            if (not config.open(QIODevice.OpenModeFlag.WriteOnly)
                    or config.write(content) != len(content) or not config.commit()):
                error.setText("保存 config.json 失败。请检查文件和目录的写入权限。")
                error.show()
                self.append_log(f"保存算法参数失败。{config.errorString()}", level="warning")
                return
            self.red_windows, self.red_tolerances_pct = windows, tolerances
            self.auto_y0 = automatic
            self.raw_limit_pct = raw_limit_pct
            dialog.accept()

        standard = W.QDialogButtonBox.StandardButton
        buttons = W.QDialogButtonBox(standard.Ok | standard.Cancel)
        ok = buttons.button(standard.Ok)
        ok.setText("确定")
        ok.setProperty("primary", True)
        buttons.button(standard.Cancel).setText("取消")
        buttons.accepted.connect(apply)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(724, 418)
        dialog.exec()
        dialog.deleteLater()

    def build_red_region_preview(self):
        panel = card()
        layout = W.QVBoxLayout(panel)
        layout.setContentsMargins(12, 11, 12, 11)
        layout.setSpacing(8)
        title = W.QHBoxLayout()
        title.addWidget(label("波形预览", "heading"))
        title.addStretch()
        pulse = self.evaluated_pulse
        title.addWidget(label("示例波形" if pulse is None else "代表脉冲", "muted"))
        layout.addLayout(title)
        rule = W.QFrame()
        rule.setObjectName("redRegionPreviewRule")
        rule.setFixedHeight(3)
        layout.addWidget(rule)

        plot = pg.PlotWidget(background="#ffffff")
        plot.setMinimumSize(270, 225)
        plot.setMouseEnabled(x=False, y=False)
        plot.setMenuEnabled(False)
        plot.hideButtons()
        plot.showGrid(x=True, y=True, alpha=.23)
        plot.getViewBox().setBorder(pg.mkPen("#d0dceb"))
        for name in ("bottom", "left"):
            axis = plot.getAxis(name)
            axis.setPen("#a2b3c9")
            axis.setTextPen("#49617e")
            axis.setStyle(tickLength=0)
            axis.enableAutoSIPrefix(False)
        plot.getAxis("left").setStyle(showValues=False, maxTickLevel=0)
        plot.getAxis("left").setWidth(1)
        plot.getAxis("bottom").setTicks([[(part, f"{part}%") for part in range(0, 101, 25)]])
        plot.setXRange(-9, 109, padding=0)
        if pulse is None:
            phase, voltage = zip(*EXAMPLE_PULSE)
        else:
            phase = pulse["time_ns"] * (100 / pulse["width50_ns"])
            visible = (phase >= -12) & (phase <= 112)
            phase, voltage = phase[visible], pulse["voltage_v"][visible]
        plot.plot(phase, voltage, pen=pg.mkPen("#2868d8", width=2),
                  antialias=True, autoDownsample=True, downsampleMethod="peak")
        layout.addWidget(plot, 1)

        regions = {}
        for axis, interval in (self.red_windows | {"reference": OBSERVATION_WINDOWS["reference"]}).items():
            edge = QColor(PREVIEW_BLUE if axis == "reference" else PREVIEW_RED)
            fill = QColor(edge)
            fill.setAlpha(60 if axis == "reference" else 39)
            region = pg.LinearRegionItem(tuple(phase * 100 for phase in interval), movable=False,
                                         brush=fill, pen=pg.mkPen(edge))
            region.setZValue(-1)
            plot.addItem(region, ignoreBounds=True)
            regions[axis] = region
        layout.addWidget(label(f'<span style="color:{PREVIEW_RED}">■</span> 红区 y0–y2'
                               f'&nbsp;&nbsp;&nbsp; <span style="color:{PREVIEW_BLUE}">■</span> 蓝区参考', "muted"))
        return panel, regions

    def build_waveform(self):
        panel = card()
        layout = W.QVBoxLayout(panel)
        layout.setContentsMargins(13, 12, 13, 10)
        layout.setSpacing(7)
        header = W.QHBoxLayout()
        header.addWidget(label("实时波形", "heading"))
        self.condition = label("", "muted")
        header.addWidget(self.condition)
        header.addStretch()
        self.progress_label = label("空闲", "muted")
        header.addWidget(self.progress_label)
        layout.addLayout(header)

        self.progress = W.QProgressBar(textVisible=False, maximum=1)
        self.progress.setFixedHeight(5)
        self.progress.setAccessibleName("工况扫描进度")
        layout.addWidget(self.progress)

        content = W.QHBoxLayout()
        content.setSpacing(12)
        frame = W.QVBoxLayout()
        frame.setSpacing(4)
        self.time_axis = ScopeTimeAxis("bottom")
        self.voltage_axis = ScopeVoltageAxis("left")
        self.plot = pg.PlotWidget(background="#ffffff",
                                  axisItems={"bottom": self.time_axis, "left": self.voltage_axis})
        self.plot.setMinimumSize(0, 140)
        self.plot.setLabel("left", "电压", units="V", color="#6b7280")
        view = self.plot.getViewBox()
        view.sigRangeChangedManually.connect(self.pause_scope_follow)
        view.sigXRangeChanged.connect(self.render_scope_curve)
        self.plot.showGrid(x=True, y=True, alpha=0.22)
        self.plot.hideButtons()
        for axis in ("bottom", "left"):
            item = self.plot.getAxis(axis)
            item.setPen("#aab3bd")
            item.setTextPen("#6b7280")
            item.enableAutoSIPrefix(False)
        frame.addWidget(self.plot, 1)
        legend_row = W.QHBoxLayout()
        self.window_legend = label(PULSE_LEGEND, "muted")
        self.window_legend.setWordWrap(True)
        legend_row.addWidget(self.window_legend, 1)
        self.zoom_button = W.QPushButton("重置缩放")
        self.zoom_button.clicked.connect(self.reset_zoom)
        legend_row.addWidget(self.zoom_button)
        frame.addLayout(legend_row)
        content.addLayout(frame, 1)

        metrics = W.QVBoxLayout()
        metrics.setContentsMargins(0, 3, 0, 2)
        metrics.setSpacing(5)
        metrics.setSizeConstraint(W.QLayout.SizeConstraint.SetMinimumSize)
        self.pulse_caption = label("", "muted")
        self.pulse_caption.setWordWrap(True)
        self.verdict = label("待采集", "verdict")
        metrics.addWidget(label("整次采集评价", "section"))
        metrics.addWidget(self.verdict, alignment=Qt.AlignmentFlag.AlignLeft)
        metrics.addSpacing(5)

        values = W.QGridLayout()
        values.setHorizontalSpacing(9)
        values.setVerticalSpacing(3)
        values.setColumnStretch(0, 1)
        values.setColumnMinimumWidth(1, 54)
        values.setColumnMinimumWidth(2, 51)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for column, title in enumerate(("红蓝偏差", "最差偏差", "允许值")):
            heading = label(title, "muted")
            if column:
                heading.setAlignment(right)
            values.addWidget(heading, 0, column)
        self.axis_readouts = {}
        for row, axis in enumerate(AXIS_LABELS, 1):
            values.addWidget(label(axis), row, 0)
            score = label("—", "value")
            score.setAccessibleName(f"{axis} 最差红蓝偏差")
            score.setAlignment(right)
            limit = label("—", "muted")
            limit.setAccessibleName(f"{axis} 允许偏差")
            limit.setAlignment(right)
            values.addWidget(score, row, 1)
            values.addWidget(limit, row, 2)
            self.axis_readouts[axis] = (score, limit)
        values.setRowMinimumHeight(4, 3)
        values.addWidget(label("原始不平度", "muted"), 5, 0)
        self.raw_value = label("—", "value")
        self.raw_value.setAlignment(right)
        self.raw_threshold = label("—", "muted")
        self.raw_threshold.setAlignment(right)
        values.addWidget(self.raw_value, 5, 1)
        values.addWidget(self.raw_threshold, 5, 2)
        metrics.addLayout(values)

        metrics.addSpacing(4)
        metrics.addWidget(label("本步 y 调整建议", "section"))
        adjustments = W.QGridLayout()
        adjustments.setHorizontalSpacing(8)
        adjustments.setVerticalSpacing(4)
        self.axis_advice = {}
        for row, (axis, area) in enumerate(AXIS_LABELS.items()):
            adjustments.addWidget(label(f"{axis} · {area}"), row, 0)
            value = label("—", "adjustment")
            value.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.axis_advice[axis] = value
            adjustments.addWidget(value, row, 1)
        metrics.addLayout(adjustments)
        metrics.addWidget(self.pulse_caption)
        self.reason = label("", "muted")
        self.reason.setWordWrap(True)
        metrics.addWidget(self.reason)

        y_fields = W.QGridLayout()
        y_fields.setHorizontalSpacing(6)
        y_fields.setVerticalSpacing(0)
        self.y_inputs = []
        for column, (axis, default) in enumerate((("y0", 1200), ("y1", 1700), ("y2", 2400))):
            field = W.QLineEdit(str(default))
            field.setValidator(QIntValidator(0, SHAPE_REGISTER_MAX, field))
            field.setAccessibleName(axis)
            field.textChanged.connect(self.invalidate_y_setup)
            self.y_inputs.append(field)
            axis_label = label(axis, "muted")
            axis_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            axis_label.setBuddy(field)
            y_fields.addWidget(axis_label, 0, column)
            y_fields.addWidget(field, 1, column)
            y_fields.setColumnStretch(column, 1)
        metrics.addLayout(y_fields)
        self.set_y_button = W.QPushButton("设置")
        self.set_y_button.setAccessibleName("设置 y 值")
        self.set_y_button.clicked.connect(self.set_board_shape)
        metrics.addWidget(self.set_y_button)
        self.y_setup_hint = label("请先在右侧设置 y 值。", "muted")
        self.y_setup_hint.setWordWrap(True)
        self.y_setup_hint.hide()
        metrics.addWidget(self.y_setup_hint)
        metrics.addStretch()
        results = W.QWidget()
        results.setObjectName("resultFields")
        results.setLayout(metrics)
        self.results_scroll = W.QScrollArea()
        self.results_scroll.setFixedWidth(208)
        self.results_scroll.setWidgetResizable(True)
        self.results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results_scroll.setWidget(results)
        content.addWidget(self.results_scroll)
        layout.addLayout(content, 1)
        return panel

    def build_log(self):
        panel = card()
        layout = W.QVBoxLayout(panel)
        layout.setContentsMargins(13, 9, 13, 10)
        layout.setSpacing(5)
        layout.addWidget(label("运行日志", "heading"))
        self.log_view = W.QPlainTextEdit(readOnly=True, maximumBlockCount=1500)
        self.log_view.setMinimumHeight(46)
        layout.addWidget(self.log_view)
        return panel

    def append_log(self, message, *, level="info"):
        document = self.log_view.document()
        scrollbar = self.log_view.verticalScrollBar()
        following = scrollbar.value() == scrollbar.maximum()
        cursor = QTextCursor(document)
        cursor.movePosition(QTextCursor.MoveOperation.End)
        format_ = QTextCharFormat()
        format_.setForeground(QColor(LOG_COLORS[level]))
        cursor.beginEditBlock()
        if not document.isEmpty():
            cursor.insertBlock()
        cursor.insertText(f"{datetime.now():%H:%M:%S}  {message}", format_)
        cursor.endEditBlock()
        if following:
            scrollbar.setValue(scrollbar.maximum())

    def connect_scope(self):
        if self.scope_thread is not None:
            if self.scope_thread.live:
                self.disconnect_scope()
            return
        try:
            address = str(ip_address(self.scope_ip.text().strip()))
        except ValueError:
            self.append_log("请输入有效的示波器 IP 地址。", level="warning")
            self.scope_ip.setFocus()
            return

        scope = ScopeThread(address, live=not self.simulation_toggle.isChecked(), parent=self)
        self.scope_thread = scope
        if scope.live:
            self.scope_frozen = False
            self.clear_measurement()
            self.condition.setText(SCOPE_CHANNEL)
            self.condition.setToolTip(address)
            self.progress_label.setText("正在连接示波器…")
            scope.frame_ready.connect(self.refresh_scope_frame, Qt.ConnectionType.QueuedConnection)
        self.append_log(f"正在连接示波器 {address}（TCP {SCOPE_PORT}）。", level="system")
        scope.identified.connect(self.show_scope_identity)
        scope.finished.connect(self.finish_scope_connection)
        self.update_controls()
        scope.start()

    def show_scope_identity(self, identity):
        scope = self.scope_thread
        if scope.cancelled.is_set():
            return
        self.append_log(f"示波器 {scope.address} 通信正常。{identity}", level="success")
        if scope.live and self.displayed_frame is None:
            self.progress_label.setText(f"等待 {SCOPE_CHANNEL} 波形…")

    def disconnect_scope(self):
        scope = self.scope_thread
        scope.stop()
        if scope.live:
            self.scope_frozen = False
            self.clear_measurement()
            self.progress_label.setText("已断开示波器")
            self.append_log(f"已断开示波器 {scope.address}。", level="system")
        self.update_controls()

    def finish_scope_connection(self):
        scope = self.scope_thread
        self.scope_thread = None
        scope.deleteLater()
        if scope.error and not scope.cancelled.is_set():
            self.append_log(f"示波器 {scope.address} 连接或读取失败。{scope.error}", level="error")
            if scope.live and not self.scope_frozen:
                self.clear_measurement()
                self.progress_label.setText("示波器读取中断" if scope.identity else "连接失败")
        self.update_controls()
        if self.closing:
            self.close()

    def refresh_scope_frame(self):
        scope = self.scope_thread
        if self.scope_frozen or scope is None or scope.cancelled.is_set():
            return
        frame = scope.take_latest_frame()
        if frame is None or frame is self.displayed_frame:
            return
        previous = self.displayed_frame
        first_frame = previous is None
        if first_frame:
            self.plot.setLabel("bottom", "相对触发时刻", units="ns", color="#6b7280")
        if self.scope_curve is None:
            self.scope_curve = self.plot.plot(pen=pg.mkPen("#2563eb", width=2), clipToView=True,
                                              autoDownsample=True, downsampleMethod="peak")
            self.zoom_button.setEnabled(True)
        scale_s, scale_v = frame.horizontal_scale_s, frame.vertical_scale_v
        if first_frame or (scale_s, scale_v) != (previous.horizontal_scale_s, previous.vertical_scale_v):
            scales = []
            if scale_s is not None:
                self.time_axis.set_scope_division(scale_s * 1e9)
                scales.append(f"水平 {pg.siFormat(scale_s, suffix='s', precision=6)}/格")
            if scale_v is not None:
                scales.append(f"{SCOPE_CHANNEL} 垂直 {pg.siFormat(scale_v, suffix='V', precision=6)}/格")
            self.window_legend.setText(" · ".join(scales))
        follow_pulse = self.scope_follow_pulse and (first_frame or frame.pulse_view_ns != previous.pulse_view_ns)
        rendered_frame = self.scope_rendered[0]
        self.displayed_frame = frame
        if rendered_frame is None or (frame.voltage_range_v, scale_v) != (
                rendered_frame.voltage_range_v, rendered_frame.vertical_scale_v):
            self.set_scope_voltage_view(frame)
        if follow_pulse:
            self.set_scope_view(frame)
        self.render_scope_curve()
        received = frame.received_at.strftime("%H:%M:%S.%f")[:-3]
        self.condition.setText(f"{SCOPE_CHANNEL} · {received}")
        self.progress_label.setText("实时显示" if frame.pulse_view_ns else "未识别到完整脉冲")
        if first_frame:
            self.set_verdict("待评价")
            self.update_controls()

    def refresh_ports(self):
        pickers = ((self.board_port, self.board_connection), (self.main_board_port, self.main_board_connection))
        try:
            ports = sorted(comports())
        except OSError as error:
            for picker, _ in pickers:
                picker.setToolTip(f"串口列表读取失败。{error}")
            return
        for picker, connection in pickers:
            if connection is not None:
                continue
            saved = picker.currentData()
            picker.setToolTip("")
            picker.clear()
            picker.addItem("未选择", "")
            for port in ports:
                picker.addItem(port.device, port.device)
            previous = picker.findData(saved)
            if previous >= 0:
                picker.setCurrentIndex(previous)

    def connect_serial_board(self, *, main):
        if self.worker is not None or self.board_thread is not None or self.main_board_thread is not None:
            return
        if main:
            name, picker = "主控板", self.main_board_port
            connection, other = self.main_board_connection, self.board_connection
        else:
            name, picker = "脉冲板", self.board_port
            connection, other = self.board_connection, self.main_board_connection
        if connection is not None:
            self.disconnect_serial_board(main=main)
            self.update_controls()
            return
        port = picker.currentData()
        if not port:
            self.append_log(f"请先选择{name}串口。", level="warning")
            picker.setFocus()
            return
        if other is not None and port.casefold() == other.port.casefold():
            self.append_log("脉冲板和主控板需要选择不同的串口。", level="warning")
            picker.setFocus()
            return
        thread = BoardPortThread(port, MainBoardPort if main else PulseBoardPort, self, verify=main)
        if main:
            self.main_board_thread = thread
            thread.finished.connect(self.finish_main_board_connection)
        else:
            self.board_thread = thread
            thread.finished.connect(self.finish_board_connection)
        self.update_controls()
        thread.start()

    def finish_board_connection(self):
        self.finish_serial_board_connection(main=False)

    def finish_main_board_connection(self):
        self.finish_serial_board_connection(main=True)

    def finish_serial_board_connection(self, *, main):
        if main:
            name, thread = "主控板", self.main_board_thread
            self.main_board_thread = None
            self.main_board_connection = thread.connection
        else:
            name, thread = "脉冲板", self.board_thread
            self.board_thread = None
            self.board_connection = thread.connection
            self.invalidate_y_setup()
        thread.deleteLater()
        if thread.connection is None:
            self.append_log(f"{name}串口 {thread.port} 连接失败。{thread.error}", level="error")
        else:
            status = "已收到状态帧" if main else "已打开，等待设置 y 值"
            self.append_log(f"{name}串口 {thread.port} {status}。", level="success")
        self.update_controls()
        if self.closing:
            self.close()

    def invalidate_y_setup(self):
        self.confirmed_y = None

    def confirm_y_values(self, values):
        for field, value in zip(self.y_inputs, values, strict=True):
            field.setText(str(value))
        self.confirmed_y = tuple(values)
        self.y_setup_hint.hide()

    def prompt_y_setup(self):
        self.y_setup_hint.show()
        self.y_inputs[0].setFocus()
        self.results_scroll.ensureWidgetVisible(self.set_y_button)
        self.append_log("请先在右侧设置 y 值。", level="warning")

    def set_board_shape(self):
        if not self.set_y_button.isEnabled():
            return
        values = []
        for field in self.y_inputs:
            if not field.hasAcceptableInput():
                self.append_log(f"{field.accessibleName()} 须为 0–{SHAPE_REGISTER_MAX} 的整数。", level="warning")
                field.setFocus()
                return
            value, _ = field.validator().locale().toInt(field.text())
            values.append(value)
        self.invalidate_y_setup()
        thread = BoardShapeThread(self.board_connection, self.main_board_connection, values, self)
        self.board_thread = thread
        thread.finished.connect(self.finish_board_shape)
        self.update_controls()
        thread.start()

    def finish_board_shape(self):
        thread = self.board_thread
        self.board_thread = None
        thread.deleteLater()
        if thread.error is None:
            self.confirm_y_values(thread.state.y_values)
            y0, y1, y2 = self.confirmed_y
            self.append_log(f"写入前已确认主控板关使能且为 0 A。脉冲板回读一致。"
                            f"y0={y0}，y1={y1}，y2={y2}，index_d={SHAPE_INDEX_D}。", level="success")
        else:
            self.append_log(f"脉冲板 y 值设置失败。{thread.error}", level="error")
            self.y_setup_hint.show()
        self.update_controls()
        if self.closing:
            self.close()

    def disconnect_serial_board(self, *, main):
        name = "主控板" if main else "脉冲板"
        connection = self.main_board_connection if main else self.board_connection
        if connection is None:
            return
        if not main:
            self.invalidate_y_setup()
        try:
            connection.close()
        except OSError as error:
            self.append_log(f"关闭{name}串口 {connection.port} 失败。{error}", level="error")
            return
        if main:
            self.main_board_connection = None
        else:
            self.board_connection = None
        self.append_log(f"已关闭{name}串口 {connection.port}。", level="system")

    def choose_screenshot_directory(self):
        directory = W.QFileDialog.getExistingDirectory(self, "选择示波器截图目录", self.screenshot_directory.text())
        if directory:
            self.screenshot_directory.setText(str(Path(directory)))

    def update_controls(self):
        busy = self.worker is not None
        adjusting = isinstance(self.worker, SingleAdjustmentTask)
        available = not busy and not self.closing
        simulated = self.simulation_toggle.isChecked()
        scope = self.scope_thread
        preview = scope is not None and scope.live and not scope.cancelled.is_set()
        can_freeze = preview and self.displayed_frame is not None
        can_resume = self.scope_frozen and not self.closing and not adjusting
        board_ready = available and self.board_thread is None and self.main_board_thread is None
        board_connected = self.board_connection is not None
        main_board_connected = self.main_board_connection is not None
        self.form.setEnabled(not busy)
        self.simulation_toggle.setEnabled(available)
        self.scope_ip.setEnabled(scope is None)
        self.scope_button.setText("断开" if preview else "连接")
        self.scope_button.setAccessibleName("断开示波器" if preview else "连接示波器")
        action = "查询型号" if simulated else f"实时读取 {SCOPE_CHANNEL} 波形"
        self.scope_button.setToolTip("断开示波器连接。" if preview else f"通过 TCP {SCOPE_PORT} {action}。")
        self.scope_button.setEnabled(available and (scope is None or preview))
        for name, picker, refresh, button, connected in (
            ("脉冲板", self.board_port, self.board_refresh_button, self.board_button, board_connected),
            ("主控板", self.main_board_port, self.main_board_refresh_button, self.main_board_button,
             main_board_connected),
        ):
            picker.setEnabled(board_ready and not connected)
            refresh.setEnabled(board_ready and not connected)
            button.setEnabled(board_ready)
            action = "断开" if connected else "连接"
            button.setText(action)
            button.setAccessibleName(f"{action}{name}串口")
        for field in self.y_inputs:
            field.setEnabled(available and self.board_thread is None)
        self.set_y_button.setEnabled(board_ready and board_connected and main_board_connected and not simulated)
        self.set_y_button.setToolTip("关闭模拟并连接脉冲板和主控板后可设置 y 值。"
                                     if simulated or not (board_connected and main_board_connected)
                                     else f"确认主控板关使能且三路电流均为 0 A 后下发 y，"
                                          f"index_d 固定为 {SHAPE_INDEX_D}。")
        self.start_button.setEnabled(available and simulated)
        self.single_button.setText("恢复" if self.scope_frozen else "单次评价")
        self.single_button.setEnabled(can_resume or (available and (simulated or can_freeze)))
        can_adjust = board_ready and board_connected and main_board_connected and can_freeze and not simulated
        self.single_adjust_button.setEnabled(can_adjust)
        self.single_adjust_button.setToolTip("调整设备当前工况。" if can_adjust
                                             else "连接示波器、脉冲板和主控板后可调整。")
        self.open_button.setEnabled(available)
        self.stop_button.setEnabled(busy and not self.worker.cancelled.is_set())

    def toggle_simulation(self, enabled):
        if self.scope_thread is not None:
            self.disconnect_scope()
        elif self.scope_frozen:
            self.scope_frozen = False
            self.clear_measurement()
            self.progress_label.setText("空闲")
        state = "开启" if enabled else "关闭"
        self.update_controls()
        self.append_log(f"模拟模式已{state}。", level="system")

    def evaluation_thresholds(self):
        return dict(alignment_tolerance_pct=self.red_tolerances_pct.copy(), raw_limit_pct=self.raw_limit_pct)

    def run_settings(self, single):
        def axis(widgets, name):
            if single:
                start = widgets[0].value()
                return range(start, start + 1)
            return scan_axis(*(widget.value() for widget in widgets), name)

        return SimulationSettings(axis(self.frequencies, "重频"), axis(self.widths, "脉宽"),
                                  red_windows=self.red_windows.copy(), auto_y0=self.auto_y0,
                                  **self.evaluation_thresholds())

    def open_waveform(self):
        if self.worker is not None:
            return
        selected, _ = W.QFileDialog.getOpenFileName(
            self, "打开波形文件", self.waveform_directory, "波形文件 (*.csv *.npz)")
        if not selected:
            return
        source = Path(selected)
        self.waveform_directory = str(source.parent)
        if self.scope_thread is not None and self.scope_thread.live:
            self.disconnect_scope()
        self.start_evaluation(FileEvaluationSettings(source, self.evaluation_thresholds(),
                                                     red_windows=self.red_windows.copy(), auto_y0=self.auto_y0))

    def single_evaluation(self):
        if self.scope_frozen:
            self.scope_frozen = False
            if self.scope_thread is None:
                self.clear_measurement()
                self.progress_label.setText("请连接示波器")
            else:
                preview_range = self.scope_preview_range
                self.displayed_frame = None
                self.clear_evaluation()
                if preview_range is not None:
                    x_range, y_range = preview_range
                    self.plot.setRange(xRange=x_range, yRange=y_range, padding=0)
                    self.scope_curve.show()
                self.refresh_scope_frame()
            self.update_controls()
            return
        if self.simulation_toggle.isChecked():
            self.start_run(single=True)
            return
        scope = self.scope_thread
        frame = self.displayed_frame
        if self.worker is not None or frame is None or scope is None or scope.cancelled.is_set():
            return
        self.scope_frozen = True
        self.start_evaluation(ScopeEvaluationSettings(frame, self.evaluation_thresholds(),
                                                      red_windows=self.red_windows.copy(), auto_y0=self.auto_y0))

    def start_single_adjustment(self):
        if not self.single_adjust_button.isEnabled():
            return
        if self.confirmed_y is None:
            self.prompt_y_setup()
            return
        directory_text = self.screenshot_directory.text().strip()
        if not directory_text:
            self.screenshot_directory.setFocus()
            self.append_log("请填写达标截图的保存目录。", level="warning")
            return
        directory = Path(directory_text).absolute()
        if self.scope_frozen:
            self.single_evaluation()
        settings = SingleAdjustmentSettings(self.confirmed_y, self.evaluation_thresholds(),
                                            self.red_windows.copy(), self.auto_y0)
        task = SingleAdjustmentTask(settings, self.board_connection, self.main_board_connection, directory, self)
        task.progress.connect(self.show_adjustment_progress, Qt.ConnectionType.QueuedConnection)
        task.measurement_ready.connect(self.show_adjustment_measurement, Qt.ConnectionType.QueuedConnection)
        task.y_confirmed.connect(self.confirm_y_values, Qt.ConnectionType.QueuedConnection)
        task.finished.connect(self.finish_adjustment, Qt.ConnectionType.QueuedConnection)
        self.worker = task
        self.scope_frozen = True
        self.clear_evaluation()
        self.progress.setRange(0, 0)
        self.progress_label.setText("准备单次调整…")
        self.raw_threshold.setText(f"<{settings.thresholds['raw_limit_pct']:g}%")
        self.set_verdict("调整中")
        self.update_controls()
        try:
            self.scope_thread.submit_adjustment(task)
        except ConnectionError as error:
            task.fail(str(error))

    def show_adjustment_progress(self, message):
        if not self.worker.cancelled.is_set():
            self.progress_label.setText(message)
        self.append_log(message, level="system")

    def show_adjustment_measurement(self, frame, measurement):
        self.displayed_frame = frame
        self.set_scope_voltage_view(frame)
        point = f"{SCOPE_CHANNEL} · {frame.received_at:%H:%M:%S.%f}"[:-3]
        self.condition.setText(point)
        self.log_measurement(point, measurement)
        self.render_evaluation(measurement, scope_mode=True)

    def finish_adjustment(self):
        task = self.worker
        outcome = task.outcome
        self.worker = None
        task.deleteLater()
        self.progress.setRange(0, 1)
        self.progress.setValue(int(outcome.evaluated > 0))
        self.reason.setText(outcome.message)
        if outcome.status == "failed":
            self.progress_label.setText("单次调整失败")
            self.set_verdict("待复核", "review")
            level = "error"
        elif outcome.status == "stopped":
            self.progress_label.setText("单次调整已停止")
            self.set_verdict("已停止")
            level = "warning"
        elif outcome.status == "screenshot_failed":
            self.progress_label.setText("达标，截图保存失败")
            level = "warning"
        else:
            self.progress_label.setText("单次调整结束")
            level = "success" if outcome.status == "passed" else "warning"
        self.append_log(outcome.message, level=level)
        confirmed = []
        if outcome.y_values is not None:
            confirmed.append("，".join(f"y{i}={value}" for i, value in enumerate(outcome.y_values)))
        if outcome.enabled_drivers is not None:
            mask = outcome.enabled_drivers
            confirmed.append(f"使能开启（0x{mask:02X}）" if mask else "使能关闭")
        if outcome.total_current_centiamp is not None:
            confirmed.append(f"总电流 {outcome.total_current_centiamp / 100:.2f} A")
        if confirmed:
            self.append_log(f"最后确认  {' · '.join(confirmed)}。")
        self.update_controls()
        if outcome.setup_required:
            self.invalidate_y_setup()
            if not self.closing:
                self.prompt_y_setup()
        if self.closing:
            self.close()

    def start_run(self, *, single):
        if self.worker is not None or not self.simulation_toggle.isChecked():
            return
        try:
            settings = self.run_settings(single)
        except ValueError as error:
            self.append_log(f"参数有误。{error}", level="warning")
            self.progress_label.setText("请检查参数")
            return
        self.start_evaluation(settings)

    def start_evaluation(self, settings):
        scope_mode = isinstance(settings, ScopeEvaluationSettings)
        if scope_mode:
            self.clear_evaluation()
        else:
            self.scope_frozen = False
            self.clear_measurement()
        self.progress.setMaximum(settings.count)
        if scope_mode:
            self.progress_label.setText("已固定 · 评价中…")
            self.set_verdict("评价中")
            self.append_log(f"固定 {self.condition.text()} 波形并评价。", level="system")
        elif isinstance(settings, FileEvaluationSettings):
            source = settings.source_file
            name = self.condition.fontMetrics().elidedText(source.name, Qt.TextElideMode.ElideMiddle, 190)
            self.condition.setText(name)
            self.condition.setToolTip(str(source))
            self.progress_label.setText("读取文件…")
            self.set_verdict("评价中")
            self.append_log(f"打开波形文件  {source}", level="system")
        else:
            self.progress_label.setText(f"模拟 0 / {settings.count} 个工况")
            self.set_verdict("采集中")
            if settings.count == 1:
                self.append_log("开始模拟评价，共 1 个工况。", level="system")
            else:
                self.append_log(f"开始模拟扫描，共 {settings.count} 个工况。", level="system")
        self.raw_threshold.setText(f"<{settings.thresholds['raw_limit_pct']:g}%")
        worker = EvaluationThread(settings, self)
        self.worker = worker
        worker.measurement_ready.connect(self.show_measurement)
        worker.finished.connect(self.finish_run)
        self.update_controls()
        worker.start()

    def stop_run(self):
        if self.worker is None or self.worker.cancelled.is_set():
            return
        self.worker.cancelled.set()
        self.stop_button.setEnabled(False)
        if self.scope_frozen or not isinstance(self.worker.settings, ScopeEvaluationSettings):
            self.progress_label.setText("正在停止…")
        self.append_log("已请求停止，等待当前操作结束。", level="warning")

    def finish_run(self):
        worker = self.worker
        outcome = worker.outcome
        file_mode = isinstance(worker.settings, FileEvaluationSettings)
        stopped = worker.cancelled.is_set()
        self.worker = None
        worker.deleteLater()
        if isinstance(worker.settings, ScopeEvaluationSettings):
            self.finish_scope_evaluation(outcome, stopped)
            self.update_controls()
            if self.closing:
                self.close()
            return
        if stopped:
            self.clear_measurement()
        if outcome.status == "failed":
            condition = outcome.condition
            if file_mode:
                point = worker.settings.source_file.name
            else:
                point = f"{condition[0]} kHz · {condition[1]} ns" if condition else ""
            self.progress_label.setText("运行失败")
            if self.progress.value() == 0:
                if not file_mode:
                    self.condition.setText(point)
                self.set_verdict("待复核", "review")
                self.reason.setText(outcome.error)
            self.append_log(f"运行失败  {point}  {outcome.error}", level="error")
        elif stopped or outcome.status == "stopped":
            self.progress_label.setText("已停止")
            unit = "个文件" if file_mode else "个工况"
            self.append_log(f"流程已停止，已评价 {outcome.evaluated} {unit}。", level="warning")
        elif file_mode:
            self.progress_label.setText("文件评价完成")
            self.append_log("文件评价完成。")
        else:
            self.progress_label.setText(f"模拟完成  {outcome.evaluated} / {worker.settings.count}")
            self.append_log(f"流程完成，已评价 {outcome.evaluated} 个工况。")
        self.update_controls()
        if self.closing:
            self.close()

    def finish_scope_evaluation(self, outcome, stopped):
        if outcome.status == "failed":
            state = "评价失败"
            self.append_log(f"实机单次评价失败。{outcome.error}", level="error")
            if self.scope_frozen:
                self.set_verdict("待复核", "review")
                self.reason.setText(outcome.error)
        elif stopped or outcome.status == "stopped":
            state = "评价已停止"
            self.append_log("实机单次评价已停止。", level="warning")
            if self.scope_frozen:
                self.set_verdict("已停止")
        else:
            state = "评价完成"
            self.append_log("实机单次评价完成。")
        if self.scope_frozen:
            self.progress_label.setText(f"已固定 · {state}")

    def set_verdict(self, text, state=""):
        self.verdict.setText(text)
        self.verdict.setProperty("state", state)
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)

    def show_axis_readouts(self, shape=None):
        for axis, (score_label, limit_label) in self.axis_readouts.items():
            error = shape["axis_worst_errors_pct"][axis] if shape is not None else None
            limit = shape["regions"][axis]["reference_band_pct"][1] if shape is not None else None
            exceeds_limit = error is not None and abs(error) > limit + ALIGNMENT_TOLERANCE_EPS
            score_label.setText("—" if error is None else f"{error:+.2f}%")
            score_label.setProperty("state", "fail" if exceeds_limit else "")
            score_label.style().unpolish(score_label)
            score_label.style().polish(score_label)
            limit_label.setText("—" if limit is None else f"±{limit:g}%")

    def show_axis_advice(self, shape=None):
        candidate = shape.get("candidate") if shape else None
        for axis, value in self.axis_advice.items():
            state = ""
            if shape is None:
                text = "—"
            elif candidate and axis == candidate["axis"]:
                step = candidate["step"]
                direction = "增大" if step > 0 else "减小"
                text, state = f"{direction} {step:+d}", "trial"
            elif candidate:
                text = "本步保持"
            elif shape["status"] == "flat":
                text = "保持"
            else:
                text, state = "待复核", "review"
            value.setText(text)
            value.setProperty("state", state)
            value.style().unpolish(value)
            value.style().polish(value)

    def pause_scope_follow(self, axes):
        if self.scope_curve is not None and self.scope_preview_range is None and axes[0]:
            self.scope_follow_pulse = False

    def set_scope_view(self, frame):
        if frame.pulse_view_ns is None:
            self.plot.enableAutoRange(x=True)
        else:
            self.plot.setXRange(*frame.pulse_view_ns, padding=0)

    def set_scope_voltage_view(self, frame):
        if frame.voltage_range_v is None:
            self.voltage_axis.set_scope_division(None)
            self.plot.enableAutoRange(y=True)
            return
        low_v, high_v = frame.voltage_range_v
        self.voltage_axis.set_scope_division(frame.vertical_scale_v, low_v)
        self.plot.setYRange(low_v, high_v, padding=0)

    def render_scope_curve(self):
        frame = self.displayed_frame
        if frame is None or self.scope_preview_range is not None:
            return
        view = self.plot.getViewBox()
        samples = slice(None)
        if not view.autoRangeEnabled()[0]:
            left, right = view.viewRange()[0]
            first, stop = frame.time_s.searchsorted((left * 1e-9, right * 1e-9))
            # Keep samples outside the viewport for the line and peak downsampling at its edges.
            pad = max(1, ceil((stop - first) / max(1, view.width())))
            samples = slice(max(0, first - pad), min(frame.time_s.size, stop + pad))

        previous_frame, previous_samples = self.scope_rendered
        if previous_frame is frame and previous_samples == samples:
            return
        if previous_frame is not None and previous_frame.time_s is frame.time_s and previous_samples == samples:
            time_ns, _ = self.scope_curve.getOriginalDataset()
        else:
            time_ns = frame.time_s[samples] * 1e9
        self.scope_rendered = (frame, samples)
        self.scope_curve.setData(time_ns, frame.voltage_v[samples])

    def reset_zoom(self):
        frame = self.displayed_frame
        if frame is not None:
            self.set_scope_voltage_view(frame)
            if self.scope_preview_range is not None:
                x_range, _ = self.plot.getViewBox().childrenBounds()
                self.plot.setXRange(*x_range)
            else:
                self.scope_follow_pulse = True
                self.set_scope_view(frame)
                self.render_scope_curve()
            return
        self.plot.enableAutoRange()
        self.plot.autoRange()

    def clear_measurement(self):
        self.clear_evaluation()
        self.scope_curve = None
        self.displayed_frame = None
        self.scope_rendered = (None, None)
        self.plot.clear()
        self.time_axis.set_scope_division(None)
        self.voltage_axis.set_scope_division(None)
        self.plot.setLabel("bottom", PULSE_TIME_LABEL, units="ns", color="#6b7280")
        self.plot.setRange(xRange=(0, 100), yRange=(0, 1), padding=0)
        self.scope_follow_pulse = True
        self.window_legend.setText(PULSE_LEGEND)
        self.zoom_button.setEnabled(False)
        self.condition.clear()
        self.condition.setToolTip("")

    def clear_evaluation(self):
        for item in self.scope_evaluation_items:
            self.plot.removeItem(item)
        self.scope_evaluation_items.clear()
        self.scope_preview_range = None
        self.evaluated_pulse = None
        self.evaluated_y0_ns = None
        self.progress.setValue(0)
        self.set_verdict("待采集")
        self.show_axis_readouts()
        self.show_axis_advice()
        for value in (self.raw_value, self.raw_threshold):
            value.setText("—")
        for value in (self.pulse_caption, self.reason):
            value.clear()

    def show_measurement(self, measurement):
        settings = self.worker.settings
        scope_mode = isinstance(settings, ScopeEvaluationSettings)
        file_mode = measurement.source_file is not None
        if scope_mode:
            point = f"{SCOPE_CHANNEL} · {settings.frame.received_at:%H:%M:%S.%f}"[:-3]
        elif file_mode:
            point = measurement.source_file.name
        else:
            point = f"{measurement.frequency_khz} kHz · {measurement.width_ns} ns"
        self.log_measurement(point, measurement)
        if self.worker.cancelled.is_set() or (scope_mode and not self.scope_frozen):
            return
        self.progress.setValue(measurement.index)
        if not (file_mode or scope_mode):
            self.condition.setText(point)
            self.progress_label.setText(f"模拟 {measurement.index} / {settings.count} 个工况")
        self.render_evaluation(measurement, scope_mode=scope_mode)

    def log_measurement(self, point, measurement):
        alignment = measurement.report["shape"]["score_pct"]
        aligned_value = "—" if alignment is None else f"{alignment:.2f}%"
        raw_value = f"{measurement.report['flatness']['raw_max_pct']:.2f}%"
        verdict = measurement.verdict
        level = {"达标": "success", "未达标": "error", "待复核": "warning"}[verdict]
        self.append_log(f"{point}  {verdict}  红蓝偏差 {aligned_value}  不平度 {raw_value}", level=level)

    def render_evaluation(self, measurement, *, scope_mode):
        report = measurement.report
        shape, flatness = report["shape"], report["flatness"]
        verdict = measurement.verdict
        state = {"达标": "pass", "未达标": "fail", "待复核": "review"}[verdict]
        self.set_verdict(verdict, state)
        self.show_axis_readouts(shape)
        self.raw_value.setText(f"{flatness['raw_max_pct']:.2f}%")
        self.show_axis_advice(shape)
        pulse = measurement.pulse
        self.evaluated_pulse = pulse
        self.evaluated_y0_ns = report["window"].get("alignment_y0_ns")
        pulse_count = f"{len(flatness['pulses'])} 个完整脉冲"
        self.pulse_caption.setText(f"{pulse_count} · 图示第 {pulse['number']} 个")
        self.reason.setText("保持期不平度超限。" if shape["status"] == "flat" and not report["passed"]
                            else shape["reason"])
        self.draw_pulse(pulse, report["window"], scope_mode=scope_mode)

    def add_evaluation_regions(self, window, pulse_geometry):
        regions = []
        areas = [("hold", window["phase"]), *window["alignment_windows"].items()]
        for role, interval in areas:
            in_ns = role == "y0" and "alignment_y0_ns" in window
            if in_ns:
                interval = window["alignment_y0_ns"]
            if interval is None:
                continue
            if role == "hold":
                fill, edge = (45, 108, 223, 24), (45, 108, 223, 92)
            elif role == "reference":
                fill, edge = (106, 151, 237, 50), (106, 151, 237, 148)
            else:
                fill, edge = (223, 118, 128, 50), (223, 118, 128, 148)
            pen = pg.mkPen(edge)
            for rise50_ns, width_ns in pulse_geometry:
                scale = 1. if in_ns else width_ns
                region = pg.LinearRegionItem([rise50_ns + part * scale for part in interval],
                                             movable=False, brush=fill, pen=pen)
                region.setZValue(-1)
                self.plot.addItem(region, ignoreBounds=True)
                regions.append(region)
        return regions

    def draw_pulse(self, pulse, window, *, scope_mode=False):
        if scope_mode:
            if self.scope_preview_range is None:
                self.scope_preview_range = self.plot.viewRange()
            for item in self.scope_evaluation_items:
                self.plot.removeItem(item)
            self.scope_curve.hide()
            self.time_axis.set_scope_division(None)
            self.plot.setLabel("bottom", PULSE_TIME_LABEL, units="ns", color="#6b7280")
            scale_v = self.displayed_frame.vertical_scale_v
            legend = PULSE_LEGEND
            if scale_v is not None:
                legend = f"{SCOPE_CHANNEL} 垂直 {pg.siFormat(scale_v, suffix='V', precision=6)}/格 · {legend}"
            self.window_legend.setText(legend)
        else:
            self.plot.clear()
        t, voltage, width = pulse["time_ns"], pulse["voltage_v"], pulse["width50_ns"]
        visible = (t >= -0.18 * width) & (t <= 1.18 * width)
        regions = self.add_evaluation_regions(window, ((0., width),))
        curve = self.plot.plot(t[visible], voltage[visible], pen=pg.mkPen("#2563eb", width=2),
                               autoDownsample=True, downsampleMethod="peak")
        if scope_mode:
            self.scope_evaluation_items = [curve, *regions]
        self.zoom_button.setEnabled(True)
        self.reset_zoom()

    def closeEvent(self, event):
        if isinstance(self.worker, SingleAdjustmentTask):
            self.closing = True
            self.stop_run()
            self.update_controls()
            event.ignore()
            return
        if self.board_thread is None:
            self.disconnect_serial_board(main=False)
        if self.main_board_thread is None:
            self.disconnect_serial_board(main=True)
        if (self.scope_thread is None and self.worker is None
                and self.board_thread is None and self.main_board_thread is None):
            super().closeEvent(event)
            return
        self.closing = True
        if self.scope_thread is not None:
            self.scope_thread.stop()
        self.stop_run()
        self.update_controls()
        event.ignore()


def main():
    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().with_name("PreciLasers-app.ico"))))
    window = WaveformWindow()
    window.show()
    exit_code = app.exec()
    window.deleteLater()
    app.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
