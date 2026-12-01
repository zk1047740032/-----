from dataclasses import replace
from datetime import datetime, timezone
from threading import Event
import unittest
from unittest.mock import Mock

from main_board_port import MainBoardState
from pulse_board_port import PulseBoardState
from scope_capture import ScopeFrame
from single_adjustment import SingleAdjustmentSettings, run_single_adjustment
from waveform_core.reference_alignment import AXIS_LABELS, OBSERVATION_WINDOWS

from test_feedback import samples


INITIAL_Y = (1200, 1700, 2400)
INDEX_D = b"\x12\x34"
WINDOWS = {axis: OBSERVATION_WINDOWS[axis] for axis in AXIS_LABELS}


def make_frame(acquisition_id, dip, *, seed=42):
    time, voltage = samples(seed, dip)
    return ScopeFrame(time, voltage, .2e-9, datetime.now(timezone.utc), horizontal_scale_s=40e-9,
                      pulse_view_ns=(-20., 170.), vertical_scale_v=.25, voltage_range_v=(-.5, 1.5),
                      acquisition_id=acquisition_id)


def make_pulse_state(values):
    return PulseBoardState(b"\x00\x64", b"\x00\x96", 1,
                           *(n.to_bytes(2, "big") for n in values), INDEX_D)


class BoardDoubles:
    def __init__(self, initial_y=INITIAL_Y):
        self.events = []
        self.pulse_state = make_pulse_state(initial_y)
        self.main_state = MainBoardState(0, 0x7F, 123)
        self.pulse = Mock(port="COM11")
        self.pulse.read_state.side_effect = lambda: self.pulse_state
        self.pulse.set_shape_raw.side_effect = self.set_shape
        self.main = Mock(port="COM12")
        self.main.read_state.side_effect = lambda: self.main_state
        self.main.set_enabled.side_effect = self.set_enable
        self.main.set_current.side_effect = self.set_current

    def set_shape(self, y0, y1, y2, index_d, *, cancelled):
        self.pulse_state = replace(self.pulse_state, y0=y0, y1=y1, y2=y2, index_d=index_d)
        self.events.append(("shape", self.pulse_state.y_values, index_d))
        return self.pulse_state

    def set_enable(self, mask, *, cancelled):
        self.events.append(("enable", mask))
        self.main_state = replace(self.main_state, driver_unlock=0x40 | mask | (mask << 3),
                                  current_centiamp=self.main_state.current_centiamp if mask else 0)
        return self.main_state

    def set_current(self, current, *, cancelled):
        self.events.append(("current", current))
        self.main_state = replace(self.main_state, current_centiamp=current)


class SingleAdjustmentTests(unittest.TestCase):
    def setUp(self):
        self.devices = BoardDoubles()
        self.cancelled = Event()
        self.readbacks = []
        self.measurements = []

    def adjust(self, frames, initial_y=INITIAL_Y):
        frames = iter(frames)

        def capture(_):
            self.devices.events.append(("capture", self.devices.pulse_state.y_values))
            return next(frames)

        settings = SingleAdjustmentSettings(initial_y, dict(alignment_tolerance_pct=7., raw_limit_pct=15.),
                                            WINDOWS, False)
        return run_single_adjustment(settings, self.devices.pulse, self.devices.main, capture, self.cancelled,
                                     on_progress=Mock(), on_y_confirmed=self.readbacks.append,
                                     on_measurement=lambda frame, item: self.measurements.append(item))

    def test_initial_pass_does_not_write_board_settings(self):
        result = self.adjust([make_frame(1, 0.)])
        self.assertEqual(result.status, "passed", result.message)
        self.assertEqual(self.devices.events, [("capture", INITIAL_Y)])

    def test_initial_readback_mismatch_requires_manual_setup(self):
        self.devices.pulse_state = make_pulse_state((1, 2, 3))
        result = self.adjust([])
        self.assertEqual((result.status, result.setup_required, result.y_values), ("failed", True, (1, 2, 3)))
        self.assertEqual(self.devices.events, [])
        self.devices.main.read_state.assert_not_called()

    def test_trial_and_rollback_keep_timing_and_recapture_on_the_locked_window(self):
        trial = (1200, 1700, 2410)
        # Identical samples still count as new captures when the scope sequence has advanced.
        baseline = make_frame(1, -.22)
        repeat_frames = [replace(baseline, acquisition_id=n) for n in (2, 3, 4)]
        result = self.adjust([baseline, *repeat_frames, make_frame(5, 0.)])
        self.assertEqual(result.status, "passed", result.message)
        self.assertEqual((result.evaluated, result.y_values), (5, INITIAL_Y))
        self.assertEqual(self.devices.events, [
            ("capture", INITIAL_Y),
            ("enable", 0), ("shape", trial, INDEX_D), ("current", 123), ("enable", 7),
            ("capture", trial), ("capture", trial), ("capture", trial),
            ("enable", 0), ("shape", INITIAL_Y, INDEX_D), ("current", 123), ("enable", 7),
            ("capture", INITIAL_Y),
        ])
        self.assertEqual(self.readbacks, [trial, INITIAL_Y])
        first_window = self.measurements[0].report["window"]
        for item in self.measurements[1:]:
            for key in ("phase", "alignment_windows", "reference_fingerprint"):
                self.assertEqual(item.report["window"][key], first_window[key])
        self.devices.pulse.set_timing_raw.assert_not_called()

    def test_stop_after_disable_keeps_disabled_and_does_not_write_y(self):
        def disable_then_stop(mask, *, cancelled):
            state = self.devices.set_enable(mask, cancelled=cancelled)
            self.cancelled.set()
            return state

        self.devices.main.set_enabled.side_effect = disable_then_stop
        result = self.adjust([make_frame(1, -.22)])
        self.assertEqual((result.status, result.enabled_drivers), ("stopped", 0))
        self.assertEqual(self.devices.events, [("capture", INITIAL_Y), ("enable", 0)])

    def test_failed_y_write_stops_with_unknown_y_and_requires_setup(self):
        self.devices.pulse.set_shape_raw.side_effect = TimeoutError("应答超时")
        result = self.adjust([make_frame(1, -.22)])
        self.assertEqual((result.status, result.enabled_drivers, result.setup_required), ("failed", 0, True))
        self.assertIn("0x42 的结果未知", result.message)
        self.devices.main.set_current.assert_not_called()
        self.assertEqual(self.devices.events, [("capture", INITIAL_Y), ("enable", 0)])

    def test_changed_timing_readback_prevents_reenabling(self):
        def set_shape_with_timing_change(*args, **kwargs):
            return replace(self.devices.set_shape(*args, **kwargs), pulse_width=b"\x00\x97")

        self.devices.pulse.set_shape_raw.side_effect = set_shape_with_timing_change
        result = self.adjust([make_frame(1, -.22)])
        self.assertEqual((result.status, result.enabled_drivers), ("failed", 0))
        self.assertIn("工况回读", result.message)
        self.devices.main.set_current.assert_not_called()

    def test_failed_current_confirmation_keeps_disabled_and_reports_last_y(self):
        self.devices.main.set_current.side_effect = TimeoutError("电流应答超时")
        result = self.adjust([make_frame(1, -.22)])
        trial = (1200, 1700, 2410)
        self.assertEqual((result.status, result.enabled_drivers, result.y_values), ("failed", 0, trial))
        self.assertIn("0xA1 的结果未知", result.message)
        self.assertIn("当前 y 值待新采集复评", result.message)
        self.assertEqual(self.devices.events, [("capture", INITIAL_Y), ("enable", 0), ("shape", trial, INDEX_D)])

    def test_replayed_acquisition_id_is_rejected_after_a_step(self):
        frame = make_frame(1, -.22)
        result = self.adjust([frame, frame])
        self.assertEqual((result.status, result.evaluated), ("failed", 1))
        self.assertIn("未返回本次新采集", result.message)
        self.devices.pulse.set_shape_raw.assert_called_once()

    def test_step_at_y_boundary_is_not_clipped(self):
        values = (1200, 1700, 65530)
        self.devices = BoardDoubles(values)
        result = self.adjust([make_frame(1, -.22)], initial_y=values)
        self.assertEqual(result.status, "completed", result.message)
        self.assertEqual(self.devices.events, [("capture", values)])
