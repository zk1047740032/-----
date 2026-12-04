from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from threading import Event
import unittest
from unittest.mock import Mock

from main_board_port import CurrentReply, MainBoardState
from pulse_board_port import PulseBoardState
from scope_capture import ScopeFrame
from single_adjustment import SingleAdjustmentSettings, run_single_adjustment
from waveform_core.reference_alignment import AXIS_LABELS, OBSERVATION_WINDOWS

from test_feedback import samples


INITIAL_Y = (1200, 1700, 2400)
INDEX_D = b"\x12\x34"
WINDOWS = {axis: OBSERVATION_WINDOWS[axis] for axis in AXIS_LABELS}
ORIGINAL_MASK = 5
ORIGINAL_CURRENTS = (40, 0, 183)
RAMP_DOWN = [("current", 123), ("current", 23), ("current", 0)]
RAMP_UP = [("current", 100), ("current", 200), ("current", 223)]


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
        self.main_state = MainBoardState(0, 0x6D, ORIGINAL_CURRENTS, 50000, 150, (0, 0, 0, 0))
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
                                  stage_currents_centiamp=self.main_state.stage_currents_centiamp if mask else (0, 0, 0))
        return self.main_state

    def set_current(self, current, *, expected_mask, cancelled):
        if not self.main_state.drivers_match(expected_mask) or not expected_mask:
            raise OSError("设置电流时主控板必须开启原使能掩码")
        self.events.append(("current", current))
        p1 = min(ORIGINAL_CURRENTS[0], current)
        currents = (p1, 0, current - p1)
        self.main_state = replace(self.main_state, stage_currents_centiamp=currents)
        return CurrentReply((380, 850, 1200), currents, self.main_state.driver_unlock), self.main_state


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
            return nullcontext(next(frames))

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
            *RAMP_DOWN, ("enable", 0), ("shape", trial, INDEX_D), ("enable", ORIGINAL_MASK), *RAMP_UP,
            ("capture", trial), ("capture", trial), ("capture", trial),
            *RAMP_DOWN, ("enable", 0), ("shape", INITIAL_Y, INDEX_D), ("enable", ORIGINAL_MASK), *RAMP_UP,
            ("capture", INITIAL_Y),
        ])
        self.assertEqual((result.enabled_drivers, result.total_current_centiamp), (ORIGINAL_MASK, 223))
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
        self.assertEqual(self.devices.events, [("capture", INITIAL_Y), *RAMP_DOWN, ("enable", 0)])

    def test_failed_y_write_stops_with_unknown_y_and_requires_setup(self):
        self.devices.pulse.set_shape_raw.side_effect = TimeoutError("应答超时")
        result = self.adjust([make_frame(1, -.22)])
        self.assertEqual((result.status, result.enabled_drivers, result.setup_required), ("failed", 0, True))
        self.assertIn("0x42 的结果未知", result.message)
        self.assertEqual(self.devices.events, [("capture", INITIAL_Y), *RAMP_DOWN, ("enable", 0)])

    def test_changed_timing_readback_prevents_reenabling(self):
        def set_shape_with_timing_change(*args, **kwargs):
            return replace(self.devices.set_shape(*args, **kwargs), pulse_width=b"\x00\x97")

        self.devices.pulse.set_shape_raw.side_effect = set_shape_with_timing_change
        result = self.adjust([make_frame(1, -.22)])
        self.assertEqual((result.status, result.enabled_drivers), ("failed", 0))
        self.assertIn("工况回读", result.message)
        self.assertEqual(self.devices.events[-2:], [("enable", 0), ("shape", (1200, 1700, 2410), INDEX_D)])

    def test_failed_ramp_up_disables_and_reports_last_y(self):
        def lose_status_on_ramp_up(current, **kwargs):
            result = self.devices.set_current(current, **kwargs)
            if current == 100:
                raise TimeoutError("电流应答超时")
            return result

        self.devices.main.set_current.side_effect = lose_status_on_ramp_up
        result = self.adjust([make_frame(1, -.22)])
        trial = (1200, 1700, 2410)
        self.assertEqual((result.status, result.enabled_drivers, result.y_values), ("failed", 0, trial))
        self.assertIn("0xA1 的结果未知", result.message)
        self.assertIn("当前 y 值待新采集复评", result.message)
        self.assertIn("已确认主控板使能关闭", result.message)
        self.assertEqual(self.devices.events, [
            ("capture", INITIAL_Y), *RAMP_DOWN, ("enable", 0), ("shape", trial, INDEX_D),
            ("enable", ORIGINAL_MASK), ("current", 100), ("enable", 0),
        ])

    def test_matching_total_with_changed_stage_distribution_does_not_capture(self):
        def redistribute_final_step(current, **kwargs):
            reply, state = self.devices.set_current(current, **kwargs)
            if current == 223:
                state = replace(state, stage_currents_centiamp=(41, 0, 182))
            return reply, state

        self.devices.main.set_current.side_effect = redistribute_final_step
        result = self.adjust([make_frame(1, -.22)])
        self.assertIn("三路电流与起始工作点不符", result.message)
        self.assertEqual((result.status, result.evaluated, result.enabled_drivers), ("failed", 1, 0))
        self.assertEqual(self.devices.events[-2:], [("current", 223), ("enable", 0)])

    def test_main_board_timing_mismatch_stops_before_ramp_up(self):
        def changed_frequency_on_enable(mask, *, cancelled):
            state = self.devices.set_enable(mask, cancelled=cancelled)
            return replace(state, frequency_hz=80000) if mask else state

        self.devices.main.set_enabled.side_effect = changed_frequency_on_enable
        result = self.adjust([make_frame(1, -.22)])
        self.assertIn("50000 Hz / 150 ns", result.message)
        self.assertIn("80000 Hz / 150 ns", result.message)
        self.assertEqual((result.status, result.evaluated, result.enabled_drivers), ("failed", 1, 0))
        self.assertEqual(self.devices.events[-2:], [("enable", ORIGINAL_MASK), ("enable", 0)])

    def test_cancel_after_reenable_sends_disable_with_fresh_stop_token(self):
        def stop_at_zero_current(mask, *, cancelled):
            self.assertFalse(cancelled.is_set())
            state = self.devices.set_enable(mask, cancelled=cancelled)
            if mask:
                self.cancelled.set()
            return state

        self.devices.main.set_enabled.side_effect = stop_at_zero_current
        result = self.adjust([make_frame(1, -.22)])
        self.assertEqual((result.status, result.enabled_drivers), ("stopped", 0))
        self.assertEqual(self.devices.events[-2:], [("enable", ORIGINAL_MASK), ("enable", 0)])

    def test_failed_shutdown_leaves_enable_and_current_unconfirmed(self):
        self.devices.main_state = replace(self.devices.main_state, system_status=0x0100)
        self.devices.main.set_enabled.side_effect = TimeoutError("等待关闭状态超时")
        result = self.adjust([])
        self.assertIn("报警 0x0100", result.message)
        self.assertIn("关闭状态待确认", result.message)
        self.assertEqual((result.status, result.enabled_drivers, result.total_current_centiamp), ("failed", None, None))
        self.devices.main.set_enabled.assert_called_once()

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
