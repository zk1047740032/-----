from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from serial.tools.list_ports_common import ListPortInfo

from test_scope_capture import TEST_PNG
from test_single_adjustment import BoardDoubles, INITIAL_Y, make_frame, make_pulse_state


HAS_QT = find_spec("PySide6") is not None and find_spec("pyqtgraph") is not None
if HAS_QT:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QTest
    import waveform_qt as qt


@unittest.skipUnless(HAS_QT, "requires requirements-frontend.txt")
class SingleAdjustmentQtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = qt.W.QApplication.instance() or qt.W.QApplication([])

    def setUp(self):
        self.devices = BoardDoubles()
        self.devices.pulse.set_shape.side_effect = self.manual_shape
        ports = [ListPortInfo(device) for device in ("COM11", "COM12")]
        self.enterContext(patch.object(qt, "comports", return_value=ports))
        self.enterContext(patch.object(qt, "PulseBoardPort", return_value=self.devices.pulse))
        self.enterContext(patch.object(qt, "MainBoardPort", return_value=self.devices.main))
        self.enterContext(patch.object(qt.socket, "create_connection"))
        self.scope = Mock(stream_usable=True)
        self.scope.identify.return_value = "TEKTRONIX,MDO3000,TEST,1.0"
        self.scope.read_frame.return_value = make_frame(None, 0.)
        self.scope.read_screenshot.return_value = TEST_PNG
        self.enterContext(patch.object(qt, "ScopeConnection", return_value=self.scope))
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(qt, "ALGORITHM_CONFIG_PATH", folder / "config.json"))
        self.window = qt.WaveformWindow()
        self.screenshot_dir = folder / "示波器截图"
        self.window.screenshot_directory.setText(str(self.screenshot_dir))
        self.window.auto_y0 = False
        self.window.show()
        self.window.activateWindow()

    def tearDown(self):
        self.window.close()
        self.wait_for(lambda: not self.window.isVisible())
        self.window.deleteLater()
        self.app.processEvents()

    def wait_for(self, predicate):
        deadline = monotonic() + 20.
        while not predicate():
            self.assertLess(monotonic(), deadline, self.window.log_view.toPlainText())
            QTest.qWait(10)

    def manual_shape(self, *values):
        self.devices.pulse_state = replace(make_pulse_state(values), index_d=b"\x00\x78")
        return self.devices.pulse_state

    def open_scope(self):
        self.window.scope_button.click()
        self.wait_for(lambda: self.window.displayed_frame is not None)

    def open_boards(self):
        window = self.window
        window.board_port.setCurrentIndex(window.board_port.findData("COM11"))
        window.board_button.click()
        self.wait_for(lambda: window.board_connection is not None)
        window.main_board_port.setCurrentIndex(window.main_board_port.findData("COM12"))
        window.main_board_button.click()
        self.wait_for(lambda: window.main_board_connection is not None)

    def test_single_evaluation_needs_only_the_scope(self):
        self.open_scope()
        self.window.single_button.click()
        self.wait_for(lambda: self.window.worker is None)
        self.assertEqual(self.window.verdict.text(), "达标")
        self.assertTrue(self.window.scope_frozen)
        self.scope.capture_fresh_frame.assert_not_called()
        self.scope.read_screenshot.assert_not_called()
        self.window.single_button.click()
        self.assertFalse(self.window.scope_frozen)

    def test_only_confirmed_setup_starts_adjustment_and_reconnect_clears_it(self):
        window = self.window
        self.open_scope()
        self.open_boards()
        window.single_adjust_button.click()
        self.assertEqual(window.focusWidget(), window.y_inputs[0])
        self.assertTrue(window.y_setup_hint.isVisible())
        self.scope.capture_fresh_frame.assert_not_called()

        self.devices.pulse.set_shape.side_effect = TimeoutError("回读超时")
        window.set_y_button.click()
        self.wait_for(lambda: window.board_thread is None)
        self.assertIsNone(window.confirmed_y)
        window.single_adjust_button.click()
        self.scope.capture_fresh_frame.assert_not_called()

        self.devices.pulse.set_shape.side_effect = self.manual_shape
        window.set_y_button.click()
        self.wait_for(lambda: window.confirmed_y == INITIAL_Y)
        window.y_inputs[0].setText("1201")
        self.assertIsNone(window.confirmed_y)
        window.single_adjust_button.click()
        self.scope.capture_fresh_frame.assert_not_called()
        window.set_y_button.click()
        self.wait_for(lambda: window.confirmed_y == (1201, 1700, 2400))

        self.scope.capture_fresh_frame.side_effect = [nullcontext(make_frame(1, -.22)), nullcontext(make_frame(2, 0.))]
        window.single_adjust_button.click()
        self.assertFalse(window.set_y_button.isEnabled())
        self.assertFalse(window.main_board_button.isEnabled())
        self.assertFalse(window.y_inputs[0].isEnabled())
        self.wait_for(lambda: window.worker is None)
        self.assertEqual(window.verdict.text(), "达标", window.log_view.toPlainText())
        self.assertEqual(window.confirmed_y, (1201, 1700, 2410))
        self.assertEqual(window.y_inputs[2].text(), "2410")
        self.assertEqual(self.scope.capture_fresh_frame.call_count, 2)
        self.scope.read_screenshot.assert_called_once()
        directory = self.screenshot_dir / "150ns_50kHz"
        screenshot = directory / "1201_1700_2410.png"
        self.assertEqual(screenshot.read_bytes(), TEST_PNG)
        self.assertIn(str(screenshot), window.log_view.toPlainText())

        self.scope.capture_fresh_frame.side_effect = [nullcontext(make_frame(3, 0.))]
        window.single_adjust_button.click()
        self.wait_for(lambda: window.worker is None)
        self.assertEqual(window.verdict.text(), "达标", window.log_view.toPlainText())
        self.assertEqual(window.confirmed_y, (1201, 1700, 2410))
        self.assertEqual(self.scope.capture_fresh_frame.call_count, 3)
        self.assertEqual((directory / "1201_1700_2410_2.png").read_bytes(), TEST_PNG)
        self.assertEqual(screenshot.read_bytes(), TEST_PNG)

        window.board_button.click()
        self.assertIsNone(window.confirmed_y)
        window.board_button.click()
        self.wait_for(lambda: window.board_connection is not None)
        window.single_adjust_button.click()
        self.assertTrue(window.y_setup_hint.isVisible())
        self.assertEqual(self.scope.capture_fresh_frame.call_count, 3)

    def test_screenshot_failure_keeps_waveform_verdict_and_reports_error(self):
        self.open_scope()
        self.open_boards()
        window = self.window
        window.set_y_button.click()
        self.wait_for(lambda: window.confirmed_y == INITIAL_Y)
        self.scope.capture_fresh_frame.return_value = nullcontext(make_frame(1, 0.))
        self.scope.read_screenshot.side_effect = TimeoutError("截图应答超时")
        window.single_adjust_button.click()
        self.wait_for(lambda: window.worker is None)
        self.assertEqual(window.verdict.text(), "达标")
        self.assertIn("截图保存失败", window.progress_label.text())
        self.assertIn("截图应答超时", window.reason.text())
        self.assertFalse(list(self.screenshot_dir.rglob("*.png")))

    def test_stop_waits_for_disable_reply_and_leaves_the_boards_open(self):
        self.open_scope()
        self.open_boards()
        window = self.window
        window.set_y_button.click()
        self.wait_for(lambda: window.confirmed_y == INITIAL_Y)
        self.scope.capture_fresh_frame.return_value = nullcontext(make_frame(1, -.22))
        disabled = Event()
        release_ack = Event()
        self.addCleanup(release_ack.set)

        def hold_disable_ack(mask, *, cancelled):
            state = self.devices.set_enable(mask, cancelled=cancelled)
            disabled.set()
            if not release_ack.wait(4.):
                raise TimeoutError("等待测试应答")
            return state

        self.devices.main.set_enabled.side_effect = hold_disable_ack
        window.single_adjust_button.click()
        self.wait_for(disabled.is_set)
        window.stop_button.click()
        self.assertIsNotNone(window.worker)
        release_ack.set()
        self.wait_for(lambda: window.worker is None)
        self.assertIn("使能保持关闭", window.reason.text())
        self.assertEqual(self.devices.events[-2:], [("current", 0), ("enable", 0)])
        self.scope.read_screenshot.assert_not_called()
        self.devices.pulse.close.assert_not_called()
        self.devices.main.close.assert_not_called()
