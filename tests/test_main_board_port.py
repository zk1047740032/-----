from concurrent.futures import CancelledError
from functools import reduce
from io import BytesIO
from operator import xor
from threading import Event
import unittest
from unittest.mock import Mock, call, patch

from main_board_port import MainBoardPort, MainBoardState


ENABLE_ACK = bytes.fromhex("50 00 00 40 0D 45 6E 61 62 6C 65 20 73 65 74 20 6F 6B FA 0A 0D 0A")
DISABLE = bytes.fromhex("50 00 00 30 01 00 31 31 0D 0A")
ENABLE = bytes.fromhex("50 00 00 30 01 07 38 36 0D 0A")
SET_ONE_AMP = bytes.fromhex("50 00 00 A1 02 00 64 07 C7 0D 0A")


def reply(command, payload):
    body = bytes((0, 0, command, len(payload))) + payload
    return b"\x50" + body + bytes((sum(body) % 256, reduce(xor, body))) + b"\r\n"


def state_frame(driver_unlock, current=100, system_status=0):
    payload = bytearray(64)
    payload[2:4] = system_status.to_bytes(2, "big")
    payload[4] = driver_unlock
    payload[7:9] = current.to_bytes(2, "big")
    payload[30:32] = b"\r\n"
    return reply(0x44, payload)


def current_ack(current=100, driver_unlock=0x40):
    payload = bytearray(46)
    payload[3:5] = current.to_bytes(2, "big")
    payload[-1] = driver_unlock
    return reply(0x41, payload)


class MainBoardPortTests(unittest.TestCase):
    def setUp(self):
        self.serial = self.enterContext(patch("main_board_port.Serial")).return_value
        self.serial.in_waiting = 7
        self.serial.write.side_effect = len
        self.board = MainBoardPort("COM43")
        self.addCleanup(self.board.close)

    def feed(self, frames):
        self.serial.read.side_effect = BytesIO(frames).read

    def test_passive_state_read_resynchronizes_and_checks_alarms(self):
        status = state_frame(0x64, system_status=0x0100)
        corrupt = status[:-4] + b"\x00\x00\r\n"
        self.feed(b"noise\x50" + corrupt + status)
        state = self.board.read_state()
        self.assertEqual(state, MainBoardState(0x0100, 0x64, 100))
        self.assertEqual((state.requested_drivers, state.enabled_drivers, state.alarms), (4, 4, 0x0100))
        self.assertTrue(state.interlock_ok)
        self.serial.write.assert_not_called()

    def test_enable_waits_for_ack_and_following_matching_state(self):
        self.feed(state_frame(0x40) + ENABLE_ACK + state_frame(0x7F) + state_frame(0x40))
        self.assertEqual(self.board.set_enabled(0, cancelled=Event()).enabled_drivers, 0)
        self.serial.write.assert_called_once_with(DISABLE)

    def test_current_ack_validates_current_and_disabled_state(self):
        self.feed(state_frame(0x40) + current_ack())
        self.board.set_current(100, cancelled=Event())
        self.serial.write.assert_called_once_with(SET_ONE_AMP)
        with patch("main_board_port.COMMAND_INTERVAL_S", 0):
            for payload, message in ((current_ack(120), "电流回读"), (current_ack(driver_unlock=0x7F), "驱动状态")):
                with self.subTest(message=message), self.assertRaisesRegex(OSError, message):
                    self.feed(payload)
                    self.board.set_current(100, cancelled=Event())

    def test_stop_during_command_interval_prevents_reenable(self):
        self.feed(ENABLE_ACK + state_frame(0x40))
        stop = Mock()
        stop.wait.side_effect = (False, True)
        stop.is_set.return_value = False
        with patch("main_board_port.monotonic", return_value=0.):
            self.board.set_enabled(0, cancelled=stop)
            with self.assertRaises(CancelledError):
                self.board.set_enabled(7, cancelled=stop)
        self.assertEqual(stop.wait.call_args_list, [call(0.), call(0.21)])
        self.serial.write.assert_called_once_with(DISABLE)

    def test_reenable_restores_the_requested_mask(self):
        self.feed(ENABLE_ACK + state_frame(0x7F))
        self.assertEqual(self.board.set_enabled(7, cancelled=Event()).enabled_drivers, 7)
        self.serial.write.assert_called_once_with(ENABLE)
