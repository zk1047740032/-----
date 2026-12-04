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


def state_frame(driver_unlock, currents=(23, 0, 77), system_status=0):
    payload = bytearray(64)
    payload[2:4] = system_status.to_bytes(2, "big")
    payload[4] = driver_unlock
    for offset, current in zip((7, 14, 21), currents):
        payload[offset:offset + 2] = current.to_bytes(2, "big")
    payload[9:14] = bytes.fromhex("00 C3 50 00 96")
    payload[28:36] = bytes.fromhex("01 02 0D 0A 03 04 05 06")
    return reply(0x44, payload)


def current_ack(currents=(0, 0, 0), limits=(380, 850, 1200), driver_unlock=0x6D):
    payload = bytearray(46)
    for offset, limit, current in zip((1, 16, 31), limits, currents):
        payload[offset:offset + 2] = limit.to_bytes(2, "big")
        payload[offset + 2:offset + 4] = current.to_bytes(2, "big")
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
        status = state_frame(0x6D, (23, 45, 77), system_status=0x0100)
        corrupt = status[:-4] + b"\x00\x00\r\n"
        self.feed(b"noise\x50" + corrupt + status)
        state = self.board.read_state()
        self.assertEqual(state, MainBoardState(0x0100, 0x6D, (23, 45, 77), 50000, 150,
                                               (0x0102, 0x0D0A, 0x0304, 0x0506)))
        self.assertEqual((state.requested_drivers, state.enabled_drivers, state.alarms), (5, 5, 0x0100))
        self.assertTrue(state.interlock_ok)
        self.serial.write.assert_not_called()

    def test_enable_waits_for_ack_and_following_matching_state(self):
        zero = (0, 0, 0)
        self.feed(state_frame(0x40, zero) + ENABLE_ACK + state_frame(0x45, zero)
                  + state_frame(0x68, zero) + state_frame(0x40, zero))
        self.assertEqual(self.board.set_enabled(0, cancelled=Event()).enabled_drivers, 0)
        self.serial.write.assert_called_once_with(DISABLE)

    def test_current_requires_46_byte_ack_and_later_status_with_target_total(self):
        self.feed(state_frame(0x6D) + reply(0x41, bytes(45)) + current_ack((3, 0, 9))
                  + state_frame(0x6D, (10, 0, 30)) + state_frame(0x6D))
        ack, state = self.board.set_current(100, expected_mask=5, cancelled=Event())
        self.assertEqual(ack.limits_centiamp, (380, 850, 1200))
        self.assertEqual(ack.currents_centiamp, (3, 0, 9))
        self.assertEqual(state.stage_currents_centiamp, (23, 0, 77))
        self.assertEqual(state.total_current_centiamp, 100)
        self.serial.write.assert_called_once_with(SET_ONE_AMP)

    def test_current_rejects_inconsistent_masks_alarms_and_current_limits(self):
        cases = (
            (current_ack(limits=(30, 0, 30)), "目标总电流超过三级上限"),
            (current_ack(driver_unlock=0x7F), "0x41 驱动状态"),
            (current_ack() + state_frame(0x7F), "0x44 驱动状态"),
            (current_ack() + state_frame(0x6D, system_status=0x0100), "报警"),
            (current_ack(limits=(20, 850, 1200)) + state_frame(0x6D), "P1 回读电流"),
        )
        with patch("main_board_port.COMMAND_INTERVAL_S", 0):
            for payload, message in cases:
                with self.subTest(message=message), self.assertRaisesRegex(OSError, message):
                    self.feed(payload)
                    self.board.set_current(100, expected_mask=5, cancelled=Event())

    def test_protocol_sample_with_extra_zero_is_accepted_with_split_footer(self):
        sample = bytes.fromhex(
            "50 00 00 44 40 00 00 00 00 C0 00 00 00 00 00 03 E8 00 00 00 00 00 00 00 00 "
            "00 00 00 00 03 E8 00 00 02 31 00 00 00 00 00 00 0B 05 0B 09 00 00 08 FE 09 07 00 "
            "00 08 D8 11 16 01 00 00 00 00 00 00 09 C4 00 08 00 00 64 10 0D 0A"
        )
        self.serial.read.side_effect = [sample[:-1], sample[-1:]]
        self.assertEqual(self.board.read_state().driver_unlock, 0xC0)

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
