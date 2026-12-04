"""RS422 status and write commands for the Fiber1100 main board."""

from concurrent.futures import CancelledError
from dataclasses import dataclass
import re
from threading import Lock
from time import monotonic

from serial import EIGHTBITS, PARITY_NONE, STOPBITS_ONE, Serial


BAUDRATE = 115_200
COMMAND_INTERVAL_S = 0.21
RESPONSE_TIMEOUT_S = 3.
FRAME_PREFIX = b"\x50\x00\x00"
REPLY_LENGTHS = {0x40: (13,), 0x41: (0x2D, 0x2E), 0x44: (0x40,)}
DRIVER_MASK = 0x07


@dataclass(frozen=True)
class MainBoardState:
    system_status: int
    driver_unlock: int
    stage_currents_centiamp: tuple[int, int, int]
    frequency_hz: int
    pulse_width_ns: int
    pd_raw: tuple[int, int, int, int]

    @property
    def timing(self) -> tuple[int, int]:
        return self.frequency_hz, self.pulse_width_ns

    @property
    def total_current_centiamp(self) -> int:
        return sum(self.stage_currents_centiamp)

    @property
    def alarms(self) -> int:
        return self.system_status & 0x1FF0

    @property
    def interlock_ok(self) -> bool:
        return bool(self.driver_unlock & 0x40)

    @property
    def enabled_drivers(self) -> int:
        return (self.driver_unlock >> 3) & DRIVER_MASK

    @property
    def requested_drivers(self) -> int:
        return self.driver_unlock & DRIVER_MASK

    def drivers_match(self, mask: int) -> bool:
        return self.requested_drivers == self.enabled_drivers == mask

    def check_ready(self) -> None:
        if self.alarms:
            raise OSError(f"主控板报告报警 0x{self.alarms:04X}。")
        if not self.interlock_ok:
            raise OSError("主控板联锁未允许激光器运行。")

    def describe(self) -> str:
        return (f"请求/实际使能 0x{self.requested_drivers:02X}/0x{self.enabled_drivers:02X}，"
                f"P1/P2/P3 {_amps(self.stage_currents_centiamp)} A，"
                f"总电流 {self.total_current_centiamp / 100:.2f} A，"
                f"{self.frequency_hz} Hz / {self.pulse_width_ns} ns")


@dataclass(frozen=True)
class CurrentReply:
    limits_centiamp: tuple[int, int, int]
    currents_centiamp: tuple[int, int, int]
    driver_unlock: int

    def describe(self) -> str:
        return (f"0x41/0x2E 三级电流 {_amps(self.currents_centiamp)} A，"
                f"三级上限 {_amps(self.limits_centiamp)} A，使能寄存器 0x{self.driver_unlock:02X}")

    def check_limits(self, currents) -> None:
        for stage, (actual, limit) in enumerate(zip(currents, self.limits_centiamp), start=1):
            if actual > limit:
                raise OSError(f"P{stage} 回读电流 {actual / 100:.2f} A 超过上限 {limit / 100:.2f} A。")


def _amps(values):
    return "/".join(f"{value / 100:.2f}" for value in values)


def _read_values(payload, offsets):
    return tuple(int.from_bytes(payload[offset:offset + 2], "big") for offset in offsets)


def _frame(command, payload):
    body = FRAME_PREFIX[1:] + bytes((command, len(payload))) + payload
    xor = 0
    for byte in body:
        xor ^= byte
    return FRAME_PREFIX[:1] + body + bytes((sum(body) & 0xFF, xor)) + b"\r\n"


class MainBoardPort:
    def __init__(self, port: str):
        if not re.fullmatch(r"COM[1-9][0-9]*", port, re.IGNORECASE):
            raise ValueError("请选择有效的 COM 串口。")
        self.port = port
        self._lock = Lock()
        self._buffer = bytearray()
        self._last_write = float("-inf")
        self._serial = Serial(
            port=None, baudrate=BAUDRATE, bytesize=EIGHTBITS, parity=PARITY_NONE,
            stopbits=STOPBITS_ONE, timeout=0.05, write_timeout=1.0,
            xonxoff=False, rtscts=False, dsrdtr=False,
        )
        self._serial.dtr = False
        self._serial.rts = False
        self._serial.port = port
        self._serial.open()

    def close(self) -> None:
        with self._lock:
            self._serial.close()

    def read_state(self) -> MainBoardState:
        with self._lock:
            self._discard_input()
            return self._read_state(monotonic() + RESPONSE_TIMEOUT_S)

    def set_enabled(self, mask: int, *, cancelled) -> MainBoardState:
        if not 0 <= mask <= DRIVER_MASK:
            raise ValueError("主控板使能掩码须在 0–7 内。")
        with self._lock:
            self._send(0x30, bytes((mask,)), cancelled)
            deadline = monotonic() + RESPONSE_TIMEOUT_S
            # Finish confirming a disable even when the operator stops during the transaction.
            stop = cancelled if mask else None
            if self._receive(0x40, 13, deadline, stop) != b"Enable set ok":
                raise OSError("主控板使能指令回执异常。")
            state = None
            try:
                while True:
                    state = self._read_state(deadline, stop)
                    if mask:
                        state.check_ready()
                    if state.drivers_match(mask):
                        return state
            except (OSError, ValueError) as error:
                observed = "未收到" if state is None else state.describe()
                raise type(error)(f"0x30 目标使能 0x{mask:02X}，已收到 0x40 回执。"
                                  f"{error} 最后 0x44 {observed}。") from error

    def set_current(
        self, current_centiamp: int, *, expected_mask: int, cancelled,
    ) -> tuple[CurrentReply, MainBoardState]:
        if not 1 <= expected_mask <= DRIVER_MASK:
            raise ValueError("设置总电流时须指定非零使能掩码。")
        with self._lock:
            self._send(0xA1, current_centiamp.to_bytes(2, "big"), cancelled)
            target = f"0xA1 目标总电流 {current_centiamp / 100:.2f} A"
            try:
                payload = self._receive(0x41, 0x2E, monotonic() + RESPONSE_TIMEOUT_S, cancelled)
            except TimeoutError as error:
                raise TimeoutError(f"{target}。等待 0x41/0x2E 电流回执超时。") from error
            reply = CurrentReply(_read_values(payload, (1, 16, 31)),
                                 _read_values(payload, (3, 18, 33)), payload[45])
            state = None
            try:
                maximum = sum(reply.limits_centiamp)
                if current_centiamp > maximum:
                    raise OSError(f"目标总电流超过三级上限之和 {maximum / 100:.2f} A。")
                if (reply.driver_unlock & 0x3F) != (expected_mask | (expected_mask << 3)):
                    raise OSError("0x41 驱动状态与原使能掩码不符。")
                reply.check_limits(reply.currents_centiamp)
                # ACK can precede the current update. Confirm a status broadcast after the ACK.
                deadline = monotonic() + RESPONSE_TIMEOUT_S
                while True:
                    state = self._read_state(deadline, cancelled)
                    state.check_ready()
                    if not state.drivers_match(expected_mask):
                        raise OSError("0x44 驱动状态与原使能掩码不符。")
                    reply.check_limits(state.stage_currents_centiamp)
                    if state.total_current_centiamp == current_centiamp:
                        return reply, state
            except OSError as error:
                observed = "未收到" if state is None else state.describe()
                raise type(error)(f"{target}。{error} {reply.describe()}。最后 0x44 {observed}。") from error

    def _discard_input(self):
        self._serial.reset_input_buffer()
        self._buffer.clear()

    def _send(self, command, payload, cancelled):
        delay = max(0., self._last_write + COMMAND_INTERVAL_S - monotonic())
        if cancelled.wait(delay):
            raise CancelledError
        frame = _frame(command, payload)
        self._discard_input()
        if cancelled.is_set():
            raise CancelledError
        try:
            if self._serial.write(frame) != len(frame):
                raise OSError(f"主控板 0x{command:02X} 指令未完整写入。")
        finally:
            self._last_write = monotonic()

    def _read_state(self, deadline, cancelled=None):
        payload = self._receive(0x44, 0x40, deadline, cancelled)
        return MainBoardState(int.from_bytes(payload[2:4], "big"), payload[4],
                              _read_values(payload, (7, 14, 21)), int.from_bytes(payload[9:12], "big"),
                              int.from_bytes(payload[12:14], "big"), _read_values(payload, (28, 30, 32, 34)))

    def _receive(self, expected_command, expected_length, deadline, cancelled=None):
        # Use the length field, because binary payloads and checksums may include CR and LF.
        buffer = self._buffer
        while monotonic() < deadline:
            if cancelled is not None and cancelled.is_set():
                raise CancelledError
            prefix = buffer.find(FRAME_PREFIX)
            if prefix < 0:
                del buffer[:-2]
            else:
                del buffer[:prefix]
                if len(buffer) >= 5:
                    command, length = buffer[3:5]
                    if length not in REPLY_LENGTHS.get(command, ()):
                        del buffer[0]
                        continue
                    end = length + 9
                    if len(buffer) >= end:
                        payload = bytes(buffer[5:end - 4])
                        frame = _frame(command, payload)
                        if command == 0x44 and not buffer.startswith(frame):
                            # The protocol sample has an extra zero before the checksums.
                            frame = frame[:-4] + b"\x00" + frame[-4:]
                        if buffer.startswith(frame):
                            del buffer[:len(frame)]
                            if command == expected_command and length == expected_length:
                                return payload
                            continue
                        if not frame.startswith(buffer):
                            del buffer[0]
                            continue
            buffer.extend(self._serial.read(max(1, min(self._serial.in_waiting, 256))))
        raise TimeoutError(f"等待主控板 0x{expected_command:02X} 有效应答超时。")
