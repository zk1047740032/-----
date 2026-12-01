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
REPLY_LENGTHS = {0x40: 13, 0x41: 0x2E, 0x44: 0x40}
DRIVER_MASK = 0x07


@dataclass(frozen=True)
class MainBoardState:
    system_status: int
    driver_unlock: int
    current_centiamp: int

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
            if self._receive(0x40, deadline) != b"Enable set ok":
                raise OSError("主控板使能指令回执异常。")
            # A queued broadcast may predate the command. Require a matching status after the ACK.
            while True:
                state = self._read_state(deadline)
                if state.requested_drivers == state.enabled_drivers == mask:
                    return state

    def set_current(self, current_centiamp: int, *, cancelled) -> None:
        with self._lock:
            self._send(0xA1, current_centiamp.to_bytes(2, "big"), cancelled)
            payload = self._receive(0x41, monotonic() + RESPONSE_TIMEOUT_S)
            actual = int.from_bytes(payload[3:5], "big")
            if actual != current_centiamp:
                raise OSError(f"主控板电流回读为 {actual / 100:.2f} A，设定为 {current_centiamp / 100:.2f} A。")
            if payload[-1] & 0x3F:
                raise OSError("主控板电流回读中的驱动状态与关使能不符。")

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

    def _read_state(self, deadline):
        payload = self._receive(0x44, deadline)
        return MainBoardState(int.from_bytes(payload[2:4], "big"), payload[4],
                              int.from_bytes(payload[7:9], "big"))

    def _receive(self, expected_command, deadline):
        # Use the length field, because binary payloads and checksums may include CR and LF.
        buffer = self._buffer
        while monotonic() < deadline:
            prefix = buffer.find(FRAME_PREFIX)
            if prefix < 0:
                del buffer[:-2]
            else:
                del buffer[:prefix]
                if len(buffer) >= 5:
                    command, length = buffer[3:5]
                    if REPLY_LENGTHS.get(command) != length:
                        del buffer[0]
                        continue
                    end = length + 9
                    if len(buffer) >= end:
                        payload = bytes(buffer[5:end - 4])
                        if buffer[:end] != _frame(command, payload):
                            del buffer[0]
                            continue
                        del buffer[:end]
                        if command == expected_command:
                            return payload
                        continue
            buffer.extend(self._serial.read(max(1, min(self._serial.in_waiting, 256))))
        raise TimeoutError(f"等待主控板 0x{expected_command:02X} 有效应答超时。")
