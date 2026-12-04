"""Read synchronized Tektronix waveform frames over the SCPI socket server."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
from math import isfinite
from time import monotonic
from zlib import crc32

import numpy as np

from waveform_core.pulse_metrics import locate_pulses


SCOPE_PORT = 4000
SCOPE_CHANNEL = "CH2"
SCOPE_VERTICAL_DIVISIONS = 8
SCOPE_TIMEOUT_S = 3.0
SCOPE_SEQUENCE_TIMEOUT_S = 5.0
MAX_SCOPE_POINTS = 1_000_000
MAX_TEXT_BYTES = 512
MAX_PREAMBLE_BYTES = 4096
FOCUS_SAMPLES_PER_SIDE = 16_384
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_SCREENSHOT_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class ScopeFrame:
    time_s: np.ndarray
    voltage_v: np.ndarray
    sample_interval_s: float
    received_at: datetime
    horizontal_scale_s: float | None = None
    pulse_view_ns: tuple[float, float] | None = None
    vertical_scale_v: float | None = None
    voltage_range_v: tuple[float, float] | None = None
    acquisition_id: int | None = None


@lru_cache(maxsize=2)
def _sample_times(points, interval, origin):
    time_s = np.arange(points, dtype=float)
    time_s *= interval
    time_s += origin
    if not isfinite(time_s[-1]):
        raise ValueError("WAVFRM? 的时间换算结果无效。")
    time_s.flags.writeable = False
    return time_s


def _single_pulse_view_ns(frame, scale_s):
    t = frame.time_s
    if t.size > 4 * FOCUS_SAMPLES_PER_SIDE and t[0] <= 0 <= t[-1]:
        trigger_index = int(t.searchsorted(0.))
        start = max(0, trigger_index - FOCUS_SAMPLES_PER_SIDE)
        stop = min(t.size, trigger_index + FOCUS_SAMPLES_PER_SIDE)
        view = _pulse_view_ns(frame, scale_s, start, stop)
        if view is not None:
            return view
    return _pulse_view_ns(frame, scale_s, 0, t.size)


def _pulse_view_ns(frame, scale_s, first, stop):
    t = frame.time_s[first:stop]
    voltage = frame.voltage_v[first:stop]
    pulses, diagnostics = locate_pulses(t, voltage, frame.sample_interval_s)
    if not pulses:
        return None

    def distance_to_trigger(index):
        start, stop = pulses[index]
        return max(t[start], -t[stop], 0)

    index = min(range(len(pulses)), key=distance_to_trigger)
    start, stop = pulses[index]
    rise, fall = t[start], t[stop]
    width = fall - rise
    # Use ten scope divisions if they give a view that includes the whole pulse
    # and its baseline without making the pulse too small to inspect.
    span = min(4 * width, max(1.4 * width, 10 * scale_s))
    left, right = frame.time_s[0], frame.time_s[-1]
    if index > 0:
        left = (t[pulses[index - 1][1]] + rise) / 2
    if index + 1 < len(pulses):
        right = (fall + t[pulses[index + 1][0]]) / 2
    span = min(span, right - left)
    lo = max(left, min((rise + fall - span) / 2, right - span))
    # A cropped edge may hide a partial pulse or a neighbor that limits the view.
    threshold = diagnostics["baseline_v"] + .5 * diagnostics["bootstrap_amplitude_v"]
    if first and (voltage[0] >= threshold or (index == 0 and lo < (t[0] + rise) / 2)):
        return None
    if stop < frame.time_s.size and (voltage[-1] >= threshold
                                     or (index == len(pulses) - 1 and lo + span > (fall + t[-1]) / 2)):
        return None
    return float(lo * 1e9), float((lo + span) * 1e9)


def read_waveform(stream):
    preamble = bytearray()
    while len(preamble) < MAX_PREAMBLE_BYTES:
        char = stream.read(1)
        if char == b"#":
            break
        if char in (b"", b"\r", b"\n"):
            raise ValueError("WAVFRM? 未返回完整的波形前导和二进制块。")
        preamble.extend(char)
    else:
        raise ValueError("WAVFRM? 波形前导过长。")

    header, _, curve = preamble.decode("ascii").rpartition(";")
    if curve.strip().upper().lstrip(":") != "CURVE":
        raise ValueError("WAVFRM? 应答缺少 CURVE 数据段。")
    fields = {}
    for item in header.split(";"):
        name, _, value = item.strip().partition(" ")
        fields[name.rsplit(":", 1)[-1].upper()] = value.strip().strip('"\'')

    try:
        bytes_per_point = int(fields["BYT_NR"])
        format_fields = tuple(fields[key].upper() for key in ("BN_FMT", "BYT_OR", "PT_FMT", "XUNIT", "YUNIT"))
        points = int(fields["NR_PT"])
        point_offset = int(fields.get("PT_OFF", "0"))
        interval, origin, gain, offset, zero = (
            float(fields[key]) for key in ("XINCR", "XZERO", "YMULT", "YOFF", "YZERO"))
    except (KeyError, ValueError) as error:
        raise ValueError("WAVFRM? 缺少有效的波形点数、单位或换算参数。") from error
    if bytes_per_point != 2 or format_fields != ("RI", "MSB", "Y", "S", "V") or point_offset != 0:
        raise ValueError("需要以秒和伏为单位的 CH2 普通波形，请检查通道和采集模式。")
    if not 20 <= points <= MAX_SCOPE_POINTS:
        raise ValueError(f"波形点数超出实时读取范围（20 至 {MAX_SCOPE_POINTS:,} 点）。")
    if interval <= 0 or gain == 0 or not all(map(isfinite, (interval, origin, gain, offset, zero))):
        raise ValueError("WAVFRM? 的时间或电压换算参数无效。")

    width_byte = stream.read(1)
    if not width_byte.isdigit() or width_byte == b"0":
        raise ValueError("WAVFRM? 二进制块长度字段无效。")
    width = int(width_byte)
    digits = stream.read(width)
    size = points * 2
    if len(digits) != width or not digits.isdigit() or int(digits) != size:
        raise ValueError("WAVFRM? 二进制块长度与波形点数不一致。")
    payload = stream.read(size)
    terminator = stream.read(1) if len(payload) == size else b""
    if terminator == b"\r":
        terminator = stream.read(1)
    if terminator != b"\n":
        raise ValueError("WAVFRM? 二进制波形未完整接收。")

    time_s = _sample_times(points, interval, origin)
    voltage_v = np.frombuffer(payload, dtype=">i2").astype(float)
    voltage_v -= offset
    voltage_v *= gain
    voltage_v += zero
    if not np.isfinite(voltage_v).all():
        raise ValueError("WAVFRM? 的电压换算结果无效。")
    voltage_v.flags.writeable = False
    return ScopeFrame(time_s, voltage_v, interval, datetime.now().astimezone())


def _read_screenshot_png(stream):
    first = stream.read(1)
    size = None
    if first == b"#":
        width = stream.read(1)
        if not width.isdigit():
            raise ValueError("示波器截图的数据块长度字段无效。")
        if width != b"0":
            digits = stream.read(int(width))
            if len(digits) != int(width) or not digits.isdigit():
                raise ValueError("示波器截图的数据块长度字段不完整。")
            size = int(digits)
            if not len(PNG_SIGNATURE) < size <= MAX_SCREENSHOT_BYTES:
                raise ValueError("示波器截图的数据块长度超出范围。")
        first = stream.read(1)
    header = first + stream.read(len(PNG_SIGNATURE) - 1)
    if header != PNG_SIGNATURE:
        raise ValueError("示波器未返回 PNG 截图。")
    image = bytearray(header)
    limit = MAX_SCREENSHOT_BYTES if size is None else size
    has_pixels = False
    while True:
        chunk = stream.read(8)
        if len(chunk) != 8:
            raise ValueError("示波器截图的 PNG 数据不完整。")
        length, kind = int.from_bytes(chunk[:4], "big"), chunk[4:]
        if len(image) == len(PNG_SIGNATURE) and (kind != b"IHDR" or length != 13):
            raise ValueError("示波器截图缺少有效的 PNG 头。")
        if len(image) + length + 12 > limit:
            raise ValueError("示波器截图的 PNG 数据长度超出范围。")
        content = stream.read(length + 4)
        if len(content) != length + 4 or crc32(kind + content[:-4]) != int.from_bytes(content[-4:], "big"):
            raise ValueError("示波器截图的 PNG 数据不完整或校验失败。")
        image.extend(chunk + content)
        has_pixels |= kind == b"IDAT"
        if kind == b"IEND":
            if length or not has_pixels or (size is not None and len(image) != size):
                raise ValueError("示波器截图的 PNG 结尾无效。")
            return bytes(image)


class ScopeConnection:
    def __init__(self, connection, stream):
        self.connection = connection
        self.stream = stream
        self.stop_point = None
        self.stream_usable = True
        self._acquisition_id = 0

    def send(self, command):
        try:
            self.connection.sendall((command + "\n").encode("ascii"))
        except OSError:
            self.stream_usable = False
            raise

    def query(self, command, *, after_binary=False):
        self.send(command)
        try:
            raw = self.stream.readline(MAX_TEXT_BYTES + 1)
            if after_binary and raw in (b"\n", b"\r\n"):
                raw = self.stream.readline(MAX_TEXT_BYTES + 1)
        except OSError as error:
            self.stream_usable = False
            if isinstance(error, TimeoutError):
                raise TimeoutError(f"查询 {command} 超时。") from error
            raise
        if not raw:
            self.stream_usable = False
            raise ConnectionError("示波器已断开连接。")
        if len(raw) > MAX_TEXT_BYTES or not raw.endswith(b"\n"):
            self.stream_usable = False
            raise ValueError(f"{command} 应答过长或缺少换行。")
        return raw.decode("ascii", errors="replace").strip()

    def identify(self):
        identity = self.query("*IDN?")
        fields = identity.split(",", 3)
        if (not identity.isascii() or not identity.isprintable()
                or len(fields) != 4 or not all(part.strip() for part in fields)):
            raise ValueError("收到的数据不是有效的 *IDN? 身份应答。请检查 Socket Server 的 Protocol 设置。")
        return identity

    def configure_waveform(self):
        self.send("HEADER ON;:VERBOSE ON")
        selected = self.query(f"SELECT:{SCOPE_CHANNEL}?").rpartition(" ")[-1].upper()
        if selected not in ("ON", "1"):
            raise ValueError(f"请在示波器上开启 {SCOPE_CHANNEL} 并运行采集。")
        self.send(f"DATA:SOURCE {SCOPE_CHANNEL};:DATA:ENCDG RIBINARY;:DATA:WIDTH 2;:DATA:START 1")

    @staticmethod
    def _acquiring(reply):
        state = reply.rpartition(" ")[-1].upper()
        if state in ("0", "STOP", "OFF"):
            return False
        if state in ("1", "RUN", "ON"):
            return True
        raise ValueError("示波器返回的采集状态无效。")

    def read_fresh_frame(self, cancelled):
        with self.capture_fresh_frame(cancelled) as frame:
            return frame

    @contextmanager
    def capture_fresh_frame(self, cancelled):
        """Hold the completed sequence until its evaluation and optional screenshot finish."""
        if cancelled.is_set():
            raise CancelledError
        settings = self.query("ACQUIRE:MODE?;:ACQUIRE:STOPAFTER?;:ACQUIRE:STATE?")
        try:
            mode, stop_after, state = settings.upper().split(";")
        except ValueError as error:
            raise ValueError("示波器返回的采集设置无效。") from error
        mode = mode.strip().rpartition(" ")[-1]
        stop_after = stop_after.strip().rpartition(" ")[-1]
        if mode not in ("SAMPLE", "PEAKDETECT", "HIRES", "AVERAGE", "ENVELOPE") or stop_after not in (
                "RUNSTOP", "SEQUENCE"):
            raise ValueError("示波器返回的采集模式或停止方式无效。")
        restore = "RUN" if self._acquiring(state.strip()) else "STOP"
        if cancelled.is_set():
            raise CancelledError
        try:
            self.send("ACQUIRE:STATE STOP;:ACQUIRE:MODE SAMPLE;:ACQUIRE:STOPAFTER SEQUENCE;:ACQUIRE:STATE RUN")
            deadline = monotonic() + SCOPE_SEQUENCE_TIMEOUT_S
            while True:
                if cancelled.is_set():
                    raise CancelledError
                if monotonic() >= deadline:
                    raise ValueError("等待示波器新采集超时，请检查触发。")
                if not self._acquiring(self.query("ACQUIRE:STATE?")):
                    break
                cancelled.wait(0.05)
            if cancelled.is_set():
                raise CancelledError
            count = self.query("ACQUIRE:NUMACQ?").rpartition(" ")[-1]
            if not count.isdecimal() or int(count) < 1:
                raise ValueError("示波器本次序列没有完成新采集。")
            if cancelled.is_set():
                raise CancelledError
            try:
                frame = self.read_frame()
            except (OSError, ValueError):
                self.stream_usable = False
                raise
            self._acquisition_id += 1
            yield replace(frame, acquisition_id=self._acquisition_id)
        finally:
            try:
                self.send(f"ACQUIRE:STATE STOP;:ACQUIRE:MODE {mode};:ACQUIRE:STOPAFTER {stop_after};"
                          f":ACQUIRE:STATE {restore}")
            except OSError as error:
                self.stream_usable = False
                raise OSError(f"示波器采集设置恢复失败。{error}") from error

    def read_screenshot(self):
        image_format = self.query("SAVE:IMAGE:FILEFORMAT?").rpartition(" ")[-1].upper()
        if image_format not in ("PNG", "BMP", "TIF", "TIFF"):
            raise ValueError(f"示波器返回的截图格式无效（{image_format}）。")
        if image_format != "PNG":
            self.send("SAVE:IMAGE:FILEFORMAT PNG")
        try:
            self.send("HARDCOPY START")
            image = _read_screenshot_png(self.stream)
            # Synchronize the next SCPI response even if the image has a trailing newline.
            if self.query("*OPC?", after_binary=True) != "1":
                raise ValueError("示波器没有确认截图传输完成。")
            return image
        except (OSError, ValueError):
            self.stream_usable = False
            raise
        finally:
            if image_format != "PNG":
                self.send(f"SAVE:IMAGE:FILEFORMAT {image_format}")

    def read_frame(self):
        # Record length may change on the front panel while a frame is requested.
        for _ in range(2):
            length = self.query("HORIZONTAL:RECORDLENGTH?").split()
            try:
                points = int(length[-1])
            except (IndexError, ValueError) as error:
                raise ValueError("示波器返回的记录长度无效。") from error
            if not 20 <= points <= MAX_SCOPE_POINTS:
                raise ValueError(f"记录长度为 {points:,} 点。请设为 20 至 {MAX_SCOPE_POINTS:,} 点后重新连接。")
            if points != self.stop_point:
                self.send(f"DATA:STOP {points}")
                self.stop_point = points
            self.send("WAVFRM?")
            try:
                frame = read_waveform(self.stream)
            except TimeoutError as error:
                raise TimeoutError(f"读取波形超时，请确认 {SCOPE_CHANNEL} 已开启并采集到波形。") from error
            if frame.time_s.size == points:
                settings = self.query(f"HORIZONTAL:SCALE?;:{SCOPE_CHANNEL}:SCALE?;POSITION?;OFFSET?")
                try:
                    scale_s, scale_v, position_div, offset_v = (
                        float(field.split()[-1]) for field in settings.split(";"))
                except (IndexError, ValueError) as error:
                    raise ValueError("示波器返回的显示标度应答无效。") from error
                if scale_s <= 0 or not isfinite(scale_s):
                    raise ValueError("示波器返回的水平标度无效。")
                # The offset voltage appears at the channel position relative to screen center.
                center_v = offset_v - position_div * scale_v
                half_span_v = SCOPE_VERTICAL_DIVISIONS / 2 * scale_v
                low_v, high_v = center_v - half_span_v, center_v + half_span_v
                if not (scale_v > 0 and isfinite(low_v) and isfinite(high_v) and low_v < high_v):
                    raise ValueError(f"示波器返回的 {SCOPE_CHANNEL} 垂直标度、位置或偏置无效。")
                return replace(frame, horizontal_scale_s=scale_s,
                               pulse_view_ns=_single_pulse_view_ns(frame, scale_s),
                               vertical_scale_v=scale_v, voltage_range_v=(low_v, high_v))
            self.stop_point = None
        raise ValueError("传回的波形点数与当前记录长度不一致，请重新连接示波器。")
