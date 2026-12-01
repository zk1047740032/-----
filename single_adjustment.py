"""Adjust one running operating point while preserving the read-back timing and current."""

from concurrent.futures import CancelledError
from dataclasses import dataclass

from pulse_board_port import SHAPE_BYTEORDER, SHAPE_REGISTER_MAX, PulseBoardReadbackError
from waveform_core.leveling import AXES, STEP, LevelingSession, moved
from waveform_simulation import evaluate_scope_frame


@dataclass(frozen=True)
class SingleAdjustmentSettings:
    initial_y: tuple[int, int, int]
    thresholds: dict[str, float | dict[str, float]]
    red_windows: dict[str, tuple[float, float]]
    auto_y0: bool


@dataclass(frozen=True)
class SingleAdjustmentOutcome:
    status: str
    message: str
    evaluated: int = 0
    y_values: tuple[int, int, int] | None = None
    enabled_drivers: int | None = None
    current_centiamp: int | None = None
    setup_required: bool = False


def _check_main_state(state, expected_mask):
    if state.alarms:
        raise ValueError(f"主控板报告报警 0x{state.alarms:04X}。")
    if not state.interlock_ok:
        raise ValueError("主控板联锁未允许激光器运行。")
    if state.enabled_drivers != expected_mask or state.requested_drivers != expected_mask:
        raise ValueError("主控板驱动回读与预期使能状态不符。")


def run_single_adjustment(settings, pulse_board, main_board, capture, cancelled, *,
                          on_progress, on_y_confirmed, on_measurement):
    """Drive the existing leveling session using verified board transactions and fresh frames."""
    phase = "核对起始 y 值"
    uncertain_write = ""
    last_y = settings.initial_y
    enabled = current = None
    setup_required = False
    evaluated = 0
    pending_review = False

    def report_progress(message):
        nonlocal phase
        if cancelled.is_set():
            raise CancelledError
        phase = message
        on_progress(message)

    try:
        bounds = dict.fromkeys(AXES, (0, SHAPE_REGISTER_MAX))
        session = LevelingSession(initial_y=settings.initial_y, bounds=bounds)
        report_progress("核对起始 y 值")
        pulse = pulse_board.read_state()
        last_y = pulse.y_values
        if last_y != settings.initial_y:
            setup_required = True
            raise ValueError("脉冲板当前 y 与已设置的起点不符，请在右侧重新设置 y 值。")
        report_progress("读取主控板电流和使能")
        initial_main = main_board.read_state()
        enabled, current = initial_main.enabled_drivers, initial_main.current_centiamp
        if not enabled:
            raise ValueError("主控板当前未使能，请确认设备已在当前工况运行。")
        _check_main_state(initial_main, enabled)
        original_enable, original_current = enabled, current

        capture_phase = "采集起始波形"
        while True:
            report_progress(capture_phase)
            frame = capture(cancelled)
            if cancelled.is_set():
                raise CancelledError
            if frame.acquisition_id is None:
                raise ValueError("示波器未确认本次新采集。")
            index = evaluated + 1
            report_progress("评价起始波形" if index == 1 else "复评新采集波形")
            record, item = evaluate_scope_frame(
                frame, settings.thresholds, index=index, window=session.window,
                red_windows=settings.red_windows if index == 1 else None,
                auto_y0=settings.auto_y0 if index == 1 else False,
            )
            if cancelled.is_set():
                raise CancelledError
            if index == 1:
                state = session.start(record, item.report, acquisition_id=frame.acquisition_id)
            else:
                state = session.observe(record, item.report, applied=session.pending_move is not None,
                                        acquisition_id=frame.acquisition_id)
            evaluated = index
            pending_review = False
            on_measurement(frame, item)
            action = state["next_action"]
            if action is None:
                return SingleAdjustmentOutcome("passed" if state["status"] == "flat" else "completed",
                                               state["message"], evaluated, last_y, enabled, current)
            if action["kind"] == "repeat":
                capture_phase = "同参数复采"
                continue

            axis, step = action["axis"], action["step"]
            target = moved(last_y, action)
            if axis not in AXES or abs(step) != STEP or any(not 0 <= y <= SHAPE_REGISTER_MAX for y in target):
                raise ValueError("试调超出单轴步长或 y 寄存器范围。")
            change = "试调" if action["kind"] == "trial" else "回退"
            report_progress(f"{change} {axis} {step:+d}，核对板卡状态")
            observed_pulse = pulse_board.read_state()
            if observed_pulse != pulse:
                last_y = observed_pulse.y_values
                setup_required = True
                raise ValueError("脉冲板参数已改变，请核对当前工况和 y 值。")
            before = main_board.read_state()
            enabled, current = before.enabled_drivers, before.current_centiamp
            _check_main_state(before, original_enable)
            if current != original_current:
                raise ValueError("主控板电流已改变，请核对当前工况。")

            report_progress("主控板关使能")
            uncertain_write = "主控板关使能 0x30"
            disabled = main_board.set_enabled(0, cancelled=cancelled)
            uncertain_write = ""
            enabled, current = disabled.enabled_drivers, disabled.current_centiamp

            report_progress(f"脉冲板{change} {axis} {step:+d}")
            uncertain_write = "脉冲板设置 y 0x42"
            try:
                reply = pulse_board.set_shape_raw(*(y.to_bytes(2, SHAPE_BYTEORDER) for y in target),
                                                  pulse.index_d, cancelled=cancelled)
            except PulseBoardReadbackError as error:
                uncertain_write = ""
                last_y = error.state.y_values
                pending_review = True
                on_y_confirmed(last_y)
                setup_required = True
                raise
            uncertain_write = ""
            last_y = reply.y_values
            pending_review = True
            on_y_confirmed(last_y)
            if last_y != target or reply.index_d != pulse.index_d or reply.timing != pulse.timing:
                setup_required = True
                raise ValueError("脉冲板 y、index_d 或工况回读与预期不符。")
            pulse = reply

            report_progress("主控板写回调整前电流")
            uncertain_write = "主控板设置电流 0xA1"
            main_board.set_current(original_current, cancelled=cancelled)
            uncertain_write = ""
            current = original_current

            report_progress("核对恢复使能前的主控板状态")
            before_enable = main_board.read_state()
            enabled, current = before_enable.enabled_drivers, before_enable.current_centiamp
            _check_main_state(before_enable, 0)
            if current != original_current:
                raise ValueError("主控板状态帧电流回读与调整前电流不符。")

            report_progress("主控板恢复原使能")
            uncertain_write = "主控板恢复使能 0x30"
            restored = main_board.set_enabled(original_enable, cancelled=cancelled)
            uncertain_write = ""
            enabled, current = restored.enabled_drivers, restored.current_centiamp
            _check_main_state(restored, original_enable)
            if current != original_current:
                raise ValueError("主控板恢复使能后的电流回读与调整前电流不符。")
            session.mark_applied()
            capture_phase = f"采集{change}后的波形"
    except CancelledError:
        message = "已停止单次调整。"
        if enabled == 0:
            message += "主控板使能保持关闭。"
        if pending_review:
            message += "当前 y 值待新采集复评。"
        return SingleAdjustmentOutcome("stopped", message, evaluated, last_y, enabled, current)
    except Exception as error:
        detail = str(error) or type(error).__name__
        message = f"{phase}失败。{detail}"
        if uncertain_write and "结果未知" not in detail:
            message += f" {uncertain_write} 的结果未知。"
        if pending_review:
            message += "当前 y 值待新采集复评。"
        setup_required = setup_required or uncertain_write == "脉冲板设置 y 0x42"
        return SingleAdjustmentOutcome("failed", message, evaluated, last_y, enabled, current, setup_required)
