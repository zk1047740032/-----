"""Adjust one running operating point while preserving the read-back timing and current."""

from concurrent.futures import CancelledError
from dataclasses import dataclass
from itertools import chain
from threading import Event

from pulse_board_port import SHAPE_BYTEORDER, SHAPE_REGISTER_MAX, PulseBoardReadbackError
from waveform_core.leveling import AXES, STEP, LevelingSession, moved
from waveform_simulation import evaluate_scope_frame


CURRENT_STEP_CENTIAMP = 100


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
    total_current_centiamp: int | None = None
    setup_required: bool = False


def run_single_adjustment(settings, pulse_board, main_board, capture, cancelled, *,
                          on_progress, on_y_confirmed, on_measurement, on_passed=None):
    """Drive the existing leveling session using verified board transactions and fresh frames."""
    phase = "核对起始 y 值"
    uncertain_write = ""
    last_y = settings.initial_y
    last_main = None
    main_checked = False
    current_reply = None
    setup_required = False
    evaluated = 0
    pending_review = False

    def report_progress(message):
        nonlocal phase
        if cancelled.is_set():
            raise CancelledError
        phase = message
        on_progress(message)

    def outcome(status, message):
        mask = None if last_main is None else last_main.enabled_drivers
        current = None if last_main is None else last_main.total_current_centiamp
        return SingleAdjustmentOutcome(status, message, evaluated, last_y, mask, current, setup_required)

    def read_main():
        nonlocal last_main
        last_main = None
        last_main = main_board.read_state()
        return last_main

    def check_main(expected_mask, expected_current):
        last_main.check_ready()
        if (not last_main.drivers_match(expected_mask) or last_main.timing != initial_main.timing
                or last_main.total_current_centiamp != expected_current):
            raise ValueError(f"预期使能 0x{expected_mask:02X}、总电流 {expected_current / 100:.2f} A，"
                             f"工况为 {initial_main.frequency_hz} Hz / {initial_main.pulse_width_ns} ns。"
                             f"0x44 回读 {last_main.describe()}。")

    def check_original_currents():
        if last_main.stage_currents_centiamp != initial_main.stage_currents_centiamp:
            raise ValueError(f"主控板三路电流与起始工作点不符。"
                             f"起始 {initial_main.describe()}。0x44 回读 {last_main.describe()}。")

    def switch_main(mask):
        nonlocal last_main, uncertain_write
        report_progress(f"0x30 设置主控板使能掩码 0x{mask:02X}")
        uncertain_write = "主控板设置使能 0x30"
        last_main = None
        last_main = main_board.set_enabled(mask, cancelled=cancelled)
        uncertain_write = ""
        on_progress(f"0x40 Enable set ok。0x44 {last_main.describe()}。")
        check_main(mask, 0)

    def ramp_current(start, target):
        nonlocal last_main, current_reply, uncertain_write
        if start == target:
            return
        step = CURRENT_STEP_CENTIAMP if target > start else -CURRENT_STEP_CENTIAMP
        for current in chain(range(start + step, target, step), (target,)):
            report_progress(f"0xA1 设置主控板总电流 {current / 100:.2f} A")
            if current_reply is not None and current > sum(current_reply.limits_centiamp):
                raise ValueError(f"目标超过上次回读的三级上限之和。{current_reply.describe()}。")
            uncertain_write = "主控板设置总电流 0xA1"
            last_main = None
            current_reply, last_main = main_board.set_current(current, expected_mask=original_enable,
                                                              cancelled=cancelled)
            uncertain_write = ""
            on_progress(f"{current_reply.describe()}。0x44 {last_main.describe()}。")
            check_main(original_enable, current)

    def shutdown():
        nonlocal last_main
        if last_main is not None and last_main.drivers_match(0):
            return "主控板使能保持关闭。"
        last_main = None
        try:
            last_main = main_board.set_enabled(0, cancelled=Event())
        except (OSError, ValueError) as error:
            return f"主控板关闭状态待确认。{error}"
        return "已确认主控板使能关闭。"

    try:
        bounds = dict.fromkeys(AXES, (0, SHAPE_REGISTER_MAX))
        session = LevelingSession(initial_y=settings.initial_y, bounds=bounds)
        report_progress("核对起始 y 值")
        pulse = pulse_board.read_state()
        last_y = pulse.y_values
        if last_y != settings.initial_y:
            setup_required = True
            raise ValueError("脉冲板当前 y 与已设置的起点不符，请在右侧重新设置 y 值。")
        report_progress("读取主控板起始工作点")
        main_checked = True
        initial_main = read_main()
        original_enable = initial_main.requested_drivers
        original_current = initial_main.total_current_centiamp
        check_main(original_enable, original_current)
        if not original_enable:
            raise ValueError("主控板当前未使能，请确认设备已在当前工况运行。")
        on_progress(f"起始 0x44 {initial_main.describe()}。")

        capture_phase = "采集起始波形"
        while True:
            report_progress(capture_phase)
            with capture(cancelled) as frame:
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
                if cancelled.is_set():
                    raise CancelledError
                action = state["next_action"]
                if action is None:
                    status = "passed" if state["status"] == "flat" else "completed"
                    message = state["message"]
                    if status == "passed" and on_passed is not None:
                        report_progress("保存达标波形的示波器截图")
                        try:
                            path = on_passed(last_main.timing, last_y)
                        except (OSError, ValueError) as error:
                            return outcome("screenshot_failed", f"{message} 截图保存失败。{error}")
                        message = f"{message} 示波器截图已保存到 {path}。"
                    return outcome(status, message)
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
            read_main()
            check_main(original_enable, original_current)
            check_original_currents()
            if original_current > 0xFFFF:
                raise ValueError("原总电流超出 0xA1 的 16 位设定范围。")

            ramp_current(original_current, 0)
            switch_main(0)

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

            report_progress("核对主控板关使能和 0 A 起点")
            read_main()
            check_main(0, 0)
            switch_main(original_enable)
            ramp_current(0, original_current)
            report_progress("核对主控板恢复后的工作点")
            check_original_currents()
            session.mark_applied()
            capture_phase = f"采集{change}后的波形"
    except Exception as error:
        stopped = isinstance(error, CancelledError)
        message = "已停止单次调整。" if stopped else f"{phase}失败。{str(error) or type(error).__name__}"
        if uncertain_write and "结果未知" not in message:
            message += f" {uncertain_write} 的结果未知。"
        if main_checked:
            message += shutdown()
        if pending_review:
            message += "当前 y 值待新采集复评。"
        setup_required = setup_required or uncertain_write == "脉冲板设置 y 0x42"
        return outcome("stopped" if stopped else "failed", message)
