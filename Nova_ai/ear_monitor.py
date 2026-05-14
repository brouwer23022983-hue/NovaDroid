from __future__ import annotations

import queue
from dataclasses import dataclass
from typing import Any

from .config import Settings


@dataclass(frozen=True)
class InputDeviceChoice:
    index: int
    name: str
    channels: int
    sample_rate: int


def run_ear_monitor(settings: Settings) -> int:
    try:
        import numpy as np
        import sounddevice as sd
        import tkinter as tk
    except ImportError as exc:
        print(
            "ears> audio monitor dependencies ontbreken. Run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r requirements-audio.txt"
        )
        print(f"ears> detail: {exc}")
        return 1

    choice = pick_best_input_device(sd.query_devices(), settings.speech_input_device_hint)
    if choice is None:
        print("ears> geen input device gevonden.")
        return 1

    level_queue: queue.Queue[tuple[float, float, float, float]] = queue.Queue(maxsize=8)
    root = tk.Tk()
    root.title("Nova oren")
    root.geometry("760x360")
    root.minsize(620, 300)
    root.configure(bg="#101316")

    canvas = tk.Canvas(root, bg="#101316", highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    state = {
        "left_rms": 0.0,
        "right_rms": 0.0,
        "left_peak": 0.0,
        "right_peak": 0.0,
        "status": f"{choice.index}: {choice.name} | {choice.channels} kanalen | {choice.sample_rate} Hz",
    }

    def audio_callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            state["status"] = str(status)
        if indata.size == 0:
            return
        left = indata[:, 0]
        right = indata[:, 1] if indata.shape[1] > 1 else indata[:, 0] * 0.0
        left_rms = float(np.sqrt(np.mean(np.square(left))))
        right_rms = float(np.sqrt(np.mean(np.square(right))))
        left_peak = float(np.max(np.abs(left)))
        right_peak = float(np.max(np.abs(right)))
        try:
            level_queue.put_nowait((left_rms, right_rms, left_peak, right_peak))
        except queue.Full:
            pass

    try:
        stream = sd.InputStream(
            samplerate=choice.sample_rate,
            device=choice.index,
            channels=min(2, choice.channels),
            dtype="float32",
            blocksize=int(choice.sample_rate * 0.05),
            callback=audio_callback,
        )
        stream.start()
    except Exception as exc:
        print(f"ears> audio stream kon niet starten: {exc}")
        root.destroy()
        return 1

    def draw_bar(label: str, x: int, y: int, width: int, height: int, value: float, peak: float, color: str) -> None:
        pct = level_to_percent(value)
        peak_pct = level_to_percent(peak)
        fill_width = int(width * pct / 100)
        peak_x = x + int(width * peak_pct / 100)
        canvas.create_text(x, y - 34, anchor="w", fill="#f2f5f7", font=("Segoe UI", 24, "bold"), text=label)
        canvas.create_rectangle(x, y, x + width, y + height, outline="#394049", width=2, fill="#171c20")
        canvas.create_rectangle(x, y, x + fill_width, y + height, outline="", fill=color)
        canvas.create_line(peak_x, y - 4, peak_x, y + height + 4, fill="#f2f5f7", width=2)
        canvas.create_text(
            x + width,
            y + height + 28,
            anchor="e",
            fill="#aeb7c2",
            font=("Segoe UI", 12),
            text=f"rms {value:.5f} | peak {peak:.5f}",
        )

    def redraw() -> None:
        while True:
            try:
                left_rms, right_rms, left_peak, right_peak = level_queue.get_nowait()
            except queue.Empty:
                break
            state["left_rms"] = smooth_level(state["left_rms"], left_rms)
            state["right_rms"] = smooth_level(state["right_rms"], right_rms)
            state["left_peak"] = max(left_peak, state["left_peak"] * 0.82)
            state["right_peak"] = max(right_peak, state["right_peak"] * 0.82)

        canvas.delete("all")
        width = max(1, canvas.winfo_width())
        meter_width = max(300, width - 160)
        draw_bar("Linker oor", 70, 110, meter_width, 48, state["left_rms"], state["left_peak"], "#30d5a8")
        draw_bar("Rechter oor", 70, 225, meter_width, 48, state["right_rms"], state["right_peak"], "#4da3ff")
        canvas.create_text(
            70,
            30,
            anchor="w",
            fill="#aeb7c2",
            font=("Segoe UI", 12),
            text=state["status"],
        )
        canvas.create_text(
            width - 70,
            30,
            anchor="e",
            fill="#76808c",
            font=("Segoe UI", 12),
            text="Praat of tik tegen de clip-ons",
        )
        root.after(33, redraw)

    def on_close() -> None:
        try:
            stream.stop()
            stream.close()
        finally:
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    redraw()
    root.mainloop()
    return 0


def pick_best_input_device(devices: object, hint: str) -> InputDeviceChoice | None:
    best_match: InputDeviceChoice | None = None
    best_fallback: InputDeviceChoice | None = None
    hint_lower = hint.lower()
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) <= 0:
            continue
        choice = _device_choice(index, device)
        if best_fallback is None or choice.channels > best_fallback.channels:
            best_fallback = choice
        if hint_lower and hint_lower in choice.name.lower():
            if best_match is None or choice.channels > best_match.channels:
                best_match = choice
    return best_match or best_fallback


def _device_choice(index: int, device: Any) -> InputDeviceChoice:
    return InputDeviceChoice(
        index=index,
        name=str(device.get("name", "")),
        channels=int(device.get("max_input_channels", 0)),
        sample_rate=int(float(device.get("default_samplerate", 44100))),
    )


def smooth_level(previous: float, current: float) -> float:
    if current > previous:
        return previous * 0.35 + current * 0.65
    return previous * 0.82 + current * 0.18


def level_to_percent(value: float, *, floor: float = 0.0015, ceiling: float = 0.10) -> int:
    if value <= floor:
        return 0
    if value >= ceiling:
        return 100
    return int(round(((value - floor) / (ceiling - floor)) * 100))
