"""PS5 DualSense reader for teleoperation.

pygame runs in a SEPARATE PROCESS so SDL never gets loaded into the Isaac Sim process.

Mode-2 RC mapping (like a normal drone transmitter):
    left  stick up/down      -> climb / descend    (vz)
    left  stick left/right   -> yaw left / right   (yaw rate)
    right stick up/down      -> forward / back     (vx)
    right stick left/right   -> strafe left/right  (vy)
    Square  : discard the current episode and restart
    Options : stop recording and quit

Axis / button numbers differ between operating systems and SDL versions. Verify yours with:
    ./isaaclab.sh -p drone_crab/gamepad.py --check
move each stick and press each button, then pick the matching layout (or edit the dicts below).

This file only needs `pip install pygame` and numpy; it never imports Isaac Sim.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import subprocess
import sys
import threading
import time

AXIS_LAYOUTS = {
    # Linux kernel driver (hid-playstation / evdev): L2 = 2, R2 = 5
    "linux": dict(lx=0, ly=1, rx=3, ry=4, l2=2, r2=5),
    # SDL "game controller" ordering (Windows, macOS, Linux with HIDAPI): right stick = 2, 3
    "sdl": dict(lx=0, ly=1, rx=2, ry=3, l2=4, r2=5),
}
BUTTON_LAYOUTS = {
    "linux": dict(cross=0, circle=1, triangle=2, square=3, l1=4, r1=5, create=8, options=9, ps=10),
    "sdl": dict(cross=0, circle=1, square=2, triangle=3, create=4, ps=5, options=6, l1=9, r1=10),
}

DEADZONE = 0.08
EXPO = 0.35   # 0 = linear sticks, 1 = fully cubic (softer around the centre)


def shape(x: float, deadzone: float = DEADZONE, expo: float = EXPO) -> float:
    if abs(x) < deadzone:
        return 0.0
    s = 1.0 if x > 0 else -1.0
    x = s * (abs(x) - deadzone) / (1.0 - deadzone)
    return float((1.0 - expo) * x + expo * x ** 3)


# ----------------------------------------------------------------------------- reader side (pygame)
def _open_joystick():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        return pygame, None
    return pygame, pygame.joystick.Joystick(0)


def _stream(rate_hz: float) -> int:
    pygame, js = _open_joystick()
    if js is None:
        print(json.dumps({"error": "no controller found (connect the DualSense by USB/Bluetooth first)"}), flush=True)
        return 1
    period = 1.0 / rate_hz
    try:
        while True:
            pygame.event.pump()
            axes = [float(js.get_axis(i)) for i in range(js.get_numaxes())]
            buttons = [int(js.get_button(i)) for i in range(js.get_numbuttons())]
            print(json.dumps({"axes": axes, "buttons": buttons}), flush=True)
            time.sleep(period)
    except (KeyboardInterrupt, BrokenPipeError):
        return 0


def _check() -> int:
    pygame, js = _open_joystick()
    if js is None:
        print("No controller found. Connect the DualSense by USB or Bluetooth and try again.")
        return 1
    n_axes, n_buttons = js.get_numaxes(), js.get_numbuttons()
    print(f"Controller: {js.get_name()} | {n_axes} axes | {n_buttons} buttons")
    print("Move the sticks / press buttons. Ctrl+C to quit.\n")
    try:
        while True:
            pygame.event.pump()
            axes = " ".join(f"{i}:{js.get_axis(i):+.2f}" for i in range(n_axes))
            pressed = [i for i in range(n_buttons) if js.get_button(i)]
            print(f"\raxes {axes} | buttons pressed {pressed}        ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()
        return 0


# ----------------------------------------------------------------------------- client side (used by collect_demos.py)
class Gamepad:
    def __init__(self, layout: str = "linux", rate_hz: float = 100.0, timeout: float = 10.0):
        self.axis_map = AXIS_LAYOUTS[layout]
        self.button_map = BUTTON_LAYOUTS[layout]
        self._lock = threading.Lock()
        self._axes: list = []
        self._pressed: set = set()
        self._ready = threading.Event()
        self._error = None
        self._log: list = []
        self._trigger_touched: dict = {}
        self.grip: float = -1.0          # gripper command in [-1 (open), +1 (closed)], updated by poll()
        self._proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--stream", "--rate", str(rate_hz)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        atexit.register(self.close)
        if not self._ready.wait(timeout) or self._error:
            msg = self._error or "no data from the gamepad process. Output: " + " | ".join(self._log[-5:])
            self.close()
            raise RuntimeError(f"Gamepad init failed: {msg}")

    def _reader(self):
        prev: set = set()
        for line in self._proc.stdout:
            line = line.strip()
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._log.append(line)
                continue
            if "error" in msg:
                self._error = msg["error"]
                self._ready.set()
                return
            buttons = msg["buttons"]
            now = {name for name, idx in self.button_map.items() if idx < len(buttons) and buttons[idx]}
            with self._lock:
                self._axes = msg["axes"]
                self._pressed |= now - prev
            prev = now
            self._ready.set()
        if not self._ready.is_set():
            self._error = "gamepad process exited. Output: " + " | ".join(self._log[-5:])
            self._ready.set()

    def poll(self):
        """Returns (cmd, pressed): cmd = np.float32 [vx, vy, vz, yaw_rate] in [-1, 1]; pressed = set of button names."""
        import numpy as np

        if self._proc.poll() is not None:
            raise RuntimeError("The gamepad process died (controller unplugged?).")
        with self._lock:
            axes = list(self._axes)
            pressed = set(self._pressed)
            self._pressed.clear()

        def ax(name: str) -> float:
            i = self.axis_map[name]
            return shape(axes[i]) if i < len(axes) else 0.0

        lx, ly, rx, ry = ax("lx"), ax("ly"), ax("rx"), ax("ry")
        # stick up = negative axis value; body y points LEFT; positive yaw rate = counter-clockwise
        cmd = np.array([-ry, -rx, -ly, -lx], dtype=np.float32)

        # Triggers (raw, no dead zone): rest at -1, fully pressed +1. Some systems report exactly 0.0 until the trigger
        # is touched for the first time; treat that as "released".
        def trigger(name: str) -> float:
            i = self.axis_map.get(name)
            if i is None or i >= len(axes):
                return 0.0
            v = axes[i]
            if v == 0.0 and not self._trigger_touched.get(name, False):
                return 0.0
            self._trigger_touched[name] = True
            return min(1.0, max(0.0, (v + 1.0) / 2.0))

        # R2 squeezes the gripper closed, L2 forces it open. Both released = open (-1). Fully squeezed R2 = +1.
        self.grip = float(np.clip(2.0 * trigger("r2") - 1.0 - 2.0 * trigger("l2"), -1.0, 1.0))
        return np.clip(cmd, -1.0, 1.0), pressed

    def close(self):
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print raw axes/buttons (default)")
    ap.add_argument("--stream", action="store_true", help="internal: stream JSON lines")
    ap.add_argument("--rate", type=float, default=100.0)
    a = ap.parse_args()
    sys.exit(_stream(a.rate) if a.stream else _check())