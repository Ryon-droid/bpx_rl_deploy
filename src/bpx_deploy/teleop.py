"""Non-blocking Linux terminal keyboard teleoperation with guaranteed termios restore."""

from __future__ import annotations

import select
import sys
from typing import Sequence

from .constants import CMD_BOUNDS


class KeyboardTeleop:
    """cbreak terminal teleop: w/s vx +-0.1, a/d vy +-0.1, q/e wz +-0.2, space zero, x soft exit."""

    def __init__(self, initial_cmd: Sequence[float] = (0.0, 0.0, 0.0)):
        self.cmd = [float(x) for x in initial_cmd]
        self.quit_requested = False
        self._fd = None
        self._old_settings = None

    def __enter__(self) -> "KeyboardTeleop":
        if sys.stdin.isatty():
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            print(
                "[Teleop] w/s: vx +-0.1 | a/d: vy +-0.1 | q/e: wz +-0.2 | space: zero | x: soft exit",
                flush=True,
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None and self._old_settings is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            self._fd = None
            self._old_settings = None

    def poll(self) -> None:
        if self._fd is None:
            return
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = sys.stdin.read(1).lower()
            if ch == "w":
                self.cmd[0] += 0.1
            elif ch == "s":
                self.cmd[0] -= 0.1
            elif ch == "a":
                self.cmd[1] += 0.1
            elif ch == "d":
                self.cmd[1] -= 0.1
            elif ch == "q":
                self.cmd[2] += 0.2
            elif ch == "e":
                self.cmd[2] -= 0.2
            elif ch == " ":
                self.cmd = [0.0, 0.0, 0.0]
            elif ch == "x":
                self.quit_requested = True
            self.cmd[0] = max(-CMD_BOUNDS[0], min(CMD_BOUNDS[0], self.cmd[0]))
            self.cmd[1] = max(-CMD_BOUNDS[1], min(CMD_BOUNDS[1], self.cmd[1]))
            self.cmd[2] = max(-CMD_BOUNDS[2], min(CMD_BOUNDS[2], self.cmd[2]))
