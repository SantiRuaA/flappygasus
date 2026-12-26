"""Entrada rápida nativa de Windows (clics/teclas) y teclas globales sin admin."""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

user32 = ctypes.windll.user32

# Códigos de tecla virtual (Windows VK).
VK_MAP: dict[str, int] = {
    "space": 0x20,
    "up": 0x26,
    "w": 0x57,
    "enter": 0x0D,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "esc": 0x1B,
}

# Constantes de SendInput.
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
KEYEVENTF_KEYUP = 0x0002

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


def _get_vk(key_name: str) -> int:
    key = key_name.strip().lower()
    if key in VK_MAP:
        return VK_MAP[key]
    if len(key) == 1:
        return ord(key.upper())
    raise ValueError(f"Tecla no soportada: {key_name}")


def send_click(x: int | None = None, y: int | None = None, move_cursor: bool = True) -> None:
    """Envía un clic izquierdo rápido (opcionalmente moviendo el cursor)."""
    if move_cursor and x is not None and y is not None:
        user32.SetCursorPos(int(x), int(y))

    down = INPUT(type=INPUT_MOUSE)
    down.union.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0)
    up = INPUT(type=INPUT_MOUSE)
    up.union.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0)

    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
    time.sleep(0.01)
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))


def send_key(key_name: str = "space") -> None:
    """Envía una pulsación rápida de tecla."""
    vk = _get_vk(key_name)
    scan = user32.MapVirtualKeyW(vk, 0)

    down = INPUT(type=INPUT_KEYBOARD)
    down.union.ki = KEYBDINPUT(vk, scan, 0, 0, 0)
    up = INPUT(type=INPUT_KEYBOARD)
    up.union.ki = KEYBDINPUT(vk, scan, KEYEVENTF_KEYUP, 0, 0)

    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
    time.sleep(0.012)
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))


class HotkeyTracker:
    """Detecta pulsaciones globales en Windows sin necesitar privilegios de administrador."""

    def __init__(self) -> None:
        self._was_down: dict[int, bool] = {}

    def just_pressed(self, key_name: str) -> bool:
        vk = _get_vk(key_name)
        is_down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
        was_down = self._was_down.get(vk, False)
        self._was_down[vk] = is_down
        return is_down and not was_down
