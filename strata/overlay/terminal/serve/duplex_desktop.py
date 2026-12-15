"""Local desktop input. The caller must confirm each action before execute().

Preview and import never touch the desktop. Input goes to the current desktop
and focus at execution time; this API does not bind approval to a window.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import unicodedata

__all__ = ["TOOLS", "preview", "execute"]

_MAX_TEXT = 512
_MAX_SCROLL = 10
_BUTTONS = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010)}
# Only navigation keys and explicitly listed selection/word-navigation chords.
_NAV_KEYS = {
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "home": 0x24, "end": 0x23, "page_up": 0x21, "page_down": 0x22,
}
_HOTKEYS = {
    prefix + key: (modifiers, vk)
    for prefix, modifiers, keys in (
        ("", (), _NAV_KEYS),
        ("shift+", (0xA0,), _NAV_KEYS),
        ("ctrl+", (0xA2,), ("left", "right", "home", "end")),
        ("ctrl+shift+", (0xA2, 0xA0), ("left", "right", "home", "end")),
    )
    for key in keys
    for vk in (_NAV_KEYS[key],)
}


def _tool(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            },
        },
    }


_COORDS = {
    axis: {
        "type": "integer", "minimum": 0, "maximum": 1000,
        "description": f"{axis.upper()} coordinate on the primary display, normalized to 0–1000 from the top left.",
    }
    for axis in ("x", "y")
}
TOOLS = [
    _tool("desktop_click", "Click once on the primary display after user confirmation.", {
        **_COORDS, "button": {"type": "string", "enum": list(_BUTTONS)},
    }),
    _tool("desktop_scroll", "Move to a primary-display point and scroll vertically after user confirmation.", {
        **_COORDS, "steps": {
            "type": "integer", "minimum": -_MAX_SCROLL, "maximum": _MAX_SCROLL,
            "not": {"const": 0}, "description": "Wheel detents: positive up, negative down, never zero.",
        },
    }),
    _tool("desktop_type_text", "Type literal single-line Unicode text into the focused application after user confirmation. Does not submit it.", {
        "text": {"type": "string", "minLength": 1, "maxLength": _MAX_TEXT},
    }),
    _tool("desktop_hotkey", "Send an allowlisted navigation or selection hotkey after user confirmation.", {
        "keys": {"type": "string", "enum": list(_HOTKEYS)},
    }),
]


def _validate(name, arguments):
    if type(name) is not str:
        raise ValueError("Unknown desktop tool.")
    if type(arguments) is not dict:
        raise ValueError("Arguments must be an object.")
    if name in ("desktop_click", "desktop_scroll"):
        field = "button" if name == "desktop_click" else "steps"
        if arguments.keys() != {"x", "y", field}:
            raise ValueError(f"Expected exactly x, y, and {field}.")
        x, y, value = (arguments[key] for key in ("x", "y", field))
        if any(type(coord) is not int or not 0 <= coord <= 1000 for coord in (x, y)):
            raise ValueError("Coordinates must be integers from 0 through 1000.")
        if field == "button":
            if type(value) is not str or value not in _BUTTONS:
                raise ValueError("Button must be left or right.")
        elif type(value) is not int or value == 0 or abs(value) > _MAX_SCROLL:
            raise ValueError(f"Steps must be a nonzero integer from -{_MAX_SCROLL} through {_MAX_SCROLL}.")
        return x, y, value
    if name == "desktop_type_text":
        text = arguments.get("text")
        if arguments.keys() != {"text"} or type(text) is not str or not 1 <= len(text) <= _MAX_TEXT:
            raise ValueError(f"Expected only text, with 1–{_MAX_TEXT} characters.")
        if any(unicodedata.category(char) in {"Cc", "Cs", "Zl", "Zp"} for char in text):
            raise ValueError("Text must be single-line, with no control characters or unpaired surrogates.")
        return (text,)
    if name == "desktop_hotkey":
        keys = arguments.get("keys")
        if arguments.keys() != {"keys"} or type(keys) is not str or keys not in _HOTKEYS:
            raise ValueError("Expected only an allowlisted keys string.")
        return (keys,)
    raise ValueError("Unknown desktop tool.")


def preview(name: str, arguments: dict) -> str:
    """Describe an action without input or platform calls; invalid input raises ValueError.

    Text is shown in full with non-ASCII characters escaped, so invisible or
    directional characters cannot change the appearance of the prompt.
    """
    values = _validate(name, arguments)
    if name == "desktop_click":
        x, y, button = values
        return f"{button.capitalize()}-click at ({x}, {y}) on the primary display."
    if name == "desktop_scroll":
        x, y, steps = values
        return f"Scroll {'up' if steps > 0 else 'down'} {abs(steps)} wheel step(s) at ({x}, {y}) on the primary display."
    if name == "desktop_type_text":
        return f"Type into the focused application: {ascii(values[0])}"
    return f"Press {values[0]} in the focused application."


class _MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class _InputData(ctypes.Union):
    _fields_ = [("mouse", _MouseInput), ("keyboard", _KeyboardInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("data", _InputData)]


def _mouse(flags, x=0, y=0, data=0):
    return _Input(0, _InputData(mouse=_MouseInput(x, y, data & 0xFFFFFFFF, flags, 0, 0)))


def _key(vk, flags=0, scan=0):
    return _Input(1, _InputData(keyboard=_KeyboardInput(vk, scan, flags, 0, 0)))


def _events(name, values):
    # Map to SendInput's absolute range. Omitting VIRTUALDESK maps it to the
    # primary display, without depending on DPI-virtualized screen metrics.
    if name in ("desktop_click", "desktop_scroll"):
        x, y, value = values
        events = [_mouse(0x8001, (x * 65535 + 500) // 1000, (y * 65535 + 500) // 1000)]
        if name == "desktop_click":
            events.extend(_mouse(flag) for flag in _BUTTONS[value])
        else:
            events.append(_mouse(0x0800, data=value * 120))
        return events
    if name == "desktop_type_text":
        encoded = values[0].encode("utf-16-le")
        return [_key(0, flag, encoded[i] | (encoded[i + 1] << 8))
                for i in range(0, len(encoded), 2) for flag in (0x0004, 0x0006)]
    modifiers, vk = _HOTKEYS[values[0]]
    # Navigation keys are extended keys. Release modifiers in reverse order.
    return ([_key(mod) for mod in modifiers] + [_key(vk, 0x0001), _key(vk, 0x0003)]
            + [_key(mod, 0x0002) for mod in reversed(modifiers)])


def _send(send_input, events):
    batch = (_Input * len(events))(*events)
    return send_input(len(batch), batch, ctypes.sizeof(_Input))


def _release_pending(sent_events):
    """Build release-only cleanup for input that was only partially queued."""
    pending = {}
    for event in sent_events:
        if event.type == 1:
            key = event.data.keyboard
            flags = key.dwFlags & ~0x0002
            identity = (key.wVk, key.wScan, flags)
            if key.dwFlags & 0x0002:
                pending.pop(identity, None)
            else:
                pending[identity] = _key(key.wVk, flags | 0x0002, key.wScan)
        else:
            for down, up in _BUTTONS.values():
                if event.data.mouse.dwFlags == down:
                    pending[(down,)] = _mouse(up)
                elif event.data.mouse.dwFlags == up:
                    pending.pop((down,), None)
    return list(reversed(pending.values()))


def execute(name: str, arguments: dict) -> dict:
    """Synchronously queue one already-confirmed action; success is not an app acknowledgment."""
    try:
        values = _validate(name, arguments)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if sys.platform != "win32":
        return {"ok": False, "error": "Desktop input is available only on Windows."}
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        send_input = user32.SendInput
        send_input.argtypes = (wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int)
        send_input.restype = wintypes.UINT
        key_state = user32.GetAsyncKeyState
        key_state.argtypes = (ctypes.c_int,)
        key_state.restype = ctypes.c_short
        # Avoid interacting with an in-progress drag or turning an otherwise
        # allowed input into a different chord through already-held modifiers.
        if any(key_state(vk) & 0x8000 for vk in (1, 2, 4, 5, 6, 0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return {"ok": False, "error": "Release held mouse buttons and modifier keys before retrying."}
        events = _events(name, values)
        ctypes.set_last_error(0)
        sent = _send(send_input, events)
        if sent != len(events):
            error = ctypes.get_last_error()
            pending = _release_pending(events[:sent])
            released = not pending or _send(send_input, pending) == len(pending)
            return {"ok": False, "error": "Windows did not queue all input events; do not retry automatically.",
                    "sent": sent, "winerror": error, "release_complete": released}
    except OSError:
        return {"ok": False, "error": "Windows desktop input is unavailable."}
    return {"ok": True}
