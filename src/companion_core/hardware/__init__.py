"""Hardware linkage adapters for companion-core (Arduino UNO R3 serial bridge)."""

from .arduino import (
    ARDUINO_DEFAULT_BAUDRATE,
    ARDUINO_EMOTION_COMMANDS,
    ARDUINO_HELP_CMD,
    ARDUINO_MODE_LABELS,
    ARDUINO_STOP_CMD,
    ArduinoSerialBridge,
    resolve_arduino_command,
)

__all__ = [
    "ARDUINO_DEFAULT_BAUDRATE",
    "ARDUINO_EMOTION_COMMANDS",
    "ARDUINO_HELP_CMD",
    "ARDUINO_MODE_LABELS",
    "ARDUINO_STOP_CMD",
    "ArduinoSerialBridge",
    "resolve_arduino_command",
]
