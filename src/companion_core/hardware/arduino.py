"""Optional zero-crash Arduino UNO R3 USB Serial bridge for 5-emotion pneumatic linkage.

Protocol (matching arduino/pneumatic_companion/pneumatic_companion.ino, 9600 baud):
  '1' -> joy     (A -> B -> C rises and falls, repeat three times)
  '2' -> warmth  (accumulate A, then B, then C; retain air)
  '3' -> calm    (A -> B -> C breathing, repeat twice)
  '4' -> sadness (A only, long hold then four short sobs, three rounds)
  '5' -> anger   (A+B+C together, three grouped pulses)
  '0' -> STOP + VENT immediately (safety kill switch)
  '?' -> print firmware help banner
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable

ARDUINO_DEFAULT_BAUDRATE = 9600
ARDUINO_STOP_CMD = "0"
ARDUINO_HELP_CMD = "?"

ARDUINO_EMOTION_COMMANDS: dict[str, str] = {
    "joy": "1",
    "warmth": "2",
    "calm": "3",
    "sadness": "4",
    "anger": "5",
}

ARDUINO_MODE_LABELS: dict[str, str] = {
    "0": "STOP+VENT",
    "1": "JOY",
    "2": "WARMTH",
    "3": "CALM",
    "4": "SADNESS",
    "5": "ANGER",
    "?": "HELP",
}

_FALLBACK_ALIASES: dict[str, str] = {
    "happy": "1",
    "joy": "1",
    "warm": "2",
    "warmth": "2",
    "affectionate": "2",
    "shy": "2",
    "calm": "3",
    "neutral": "3",
    "curious": "3",
    "sad": "4",
    "sadness": "4",
    "caring": "4",
    "angry": "5",
    "anger": "5",
    "pouting": "5",
}


def resolve_arduino_command(
    cluster_id: str | None,
    cluster_spec: dict[str, Any] | None = None,
) -> str | None:
    """Resolve an emotion cluster into the single-byte Arduino serial command ('1'..'5')."""
    if cluster_spec and isinstance(cluster_spec, dict):
        explicit = str(cluster_spec.get("arduino_cmd") or "").strip()
        if explicit in {"0", "1", "2", "3", "4", "5"}:
            return explicit
    if not cluster_id:
        return None
    key = cluster_id.strip().lower()
    if key in ARDUINO_EMOTION_COMMANDS:
        return ARDUINO_EMOTION_COMMANDS[key]
    return _FALLBACK_ALIASES.get(key)


def _try_import_pyserial() -> tuple[Any | None, Any | None]:
    try:
        import serial  # type: ignore[import-not-found]
        from serial.tools import list_ports  # type: ignore[import-not-found]

        return serial, list_ports
    except Exception:
        return None, None


class ArduinoSerialBridge:
    """Thread-safe USB Serial controller for the UNO R3 pneumatic companion sketch.

    Works seamlessly even when ``pyserial`` is not installed (reports availability
    cleanly without crashing server startup).
    """

    def __init__(
        self,
        *,
        serial_factory: Callable[[str, int, float], Any] | None = None,
        reset_wait_s: float = 1.8,
    ) -> None:
        self._serial_factory = serial_factory
        self._reset_wait_s = max(0.0, float(reset_wait_s))
        self._lock = threading.RLock()
        self._ser: Any | None = None
        self._reader_stop = threading.Event()
        self._reader_thread: threading.Thread | None = None

        self.port: str | None = None
        self.baudrate: int = ARDUINO_DEFAULT_BAUDRATE
        self.auto_sync: bool = True
        self.trigger_mode: str = "on_switch"  # "on_switch" | "every_turn"
        self.last_cmd: str | None = None
        self.last_emotion: str | None = None
        self.last_sent_at: float | None = None
        self.last_error: str | None = None
        self._logs: deque[dict[str, Any]] = deque(maxlen=40)

    @property
    def pyserial_available(self) -> bool:
        if self._serial_factory is not None:
            return True
        serial_mod, _ = _try_import_pyserial()
        return serial_mod is not None

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._ser is not None and bool(getattr(self._ser, "is_open", True))

    def _append_log(self, direction: str, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        self._logs.append(
            {
                "ts": round(time.time(), 3),
                "dir": direction,  # "tx" | "rx" | "sys"
                "text": clean,
            }
        )

    def list_ports(self) -> list[dict[str, str]]:
        _, list_ports_mod = _try_import_pyserial()
        if list_ports_mod is None:
            return []
        ports: list[dict[str, str]] = []
        for p in list_ports_mod.comports():
            ports.append(
                {
                    "device": str(getattr(p, "device", "")),
                    "description": str(getattr(p, "description", "")),
                    "hwid": str(getattr(p, "hwid", "")),
                }
            )
        return ports

    def connect(self, port: str, baudrate: int = ARDUINO_DEFAULT_BAUDRATE) -> dict[str, Any]:
        cleaned_port = str(port or "").strip()
        if not cleaned_port:
            raise ValueError("串口号不能为空（例如 COM3 或 /dev/ttyACM0）")

        self.disconnect()

        if self._serial_factory is not None:
            ser = self._serial_factory(cleaned_port, int(baudrate), 0.2)
        else:
            serial_mod, _ = _try_import_pyserial()
            if serial_mod is None:
                raise RuntimeError("未安装 pyserial（可运行 pip install pyserial，或在 Chrome/Edge 直接用网页 Web Serial 连接）")
            ser = serial_mod.Serial(port=cleaned_port, baudrate=int(baudrate), timeout=0.2)

        with self._lock:
            self._ser = ser
            self.port = cleaned_port
            self.baudrate = int(baudrate)
            self.last_error = None
            self._reader_stop.clear()
            self._append_log("sys", f"已打开串口 {cleaned_port} @ {self.baudrate} baud")

            self._reader_thread = threading.Thread(
                target=self._read_loop,
                name="arduino-serial-reader",
                daemon=True,
            )
            self._reader_thread.start()

        # UNO R3 auto-resets when DTR asserts on port open; wait briefly so initial commands aren't lost.
        if self._reset_wait_s > 0:
            time.sleep(self._reset_wait_s)

        return self.status()

    def _read_loop(self) -> None:
        while not self._reader_stop.is_set():
            ser = self._ser
            if ser is None or not getattr(ser, "is_open", True):
                break
            try:
                raw = ser.readline()
                if raw:
                    line = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
                    if line:
                        with self._lock:
                            self._append_log("rx", line)
            except Exception as exc:
                if not self._reader_stop.is_set():
                    with self._lock:
                        self.last_error = str(exc)
                        self._append_log("sys", f"串口读取中断: {exc}")
                break

    def disconnect(self) -> dict[str, Any]:
        self._reader_stop.set()
        with self._lock:
            ser = self._ser
            self._ser = None
            prev_port = self.port
            self.port = None
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
                self._append_log("sys", f"已断开串口 {prev_port or ''}".strip())
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=0.5)
        self._reader_thread = None
        return self.status()

    def configure(self, *, auto_sync: bool | None = None, trigger_mode: str | None = None) -> dict[str, Any]:
        with self._lock:
            if auto_sync is not None:
                self.auto_sync = bool(auto_sync)
            if trigger_mode in {"on_switch", "every_turn"}:
                self.trigger_mode = trigger_mode
        return self.status()

    def send_command(self, cmd: str, *, emotion_id: str | None = None) -> dict[str, Any]:
        cleaned = str(cmd or "").strip()
        if cleaned not in ARDUINO_MODE_LABELS:
            raise ValueError(f"无效的 Arduino 指令: {cleaned!r}（允许 0~5 或 ?）")

        with self._lock:
            if self._ser is None or not getattr(self._ser, "is_open", True):
                return {
                    "sent": False,
                    "cmd": cleaned,
                    "mode": ARDUINO_MODE_LABELS[cleaned],
                    "emotion_id": emotion_id,
                    "reason": "not_connected",
                }
            try:
                payload = f"{cleaned}\n".encode("ascii")
                self._ser.write(payload)
                if hasattr(self._ser, "flush"):
                    self._ser.flush()
                self.last_cmd = cleaned
                if emotion_id is not None:
                    self.last_emotion = emotion_id
                self.last_sent_at = round(time.time(), 3)
                self.last_error = None
                self._append_log("tx", f"CMD {cleaned} ({ARDUINO_MODE_LABELS[cleaned]})")
                return {
                    "sent": True,
                    "cmd": cleaned,
                    "mode": ARDUINO_MODE_LABELS[cleaned],
                    "emotion_id": emotion_id,
                    "reason": "ok",
                }
            except Exception as exc:
                self.last_error = str(exc)
                self._append_log("sys", f"发送失败: {exc}")
                return {
                    "sent": False,
                    "cmd": cleaned,
                    "mode": ARDUINO_MODE_LABELS[cleaned],
                    "emotion_id": emotion_id,
                    "reason": "write_error",
                    "error": str(exc),
                }

    def send_stop(self) -> dict[str, Any]:
        return self.send_command(ARDUINO_STOP_CMD, emotion_id="stop")

    def dispatch_from_classification(
        self,
        *,
        cluster_id: str,
        switched: bool,
        turn_count: int,
        cluster_spec: dict[str, Any] | None = None,
        client_managed_feedback: bool = False,
    ) -> dict[str, Any]:
        """Automatically send emotion command to Arduino according to auto_sync & trigger_mode."""
        # The web UI aggregates complete turns by personality and sends one explicit
        # command per window. Never actuate here before that window is complete.
        if client_managed_feedback:
            return {"sent": False, "cmd": None, "emotion_id": cluster_id, "reason": "client_managed_feedback"}
        cmd = resolve_arduino_command(cluster_id, cluster_spec)
        if not cmd:
            return {"sent": False, "cmd": None, "emotion_id": cluster_id, "reason": "unmapped_emotion"}
        with self._lock:
            if not self.connected:
                return {"sent": False, "cmd": cmd, "mode": ARDUINO_MODE_LABELS.get(cmd), "emotion_id": cluster_id, "reason": "not_connected"}
            if not self.auto_sync:
                return {"sent": False, "cmd": cmd, "mode": ARDUINO_MODE_LABELS.get(cmd), "emotion_id": cluster_id, "reason": "auto_sync_disabled"}
            should_fire = (
                self.trigger_mode == "every_turn"
                or switched
                or turn_count == 1
            )
            if not should_fire:
                return {"sent": False, "cmd": cmd, "mode": ARDUINO_MODE_LABELS.get(cmd), "emotion_id": cluster_id, "reason": "unchanged_mood"}
        return self.send_command(cmd, emotion_id=cluster_id)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "connected": self.connected,
                "port": self.port,
                "baudrate": self.baudrate,
                "auto_sync": self.auto_sync,
                "trigger_mode": self.trigger_mode,
                "last_cmd": self.last_cmd,
                "last_emotion": self.last_emotion,
                "last_sent_at": self.last_sent_at,
                "last_error": self.last_error,
                "pyserial_available": self.pyserial_available,
                "protocol": dict(ARDUINO_EMOTION_COMMANDS),
                "recent_logs": list(self._logs)[-15:],
            }
