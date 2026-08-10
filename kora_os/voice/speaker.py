"""Kora talking back, using the voices already installed in Windows.

pyttsx3 drives SAPI locally - no download, no cloud, no per-word cost.
Speech runs on a worker thread so a long reply never blocks the server.
"""

from __future__ import annotations

import queue
import threading
from typing import Any


class Speaker:
    """Queued text-to-speech. Safe to call from async code."""

    def __init__(self, rate: int = 185, voice_hint: str = "female") -> None:
        self.rate = rate
        self.voice_hint = voice_hint
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    @property
    def available(self) -> bool:
        try:
            import pyttsx3  # noqa: F401

            return True
        except Exception:
            return False

    def _build_engine(self) -> Any:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)

        # Pick a voice matching the hint if Windows has one; otherwise
        # whatever is installed is fine.
        try:
            for voice in engine.getProperty("voices"):
                if self.voice_hint.lower() in (voice.name or "").lower():
                    engine.setProperty("voice", voice.id)
                    break
        except Exception:
            pass

        return engine

    def _worker(self) -> None:
        try:
            engine = self._build_engine()
        except Exception as error:
            self._error = f"{type(error).__name__}: {error}"
            return

        while True:
            text = self._queue.get()

            if text is None:
                break

            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                # A failed utterance should not kill the speech thread.
                continue

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def say(self, text: str) -> None:
        """Queue text to be spoken. Returns immediately."""

        if not text.strip():
            return

        self.start()
        self._queue.put(text)

    def stop(self) -> None:
        self._queue.put(None)
