"""Hearing Ella, entirely offline, with a wake word in front of it.

faster-whisper runs the transcription locally on the CPU - no audio is
uploaded anywhere. The wake word matters for privacy rather than
performance: the microphone is sampled continuously, but audio is only
transcribed and kept once Ella actually says Kora's name. Everything
else is discarded in the buffer.

Model weights are pulled through huggingface_hub, which defaults to a
cache under %USERPROFILE% on C:. C: has ~6 GB free on this machine, so
HF_HOME is redirected to the storage path in kora_os.settings *before*
faster_whisper is imported - after the import it is too late.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from kora_os.settings import (
    HUGGINGFACE_CACHE_DIRECTORY,
    VOICE_CHUNK_SECONDS,
    VOICE_SAMPLE_RATE,
    VOICE_SILENCE_THRESHOLD,
    WAKE_WORDS,
    WHISPER_MODEL_SIZE,
)


def _redirect_model_cache() -> None:
    """Point HuggingFace at the storage drive before any model download."""

    HUGGINGFACE_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HUGGINGFACE_CACHE_DIRECTORY))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HUGGINGFACE_CACHE_DIRECTORY))


_model: Any = None


def load_model(size: str = WHISPER_MODEL_SIZE) -> Any:
    """Load Whisper once and reuse it. First call downloads the weights."""

    global _model

    if _model is not None:
        return _model

    _redirect_model_cache()

    from faster_whisper import WhisperModel

    # int8 on CPU: roughly 4x faster than float32 on this i3 with no
    # meaningful accuracy loss for dictation.
    _model = WhisperModel(
        size,
        device="cpu",
        compute_type="int8",
        download_root=str(HUGGINGFACE_CACHE_DIRECTORY),
    )

    return _model


def transcribe_file(path: str | Path, size: str = WHISPER_MODEL_SIZE) -> str:
    """Transcribe an audio file to text."""

    model = load_model(size)
    segments, _info = model.transcribe(str(path), beam_size=1, language="en")

    return " ".join(segment.text.strip() for segment in segments).strip()


def contains_wake_word(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in WAKE_WORDS)


class VoiceListener:
    """Continuous mic capture that only surfaces speech after a wake word."""

    def __init__(
        self,
        on_utterance: Callable[[str], Any],
        model_size: str = WHISPER_MODEL_SIZE,
    ) -> None:
        self.on_utterance = on_utterance
        self.model_size = model_size
        self._running = False

    def _transcribe_chunk(self, audio: Any) -> str:
        import numpy as np

        model = load_model(self.model_size)

        # Whisper wants mono float32 at 16 kHz, which is what the stream
        # is configured to deliver.
        samples = np.asarray(audio, dtype="float32").flatten()

        if float(np.abs(samples).mean()) < VOICE_SILENCE_THRESHOLD:
            return ""  # room tone, not speech - skip the expensive part

        segments, _info = model.transcribe(samples, beam_size=1, language="en")
        return " ".join(segment.text.strip() for segment in segments).strip()

    def run(self) -> None:
        """Block and listen. Intended to run on its own thread."""

        import sounddevice as sd

        self._running = True
        frames = int(VOICE_SAMPLE_RATE * VOICE_CHUNK_SECONDS)

        with sd.InputStream(
            samplerate=VOICE_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=frames,
        ) as stream:
            while self._running:
                audio, overflowed = stream.read(frames)

                if overflowed:
                    continue

                try:
                    text = self._transcribe_chunk(audio)
                except Exception:
                    continue

                if not text or not contains_wake_word(text):
                    # Discarded without being stored anywhere.
                    continue

                # Strip the wake word so "Kora, what's on D:" becomes the
                # actual question.
                cleaned = text
                for word in WAKE_WORDS:
                    cleaned = cleaned.lower().replace(word, "", 1).strip(" ,.")

                if cleaned:
                    self.on_utterance(cleaned)

    def stop(self) -> None:
        self._running = False
