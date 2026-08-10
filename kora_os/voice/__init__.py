"""Offline speech in and out. Nothing audio-related leaves this machine."""

from kora_os.voice.listener import VoiceListener, transcribe_file
from kora_os.voice.speaker import Speaker

__all__ = ["Speaker", "VoiceListener", "transcribe_file"]
