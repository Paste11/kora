"""Swappable reasoning engines for Kora."""

from kora_os.brains.base import Brain, BrainReply, ToolCallRecord
from kora_os.brains.claude_brain import ClaudeBrain
from kora_os.brains.local_kora import LocalKoraBrain
from kora_os.brains.router import BrainRouter

__all__ = [
    "Brain",
    "BrainReply",
    "BrainRouter",
    "ClaudeBrain",
    "LocalKoraBrain",
    "ToolCallRecord",
]
