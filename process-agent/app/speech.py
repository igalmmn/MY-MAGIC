"""Server-side speech to text, for PA_STT=whisper: the employee's audio is transcribed here and never stored.

Claude reads text only, so the voice interview transcribes speech first. By default the employee's browser does
that (PA_STT=browser); with PA_STT=whisper this server does, with a local Whisper model (needs `faster-whisper`).
"""

import os
import tempfile
import threading
from typing import Protocol

MAX_AUDIO_BYTES = 15 * 1024 * 1024  # about 10 minutes of compressed speech


class SpeechError(RuntimeError):
    pass


class Transcriber(Protocol):
    def transcribe(self, audio: bytes, suffix: str) -> str: ...


class WhisperTranscriber:
    """Loads the model on first use, then keeps it in memory. One transcription at a time."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise SpeechError("תמלול בשרת דורש התקנה של faster-whisper (ראו README).") from e
            self._model = WhisperModel(self.model_name, device="auto", compute_type="default")
        return self._model

    def transcribe(self, audio: bytes, suffix: str) -> str:
        with self._lock:
            model = self._load()
            # The audio goes to a temporary file for the decoder, and is deleted right after.
            fd, path = tempfile.mkstemp(suffix=suffix)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(audio)
                segments, _ = model.transcribe(path, language="he", vad_filter=True)
                return " ".join(s.text.strip() for s in segments).strip()
            finally:
                os.remove(path)
