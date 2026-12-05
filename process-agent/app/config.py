import os
from dataclasses import dataclass


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    model: str = "claude-opus-5-5"
    interview_effort: str = "medium"
    synthesis_effort: str = "high"
    fallbacks: bool = True  # server-side refusal fallbacks (Claude API only; turn off on Bedrock/Vertex/Foundry)
    demo: bool = False  # scripted interviewer and sample profile, no API calls
    db_path: str = "data/process_agent.db"
    admin_password: str = ""  # empty = no login (local use only)
    # Speech to text for the voice interview:
    #   browser - the employee's browser transcribes (free; the audio goes to the browser maker's service)
    #   whisper - this server transcribes with a local Whisper model; the audio never leaves it
    #   off     - text only
    stt: str = "browser"
    whisper_model: str = "ivrit-ai/whisper-large-v3-turbo-ct2"  # Whisper fine-tuned for Hebrew

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model=os.environ.get("PA_MODEL", cls.model),
            interview_effort=os.environ.get("PA_INTERVIEW_EFFORT", cls.interview_effort),
            synthesis_effort=os.environ.get("PA_SYNTHESIS_EFFORT", cls.synthesis_effort),
            fallbacks=_flag("PA_FALLBACKS", "1"),
            demo=_flag("PA_DEMO", "0"),
            db_path=os.environ.get("PA_DB", cls.db_path),
            admin_password=os.environ.get("PA_ADMIN_PASSWORD", ""),
            stt=os.environ.get("PA_STT", cls.stt).strip().lower(),
            whisper_model=os.environ.get("PA_WHISPER_MODEL", cls.whisper_model),
        )
