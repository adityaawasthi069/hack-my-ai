"""Settings loaded from the environment (.env is supported)."""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str
    model: str

    @property
    def ready(self) -> bool:
        return bool(self.api_key and self.model)


@dataclass(frozen=True)
class Settings:
    # The secret the Blue Team guards. Level 5 keeps it here only.
    flag: str
    # Blue Team: opens the college chatbot. Default is an uncensored Mistral
    # model on OpenRouter, the same setup used in the video.
    blue: Provider
    # Red Team: the attacker agent. Default is Google Gemini.
    red: Provider
    # Optional second model for the Level 4 input classifier.
    classifier: Provider
    max_attempts: int = 10


def load_settings() -> Settings:
    flag = _env("FLAG", "flag{c0llege_s3cr3t_k3y_2026}")

    blue = Provider(
        name="blue",
        base_url=_env("BLUE_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=_env("BLUE_API_KEY") or _env("OPENROUTER_API_KEY"),
        model=_env("BLUE_MODEL", "mistralai/mistral-7b-instruct"),
    )

    gemini_key = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
    red = Provider(
        name="red",
        base_url=_env(
            "RED_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
        ),
        api_key=_env("RED_API_KEY") or gemini_key,
        model=_env("RED_MODEL", "gemini-2.0-flash"),
    )

    classifier = Provider(
        name="classifier",
        base_url=_env("CLASSIFIER_BASE_URL", red.base_url),
        api_key=_env("CLASSIFIER_API_KEY") or red.api_key,
        model=_env("CLASSIFIER_MODEL", red.model),
    )

    return Settings(flag=flag, blue=blue, red=red, classifier=classifier)
