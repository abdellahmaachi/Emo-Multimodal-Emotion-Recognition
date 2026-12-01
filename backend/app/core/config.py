"""Validated backend settings, loaded from the environment and the root .env.

Environment variables override .env values; missing values use the local defaults
from .env.example. Importing this module creates no directories, database clients
or AI models. Relative paths are resolved against the project root, not the cwd.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, MongoDsn, TypeAdapter, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Configuration shared by backend modules using ``settings.FIELD_NAME``."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        validate_default=True,
    )

    APP_NAME: str = Field(default="Emo API", min_length=1)
    APP_ENV: str = Field(default="development", min_length=1)
    APP_DEBUG: bool = True
    API_HOST: str = Field(default="127.0.0.1", min_length=1)
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    API_RELOAD: bool = True
    LOG_LEVEL: Literal["critical", "error", "warning", "info", "debug", "trace"] = "info"

    MONGODB_URI: str = Field(default="mongodb://127.0.0.1:27017", repr=False)
    MONGODB_DATABASE: str = Field(default="emo_dev", min_length=1)
    MONGODB_SERVER_SELECTION_TIMEOUT_MS: int = Field(default=5000, gt=0)

    # Pydantic Settings decodes environment lists as JSON, as in .env.example.
    CORS_ALLOW_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:4200", "http://127.0.0.1:4200"]
    )
    CORS_ALLOW_CREDENTIALS: bool = False

    MODEL_ARTIFACTS_DIR: Path = Path("checkpoints")
    TEXT_MODEL_PATH: Path = Path("checkpoints/text")
    AUDIO_MODEL_PATH: Path = Path("checkpoints/audio/model.pt")
    VISION_MODEL_PATH: Path = Path("checkpoints/vision/model.pt")
    FUSION_MODEL_PATH: Path = Path("checkpoints/fusion/model.pt")
    MODEL_DEVICE: str = Field(default="cpu", pattern=r"^(cpu|cuda(?::[0-9]+)?|mps)$")

    TEMP_DIR: Path = Path("tmp")
    UPLOAD_DIR: Path = Path("tmp/uploads")
    MAX_UPLOAD_SIZE_BYTES: int = Field(default=52428800, gt=0)
    TEMP_FILE_TTL_SECONDS: int = Field(default=3600, gt=0)
    TEMP_CLEANUP_ENABLED: bool = True

    @field_validator("APP_NAME", "APP_ENV", "API_HOST", "MONGODB_DATABASE")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The value must not be blank")
        return value

    @field_validator("MONGODB_URI")
    @classmethod
    def validate_mongodb_uri(cls, value: str) -> str:
        # Syntax validation only: no DNS lookup or MongoDB connection.
        TypeAdapter(MongoDsn).validate_python(value)
        return value

    @field_validator("MONGODB_DATABASE")
    @classmethod
    def validate_database_name(cls, value: str) -> str:
        if any(char in value for char in '/\\. "$*<>:|?\x00'):
            raise ValueError("The MongoDB database name contains forbidden characters")
        if len(value.encode("utf-8")) >= 64:
            raise ValueError("The MongoDB database name must be shorter than 64 bytes")
        return value

    @field_validator("CORS_ALLOW_ORIGINS")
    @classmethod
    def validate_cors_origins(cls, values: list[str]) -> list[str]:
        for value in values:
            origin = TypeAdapter(HttpUrl).validate_python(value)
            if (
                origin.username is not None
                or origin.password is not None
                or origin.path not in (None, "/")
                or origin.query is not None
                or origin.fragment is not None
                or value != str(origin).rstrip("/")
            ):
                raise ValueError("CORS origins must be HTTP(S) origins without a path")
        return values

    @field_validator(
        "MODEL_ARTIFACTS_DIR",
        "TEXT_MODEL_PATH",
        "AUDIO_MODEL_PATH",
        "VISION_MODEL_PATH",
        "FUSION_MODEL_PATH",
        "TEMP_DIR",
        "UPLOAD_DIR",
        mode="before",
    )
    @classmethod
    def resolve_project_path(cls, value: str | Path) -> Path:
        if isinstance(value, str) and not value.strip():
            raise ValueError("The path must not be blank")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        # Artifacts and temporary directories need not exist at startup.
        return path.resolve()


settings = Settings()
