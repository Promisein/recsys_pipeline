import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"


def _load_dotenv(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    raw_value = _env(name, str(default)).strip().lower()
    return raw_value in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class RedisSettings:
    host: str
    port: int


@dataclass(frozen=True)
class ElasticsearchSettings:
    scheme: str
    host: str
    port: int
    user: str
    password: str
    verify_certs: bool

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}"

    @property
    def auth(self) -> tuple[str, str]:
        return self.user, self.password


@dataclass(frozen=True)
class FeastSettings:
    url: str


@dataclass(frozen=True)
class TritonSettings:
    grpc_url: str


@dataclass(frozen=True)
class FlaskSettings:
    host: str
    port: int

    @property
    def url(self) -> str:
        client_host = "localhost" if self.host == "0.0.0.0" else self.host
        return f"http://{client_host}:{self.port}"


@dataclass(frozen=True)
class RuntimeSettings:
    redis: RedisSettings
    elasticsearch: ElasticsearchSettings
    feast: FeastSettings
    triton: TritonSettings
    flask: FlaskSettings


def get_settings(load_dotenv: bool = True) -> RuntimeSettings:
    if load_dotenv:
        _load_dotenv()
    es_password = os.getenv("ES_PASSWORD") or os.getenv("ES_KEY") or "changeme"

    return RuntimeSettings(
        redis=RedisSettings(
            host=_env("REDIS_HOST", "localhost"),
            port=_env_int("REDIS_PORT", 6379),
        ),
        elasticsearch=ElasticsearchSettings(
            scheme=_env("ES_SCHEME", "http"),
            host=_env("ES_HOST", "localhost"),
            port=_env_int("ES_PORT", 9200),
            user=_env("ES_USER", "elastic"),
            password=es_password,
            verify_certs=_env_bool("ES_VERIFY_CERTS", False),
        ),
        feast=FeastSettings(
            url=_env("FEAST_URL", "http://localhost:6566/get-online-features"),
        ),
        triton=TritonSettings(
            grpc_url=_env("TRITON_GRPC_URL", "localhost:8001"),
        ),
        flask=FlaskSettings(
            host=_env("FLASK_HOST", "0.0.0.0"),
            port=_env_int("FLASK_PORT", 5000),
        ),
    )


settings = get_settings()
