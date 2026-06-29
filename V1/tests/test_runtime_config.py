import importlib


def reload_runtime_config(monkeypatch, **env):
    keys = {
        "REDIS_HOST",
        "REDIS_PORT",
        "ES_HOST",
        "ES_PORT",
        "ES_USER",
        "ES_PASSWORD",
        "ES_KEY",
        "ES_SCHEME",
        "ES_VERIFY_CERTS",
        "FEAST_URL",
        "TRITON_GRPC_URL",
        "FLASK_HOST",
        "FLASK_PORT",
    }
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))

    import data_exchange_center.config as runtime_config

    runtime_config = importlib.reload(runtime_config)
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    return runtime_config


def test_runtime_settings_use_defaults(monkeypatch):
    runtime_config = reload_runtime_config(monkeypatch)

    settings = runtime_config.get_settings(load_dotenv=False)

    assert settings.redis.host == "localhost"
    assert settings.redis.port == 6379
    assert settings.elasticsearch.url == "http://localhost:9200"
    assert settings.elasticsearch.user == "elastic"
    assert settings.elasticsearch.password == "changeme"
    assert settings.elasticsearch.verify_certs is False
    assert settings.feast.url == "http://localhost:6566/get-online-features"
    assert settings.triton.grpc_url == "localhost:8001"
    assert settings.flask.host == "0.0.0.0"
    assert settings.flask.port == 5000
    assert settings.flask.url == "http://localhost:5000"


def test_runtime_settings_read_environment_overrides(monkeypatch):
    runtime_config = reload_runtime_config(
        monkeypatch,
        REDIS_HOST="redis",
        REDIS_PORT="6380",
        ES_HOST="es",
        ES_PORT="9443",
        ES_SCHEME="https",
        ES_USER="svc",
        ES_PASSWORD="secret",
        ES_VERIFY_CERTS="true",
        FEAST_URL="http://feast:6566/get-online-features",
        TRITON_GRPC_URL="triton:8001",
        FLASK_HOST="127.0.0.1",
        FLASK_PORT="5050",
    )

    settings = runtime_config.get_settings(load_dotenv=False)

    assert settings.redis.host == "redis"
    assert settings.redis.port == 6380
    assert settings.elasticsearch.url == "https://es:9443"
    assert settings.elasticsearch.auth == ("svc", "secret")
    assert settings.elasticsearch.verify_certs is True
    assert settings.feast.url == "http://feast:6566/get-online-features"
    assert settings.triton.grpc_url == "triton:8001"
    assert settings.flask.host == "127.0.0.1"
    assert settings.flask.port == 5050
    assert settings.flask.url == "http://127.0.0.1:5050"


def test_es_key_is_supported_as_legacy_password_alias(monkeypatch):
    runtime_config = reload_runtime_config(monkeypatch, ES_KEY="legacy-secret")

    settings = runtime_config.get_settings(load_dotenv=False)

    assert settings.elasticsearch.password == "legacy-secret"
