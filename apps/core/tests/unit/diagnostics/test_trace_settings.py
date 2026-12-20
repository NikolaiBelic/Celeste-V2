import pytest

from celeste.config.settings import (
    Settings,
    load_settings,
)


def test_tracing_disabled_by_default(
    tmp_path,
):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path,
    )

    assert settings.trace_enabled is False


def test_trace_directory(
    tmp_path,
):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path,
    )

    assert settings.trace_dir == (
        tmp_path / "logs" / "cognitive"
    )


def test_tracing_enabled_in_dev(
    tmp_path,
):

    settings = Settings(
        environment="dev",
        data_dir=tmp_path,
        trace_enabled=True,
    )

    assert settings.trace_enabled is True


def test_tracing_rejected_in_prod(
    tmp_path,
):

    with pytest.raises(
        ValueError,
        match="only available in DEV",
    ):

        Settings(
            environment="prod",
            data_dir=tmp_path,
            trace_enabled=True,
        )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("1", True),
        ("false", False),
        ("0", False),
        (" TRUE ", True),
    ],
)
def test_load_trace_configuration(
    monkeypatch,
    tmp_path,
    value,
    expected,
):

    monkeypatch.setenv(
        "CELESTE_ENV",
        "dev",
    )

    monkeypatch.setenv(
        "CELESTE_DATA_DIR",
        str(tmp_path),
    )

    monkeypatch.setenv(
        "CELESTE_TRACE_ENABLED",
        value,
    )

    settings = load_settings()

    assert settings.trace_enabled is expected


def test_rejects_invalid_trace_configuration(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setenv(
        "CELESTE_ENV",
        "dev",
    )

    monkeypatch.setenv(
        "CELESTE_DATA_DIR",
        str(tmp_path),
    )

    monkeypatch.setenv(
        "CELESTE_TRACE_ENABLED",
        "invalid",
    )

    with pytest.raises(ValueError):

        load_settings()