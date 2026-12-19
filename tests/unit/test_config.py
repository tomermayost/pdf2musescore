from pathlib import Path

import pytest

from pdf2musescore.config import AppConfig, ConfigError, DEFAULT_BUG_REPORT_URL, default_config_path, load_config


def test_defaults_when_no_file(tmp_path):
    cfg = load_config(tmp_path / "missing.toml", environ={})
    assert cfg == AppConfig()
    assert cfg.render_dpi == 400
    assert cfg.cpu_threads == 0
    assert cfg.background_priority is False
    assert cfg.log_level == "INFO"
    assert cfg.third_party_log_level == "INFO"
    assert cfg.check_updates is True
    assert cfg.bug_report_url == DEFAULT_BUG_REPORT_URL


def test_file_values_loaded(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text(
        'log_level = "debug"\n'
        'third_party_log_level = "warning"\n'
        'musescore_path = "C:/M/MuseScore4.exe"\n'
        'render_dpi = 250\n'
        'check_updates = false\n'
        'bug_report_url = "https://bugs.example.workers.dev/report"\n'
    )
    cfg = load_config(f, environ={})
    assert cfg.log_level == "DEBUG"
    assert cfg.third_party_log_level == "WARNING"
    assert cfg.musescore_path == Path("C:/M/MuseScore4.exe")
    assert cfg.render_dpi == 250
    assert cfg.check_updates is False
    assert cfg.bug_report_url == "https://bugs.example.workers.dev/report"


def test_env_overrides_file(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('log_level = "DEBUG"\ncheck_updates = false\n')
    cfg = load_config(
        f,
        environ={
            "PDF2MSCZ_LOG_LEVEL": "error",
            "PDF2MSCZ_THIRD_PARTY_LOG_LEVEL": "debug",
            "PDF2MSCZ_CHECK_UPDATES": "1",
            "OTHER": "x",
        },
    )
    assert cfg.log_level == "ERROR"
    assert cfg.third_party_log_level == "DEBUG"
    assert cfg.check_updates is True
    assert load_config(f, environ={"PDF2MSCZ_CHECK_UPDATES": "off"}).check_updates is False
    assert (
        load_config(f, environ={"PDF2MSCZ_BUG_REPORT_URL": "https://env.example.workers.dev"}).bug_report_url
        == "https://env.example.workers.dev"
    )
    assert load_config(f, environ={"PDF2MSCZ_BUG_REPORT_URL": ""}).bug_report_url == ""


def test_unknown_key_warns(tmp_path, caplog):
    f = tmp_path / "c.toml"
    f.write_text('bogus = 1\n')
    with caplog.at_level("WARNING"):
        load_config(f, environ={})
    assert "bogus" in caplog.text


def test_empty_env_value_becomes_none(tmp_path):
    cfg = load_config(tmp_path / "x.toml", environ={"PDF2MSCZ_MUSESCORE_PATH": ""})
    assert cfg.musescore_path is None


@pytest.mark.parametrize("content", ['log_level = "LOUD"\n', 'third_party_log_level = "LOUD"\n',
                                     "render_dpi = 50\n",
                                     'render_dpi = "abc"\n', 'check_updates = "maybe"\n',
                                     "cpu_threads = true\n", "cpu_threads = 2.5\n", "cpu_threads = -2\n",
                                     'cpu_threads = "abc"\n', 'background_priority = "maybe"\n',
                                     'bug_report_url = "ftp://invalid.example"\n',
                                     "not = valid = toml\n"])
def test_invalid_values_raise(tmp_path, content):
    f = tmp_path / "c.toml"
    f.write_text(content)
    with pytest.raises(ConfigError):
        load_config(f, environ={})


def test_cpu_governor_config_toml_env_empty_and_direct_validation(tmp_path):
    f = tmp_path / "gov.toml"
    f.write_text("cpu_threads = 3\nbackground_priority = true\n")
    cfg_toml = load_config(f, environ={})
    assert cfg_toml.cpu_threads == 3
    assert cfg_toml.background_priority is True

    cfg_env = load_config(
        f,
        environ={
            "PDF2MSCZ_CPU_THREADS": "-1",
            "PDF2MSCZ_BACKGROUND_PRIORITY": "false",
        },
    )
    assert cfg_env.cpu_threads == -1
    assert cfg_env.background_priority is False

    # Empty / whitespace env falls back to defaults even when TOML set other values.
    for blank in ("", "   "):
        cfg_blank = load_config(
            f,
            environ={
                "PDF2MSCZ_CPU_THREADS": blank,
                "PDF2MSCZ_BACKGROUND_PRIORITY": blank,
            },
        )
        assert cfg_blank.cpu_threads == 0
        assert cfg_blank.background_priority is False

    for bad_env in (
        {"PDF2MSCZ_CPU_THREADS": "-2"},
        {"PDF2MSCZ_CPU_THREADS": "notint"},
        {"PDF2MSCZ_BACKGROUND_PRIORITY": "maybe"},
    ):
        with pytest.raises(ConfigError):
            load_config(tmp_path / "missing.toml", environ=bad_env)

    with pytest.raises(ConfigError):
        AppConfig(cpu_threads=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        AppConfig(cpu_threads=-2)
    with pytest.raises(ConfigError):
        AppConfig(background_priority="yes")  # type: ignore[arg-type]


def test_default_config_path_uses_appdata(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert default_config_path() == tmp_path / "pdf2musescore" / "config.toml"


def test_load_config_uses_default_path(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    p = tmp_path / "pdf2musescore"
    p.mkdir()
    (p / "config.toml").write_text('log_level = "WARNING"\n')
    assert load_config(environ={}).log_level == "WARNING"


def test_default_data_dir_absolute_when_frozen(monkeypatch, tmp_path):
    from pdf2musescore import config

    monkeypatch.setattr(config, "is_frozen", lambda: True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.default_data_dir().is_absolute()


def test_default_data_dir_resolve_oserror_falls_back(monkeypatch, tmp_path):
    from pathlib import Path

    from pdf2musescore import config

    monkeypatch.setattr(config, "is_frozen", lambda: True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    def boom(self, *a, **k):
        raise OSError("x")

    monkeypatch.setattr(Path, "resolve", boom)
    assert config.default_data_dir().name == config.APP_NAME
