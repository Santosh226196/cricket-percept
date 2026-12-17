"""Runtime settings, and the "it starts after a clone" guarantee.

The README, the setup script and `.env.example` all tell a new user to copy the
template and run the server. These tests hold that promise to account: the
copied template must produce a stack that starts with no external services
running, and a cleared variable must fall back rather than break.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cricketvision.constants import PROJECT_ROOT

ENV_EXAMPLE = PROJECT_ROOT / ".env.example"


def build_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """Construct Settings from a clean environment plus the given variables.

    The real ``.env`` on the developer's machine must not leak in, or the test
    would pass or fail depending on local configuration.
    """
    from api.database import Settings

    for key in list(env) + [
        "CV_DATABASE_URL", "CV_CELERY_BROKER_URL", "CV_CORS_ORIGINS",
        "CV_UPLOAD_DIR", "CV_OUTPUT_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    return Settings(_env_file=None)


class TestDatabaseUrl:
    def test_defaults_to_sqlite(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No configuration at all must still produce a working database."""
        settings = build_settings(monkeypatch)
        assert settings.database_url.startswith("sqlite:///")

    def test_the_sqlite_path_is_absolute(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A relative SQLite path would create a different, empty database
        depending on which directory the server was started from."""
        settings = build_settings(monkeypatch)
        assert "cricketvision.db" in settings.database_url
        assert str(PROJECT_ROOT.as_posix()) in settings.database_url

    def test_a_blank_value_falls_back_to_sqlite(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`CV_DATABASE_URL=` in a .env file reads as the empty string, which
        would otherwise override the default and hand SQLAlchemy an unparseable
        URL. Blank has to mean "unset"."""
        settings = build_settings(monkeypatch, CV_DATABASE_URL="")
        assert settings.database_url.startswith("sqlite:///")

    def test_whitespace_is_also_treated_as_blank(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = build_settings(monkeypatch, CV_DATABASE_URL="   ")
        assert settings.database_url.startswith("sqlite:///")

    def test_an_explicit_url_is_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        url = "postgresql+psycopg://user:pass@db:5432/cricket"
        assert build_settings(monkeypatch, CV_DATABASE_URL=url).database_url == url

    def test_surrounding_whitespace_is_stripped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A trailing space in a .env line is invisible and would otherwise
        produce a confusing connection failure."""
        url = "postgresql+psycopg://user:pass@db:5432/cricket"
        settings = build_settings(monkeypatch, CV_DATABASE_URL=f"  {url}  ")
        assert settings.database_url == url


class TestWorkerSelection:
    def test_no_broker_means_the_in_process_worker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert build_settings(monkeypatch).use_celery is False

    def test_a_blank_broker_means_the_in_process_worker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert build_settings(monkeypatch, CV_CELERY_BROKER_URL="  ").use_celery is False

    def test_a_broker_switches_to_celery(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build_settings(
            monkeypatch, CV_CELERY_BROKER_URL="redis://localhost:6379/0"
        )
        assert settings.use_celery is True


class TestPaths:
    def test_relative_paths_resolve_against_the_project_root(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not the working directory — otherwise `make api` and
        `python scripts/run_pipeline.py` would disagree about where uploads go."""
        settings = build_settings(monkeypatch)
        assert settings.upload_path == PROJECT_ROOT / "data" / "uploads"
        assert settings.output_path == PROJECT_ROOT / "outputs"

    def test_absolute_paths_are_left_alone(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings = build_settings(monkeypatch, CV_UPLOAD_DIR=str(tmp_path))
        assert settings.upload_path == tmp_path

    def test_cors_origins_split_on_commas(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = build_settings(
            monkeypatch, CV_CORS_ORIGINS="http://a.test, http://b.test ,"
        )
        assert settings.cors_origin_list == ["http://a.test", "http://b.test"]


class TestEnvExample:
    """The template is documentation that is executed, so it is tested."""

    def _active_values(self) -> dict[str, str]:
        values: dict[str, str] = {}
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if match := re.match(r"^([A-Z_0-9]+)=(.*)$", line):
                values[match.group(1)] = match.group(2).strip()
        return values

    def test_it_exists_and_parses(self) -> None:
        assert ENV_EXAMPLE.exists()
        assert self._active_values()

    def test_copying_it_does_not_require_a_running_postgres(self) -> None:
        """The whole point of the SQLite default. An active Postgres URL here
        means `cp .env.example .env` produces a server that hangs on startup
        for anyone who has not also started a database."""
        database_url = self._active_values().get("CV_DATABASE_URL", "")
        assert not database_url.startswith("postgresql"), (
            ".env.example activates a Postgres URL, so copying it breaks the "
            "documented zero-setup start. Comment it out and leave the default."
        )

    def test_copying_it_does_not_require_a_running_redis(self) -> None:
        """Same argument for the job broker: blank means the in-process worker,
        which needs nothing else running."""
        assert not self._active_values().get("CV_CELERY_BROKER_URL")

    def test_it_ships_no_real_credentials(self) -> None:
        """A template with a key in it is a key in the repository."""
        for name in ("ROBOFLOW_API_KEY", "HF_TOKEN"):
            assert self._active_values().get(name, "") == ""

    def test_every_variable_it_sets_is_one_the_app_reads(self) -> None:
        """A stale variable in the template is a silently ignored setting."""
        from api.database import Settings

        known = {f"CV_{name.upper()}" for name in Settings.model_fields}
        # Consumed by docker compose and the frontend rather than by Settings.
        external = {
            "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "REDIS_URL",
            "ROBOFLOW_API_KEY", "HF_TOKEN", "NEXT_PUBLIC_API_URL",
        }
        unknown = set(self._active_values()) - known - external
        assert not unknown, f".env.example sets variables nothing reads: {sorted(unknown)}"
