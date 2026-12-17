"""The container build's prerequisites, checked without building anything.

A Docker build takes several gigabytes and many minutes on this project, so the
failures worth catching cheaply are the ones that are decidable from the repo
alone: a `COPY` naming a path that is not there, a service whose build context
does not exist, or a directory that exists locally only because something wrote
into it and would be absent from a fresh clone.

That last case is the one that motivated this file. `frontend/public/` was
empty, so Git would not have carried it, and the runner stage's
`COPY --from=builder /app/public ./public` would have failed for anyone who
cloned the repository — on a machine where it built perfectly.
"""

from __future__ import annotations

import importlib.util
import re
import sys

import pytest
import yaml

from cricketvision.constants import PROJECT_ROOT

# `scripts/` is not a package, so load the pin checker the same way
# tests/test_score_reel.py loads the reel scorer.
_spec = importlib.util.spec_from_file_location(
    "_check_pins", PROJECT_ROOT / "scripts" / "check_pins.py"
)
check_pins = importlib.util.module_from_spec(_spec)
sys.modules["_check_pins"] = check_pins
_spec.loader.exec_module(check_pins)

COMPOSE = PROJECT_ROOT / "docker-compose.yml"
BACKEND_DOCKERFILE = PROJECT_ROOT / "Dockerfile"
FRONTEND_DOCKERFILE = PROJECT_ROOT / "frontend" / "Dockerfile"


def _copy_sources(dockerfile) -> list[str]:
    """Local paths a Dockerfile copies from its build context.

    `COPY --from=<stage>` reads from an earlier stage rather than the context,
    so those are skipped; only context paths can be checked against the repo.
    """
    sources: list[str] = []
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.upper().startswith("COPY "):
            continue
        if "--from=" in line:
            continue
        parts = re.split(r"\s+", line)[1:]
        # The last argument is the destination inside the image.
        sources.extend(p for p in parts[:-1] if not p.startswith("--"))
    return sources


class TestCompose:
    def test_it_is_valid_yaml_with_the_expected_services(self) -> None:
        compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
        assert {"db", "api", "frontend"} <= set(compose["services"])

    def test_every_build_context_and_dockerfile_exists(self) -> None:
        compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
        for name, service in compose["services"].items():
            build = service.get("build")
            if not build:
                continue
            context = PROJECT_ROOT / build["context"]
            assert context.is_dir(), f"{name}: missing build context {context}"
            dockerfile = context / build.get("dockerfile", "Dockerfile")
            assert dockerfile.is_file(), f"{name}: missing {dockerfile}"

    def test_the_optional_worker_is_behind_a_profile(self) -> None:
        """A single GPU cannot serve the API and a separate worker at once, so
        the celery services must not start with a plain `docker compose up`."""
        compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
        for name in ("redis", "worker"):
            assert "celery" in compose["services"][name].get("profiles", []), name

    def test_the_api_waits_for_a_healthy_database(self) -> None:
        """Its first action is to create tables; starting early is a crash."""
        compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
        assert compose["services"]["api"]["depends_on"]["db"]["condition"] == (
            "service_healthy"
        )


class TestDockerfileCopies:
    @pytest.mark.parametrize(
        "dockerfile, root",
        [
            (BACKEND_DOCKERFILE, PROJECT_ROOT),
            (FRONTEND_DOCKERFILE, PROJECT_ROOT / "frontend"),
        ],
        ids=["backend", "frontend"],
    )
    def test_every_copied_path_exists(self, dockerfile, root) -> None:
        for source in _copy_sources(dockerfile):
            if any(ch in source for ch in "*?[") or source == ".":
                continue  # globs may legitimately match nothing
            assert (root / source).exists(), f"{dockerfile.name} copies missing {source}"

    def test_the_frontend_public_directory_survives_a_clone(self) -> None:
        """The runner stage copies it unconditionally, and Git does not carry
        empty directories — so it needs a file in it, not just to exist here."""
        public = PROJECT_ROOT / "frontend" / "public"
        assert public.is_dir()
        assert any(public.iterdir()), "frontend/public/ is empty; add a .gitkeep"

    def test_the_frontend_context_excludes_host_node_modules(self) -> None:
        """Copying a Windows/macOS `node_modules` into a Linux image installs
        native binaries built for the wrong platform, over the ones `npm ci`
        just produced correctly."""
        ignore = (PROJECT_ROOT / "frontend" / ".dockerignore").read_text(encoding="utf-8")
        assert "node_modules" in ignore.split()
        assert ".next" in ignore.split()

    def test_the_backend_context_excludes_the_data(self) -> None:
        """Datasets and weights are bind-mounted; baking them in would add
        gigabytes to the image and to every build."""
        ignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").split()
        for entry in ("data/", "datasets/", "outputs/", "models/", ".venv"):
            assert entry in ignore, entry


class TestDependencyPins:
    """The image must contain the libraries the results were measured with.

    This is not hypothetical. A rebuild installed Ultralytics 8.4.145 where
    every number in `docs/experiments.md` had been produced against 8.4.140,
    and nothing anywhere reported it: the requirement was `>=8.3.0`, which
    both satisfy. A floor is a claim that anything newer will do, and for a
    project whose output is measurements that claim is false.
    """

    def test_every_requirement_is_an_exact_pin(self) -> None:
        loose = check_pins.unpinned_requirements()
        assert not loose, f"not pinned to an exact version: {loose}"

    def test_the_installed_environment_matches_the_pins(self) -> None:
        """Runs against whatever interpreter the suite is using, so it fails on
        the host and inside the container alike."""
        drifted, missing = check_pins.check()
        assert not drifted, f"installed versions differ from requirements.txt: {drifted}"
        assert not missing, f"pinned but not installed: {missing}"

    def test_the_dockerfile_pins_torch(self) -> None:
        """torch comes from the CUDA index rather than PyPI, so it is not in
        requirements.txt and needs pinning where it is installed."""
        text = BACKEND_DOCKERFILE.read_text(encoding="utf-8")
        assert "torch==" in text and "torchvision==" in text

    def test_the_build_verifies_its_own_pins(self) -> None:
        """Otherwise this suite only ever checks the dev machine, which is not
        where the drift happened."""
        text = BACKEND_DOCKERFILE.read_text(encoding="utf-8")
        assert "check_pins.py" in text


class TestFrontendProxyWiring:
    """The dockerised dashboard talks to the API through Next's rewrite.

    That rewrite is the one piece of configuration this project has where a
    wrong value produces a stack that looks completely healthy and is
    completely broken: `docker compose ps` reported all three containers
    healthy while every API call through the dashboard returned 500, because
    the frontend was proxying to `localhost:8000` inside its own container.

    Two facts make it easy to get wrong, and both are asserted here.

    1. `rewrites()` runs during `next build` and is frozen into
       `.next/routes-manifest.json`, so a runtime environment variable cannot
       change it. It must be a build argument.
    2. The proxy target and the browser-facing URL are resolved by different
       machines and must not share a variable: the Next server needs the
       compose service name, and the browser cannot resolve that name at all.
    """

    NEXT_CONFIG = PROJECT_ROOT / "frontend" / "next.config.mjs"

    def _frontend_service(self) -> dict:
        compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
        return compose["services"]["frontend"]

    def test_the_proxy_target_is_a_build_arg_not_a_runtime_variable(self) -> None:
        build = self._frontend_service().get("build")
        assert isinstance(build, dict), "frontend build must be a mapping carrying args"
        args = build.get("args") or {}
        assert "API_PROXY_URL" in args, (
            "frontend must pass API_PROXY_URL as a build arg; set at runtime it is "
            "ignored, because next build freezes rewrites into routes-manifest.json"
        )

    def test_the_proxy_target_points_at_the_api_service(self) -> None:
        args = self._frontend_service()["build"]["args"]
        assert args["API_PROXY_URL"] == "http://api:8000"

    def test_the_browser_facing_url_is_not_a_compose_service_name(self) -> None:
        """`http://api:8000` resolves on the compose network and nowhere else.

        The browser uses NEXT_PUBLIC_API_URL for the job WebSocket, so pointing
        it at a service name breaks live progress with no visible error.
        """
        service = self._frontend_service()
        args = service.get("build", {}).get("args") or {}
        for source in (args, service.get("environment") or {}):
            public = str(source.get("NEXT_PUBLIC_API_URL", ""))
            assert "//api:" not in public, (
                f"NEXT_PUBLIC_API_URL={public!r} is resolved by the browser, "
                "which cannot reach a compose service name"
            )

    def test_next_config_prefers_the_server_only_variable(self) -> None:
        config = self.NEXT_CONFIG.read_text(encoding="utf-8")
        assert "API_PROXY_URL" in config
        # The fallback order matters: the server-only variable must win, or the
        # compose build silently reverts to the browser-facing one.
        assert config.index("API_PROXY_URL") < config.index(
            "process.env.NEXT_PUBLIC_API_URL"
        ), "API_PROXY_URL must take precedence over NEXT_PUBLIC_API_URL"

    def test_the_dockerfile_declares_both_build_args(self) -> None:
        dockerfile = FRONTEND_DOCKERFILE.read_text(encoding="utf-8")
        assert re.search(r"^ARG\s+API_PROXY_URL", dockerfile, re.M)
        assert re.search(r"^ARG\s+NEXT_PUBLIC_API_URL", dockerfile, re.M)
