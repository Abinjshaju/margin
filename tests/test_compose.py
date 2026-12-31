"""What `docker compose up` publishes and how much memory it may use."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAX_TOTAL_BYTES = 2 * 1024**3


@pytest.fixture(scope="module")
def services(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    if shutil.which("docker") is None:
        if os.getenv("MARGIN_REQUIRE_INTEGRATION") == "1":
            pytest.fail("docker is required when MARGIN_REQUIRE_INTEGRATION=1")
        pytest.skip("docker is not installed")
    project = tmp_path_factory.mktemp("compose")
    shutil.copy(ROOT / "docker-compose.yml", project)
    (project / ".env").touch()
    environment = {key: value for key, value in os.environ.items() if "MARGIN" not in key}
    done = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)["services"]


def test_only_the_web_app_and_the_api_are_published_and_only_locally(services) -> None:
    published = {
        name: [(port["host_ip"], port["published"]) for port in service["ports"]]
        for name, service in services.items()
        if service.get("ports")
    }
    assert published == {"api": [("127.0.0.1", "8000")], "web": [("127.0.0.1", "3000")]}


def test_everything_fits_in_two_gigabytes_without_swap(services) -> None:
    assert set(services) == {"postgres", "qdrant", "api", "worker", "web"}
    limits = {name: int(service["mem_limit"]) for name, service in services.items()}
    assert sum(limits.values()) <= MAX_TOTAL_BYTES
    assert {name: int(s["memswap_limit"]) for name, s in services.items()} == limits


def test_every_service_is_locked_down(services) -> None:
    for name, service in services.items():
        assert service["read_only"] is True, name
        assert service["cap_drop"] == ["ALL"], name
        assert service["security_opt"] == ["no-new-privileges:true"], name
        assert not service.get("privileged"), name
