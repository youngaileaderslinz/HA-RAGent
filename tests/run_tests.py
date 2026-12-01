from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


CONTAINER_NAME = "homeassistant"
CONTAINER_TESTS_PATH = "/config/tests"
CONTAINER_TEST_DEPENDENCIES_PATH = "/tmp/ha-ragent-test-dependencies"
CONTAINER_PYTHONPATH = f"{CONTAINER_TEST_DEPENDENCIES_PATH}:/config"
REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
HOST_TESTS_PATH = REPOSITORY_ROOT / "tests"

def run(*command: str) -> None:
    """Run a Docker command and return its exit status to the caller."""
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)

def verify_container_is_running() -> None:
    """Verify that the Home Assistant Docker container is running."""
    status = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", CONTAINER_NAME],
        check=False,
        capture_output=True,
        text=True,
    )
    is_running = status.returncode == 0 and status.stdout.strip().lower() == "true"

    if not is_running:
        raise SystemExit("The 'homeassistant' container is not running. Start it with: docker compose -f dev/docker-compose.yaml up -d homeassistant")

def setup_environment() -> None:
    """Clean old tests in the container and prepare the environment."""
    run("docker", "exec", CONTAINER_NAME, "sh", "-c", f"rm -rf {CONTAINER_TESTS_PATH} && mkdir -p {CONTAINER_TESTS_PATH}")

    with tempfile.TemporaryDirectory(prefix="ha-ragent-tests-") as temporary_directory:
        staged_tests_path = Path(temporary_directory) / "tests"
        shutil.copytree(HOST_TESTS_PATH, staged_tests_path, ignore=shutil.ignore_patterns(".pytest_cache", "__pycache__", "*.pyc"))
        run("docker", "cp", str(staged_tests_path), f"{CONTAINER_NAME}:/config/")

def ensure_pytest_is_available() -> None:
    """Install pytest separately from Home Assistant's packages when needed."""
    status = subprocess.run(
        [
            "docker", "exec", "-e", f"PYTHONPATH={CONTAINER_PYTHONPATH}",
            CONTAINER_NAME, "python", "-c", "import pytest",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if status.returncode:
        print("Installing pytest for container tests...", flush=True)
        run(
            "docker", "exec", CONTAINER_NAME, "python", "-m", "pip", "install",
            "--target", CONTAINER_TEST_DEPENDENCIES_PATH, "pytest",
        )


def run_tests_in_container() -> None:
    """Run pytest inside the Home Assistant Docker container."""
    run(
        "docker", "exec", "-e", f"PYTHONPATH={CONTAINER_PYTHONPATH}",
        CONTAINER_NAME, "python", "-m", "pytest", "--color=yes",
        CONTAINER_TESTS_PATH, *sys.argv[1:],
    )

if __name__ == "__main__":
    verify_container_is_running()
    setup_environment()
    ensure_pytest_is_available()
    run_tests_in_container()
