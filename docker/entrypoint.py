"""Seed mounted config, apply database migrations, then serve the API."""

import os
import shutil
import subprocess
import sys

BAKED_CONFIG = "/app/config.default/default.yaml"


def seed_config() -> None:
    """Copy the baked defaults into a bind mount that hid /app/config.

    A bind mount replaces the directory. It does not export files from the
    image, so an empty host directory leaves the container with no YAML.
    """
    target = os.environ.get("JELLYFY_CONFIG", "/app/config/default.yaml")
    if os.path.isfile(target) or not os.path.isfile(BAKED_CONFIG):
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(BAKED_CONFIG, target)


def main() -> None:
    seed_config()
    subprocess.check_call([sys.executable, "-m", "alembic", "upgrade", "head"])
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            "jellyfy_sr.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
    )


if __name__ == "__main__":
    main()
