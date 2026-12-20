"""Apply database migrations, then serve the API."""

import os
import subprocess
import sys


def main() -> None:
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
