"""Start ANPR from a source checkout, including first-run setup."""

import argparse
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"


def python_runtime(refresh):
    env = ROOT / ".venv311"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = env / ".anpr-installed"
    if not python.is_file():
        if sys.version_info[:2] != (3, 11):
            sys.exit("Run with Python 3.11 (python3.11 run.py or py -3.11 run.py).")
        venv.create(env, with_pip=True)
    requirements = ROOT / "backend" / "requirements.txt"
    files = [requirements, requirements.with_name("requirements-core.txt")]
    if (
        refresh
        or not stamp.exists()
        or any(f.stat().st_mtime > stamp.stat().st_mtime for f in files)
    ):
        subprocess.run([python, "-m", "pip", "install", "-r", requirements], check=True)
        stamp.touch()
    return python


def build_web(refresh):
    index = FRONTEND / "dist/index.html"
    sources = [
        FRONTEND / name
        for name in (
            "package.json",
            "package-lock.json",
            "index.html",
            "vite.config.js",
        )
    ]
    sources.extend((FRONTEND / "src").rglob("*"))
    if (
        not refresh
        and index.exists()
        and all(f.stat().st_mtime <= index.stat().st_mtime for f in sources)
    ):
        return
    npm = shutil.which("npm")
    if not npm:
        sys.exit("Install Node.js 22.12+ with npm for web mode, or use run.py desktop.")
    subprocess.run([npm, "ci", "--no-fund", "--no-audit"], cwd=FRONTEND, check=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["web", "desktop", "api"], nargs="?", default="web"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Reinstall dependencies and rebuild the selected client",
    )
    parser.add_argument(
        "--legacy", action="store_true", help="Use the March model pair"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load models from the Hugging Face cache only",
    )
    args = parser.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.legacy:
        os.environ["ANPR_PIPELINE"] = "legacy"
    if args.mode == "web":
        build_web(args.refresh)
    python = python_runtime(args.refresh)
    if args.mode == "desktop":
        command = ["desktop/app_gui.py"]
    else:
        command = ["-m", "backend.api"]
        if args.mode == "web":
            os.environ["ANPR_SERVE_WEB"] = "1"
            print("After startup, open http://127.0.0.1:8000/web/", flush=True)
    return subprocess.call([python, *command], cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(
            f"Setup failed with exit code {exc.returncode}. Check the message above and retry with --refresh."
        )
    except KeyboardInterrupt:
        sys.exit(130)
