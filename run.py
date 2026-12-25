"""Start the backend and frontend, then open the dashboard."""

import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"


def get_python_executable() -> str:
    """Use backend/.venv if it exists."""
    candidates = [
        BACKEND_DIR / ".venv" / "Scripts" / "python.exe",  # Windows
        BACKEND_DIR / ".venv" / "bin" / "python",          # macOS / Linux
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return sys.executable


def main() -> None:
    py_exe = get_python_executable()
    print(f"Using Python: {py_exe}")

    backend_proc = subprocess.Popen(
        [py_exe, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(BACKEND_DIR),
    )
    frontend_proc = subprocess.Popen(
        [py_exe, "-m", "http.server", "5500"],
        cwd=str(FRONTEND_DIR),
    )

    try:
        time.sleep(2.5)
        url = "http://127.0.0.1:5500/index.html"
        print(f"\nSolarGuard is running:\n  Dashboard: {url}\n  API Docs:  http://127.0.0.1:8000/docs")
        print("Press Ctrl+C to stop both servers.\n")
        webbrowser.open(url)
        backend_proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down SolarGuard servers...")
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("Stopped cleanly.")


if __name__ == "__main__":
    main()
