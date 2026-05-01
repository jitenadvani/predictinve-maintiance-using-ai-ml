from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from shutil import which
from pathlib import Path


def find_open_port(preferred: int = 8501) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if sock.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_streamlit(url: str, proc: subprocess.Popen, timeout_sec: int = 90) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:  # nosec B310
                if 200 <= int(resp.status) < 500:
                    return True
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.4)
    return False


def start_streamlit(app_file: Path, port: int) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file),
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.fileWatcherType=none",
        "--global.developmentMode=false",
    ]
    return subprocess.Popen(cmd, cwd=str(app_file.parent))


def launch_desktop_window(url: str, title: str) -> None:
    import webview  # type: ignore

    webview.create_window(
        title=title,
        url=url,
        width=1400,
        height=900,
        min_size=(1000, 700),
    )
    try:
        webview.start(gui="edgechromium", debug=False)
    except Exception:
        try:
            webview.start(debug=False)
        except Exception:
            launch_app_mode_browser(url)


def launch_app_mode_browser(url: str) -> None:
    edge = which("msedge") or str(Path.home() / "AppData/Local/Microsoft/Edge/Application/msedge.exe")
    chrome = which("chrome") or str(Path.home() / "AppData/Local/Google/Chrome/Application/chrome.exe")

    if Path(edge).exists():
        subprocess.Popen([edge, f"--app={url}", "--new-window"])
        return
    if Path(chrome).exists():
        subprocess.Popen([chrome, f"--app={url}", "--new-window"])
        return
    webbrowser.open(url)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Streamlit in a desktop GUI window.")
    parser.add_argument(
        "--app",
        default="app.py",
        help="Path to streamlit app file (default: app.py)",
    )
    parser.add_argument(
        "--title",
        default="Pump Vibration AI Studio",
        help="Desktop window title",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Start and validate streamlit server, then exit without opening GUI window.",
    )
    args = parser.parse_args()

    app_file = Path(args.app).resolve()
    if not app_file.exists():
        print(f"[ERROR] App file not found: {app_file}")
        return 1

    try:
        import webview  # noqa: F401
    except Exception as exc:
        print(f"[ERROR] Missing dependency `pywebview`: {exc}")
        return 1

    port = find_open_port(8501)
    url = f"http://127.0.0.1:{port}"
    proc = start_streamlit(app_file, port)

    try:
        if not wait_for_streamlit(url, proc, timeout_sec=90):
            print("[ERROR] Streamlit server failed to start.")
            return 1

        if args.self_test:
            print("[OK] Streamlit startup self-test passed.")
            return 0

        launch_desktop_window(url=url, title=args.title)
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
