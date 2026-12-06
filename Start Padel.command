#!/bin/zsh

# Resolve this file's real location, including when opened through the Desktop shortcut.
PADEL_PROJECT_DIR="${0:A:h}"
cd -- "$PADEL_PROJECT_DIR" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

if [[ ! -x "$PADEL_PROJECT_DIR/.venv/bin/python" ]]; then
    printf '\nThe project Python environment could not be found.\nKeep this launcher inside the project folder.\n'
    printf '\nPress Return to close this window. '
    read -r PADEL_LAUNCH_REPLY
    exit 1
fi

exec "$PADEL_PROJECT_DIR/.venv/bin/python" -u - "$PADEL_PROJECT_DIR" <<'PY'
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import urllib.request

PROJECT = Path(sys.argv[1])
URL = "http://localhost:8000"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def server_is_ready():
    try:
        with HTTP.open("http://127.0.0.1:8000/openapi.json", timeout=0.7) as response:
            return json.load(response).get("info", {}).get("title") == "Padel technique"
    except (OSError, ValueError):
        return False


def port_is_busy():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", 8000)) == 0


def open_app():
    subprocess.run(["/usr/bin/open", URL], check=False)


def main():
    if server_is_ready():
        print("Padel is already running. Opening the app in your browser.")
        open_app()
        return 0
    if port_is_busy():
        print("Port 8000 is being used by another program, or the app is still starting.")
        print("Wait a moment and double-click Start Padel again. No running program was stopped.")
        return 1

    print("Starting Padel stroke check...")
    print("Your browser will open when the app is ready.")
    print("Keep this window open. Press Control + C here to stop the system.\n")
    stopped = threading.Event()

    def open_when_ready():
        for _ in range(120):
            if stopped.wait(0.25):
                return
            if server_is_ready():
                if not stopped.is_set():
                    open_app()
                return
        print(f"If the app has started, open {URL} in your browser.")

    def stop_requested(signum, frame):
        raise KeyboardInterrupt

    # Forward one stop signal to our own child, including when this Terminal window closes.
    signal.signal(signal.SIGHUP, stop_requested)
    signal.signal(signal.SIGTERM, stop_requested)
    server = subprocess.Popen([sys.executable, "-u", "-m", "padel.server"], cwd=PROJECT,
                              start_new_session=True)
    watcher = threading.Thread(target=open_when_ready, daemon=True)
    watcher.start()
    try:
        launch_exit_code = server.wait()
    except KeyboardInterrupt:
        stopped.set()
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.terminate()
            server.wait()
        print("\nPadel stopped. You can close this window.")
        launch_exit_code = 0
    finally:
        stopped.set()
        watcher.join(timeout=2)
    return launch_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
PY
