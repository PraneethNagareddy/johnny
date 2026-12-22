#!/usr/bin/env python3
"""Johnny Studio desktop app: starts the studio server and opens it in a native macOS window (WKWebView).

    .venv/bin/python johnny_studio.py            # desktop window
    .venv/bin/python johnny_studio.py --browser  # same server, open in the default browser instead
"""
import argparse
import logging
import socket
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "studio"))
import server  # noqa: E402


def free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8710)
    ap.add_argument("--browser", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    url = f"http://127.0.0.1:{a.port}/"
    if free(a.port):
        server.start_in_thread(a.port).wait(30)
    else:
        logging.info("studio server already running on %d, reusing it", a.port)
    if a.browser:
        webbrowser.open(url)
        import threading
        threading.Event().wait()
    import webview
    webview.create_window("Johnny Studio", url, width=1680, height=1020, min_size=(1100, 700), background_color="#0e1116")
    webview.start()


if __name__ == "__main__":
    main()
