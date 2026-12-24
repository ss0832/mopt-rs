"""Open a page in a browser without a window and wait for what a script in it reports.

The page is served on the loopback address of this machine and sends its record back with
``window.moptSend(object, done)``: so it does not matter whether the browser writes the page to
its standard output (Edge on Windows does not), and the page runs in real time.

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CANDIDATES = [
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "chrome",
    "msedge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]

SENDER = """<script>window.moptSend = function (record, done) {
  var body = JSON.stringify({ done: !!done, record: record });
  window.moptSending = (window.moptSending || Promise.resolve()).then(function () {
    return fetch('/record', { method: 'POST', body: body });
  }).catch(function () {});
};</script>"""


def find_browser(given: str | None = None) -> str | None:
    """The browser to run: the one given, ``MOPT_BROWSER``, or the first one installed."""
    for name in [given, os.environ.get("MOPT_BROWSER"), *CANDIDATES]:
        if not name:
            continue
        found = shutil.which(name)
        if found:
            return found
        if Path(name).is_file():
            return name
    return None


def run(path: Path, script: str, browser: str, seconds: float) -> tuple[dict | None, bool]:
    """The last record that ``script`` (HTML, put first in the head of the page) sent, and whether
    it said that it was done within ``seconds``."""
    page = path.read_text(encoding="utf-8")
    head = re.search(r"<head[^>]*>", page, flags=re.IGNORECASE)
    at = head.end() if head else 0
    body = (page[:at] + SENDER + script + page[at:]).encode("utf-8")
    state: dict = {"record": None, "done": False}
    finished = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            found = self.path == "/page.html"
            self.send_response(200 if found else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body) if found else 0))
            self.end_headers()
            if found:
                self.wfile.write(body)

        def do_POST(self) -> None:
            text = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(204)
            self.end_headers()
            sent = json.loads(text)
            state["record"] = sent["record"]
            if sent["done"]:
                state["done"] = True
                finished.set()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix="mopt_page_", ignore_cleanup_errors=True) as tmp:
        process = subprocess.Popen(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--mute-audio",
                "--remote-debugging-port=0",
                f"--user-data-dir={Path(tmp) / 'profile'}",
                "--window-size=1400,1000",
                f"http://127.0.0.1:{server.server_address[1]}/page.html",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            finished.wait(seconds)
        finally:
            process.terminate()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
            server.shutdown()
            server.server_close()
    return state["record"], bool(state["done"])
