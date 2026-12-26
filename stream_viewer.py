#!/usr/bin/env python3
"""Show the drone and robot-dog videos, time-aligned, next to both cameras in the 3D map, with splash,
feeding probability and white cage boxes in the two net pens nearest the dog.

Plays the finished data in stream_viewer/ (made by build_viewer.py): no GPU, no inference and
no packages beyond Python 3.8+. Usage: python stream_viewer.py [--port 8020] [--no-browser]
It listens on this computer only (share.sh publishes it). With VIEWER_PASSWORD set in the
environment, the browser has to give that password (any user name).
"""
import argparse
import base64
import hmac
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "stream_viewer"
PASSWORD = os.environ.get("VIEWER_PASSWORD", "")
ROUTES = {
    "/": (ROOT / "stream_viewer.html", "text/html; charset=utf-8"),
    # gzipped files; the page unpacks them itself, as it has to on a static host
    "/scene.json.gz": (DATA / "scene.json.gz", "application/gzip"),
    "/cloud.bin.gz": (DATA / "cloud.bin.gz", "application/gzip"),
    "/dog_cloud.bin.gz": (DATA / "dog_cloud.bin.gz", "application/gzip"),
    "/pens.json.gz": (DATA / "pens.json.gz", "application/gzip"),
    "/boxes.json.gz": (DATA / "boxes.json.gz", "application/gzip"),
    "/drone.mp4": (DATA / "drone.mp4", "video/mp4"),
    "/dog.mp4": (DATA / "dog.mp4", "video/mp4"),
}


class Handler(BaseHTTPRequestHandler):
    """Fixed routes with single byte ranges, which video seeking needs."""

    def authorized(self) -> bool:
        kind, _, given = self.headers.get("Authorization", "").partition(" ")
        if kind.lower() != "basic":
            return False
        try:
            password = base64.b64decode(given).partition(b":")[2]
        except ValueError:
            return False
        return hmac.compare_digest(password, PASSWORD.encode())

    def do_GET(self) -> None:
        if PASSWORD and not self.authorized():
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="viewer", charset="UTF-8"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        route = ROUTES.get(self.path.split("?")[0])
        if route is None:
            self.send_error(404)
            return
        path, mime = route
        size = path.stat().st_size
        start, end = 0, size - 1
        requested = self.headers.get("Range", "")
        if requested.startswith("bytes="):
            first, _, last = requested[6:].split(",")[0].partition("-")
            if first:
                start, end = int(first), min(int(last) if last else end, end)
            else:
                start = max(size - int(last), 0)
            if start > end:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with open(path, "rb") as handle:
                handle.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = handle.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the browser dropped a range request while seeking

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = parser.parse_args()
    missing = [str(path.relative_to(ROOT)) for path, _ in ROUTES.values() if not path.is_file()]
    if missing:
        sys.exit(f"missing {', '.join(missing)}: unzip the viewer package here, or run build_viewer.py")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"stream viewer: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
