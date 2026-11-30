#!/usr/bin/env python3
"""Tests origin-scoped redirect handling for image and video skill clients."""

import argparse
import http.server
import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path

# Repository root resolved relative to this test module.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Test API key placed in a temporary auth file for each test case.
SECRET_KEY = "eremite-test-secret-token"

# Expected HTTP status codes used by local redirect test servers.
HTTP_OK = 200
HTTP_FOUND = 302
HTTP_TEMPORARY_REDIRECT = 307

# Client timeout in seconds for local loopback requests.
LOOPBACK_TIMEOUT = 5.0


def load_module(name, relative_path):
    """Loads a skill script as a Python module from relative_path."""
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


image_api = load_module("image_api", "skills/image-generation/scripts/image_api.py")
video_api = load_module("video_api", "skills/video-generation/scripts/video_api.py")


class RecordingServer:
    """Loopback HTTP server recording received requests and serving scripted routes."""

    def __init__(self, handler_fn):
        """Starts a background ThreadingHTTPServer bound to an ephemeral loopback port."""
        self.received = []
        self._lock = threading.Lock()
        self._handler_fn = handler_fn
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            """Delegates GET and POST requests to parent._handler_fn."""

            def _handle(self, method):
                """Records method, path, and Authorization header, then answers."""
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b""
                with parent._lock:
                    parent.received.append(
                        {
                            "method": method,
                            "path": self.path,
                            "authorization": self.headers.get("Authorization"),
                            "body": body,
                        }
                    )
                status, headers, payload = parent._handler_fn(
                    method, self.path, self.headers, body
                )
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if payload:
                    self.wfile.write(payload)

            def do_GET(self):
                """Handles HTTP GET requests."""
                self._handle("GET")

            def do_POST(self):
                """Handles HTTP POST requests."""
                self._handle("POST")

            def log_message(self, format, *args):
                """Silences standard BaseHTTPRequestHandler stderr logging."""

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        """Stops the background server and releases its listening socket."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=LOOPBACK_TIMEOUT)


class RedirectOriginTests(unittest.TestCase):
    """Verifies cross-origin redirects are refused and never receive API keys."""

    def setUp(self):
        """Creates a temporary workspace containing the bearer key file."""
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.auth_file = self.tmp / "api.key"
        self.auth_file.write_text(f"{SECRET_KEY}\n", encoding="utf-8")

    def tearDown(self):
        """Removes the temporary workspace."""
        self._tmpdir.cleanup()

    def _options(self, base_url):
        """Returns minimal CLI options targeting base_url with SECRET_KEY."""
        return argparse.Namespace(
            base_url=base_url,
            auth_file=str(self.auth_file),
            timeout=LOOPBACK_TIMEOUT,
        )

    def test_image_client_refuses_cross_origin_redirect_without_leaking_key(self):
        """Image API POST refuses cross-origin 302 redirects and withholds the key."""
        foreign = RecordingServer(
            lambda m, p, h, b: (
                HTTP_OK,
                {"Content-Type": "application/json"},
                json.dumps({"data": []}).encode("utf-8"),
            )
        )
        origin = RecordingServer(
            lambda m, p, h, b: (
                HTTP_FOUND,
                {"Location": f"{foreign.base_url}/images/generations"},
                b"",
            )
        )
        try:
            with self.assertRaises(image_api.ImageError) as ctx:
                image_api.call_server(
                    self._options(origin.base_url),
                    "images/generations",
                    {"prompt": "cat"},
                )
            self.assertIn("origin", str(ctx.exception).lower())
            self.assertEqual(
                foreign.received,
                [],
                "cross-origin target must never receive the redirected request or key",
            )
        finally:
            origin.close()
            foreign.close()

    def test_image_client_allows_same_origin_redirect_with_key(self):
        """Image API POST follows same-origin 302 redirects and keeps the bearer key."""
        def route(method, path, headers, body):
            if path == "/v1/images/generations":
                return (
                    HTTP_FOUND,
                    {"Location": "/v1/images/generations-final"},
                    b"",
                )
            if path == "/v1/images/generations-final":
                return (
                    HTTP_OK,
                    {"Content-Type": "application/json"},
                    json.dumps({"ok": True}).encode("utf-8"),
                )
            return (404, {}, b"")

        origin = RecordingServer(route)
        try:
            result = image_api.call_server(
                self._options(origin.base_url),
                "images/generations",
                {"prompt": "cat"},
            )
            self.assertEqual(result, {"ok": True})
            self.assertEqual(len(origin.received), 2)
            self.assertEqual(
                origin.received[1]["authorization"], f"Bearer {SECRET_KEY}"
            )
        finally:
            origin.close()

    def test_video_json_client_refuses_cross_origin_redirect_without_leaking_key(self):
        """Video API JSON calls refuse cross-origin redirects and withhold the key."""
        foreign = RecordingServer(
            lambda m, p, h, b: (
                HTTP_OK,
                {"Content-Type": "application/json"},
                json.dumps({"id": "video_stolen"}).encode("utf-8"),
            )
        )
        origin = RecordingServer(
            lambda m, p, h, b: (
                HTTP_TEMPORARY_REDIRECT if m == "GET" else HTTP_FOUND,
                {"Location": f"{foreign.base_url}/videos"},
                b"",
            )
        )
        try:
            with self.assertRaises(video_api.VideoError) as ctx:
                video_api.call_json(
                    self._options(origin.base_url),
                    "POST",
                    "videos",
                    content_type="application/json",
                    body=b'{"prompt":"wave"}',
                )
            self.assertIn("origin", str(ctx.exception).lower())
            with self.assertRaises(video_api.VideoError) as ctx_get:
                video_api.call_json(
                    self._options(origin.base_url),
                    "GET",
                    "videos",
                )
            self.assertIn("origin", str(ctx_get.exception).lower())
            self.assertEqual(foreign.received, [])
        finally:
            origin.close()
            foreign.close()

    def test_video_download_refuses_cross_origin_redirect_without_leaking_key(self):
        """Video download refuses cross-origin 302 redirects and cleans up temp files."""
        foreign = RecordingServer(
            lambda m, p, h, b: (
                HTTP_OK,
                {"Content-Type": "video/mp4"},
                b"stolen-video-bytes",
            )
        )
        origin = RecordingServer(
            lambda m, p, h, b: (
                HTTP_FOUND,
                {"Location": f"{foreign.base_url}/videos/video_1/content"},
                b"",
            )
        )
        out_path = self.tmp / "clip.mp4"
        try:
            with self.assertRaises(video_api.VideoError) as ctx:
                video_api.download_content(
                    self._options(origin.base_url),
                    "video_1",
                    out_path,
                )
            self.assertIn("origin", str(ctx.exception).lower())
            self.assertEqual(foreign.received, [])
            self.assertFalse(out_path.exists())
            self.assertEqual(list(self.tmp.glob("*.part")), [])
        finally:
            origin.close()
            foreign.close()

    def test_video_download_allows_same_origin_redirect_with_key(self):
        """Video download follows same-origin 302 redirects and writes the clip."""
        def route(method, path, headers, body):
            if path.startswith("/v1/videos/video_1/content"):
                return (
                    HTTP_FOUND,
                    {"Location": "/v1/blobs/video_1"},
                    b"",
                )
            if path == "/v1/blobs/video_1":
                return (HTTP_OK, {"Content-Type": "video/mp4"}, b"real-mp4-bytes")
            return (404, {}, b"")

        origin = RecordingServer(route)
        out_path = self.tmp / "clip.mp4"
        try:
            video_api.download_content(
                self._options(origin.base_url),
                "video_1",
                out_path,
            )
            self.assertEqual(out_path.read_bytes(), b"real-mp4-bytes")
            self.assertEqual(len(origin.received), 2)
            self.assertEqual(
                origin.received[1]["authorization"], f"Bearer {SECRET_KEY}"
            )
        finally:
            origin.close()


if __name__ == "__main__":
    unittest.main()
