import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_models as models
import setup_environment as setup


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = b"flash-photo-model" * 500
        self.requests = []
        test = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                offset = int(self.headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
                test.requests.append((self.path, offset))
                data = test.data
                if self.path == "/ignore":
                    offset = 0
                code = 206 if offset else 200
                self.send_response(code)
                self.send_header("Content-Length", str(len(data) - offset))
                if code == 206:
                    self.send_header("Content-Range", f"bytes {offset}-{len(data)-1}/{len(data)}")
                self.end_headers()
                if self.path == "/truncate" and len(test.requests) == 1:
                    self.wfile.write(data[:1234])
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self.wfile.write(data[offset:])
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def record(self, route):
        return {"path": "weights/model.bin", "url": f"http://127.0.0.1:{self.server.server_port}/{route}", "sha256": hashlib.sha256(self.data).hexdigest()}

    def test_range_resume(self):
        target = self.root / "model.bin"
        target.with_suffix(".bin.part").write_bytes(self.data[:2000])
        models.download(self.record("resume"), target, attempts=1)
        self.assertEqual(target.read_bytes(), self.data)
        self.assertEqual(self.requests, [("/resume", 2000)])

    def test_server_ignores_range_restarts(self):
        target = self.root / "model.bin"
        target.with_suffix(".bin.part").write_bytes(self.data[:2000])
        models.download(self.record("ignore"), target, attempts=1)
        self.assertEqual(target.read_bytes(), self.data)

    def test_interrupted_body_resumes(self):
        target = self.root / "model.bin"
        with patch.object(models.time, "sleep"):
            models.download(self.record("truncate"), target, attempts=2)
        self.assertEqual(target.read_bytes(), self.data)
        self.assertEqual(self.requests[-1], ("/truncate", 1234))

    def test_bad_digest_never_replaces_target(self):
        target = self.root / "model.bin"
        target.write_bytes(b"old")
        record = self.record("resume")
        record["sha256"] = "0" * 64
        with self.assertRaises(RuntimeError):
            models.download(record, target, attempts=1)
        self.assertEqual(target.read_bytes(), b"old")
        self.assertFalse(target.with_suffix(".bin.part").exists())

    def test_offline_import_and_cache_reuse(self):
        record = self.record("unused")
        source = self.root / "source"
        p = source / record["path"]
        p.parent.mkdir(parents=True)
        p.write_bytes(self.data)
        with patch.object(models, "urlopen", side_effect=AssertionError("network")):
            models.prepare(record, self.root / "cache", import_root=source, offline=True)
            models.prepare(record, self.root / "cache", offline=True)
        self.assertEqual((self.root / "cache" / record["path"]).read_bytes(), self.data)

    def test_offline_missing_fails_without_network(self):
        with patch.object(models, "urlopen", side_effect=AssertionError("network")):
            with self.assertRaises(FileNotFoundError):
                models.prepare(self.record("unused"), self.root / "cache", offline=True)


class InstallerTests(unittest.TestCase):
    def test_pip_is_uncached_bounded_and_logs(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as folder, patch.object(setup, "ROOT", Path(folder)), patch.object(setup, "say"), patch.object(setup, "run_logged", return_value=0) as run:
            args = Namespace(wheels=None, offline=False, timeout=57)
            setup.install(Path(sys.executable), Path("requirements.txt"), args, repair=True)
            command, timeout = run.call_args.args
            self.assertIn("-u", command)
            self.assertIn("--no-cache-dir", command)
            self.assertIn("--force-reinstall", command)
            self.assertIn("--only-binary", command)
            self.assertIn("--log", command)
            self.assertEqual(timeout, 57)

    def test_offline_wheels_never_falls_back(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as folder, patch.object(setup, "ROOT", Path(folder)), patch.object(setup, "say"), patch.object(setup, "run_logged", return_value=1) as run:
            args = Namespace(wheels=Path(folder), offline=True, timeout=60)
            with self.assertRaises(RuntimeError):
                setup.install(Path(sys.executable), Path("requirements.txt"), args)
            self.assertEqual(run.call_count, 1)
            self.assertIn("--no-index", run.call_args.args[0])

    def test_missing_onnx_fails_before_install(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as folder, patch.object(setup, "model_directory", return_value=Path(folder)):
            with self.assertRaises(RuntimeError):
                setup.onnx_files(Namespace(source=None))

    def test_install_child_has_whole_process_timeout(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(setup, "LOG", Path(folder) / "setup.log"):
            code = setup.run_logged([sys.executable, "-u", "-c", "import time;time.sleep(30)"], timeout=1)
            self.assertEqual(code, 124)

    def test_pillow_failure_is_caught(self):
        import runtime_check
        with patch("PIL.Image.new", side_effect=OSError("broken data stream")):
            with self.assertRaisesRegex(OSError, "broken data stream"):
                runtime_check.check(onnx_only=True, libraries_only=True)


if __name__ == "__main__":
    unittest.main()
