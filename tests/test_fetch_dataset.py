"""fetch_dataset_samples reads selected members of a remote ZIP with HTTP Range requests."""

import importlib.util
import sys
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "fetch_dataset_samples", ROOT / "scripts" / "fetch_dataset_samples.py"
)
fds = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fds  # dataclasses need the module registered
spec.loader.exec_module(fds)


class RangeHandler(SimpleHTTPRequestHandler):
    """Static file handler with single-range 'Range: bytes=a-b' / 'bytes=-n' support."""

    served_bytes = 0

    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        rng = self.headers.get("Range")
        if rng is None:
            self.send_response(200)
            body = data
        else:
            spec_ = rng.split("=", 1)[1]
            a, b = spec_.split("-")
            if a == "":
                start, end = len(data) - int(b), len(data) - 1
            else:
                start, end = int(a), (int(b) if b else len(data) - 1)
            body = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        type(self).served_bytes += len(body)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def zip_server(tmp_path):
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
        for i in range(30):
            payload = rng.integers(0, 255, size=20000, dtype=np.uint8).tobytes()
            method = zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED
            info = zipfile.ZipInfo(f"set/images/{i:03d}_img.png")
            info.compress_type = method
            with zf.open(info, "w", force_zip64=(i == 3)) as f:  # one ZIP64 entry
                f.write(payload)
            zf.writestr(f"set/images/{i:03d}_albedo.png", payload[::-1], compress_type=method)
    RangeHandler.served_bytes = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(tmp_path)))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/data.zip", tmp_path / "data.zip"
    server.shutdown()


def test_list_members(zip_server):
    url, path = zip_server
    names = [m.name for m in fds.RemoteZip(url).members()]
    with zipfile.ZipFile(path) as zf:
        assert names == zf.namelist()


def test_fetch_selected_members_only(zip_server, tmp_path):
    url, path = zip_server
    out = tmp_path / "out"
    got = fds.fetch(url, r"set/images/00[0-3]_(img|albedo)\.png$", limit=8, out_dir=out)
    assert len(got) == 8
    with zipfile.ZipFile(path) as zf:
        for p in got:
            member = p.relative_to(out).as_posix()
            assert p.read_bytes() == zf.read(member)
    assert RangeHandler.served_bytes < path.stat().st_size / 2


def test_no_match_is_an_error(zip_server, tmp_path):
    url, _ = zip_server
    with pytest.raises(ValueError, match="no member"):
        fds.fetch(url, r"does-not-exist", limit=3, out_dir=tmp_path / "o")
