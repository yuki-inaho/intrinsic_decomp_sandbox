"""Download a few members of a large remote ZIP archive with HTTP Range requests.

Made for picking a handful of example images from the CGIntrinsics dataset
(Li & Snavely, ECCV 2018; Creative Commons Attribution 4.0 International, as stated on
https://research.cs.cornell.edu/cgintrinsics) without downloading the whole archive.

    uv run python scripts/fetch_dataset_samples.py --list | head
    uv run python scripts/fetch_dataset_samples.py --select 'images/.*_mlt(_albedo)?\\.png$' --limit 8

Only the central directory and the selected members are transferred. The default URL is
the dataset's official download link; this needs network access to www.cs.cornell.edu.
Attribution for CC BY 4.0 is written to ATTRIBUTION.txt next to the files.
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

CGINTRINSICS_URL = "https://www.cs.cornell.edu/projects/megadepth/dataset/cgintrinsics/intrinsics_final.zip"
ATTRIBUTION = """CGIntrinsics dataset: Zhengqi Li and Noah Snavely, "CGIntrinsics: Better Intrinsic Image
Decomposition through Physically-Based Rendering", ECCV 2018.
https://research.cs.cornell.edu/cgintrinsics
Licence: Creative Commons Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/).
Files in this directory are unmodified members of {url}.
"""

EOCD_SIG = b"PK\x05\x06"
ZIP64_LOCATOR_SIG = b"PK\x06\x07"
ZIP64_EOCD_SIG = b"PK\x06\x06"
CDIR_SIG = b"PK\x01\x02"
LOCAL_SIG = b"PK\x03\x04"


@dataclass
class Member:
    name: str
    method: int
    compressed_size: int
    size: int
    header_offset: int


class RemoteZip:
    """Read-only view of a ZIP file served over HTTP(S) with Range support."""

    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def _get(self, start: int | None, end: int | None, suffix: int | None = None) -> tuple[bytes, int]:
        rng = f"bytes=-{suffix}" if suffix is not None else f"bytes={start}-{end}"
        req = urllib.request.Request(
            self.url, headers={"Range": rng, "User-Agent": "intrinsic-decomp-fetch/0.1"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            if resp.status != 206:
                raise RuntimeError(
                    f"server ignored the Range request (HTTP {resp.status}); "
                    "refusing to download the whole file"
                )
            total = int(resp.headers["Content-Range"].rsplit("/", 1)[1])
            return resp.read(), total

    def members(self) -> list[Member]:
        tail, total = self._get(None, None, suffix=min(65536 + 22, 1 << 20))
        pos = tail.rfind(EOCD_SIG)
        if pos < 0:
            raise RuntimeError("end of central directory not found")
        (_, _, _, _, n_entries, cd_size, cd_offset, _) = struct.unpack("<4s4H2LH", tail[pos : pos + 22])
        if cd_offset == 0xFFFFFFFF or n_entries == 0xFFFF:
            loc = tail.rfind(ZIP64_LOCATOR_SIG, 0, pos)
            if loc < 0:
                raise RuntimeError("ZIP64 locator not found")
            (_, _, eocd64_off, _) = struct.unpack("<4sLQL", tail[loc : loc + 20])
            rec, _ = self._get(eocd64_off, eocd64_off + 55)
            if rec[:4] != ZIP64_EOCD_SIG:
                raise RuntimeError("bad ZIP64 end of central directory")
            n_entries, cd_size, cd_offset = struct.unpack("<QQQ", rec[32:56])
        cd, _ = self._get(cd_offset, cd_offset + cd_size - 1)
        out: list[Member] = []
        p = 0
        for _ in range(n_entries):
            if cd[p : p + 4] != CDIR_SIG:
                raise RuntimeError("bad central directory entry")
            (method, csize, usize, nlen, xlen, clen, offset) = struct.unpack(
                "<6xH8xLLHHH8xL", cd[p + 4 : p + 46]
            )
            name = cd[p + 46 : p + 46 + nlen].decode("utf-8", errors="replace")
            extra = cd[p + 46 + nlen : p + 46 + nlen + xlen]
            usize, csize, offset = _apply_zip64_extra(extra, usize, csize, offset)
            out.append(Member(name, method, csize, usize, offset))
            p += 46 + nlen + xlen + clen
        return out

    def read(self, m: Member) -> bytes:
        head, _ = self._get(m.header_offset, m.header_offset + 29)
        if head[:4] != LOCAL_SIG:
            raise RuntimeError(f"bad local header for {m.name}")
        nlen, xlen = struct.unpack("<HH", head[26:30])
        start = m.header_offset + 30 + nlen + xlen
        data = b"" if m.compressed_size == 0 else self._get(start, start + m.compressed_size - 1)[0]
        if m.method == 0:
            raw = data
        elif m.method == 8:
            raw = zlib.decompress(data, -15)
        else:
            raise RuntimeError(f"{m.name}: unsupported compression method {m.method}")
        if len(raw) != m.size:
            raise RuntimeError(f"{m.name}: size {len(raw)} != {m.size}")
        return raw


def _apply_zip64_extra(extra: bytes, usize: int, csize: int, offset: int) -> tuple[int, int, int]:
    p = 0
    while p + 4 <= len(extra):
        tag, size = struct.unpack("<HH", extra[p : p + 4])
        if tag == 0x0001:
            vals = extra[p + 4 : p + 4 + size]
            q = 0
            if usize == 0xFFFFFFFF:
                usize = struct.unpack("<Q", vals[q : q + 8])[0]
                q += 8
            if csize == 0xFFFFFFFF:
                csize = struct.unpack("<Q", vals[q : q + 8])[0]
                q += 8
            if offset == 0xFFFFFFFF:
                offset = struct.unpack("<Q", vals[q : q + 8])[0]
        p += 4 + size
    return usize, csize, offset


def fetch(url: str, select: str, limit: int, out_dir: Path) -> list[Path]:
    """Download the first ``limit`` members whose name matches the regex ``select``."""
    rz = RemoteZip(url)
    pattern = re.compile(select)
    chosen = [m for m in rz.members() if pattern.search(m.name) and not m.name.endswith("/")][:limit]
    if not chosen:
        raise ValueError(f"no member of {url} matches {select!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for m in chosen:
        dest = out_dir / m.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(rz.read(m))
        paths.append(dest)
    (out_dir / "ATTRIBUTION.txt").write_text(ATTRIBUTION.format(url=url), encoding="utf8")
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=CGINTRINSICS_URL)
    ap.add_argument("--list", action="store_true", help="print member names and exit")
    ap.add_argument("--select", default=r"\.png$", help="regex on member names")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("tmp/cgintrinsics_samples"))
    args = ap.parse_args(argv)
    if args.list:
        for m in RemoteZip(args.url).members():
            print(f"{m.size:12d}  {m.name}")
        return 0
    for p in fetch(args.url, args.select, args.limit, args.out):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
