"""Hatch build hook: compile the Go core into a C shared library next to the Python package.

There is no pure-Python fallback: building intrinsic-decomp requires a Go toolchain (>= 1.26) with cgo.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

LIB_RELPATH = "src/intrinsic_decomp/_lib/libintrinsicdecomp.so"


class GoSharedLibraryHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        root = Path(self.root)
        go = shutil.which("go")
        if go is None:
            raise RuntimeError(
                "intrinsic-decomp needs the Go toolchain (>= 1.26, cgo enabled) to build its core: https://go.dev/dl/"
            )
        out = root / LIB_RELPATH
        out.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CGO_ENABLED": "1"}
        cmd = [go, "build", "-buildmode=c-shared", "-trimpath", "-o", str(out), "./capi"]
        subprocess.run(cmd, cwd=root / "go", env=env, check=True)
        build_data["artifacts"].append(LIB_RELPATH)
        build_data["pure_python"] = False
        build_data["infer_tag"] = True
