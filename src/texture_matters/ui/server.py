"""Local web UI: drop a photo, get PBR maps with a live 3D preview.

    texture-matters-ui                 # http://127.0.0.1:7860
    texture-matters-ui --port 8000 --host 0.0.0.0

Standard library only. The page posts the raw image bytes with options in the
query string; results live in a temp folder for the life of the server.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image

from ..backends import BACKENDS
from ..export import PRESETS, export
from ..material import MAP_NAMES, to_pil
from ..pipeline import image_to_pbr

PAGE = Path(__file__).with_name("index.html")
MAX_UPLOAD = 64 * 1024 * 1024
WORK = Path(tempfile.mkdtemp(prefix="texture-matters-ui-"))
JOB_LOCK = threading.Lock()  # one estimate at a time: GPU backends don't share well


def available_backends() -> dict[str, str | None]:
    """Backend name -> None when usable, else the reason it isn't."""
    has = lambda m: importlib.util.find_spec(m) is not None  # noqa: E731
    out: dict[str, str | None] = {"classic": None}
    out["depth"] = None if has("torch") and has("transformers") else 'pip install "texture-matters[da3]"'
    out["marigold"] = None if has("torch") and has("diffusers") else 'pip install "texture-matters[marigold,da3]"'
    out["deepbump"] = None if os.environ.get("TM_DEEPBUMP") else "set TM_DEEPBUMP to a DeepBump checkout"
    return {b: out.get(b) for b in BACKENDS}


def _float(q: dict, key: str) -> float | None:
    v = q.get(key, [""])[0]
    return float(v) if v not in ("", "auto") else None


def process(data: bytes, filename: str, q: dict) -> dict:
    name = re.sub(r"[^\w.-]+", "_", Path(filename).stem)[:60] or "material"
    img = Image.open(io.BytesIO(data)).convert("RGB")
    size = int(_float(q, "size") or 1024)
    if max(img.size) > size:
        img.thumbnail((size, size), Image.LANCZOS)
    rgb = np.asarray(img, np.float32) / 255.0

    backend = q.get("backend", ["classic"])[0]
    preset = q.get("preset", ["separate"])[0]
    if backend not in BACKENDS or preset not in PRESETS:
        raise ValueError("unknown backend or preset")

    t0 = time.time()
    with JOB_LOCK:
        mat = image_to_pbr(
            rgb,
            backend=backend,
            seamless=q.get("seamless", ["0"])[0] == "1",
            seamless_blend=_float(q, "blend") or 0.25,
            already_tiles=q.get("tiles", ["0"])[0] == "1",
            max_size=None,
            normal_strength=_float(q, "normal_strength") or 4.0,
            roughness=_float(q, "roughness"),
            metallic=_float(q, "metallic"),
            detail_mix=_float(q, "detail_mix"),
        )
    elapsed = time.time() - t0
    mat.meta["source"] = filename

    job = uuid.uuid4().hex[:12]
    root = WORK / job
    view = root / "view"
    view.mkdir(parents=True)
    # 8-bit PNGs for the browser preview, in library conventions (OpenGL normals)
    for m, arr in mat.maps().items():
        to_pil(arr).save(view / f"{m}.png")
    to_pil(rgb).save(view / "input.png")
    manifest = export(mat, root / "export", name=name, preset=preset)

    return {
        "id": job,
        "name": name,
        "size": mat.size,
        "seconds": round(elapsed, 1),
        "backend": backend,
        "preset": preset,
        "maps": {m: f"/r/{job}/view/{m}.png" for m in (*MAP_NAMES, "input")},
        "files": {k: f"/r/{job}/export/{v}" for k, v in manifest["files"].items()},
        "zip": f"/r/{job}.zip",
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "texture-matters"

    def log_message(self, fmt, *args):
        print(f"[ui] {self.address_string()} {fmt % args}")

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/info":
            return self._json({"backends": available_backends(), "presets": PRESETS})
        m = re.fullmatch(r"/r/([0-9a-f]{12})\.zip", path)
        if m and (WORK / m[1] / "export").is_dir():
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted((WORK / m[1] / "export").iterdir()):
                    z.write(f, f.name)
            name = json.loads(next((WORK / m[1] / "export").glob("*.json")).read_text())["name"]
            return self._send(200, buf.getvalue(), "application/zip", {"Content-Disposition": f'attachment; filename="{name}_pbr.zip"'})
        m = re.fullmatch(r"/r/([0-9a-f]{12})/(view|export)/([\w.-]+)", path)
        if m:
            f = WORK / m[1] / m[2] / m[3]
            if f.is_file():
                ctype = "application/json" if f.suffix == ".json" else "image/png"
                return self._send(200, f.read_bytes(), ctype)
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/process":
            return self._send(404, b"not found", "text/plain")
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_UPLOAD:
            return self._json({"error": "image missing or larger than 64 MB"}, 413)
        data = self.rfile.read(length)
        try:
            result = process(data, unquote(self.headers.get("X-Filename", "material")), parse_qs(url.query))
        except Exception as e:  # report to the page instead of dropping the connection
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        self._json(result)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="texture-matters-ui", description="Local web UI for texture-matters.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"texture-matters UI on http://{args.host}:{args.port}  (results in {WORK})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
