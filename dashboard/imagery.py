"""Render only on demand. Publish complete, georeferenced tile sets atomically."""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading

from PIL import Image

CAPTURE = Path(__file__).with_name("capture.py")
lock = threading.Lock()
views = {}


def signature(paths):
    h = hashlib.sha256()
    for path in paths:
        if path == CAPTURE:
            # Moving the dashboard or checking it out with CRLF does not change the renderer.
            h.update(CAPTURE.read_text(encoding="utf8").encode("utf8"))
            continue
        try:
            st = path.stat()
            h.update(f"{path}:{st.st_size}:{st.st_mtime_ns}".encode())
        except FileNotFoundError:
            h.update(f"{path}:missing".encode())
    return h.hexdigest()[:24]


def building_import_errors_only(log):
    # Some CARLA 0.9.16 Opt levels reference stale PlaceItems struct fields.
    # The commandlet can finish the entire capture but return 1 for those imports.
    with log.open(encoding="utf8", errors="replace") as stream:
        errors = [line for line in stream if "Error:" in line]
    return bool(errors) and all(
        "LoadErrors: Error: /Game/Carla/Blueprints/LevelDesign/BuildingMaster " in line
        and "BuildingSpawnableItems." in line and "BuildingMaster_C:PlaceItems" in line
        for line in errors)


class View:
    def __init__(self, cache, content, level, package, editor, parts):
        self.cache, self.content, self.editor = cache, content, editor
        self.project = content.parent / "CarlaUE4.uproject"
        self.busy, self.message, self.key = False, "", None
        rows = [r for p in parts for r in p["rows"]]
        xmin, xmax = min(r[0] for r in rows), max(r[0] for r in rows)
        ymin, ymax = min(r[1] for r in rows), max(r[1] for r in rows)
        span = math.ceil((max(xmax-xmin, ymax-ymin)+128)/128)*128
        left, top = round((xmin+xmax)/2)-span/2, round((ymin+ymax)/2)+span/2
        # Keep near-origin atlases aligned to the UE world origin.
        if abs(left+span/2) < 2 and abs(top-span/2) < 2:
            left, top = -span/2, span/2
        grid = 4 if span <= 2048 else 16
        altitude = max(150, math.ceil(max(r[3] for r in rows))+120)
        self.batches = [(list(range(grid)), [])]
        files = [level, CAPTURE]
        sublevels = level.parent / "Sublevels" / level.stem
        if sublevels.is_dir():
            files.extend(sorted(sublevels.rglob("*.umap")))
        info = level.parent / "TilesInfo.txt"
        tiles = sorted(level.parent.glob(level.stem + "_Tile_*_*.umap"))
        if tiles and info.is_file():
            files.extend([info, *tiles])
            x0, y0, size = map(float, info.read_text().strip().split(",")[:3])
            strips = {}
            for tile in tiles:
                _, i, j = tile.stem.rsplit("_", 2)
                x, y = x0+int(i)*size, y0-int(j)*size
                strips.setdefault(int(j), []).append([package.rsplit("/", 1)[0]+"/"+tile.stem, x, y])
            count = max(max(strips)+1, max(len(strip) for strip in strips.values()))
            factor = max(1, 16//count)
            grid = 4*math.ceil(count*factor/4)
            count = grid//factor
            span, left, top = size*count, x0-size/2, -y0+(count-.5)*size
            # Load one row per editor process to bound GPU memory.
            self.batches = [(list(range(k*factor, (k+1)*factor)), strips.get(count-1-k, []))
                            for k in range(count)]
        self.bounds = dict(left=left, top=top, span=span, grid=grid)
        self.config = dict(**self.bounds, altitude=altitude, level=package)
        self.files = files
        self.version = signature(files)
        self.id = hashlib.sha256((str(level)+str(self.config)+self.version).encode()).hexdigest()[:24]
        self.index = cache / (self.id+".json")
        try:
            if self.index.is_file():
                saved = json.loads(self.index.read_text(encoding="utf8"))
                key = saved["key"]
                if (re.fullmatch("[a-f0-9]{24}", key) and self.asset_key(saved["assets"]) == key
                        and all((cache / key / name).is_file() for name in self.tile_names())):
                    self.key = key
        except (OSError, ValueError, KeyError, TypeError):
            logging.warning("Cannot use imagery index %s", self.index)
        if not self.key and not editor.is_file():
            self.message = "未找到 UE4Editor-Cmd.exe，请检查 UE4_ROOT。当前可使用线条拓扑。"

    def tile_names(self):
        n = self.bounds["grid"]
        for count in sorted({1, 4, n}):
            for x in range(count):
                for y in range(count):
                    yield f"{count}-{x}-{y}.jpg"

    def asset_key(self, assets):
        return hashlib.sha256((self.id + signature(self.content / a for a in assets)).encode()).hexdigest()[:24]

    def state(self):
        return dict(**self.bounds, id=self.id, key=self.key, busy=self.busy,
                    message=self.message, available=bool(self.key or self.editor.is_file()))

    def capture(self, work):
        log = self.cache / "capture.log"
        cmd = [str(self.editor), str(self.project), "-run=pythonscript", f"-script={CAPTURE}",
               "-unattended", "-nosplash", "-nosound", "-NoSourceControl",
               "-AllowCommandletRendering", "-NoAssetRegistryCache", "-DDCNoSaveBoot",
               # A headless commandlet otherwise captures placeholder checkerboards.
               "-ini:Engine:[DevOptions.Shaders]:bAllowAsynchronousShaderCompiling=False",
               f"-abslog={log}"]
        if len(self.batches) == 1:
            cmd.append("-NoTextureStreaming")
        assets = set()
        for rows, tiles in self.batches:
            config = dict(self.config, rows=rows, tiles=tiles)
            (work / "view.json").write_text(json.dumps(config), encoding="utf8")
            with subprocess.Popen(cmd, env={**os.environ, "CARLA_MAP_CAPTURE": str(work)},
                                  creationflags=subprocess.CREATE_NO_WINDOW) as process:
                while True:
                    try:
                        code = process.wait(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        count = len(list(work.glob("*-*.png")))
                        self.message = f"UE4 正在渲染 · {count}/{self.bounds['grid']**2}"
            complete = all((work / f"{x}-{y}.png").is_file()
                           for y in rows for x in range(self.bounds["grid"]))
            if code == 1 and complete and self.cache.name.endswith("_Opt") and building_import_errors_only(log):
                logging.warning("%s: UE4 reported BuildingMaster imports, all tiles present. See %s",
                                self.cache.name, log)
            elif code or not complete:
                raise RuntimeError(f"UE4 渲染失败，请检查 dataset/maps/{self.cache.name}/capture.log")
            assets.update(json.loads((work / "assets.json").read_text(encoding="utf8")))
        return sorted(assets)

    def publish(self, work, assets):
        dest = work / "tiles"
        dest.mkdir()
        grid = self.bounds["grid"]
        overview = Image.new("RGB", (2048, 2048))
        medium = {}
        for y in range(grid):
            for x in range(grid):
                with Image.open(work / f"{x}-{y}.png") as raw:
                    if raw.size != (3072, 3072):
                        raise ValueError("UE4 图块尺寸异常")
                    tile = raw.convert("RGB")
                tile.save(dest / f"{grid}-{x}-{y}.jpg", quality=94, subsampling=0)
                for n, target in [(1, overview), (4, None)]:
                    if grid == n:
                        continue
                    col, row = x*n//grid, y*n//grid
                    if n == 4:
                        if (col, row) not in medium:
                            medium[col, row] = Image.new("RGB", (2048, 2048))
                        target = medium[col, row]
                    x1, y1 = x*n*2048//grid, y*n*2048//grid
                    size = ((x+1)*n*2048//grid-x1, (y+1)*n*2048//grid-y1)
                    target.paste(tile.resize(size, Image.Resampling.LANCZOS), (x1%2048, y1%2048))
            self.message = f"正在生成缩放图层 · {y+1}/{grid}"
        for (x, y), image in medium.items():
            image.save(dest / f"4-{x}-{y}.jpg", quality=94, subsampling=0)
        overview.save(dest / "1-0-0.jpg", quality=96, subsampling=0)
        if signature(self.files) != self.version:
            raise RuntimeError("渲染时关卡发生变化，请刷新")
        key = self.asset_key(assets)
        target = self.cache / key
        target.mkdir(exist_ok=True)
        for name in self.tile_names():
            (dest / name).replace(target / name)
        index = work / "index.json"
        index.write_text(json.dumps(dict(key=key, assets=assets)), encoding="utf8")
        index.replace(self.index)
        self.key = key

    def render(self):
        try:
            self.cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.cache, prefix="capture-") as folder:
                work = Path(folder)
                assets = self.capture(work)
                self.publish(work, assets)
            self.message = ""
        except Exception as exc:
            logging.exception("UE4 capture failed")
            self.message = str(exc)
        finally:
            self.busy = False


def register(view):
    with lock:
        previous = views.get(view.id)
        if previous and previous.busy:
            return previous.state()
        views[view.id] = view
        return view.state()


def state(identifier, start=False):
    with lock:
        view = views.get(identifier)
        if not view:
            raise ValueError("地图已失效，请刷新")
        if start and not view.key and not view.busy and view.editor.is_file():
            if any(v.busy for v in views.values()):
                raise ValueError("另一张地图正在渲染，请稍后重试")
            view.busy, view.message = True, "正在加载 UE4 关卡…"
            threading.Thread(target=view.render).start()
        return view.state()


def tile(url):
    match = re.fullmatch(r"/tiles/([a-f0-9]{24})/([a-f0-9]{24})/(\d{1,2}-\d{1,2}-\d{1,2}\.jpg)", url)
    if match:
        identifier, key, name = match.groups()
        view = views.get(identifier)
        if view and key == view.key:
            return (view.cache / key / name).read_bytes()
    raise FileNotFoundError
