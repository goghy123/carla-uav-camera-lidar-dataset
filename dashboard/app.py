"""启动本地数据集与地图分析网页：python app.py [数据集目录]。"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import webbrowser

sys.dont_write_bytecode = True
import numpy as np

import maps
import imagery
from geometry import discover_runs
from statistics_crop import analyze

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "scripts"))
import recording


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")


def parameters(data):
    xyz = np.asarray(data["xyz"], dtype=np.float32)
    level, mask = float(data["percent"]), float(data["mask"])
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or min(xyz) <= 0:
        raise ValueError("X、Y、Z 半范围均须为有限正数")
    if not 0 <= level <= 100 or not np.isfinite(mask) or mask < 0:
        raise ValueError("覆盖率须在 0–100% 内，Z 屏蔽距离须为有限非负数")
    return xyz, level, mask


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        # Map tiles and polling generate many access logs. Keep log_error intact.
        pass

    def reply(self, content, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind if kind == "image/jpeg" else kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def local_request(self, post=False):
        address = self.server.address
        valid = self.headers.get("Host") == address
        if post:
            valid = valid and self.headers.get("Origin") == "http://" + address
        if not valid:
            self.send_error(403)
        return valid

    def do_GET(self):
        if not self.local_request():
            return
        files = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                 "/style.css": ("style.css", "text/css"), "/map": ("map.html", "text/html"),
                 "/map.js": ("map.js", "text/javascript"), "/map.css": ("map.css", "text/css"),
                 "/recording.js": ("recording.js", "text/javascript")}
        if self.path in files:
            file, kind = files[self.path]
            self.reply((HERE / file).read_bytes(), kind)
        elif self.path.startswith("/tiles/"):
            try:
                self.reply(imagery.tile(self.path), "image/jpeg")
            except OSError:
                self.send_error(404)
        elif self.path == "/default":
            self.reply(encode(str(self.server.initial or "")))
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.local_request(post=True):
            return
        streaming = False
        try:
            length = int(self.headers.get("Content-Length", 0))
            # Saving includes the previewed XYZ samples for every segment.
            limit_mb = 16 if self.path == "/routes/save" else 1
            if not 0 < length <= limit_mb * 1024 * 1024:
                raise ValueError("请求长度无效")
            data = json.loads(self.rfile.read(length))
            if self.path == "/record/catalog":
                streaming = True
                self.stream(recording.catalog())
                self.wfile.write(encode(self.server.recorder.status()) + b"\n")
            elif self.path == "/record/status":
                self.reply(encode(self.server.recorder.status()))
            elif self.path == "/record/start":
                self.reply(encode(self.server.recorder.start(data["jobs"], data["weathers"])))
            elif self.path == "/record/stop":
                self.reply(encode(self.server.recorder.stop(data["id"], data.get("all") is True)))
            elif self.path == "/record/simulator":
                self.reply(encode(self.server.recorder.simulator_status()))
            elif self.path == "/maps/initial":
                self.reply(encode(maps.initial_sources()))
            elif self.path == "/maps/remember":
                maps.remember(data.get("official"), data.get("custom"))
                self.reply(encode({"ok": True}))
            elif self.path == "/maps":
                self.reply(encode(maps.catalog(data.get("path", ""), data.get("custom", False))))
            elif self.path == "/map":
                result = maps.load(data["path"])
                self.server.map_paths.add(result["path"])
                self.reply(encode(result))
            elif self.path in ("/routes", "/routes/read", "/routes/check", "/routes/snap", "/routes/save"):
                if data["path"] not in self.server.map_paths:
                    raise ValueError("请重新加载地图")
                self.reply(encode(maps.route_request(Path(data["path"]), self.path, data)))
            elif self.path == "/imagery":
                self.reply(encode(imagery.state(data["id"], data.get("start", False))))
            elif self.path == "/choose":
                kind = data.get("kind", "dataset")
                if kind not in ("dataset", "content", "folder", "map", "routes"):
                    raise ValueError("未知路径类型")
                proc = subprocess.run([sys.executable, "-B", str(HERE / "app.py"), "--pick",
                                       "--kind", kind, "--", str(data.get("directory", ""))], capture_output=True, check=True)
                self.reply(encode(json.loads(proc.stdout)))
            elif self.path == "/scan":
                root = Path(data["directory"]).expanduser().resolve(strict=True)
                if not root.is_dir():
                    raise ValueError("请选择文件夹")
                runs = discover_runs(root)
                self.server.allowed.update(map(str, runs))
                self.reply(encode(dict(directory=str(root), runs=[
                    dict(id=str(r), name=r.relative_to(root).as_posix() if r != root
                         else f"{r.parent.name}/{r.name}") for r in runs])))
            elif self.path in ("/analyze", "/play"):
                half, level, mask = parameters(data)
                ids = list(dict.fromkeys(data["runs"]))
                if not ids or not all(i in self.server.allowed for i in ids):
                    raise ValueError("请先选择目录并勾选航次")
                if self.path == "/play":
                    if len(ids) != 1 or data["rule"] not in ("center", "coverage"):
                        raise ValueError("请选择一个航次和回放规则")
                    cmd = [sys.executable, "-B", str(HERE / "player.py"), "--scene", ids[0],
                           "--x", str(float(half[0])), "--y", str(float(half[1])),
                           "--z", str(float(half[2])), "--mask", str(mask)]
                    if data["rule"] == "coverage":
                        cmd.extend(["--IOU", str(level)])
                    if not (Path(ids[0]) / "calibration.json").is_file():
                        raise ValueError("航次缺少 calibration.json，无法回放")
                    player = subprocess.Popen([*cmd, "--notify-ready"], stdout=subprocess.PIPE)
                    with player.stdout as output:
                        if output.readline().strip() != b"READY":
                            raise ValueError("回放窗口未能启动，请查看启动网页的控制台错误信息")
                    self.reply(encode({"ok": True}))
                else:
                    streaming = True
                    # ID is the full discovered path; identical run numbers remain distinct.
                    self.stream(analyze([(i, Path(i)) for i in ids], half, level, mask))
            else:
                self.send_error(404)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass
        except Exception as exc:
            message = encode(dict(type="error", error=str(exc)))
            if streaming:
                self.wfile.write(message + b"\n")
            else:
                self.reply(message, status=400)

    def stream(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.end_headers()
        for event in events:
            self.wfile.write(encode(event) + b"\n")
            self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--no-browser", action="store_true", help="仅打印网址")
    parser.add_argument("--pick", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kind", default="dataset", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pick:
        from PyQt6.QtWidgets import QApplication, QFileDialog
        app = QApplication([])
        directory = str(args.directory or "")
        if args.kind == "map":
            selected, _ = QFileDialog.getOpenFileName(None, "选择自定义地图", directory,
                                                      "CARLA 地图 (*.xodr *.umap)")
        else:
            title = {"content": "选择 CARLA Content 目录", "folder": "选择地图目录", "routes": "选择路线目录"}.get(
                args.kind, "选择数据集或航次目录")
            selected = QFileDialog.getExistingDirectory(None, title, directory)
        print(json.dumps(selected))
        return
    default = next((p / "dataset" for p in (Path.cwd(), *HERE.parents)
                    if (p / "dataset").is_dir()), None)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.allowed = set()
        server.recorder = recording.Recorder()
        server.map_paths = set()
        server.initial = args.directory.resolve() if args.directory else default
        server.address = f"127.0.0.1:{server.server_port}"
        url = "http://" + server.address
        if args.no_browser or not webbrowser.open(url):
            print(f"{url}   Ctrl+C 退出", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
