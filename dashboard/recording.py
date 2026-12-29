"""Serial packaged and source-build recordings for the local dashboard."""
from collections import deque
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
from tempfile import TemporaryDirectory
from uuid import uuid4

import maps
from inspection_flight import JUNCTIONS
from recording_options import WEATHERS, run_directory

ROOT = maps.ROOT
SCRIPTS = ROOT / "scripts"
DATASET = ROOT / "dataset"
CLIENTS = {
    "release": dict(root=str(ROOT.parent / "CarlaAir-v0.1.7-Windows11-x86_64"), env="carlaair"),
    "source": dict(root=str(ROOT.parent / "CarlaAir"), engine=str(ROOT.parent / "UE426"), env="carlaairbuild"),
}
SHIPPING = Path("CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe")
LAUNCH = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(SCRIPTS / "start_carlaair_source.ps1")]
OUTPUT = dict(cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
              text=True, encoding="utf-8", errors="replace")


def collector_python(kind):
    env = CLIENTS[kind]["env"]
    if Path(sys.prefix).name.lower() == env:
        return Path(sys.executable)
    return Path.home() / "anaconda3/envs" / env / "python.exe"


def client_config(options):
    kind = options.get("kind") if isinstance(options, dict) else None
    if not isinstance(kind, str) or kind not in CLIENTS:
        raise ValueError("请选择预编译版或源码编译版")
    defaults = CLIENTS[kind]
    root = maps.local_path(options.get("root", defaults["root"]))
    if kind == "release":
        # The top-level executable is a bootstrapper. Manage the real game PID.
        if root.name.lower() == SHIPPING.name.lower() and len(root.parents) >= 4:
            root = root.parents[3]
        elif root.name.lower() == "carlaue4.exe":
            root = root.parent
        if root.name.lower() == "windowsnoeditor":
            root = root.parent
        required = [root / "WindowsNoEditor" / SHIPPING]
    else:
        if root.name.lower() == "carlaue4.uproject":
            root = root.parent
        if root.name.lower() == "carlaue4" and root.parent.name.lower() == "unreal":
            root = root.parent.parent
        engine = maps.local_path(options.get("engine", defaults["engine"]))
        if engine.name.lower() == "ue4editor.exe" and len(engine.parents) >= 4:
            engine = engine.parents[3]
        project = root / "Unreal/CarlaUE4"
        required = [project / "CarlaUE4.uproject", project / "Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll",
                    engine / "Engine/Binaries/Win64/UE4Editor.exe"]
    for file in [*required, root / "AirSimConfig/settings.json", collector_python(kind)]:
        if not file.is_file():
            raise ValueError(f"客户端缺少文件，请检查路径：{file}")
    client = dict(kind=kind, root=str(root))
    if kind == "source":
        client["engine"] = str(engine)
    return client


def occupied(folder):
    if not folder.exists():
        return []
    return sorted({int(m[1]) for p in folder.iterdir()
                   if (m := re.fullmatch(r"run_([0-9]+)", p.name, re.I))})


def scene(root, name, weather, number):
    path = run_directory(root, name, weather, f"run_{number:04d}")
    if path.resolve() != path:
        raise ValueError(f"{name} 保存路径不能是目录联接或符号链接")
    if number in occupied(path.parent):
        raise ValueError(f"{name} {weather} 的编号 {number:03d} 已存在，请更换编号")
    return path


def inspect_simulator():
    result = subprocess.run([*LAUNCH, "-Status"], timeout=12, **OUTPUT)
    if result.returncode:
        raise RuntimeError("无法检查模拟器和端口。" + result.stdout[:200])
    return json.loads(result.stdout)


class Stopped(Exception):
    pass


@contextmanager
def simulator(job, stop, update):
    command = [*LAUNCH, "-Map", job["name"], "-Managed", "-StopFile", str(stop)]
    client = job["client"]
    if client["kind"] == "release":
        command.extend(["-ReleaseRoot", client["root"]])
    else:
        command.extend(["-SourceRoot", client["root"], "-EngineRoot", client["engine"]])
    if job["level"]:
        command.extend(["-CustomLevel", job["level"]])
    with subprocess.Popen(command, stdin=subprocess.PIPE, **OUTPUT) as process:
        messages = deque(maxlen=12)
        for line in process.stdout:
            if line.startswith("PID "):
                update(pid=int(line.split()[1]))
            if line.strip() == "READY":
                break
            if line.strip() == "STOPPED":
                break
            messages.append(line)
        else:
            raise RuntimeError("启动失败 " + "".join(messages).strip()[:700])
        try:
            if stop.exists():
                raise Stopped()
            yield
        finally:
            update(stage="关闭模拟器并检查端口")
            output, _ = process.communicate(None if line.strip() == "STOPPED" else "\n")
            if process.returncode:
                raise RuntimeError("仿真关闭或端口释放失败。" + output[:400])
            update(pid=None)


def record(job, root, update, staging, frames=-1):
    name, number, weather = job["name"], job["number"], job["weather"]
    output = scene(root, name, weather, number)
    capture, stop = staging / "capture", staging / "stop"
    route = maps.existing_route_path(maps.ROUTES / name, job["route"])
    python = collector_python(job["client"]["kind"])
    cmd = [str(python), "-s", "-B", "-u", "-X", "utf8", str(SCRIPTS / "collect_uavdataset.py"),
           "--route-file", str(route), "--route-digest", job["digest"], "--weather", weather,
           "--run-id", output.name, "--output-root", str(root), "--num-frames", str(frames),
           "--staging-dir", str(staging)]
    if job["client"]["kind"] == "release":
        cmd.append("--packaged-client")
    if stop.exists():
        raise Stopped()
    update(stage="启动地图")
    with simulator(job, stop, update):
        scene(root, name, weather, number)
        update(stage="准备起飞")
        tail = deque(maxlen=5)
        cleanup_error = ""
        stopped = False
        with subprocess.Popen(cmd, **OUTPUT) as process:
            update(collector=process.pid)
            for line in process.stdout:
                line = line.strip()
                if not line:
                    continue
                tail.append(line)
                match = re.search(r"\bdistance=([\d.]+)/[\d.]+m", line)
                if match:
                    update(stage="采集中", distance=float(match[1]))
                elif line.startswith(("CARLA 地图已匹配路线", "CARLA 地图加载完成")):
                    update(actual_map=line.split("：")[-1])
                elif "正在自动加载路线地图" in line:
                    update(stage="切换到路线地图")
                elif line.startswith("Traffic warmup:"):
                    update(stage="车流预热")
                elif line.startswith("Traffic warmup complete"):
                    update(stage="飞往起点")
                elif line.startswith("Recording stopped by dashboard"):
                    stopped = True
                elif line.startswith("Cleaning up"):
                    update(stage="清理车流", finishing=True)
                elif line.startswith("Route capture closed"):
                    update(stage="无人机降落")
                elif "cleanup failed" in line:
                    cleanup_error = line
        update(collector=None, finishing=True)
        if process.returncode:
            raise RuntimeError(" ".join(tail)[-500:] or "采集进程异常退出")
        if cleanup_error:
            raise RuntimeError(cleanup_error)
        meta = capture / "metadata.json"
        # A stop can arrive during the final frame, after the last collector check.
        stopped = stopped or stop.exists()
        if stopped and not meta.exists():
            raise Stopped()
        metadata = json.loads(meta.read_text(encoding="utf8"))
        if metadata.get("landing_status") != "landed":
            raise RuntimeError("无人机降落未完成")
        if stopped or metadata.get("recording_stopped"):
            # Leave all frames in this job's TemporaryDirectory for cleanup.
            raise Stopped()
        if not metadata.get("recording_complete"):
            raise RuntimeError("采集未完成")
        elif frames == -1 and not (metadata.get("reference_route_finished") and metadata.get("endpoint_settled")):
            raise RuntimeError("未完成全程或未在终点停稳")
    # Publish only after collector cleanup, UE exit and port release. On Windows
    # rename refuses a destination created concurrently, even an empty directory.
    scene(root, name, weather, number)
    output.parent.mkdir(parents=True, exist_ok=True)
    capture.rename(output)
    update(saved=True)
    return output


def custom_level(item, content):
    # Resolve junctions relative to the selected installation's map directory.
    source = Path(item["path"]).resolve()
    folder = source.parent
    if folder.name.lower() == "opendrive":
        folder = folder.parent
    level = (folder / (source.stem + ".umap")).resolve()
    custom = (content / "Goghy/Maps").resolve()
    if not level.is_relative_to(custom) or not level.is_file():
        raise ValueError("所选客户端的 Goghy/Maps 中缺少同名关卡或路网")
    package = "Goghy/Maps/" + level.relative_to(custom).with_suffix("").as_posix()
    if not re.fullmatch(r"Goghy/Maps/(?:\w+/)*\w+", package) or source.stem.endswith("_Opt"):
        raise ValueError("关卡名称或路径不符合启动要求")
    if source.stem == "TestMap" and package != "Goghy/Maps/TestMap/TestMap":
        raise ValueError("TestMap 需使用已验证出生点的原关卡")
    return package


def catalog(client):
    seen = set()
    layout = "WindowsNoEditor" if client["kind"] == "release" else "Unreal"
    content = Path(client["root"]) / layout / "CarlaUE4/Content"
    custom_maps = content / "Goghy/Maps"
    try:
        official = maps.catalog(str(content))
    except ValueError:
        official = None
    extra = maps.catalog(str(custom_maps), True) if next(custom_maps.rglob("*.xodr"), None) else None
    if not official and not extra:
        raise ValueError("所选客户端没有可录制的地图，请检查 Content 目录")
    for custom, source in enumerate((official, extra)):
        if not source:
            continue
        for item in source["maps"]:
            name = item["name"]
            if name in seen or not name or name in (".", ".."):
                continue
            seen.add(name)
            folder = maps.ROUTES / name
            parents = {w: run_directory(DATASET, name, w, "run_0001").parent for w in WEATHERS}
            routes = []
            error = ""
            level = None
            if custom:
                try:
                    level = custom_level(item, content)
                except (OSError, ValueError) as exc:
                    error = str(exc)
            elif not (content / "Carla/Maps" / (name + ".umap")).is_file():
                error = "所选客户端缺少对应关卡"
            if folder.resolve() != folder or any(p.resolve() != p for p in parents.values()):
                error = "请检查路线或保存目录的链接"
            if not error:
                for key in maps.route_files(folder):
                    try:
                        route = maps.read_route(folder, key, name)
                        points = route["planned_path"]
                        length = sum(math.dist(a[:2], b[:2]) for a, b in zip(points, points[1:]))
                        if length <= JUNCTIONS.get(name, (0,))[0] or len(route["anchors"]) < (3 if custom else 2):
                            raise ValueError("路线过短或缺少巡检观察点")
                        routes.append(dict(key=key, length=length, digest=route["digest"]))
                    except Exception as exc:
                        routes.append(dict(key=key, error=str(exc)))
                if not routes:
                    error = "请先在地图展示中保存飞行路线"
            yield dict(name=name, custom=bool(custom), level=level, routes=routes, error=error,
                       folders={w: p.relative_to(ROOT).as_posix() for w,p in parents.items()},
                       used={w: occupied(p) for w,p in parents.items()})


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = []
        self.running = False
        self.current = None
        self.stop_file = None
        self.cancel_all = False
        self.map_cache = None

    def status(self, client=None):
        with self.lock:
            jobs = self.jobs
            if client and not self.running and jobs and jobs[0]["client"] != client:
                jobs = []
            return dict(running=self.running, cancelling=self.cancel_all and self.running,
                        jobs=[job.copy() for job in jobs])

    def simulator_status(self, probe=True):
        info = inspect_simulator()
        with self.lock:
            current = self.current.copy() if self.current else {}
        sims = info["simulators"]
        sim = next((s for s in sims if s["pid"] == current.get("pid")), sims[0] if sims else {})
        pid = sim.get("pid")
        own = pid and pid == current.get("pid")
        name = sim.get("map") or ""
        if own and current.get("actual_map"):
            name = current["actual_map"]
        elif probe and pid and not own and 2000 in info["ports"]:
            # Re-read only on a world change. Never tick or change an external world.
            try:
                import carla
                client = carla.Client("127.0.0.1", 2000)
                client.set_timeout(2.0)
                world = client.get_world()
                key = (pid, world.id)
                if not self.map_cache or self.map_cache[0] != key:
                    self.map_cache = (key, world.get_map().name.split("/")[-1])
                name = self.map_cache[1]
            except (ImportError, RuntimeError):
                pass
        if current.get("collector") in info["collectors"]:
            state = "正在录制" if own else "模拟器连接丢失，等待采集进程退出"
        elif info["collectors"]:
            state = "其他采集进程运行中"
        elif own:
            state = "本次模拟器"
        elif sim.get("supervised"):
            state = "其他录制任务运行中"
        elif sim.get("managed"):
            state = "检测到残留模拟器"
        elif pid:
            state = "外部模拟器或编辑器运行中"
        elif info["ports"]:
            state = "端口被占用"
        else:
            state = "模拟器未运行"
        return dict(state=state, pid=pid, map=name, ports=info["ports"], collectors=info["collectors"],
                    busy=bool(pid or info["ports"] or info["collectors"]))

    def start(self, requests, weathers, options):
        if not isinstance(requests, list) or not requests:
            raise ValueError("请选择地图")
        if not isinstance(weathers, list) or not weathers or any(w not in WEATHERS for w in weathers):
            raise ValueError("请选择有效天气")
        client = client_config(options)
        selected = {r["name"]: r for r in requests}
        jobs = []
        for item in catalog(client):
            name = item["name"]
            if name not in selected:
                continue
            request = selected.pop(name)
            number = request["number"]
            if type(number) is not int or not 1 <= number <= 999999999:
                raise ValueError("编号须为 1 至 999999999 的整数")
            route = next((r for r in item["routes"] if r["key"] == request["route"]), None)
            if item["error"] or not route or route.get("error") or route["digest"] != request["digest"]:
                raise ValueError(f"{name} 路线已变更或无法使用，请刷新后检查")
            for weather in WEATHERS:
                if weather not in weathers:
                    continue
                scene(DATASET, name, weather, number)
                jobs.append(dict(id=uuid4().hex, name=name, level=item["level"], weather=weather, client=client,
                                 number=number, route=route["key"], digest=route["digest"],
                                 distance=0, length=route["length"], state="queued", stage="等待录制"))
        if selected or len(jobs) != len(requests)*len(weathers):
            raise ValueError("地图或天气重复或已变更，请刷新")
        info = self.simulator_status(probe=False)
        if info["busy"]:
            raise ValueError(info["state"]+"，请先确认并关闭该任务或释放端口")
        with self.lock:
            if self.running:
                raise ValueError("已有录制任务在运行")
            self.jobs = jobs
            self.running = True
            self.cancel_all = False
            threading.Thread(target=self.run, name="CarlaAir recorder", daemon=False).start()
        return self.status()

    def stop(self, task, all_jobs):
        with self.lock:
            if not self.running or not any(j["id"] == task for j in self.jobs):
                raise ValueError("当前队列已结束或已更换，请刷新")
            if all_jobs:
                self.cancel_all = True
                for job in self.jobs:
                    if job["state"] == "queued":
                        job.update(state="cancelled", stage="已取消")
            elif not self.current or self.current["id"] != task:
                raise ValueError("当前任务已切换，请确认后重试")
            if self.current and not self.current.get("finishing"):
                self.stop_file.touch()
                self.current.update(stopping=True)
        return self.status()

    def run(self):
        job = self.jobs[0]
        try:
            DATASET.mkdir(parents=True, exist_ok=True)
            for job in self.jobs:
                with TemporaryDirectory(dir=DATASET, prefix=".recording-") as directory:
                    staging = Path(directory)
                    with self.lock:
                        if self.cancel_all:
                            break
                        self.current = job
                        self.stop_file = staging / "stop"
                        job.update(state="active", stage="启动地图")
                    def update(**fields):
                        with self.lock:
                            job.update(fields)
                    try:
                        record(job, DATASET, update, staging)
                        update(state="done", stage="录制完成", distance=job["length"])
                    except Stopped:
                        update(state="stopped", stage="已停止，数据已清理", distance=0)
                    finally:
                        with self.lock:
                            self.current = self.stop_file = None
        except Exception as exc:
            with self.lock:
                job.update(state="failed", stage=str(exc))
                for other in self.jobs:
                    if other["state"] == "queued":
                        other.update(state="skipped", stage="前序任务失败，未启动")
        finally:
            with self.lock:
                self.running = False

