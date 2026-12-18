"""Local CARLA map discovery and OpenDRIVE loading."""
from copy import copy
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock

from ruamel.yaml import YAML

import imagery
from roads import generate

ROOT = Path(__file__).resolve().parents[1]
ROUTES = ROOT / "configs/routes"
ROUTE_WRITE_LOCK = Lock()
CACHE = ROOT / "dataset/maps"
PREFERENCES = CACHE / "sources.json"
DEFAULT = ROOT.parent / "Carla916/Unreal/CarlaUE4/Content"
EDITOR = Path(os.getenv("UE4_ROOT") or ROOT.parent / "UE426") / "Engine/Binaries/Win64/UE4Editor-Cmd.exe"


def default_content():
    if DEFAULT.is_dir():
        return DEFAULT
    return next(ROOT.parent.glob("CarlaAir*/WindowsNoEditor/CarlaUE4/Content"), DEFAULT)


def local_path(raw):
    if not isinstance(raw, str):
        raise ValueError("路径格式无效")
    raw = raw.strip().strip('"')
    if not raw:
        raise ValueError("请先选择路径")
    return Path(raw).expanduser().resolve(strict=True)


def catalog(raw="", custom=False):
    root = local_path(raw) if raw or custom else default_content()
    if custom:
        if root.is_file():
            if root.suffix.lower() == ".umap":
                candidates = [root.parent / "OpenDrive" / (root.stem+".xodr"), root.with_suffix(".xodr")]
                root = next((p for p in candidates if p.is_file()), None)
                if not root:
                    raise ValueError("未找到同名 .xodr，请检查关卡目录和 OpenDrive 文件夹")
            paths = [root] if root.suffix.lower() == ".xodr" else []
        else:
            paths = sorted(root.rglob("*.xodr"))
    else:
        for suffix in ("", "Unreal/CarlaUE4/Content", "CarlaUE4/Content", "Content",
                       "WindowsNoEditor/CarlaUE4/Content"):
            candidate = root / suffix
            if (candidate / "Carla/Maps").is_dir():
                root = candidate
                break
        routes = {p.name for p in ROUTES.iterdir() if p.is_dir()}
        names = routes.intersection({"Town01", "Town02", "Town03", "Town04",
                                     "Town05", "Town06", "Town07", "Town10HD"})
        paths = sorted(p for p in (root / "Carla/Maps").rglob("*.xodr") if p.stem in names)
    if not paths:
        raise ValueError("未找到 .xodr 地图" if custom else "未找到匹配 configs/routes 的官方地图，请检查 Content 目录")
    return dict(root=str(root), maps=[dict(name=p.stem, path=str(p)) for p in paths])


def initial_sources():
    try:
        options = json.loads(PREFERENCES.read_text(encoding="utf8"))
    except (ValueError, OSError):
        options = {}
    if not isinstance(options, dict):
        options = {}
    def first_available(paths, custom):
        for path in paths:
            if not path:
                continue
            try:
                return catalog(path, custom)
            except (OSError, ValueError):
                continue
        return None

    main = first_available([options.get("official"), str(default_content())], False)
    folder = str(Path(main["root"]) / "Goghy/Maps") if main else None
    extra = first_available([options.get("custom"), folder], True)
    if not main and not extra:
        raise ValueError("请选择 CARLA Content 目录或自定义地图。")
    return [main, extra]


def remember(official, custom):
    # Only remember successfully opened sources. A missing path falls back on next launch.
    options = {}
    if official and local_path(official) != default_content():
        options["official"] = official
    if custom and local_path(custom) != Path(official or default_content()) / "Goghy/Maps":
        options["custom"] = custom
    if options or PREFERENCES.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        PREFERENCES.write_text(json.dumps(options, ensure_ascii=False), encoding="utf8")


def load(raw):
    source = local_path(raw)
    if source.suffix.lower() != ".xodr" or not source.is_file():
        raise ValueError("请选择 OpenDRIVE (.xodr) 文件")
    if source.stem in (".", "..") or source.stem.rstrip(" .") != source.stem or source.is_reserved():
        raise ValueError("地图文件名不适合作为缓存目录")
    data = generate(source)
    directory = source.parent
    if directory.name.lower() == "opendrive":
        directory = directory.parent
    level = directory / (source.stem + ".umap")
    content = next((p for p in level.parents if p.name.lower() == "content"), None)
    name = source.stem
    data.update(name=name, path=str(source), level="", imagery=None)
    # Cooked WindowsNoEditor packages can also contain .uproject and .umap.
    # Their split .uexp payloads cannot be opened in the source editor.
    if (not content or not level.is_file() or level.with_suffix(".uexp").is_file()
            or not (content.parent / "CarlaUE4.uproject").is_file()
            or not (content.parent / "Source").is_dir()):
        data["reason"] = "俯视图需要源码工程 Content 下的同名 .umap 关卡。当前可使用线条拓扑。"
        return data
    package = "/Game/" + level.relative_to(content).with_suffix("").as_posix()
    data["level"] = package
    view = imagery.View(CACHE / name, content, level, package, EDITOR, data["parts"])
    data["imagery"] = imagery.register(view)
    return data


def route_files(folder):
    def order(name):
        return (0, int(name), name) if re.fullmatch("[0-9]+", name) else (1, name.casefold())

    if not folder.exists():
        return []
    return sorted((p.stem for p in folder.glob("*.yaml") if p.is_file()), key=order)


def new_route_path(folder, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("请输入路线名称")
    if (name != name.rstrip(" .") or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or re.fullmatch(r'CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]',
                            name.split(".")[0].rstrip(), re.I)):
        raise ValueError("名称含 Windows 禁用字符、保留名或末尾的空格、句点")
    if name.lower().endswith(".yaml"):
        raise ValueError("请只输入名称，无需填写 .yaml 后缀")
    if len(name.encode("utf-16-le")) > 500:
        raise ValueError("路线文件名过长")
    path = folder / (name + ".yaml")
    if path.exists() or name.casefold() in {s.casefold() for s in route_files(folder)}:
        raise ValueError("同名路线已存在，请更换名称")
    return path


def existing_route_path(folder, name):
    if name not in route_files(folder):
        raise ValueError("路线不存在，请刷新")
    path = folder / (name + ".yaml")
    if path.resolve() != path or path.is_symlink():
        raise ValueError("路线文件不在所选目录")
    return path


def read_route(folder, name, town):
    path = existing_route_path(folder, name)
    return cached_route(path, town, path.stat().st_mtime_ns)


@lru_cache(maxsize=32)
def cached_route(path, town, modified):
    try:
        raw = path.read_bytes()
        route = YAML(typ="safe").load(raw)["route"]
        if route["map"].removesuffix("_Opt") != town:
            raise ValueError("该路线与当前地图不匹配")
        anchors = route["anchors"]
        samples = [[p["x"], p["y"], p.get("z")] for p in route.get("planned_path") or []]
        if not all(math.isfinite(a[k]) for a in anchors for k in "xy") or not all(
                math.isfinite(v) for p in samples for v in p[:2]):
            raise ValueError("路线坐标无效")
        return dict(anchors=anchors, planned_path=samples, digest=sha256(raw).hexdigest(),
                    route_name=route.get("name"), route_map=route["map"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("请检查 YAML 中的 route.map、anchors 和 planned_path") from exc


def replace_route(path, digest, content):
    # Write beside the original so a failed write cannot truncate a good route.
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(content, encoding="utf8")
        with ROUTE_WRITE_LOCK:
            if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("原路线已被修改，请另存为新路线")
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def offline_map(source, modified):
    import carla
    return carla.Map(source.stem, source.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=1)
def sampling_resolution(config, modified):
    return float(YAML(typ="safe").load(config)["route_planner"]["sampling_resolution_m"])


@lru_cache(maxsize=1)
def offline_planner(road_map, resolution):
    from carla_route_planner import GlobalRoutePlanner
    return GlobalRoutePlanner(road_map, resolution)


def join_segments(anchors, segments):
    if len(anchors) < 2 or len(segments) != len(anchors) - 1:
        raise ValueError("锚点与预览路径段数量不匹配")
    endpoints = [[a[k] for k in "xyz"] for a in anchors]
    planned = []
    for i, segment in enumerate(segments):
        if len(segment) < 2 or segment[0] != endpoints[i] or segment[-1] != endpoints[i+1]:
            raise ValueError(f"第 {i+1} 段预览轨迹与锚点不匹配")
        # Adjacent segments share exactly one boundary point.
        for x, y, z in segment[1 if i else 0:]:
            if not all(math.isfinite(v) for v in (x, y, z)):
                raise ValueError("预览轨迹坐标无效")
            planned.append(dict(x=float(x), y=float(y), z=float(z)))
    return planned


def route_request(source, action, data):
    town = source.stem.removesuffix("_Opt")
    folder = ROUTES / town
    if not town or town.rstrip(" .") != town or folder.resolve().parent != ROUTES.resolve():
        raise ValueError("地图名称或路线目录无效")
    if action in ("/routes", "/routes/read"):
        directory = local_path(data["directory"]) if data.get("directory") else folder
        if directory.exists() and not directory.is_dir():
            raise ValueError("请选择路线文件夹")
        if action == "/routes/read":
            return read_route(directory, data["name"], town)
        names = route_files(directory)
        default_names = names if directory == folder else route_files(folder)
        last = max((int(n) for n in default_names if re.fullmatch("[0-9]+", n)), default=0)
        return dict(names=names, directory=str(directory), default=str(folder), next=f"{last + 1:03d}")

    original = None
    if action == "/routes/save" and data.get("overwrite"):
        directory = local_path(data["directory"]) if data.get("directory") else folder
        path = existing_route_path(directory, data["name"])
        original = read_route(directory, data["name"], town)
        if original["digest"] != data["overwrite"] or not original["route_name"]:
            raise ValueError("原路线已变更或缺少名称，请另存为新路线")
    elif action in ("/routes/check", "/routes/save"):
        path = new_route_path(folder, data["name"])
        if action == "/routes/check":
            return {}

    # Plan against the same XODR as the viewer without a running simulator.
    import route_editor as editor
    modified = source.stat().st_mtime_ns
    config = ROOT / "configs/UAVdataset.yaml"
    resolution = sampling_resolution(config, config.stat().st_mtime_ns)
    version = f"{modified}:{resolution}"
    if data.get("version", version) != version:
        raise ValueError("地图或采样间距已更改，请重新加载地图后规划")
    road_map = offline_map(source, modified)
    def plan_segment(start, end):
        if editor.xy_distance(start, end) <= 1e-4:
            raise ValueError("与相邻锚点重合，请重新选点")
        try:
            # The graph is shared. Turn decisions are mutable per trace.
            planner = copy(offline_planner(road_map, resolution))
            segment = editor.plan_full_route(planner, [start, end])
            editor.validate_planned_path_geometry(segment, resolution)
        except RuntimeError as exc:
            raise ValueError("这两点之间无法规划连续路线，请换一个锚点") from exc
        return [[p["x"], p["y"], p["z"]] for p in segment]

    if action == "/routes/snap":
        previous, following = data.get("previous"), data.get("following")
        if data.get("bridge"):
            return dict(version=version, segments=[plan_segment(previous, following)])
        xyz = [float(data[k]) for k in "xyz"]
        if not all(map(math.isfinite, xyz)):
            raise ValueError("坐标无效")
        waypoint = road_map.get_waypoint(editor.carla.Location(*xyz))
        if waypoint is None:
            raise ValueError("找不到驾驶车道，请重新选点")
        anchor = editor.waypoint_to_anchor(waypoint)
        segments = []
        if previous:
            segments.append(plan_segment(previous, anchor))
        if following:
            segments.append(plan_segment(anchor, following))
        return dict(anchor=anchor, version=version, segments=segments)

    anchors = []
    for point in data["anchors"]:
        waypoint = road_map.get_waypoint_xodr(point["road_id"], point["lane_id"], point["s"])
        if waypoint is None or waypoint.transform.location.distance(editor.make_location(point)) > .5:
            raise ValueError(f"锚点 {len(anchors)+1} 与当前车道不符，请重新选点")
        # Preserve the preview coordinates. Rounded lane s can shift a second projection.
        anchors.append({k: point[k] for k in ("x", "y", "z", "road_id", "section_id", "lane_id", "s")})
    planned = join_segments(anchors, data.get("segments", []))
    editor.validate_planned_path_geometry(planned, resolution)
    route = dict(name=f"{town}_{path.stem}", map=source.stem, anchors=anchors, planned_path=planned)
    if original:
        route.update(name=original["route_name"], map=original["route_map"])
    yaml = YAML(typ="safe")
    yaml.default_flow_style = False
    yaml.sort_base_mapping_type_on_output = False
    output = io.StringIO()
    yaml.dump(dict(route=route), output)
    if original:
        replace_route(path, original["digest"], output.getvalue())
        return dict(name=path.stem)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf8") as stream:
            stream.write(output.getvalue())
    except FileExistsError as exc:
        raise ValueError("同名路线已存在，请更换名称") from exc
    return dict(name=path.stem)
