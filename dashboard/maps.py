"""Local CARLA map discovery and OpenDRIVE loading."""
import json
import os
from pathlib import Path

import imagery
from roads import generate

ROOT = Path(__file__).resolve().parents[1]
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
        # Route filenames mirror route.map. Skip parsing thousands of route anchors.
        routes = {p.stem.removesuffix("_Opt") for p in (ROOT / "configs/routes").glob("*.yaml")}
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
