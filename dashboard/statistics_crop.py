"""按航次缓存地面坐标系标注和分析结果，按选中航次合并推荐。"""
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from zipfile import BadZipFile

import numpy as np

from geometry import (box_center, coverage_percent, crop_transform, frame_annotations,
                      load_json, run_frames)


CACHE = Path(__file__).resolve().parents[1] / "dataset" / "dataset_analysis"
VERSION = 1


def cache_path(kind, *parts, suffix=".json"):
    key = sha256(json.dumps([VERSION, *parts], sort_keys=True).encode()).hexdigest()
    return CACHE / kind / (key + suffix)


def read_cache(path):
    try:
        data = load_json(path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            if path.suffix == ".npz":
                np.savez(tmp, **data)
            else:
                tmp.write(json.dumps(data, allow_nan=False).encode())
            tmp.close()
            name.replace(path)
        finally:
            tmp.close()
            name.unlink(missing_ok=True)


def signature(run):
    """用实际输入的文件名、长度和纳秒修改时间检测增删和改写。"""
    digest = sha256()
    for folder, ext in (("lidar", ".bin"), ("labels", ".json"), ("pose", ".json")):
        digest.update(folder.encode())
        with os.scandir(run / folder) as items:
            for item in sorted(items, key=lambda e: e.name):
                if item.name.lower().endswith(ext):
                    stat = item.stat()
                    digest.update(f"{item.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def cached_run(name, stamp, config):
    path = cache_path("results", name, config)
    row = read_cache(path)
    if row.get("stamp") != stamp or row.get("name") != name or not all(
            k in row for k in ("frames", "used", "masked", "outside", "bins", "recommendation")):
        return None
    if not cache_path("geometry", name, suffix=".npz").is_file():
        return None
    return row


def inspect_run(path, config):
    name = str(path)
    try:
        stamp = signature(path)
    except OSError as exc:
        return dict(state="数据不完整", error=str(exc))
    row = cached_run(name, stamp, config)
    if row:
        return dict(state="已缓存", result=row)
    previous = read_cache(cache_path("latest", name))
    if not previous:
        return dict(state="待分析")
    return dict(state="数据已变更" if previous.get("stamp") != stamp else "待重新分析")


def enclosing_mm(bound, minimum=1):
    """使播放器实际采用的 float32 边界包住该坐标的最小毫米档位。"""
    lower = math.floor(float(bound) * 1000)
    return max(minimum, lower + int(float(np.float32(lower / 1000)) < float(bound)))


def recommended(boxes, centers, level):
    if not len(boxes):
        return {"center": None, "coverage": None}
    # X、Y 对称，Z 两侧从原点分别向下、向上扩展。中心规则是开区间。
    maxima = [*np.abs(centers[:, :2]).max(axis=0), -centers[:, 2].min(), centers[:, 2].max()]
    center = [enclosing_mm(v) / 1000 for v in np.nextafter(maxima, np.float32(np.inf))]
    center[2] *= -1
    return {"center": center, "coverage": coverage_sizes(boxes, level)}


def coverage_sizes(boxes, level, *, include_origin=True):
    low, high = boxes.min(axis=1), boxes.max(axis=1)
    bounds = np.full((2, 3), np.inf, dtype=np.float32)
    bounds[0] *= -1
    sizes = []
    for axis, extents in enumerate([np.maximum(-low[:, 0], high[:, 0]),
                                    np.maximum(-low[:, 1], high[:, 1]), -low[:, 2], high[:, 2]]):
        def set_limit(mm):
            if axis < 2:
                bounds[:, axis] = (-mm / 1000, mm / 1000)
            elif axis == 2:
                bounds[0, 2] = -mm / 1000
            else:
                bounds[1, 2] = mm / 1000

        # 单柱的所有物体可能都在地面同一侧，Z 区间无需包含零点。
        best = 1
        if not include_origin and axis == 2:
            best = math.floor(-high[:, 2].max() * 1000) - 1
            # XY 完整时，沿框的局部 Z 轴切去的比例至多为两端超出量之和
            # 除以竖边的 Z 投影。仅跳过保守下界已达标的框，临界框仍精确裁切。
            dz = (boxes[:, 1::2, 2] - boxes[:, ::2, 2]).min(axis=1)
            inside_xy = ((low[:, :2] >= bounds[0, :2]) & (high[:, :2] <= bounds[1, :2])).all(axis=1)
            allowance = np.where(inside_xy, dz * (1 - level / 100) - 1e-4, -1.)
        if not include_origin and axis == 3:
            best = round(sizes[2] * 1000) + 1
        for i in np.argsort(extents)[::-1]:
            upper = enclosing_mm(extents[i], best)
            if upper <= best:
                break
            if level == 100:
                best = upper
                break
            set_limit(best)
            if not include_origin and axis >= 2:
                excess = max(0., bounds[0, 2] - low[i, 2]) + max(0., high[i, 2] - bounds[1, 2])
                if excess <= allowance[i]:
                    continue
            if coverage_percent(boxes[i], bounds) >= level:
                continue
            lower = best
            while upper - lower > 1:
                mid = (upper + lower) // 2
                set_limit(mid)
                if coverage_percent(boxes[i], bounds) >= level:
                    upper = mid
                else:
                    lower = mid
            best = upper
        set_limit(best)
        sizes.append((-best if axis == 2 else best) / 1000)
    return sizes


def load_geometry(name, stamp):
    try:
        with np.load(cache_path("geometry", name, suffix=".npz"), allow_pickle=False) as data:
            if data["stamp"].item() == stamp:
                return data["centers"], data["boxes"], int(data["frames"])
    except (ValueError, OSError, KeyError, EOFError, BadZipFile):
        pass
    return None


def extract(name, stamp, progress):
    path = Path(name)
    frames = run_frames(path)
    centers, boxes = [], []
    last = 0.
    for i, frame in enumerate(frames, 1):
        pose, objects = frame_annotations(frame)
        rotation, offset, _ = crop_transform(pose, False)
        for obj in objects:
            box = obj["bbox3d"]["lidar"]
            center = box_center(box, rotation, offset)
            corners = np.asarray(box["corners_xyz_m"]) @ rotation.T + offset
            if corners.shape != (8, 3) or not np.isfinite(corners).all() or not np.isfinite(center).all():
                raise ValueError(f"{name}/{frame.stem} 标注中心或角点无效")
            centers.append(center)
            boxes.append(corners)
        if monotonic() - last >= .35:
            yield progress(.8 * i / len(frames), f"{i:,} / {len(frames):,} 帧")
            last = monotonic()
    centers = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    boxes = np.asarray(boxes).reshape(-1, 8, 3)
    if signature(path) != stamp:
        raise ValueError("航次在读取期间发生变化，请重新读取目录")
    save_cache(cache_path("geometry", name, suffix=".npz"),
               dict(stamp=stamp, centers=centers, boxes=boxes, frames=len(frames)))
    return centers, boxes, len(frames)


def included(centers, mask):
    z = centers[:, 2].astype(float)
    return (z >= mask[0]) & (z <= mask[1])


def height_bins(centers):
    return np.floor((centers[:, 2].astype(float) + 1) / 2).astype(int) * 2


def height_ranges(ids, stamps, level):
    """按柱合并所有标注（包括屏蔽框），沿用三维覆盖率推荐的轴顺序。"""
    if not level:
        return {}
    path = cache_path("height_ranges", sorted(zip(ids, stamps)), level)
    saved = read_cache(path)
    if saved:
        return saved
    groups = {}
    for name, stamp in zip(ids, stamps):
        data = load_geometry(name, stamp)
        if data is None:
            raise ValueError("航次缓存已变化，请重新读取目录")
        heights = height_bins(data[0])
        for z in np.unique(heights):
            groups.setdefault(int(z), []).append(data[1][heights == z])
    ranges = {}
    for z, parts in groups.items():
        boxes = parts[0] if len(parts) == 1 else np.concatenate(parts)
        ranges[str(z)] = coverage_sizes(boxes, level, include_origin=False)[2:]
    save_cache(path, ranges)
    return ranges


def statistics(geometry, bounds, level, mask):
    centers, boxes, frames = geometry
    keep = included(centers, mask)
    heights = height_bins(centers)
    bins = [dict(Counter(heights[group].tolist())) for group in (keep, ~keep)]
    centers, boxes = centers[keep], boxes[keep]
    lower, upper = bounds
    outside = np.any((centers <= lower) | (centers >= upper), axis=1)
    # 仅跨越裁剪面的框需要逐一计算三维交集。
    low, high = boxes.min(axis=1), boxes.max(axis=1)
    disjoint = np.any((low >= upper) | (high <= lower), axis=1)
    partial = ~disjoint & np.any((low < lower) | (high > upper), axis=1)
    excluded = 0 if not level else int(disjoint.sum()) + sum(
        coverage_percent(corners, bounds) < level for corners in boxes[partial])
    return dict(frames=frames, used=len(boxes), masked=int((~keep).sum()), bins=bins,
                outside=[int(outside.sum()), int(excluded)], recommendation=recommended(boxes, centers, level))


def analyze(ids, config, bounds, level, mask):
    for index, name in enumerate(ids):
        def progress(fraction, label):
            return dict(type="progress", percent=100 * (index + fraction) / len(ids), label=f"{name} · {label}")

        yield progress(0, "核对缓存")
        try:
            stamp = signature(Path(name))
            row = cached_run(name, stamp, config)
            if not row:
                geometry = load_geometry(name, stamp)
                if geometry is None:
                    geometry = yield from extract(name, stamp, progress)
                yield progress(.8, "计算筛选结果和推荐范围")
                row = dict(name=name, stamp=stamp, **statistics(geometry, bounds, level, mask))
                if signature(Path(name)) != stamp:
                    raise ValueError("分析期间数据发生变化，请重新读取目录")
                save_cache(cache_path("results", name, config), row)
                save_cache(cache_path("latest", name), dict(stamp=stamp))
            yield dict(type="run", **row)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            yield dict(type="failed", name=name, error=str(exc))
    yield dict(type="done")


def combined(ids, stamps, config, level, mask):
    # 各轴按先后顺序优化，不能直接取各航次推荐值的最大值。
    path = cache_path("combined", sorted(zip(ids, stamps)), config)
    saved = read_cache(path)
    if "center" in saved and "coverage" in saved:
        return saved
    centers, boxes = [], []
    for name, stamp in zip(ids, stamps):
        data = load_geometry(name, stamp)
        if data is None:
            raise ValueError("航次缓存已变化，请重新读取目录")
        keep = included(data[0], mask)
        centers.append(data[0][keep])
        boxes.append(data[1][keep])
    result = recommended(np.concatenate(boxes), np.concatenate(centers), level)
    save_cache(path, result)
    return result
