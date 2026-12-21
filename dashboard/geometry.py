"""Ground-relative coordinates and oriented box clipping."""
import json
import math
import os
from pathlib import Path
import re

import numpy as np


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


# runs/uav-v3/uav-v3-town-d2-conv-keepfuser-s9-e20/configs.yaml
FIXED_OFFSET = 34.24844264984131
XY_HALF, Z_HALF = 51.2, 13.0


def crop_transform(pose, fixed):
    """原始 LiDAR -> 水平检测系（前、左、上）。与 UAV 转换器使用相同的航向。"""
    world = np.asarray(pose["T_world_lidar"], dtype=np.float64)
    yaw = (math.radians(pose["base_yaw_deg"]) if "base_yaw_deg" in pose
           else math.atan2(world[1, 0], world[0, 0]))
    c, s = math.cos(yaw), math.sin(yaw)
    world_to_heading = np.array([[c, s, 0], [s, -c, 0], [0, 0, 1]])
    height = world[2, 3] - pose["road_z_m"]
    if not np.isfinite(world).all() or not np.isfinite([height, yaw]).all():
        raise ValueError("该帧位姿或路面高程无效")
    # 两种原点与雷达在世界系中共用 XY，因此检测系中的平移仅有 Z。
    offset = np.array([0., 0., FIXED_OFFSET if fixed else height])
    return world_to_heading @ world[:3, :3], offset, height


def frame_annotations(path):
    run = path.parent.parent
    name = path.stem + ".json"
    pose = load_json(run / "pose" / name)
    labels = load_json(run / "labels" / name)
    if (pose["sample_index"] != int(path.stem) or labels["sample_index"] != int(path.stem)
            or pose["carla_frame"] != labels["carla_frame"]):
        raise ValueError(f"{path} 的位姿与标注帧号不匹配")
    return pose, labels["objects"]


def box_center(box, rotation, offset):
    return (rotation @ box["center_xyz_m"] + offset).astype(np.float32)


# CARLA 角点按 XYZ 的三个二进制位排列。保留六个面的环绕顺序用于三维裁切。
FACES = np.array([[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4],
                  [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]])


def clip_faces(faces, axis, limit, sign):
    """用一个半空间裁剪凸多面体，再用穿过平面的边交点封口。"""
    clipped, cap = [], []
    for face in faces:
        distances = sign * face[:, axis] - limit
        keep = distances <= 0
        if keep.all():
            clipped.append(face)
            continue
        if not keep.any():
            continue
        polygon = []
        for i in range(len(face)):
            j = i - 1
            if keep[i] != keep[j]:
                t = distances[j] / (distances[j] - distances[i])
                point = face[j] + t * (face[i] - face[j])
                point[axis] = sign * limit
                polygon.append(point)
                cap.append(point)
            if keep[i]:
                polygon.append(face[i])
        if len(polygon) >= 3:
            clipped.append(np.asarray(polygon))
    if len(cap) >= 3:
        cap = np.unique(cap, axis=0)
        uv = np.delete(cap - cap.mean(axis=0), axis, axis=1)
        clipped.append(cap[np.argsort(np.arctan2(uv[:, 1], uv[:, 0]))])
    return clipped


def poly_volume(faces):
    """从多面体内点向每个面划分四面体，兼容两种角点绕序。"""
    if not faces:
        return 0.
    interior = np.concatenate(faces).mean(axis=0)
    volume = 0.
    for face in faces:
        v = face - interior
        volume += np.abs(np.cross(v[1:-1], v[2:]) @ v[0]).sum()
    return volume / 6


def crop_bounds(x, y, z_min, z_max):
    bounds = np.array([[-x, -y, z_min], [x, y, z_max]], dtype=np.float32)
    if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("X、Y 半范围须大于 0，Z 下限须小于上限，且均为有限数")
    return bounds


def height_range(low, high):
    if any(v is not None and not math.isfinite(v) for v in (low, high)):
        raise ValueError("GT 中心高度须为有限数或留空")
    if low is not None and high is not None and low > high:
        raise ValueError("GT 中心高度下限不能大于上限")
    return (-math.inf if low is None else low, math.inf if high is None else high)


def coverage_percent(corners, bounds):
    """标注有向框与检测范围的交集体积 / 标注框体积。"""
    lower, upper = bounds
    low, high = corners.min(axis=0), corners.max(axis=0)
    if np.all(low >= lower) and np.all(high <= upper):
        return 100.
    if np.any(low >= upper) or np.any(high <= lower):
        return 0.
    faces = list(corners[FACES])
    full = poly_volume(faces)
    if full <= 0:
        raise ValueError("标注框体积为零")
    for axis in range(3):
        if high[axis] > upper[axis]:
            faces = clip_faces(faces, axis, upper[axis], 1)
        if low[axis] < lower[axis]:
            faces = clip_faces(faces, axis, -lower[axis], -1)
    # 发生裁切时避免舍入到 100%；完整包含由上方角点检查确定。
    return min(np.nextafter(100., 0.), 100. * poly_volume(faces) / full)


def run_frames(run):
    frames = sorted((run / "lidar").glob("*.bin"))
    if not frames:
        raise ValueError(f"{run}/lidar 中没有点云帧")
    ids = {p.stem for p in frames}
    for folder in ("pose", "labels"):
        if ids != {p.stem for p in (run / folder).glob("*.json")}:
            raise ValueError(f"{run}/{folder} 的帧号与点云不匹配")
    return frames


def discover_runs(directory):
    runs = []
    for parent, folders, _ in os.walk(directory):
        folders[:] = [f for f in folders if f != "dataset_analysis" and not f.startswith(".recording-")]
        run = Path(parent)
        if re.fullmatch(r"run_\d+", run.name):
            folders.clear()
            # A failed startup can leave empty sensor directories behind.
            if next((run / "lidar").glob("*.bin"), None) is not None:
                runs.append(run)
    return sorted(runs)
