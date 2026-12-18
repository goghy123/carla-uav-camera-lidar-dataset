"""逐航次分析 GT。分析和回放共用 geometry 中的坐标系和体积计算。"""
from collections import Counter
from time import monotonic
import math

import numpy as np

from geometry import box_center, coverage_percent, crop_transform, frame_annotations, run_frames


def enclosing_mm(bound):
    """最小正毫米档位，使播放器实际采用的 float32 边界包住该坐标。"""
    lower = math.floor(float(bound) * 1000)
    return max(1, lower + int(float(np.float32(lower / 1000)) < float(bound)))


def recommended(boxes, maxima, level):
    if not len(boxes):
        return {"center": None, "coverage": None}
    center = [enclosing_mm(v) / 1000 for v in np.nextafter(maxima, np.float32(np.inf))]
    # 在 1 mm 网格上按 X、Y、Z 顺序优化。固定前面已选的轴，将后面的轴放宽。
    extents = np.abs(boxes).max(axis=1)
    half = np.full(3, np.inf, dtype=np.float32)
    sizes = []
    for axis in range(3):
        best = 1
        for i in np.argsort(extents[:, axis])[::-1]:
            bound = extents[i, axis]
            upper = enclosing_mm(bound)
            if upper <= best:
                break
            if level == 100:
                best = upper
                break
            half[axis] = best / 1000
            if coverage_percent(boxes[i], half) >= level:
                continue
            lower = best
            while upper - lower > 1:
                mid = (upper + lower) // 2
                half[axis] = mid / 1000
                if coverage_percent(boxes[i], half) >= level:
                    upper = mid
                else:
                    lower = mid
            best = upper
        sizes.append(best / 1000)
        half[axis] = sizes[-1]
    return {"center": center, "coverage": sizes}


def analyze(runs, half, level, mask):
    indexed = []
    for name, path in runs:
        yield dict(type="progress", percent=0, label=f"核对帧号 · {name}")
        indexed.append((name, run_frames(path)))
    total = sum(len(frames) for _, frames in indexed)
    all_boxes = []
    global_max = np.zeros(3, dtype=np.float32)
    done, last = 0, 0.
    for name, frames in indexed:
        bins = [Counter(), Counter()]
        boxes = []
        maxima = np.zeros(3, dtype=np.float32)
        outside = [0, 0]
        for frame in frames:
            pose, objects = frame_annotations(frame)
            rotation, offset, _ = crop_transform(pose, False)
            for obj in objects:
                box = obj["bbox3d"]["lidar"]
                center = box_center(box, rotation, offset)
                if not np.isfinite(center).all():
                    raise ValueError(f"{name}/{frame.stem} 标注中心非有限值")
                z = float(center[2])
                masked = mask > 0 and abs(z) > mask
                bins[int(masked)][math.floor((z + 1) / 2) * 2] += 1
                if masked:
                    continue
                corners = np.asarray(box["corners_xyz_m"]) @ rotation.T + offset
                if corners.shape != (8, 3) or not np.isfinite(corners).all():
                    raise ValueError(f"{name}/{frame.stem} 标注角点无效")
                boxes.append(corners)
                maxima = np.maximum(maxima, abs(center))
                outside[0] += int(np.any(abs(center) >= half))
                outside[1] += int(coverage_percent(corners, half) < level)
            done += 1
            if monotonic() - last >= .3:
                yield dict(type="progress", percent=95 * done / total, label=f"{name} · {done:,} / {total:,} 帧")
                last = monotonic()
        boxes = np.asarray(boxes).reshape(-1, 8, 3)
        yield dict(type="progress", percent=95 * done / total, label=f"计算航次推荐 · {name}")
        rec = recommended(boxes, maxima, level)
        yield dict(type="run", name=name, frames=len(frames), used=len(boxes),
                   masked=sum(bins[1].values()), bins=[dict(b) for b in bins],
                   outside=outside, recommendation=rec)
        all_boxes.append(boxes)
        global_max = np.maximum(global_max, maxima)
    yield dict(type="progress", percent=97, label="合并所选航次，计算全局推荐")
    combined = rec if len(runs) == 1 else recommended(np.concatenate(all_boxes), global_max, level)
    yield dict(type="done", recommendation=combined, used=sum(map(len, all_boxes)), frames=total)
