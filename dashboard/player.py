"""LiDAR crop playback for the local analysis page."""
import argparse
from itertools import product
from pathlib import Path
import sys
sys.dont_write_bytecode = True

import numpy as np
from vispy import use
use(app="PyQt6", gl="gl2")
from geometry import (XY_HALF, Z_HALF, run_frames, load_json, crop_transform,
                      frame_annotations, coverage_percent, box_center, crop_bounds, height_range)
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import QApplication, QMainWindow
from vispy import scene

def read_xyz(path):
    if path.stat().st_size % 16:
        raise ValueError(f"{path} 不是完整的 float32 XYZI 点云")
    xyz = np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3]
    return xyz[np.isfinite(xyz).all(axis=1)]


BBOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (0, 4), (4, 5), (5, 1), (5, 7),
    (7, 6), (6, 4), (6, 2), (7, 3),
)


def lidar_cuboid_segments(corners):
    return np.asarray(corners, dtype=np.float32)[np.asarray(BBOX_EDGES).ravel()]


def box_overlays(objects, rotation, offset, bounds, percent=None, mask=(-np.inf, np.inf)):
    groups = [[], []]  # 框外、框内
    for obj in objects:
        box = obj["bbox3d"]["lidar"]
        center = box_center(box, rotation, offset)
        if not mask[0] <= float(center[2]) <= mask[1]:
            continue
        # UAVObjectRangeFilter3D 对 gravity_center 使用严格的 XYZ 开区间。
        inside = np.all((center > bounds[0]) & (center < bounds[1]))
        corners = np.asarray(box["corners_xyz_m"]) @ rotation.T + offset
        if percent is not None:
            inside = coverage_percent(corners, bounds) >= percent
        groups[int(inside)].append(lidar_cuboid_segments(corners))
    return groups


class Player(QMainWindow):
    def __init__(self, run, frames, bounds, fixed, fps, percent=None, mask=(-np.inf, np.inf)):
        super().__init__()
        self.run, self.frames = run, frames
        self.bounds, self.fixed = bounds, fixed
        self.percent = percent
        self.mask = mask
        self.index = 0
        self.canvas = scene.SceneCanvas(keys=None, bgcolor="#101720")
        self.setCentralWidget(self.canvas.native)
        view = self.canvas.central_widget.add_view()
        self.camera = scene.TurntableCamera(fov=0, azimuth=-55, elevation=35)
        view.camera = self.camera
        self.points = scene.visuals.Markers(antialias=0, parent=view.scene)
        self.boxes = []
        for color in ("#ff5454", "#55ee75", "#428dff"):
            line = scene.visuals.Line(color=color, width=2, connect="segments", parent=view.scene)
            line.order = 2
            line.set_gl_state(depth_test=False)
            self.boxes.append(line)
        lower, upper = bounds
        corners = np.array(list(product(*bounds.T)))
        self.boxes[2].set_data(pos=lidar_cuboid_segments(corners))
        self.vertical = scene.visuals.Line(color="#eab961", parent=view.scene)
        self.origins = scene.visuals.Markers(parent=view.scene)
        self.origins.order = 3
        self.origins.set_gl_state(depth_test=False)
        mode = "固定偏移" if fixed else "地面垂足"
        rule = "中心点" if percent is None else f"标注框覆盖率 ≥ {percent:g}%"
        self.setWindowTitle(f"{run.parent.name}/{run.name}  |  {mode}  |  {rule}  |  X ±{upper[0]:g}  Y ±{upper[1]:g} m   Z [{lower[2]:g}, {upper[2]:g}] m")
        self.resize(1100, 740)
        self.timer = QTimer(self)
        self.timer.setInterval(max(1, round(1000 / fps)))
        self.timer.timeout.connect(self.advance)
        for key, action in [("Space", self.toggle), ("Left", lambda: self.step(-1)),
                            ("Right", lambda: self.step(1)), ("Esc", self.close), ("Q", self.close)]:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
        self.draw_frame()
        radius = max(65., *upper[:2])
        z = max(65., float(upper[2]))
        self.camera.set_range(x=(-radius, radius), y=(-radius, radius), z=(min(0., lower[2]), z))
        self.timer.start()

    def draw_frame(self):
        path = self.frames[self.index]
        pose, objects = frame_annotations(path)
        rotation, offset, height = crop_transform(pose, self.fixed)
        points = (read_xyz(path) @ rotation.T + offset).astype(np.float32)
        self.points.visible = bool(len(points))
        if len(points):
            self.points.set_data(points, face_color="#b9c4cd", edge_width=0, size=2)
        endpoints = np.float32([offset, offset - [0, 0, height]])
        self.vertical.set_data(pos=endpoints)
        self.origins.set_data(endpoints, face_color="#ffd074", size=7, edge_width=0)
        groups = box_overlays(objects, rotation, offset, self.bounds, self.percent, self.mask)
        for visual, boxes in zip(self.boxes, groups):
            visual.visible = bool(boxes)
            if boxes:
                visual.set_data(pos=np.concatenate(boxes))
        self.statusBar().showMessage(
            f"框外 {len(groups[0])}（红）   框内 {len(groups[1])}（绿）   |   帧 {path.stem}"
            f"   雷达距路面 {height:.2f} m   |   空格 播放/暂停    ← → 逐帧    Esc 退出")

    def advance(self):
        if self.index + 1 == len(self.frames):
            self.timer.stop()
        else:
            self.index += 1
            self.draw_frame()

    def step(self, delta):
        self.timer.stop()
        self.index = max(0, min(len(self.frames) - 1, self.index + delta))
        self.draw_frame()

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            if self.index + 1 == len(self.frames):
                self.index = 0
                self.draw_frame()
            self.timer.start()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notify-ready", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--xy", type=float, default=XY_HALF)
    parser.add_argument("--x", type=float)
    parser.add_argument("--y", type=float)
    parser.add_argument("--z", type=float, default=Z_HALF)
    parser.add_argument("--z-min", type=float)
    parser.add_argument("--z-max", type=float)
    parser.add_argument("--mask-min", type=float)
    parser.add_argument("--mask-max", type=float)
    parser.add_argument("--IOU", type=float)
    parser.add_argument("--mask", type=float, default=0.)
    parser.add_argument("--center", choices=["ground", "fixed"], default="ground")
    args = parser.parse_args()
    try:
        bounds = crop_bounds(args.xy if args.x is None else args.x,
                             args.xy if args.y is None else args.y,
                             -args.z if args.z_min is None else args.z_min,
                             args.z if args.z_max is None else args.z_max)
        mask = height_range(args.mask_min, args.mask_max)
        if args.mask and args.mask_min is None and args.mask_max is None:
            mask = height_range(-args.mask, args.mask)
    except ValueError as exc:
        parser.error(str(exc))
    if args.IOU is not None and not 0 <= args.IOU <= 100:
        parser.error("--IOU must be in [0, 100]")
    if not np.isfinite(args.mask) or args.mask < 0:
        parser.error("--mask must be finite and nonnegative")
    run = args.scene.resolve()
    if not run.is_dir():
        for parent in Path(__file__).resolve().parents:
            if (parent / "dataset" / args.scene).is_dir():
                run = parent / "dataset" / args.scene
                break
    frames = run_frames(run)
    app = QApplication.instance() or QApplication(sys.argv)
    window = Player(run, frames, bounds, args.center == "fixed",
                    load_json(run / "calibration.json")["dataset_fps_hz"], args.IOU, mask)
    window.show()
    if args.notify_ready:
        print("READY", flush=True)
    app.exec()


if __name__ == "__main__":
    main()
