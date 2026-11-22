"""Exercise player data loading without requiring a Qt/OpenGL display."""
import ast
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from playback_metadata import flight_status, raw_lidar_from_reference


def load_player(name):
    path = ROOT / "scripts" / (name + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    allowed = {"pathlib", "dataclasses", "argparse", "json", "math", "time",
               "concurrent.futures", "numpy", "PIL", "playback_metadata"}
    tree.body = [node for node in tree.body if
                 isinstance(node, (ast.FunctionDef, ast.Assign)) or
                 isinstance(node, ast.ClassDef) and node.name == "FrameData" or
                 isinstance(node, ast.ImportFrom) and node.module in allowed or
                 isinstance(node, ast.Import) and all(alias.name in allowed for alias in node.names)]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


class PlaybackTest(unittest.TestCase):
    def test_metadata_old_and_v3(self):
        self.assertEqual(flight_status({"is_hovering": True}), "flight=HOVER")
        text = flight_status(dict(motion_state="brake", speed_stage="accelerate", uav_effective_speed_mps=2.,
                                  attitude_disturbance=dict(roll_deg=1., pitch_deg=-2., yaw_deg=3., event_index=0)))
        self.assertIn("flight=BRAKE", text)
        self.assertIn("speed 2.0m/s", text)
        self.assertIn("ACTIVE R/P/Y=+1.00/-2.00/+3.00", text)

    def test_reference_inverse_keeps_full_tilt_and_heading(self):
        yaw, pitch = np.radians([70, 2])
        c, s = np.cos(yaw), np.sin(yaw)
        base = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        cp, sp = np.cos(pitch), np.sin(pitch)
        world = np.eye(4)
        world[:3, :3] = base @ [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]
        world[:3, 3] = [7, 8, 35]
        pose = dict(T_world_lidar=world.tolist(), base_yaw_deg=70, road_z_m=3)
        reference = np.array([4, 2, 1, 1])
        expected = np.r_[base @ [4, -2, 1] + [7, 8, 3], 1]
        np.testing.assert_allclose(world @ raw_lidar_from_reference(pose) @ reference, expected, atol=1e-9)
        expected[2] += 12  # Fixed offset 20 m gives an origin at 35 - 20 = 15 m.
        np.testing.assert_allclose(world @ raw_lidar_from_reference(pose, 20) @ reference, expected, atol=1e-9)
        with self.assertRaises(ValueError):
            raw_lidar_from_reference(dict(pose, T_world_lidar=[[0]]))

    def test_both_players_load_nested_run_and_prediction_without_exported_inverse(self):
        raw = load_player("play_uavdataset")
        pred = load_player("play_uav_test_results")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "copied" / "run_0001"
            for directory in ("rgb", "lidar", "pose", "labels"):
                (run / directory).mkdir(parents=True)
            Image.new("RGB", (8, 8), (30, 60, 90)).save(run / "rgb/000000.png")
            np.array([[0, 0, -30, .5]], dtype=np.float32).tofile(run / "lidar/000000.bin")
            world = np.eye(4)
            world[2, 3] = 30
            pose = dict(run_key="Town05_Opt_clear/run_0001", scene_id="scene_0000", weather="clear",
                        T_world_lidar=world.tolist(), base_yaw_deg=0, road_z_m=0,
                        uav={"location": {"z": 30}}, lidar={"location": {"z": 30}}, altitude_above_road_m=30,
                        motion_state="recover", uav_effective_speed_mps=2.)
            (run / "pose/000000.json").write_text(json.dumps(pose))
            (run / "labels/000000.json").write_text('{"objects": []}')
            (run / "metadata.json").write_text(json.dumps({"run_key": pose["run_key"]}))
            output = root / "predictions"
            output.mkdir()
            corners = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (0, 2)]
            (output / "000000.json").write_text(json.dumps({"detections": [dict(
                **{"class": "car"}, score=.9, corners_3d_reference=corners)]}))
            (output / "manifest.json").write_text(json.dumps({"samples": [
                dict(scene_name=pose["run_key"], frame_index=0, prediction_file="000000.json"),
                dict(scene_name="Town05_Opt_night/run_0001", frame_index=0, prediction_file="night.json"),
            ]}))
            k = np.array([[4, 0, 4], [0, 4, 4], [0, 0, 1.]])
            transform = np.diag([1., -1., -1., 1.])
            lut = np.ones((256, 4), dtype=np.float32)
            frames = raw.find_frames(run)
            data = raw.load_frame_data(frames[0], 0, 80, lut, k, transform, ["car"], 3, 120)
            self.assertEqual(data.visible_count, 1)
            self.assertIn("flight=RECOVER", data.flight_status)
            args = types.SimpleNamespace(range=80, max_points=0, classes=["car"], min_lidar_points=3,
                                         max_object_distance=120, mode="both", score_threshold=.1)
            frames = pred.resolve_test_frames(run, output)
            self.assertEqual(len(frames), 1)
            data = pred.load_frame_data(frames[0], args, lut, k, transform, None)
            self.assertEqual(data.pred["stats"]["kept"], 1)
            self.assertEqual(data.reference_height_m, 30.)
            self.assertIn(pose["run_key"], data.flight_status)


if __name__ == "__main__":
    unittest.main()
