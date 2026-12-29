"""Shared collection CLI; importing --help does not require CARLA."""
import argparse
import math
import re
from pathlib import Path


WEATHERS = ("clear", "overcast", "night", "dawn", "rain")


def parse_args(argv=None, batch=False):
    parser = argparse.ArgumentParser(description="Record synchronized UAV dataset")
    parser.add_argument("--output-root", help="Absolute path or path relative to project root")
    parser.add_argument("--run-id", default="run_0001", help="Route version, e.g. run_0002")
    parser.add_argument("--weather", choices=(*WEATHERS, "all") if batch else WEATHERS,
                        default="all" if batch else None)
    parser.add_argument("--route-file", help="Route YAML, absolute or relative to configs/")
    if not batch:
        parser.add_argument("--route-digest", help=argparse.SUPPRESS)
        parser.add_argument("--staging-dir", type=Path, help=argparse.SUPPRESS)
        parser.add_argument("--packaged-client", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cruise-speed-mps", type=float, help="Override straight-line ground speed")
    parser.add_argument("--num-frames", type=int, help="Positive sample count, or -1 for full route")
    parser.add_argument("--plan-only", action="store_true", help="Save plans without connecting to CARLA")
    args = parser.parse_args(argv)
    # Keep previously published single and batch recording commands usable.
    if args.route_file:
        path = Path(args.route_file)
        if path.parent.name == "routes" and path.name.endswith("_Opt.yaml"):
            configs = Path(__file__).resolve().parents[1] / "configs"
            moved = path.parent / path.stem.removesuffix("_Opt") / "001.yaml"
            if not (configs / path).exists() and (configs / moved).is_file():
                args.route_file = moved.as_posix()
    cruise = args.cruise_speed_mps
    if cruise is not None and (not math.isfinite(cruise) or cruise <= 0):
        parser.error("--cruise-speed-mps needs a positive finite speed")
    if not re.fullmatch(r"run_[0-9]{4,}", args.run_id):
        parser.error("--run-id must be run_ followed by at least four digits")
    if args.num_frames is not None and args.num_frames != -1 and args.num_frames <= 0:
        parser.error("--num-frames must be -1 or positive")
    return args


def run_directory(output_root, map_name, weather, run_id):
    if Path(map_name).name != map_name or map_name in ("", ".", ".."):
        raise ValueError("route.map must be a safe directory name")
    return Path(output_root) / (map_name + "_" + weather) / run_id
