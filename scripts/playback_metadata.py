"""Frame metadata shared by the raw-data and prediction players."""
import math

import numpy as np


def flight_status(pose):
    state = pose.get("motion_state", "hover" if pose.get("is_hovering") else "move")
    parts = [str(pose[key]) for key in ("run_key", "weather", "scene_id") if pose.get(key)]
    parts.append("flight=" + state.upper())
    if pose.get("speed_stage"):
        parts.append("stage=" + pose["speed_stage"])
    for key, label, unit in (("uav_effective_speed_mps", "speed", "m/s"),
                             ("altitude_above_road_m", "altitude", "m")):
        if pose.get(key) is not None:
            parts.append(f"{label} {float(pose[key]):.1f}{unit}")
    attitude = pose.get("attitude_disturbance")
    if attitude is not None:
        angles = "/".join(f"{float(attitude.get(axis + '_deg', 0)):+.2f}" for axis in ("roll", "pitch", "yaw"))
        active = "ACTIVE" if attitude.get("event_index") is not None else "IDLE"
        parts.append(f"disturbance={active} R/P/Y={angles}deg")
    return " | ".join(parts)


def raw_lidar_from_reference(pose, reference_offset_m=None):
    """Map BEVFusion's horizontal reference into the recorded LiDAR frame."""
    world_from_lidar = np.asarray(pose["T_world_lidar"], dtype=np.float64)
    if world_from_lidar.shape != (4, 4) or not np.isfinite(world_from_lidar).all():
        raise ValueError("Invalid T_world_lidar")
    yaw = math.radians(float(pose["base_yaw_deg"]))
    c, s = math.cos(yaw), math.sin(yaw)
    world_from_reference = np.eye(4)
    # Reference is right handed; CARLA world and raw LiDAR are left handed.
    world_from_reference[:3, :3] = [[c, s, 0], [s, -c, 0], [0, 0, 1]]
    origin_z = (
        float(pose["road_z_m"])
        if reference_offset_m is None
        else world_from_lidar[2, 3] - float(reference_offset_m)
    )
    world_from_reference[:3, 3] = [*world_from_lidar[:2, 3], origin_z]
    if not np.isfinite(world_from_reference).all():
        raise ValueError("Invalid v3 road reference")
    return np.linalg.solve(world_from_lidar, world_from_reference)
