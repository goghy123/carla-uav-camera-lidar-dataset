"""Frame metadata shared by the raw-data and prediction players."""
import math

import numpy as np


def flight_status(pose):
    state = pose.get("motion_state", "hover" if pose.get("is_hovering") else "move")
    parts = [str(pose[key]) for key in ("run_key", "weather", "scene_id") if pose.get(key)]
    if pose.get("actual_phase") is not None:
        phase = pose["actual_phase"]
        if phase == "cruise" and pose.get("ground_speed_mps",1) <= 0.3 and pose.get("route_distance_m",1) < 1:
            phase = "start"
        parts.append(phase.upper())
        if all(key in pose for key in ("height_band_m", "active_height_change", "curvature_per_m",
                                        "ground_speed_mps", "event_sign")):
            from inspection_flight import inspection_states
            parts.extend(v.replace("_", " ").upper() for v in inspection_states(pose).values())
        elif pose.get("height_band_m") in (30, 60):
            low = pose["height_band_m"] == 30
            if pose.get("active_height_change"):
                parts.append("30->60 m" if low else "60->30 m")
            else:
                parts.append("LOW 30 m" if low else "HIGH 60 m")
        vertical = pose.get("world_vertical_mps", 0)
        if abs(vertical) > 0.2:
            parts.append("WORLD UP" if vertical > 0 else "WORLD DOWN")
        parts.extend(f"{pose[key]:.1f} {unit}" for key,unit in
                     (("ground_speed_mps","m/s"), ("altitude_above_road_m","m AGL ref")) if key in pose)
        if pose.get("observation_net_s") is not None:
            parts.append(f"hover {pose['observation_net_s']:.1f} s")
        return " | ".join(parts)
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
