"""Frame metadata shared by the raw-data and prediction players."""
import math

import numpy as np


_FLIGHT_NAMES = {
    "clear": "晴天", "overcast": "阴天", "night": "夜间", "dawn": "清晨", "rain": "雨天",
    "start": "起步", "accelerate": "加速", "cruise": "巡航", "brake": "制动",
    "correct": "位置修正", "settle": "趋稳", "hover": "悬停", "observe": "观察",
    "finished": "结束", "move": "移动", "recover": "恢复巡航", "turn": "转弯", "straight": "直线",
    "stationary": "静止", "low_30m": "低空 30 m", "high_60m": "高空 60 m",
    "climb_30_to_60m": "30 → 60 m", "descend_60_to_30m": "60 → 30 m",
    "offset_down": "向下偏移", "offset_up": "向上偏移", "normal": "无偏移",
    "low": "低速", "high": "高速", "decelerate": "减速",
}


def flight_status(pose, chinese=False):
    state = pose.get("motion_state", "hover" if pose.get("is_hovering") else "move")
    parts = []
    for key in ("run_key", "weather", "scene_id"):
        if pose.get(key):
            value = str(pose[key])
            parts.append(_FLIGHT_NAMES.get(value, value) if chinese and key == "weather" else value)
    if pose.get("actual_phase") is not None:
        phase = pose["actual_phase"]
        if phase == "cruise" and pose.get("ground_speed_mps",1) <= 0.3 and pose.get("route_distance_m",1) < 1:
            phase = "start"
        parts.append(_FLIGHT_NAMES.get(phase, phase) if chinese else phase.upper())
        if all(key in pose for key in ("height_band_m", "active_height_change", "curvature_per_m",
                                        "ground_speed_mps", "event_sign")):
            from inspection_flight import inspection_states
            parts.extend((_FLIGHT_NAMES.get(v, v) if chinese else v.replace("_", " ").upper()) for v in inspection_states(pose).values())
        elif pose.get("height_band_m") in (30, 60):
            low = pose["height_band_m"] == 30
            if pose.get("active_height_change"):
                parts.append("30->60 m" if low else "60->30 m")
            else:
                parts.append(("低空 30 m" if low else "高空 60 m") if chinese else ("LOW 30 m" if low else "HIGH 60 m"))
        vertical = pose.get("world_vertical_mps", 0)
        if abs(vertical) > 0.2:
            parts.append(("上升" if vertical > 0 else "下降") if chinese else ("WORLD UP" if vertical > 0 else "WORLD DOWN"))
        if "ground_speed_mps" in pose:
            prefix = "地速 " if chinese else ""
            parts.append(f"{prefix}{pose['ground_speed_mps']:.1f} m/s")
        if "altitude_above_road_m" in pose:
            height = pose["altitude_above_road_m"]
            parts.append(f"路面相对高度 {height:.1f} m" if chinese else f"{height:.1f} m AGL ref")
        if pose.get("observation_net_s") is not None:
            parts.append(("净悬停 " if chinese else "hover ") + f"{pose['observation_net_s']:.1f} s")
        return " | ".join(parts)
    parts.append(_FLIGHT_NAMES.get(state, state) if chinese else "flight=" + state.upper())
    if pose.get("speed_stage"):
        stage = pose["speed_stage"]
        parts.append(_FLIGHT_NAMES.get(stage, stage) if chinese else "stage=" + stage)
    for key, label, unit in (("uav_effective_speed_mps", "speed", "m/s"),
                             ("altitude_above_road_m", "altitude", "m")):
        if pose.get(key) is not None:
            if chinese:
                label = "速度" if key == "uav_effective_speed_mps" else "路面相对高度"
            parts.append(f"{label} {float(pose[key]):.1f}{unit}")
    attitude = pose.get("attitude_disturbance")
    if attitude is not None:
        angles = "/".join(f"{float(attitude.get(axis + '_deg', 0)):+.2f}" for axis in ("roll", "pitch", "yaw"))
        active = "ACTIVE" if attitude.get("event_index") is not None else "IDLE"
        parts.append(f"姿态扰动{'启用' if active == 'ACTIVE' else '空闲'} 横滚/俯仰/航向 {angles}°"
                     if chinese else f"disturbance={active} R/P/Y={angles}deg")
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
