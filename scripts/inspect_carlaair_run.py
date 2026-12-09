"""Read-only acceptance and replay bookmarks for one CarlaAir recording."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np
from ruamel.yaml import YAML


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values, frames=None):
    if not len(values):
        return None
    a = np.asarray(values, dtype=float)
    result = dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()))
    if frames is not None:
        result["max_frame"] = int(frames[np.argmax(a)])
    return result


def angle_deg(first, second):
    trace = np.sum(first*second, axis=(-2, -1))
    return np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1)))


def lidar_rotation(q, mount):
    w, x, y, z = q/np.linalg.norm(q)
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                  [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                  [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    basis = np.diag([1, 1, -1])
    return basis @ r @ basis @ mount


def attitude_check(poses, metadata, fps):
    if not all("airsim_orientation_wxyz" in p for p in poses):
        return None
    mount = np.array(metadata["T_body_lidar"])[:3,:3]
    a = np.array([lidar_rotation(np.array(p["airsim_orientation_wxyz"]), mount) for p in poses])
    b = np.array([p["T_world_lidar"] for p in poses])[:, :3, :3]
    # Stored CARLA transforms have float32 rounding. Project back onto SO(3) before acos.
    left, _, right = np.linalg.svd(b)
    b = left @ right
    ids = np.arange(len(a))
    delta = angle_deg(a, b)
    result = dict(paired_rotation_deg=stats(delta, ids), resolution_s=1/fps)
    # Fit and validate on disjoint maneuvers. Exclude stationary periods that cannot identify latency.
    moving = np.r_[0., angle_deg(b[1:], b[:-1])]*fps > 3
    center = len(a)//2
    train = ids[(ids >= 4) & (ids < center-3) & moving]
    test = ids[(ids >= center+3) & (ids < len(a)-3) & moving]
    if min(len(train), len(test)) >= 10:
        def score(index):
            return {lag: float(np.median(angle_deg(a[index+lag], b[index]))) for lag in range(-3,4)}
        fit, validation = score(train), score(test)
        best = min(fit, key=fit.get)
        result.update(train_count=len(train), held_out_count=len(test), train_median_by_lag=fit,
                      held_out_median_by_lag=validation, fitted_airsim_index_minus_carla=best,
                      offset_s=best/fps, held_out_best_lag=min(validation, key=validation.get),
                      held_out_deg=stats(angle_deg(a[test+best], b[test]), test))
    result["direction_checks"] = {}
    for key, mask in (
        ("stationary", [p["airsim_speed_mps"] < 0.3 for p in poses]),
        ("yaw_motion", moving),
        *((f"{axis}_{sign:+}", [sign*p["uav"]["rotation"][axis] > 1 for p in poses])
          for axis in ("pitch", "roll") for sign in (-1, 1))):
        selected = ids[mask]
        result["direction_checks"][key] = dict(frames=len(selected), angle_deg=stats(delta[selected], selected))
    return result


def summarize(scene, opendrive=None):
    m = read(scene/"metadata.json")
    fps = m["dataset_fps_hz"]
    n = int(m["actual_num_frames"])
    expected = {f"{i:06d}" for i in range(n)}
    faults = Counter()
    if m["configured_num_frames"] > 0 and n != m["configured_num_frames"]:
        faults["unexpected_length"] = 1
    for name, ext in (("pose","json"), ("labels","json"), ("rgb","png"), ("instance","png"), ("lidar","bin")):
        present = {p.stem for p in (scene/name).glob("*."+ext)}
        faults[name+"_missing"] = len(expected-present)
        faults[name+"_extra"] = len(present-expected)
    if any(faults.values()) or not n:
        return dict(integrity=faults, samples=n, data_valid=False)
    route = YAML(typ="safe").load(scene/"route.yaml")["route"]
    points = np.array([[v[k] for k in "xyz"] for v in route["planned_path"]])
    seg = np.diff(points[:,:2], axis=0)
    along = np.r_[0,np.cumsum(np.linalg.norm(seg,axis=1))]
    if opendrive is not None:
        import carla
        if opendrive.stem.removesuffix("_Opt") != m["route_map"].removesuffix("_Opt"):
            raise ValueError("OpenDRIVE map does not match the run")
        road_map = carla.Map(opendrive.stem, opendrive.read_text(encoding="utf-8"))
    poses, objects_per_frame, cross_track, road_types = [], [], [], []
    totals = Counter()
    previous_native = {}
    native_available = True
    for i in range(n):
        stem = f"{i:06d}"
        p = read(scene/"pose"/(stem+".json"))
        label = read(scene/"labels"/(stem+".json"))
        objs = label["objects"]
        faults["sample_or_label_mismatch"] += int(p["sample_index"] != i or label["sample_index"] != i
            or label["carla_frame"] != p["carla_frame"] or label["timestamp"] != p["carla_timestamp"]
            or len(objs) != label["num_objects"] or len(objs) != p["annotation_objects"])
        faults["lidar_size"] += int((scene/"lidar"/(stem+".bin")).stat().st_size != p["lidar_points"]*16)
        for name in ("rgb", "instance"):
            image = cv2.imread(str(scene/name/(stem+".png")), cv2.IMREAD_UNCHANGED)
            faults["image_decode"] += int(image is None or list(image.shape[1::-1]) != label["image_size"])
        if "sensor_samples" in p:
            samples = p["sensor_samples"]
            faults["native_modality"] += int(set(samples) != {"rgb","instance","lidar"})
            for key, source in samples.items():
                faults["native_frame"] += int(source["frame"] != p["carla_frame"])
                faults["native_timestamp"] += int(abs(source["timestamp_s"]-p["snapshot_timestamp_s"]) > 1e-5)
                faults["native_non_increasing"] += int(source["timestamp_s"] <= previous_native.get(key,-math.inf))
                previous_native[key] = source["timestamp_s"]
        else:
            native_available = False
        s = p["route_distance_m"]
        lo = max(0, along.searchsorted(s-15)-1)
        hi = min(len(seg), along.searchsorted(s+15)+1)
        local = seg[lo:hi]
        xy = np.array([p["uav"]["location"][k] for k in "xy"])
        error = xy-points[lo:hi,:2]
        u = np.clip((error*local).sum(1)/np.maximum((local*local).sum(1),1e-12), 0, 1)
        cross_track.append(np.linalg.norm(error-u[:,None]*local,axis=1).min())
        kind = p.get("reference_road_type","unknown")
        if opendrive is not None:
            ref = [np.interp(s,along,axis) for axis in points.T]
            wp = road_map.get_waypoint(carla.Location(*ref), project_to_road=False)
            if wp and abs(wp.transform.location.z-ref[2]) < 0.6:
                kind = "junction" if wp.is_junction else "driving lane"
        road_types.append(kind)
        totals.update(label["annotation_stats"])
        poses.append(p)
        objects_per_frame.append(objs)
    carla_frames = np.array([p["carla_frame"] for p in poses], dtype=np.int64)
    gaps = np.diff(carla_frames)
    faults.update(carla_missing=int(np.maximum(0,gaps-1).sum()), carla_duplicate=int(sum(gaps==0)),
                  carla_backwards=int(sum(gaps<0)))
    ts = np.array([p["carla_timestamp"] for p in poses])
    ns = np.array([p["airsim_timestamp_ns"] for p in poses], dtype=np.int64)
    faults["airsim_non_increasing"] = int(sum(np.diff(ns)<=0))
    faults["carla_time_step"] = int(sum(abs(np.diff(ts)-1/fps)>1e-5))
    elapsed = ts-ts[0]
    mapped_error = (ns-ns[0])*1e-9-elapsed
    origin = m.get("clock_origin", {})
    clock_warnings = {}
    if "mapped_tolerance_ns" in origin or "sample_period_ns" in origin:
        snapshot_s = np.array([p["snapshot_timestamp_s"] for p in poses])
        mapped_ns = (ns-origin["airsim_ns"]) - np.rint((snapshot_s-origin["carla_s"])*1e9).astype(np.int64)
        mapped_error = mapped_ns*1e-9
        faults["clock_origin"] = int(origin["airsim_ns"] != ns[0] or origin["carla_s"] != snapshot_s[0])
        if "sample_period_ns" in origin:
            period_ns = round(1e9/fps)
            faults["clock_period"] = int(origin["sample_period_ns"] != period_ns)
            raw_ns = ns - origin["first_target_ns"] - np.arange(n, dtype=np.int64)*period_ns
            faults["clock_target_field"] = sum(round(p["airsim_clock_error_s"]*1e9) != int(raw)
                                               for p,raw in zip(poses,raw_ns))
            faults["first_clock_target"] = int(abs(raw_ns[0]) > origin["mapped_warning_ns"])
            faults["clock_target_slot"] = int(sum(2*abs(raw_ns) >= period_ns))
            faults["paired_clock_slot"] = int(sum(2*abs(mapped_ns) >= period_ns))
            warned = np.flatnonzero(abs(mapped_ns) > origin["mapped_warning_ns"])
            clock_warnings = dict(mapped_warning_ms=origin["mapped_warning_ns"]/1e6,
                                  mapped_warning_count=len(warned), mapped_warning_samples=warned.tolist())
            if m.get("flight_clock") == "airsim_frozen_before_sensor_tick":
                faults["physics_advanced_during_sensor_tick"] = sum(
                    p.get("airsim_before_sensor_tick_ns") != p["airsim_timestamp_ns"] for p in poses)
                faults["clock_quality_over_12ms"] = int(np.count_nonzero(
                    (abs(raw_ns) > 12_000_000) | (abs(mapped_ns) > 12_000_000)))
        else:
            faults["paired_clock_tolerance"] = int(sum(abs(mapped_ns) > origin["mapped_tolerance_ns"]))
        faults["paired_clock_field"] = sum(p.get("airsim_mapped_clock_error_s") is None
                                           or round(p["airsim_mapped_clock_error_s"]*1e9) != int(error)
                                           for p,error in zip(poses,mapped_ns))
    sync = dict(first_carla_s=ts[0],first_airsim_ns=int(ns[0]),clock_unit_s_per_ns=1e-9,
                endpoint_drift_ms=mapped_error[-1]*1000,
                anchored_residual_ms=stats(abs(mapped_error)*1000, np.arange(n)),
                step_target_residual_ms=stats([abs(p["airsim_clock_error_s"])*1000 for p in poses], np.arange(n)),
                drift_ppm=float(np.polyfit(elapsed,mapped_error,1)[0]*1e6) if n>1 else None, **clock_warnings)
    ids = np.arange(n)
    if all("carla_airsim_position_delta_m" in p for p in poses):
        sync["body_position_delta_m"] = stats([p["carla_airsim_position_delta_m"] for p in poses], ids)
    actual = np.array([[p["uav"]["location"][k] for k in "xyz"] for p in poses])
    xy_step = np.r_[0,np.linalg.norm(np.diff(actual[:,:2],axis=0),axis=1)]
    ds = np.diff([p["route_distance_m"] for p in poses],prepend=poses[0]["route_distance_m"])
    dt = np.diff(elapsed,prepend=0)
    ground = [p.get("ground_speed_mps",xy_step[i]*fps) for i,p in enumerate(poses)]
    tilt = [math.degrees(math.acos(np.clip(math.cos(math.radians(p["uav"]["rotation"]["pitch"]))*
               math.cos(math.radians(p["uav"]["rotation"]["roll"])), -1,1))) for p in poses]
    z_error = [abs(p["uav"]["location"]["z"]-p["uav_reference"]["location"]["z"]) for p in poses]
    metrics = {"ground_speed_mps":ground, "tilt_deg":tilt, "abs_tracking_z_m":z_error,
               "horizontal_route_error_m":cross_track, "abs_clock_residual_ms":abs(mapped_error)*1000}
    if all("world_vertical_mps" in p for p in poses):
        metrics["abs_world_vertical_mps"] = [abs(p["world_vertical_mps"]) for p in poses]
        metrics["abs_road_relative_vertical_mps"] = [abs(p["relative_vertical_mps"]) for p in poses]
    groups = defaultdict(list)
    for i,p in enumerate(poses):
        groups["all"].append(i)
        if "curvature_per_m" in p:
            groups["curve" if p["curvature_per_m"]>0.015 else "straight"].append(i)
            if p["active_height_change"]:
                groups["height_change"].append(i)
            elif p["planned_phase"] == "cruise" and p["curvature_per_m"] <= 0.015:
                groups["straight_level_cruise"].append(i)
            if p["planned_phase"] == "cruise" and p["curvature_per_m"] <= 0.015:
                groups["straight_cruise"].append(i)
            if p["event_sign"]:
                groups["injected_offset"].append(i)
            groups["coverage/%s/%s" % ("transition" if p["active_height_change"] else p["height_band_m"],
                                        road_types[i])].append(i)
        groups["actual/"+p.get("actual_phase",p["motion_state"])].append(i)
        if abs(p.get("reference_road_grade") or 0) > 0.005:
            groups["slope"].append(i)
    segments = {}
    for group,index in groups.items():
        index = np.array(index)
        vehicles = [(i,o) for i in index for o in objects_per_frame[i] if o["class"] in ("car","van","truck","bus")]
        unique = {(o["source"],o.get("actor_id",o.get("environment_object_id"))) for _,o in vehicles}
        pixels = [(i,o["num_rgb_visible_pixels"]) for i,o in vehicles if o.get("num_rgb_visible_pixels") is not None]
        filters = Counter()
        for i in index:
            filters.update(poses[i]["annotation_stats"])
        km = ds[index].sum()/1000
        segments[group] = dict(frames=len(index), first_frame=int(index[0]), last_frame=int(index[-1]),
            elapsed_s=dt[index].sum(), route_m=km*1000, actual_xy_m=xy_step[index].sum(),
            **{k:stats(np.asarray(v)[index], index) for k,v in metrics.items()},
            vehicles=len(unique), retained_vehicle_frames=len(vehicles),
            independent_vehicles_per_route_km=len(unique)/km if km>1e-6 else None,
            vehicle_frames_per_route_km=len(vehicles)/km if km>1e-6 else None,
            lidar_points=stats([o["num_lidar_points"] for _,o in vehicles],[i for i,_ in vehicles]),
            visible_pixels=stats([v for _,v in pixels],[i for i,_ in pixels]),
            frames_with_retained_vehicle_fraction=len({i for i,_ in vehicles})/len(index),
            candidate_target_frames=filters["candidate_actors"]+filters["candidate_environment_objects"],
            rejected_lidar=filters["filtered_insufficient_lidar_points"],
            rejected_pixels=filters["filtered_insufficient_rgb_visible_pixels"])
    accepted = (m["recording_complete"] and native_available and not any(faults.values()))
    report = dict(run=m["run_key"], samples=n, fps=fps, integrity=faults, native_fields_available=native_available,
                  data_valid=bool(accepted), last_frame=int(carla_frames[-1]), weather=m["weather"],
                  endpoint_settled=m.get("endpoint_settled"), landing=m.get("landing_status","unknown"),
                  observation_results=m.get("observation_results"), segments=segments, filter_counts=totals,
                  sync=sync, attitude=attitude_check(poses,m,fps))
    if "inspection" in m:
        plan = read(scene/"motion_plan.json")
        faults["plan_mismatch"] = sum(abs(p["injected_dz_m"]-plan["frames"][p["plan_frame"]]["injected_dz_m"])>1e-8
                                      or abs(p["injected_dz_m"])>0.5000001 for p in poses)
        commands = np.array([p["command_velocity_ned_mps"] for p in poses])
        accel = np.diff(commands[:,:2],axis=0)*fps
        jerk = np.diff(accel,axis=0)*fps
        report["command"] = dict(horizontal_accel_mps2=stats(np.linalg.norm(accel,axis=1),ids[1:]),
                                 horizontal_jerk_mps3=stats(np.linalg.norm(jerk,axis=1),ids[2:]),
                                 absolute_vertical_mps=stats(abs(commands[:,2]),ids))
        report["truth_probes"] = {k:stats([p["simpleflight_truth_probe"][k] for p in poses if "simpleflight_truth_probe" in p])
                                  for k in ("rotation_delta_deg","position_delta_m","velocity_delta_mps")}
        report["bookmarks"] = {key:int(np.argmax([abs(p[field]) for p in poses])) for key,field in
                               (("sharpest_turn", "curvature_per_m"), ("max_vertical_speed","world_vertical_mps"))}
        for group in ("actual/brake","actual/hover","height_change","injected_offset"):
            report["bookmarks"][group] = segments.get(group,{}).get("first_frame")
        report["height_event_starts"] = m["inspection"]["height_events"]
        report["data_valid"] = bool(accepted and not faults["plan_mismatch"])
        report["full_route_flight_passed"] = bool(report["data_valid"] and m["configured_num_frames"] == -1
            and m.get("endpoint_settled") and m.get("reference_route_finished")
            and all(not obs["timeout"] for obs in m.get("observation_results",[])))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--opendrive", type=Path, help="Release OpenDRIVE for reference road-type breakdown")
    args = parser.parse_args()
    report = summarize(args.scene,args.opendrive)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["data_valid"] else 1)
