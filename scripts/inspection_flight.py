"""CarlaAir road inspection. Distances follow the ordered saved road layer."""

import math
from collections import deque

import numpy as np


# Junctions checked against the packaged OpenDRIVE. This lookup is not a batch job list.
JUNCTIONS = {
    "Town01": (120.3, 94), "Town02": (378.3, 277), "Town03": (120.1, 742),
    "Town04": (135.2, 144), "Town05": (87.2, 2281), "Town06": (90.6, 749),
    "Town07": (240.1, 920), "Town10HD": (120.2, 516),
}
ACCEL, JERK, LATERAL = 1.5, 1.0, 1.5


def half_cosine(u):
    return (1 - math.cos(math.pi * u)) / 2


def height_offset(seconds, sign):
    if seconds <= 0 or seconds >= 20:
        return 0.0
    return sign * 0.5 * half_cosine(min(1.0, seconds / 4, (20 - seconds) / 4))


def inspection_states(pose):
    low = pose["height_band_m"] == 30
    height = "low_30m" if low else "high_60m"
    if pose["active_height_change"]:
        height = "climb_30_to_60m" if low else "descend_60_to_30m"
    path = "turn" if pose["curvature_per_m"] > 0.015 else "straight"
    if pose["ground_speed_mps"] <= 0.3:
        path = "stationary"
    offset = {-1: "offset_down", 0: "normal", 1: "offset_up"}[pose["event_sign"]]
    return dict(task_height_state=height, path_state=path, injection_state=offset)


def sample_counter(saved, total):
    if total is None:
        return f"saved={saved}"
    filled = 16*saved//total
    return f"saved={saved}/{total} [{'#'*filled}{'-'*(16-filled)}]"


def build_inspection_plan(route, cruise, observation=None):
    fps = route.fps
    stop, road_id = observation if observation is not None else JUNCTIONS[route.map_name]
    if fps not in (10, 20) or not 0 < stop < route.total_length:
        raise ValueError("Inspection flights require 10 or 20 Hz and the saved junction on this route")
    # Use 2 m chords to suppress sub-sample heading reversals at saved anchors.
    grid = np.unique(np.r_[np.arange(0, route.total_length, 1.0), stop, route.total_length])
    points = np.asarray(route.points)
    def sample(distance):
        return np.column_stack([np.interp(distance, route.cumulative_distances, axis)
                                for axis in points[:, :2].T])
    tangent = sample(grid + 1) - sample(grid - 1)
    heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    curvature = np.abs(np.gradient(heading, grid))
    # Reserve tangential and normal components within the Euclidean budget.
    speed = np.minimum(cruise, np.sqrt(0.9 / np.maximum(curvature, 1e-9)))
    stop_index = grid.searchsorted(stop)
    speed[[0, stop_index, -1]] = 0
    ds = np.diff(grid)
    for i in range(1, len(grid)):
        speed[i] = min(speed[i], math.sqrt(speed[i-1]**2 + 2 * ds[i-1]))
    for i in reversed(range(len(ds))):
        speed[i] = min(speed[i], math.sqrt(speed[i+1]**2 + 2 * ds[i]))
    distances = []
    holds = []
    stop_maneuver = np.zeros(len(grid), dtype=bool)
    for start, end in ((0, stop_index), (stop_index, len(grid)-1)):
        v = speed[start:end+1]
        segment = grid[start:end+1]
        # The same 1 m/s² envelopes used by the two speed-planning passes.
        stop_maneuver[start:end+1] |= (np.isclose(v*v, 2*(segment-segment[0]))
                                       | np.isclose(v*v, 2*(segment[-1]-segment)))
        t = np.r_[0, np.cumsum(2 * ds[start:end] / (v[:-1] + v[1:]))]
        ticks = np.arange(math.ceil(t[-1]*fps)+1) / fps
        idx = np.minimum(np.searchsorted(t, ticks, side="right")-1, len(v)-2)
        elapsed = np.minimum(ticks, t[-1])-t[idx]
        s = grid[start+idx] + elapsed * (v[idx] + 0.5 * elapsed * np.diff(v)[idx]/np.diff(t)[idx])
        s[-1] = grid[end]
        distances.extend(s if start == 0 else s[1:])
        if start == 0:
            holds = list(range(len(distances), len(distances)+round(11*fps)))
            distances.extend([stop] * len(holds))
    distance = np.array(distances)
    velocity = np.diff(distance, prepend=distance[0])*fps
    acceleration = np.diff(velocity, prepend=0)*fps
    moving = np.cumsum(velocity > 1e-7)/fps
    hold = np.zeros(len(distance), dtype=bool)
    hold[holds] = True
    nominal = np.full(len(distance), 30.)
    band = 30
    level_ticks = 0
    ramp_frames = math.ceil(math.pi * 30 / (2 * 1.5) * fps)
    transitions = []
    active = np.zeros(len(distance), dtype=bool)
    bands = np.full(len(distance), 30)
    i = 0
    while i < len(distance):
        nominal[i] = bands[i] = band
        enough_coverage = i+ramp_frames+round(30*fps) < len(distance)
        if level_ticks >= 30*fps and enough_coverage and not hold[i:i+ramp_frames+1].any():
            target = 90-band
            stop_i = i+ramp_frames
            nominal[i:stop_i+1] = band + (target-band)*(1-np.cos(np.linspace(0, math.pi, ramp_frames+1)))/2
            active[i:stop_i] = True
            bands[i:stop_i] = band
            bands[stop_i] = target
            transitions.append(dict(start_m=distance[i], end_m=distance[stop_i], target_m=target,
                                    reason="road coverage" if target == 60 else "vehicle detail"))
            i = stop_i+1
            band, level_ticks = target, 0
        else:
            level_ticks += int(velocity[i] > 1e-7)
            i += 1
    # Exclude departures and braking for scheduled stops, including the adjacent grid interval.
    in_transit = (np.interp(distance, grid, stop_maneuver) == 0) & (velocity > 0)
    offsets = np.zeros(len(distance))
    events = []
    event_sign = np.zeros(len(distance), dtype=int)
    starts = []
    for level in (30, 60):
        stable = in_transit & ~active & ~hold & (nominal == level)
        # Leave one second either side for the transition or speed controller to settle.
        pad = round(fps)
        stable = np.convolve(np.pad(stable.astype(int), pad), np.ones(2*pad+1, int), "valid") == 2*pad+1
        length = round(20*fps)+1
        if len(stable) < length:
            continue
        matches = np.flatnonzero(np.convolve(stable.astype(int), np.ones(length, int), 'valid') == length)
        if len(matches):
            # Prefer a gentler passage when several windows fit. No speed cutoff.
            starts.append(int(max(matches, key=lambda j: round(float(velocity[j:j+length].min()), 2))))
    # Directions describe the individual simulated lags, independent of height.
    directions = (1, -1) if route.map_name == "Town04" else (-1, 1)
    for start, sign in zip(sorted(starts), directions):
        events.append(dict(start_m=distance[start], sign=sign))
        offsets[start:start+length] = [height_offset(j/fps, sign) for j in range(length)]
        event_sign[start:start+length] = sign
    yaw = np.rad2deg(np.interp(distance, grid, heading))
    kappa = np.interp(distance, grid, curvature)
    rows = []
    for i, s in enumerate(distance):
        phase = ("observe" if hold[i] else "finished" if i == len(distance)-1 else
                 "brake" if acceleration[i] < -0.1 else "accelerate" if acceleration[i] > 0.1 else "cruise")
        rows.append(dict(frame_index=i, dataset_time_s=i/fps, route_distance_m=s,
                         motion_time_s=moving[i], cruise_time_s=0., speed_mps=velocity[i],
                         acceleration_mps2=acceleration[i], motion_state=phase, speed_stage=phase,
                         is_hovering=bool(hold[i]), hover_index=1 if hold[i] else None,
                         height_band_m=int(bands[i]), task_height_m=nominal[i], active_height_change=bool(active[i]),
                         injected_dz_m=offsets[i], event_sign=int(event_sign[i]), yaw_deg=yaw[i],
                         curvature_per_m=kappa[i]))
    cruise_time = 0.
    for row in rows:
        cruise_time += (row["motion_state"] == "cruise" and row["speed_mps"] > 0)/fps
        row["cruise_time_s"] = cruise_time
    road_z = np.interp(distance, route.cumulative_distances, points[:,2])
    reference_z = road_z + nominal + offsets
    manifest = dict(cruise_speed_mps=cruise, horizontal_accel_limit_mps2=ACCEL, jerk_limit_mps3=JERK,
                    lateral_accel_limit_mps2=LATERAL, task_height_rate_limit_mps=1.5,
                    observation=dict(distance_m=stop, junction_road_id=road_id, reason="junction traffic",
                                     radius_m=0.5, max_speed_mps=0.3, settle_s=1, net_hover_s=10, timeout_s=45),
                    transitions=transitions, height_events=events, height_levels_m=[30, 60],
                    height_dwell_motion_s=30, transition_seconds=ramp_frames/fps,
                    terminal_min_coverage_s=30, height_event_margin_s=1,
                    planned_peak_world_vertical_mps=float(np.max(np.abs(np.diff(reference_z)))*fps),
                    planned_peak_road_vertical_mps=float(np.max(np.abs(np.diff(road_z)))*fps),
                    correction_gain_xy_per_s_max=0.25, correction_speed_xy_mps_max=1.5)
    return rows, manifest


def bounded(vector, limit):
    norm = np.linalg.norm(vector)
    return vector * (limit/norm) if norm > limit else vector


class HorizontalCommand:
    """Average rate-limited XY velocities. Convex averaging preserves the speed bound.

    Adjacent boxcar accelerations differ by at most 2*A/N, including reversals.
    """
    def __init__(self, initial, dt):
        self.dt = dt
        self.velocity = np.array(initial, dtype=float)
        count = math.ceil(2*ACCEL/(JERK*dt))
        self.history = deque([self.velocity]*count, maxlen=count)
        self.preview_frames = (count-1)//2

    def step(self, desired):
        self.velocity = self.velocity + bounded(desired-self.velocity, ACCEL*self.dt)
        self.history.append(self.velocity)
        return np.mean(self.history, axis=0)


class Observation:
    def __init__(self):
        self.start = self.stable = self.previous = None
        self.net = 0.

    def update(self, time_s, error, speed, required):
        if self.start is None:
            self.start = time_s
        phase = "correct" if error > 0.5 else "brake"
        if error <= 0.5 and speed <= 0.3:
            if self.stable is None:
                self.stable = time_s
            phase = "settle"
            if time_s-self.stable >= 1-1e-7:
                self.net += max(0., time_s-max(self.previous, self.stable+1))
                phase = "hover"
        else:
            self.stable = None
        self.previous = time_s
        done = phase == "hover" and self.net >= required-1e-7
        timeout = not done and time_s-self.start >= 45-1e-7
        return phase, done, timeout
