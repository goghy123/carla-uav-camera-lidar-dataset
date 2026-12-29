"""Fly the saved CARLA route using the AirSim multirotor controller."""

import math
import time
from concurrent.futures import ThreadPoolExecutor

import carla
import numpy as np


def xyz(vector):
    return np.array([vector.x, vector.y, vector.z], dtype=float)


def ned_xyz(vector):
    return np.array([vector.x_val, vector.y_val, vector.z_val], dtype=float)


class ClockStartNotReady(RuntimeError):
    """A paused startup step in the right frame slot, before the first saved pair."""


class CarlaAirFlight:
    START_POSITION_TOLERANCE_M = 0.65
    START_SPEED_TOLERANCE_MPS = 0.5
    CLOCK_WARNING_NS = 12_000_000

    def __init__(self, world, config, fps):
        import airsim

        self.airsim = airsim
        self.world = world
        self.vehicle_name = config["vehicle_name"]
        self.rpc_options = dict(ip=config["airsim_host"], port=int(config["airsim_port"]), timeout_value=10)
        self.client = airsim.MultirotorClient(**self.rpc_options)
        if not self.client.ping() or self.client.listVehicles() != [self.vehicle_name]:
            raise RuntimeError(f"Expected one AirSim vehicle named {self.vehicle_name}")
        drones = [
            actor for actor in world.get_actors()
            if "drone" in actor.type_id.lower() or "airsim" in actor.type_id.lower()
        ]
        if len(drones) != 1:
            raise RuntimeError(f"Expected one CarlaAir drone Actor, found {len(drones)}")
        self.actor = drones[0]
        self.dt = 1.0 / fps
        self.transit_height = float(config["transit_height_above_start_m"])
        self.transit_speed = float(config["transit_speed_mps"])
        self.gain = float(config["position_gain_per_s"])
        self.max_speed = float(config["max_speed_mps"])
        self.cruise = config.get("cruise_speed_mps")
        if not all(math.isfinite(v) and v > 0 for v in (
            self.transit_height, self.transit_speed, self.gain, self.max_speed
        )):
            raise ValueError("CarlaAir flight settings must be positive and finite")
        self.ned_sign = np.array([1.0, 1.0, -1.0])
        self.has_control = False
        self.last_tick_time = time.monotonic()
        self.step_worker = None
        self.step_client = None
        self.check_stop = None

    def state(self):
        return self.client.getMultirotorState(vehicle_name=self.vehicle_name)

    def wait_for_ground(self):
        # After load_world the new drone can still be falling onto its spawn surface.
        # Advance the synchronous world without taking control or commanding a landing.
        stable_ticks = 0
        limit = math.ceil(5.0 / self.dt)
        for tick in range(limit + 1):
            state = self.state()
            speed = state.kinematics_estimated.linear_velocity.get_length()
            landed = state.landed_state == self.airsim.LandedState.Landed
            if landed and speed <= 0.05:
                stable_ticks += 1
                if stable_ticks > math.ceil(0.2 / self.dt):
                    return state
            else:
                stable_ticks = 0
            if tick < limit:
                self.transit_tick()
        raise RuntimeError(
            f"等待无人机落稳超时（5 个仿真秒，落地状态={state.landed_state}，速度={speed:.2f} m/s），"
            "未接管飞控，请检查地图出生点。"
        )

    def takeoff_to_hover(self, reference):
        state = self.wait_for_ground()
        spawn = xyz(self.actor.get_location())
        self.ned_offset = ned_xyz(state.kinematics_estimated.position) - spawn * self.ned_sign
        self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
        self.has_control = True
        if not self.client.armDisarm(True, vehicle_name=self.vehicle_name):
            raise RuntimeError("AirSim failed to arm the drone")
        self.client.takeoffAsync(timeout_sec=20, vehicle_name=self.vehicle_name)
        self.wait_until(
            lambda state: state.kinematics_estimated.position.z_val < -spawn[2] + self.ned_offset[2] - 1.0,
            20, "takeoff",
        )

        target = xyz(reference.location)
        transit_z = max(spawn[2], target[2]) + self.transit_height
        self.fly_to(np.array([spawn[0], spawn[1], transit_z]), reference.rotation.yaw)
        self.client.hoverAsync(vehicle_name=self.vehicle_name)
        self.transit_tick()
        actual = xyz(self.actor.get_location())
        estimated = ned_xyz(self.state().kinematics_estimated.position)
        if (actual[2] <= spawn[2] + 1.0 or
                np.linalg.norm(estimated - (actual * self.ned_sign + self.ned_offset)) > self.START_POSITION_TOLERANCE_M):
            raise RuntimeError("CARLA and SimpleFlight disagree after takeoff. Check the map's spawn settings.")
        print(f"UAV holding above spawn at world z={transit_z:.1f} m before traffic generation.")
        return transit_z

    def approach_route_start(self, reference, transit_z):
        target = xyz(reference.location)
        yaw = reference.rotation.yaw
        self.fly_to(np.array([target[0], target[1], transit_z]), yaw)
        self.fly_to(target, yaw)
        self.previous_reference = target
        print(f"CarlaAir drone Actor {self.actor.id}; NED offset {self.ned_offset.tolist()}")

    def fly_to(self, position, yaw):
        goal = position * self.ned_sign + self.ned_offset
        distance = np.linalg.norm(xyz(self.actor.get_location()) - position)
        timeout = 2 * distance / self.transit_speed + 15
        print(f"CarlaAir approach waypoint {position.tolist()}")
        for _ in range(math.ceil(timeout / self.dt)):
            state = self.state().kinematics_estimated
            error = goal - ned_xyz(state.position)
            distance = np.linalg.norm(error)
            if (distance < self.START_POSITION_TOLERANCE_M
                    and np.linalg.norm(ned_xyz(state.linear_velocity)) < self.START_SPEED_TOLERANCE_MPS):
                return
            self.command_velocity(self.gain * error, yaw, self.transit_speed)
            self.transit_tick()
        raise TimeoutError(f"CarlaAir approach waypoint error remained {distance:.2f} m")

    def wait_until(self, reached, timeout, description):
        for _ in range(math.ceil(timeout / self.dt)):
            self.transit_tick()
            state = self.state()
            if reached(state):
                return
        raise TimeoutError(f"AirSim did not complete {description} in {timeout:.1f} simulation seconds")

    def transit_tick(self):
        if self.check_stop:
            self.check_stop()
        delay = self.last_tick_time + self.dt - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.last_tick_time = time.monotonic()
        return self.world.tick()

    def begin_capture(self, reference):
        # Sensor setup can take place after the approach, so settle again before opening the stream.
        target = xyz(reference.location)
        self.fly_to(target, reference.rotation.yaw)
        self.previous_reference = target
        self.step_worker = ThreadPoolExecutor(max_workers=1)
        # Bind the RPC event loop on its worker before the first timed physics step.
        self.step_worker.submit(self.connect_step_client).result(timeout=10)
        self.client.simPause(True)
        state = self.state()
        kinematics = state.kinematics_estimated
        position_error = np.linalg.norm(ned_xyz(kinematics.position) - (target * self.ned_sign + self.ned_offset))
        speed = np.linalg.norm(ned_xyz(kinematics.linear_velocity))
        if (position_error >= self.START_POSITION_TOLERANCE_M
                or speed >= self.START_SPEED_TOLERANCE_MPS):
            raise RuntimeError(f"Drone moved before recording: {position_error:.2f} m from start at {speed:.2f} m/s")
        # AirSim retains the last impact across takeoff, transit and sensor setup.
        # Snapshot it with physics frozen, before the first capture step.
        contact = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        self.capture_collision_stamp = int(contact.time_stamp)
        start = {"position_error_m": float(position_error), "speed_mps": float(speed),
                 "airsim_timestamp_ns": int(state.timestamp), "collision_timestamp_ns": self.capture_collision_stamp}
        if self.capture_collision_stamp:
            separation = kinematics.position.distance_to(contact.position)
            start.update(collision_object=contact.object_name, distance_from_contact_m=float(separation))
            if contact.has_collided and not separation > self.START_POSITION_TOLERANCE_M:
                raise RuntimeError(f"Drone still at reported contact with {contact.object_name} before recording "
                                   f"(distance from collision position {separation:.2f} m)")
        self.clock_target_ns = state.timestamp
        self.clock_origin = None
        if self.cruise is not None:
            from inspection_flight import HorizontalCommand
            self.horizontal = HorizontalCommand(ned_xyz(kinematics.linear_velocity)[:2], self.dt)
        return start

    def connect_step_client(self):
        self.step_client = self.airsim.MultirotorClient(**self.rpc_options)
        if not self.step_client.ping():
            raise RuntimeError("AirSim physics step RPC is unavailable")

    def advance_physics(self, seconds):
        self.step_client.simContinueForTime(seconds)

    def tick(self):
        self.clock_target_ns += round(self.dt * 1e9)
        # v0.1.7 advances SimpleFlight in ~3 ms quanta. Read the simulator clock
        # through the last quantum; a Windows sleep near the boundary can overshoot it.
        deadline = time.monotonic() + 10
        self.client.simPause(False)
        try:
            remaining = (self.clock_target_ns - self.state().timestamp) / 1e9
            if remaining > 0.05:
                time.sleep(remaining - 0.05)
            while self.state().timestamp < self.clock_target_ns - 2_000_000:
                if time.monotonic() >= deadline:
                    raise TimeoutError("AirSim clock did not advance to the sampling boundary")
            # The short native step freezes physics and then waits for a rendered
            # Unreal frame. Deliver exactly one CARLA tick against that frozen pose.
            step = self.step_worker.submit(self.advance_physics, 0.0001)
            while not self.client.simIsPause():
                if step.done():
                    step.result()
                    raise RuntimeError("AirSim render step ended before the physical pause")
                if time.monotonic() >= deadline:
                    raise TimeoutError("AirSim did not freeze at the sampling boundary")
            self.frozen_timestamp_ns = int(self.state().timestamp)
            frame = self.world.tick()
            step.result(timeout=10)
            return frame
        except Exception:
            self.client.simPause(True)
            raise

    def end_capture(self):
        if self.step_worker is not None:
            try:
                self.client.simPause(False)
            finally:
                self.step_worker.shutdown(wait=True)
                self.step_worker = None

    def follow(self, reference, route, index):
        target = xyz(reference.location)
        feedforward = (target - self.previous_reference) / self.dt
        error = target - xyz(self.actor.get_location())
        velocity = (feedforward + self.gain * error) * self.ned_sign
        if self.cruise is not None:
            from inspection_flight import bounded
            j = min(index+self.horizontal.preview_frames, len(route.motion_plan)-1)
            if route.motion_plan[index]["is_hovering"]:
                j = index
            p = route.road_point_at_distance(route.distance_at_frame(j))
            prev = route.road_point_at_distance(route.distance_at_frame(max(0, j-1)))
            # Correct gradually while in transit. At a stationary point feedback alone drives settling.
            gain = min(self.gain, 0.25)
            desired = (p[:2]-prev[:2])/self.dt + bounded(gain*error[:2], 1.5)
            velocity[:2] = self.horizontal.step(bounded(desired, self.cruise))
            vertical_budget = math.sqrt(max(0., self.max_speed**2 - np.dot(velocity[:2], velocity[:2])))
            velocity[2] = np.clip(velocity[2], -vertical_budget, vertical_budget)
        self.command_velocity(velocity, reference.rotation.yaw, self.max_speed)
        self.sent_velocity = velocity.copy()
        self.previous_reference = target

    def command_velocity(self, velocity, yaw, max_speed):
        speed = np.linalg.norm(velocity)
        if speed > max_speed:
            velocity *= max_speed / speed
        self.client.moveByVelocityAsync(
            *map(float, velocity), duration=1.0,
            yaw_mode=self.airsim.YawMode(False, yaw),
            vehicle_name=self.vehicle_name,
        )

    def clock_errors(self, frame, carla_s, airsim_ns, paused):
        target_error_ns = airsim_ns - self.clock_target_ns
        if not paused:
            raise RuntimeError(f"CARLA frame {frame}: AirSim physics is not paused after the step")
        # A state half a sampling period from its scheduled slot is ambiguous,
        # even if both clocks have subsequently advanced at the same rate.
        if 2 * abs(target_error_ns) >= round(self.dt * 1e9):
            raise RuntimeError(f"CARLA frame {frame}: AirSim is outside its sampling slot "
                               f"(target error {target_error_ns/1e6:+.3f} ms)")
        if self.clock_origin is None:
            if abs(target_error_ns) > self.CLOCK_WARNING_NS:
                raise ClockStartNotReady(f"CARLA frame {frame}: first AirSim step missed its target "
                                         f"by {target_error_ns/1e6:+.3f} ms")
            self.clock_origin = (carla_s, airsim_ns)
        first_carla_s, first_airsim_ns = self.clock_origin
        mapped_ns = (airsim_ns - first_airsim_ns) - round((carla_s - first_carla_s) * 1e9)
        if 2 * abs(mapped_ns) >= round(self.dt * 1e9):
            raise RuntimeError(f"CARLA frame {frame}: paired clocks diverged by {mapped_ns/1e6:+.3f} ms "
                               f"(half frame {self.dt*500:.3f} ms, raw step target error {target_error_ns/1e6:+.3f} ms)")
        return target_error_ns / 1e9, mapped_ns / 1e9

    def frame_state(self, snapshot, check_truth=False):
        actor = snapshot.find(self.actor.id)
        if actor is None:
            raise RuntimeError("CarlaAir drone Actor disappeared")
        transform = actor.get_transform()
        state = self.state()
        if int(state.timestamp) != self.frozen_timestamp_ns:
            raise RuntimeError(f"CARLA frame {snapshot.frame}: AirSim advanced during the sensor tick")
        collision = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        if collision.time_stamp > self.capture_collision_stamp:
            raise RuntimeError(f"CARLA frame {snapshot.frame}: CarlaAir drone collided with {collision.object_name} "
                               f"(collision timestamp {collision.time_stamp}, "
                               f"capture baseline {self.capture_collision_stamp})")
        clock_error_s, mapped_error_s = self.clock_errors(
            snapshot.frame, snapshot.timestamp.elapsed_seconds, int(state.timestamp), self.client.simIsPause())
        airsim_position = ned_xyz(state.kinematics_estimated.position)
        error = np.linalg.norm(airsim_position - (xyz(transform.location) * self.ned_sign + self.ned_offset))
        kin = state.kinematics_estimated
        q = kin.orientation
        sample = {
            "airsim_timestamp_ns": int(state.timestamp),
            "airsim_clock_error_s": clock_error_s,
            "airsim_mapped_clock_error_s": mapped_error_s,
            "airsim_clock_step_recovered": False,
            "airsim_before_sensor_tick_ns": self.frozen_timestamp_ns,
            "airsim_position_ned_m": airsim_position.tolist(),
            "airsim_orientation_wxyz": [q.w_val, q.x_val, q.y_val, q.z_val],
            "airsim_linear_velocity_ned_mps": ned_xyz(kin.linear_velocity).tolist(),
            "airsim_angular_velocity_body_radps": ned_xyz(kin.angular_velocity).tolist(),
            "command_velocity_ned_mps": self.sent_velocity.tolist(),
            "carla_airsim_position_delta_m": float(error),
            "airsim_speed_mps": float(np.linalg.norm(ned_xyz(state.kinematics_estimated.linear_velocity))),
            "reference_error_m": float(np.linalg.norm(xyz(transform.location) - self.previous_reference)),
        }
        if check_truth:
            truth = self.client.simGetGroundTruthKinematics(vehicle_name=self.vehicle_name)
            qt = truth.orientation
            measured = np.array(sample["airsim_orientation_wxyz"])
            expected = np.array([qt.w_val, qt.x_val, qt.y_val, qt.z_val])
            cosine = abs(np.dot(measured, expected))/(np.linalg.norm(measured)*np.linalg.norm(expected))
            sample["simpleflight_truth_probe"] = dict(
                rotation_delta_deg=math.degrees(2*math.acos(np.clip(cosine, 0, 1))),
                position_delta_m=float(np.linalg.norm(airsim_position-ned_xyz(truth.position))),
                velocity_delta_mps=float(np.linalg.norm(ned_xyz(kin.linear_velocity)-ned_xyz(truth.linear_velocity))))
        return transform, sample

    def descend_to_touchdown(self, async_world=False):
        # SimpleFlight's one-shot land command can return to hover at survey altitude.
        previous_contact = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name).time_stamp
        still_since_ns = None
        idle_sent = False
        recovery_deadline = None
        contacted_object = None
        for step in range(math.ceil(240 / self.dt)):
            if not idle_sent and recovery_deadline is None:
                self.client.moveByVelocityAsync(0, 0, 0.45, duration=1, vehicle_name=self.vehicle_name)
            if async_world:
                time.sleep(self.dt)
            else:
                self.transit_tick()
            state = self.state()
            if state.landed_state == self.airsim.LandedState.Landed:
                return
            kin = state.kinematics_estimated
            contact = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
            floor_contact = contact.time_stamp > previous_contact and contact.normal.z_val <= -0.9
            if (recovery_deadline is None and floor_contact and kin.position.z_val > contact.impact_point.z_val + 0.3
                    and math.hypot(kin.position.x_val-contact.position.x_val,
                                   kin.position.y_val-contact.position.y_val) < 0.5):
                self.client.hoverAsync(vehicle_name=self.vehicle_name)
                # Stop driving down. The solver can restore the body onto this
                # surface on later steps; check the same touchdown gates there.
                recovery_deadline = step + math.ceil(10 / self.dt)
                contacted_object = contact.object_name
            if recovery_deadline is not None and step >= recovery_deadline:
                raise RuntimeError(f"Landing stopped: body passed below contact with {contacted_object}")
            if idle_sent:
                continue
            # This release retains contact details after the collision flag clears.
            at_contact = floor_contact and kin.position.distance_to(contact.position) <= 0.05
            speed = kin.linear_velocity.get_length()
            if not at_contact:
                still_since_ns = None
                continue
            if speed > 0.05:
                still_since_ns = None
            elif still_since_ns is None:
                still_since_ns = state.timestamp
            live_hit = contact.has_collided or 0 <= state.timestamp-contact.time_stamp <= round(self.dt*1e9)
            still = still_since_ns is not None and state.timestamp-still_since_ns >= 1_000_000_000
            if (live_hit and speed <= 0.6) or still:
                self.client.moveByAngleRatesThrottleAsync(0, 0, 0, 0, 1, vehicle_name=self.vehicle_name)
                idle_sent = True
        self.client.hoverAsync(vehicle_name=self.vehicle_name)
        raise TimeoutError("AirSim did not complete landing in 240.0 simulation seconds")

    def close(self, async_world=False):
        if not self.has_control:
            return
        if self.state().landed_state != self.airsim.LandedState.Landed:
            print("Route capture closed; landing without recording.")
            self.descend_to_touchdown(async_world)
        self.client.armDisarm(False, vehicle_name=self.vehicle_name)
        self.client.enableApiControl(False, vehicle_name=self.vehicle_name)
        print("CarlaAir landing complete.")
