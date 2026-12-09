"""Focused regressions for the trial, executable in the CarlaAir collection environment."""
import math
import unittest
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import Mock, patch

import carla
import airsim
import numpy as np

from inspection_flight import HorizontalCommand, Observation, height_offset, inspection_states, sample_counter
from playback_metadata import flight_status
from inspect_carlaair_run import lidar_rotation
from carlaair_flight import CarlaAirFlight, ClockStartNotReady


class InspectionTest(unittest.TestCase):
    def test_disabled_environment_objects_are_map_specific_and_excluded_from_labels(self):
        import collect_uavdataset as collector

        cfg = collector.load_config("routes/Town10HD_Opt.yaml")
        map_name = cfg["uav"]["world_map"]
        configured = cfg["simulation"]["disabled_environment_objects"][map_name]
        self.assertEqual(set(configured), {11718753182747039324, 12262751204972881301, 8283687560262202788})
        objects = [SimpleNamespace(id=key, name=name) for key, name in configured.items()]
        other = SimpleNamespace(id=7, name="other parked car")
        world = Mock()
        world.get_environment_objects.return_value = objects + [other]
        disable = collector.disable_configured_environment_objects
        self.assertEqual(disable(world, "Town02", cfg["simulation"]), set())
        world.get_environment_objects.assert_not_called()
        ids = disable(world, map_name, cfg["simulation"])
        world.enable_environment_objects.assert_called_once_with(set(configured), False)
        candidates = collector.collect_static_environment_objects(world, {"classes": ["car"]}, ids)
        self.assertEqual([item["object"] for item in candidates], [other])
        objects[0].name = "different mesh"
        with self.assertRaisesRegex(ValueError, "expected environment object"):
            disable(world, map_name, cfg["simulation"])
        self.assertEqual(world.enable_environment_objects.call_count, 1)

    def test_direct_recording_plans_full_route_and_short_sample(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import collect_uavdataset as collector
        from recording_options import parse_args

        args = parse_args(["--plan-only", "--weather", "night",
                           "--route-file", "routes/Town02_Opt.yaml"])
        with TemporaryDirectory() as tmp, patch.object(collector, "PROJECT_ROOT", Path(tmp)), patch("builtins.print"):
            collector.main(options=args)
            scene = Path(tmp)/"dataset/Town02_night/run_0001"
            cfg = collector.load_yaml(scene/"config.yaml")
            self.assertEqual(cfg["recording"]["num_frames"], -1)
            self.assertEqual(cfg["uav"]["route_file"], "routes/Town02_Opt.yaml")
            self.assertEqual(cfg["simulation"]["map"], "Town02")
            args.num_frames = 20
            args.weather = "rain"
            args.cruise_speed_mps = 8
            collector.main(options=args)
            short = collector.load_yaml(Path(tmp)/"dataset/Town02_rain/run_0001/config.yaml")
            self.assertEqual(short["recording"]["num_frames"], 20)
            self.assertEqual(short["carlaair"]["cruise_speed_mps"], 8)

    def test_full_flight_count_can_pass_nominal_plan_length(self):
        self.assertEqual(sample_counter(2136, None), "saved=2136")
        self.assertEqual(sample_counter(620, 620), "saved=620/620 [################]")

    def test_sensor_tick_follows_confirmed_freeze(self):
        flight = object.__new__(CarlaAirFlight)
        flight.dt, flight.clock_target_ns = 0.1, 0
        flight.client, flight.step_worker, flight.world = Mock(), Mock(), Mock()
        flight.state = Mock(side_effect=[SimpleNamespace(timestamp=t) for t in
                                         (0, 96_000_000, 99_000_000, 99_000_000)])
        flight.client.simIsPause.side_effect = [False, True]
        flight.step_worker.submit.return_value.done.return_value = False
        def render():
            self.assertEqual(flight.client.simIsPause.call_count, 2)
            self.assertEqual(flight.frozen_timestamp_ns, 99_000_000)
            return 123
        flight.world.tick.side_effect = render
        with patch("carlaair_flight.time.sleep"):
            self.assertEqual(flight.tick(), 123)
        flight.world.tick.assert_called_once()

    def test_moving_physics_during_sensor_tick_is_rejected(self):
        flight = object.__new__(CarlaAirFlight)
        flight.frozen_timestamp_ns = 123
        flight.actor = Mock()
        flight.state = Mock(return_value=SimpleNamespace(timestamp=124))
        with self.assertRaisesRegex(RuntimeError, "advanced during the sensor tick"):
            flight.frame_state(Mock())

    def test_inspection_event_windows_and_display(self):
        from collect_uavdataset import UAVRoute, load_config
        cfg = load_config()
        route = UAVRoute(cfg["uav"], cfg["route_planner"], 10)
        self.assertEqual(route.inspection["cruise_speed_mps"], 10)
        plan = route.motion_plan
        self.assertEqual(len(route.inspection["height_events"]), 2)
        for event in route.inspection["height_events"]:
            start = next(i for i,p in enumerate(plan) if p["route_distance_m"] == event["start_m"])
            window = plan[start:start+201]
            self.assertTrue(all(p["event_sign"] == event["sign"] and p["speed_mps"] > 0
                                and not p["active_height_change"] and not p["is_hovering"] for p in window))
            self.assertTrue(any(p["speed_mps"] < 9.5 for p in window))
            self.assertEqual((window[0]["injected_dz_m"],window[-1]["injected_dz_m"]), (0,0))
            self.assertEqual(plan[start-1]["event_sign"], 0)
            self.assertEqual(plan[start+201]["event_sign"], 0)
        pose = dict(height_band_m=60, active_height_change=False, curvature_per_m=0.03,
                    event_sign=-1, ground_speed_mps=7, actual_phase="brake")
        self.assertEqual(inspection_states(pose), dict(task_height_state="high_60m", path_state="turn",
                                                       injection_state="offset_down"))
        self.assertIn("BRAKE | HIGH 60M | TURN | OFFSET DOWN", flight_status(pose))
        pose.update(active_height_change=True, event_sign=0)
        self.assertIn("DESCEND 60 TO 30M", flight_status(pose))
        self.assertIn("FLIGHT", flight_status({}).upper())

    def test_clock_origin_and_raw_target_are_distinct(self):
        flight = object.__new__(CarlaAirFlight)
        flight.dt = 0.1
        flight.clock_origin = None
        flight.clock_target_ns = 1796706164494734848
        base = flight.clock_target_ns
        with self.assertRaises(ClockStartNotReady):
            flight.clock_errors(1720, 84.75, base-12_998_000, True)
        self.assertIsNone(flight.clock_origin)
        self.assertEqual(flight.clock_errors(1721, 84.85167710483074, base-6998016, True)[1], 0)
        flight.clock_target_ns += 1783*100_000_000
        sample_ns = flight.clock_target_ns - 13_194_000
        raw, mapped = flight.clock_errors(3504, 84.85167710483074+178.3, sample_ns, True)
        self.assertAlmostEqual(raw, -0.013194)
        self.assertAlmostEqual(mapped, -0.006195984)
        # Reproduce the two offsets printed for the first unsaved sample of run_1204.
        raw, mapped = flight.clock_errors(4391, 84.85167710483074+178.3,
                                         flight.clock_target_ns-21_320_000, True)
        self.assertAlmostEqual(mapped, -0.014322, places=6)
        self.assertAlmostEqual(raw, -0.021320)
        # The raw schedule can still be in range at the mapped half-frame boundary.
        for sign in (-1, 1):
            flight.clock_origin = (100., base+sign*7_000_000)
            flight.clock_target_ns = base
            with self.assertRaisesRegex(RuntimeError, "diverged"):
                flight.clock_errors(4391, 100., base-sign*43_000_000, True)
        with self.assertRaisesRegex(RuntimeError, "sampling slot"):
            flight.clock_errors(3504, 84.85167710483074+178.3, flight.clock_target_ns+50_000_000, True)
        with self.assertRaisesRegex(RuntimeError, "not paused"):
            flight.clock_errors(3504, 84.85167710483074+178.3, sample_ns, False)

    def test_landing_handover_and_actual_landed_state(self):
        flight = object.__new__(CarlaAirFlight)
        flight.airsim = SimpleNamespace(LandedState=SimpleNamespace(Landed=0))
        flight.has_control, flight.dt, flight.vehicle_name = True, 0.1, "SimpleFlight"
        flight.client, flight.transit_tick = Mock(), Mock()
        position = airsim.Vector3r(0, 0, 4)
        def state(landed, vz, ns=0):
            return SimpleNamespace(landed_state=landed, timestamp=ns, kinematics_estimated=SimpleNamespace(
                position=position, linear_velocity=airsim.Vector3r(0, 0, vz)))
        def contact(stamp, normal_z):
            return SimpleNamespace(time_stamp=stamp, normal=airsim.Vector3r(0,0,normal_z), position=position,
                                   impact_point=airsim.Vector3r(0,0,4.2), has_collided=False)
        # Stale takeoff contact and a side impact must not start the ground timer.
        flight.client.simGetCollisionInfo.side_effect = [
            contact(10,-1), contact(10,-1), contact(11,0), contact(12,-1), contact(12,-1)]
        flight.state = Mock(side_effect=[state(1,0), state(1,0,0), state(1,0,1_000_000_000), state(1,0,2_000_000_000),
            state(1,0,3_000_000_000), state(0,0,3_100_000_000)])
        flight.client.moveByAngleRatesThrottleAsync.side_effect = lambda *args, **kwargs: self.assertEqual(
            flight.state.call_count, 5)
        flight.close()
        self.assertEqual(flight.transit_tick.call_count, 5)
        self.assertEqual(flight.client.moveByVelocityAsync.call_count, 4)
        flight.client.moveByVelocityAsync.assert_called_with(0, 0, 0.45, duration=1, vehicle_name="SimpleFlight")
        flight.client.landAsync.assert_not_called()
        flight.client.moveByAngleRatesThrottleAsync.assert_called_once_with(0, 0, 0, 0, 1, vehicle_name="SimpleFlight")
        flight.client.armDisarm.assert_called_once_with(False, vehicle_name="SimpleFlight")

    def test_recent_floor_contact_survives_a_cleared_collision_flag(self):
        flight = object.__new__(CarlaAirFlight)
        flight.airsim, flight.dt, flight.vehicle_name = airsim, 0.1, "SimpleFlight"
        flight.client, flight.transit_tick = Mock(), Mock()
        position = airsim.Vector3r(0, 0, 4)
        flight.client.simGetCollisionInfo.side_effect = [
            SimpleNamespace(time_stamp=10),
            SimpleNamespace(time_stamp=1_000_000_000, normal=airsim.Vector3r(0,0,-1), position=position,
                            impact_point=airsim.Vector3r(0,0,4.2), has_collided=False)]
        flight.state = Mock(side_effect=[
            SimpleNamespace(landed_state=airsim.LandedState.Flying, timestamp=1_020_000_000,
                            kinematics_estimated=SimpleNamespace(position=position,
                                linear_velocity=airsim.Vector3r(0,0,0.45))),
            SimpleNamespace(landed_state=airsim.LandedState.Landed)])
        flight.descend_to_touchdown()
        flight.client.moveByAngleRatesThrottleAsync.assert_called_once_with(0, 0, 0, 0, 1, vehicle_name="SimpleFlight")
        flight.client.moveByVelocityAsync.assert_called_once()

    def test_landing_stops_at_penetrated_floor(self):
        flight = object.__new__(CarlaAirFlight)
        flight.airsim = airsim
        flight.has_control, flight.dt, flight.vehicle_name = True, 0.1, "SimpleFlight"
        flight.client, flight.transit_tick = Mock(), Mock()
        floor = SimpleNamespace(time_stamp=11, normal=airsim.Vector3r(0,0,-1),
                                position=airsim.Vector3r(0,0,27.26), impact_point=airsim.Vector3r(0,0,27.45),
                                object_name="Road_Marking")
        flight.client.simGetCollisionInfo.side_effect = chain([SimpleNamespace(time_stamp=10)], repeat(floor))
        flight.state = Mock(return_value=SimpleNamespace(landed_state=airsim.LandedState.Flying,
            kinematics_estimated=SimpleNamespace(position=airsim.Vector3r(0,0,28), linear_velocity=airsim.Vector3r(0,0,0.4))))
        with self.assertRaisesRegex(RuntimeError, "passed below contact"):
            flight.close()
        flight.client.hoverAsync.assert_called_once()
        flight.client.moveByAngleRatesThrottleAsync.assert_not_called()
        flight.client.armDisarm.assert_not_called()

    def test_height_events(self):
        for sign in (-1, 1):
            z = [height_offset(t/10, sign) for t in range(-1,202)]
            self.assertEqual(z[0:2], [0,0])
            self.assertEqual(z[-2:], [0,0])
            self.assertTrue(all(0 <= sign*v <= 0.5 for v in z))
            self.assertTrue(all(v == sign*0.5 for v in z[41:162]))
            self.assertAlmostEqual(z[21], sign*0.25)
            np.testing.assert_allclose(z, z[::-1], atol=1e-12)

    def test_final_horizontal_command_reversal(self):
        initial = np.array([0.2, -0.1])
        controller = HorizontalCommand(initial, 0.1)
        v = [initial, initial]
        for target in ([10,0], [-5,8], [0,0]):
            for _ in range(100):
                v.append(controller.step(np.array(target)))
        a = np.diff(v,axis=0)*10
        self.assertLessEqual(np.linalg.norm(a,axis=1).max(),1.5+1e-8)
        self.assertLessEqual(np.linalg.norm(np.diff(a,axis=0),axis=1).max()*10,1+1e-8)

    def test_interrupted_observation(self):
        gate = Observation()
        for i in range(51):
            gate.update(i/10,0.4,0.2,10)
        self.assertAlmostEqual(gate.net,4)
        gate.update(5.1,0.6,0,10)
        for i in range(52,123):
            phase, done, timeout = gate.update(i/10,0,0.1,10)
        self.assertEqual((phase, done, timeout), ("hover", True, False))
        self.assertAlmostEqual(gate.net,10)
        gate = Observation()
        gate.update(0,1,0,10)
        self.assertTrue(gate.update(45,1,0,10)[2])

    def test_both_bases_and_nonidentity_mount(self):
        mount = np.array(carla.Transform(carla.Location(), carla.Rotation(yaw=17, pitch=-11)).get_matrix())[:3,:3]
        for i, axis in enumerate(("roll","pitch","yaw"),1):
            for deg in (-30,0,30):
                q = np.zeros(4)
                q[0],q[i] = math.cos(math.radians(deg/2)), math.sin(math.radians(deg/2))
                carla_body = carla.Transform(carla.Location(),carla.Rotation(**{axis:deg}))
                expected = np.array(carla_body.get_matrix())[:3,:3] @ mount
                for equivalent in (q,-q):
                    np.testing.assert_allclose(lidar_rotation(equivalent,mount),expected,atol=1e-6)


if __name__ == "__main__":
    unittest.main()
