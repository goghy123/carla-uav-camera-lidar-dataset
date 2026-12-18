"""Run in UE4Editor-Cmd in a separate, unsaved editor world."""
import json
import os
import unreal as ue

out = os.environ["CARLA_MAP_CAPTURE"]
with open(os.path.join(out, "view.json"), encoding="utf8") as f:
    view = json.load(f)
unit = view["span"] * 100 / view["grid"]
altitude = view["altitude"] * 100
level = ue.EditorLevelLibrary
if not level.load_level(view["level"]):
    raise RuntimeError("Cannot load " + view["level"])
world = level.get_editor_world()
# CARLA large maps store their scenery in translated, separately streamed sublevels.
for tile, x, y in view["tiles"]:
    transform = ue.Transform(location=ue.Vector(x*100, y*100, 0))
    stream = ue.EditorLevelUtils.add_level_to_world_with_transform(
        world, tile, ue.LevelStreamingAlwaysLoaded, transform)
    if not stream:
        raise RuntimeError("Cannot load sublevel " + tile)
pose = ue.Transform(location=ue.Vector(0, 0, altitude), rotation=ue.Rotator(roll=0, pitch=-90, yaw=-90))
# The editor placement API needs a live viewport. Use reflected world spawning here.
game = ue.get_default_object(ue.GameplayStatics)
actor = game.call_method("BeginDeferredActorSpawnFromClass", (world, ue.SceneCapture2D.static_class(),
                         pose, ue.SpawnActorCollisionHandlingMethod.ALWAYS_SPAWN, None))
game.call_method("FinishSpawningActor", (actor, pose))
cam = actor.get_component_by_class(ue.SceneCaptureComponent2D)
cam.set_editor_property("capture_every_frame", False)
cam.set_editor_property("capture_on_movement", False)
cam.set_editor_property("projection_type", ue.CameraProjectionMode.ORTHOGRAPHIC)
cam.set_editor_property("ortho_width", unit)
cam.set_editor_property("capture_source", ue.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
# Keep distant blocks legible without changing the level's weather actors.
cam.set_editor_property("show_flag_settings", [
    ue.EngineShowFlagsSetting(show_flag_name=name, enabled=False)
    for name in ("Fog", "Atmosphere", "VolumetricFog")
])
render = ue.RenderingLibrary

# The CARLA sun is exposed for the game camera. Set fixed daylight only in this process.
lights = [c for a in level.get_all_level_actors()
          for c in a.get_components_by_class(ue.DirectionalLightComponent)]
post = cam.get_editor_property("post_process_settings")
for name in ("bloom_intensity", "vignette_intensity"):
    post.set_editor_property("override_" + name, True)
    post.set_editor_property(name, 0.)
cam.set_editor_property("post_process_settings", post)
ue.SystemLibrary.execute_console_command(world, "r.ForceLOD 0")
for c in lights:
    c.set_editor_property("light_color", ue.Color(255,255,255,255))
    c.set_editor_property("use_temperature", False)
    c.set_editor_property("intensity", 24.)

target = render.create_render_target2d(world, 3072, 3072, ue.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
cam.set_editor_property("texture_target", target)
assets = set()
for cls in (ue.StaticMesh, ue.Texture, ue.MaterialInterface):
    for obj in ue.ObjectIterator(cls):
        path = obj.get_path_name().split(".")[0]
        if path.startswith("/Game/"):
            assets.add(path[6:]+".uasset")
with open(os.path.join(out, "assets.json"), "w", encoding="utf8") as f:
    json.dump(sorted(assets), f)

# UE X/Y in cm = OpenDRIVE X/-Y in metres * 100. Row zero is north.
for row in view["rows"]:
    for col in range(view["grid"]):
        loc = ue.Vector(view["left"]*100+(col+.5)*unit, -view["top"]*100+(row+.5)*unit, altitude)
        actor.set_actor_location(loc, False, True)
        cam.capture_scene()
        name = "%d-%d.png" % (col, row)
        render.export_render_target(world, target, out, "writing.png")
        os.replace(os.path.join(out, "writing.png"), os.path.join(out, name))
actor.destroy_actor()
