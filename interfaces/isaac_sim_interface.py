# -*- coding: ascii -*-

# must be imported before any other omni imports;
# simulation app must be initialized first
from color_print import cprint, BLUE, GRAY
import math
import numpy as np
from PIL import Image
import traceback
from typing import Any

# fill colour of the frame handed out while a camera has no data
PLACEHOLDER_GRAY = (128, 128, 128)


class IsaacSimInterface:

    def __init__(self, config: dict[str, Any]) -> None:
        # initialize simulation state and references
        self.config = config
        self.simulation_app = None
        self.world = None
        self.stage = None
        self.timeline = None
        self.current_images = dict()
        self.cameras = dict()

        self.task_completed = False
        # why task_completed was set: "completed" (reached the target) or
        # "max_instructions" (instruction budget exhausted, goal NOT met)
        self.completion_reason = None
        self._debug = config.get("debug", True)
        self.max_instructions = config.get("max_instructions", 25)
        self._step_count = 0
        self._distances = list()
        self._external_task = False

        # R7: frame counter and inference delay state
        self._frame_counter: dict[str, int] = {}
        self._reset_frame_counter()
        self._last_inference_wall_s: float | None = None

        # collision detection
        self._collision_flag = False
        self._last_collision_detected = False
        self._contact_sub = None

        self._initialize_simulation()

        # record initial distance before any instructions
        d = self.get_distance_to_target()
        if d is not None:
            self._distances.append(d)

    def _initialize_simulation(self) -> None:
        from isaacsim import SimulationApp

        # build the SimulationApp launch configuration from config
        sim_config = {
            "width": self.config.get("sim_width", 1280),
            "height": self.config.get("sim_height", 720),
            "window_width": self.config.get("sim_window_width", 1920),
            "window_height": self.config.get("sim_window_height", 1080),
            "headless": self.config.get("sim_headless", False),
            "hide_ui": self.config.get("sim_hide_ui", False),
            "renderer": self.config.get("sim_renderer", "RaytracedLighting"),
            "anti_aliasing": 0,
            "extra_args": [
                "--/renderer/multiGpu/enabled=false",
                "--/renderer/activeGpu=0",
            ],
        }

        print("Initializing Isaac Sim...", flush=True)
        self.simulation_app = SimulationApp(launch_config=sim_config)
        print("SimulationApp created", flush=True)

        # enable async rendering so multiple render products resolve in parallel
        import carb

        settings = carb.settings.get_settings()
        settings.set("/app/asyncRendering", True)
        settings.set("/app/asyncRenderingLowLatency", True)
        settings.set("/log/level", "error")
        settings.set("/log/fileLogLevel", "error")
        settings.set("/log/outputStreamLevel", "error")
        if sim_config["headless"]:
            # headless mode has no window/swapchain; disable the presenter so
            # the renderer does not log "backbuffers are not initialized!"
            # every frame (camera render products are unaffected)
            settings.set("/exts/omni.kit.renderer.core/present/enabled", False)

        print("Async rendering enabled", flush=True)

        # import omni modules after SimulationApp is created
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.stage import is_stage_loading
        from pxr import Sdf, UsdLux

        # enable livestream if configured
        if self.config.get("sim_enable_livestream", False):
            enable_extension("omni.kit.livestream.webrtc")
            self.simulation_app.set_setting("/app/window/drawMouse", True)
            print("Livestream extension enabled", flush=True)

        # load the USD stage
        usd_path = self.config.get("sim_usd_path", "")
        if usd_path:
            print(f"Loading USD stage: {usd_path}", flush=True)
            omni.usd.get_context().open_stage(usd_path)
            while is_stage_loading():
                self.simulation_app.update()
            print("Stage loaded successfully", flush=True)

        self.stage = omni.usd.get_context().get_stage()

        # add light source if not present
        if not self.stage.GetPrimAtPath("/DistantLight"):
            distant_light = UsdLux.DistantLight.Define(
                self.stage, Sdf.Path("/DistantLight")
            )
            distant_light.CreateIntensityAttr(500)

        self.world = World(stage_units_in_meters=1.0)

        import omni.timeline

        self.timeline = omni.timeline.get_timeline_interface()

        self.world.play()
        print(f"Timeline playing: {self.timeline.is_playing()}", flush=True)
        self._setup_robot()
        self._setup_proximity_check()
        self._setup_contact_reporting()

        print("Isaac Sim initialized successfully", flush=True)

    def _build_action_defs(self) -> dict[str, dict[str, Any]]:
        # R10: build the action table from config
        per_action = self.config.get("sim_action_steps_per_action", None)

        if per_action is not None:
            var_map = {
                "forward": self.var_forward,
                "backward": self.var_backward,
                "left": self.var_left,
                "right": self.var_right,
            }
            defs: dict[str, dict[str, Any]] = {}
            for name, steps in per_action.items():
                var = None
                for key, v in var_map.items():
                    if key in name:
                        var = v
                        break
                if var is None:
                    continue
                defs[name] = {"var": var, "steps": int(steps), "label": name}
            return defs

        # default: original four actions
        base = self.action_steps
        return {
            "move_forward": {
                "var": self.var_forward,
                "steps": base * 2,
                "label": "Moving forward",
            },
            "move_backward": {
                "var": self.var_backward,
                "steps": base * 2,
                "label": "Moving backward",
            },
            "rotate_left": {
                "var": self.var_left,
                "steps": base,
                "label": "Rotating left",
            },
            "rotate_right": {
                "var": self.var_right,
                "steps": base,
                "label": "Rotating right",
            },
        }

    def get_action_names(self) -> list[str]:
        # R10: return sorted list of valid action names
        return sorted(self._action_defs)

    def _placeholder_image(self) -> Image.Image:
        return Image.new("RGB", (self.cam_width, self.cam_height), PLACEHOLDER_GRAY)

    def _run_action(self, var: Any, label: str, steps: int) -> str:
        # activate the action variable, step the simulation, then deactivate
        cprint(f"[SIM] {label} for {steps} steps", color=BLUE, flush=True)
        self._set_variable(var, True)
        for _ in range(steps):
            self.step()
        self._set_variable(var, False)

        # M6: settle check -- wait until the robot is at rest before
        # returning control so the next image capture is clean
        settle_cfg = self.config.get("settle", {}) or {}
        if settle_cfg.get("enabled", False):
            self._wait_for_settle(settle_cfg)

        return label

    def _wait_for_settle(self, settle_cfg: dict[str, Any]) -> None:
        # M6: step the sim until velocities are below thresholds or max_frames is reached
        from pxr import Usd, UsdGeom, UsdPhysics

        linear_thresh = settle_cfg.get("linear_threshold", 0.01)
        angular_thresh = settle_cfg.get("angular_threshold", 0.01)
        max_frames = settle_cfg.get("max_frames", 120)
        log_vel = settle_cfg.get("log_velocities", True)

        if not self.robot_body_path:
            return

        robot_prim = self.stage.GetPrimAtPath(self.robot_body_path)
        if not robot_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return

        settled = False
        for frame in range(max_frames):
            self.step(category="settle")

            # read velocities from the rigid body
            lin_vel_attr = robot_prim.GetAttribute("physics:velocity")
            ang_vel_attr = robot_prim.GetAttribute("physics:angularVelocity")

            lin_vel = lin_vel_attr.Get() if lin_vel_attr else None
            ang_vel = ang_vel_attr.Get() if ang_vel_attr else None

            if lin_vel is not None and ang_vel is not None:
                lin_speed = float(sum(v * v for v in lin_vel) ** 0.5)
                ang_speed = float(sum(v * v for v in ang_vel) ** 0.5)

                if log_vel:
                    cprint(
                        f"[SETTLE] frame {frame}: "
                        f"lin={lin_speed:.4f} m/s, ang={ang_speed:.4f} rad/s",
                        color=GRAY,
                        flush=True,
                    )

                if lin_speed < linear_thresh and ang_speed < angular_thresh:
                    settled = True
                    break
            else:
                # velocity attributes not available; just step
                if log_vel:
                    cprint(
                        f"[SETTLE] frame {frame}: velocity attrs not available",
                        color=GRAY,
                        flush=True,
                    )

        self._last_settle_status = "settled" if settled else "timeout"
        if not settled:
            cprint(
                f"[SETTLE] did not settle within {max_frames} frames",
                color=BLUE,
                flush=True,
            )

    def _set_variable(self, var: Any, state: bool) -> None:
        if var is not None:
            var.set(self.graph_context, state)

    def _setup_cameras(self) -> None:
        from isaacsim.sensors.camera import Camera
        from pxr import UsdGeom

        camera_names = self.config.get("sim_cameras", [])
        self.cam_width = self.config.get("sim_cam_width", 640)
        self.cam_height = self.config.get("sim_cam_height", 480)

        print(
            f"Setting up {len(camera_names)} simulation cameras "
            f"at {self.cam_width}x{self.cam_height}...",
            flush=True,
        )

        # search the stage for each named camera prim and initialize a sensor
        for cam_name in camera_names:
            camera_prim = None
            for prim in self.stage.Traverse():
                if prim.GetName() == cam_name and prim.IsA(UsdGeom.Camera):
                    camera_prim = prim
                    break

            if camera_prim is None:
                print(
                    f"Warning: Camera '{cam_name}' not found in stage",
                    flush=True,
                )
                continue

            camera_path = str(camera_prim.GetPath())
            cam_sensor = Camera(
                prim_path=camera_path,
                resolution=(self.cam_width, self.cam_height),
                name=cam_name,
            )
            cam_sensor.initialize()
            self.cameras[cam_name] = cam_sensor
            print(
                f"Camera sensor initialized: {cam_name} at {camera_path}",
                flush=True,
            )

        # warmup all cameras
        print("Warming up simulation cameras...", flush=True)
        for i in range(120):
            self.world.step(render=True)
            if i % 20 == 0:
                print(f"  Warmup frame {i}...", flush=True)

        print(
            f"Camera setup complete. {len(self.cameras)} cameras ready.",
            flush=True,
        )

    def _setup_proximity_check(self) -> None:
        from pxr import Usd, UsdGeom, UsdPhysics

        robot_name = self.config.get("sim_robot_prim_name", "Dingo")
        target_name = self.config.get("sim_target_prim_name", "SM_FireExtinguisher_02")
        self.proximity_threshold = self.config.get("sim_proximity_threshold", 0.1)

        # traverse the stage to find robot and target prims by name
        robot_root = None
        self.robot_body_path = None
        self.target_prim_path = None

        for prim in self.stage.Traverse():
            if prim.GetName() == robot_name and prim.IsA(UsdGeom.Xformable):
                robot_root = prim
                print(
                    f"Proximity check: found robot root '{robot_name}' at {prim.GetPath()}",
                    flush=True,
                )
            if prim.GetName() == target_name and prim.IsA(UsdGeom.Xformable):
                self.target_prim_path = str(prim.GetPath())
                print(
                    f"Proximity check: found target '{target_name}' at {prim.GetPath()}",
                    flush=True,
                )

        if robot_root is not None:
            for child in Usd.PrimRange(robot_root):
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    self.robot_body_path = str(child.GetPath())
                    print(
                        f"Proximity check: found robot rigid body at {self.robot_body_path}",
                        flush=True,
                    )
                    break
            if self.robot_body_path is None:
                print(
                    f"Warning: no rigid body found under '{robot_name}' -- proximity check disabled",
                    flush=True,
                )
        else:
            print(
                f"Warning: robot prim '{robot_name}' not found -- proximity check disabled",
                flush=True,
            )

        if self.target_prim_path is None:
            print(
                f"Warning: target prim '{target_name}' not found -- proximity check disabled",
                flush=True,
            )

        # compute static target world position once
        self.target_world_pos = None
        if self.target_prim_path is not None:
            xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            target_xform = xform_cache.GetLocalToWorldTransform(
                self.stage.GetPrimAtPath(self.target_prim_path)
            )
            pos = target_xform.ExtractTranslation()
            self.target_world_pos = np.array([pos[0], pos[1], pos[2]])
            print(
                f"Proximity check: target world position = {self.target_world_pos}",
                flush=True,
            )

        self.proximity_enabled = (
            self.robot_body_path is not None and self.target_world_pos is not None
        )
        if self.proximity_enabled:
            print("Proximity check: enabled", flush=True)

    def _setup_contact_reporting(self) -> None:
        """Enable PhysX contact reports on robot prims and subscribe."""
        self._floor_prim_names = ("GroundPlane", "SM_floor", "FloorDecal")
        try:
            from pxr import Usd, PhysxSchema

            if self.robot_body_path:
                robot_root_path = self.robot_body_path.rsplit("/", 1)[0]
                self._robot_root_path = robot_root_path
                robot_root = self.stage.GetPrimAtPath(robot_root_path)
                if robot_root.IsValid():
                    for child in Usd.PrimRange(robot_root):
                        if not child.HasAPI(PhysxSchema.PhysxContactReportAPI):
                            PhysxSchema.PhysxContactReportAPI.Apply(child)
                    print(
                        f"Contact reporting enabled on {robot_root_path}",
                        flush=True,
                    )

            from omni.physx import get_physx_simulation_interface
            self._contact_sub = (
                get_physx_simulation_interface()
                .subscribe_contact_report_events(self._on_contact_report)
            )
            print("R-COLL: PhysX contact reporting active", flush=True)
        except (ImportError, AttributeError) as e:
            self._contact_sub = None
            self._robot_root_path = None
            print(
                f"R-COLL: contact reporting unavailable ({e}); "
                f"collision detection disabled",
                flush=True,
            )

    def _on_contact_report(self, contact_headers, contact_data) -> None:
        """PhysX contact callback -- set collision flag on robot contact."""
        from pxr import PhysicsSchemaTools

        if not self._robot_root_path:
            return
        for header in contact_headers:
            actor0 = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
            actor1 = str(PhysicsSchemaTools.intToSdfPath(header.actor1))

            if actor0.startswith(self._robot_root_path):
                other_path = actor1
            elif actor1.startswith(self._robot_root_path):
                other_path = actor0
            else:
                continue

            if any(name in other_path for name in self._floor_prim_names):
                continue

            self._collision_flag = True

    def _setup_robot(self) -> None:
        # look up the action graph and bind movement variables
        import omni.graph.core as og

        graph_path = self.config.get(
            "sim_graph_path", "/Graphs/differential_controller"
        )
        graph = og.get_graph_by_path(graph_path)
        self.graph_context = graph.get_default_graph_context()
        self.var_left = graph.find_variable("Left")
        self.var_right = graph.find_variable("Right")
        self.var_forward = graph.find_variable("Forward")
        self.var_backward = graph.find_variable("Backward")

        self.action_steps = self.config.get("sim_action_steps", 60)
        self._action_defs = self._build_action_defs()
        self._last_action_magnitude: dict[str, float] | None = None
        # R5: before/after poses for step-level logging
        self._last_before_pose: dict | None = None
        self._last_after_pose: dict | None = None

        print(f"Robot graph loaded: {graph_path}", flush=True)
        print(
            f"Action set: {sorted(self._action_defs)}",
            flush=True,
        )

        self._setup_cameras()

    def close(self) -> None:
        print("Closing Isaac Sim...", flush=True)
        if self.simulation_app is not None:
            self.simulation_app.close()
            self.simulation_app = None
        print("Isaac Sim closed", flush=True)

    def _compute_magnitude(
        self,
        before_pose: dict[str, Any] | None,
        after_pose: dict[str, Any] | None,
        action_frames: int,
    ) -> dict[str, float] | None:
        # R10: compute physical displacement and rotation from poses
        if before_pose is None or after_pose is None:
            return None
        bp = before_pose["position"]
        ap = after_pose["position"]
        dx = ap["x"] - bp["x"]
        dy = ap["y"] - bp["y"]
        linear_m = math.sqrt(dx * dx + dy * dy)

        # yaw from quaternion (z-up convention)
        def _yaw(q: dict[str, float]) -> float:
            siny = 2.0 * (q["w"] * q["z"] + q["x"] * q["y"])
            cosy = 1.0 - 2.0 * (q["y"] * q["y"] + q["z"] * q["z"])
            return math.atan2(siny, cosy)

        bq = before_pose["orientation_quat"]
        aq = after_pose["orientation_quat"]
        d_yaw = _yaw(aq) - _yaw(bq)
        # normalise to [-pi, pi]
        d_yaw = (d_yaw + math.pi) % (2 * math.pi) - math.pi
        angular_deg = math.degrees(d_yaw)

        return {
            "linear_m": round(linear_m, 4),
            "angular_deg": round(angular_deg, 2),
            "sim_frames": action_frames,
        }

    def execute_command(self, command: str) -> str:
        # R7: reset frame counter for this control step
        self._reset_frame_counter()

        # R10: data-driven action dispatch
        action_def = self._action_defs.get(command)
        if action_def is None:
            return f"Unknown command: {command}"

        # clear collision flag before action
        self._collision_flag = False

        # R10: record pose before action
        gt_before = self.get_ground_truth()
        before_pose = gt_before.get("robot_pose")
        self._last_before_pose = before_pose

        result = self._run_action(
            action_def["var"], action_def["label"], action_def["steps"]
        )

        # read collision flag (covers action frames + settle frames)
        self._last_collision_detected = self._collision_flag

        # R10: record pose after action and compute physical magnitude
        gt_after = self.get_ground_truth()
        after_pose = gt_after.get("robot_pose")
        self._last_after_pose = after_pose
        self._last_action_magnitude = self._compute_magnitude(
            before_pose, after_pose, action_def["steps"]
        )

        self._step_count += 1

        # inline completion checks (skipped when an external task is active)
        if getattr(self, "_external_task", False):
            return result

        # record distance and check proximity in a single call
        d = self.get_distance_to_target()
        if d is not None:
            self._distances.append(d)
            if not self.task_completed and d <= self.proximity_threshold:
                cprint(
                    "[SIM] Robot is within proximity threshold of target -- stopping",
                    color=BLUE,
                    flush=True,
                )
                self.task_completed = True
                self.completion_reason = "completed"

        if not self.task_completed and self._step_count >= self.max_instructions:
            cprint(
                f"[SIM] Reached max instructions ({self.max_instructions}) "
                "without reaching the target -- stopping",
                color=BLUE,
                flush=True,
            )
            self.task_completed = True
            self.completion_reason = "max_instructions"

        return result

    def get_camera_images(self) -> dict[str, Image.Image]:
        images = dict()

        # step multiple frames so all render products resolve
        for _ in range(len(self.cameras) + 1):
            self.step(category="camera_flush")

        for cam_name, cam_sensor in self.cameras.items():
            try:
                rgba = cam_sensor.get_rgba()

                if rgba is not None and isinstance(rgba, np.ndarray) and rgba.size > 0:
                    rgb = rgba[:, :, :3]
                    if self._debug:
                        cprint(
                            f"[DEBUG] {cam_name}: shape={rgb.shape}, "
                            f"dtype={rgb.dtype}, "
                            f"min={rgb.min()}, max={rgb.max()}",
                            color=GRAY,
                            flush=True,
                        )
                    images[cam_name] = Image.fromarray(rgb.astype(np.uint8), "RGB")
                else:
                    cprint(
                        f"[DEBUG] {cam_name}: no data from sensor",
                        color=GRAY,
                        flush=True,
                    )
                    images[cam_name] = self._placeholder_image()

            except Exception as e:
                cprint(
                    f"Error capturing image from {cam_name}: {e}",
                    color=GRAY,
                    flush=True,
                )
                traceback.print_exc()
                images[cam_name] = self._placeholder_image()

        self.current_images = images

        # save individual camera images for debugging
        if self._debug:
            for cam_name, img in images.items():
                debug_path = f"debug_{cam_name}.png"
                img.save(debug_path)
                cprint(f"[DEBUG] Saved {debug_path}", color=GRAY, flush=True)

        return images

    def get_ground_truth(self) -> dict[str, Any]:
        # R6: read robot, target and landmark poses from the simulation
        from pxr import Usd, UsdGeom, UsdPhysics

        gt: dict[str, Any] = {}
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        # robot pose and velocity
        if self.robot_body_path:
            robot_prim = self.stage.GetPrimAtPath(self.robot_body_path)
            xform = xform_cache.GetLocalToWorldTransform(robot_prim)
            pos = xform.ExtractTranslation()
            rot = xform.ExtractRotationQuat()
            gt["robot_pose"] = {
                "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
                "orientation_quat": {
                    "w": float(rot.GetReal()),
                    "x": float(rot.GetImaginary()[0]),
                    "y": float(rot.GetImaginary()[1]),
                    "z": float(rot.GetImaginary()[2]),
                },
            }

            # velocity from rigid body API
            lin_attr = robot_prim.GetAttribute("physics:velocity")
            ang_attr = robot_prim.GetAttribute("physics:angularVelocity")
            lin_vel = lin_attr.Get() if lin_attr else None
            ang_vel = ang_attr.Get() if ang_attr else None
            gt["robot_velocity"] = {
                "linear": (
                    {"x": float(lin_vel[0]), "y": float(lin_vel[1]), "z": float(lin_vel[2])}
                    if lin_vel is not None else None
                ),
                "angular": (
                    {"x": float(ang_vel[0]), "y": float(ang_vel[1]), "z": float(ang_vel[2])}
                    if ang_vel is not None else None
                ),
            }
        else:
            gt["robot_pose"] = None
            gt["robot_velocity"] = None

        # target pose
        if self.target_prim_path:
            target_prim = self.stage.GetPrimAtPath(self.target_prim_path)
            xform = xform_cache.GetLocalToWorldTransform(target_prim)
            pos = xform.ExtractTranslation()
            rot = xform.ExtractRotationQuat()
            gt["target_pose"] = {
                "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
                "orientation_quat": {
                    "w": float(rot.GetReal()),
                    "x": float(rot.GetImaginary()[0]),
                    "y": float(rot.GetImaginary()[1]),
                    "z": float(rot.GetImaginary()[2]),
                },
            }
        else:
            gt["target_pose"] = None

        # landmark poses from the scene config
        # if landmark_prims is configured, read their poses; otherwise this
        # stays empty and a mapping must be provided via config
        landmark_names = self.config.get("sim_landmark_prims", {})
        gt["landmark_poses"] = {}
        for label, prim_path in landmark_names.items():
            prim = self.stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                xform = xform_cache.GetLocalToWorldTransform(prim)
                pos = xform.ExtractTranslation()
                gt["landmark_poses"][label] = {
                    "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
                    "prim_path": prim_path,
                }

        # distance
        gt["distance_to_target"] = self.get_distance_to_target()

        # settle status from last action
        gt["settle_status"] = getattr(self, "_last_settle_status", None)

        gt["collision_detected"] = self._last_collision_detected

        return gt

    def reset_state(
        self,
        robot_pose: dict[str, Any] | None = None,
        target_pose: dict[str, Any] | None = None,
    ) -> None:
        # R8: teleport robot and/or target, zero velocities, reset counters
        from pxr import Gf, UsdGeom, UsdPhysics

        if robot_pose is not None and self.robot_body_path:
            prim = self.stage.GetPrimAtPath(self.robot_body_path)
            xformable = UsdGeom.Xformable(prim)
            xformable.ClearXformOpOrder()
            pos = robot_pose["position"]
            xformable.AddTranslateOp().Set(
                Gf.Vec3d(pos["x"], pos["y"], pos["z"])
            )
            q = robot_pose["orientation_quat"]
            xformable.AddOrientOp().Set(
                Gf.Quatd(q["w"], Gf.Vec3d(q["x"], q["y"], q["z"]))
            )
            # zero velocities via rigid body API
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.GetAttribute("physics:velocity").Set(
                    Gf.Vec3f(0, 0, 0)
                )
                prim.GetAttribute("physics:angularVelocity").Set(
                    Gf.Vec3f(0, 0, 0)
                )

        if target_pose is not None and self.target_prim_path:
            prim = self.stage.GetPrimAtPath(self.target_prim_path)
            xformable = UsdGeom.Xformable(prim)
            xformable.ClearXformOpOrder()
            pos = target_pose["position"]
            xformable.AddTranslateOp().Set(
                Gf.Vec3d(pos["x"], pos["y"], pos["z"])
            )
            q = target_pose["orientation_quat"]
            xformable.AddOrientOp().Set(
                Gf.Quatd(q["w"], Gf.Vec3d(q["x"], q["y"], q["z"]))
            )
            # update cached target position for proximity check
            self.target_world_pos = np.array([
                pos["x"], pos["y"], pos["z"]
            ])

        # reset task state
        self.task_completed = False
        self.completion_reason = None
        self._step_count = 0
        self._distances = list()
        self._last_settle_status = None
        self._reset_frame_counter()

        # step a few frames to let physics settle after teleport
        for _ in range(10):
            self.step()

        d = self.get_distance_to_target()
        if d is not None:
            self._distances.append(d)

    def get_distance_to_target(self) -> float | None:
        if not self.proximity_enabled:
            return None

        from pxr import Usd, UsdGeom

        # compose the robot's world position; a local translate op would be
        # wrong if the robot prim is nested under a transformed parent
        robot_prim = self.stage.GetPrimAtPath(self.robot_body_path)
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        robot_xform = xform_cache.GetLocalToWorldTransform(robot_prim)
        pos = robot_xform.ExtractTranslation()
        robot_world_pos = np.array([pos[0], pos[1], pos[2]])
        distance = float(np.linalg.norm(robot_world_pos - self.target_world_pos))
        cprint(
            f"[PROXIMITY] robot={robot_world_pos}, distance={distance:.3f}m (threshold={self.proximity_threshold}m)",
            color=GRAY,
            flush=True,
        )
        return distance

    def _reset_frame_counter(self) -> None:
        # R7: reset per-step frame counter
        self._frame_counter = {
            "action": 0,
            "camera_flush": 0,
            "settle": 0,
            "delay": 0,
        }

    def get_frame_counts(self) -> dict[str, int]:
        # R7: return a copy of the current frame counter
        return dict(self._frame_counter)

    def _apply_inference_delay(self) -> None:
        # R7: advance simulation to model inference latency
        delay_cfg = self.config.get("sim_delay", {}) or {}
        mode = delay_cfg.get("mode", "zero")
        if mode == "zero":
            return
        elif mode == "fixed":
            n_frames = int(delay_cfg.get("frames", 0))
        elif mode == "scaled_latency":
            scale = float(delay_cfg.get("scale", 1.0))
            dt = float(self.config.get("sim_physics_dt", 1.0 / 60.0))
            measured_s = self._last_inference_wall_s or 0.0
            n_frames = int((measured_s * scale) / dt)
        else:
            return
        if n_frames > 0:
            cprint(
                f"[SIM] Inference delay: {n_frames} frames ({mode})",
                color=GRAY,
                flush=True,
            )
            for _ in range(n_frames):
                self.step(category="delay")

    def step(self, category: str = "action") -> None:
        # advance simulation one frame; R7: track frames per category
        if self.world is not None:
            self.world.step(render=True)
            self._frame_counter[category] = (
                self._frame_counter.get(category, 0) + 1
            )

    def write_distance_log(self, log_file: str, max_instructions: int) -> None:
        if not self._distances:
            return
        expected_len = max_instructions + 1
        last_distance = self._distances[-1]
        while len(self._distances) < expected_len:
            self._distances.append(last_distance)
        with open(log_file, "a") as f:
            f.write(",".join(f"{d:.3f}" for d in self._distances) + "\n")
        cprint(f"Distance log appended to {log_file}", color=GRAY, flush=True)
