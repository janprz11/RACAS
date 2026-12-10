# -*- coding: ascii -*-

from __future__ import annotations

from color_print import cprint, BLUE, GRAY
import dataclasses
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

MAX_SLOTS = 8


# ---------------------------------------------------------------------------
# SlotConfig -- prim paths for one slot
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class SlotConfig:
    # prim paths and settings for one batched slot

    slot_id: int
    prefix: str
    robot_prim_name: str
    target_prim_name: str
    graph_path: str
    camera_names: list[str]
    landmark_prims: dict[str, str]

    @classmethod
    def from_base(cls, slot_id: int, config: dict[str, Any]) -> SlotConfig:
        # derive a slot config by prepending slot_{i}/ to base names
        batch_cfg = config.get("batch", {}) or {}
        prefix_template = batch_cfg.get("slot_prefix", "slot_{i}")
        prefix = prefix_template.replace("{i}", str(slot_id))

        robot_name = config.get("sim_robot_prim_name", "Dingo")
        target_name = config.get(
            "sim_target_prim_name", "SM_FireExtinguisher_02"
        )
        graph_path = config.get(
            "sim_graph_path", "/Graphs/differential_controller"
        )
        # strip leading slash for joining
        graph_rel = graph_path.lstrip("/")
        base_cameras = config.get("sim_cameras", [])
        base_landmarks = config.get("sim_landmark_prims", {}) or {}

        return cls(
            slot_id=slot_id,
            prefix=prefix,
            robot_prim_name=robot_name,
            target_prim_name=target_name,
            graph_path=f"/{prefix}/{graph_rel}",
            camera_names=[f"{prefix}/{c}" for c in base_cameras],
            landmark_prims={
                label: f"/{prefix}{path}" if path.startswith("/") else f"/{prefix}/{path}"
                for label, path in base_landmarks.items()
            },
        )


# ---------------------------------------------------------------------------
# SlotState -- mutable per-slot runtime state
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class SlotState:
    # mutable runtime state for one slot

    slot_id: int
    config: SlotConfig

    # action graph (set during setup)
    graph_context: Any = None
    var_forward: Any = None
    var_backward: Any = None
    var_left: Any = None
    var_right: Any = None
    action_defs: dict[str, dict[str, Any]] = dataclasses.field(
        default_factory=dict
    )

    # prim paths (resolved during setup)
    robot_body_path: str | None = None
    target_prim_path: str | None = None
    target_world_pos: Any = None  # np.ndarray

    # cameras
    cameras: dict[str, Any] = dataclasses.field(default_factory=dict)

    # per-episode state
    task_completed: bool = False
    completion_reason: str | None = None
    step_count: int = 0
    distances: list[float] = dataclasses.field(default_factory=list)
    proximity_enabled: bool = False

    # per-step state
    frame_counter: dict[str, int] = dataclasses.field(default_factory=dict)
    last_settle_status: str | None = None
    last_before_pose: dict | None = None
    last_after_pose: dict | None = None
    last_action_magnitude: dict[str, float] | None = None
    last_collision_detected: bool = False

    # slot origin offset (added to IC poses for spatial separation)
    origin_offset: dict[str, float] = dataclasses.field(
        default_factory=lambda: {"x": 0.0, "y": 0.0, "z": 0.0}
    )

    def reset_episode(self) -> None:
        # reset per-episode state for a new episode in this slot
        self.task_completed = False
        self.completion_reason = None
        self.step_count = 0
        self.distances = []
        self.last_settle_status = None
        self.last_collision_detected = False
        self.reset_frame_counter()

    def reset_frame_counter(self) -> None:
        # R7: reset per-step frame counter
        self.frame_counter = {
            "action": 0,
            "camera_flush": 0,
            "settle": 0,
            "delay": 0,
        }


# ---------------------------------------------------------------------------
# BatchedIsaacSimInterface
# ---------------------------------------------------------------------------

class BatchedIsaacSimInterface:
    # R11b: manage K independent robot slots in one Isaac Sim stage;
    # mirrors the IsaacSimInterface API but every method that touches
    # a specific robot takes a slot_id parameter

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        batch_cfg = config.get("batch", {}) or {}
        self.k = int(batch_cfg.get("k", 1))
        if self.k < 1 or self.k > MAX_SLOTS:
            raise ValueError(
                f"batch.k must be 1..{MAX_SLOTS}, got {self.k}"
            )
        self.slot_spacing = float(batch_cfg.get("slot_spacing", 100.0))
        self.recycle_episodes = batch_cfg.get("recycle_episodes", True)

        self._debug = config.get("debug", True)
        self.cam_width = config.get("sim_cam_width", 640)
        self.cam_height = config.get("sim_cam_height", 480)

        # build slot configs
        self.slot_configs = [
            SlotConfig.from_base(i, config) for i in range(self.k)
        ]

        # simulation objects (populated by _initialize_simulation)
        self.simulation_app = None
        self.world = None
        self.stage = None
        self.timeline = None

        # per-slot state
        self.slots: list[SlotState] = []

        self._initialize_simulation()

        # set up each slot
        for i in range(self.k):
            slot = SlotState(
                slot_id=i,
                config=self.slot_configs[i],
                origin_offset={
                    "x": self.slot_spacing * i,
                    "y": 0.0,
                    "z": 0.0,
                },
            )
            self.slots.append(slot)
            self._setup_slot(slot)

        # collision detection via PhysX contact reporting
        self._collision_flags: dict[int, bool] = {
            i: False for i in range(self.k)
        }
        self._robot_path_to_slot: dict[str, int] = {}
        for slot in self.slots:
            if slot.robot_body_path:
                # e.g. /slot_0/Environment/dingo/base_link -> /slot_0/Environment/dingo
                robot_root = slot.robot_body_path.rsplit("/", 1)[0]
                self._robot_path_to_slot[robot_root] = slot.slot_id
        self._floor_prim_names = ("GroundPlane", "SM_floor", "FloorDecal")
        self._contact_sub = None
        self._setup_contact_reporting()

    def _initialize_simulation(self) -> None:
        # start SimulationApp and load the USD stage once for all slots
        from isaacsim import SimulationApp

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

        print(f"R11b: Initializing Isaac Sim with {self.k} slots...", flush=True)
        self.simulation_app = SimulationApp(launch_config=sim_config)

        import carb
        settings = carb.settings.get_settings()
        settings.set("/app/asyncRendering", True)
        settings.set("/app/asyncRenderingLowLatency", True)
        settings.set("/log/level", "error")
        settings.set("/log/fileLogLevel", "error")
        settings.set("/log/outputStreamLevel", "error")
        if sim_config["headless"]:
            settings.set("/exts/omni.kit.renderer.core/present/enabled", False)

        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import is_stage_loading
        from pxr import Sdf, UsdLux

        usd_path = self.config.get("sim_usd_path", "")
        if usd_path:
            print(f"Loading USD stage: {usd_path}", flush=True)
            omni.usd.get_context().open_stage(usd_path)
            while is_stage_loading():
                self.simulation_app.update()
            print("Stage loaded", flush=True)

        self.stage = omni.usd.get_context().get_stage()
        if self.config.get("debug", False):
            from dump_scene_prims import dump_prims
            dump_prims(self.stage)

        if not self.stage.GetPrimAtPath("/DistantLight"):
            distant_light = UsdLux.DistantLight.Define(
                self.stage, Sdf.Path("/DistantLight")
            )
            distant_light.CreateIntensityAttr(500)

        self.world = World(stage_units_in_meters=1.0)

        import omni.timeline
        self.timeline = omni.timeline.get_timeline_interface()
        self.world.play()

        print(f"R11b: Isaac Sim initialized with {self.k} slots", flush=True)

    def _setup_slot(self, slot: SlotState) -> None:
        # set up action graph, cameras, and proximity for one slot
        self._setup_slot_robot(slot)
        self._setup_slot_proximity(slot)
        self._setup_slot_cameras(slot)
        slot.reset_frame_counter()
        print(f"R11b: slot {slot.slot_id} ready", flush=True)

    def _setup_slot_robot(self, slot: SlotState) -> None:
        # bind one slot's action graph variables
        import omni.graph.core as og

        cfg = slot.config
        graph = og.get_graph_by_path(cfg.graph_path)
        slot.graph_context = graph.get_default_graph_context()
        slot.var_forward = graph.find_variable("Forward")
        slot.var_backward = graph.find_variable("Backward")
        slot.var_left = graph.find_variable("Left")
        slot.var_right = graph.find_variable("Right")

        # build action defs using the slot's variables
        action_steps = self.config.get("sim_action_steps", 60)
        per_action = self.config.get("sim_action_steps_per_action", None)

        if per_action is not None:
            var_map = {
                "forward": slot.var_forward,
                "backward": slot.var_backward,
                "left": slot.var_left,
                "right": slot.var_right,
            }
            for name, steps in per_action.items():
                var = None
                for key, v in var_map.items():
                    if key in name:
                        var = v
                        break
                if var is not None:
                    slot.action_defs[name] = {
                        "var": var, "steps": int(steps), "label": name,
                    }
        else:
            base = action_steps
            slot.action_defs = {
                "move_forward": {
                    "var": slot.var_forward,
                    "steps": base * 2,
                    "label": "Moving forward",
                },
                "move_backward": {
                    "var": slot.var_backward,
                    "steps": base * 2,
                    "label": "Moving backward",
                },
                "rotate_left": {
                    "var": slot.var_left,
                    "steps": base,
                    "label": "Rotating left",
                },
                "rotate_right": {
                    "var": slot.var_right,
                    "steps": base,
                    "label": "Rotating right",
                },
            }

        print(
            f"  slot {slot.slot_id}: graph={cfg.graph_path}, "
            f"actions={sorted(slot.action_defs)}",
            flush=True,
        )

    def _setup_slot_proximity(self, slot: SlotState) -> None:
        # find robot body and target prims for one slot
        from pxr import Usd, UsdGeom, UsdPhysics
        import numpy as np

        cfg = slot.config

        robot_root = None
        for prim in self.stage.Traverse():
            # match by name and verify it's under the slot prefix
            prim_path = str(prim.GetPath())
            if (
                prim.GetName() == cfg.robot_prim_name
                and prim.IsA(UsdGeom.Xformable)
                and f"/{cfg.prefix}/" in prim_path
            ):
                robot_root = prim
            if (
                prim.GetName() == cfg.target_prim_name
                and prim.IsA(UsdGeom.Xformable)
                and f"/{cfg.prefix}/" in prim_path
            ):
                slot.target_prim_path = prim_path

        if robot_root is not None:
            for child in Usd.PrimRange(robot_root):
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    slot.robot_body_path = str(child.GetPath())
                    break

        if slot.target_prim_path is not None:
            xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            target_xform = xform_cache.GetLocalToWorldTransform(
                self.stage.GetPrimAtPath(slot.target_prim_path)
            )
            pos = target_xform.ExtractTranslation()
            slot.target_world_pos = np.array([pos[0], pos[1], pos[2]])

        slot.proximity_enabled = (
            slot.robot_body_path is not None
            and slot.target_world_pos is not None
        )
        print(
            f"  slot {slot.slot_id}: robot_body={slot.robot_body_path}, "
            f"target={slot.target_prim_path}, "
            f"proximity={'enabled' if slot.proximity_enabled else 'disabled'}",
            flush=True,
        )

    def _setup_slot_cameras(self, slot: SlotState) -> None:
        # initialize camera sensors for one slot
        from isaacsim.sensors.camera import Camera
        from pxr import UsdGeom

        cfg = slot.config
        for cam_name in cfg.camera_names:
            camera_prim = None
            base_name = cam_name.split("/")[-1]
            for prim in self.stage.Traverse():
                prim_path = str(prim.GetPath())
                if (
                    prim.GetName() == base_name
                    and prim.IsA(UsdGeom.Camera)
                    and f"/{cfg.prefix}/" in prim_path
                ):
                    camera_prim = prim
                    break

            if camera_prim is None:
                print(
                    f"  slot {slot.slot_id}: camera '{cam_name}' not found",
                    flush=True,
                )
                continue

            camera_path = str(camera_prim.GetPath())
            sensor_name = f"slot{slot.slot_id}_{base_name}"
            cam_sensor = Camera(
                prim_path=camera_path,
                resolution=(self.cam_width, self.cam_height),
                name=sensor_name,
            )
            cam_sensor.initialize()
            slot.cameras[base_name] = cam_sensor
            print(
                f"  slot {slot.slot_id}: camera {base_name} at {camera_path}",
                flush=True,
            )

        # warmup: run once for all slots at the end of full setup
        # (called by __init__ after all slots are set up)

    # -------------------------------------------------------------------
    # collision detection via PhysX contact reporting
    # -------------------------------------------------------------------

    def _setup_contact_reporting(self) -> None:
        """Enable PhysX contact reports on robot prims and subscribe."""
        print(
            f"R-COLL: robot_path_to_slot = {self._robot_path_to_slot}",
            flush=True,
        )
        try:
            from pxr import Usd, PhysxSchema

            # apply PhysxContactReportAPI to all robot body prims so PhysX
            # fires contact events for them
            for slot in self.slots:
                if not slot.robot_body_path:
                    continue
                robot_root_path = slot.robot_body_path.rsplit("/", 1)[0]
                robot_root = self.stage.GetPrimAtPath(robot_root_path)
                if not robot_root.IsValid():
                    print(
                        f"  slot {slot.slot_id}: robot root prim "
                        f"{robot_root_path} not valid -- skipping",
                        flush=True,
                    )
                    continue
                n_applied = 0
                for child in Usd.PrimRange(robot_root):
                    if not child.HasAPI(PhysxSchema.PhysxContactReportAPI):
                        PhysxSchema.PhysxContactReportAPI.Apply(child)
                    n_applied += 1
                print(
                    f"  slot {slot.slot_id}: contact reporting enabled on "
                    f"{robot_root_path} ({n_applied} prims)",
                    flush=True,
                )

            from omni.physx import get_physx_simulation_interface
            self._contact_sub = (
                get_physx_simulation_interface()
                .subscribe_contact_report_events(self._on_contact_report)
            )
            print("R-COLL: PhysX contact reporting active", flush=True)
        except Exception as e:
            self._contact_sub = None
            print(
                f"R-COLL: contact reporting unavailable "
                f"({type(e).__name__}: {e}); collision detection disabled",
                flush=True,
            )

    @staticmethod
    def _decode_actor_path(actor) -> str:
        """Decode a contact header actor field to a USD prim path string."""
        from pxr import PhysicsSchemaTools
        # actor is an encoded int pair; intToSdfPath returns an Sdf.Path
        return str(PhysicsSchemaTools.intToSdfPath(actor))

    def _on_contact_report(self, contact_headers, contact_data) -> None:
        """PhysX contact callback -- set collision flag for affected slots."""
        try:
            self._on_contact_report_inner(contact_headers)
        except Exception as e:
            if not hasattr(self, "_contact_error_logged"):
                self._contact_error_logged = True
                print(
                    f"R-COLL: callback error ({type(e).__name__}: {e})",
                    flush=True,
                )

    def _on_contact_report_inner(self, contact_headers) -> None:

        for header in contact_headers:
            actor0 = self._decode_actor_path(header.actor0)
            actor1 = self._decode_actor_path(header.actor1)

            # determine which slot this contact involves
            slot_id = None
            other_path = None
            for robot_prefix, sid in self._robot_path_to_slot.items():
                if actor0.startswith(robot_prefix):
                    slot_id = sid
                    other_path = actor1
                    break
                if actor1.startswith(robot_prefix):
                    slot_id = sid
                    other_path = actor0
                    break

            if slot_id is None:
                continue

            # filter out floor/ground contacts
            if any(name in other_path for name in self._floor_prim_names):
                continue

            self._collision_flags[slot_id] = True

    def warmup(self) -> None:
        # warm up all cameras across all slots
        import numpy as np

        print("R11b: warming up cameras...", flush=True)
        for i in range(120):
            self.world.step(render=True)

        # verify each camera returns data
        all_ready = True
        for slot in self.slots:
            for cam_name, cam_sensor in slot.cameras.items():
                rgba = cam_sensor.get_rgba()
                if rgba is None or not isinstance(rgba, np.ndarray):
                    print(
                        f"  WARNING: slot {slot.slot_id} '{cam_name}': "
                        f"no data after warmup",
                        flush=True,
                    )
                    all_ready = False
        status = "all cameras ready" if all_ready else "some cameras failed"
        print(f"R11b: warmup complete ({status})", flush=True)

    # -------------------------------------------------------------------
    # physics step
    # -------------------------------------------------------------------

    def step(self, category: str = "action") -> None:
        # advance simulation one frame (shared across all slots)
        if self.world is not None:
            self.world.step(render=True)
            # increment frame counter for all slots (shared physics)
            for slot in self.slots:
                slot.frame_counter[category] = (
                    slot.frame_counter.get(category, 0) + 1
                )

    # -------------------------------------------------------------------
    # camera images
    # -------------------------------------------------------------------

    def _placeholder_image(self):
        from PIL import Image
        return Image.new(
            "RGB", (self.cam_width, self.cam_height), (128, 128, 128)
        )

    def get_camera_images(self, slot_id: int) -> dict[str, Any]:
        # capture images from one slot's cameras
        import numpy as np
        from PIL import Image

        slot = self.slots[slot_id]
        for _ in range(len(slot.cameras) + 1):
            self.step(category="camera_flush")
        return self._read_cameras(slot)

    def get_all_camera_images(self) -> dict[int, dict[str, Any]]:
        # capture images from all slots
        # flush render for all cameras
        total_cameras = sum(len(s.cameras) for s in self.slots)
        for _ in range(total_cameras + 2):
            self.step(category="camera_flush")

        all_images: dict[int, dict[str, Any]] = {}
        for slot in self.slots:
            all_images[slot.slot_id] = self._read_cameras(slot)
        return all_images

    def _read_cameras(self, slot: "SlotState") -> dict[str, Any]:
        # read RGBA from each camera in a slot
        import numpy as np
        from PIL import Image

        images = {}
        for cam_name, cam_sensor in slot.cameras.items():
            try:
                rgba = cam_sensor.get_rgba()
                if (
                    rgba is not None
                    and isinstance(rgba, np.ndarray)
                    and rgba.size > 0
                ):
                    rgb = rgba[:, :, :3]
                    images[cam_name] = Image.fromarray(
                        rgb.astype(np.uint8), "RGB"
                    )
                else:
                    images[cam_name] = self._placeholder_image()
            except Exception:
                images[cam_name] = self._placeholder_image()
        return images

    # -------------------------------------------------------------------
    # action execution
    # -------------------------------------------------------------------

    def _set_variable(self, slot: SlotState, var: Any, state: bool) -> None:
        if var is not None:
            var.set(slot.graph_context, state)

    def execute_command(self, slot_id: int, command: str) -> str:
        # execute a command on one slot's robot
        slot = self.slots[slot_id]
        slot.reset_frame_counter()

        action_def = slot.action_defs.get(command)
        if action_def is None:
            return f"Unknown command: {command}"

        # clear collision flag before action
        self._collision_flags[slot_id] = False

        # record pose before action
        gt_before = self.get_ground_truth(slot_id)
        slot.last_before_pose = gt_before.get("robot_pose")

        # activate, step, deactivate
        var = action_def["var"]
        steps = action_def["steps"]
        label = action_def["label"]
        cprint(
            f"[SIM slot {slot_id}] {label} for {steps} steps",
            color=BLUE, flush=True,
        )
        self._set_variable(slot, var, True)
        for _ in range(steps):
            self.step()
        self._set_variable(slot, var, False)

        # settle check
        settle_cfg = self.config.get("settle", {}) or {}
        if settle_cfg.get("enabled", False):
            self._wait_for_settle(slot, settle_cfg)

        # read collision flag (covers action frames + settle frames)
        slot.last_collision_detected = self._collision_flags[slot_id]

        # record pose after action
        gt_after = self.get_ground_truth(slot_id)
        slot.last_after_pose = gt_after.get("robot_pose")
        slot.last_action_magnitude = self._compute_magnitude(
            slot.last_before_pose, slot.last_after_pose, steps
        )

        slot.step_count += 1
        return label

    def _wait_for_settle(
        self, slot: SlotState, settle_cfg: dict[str, Any]
    ) -> None:
        # M6: wait for one slot's robot to settle
        from pxr import UsdPhysics

        linear_thresh = settle_cfg.get("linear_threshold", 0.01)
        angular_thresh = settle_cfg.get("angular_threshold", 0.01)
        max_frames = settle_cfg.get("max_frames", 120)

        if not slot.robot_body_path:
            return

        robot_prim = self.stage.GetPrimAtPath(slot.robot_body_path)
        if not robot_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return

        settled = False
        for _ in range(max_frames):
            self.step(category="settle")
            lin_vel_attr = robot_prim.GetAttribute("physics:velocity")
            ang_vel_attr = robot_prim.GetAttribute("physics:angularVelocity")
            lin_vel = lin_vel_attr.Get() if lin_vel_attr else None
            ang_vel = ang_vel_attr.Get() if ang_vel_attr else None
            if lin_vel is not None and ang_vel is not None:
                lin_speed = float(sum(v * v for v in lin_vel) ** 0.5)
                ang_speed = float(sum(v * v for v in ang_vel) ** 0.5)
                if lin_speed < linear_thresh and ang_speed < angular_thresh:
                    settled = True
                    break

        slot.last_settle_status = "settled" if settled else "timeout"

    def _compute_magnitude(
        self,
        before_pose: dict[str, Any] | None,
        after_pose: dict[str, Any] | None,
        action_frames: int,
    ) -> dict[str, float] | None:
        # R10: compute physical displacement and rotation
        if before_pose is None or after_pose is None:
            return None
        bp = before_pose["position"]
        ap = after_pose["position"]
        dx = ap["x"] - bp["x"]
        dy = ap["y"] - bp["y"]
        linear_m = math.sqrt(dx * dx + dy * dy)

        def _yaw(q: dict[str, float]) -> float:
            siny = 2.0 * (q["w"] * q["z"] + q["x"] * q["y"])
            cosy = 1.0 - 2.0 * (q["y"] * q["y"] + q["z"] * q["z"])
            return math.atan2(siny, cosy)

        d_yaw = _yaw(after_pose["orientation_quat"]) - _yaw(
            before_pose["orientation_quat"]
        )
        d_yaw = (d_yaw + math.pi) % (2 * math.pi) - math.pi

        return {
            "linear_m": round(linear_m, 4),
            "angular_deg": round(math.degrees(d_yaw), 2),
            "sim_frames": action_frames,
        }

    # -------------------------------------------------------------------
    # ground truth
    # -------------------------------------------------------------------

    def get_ground_truth(self, slot_id: int) -> dict[str, Any]:
        # R6: read robot, target, and landmark poses for one slot
        from pxr import Usd, UsdGeom, UsdPhysics
        import numpy as np

        slot = self.slots[slot_id]
        gt: dict[str, Any] = {}
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        # robot pose and velocity
        if slot.robot_body_path:
            robot_prim = self.stage.GetPrimAtPath(slot.robot_body_path)
            xform = xform_cache.GetLocalToWorldTransform(robot_prim)
            pos = xform.ExtractTranslation()
            rot = xform.ExtractRotationQuat()
            gt["robot_pose"] = {
                "position": {
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "z": float(pos[2]),
                },
                "orientation_quat": {
                    "w": float(rot.GetReal()),
                    "x": float(rot.GetImaginary()[0]),
                    "y": float(rot.GetImaginary()[1]),
                    "z": float(rot.GetImaginary()[2]),
                },
            }
            lin_attr = robot_prim.GetAttribute("physics:velocity")
            ang_attr = robot_prim.GetAttribute("physics:angularVelocity")
            lin_vel = lin_attr.Get() if lin_attr else None
            ang_vel = ang_attr.Get() if ang_attr else None
            gt["robot_velocity"] = {
                "linear": (
                    {
                        "x": float(lin_vel[0]),
                        "y": float(lin_vel[1]),
                        "z": float(lin_vel[2]),
                    }
                    if lin_vel is not None
                    else None
                ),
                "angular": (
                    {
                        "x": float(ang_vel[0]),
                        "y": float(ang_vel[1]),
                        "z": float(ang_vel[2]),
                    }
                    if ang_vel is not None
                    else None
                ),
            }
        else:
            gt["robot_pose"] = None
            gt["robot_velocity"] = None

        # target pose
        if slot.target_prim_path:
            target_prim = self.stage.GetPrimAtPath(slot.target_prim_path)
            xform = xform_cache.GetLocalToWorldTransform(target_prim)
            pos = xform.ExtractTranslation()
            rot = xform.ExtractRotationQuat()
            gt["target_pose"] = {
                "position": {
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "z": float(pos[2]),
                },
                "orientation_quat": {
                    "w": float(rot.GetReal()),
                    "x": float(rot.GetImaginary()[0]),
                    "y": float(rot.GetImaginary()[1]),
                    "z": float(rot.GetImaginary()[2]),
                },
            }
        else:
            gt["target_pose"] = None

        # landmark poses
        gt["landmark_poses"] = {}
        for label, prim_path in slot.config.landmark_prims.items():
            prim = self.stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                xform = xform_cache.GetLocalToWorldTransform(prim)
                pos = xform.ExtractTranslation()
                gt["landmark_poses"][label] = {
                    "position": {
                        "x": float(pos[0]),
                        "y": float(pos[1]),
                        "z": float(pos[2]),
                    },
                    "prim_path": prim_path,
                }

        # warehouse bounding box (computed once, then cached)
        if not hasattr(slot, "_warehouse_bbox"):
            slot._warehouse_bbox = self._compute_warehouse_bbox(slot)
        gt["warehouse_bbox"] = slot._warehouse_bbox

        # distance
        gt["distance_to_target"] = self.get_distance_to_target(slot_id)
        gt["settle_status"] = slot.last_settle_status
        gt["collision_detected"] = slot.last_collision_detected

        return gt

    def _compute_warehouse_bbox(self, slot: "SlotState") -> dict | None:
        # compute the XY bounding box of the warehouse environment for a slot
        from pxr import Usd, UsdGeom, Gf

        # the warehouse lives under /{prefix}/Environment/warehouse
        warehouse_path = f"/{slot.config.prefix}/Environment/warehouse"
        warehouse_prim = self.stage.GetPrimAtPath(warehouse_path)
        if not warehouse_prim.IsValid():
            # single-slot (non-batched) layout
            warehouse_prim = self.stage.GetPrimAtPath("/Environment/warehouse")
        if not warehouse_prim.IsValid():
            return None

        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
        )
        total_bbox = Gf.BBox3d()
        for prim in Usd.PrimRange(warehouse_prim):
            if prim.IsA(UsdGeom.Mesh):
                bbox = bbox_cache.ComputeWorldBound(prim)
                total_bbox = Gf.BBox3d.Combine(total_bbox, bbox)

        rng = total_bbox.ComputeAlignedRange()
        if rng.IsEmpty():
            return None

        mn = rng.GetMin()
        mx = rng.GetMax()
        return {
            "min": {"x": float(mn[0]), "y": float(mn[1]), "z": float(mn[2])},
            "max": {"x": float(mx[0]), "y": float(mx[1]), "z": float(mx[2])},
        }

    def get_obstacle_zones(self, slot_id: int = 0) -> list[dict[str, float]]:
        # return ground-level obstacle bounding boxes in slot-local coords
        from pxr import Usd, UsdGeom

        slot = self.slots[slot_id]
        x_offset = slot.origin_offset.get("x", 0.0)

        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
        )

        # roots to scan: /slot_X/World and /slot_X/Environment/warehouse
        roots = []
        for sub in ("World", "Environment/warehouse"):
            path = f"/{slot.config.prefix}/{sub}"
            prim = self.stage.GetPrimAtPath(path)
            if prim.IsValid():
                roots.append(prim)
            # fallback for non-batched layout
            path_nb = f"/{sub}"
            prim_nb = self.stage.GetPrimAtPath(path_nb)
            if prim_nb.IsValid() and prim_nb not in roots:
                roots.append(prim_nb)

        zones: list[dict[str, float]] = []
        seen_paths: set[str] = set()

        # non-obstacle prim name fragments to skip
        _SKIP_NAMES = (
            "Environment",      # top-level environment container
            "warehouse",        # container prim for entire warehouse
            "GroundPlane",      # ground collision plane (huge bbox)
            "SM_floor",         # floor tiles
            "FloorDecal",       # painted floor markings
            "WallA",            # wall panels
            "SM_Ceiling",       # ceiling panels
            "SM_Light",         # light fixtures
            "RectLight",        # rect area lights
            "DistantLight",     # distant lights
            "Camera",           # cameras
            "FireExtinguisher",  # target object (handled by min_spawn_distance)
            "PillarPartA_9M",   # 9m pillar beams (structural, span full rows)
        )

        # maximum XY extent (m) for a single obstacle; anything larger is
        # a structural/container prim that slipped through the name filter
        _MAX_OBSTACLE_SIZE = 5.0

        for root in roots:
            for prim in Usd.PrimRange(root):
                ppath = str(prim.GetPath())
                if ppath in seen_paths:
                    continue

                # skip the root prims themselves
                if prim == root:
                    continue

                # skip non-geometric or deeply nested prims
                if not prim.IsA(UsdGeom.Xformable):
                    continue
                depth = ppath.count("/")
                if depth < 2 or depth > 5:
                    continue
                if any(s in ppath for s in ("/Graphs/", "/Render/", "/Looks/")):
                    continue

                # skip non-obstacle geometry by name
                prim_name = prim.GetName()
                if any(skip in prim_name for skip in _SKIP_NAMES):
                    continue

                try:
                    bbox = bbox_cache.ComputeWorldBound(prim)
                    rng = bbox.ComputeAlignedRange()
                    if rng.IsEmpty():
                        continue
                except Exception:
                    continue

                mn = rng.GetMin()
                mx = rng.GetMax()

                # ground-level filter: skip objects whose base is above 0.5 m
                if mn[2] > 0.5:
                    continue

                cx = (float(mn[0]) + float(mx[0])) / 2.0 - x_offset
                cy = (float(mn[1]) + float(mx[1])) / 2.0
                sx = float(mx[0]) - float(mn[0])
                sy = float(mx[1]) - float(mn[1])

                # skip tiny objects (< 0.05 m in both dims)
                if sx < 0.05 and sy < 0.05:
                    continue

                # skip oversized bboxes (structural/container prims)
                if sx > _MAX_OBSTACLE_SIZE or sy > _MAX_OBSTACLE_SIZE:
                    logger.info(
                        "get_obstacle_zones: skipping oversized prim %s "
                        "(%.1f x %.1f m)", ppath, sx, sy,
                    )
                    continue

                zones.append({"x": cx, "y": cy, "size_x": sx, "size_y": sy})
                seen_paths.add(ppath)

        # deduplicate zones with identical coordinates
        unique: list[dict[str, float]] = []
        seen_coords: set[tuple[float, ...]] = set()
        for z in zones:
            key = (round(z["x"], 3), round(z["y"], 3),
                   round(z["size_x"], 3), round(z["size_y"], 3))
            if key not in seen_coords:
                seen_coords.add(key)
                unique.append(z)

        cprint(
            f"get_obstacle_zones: found {len(unique)} ground-level zones "
            f"({len(zones)} before dedup)",
            color=GRAY,
            flush=True,
        )
        for z in unique:
            logger.info(
                "  zone: x=%.2f y=%.2f size=%.2f x %.2f",
                z["x"], z["y"], z["size_x"], z["size_y"],
            )
        return unique

    def get_distance_to_target(self, slot_id: int) -> float | None:
        # compute distance from robot to target for one slot
        from pxr import Usd, UsdGeom
        import numpy as np

        slot = self.slots[slot_id]
        if not slot.proximity_enabled:
            return None

        robot_prim = self.stage.GetPrimAtPath(slot.robot_body_path)
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        robot_xform = xform_cache.GetLocalToWorldTransform(robot_prim)
        pos = robot_xform.ExtractTranslation()
        robot_world_pos = np.array([pos[0], pos[1], pos[2]])
        return float(np.linalg.norm(robot_world_pos - slot.target_world_pos))

    # -------------------------------------------------------------------
    # state reset
    # -------------------------------------------------------------------

    @staticmethod
    def _teleport_xformable(prim, position, orient_quat_dict) -> None:
        # set translation and orientation on a prim, matching existing precision
        from pxr import Gf, UsdGeom

        xformable = UsdGeom.Xformable(prim)

        # detect existing orient precision before clearing
        orient_prec = UsdGeom.XformOp.PrecisionDouble  # default
        orient_attr = prim.GetAttribute("xformOp:orient")
        if orient_attr and orient_attr.IsValid():
            type_name = str(orient_attr.GetTypeName())
            if "quatf" in type_name:
                orient_prec = UsdGeom.XformOp.PrecisionFloat

        # preserve existing scale (value + precision) before clearing
        existing_scale = None
        scale_prec = UsdGeom.XformOp.PrecisionFloat  # default
        scale_attr = prim.GetAttribute("xformOp:scale")
        if scale_attr and scale_attr.IsValid():
            existing_scale = scale_attr.Get()
            type_name = str(scale_attr.GetTypeName())
            if "double" in type_name:
                scale_prec = UsdGeom.XformOp.PrecisionDouble

        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp().Set(position)

        q = orient_quat_dict
        if orient_prec == UsdGeom.XformOp.PrecisionFloat:
            xformable.AddOrientOp(
                precision=UsdGeom.XformOp.PrecisionFloat,
            ).Set(
                Gf.Quatf(
                    float(q["w"]),
                    Gf.Vec3f(float(q["x"]), float(q["y"]), float(q["z"])),
                )
            )
        else:
            xformable.AddOrientOp(
                precision=UsdGeom.XformOp.PrecisionDouble,
            ).Set(
                Gf.Quatd(q["w"], Gf.Vec3d(q["x"], q["y"], q["z"]))
            )

        # re-apply scale if the prim originally had one
        if existing_scale is not None:
            xformable.AddScaleOp(precision=scale_prec).Set(existing_scale)

    def reset_state(
        self,
        slot_id: int,
        robot_pose: dict[str, Any] | None = None,
        target_pose: dict[str, Any] | None = None,
    ) -> None:
        # R8: teleport one slot's robot and/or target;
        # poses are in slot-local coordinates
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        import numpy as np

        slot = self.slots[slot_id]

        # pause physics so that PhysX re-reads USD transforms on resume
        self.world.pause()

        if robot_pose is not None and slot.robot_body_path:
            prim = self.stage.GetPrimAtPath(slot.robot_body_path)
            pos = robot_pose["position"]
            q = robot_pose["orientation_quat"]
            self._teleport_xformable(
                prim,
                Gf.Vec3d(pos["x"], pos["y"], pos["z"]),
                q,
            )
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.GetAttribute("physics:velocity").Set(
                    Gf.Vec3f(0, 0, 0)
                )
                prim.GetAttribute("physics:angularVelocity").Set(
                    Gf.Vec3f(0, 0, 0)
                )

        if target_pose is not None and slot.target_prim_path:
            prim = self.stage.GetPrimAtPath(slot.target_prim_path)
            pos = target_pose["position"]
            q = target_pose["orientation_quat"]
            self._teleport_xformable(
                prim,
                Gf.Vec3d(pos["x"], pos["y"], pos["z"]),
                q,
            )
            # read back world position (includes slot root offset)
            xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            world_xform = xform_cache.GetLocalToWorldTransform(prim)
            wpos = world_xform.ExtractTranslation()
            slot.target_world_pos = np.array([wpos[0], wpos[1], wpos[2]])

        # resume physics; PhysX picks up the new transforms
        self.world.play()

        slot.reset_episode()

        # let physics settle after teleport
        for _ in range(10):
            self.step()

    def get_robot_position_str(self, slot_id: int) -> str:
        # human-readable robot position for one slot
        gt = self.get_ground_truth(slot_id)
        rp = gt.get("robot_pose")
        if rp is None:
            return "Position tracking not available."
        pos = rp["position"]
        # report in slot-local coordinates
        offset = self.slots[slot_id].origin_offset
        return (
            f"x={pos['x'] - offset['x']:.2f}, "
            f"y={pos['y'] - offset['y']:.2f}, "
            f"z={pos['z'] - offset['z']:.2f}"
        )

    def get_frame_counts(self, slot_id: int) -> dict[str, int]:
        # R7: return frame counter for one slot
        return dict(self.slots[slot_id].frame_counter)

    def get_action_names(self) -> list[str]:
        # R10: valid action names (same for all slots)
        if self.slots:
            return sorted(self.slots[0].action_defs)
        return []

    # -------------------------------------------------------------------
    # inference delay
    # -------------------------------------------------------------------

    def apply_inference_delay(self, slot_id: int) -> None:
        # R7: advance simulation for inference delay (per-slot counter)
        delay_cfg = self.config.get("sim_delay", {}) or {}
        mode = delay_cfg.get("mode", "zero")
        if mode == "zero":
            return
        elif mode == "fixed":
            n_frames = int(delay_cfg.get("frames", 0))
        elif mode == "scaled_latency":
            scale = float(delay_cfg.get("scale", 1.0))
            dt = float(self.config.get("sim_physics_dt", 1.0 / 60.0))
            measured_s = getattr(self, "_last_inference_wall_s", None) or 0.0
            n_frames = int((measured_s * scale) / dt)
        else:
            return
        if n_frames > 0:
            for _ in range(n_frames):
                self.step(category="delay")

    # -------------------------------------------------------------------
    # lifecycle
    # -------------------------------------------------------------------

    def close(self) -> None:
        print("R11b: Closing Isaac Sim...", flush=True)
        self._contact_sub = None
        if self.simulation_app is not None:
            self.simulation_app.close()
            self.simulation_app = None
        print("R11b: Isaac Sim closed", flush=True)
