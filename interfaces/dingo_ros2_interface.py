# -*- coding: ascii -*-

# talks to the Dingo DO100 through the Foxglove SDK websocket server the
# robot exposes on port 8765 (subprotocol "foxglove.sdk.v1") instead of
# ROS 2 DDS; as of 2026-08-30 the robot's Fast DDS never completes
# endpoint discovery with the laptop's CycloneDDS (SEDP livelock), and
# the laptop's Humble Fast DDS cannot parse the robot's Jazzy discovery
# data, so DDS is unusable from this machine; the websocket carries the
# same CDR-encoded ROS messages over TCP: camera frames in, cmd_vel out

import asyncio
from color_print import cprint, BLUE, GRAY
import cv2
import json
import numpy as np
from PIL import Image
import struct
import threading
import time
from typing import Any
import websockets

# server -> client binary opcode for a message on a subscribed channel:
# opcode(1) subscriptionId(u32) receiveTimestamp(u64) payload
_SERVER_MSG_DATA = 0x01
# client -> server binary opcode for a message on an advertised client
# channel: opcode(1) channelId(u32) payload
_CLIENT_MSG_DATA = 0x01
_CMD_VEL_CHANNEL_ID = 1

# fill colour of the frame handed out while a camera has no data
PLACEHOLDER_GRAY = (128, 128, 128)


class _CdrReader:
    # minimal XCDR1 little-endian reader, offsets relative to the start
    # of the serialized body (after the 4-byte encapsulation header)
    def __init__(self, payload: bytes) -> None:
        if payload[:2] not in (b"\x00\x01", b"\x00\x03"):
            raise ValueError(f"unsupported CDR encapsulation {payload[:2].hex()}")
        self.buf = payload[4:]
        self.off = 0

    def _align(self, n: int) -> None:
        self.off = (self.off + n - 1) // n * n

    def bytes_seq(self) -> bytes:
        n = self.uint32()
        v = self.buf[self.off : self.off + n]
        self.off += n
        return v

    def skip_header(self) -> None:
        self.uint32()  # stamp.sec
        self.uint32()  # stamp.nanosec
        self.string()  # frame_id

    def string(self) -> str:
        n = self.uint32()  # length including NUL terminator
        v = self.buf[self.off : self.off + n - 1].decode(errors="replace")
        self.off += n
        return v

    def uint32(self) -> int:
        self._align(4)
        v = struct.unpack_from("<I", self.buf, self.off)[0]
        self.off += 4
        return v

    def uint8(self) -> int:
        v = self.buf[self.off]
        self.off += 1
        return v


def _twist_stamped_cdr(linear_x: float, angular_z: float, frame_id: str) -> bytes:
    now = time.time()
    sec = int(now)
    nsec = int((now - sec) * 1e9)
    fid = frame_id.encode() + b"\x00"
    body = struct.pack("<iI", sec, nsec)
    body += struct.pack("<I", len(fid)) + fid
    body += b"\x00" * (-len(body) % 8)  # align doubles to 8
    body += struct.pack("<6d", linear_x, 0.0, 0.0, 0.0, 0.0, angular_z)
    return b"\x00\x01\x00\x00" + body


class DingoROS2Interface:

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.task_completed = False
        self.current_images: dict[str, Image.Image] = dict()
        self._frame_lock = threading.Lock()
        # cam name -> (CDR payload, arrival time); decoded lazily so the
        # websocket thread never spends time in jpeg decode
        self._latest_buffers: dict[str, bytes] = dict()
        self._frame_times: dict[str, float] = dict()
        self._decoded_at: dict[str, float] = dict()
        self._decoded_frames: dict[str, np.ndarray] = dict()
        self._warned_encodings: set[str] = set()

        # read configurable parameters from config
        self.server_url = config.get("ros2_foxglove_url", "ws://192.168.0.112:8765")
        self.cmd_vel_topic = config.get("ros2_cmd_vel_topic", "/cmd_vel")
        self.linear_speed = config.get("ros2_linear_speed", 0.3)
        self.angular_speed = config.get("ros2_angular_speed", 0.3)
        self.action_duration = config.get("ros2_action_duration", 2.0)
        # per-type durations; fall back to the shared action duration
        self.linear_duration = config.get("ros2_linear_duration", self.action_duration)
        self.angular_duration = config.get(
            "ros2_angular_duration", self.action_duration
        )
        self.command_rate = config.get("ros2_command_rate", 20)
        self.camera_topics = config.get("ros2_camera_topics", dict())
        self.fresh_frame_timeout = config.get("ros2_fresh_frame_timeout", 5.0)
        self._frame_id = config.get("ros2_frame_id", "base_link")

        self._topic_to_cam = {t: c for c, t in self.camera_topics.items()}
        self._sub_to_cam: dict[int, str] = dict()
        self._running = True
        self._connected = threading.Event()
        self._ws = None

        # the websocket client lives on its own asyncio loop and thread
        self._loop = asyncio.new_event_loop()
        self._ws_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._ws_thread.start()

        cprint(
            f"[Foxglove] Connecting to {self.server_url} "
            f"(cmd_vel on {self.cmd_vel_topic})",
            color=BLUE,
            flush=True,
        )
        if not self._connected.wait(timeout=15.0):
            raise RuntimeError(
                f"could not connect to Foxglove server at {self.server_url}"
            )

        # wait for first camera frame and populate current_images
        self._wait_for_cameras()
        self.get_camera_images()

        print("Dingo ROS2 interface initialized", flush=True)

    def _decode_frame(self, cam_name: str, payload: bytes) -> np.ndarray | None:
        # runs on the caller thread, never on the websocket thread
        reader = _CdrReader(payload)
        topic = self.camera_topics[cam_name]
        if "compressed" in topic.lower():
            # sensor_msgs/CompressedImage: header, format, data
            reader.skip_header()
            reader.string()  # format
            buf = np.frombuffer(reader.bytes_seq(), dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is None:
                return None
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # sensor_msgs/Image: header, height, width, encoding,
        # is_bigendian, step, data
        reader.skip_header()
        height = reader.uint32()
        width = reader.uint32()
        encoding = reader.string().lower()
        reader.uint8()  # is_bigendian
        step = reader.uint32()
        data = reader.bytes_seq()

        if encoding in ("rgb8", "bgr8"):
            channels = 3
        elif encoding in ("rgba8", "bgra8"):
            channels = 4
        elif encoding in ("mono8",):
            channels = 1
        else:
            if encoding not in self._warned_encodings:
                self._warned_encodings.add(encoding)
                print(
                    f"Warning: unknown image encoding '{encoding}' from "
                    f"'{cam_name}', assuming 3 channels",
                    flush=True,
                )
            channels = 3  # fallback

        # respect the row stride (step may include padding)
        frame = (
            np.frombuffer(data, dtype=np.uint8)
            .reshape(height, step)[:, : width * channels]
            .reshape(height, width, channels)
        )
        if "bgr" in encoding:
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGRA2RGB if channels == 4 else cv2.COLOR_BGR2RGB,
            )
        elif channels == 4:
            frame = frame[:, :, :3]  # drop alpha
        elif channels == 1:
            frame = np.repeat(frame, 3, axis=2)
        return frame

    async def _handle_message(self, ws: Any, msg: bytes | str) -> None:
        # runs on the websocket thread
        if isinstance(msg, bytes):
            if msg and msg[0] == _SERVER_MSG_DATA and len(msg) >= 13:
                sub_id = struct.unpack_from("<I", msg, 1)[0]
                cam = self._sub_to_cam.get(sub_id)
                if cam is not None:
                    with self._frame_lock:
                        self._latest_buffers[cam] = msg[13:]
                        self._frame_times[cam] = time.time()
            return

        data = json.loads(msg)
        op = data.get("op")
        if op == "advertise":
            subs = list()
            for ch in data.get("channels", list()):
                cam = self._topic_to_cam.get(ch.get("topic"))
                if cam is not None and cam not in self._sub_to_cam.values():
                    sub_id = len(self._sub_to_cam) + 1
                    self._sub_to_cam[sub_id] = cam
                    subs.append({"id": sub_id, "channelId": ch["id"]})
                    cprint(
                        f"[Foxglove] Subscribed to {ch['topic']} as '{cam}'",
                        color=GRAY,
                        flush=True,
                    )
            if subs:
                await ws.send(json.dumps({"op": "subscribe", "subscriptions": subs}))
        elif op == "status":
            print(f"[Foxglove] server status: {data}", flush=True)

    def _publish_twist(self, linear_x: float, angular_z: float) -> None:
        # runs on the caller thread; hands the frame to the websocket loop
        ws = self._ws
        if ws is None:
            raise ConnectionError("Foxglove server not connected")
        frame = (
            bytes([_CLIENT_MSG_DATA])
            + struct.pack("<I", _CMD_VEL_CHANNEL_ID)
            + _twist_stamped_cdr(linear_x, angular_z, self._frame_id)
        )
        fut = asyncio.run_coroutine_threadsafe(ws.send(frame), self._loop)
        fut.result(timeout=2.0)

    def _run_loop(self) -> None:
        # entry point of the websocket thread
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._ws_main())
        finally:
            self._loop.close()

    def _wait_for_cameras(self) -> None:
        if not self.camera_topics:
            print("Warning: no camera topics configured", flush=True)
            return

        timeout = 15.0
        start = time.time()
        while time.time() - start < timeout:
            with self._frame_lock:
                got = set(self._latest_buffers.keys())
            if got >= set(self.camera_topics.keys()):
                print(
                    f"All {len(self.camera_topics)} camera(s) receiving frames",
                    flush=True,
                )
                return
            time.sleep(0.2)
        missing = set(self.camera_topics.keys()) - got
        print(
            f"Warning: timed out waiting for cameras: {missing}",
            flush=True,
        )

    def _wait_for_fresh_frames(self, after: float) -> None:
        # block until every camera has a frame newer than `after`, bounded
        # by fresh_frame_timeout; stale cameras keep their last frame
        if not self.camera_topics:
            return

        deadline = time.time() + self.fresh_frame_timeout
        while time.time() < deadline:
            with self._frame_lock:
                stale = [
                    cam
                    for cam in self.camera_topics
                    if self._frame_times.get(cam, 0.0) <= after
                ]
            if not stale:
                return
            time.sleep(0.05)
        print(
            f"Warning: timed out waiting for fresh frames from {stale}; "
            "using last available frames",
            flush=True,
        )

    async def _ws_main(self) -> None:
        # runs on the websocket thread; reconnects until close() clears
        # _running
        while self._running:
            try:
                async with websockets.connect(
                    self.server_url,
                    subprotocols=["foxglove.sdk.v1"],
                    max_size=None,
                    open_timeout=10,
                    ping_interval=10,
                    ping_timeout=10,
                ) as ws:
                    self._ws = ws
                    self._sub_to_cam.clear()
                    await ws.send(
                        json.dumps(
                            {
                                "op": "advertise",
                                "channels": [
                                    {
                                        "id": _CMD_VEL_CHANNEL_ID,
                                        "topic": self.cmd_vel_topic,
                                        "encoding": "cdr",
                                        "schemaName": "geometry_msgs/msg/TwistStamped",
                                    }
                                ],
                            }
                        )
                    )
                    self._connected.set()
                    async for msg in ws:
                        await self._handle_message(ws, msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                if self._running:
                    print(
                        f"Warning: Foxglove connection lost ({e}); reconnecting...",
                        flush=True,
                    )
            finally:
                self._connected.clear()
                self._ws = None
            if self._running:
                await asyncio.sleep(1.0)

    def close(self) -> None:
        print("Closing Dingo ROS2 interface...", flush=True)

        # send zero velocity to stop the robot
        try:
            self._publish_twist(0.0, 0.0)
        except Exception as e:
            print(f"Warning: failed to send stop command: {e}", flush=True)

        self._running = False
        ws = self._ws
        if ws is not None:
            try:
                asyncio.run_coroutine_threadsafe(ws.close(), self._loop).result(
                    timeout=5.0
                )
            except Exception:
                pass
        self._ws_thread.join(timeout=5.0)

        print("Dingo ROS2 interface closed", flush=True)

    def execute_command(self, command: str) -> str:
        if command == "task_complete":
            cprint(
                "[Foxglove] Task complete signaled by VLM",
                color=BLUE,
                flush=True,
            )
            self.task_completed = True
            return "Task complete"

        # map command string to linear and angular velocity
        linear_x = 0.0
        angular_z = 0.0

        if command == "move_forward":
            linear_x = self.linear_speed
            duration = self.linear_duration
            label = "Moving forward"
        elif command == "move_backward":
            linear_x = -self.linear_speed
            duration = self.linear_duration
            label = "Moving backward"
        elif command == "rotate_left":
            angular_z = self.angular_speed
            duration = self.angular_duration
            label = "Rotating left"
        elif command == "rotate_right":
            angular_z = -self.angular_speed
            duration = self.angular_duration
            label = "Rotating right"
        else:
            cprint(
                f"[Foxglove] Unknown command: {command}",
                color=BLUE,
                flush=True,
            )
            return f"Unknown command: {command}"

        cprint(
            f"[Foxglove] {label} (duration={duration}s)",
            color=BLUE,
            flush=True,
        )
        cprint(
            f"[Foxglove] Publishing TwistStamped on '{self.cmd_vel_topic}': "
            f"linear.x={linear_x}, angular.z={angular_z}",
            color=BLUE,
            flush=True,
        )

        # publish velocity for the configured duration
        interval = 1.0 / self.command_rate
        n_published = 0
        n_failed = 0
        end_time = time.time() + duration
        while time.time() < end_time:
            try:
                self._publish_twist(linear_x, angular_z)
                n_published += 1
            except Exception:
                n_failed += 1
            time.sleep(interval)

        # stop the robot
        try:
            self._publish_twist(0.0, 0.0)
        except Exception as e:
            print(f"Warning: failed to send stop command: {e}", flush=True)
        if n_failed:
            print(
                f"Warning: {n_failed} of {n_published + n_failed} command "
                "messages failed to send (connection drop?)",
                flush=True,
            )
        cprint(
            f"[Foxglove] Published {n_published} msgs, then stop "
            "(linear.x=0, angular.z=0)",
            color=BLUE,
            flush=True,
        )

        # wait for frames captured after the robot has stopped moving;
        # keeps the last frames as a fallback instead of clearing them
        self._wait_for_fresh_frames(after=time.time())

        return label

    def get_camera_images(self) -> dict[str, Image.Image]:
        # decode the newest buffer per camera (cached by arrival time)
        with self._frame_lock:
            pending = {
                cam: (buf, self._frame_times[cam])
                for cam, buf in self._latest_buffers.items()
                if self._decoded_at.get(cam) != self._frame_times[cam]
            }
        for cam, (buf, ts) in pending.items():
            try:
                frame = self._decode_frame(cam, buf)
            except Exception as e:
                print(
                    f"Warning: failed to decode frame from '{cam}': {e}",
                    flush=True,
                )
                continue
            if frame is not None:
                self._decoded_frames[cam] = frame
                self._decoded_at[cam] = ts

        images = dict()
        for cam_name, frame in self._decoded_frames.items():
            images[cam_name] = Image.fromarray(frame, "RGB")

        # fill in placeholders for any cameras with no frame yet
        for cam_name in self.camera_topics:
            if cam_name not in images:
                images[cam_name] = Image.new("RGB", (640, 480), PLACEHOLDER_GRAY)
                cprint(
                    f"[Foxglove] No frame from '{cam_name}' yet",
                    color=GRAY,
                    flush=True,
                )

        self.current_images = images
        return images
