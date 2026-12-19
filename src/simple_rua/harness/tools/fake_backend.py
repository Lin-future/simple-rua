"""Deterministic in-memory backend for tests, loop smoke runs and MCP debugging (no simulator, no GPU).

Scene: three detected objects (bowl #1, mug #2, plate #3); the hidden goal is "mug on plate".  Every action costs a
fixed number of steps; ``script`` overrides the next receipts of a tool (a ToolReceipt, a callable(**kwargs) ->
ToolReceipt, or an Exception instance that is raised to simulate a crash).  ``snapshot_judge_trace`` /
``judge_for_reward_only`` return simulator-style data (body names, poses, the marker SIMTRUTH) that must never reach a
receipt or a message.  Receipts follow the v2 grammar (ToolReceipt.format_text).
"""

from __future__ import annotations

import struct
import zlib
from typing import Any

from simple_rua.harness.types import (
    EmbodimentProfile,
    ImagePayload,
    OpeningObservation,
    PANDA_LIBERO_PROFILE,
    ToolReceipt,
    fmt_xyz,
    hand_line,
)

STEP_COST = {"grasp": 60, "place": 50, "drag": 40, "move_to": 25, "move_by": 15, "gripper": 8, "home": 30, "wait": 20}
SIM_NAMES = {1: "akita_black_bowl_1", 2: "white_mug_SIMTRUTH_1", 3: "plate_1"}
HOME = ((44.3, 1.0, 27.1), (0.0, 87.0, 17.0))


def png(width: int, height: int, seed: int) -> bytes:
    """A small deterministic RGB PNG (stdlib only)."""
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            row += bytes(((x * 7 + seed * 31) % 256, (y * 5 + seed * 17) % 256, ((x + y) * 3 + seed * 11) % 256))
        rows.append(bytes(row))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + \
        chunk(b"IEND", b"")


ROWS = {
    1: "#1: bowl (0.81) | centre=(55.0, 10.0, 4.0) ±0.4 cm | size=(12.0, 12.0, 5.0) cm | yaw=0 | tilt=0 | 1 views",
    2: "#2: mug (0.77) | centre=(60.0, -12.0, 5.0) ±0.4 cm | size=(8.0, 8.0, 10.0) cm | yaw=30 | tilt=0 | 1 views",
    3: "#3: plate (0.90) | centre=(48.0, 20.0, 1.0) ±0.4 cm | size=(16.0, 16.0, 2.0) cm | yaw=0 | tilt=0 | 1 views",
}


class FakeBackend:
    def __init__(self, profile: EmbodimentProfile = PANDA_LIBERO_PROFILE, *, image_side: int = 64,
                 script: dict[str, list] | None = None):
        self._profile = profile
        self.image_side = int(image_side)
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls: list[tuple[str, dict]] = []
        self._budget = profile.default_step_budget
        self._used = 0
        self.task = ""
        self.closed = False
        self.tier = profile.tier
        self._reset_state()

    def _reset_state(self) -> None:
        self.pose = {a: [list(HOME[0]), list(HOME[1])] for a in self._profile.arms}
        self.opening = {a: 8.0 for a in self._profile.arms}
        self.held_rec = {a: "none" for a in self._profile.arms}
        self.placed_on: dict[int, int] = {}
        self.parts: dict[int, list[str]] = {}
        self.ids = {1, 2, 3}

    # ------------------------------------------------------------------ protocol
    @property
    def profile(self) -> EmbodimentProfile:
        return self._profile

    @property
    def steps_used(self) -> int:
        return self._used

    @property
    def steps_left(self) -> int:
        return max(0, self._budget - self._used)

    def set_tier(self, tier: str) -> None:
        self.tier = tier

    def _img(self, tag: str, salt: int) -> ImagePayload:
        s = self.image_side
        return ImagePayload(png(s, s, salt), s, s, tag=tag)

    def known_ids(self) -> set[int]:
        return set(self.ids)

    def known_parts(self, obj_id: int) -> list[str]:
        return list(self.parts.get(int(obj_id), []))

    def held(self, arm: str | None = None) -> str:
        return self.held_rec[arm or self._profile.default_arm]

    def hand_lines(self, first_arm: str | None = None) -> list[str]:
        arms = list(self._profile.arms)
        if first_arm in arms:
            arms.remove(first_arm)
            arms.insert(0, first_arm)
        label = (lambda a: a) if self._profile.is_bimanual else (lambda a: "")
        return [hand_line(label(a), self.pose[a][0], self.pose[a][1], self.opening[a], self._profile.opening_tag,
                          self.held_rec[a]) for a in arms]

    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> OpeningObservation:
        self.task, self._used = task, 0
        self._reset_state()
        self._budget = int(step_budget or self._profile.default_step_budget)
        images = [self._img(cam, i + 1) for i, cam in enumerate(self._profile.cameras)] + [self._img("perceive", 9)]
        return OpeningObservation(task=task, instruction="put the mug on the plate", seed=int(seed),
                                  init_state=int(seed), step_budget=self._budget, steps_left=self.steps_left,
                                  perceive_table_text="\n".join(ROWS.values()), objects=[], images=images,
                                  camera_notes="agentview: on the far side of the table, facing the robot; image right "
                                               "= +y, image down = +x; wrist: on the wrist, looks along the fingers",
                                  hand_lines="\n".join(self.hand_lines()))

    # ------------------------------------------------------------------ helpers
    def _scripted(self, name: str, kwargs: dict) -> ToolReceipt | None:
        self.calls.append((name, dict(kwargs)))
        queue = self.script.get(name)
        if not queue:
            return None
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        rc = item(**kwargs) if callable(item) else item
        self._used = min(self._budget, self._used + int(rc.steps_used))
        return rc

    def _arms(self, arm: str | None) -> list[str]:
        return list(self._profile.arms) if arm == "both" else [arm or self._profile.default_arm]

    def _act(self, name: str, reason: str, arm: str | None, *, chosen: list[str] | None = None,
             measured: list[str] | None = None) -> ToolReceipt:
        arm = None if arm == "both" else (arm or self._profile.default_arm)
        cost = STEP_COST[name]
        if self.steps_left < cost:
            used = self.steps_left
            self._used += used
            return ToolReceipt(tool=name, code="STEP_BUDGET", reason="the step budget ran out during the motion",
                               hand_lines=self.hand_lines(arm), steps_used=used)
        self._used += cost
        return ToolReceipt(tool=name, code="DONE", reason=reason, chosen=list(chosen or []),
                           hand_lines=self.hand_lines(arm), measured=measured,
                           unobserved=[] if measured is not None else None, steps_used=cost)

    # ------------------------------------------------------------------ perception (no motion)
    def perceive(self, target: str | None = None, cam: str | None = None) -> ToolReceipt:
        rc = self._scripted("perceive", {"target": target, "cam": cam})
        if rc:
            return rc
        return ToolReceipt(tool="perceive", code="DONE", reason=f"{len(ROWS)} objects, all cameras combined",
                           rows=list(ROWS.values()), images=[self._img("perceive", 10 + len(self.calls))])

    def zoom(self, *, id: int | None = None, box: list[float] | None = None, cam: str | None = None) -> ToolReceipt:
        rc = self._scripted("zoom", {"id": id, "box": box, "cam": cam})
        if rc:
            return rc
        what = f"#{id}" if id is not None else f"box {fmt_xyz(box, 0)}"
        return ToolReceipt(tool="zoom", code="DONE", reason=f"crop of {cam or 'agentview'} around {what}",
                           images=[self._img("zoom", 20 + len(self.calls))])

    def locate(self, *, cam: str, x: float, y: float) -> ToolReceipt:
        rc = self._scripted("locate", {"cam": cam, "x": x, "y": y})
        if rc:
            return rc
        new = max(self.ids) + 1
        self.ids.add(new)
        return ToolReceipt(tool="locate", code="DONE", reason=f"point at ({x:g}, {y:g}) in {cam}",
                           rows=[f"point=(50.0, 1.0, 3.0) ±0.5 cm | on #{new} object (0.50), new id | surface faces up "
                                 f"| 1 views"], images=[self._img("locate", 30 + len(self.calls))])

    def measure(self, *, id: int, what: str, ref: int | None = None) -> ToolReceipt:
        rc = self._scripted("measure", {"id": id, "what": what, "ref": ref})
        if rc:
            return rc
        if what == "handles":
            self.parts[id] = [p for p in self.parts.get(id, []) if p[0] != "h"] + ["h1", "h2"]
            rows = [f"#{id}.h1: centre=(57.9, -23.8, 3.7) ±0.5 cm | size=8.0 x 1.0 cm | bar level, heading 90 deg | "
                    f"sticks out toward (-1.00, 0.00, 0.00) | 1 views",
                    f"#{id}.h2: centre=(57.9, -23.8, 10.5) ±0.5 cm | size=8.0 x 1.0 cm | bar level, heading 90 deg | "
                    f"sticks out toward (-1.00, 0.00, 0.00) | 1 views"]
        elif what == "surfaces":
            self.parts[id] = [p for p in self.parts.get(id, []) if p[0] != "s"] + ["s1"]
            rows = [f"#{id}.s1: centre=(48.0, 20.0, 2.0) ±0.4 cm | size=14.0 x 14.0 cm | tilt=1 ±2 deg, downhill toward "
                    f"heading 0 deg | 1 views"]
        else:
            rows = [f"#{id}: box=(8.0, 8.0, 10.0) ±0.4 cm | long axis: heading 30 deg, tilt 0 deg | solid | narrowest "
                    f"width for the fingers: from above 7.5 cm, from the side 8.0 cm | 1 views"]
        return ToolReceipt(tool="measure", code="DONE", reason=f"#{id} {what}", rows=rows,
                           images=[self._img("measure", 40 + len(self.calls))])

    # ------------------------------------------------------------------ actions
    def move_to(self, *, xyz_cm: list[float], rpy_deg: list[float] | None = None, arm: str | None = None) -> ToolReceipt:
        rc = self._scripted("move_to", {"xyz_cm": xyz_cm, "rpy_deg": rpy_deg, "arm": arm})
        if rc:
            return rc
        a = arm or self._profile.default_arm
        self.pose[a][0] = list(xyz_cm)
        if rpy_deg is not None:
            self.pose[a][1] = list(rpy_deg)
        return self._act("move_to", f"reached {fmt_xyz(xyz_cm)}", a)

    def move_by(self, *, delta_xyz_cm: list[float] | None = None, delta_rpy_deg: list[float] | None = None,
                frame: str = "table", arm: str | None = None) -> ToolReceipt:
        rc = self._scripted("move_by", {"delta_xyz_cm": delta_xyz_cm, "delta_rpy_deg": delta_rpy_deg, "arm": arm})
        if rc:
            return rc
        for a in self._arms(arm):
            for k, d in enumerate(delta_xyz_cm or [0, 0, 0]):
                self.pose[a][0][k] += d
        d = delta_xyz_cm or [0.0, 0.0, 0.0]
        return self._act("move_by", f"moved {fmt_xyz(d)} of {fmt_xyz(d)} cm", arm)

    def gripper(self, *, action: str, arm: str | None = None) -> ToolReceipt:
        rc = self._scripted("gripper", {"action": action, "arm": arm})
        if rc:
            return rc
        before = self.opening[self._arms(arm)[0]]
        for a in self._arms(arm):
            self.opening[a] = 8.0 if action == "open" else 0.0
            if action == "open":
                if self.held_rec[a].startswith("#"):
                    self.placed_on[int(self.held_rec[a][1:].split(".")[0])] = 3
                self.held_rec[a] = "none"
        verb = "opened" if action == "open" else "closed"
        after = 8.0 if action == "open" else 0.0
        return self._act("gripper", f"{verb} from {before:.1f} to {after:.1f} cm", arm)

    def home(self, *, arm: str | None = None) -> ToolReceipt:
        rc = self._scripted("home", {"arm": arm})
        if rc:
            return rc
        for a in self._arms(arm):
            self.pose[a] = [list(HOME[0]), list(HOME[1])]
        return self._act("home", "the arm is at its start pose", arm)

    def wait(self, *, seconds: float) -> ToolReceipt:
        return self._scripted("wait", {"seconds": seconds}) or self._act("wait", f"{seconds:.1f} s passed", None)

    def grasp(self, *, id: int | None = None, part: str | None = None, xyz_cm: list[float] | None = None,
              pitch_deg: float | None = None, yaw_deg: float | None = None, lift_cm: float | None = None,
              arm: str | None = None) -> ToolReceipt:
        rc = self._scripted("grasp", {"id": id, "part": part, "xyz_cm": xyz_cm, "arm": arm})
        if rc:
            return rc
        a = arm or self._profile.default_arm
        self.opening[a] = 4.1
        self.held_rec[a] = f"#{id}" + (f".{part}" if part else "") if id is not None else "something"
        self.placed_on.pop(id or -1, None)
        chosen = [] if pitch_deg is not None else ["pitch_deg=90", "yaw_deg=30"]
        return self._act("grasp", "closed on something 4.1 cm wide at (60.0, -12.0, 5.0); lifted 8.0 cm", a,
                         chosen=chosen, measured=[f"#{id} centre=(60.0, -12.0, 13.0) ±0.5 cm, moved=(0.0, 0.0, 8.0) cm "
                                                  f"(1 views: agentview)"])

    def place(self, *, to_id: int | None = None, to_part: str | None = None, to_xyz_cm: list[float] | None = None,
              orient: str | None = None, yaw_deg: float | None = None, arm: str | None = None) -> ToolReceipt:
        rc = self._scripted("place", {"to_id": to_id, "to_part": to_part, "to_xyz_cm": to_xyz_cm, "arm": arm})
        if rc:
            return rc
        a = arm or self._profile.default_arm
        if self.held_rec[a] == "none":
            return ToolReceipt(tool="place", code="NOT_HOLDING", reason="the hand holds nothing; the hand did not "
                               "move", hand_lines=self.hand_lines(a))
        obj = int(self.held_rec[a][1:].split(".")[0]) if self.held_rec[a].startswith("#") else None
        if obj is not None and to_id is not None:
            self.placed_on[obj] = to_id
        self.held_rec[a] = "none"
        self.opening[a] = 8.0
        return self._act("place", "lowered until contact at hand z=9.6; opened to 8.0 cm; backed away 10.0 cm upward",
                         a, measured=[f"#{obj} centre=(48.1, 19.8, 5.0) ±0.5 cm, tilt=1 ±3 deg, still=0.0 cm in 1.0 s; "
                                      f"vs #{to_id}: offset=(0.1, -0.2) cm of (8.0, 8.0), gap=0.1 ±0.5 cm, overlap=100% "
                                      f"(1 views: agentview)"])

    def drag(self, *, delta_xyz_cm: list[float] | None = None, delta_rpy_deg: list[float] | None = None,
             frame: str = "table", arm: str | None = None) -> ToolReceipt:
        rc = self._scripted("drag", {"delta_xyz_cm": delta_xyz_cm, "delta_rpy_deg": delta_rpy_deg, "arm": arm})
        if rc:
            return rc
        return self._act("drag", "path straight along (-1.00, 0.00, 0.00); travelled 13.0 of 14.0 cm, then the part "
                                 "stopped; grip kept", arm)

    # ------------------------------------------------------------------ judge side (offline only)
    def _success(self) -> bool:
        return self.placed_on.get(2) == 3 and all(h == "none" for h in self.held_rec.values())

    def judge_for_reward_only(self, *, strict_settle: bool = True) -> dict[str, Any]:
        ok = self._success()
        return {"schema": "simple_rua.strict_audit/v2", "definition": "settled-v1 (frozen 2026-11-22)", "runner": "fake",
                "strict_mode": bool(strict_settle), "settle_steps_run": 10, "settle_action": [0.0] * 7,
                "final_check_success": ok, "native_success": ok, "final_gripper_width_m": 0.079,
                "final_max_obj_linvel_mps": 0.0, "final_max_obj_angvel_rps": 0.0, "actor_steps": self._used,
                "step_limit": self._budget}

    def snapshot_judge_trace(self, event_tag: str) -> dict[str, Any]:
        h = self.held_rec[self._profile.default_arm]
        held = SIM_NAMES.get(int(h[1:].split(".")[0])) if h.startswith("#") else None
        return {"held_body": held, "held_kind": "object" if held else None, "gripper_width_m": 0.079,
                "obj_poses": {SIM_NAMES[i]: [0.5, 0.1, 0.02] for i in SIM_NAMES},
                "goal": {"predicates": [{"pred": "on", "args": [SIM_NAMES[2], SIM_NAMES[3]],
                                         "value": self._success()}], "all_sat": self._success()},
                "frame": "arm", "fake_tag": event_tag}

    def close(self) -> None:
        self.closed = True
