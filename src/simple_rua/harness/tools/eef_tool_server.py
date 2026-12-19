"""Tool server for the release interface: extends the base `ToolServer` without changing it."""

from __future__ import annotations

import json
from typing import Any

from simple_rua.harness.tools.tool_server import ID_ARGS, ToolServer, _strip_quotes, coerce

ARRAY_LEN: dict[str, int] = {"box": 4}  # 'points' has variable even length 2..16; all other arrays have length 3


def lenient_coerce(schema: dict, value: Any, where: str) -> tuple[Any, str | None]:
    """Lenient argument coercion adding boolean support on top of frozen `coerce`."""
    if schema.get("type") == "boolean":
        if isinstance(value, bool):
            return value, None
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value), None
        if isinstance(value, str):
            s = _strip_quotes(value).lower()
            if s in ("true", "1", "yes"):
                return True, None
            if s in ("false", "0", "no"):
                return False, None
        return value, f"{where} must be a boolean (true or false), got {json.dumps(value)}"
    return coerce(schema, value, where)


class EEFToolServer(ToolServer):
    """ToolServer supporting the end-effector tool schemas (`zoom(cam)`, batch `locate`, `check_pose`, `move_to`, `move_by`)."""

    def check_args(self, name: str, args: dict) -> tuple[dict, str | None, str]:
        params = self.contract.params(name)
        props = params.get("properties") or {}
        args = {k: v for k, v in args.items() if v is not None}
        unknown = sorted(set(args) - set(props))
        if unknown:
            takes = ", ".join(props) or "no arguments"
            return args, f"unknown argument(s) {', '.join(unknown)}; {name} takes {takes}", "schema"
        missing = [k for k in params.get("required") or [] if k not in args]
        if missing:
            return args, f"missing required argument(s) {', '.join(missing)}; {name} takes {', '.join(props)}", "schema"
        clean: dict[str, Any] = {}
        for k, v in args.items():
            if k == "points" and isinstance(v, list) and v and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in v):
                v = [coord for pair in v for coord in pair]
            clean[k], err = lenient_coerce(props[k], v, k)
            if err:
                return args, err, "schema"
            if props[k].get("type") == "array":
                if k == "points":
                    if len(clean[k]) < 2 or len(clean[k]) > 16 or len(clean[k]) % 2 != 0:
                        return args, f"points must have an even count of 2..16 numbers [x1, y1, ...], got {len(clean[k])}", "schema"
                else:
                    want = ARRAY_LEN.get(k, 3)
                    if len(clean[k]) != want:
                        return args, f"{k} must have {want} numbers, got {len(clean[k])}", "schema"
        cams = self.contract.profile.cameras
        if isinstance(clean.get("cam"), str) and clean["cam"] not in cams:
            hit = [c for c in cams if c.lower() == clean["cam"].lower()]
            clean["cam"] = hit[0] if hit else clean["cam"]
        err = self._rules(name, clean)
        return clean, err, "rule" if err else ""

    def _rules(self, name: str, a: dict) -> str | None:
        prof = self.contract.profile
        cams = prof.cameras
        if "cam" in a and a["cam"] not in cams:
            return f"cam '{a['cam']}' is not a camera of this robot; cameras: {', '.join(cams)}"
        for k in ID_ARGS:
            if k in a:
                ids = self._known_ids()
                if a[k] not in ids:
                    listed = ", ".join(f"#{i}" for i in sorted(ids)) or "none"
                    return f"{k}={a[k]} was never issued; ids issued in this episode: {listed}"

        if name == "zoom":
            if "id" in a and "box" in a:
                return "give at most one of id or box (not both)"
            if "id" not in a and "box" not in a and "cam" not in a:
                return f"give id, box+cam, or cam alone (for full view); cameras: {', '.join(cams)}"
            if "box" in a:
                if "cam" not in a:
                    return f"cam is required with box; cameras: {', '.join(cams)}"
                x0, y0, x1, y1 = a["box"]
                if not all(0 <= v <= 1000 for v in a["box"]):
                    return "box values must be within 0..1000"
                if not (x0 < x1 and y0 < y1):
                    return "box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1"

        if name == "locate":
            has_pts = "points" in a
            has_xy = ("x" in a) or ("y" in a)
            if has_pts and has_xy:
                return "pass either (x, y) or points=[x1, y1, ...], not both"
            if not has_pts:
                if "x" not in a or "y" not in a:
                    return "give both x and y, or pass points=[x1, y1, ...]"
                for k in ("x", "y"):
                    if not 0 <= a[k] <= 1000:
                        return f"{k}={a[k]:g} is outside 0..1000"
            else:
                for i, v in enumerate(a["points"]):
                    if not 0 <= v <= 1000:
                        return f"points[{i}]={v:g} is outside 0..1000"

        if name in ("check_pose", "move_to"):
            if "rpy_deg" in a and ("point_dir" in a or "close_dir" in a):
                return "pass either rpy_deg or point_dir/close_dir, not both"
            if "opening_cm" in a and not (0.0 <= a["opening_cm"] <= prof.gripper_aperture_cm + 0.5):
                return f"opening_cm={a['opening_cm']:g} is outside [0, {prof.gripper_aperture_cm:g}]"

        if name == "move_by":
            dx, dr = a.get("delta_xyz_cm"), a.get("delta_rpy_deg")
            if not any(abs(v) > 0 for v in (dx or []) + (dr or [])):
                return "give a non-zero delta_xyz_cm or delta_rpy_deg"
            if a.get("arm") == "both":
                if a.get("compliant"):
                    return "compliant=true is supported for one arm at a time, not arm=both"
                if a.get("frame", "table") != "table" or any(abs(v) > 0 for v in a.get("delta_rpy_deg") or []):
                    return "arm=both takes only delta_xyz_cm with frame=table"
                if not any(abs(v) > 0 for v in a.get("delta_xyz_cm") or []):
                    return "arm=both needs a non-zero delta_xyz_cm"

        if name == "wait" and not 0 < a["seconds"] <= prof.wait_max_s:
            return f"seconds={a['seconds']:g} is outside (0, {prof.wait_max_s:g}]"

        return None


