"""Native Tacview 2.2 plain-text ACMI (.txt.acmi) exporter for SEAD missions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

REF_LAT = 43.0
REF_LON = 41.5
M_PER_DEG_LAT = 111320.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(REF_LAT))


def _enu_to_lla(pos: Any) -> tuple[float, float, float]:
    lon = REF_LON + float(pos[0]) / M_PER_DEG_LON
    lat = REF_LAT + float(pos[1]) / M_PER_DEG_LAT
    alt = max(0.0, float(pos[2]))
    return lon, lat, alt


def _yaw_deg(vx: float, vy: float) -> float:
    return (90.0 - math.degrees(math.atan2(vy, vx))) % 360.0


def export_acmi(trajectory: dict[str, Any], output_path: str | Path) -> Path:
    """Export a recorded SEAD trajectory dictionary to a valid Tacview 2.2 `.txt.acmi` file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-06-01T08:00:00Z",
        f"0,Title={trajectory.get('title', 'SEAD Mission')}",
    ]
    declared: set[str] = set()
    alive_prev: set[str] = set()

    for frame in trajectory.get("frames", []):
        lines.append(f"#{float(frame['t']):.2f}")
        alive_now: set[str] = set()

        for m in frame.get("munitions", []):
            if not m["alive"]:
                continue
            oid = f"1{int(m['uid']):02X}"
            alive_now.add(oid)
            lon, lat, alt = _enu_to_lla(m["pos"])
            vx, vy, vz = float(m["vel"][0]), float(m["vel"][1]), float(m["vel"][2])
            yaw = _yaw_deg(vx, vy)
            pitch = math.degrees(math.atan2(vz, max(1e-3, math.hypot(vx, vy))))
            if oid not in declared:
                declared.add(oid)
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|0.0|{pitch:.1f}|{yaw:.1f},Type=Air+Drone,Color=Blue,Name={m['name']}")
            else:
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|0.0|{pitch:.1f}|{yaw:.1f}")

        for r in frame.get("radars", []):
            if not r["alive"]:
                continue
            oid = f"2{int(r['uid']):02X}"
            alive_now.add(oid)
            lon, lat, alt = _enu_to_lla(r["pos"])
            if oid not in declared:
                declared.add(oid)
                col = "Orange" if r["is_decoy"] else ("Red" if r["is_hvt"] else "Red")
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f},Type=Ground+AntiAircraft,Color={col},Name={r['name']}")
            else:
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}")

        for s in frame.get("sams", []):
            oid = f"3{int(s['uid']):04X}"
            alive_now.add(oid)
            lon, lat, alt = _enu_to_lla(s["pos"])
            vx, vy, vz = float(s["vel"][0]), float(s["vel"][1]), float(s["vel"][2])
            yaw = _yaw_deg(vx, vy)
            pitch = math.degrees(math.atan2(vz, max(1e-3, math.hypot(vx, vy))))
            if oid not in declared:
                declared.add(oid)
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|0.0|{pitch:.1f}|{yaw:.1f},Type=Weapon+Missile,Color=Red,Name={s['name']}")
            else:
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|0.0|{pitch:.1f}|{yaw:.1f}")

        for gone in sorted(alive_prev - alive_now):
            lines.append(f"-{gone}")
        alive_prev = alive_now

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
