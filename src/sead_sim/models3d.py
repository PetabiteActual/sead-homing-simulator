"""Procedural lit 3D meshes for SEAD munitions, SAM interceptors, and Eastern IADS radars.

All meshes return float32 arrays of shape `(N, 9)` with columns:
`(x, y, z, nx, ny, nz, r, g, b)` in a right-handed local frame (`+X` forward, `+Y` left, `+Z` up).
"""

from __future__ import annotations

import math

import numpy as np

RGB = tuple[float, float, float]


def _tri(a: np.ndarray, b: np.ndarray, c: np.ndarray, col: RGB) -> list[list[float]]:
    n = np.cross(b - a, c - a)
    nl = float(np.linalg.norm(n))
    if nl < 1e-8:
        return []
    n = n / nl
    cr, cg, cb = col
    return [
        [float(a[0]), float(a[1]), float(a[2]), float(n[0]), float(n[1]), float(n[2]), cr, cg, cb],
        [float(b[0]), float(b[1]), float(b[2]), float(n[0]), float(n[1]), float(n[2]), cr, cg, cb],
        [float(c[0]), float(c[1]), float(c[2]), float(n[0]), float(n[1]), float(n[2]), cr, cg, cb],
    ]


def _quad(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, col: RGB) -> list[list[float]]:
    out = _tri(a, b, c, col)
    out.extend(_tri(a, c, d, col))
    return out


def _box(center: tuple[float, float, float], size: tuple[float, float, float], col: RGB) -> np.ndarray:
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    p000 = np.array([cx - hx, cy - hy, cz - hz], dtype=np.float32)
    p100 = np.array([cx + hx, cy - hy, cz - hz], dtype=np.float32)
    p110 = np.array([cx + hx, cy + hy, cz - hz], dtype=np.float32)
    p010 = np.array([cx - hx, cy + hy, cz - hz], dtype=np.float32)
    p001 = np.array([cx - hx, cy - hy, cz + hz], dtype=np.float32)
    p101 = np.array([cx + hx, cy - hy, cz + hz], dtype=np.float32)
    p111 = np.array([cx + hx, cy + hy, cz + hz], dtype=np.float32)
    p011 = np.array([cx - hx, cy + hy, cz + hz], dtype=np.float32)
    verts: list[list[float]] = []
    verts.extend(_quad(p001, p101, p111, p011, col))  # +Z top
    verts.extend(_quad(p010, p110, p100, p000, col))  # -Z bottom
    verts.extend(_quad(p100, p110, p111, p101, col))  # +X front
    verts.extend(_quad(p010, p000, p001, p011, col))  # -X back
    verts.extend(_quad(p110, p010, p011, p111, col))  # +Y left
    verts.extend(_quad(p000, p100, p101, p001, col))  # -Y right
    return np.array(verts, dtype=np.float32)


def _frustum(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    col: RGB,
    sides: int = 8,
    cap_start: bool = True,
    cap_end: bool = True,
) -> np.ndarray:
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return np.zeros((0, 9), dtype=np.float32)
    d = axis / length
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(d[2])) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(ref, d)
    u = u / max(float(np.linalg.norm(u)), 1e-6)
    v = np.cross(d, u)

    ring0 = []
    ring1 = []
    for i in range(sides):
        ang = 2.0 * math.pi * i / sides
        ca, sa = math.cos(ang), math.sin(ang)
        rad = ca * u + sa * v
        ring0.append(a + rad * r0)
        ring1.append(b + rad * r1)

    verts: list[list[float]] = []
    for i in range(sides):
        j = (i + 1) % sides
        if r0 > 1e-5 and r1 > 1e-5:
            verts.extend(_quad(ring0[i], ring0[j], ring1[j], ring1[i], col))
        elif r1 <= 1e-5:
            verts.extend(_tri(ring0[i], ring0[j], b, col))
        else:
            verts.extend(_tri(a, ring1[j], ring1[i], col))
    if cap_start and r0 > 1e-5:
        for i in range(sides):
            j = (i + 1) % sides
            verts.extend(_tri(a, ring0[j], ring0[i], col))
    if cap_end and r1 > 1e-5:
        for i in range(sides):
            j = (i + 1) % sides
            verts.extend(_tri(b, ring1[i], ring1[j], col))
    return np.array(verts, dtype=np.float32)


def _plate_poly(pts_xy: list[tuple[float, float]], z_center: float, thickness: float, col: RGB) -> np.ndarray:
    """Extrude a convex XY polygon symmetrically along Z."""
    hz = thickness * 0.5
    top = [np.array([x, y, z_center + hz], dtype=np.float32) for x, y in pts_xy]
    bot = [np.array([x, y, z_center - hz], dtype=np.float32) for x, y in pts_xy]
    n = len(pts_xy)
    verts: list[list[float]] = []
    for i in range(1, n - 1):
        verts.extend(_tri(top[0], top[i], top[i + 1], col))
        verts.extend(_tri(bot[0], bot[i + 1], bot[i], col))
    for i in range(n):
        j = (i + 1) % n
        verts.extend(_quad(bot[i], bot[j], top[j], top[i], col))
    return np.array(verts, dtype=np.float32)


def _plate_xz(pts_xz: list[tuple[float, float]], y_center: float, thickness: float, col: RGB) -> np.ndarray:
    """Extrude a convex XZ polygon symmetrically along Y (vertical fins)."""
    hy = thickness * 0.5
    left = [np.array([x, y_center + hy, z], dtype=np.float32) for x, z in pts_xz]
    right = [np.array([x, y_center - hy, z], dtype=np.float32) for x, z in pts_xz]
    n = len(pts_xz)
    verts: list[list[float]] = []
    for i in range(1, n - 1):
        verts.extend(_tri(left[0], left[i + 1], left[i], col))
        verts.extend(_tri(right[0], right[i], right[i + 1], col))
    for i in range(n):
        j = (i + 1) % n
        verts.extend(_quad(right[i], right[j], left[j], left[i], col))
    return np.array(verts, dtype=np.float32)


def _merge(parts: list[np.ndarray]) -> np.ndarray:
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        return np.zeros((0, 9), dtype=np.float32)
    return np.concatenate(non_empty, axis=0).astype(np.float32)


def _rotate_local_z(mesh: np.ndarray, yaw_rad: float) -> np.ndarray:
    if abs(yaw_rad) < 1e-6 or len(mesh) == 0:
        return mesh
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    out = mesh.copy()
    out[:, :3] = out[:, :3] @ rot.T
    out[:, 3:6] = out[:, 3:6] @ rot.T
    return out


def _tilt_local_y(mesh: np.ndarray, pitch_rad: float) -> np.ndarray:
    if abs(pitch_rad) < 1e-6 or len(mesh) == 0:
        return mesh
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    # Positive angle tilts +X nose UP toward +Z
    rot = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float32)
    out = mesh.copy()
    out[:, :3] = out[:, :3] @ rot.T
    out[:, 3:6] = out[:, 3:6] @ rot.T
    return out


def _translate_local(mesh: np.ndarray, offset: tuple[float, float, float]) -> np.ndarray:
    out = mesh.copy()
    out[:, 0] += offset[0]
    out[:, 1] += offset[1]
    out[:, 2] += offset[2]
    return out


def transform_mesh(
    mesh: np.ndarray,
    pos_km: np.ndarray,
    fwd: np.ndarray | None = None,
    up: np.ndarray | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Transform local `(N, 9)` mesh into world space with proper orthonormal basis."""
    if len(mesh) == 0:
        return mesh
    if fwd is None:
        basis = np.eye(3, dtype=np.float32)
    else:
        fx = np.asarray(fwd, dtype=np.float32)
        fx = fx / max(float(np.linalg.norm(fx)), 1e-6)
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if up is None else np.asarray(up, dtype=np.float32)
        if abs(float(np.dot(fx, up_ref))) > 0.96:
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        left = np.cross(up_ref, fx)
        left = left / max(float(np.linalg.norm(left)), 1e-6)
        uz = np.cross(fx, left)
        basis = np.column_stack([fx, left, uz]).astype(np.float32)

    out = mesh.copy()
    out[:, :3] = (out[:, :3] * float(scale)) @ basis.T + np.asarray(pos_km, dtype=np.float32)
    out[:, 3:6] = out[:, 3:6] @ basis.T
    return out


# ---------------------------------------------------------------------------
# Munition & SAM interceptor meshes
# ---------------------------------------------------------------------------

def mesh_harop(accent_rgb: RGB = (0.18, 0.56, 0.96)) -> np.ndarray:
    """Harop-class loitering munition: cylindrical pod, EO/IR nose, delta wing, canards, twin fins."""
    body: RGB = (0.86, 0.89, 0.92)
    dark: RGB = (0.14, 0.16, 0.20)
    wing: RGB = (0.76, 0.80, 0.85)
    parts = [
        _frustum((-0.62, 0.0, 0.0), (0.48, 0.0, 0.0), 0.10, 0.11, body, sides=8),
        _frustum((0.48, 0.0, 0.0), (0.72, 0.0, 0.0), 0.11, 0.04, dark, sides=8),   # EO/IR turret nose
        _frustum((-0.62, 0.0, 0.0), (-0.74, 0.0, 0.0), 0.07, 0.02, dark, sides=6),  # pusher spinner
        # Rear pusher prop blades
        _box((-0.71, 0.0, 0.0), (0.02, 0.42, 0.05), dark),
        # Main cropped delta wing
        _plate_poly([(0.22, 0.0), (-0.54, 0.88), (-0.64, 0.88), (-0.64, -0.88), (-0.54, -0.88)], 0.0, 0.045, wing),
        # Wing accent stripes
        _plate_poly([(-0.36, 0.62), (-0.52, 0.80), (-0.58, 0.80), (-0.58, 0.58)], 0.026, 0.015, accent_rgb),
        _plate_poly([(-0.36, -0.62), (-0.58, -0.58), (-0.58, -0.80), (-0.52, -0.80)], 0.026, 0.015, accent_rgb),
        # Forward canards
        _plate_poly([(0.44, 0.0), (0.28, 0.34), (0.20, 0.34), (0.20, -0.34), (0.28, -0.34)], 0.02, 0.03, accent_rgb),
        # Twin vertical wingtip fins
        _plate_xz([(-0.42, 0.0), (-0.64, 0.0), (-0.68, 0.28), (-0.56, 0.28)], 0.84, 0.032, accent_rgb),
        _plate_xz([(-0.42, 0.0), (-0.64, 0.0), (-0.68, 0.28), (-0.56, 0.28)], -0.84, 0.032, accent_rgb),
    ]
    return _merge(parts)


def mesh_aargm_er(burning: bool = True) -> np.ndarray:
    """AGM-88G AARGM-ER supersonic ARM with dorsal strakes, cropped fins, and exhaust plume."""
    body: RGB = (0.90, 0.92, 0.94)
    nose: RGB = (0.96, 0.96, 0.97)
    fin: RGB = (0.30, 0.34, 0.40)
    band: RGB = (0.16, 0.58, 0.96)
    parts = [
        _frustum((-0.82, 0.0, 0.0), (0.48, 0.0, 0.0), 0.11, 0.11, body, sides=8),
        _frustum((0.48, 0.0, 0.0), (0.96, 0.0, 0.0), 0.11, 0.00, nose, sides=8),
        _frustum((0.22, 0.0, 0.0), (0.34, 0.0, 0.0), 0.115, 0.115, band, sides=8),
        # Dorsal/lateral low-drag strakes
        _plate_poly([(0.34, 0.0), (-0.42, 0.24), (-0.68, 0.24), (-0.68, -0.24), (-0.42, -0.24)], 0.0, 0.03, fin),
        _plate_xz([(0.34, 0.0), (-0.68, 0.0), (-0.68, 0.22), (-0.42, 0.22)], 0.0, 0.03, fin),
        # Cruciform tail fins
        _plate_poly([(-0.56, 0.0), (-0.82, 0.44), (-0.88, 0.44), (-0.88, -0.44), (-0.82, -0.44)], 0.0, 0.032, fin),
        _plate_xz([(-0.56, 0.0), (-0.82, 0.0), (-0.88, 0.44), (-0.88, -0.44)], 0.0, 0.032, fin),
    ]
    if burning:
        parts.append(_frustum((-0.82, 0.0, 0.0), (-1.58, 0.0, 0.0), 0.095, 0.01, (1.0, 0.56, 0.12), sides=8))
        parts.append(_frustum((-0.82, 0.0, 0.0), (-1.22, 0.0, 0.0), 0.065, 0.005, (1.0, 0.92, 0.45), sides=6))
    return _merge(parts)


def mesh_sam(name: str, burning: bool = True) -> np.ndarray:
    """Class-differentiated SAM interceptor (48N6, 9M317MA Buk, 9M331 Tor)."""
    upper = name.upper()
    if "48N6" in upper:
        s = 1.25
        body, fin = (0.86, 0.88, 0.90), (0.78, 0.18, 0.18)
        wing_span = 0.28
        mid_wing = False
    elif "9M317" in upper or "BUK" in upper:
        s = 1.0
        body, fin = (0.90, 0.91, 0.92), (0.85, 0.28, 0.14)
        wing_span = 0.42
        mid_wing = True
    elif "9M336" in upper or "VERBA" in upper:
        s = 0.58
        body, fin = (0.34, 0.40, 0.28), (0.95, 0.70, 0.16)
        wing_span = 0.24
        mid_wing = False
    else:
        s = 0.78
        body, fin = (0.82, 0.86, 0.82), (0.92, 0.34, 0.10)
        wing_span = 0.32
        mid_wing = False

    parts = [
        _frustum((-0.72 * s, 0.0, 0.0), (0.48 * s, 0.0, 0.0), 0.095 * s, 0.095 * s, body, sides=8),
        _frustum((0.48 * s, 0.0, 0.0), (0.85 * s, 0.0, 0.0), 0.095 * s, 0.00, fin, sides=8),
        # Tail fins
        _plate_poly([(-0.46 * s, 0.0), (-0.72 * s, wing_span * s), (-0.78 * s, wing_span * s), (-0.78 * s, -wing_span * s), (-0.72 * s, -wing_span * s)], 0.0, 0.03 * s, fin),
        _plate_xz([(-0.46 * s, 0.0), (-0.72 * s, 0.0), (-0.78 * s, wing_span * s), (-0.78 * s, -wing_span * s)], 0.0, 0.03 * s, fin),
    ]
    if mid_wing:
        # Iconic long cruciform wings of 9M317MA / Buk
        parts.append(_plate_poly([(0.22 * s, 0.0), (-0.30 * s, 0.34 * s), (-0.36 * s, 0.34 * s), (-0.36 * s, -0.34 * s), (-0.30 * s, -0.34 * s)], 0.0, 0.028 * s, body))
        parts.append(_plate_xz([(0.22 * s, 0.0), (-0.30 * s, 0.0), (-0.36 * s, 0.34 * s), (-0.36 * s, -0.34 * s)], 0.0, 0.028 * s, body))
    else:
        # Forward canards (9M331 / 48N6)
        parts.append(_plate_poly([(0.44 * s, 0.0), (0.26 * s, 0.22 * s), (0.22 * s, 0.22 * s), (0.22 * s, -0.22 * s), (0.26 * s, -0.22 * s)], 0.0, 0.024 * s, fin))
        parts.append(_plate_xz([(0.44 * s, 0.0), (0.26 * s, 0.0), (0.22 * s, 0.22 * s), (0.22 * s, -0.22 * s)], 0.0, 0.024 * s, fin))

    if burning:
        parts.append(_frustum((-0.72 * s, 0.0, 0.0), (-1.45 * s, 0.0, 0.0), 0.09 * s, 0.01, (1.0, 0.44, 0.10), sides=8))
        parts.append(_frustum((-0.72 * s, 0.0, 0.0), (-1.10 * s, 0.0, 0.0), 0.055 * s, 0.005, (1.0, 0.92, 0.42), sides=6))
    return _merge(parts)


# ---------------------------------------------------------------------------
# Eastern IADS radar & TEL vehicle meshes (resting at z = 0 ground plane)
# ---------------------------------------------------------------------------

def _truck_base(olive: RGB = (0.34, 0.39, 0.28), length: float = 1.45, width: float = 0.56) -> list[np.ndarray]:
    dark: RGB = (0.14, 0.15, 0.16)
    cab: RGB = (olive[0] * 1.08, olive[1] * 1.08, olive[2] * 1.05)
    parts = [
        _box((0.0, 0.0, 0.14), (length, width, 0.14), olive),             # chassis deck
        _box((length * 0.36, 0.0, 0.31), (0.36, width * 0.92, 0.24), cab),  # forward cab
        _box((length * 0.50, 0.0, 0.33), (0.04, width * 0.72, 0.11), dark), # windshield
    ]
    for wx in (-0.50, -0.18, 0.18, 0.48):
        for wy in (-width * 0.52, width * 0.52):
            parts.append(_box((wx * (length / 1.45), wy, 0.09), (0.16, 0.09, 0.16), dark))
    return parts


def _tracked_base(olive: RGB = (0.33, 0.38, 0.27), length: float = 1.12, width: float = 0.62) -> list[np.ndarray]:
    dark: RGB = (0.14, 0.15, 0.16)
    return [
        _box((0.0, 0.0, 0.16), (length, width * 0.74, 0.20), olive),      # hull
        _box((0.0, -width * 0.42, 0.10), (length * 1.04, 0.16, 0.18), dark),  # right track
        _box((0.0, width * 0.42, 0.10), (length * 1.04, 0.16, 0.18), dark),   # left track
    ]


def mesh_tomb_stone(emitting: bool = True) -> np.ndarray:
    """30N6 Tomb Stone (SA-20): 8x8 truck + tall mast + tilted PESA phased-array face."""
    olive: RGB = (0.33, 0.38, 0.28)
    face: RGB = (0.95, 0.22, 0.22) if emitting else (0.38, 0.43, 0.48)
    steel: RGB = (0.48, 0.51, 0.54)
    parts = _truck_base(olive, length=1.55, width=0.60)
    parts.append(_box((-0.18, 0.0, 0.72), (0.28, 0.28, 1.05), steel))     # elevated mast pylon
    panel = _merge([
        _box((0.0, 0.0, 0.0), (0.14, 0.76, 0.88), olive),
        _box((0.08, 0.0, 0.0), (0.04, 0.66, 0.76), face),                 # radiating PESA array face
    ])
    parts.append(_translate_local(_tilt_local_y(panel, math.radians(-18.0)), (-0.12, 0.0, 1.38)))
    return _merge(parts)


def mesh_tel_5p85() -> np.ndarray:
    """5P85 S-300 TEL: 8x8 heavy truck + 4 elevated vertical missile launch canister tubes."""
    olive: RGB = (0.34, 0.40, 0.28)
    tube: RGB = (0.42, 0.47, 0.34)
    cap: RGB = (0.64, 0.20, 0.18)
    parts = _truck_base(olive, length=1.50, width=0.58)
    for ox in (-0.52, -0.30):
        for oy in (-0.13, 0.13):
            parts.append(_frustum((ox, oy, 0.20), (ox, oy, 1.32), 0.095, 0.095, tube, sides=8))
            parts.append(_frustum((ox, oy, 1.32), (ox, oy, 1.37), 0.098, 0.098, cap, sides=8))
    return _merge(parts)


def mesh_buk_telar(ammo_left: int = 4, emitting: bool = True) -> np.ndarray:
    """9A310 Buk TELAR: tracked hull, turret, Fire Dome dish, and up to 4 rail-mounted 9M317MA missiles."""
    olive: RGB = (0.34, 0.39, 0.27)
    dish_col: RGB = (0.96, 0.48, 0.16) if emitting else (0.42, 0.46, 0.50)
    parts = _tracked_base(olive, length=1.18, width=0.66)
    parts.append(_box((-0.05, 0.0, 0.36), (0.66, 0.56, 0.24), olive))     # rotating turret
    parts.append(_frustum((0.26, 0.0, 0.44), (0.44, 0.0, 0.52), 0.20, 0.04, dish_col, sides=10))  # Fire Dome radome

    n_msl = max(0, min(4, int(ammo_left)))
    m_raw = mesh_sam("9M317MA", burning=False)
    m_tilted = _tilt_local_y(m_raw, math.radians(28.0))
    offsets_y = (-0.24, -0.08, 0.08, 0.24)
    for k in range(n_msl):
        parts.append(_translate_local(m_tilted * np.array([0.48, 0.48, 0.48, 1, 1, 1, 1, 1, 1], dtype=np.float32), (-0.08, offsets_y[k], 0.62)))
    return _merge(parts)


def mesh_tor_m1(emitting: bool = True, spin_rad: float = 0.0) -> np.ndarray:
    """9A331 Tor-M1 (SA-15): tracked hull, boxy vertical-launch turret, front dish, rotating search bar."""
    olive: RGB = (0.34, 0.40, 0.29)
    face: RGB = (0.98, 0.56, 0.16) if emitting else (0.42, 0.46, 0.50)
    parts = _tracked_base(olive, length=1.02, width=0.62)
    parts.append(_box((-0.02, 0.0, 0.44), (0.58, 0.52, 0.40), olive))     # tall boxy turret
    parts.append(_box((0.28, 0.0, 0.48), (0.08, 0.34, 0.26), face))       # front tracking phased array
    search_bar = _merge([
        _box((0.0, 0.0, 0.0), (0.10, 0.10, 0.22), (0.46, 0.50, 0.52)),
        _box((0.0, 0.0, 0.14), (0.10, 0.66, 0.16), face),
    ])
    parts.append(_translate_local(_rotate_local_z(search_bar, spin_rad), (-0.14, 0.0, 0.72)))
    return _merge(parts)


def mesh_clam_shell(emitting: bool = True, spin_rad: float = 0.0) -> np.ndarray:
    """76N6 Clam Shell: truck base + tall mast + rotating low-altitude dish."""
    olive: RGB = (0.34, 0.38, 0.29)
    face: RGB = (0.94, 0.42, 0.20) if emitting else (0.40, 0.44, 0.48)
    parts = _truck_base(olive, length=1.18, width=0.52)
    parts.append(_frustum((-0.10, 0.0, 0.20), (-0.10, 0.0, 1.48), 0.11, 0.08, (0.52, 0.55, 0.58), sides=8))
    head = _merge([
        _box((0.0, 0.0, 0.0), (0.16, 0.72, 0.38), (0.50, 0.54, 0.58)),
        _box((0.09, 0.0, 0.0), (0.04, 0.62, 0.28), face),
    ])
    parts.append(_translate_local(_rotate_local_z(head, spin_rad), (-0.10, 0.0, 1.54)))
    return _merge(parts)


def mesh_surveillance_radar(key: str, emitting: bool = True, spin_rad: float = 0.0) -> np.ndarray:
    """64N6 Big Bird / 9S18M1 Snow Drift rotating surveillance radars."""
    olive: RGB = (0.35, 0.39, 0.28)
    face: RGB = (0.96, 0.52, 0.18) if emitting else (0.42, 0.46, 0.50)
    is_big = key == "BIG_BIRD"
    parts = _truck_base(olive, length=1.45 if is_big else 1.15, width=0.56)
    mast_h = 0.85 if is_big else 0.72
    parts.append(_box((-0.10, 0.0, 0.22 + mast_h * 0.5), (0.26, 0.26, mast_h), (0.46, 0.50, 0.52)))
    if is_big:
        dish = _merge([
            _box((0.0, 0.0, 0.0), (0.16, 1.05, 0.58), (0.46, 0.50, 0.54)),
            _box((0.09, 0.0, 0.0), (0.04, 0.96, 0.48), face),
        ])
    else:
        dish = _merge([
            _box((0.0, 0.0, 0.0), (0.12, 0.82, 0.52), (0.46, 0.50, 0.54)),
            _box((0.07, 0.0, 0.0), (0.04, 0.72, 0.42), face),
        ])
    parts.append(_translate_local(_rotate_local_z(_tilt_local_y(dish, math.radians(-12.0)), spin_rad), (-0.10, 0.0, 0.30 + mast_h)))
    return _merge(parts)


def mesh_nebo_m(emitting: bool = True, spin_rad: float = 0.0) -> np.ndarray:
    """55Zh6M Nebo-M VHF radar: truck base + wide dipole lattice array."""
    olive: RGB = (0.33, 0.37, 0.29)
    steel: RGB = (0.58, 0.62, 0.66)
    tip: RGB = (0.98, 0.68, 0.18) if emitting else (0.45, 0.49, 0.52)
    parts = _truck_base(olive, length=1.35, width=0.56)
    parts.append(_frustum((-0.10, 0.0, 0.20), (-0.10, 0.0, 0.85), 0.11, 0.09, steel, sides=6))
    lattice_parts = [
        _box((0.0, 0.0, 0.0), (0.08, 1.55, 0.08), steel),
        _box((0.0, 0.0, 0.34), (0.08, 1.55, 0.08), steel),
        _box((0.0, 0.0, 0.68), (0.08, 1.55, 0.08), steel),
    ]
    for dy in (-0.68, -0.34, 0.0, 0.34, 0.68):
        lattice_parts.append(_box((0.05, dy, 0.34), (0.05, 0.05, 0.90), tip))
    parts.append(_translate_local(_rotate_local_z(_merge(lattice_parts), spin_rad), (-0.10, 0.0, 0.88)))
    return _merge(parts)


def mesh_decoy(emitting: bool = True) -> np.ndarray:
    """Gazetchik-E RF decoy trailer with amber radiating mast."""
    base: RGB = (0.36, 0.34, 0.30)
    horn: RGB = (0.98, 0.68, 0.16) if emitting else (0.48, 0.48, 0.50)
    return _merge([
        _box((0.0, 0.0, 0.12), (0.58, 0.46, 0.16), base),
        _frustum((0.0, 0.0, 0.20), (0.0, 0.0, 0.72), 0.07, 0.04, (0.55, 0.56, 0.58), sides=6),
        _frustum((0.0, 0.0, 0.72), (0.0, 0.0, 0.96), 0.04, 0.16, horn, sides=8),
    ])


def mesh_manpads() -> np.ndarray:
    """9K333 Verba MANPADS team: sandbagged firing nest, operator silhouette, shoulder-fired tube."""
    bag: RGB = (0.58, 0.52, 0.38)
    uni: RGB = (0.28, 0.35, 0.24)
    skin: RGB = (0.68, 0.56, 0.45)
    tube: RGB = (0.34, 0.42, 0.28)
    cap: RGB = (0.96, 0.68, 0.18)
    raw_tube = _merge([
        _frustum((-0.36, 0.0, 0.0), (0.46, 0.0, 0.0), 0.055, 0.055, tube, sides=8),
        _frustum((0.46, 0.0, 0.0), (0.54, 0.0, 0.0), 0.062, 0.058, cap, sides=8),
        _box((0.18, 0.0, -0.07), (0.14, 0.06, 0.09), (0.22, 0.24, 0.26)),
    ])
    return _merge([
        # Low sandbag ring
        _box((0.24, 0.0, 0.08), (0.18, 0.56, 0.16), bag),
        _box((-0.24, 0.0, 0.08), (0.18, 0.56, 0.16), bag),
        _box((0.0, 0.28, 0.08), (0.56, 0.18, 0.16), bag),
        _box((0.0, -0.28, 0.08), (0.56, 0.18, 0.16), bag),
        # Standing operator silhouette + helmet
        _box((0.0, -0.02, 0.34), (0.20, 0.22, 0.46), uni),
        _frustum((0.0, -0.02, 0.58), (0.0, -0.02, 0.72), 0.09, 0.085, skin, sides=8),
        _frustum((0.0, -0.02, 0.68), (0.0, -0.02, 0.76), 0.105, 0.08, uni, sides=8),
        # Shoulder-fired Verba tube tilted skyward
        _translate_local(_tilt_local_y(raw_tube, math.radians(32.0)), (0.05, 0.11, 0.58)),
    ])


# ---------------------------------------------------------------------------
# Public cache-backed factory API
# ---------------------------------------------------------------------------

_STATIC_CACHE: dict[tuple, np.ndarray] = {}


def build_munition_mesh(role: str, name: str, burning: bool = False) -> np.ndarray:
    if role == "aargm" or "AARGM" in name.upper():
        key = ("aargm", bool(burning))
        if key not in _STATIC_CACHE:
            _STATIC_CACHE[key] = mesh_aargm_er(burning=burning)
        return _STATIC_CACHE[key]
    accent = (0.10, 0.85, 0.72) if role == "suppressor" else (0.18, 0.56, 0.98)
    key = ("harop", accent)
    if key not in _STATIC_CACHE:
        _STATIC_CACHE[key] = mesh_harop(accent_rgb=accent)
    return _STATIC_CACHE[key]


def build_sam_mesh(name: str, burning: bool = False) -> np.ndarray:
    key = ("sam", name, bool(burning))
    if key not in _STATIC_CACHE:
        _STATIC_CACHE[key] = mesh_sam(name, burning=burning)
    return _STATIC_CACHE[key]


def build_tel_5p85_mesh() -> np.ndarray:
    key = ("tel_5p85",)
    if key not in _STATIC_CACHE:
        _STATIC_CACHE[key] = mesh_tel_5p85()
    return _STATIC_CACHE[key]


def build_radar_mesh(key_name: str, emitting: bool, ammo_left: int = 4, spin_rad: float = 0.0) -> np.ndarray:
    if key_name == "TOMB_STONE":
        ck = ("TOMB_STONE", bool(emitting))
        if ck not in _STATIC_CACHE:
            _STATIC_CACHE[ck] = mesh_tomb_stone(emitting=emitting)
        return _STATIC_CACHE[ck]
    if key_name == "BUK_TELAR":
        ck = ("BUK_TELAR", bool(emitting), max(0, min(4, int(ammo_left))))
        if ck not in _STATIC_CACHE:
            _STATIC_CACHE[ck] = mesh_buk_telar(ammo_left=ammo_left, emitting=emitting)
        return _STATIC_CACHE[ck]
    if key_name == "TOR_M1":
        return mesh_tor_m1(emitting=emitting, spin_rad=spin_rad)
    if key_name == "CLAM_SHELL":
        return mesh_clam_shell(emitting=emitting, spin_rad=spin_rad)
    if key_name in ("BIG_BIRD", "SNOW_DRIFT"):
        return mesh_surveillance_radar(key_name, emitting=emitting, spin_rad=spin_rad)
    if key_name == "NEBO_M":
        return mesh_nebo_m(emitting=emitting, spin_rad=spin_rad)
    if key_name == "VERBA_MANPADS":
        ck = ("VERBA_MANPADS",)
        if ck not in _STATIC_CACHE:
            _STATIC_CACHE[ck] = mesh_manpads()
        return _STATIC_CACHE[ck]
    ck = ("DECOY", bool(emitting))
    if ck not in _STATIC_CACHE:
        _STATIC_CACHE[ck] = mesh_decoy(emitting=emitting)
    return _STATIC_CACHE[ck]
