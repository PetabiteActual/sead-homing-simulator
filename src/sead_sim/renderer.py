"""GPU-accelerated dual-view 3D SEAD GNC tactical renderer (ModernGL + Pillow)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sead_sim.models3d import (
    build_munition_mesh,
    build_radar_mesh,
    build_sam_mesh,
    build_tel_5p85_mesh,
    transform_mesh,
)
from sead_sim.terrain import RiskGrid, TerrainMap

TERRAIN_VS = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
uniform mat4 u_mvp;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
void main() {
    v_pos = in_pos;
    v_normal = in_normal;
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

TERRAIN_FS = """
#version 330
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
uniform vec3 u_cam_pos;
uniform vec3 u_fog_color;
out vec4 f_color;
void main() {
    vec3 light_dir = normalize(vec3(0.45, 0.38, 0.80));
    float diff = max(dot(normalize(v_normal), light_dir), 0.0);
    vec3 lit = v_color * (0.48 + 0.58 * diff);
    float dist = length(v_pos - u_cam_pos);
    float fog = clamp((dist - 24.0) / 48.0, 0.0, 0.72);
    f_color = vec4(mix(lit, u_fog_color, fog), 1.0);
}
"""

COLOR_VS = """
#version 330
in vec3 in_pos;
in vec4 in_color;
uniform mat4 u_mvp;
out vec4 v_color;
void main() {
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

COLOR_FS = """
#version 330
in vec4 v_color;
out vec4 f_color;
void main() {
    f_color = v_color;
}
"""

MODEL_VS = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
uniform mat4 u_mvp;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
void main() {
    v_pos = in_pos;
    v_normal = in_normal;
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

MODEL_FS = """
#version 330
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
uniform vec3 u_cam_pos;
uniform vec3 u_fog_color;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_normal);
    vec3 ldir = normalize(vec3(0.45, 0.35, 0.82));
    float diff = max(dot(n, ldir), 0.0);
    float hemi = 0.5 + 0.5 * n.z;
    vec3 vdir = normalize(u_cam_pos - v_pos);
    float rim = pow(1.0 - max(dot(n, vdir), 0.0), 2.5) * 0.24;
    vec3 lit = v_color * (0.36 + 0.22 * hemi + 0.62 * diff) + vec3(rim);
    float dist = length(v_pos - u_cam_pos);
    float fog = clamp((dist - 30.0) / 55.0, 0.0, 0.52);
    f_color = vec4(mix(lit, u_fog_color, fog), 1.0);
}
"""

SKY_COLOR = (0.76, 0.84, 0.93)


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-6)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-6)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-3)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _project(mvp: np.ndarray, pos_km: np.ndarray, w: int, h: int) -> tuple[float, float] | None:
    p = np.array([pos_km[0], pos_km[1], pos_km[2], 1.0], dtype=np.float32)
    clip = mvp @ p
    if clip[3] <= 0.1:
        return None
    ndc = clip[:3] / clip[3]
    if abs(ndc[0]) > 1.08 or abs(ndc[1]) > 1.08:
        return None
    sx = (float(ndc[0]) * 0.5 + 0.5) * w
    sy = (0.5 - float(ndc[1]) * 0.5) * h
    return sx, sy


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _terrain_rgb(z_m: np.ndarray) -> np.ndarray:
    t = np.clip(z_m / 1600.0, 0.0, 1.0)
    rgb = np.zeros((*z_m.shape, 3), dtype=np.float32)
    low = np.array([0.36, 0.44, 0.30], dtype=np.float32)
    mid = np.array([0.56, 0.57, 0.40], dtype=np.float32)
    high = np.array([0.70, 0.63, 0.47], dtype=np.float32)
    snow = np.array([0.90, 0.92, 0.94], dtype=np.float32)
    m1 = t < 0.35
    m2 = (t >= 0.35) & (t < 0.70)
    m3 = t >= 0.70
    rgb[m1] = low + (mid - low) * (t[m1] / 0.35)[:, None]
    rgb[m2] = mid + (high - mid) * ((t[m2] - 0.35) / 0.35)[:, None]
    rgb[m3] = high + (snow - high) * ((t[m3] - 0.70) / 0.30)[:, None]
    return rgb


class SEADTacticalRenderer:
    """Dual-view 2D SEAD Risk-Map + GPU 3D Tactical GNC Renderer."""

    def __init__(self, width: int = 1080, height: int = 600, ctx: moderngl.Context | None = None) -> None:
        self.width = int(width)
        self.height = int(height)
        self.owns_ctx = ctx is None
        self.ctx = moderngl.create_standalone_context() if ctx is None else ctx
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        self.prog_terrain = self.ctx.program(vertex_shader=TERRAIN_VS, fragment_shader=TERRAIN_FS)
        self.prog_color = self.ctx.program(vertex_shader=COLOR_VS, fragment_shader=COLOR_FS)
        self.prog_model = self.ctx.program(vertex_shader=MODEL_VS, fragment_shader=MODEL_FS)

        self._terrain_seed: int | None = None
        self._terrain_obj: TerrainMap | None = None
        self._terrain_vbo: moderngl.Buffer | None = None
        self._terrain_ibo: moderngl.Buffer | None = None
        self._terrain_vao: moderngl.VertexArray | None = None
        self._grid_vbo: moderngl.Buffer | None = None
        self._grid_vao: moderngl.VertexArray | None = None
        self._map_cache: Image.Image | None = None
        self._map_key: tuple[int, int, int] | None = None
        self._fbo_cache: dict[tuple[int, int], tuple[moderngl.Framebuffer, moderngl.Texture, moderngl.Renderbuffer]] = {}

        self.orbit_yaw_offset = 0.0
        self.orbit_pitch_offset = 0.0
        self.zoom_scale = 1.0
        self._cam_target: np.ndarray | None = None
        self._cam_dist: float | None = None
        self._cam_mode_prev: int | None = None
        self._span_km = 20.0

        self.font_xs = _load_font(10, bold=False)
        self.font_sm = _load_font(11, bold=False)
        self.font_sb = _load_font(11, bold=True)
        self.font_md = _load_font(13, bold=True)

    def reset_camera_smoothing(self) -> None:
        self._cam_target = None
        self._cam_dist = None
        self._cam_mode_prev = None

    def release(self) -> None:
        for fbo, tex, rb in self._fbo_cache.values():
            fbo.release()
            tex.release()
            rb.release()
        self._fbo_cache.clear()
        for attr in ("_terrain_vao", "_terrain_vbo", "_terrain_ibo", "_grid_vao", "_grid_vbo"):
            obj = getattr(self, attr)
            if obj is not None:
                obj.release()
                setattr(self, attr, None)
        if self.owns_ctx:
            self.ctx.release()

    def _get_fbo(self, w: int, h: int) -> moderngl.Framebuffer:
        key = (w, h)
        if key not in self._fbo_cache:
            tex = self.ctx.texture((w, h), 4)
            rb = self.ctx.depth_renderbuffer((w, h))
            fbo = self.ctx.framebuffer(color_attachments=[tex], depth_attachment=rb)
            self._fbo_cache[key] = (fbo, tex, rb)
        return self._fbo_cache[key][0]

    def _ensure_terrain(self, terrain_seed: int, risk_grid: RiskGrid | None, map_w: int, map_h: int) -> None:
        if self._terrain_seed != terrain_seed:
            self._terrain_obj = TerrainMap(seed=terrain_seed)
            self._build_terrain_gpu(self._terrain_obj)
            self._terrain_seed = terrain_seed
            self._map_key = None
        mkey = (terrain_seed, map_w, map_h)
        if self._map_cache is None or self._map_key != mkey:
            assert self._terrain_obj is not None
            self._map_cache = self._build_risk_map_bg(self._terrain_obj, risk_grid, map_w, map_h)
            self._map_key = mkey

    def _build_terrain_gpu(self, terrain: TerrainMap) -> None:
        for attr in ("_terrain_vao", "_terrain_vbo", "_terrain_ibo", "_grid_vao", "_grid_vbo"):
            obj = getattr(self, attr)
            if obj is not None:
                obj.release()
                setattr(self, attr, None)
        n = 96
        span = self._span_km
        xs = np.linspace(-span, span, n, dtype=np.float32)
        ys = np.linspace(-span, span, n, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        zz_m = terrain.height(xx * 1000.0, yy * 1000.0).astype(np.float32)
        zz = zz_m * 0.001
        step = (2.0 * span) / (n - 1)
        dzdy, dzdx = np.gradient(zz, step, step)
        nx, ny, nz = -dzdx, -dzdy, np.ones_like(zz)
        nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        normals = np.stack([nx / nl, ny / nl, nz / nl], axis=-1)
        cols = _terrain_rgb(zz_m)
        verts = np.concatenate([np.stack([xx, yy, zz], axis=-1), normals, cols], axis=-1).astype(np.float32)
        indices = []
        for r in range(n - 1):
            for c in range(n - 1):
                i0 = r * n + c
                indices.extend([i0, i0 + 1, i0 + n + 1, i0, i0 + n + 1, i0 + n])
        self._terrain_vbo = self.ctx.buffer(verts.tobytes())
        self._terrain_ibo = self.ctx.buffer(np.array(indices, dtype=np.uint32).tobytes())
        self._terrain_vao = self.ctx.vertex_array(
            self.prog_terrain,
            [(self._terrain_vbo, "3f 3f 3f", "in_pos", "in_normal", "in_color")],
            index_buffer=self._terrain_ibo,
        )

        g_verts = []
        gcol = (0.18, 0.24, 0.17, 0.25)
        for g in range(-16, 17, 4):
            px = np.linspace(-span, span, 41)
            zx = terrain.height(px * 1000.0, np.full_like(px, g * 1000.0)) * 0.001 + 0.03
            for k in range(len(px) - 1):
                g_verts.extend([px[k], g, zx[k], *gcol, px[k + 1], g, zx[k + 1], *gcol])
            py = np.linspace(-span, span, 41)
            zy = terrain.height(np.full_like(py, g * 1000.0), py * 1000.0) * 0.001 + 0.03
            for k in range(len(py) - 1):
                g_verts.extend([g, py[k], zy[k], *gcol, g, py[k + 1], zy[k + 1], *gcol])
        self._grid_vbo = self.ctx.buffer(np.array(g_verts, dtype=np.float32).tobytes())
        self._grid_vao = self.ctx.vertex_array(self.prog_color, [(self._grid_vbo, "3f 4f", "in_pos", "in_color")])

    def _build_risk_map_bg(self, terrain: TerrainMap, risk_grid: RiskGrid | None, w: int, h: int) -> Image.Image:
        span = self._span_km * 1000.0
        xs = np.linspace(-span, span, w, dtype=np.float32)
        ys = np.linspace(span, -span, h, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        zz = terrain.height(xx, yy).astype(np.float32)
        step = (2.0 * span) / max(w - 1, 1)
        dzdy, dzdx = np.gradient(zz, -step, step)
        shade = np.clip(0.75 + (0.6 * (-dzdx) + 0.5 * (-dzdy)) * 1.3, 0.35, 1.15)
        t = np.clip(zz / 1600.0, 0.0, 1.0)
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[..., 0] = (32 + 68 * t) * shade
        rgb[..., 1] = (54 + 42 * t) * shade
        rgb[..., 2] = (40 + 34 * t) * shade

        # Blend terrain-shadowed detection risk heatmap (valleys stay crisp dark green)
        if risk_grid is not None:
            r_img = Image.fromarray((np.clip(risk_grid.risk[::-1] / 1.4, 0.0, 1.0) * 255).astype(np.uint8))
            r_arr = np.asarray(r_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            a = np.clip(r_arr * 0.62, 0.0, 0.58)
            rgb[..., 0] = rgb[..., 0] * (1.0 - a) + 235.0 * a
            rgb[..., 1] = rgb[..., 1] * (1.0 - a) + 65.0 * a * (1.0 - r_arr * 0.6)
            rgb[..., 2] = rgb[..., 2] * (1.0 - a) + 38.0 * a

        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        for frac in (0.2, 0.4, 0.6, 0.8):
            draw.line([(int(w * frac), 0), (int(w * frac), h)], fill=(255, 255, 255, 22), width=1)
            draw.line([(0, int(h * frac)), (w, int(h * frac))], fill=(255, 255, 255, 22), width=1)
        return img

    def _compute_camera(self, frame: dict[str, Any], cam_mode: int, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        muns = [m for m in frame["munitions"] if m["alive"]] or frame["munitions"]
        m_pos = np.asarray(muns[0]["pos"], dtype=np.float32) * 0.001
        m_vel = np.asarray(muns[0]["vel"], dtype=np.float32)
        m_fwd = m_vel / max(float(np.linalg.norm(m_vel)), 1e-3)
        est_pos = np.asarray(frame["est_pos"], dtype=np.float32) * 0.001
        hvt = next((r for r in frame["radars"] if r["is_hvt"]), frame["radars"][0])
        h_pos = np.asarray(hvt["pos"], dtype=np.float32) * 0.001

        snap = self._cam_target is None or self._cam_mode_prev != cam_mode or float(frame["t"]) <= 0.5
        alpha = 0.16

        if cam_mode == 3:
            raw_t = 0.55 * m_pos + 0.45 * h_pos
            target = raw_t if snap else (1.0 - alpha) * self._cam_target + alpha * raw_t
            eye = m_pos - m_fwd * (2.6 * self.zoom_scale) + np.array([0.0, 0.0, 0.9 * self.zoom_scale], dtype=np.float32)
        elif cam_mode == 4:
            raw_t = est_pos + np.array([0.0, 0.0, 0.25], dtype=np.float32)
            target = raw_t if snap else (1.0 - alpha) * self._cam_target + alpha * raw_t
            dist = 7.5 * self.zoom_scale
            yaw = math.radians(-125.0 + float(frame["t"]) * 0.8) + self.orbit_yaw_offset
            pitch = float(np.clip(math.radians(30.0) + self.orbit_pitch_offset, math.radians(10.0), math.radians(78.0)))
            eye = target + np.array([dist * math.cos(pitch) * math.cos(yaw), dist * math.cos(pitch) * math.sin(yaw), dist * math.sin(pitch)], dtype=np.float32)
        else:
            raw_t = 0.42 * m_pos + 0.58 * h_pos
            raw_t[2] = max(0.8, float(raw_t[2]) * 0.65)
            spread = float(np.linalg.norm(m_pos - h_pos))
            raw_d = max(10.0, min(32.0, spread * 1.15 + 6.0)) * self.zoom_scale
            if snap or self._cam_dist is None:
                target, dist = raw_t, raw_d
            else:
                target = (1.0 - alpha) * self._cam_target + alpha * raw_t
                dist = (1.0 - alpha) * self._cam_dist + alpha * raw_d
            self._cam_dist = dist
            yaw = math.radians(-128.0 + float(frame["t"]) * 0.45) + self.orbit_yaw_offset
            pitch = float(np.clip(math.radians(28.0) + self.orbit_pitch_offset, math.radians(8.0), math.radians(78.0)))
            eye = target + np.array([dist * math.cos(pitch) * math.cos(yaw), dist * math.cos(pitch) * math.sin(yaw), dist * math.sin(pitch)], dtype=np.float32)

        self._cam_target = target.copy()
        self._cam_mode_prev = cam_mode
        view = _look_at(eye, target, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        proj = _perspective(46.0, aspect, 0.15, 160.0)
        return eye, proj @ view

    def _draw_models(self, mvp: np.ndarray, eye: np.ndarray, model_meshes: list[np.ndarray]) -> None:
        if not model_meshes:
            return
        data = np.concatenate(model_meshes, axis=0).astype(np.float32)
        if len(data) == 0:
            return
        self.prog_model["u_mvp"].write(mvp.T.tobytes())
        self.prog_model["u_cam_pos"].value = tuple(float(c) for c in eye)
        self.prog_model["u_fog_color"].value = SKY_COLOR
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.prog_model, [(vbo, "3f 3f 3f", "in_pos", "in_normal", "in_color")])
        vao.render(moderngl.TRIANGLES)
        vao.release()
        vbo.release()

    def _compute_bank_up(self, trajectory: dict[str, Any], frame_idx: int, uid: int, cur_vel: np.ndarray) -> np.ndarray:
        """Compute smooth banked up vector from velocity heading turn rate."""
        up_world = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if frame_idx <= 0 or frame_idx >= len(trajectory["frames"]) - 1:
            return up_world
        m_prev = next((x for x in trajectory["frames"][frame_idx - 1]["munitions"] if int(x["uid"]) == uid), None)
        m_next = next((x for x in trajectory["frames"][frame_idx + 1]["munitions"] if int(x["uid"]) == uid), None)
        if m_prev is None or m_next is None:
            return up_world
        v0 = np.asarray(m_prev["vel"], dtype=np.float32)
        v1 = np.asarray(m_next["vel"], dtype=np.float32)
        dt = max(0.05, float(trajectory["frames"][frame_idx + 1]["t"] - trajectory["frames"][frame_idx - 1]["t"]))
        a_lat = (v1 - v0) / dt
        fwd = cur_vel / max(float(np.linalg.norm(cur_vel)), 1e-3)
        right = np.cross(fwd, up_world)
        rn = float(np.linalg.norm(right))
        if rn < 1e-3:
            return up_world
        right = right / rn
        lat_g = float(np.dot(a_lat, right)) / 9.81
        bank = float(np.clip(lat_g * 0.35, -0.78, 0.78))
        return up_world * math.cos(bank) + right * math.sin(bank)

    def _draw_dynamic(self, mvp: np.ndarray, tri_verts: list[float], line_verts: list[float], line_width: float = 1.6) -> None:
        self.prog_color["u_mvp"].write(mvp.T.tobytes())
        if tri_verts:
            vbo = self.ctx.buffer(np.array(tri_verts, dtype=np.float32).tobytes())
            vao = self.ctx.vertex_array(self.prog_color, [(vbo, "3f 4f", "in_pos", "in_color")])
            vao.render(moderngl.TRIANGLES)
            vao.release()
            vbo.release()
        if line_verts:
            self.ctx.line_width = line_width
            vbo = self.ctx.buffer(np.array(line_verts, dtype=np.float32).tobytes())
            vao = self.ctx.vertex_array(self.prog_color, [(vbo, "3f 4f", "in_pos", "in_color")])
            vao.render(moderngl.LINES)
            vao.release()
            vbo.release()

    def _append_radar_dome(
        self,
        tri_verts: list[float],
        line_verts: list[float],
        center_km: np.ndarray,
        radius_km: float,
        rgb: tuple[float, float, float],
        alpha: float,
    ) -> None:
        """Append translucent wireframe + ring radar coverage hemisphere clipped above terrain."""
        assert self._terrain_obj is not None
        n_az = 20
        elevs = (0.08, 0.35, 0.72)
        col_l = (rgb[0], rgb[1], rgb[2], min(0.75, alpha * 2.8))
        col_t = (rgb[0], rgb[1], rgb[2], alpha)
        for el in elevs:
            ce, se = math.cos(el), math.sin(el)
            r_h = radius_km * ce
            z_off = radius_km * se * 0.42
            for i in range(n_az):
                a0 = 2.0 * math.pi * i / n_az
                a1 = 2.0 * math.pi * (i + 1) / n_az
                p0 = np.array([center_km[0] + r_h * math.cos(a0), center_km[1] + r_h * math.sin(a0), center_km[2] + z_off])
                p1 = np.array([center_km[0] + r_h * math.cos(a1), center_km[1] + r_h * math.sin(a1), center_km[2] + z_off])
                g0 = float(self._terrain_obj.height(p0[0] * 1000.0, p0[1] * 1000.0)) * 0.001 + 0.03
                g1 = float(self._terrain_obj.height(p1[0] * 1000.0, p1[1] * 1000.0)) * 0.001 + 0.03
                p0[2] = max(p0[2], g0)
                p1[2] = max(p1[2], g1)
                line_verts.extend([*p0, *col_l, *p1, *col_l])
                if el == elevs[0]:
                    base0 = np.array([p0[0], p0[1], g0])
                    base1 = np.array([p1[0], p1[1], g1])
                    tri_verts.extend([*center_km, *col_t, *base0, *col_t, *base1, *col_t])

    def _append_ellipsoid(
        self,
        line_verts: list[float],
        center_km: np.ndarray,
        a_km: float,
        b_km: float,
        ang_rad: float,
    ) -> None:
        """Append crisp cyan/yellow 3-sigma covariance ellipsoid over target estimate."""
        col = (1.0, 0.92, 0.25, 0.92)
        ca, sa = math.cos(ang_rad), math.sin(ang_rad)
        n = 32
        z_h = max(0.18, min(0.9, 0.25 * a_km))
        for i in range(n):
            t0 = 2.0 * math.pi * i / n
            t1 = 2.0 * math.pi * (i + 1) / n
            lx0, ly0 = a_km * math.cos(t0), b_km * math.sin(t0)
            lx1, ly1 = a_km * math.cos(t1), b_km * math.sin(t1)
            x0, y0 = center_km[0] + lx0 * ca - ly0 * sa, center_km[1] + lx0 * sa + ly0 * ca
            x1, y1 = center_km[0] + lx1 * ca - ly1 * sa, center_km[1] + lx1 * sa + ly1 * ca
            line_verts.extend([x0, y0, center_km[2] + 0.08, *col, x1, y1, center_km[2] + 0.08, *col])
            line_verts.extend([x0, y0, center_km[2] + z_h, *col, x1, y1, center_km[2] + z_h, *col])
            if i % 8 == 0:
                line_verts.extend([x0, y0, center_km[2] + 0.08, *col, x0, y0, center_km[2] + z_h, *col])

    def _append_marker_diamond(
        self,
        tri_verts: list[float],
        center_km: np.ndarray,
        r_km: float,
        col: tuple[float, float, float, float],
    ) -> None:
        px = center_km + np.array([r_km, 0, 0])
        pxn = center_km + np.array([-r_km, 0, 0])
        py = center_km + np.array([0, r_km, 0])
        pyn = center_km + np.array([0, -r_km, 0])
        pz = center_km + np.array([0, 0, r_km * 1.2])
        pzn = center_km + np.array([0, 0, -r_km * 1.2])
        for a, b, c in ((pz, px, py), (pz, py, pxn), (pz, pxn, pyn), (pz, pyn, px), (pzn, py, px), (pzn, pxn, py), (pzn, pyn, pxn), (pzn, px, pyn)):
            tri_verts.extend([*a, *col, *b, *col, *c, *col])

    def _render_3d(self, trajectory: dict[str, Any], frame_idx: int, vp_w: int, vp_h: int, cam_mode: int) -> tuple[Image.Image, list[dict[str, Any]]]:
        assert self._terrain_obj is not None
        fbo = self._get_fbo(vp_w, vp_h)
        fbo.use()
        self.ctx.viewport = (0, 0, vp_w, vp_h)
        self.ctx.clear(*SKY_COLOR, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)

        frame = trajectory["frames"][frame_idx]
        eye, mvp = self._compute_camera(frame, cam_mode, vp_w / max(1.0, vp_h))

        if self._terrain_vao is not None:
            self.prog_terrain["u_mvp"].write(mvp.T.tobytes())
            self.prog_terrain["u_cam_pos"].value = tuple(float(c) for c in eye)
            self.prog_terrain["u_fog_color"].value = SKY_COLOR
            self._terrain_vao.render()
        if self._grid_vao is not None:
            self.prog_color["u_mvp"].write(mvp.T.tobytes())
            self.ctx.line_width = 1.0
            self._grid_vao.render(moderngl.LINES)

        tri_verts: list[float] = []
        line_verts: list[float] = []
        model_meshes: list[np.ndarray] = []
        labels: list[dict[str, Any]] = []
        sim_t = float(frame["t"])

        # Planned Theta* stealth route (dashed cyan)
        for plan in trajectory.get("plans", []):
            pcol = (0.15, 0.90, 0.95, 0.72)
            for i in range(len(plan) - 1):
                a = np.asarray(plan[i], dtype=np.float32) * 0.001 + np.array([0, 0, 0.04], dtype=np.float32)
                b = np.asarray(plan[i + 1], dtype=np.float32) * 0.001 + np.array([0, 0, 0.04], dtype=np.float32)
                line_verts.extend([*a, *pcol, *b, *pcol])

        # Munition flown tracks + drop-lines + lit 3D models
        hist_start = max(0, frame_idx - 220)
        for m in frame["munitions"]:
            uid = int(m["uid"])
            col_l = (0.18, 0.56, 1.0, 0.92) if m["role"] != "suppressor" else (0.10, 0.85, 0.72, 0.92)
            prev_p = None
            for hi in range(hist_start, frame_idx + 1, 2):
                hm = next((x for x in trajectory["frames"][hi]["munitions"] if int(x["uid"]) == uid), None)
                if hm is None:
                    continue
                p = np.asarray(hm["pos"], dtype=np.float32) * 0.001
                if prev_p is not None:
                    line_verts.extend([*prev_p, *col_l, *p, *col_l])
                if hi % 12 == 0:
                    gz = float(self._terrain_obj.height(p[0] * 1000.0, p[1] * 1000.0)) * 0.001
                    line_verts.extend([p[0], p[1], p[2], 0.85, 0.92, 1.0, 0.35, p[0], p[1], gz, 0.85, 0.92, 1.0, 0.15])
                prev_p = p
            if m["alive"]:
                mp = np.asarray(m["pos"], dtype=np.float32) * 0.001
                mv = np.asarray(m["vel"], dtype=np.float32)
                dist_cam = float(np.linalg.norm(mp - eye))
                sc = float(np.clip(dist_cam * 0.028, 0.16, 0.62))
                bank_up = self._compute_bank_up(trajectory, frame_idx, uid, mv)
                raw_m = build_munition_mesh(m["role"], m["name"], burning=bool(m.get("motor_burn", False)))
                model_meshes.append(transform_mesh(raw_m, mp, fwd=mv, up=bank_up, scale=sc))
                scr = _project(mvp, mp, vp_w, vp_h)
                if scr is not None:
                    spd = float(np.linalg.norm(mv))
                    labels.append({"x": scr[0], "y": scr[1], "color": "#2563EB", "lines": [f"M{uid} ({m['fsm']})", f"{spd:.0f}m/s | {m['pos'][2]:.0f}m"]})

        # Passive bearing strobe rays
        for st in frame.get("strobes", []):
            fp = np.asarray(st["from"], dtype=np.float32) * 0.001
            b, e = float(st["bearing"]), float(st["elev"])
            d = np.array([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)], dtype=np.float32)
            ep = fp + d * 24.0
            scol = (0.20, 0.95, 1.0, 0.65) if st["color"] == "cyan" else (1.0, 0.72, 0.15, 0.65)
            line_verts.extend([*fp, *scol, *ep, scol[0], scol[1], scol[2], 0.08])

        # Radars, dispersed 5P85 TELs, and terrain-clipped domes
        tel_raw = build_tel_5p85_mesh()
        for r in frame["radars"]:
            if not r["alive"]:
                continue
            gp = np.asarray(r["pos"], dtype=np.float32) * 0.001
            rp = np.asarray(r["sensor_pos"], dtype=np.float32) * 0.001
            dist_cam = float(np.linalg.norm(gp - eye))
            sc_veh = float(np.clip(dist_cam * 0.032, 0.22, 0.72))

            if r.get("is_passive_ir"):
                raw_r = build_radar_mesh(r["key"], False)
                model_meshes.append(transform_mesh(raw_r, gp, fwd=np.array([-0.78, -0.62, 0.0], dtype=np.float32), scale=sc_veh * 0.90))
                scr = _project(mvp, rp, vp_w, vp_h)
                if scr is not None and vp_w >= 520:
                    labels.append({"x": scr[0], "y": scr[1], "color": "#D97706", "lines": ["Verba [IR]"]})
                continue

            if r["is_decoy"]:
                raw_r = build_radar_mesh(r["key"], bool(r["emitting"]))
                model_meshes.append(transform_mesh(raw_r, gp, scale=sc_veh * 0.92))
                scr = _project(mvp, rp, vp_w, vp_h)
                if scr is not None and vp_w >= 520:
                    labels.append({"x": scr[0], "y": scr[1], "color": "#D97706", "lines": ["Gazetchik-E [DECOY]"]})
                continue

            if r["emitting"]:
                rgb = (0.95, 0.18, 0.25) if r["is_hvt"] else ((0.95, 0.55, 0.15) if r["out_of_band"] else (0.95, 0.35, 0.15))
                alpha = 0.055 if r["is_hvt"] else 0.032
            else:
                rgb = (0.45, 0.50, 0.56)
                alpha = 0.022
            if r["key"] in ("TOMB_STONE", "TOR_M1", "BUK_TELAR"):
                self._append_radar_dome(tri_verts, line_verts, rp, min(9.5, r["det_range_m"] * 0.00042), rgb, alpha)

            spin = sim_t * (1.8 if r["key"] == "TOR_M1" else (0.75 if r["key"] == "NEBO_M" else 1.05))
            raw_r = build_radar_mesh(r["key"], bool(r["emitting"]), ammo_left=int(r.get("ammo_left", 4)), spin_rad=spin)
            # Slight orientation toward threat approach (-135 deg)
            fwd_veh = np.array([-0.78, -0.62, 0.0], dtype=np.float32)
            model_meshes.append(transform_mesh(raw_r, gp, fwd=fwd_veh, scale=sc_veh))

            # Render all 4 dispersed 5P85 TELs around 30N6 Tomb Stone
            for tp in r.get("tel_positions", []):
                t_km = np.asarray(tp, dtype=np.float32) * 0.001
                td = float(np.linalg.norm(t_km - eye))
                ts = float(np.clip(td * 0.026, 0.18, 0.56))
                model_meshes.append(transform_mesh(tel_raw, t_km, fwd=fwd_veh, scale=ts))

            scr = _project(mvp, rp, vp_w, vp_h)
            if scr is not None and (r["is_hvt"] or r["key"] in ("TOR_M1", "BUK_TELAR")):
                st_txt = "TX" if r["emitting"] else "EMCON"
                labels.append({"x": scr[0], "y": scr[1], "color": "#DC2626" if r["is_hvt"] else "#EA580C", "lines": [f"{r['name']} [{st_txt}]", r["band"]]})

        # Shrinking 3-sigma covariance ellipsoid over HVT estimate
        est_km = np.asarray(frame["est_pos"], dtype=np.float32) * 0.001
        self._append_ellipsoid(
            line_verts,
            est_km,
            max(0.14, float(frame["ellipse_a"]) * 0.001),
            max(0.14, float(frame["ellipse_b"]) * 0.001),
            float(frame["ellipse_ang"]),
        )

        # Enemy SAM interceptors with lit 3D models + smoke/exhaust trails
        sam_hist_start = max(0, frame_idx - 24)
        for s in frame.get("sams", []):
            suid = int(s["uid"])
            sp = np.asarray(s["pos"], dtype=np.float32) * 0.001
            sv = np.asarray(s["vel"], dtype=np.float32)
            dist_cam = float(np.linalg.norm(sp - eye))
            sc_s = float(np.clip(dist_cam * 0.026, 0.15, 0.52))
            raw_s = build_sam_mesh(s["name"], burning=bool(s.get("motor_burn", False)))
            model_meshes.append(transform_mesh(raw_s, sp, fwd=sv, scale=sc_s))

            # Short bright orange-red trail behind active SAM
            prev_sp = None
            for hi in range(sam_hist_start, frame_idx + 1):
                hs = next((x for x in trajectory["frames"][hi].get("sams", []) if int(x["uid"]) == suid), None)
                if hs is None:
                    continue
                hp = np.asarray(hs["pos"], dtype=np.float32) * 0.001
                if prev_sp is not None:
                    frac = (hi - sam_hist_start) / max(1, frame_idx - sam_hist_start)
                    tcol = (1.0, 0.42 + 0.35 * frac, 0.15, 0.25 + 0.65 * frac)
                    line_verts.extend([*prev_sp, *tcol, *hp, *tcol])
                prev_sp = hp

            scr = _project(mvp, sp, vp_w, vp_h)
            if scr is not None and vp_w >= 520:
                labels.append({"x": scr[0], "y": scr[1], "color": "#EF4444", "lines": [s["name"]]})

        # Solid lit 3D models first (with depth write ON), then translucent domes/lines
        self.ctx.depth_mask = True
        self._draw_models(mvp, eye, model_meshes)
        self.ctx.depth_mask = False
        self._draw_dynamic(mvp, tri_verts, line_verts, line_width=1.8)
        self.ctx.depth_mask = True

        raw = fbo.read(components=3)
        img = Image.frombytes("RGB", (vp_w, vp_h), raw).transpose(Image.FLIP_TOP_BOTTOM)
        return img, labels

    def _draw_labels(self, img: Image.Image, labels: list[dict[str, Any]]) -> None:
        draw = ImageDraw.Draw(img, "RGBA")
        w, h = img.size
        compact = w < 560
        placed: list[tuple[int, int, int, int]] = []
        for idx, lb in enumerate(labels):
            ax, ay = int(lb["x"]), int(lb["y"])
            lines = lb["lines"][:1] if compact else lb["lines"]
            fu = self.font_xs if compact else self.font_sb
            fs = self.font_xs
            tw = max(draw.textlength(s, font=fu if li == 0 else fs) for li, s in enumerate(lines)) + 8
            lh = 11 if compact else 14
            th = len(lines) * lh + 5
            cands = [(ax + 14, ay - th - 10), (ax - int(tw) - 14, ay - th - 10), (ax + 14, ay + 12), (ax - int(tw) - 14, ay + 12)]
            bx, by = max(4, min(w - int(tw) - 4, cands[0][0])), max(4, min(h - int(th) - 4, cands[0][1]))
            for cx, cy in cands:
                cx = max(4, min(w - int(tw) - 4, cx))
                cy = max(4, min(h - int(th) - 4, cy))
                if not any(not (cx + tw + 2 < p0 or cx > p2 + 2 or cy + th + 2 < p1 or cy > p3 + 2) for p0, p1, p2, p3 in placed):
                    bx, by = cx, cy
                    break
            placed.append((bx, by, bx + int(tw), by + int(th)))
            draw.line([(ax, ay), (bx + int(tw) // 2, by + th // 2)], fill=(255, 255, 255, 210), width=1)
            draw.rectangle([bx, by, bx + tw, by + th], fill=(248, 250, 253, 226), outline=lb["color"], width=2)
            for li, txt in enumerate(lines):
                draw.text((bx + 4, by + 2 + li * lh), txt, fill="#111827", font=fu if li == 0 else fs)

    def _draw_2d_map(self, canvas: Image.Image, trajectory: dict[str, Any], frame_idx: int, map_w: int, map_h: int, speed_label: str = "") -> None:
        assert self._map_cache is not None
        img = self._map_cache.copy()
        draw = ImageDraw.Draw(img, "RGBA")
        span = self._span_km * 1000.0

        def _px(p: Any) -> tuple[float, float]:
            return (float(p[0]) + span) / (2.0 * span) * map_w, (span - float(p[1])) / (2.0 * span) * map_h

        frame = trajectory["frames"][frame_idx]
        # Planned stealth route
        for plan in trajectory.get("plans", []):
            pts = [_px(p) for p in plan]
            if len(pts) >= 2:
                draw.line(pts, fill=(34, 211, 238, 210), width=2)

        # Past tracks
        for m in frame["munitions"]:
            uid = int(m["uid"])
            pts = []
            for hi in range(0, frame_idx + 1, 3):
                hm = next((x for x in trajectory["frames"][hi]["munitions"] if int(x["uid"]) == uid), None)
                if hm is not None:
                    pts.append(_px(hm["pos"]))
            if len(pts) >= 2:
                draw.line(pts, fill=(59, 130, 246, 235), width=2)

        # 3-sigma estimate ellipse on 2D map
        ex, ey = _px(frame["est_pos"])
        ea = max(4.0, float(frame["ellipse_a"]) / (2.0 * span) * map_w)
        eb = max(4.0, float(frame["ellipse_b"]) / (2.0 * span) * map_h)
        draw.ellipse([ex - ea, ey - eb, ex + ea, ey + eb], outline=(250, 204, 21, 230), width=2)

        # Radar icons (passive IR MANPADS are RF-silent and omitted from RF map unless actively firing)
        active_ir_uids = {s.get("shooter_uid") for s in frame.get("sams", []) if s.get("is_ir")}
        for r in frame["radars"]:
            if not r["alive"]:
                continue
            if r.get("is_passive_ir") and r["uid"] not in active_ir_uids:
                continue
            rx, ry = _px(r["pos"])
            if r.get("is_passive_ir"):
                draw.polygon([(rx, ry - 4), (rx + 4, ry + 3), (rx - 4, ry + 3)], fill="#F59E0B", outline="#FFFFFF")
                continue
            col = "#F59E0B" if r["is_decoy"] else ("#EF4444" if r["emitting"] else "#94A3B8")
            rad = 6 if r["is_hvt"] else 4
            draw.polygon([(rx, ry - rad - 1), (rx + rad + 1, ry), (rx, ry + rad + 1), (rx - rad - 1, ry)], fill=col, outline="#FFFFFF")
            if r["is_hvt"] or r["key"] in ("TOR_M1", "BUK_TELAR"):
                ox = 8 if r["is_hvt"] else (-48 if r["key"] == "TOR_M1" else 7)
                oy = -11 if r["is_hvt"] else 5
                draw.text((rx + ox, ry + oy), r["name"].split()[0], fill="#F8FAFC", font=self.font_xs)

        # Active munitions
        for m in frame["munitions"]:
            if not m["alive"]:
                continue
            mx, my = _px(m["pos"])
            draw.rectangle([mx - 5, my - 5, mx + 5, my + 5], fill="#3B82F6", outline="#FFFFFF", width=1)

        # Active SAM interceptors
        for s in frame.get("sams", []):
            sx, sy = _px(s["pos"])
            draw.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill="#FF453A", outline="#FFFFFF")

        t = float(frame["t"])
        sp_txt = f" | {speed_label}" if speed_label else ""
        draw.rectangle([0, 0, map_w, 26], fill=(20, 24, 30, 218))
        draw.text((10, 6), f"SEAD GNC | T+{t:05.1f}s{sp_txt} | {trajectory.get('title', '')}"[:110], fill="#E5E7EB", font=self.font_sb)
        canvas.paste(img, (0, 0))

    def _draw_sidebar(self, canvas: Image.Image, trajectory: dict[str, Any], frame_idx: int, x0: int, side_w: int, full_h: int) -> None:
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rectangle([x0, 0, x0 + side_w, full_h], fill="#20242A")
        draw.line([(x0, 0), (x0, full_h)], fill="#3E4550", width=1)
        frame = trajectory["frames"][frame_idx]
        m0 = frame["munitions"][0]

        y = 10
        draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 40], fill="#16191E", outline="#444C56")
        draw.text((x0 + 14, y + 5), "MISSION FSM", fill="#9CA3AF", font=self.font_xs)
        draw.text((x0 + 14, y + 19), f"{m0['fsm']}", fill="#38BDF8", font=self.font_md)
        y += 48

        spd = float(np.linalg.norm(m0["vel"]))
        rows = [
            ("Platform", m0["name"][:18]),
            ("Speed / Alt", f"{spd:.0f} m/s | {m0['pos'][2]:.0f} m"),
            ("Est Error", f"{frame['est_err_m']:.0f} m"),
            ("CRLB Bound", f"{frame['crlb_m']:.0f} m"),
            ("3-Sig Major", f"{frame['ellipse_a']:.0f} m"),
            ("INS Drift", f"{frame['ins_drift_m']:.1f} m"),
            ("Active SAMs", f"{len(frame.get('sams', []))}"),
        ]
        for lbl, val in rows:
            draw.text((x0 + 12, y), lbl, fill="#9CA3AF", font=self.font_xs)
            draw.text((x0 + 86, y), val, fill="#F3F4F6", font=self.font_sb)
            y += 18

        # RPEKF Error vs CRLB mini bar
        y += 2
        draw.rectangle([x0 + 12, y, x0 + side_w - 12, y + 10], fill="#0F172A", outline="#475569")
        ef = min(1.0, float(frame["est_err_m"]) / 2500.0)
        cf = min(1.0, float(frame["crlb_m"]) / 2500.0)
        bw = side_w - 24
        draw.rectangle([x0 + 12, y, x0 + 12 + int(bw * ef), y + 10], fill="#3B82F6")
        draw.line([(x0 + 12 + int(bw * cf), y - 2), (x0 + 12 + int(bw * cf), y + 12)], fill="#FACC15", width=2)
        y += 18

        # SAM Threat Warning banner
        active_sams = frame.get("sams", [])
        if active_sams:
            ir_sams = [s for s in active_sams if s.get("is_ir")]
            if ir_sams:
                draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 22], fill="#7C2D12", outline="#F59E0B")
                draw.text((x0 + 14, y + 5), f"IR MANPADS: {ir_sams[0]['name']}", fill="#FDE68A", font=self.font_xs)
            else:
                draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 22], fill="#7F1D1D", outline="#EF4444")
                draw.text((x0 + 14, y + 5), f"SAM INBOUND: {active_sams[0]['name']}", fill="#FECACA", font=self.font_xs)
        else:
            draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 22], fill="#14321D", outline="#22C55E")
            draw.text((x0 + 14, y + 5), "AIRSPACE: NO INBOUND SAM", fill="#86EFAC", font=self.font_xs)
        y += 28

        # ESM Emitter Library Table
        draw.text((x0 + 12, y), "ESM INTERCEPTS", fill="#9CA3AF", font=self.font_xs)
        y += 14
        for row in frame.get("esm_table", [])[:6]:
            st = row["status"]
            sc = "#F59E0B" if "DECOY" in st else ("#EF4444" if "HVT" in st or "PD" in st else "#94A3B8")
            short_name = row["name"].split(" (")[0][:13]
            draw.text((x0 + 12, y), f"{short_name:13s} {st}", fill=sc, font=self.font_xs)
            y += 13

        y += 6
        draw.text((x0 + 12, y), "EVENT LOG", fill="#9CA3AF", font=self.font_xs)
        y += 14
        t = float(frame["t"])
        recent = [(et, msg) for et, msg in trajectory.get("events", []) if et <= t + 1e-6][-7:]
        for et, msg in recent:
            if y > full_h - 36:
                break
            draw.text((x0 + 12, y), f"{et:05.1f}s {msg[:29]}", fill="#CBD5E1", font=self.font_xs)
            y += 13

        if frame_idx >= len(trajectory["frames"]) - 2 and trajectory.get("outcome"):
            out_txt = trajectory["outcome"]
            bg = "#14532D" if "DESTROYED" in out_txt else "#7F1D1D"
            draw.rectangle([x0 + 8, full_h - 28, x0 + side_w - 8, full_h - 6], fill=bg, outline="#FFFFFF")
            draw.text((x0 + 16, full_h - 22), f"RESULT: {out_txt}", fill="#FFFFFF", font=self.font_sb)

    def render_frame(self, trajectory: dict[str, Any], frame_idx: int, terrain_seed: int, cam_mode: int = 1, speed_label: str = "") -> Image.Image:
        frame_idx = int(np.clip(frame_idx, 0, len(trajectory["frames"]) - 1))
        side_w = 240 if self.width >= 900 else 200
        main_w = self.width - side_w
        self._ensure_terrain(terrain_seed, trajectory.get("risk_grid"), main_w, self.height)

        canvas = Image.new("RGB", (self.width, self.height), (22, 26, 32))
        if cam_mode == 1:
            self._draw_2d_map(canvas, trajectory, frame_idx, main_w, self.height, speed_label=speed_label)
            pip_w, pip_h = int(main_w * 0.48), int(self.height * 0.45)
            pip_x, pip_y = 10, self.height - pip_h - 10
            img3d, labels = self._render_3d(trajectory, frame_idx, pip_w, pip_h, cam_mode=2)
            self._draw_labels(img3d, labels)
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([pip_x - 2, pip_y - 20, pip_x + pip_w + 2, pip_y + pip_h + 2], fill="#1F242B", outline="#E5E7EB", width=2)
            draw.text((pip_x + 6, pip_y - 16), "3D Tactical View", fill="#F3F4F6", font=self.font_sb)
            canvas.paste(img3d, (pip_x, pip_y))
        else:
            img3d, labels = self._render_3d(trajectory, frame_idx, main_w, self.height, cam_mode=cam_mode)
            self._draw_labels(img3d, labels)
            canvas.paste(img3d, (0, 0))
            draw = ImageDraw.Draw(canvas, "RGBA")
            draw.rectangle([0, 0, main_w, 26], fill=(20, 24, 30, 195))
            cnames = {2: "ORBIT", 3: "CHASE", 4: "TARGET"}
            t = float(trajectory["frames"][frame_idx]["t"])
            sp_txt = f" | {speed_label}" if speed_label else ""
            draw.text((10, 6), f"3D [{cnames.get(cam_mode, '3D')}] | T+{t:05.1f}s{sp_txt} | {trajectory.get('title', '')}"[:108], fill="#F3F4F6", font=self.font_sb)

        self._draw_sidebar(canvas, trajectory, frame_idx, main_w, side_w, self.height)
        return canvas


def render_gif(renderer: SEADTacticalRenderer, trajectory: dict[str, Any], out_path: str | Path, cam_mode: int = 1, fps: int = 12, frame_stride: int = 4) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = [
        renderer.render_frame(trajectory, i, int(trajectory["terrain_seed"]), cam_mode=cam_mode).quantize(colors=96, method=Image.Quantize.FASTOCTREE)
        for i in range(0, len(trajectory["frames"]), frame_stride)
    ]
    if frames:
        frames.extend([frames[-1]] * 6)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(round(1000.0 / fps)), loop=0, optimize=True)
    return out


def render_side_by_side_gif(
    renderer: SEADTacticalRenderer,
    traj_left: dict[str, Any],
    traj_right: dict[str, Any],
    out_path: str | Path,
    title_left: str,
    title_right: str,
    cam_mode: int = 2,
    fps: int = 12,
    frame_stride: int = 4,
    panel_size: tuple[int, int] = (480, 300),
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pw, ph = panel_size
    n_max = max(len(traj_left["frames"]), len(traj_right["frames"]))
    font = _load_font(12, bold=True)
    frames = []
    for i in range(0, n_max, frame_stride):
        comp = Image.new("RGB", (pw * 2 + 4, ph + 28), (18, 22, 28))
        draw = ImageDraw.Draw(comp)
        il = renderer.render_frame(traj_left, min(i, len(traj_left["frames"]) - 1), int(traj_left["terrain_seed"]), cam_mode=cam_mode).resize((pw, ph), Image.Resampling.LANCZOS)
        ir = renderer.render_frame(traj_right, min(i, len(traj_right["frames"]) - 1), int(traj_right["terrain_seed"]), cam_mode=cam_mode).resize((pw, ph), Image.Resampling.LANCZOS)
        draw.text((10, 6), title_left, fill="#38BDF8", font=font)
        draw.text((pw + 14, 6), title_right, fill="#34D399", font=font)
        comp.paste(il, (0, 26))
        comp.paste(ir, (pw + 4, 26))
        frames.append(comp.quantize(colors=96, method=Image.Quantize.FASTOCTREE))
    if frames:
        frames.extend([frames[-1]] * 6)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(round(1000.0 / fps)), loop=0, optimize=True)
    return out
