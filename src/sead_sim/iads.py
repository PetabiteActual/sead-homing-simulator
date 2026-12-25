"""Layered Eastern IADS radars, EMCON/decoy/shoot-and-scoot tactics, and 2-stage SAM kinematics."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np

from sead_sim.terrain import TerrainMap, WORLD_HALF_SIZE

GRAVITY: float = 9.80665


def air_density_ratio(alt_m: float) -> float:
    return math.exp(-max(0.0, float(alt_m)) / 8500.0)


def segment_cpa_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> float:
    rx, ry, rz = float(p0[0] - q0[0]), float(p0[1] - q0[1]), float(p0[2] - q0[2])
    dx = float((p1[0] - p0[0]) - (q1[0] - q0[0]))
    dy = float((p1[1] - p0[1]) - (q1[1] - q0[1]))
    dz = float((p1[2] - p0[2]) - (q1[2] - q0[2]))
    denom = dx * dx + dy * dy + dz * dz
    if denom < 1e-9:
        return math.sqrt(rx * rx + ry * ry + rz * rz)
    t_star = max(0.0, min(1.0, -(rx * dx + ry * dy + rz * dz) / denom))
    mx, my, mz = rx + t_star * dx, ry + t_star * dy, rz + t_star * dz
    return math.sqrt(mx * mx + my * my + mz * mz)


@dataclass(frozen=True)
class RadarProfile:
    """Technical, spectral, and engagement parameters for an Eastern IADS emitter."""

    key: str
    name: str
    nato_name: str
    band_name: str
    freq_ghz: float
    prf_hz: float
    pw_us: float
    scan_mode: str
    mast_height_m: float
    det_range_m: float
    hvt_priority: int
    can_fire: bool = False
    sam_key: str = ""
    ammo: int = 0
    reload_s: float = 6.0
    overhead_blind_deg: float = 88.0
    min_track_agl_m: float = 25.0
    ignores_stealth: bool = False
    out_of_band: bool = False
    is_decoy: bool = False
    is_passive_ir: bool = False
    mobile: bool = False
    move_speed_mps: float = 0.0
    is_hvt: bool = False
    reaction_time_s: float = 4.0


RADAR_PROFILES: dict[str, RadarProfile] = {
    "NEBO_M": RadarProfile(
        key="NEBO_M",
        name="55Zh6M Nebo-M",
        nato_name="Nebo-M (VHF)",
        band_name="VHF",
        freq_ghz=0.17,
        prf_hz=300.0,
        pw_us=40.0,
        scan_mode="EW_3D",
        mast_height_m=12.0,
        det_range_m=42000.0,
        hvt_priority=4,
        ignores_stealth=True,
        out_of_band=True,
    ),
    "BIG_BIRD": RadarProfile(
        key="BIG_BIRD",
        name="64N6 Big Bird",
        nato_name="Big Bird",
        band_name="S-band",
        freq_ghz=2.5,
        prf_hz=450.0,
        pw_us=25.0,
        scan_mode="EW_ROT",
        mast_height_m=14.0,
        det_range_m=36000.0,
        hvt_priority=5,
    ),
    "CLAM_SHELL": RadarProfile(
        key="CLAM_SHELL",
        name="76N6 Clam Shell",
        nato_name="Clam Shell",
        band_name="S-band",
        freq_ghz=3.1,
        prf_hz=1200.0,
        pw_us=12.0,
        scan_mode="FMCW_LOW",
        mast_height_m=32.0,
        det_range_m=24000.0,
        hvt_priority=6,
        min_track_agl_m=25.0,
    ),
    "TOMB_STONE": RadarProfile(
        key="TOMB_STONE",
        name="30N6 Tomb Stone",
        nato_name="Tomb Stone (SA-20)",
        band_name="X-band",
        freq_ghz=9.2,
        prf_hz=3200.0,
        pw_us=1.8,
        scan_mode="PESA_TVM",
        mast_height_m=28.0,
        det_range_m=26000.0,
        hvt_priority=10,
        can_fire=True,
        sam_key="48N6",
        ammo=4,
        reload_s=12.0,
        overhead_blind_deg=78.0,
        min_track_agl_m=110.0,
        is_hvt=True,
        reaction_time_s=6.0,
    ),
    "SNOW_DRIFT": RadarProfile(
        key="SNOW_DRIFT",
        name="9S18M1 Snow Drift",
        nato_name="Snow Drift",
        band_name="S-band",
        freq_ghz=3.0,
        prf_hz=700.0,
        pw_us=10.0,
        scan_mode="ACQ_3D",
        mast_height_m=10.0,
        det_range_m=24000.0,
        hvt_priority=5,
    ),
    "BUK_TELAR": RadarProfile(
        key="BUK_TELAR",
        name="9A310 Buk (9S35)",
        nato_name="Fire Dome (SA-11)",
        band_name="X-band",
        freq_ghz=8.8,
        prf_hz=2600.0,
        pw_us=2.2,
        scan_mode="HPRF_SARH",
        mast_height_m=6.0,
        det_range_m=18000.0,
        hvt_priority=8,
        can_fire=True,
        sam_key="9M317MA",
        ammo=4,
        reload_s=11.0,
        overhead_blind_deg=76.0,
        min_track_agl_m=85.0,
        mobile=True,
        move_speed_mps=12.0,
        reaction_time_s=5.5,
    ),
    "TOR_M1": RadarProfile(
        key="TOR_M1",
        name="9A331 Tor-M1",
        nato_name="Gauntlet (SA-15)",
        band_name="Ku-band",
        freq_ghz=16.5,
        prf_hz=6400.0,
        pw_us=0.8,
        scan_mode="SHORAD_PA",
        mast_height_m=5.0,
        det_range_m=12500.0,
        hvt_priority=7,
        can_fire=True,
        sam_key="9M331",
        ammo=6,
        reload_s=7.5,
        overhead_blind_deg=68.0,
        min_track_agl_m=25.0,
        reaction_time_s=3.8,
    ),
    "GAZETCHIK_E": RadarProfile(
        key="GAZETCHIK_E",
        name="Gazetchik-E Decoy",
        nato_name="RF Decoy",
        band_name="X-band",
        freq_ghz=9.2,
        prf_hz=1850.0,
        pw_us=4.5,
        scan_mode="DECOY_CW",
        mast_height_m=4.0,
        det_range_m=0.0,
        hvt_priority=0,
        is_decoy=True,
    ),
    "VERBA_MANPADS": RadarProfile(
        key="VERBA_MANPADS",
        name="9K333 Verba",
        nato_name="Verba (MANPADS)",
        band_name="Passive IR",
        freq_ghz=0.0,
        prf_hz=0.0,
        pw_us=0.0,
        scan_mode="PASSIVE_IR",
        mast_height_m=2.0,
        det_range_m=3200.0,
        hvt_priority=3,
        can_fire=True,
        sam_key="9M336",
        ammo=2,
        reload_s=14.0,
        overhead_blind_deg=80.0,
        min_track_agl_m=15.0,
        out_of_band=True,
        is_passive_ir=True,
        reaction_time_s=4.2,
    ),
}


@dataclass(frozen=True)
class SAMProfile:
    """Two-stage variable-mass SAM interceptor kinematics grounded in datasheet values."""

    key: str
    name: str
    mass0_kg: float
    fuel1_kg: float
    thrust1_n: float
    burn1_s: float
    start_delay_s: float
    fuel2_kg: float
    thrust2_n: float
    burn2_s: float
    guidance_delay_s: float
    max_g: float
    fuze_range_m: float
    min_fuze_agl_m: float
    min_range_m: float
    max_range_m: float
    max_time_s: float
    drag_area_k: float   # Cd * A * 0.5 * rho0 equivalent coefficient
    max_speed_mps: float


SAM_PROFILES: dict[str, SAMProfile] = {
    "9M331": SAMProfile(
        key="9M331",
        name="9M331 (SA-15)",
        mass0_kg=167.0,
        fuel1_kg=58.9,
        thrust1_n=32370.0,
        burn1_s=4.0,
        start_delay_s=0.75,
        fuel2_kg=25.8,
        thrust2_n=7100.0,
        burn2_s=8.0,
        guidance_delay_s=1.35,
        max_g=42.0,
        fuze_range_m=8.0,
        min_fuze_agl_m=25.0,
        min_range_m=1200.0,
        max_range_m=12000.0,
        max_time_s=21.0,
        drag_area_k=0.032,
        max_speed_mps=920.0,
    ),
    "9M336": SAMProfile(
        key="9M336",
        name="9M336 (Verba)",
        mass0_kg=10.8,
        fuel1_kg=2.1,
        thrust1_n=2850.0,
        burn1_s=1.8,
        start_delay_s=0.15,
        fuel2_kg=1.6,
        thrust2_n=620.0,
        burn2_s=4.5,
        guidance_delay_s=0.45,
        max_g=18.0,
        fuze_range_m=2.8,
        min_fuze_agl_m=10.0,
        min_range_m=500.0,
        max_range_m=3200.0,
        max_time_s=11.0,
        drag_area_k=0.0045,
        max_speed_mps=570.0,
    ),
    "9M317MA": SAMProfile(
        key="9M317MA",
        name="9M317MA (Buk)",
        mass0_kg=581.0,
        fuel1_kg=231.0,
        thrust1_n=94325.0,
        burn1_s=6.0,
        start_delay_s=0.0,
        fuel2_kg=105.0,
        thrust2_n=34300.0,
        burn2_s=7.5,
        guidance_delay_s=0.8,
        max_g=30.0,
        fuze_range_m=25.0,
        min_fuze_agl_m=25.0,
        min_range_m=3000.0,
        max_range_m=28000.0,
        max_time_s=45.0,
        drag_area_k=0.068,
        max_speed_mps=1350.0,
    ),
    "48N6": SAMProfile(
        key="48N6",
        name="48N6 (S-300)",
        mass0_kg=1300.0,
        fuel1_kg=400.0,
        thrust1_n=184000.0,
        burn1_s=5.0,
        start_delay_s=0.5,
        fuel2_kg=330.0,
        thrust2_n=30360.0,
        burn2_s=25.0,
        guidance_delay_s=1.0,
        max_g=20.0,
        fuze_range_m=25.0,
        min_fuze_agl_m=25.0,
        min_range_m=1500.0,
        max_range_m=38000.0,
        max_time_s=60.0,
        drag_area_k=0.115,
        max_speed_mps=1650.0,
    ),
}


@dataclass
class RadarNode:
    """Active/EMCON radar node on the 3D terrain."""

    uid: int
    profile: RadarProfile
    pos: np.ndarray            # ground position (x, y, z_ground)
    emitting: bool = True
    alive: bool = True
    ammo_left: int = 0
    fire_cd: float = 0.0
    assess_cd: float = 0.0
    cued: bool = False
    scooting: bool = False
    scoot_dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    scoot_timer: float = 0.0
    blink_timer: float = 0.0
    blink_on: bool = True
    tel_positions: list[np.ndarray] = field(default_factory=list)
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    track_dwell: dict[int, float] = field(default_factory=dict)

    @property
    def sensor_pos(self) -> np.ndarray:
        return np.array([self.pos[0], self.pos[1], self.pos[2] + self.profile.mast_height_m], dtype=np.float64)

    def can_detect(
        self,
        target_pos: np.ndarray,
        target_rcs: float,
        terrain: TerrainMap,
        target_vel: np.ndarray | None = None,
    ) -> bool:
        if not self.alive or self.profile.is_decoy:
            return False
        s_pos = self.sensor_pos
        dx = float(target_pos[0] - s_pos[0])
        dy = float(target_pos[1] - s_pos[1])
        dz = float(target_pos[2] - s_pos[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1.0:
            return True

        eff_range = (
            self.profile.det_range_m
            if (self.profile.ignores_stealth or self.profile.is_passive_ir)
            else self.profile.det_range_m * (max(target_rcs, 0.01) / 1.0) ** 0.25
        )
        if dist > eff_range:
            return False

        # Low-altitude clutter floor & MTI Doppler notch for non-VHF radars
        if not self.profile.ignores_stealth:
            target_agl = float(target_pos[2]) - float(terrain.height(float(target_pos[0]), float(target_pos[1])))
            if target_agl < self.profile.min_track_agl_m:
                return False
            if self.profile.key in ("TOMB_STONE", "BUK_TELAR") and target_vel is not None and target_agl < 320.0:
                v_rad = abs(float(target_vel[0]) * dx + float(target_vel[1]) * dy + float(target_vel[2]) * dz) / dist
                if v_rad < 55.0:
                    return False

        # Check steep overhead radar blind cone (crucial for Tor-M1 top-down dives!)
        horiz = math.hypot(dx, dy)
        elev_deg = math.degrees(math.atan2(dz, max(horiz, 1e-3)))
        if elev_deg > self.profile.overhead_blind_deg:
            return False

        return terrain.has_los(s_pos, target_pos)


@dataclass
class SAMMissile:
    """Two-stage variable-mass enemy SAM interceptor with continuous CPA proximity fuse."""

    uid: int
    shooter_uid: int
    target_uid: int
    profile: SAMProfile
    pos: np.ndarray
    vel: np.ndarray
    age: float = 0.0
    active: bool = True
    scored_hit: bool = False
    miss_reason: str = ""
    motor_burn: bool = True
    stage2_started: bool = False
    prev_dist: float = 1e9
    receding_t: float = 0.0
    has_closed: bool = False
    cold_launch: bool = False
    is_ir: bool = False
    glint_bias: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    glint_init: bool = False

    def mass_and_thrust(self) -> tuple[float, float, bool]:
        p = self.profile
        t = self.age
        m_dry = p.mass0_kg - p.fuel1_kg - p.fuel2_kg
        if t < p.start_delay_s:
            return p.mass0_kg, 0.0, False
        t1 = t - p.start_delay_s
        if t1 <= p.burn1_s:
            frac = t1 / max(p.burn1_s, 1e-6)
            return p.mass0_kg - p.fuel1_kg * frac, p.thrust1_n, True
        t2 = t1 - p.burn1_s
        if p.burn2_s > 0.0 and t2 <= p.burn2_s:
            frac = t2 / max(p.burn2_s, 1e-6)
            return m_dry + p.fuel2_kg * (1.0 - frac), p.thrust2_n, True
        return m_dry, 0.0, False

    def speed(self) -> float:
        return math.sqrt(float(self.vel[0] ** 2 + self.vel[1] ** 2 + self.vel[2] ** 2))

    def step(
        self,
        dt: float,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_prev_pos: np.ndarray,
        target_alive: bool,
        terrain: TerrainMap,
        target_rcs: float = 0.15,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not self.active:
            return
        self.age += dt
        p_prev = self.pos.copy()

        mass, thrust_n, burning = self.mass_and_thrust()
        self.motor_burn = burning
        spd = max(self.speed(), 1e-3)
        fwd = self.vel / spd
        rho = air_density_ratio(float(self.pos[2]))

        # Gas-dynamic cold-launch pitch-over during hover before main booster lights
        if self.cold_launch and target_alive and 0.18 <= self.age <= self.profile.start_delay_s + 0.55:
            to_t = target_pos - self.pos
            to_t_n = float(np.linalg.norm(to_t))
            if to_t_n > 1.0:
                des_dir = to_t / to_t_n + np.array([0.0, 0.0, 0.22], dtype=np.float64)
                des_dir = des_dir / max(float(np.linalg.norm(des_dir)), 1e-6)
                blend = min(1.0, 3.4 * dt)
                new_fwd = (1.0 - blend) * fwd + blend * des_dir
                new_fwd = new_fwd / max(float(np.linalg.norm(new_fwd)), 1e-6)
                self.vel = new_fwd * spd
                fwd = new_fwd

        # Acceleration command (vertical cold launch / boost until guidance_delay_s)
        a_lat = np.zeros(3, dtype=np.float64)
        if self.age >= self.profile.guidance_delay_s and target_alive:
            # Realistic time-correlated Ornstein-Uhlenbeck glint offset (tau = 1.6 s) + low-alt multipath
            if rng is not None:
                r_true = max(float(np.linalg.norm(target_pos - self.pos)), 1.0)
                t_agl = float(target_pos[2]) - float(terrain.height(float(target_pos[0]), float(target_pos[1])))
                if self.is_ir:
                    base_sigma = 3.2
                    if not self.glint_init:
                        self.glint_bias = rng.normal(0.0, base_sigma, size=3)
                        self.glint_init = True
                    else:
                        alpha = math.exp(-dt / 1.6)
                        self.glint_bias = alpha * self.glint_bias + math.sqrt(max(0.0, 1.0 - alpha * alpha)) * rng.normal(0.0, base_sigma, size=3)
                    scale = min(1.2, r_true / 1200.0 + 0.35)
                    t_pos_trk = target_pos + self.glint_bias * scale
                    t_vel_trk = target_vel
                else:
                    t_spd = math.sqrt(float(target_vel[0] ** 2 + target_vel[1] ** 2 + target_vel[2] ** 2))
                    supersonic = t_spd > 550.0
                    base_sigma = (9.5 / math.sqrt(max(target_rcs, 0.06))) * (1.75 if supersonic else 1.0)
                    if self.profile.key == "48N6" and t_agl < 450.0:
                        base_sigma *= 2.05
                    elif self.profile.key == "9M317MA" and t_agl < 450.0:
                        base_sigma *= 1.65
                    if not self.glint_init:
                        self.glint_bias = rng.normal(0.0, base_sigma, size=3)
                        self.glint_init = True
                    else:
                        alpha = math.exp(-dt / 1.6)
                        self.glint_bias = alpha * self.glint_bias + math.sqrt(max(0.0, 1.0 - alpha * alpha)) * rng.normal(0.0, base_sigma, size=3)
                    scale = min(1.4, r_true / 1800.0 + 0.42)
                    t_pos_trk = target_pos + self.glint_bias * scale
                    t_vel_trk = target_vel * (0.68 if supersonic else 1.0)
            else:
                t_pos_trk = target_pos
                t_vel_trk = target_vel

            r_vec = t_pos_trk - self.pos
            r = float(np.linalg.norm(r_vec))
            u = r_vec / max(r, 1e-3)
            v_rel = t_vel_trk - self.vel
            vc = float(-np.dot(v_rel, u))
            omega = np.cross(r_vec, v_rel) / max(r * r, 1.0)
            a_pn = 4.2 * max(vc, 120.0) * np.cross(omega, u)
            a_lat = a_pn - float(np.dot(a_pn, fwd)) * fwd
            a_max = self.profile.max_g * GRAVITY * min(1.0, rho * (spd / 320.0) ** 2 + 0.15)
            an = float(np.linalg.norm(a_lat))
            if an > a_max:
                a_lat = a_lat * (a_max / an)

        # Variable-mass longitudinal thrust - aerodynamic drag - gravity
        drag_n = rho * self.profile.drag_area_k * spd * spd
        a_tan = (thrust_n - drag_n) / max(mass, 10.0) - GRAVITY * float(fwd[2])

        new_vel = self.vel + (a_tan * fwd + a_lat) * dt
        new_spd = float(np.linalg.norm(new_vel))
        if new_spd > self.profile.max_speed_mps:
            new_vel = new_vel * (self.profile.max_speed_mps / new_spd)
            new_spd = self.profile.max_speed_mps
        self.vel = new_vel
        self.pos = self.pos + self.vel * dt

        ground = float(terrain.height(float(self.pos[0]), float(self.pos[1])))
        agl = float(self.pos[2]) - ground
        if agl <= 2.0:
            self.active = False
            self.miss_reason = "terrain"
            return

        # Continuous CPA proximity fuse honoring minimum AGL arming floor & RCS scaling
        if target_alive and self.age >= self.profile.guidance_delay_s and agl >= self.profile.min_fuze_agl_m:
            if self.is_ir:
                eff_fuze = self.profile.fuze_range_m
            elif self.profile.key == "9M331":
                eff_fuze = max(6.0, self.profile.fuze_range_m * min(1.0, (max(target_rcs, 0.04) / 0.55) ** 0.35))
            else:
                eff_fuze = self.profile.fuze_range_m * min(1.0, (max(target_rcs, 0.04) / 0.55) ** 0.35)
            cpa = segment_cpa_distance(p_prev, self.pos, target_prev_pos, target_pos)
            if cpa <= eff_fuze:
                self.active = False
                self.scored_hit = True
                return

        dist = float(np.linalg.norm(target_pos - self.pos))
        if dist < self.prev_dist - 1.0:
            self.has_closed = True
        if self.has_closed and self.age > self.profile.guidance_delay_s + 1.5 and dist > self.prev_dist + 4.0:
            self.receding_t += dt
            if self.receding_t > 1.2:
                self.active = False
                self.miss_reason = "missed"
                return
        else:
            self.receding_t = 0.0
        self.prev_dist = dist

        if self.age >= self.profile.max_time_s:
            self.active = False
            self.miss_reason = "timeout"


class IADSSector:
    """Coordinated Eastern IADS network supporting continuous, EMCON blink, and shoot-and-scoot."""

    def __init__(self, radars: list[RadarNode], terrain: TerrainMap, tactic: str = "emcon_blink", seed: int = 0) -> None:
        self.radars = radars
        self.terrain = terrain
        self.tactic = tactic
        self.rng = np.random.default_rng(int(seed) + 4099)
        self.sams: list[SAMMissile] = []
        self._next_sam_uid = 1000
        self.hvt = next((r for r in radars if r.profile.is_hvt), radars[0])
        self.decoy = next((r for r in radars if r.profile.is_decoy), None)

    def alive_emitters(self) -> list[RadarNode]:
        return [r for r in self.radars if r.alive and r.emitting]

    def get_node(self, uid: int) -> RadarNode | None:
        return next((r for r in self.radars if r.uid == uid), None)

    def step(
        self,
        dt: float,
        sim_time: float,
        targets: list[tuple[int, np.ndarray, np.ndarray, float, bool]],
        log_fn: Callable[[str], None],
    ) -> list[tuple[int, int]]:
        """Update IADS cueing, EMCON blinking, Buk shoot-and-scoot, and SAM launches.

        `targets` items: `(uid, pos, vel, rcs, alive)`.
        Returns list of `(target_uid, sam_uid)` kills scored this substep.
        """
        # 1. EW surveillance / cueing check
        any_cued = False
        cued_target: tuple[int, np.ndarray, np.ndarray, float, bool] | None = None
        for r in self.radars:
            if not r.alive or not r.emitting or r.profile.is_decoy:
                continue
            for tgt in targets:
                if tgt[4] and r.can_detect(tgt[1], tgt[3], self.terrain, target_vel=tgt[2]):
                    any_cued = True
                    if cued_target is None or tgt[1][2] > cued_target[1][2]:
                        cued_target = tgt

        # 2. Update radar EMCON, blinking, decoy, and Buk shoot-and-scoot
        for r in self.radars:
            if not r.alive:
                continue
            r.fire_cd = max(0.0, r.fire_cd - dt)
            r.assess_cd = max(0.0, r.assess_cd - dt)
            r.cued = any_cued

            if r.profile.is_passive_ir:
                r.emitting = False
                continue

            if r.profile.is_decoy:
                if self.tactic in ("emcon_blink", "shoot_and_scoot"):
                    r.emitting = (not self.hvt.alive) or (not self.hvt.emitting)
                else:
                    r.emitting = False
                continue

            if r.profile.key == "TOMB_STONE":
                if self.tactic == "continuous":
                    r.emitting = True
                else:
                    # EMCON until cued (or periodic scan), then 9 s ON / 8 s OFF blink cycle
                    r.blink_timer += dt
                    cycle_len = 17.0
                    phase = (r.blink_timer + sim_time * 0.0) % cycle_len
                    r.emitting = (phase < 9.0) if (any_cued or sim_time > 18.0) else (phase < 4.5)
                    if r.emitting != r.blink_on:
                        r.blink_on = r.emitting
                        log_fn(f"{r.profile.name}: {'EMITTING' if r.emitting else 'EMCON DARK'}")
            elif r.profile.key == "BUK_TELAR":
                if self.tactic == "shoot_and_scoot":
                    r.blink_timer += dt
                    if r.scooting:
                        r.emitting = False
                        r.scoot_timer -= dt
                        nx = max(-WORLD_HALF_SIZE + 500, min(WORLD_HALF_SIZE - 500, r.pos[0] + r.scoot_dir[0] * r.profile.move_speed_mps * dt))
                        ny = max(-WORLD_HALF_SIZE + 500, min(WORLD_HALF_SIZE - 500, r.pos[1] + r.scoot_dir[1] * r.profile.move_speed_mps * dt))
                        nz = float(self.terrain.height(nx, ny))
                        r.vel = np.array([(nx - r.pos[0]) / dt, (ny - r.pos[1]) / dt, (nz - r.pos[2]) / dt], dtype=np.float64)
                        r.pos = np.array([nx, ny, nz], dtype=np.float64)
                        if r.scoot_timer <= 0.0:
                            r.scooting = False
                            r.vel[:] = 0.0
                            r.emitting = True
                            r.blink_timer = 0.0
                            log_fn(f"{r.profile.name}: RE-EMITTING AFTER SCOOT")
                    else:
                        r.vel[:] = 0.0
                        if r.blink_timer > 14.0:
                            r.scooting = True
                            r.scoot_timer = 26.0
                            r.emitting = False
                            log_fn(f"{r.profile.name}: SHUTDOWN -> SCOOT")
                else:
                    r.emitting = True
            else:
                r.emitting = True

        # 3. Fire SAM interceptors from active fire-control nodes (and RF-silent passive IR MANPADS)
        for r in self.radars:
            if not r.alive or not (r.emitting or r.profile.is_passive_ir) or not r.profile.can_fire or r.ammo_left <= 0:
                for k in list(r.track_dwell.keys()):
                    r.track_dwell[k] = max(0.0, r.track_dwell[k] - 2.0 * dt)
                continue
            sam_p = SAM_PROFILES[r.profile.sam_key]
            in_air = sum(1 for m in self.sams if m.active and m.shooter_uid == r.uid)
            for tgt in targets:
                t_uid, t_pos, t_vel, t_rcs, t_alive = tgt
                if not t_alive or not r.can_detect(t_pos, t_rcs, self.terrain, target_vel=t_vel):
                    r.track_dwell[t_uid] = max(0.0, r.track_dwell.get(t_uid, 0.0) - 2.0 * dt)
                    continue
                dist = float(np.linalg.norm(t_pos - r.sensor_pos))
                t_spd = math.sqrt(float(t_vel[0] ** 2 + t_vel[1] ** 2 + t_vel[2] ** 2))
                # Passive IR MANPADS cannot visually acquire/track high-supersonic ARMs
                if r.profile.is_passive_ir and t_spd > 450.0:
                    r.track_dwell[t_uid] = max(0.0, r.track_dwell.get(t_uid, 0.0) - dt)
                    continue
                if dist < sam_p.min_range_m or dist > sam_p.max_range_m:
                    r.track_dwell[t_uid] = max(0.0, r.track_dwell.get(t_uid, 0.0) - dt)
                    continue
                # Accumulate track dwell as soon as radar can detect (so Tor-M1 locks ARMs before 8.0 km launch gate)
                r.track_dwell[t_uid] = r.track_dwell.get(t_uid, 0.0) + dt
                # Tor-M1 engages high-supersonic ARMs once inside 8.0 km
                if r.profile.key == "TOR_M1" and t_spd > 450.0 and dist > 8000.0:
                    continue
                in_air_on_tgt = sum(
                    1 for m in self.sams if m.active and m.shooter_uid == r.uid and m.target_uid == t_uid
                )
                # Shoot-Look-Shoot discipline: single missile + kill assessment vs subsonic; 2-shot salvo vs supersonic
                if t_spd <= 450.0:
                    if in_air_on_tgt > 0 or r.assess_cd > 0.0:
                        continue
                else:
                    if in_air_on_tgt >= 2:
                        continue
                if r.fire_cd > 0.0 or in_air >= 2 or r.track_dwell[t_uid] < r.profile.reaction_time_s:
                    continue
                is_cold = r.profile.key in ("TOR_M1", "TOMB_STONE")
                # Vertical cold launch for Tor-M1 & 48N6, shoulder-fired lofted launch for Verba, rail for Buk
                if is_cold:
                    init_vel = np.array([0.0, 0.0, 28.0], dtype=np.float64)
                elif r.profile.is_passive_ir:
                    to_t = (t_pos - r.sensor_pos) + np.array([0.0, 0.0, 0.18 * dist], dtype=np.float64)
                    to_t = to_t / max(float(np.linalg.norm(to_t)), 1.0)
                    init_vel = to_t * 32.0
                else:
                    to_t = t_pos - r.sensor_pos
                    to_t = to_t / max(float(np.linalg.norm(to_t)), 1.0)
                    init_vel = to_t * 35.0
                msl = SAMMissile(
                    uid=self._next_sam_uid,
                    shooter_uid=r.uid,
                    target_uid=t_uid,
                    profile=sam_p,
                    pos=r.sensor_pos + np.array([0.0, 0.0, 4.0], dtype=np.float64),
                    vel=init_vel,
                    prev_dist=dist,
                    cold_launch=is_cold,
                    is_ir=r.profile.is_passive_ir,
                )
                self._next_sam_uid += 1
                self.sams.append(msl)
                r.ammo_left -= 1
                r.fire_cd = 4.5 if t_spd > 450.0 else r.profile.reload_s
                r.track_dwell[t_uid] = 0.0
                log_fn(f"{r.profile.name}: LAUNCH {sam_p.name} ({dist/1000:.1f} km)")
                break

        # 4. Step active SAM interceptors
        tgt_map = {t[0]: t for t in targets}
        kills: list[tuple[int, int]] = []
        for m in self.sams:
            if not m.active:
                continue
            t = tgt_map.get(m.target_uid)
            if t is None:
                m.active = False
                continue
            t_uid, t_pos, t_vel, t_rcs, t_alive = t
            t_prev = t_pos - t_vel * dt
            # Command-guided RF SAMs lose guidance if their shooter radar is destroyed; IR 9M336 is fire-and-forget
            shooter = self.get_node(m.shooter_uid)
            guided_alive = t_alive and (m.is_ir or (shooter is not None and shooter.alive))
            m.step(dt, t_pos, t_vel, t_prev, guided_alive, self.terrain, target_rcs=t_rcs, rng=self.rng)
            if m.scored_hit:
                kills.append((t_uid, m.uid))
                log_fn(f"INTERCEPTED! {m.profile.name} HIT MUNITION-{t_uid}")
            elif not m.active:
                if shooter is not None and shooter.alive:
                    shooter.assess_cd = max(shooter.assess_cd, 5.0 if shooter.profile.key != "TOR_M1" else 3.5)
        return kills


def build_eastern_iads(terrain: TerrainMap, seed: int = 0, tactic: str = "emcon_blink") -> IADSSector:
    """Spawn a realistic layered Eastern IADS sector inside the 40x40 km theater."""
    rng = np.random.default_rng(seed + 77)

    def _ground(x: float, y: float) -> np.ndarray:
        return np.array([x, y, float(terrain.height(x, y))], dtype=np.float64)

    # S-300PMU / SA-20 core in upper-right quadrant (primary HVT)
    hx = float(rng.uniform(7500.0, 11800.0))
    hy = float(rng.uniform(2500.0, 7500.0))
    hvt_pos = _ground(hx, hy)

    # 4 dispersed 5P85 TELs in a curved arc 180-290 m from 30N6
    tels = []
    for k in range(4):
        ang = math.radians(-140.0 + k * 40.0)
        dist = float(rng.uniform(180.0, 290.0))
        tels.append(_ground(hx + math.cos(ang) * dist, hy + math.sin(ang) * dist))

    radars: list[RadarNode] = [
        RadarNode(
            uid=1,
            profile=RADAR_PROFILES["TOMB_STONE"],
            pos=hvt_pos,
            emitting=(tactic == "continuous"),
            ammo_left=RADAR_PROFILES["TOMB_STONE"].ammo,
            tel_positions=tels,
        ),
        RadarNode(
            uid=2,
            profile=RADAR_PROFILES["CLAM_SHELL"],
            pos=_ground(hx - 420.0, hy + 280.0),
        ),
        RadarNode(
            uid=3,
            profile=RADAR_PROFILES["BIG_BIRD"],
            pos=_ground(min(17000.0, hx + 2800.0), min(16000.0, hy + 2100.0)),
        ),
        RadarNode(
            uid=4,
            profile=RADAR_PROFILES["NEBO_M"],
            pos=_ground(min(17500.0, hx + 4600.0), max(-15000.0, hy - 3400.0)),
        ),
        # Tor-M1 point defense guarding 30N6 (1.6 - 2.6 km forward flank)
        RadarNode(
            uid=5,
            profile=RADAR_PROFILES["TOR_M1"],
            pos=_ground(hx - float(rng.uniform(1600.0, 2600.0)), hy - float(rng.uniform(600.0, 1500.0))),
            ammo_left=RADAR_PROFILES["TOR_M1"].ammo,
        ),
        # Forward Buk ambush battery (shoot-and-scoot capable)
        RadarNode(
            uid=6,
            profile=RADAR_PROFILES["BUK_TELAR"],
            pos=_ground(float(rng.uniform(-1200.0, 2600.0)), float(rng.uniform(-5500.0, -1600.0))),
            ammo_left=RADAR_PROFILES["BUK_TELAR"].ammo,
            scoot_dir=np.array([math.cos(float(rng.uniform(-0.8, 0.8))), math.sin(float(rng.uniform(-0.8, 0.8))), 0.0]),
        ),
        RadarNode(
            uid=7,
            profile=RADAR_PROFILES["SNOW_DRIFT"],
            pos=_ground(float(rng.uniform(1500.0, 4800.0)), float(rng.uniform(-7500.0, -4000.0))),
        ),
        # Gazetchik-E RF decoy offset 420-560 m from 30N6
        RadarNode(
            uid=8,
            profile=RADAR_PROFILES["GAZETCHIK_E"],
            pos=_ground(hx - float(rng.uniform(400.0, 560.0)), hy - float(rng.uniform(260.0, 480.0))),
            emitting=False,
        ),
        # 2 passive IR 9K333 Verba MANPADS teams guarding opposite flanks (zero RF emission)
        RadarNode(
            uid=9,
            profile=RADAR_PROFILES["VERBA_MANPADS"],
            pos=_ground(hx - float(rng.uniform(650.0, 1150.0)), hy + float(rng.uniform(350.0, 850.0))),
            emitting=False,
            ammo_left=RADAR_PROFILES["VERBA_MANPADS"].ammo,
        ),
        RadarNode(
            uid=10,
            profile=RADAR_PROFILES["VERBA_MANPADS"],
            pos=_ground(hx + float(rng.uniform(650.0, 1150.0)), hy - float(rng.uniform(350.0, 850.0))),
            emitting=False,
            ammo_left=RADAR_PROFILES["VERBA_MANPADS"].ammo,
        ),
    ]
    return IADSSector(radars=radars, terrain=terrain, tactic=tactic, seed=seed)
