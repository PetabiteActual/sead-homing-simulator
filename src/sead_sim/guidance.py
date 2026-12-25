"""Munition profiles (Harop loiterer & AARGM-ER supersonic ARM), FSM states, and terminal guidance laws."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from sead_sim.iads import GRAVITY, air_density_ratio

FSM_NOE_INGRESS = "NOE_INGRESS"
FSM_OBS_WEAVE = "OBS_WEAVE"
FSM_LOITER_HOLD = "LOITER_HOLD"
FSM_POP_UP = "POP_UP"
FSM_TERMINAL_DIVE = "TERMINAL_DIVE"
FSM_SUPPRESS_DIVERT = "SUPPRESS_DIVERT"
FSM_IMPACT = "IMPACT"
FSM_DESTROYED = "DESTROYED"
FSM_MISS = "MISS"


@dataclass(frozen=True)
class MunitionProfile:
    """Physical, propulsion, sensor, and endurance profile for a SEAD munition."""

    key: str
    name: str
    is_rocket: bool
    cruise_speed_mps: float
    dive_speed_mps: float
    rcs_m2: float
    max_g: float
    ins_drift_mps: float
    eo_ir_lock_m: float
    mmwave_lock_m: float
    lethal_radius_m: float
    # Dual-pulse rocket parameters (used for AARGM-ER, sourced from missile datasheet)
    mass0_kg: float = 120.0
    fuel1_kg: float = 0.0
    thrust1_n: float = 0.0
    burn1_s: float = 0.0
    start_delay_s: float = 0.0
    fuel2_kg: float = 0.0
    thrust2_n: float = 0.0
    burn2_s: float = 0.0
    stage2_min_time_s: float = 0.0
    stage2_max_speed_mps: float = 9999.0
    drag_area_k: float = 0.03
    max_speed_mps: float = 125.0


MUNITION_PROFILES: dict[str, MunitionProfile] = {
    "HAROP": MunitionProfile(
        key="HAROP",
        name="Harop-Class Loiterer",
        is_rocket=False,
        cruise_speed_mps=82.0,
        dive_speed_mps=135.0,
        rcs_m2=0.08,
        max_g=6.0,
        ins_drift_mps=0.22,
        eo_ir_lock_m=1500.0,
        mmwave_lock_m=0.0,
        lethal_radius_m=22.0,
        max_speed_mps=145.0,
    ),
    "AARGM_ER": MunitionProfile(
        key="AARGM_ER",
        name="AGM-88G AARGM-ER",
        is_rocket=True,
        cruise_speed_mps=680.0,
        dive_speed_mps=880.0,
        rcs_m2=0.15,
        max_g=26.0,
        ins_drift_mps=0.04,  # GNSS/INS low drift
        eo_ir_lock_m=0.0,
        mmwave_lock_m=3500.0,  # 94 GHz active mmWave imaging radar
        lethal_radius_m=24.0,
        mass0_kg=467.0,
        fuel1_kg=130.0,
        thrust1_n=24150.0,
        burn1_s=12.0,
        start_delay_s=0.5,
        fuel2_kg=70.0,
        thrust2_n=4255.0,
        burn2_s=40.0,
        stage2_min_time_s=12.5,
        stage2_max_speed_mps=725.0,
        drag_area_k=0.012,
        max_speed_mps=1080.0,
    ),
}


@dataclass
class MunitionState:
    """Dynamic 3D state of one autonomous SEAD munition."""

    uid: int
    role: str                    # "striker" | "suppressor" | "aargm"
    profile: MunitionProfile
    pos: np.ndarray
    vel: np.ndarray
    fsm: str = FSM_NOE_INGRESS
    age: float = 0.0
    alive: bool = True
    impacted: bool = False
    target_uid: int = 1
    wp_idx: int = 1
    weave_timer: float = 0.0
    weave_sign: float = 1.0
    stage2_started: bool = False
    stage2_t0: float = 0.0
    motor_burn: bool = False
    exposure_time_s: float = 0.0
    loiter_time_s: float = 0.0
    eo_locked: bool = False
    mmwave_locked: bool = False
    path_history: list[np.ndarray] = field(default_factory=list)

    def speed(self) -> float:
        return math.sqrt(float(self.vel[0] ** 2 + self.vel[1] ** 2 + self.vel[2] ** 2))

    def unit_vel(self) -> np.ndarray:
        s = self.speed()
        if s < 1e-6:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return self.vel / s

    def rocket_mass_and_thrust(self) -> tuple[float, float, bool]:
        p = self.profile
        t = self.age
        m_dry = p.mass0_kg - p.fuel1_kg - p.fuel2_kg
        if t < p.start_delay_s:
            return p.mass0_kg, 0.0, False
        t1 = t - p.start_delay_s
        if t1 <= p.burn1_s:
            frac = t1 / max(p.burn1_s, 1e-6)
            return p.mass0_kg - p.fuel1_kg * frac, p.thrust1_n, True
        # Dual-pulse sustain ignites after min_time and once speed <= 725 m/s
        if not self.stage2_started and t >= p.stage2_min_time_s and self.speed() <= p.stage2_max_speed_mps:
            self.stage2_started = True
            self.stage2_t0 = t
        if self.stage2_started:
            t2 = t - self.stage2_t0
            if t2 <= p.burn2_s:
                frac = t2 / max(p.burn2_s, 1e-6)
                return m_dry + p.fuel2_kg * (1.0 - frac), p.thrust2_n, True
        return m_dry, 0.0, False

    def step_with_accel(self, a_lat_cmd: np.ndarray, speed_target: float, dt: float) -> None:
        """Advance velocity & position honoring G limit, prop/rocket propulsion, and speed cap."""
        self.age += dt
        spd = max(self.speed(), 1e-3)
        fwd = self.vel / spd

        # Project commanded lateral acceleration perpendicular to velocity & clamp G
        a_lat = a_lat_cmd - float(np.dot(a_lat_cmd, fwd)) * fwd
        a_max = self.profile.max_g * GRAVITY
        an = float(np.linalg.norm(a_lat))
        if an > a_max:
            a_lat = a_lat * (a_max / an)

        if self.profile.is_rocket:
            mass, thrust_n, burning = self.rocket_mass_and_thrust()
            self.motor_burn = burning
            rho = air_density_ratio(float(self.pos[2]))
            drag_n = rho * self.profile.drag_area_k * spd * spd
            a_tan = (thrust_n - drag_n) / max(mass, 10.0) - GRAVITY * float(fwd[2])
        else:
            self.motor_burn = False
            # Electric/propeller speed governor with mild gravity coupling in dive
            a_tan = max(-18.0, min(18.0, (speed_target - spd) * 1.4))

        new_vel = self.vel + (a_tan * fwd + a_lat) * dt
        new_spd = float(np.linalg.norm(new_vel))
        if new_spd > self.profile.max_speed_mps:
            new_vel = new_vel * (self.profile.max_speed_mps / new_spd)
        elif not self.profile.is_rocket and new_spd < 38.0:
            new_vel = new_vel * (38.0 / max(new_spd, 1e-3))
        self.vel = new_vel
        self.pos = self.pos + self.vel * dt


def steer_to_direction(vel: np.ndarray, desired_dir: np.ndarray, gain: float = 48.0) -> np.ndarray:
    """Smooth lateral acceleration turning velocity toward `desired_dir`."""
    spd = max(float(np.linalg.norm(vel)), 1e-3)
    fwd = vel / spd
    dn = float(np.linalg.norm(desired_dir))
    if dn < 1e-6:
        return np.zeros(3, dtype=np.float64)
    d_hat = desired_dir / dn
    return gain * (d_hat - fwd)


def pure_pursuit_accel(m_pos: np.ndarray, m_vel: np.ndarray, t_pos: np.ndarray) -> np.ndarray:
    """Pure Pursuit: steer nose directly at the target estimate."""
    rel = t_pos - m_pos
    return steer_to_direction(m_vel, rel, gain=85.0)


def true_pn_accel(
    m_pos: np.ndarray,
    m_vel: np.ndarray,
    t_pos: np.ndarray,
    t_vel: np.ndarray,
    nav_n: float = 4.0,
) -> np.ndarray:
    """3D True Proportional Navigation: a_c = N * V_c * (omega x u_LOS) + gravity bias."""
    r_vec = t_pos - m_pos
    r = max(float(np.linalg.norm(r_vec)), 1.0)
    u = r_vec / r
    v_rel = t_vel - m_vel
    vc = float(-np.dot(v_rel, u))
    omega = np.cross(r_vec, v_rel) / max(r * r, 1.0)
    return nav_n * max(vc, 55.0) * np.cross(omega, u)


def impact_angle_biased_pn(
    m_pos: np.ndarray,
    m_vel: np.ndarray,
    t_pos: np.ndarray,
    t_vel: np.ndarray,
    nav_n: float = 4.2,
    desired_pitch_deg: float = -75.0,
) -> np.ndarray:
    """Impact-Angle-Constrained Biased PN (OGL-inspired steep top-down terminal dive).

    Drives flight-path angle steeply downward past Tor-M1's >68 deg overhead blind cone
    while retaining proportional-navigation lead against moving shoot-and-scoot targets.
    """
    r_vec = t_pos - m_pos
    r = max(float(np.linalg.norm(r_vec)), 1.0)
    horiz = math.hypot(float(r_vec[0]), float(r_vec[1]))
    u = r_vec / r
    v_rel = t_vel - m_vel
    vc = float(-np.dot(v_rel, u))
    omega = np.cross(r_vec, v_rel) / max(r * r, 1.0)

    if r <= 650.0 or horiz <= 450.0:
        return 4.6 * max(vc, 55.0) * np.cross(omega, u)

    a_pn = nav_n * max(vc, 55.0) * np.cross(omega, u)
    cur_elev = math.atan2(float(r_vec[2]), max(horiz, 1.0))
    v_h = max(math.hypot(float(m_vel[0]), float(m_vel[1])), 1.0)
    gamma = math.atan2(float(m_vel[2]), v_h)
    gamma_pred = 3.0 * cur_elev - 2.0 * gamma
    des_elev = math.radians(desired_pitch_deg)
    # Mild upward shaping only if already diving downward too shallowly (never climbs upward)
    if gamma_pred > des_elev + math.radians(5.0) and float(m_vel[2]) < -5.0:
        fade = max(0.0, min(1.0, (horiz - 450.0) / 700.0))
        bias_z = min(6.5, (gamma_pred - des_elev) * 8.0) * fade
        return a_pn + np.array([0.0, 0.0, bias_z], dtype=np.float64)
    return a_pn
