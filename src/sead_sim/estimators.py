"""Bearings-only target localization (EKF, UKF, 8-hyp RPEKF), CRLB/FIM, ESM decoy rejection, and INS drift."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from sead_sim.iads import RADAR_PROFILES, RadarNode


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def bearing_sigma_rad(freq_ghz: float) -> float:
    """Wavelength-dependent passive interferometer bearing noise (sigma ~ lambda / D)."""
    if freq_ghz < 1.5:
        return math.radians(12.0)  # Effectively out of band for 2-18 GHz seeker
    # Scales cleanly: Ku (16.5 GHz) ~ 0.72 deg, X (9.2 GHz) ~ 0.95 deg, S (3.0 GHz) ~ 2.1 deg
    deg = max(0.65, min(3.2, 0.55 + 4.4 / math.sqrt(freq_ghz)))
    return math.radians(deg)


@dataclass(frozen=True)
class EmitterMeasurement:
    """Single passive ESM intercept measurement (bearing + RF fingerprint)."""

    emitter_uid: int
    sensor_pos: np.ndarray     # (x, y, z) observer position
    bearing_rad: float         # noisy azimuth in ENU (0=East, +CCW)
    elev_rad: float            # noisy elevation
    sigma_rad: float
    freq_ghz: float
    prf_hz: float
    pw_us: float
    scan_mode: str
    true_label: str = ""


@dataclass(frozen=True)
class ESMClassification:
    """ESM fingerprint match result rejecting RF decoys and flagging out-of-band VHF."""

    matched_key: str
    display_name: str
    is_decoy: bool
    out_of_band: bool
    priority: int
    confidence: float


def classify_emitter(meas: EmitterMeasurement) -> ESMClassification:
    """Classify an intercepted emitter via (band, PRF, pulse width, scan mode)."""
    if meas.freq_ghz < 1.8:
        return ESMClassification("NEBO_M", "Nebo-M [VHF OOB]", False, True, 0, 0.95)
    if meas.scan_mode == "DECOY_CW" or (
        abs(meas.freq_ghz - 9.2) < 0.6 and 1500.0 <= meas.prf_hz <= 2150.0 and meas.pw_us > 3.5
    ):
        return ESMClassification("GAZETCHIK_E", "Gazetchik-E [DECOY]", True, False, -1, 0.94)

    best_key = "UNKNOWN"
    best_dist = 1e9
    for key, p in RADAR_PROFILES.items():
        if p.is_decoy or p.out_of_band:
            continue
        df = abs(meas.freq_ghz - p.freq_ghz) / max(p.freq_ghz, 0.5)
        dp = abs(meas.prf_hz - p.prf_hz) / max(p.prf_hz, 50.0)
        dw = abs(meas.pw_us - p.pw_us) / max(p.pw_us, 0.5)
        score = 2.0 * df + 1.5 * dp + 1.0 * dw
        if score < best_dist:
            best_dist = score
            best_key = key

    prof = RADAR_PROFILES[best_key]
    conf = max(0.25, min(0.99, math.exp(-best_dist * 0.8)))
    return ESMClassification(
        matched_key=best_key,
        display_name=prof.nato_name,
        is_decoy=False,
        out_of_band=False,
        priority=prof.hvt_priority,
        confidence=conf,
    )


def sample_esm_measurement(
    sensor_pos: np.ndarray,
    radar: RadarNode,
    rng: np.random.Generator,
) -> EmitterMeasurement | None:
    """Generate a noisy bearing + RF fingerprint intercept if in seeker band."""
    if not radar.alive or not radar.emitting or radar.profile.out_of_band:
        return None
    sp = radar.sensor_pos
    dx = float(sp[0] - sensor_pos[0])
    dy = float(sp[1] - sensor_pos[1])
    dz = float(sp[2] - sensor_pos[2])
    horiz = max(1.0, math.hypot(dx, dy))
    sigma = bearing_sigma_rad(radar.profile.freq_ghz)
    b_noisy = wrap_angle(math.atan2(dy, dx) + float(rng.normal(0.0, sigma)))
    e_noisy = math.atan2(dz, horiz) + float(rng.normal(0.0, sigma * 1.1))
    return EmitterMeasurement(
        emitter_uid=radar.uid,
        sensor_pos=sensor_pos.copy(),
        bearing_rad=b_noisy,
        elev_rad=e_noisy,
        sigma_rad=sigma,
        freq_ghz=radar.profile.freq_ghz + float(rng.normal(0.0, 0.03)),
        prf_hz=radar.profile.prf_hz + float(rng.normal(0.0, 12.0)),
        pw_us=max(0.2, radar.profile.pw_us + float(rng.normal(0.0, 0.05))),
        scan_mode=radar.profile.scan_mode,
        true_label=radar.profile.key,
    )


def _bearing_jacobian(state: np.ndarray, sensor_xy: np.ndarray) -> tuple[float, np.ndarray]:
    dx = float(state[0] - sensor_xy[0])
    dy = float(state[1] - sensor_xy[1])
    r2 = max(dx * dx + dy * dy, 25.0)
    h = math.atan2(dy, dx)
    H = np.array([[-dy / r2, dx / r2, 0.0, 0.0]], dtype=np.float64)
    return h, H


def _ekf_cv_mats(dt: float, q_acc: float) -> tuple[np.ndarray, np.ndarray]:
    F = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    q2 = q_acc * q_acc
    Q = q2 * np.array(
        [
            [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
            [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
            [0.5 * dt3, 0.0, dt2, 0.0],
            [0.0, 0.5 * dt3, 0.0, dt2],
        ],
        dtype=np.float64,
    )
    return F, Q


def _cov_ellipse_3sigma(cov_xy: np.ndarray) -> tuple[float, float, float]:
    """Return `(semi_major_m, semi_minor_m, angle_rad)` for the 3-sigma 2D ellipse."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_xy + cov_xy.T))
    eigvals = np.maximum(eigvals, 1.0)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    a = min(15000.0, 3.0 * math.sqrt(float(eigvals[0])))
    b = min(15000.0, 3.0 * math.sqrt(float(eigvals[1])))
    ang = math.atan2(float(eigvecs[1, 0]), float(eigvecs[0, 0]))
    return a, b, ang


class CartesianEKF:
    """Naive single-hypothesis Cartesian bearings-only EKF (classic divergence baseline)."""

    def __init__(self, q_acc: float = 0.35, init_range_m: float = 16000.0, init_vel_std: float = 6.0) -> None:
        self.q_acc = q_acc
        self.init_range_m = init_range_m
        self.init_vel_std = init_vel_std
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1e8
        self.initialized = False

    def predict(self, dt: float) -> None:
        if not self.initialized:
            return
        F, Q = _ekf_cv_mats(dt, self.q_acc)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, sensor_xy: np.ndarray, bearing_rad: float, sigma_rad: float) -> None:
        if not self.initialized:
            cx = float(sensor_xy[0]) + self.init_range_m * math.cos(bearing_rad)
            cy = float(sensor_xy[1]) + self.init_range_m * math.sin(bearing_rad)
            self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([5500.0 ** 2, 5500.0 ** 2, self.init_vel_std ** 2, self.init_vel_std ** 2])
            self.initialized = True
            return

        h, H = _bearing_jacobian(self.x, sensor_xy)
        y = wrap_angle(bearing_rad - h)
        R = sigma_rad * sigma_rad
        S = float((H @ self.P @ H.T)[0, 0] + R)
        K = (self.P @ H.T) / max(S, 1e-12)
        self.x = self.x + (K[:, 0] * y)
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + (K * R) @ K.T

    def pos_estimate(self) -> np.ndarray:
        return self.x[:2].copy()

    def cov_xy(self) -> np.ndarray:
        return self.P[:2, :2].copy()

    def ellipse_3sigma(self) -> tuple[float, float, float]:
        return _cov_ellipse_3sigma(self.P[:2, :2])


class BearingsUKF:
    """Merwe scaled sigma-point UKF on 4D Cartesian state `[x, y, vx, vy]`."""

    def __init__(self, q_acc: float = 0.25, init_range_m: float = 16000.0) -> None:
        self.q_acc = q_acc
        self.init_range_m = init_range_m
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1e8
        self.initialized = False
        self.n = 4
        alpha, beta, kappa = 0.35, 2.0, 0.0
        lam = alpha * alpha * (self.n + kappa) - self.n
        self.scale = math.sqrt(self.n + lam)
        self.wm = np.full(2 * self.n + 1, 0.5 / (self.n + lam))
        self.wc = self.wm.copy()
        self.wm[0] = lam / (self.n + lam)
        self.wc[0] = self.wm[0] + (1.0 - alpha * alpha + beta)

    def _sigma_points(self) -> np.ndarray:
        P_sym = 0.5 * (self.P + self.P.T) + np.eye(self.n) * 1e-4
        try:
            L = np.linalg.cholesky(P_sym)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(P_sym)
            L = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-4)))
        pts = np.zeros((2 * self.n + 1, self.n), dtype=np.float64)
        pts[0] = self.x
        for i in range(self.n):
            col = self.scale * L[:, i]
            pts[i + 1] = self.x + col
            pts[self.n + 1 + i] = self.x - col
        return pts

    def predict(self, dt: float) -> None:
        if not self.initialized:
            return
        F, Q = _ekf_cv_mats(dt, self.q_acc)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, sensor_xy: np.ndarray, bearing_rad: float, sigma_rad: float) -> None:
        if not self.initialized:
            cx = float(sensor_xy[0]) + self.init_range_m * math.cos(bearing_rad)
            cy = float(sensor_xy[1]) + self.init_range_m * math.sin(bearing_rad)
            self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([6500.0 ** 2, 6500.0 ** 2, 5.0 ** 2, 5.0 ** 2])
            self.initialized = True
            return

        sigmas = self._sigma_points()
        zs = np.array(
            [math.atan2(s[1] - sensor_xy[1], s[0] - sensor_xy[0]) for s in sigmas],
            dtype=np.float64,
        )
        # Circular mean around zs[0]
        ref = float(zs[0])
        z_mean = wrap_angle(ref + float(np.sum(self.wm * np.array([wrap_angle(z - ref) for z in zs]))))
        S = sigma_rad * sigma_rad
        Pxz = np.zeros(4, dtype=np.float64)
        for i in range(len(sigmas)):
            dz = wrap_angle(float(zs[i]) - z_mean)
            S += float(self.wc[i]) * dz * dz
            Pxz += float(self.wc[i]) * (sigmas[i] - self.x) * dz
        K = Pxz / max(S, 1e-12)
        innov = wrap_angle(bearing_rad - z_mean)
        self.x = self.x + K * innov
        self.P = self.P - np.outer(K, K) * S
        self.P = 0.5 * (self.P + self.P.T)
        eigvals, eigvecs = np.linalg.eigh(self.P)
        self.P = eigvecs @ np.diag(np.maximum(eigvals, 1.0)) @ eigvecs.T

    def pos_estimate(self) -> np.ndarray:
        return self.x[:2].copy()

    def cov_xy(self) -> np.ndarray:
        return self.P[:2, :2].copy()

    def ellipse_3sigma(self) -> tuple[float, float, float]:
        return _cov_ellipse_3sigma(self.P[:2, :2])


class RangeParameterizedEKF:
    """8-component Range-Parameterized EKF (Gaussian mixture bank along initial LOS)."""

    def __init__(
        self,
        n_hyps: int = 8,
        r_min_m: float = 2500.0,
        r_max_m: float = 26000.0,
        q_acc: float = 0.12,
        vel_std: float = 2.0,
    ) -> None:
        self.n_hyps = int(n_hyps)
        self.r_centers = np.geomspace(r_min_m, r_max_m, self.n_hyps)
        self.q_acc = q_acc
        self.vel_std = vel_std
        self.xs: list[np.ndarray] = []
        self.Ps: list[np.ndarray] = []
        self.weights = np.full(self.n_hyps, 1.0 / self.n_hyps, dtype=np.float64)
        self.initialized = False
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1e8

    def predict(self, dt: float) -> None:
        if not self.initialized:
            return
        F, Q = _ekf_cv_mats(dt, self.q_acc)
        for i in range(self.n_hyps):
            self.xs[i] = F @ self.xs[i]
            self.Ps[i] = F @ self.Ps[i] @ F.T + Q
        self._fuse_moments()

    def update(self, sensor_xy: np.ndarray, bearing_rad: float, sigma_rad: float) -> None:
        if not self.initialized:
            cb, sb = math.cos(bearing_rad), math.sin(bearing_rad)
            u_r = np.array([cb, sb], dtype=np.float64)
            u_c = np.array([-sb, cb], dtype=np.float64)
            rot = np.column_stack([u_r, u_c])
            self.xs = []
            self.Ps = []
            for r in self.r_centers:
                pos = sensor_xy[:2] + r * u_r
                self.xs.append(np.array([pos[0], pos[1], 0.0, 0.0], dtype=np.float64))
                sr = max(550.0, 0.24 * float(r))
                sc = max(250.0, float(r) * sigma_rad * 1.4)
                p_xy = rot @ np.diag([sr * sr, sc * sc]) @ rot.T
                P = np.zeros((4, 4), dtype=np.float64)
                P[:2, :2] = p_xy
                P[2, 2] = self.vel_std ** 2
                P[3, 3] = self.vel_std ** 2
                self.Ps.append(P)
            self.weights = np.full(self.n_hyps, 1.0 / self.n_hyps, dtype=np.float64)
            self.initialized = True
            self._fuse_moments()
            return

        R = sigma_rad * sigma_rad
        log_w = np.log(np.maximum(self.weights, 1e-12))
        for i in range(self.n_hyps):
            h, H = _bearing_jacobian(self.xs[i], sensor_xy)
            y = wrap_angle(bearing_rad - h)
            S = max(1e-12, float((H @ self.Ps[i] @ H.T)[0, 0] + R))
            K = (self.Ps[i] @ H.T) / S
            self.xs[i] = self.xs[i] + K[:, 0] * y
            I_KH = np.eye(4) - K @ H
            self.Ps[i] = I_KH @ self.Ps[i] @ I_KH.T + (K * R) @ K.T
            # Bayesian Gaussian likelihood update for mixture hypothesis weight
            log_w[i] += -0.5 * (math.log(2.0 * math.pi * S) + (y * y) / S)

        log_w -= float(np.max(log_w))
        w = np.exp(np.clip(log_w, -40.0, 0.0)) + 1e-6
        self.weights = w / float(np.sum(w))
        self._fuse_moments()

    def _fuse_moments(self) -> None:
        mean = np.zeros(4, dtype=np.float64)
        for w, x in zip(self.weights, self.xs):
            mean += w * x
        cov = np.zeros((4, 4), dtype=np.float64)
        for w, x, P in zip(self.weights, self.xs, self.Ps):
            d = x - mean
            cov += w * (P + np.outer(d, d))
        self.x = mean
        self.P = 0.5 * (cov + cov.T)

    def pos_estimate(self) -> np.ndarray:
        return self.x[:2].copy()

    def cov_xy(self) -> np.ndarray:
        return self.P[:2, :2].copy()

    def ellipse_3sigma(self) -> tuple[float, float, float]:
        return _cov_ellipse_3sigma(self.P[:2, :2])


class CRLBTracker:
    """Sequential Fisher Information Matrix & Cramér-Rao Lower Bound tracker (2D pos)."""

    def __init__(self) -> None:
        self.J = np.eye(2, dtype=np.float64) * 1e-9  # Weak ridge until observable

    def update(self, sensor_xy: np.ndarray, target_xy: np.ndarray, sigma_rad: float) -> None:
        dx = float(target_xy[0] - sensor_xy[0])
        dy = float(target_xy[1] - sensor_xy[1])
        r2 = max(dx * dx + dy * dy, 25.0)
        h = np.array([-dy / r2, dx / r2], dtype=np.float64)
        self.J += np.outer(h, h) / (sigma_rad * sigma_rad)

    def pos_rmse_bound(self) -> float:
        cov = np.linalg.inv(self.J)
        return math.sqrt(max(0.0, float(np.trace(cov))))

    def best_observability_heading(
        self,
        sensor_xy: np.ndarray,
        est_target_xy: np.ndarray,
        speed_mps: float,
        sigma_rad: float,
        lookahead_s: float = 8.0,
        n_samples: int = 12,
    ) -> float:
        """Choose heading maximizing log-det(FIM) over the next `lookahead_s` seconds."""
        best_score = -1e18
        base_ang = math.atan2(float(est_target_xy[1] - sensor_xy[1]), float(est_target_xy[0] - sensor_xy[0]))
        best_hdg = base_ang + math.radians(65.0)
        for off_deg in np.linspace(-80.0, 80.0, n_samples):
            if abs(off_deg) < 18.0:
                continue
            hdg = base_ang + math.radians(float(off_deg))
            J_pred = self.J.copy()
            for k in (0.5, 1.0):
                px = float(sensor_xy[0]) + math.cos(hdg) * speed_mps * lookahead_s * k
                py = float(sensor_xy[1]) + math.sin(hdg) * speed_mps * lookahead_s * k
                dx = float(est_target_xy[0]) - px
                dy = float(est_target_xy[1]) - py
                r2 = max(dx * dx + dy * dy, 25.0)
                h = np.array([-dy / r2, dx / r2], dtype=np.float64)
                J_pred += np.outer(h, h) / (sigma_rad * sigma_rad)
            sign, logdet = np.linalg.slogdet(J_pred)
            score = float(logdet) if sign > 0 else -1e18
            if score > best_score:
                best_score = score
                best_hdg = hdg
        return best_hdg


class INSDriftModel:
    """Accumulates IMU/INS horizontal position drift when flying without RF/EO/GNSS updates."""

    def __init__(self, drift_rate_mps: float, rng: np.random.Generator) -> None:
        self.drift_rate_mps = float(drift_rate_mps)
        self.rng = rng
        self.offset = np.zeros(2, dtype=np.float64)
        self.blind_time = 0.0

    def step_blind(self, dt: float) -> None:
        self.blind_time += dt
        self.offset += self.rng.normal(0.0, self.drift_rate_mps * math.sqrt(dt), size=2)

    def reset_fix(self) -> None:
        self.blind_time = 0.0
        self.offset *= 0.0

    @property
    def drift_m(self) -> float:
        return float(np.linalg.norm(self.offset))


def make_estimator(name: str):
    key = name.lower().strip()
    if key == "ekf":
        return CartesianEKF()
    if key == "ukf":
        return BearingsUKF()
    if key == "rpekf":
        return RangeParameterizedEKF()
    raise ValueError(f"Unknown estimator: {name}")
