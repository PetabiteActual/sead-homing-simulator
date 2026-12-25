"""10 Hz 3D SEAD simulation engine (Harop solo, 2x Coop Harop, AARGM-ER) + trajectory recorder."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from sead_sim.estimators import (
    CRLBTracker,
    INSDriftModel,
    RangeParameterizedEKF,
    bearing_sigma_rad,
    classify_emitter,
    make_estimator,
    sample_esm_measurement,
    wrap_angle,
)
from sead_sim.guidance import (
    FSM_DESTROYED,
    FSM_IMPACT,
    FSM_LOITER_HOLD,
    FSM_MISS,
    FSM_NOE_INGRESS,
    FSM_OBS_WEAVE,
    FSM_POP_UP,
    FSM_SUPPRESS_DIVERT,
    FSM_TERMINAL_DIVE,
    MUNITION_PROFILES,
    MunitionState,
    impact_angle_biased_pn,
    pure_pursuit_accel,
    steer_to_direction,
    true_pn_accel,
)
from sead_sim.iads import IADSSector, RadarNode, build_eastern_iads, segment_cpa_distance
from sead_sim.planner import (
    PlanResult,
    plan_astar_2d,
    plan_straight_line,
    plan_theta_star_3d,
)
from sead_sim.terrain import RiskGrid, TerrainMap

SIM_DT: float = 0.10  # 10 Hz physics


@dataclass
class MissionResult:
    """Quantitative outcome and GNC error metrics for one SEAD mission run."""

    mode: str
    tactic: str
    planner: str
    estimator: str
    guidance: str
    seed: int
    hvt_destroyed: bool
    tor_destroyed: bool
    survived: bool
    intercepted: bool
    cep_m: float
    exposure_time_s: float
    plan_risk_integral: float
    plan_length_m: float
    sim_time_s: float
    final_est_err_m: float
    final_crlb_m: float
    decoy_rejections: int
    sam_launches: int
    loiter_time_s: float
    impact_angle_deg: float
    time_to_fix_s: float
    err_history: list[tuple[float, float, float, float]] = field(default_factory=list)  # (t, err, crlb, 3sig_a)
    trajectory: dict[str, Any] = field(default_factory=dict)


def _select_plan(
    planner_name: str,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    terrain: TerrainMap,
    risk_grid: RiskGrid,
    clearance_m: float = 95.0,
) -> PlanResult:
    key = planner_name.lower().strip()
    if key == "straight":
        return plan_straight_line(start_xy, goal_xy, terrain, risk_grid, clearance_m)
    if key == "astar":
        return plan_astar_2d(start_xy, goal_xy, terrain, risk_grid, clearance_m)
    if key == "theta_star":
        return plan_theta_star_3d(start_xy, goal_xy, terrain, risk_grid, clearance_m)
    raise ValueError(f"Unknown planner: {planner_name}")


def _build_start_vel(p0: np.ndarray, p1: np.ndarray, speed: float) -> np.ndarray:
    d = p1 - p0
    dn = float(np.linalg.norm(d))
    if dn < 1e-3:
        return np.array([speed, 0.0, 0.0], dtype=np.float64)
    return (d / dn) * speed


def _guidance_accel(
    law: str,
    m_pos: np.ndarray,
    m_vel: np.ndarray,
    t_pos: np.ndarray,
    t_vel: np.ndarray,
) -> np.ndarray:
    key = law.lower().strip()
    if key == "pp":
        return pure_pursuit_accel(m_pos, m_vel, t_pos)
    if key == "tpn":
        return true_pn_accel(m_pos, m_vel, t_pos, t_vel, nav_n=4.0)
    if key == "ogl":
        return impact_angle_biased_pn(m_pos, m_vel, t_pos, t_vel, nav_n=4.2, desired_pitch_deg=-75.0)
    raise ValueError(f"Unknown guidance law: {law}")


def run_sead_mission(
    mode: str = "harop_solo",
    tactic: str = "emcon_blink",
    planner: str = "theta_star",
    estimator: str = "rpekf",
    guidance: str = "ogl",
    target_role: str = "hvt",
    seed: int = 42,
    record_trajectory: bool = False,
    record_stride: int = 4,
    max_time_s: float = 640.0,
) -> MissionResult:
    """Run a complete 3D SEAD mission simulation at 20 Hz."""
    rng = np.random.default_rng(seed)
    terrain = TerrainMap(seed=seed)
    iads = build_eastern_iads(terrain, seed=seed, tactic=tactic)

    target_node: RadarNode = iads.hvt
    if target_role == "buk":
        buk = next((r for r in iads.radars if r.profile.key == "BUK_TELAR"), None)
        if buk is not None:
            target_node = buk
    tor_node = next((r for r in iads.radars if r.profile.key == "TOR_M1"), None)

    risk_grid = terrain.build_risk_grid(iads.radars, grid_n=61, clearance_m=95.0, target_rcs=0.08)

    # Approximate pre-mission ELINT cue (AARGM-ER carries tighter pre-briefed GNSS coordinates)
    if mode == "aargm_er":
        cue_offset = rng.normal(0.0, 28.0, size=2)
    else:
        cue_offset = rng.normal(0.0, 900.0, size=2)
    cue_xy = (float(target_node.pos[0] + cue_offset[0]), float(target_node.pos[1] + cue_offset[1]))
    tor_cue = (
        (float(tor_node.pos[0] + rng.normal(0.0, 600.0)), float(tor_node.pos[1] + rng.normal(0.0, 600.0)))
        if tor_node is not None
        else cue_xy
    )

    munitions: list[MunitionState] = []
    plans: list[PlanResult] = []
    if mode == "harop_solo":
        s_xy = (-10500.0, -7800.0)
        plan = _select_plan(planner, s_xy, cue_xy, terrain, risk_grid, clearance_m=95.0)
        plans.append(plan)
        p0 = plan.waypoints[0].copy()
        vel0 = _build_start_vel(p0, plan.waypoints[min(1, len(plan.waypoints) - 1)], 82.0)
        munitions.append(MunitionState(uid=1, role="striker", profile=MUNITION_PROFILES["HAROP"], pos=p0, vel=vel0))
    elif mode == "harop_coop":
        s1_xy = (-11200.0, -5600.0)
        s2_xy = (-8800.0, -9400.0)
        p1 = _select_plan(planner, s1_xy, tor_cue, terrain, risk_grid, clearance_m=95.0)
        p2 = _select_plan(planner, s2_xy, cue_xy, terrain, risk_grid, clearance_m=95.0)
        plans.extend([p1, p2])
        m1 = MunitionState(
            uid=1,
            role="suppressor",
            profile=MUNITION_PROFILES["HAROP"],
            pos=p1.waypoints[0].copy(),
            vel=_build_start_vel(p1.waypoints[0], p1.waypoints[min(1, len(p1.waypoints) - 1)], 82.0),
            target_uid=tor_node.uid if tor_node is not None else target_node.uid,
        )
        m2 = MunitionState(
            uid=2,
            role="striker",
            profile=MUNITION_PROFILES["HAROP"],
            pos=p2.waypoints[0].copy(),
            vel=_build_start_vel(p2.waypoints[0], p2.waypoints[min(1, len(p2.waypoints) - 1)], 82.0),
            target_uid=target_node.uid,
        )
        munitions.extend([m1, m2])
    elif mode == "aargm_er":
        s_xy = (-14000.0, -10000.0)
        plan = _select_plan("straight", s_xy, cue_xy, terrain, risk_grid, clearance_m=4600.0)
        plans.append(plan)
        p0 = np.array([s_xy[0], s_xy[1], float(terrain.height(*s_xy)) + 4600.0], dtype=np.float64)
        to_t = np.array([cue_xy[0] - s_xy[0], cue_xy[1] - s_xy[1], 1000.0], dtype=np.float64)
        to_t /= max(float(np.linalg.norm(to_t)), 1.0)
        munitions.append(
            MunitionState(
                uid=1,
                role="aargm",
                profile=MUNITION_PROFILES["AARGM_ER"],
                pos=p0,
                vel=to_t * 360.0,
                target_uid=target_node.uid,
            )
        )
        max_time_s = min(max_time_s, 90.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    main_plan = plans[-1]
    flt = make_estimator(estimator)
    crlb = CRLBTracker()
    tor_flt = RangeParameterizedEKF(n_hyps=6, r_min_m=2500.0, r_max_m=28000.0)
    ins_drift = INSDriftModel(munitions[0].profile.ins_drift_mps, rng)

    events: list[tuple[float, str]] = []
    esm_table: dict[int, dict[str, Any]] = {}
    decoy_rejections = 0
    seen_decoys: set[int] = set()
    time_to_fix_s = -1.0
    intercepted = False
    hvt_destroyed = False
    tor_destroyed = False
    cep_m = 9999.0
    impact_angle_deg = 0.0
    sim_time = 0.0
    err_history: list[tuple[float, float, float, float]] = []
    active_strobes: list[dict[str, Any]] = []
    traj_frames: list[dict[str, Any]] = []
    last_target_fix_time = -99.0

    def _log(msg: str) -> None:
        events.append((sim_time, msg))

    _log(f"LAUNCH {mode.upper()} | TACTIC={tactic.upper()} | {planner.upper()}/{estimator.upper()}/{guidance.upper()}")

    max_steps = int(max_time_s / SIM_DT)
    for step_idx in range(max_steps):
        sim_time += SIM_DT
        active_strobes = []

        # 1. Step IADS & check SAM interceptions
        targets_for_iads = [(m.uid, m.pos, m.vel, m.profile.rcs_m2, m.alive) for m in munitions]
        kills = iads.step(SIM_DT, sim_time, targets_for_iads, _log)
        for killed_uid, _ in kills:
            for m in munitions:
                if m.uid == killed_uid and m.alive:
                    m.alive = False
                    m.fsm = FSM_DESTROYED
                    if m.role in ("striker", "aargm"):
                        intercepted = True

        # 2. Track radar exposure time across live munitions
        for m in munitions:
            if not m.alive:
                continue
            exposed = any(
                r.alive and r.emitting and not r.profile.is_decoy and r.can_detect(m.pos, m.profile.rcs_m2, terrain)
                for r in iads.radars
            )
            if exposed:
                m.exposure_time_s += SIM_DT

        # 3. Passive ESM measurements & filter updates (5 Hz to mimic realistic scan dwell)
        flt.predict(SIM_DT)
        tor_flt.predict(SIM_DT)
        got_hvt_update = False

        if step_idx % 2 == 0:
            for m in munitions:
                if not m.alive:
                    continue
                for r in iads.radars:
                    if not r.alive or not r.emitting:
                        continue
                    meas = sample_esm_measurement(m.pos, r, rng)
                    if meas is None:
                        if r.profile.out_of_band and terrain.has_los(m.pos, r.sensor_pos) and r.uid not in esm_table:
                            esm_table[r.uid] = {
                                "name": r.profile.nato_name,
                                "band": r.profile.band_name,
                                "status": "VHF OOB",
                                "emitting": r.emitting,
                                "alive": r.alive,
                            }
                        continue
                    if not terrain.has_los(m.pos, r.sensor_pos):
                        continue
                    cls = classify_emitter(meas)
                    if cls.is_decoy:
                        if r.uid not in seen_decoys:
                            seen_decoys.add(r.uid)
                            decoy_rejections += 1
                            _log(f"ESM: REJECTED DECOY ({r.profile.name})")
                        esm_table[r.uid] = {
                            "name": r.profile.nato_name,
                            "band": r.profile.band_name,
                            "status": "DECOY",
                            "emitting": r.emitting,
                            "alive": r.alive,
                        }
                        continue
                    if cls.out_of_band:
                        esm_table[r.uid] = {
                            "name": r.profile.nato_name,
                            "band": r.profile.band_name,
                            "status": "VHF OOB",
                            "emitting": r.emitting,
                            "alive": r.alive,
                        }
                        continue

                    esm_table[r.uid] = {
                        "name": r.profile.nato_name,
                        "band": r.profile.band_name,
                        "status": "HVT" if r.uid == target_node.uid else ("PD THRT" if r.profile.key == "TOR_M1" else "TRACK"),
                        "emitting": r.emitting,
                        "alive": r.alive,
                    }

                    if r.uid == target_node.uid:
                        flt.update(m.pos[:2], meas.bearing_rad, meas.sigma_rad)
                        crlb.update(m.pos[:2], r.pos[:2], meas.sigma_rad)
                        ins_drift.reset_fix()
                        last_target_fix_time = sim_time
                        got_hvt_update = True
                        active_strobes.append(
                            {"from": m.pos.copy(), "bearing": meas.bearing_rad, "elev": meas.elev_rad, "color": "cyan"}
                        )
                    elif tor_node is not None and r.uid == tor_node.uid:
                        tor_flt.update(m.pos[:2], meas.bearing_rad, meas.sigma_rad)
                        active_strobes.append(
                            {"from": m.pos.copy(), "bearing": meas.bearing_rad, "elev": meas.elev_rad, "color": "amber"}
                        )

        if not got_hvt_update and flt.initialized:
            ins_drift.step_blind(SIM_DT)

        # Compute current target estimate + 3-sigma uncertainty
        if mode == "aargm_er":
            # AARGM-ER navigates on pre-briefed GNSS/INS coordinates until mmWave/RF lock
            est_xy = np.array(cue_xy, dtype=np.float64) + ins_drift.offset
            semi_a, semi_b, ell_ang = (120.0, 120.0, 0.0) if not flt.initialized else flt.ellipse_3sigma()
            est_err = float(np.linalg.norm(est_xy - target_node.pos[:2]))
            crlb_b = crlb.pos_rmse_bound() if flt.initialized else 28.0
        elif flt.initialized:
            est_xy = flt.pos_estimate() + ins_drift.offset
            semi_a, semi_b, ell_ang = flt.ellipse_3sigma()
            est_err = float(np.linalg.norm(flt.pos_estimate() - target_node.pos[:2]))
            crlb_b = crlb.pos_rmse_bound()
            if time_to_fix_s < 0.0 and semi_a <= 380.0:
                time_to_fix_s = sim_time
                _log(f"LOCALIZED {target_node.profile.name} (3sig={semi_a:.0f}m @ T+{sim_time:.1f}s)")
        else:
            est_xy = np.array(cue_xy, dtype=np.float64)
            semi_a, semi_b, ell_ang = 2400.0, 2400.0, 0.0
            est_err = float(np.linalg.norm(est_xy - target_node.pos[:2]))
            crlb_b = 2400.0

        est_z = float(terrain.height(float(est_xy[0]), float(est_xy[1]))) + 10.0
        est_pos = np.array([est_xy[0], est_xy[1], est_z], dtype=np.float64)
        est_vel = np.array([flt.x[2], flt.x[3], 0.0], dtype=np.float64) if flt.initialized else np.zeros(3)

        if step_idx % 10 == 0:
            err_history.append((sim_time, est_err, crlb_b, semi_a))

        # 4. Update each live munition FSM & 3D kinematics
        for m_idx, m in enumerate(munitions):
            if not m.alive:
                continue
            m_prev = m.pos.copy()
            tgt = tor_node if (m.role == "suppressor" and tor_node is not None and tor_node.alive) else target_node
            t_est_pos = est_pos
            t_est_vel = est_vel
            t_semi_a = semi_a
            if tgt is tor_node:
                if tor_flt.initialized:
                    txy = tor_flt.pos_estimate()
                    t_est_pos = np.array([txy[0], txy[1], float(terrain.height(txy[0], txy[1])) + 8.0])
                    t_est_vel = np.zeros(3)
                    t_semi_a = tor_flt.ellipse_3sigma()[0]
                else:
                    txy = np.array(tor_cue, dtype=np.float64)
                    t_est_pos = np.array([txy[0], txy[1], float(terrain.height(txy[0], txy[1])) + 8.0])
                    t_est_vel = np.zeros(3)
                    t_semi_a = 1800.0

            dist_est = float(np.linalg.norm(t_est_pos - m.pos))
            horiz_est = math.hypot(float(t_est_pos[0] - m.pos[0]), float(t_est_pos[1] - m.pos[1]))
            dist_true = float(np.linalg.norm(tgt.pos - m.pos))
            ground_here = float(terrain.height(float(m.pos[0]), float(m.pos[1])))

            # Terminal active/optical confirmation (beats shutdown & decoys!)
            if m.profile.eo_ir_lock_m > 0.0 and dist_true <= m.profile.eo_ir_lock_m and terrain.has_los(m.pos, tgt.sensor_pos):
                if not m.eo_locked:
                    m.eo_locked = True
                    _log(f"M{m.uid}: EO/IR TERMINAL LOCK ({dist_true:.0f}m)")
                t_est_pos = tgt.pos + np.array([0.0, 0.0, 6.0])
                t_est_vel = tgt.vel.copy()
            elif m.profile.mmwave_lock_m > 0.0 and dist_true <= m.profile.mmwave_lock_m and terrain.has_los(m.pos, tgt.sensor_pos):
                if not m.mmwave_locked:
                    m.mmwave_locked = True
                    _log(f"M{m.uid}: 94 GHz mmWave LOCK ({dist_true:.0f}m)")
                t_est_pos = tgt.pos + np.array([0.0, 0.0, 6.0])
                t_est_vel = tgt.vel.copy()

            # ---- AARGM-ER supersonic profile ----
            if m.role == "aargm":
                if m.age < 7.0 and m.pos[2] < 6500.0:
                    # Loft climb phase toward ~6500 m ASL
                    goal_dir = np.array([t_est_pos[0] - m.pos[0], t_est_pos[1] - m.pos[1], 1200.0])
                    a_cmd = steer_to_direction(m.vel, goal_dir, gain=95.0)
                    m.fsm = FSM_POP_UP
                elif horiz_est > 7200.0:
                    # High-altitude passive/GNSS-INS cruise holding ~6500 m ASL
                    dx, dy = float(t_est_pos[0] - m.pos[0]), float(t_est_pos[1] - m.pos[1])
                    h = max(1.0, math.hypot(dx, dy))
                    vz_frac = max(-0.25, min(0.25, (6500.0 - float(m.pos[2])) / 1200.0))
                    a_cmd = steer_to_direction(m.vel, np.array([dx / h, dy / h, vz_frac]), gain=160.0)
                    m.fsm = FSM_OBS_WEAVE
                else:
                    m.fsm = FSM_TERMINAL_DIVE
                    a_cmd = _guidance_accel(guidance, m.pos, m.vel, t_est_pos, t_est_vel)
                m.step_with_accel(a_cmd, m.profile.cruise_speed_mps, SIM_DT)

            # ---- Harop-class loitering munition FSM ----
            else:
                my_plan = plans[min(m_idx, len(plans) - 1)]
                if m.role == "suppressor" and m.fsm == FSM_NOE_INGRESS and tor_node is not None and not tor_node.alive:
                    m.role = "striker"
                    m.target_uid = target_node.uid

                hvt_dark = (not tgt.emitting) and (sim_time - last_target_fix_time > 3.5) and not m.eo_locked
                speed_cmd = m.profile.cruise_speed_mps

                if m.fsm == FSM_NOE_INGRESS:
                    if m.wp_idx < len(my_plan.waypoints):
                        wp = my_plan.waypoints[m.wp_idx]
                        if math.hypot(wp[0] - m.pos[0], wp[1] - m.pos[1]) < 480.0:
                            m.wp_idx += 1
                    wp_tgt = my_plan.waypoints[min(m.wp_idx, len(my_plan.waypoints) - 1)]
                    goal = np.array([wp_tgt[0], wp_tgt[1], float(terrain.height(wp_tgt[0], wp_tgt[1])) + 95.0])
                    a_cmd = steer_to_direction(m.vel, goal - m.pos, gain=42.0)

                    # Transition to active FIM weave when closing in past forward ambush zone
                    if horiz_est < 9500.0 and (m.wp_idx >= max(2, int(len(my_plan.waypoints) * 0.62)) or horiz_est < 7200.0):
                        m.fsm = FSM_OBS_WEAVE
                        _log(f"M{m.uid}: -> OBS_WEAVE (3sig={t_semi_a:.0f}m)")

                elif m.fsm == FSM_OBS_WEAVE:
                    if (t_semi_a <= 380.0 and horiz_est <= 5200.0) or horiz_est <= 3400.0:
                        m.fsm = FSM_POP_UP
                        _log(f"M{m.uid}: -> POP_UP (3sig={t_semi_a:.0f}m)")
                    elif hvt_dark and horiz_est < 8500.0 and m.role != "suppressor" and t_semi_a > 500.0:
                        m.fsm = FSM_LOITER_HOLD
                        _log(f"M{m.uid}: -> LOITER_HOLD (TARGET EMCON DARK)")
                    else:
                        # FIM-optimal cross-range S-turn clamped within +/-50 deg of target so we steadily close
                        m.weave_timer += SIM_DT
                        if m.weave_timer > 9.0:
                            m.weave_timer = 0.0
                            m.weave_sign *= -1.0
                        sig = bearing_sigma_rad(tgt.profile.freq_ghz)
                        to_t = math.atan2(t_est_pos[1] - m.pos[1], t_est_pos[0] - m.pos[0])
                        if mode == "harop_solo":
                            hdg_fim = crlb.best_observability_heading(m.pos[:2], t_est_pos[:2], speed_cmd, sig)
                            diff = max(-math.radians(50.0), min(math.radians(50.0), wrap_angle(hdg_fim - to_t)))
                            use_hdg = to_t + diff
                        else:
                            use_hdg = to_t + math.radians(42.0 * m.weave_sign)
                        if tgt is tor_node:
                            need_los = not tor_flt.initialized
                        else:
                            need_los = (not flt.initialized) or (sim_time - last_target_fix_time > 9.0)
                        desired_z = max(ground_here + 260.0, min(terrain.max_height * 0.52, ground_here + 420.0)) if need_los else (ground_here + 185.0)
                        dir_v = np.array([math.cos(use_hdg), math.sin(use_hdg), max(-0.25, min(0.40, (desired_z - m.pos[2]) / 350.0))])
                        a_cmd = steer_to_direction(m.vel, dir_v, gain=40.0)

                elif m.fsm == FSM_LOITER_HOLD:
                    m.loiter_time_s += SIM_DT
                    # Circular standoff loiter 6.2 km away until emitter blinks back ON
                    rx, ry = m.pos[0] - t_est_pos[0], m.pos[1] - t_est_pos[1]
                    r_h = max(1.0, math.hypot(rx, ry))
                    tang = np.array([-ry / r_h, rx / r_h, 0.0])
                    radial_err = (6200.0 - r_h) / 1800.0
                    rad_corr = np.array([rx / r_h, ry / r_h, 0.0]) * max(-0.5, min(0.5, radial_err))
                    alt_corr = max(-0.25, min(0.25, (ground_here + 320.0 - m.pos[2]) / 300.0))
                    a_cmd = steer_to_direction(m.vel, tang + rad_corr + np.array([0.0, 0.0, alt_corr]), gain=38.0)

                    if (not hvt_dark and t_semi_a <= 550.0) or m.loiter_time_s > 40.0:
                        m.fsm = FSM_POP_UP if (t_semi_a <= 600.0 or horiz_est < 5000.0) else FSM_OBS_WEAVE
                        _log(f"M{m.uid}: EXIT LOITER -> {m.fsm}")

                elif m.fsm == FSM_POP_UP:
                    if horiz_est > 2800.0:
                        target_pop_alt = ground_here + 140.0
                    else:
                        target_pop_alt = float(terrain.height(t_est_pos[0], t_est_pos[1])) + (1250.0 if guidance == "ogl" else 580.0)
                    climb_z = max(-0.22, min(0.78, (target_pop_alt - m.pos[2]) / 500.0))
                    dx, dy = t_est_pos[0] - m.pos[0], t_est_pos[1] - m.pos[1]
                    hn = max(1.0, math.hypot(dx, dy))
                    a_cmd = steer_to_direction(m.vel, np.array([dx / hn, dy / hn, climb_z]), gain=48.0)
                    dive_horiz = 1150.0 if guidance == "ogl" else 1500.0
                    if horiz_est <= dive_horiz or (horiz_est <= 2400.0 and m.pos[2] >= target_pop_alt - 80.0):
                        m.fsm = FSM_TERMINAL_DIVE
                        _log(f"M{m.uid}: -> TERMINAL_DIVE ({guidance.upper()})")

                elif m.fsm == FSM_TERMINAL_DIVE:
                    speed_cmd = m.profile.dive_speed_mps
                    a_cmd = _guidance_accel(guidance, m.pos, m.vel, t_est_pos, t_est_vel)

                else:
                    a_cmd = np.zeros(3)

                # Hard terrain-clearance floor outside terminal dive
                if m.fsm != FSM_TERMINAL_DIVE and m.pos[2] < ground_here + 60.0:
                    a_cmd = a_cmd + np.array([0.0, 0.0, 48.0])
                m.step_with_accel(a_cmd, speed_cmd, SIM_DT)

            # Check terminal impact against target radar (or ground)
            g_now = float(terrain.height(float(m.pos[0]), float(m.pos[1])))
            if m.fsm == FSM_TERMINAL_DIVE:
                cpa = segment_cpa_distance(m_prev, m.pos, tgt.pos + np.array([0.0, 0.0, 5.0]), tgt.pos + np.array([0.0, 0.0, 5.0]))
                hit_ground = m.pos[2] <= g_now + 12.0
                if cpa <= m.profile.lethal_radius_m or hit_ground:
                    m.alive = False
                    m.impacted = True
                    miss_dist = float(np.linalg.norm(m.pos[:2] - tgt.pos[:2]))
                    if tgt is target_node:
                        cep_m = min(cep_m, miss_dist)
                        spd = max(m.speed(), 1e-3)
                        impact_angle_deg = math.degrees(math.asin(max(-1.0, min(1.0, -m.vel[2] / spd))))
                    if cpa <= max(m.profile.lethal_radius_m, 28.0) or miss_dist <= m.profile.lethal_radius_m:
                        m.fsm = FSM_IMPACT
                        tgt.alive = False
                        tgt.emitting = False
                        if tgt is target_node:
                            hvt_destroyed = True
                            _log(f"SPLASH HVT! {tgt.profile.name} (CEP={miss_dist:.1f}m, {impact_angle_deg:.0f}deg)")
                        elif tor_node is not None and tgt is tor_node:
                            tor_destroyed = True
                            _log(f"SUPPRESSED {tgt.profile.name} (miss={miss_dist:.1f}m)")
                    else:
                        m.fsm = FSM_MISS
                        _log(f"M{m.uid}: MISS {tgt.profile.name} (err={miss_dist:.1f}m)")

        if record_trajectory and (step_idx % record_stride == 0):
            traj_frames.append(
                {
                    "t": sim_time,
                    "munitions": [
                        {
                            "uid": m.uid,
                            "role": m.role,
                            "name": m.profile.name,
                            "pos": m.pos.copy(),
                            "vel": m.vel.copy(),
                            "alive": m.alive,
                            "fsm": m.fsm,
                            "motor_burn": m.motor_burn,
                            "eo_locked": m.eo_locked,
                            "mmwave_locked": m.mmwave_locked,
                        }
                        for m in munitions
                    ],
                    "radars": [
                        {
                            "uid": r.uid,
                            "key": r.profile.key,
                            "name": r.profile.nato_name,
                            "band": r.profile.band_name,
                            "pos": r.pos.copy(),
                            "sensor_pos": r.sensor_pos.copy(),
                            "alive": r.alive,
                            "emitting": r.emitting,
                            "is_hvt": r.uid == target_node.uid,
                            "is_decoy": r.profile.is_decoy,
                            "is_passive_ir": r.profile.is_passive_ir,
                            "out_of_band": r.profile.out_of_band,
                            "det_range_m": r.profile.det_range_m,
                            "ammo_left": r.ammo_left,
                            "tel_positions": [tp.copy() for tp in r.tel_positions],
                        }
                        for r in iads.radars
                    ],
                    "sams": [
                        {
                            "uid": s.uid,
                            "shooter_uid": s.shooter_uid,
                            "name": s.profile.name,
                            "pos": s.pos.copy(),
                            "vel": s.vel.copy(),
                            "motor_burn": s.motor_burn,
                            "is_ir": s.is_ir,
                        }
                        for s in iads.sams
                        if s.active
                    ],
                    "est_pos": est_pos.copy(),
                    "ellipse_a": semi_a,
                    "ellipse_b": semi_b,
                    "ellipse_ang": ell_ang,
                    "est_err_m": est_err,
                    "crlb_m": crlb_b,
                    "ins_drift_m": ins_drift.drift_m,
                    "strobes": active_strobes,
                    "esm_table": list(esm_table.values()),
                }
            )

        # Terminate once HVT destroyed or all munitions finished
        if hvt_destroyed:
            break
        if all(not m.alive for m in munitions):
            break

    final_err = float(np.linalg.norm(flt.pos_estimate() - target_node.pos[:2])) if flt.initialized else 9999.0
    final_crlb = crlb.pos_rmse_bound()
    total_exp = sum(m.exposure_time_s for m in munitions)
    total_loiter = max(m.loiter_time_s for m in munitions)
    survived = (not intercepted) and any(m.alive or m.impacted for m in munitions)

    traj: dict[str, Any] = {}
    if record_trajectory:
        outcome = "HVT DESTROYED" if hvt_destroyed else ("INTERCEPTED" if intercepted else "MISS / TIMEOUT")
        traj = {
            "title": f"{mode.upper()} | {tactic.upper()} | {planner.upper()}/{estimator.upper()}/{guidance.upper()}",
            "mode": mode,
            "tactic": tactic,
            "seed": seed,
            "terrain_seed": seed,
            "risk_grid": risk_grid,
            "plans": [p.waypoints.copy() for p in plans],
            "events": events,
            "frames": traj_frames,
            "outcome": outcome,
            "cep_m": cep_m,
            "impact_angle_deg": impact_angle_deg,
        }

    return MissionResult(
        mode=mode,
        tactic=tactic,
        planner=planner,
        estimator=estimator,
        guidance=guidance,
        seed=seed,
        hvt_destroyed=hvt_destroyed,
        tor_destroyed=tor_destroyed,
        survived=survived,
        intercepted=intercepted,
        cep_m=cep_m,
        exposure_time_s=total_exp,
        plan_risk_integral=main_plan.risk_integral,
        plan_length_m=main_plan.total_length_m,
        sim_time_s=sim_time,
        final_est_err_m=final_err,
        final_crlb_m=final_crlb,
        decoy_rejections=decoy_rejections,
        sam_launches=len(iads.sams),
        loiter_time_s=total_loiter,
        impact_angle_deg=impact_angle_deg,
        time_to_fix_s=time_to_fix_s,
        err_history=err_history,
        trajectory=traj,
    )
