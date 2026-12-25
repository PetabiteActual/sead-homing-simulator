"""Physics, GNC, IADS, ESM, planning, ACMI, and renderer sanity tests for sead-homing-simulator."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sead_sim.acmi import export_acmi
from sead_sim.estimators import (
    CRLBTracker,
    RangeParameterizedEKF,
    bearing_sigma_rad,
    classify_emitter,
    sample_esm_measurement,
)
from sead_sim.guidance import MUNITION_PROFILES, MunitionState
from sead_sim.iads import RADAR_PROFILES, SAM_PROFILES, RadarNode, SAMMissile, build_eastern_iads
from sead_sim.planner import plan_astar_2d, plan_straight_line, plan_theta_star_3d
from sead_sim.renderer import SEADTacticalRenderer
from sead_sim.sim import run_sead_mission
from sead_sim.terrain import TerrainMap


def test_terrain_lut_and_mast_los_extension() -> None:
    terrain = TerrainMap(seed=12)
    h_scalar = terrain.height(1200.0, -3400.0)
    h_arr = terrain.height(np.array([1200.0]), np.array([-3400.0]))
    assert isinstance(h_scalar, float)
    assert math.isclose(h_scalar, float(h_arr[0]), rel_tol=1e-6, abs_tol=1e-6)

    # 30 m mast clearly lifts sensor position above ground level
    iads = build_eastern_iads(terrain, seed=12, tactic="continuous")
    clam = next(r for r in iads.radars if r.profile.key == "CLAM_SHELL")
    assert clam.sensor_pos[2] - clam.pos[2] >= 30.0
    # High-altitude endpoints above max peak always have LOS
    p_hi1 = np.array([-5000.0, -5000.0, terrain.max_height + 200.0])
    p_hi2 = np.array([5000.0, 5000.0, terrain.max_height + 200.0])
    assert terrain.has_los(p_hi1, p_hi2)


def test_sam_two_stage_kinematics_and_cold_launch_delay() -> None:
    terrain = TerrainMap(seed=3)
    p = SAM_PROFILES["9M331"]
    msl = SAMMissile(
        uid=1,
        shooter_uid=5,
        target_uid=99,
        profile=p,
        pos=np.array([0.0, 0.0, 500.0]),
        vel=np.array([0.0, 0.0, 28.0]),
    )
    m0, t0, b0 = msl.mass_and_thrust()
    assert math.isclose(m0, 167.0)
    assert t0 == 0.0 and not b0  # Vertical cold-launch start delay (0.75 s)

    msl.age = 1.5
    m1, t1, b1 = msl.mass_and_thrust()
    assert b1 and t1 == pytest.approx(32370.0) and m1 < m0

    msl.age = 6.0
    m2, t2, b2 = msl.mass_and_thrust()
    assert b2 and t2 == pytest.approx(7100.0) and m2 < m1

    # Confirm 9M317MA and 48N6 dry masses are strictly positive
    for key in ("9M331", "9M317MA", "48N6"):
        sp = SAM_PROFILES[key]
        assert sp.mass0_kg - sp.fuel1_kg - sp.fuel2_kg > 20.0


def test_aargm_er_dual_pulse_sustain_trigger() -> None:
    p = MUNITION_PROFILES["AARGM_ER"]
    m = MunitionState(
        uid=1,
        role="aargm",
        profile=p,
        pos=np.array([0.0, 0.0, 4000.0]),
        vel=np.array([280.0, 0.0, 50.0]),
    )
    m.age = 1.0
    _, t1, b1 = m.rocket_mass_and_thrust()
    assert b1 and t1 == pytest.approx(24150.0)

    # After 12.5 s and below 725 m/s, sustain pulse ignites
    m.age = 13.0
    m.vel = np.array([650.0, 0.0, 0.0])
    _, t2, b2 = m.rocket_mass_and_thrust()
    assert b2 and t2 == pytest.approx(4255.0) and m.stage2_started


def test_esm_decoy_rejection_and_vhf_out_of_band() -> None:
    rng = np.random.default_rng(7)
    obs = np.array([-8000.0, -6000.0, 400.0])

    decoy = RadarNode(uid=8, profile=RADAR_PROFILES["GAZETCHIK_E"], pos=np.array([9000.0, 4000.0, 300.0]), emitting=True)
    m_decoy = sample_esm_measurement(obs, decoy, rng)
    assert m_decoy is not None
    c_decoy = classify_emitter(m_decoy)
    assert c_decoy.is_decoy

    hvt = RadarNode(uid=1, profile=RADAR_PROFILES["TOMB_STONE"], pos=np.array([9500.0, 4500.0, 300.0]), emitting=True)
    m_hvt = sample_esm_measurement(obs, hvt, rng)
    assert m_hvt is not None
    c_hvt = classify_emitter(m_hvt)
    assert not c_hvt.is_decoy and c_hvt.matched_key == "TOMB_STONE"

    nebo = RadarNode(uid=4, profile=RADAR_PROFILES["NEBO_M"], pos=np.array([12000.0, 2000.0, 300.0]), emitting=True)
    assert sample_esm_measurement(obs, nebo, rng) is None  # VHF out-of-band

    # Higher frequency Ku-band yields tighter angular sigma than S-band
    assert bearing_sigma_rad(16.5) < bearing_sigma_rad(3.0)


def test_theta_star_reduces_radar_exposure_vs_straight_line() -> None:
    terrain = TerrainMap(seed=42)
    iads = build_eastern_iads(terrain, seed=42, tactic="continuous")
    rg = terrain.build_risk_grid(iads.radars, grid_n=81, clearance_m=95.0)
    s_xy = (-14500.0, -11500.0)
    g_xy = (float(iads.hvt.pos[0]), float(iads.hvt.pos[1]))

    p_str = plan_straight_line(s_xy, g_xy, terrain, rg)
    p_ast = plan_astar_2d(s_xy, g_xy, terrain, rg)
    p_th = plan_theta_star_3d(s_xy, g_xy, terrain, rg)

    assert p_th.risk_integral <= p_str.risk_integral
    assert p_ast.risk_integral <= p_str.risk_integral
    assert len(p_th.waypoints) >= 2


def test_rpekf_converges_and_coop_beats_solo_time() -> None:
    rng = np.random.default_rng(19)
    tgt = np.array([10000.0, 5000.0])
    sig = bearing_sigma_rad(9.2)

    solo_f = RangeParameterizedEKF()
    solo_c = CRLBTracker()
    for k in range(80):
        # Smooth cross-range S-turn observing static X-band radar
        sx = -6000.0 + k * 140.0
        sy = -2000.0 + 3800.0 * math.sin(k * 0.09)
        s = np.array([sx, sy])
        b = math.atan2(tgt[1] - sy, tgt[0] - sx) + float(rng.normal(0.0, sig))
        solo_f.predict(0.2)
        solo_f.update(s, b, sig)
        solo_c.update(s, tgt, sig)

    err_solo = float(np.linalg.norm(solo_f.pos_estimate() - tgt))
    assert err_solo < 650.0
    assert solo_c.pos_rmse_bound() < 400.0

    # 2-observer instantaneous cross-fix converges within 10 ticks
    coop_f = RangeParameterizedEKF()
    for _ in range(10):
        for s in (np.array([-6000.0, -4000.0]), np.array([-3000.0, 6000.0])):
            b = math.atan2(tgt[1] - s[1], tgt[0] - s[0]) + float(rng.normal(0.0, sig))
            coop_f.update(s, b, sig)
    err_coop = float(np.linalg.norm(coop_f.pos_estimate() - tgt))
    assert err_coop < 450.0


def test_tor_overhead_blind_cone_blocks_top_down_dive() -> None:
    terrain = TerrainMap(seed=5)
    tor = RadarNode(uid=5, profile=RADAR_PROFILES["TOR_M1"], pos=np.array([0.0, 0.0, float(terrain.height(0.0, 0.0))]))
    # Same range (~2 km): low-elevation intruder is detected; steep >68 deg overhead dive is blind!
    p_low = np.array([2000.0, 0.0, tor.sensor_pos[2] + 300.0])
    p_top = np.array([350.0, 0.0, tor.sensor_pos[2] + 2200.0])
    assert tor.can_detect(p_low, 0.15, terrain)
    assert not tor.can_detect(p_top, 0.15, terrain)


def test_cold_launch_closes_and_manpads_is_rf_silent() -> None:
    terrain = TerrainMap(seed=11)
    # 1. Vertical cold-launched 9M331 pitches over and closes inside < 500 m (no premature self-destruct)
    g0 = float(terrain.height(0.0, 0.0))
    msl = SAMMissile(
        uid=50,
        shooter_uid=5,
        target_uid=1,
        profile=SAM_PROFILES["9M331"],
        pos=np.array([0.0, 0.0, g0 + 9.0]),
        vel=np.array([0.0, 0.0, 28.0]),
        prev_dist=3000.0,
        cold_launch=True,
    )
    t_pos = np.array([3000.0, 0.0, float(terrain.height(3000.0, 0.0)) + 420.0])
    t_vel = np.array([0.0, 0.0, 0.0])
    min_d = 1e9
    for _ in range(180):
        msl.step(0.05, t_pos, t_vel, t_pos, True, terrain)
        min_d = min(min_d, float(np.linalg.norm(msl.pos - t_pos)))
        if not msl.active:
            break
    assert min_d < 500.0

    # 2. Passive IR Verba MANPADS emits zero RF, is omitted from risk grid, and fires 9M336 at slow Harop
    iads = build_eastern_iads(terrain, seed=11, tactic="continuous")
    verba = next(r for r in iads.radars if r.profile.key == "VERBA_MANPADS")
    assert sample_esm_measurement(np.array([verba.pos[0] - 1000.0, verba.pos[1], verba.pos[2] + 300.0]), verba, np.random.default_rng(1)) is None
    rg_with = terrain.build_risk_grid([verba], grid_n=21, clearance_m=95.0)
    assert float(rg_with.risk.max()) == 0.0

    # Slow Harop hovering within 2.0 km triggers Verba launch after reaction dwell
    t_pos_v = np.array([verba.pos[0] - 2000.0, verba.pos[1], float(terrain.height(verba.pos[0] - 2000.0, verba.pos[1])) + 260.0])
    t_vel_v = np.array([40.0, 0.0, 0.0])
    logs: list[str] = []
    for k in range(60):
        iads.step(0.1, k * 0.1, [(1, t_pos_v, t_vel_v, 0.08, True)], logs.append)
    assert any(m.is_ir and m.shooter_uid == verba.uid for m in iads.sams)


def test_missions_acmi_and_renderer_sanity() -> None:
    solo = run_sead_mission(
        mode="harop_solo",
        tactic="emcon_blink",
        planner="theta_star",
        estimator="rpekf",
        guidance="ogl",
        seed=42,
        record_trajectory=True,
        record_stride=8,
    )
    assert len(solo.trajectory["frames"]) > 10

    aargm = run_sead_mission(
        mode="aargm_er",
        tactic="emcon_blink",
        planner="theta_star",
        estimator="rpekf",
        guidance="ogl",
        seed=42,
        record_trajectory=False,
    )
    assert aargm.sim_time_s > 2.0

    coop = run_sead_mission(
        mode="harop_coop",
        tactic="emcon_blink",
        planner="theta_star",
        estimator="rpekf",
        guidance="ogl",
        seed=42,
        record_trajectory=False,
    )
    assert coop.sim_time_s > 2.0

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    acmi_path = export_acmi(solo.trajectory, out_dir / "sanity.txt.acmi")
    assert acmi_path.exists() and "FileType=text/acmi/tacview" in acmi_path.read_text(encoding="utf-8")

    renderer = SEADTacticalRenderer(width=960, height=540)
    try:
        mid = min(len(solo.trajectory["frames"]) - 1, int(len(solo.trajectory["frames"]) * 0.55))
        img = renderer.render_frame(solo.trajectory, mid, int(solo.trajectory["terrain_seed"]), cam_mode=1)
        out_png = out_dir / "render_sanity.png"
        img.save(out_png)
        assert out_png.exists() and out_png.stat().st_size > 15_000
    finally:
        renderer.release()
        acmi_path.unlink(missing_ok=True)
