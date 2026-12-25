"""Live interactive SEAD GNC 3D viewer (Pygame + ModernGL) with real-time speed control."""

from __future__ import annotations

import argparse

import pygame

from sead_sim.renderer import SEADTacticalRenderer
from sead_sim.sim import SIM_DT, run_sead_mission

MODES = ("harop_solo", "harop_coop", "aargm_er")
TACTICS = ("continuous", "emcon_blink", "shoot_and_scoot")
SPEEDS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def run_viewer(args: argparse.Namespace) -> None:
    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption("SEAD Homing Simulator — Tactical 3D GNC Viewer")
    clock = pygame.time.Clock()
    renderer = SEADTacticalRenderer(width=args.width, height=args.height)

    mode_idx = MODES.index(args.mode)
    tactic_idx = TACTICS.index(args.tactic)
    speed_idx = 1 if MODES[mode_idx] == "aargm_er" else 3  # 1.0x RT for AARGM-ER, 4.0x for Harop
    seed = args.seed
    cam_mode = 1
    paused = False
    dragging = False
    last_mouse = (0, 0)
    record_stride = 1

    def _sim():
        res = run_sead_mission(
            mode=MODES[mode_idx],
            tactic=TACTICS[tactic_idx],
            planner="theta_star",
            estimator="rpekf",
            guidance="ogl",
            seed=seed,
            record_trajectory=True,
            record_stride=record_stride,
        )
        renderer.reset_camera_smoothing()
        return res.trajectory

    traj = _sim()
    frame_float = 0.0
    frame_dt = SIM_DT * record_stride
    print(
        "Controls: [1-4] Camera | [Space] Pause | [Left/Right] Scrub | [[ / ]] Speed (0.5x-16x) | "
        "[Drag] Orbit | [Scroll] Zoom | [M] Mode | [E] SAM Tactic | [R] New Seed | [Esc] Quit"
    )

    running = True
    while running:
        dt_real = clock.tick(30) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_1:
                    cam_mode = 1
                elif ev.key == pygame.K_2:
                    cam_mode = 2
                elif ev.key == pygame.K_3:
                    cam_mode = 3
                elif ev.key == pygame.K_4:
                    cam_mode = 4
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_LEFT:
                    renderer.reset_camera_smoothing()
                    frame_float = max(0.0, frame_float - 2.0 / frame_dt)
                elif ev.key == pygame.K_RIGHT:
                    renderer.reset_camera_smoothing()
                    frame_float = min(float(len(traj["frames"]) - 1), frame_float + 2.0 / frame_dt)
                elif ev.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                    speed_idx = max(0, speed_idx - 1)
                elif ev.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS, pygame.K_PLUS):
                    speed_idx = min(len(SPEEDS) - 1, speed_idx + 1)
                elif ev.key == pygame.K_r:
                    seed += 1
                    traj = _sim()
                    frame_float = 0.0
                elif ev.key == pygame.K_m:
                    mode_idx = (mode_idx + 1) % len(MODES)
                    speed_idx = 1 if MODES[mode_idx] == "aargm_er" else 3
                    traj = _sim()
                    frame_float = 0.0
                elif ev.key == pygame.K_e:
                    tactic_idx = (tactic_idx + 1) % len(TACTICS)
                    traj = _sim()
                    frame_float = 0.0
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if ev.button == 1:
                    dragging = True
                    last_mouse = ev.pos
                elif ev.button == 4:
                    renderer.zoom_scale = max(0.35, renderer.zoom_scale * 0.9)
                elif ev.button == 5:
                    renderer.zoom_scale = min(2.6, renderer.zoom_scale * 1.1)
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEMOTION and dragging:
                dx, dy = ev.pos[0] - last_mouse[0], ev.pos[1] - last_mouse[1]
                last_mouse = ev.pos
                renderer.orbit_yaw_offset -= dx * 0.008
                renderer.orbit_pitch_offset += dy * 0.006

        max_idx = len(traj["frames"]) - 1
        if not paused and frame_float < max_idx:
            frame_float = min(float(max_idx), frame_float + (SPEEDS[speed_idx] * dt_real) / frame_dt)

        spd = SPEEDS[speed_idx]
        speed_label = f"{spd:.1f}x RT" if spd == 1.0 else f"{spd:g}x"
        if paused:
            speed_label = f"PAUSED ({speed_label})"
        img = renderer.render_frame(
            traj,
            int(frame_float),
            int(traj["terrain_seed"]),
            cam_mode=cam_mode,
            speed_label=speed_label,
        )
        surf = pygame.image.fromstring(img.tobytes(), img.size, img.mode)
        screen.blit(surf, (0, 0))
        pygame.display.flip()

    renderer.release()
    pygame.quit()


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive SEAD Tactical 3D GNC viewer.")
    ap.add_argument("--mode", choices=MODES, default="harop_solo")
    ap.add_argument("--tactic", choices=TACTICS, default="emcon_blink")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--width", type=int, default=1180)
    ap.add_argument("--height", type=int, default=660)
    run_viewer(ap.parse_args())


if __name__ == "__main__":
    main()
