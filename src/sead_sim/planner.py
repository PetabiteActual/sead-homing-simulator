"""Threat-aware path planning: Straight-Line, 2D A*, and 3D Terrain-Masked Any-Angle Theta*."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time

import numpy as np

from sead_sim.terrain import RiskGrid, TerrainMap

_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.SQRT2 if hasattr(math, "SQRT2") else math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


@dataclass
class PlanResult:
    """Planned 3D terrain-following route and exposure metrics."""

    waypoints: np.ndarray   # (M, 3) ENU coordinates (x, y, z_asl)
    total_length_m: float
    risk_integral: float
    compute_ms: float
    name: str


def _segment_metrics(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    risk_grid: RiskGrid,
) -> tuple[float, float]:
    """Return `(distance_m, risk_integral)` integrated along a straight 2D segment."""
    dist = math.hypot(bx - ax, by - ay)
    if dist < 1e-3:
        return 0.0, 0.0
    n = max(2, int(math.ceil(dist / (risk_grid.cell_size * 0.65))))
    acc = 0.0
    for i in range(n):
        t = (i + 0.5) / n
        acc += risk_grid.sample_risk(ax + t * (bx - ax), ay + t * (by - ay))
    return dist, (acc / n) * dist


def _lift_to_3d(pts_xy: list[tuple[float, float]], terrain: TerrainMap, clearance_m: float) -> np.ndarray:
    arr = np.zeros((len(pts_xy), 3), dtype=np.float64)
    for i, (x, y) in enumerate(pts_xy):
        arr[i, 0] = x
        arr[i, 1] = y
        arr[i, 2] = float(terrain.height(x, y)) + clearance_m
    return arr


def _evaluate_path(pts_xy: list[tuple[float, float]], risk_grid: RiskGrid) -> tuple[float, float]:
    total_len = 0.0
    total_risk = 0.0
    for i in range(len(pts_xy) - 1):
        d, r = _segment_metrics(pts_xy[i][0], pts_xy[i][1], pts_xy[i + 1][0], pts_xy[i + 1][1], risk_grid)
        total_len += d
        total_risk += r
    return total_len, total_risk


def plan_straight_line(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    terrain: TerrainMap,
    risk_grid: RiskGrid,
    clearance_m: float = 95.0,
) -> PlanResult:
    """Direct baseline route straight from launch to target."""
    t0 = time.perf_counter()
    dist = math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])
    n = max(2, int(math.ceil(dist / 600.0)) + 1)
    pts = [
        (
            start_xy[0] + (goal_xy[0] - start_xy[0]) * (i / (n - 1)),
            start_xy[1] + (goal_xy[1] - start_xy[1]) * (i / (n - 1)),
        )
        for i in range(n)
    ]
    total_len, total_risk = _evaluate_path(pts, risk_grid)
    ms = (time.perf_counter() - t0) * 1000.0
    return PlanResult(_lift_to_3d(pts, terrain, clearance_m), total_len, total_risk, ms, "Straight-Line")


def _line_cost_grid(
    p0: tuple[int, int],
    p1: tuple[int, int],
    risk_grid: RiskGrid,
    risk_weight: float,
) -> float:
    x0, y0 = p0
    x1, y1 = p1
    dx_i = x1 - x0
    dy_i = y1 - y0
    steps = max(abs(dx_i), abs(dy_i))
    if steps == 0:
        return 0.0
    dist_m = math.hypot(dx_i, dy_i) * risk_grid.cell_size
    risk_arr = risk_grid.risk
    acc = 0.0
    for k in range(1, steps + 1):
        t = k / steps
        ix = int(round(x0 + t * dx_i))
        iy = int(round(y0 + t * dy_i))
        r = float(risk_arr[iy, ix])
        acc += r * r if r > 0.35 else r
    avg_risk = acc / steps
    return dist_m * (1.0 + risk_weight * avg_risk)


def _reconstruct(
    parent: dict[tuple[int, int], tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    risk_grid: RiskGrid,
) -> list[tuple[float, float]]:
    cur = goal
    idx_path = [cur]
    while cur != start and cur in parent:
        cur = parent[cur]
        idx_path.append(cur)
    idx_path.reverse()
    return [risk_grid.idx_to_world(ix, iy) for ix, iy in idx_path]


def plan_astar_2d(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    terrain: TerrainMap,
    risk_grid: RiskGrid,
    clearance_m: float = 95.0,
    risk_weight: float = 3.2,
) -> PlanResult:
    """8-connected risk-aware A* over the terrain-shadowed detection risk map."""
    t0 = time.perf_counter()
    start = risk_grid.world_to_idx(*start_xy)
    goal = risk_grid.world_to_idx(*goal_xy)
    n = risk_grid.grid_n
    cell = risk_grid.cell_size
    risk_arr = risk_grid.risk

    g_score: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, tuple[int, int]]] = [
        (math.hypot(goal[0] - start[0], goal[1] - start[1]) * cell, start)
    ]
    closed: set[tuple[int, int]] = set()

    while pq:
        _, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        if cur == goal:
            break
        closed.add(cur)
        cx, cy = cur
        g_cur = g_score[cur]

        for dx, dy, step_mult in _NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= n or ny < 0 or ny >= n or (nx, ny) in closed:
                continue
            r = float(risk_arr[ny, nx])
            r_eff = r * r if r > 0.35 else r
            step_cost = step_mult * cell * (1.0 + risk_weight * r_eff)
            tentative = g_cur + step_cost
            nxt = (nx, ny)
            if tentative < g_score.get(nxt, 1e18):
                g_score[nxt] = tentative
                parent[nxt] = cur
                h = math.hypot(goal[0] - nx, goal[1] - ny) * cell
                heapq.heappush(pq, (tentative + h, nxt))

    pts = _reconstruct(parent, start, goal, risk_grid)
    pts[0] = start_xy
    pts[-1] = goal_xy
    total_len, total_risk = _evaluate_path(pts, risk_grid)
    ms = (time.perf_counter() - t0) * 1000.0
    return PlanResult(_lift_to_3d(pts, terrain, clearance_m), total_len, total_risk, ms, "2D A*")


def plan_theta_star_3d(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    terrain: TerrainMap,
    risk_grid: RiskGrid,
    clearance_m: float = 90.0,
    risk_weight: float = 3.6,
) -> PlanResult:
    """Any-angle risk-aware Theta* with low-risk parent shortcutting along terrain valleys."""
    t0 = time.perf_counter()
    start = risk_grid.world_to_idx(*start_xy)
    goal = risk_grid.world_to_idx(*goal_xy)
    n = risk_grid.grid_n
    cell = risk_grid.cell_size
    risk_arr = risk_grid.risk

    g_score: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {start: start}
    pq: list[tuple[float, tuple[int, int]]] = [
        (math.hypot(goal[0] - start[0], goal[1] - start[1]) * cell, start)
    ]
    closed: set[tuple[int, int]] = set()

    while pq:
        _, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        if cur == goal:
            break
        closed.add(cur)
        cx, cy = cur
        g_cur = g_score[cur]
        p_cur = parent[cur]

        for dx, dy, step_mult in _NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= n or ny < 0 or ny >= n or (nx, ny) in closed:
                continue
            nxt = (nx, ny)
            r_nxt = float(risk_arr[ny, nx])
            r_eff = r_nxt * r_nxt if r_nxt > 0.35 else r_nxt
            direct_cost = g_cur + step_mult * cell * (1.0 + risk_weight * r_eff)
            best_g = direct_cost
            best_p = cur

            # Any-angle Theta* relaxation from cur's parent if shortcut doesn't cut a peak-risk zone
            if p_cur != cur:
                los_cost = _line_cost_grid(p_cur, nxt, risk_grid, risk_weight)
                cand_g = g_score[p_cur] + los_cost
                if cand_g < best_g:
                    best_g = cand_g
                    best_p = p_cur

            if best_g < g_score.get(nxt, 1e18):
                g_score[nxt] = best_g
                parent[nxt] = best_p
                h = math.hypot(goal[0] - nx, goal[1] - ny) * cell
                heapq.heappush(pq, (best_g + h, nxt))

    # Reconstruct coarse any-angle vertices and subdivide lightly for silky terrain following
    pts = _reconstruct(parent, start, goal, risk_grid)
    pts[0] = start_xy
    pts[-1] = goal_xy

    # Remove tiny redundant collinear bends via post-smoothing
    if len(pts) > 2:
        smoothed = [pts[0]]
        for i in range(1, len(pts) - 1):
            p_prev = risk_grid.world_to_idx(*smoothed[-1])
            p_next = risk_grid.world_to_idx(*pts[i + 1])
            p_mid = risk_grid.world_to_idx(*pts[i])
            c_direct = _line_cost_grid(p_prev, p_next, risk_grid, risk_weight)
            c_via = (
                _line_cost_grid(p_prev, p_mid, risk_grid, risk_weight)
                + _line_cost_grid(p_mid, p_next, risk_grid, risk_weight)
            )
            if c_direct > c_via * 0.995:
                smoothed.append(pts[i])
        smoothed.append(pts[-1])
        pts = smoothed

    total_len, total_risk = _evaluate_path(pts, risk_grid)
    ms = (time.perf_counter() - t0) * 1000.0
    return PlanResult(_lift_to_3d(pts, terrain, clearance_m), total_len, total_risk, ms, "3D Theta*")
