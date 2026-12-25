"""Shared 3D mountain heightmap LUT, mast-aware LOS raycaster, and radar-shadow risk grid."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

WORLD_HALF_SIZE: float = 20000.0  # 40 km x 40 km ENU theater

_GRID_N: int = 257
_GRID_INV_STEP: float = (_GRID_N - 1) / (2.0 * WORLD_HALF_SIZE)
_AXIS = np.linspace(-WORLD_HALF_SIZE, WORLD_HALF_SIZE, _GRID_N, dtype=np.float64)
_GX, _GY = np.meshgrid(_AXIS, _AXIS, indexing="xy")


@dataclass
class RiskGrid:
    """2D terrain-shadowed IADS detection risk map aligned with ENU theater coordinates."""

    xs: np.ndarray
    ys: np.ndarray
    risk: np.ndarray          # (ny, nx) normalized combined exposure [0, 1+]
    terrain_z: np.ndarray     # (ny, nx) elevation in meters ASL
    cell_size: float
    grid_n: int

    def world_to_idx(self, x: float, y: float) -> tuple[int, int]:
        step = self.cell_size
        ix = int(round((float(x) + WORLD_HALF_SIZE) / step))
        iy = int(round((float(y) + WORLD_HALF_SIZE) / step))
        ix = max(0, min(self.grid_n - 1, ix))
        iy = max(0, min(self.grid_n - 1, iy))
        return ix, iy

    def idx_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        return float(self.xs[ix]), float(self.ys[iy])

    def sample_risk(self, x: float, y: float) -> float:
        ix, iy = self.world_to_idx(x, y)
        return float(self.risk[iy, ix])


class TerrainMap:
    """Procedural 3D mountain-ridge heightmap cached onto a 257x257 bilinear LUT."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.phase_a = float(rng.uniform(0.0, 2.0 * math.pi))
        self.phase_b = float(rng.uniform(0.0, 2.0 * math.pi))
        self.angle_a = float(rng.uniform(0.0, math.pi))
        self.peaks: list[tuple[float, float, float, float]] = []

        # Create 7 prominent ridges framing natural stealth NOE valleys
        n_peaks = 7
        for i in range(n_peaks):
            # Spread peaks around mid-field and flanks so straight paths cross ridges
            if i < 3:
                px = float(rng.uniform(-7000.0, 7000.0))
                py = float(rng.uniform(-8500.0, 8500.0))
                amp = float(rng.uniform(850.0, 1480.0))
                sigma = float(rng.uniform(2100.0, 3600.0))
            else:
                px = float(rng.uniform(-14500.0, 14500.0))
                py = float(rng.uniform(-14500.0, 14500.0))
                amp = float(rng.uniform(620.0, 1300.0))
                sigma = float(rng.uniform(2200.0, 4200.0))
            self.peaks.append((px, py, amp, sigma))

        self._grid_n = _GRID_N
        self._grid_min = -WORLD_HALF_SIZE
        self._grid_inv_step = _GRID_INV_STEP
        self._grid = self._eval_analytic(_GX, _GY)
        self.max_height = float(self._grid.max())

    def _eval_analytic(self, xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
        ca, sa = math.cos(self.angle_a), math.sin(self.angle_a)
        u = xa * ca + ya * sa
        v = -xa * sa + ya * ca

        z = 180.0 + 140.0 * np.sin(u / 4800.0 + self.phase_a) * np.cos(v / 5600.0 + self.phase_b)
        z = z + 95.0 * np.sin(u / 2300.0 - v / 2800.0 + self.phase_b)
        z = z + 60.0 * np.cos(xa / 1400.0 + self.phase_a) * np.sin(ya / 1500.0)
        z = np.maximum(0.0, z)

        for px, py, amp, sigma in self.peaks:
            d2 = (xa - px) ** 2 + (ya - py) ** 2
            ridge = 1.0 + 0.14 * np.sin((xa - px) / 620.0 + (ya - py) / 760.0)
            z = z + amp * np.exp(-d2 / (2.0 * sigma * sigma)) * ridge
        return z

    def height(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Evaluate terrain elevation (m ASL) via cached 257x257 bilinear interpolation."""
        n_max = self._grid_n - 1
        g = self._grid
        if isinstance(x, (int, float, np.floating, np.integer)) and isinstance(
            y, (int, float, np.floating, np.integer)
        ):
            fx = (float(x) - self._grid_min) * self._grid_inv_step
            fy = (float(y) - self._grid_min) * self._grid_inv_step
            if fx <= 0.0:
                ix0, tx = 0, 0.0
            elif fx >= n_max:
                ix0, tx = n_max - 1, 1.0
            else:
                ix0 = int(fx)
                tx = fx - ix0
            if fy <= 0.0:
                iy0, ty = 0, 0.0
            elif fy >= n_max:
                iy0, ty = n_max - 1, 1.0
            else:
                iy0 = int(fy)
                ty = fy - iy0
            row0 = g[iy0]
            row1 = g[iy0 + 1]
            z0 = float(row0[ix0]) + (float(row0[ix0 + 1]) - float(row0[ix0])) * tx
            z1 = float(row1[ix0]) + (float(row1[ix0 + 1]) - float(row1[ix0])) * tx
            return z0 + (z1 - z0) * ty

        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        fx = np.clip((xa - self._grid_min) * self._grid_inv_step, 0.0, float(n_max))
        fy = np.clip((ya - self._grid_min) * self._grid_inv_step, 0.0, float(n_max))
        ix0 = np.minimum(fx.astype(np.intp), n_max - 1)
        iy0 = np.minimum(fy.astype(np.intp), n_max - 1)
        tx = fx - ix0
        ty = fy - iy0
        z0 = g[iy0, ix0] + (g[iy0, ix0 + 1] - g[iy0, ix0]) * tx
        z1 = g[iy0 + 1, ix0] + (g[iy0 + 1, ix0 + 1] - g[iy0 + 1, ix0]) * tx
        return z0 + (z1 - z0) * ty

    def has_los(self, p1: Sequence[float] | np.ndarray, p2: Sequence[float] | np.ndarray, samples: int = 12) -> bool:
        """Return False if terrain occludes the straight segment between `p1` and `p2`."""
        p1z = float(p1[2])
        p2z = float(p2[2])
        ceil = self.max_height + 5.0
        if p1z > ceil and p2z > ceil:
            return True
        p1x, p1y = float(p1[0]), float(p1[1])
        dx = float(p2[0]) - p1x
        dy = float(p2[1]) - p1y
        dz = p2z - p1z
        inv = 0.92 / max(1, samples - 1)
        for i in range(samples):
            t = 0.04 + i * inv
            if p1z + t * dz <= float(self.height(p1x + t * dx, p1y + t * dy)) + 4.0:
                return False
        return True

    def build_risk_grid(
        self,
        radars: Sequence[object],
        grid_n: int = 101,
        clearance_m: float = 95.0,
        target_rcs: float = 0.08,
    ) -> RiskGrid:
        """Compute terrain-shadowed detection risk grid for a set of RadarNode objects."""
        xs = np.linspace(-WORLD_HALF_SIZE, WORLD_HALF_SIZE, grid_n, dtype=np.float64)
        ys = np.linspace(-WORLD_HALF_SIZE, WORLD_HALF_SIZE, grid_n, dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        tz = self.height(xx, yy)
        alt = tz + clearance_m
        risk = np.zeros((grid_n, grid_n), dtype=np.float64)

        for r in radars:
            if (
                not getattr(r, "alive", True)
                or getattr(r.profile, "is_decoy", False)
                or getattr(r.profile, "is_passive_ir", False)
            ):
                continue
            rx, ry, rz = float(r.sensor_pos[0]), float(r.sensor_pos[1]), float(r.sensor_pos[2])
            # Effective range vs target RCS (VHF ignores stealth RCS shaping)
            if r.profile.ignores_stealth:
                eff_range = float(r.profile.det_range_m)
            else:
                eff_range = float(r.profile.det_range_m) * (max(target_rcs, 0.01) / 1.0) ** 0.25

            dx = xx - rx
            dy = yy - ry
            dz = alt - rz
            dist = np.sqrt(dx * dx + dy * dy + dz * dz) + 1.0
            in_rng = dist <= eff_range * 1.15
            if not np.any(in_rng):
                continue

            # Vectorized multi-sample LOS check from radar mast to every in-range cell
            cx = xx[in_rng]
            cy = yy[in_rng]
            cz = alt[in_rng]
            cd = dist[in_rng]
            los = np.ones(cx.shape, dtype=bool)
            for t in (0.12, 0.25, 0.38, 0.50, 0.62, 0.75, 0.88):
                sx = rx + t * (cx - rx)
                sy = ry + t * (cy - ry)
                sz = rz + t * (cz - rz)
                los &= sz > self.height(sx, sy) + 4.0

            # 1 / (1 + (R / R_eff)^4) detection risk weighted by lethal engagement capability
            weight = 1.6 if r.profile.can_fire else 0.22
            pd = 1.0 / (1.0 + (cd / max(eff_range * 0.72, 1.0)) ** 4)
            # Soft proximity penalty even when masked near lethal SAM cores
            prox = np.where(los, pd * weight, 0.06 * np.exp(-cd / 2800.0) * weight)
            risk[in_rng] += prox

        cell_size = (2.0 * WORLD_HALF_SIZE) / (grid_n - 1)
        return RiskGrid(xs=xs, ys=ys, risk=risk, terrain_z=tz, cell_size=cell_size, grid_n=grid_n)
