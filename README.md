# 3D Autonomous SEAD, Passive Homing & Layered Eastern IADS GNC Simulator

An end-to-end 3D Suppression of Enemy Air Defenses (SEAD) guidance, navigation, and control (GNC) simulator built in Python with NumPy, SciPy, and ModernGL. It models a terrain-masked Eastern Integrated Air Defense System (IADS) with dual-stage SAM interceptors, gas-dynamic cold-launch pitch-over, Shoot-Look-Shoot firing discipline, RF-silent passive IR MANPADS (`9K333 Verba`), procedural lit 3D models, multi-band passive ESM emitter classification and decoy rejection, bearings-only localization filters benchmarked against the Cramér–Rao Lower Bound (CRLB), risk-aware any-angle path planning, and three terminal guidance laws across two distinct weapon architectures: a Harop-class loitering munition (solo and 2-unit cooperative cross-fix) and an AGM-88G AARGM-ER supersonic anti-radiation missile.

![SEAD GNC Tactical Display](results/sead_tactical_hero.png)

## Mission Showcases

### Solo Harop-Class Loitering Munition vs. EMCON-Blinking S-300PMU (SA-20)
Terrain-masked 3D Theta* ingress, passive FIM-guided observability weave, `3σ` covariance ellipse collapse, cold-launched `48N6`/`9M331` + passive IR `9M336` evasion, and top-down terminal dive against a blinking `30N6 Tomb Stone`.

![Solo Harop EMCON Mission](results/harop_emcon_mission.gif)

### 2× Cooperative Harop vs. AGM-88G AARGM-ER (Side-by-Side)
Same theater seed (`49`), comparing cooperative dual-observer triangulation + `Tor-M1` suppression (`44%` HVT kill, `30%` point-defense suppression across 50 runs) against a lofted supersonic dual-pulse `AARGM-ER` (`76%` HVT kill in `38.9 s`).

![Cooperative Harop vs AARGM-ER](results/coop_vs_aargm_showcase.gif)

---

## Quantitative Ablation Results (`n = 50` Runs per Config, 950 Missions)

![SEAD GNC Monte Carlo Benchmark](results/gnc_benchmark.png)

### 1. Path Planner Ablation (`harop_solo`, Continuous IADS, `rpekf` / `ogl`)

| Planner | Survival Rate | HVT Kill Rate | Avg. Risk Integral | Avg. Route Length | Avg. Exposure (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Straight-Line | 26.0% | 18.0% | 30,486.8 | 24.1 km | 177.8 s |
| 2D A* | 30.0% | 26.0% | 11,296.3 | 35.7 km | 131.5 s |
| **3D Theta*** | **38.0%** | **34.0%** | **11,002.0** | **34.5 km** | 134.6 s |

### 2. Bearings-Only Localization vs. CRLB (`emcon_blink`, `theta_star` / `ogl`)

![Bearings-Only Filter Convergence vs CRLB](results/filter_observability.png)

| Estimator | Mode | Median Final Error | Median CRLB | Mean Time-to-Fix (`3σ ≤ 380 m`) | HVT Kill Rate | Decoy Rejection |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cartesian EKF | Solo | 462.0 m | 56.0 m | 471.6 s | 10.0% | 88.0% |
| Bearings UKF | Solo | 276.8 m | 84.2 m | 458.5 s | 14.0% | 86.0% |
| **RPEKF (8-hyp)** | Solo | **111.9 m** | 88.3 m | 456.3 s | 14.0% | 88.0% |
| **RPEKF (8-hyp)** | **2× Coop** | **83.8 m** | **29.2 m** | **340.2 s** | **24.0%** | **96.0%** |

### 3. Terminal Guidance Across SAM Tactics (`harop_solo`, `theta_star` / `rpekf`)

| SAM Tactic | Guidance Law | Median CEP | Kill Rate | Survival Rate | Avg. Impact Angle |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Continuous | Pure Pursuit (PP) | 30.6 m | 18.0% | 44.0% | 20.8° |
| Continuous | True PN (TPN) | 13.6 m | 30.0% | 42.0% | 27.3° |
| Continuous | **Impact-Angle OGL** | **5.1 m** | 28.0% | 36.0% | **67.9°** |
| EMCON Blink | Pure Pursuit (PP) | 28.0 m | 14.0% | 36.0% | 33.2° |
| EMCON Blink | True PN (TPN) | 18.0 m | 16.0% | 28.0% | 27.8° |
| EMCON Blink | **Impact-Angle OGL** | **9.2 m** | 14.0% | 26.0% | **58.0°** |
| Shoot & Scoot (Buk) | Pure Pursuit (PP) | 25.8 m | 48.0% | 90.0% | 25.0° |
| Shoot & Scoot (Buk) | True PN (TPN) | 15.5 m | 56.0% | 86.0% | 31.4° |
| Shoot & Scoot (Buk) | **Impact-Angle OGL** | **14.6 m** | 22.0% | 54.0% | **43.3°** |

### 4. Munition Architecture Comparison (`emcon_blink`, `theta_star` / `rpekf` / `ogl`)

| Mode | HVT Kill Rate | Tor-M1 Suppressed | Survival Rate | Median CEP | Avg. Mission Time | Avg. Exposure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Solo Harop-Class | 18.0% | 0.0% | 28.0% | 6.17 m | 449.4 s | 183.5 s |
| **2× Coop Harop** | **44.0%** | **30.0%** | **54.0%** | **5.53 m** | 453.6 s | 319.6 s |
| **AGM-88G AARGM-ER** | **76.0%** | 0.0% | **76.0%** | 9.56 m | **38.9 s** | **37.0 s** |

---

## Layered Eastern IADS & Propulsion Modeling

The 40 × 40 km ENU theater includes procedural mountain ridges cached onto a `257×257` bilinear LUT (`terrain.py`), mast-aware raycasted LOS occlusion, low-altitude clutter floors, MTI Doppler clutter notches (`TOMB_STONE` / `BUK_TELAR` lose low-altitude targets below `320 m` AGL with `|v_rad| < 55 m/s`), overhead radar blind cones, EMCON blinking (`9 s ON / 8 s OFF`), Buk shoot-and-scoot (`12 m/s`), Shoot-Look-Shoot engagement discipline, an off-PRF RF decoy, and two dismounted RF-silent passive IR `9K333 Verba` MANPADS teams guarding opposite flanks of the `30N6` battery. Every entity is rendered as a lit procedural 3D model (`models3d.py`), including all 4 dispersed `5P85` TEL canisters around `30N6 Tomb Stone`, rotating surveillance dishes, live missile counts remaining on `9A310 Buk`'s launch rails, and sandbagged `Verba` operator firing nests.

| Emitter | NATO Designation | Band / Freq | PRF / PW | Mast | Det. Range | Role / Special Behavior |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `55Zh6M Nebo-M` | Nebo-M (VHF) | VHF / 0.17 GHz | 300 Hz / 40 µs | 12 m | 42.0 km | Ignores stealth RCS; out-of-band for 2–18 GHz seekers |
| `64N6 Big Bird` | Big Bird | S / 2.5 GHz | 450 Hz / 25 µs | 14 m | 36.0 km | Long-range EW surveillance |
| `76N6 Clam Shell` | Clam Shell | S / 3.1 GHz | 1,200 Hz / 12 µs | 32 m | 24.0 km | Low-altitude FMCW acquisition mast |
| `30N6 Tomb Stone` | Tomb Stone (SA-20) | X / 9.2 GHz | 3,200 Hz / 1.8 µs | 28 m | 26.0 km | Primary HVT; 4× `5P85` TELs; fires `48N6`; 110 m floor; 12 s reload |
| `9S18M1 Snow Drift` | Snow Drift | S / 3.0 GHz | 700 Hz / 10 µs | 10 m | 24.0 km | Forward Buk acquisition radar |
| `9A310 Buk (9S35)` | Fire Dome (SA-11) | X / 8.8 GHz | 2,600 Hz / 2.2 µs | 6 m | 18.0 km | Mobile ambush (`12 m/s`); fires `9M317MA`; 85 m floor; 11 s reload |
| `9A331 Tor-M1` | Gauntlet (SA-15) | Ku / 16.5 GHz | 6,400 Hz / 0.8 µs | 5 m | 12.5 km | Point defense; **>68° overhead blind cone**; fires `9M331`; 7.5 s reload |
| `9K333 Verba` (×2) | Verba (MANPADS) | Passive IR | — | 2 m | 3.2 km | Zero RF emission; omitted from RF risk map; fires `9M336` vs subsonic UAVs |
| `Gazetchik-E` | RF Decoy | X / 9.2 GHz | 1,850 Hz / 4.5 µs | 4 m | — | Off-PRF decoy (`DECOY_CW`), rejected by ESM classifier |

### Dual-Stage Variable-Mass Rocket Profiles

| Interceptor / Munition | Total Mass | Boost Fuel / Thrust / Burn | Sustain Fuel / Thrust / Burn | Max G | Proximity Fuze / Lethal Radius | Max Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `9M336` (Verba IR) | 10.8 kg | 2.1 kg / 2.85 kN / 1.8 s | 1.6 kg / 0.62 kN / 4.5 s | 18 G | 2.8 m (≥10 m AGL) | 570 m/s |
| `9M331` (SA-15) | 167 kg | 58.9 kg / 32.37 kN / 4.0 s | 25.8 kg / 7.10 kN / 8.0 s | 42 G | 8 m base, ≥6 m vs small RCS (≥25 m AGL) | 920 m/s |
| `9M317MA` (Buk) | 581 kg | 231 kg / 94.33 kN / 6.0 s | 105 kg / 34.30 kN / 7.5 s | 30 G | 25 m base, RCS-scaled (≥25 m AGL) | 1,350 m/s |
| `48N6` (S-300) | 1,300 kg | 400 kg / 184.0 kN / 5.0 s | 330 kg / 30.36 kN / 25.0 s | 20 G | 25 m base, RCS-scaled (≥25 m AGL) | 1,650 m/s |
| `AGM-88G AARGM-ER` | 467 kg | 130 kg / 24.15 kN / 12.0 s | 70 kg / 4.26 kN / 40.0 s* | 26 G | 24 m | 1,080 m/s |

*\*AARGM-ER sustain pulse triggers at `t ≥ 12.5 s` once airspeed decays to `≤ 725 m/s`.*

Vertical cold-launched SAMs (`48N6`, `9M331`) perform gas-dynamic pitch-over during cold-launch hover before the booster fully accelerates, and the receding self-destruct guard only arms after a missile has actually begun closing on its target. Command-guided RF SAMs drop guidance if their shooter radar is destroyed, while fire-and-forget IR `9M336` missiles continue homing autonomously. SAM tracking models time-correlated Ornstein–Uhlenbeck glint (`τ = 1.6 s`), low-altitude multipath degradation (`<450 m` AGL: `2.05×` for `48N6`, `1.65×` for `9M317MA`), supersonic lag, and RCS-scaled proximity fuzing with continuous segment closest-point-of-approach (CPA) detonation.

---

## GNC Stack & Project Layout

```text
sead-homing-simulator/
├── src/sead_sim/
│   ├── terrain.py       # 257x257 bilinear heightmap LUT, mast LOS raycaster, RF risk grid
│   ├── iads.py          # Eastern IADS, MTI notch, SLS, cold-launch pitch-over, Verba MANPADS
│   ├── planner.py       # Straight-Line, 2D A*, and any-angle 3D Theta* risk planners
│   ├── estimators.py    # ESM classifier, EKF, UKF, 8-hyp RPEKF, CRLB/FIM, INS drift
│   ├── guidance.py      # Harop/AARGM-ER profiles, Pure Pursuit, True PN, Impact-Angle OGL
│   ├── sim.py           # 10 Hz 3D simulation engine, mission FSM, trajectory recorder
│   ├── models3d.py      # Procedural lit 3D meshes (radars, TELs, MANPADS, SAMs, plumes)
│   ├── renderer.py      # Offscreen ModernGL 3D tactical display + 2D risk-map PiP + GIF writer
│   ├── viewer.py        # Interactive Pygame + ModernGL live viewer (0.5x–16x wall-clock)
│   ├── acmi.py          # Tacview 2.2 (.txt.acmi) telemetry exporter
│   └── evaluate.py      # Parallel Monte Carlo ablation suite & asset generator
├── tests/
│   └── test_sead_gnc.py # 9 unit tests (terrain, motors, ESM, planners, RPEKF, Tor cone, cold-launch/MANPADS, render)
└── results/             # metrics.json, plots, hero PNG, GIFs, and sead_mission.txt.acmi
```

---

## Installation & Usage

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell (or source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev]"
```

Run the unit test suite:

```bash
pytest -v
```

Launch the interactive 3D tactical viewer:

```bash
python -m sead_sim.viewer --mode harop_solo --tactic emcon_blink --seed 49
```

| Key / Input | Action |
| :--- | :--- |
| `1` – `4` | Switch camera presets (`1` Split Map+3D, `2` Orbit, `3` Chase, `4` Target) |
| Mouse Drag / Scroll | Orbit camera / zoom in and out |
| `Space` | Pause / resume playback |
| `Left` / `Right` | Scrub backward / forward (`2 s`) |
| `[` / `]` (or `-` / `+`) | Adjust wall-clock playback speed (`0.5x`, `1.0x RT`, `2x`, `4x`, `8x`, `16x`) |
| `M` | Cycle mode (`harop_solo` / `harop_coop` / `aargm_er`) |
| `E` | Cycle SAM tactic (`continuous` / `emcon_blink` / `shoot_and_scoot`) |
| `R` | Advance to a new theater seed |
| `Esc` | Quit viewer |

Regenerate the full ablation suite, plots, GIFs, hero still, and ACMI file:

```bash
python -m sead_sim.evaluate --n-runs 50 --output-dir results
```

### Tacview Replay
The generated file [`results/sead_mission.txt.acmi`](results/sead_mission.txt.acmi) conforms to the Tacview 2.2 plain-text ACMI format and can be opened directly in Tacview for external 3D trajectory inspection.
