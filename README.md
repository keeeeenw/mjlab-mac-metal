![Project banner](https://raw.githubusercontent.com/mujocolab/mjlab/main/docs/source/_static/mjlab-banner.jpg)

# mjlab-mac-metal

Apple Silicon Metal port of **[mujocolab/mjlab](https://github.com/mujocolab/mjlab)** (`v1.5.3` / MuJoCo `3.10.0`), powered by **[mujoco-mac-metal](https://github.com/keeeeenw/mujoco-mac-metal)**.

Upstream `mjlab` requires an NVIDIA CUDA GPU for GPU simulation and training, supporting macOS on CPU only. This fork adds a native **Apple Metal (`--device mps`)** backend (`MetalSimulation` + `MetalRayQueries`) so vectorized `ManagerBasedRlEnv` rollouts, raycast/contact sensors, and `RSL-RL` PPO training run end-to-end on Apple Silicon GPUs with `PYTORCH_ENABLE_MPS_FALLBACK=0`.

---

## Quickstart (macOS Apple Silicon)

1. Clone alongside [`mujoco-mac-metal`](https://github.com/keeeeenw/mujoco-mac-metal) and install into a Python `3.12` environment (`mujoco==3.10.0`, `torch==2.9.1`):

```bash
git clone https://github.com/keeeeenw/mujoco-mac-metal.git
git clone https://github.com/keeeeenw/mjlab-mac-metal.git
cd mjlab-mac-metal

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . -e ../mujoco-mac-metal/metal pytest
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/mujoco-metal doctor --gpu
```

2. Run policy evaluation, PPO training, parity tests, or the A/B benchmark on Apple Metal:

```bash
# Step an environment on Metal with random actions
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/play Mjlab-Velocity-Flat-Unitree-Go1 --device mps --agent random --num-envs 256

# Train PPO end-to-end on Apple Metal (MPS)
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/train Mjlab-Velocity-Flat-Unitree-Go1 --device mps --env.scene.num-envs 256

# Run CPU vs. Metal parity & inference-mode tests
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/pytest -v tests/test_metal_backend.py

# Reproduce full A/B CPU vs. Metal accuracy & latency benchmarks
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python scripts/benchmark_cpu_vs_metal.py
```

---

## A/B Benchmark Highlights (CPU `mjwarp` vs. Apple Metal `mps`)

Measured serially on an idle **Apple M1 Max (32 GB, macOS arm64, MuJoCo `3.10.0`, PyTorch `2.9.1`, `PYTORCH_ENABLE_MPS_FALLBACK=0`)**.

### 1. Latency & Throughput (`sim.step()`, `env.step()`, and `RSL-RL` PPO)

| Task | Batch (`num_envs`) | Substep Speedup vs. CPU `mjwarp` | `env.step()` Speedup vs. CPU `mjwarp` | End-to-End PPO Speedup (`B=256` / `4096`) |
| :--- | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `4096` | **`4.04×`** (`2.12 ms` vs. `8.56 ms`, `1.93M` steps/s) | **`2.25×`** (`25.1 ms` vs. `56.4 ms`, `163.3k` env-steps/s) | **`1.51×`** (`460 ms` vs. `693 ms` @ `4096×8`) |
| `Mjlab-Lift-Cube-Yam` | `128` / `512` | **`8.29×` / `15.37×`** (`4.90 ms` vs. `75.3 ms` @ `512`) | **`3.38×` / `8.20×`** (`39.6 ms` vs. `324.5 ms` @ `512`) | **`2.23×`** (`480 ms` vs. `1,068 ms` @ `256×4`) |
| `Mjlab-Velocity-Flat-Unitree-Go1` | `256` / `512` | **`19.23×` / `33.16×`** (`8.23 ms` vs. `272.9 ms` @ `512`) | **`9.35×` / `16.56×`** (`56.6 ms` vs. `937.8 ms` @ `512`) | **`6.66×`** (`587 ms` vs. `3,913 ms` @ `256×4`) |
| `Mjlab-Velocity-Flat-Unitree-G1` | `64` / `256` | **`1.80×` / `3.68×`** (`14.7 ms` vs. `54.0 ms` @ `256`) | **`1.25×` / `2.96×`** (`117.0 ms` vs. `345.8 ms` @ `256`) | **`1.80×`** (`726 ms` vs. `1,308 ms` @ `256×4`) |

### 2. Numerical Accuracy (`num_envs=8` vs. C `float64` MuJoCo & CPU `mjwarp`)

| Task | 1-Substep `qpos` Max Err (Metal vs. C `f64`) | 1-Substep `qpos` Max Err (`mjwarp` CPU vs. C `f64`) | Multi-Step `actor_obs` MAE (Metal vs. CPU) | Termination Agreement |
| :--- | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `1.15e-09` | `1.15e-09` | `9.60e-08` (`125` substeps) | `100%` |
| `Mjlab-Lift-Cube-Yam` | **`5.87e-05`** (`MAE 2.06e-06`) | `1.15e-04` (`MAE 3.92e-06`) | `4.54e-08` (`100` substeps) | `100%` |
| `Mjlab-Velocity-Flat-Unitree-Go1` | `9.49e-07` | `1.22e-07` | `3.06e-06` (`80` substeps) | `100%` |
| `Mjlab-Velocity-Flat-Unitree-G1` | **`5.83e-08`** | `2.75e-07` | `2.21e-04` (`60` substeps) | `100%` |

Full benchmark tables, kernel optimization details, and raw JSON metrics: **[docs/metal_support.md](docs/metal_support.md)** and **[results/ab_cpu_vs_metal_report.json](results/ab_cpu_vs_metal_report.json)**.

---

## Key Considerations

- **Pinned MuJoCo `3.10.0` baseline**: Branched from upstream `mjlab` `v1.5.3` so `mjlab`, `mujoco-warp`, and `mujoco-mac-metal` share exact MuJoCo `3.10.0` physics semantics (upstream `mjlab` `v1.6+` moved to `mujoco-core 4.x`).
- **Hardware-`float32` RL fast path (`fast_math=True`)**: `MetalSimulationBackend` activates `mujoco-mac-metal`'s low-overhead RL pipeline — SIMD32 `threadgroup`-SRAM active-compacted primal Newton/CG solver, fused block-sparse `LDLᵀ` implicit-velocity solver, in-place Euler integration, and single-launch bridge arena sync — while preserving default strict C-`float64` transactional mode (`fast_math=False`) in `mujoco-mac-metal`.
- **Current limitations**:
  - **Batch crossover**: At very small batches (`B ≤ 16`) on tiny or high-DOF scenes, fixed MPS command-buffer dispatch overhead dominates; Metal pulls decisively ahead for vectorized RL batches (`B ≥ 64`).
  - **Procedural `Rough` terrains & per-env domain randomization**: ~600-geom procedural `Rough` terrains currently exceed static candidate-pair `int32` preflight limits, and model constants (`geom_friction`, `body_mass`) are shared across worlds rather than randomized per world.

See **[docs/metal_support.md](docs/metal_support.md)** for full architectural details and next steps.

---

## Upstream Project & License

`mjlab` combines [Isaac Lab](https://github.com/isaac-sim/IsaacLab)'s manager-based API with [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp). Full upstream documentation is available at **[mujocolab.github.io/mjlab](https://mujocolab.github.io/mjlab/)**, and the project is licensed under the [Apache License, Version 2.0](LICENSE).
