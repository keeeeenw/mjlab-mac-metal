![Project banner](https://raw.githubusercontent.com/mujocolab/mjlab/main/docs/source/_static/mjlab-banner.jpg)

# mjlab-mac-metal

Apple Silicon Metal port of **[mujocolab/mjlab](https://github.com/mujocolab/mjlab)** (`v1.5.3` / MuJoCo `3.10.0`), powered by **[mujoco-mac-metal](https://github.com/keeeeenw/mujoco-mac-metal)**.

Upstream `mjlab` requires an NVIDIA CUDA GPU for GPU simulation and training, supporting macOS on CPU only. This fork adds a native **Apple Metal (`--device mps`)** backend (`MetalSimulation` + `MetalRayQueries`) so full `ManagerBasedRlEnv` rollouts, raycast/contact sensors, and `RSL-RL` PPO training run end-to-end on Apple Silicon GPUs with `PYTORCH_ENABLE_MPS_FALLBACK=0`.

---

## Quickstart (macOS Apple Silicon)

1. Clone this repository alongside [`mujoco-mac-metal`](https://github.com/keeeeenw/mujoco-mac-metal) and install into a Python `3.12` environment (`mujoco==3.10.0`, `torch==2.9.1`):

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
# Sanity-check an environment on Metal with dummy actions
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/play Mjlab-Cartpole-Swingup --device mps --agent random --num-envs 64

# Train PPO end-to-end on Apple Metal (MPS)
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/train Mjlab-Cartpole-Swingup --device mps --env.scene.num-envs 256

# Run CPU vs. Metal parity & inference-mode tests
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/pytest -v tests/test_metal_backend.py

# Reproduce full A/B CPU vs. Metal accuracy & latency benchmarks
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python scripts/benchmark_cpu_vs_metal.py
```

---

## A/B Benchmark Summary (CPU vs. Apple Metal)

Measured serially on an idle **Apple M1 Max (32 GB, macOS arm64, MuJoCo `3.10.0`, PyTorch `2.9.1`, `PYTORCH_ENABLE_MPS_FALLBACK=0`)**.

### 1. Numerical Accuracy (`num_envs=8`)

| Task | 1-Substep `qpos` Max Err (Metal vs. C `f64`) | 1-Substep `qpos` Max Err (`mjwarp` CPU vs. C `f64`) | Multi-Step `actor_obs` MAE (Metal vs. CPU) | Termination Agreement |
| :--- | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `1.15e-09` | `1.15e-09` | `4.17e-07` (`125` substeps) | `100%` |
| `Mjlab-Lift-Cube-Yam` | `1.34e-04` (`MAE 3.5e-06`) | `1.15e-04` (`MAE 3.9e-06`) | `4.27e-04` (`100` substeps) | `100%` |
| `Mjlab-Velocity-Flat-Unitree-Go1` | **`1.25e-08`** (`10×` tighter) | `1.22e-07` | `1.72e-06` (`80` substeps) | `100%` |
| `Mjlab-Velocity-Flat-Unitree-G1` | **`4.05e-08`** (`6.8×` tighter) | `2.75e-07` | `7.41e-07` (`20` substeps) | `100%` |

### 2. Latency & Throughput Highlights

| Workload | Batch (`num_envs`) | CPU (`mjwarp`) | CPU (C `rollout` 8T) | Apple Metal (`mps`) |
| :--- | :---: | :---: | :---: | :---: |
| `Cartpole-Swingup` substep | `256` / `4096` | `1.79 ms` / `8.82 ms` | `0.07 ms` / `0.79 ms` | `75.16 ms` / `302.54 ms` (`13.5k` steps/s @ `4096`) |
| `Lift-Cube-Yam` substep (`nr=1611`) | `64` / `128` | `13.02 ms` / `21.61 ms` | `0.20 ms` / `0.35 ms` | `959.44 ms` / `982.61 ms` |
| `Unitree-Go1` substep (`nr=1275`) | `16` / `64` | `13.87 ms` / `45.32 ms` | `0.22 ms` / `0.69 ms` | `2,272 ms` / `2,872 ms` |
| `Unitree-G1` substep (`nr=3035`) | `8` / `16` | `3.85 ms` / `4.40 ms` | `0.11 ms` / `0.15 ms` | `6,525 ms` / `8,195 ms` |
| `Cartpole-Swingup` PPO iter (`8` steps/env) | `1024` | `270.3 ms` (`30.3k` env-steps/s) | — | `5,743.8 ms` (`1.43k` env-steps/s) |

Full tables and raw JSON metrics: **[docs/metal_support.md](docs/metal_support.md)** and **[results/ab_cpu_vs_metal_report.json](results/ab_cpu_vs_metal_report.json)**.

---

## Key Considerations & Next Steps

- **Pinned MuJoCo `3.10.0` baseline**: Branched from upstream `mjlab` `v1.5.3` so `mjlab`, `mujoco-warp`, and `mujoco-mac-metal` share exact MuJoCo `3.10.0` semantics (upstream `mjlab` `v1.6+` moved to `mujoco-core 4.x`).
- **Accuracy-first Metal runtime today, throughput optimizations next**: `mujoco-mac-metal` currently prioritizes strict C-`float64` transactional equivalence (compensated precision planes + per-step rollback ledgers), which outperforms `mjwarp` in single-step accuracy on `Go1`/`G1` (`7×–216×` closer to C `float64` on `qpos` and `sensordata`) but is currently slower than CPU due to two clear bottlenecks:
  1. **Python/MPS per-substep dispatch floor (`~67 ms`)**: `Cartpole` substep time is flat from `B=1` (`67.3 ms`) to `B=256` (`75.2 ms`), dominated by per-stage Python launch/ownership/rollback overhead rather than GPU math.
  2. **Uncompacted static candidate constraint rows (`nr = 1,275–3,035`)**: Multi-geom robots sweep all static candidate rows per Newton iteration instead of compacting active broadphase contacts (`njmax`), and allocate `O(nr²)` debug workspaces (which currently prevents `~600`-geom `Rough` terrain tasks from fitting `int32` workspace indexing).
- **Domain randomization**: Model constants (`geom_friction`, `body_mass`) in `MetalSimulation` are currently shared across worlds rather than randomized per world.

See **[docs/metal_support.md](docs/metal_support.md)** for full architectural details and the optimization roadmap.

---

## Upstream Project & License

`mjlab` combines [Isaac Lab](https://github.com/isaac-sim/IsaacLab)'s manager-based API with [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp). Full upstream documentation is available at **[mujocolab.github.io/mjlab](https://mujocolab.github.io/mjlab/)**, and the project is licensed under the [Apache License, Version 2.0](LICENSE).
