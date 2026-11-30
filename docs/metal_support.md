# Apple Metal Support in `mjlab-mac-metal`

This document describes the architecture, benchmark methodology, full A/B results, and optimization roadmap for running `mjlab` natively on Apple Silicon GPUs (`device="mps"`) via [`mujoco-mac-metal`](https://github.com/keeeeenw/mujoco-mac-metal).

---

## 1. Architecture Overview

Upstream `mjlab` (`v1.5.3`, MuJoCo `3.10.0`) runs `mujoco_warp` (`mjwarp`) on NVIDIA CUDA GPUs and supports macOS on CPU only. `mjlab-mac-metal` adds a first-class `mps` simulation backend with zero silent CPU fallback (`PYTORCH_ENABLE_MPS_FALLBACK=0`):

- **`src/mjlab/sim/metal_sim.py`**:
  - `select_metal_profile(mj_model)` maps `mjINT_IMPLICITFAST` → `"integrated_implicitfast_v1"`, `mjINT_IMPLICIT` → `"integrated_implicit_v1"`, `mjINT_RK4` → `"integrated_rk4_v1"`, and `mjINT_EULER` → `"integrated_scalable_v1"`.
  - `MetalModelBridge` mirrors `mjwarp.Model` field shapes on `mps` and supports `expand_fields()` for domain-randomization buffers.
  - `MetalDataBridge` and `MetalTensorProxy` allocate persistent fixed-address MPS tensors (`qpos`, `qvel`, `qacc`, `ctrl`, `xpos`, `xquat`, `xmat`, `site_xpos`, `cvel`, `sensordata`, `qfrc_*`, etc.) so cached slice views inside `BuiltinSensor` and `ContactSensor` remain live across `step()`, `forward()`, and `reset()`.
  - `MetalSimulationBackend` wraps `mujoco_metal.MetalSimulation`, synchronizes dirty MPS inputs without host readbacks, isolates `MetalSimulation` workspace version counters from `torch.inference_mode()` during `RSL-RL` rollouts, and executes raycast queries on Metal via `MetalRayQueries`.
- **`src/mjlab/sim/sim.py`**: Routes `device.startswith("mps")` to `MetalSimulationBackend` while keeping `cpu` and `cuda` paths untouched.
- **`src/mjlab/sensor/raycast_sensor.py` & `sensor_context.py`**: Dispatches `RayCastSensor` and `TerrainHeightSensor` (`foot_height_scan`) through `MetalRayQueries.run_device()`.
- **`src/mjlab/scripts/train.py`**: Adds `--device` (`cpu`, `mps`, `cuda:0`) to `TrainConfig` for single-device `RSL-RL` PPO training.

---

## 2. Full A/B Benchmark Results (Apple M1 Max, 32 GB)

All measurements were collected serially on an idle **Apple M1 Max (32 GB, macOS arm64, Python `3.12.10`, MuJoCo `3.10.0`, PyTorch `2.9.1`)** with `PYTORCH_ENABLE_MPS_FALLBACK=0` and explicit `torch.mps.synchronize()` around timed regions. Raw data is stored in [`../results/ab_cpu_vs_metal_report.json`](../results/ab_cpu_vs_metal_report.json).

### 2.1 Single-Substep Oracle Parity (`num_envs=8` vs. C `float64` `mujoco.mj_step`)

| Task | Model (`nv / nu / ngeom / nr`) | Metal `qpos` Max Err | `mjwarp` CPU `qpos` Max Err | Metal `sensordata` Max Err | `mjwarp` CPU `sensordata` Max Err |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `2 / 1 / 6 / 86` | `1.15e-09` | `1.15e-09` | `0.0` | `0.0` |
| `Mjlab-Lift-Cube-Yam` | `14 / 7 / 58 / 1611` | `1.34e-04` (`MAE 3.52e-06`) | `1.15e-04` (`MAE 3.92e-06`) | `0.0` | `0.0` |
| `Mjlab-Velocity-Flat-Unitree-Go1` | `18 / 12 / 44 / 1275` | **`1.25e-08`** | `1.22e-07` | **`8.84e-05`** | `1.91e-02` |
| `Mjlab-Velocity-Flat-Unitree-G1` | `35 / 29 / 69 / 3035` | **`4.05e-08`** | `2.75e-07` | **`4.47e-05`** | `3.51e-03` |

Because `mujoco-mac-metal` maintains compensated 2/3-word float32 precision planes across mass, constraint, and integration stages, its single-step `qpos` and `sensordata` outputs on `Unitree-Go1` and `Unitree-G1` are **7×–216× closer to C `float64` MuJoCo** than `mjwarp` float32 CPU.

### 2.2 Multi-Step Closed-Loop `ManagerBasedRlEnv` Rollout Parity (`num_envs=8`)

| Task | Horizon (Env Steps / Substeps) | Mean `actor_obs` MAE | Mean `reward` MAE | Final `xpos` Max Drift (m) | Termination Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `25 / 125` | `4.17e-07` | `2.86e-09` | `1.16e-06` | `100.0%` |
| `Mjlab-Lift-Cube-Yam` | `25 / 100` | `4.27e-04` | `2.14e-09` | `7.39e-03` | `100.0%` |
| `Mjlab-Velocity-Flat-Unitree-Go1` | `20 / 80` | `1.72e-06` | `8.03e-08` | `7.45e-07` | `100.0%` |
| `Mjlab-Velocity-Flat-Unitree-G1` | `5 / 20` | `7.41e-07` | `5.59e-08` | `1.79e-07` | `100.0%` |

### 2.3 Latency & Throughput Sweep (`CPU mjwarp`, `CPU C-MuJoCo 8-Thread Rollout`, `Apple Metal`)

| Task | `num_envs` | CPU `mjwarp` Env Step (ms) | Metal Env Step (ms) | CPU `mjwarp` Substep (ms) | C `rollout` 8T Substep (ms) | Metal Substep (ms) | Metal Pure Sim World-Steps/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cartpole-Swingup` | `1` | `8.36` | `408.40` | `1.34` | `0.003` | `67.34` | `14.9` |
| `Cartpole-Swingup` | `16` | `7.93` | `439.72` | `1.26` | `0.025` | `66.76` | `239.7` |
| `Cartpole-Swingup` | `64` | `9.09` | `1191.80` | `1.63` | `0.032` | `67.85` | `943.2` |
| `Cartpole-Swingup` | `256` | `11.22` | `1409.62` | `1.79` | `0.065` | `75.16` | `3,406.1` |
| `Cartpole-Swingup` | `1024` | `20.04` | `1897.81` | `3.24` | `0.214` | `214.09` | `4,783.0` |
| `Cartpole-Swingup` | `4096` | `55.72` | `4070.04` | `8.82` | `0.787` | `302.54` | `13,538.7` |
| `Lift-Cube-Yam` | `1` | `19.97` | `2608.45` | `3.72` | `0.021` | `463.42` | `2.2` |
| `Lift-Cube-Yam` | `16` | `29.57` | `6423.80` | `6.12` | `0.057` | `1123.32` | `14.2` |
| `Lift-Cube-Yam` | `64` | `60.72` | `6083.34` | `13.02` | `0.200` | `959.44` | `66.7` |
| `Lift-Cube-Yam` | `128` | `100.73` | `5491.92` | `21.61` | `0.353` | `982.61` | `130.3` |
| `Unitree-Go1` | `1` | `20.06` | `4397.26` | `3.44` | `0.085` | `1072.88` | `0.9` |
| `Unitree-Go1` | `16` | `61.46` | `10742.73` | `13.87` | `0.222` | `2272.15` | `7.0` |
| `Unitree-Go1` | `64` | `206.17` | `17081.96` | `45.32` | `0.689` | `2872.26` | `22.3` |
| `Unitree-G1` | `1` | `18.91` | `19831.97` | `3.26` | `0.048` | `6188.46` | `0.2` |
| `Unitree-G1` | `8` | `21.21` | `53914.47` | `3.85` | `0.113` | `6524.88` | `1.2` |
| `Unitree-G1` | `16` | `26.85` | `57953.31` | `4.40` | `0.149` | `8195.30` | `2.0` |

### 2.4 End-to-End `RSL-RL` PPO Training Iteration A/B

| Task | `num_envs × steps` | CPU PPO Iter (ms) | CPU Transitions/s | Metal (`mps`) PPO Iter (ms) | Metal Transitions/s |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `256 × 8` | `161.6` | `12,671.9` | `4,426.7` | `462.6` |
| `Mjlab-Cartpole-Swingup` | `1024 × 8` | `270.3` | `30,307.5` | `5,743.8` | `1,426.2` |
| `Mjlab-Lift-Cube-Yam` | `64 × 4` | `373.3` | `685.7` | `14,942.1` | `17.1` |

---

## 3. Bottleneck Diagnosis & Next-Step Roadmap for `mujoco-mac-metal`

Running `mjlab` as a macro-benchmark exposed three concrete architectural bottlenecks in `mujoco-mac-metal` that explain the current latency gap despite near-`float64` accuracy:

1. **Per-substep Python/MPS launch & transactional rollback floor (`~67 ms` per `step(1)` even at `B=1, nv=2`)**:
   - On `Cartpole-Swingup`, `pure_sim_substep_ms` stays nearly flat from `B=1` (`67.3 ms`) to `B=256` (`75.2 ms`), proving that small-model latency is dominated by Python-side per-stage MPS kernel dispatch, `OperationPlan` ownership checks, compensated precision passes (`_qacc_low_for_sensor`), and full per-step rollback/history clones (`_record_accepted_step`).
   - Adding a fused **"RL fast-step" mode** in `mujoco-mac-metal` (encoding the substep pipeline into a single Metal command buffer without per-step Python ownership ledgers or rollback clones, plus multi-substep `step(decimation)` for `BuiltinMotorActuator` tasks) directly targets this `~67 ms` floor.
2. **Uncompacted static candidate constraint rows (`nr = 1,275–3,035`) and `O(nr²)` debug workspace**:
   - Robot URDF/MJCF scenes without exhaustive pairwise `<exclude>` tags produce hundreds of candidate geom pairs (`Yam`: `nr=1,611`; `Go1`: `nr=1,275`; `G1`: `nr=3,035`). Currently, `mujoco-mac-metal` sweeps all `nr` candidate rows per Newton/implicitfast iteration on one thread per world even when `<25` contact rows are active, and allocates a `B × nr × nr` `workspace_debug` matrix (which also overflows `int32` indexing on `600`-geom procedural `Rough` terrains).
   - Adding **post-broadphase active-contact compaction (`njmax`)** and removing eager `O(nr²)` debug workspace allocation will cut `Yam`/`Go1`/`G1` solver work by `50×–100×` and unlock `Rough` terrain tasks.
3. **Lightweight post-step kinematics refresh & batched model constants**:
   - `ManagerBasedRlEnv.step()` currently calls `sim.forward()` (`forward_skip()`) after the `decimation` loop to refresh body/site poses, incurring an extra full constraint solve per env step when only `mj_kinematics` + `mj_comPos` are needed.
   - Supporting per-world batched model constants (`geom_friction`, `body_mass`, `dof_armature`) inside `mujoco-mac-metal` will enable heterogeneous domain randomization (`dr.*`) across parallel environments.
