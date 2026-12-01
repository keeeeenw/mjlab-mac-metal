# Apple Metal Support in `mjlab-mac-metal`

This document describes the architecture, Metal kernel and runtime optimizations, benchmark methodology, full A/B results, and remaining considerations for running `mjlab` natively on Apple Silicon GPUs (`device="mps"`) via [`mujoco-mac-metal`](https://github.com/keeeeenw/mujoco-mac-metal).

---

## 1. Architecture Overview

Upstream `mjlab` (`v1.5.3`, MuJoCo `3.10.0`) runs `mujoco_warp` (`mjwarp`) on NVIDIA CUDA GPUs and supports macOS on CPU only. `mjlab-mac-metal` adds a first-class `mps` simulation backend with zero silent CPU fallback (`PYTORCH_ENABLE_MPS_FALLBACK=0`):

- **`src/mjlab/sim/metal_sim.py`**:
  - `select_metal_profile(mj_model)` maps `mjINT_IMPLICITFAST` → `"integrated_implicitfast_v1"`, `mjINT_IMPLICIT` → `"integrated_implicit_v1"`, `mjINT_RK4` → `"integrated_rk4_v1"`, and `mjINT_EULER` → `"integrated_scalable_v1"`.
  - `MetalModelBridge` mirrors `mjwarp.Model` field shapes on `mps` and supports `expand_fields()` for domain-randomization buffers.
  - `MetalDataBridge` packs all 30 simulation tensor views (`qpos`, `qvel`, `qacc`, `ctrl`, `xpos`, `xquat`, `xmat`, `site_xpos`, `cvel`, `sensordata`, `qfrc_*`, etc.) into one contiguous MPS `_arena` updated in a **single SIMD32 `sync_mjlab_bridge` MSL kernel launch**, keeping cached slice views inside `BuiltinSensor` and `ContactSensor` live across `step()`, `forward()`, and `reset()`.
  - `MetalSimulationBackend` wraps `mujoco_metal.MetalSimulation(..., fast_math=True)`, routes `step()` / `forward()` through `step_fast()` / `forward_fast()`, synchronizes dirty MPS inputs without host readbacks, isolates workspace version counters from `torch.inference_mode()` during `RSL-RL` rollouts, and executes batched raycast queries via a single-launch per-ray `bodyexclude` Metal kernel (`MetalRayQueries.run_fast_per_ray_device`).
- **`src/mjlab/sim/sim.py`**: Routes `device.startswith("mps")` to `MetalSimulationBackend` while keeping `cpu` and `cuda` paths untouched.
- **`src/mjlab/sensor/raycast_sensor.py` & `sensor_context.py`**: Dispatches `RayCastSensor` and `TerrainHeightSensor` (`foot_height_scan`) through `MetalSimulationBackend.run_raycast_sensor()`.
- **`src/mjlab/scripts/train.py`**: Adds `--device` (`cpu`, `mps`, `cuda:0`) to `TrainConfig` for single-device `RSL-RL` PPO training.

---

## 2. Metal Kernel & Pipeline Optimizations (`fast_math=True`)

While `mujoco-mac-metal`'s default `fast_math=False` mode preserves strict C-`float64` transactional equivalence (compensated 2/3-word float32 precision planes, `_original013` tensor-ownership ledgers, and per-step rollback snapshots), RL workloads require high-throughput batched `float32` stepping. Enabling `fast_math=True` activates six targeted GPU optimizations across `mujoco_metal` and `mjlab`:

1. **SIMD32 `threadgroup`-SRAM Active-Compacted Primal Newton/CG Solver (`shaders/fast_newton.metal`)**:
   - Hardware-`float32` narrowphase (`contact_produce_fast_f32`) and active-only contact Jacobian/reference assembly (`contact_normal_fast_f32`) skip pruned broadphase pairs and eliminate eager `O(nr²)` Delassus debug workspace allocations.
   - `solve_coupled_constraints_fast_sram36_f32` (`nv ≤ 36`, `~7.2 KB` `threadgroup` SRAM → **4 concurrent threadgroups/core** on Apple M1 Max) and `solve_coupled_constraints_fast_f32` (`nv ≤ 64` SRAM + `>64` device fallback) assign one 32-lane SIMDgroup per world.
   - Uses `simd_or` + `ctz` bitmask scans over `contact_count`, `force_comp`, and `hess_comp` so only violated constraint rows load `J_comp` coalesced into SRAM (`tg_j`), assembles packed lower-triangular Hessians (`ntri = nv(nv+1)/2`) and Cholesky factors entirely in on-chip SRAM, and runs a **cancellation-free shifted 3-alpha fused `mjwarp` line search** (`fast_primal_line_eval_3alphas_simd`).
2. **Fused Block-Sparse `LDLᵀ` Implicit-Velocity Solver (`solve_effective_components_fast_f32`)**:
   - Replaces 126–315 preconditioned GMRES kernel launches for `mjINT_IMPLICITFAST` (`(M + arm - dt · D_sym) x = rhs`) with **1 single SIMD32 `threadgroup`-SRAM block-sparse descending `LDLᵀ` kernel** whenever kinematic-tree velocity derivatives reside within `MetalComponentMassSolver` mass blocks (cutting `G1` implicit integration from `~180 ms` to `~0.1–1.4 ms`).
3. **Hardware-`float32` Kinematics, Smooth RNE/CRB, and Mass Solve**:
   - Single-word `forward_kinematics_fast_f32`, 4-kernel `smooth_bias_fast_f32`, and `solve_components_fast_f32` eliminate 2/3-word emulated `DoubleFloat` / `KinDD` overhead on the smooth dynamics path.
4. **In-Place Hardware-`float32` Semi-Implicit Euler Integrator (`semi_implicit_euler_inplace_fast_f32`)**:
   - Commits `qpos` (including exact quaternion exponential map), `qvel`, `qacc`, `qacc_warmstart`, and `time` in place in **1 kernel launch**, eliminating 5 per-substep `.copy_()` dispatches.
5. **Stage-Selective Sensors & `cacc`-Only RNE Post-Pass (`rne_cacc_only_fast_f32`)**:
   - Inspects `model.sensor_type` once at startup to skip unused sensor families entirely, caches sensor `intprm` on MPS (removing per-substep CPU→MPS uploads), and skips `O(nc · npairs)` external contact wrench accumulation when only IMU (`accelerometer` / `gyro` / `frame*`) and `mjSENS_CONTACT` sensors are present.
6. **Single-Launch Contiguous `MetalDataBridge` Sync & Per-Ray `bodyexclude` Raycasts**:
   - Syncs all 30 `mjlab` bridge views (including quaternion-to-`3×3` rotation matrix conversion) in 1 GPU launch and batches multi-body raycast sensors without host-side per-body splitting.

---

## 3. Full A/B Benchmark Results (Apple M1 Max, 32 GB)

All measurements were collected serially on an idle **Apple M1 Max (32 GPU cores, 32 GB unified memory, macOS arm64, Python `3.12.10`, MuJoCo `3.10.0`, PyTorch `2.9.1`)** with `PYTORCH_ENABLE_MPS_FALLBACK=0` and explicit `torch.mps.synchronize()` around timed regions (after 4 warmup iterations). Raw data is stored in [`../results/ab_cpu_vs_metal_report.json`](../results/ab_cpu_vs_metal_report.json).

### 3.1 Single-Substep Oracle Parity (`num_envs=8` vs. C `float64` `mujoco.mj_step`)

| Task | Model (`nv / nu / ngeom / nr`) | Metal `qpos` Max Err | `mjwarp` CPU `qpos` Max Err | Metal `sensordata` Max Err | `mjwarp` CPU `sensordata` Max Err |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `2 / 1 / 6 / 86` | `1.15e-09` | `1.15e-09` | `0.0` | `0.0` |
| `Mjlab-Lift-Cube-Yam` | `14 / 7 / 58 / 1611` | **`5.87e-05`** (`MAE 2.06e-06`) | `1.15e-04` (`MAE 3.92e-06`) | `0.0` | `0.0` |
| `Mjlab-Velocity-Flat-Unitree-Go1` | `18 / 12 / 44 / 1275` | `9.49e-07` | `1.22e-07` | **`4.04e-03`** | `1.91e-02` |
| `Mjlab-Velocity-Flat-Unitree-G1` | `35 / 29 / 69 / 3035` | **`5.83e-08`** | `2.75e-07` | **`9.91e-04`** | `3.51e-03` |

### 3.2 Multi-Step Closed-Loop `ManagerBasedRlEnv` Rollout Parity (`num_envs=8`)

| Task | Horizon (Env Steps / Substeps) | Mean `actor_obs` MAE | Mean `reward` MAE | Final `xpos` Max Drift (m) | Termination Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `25 / 125` | `9.60e-08` | `1.12e-09` | `2.09e-07` | `100.0%` |
| `Mjlab-Lift-Cube-Yam` | `25 / 100` | `4.54e-08` | `9.02e-10` | `1.79e-07` | `100.0%` |
| `Mjlab-Velocity-Flat-Unitree-Go1` | `20 / 80` | `3.06e-06` | `1.61e-07` | `1.04e-06` | `100.0%` |
| `Mjlab-Velocity-Flat-Unitree-G1` | `15 / 60` | `2.21e-04` | `6.71e-06` | `1.69e-04` | `100.0%` |

### 3.3 Latency & Throughput Sweep (`CPU mjwarp`, `CPU C-MuJoCo 8-Thread Rollout`, `Apple Metal mps`)

| Task | `num_envs` | CPU `mjwarp` Env Step (ms) | Metal Env Step (ms) | Env Step Speedup | CPU `mjwarp` Substep (ms) | Metal Substep (ms) | Substep Speedup vs. `mjwarp` | Metal Pure Sim World-Steps/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cartpole-Swingup` | `16` | `8.70` | `14.23` | `0.61×` | `1.39` | `1.24` | **`1.12×`** | `12,930` |
| `Cartpole-Swingup` | `64` | `9.14` | `14.34` | `0.64×` | `1.42` | `0.78` | **`1.81×`** | `81,886` |
| `Cartpole-Swingup` | `256` | `11.32` | `17.62` | `0.64×` | `1.77` | `0.87` | **`2.05×`** | `295,531` |
| `Cartpole-Swingup` | `1024` | `20.90` | `21.04` | `0.99×` | `3.22` | `2.11` | **`1.53×`** | `486,180` |
| `Cartpole-Swingup` | `4096` | `56.43` | **`25.08`** | **`2.25×`** | `8.56` | **`2.12`** | **`4.04×`** | **`1,933,919`** |
| `Lift-Cube-Yam` | `16` | `28.88` | **`24.68`** | **`1.17×`** | `5.99` | **`2.27`** | **`2.65×`** | `7,060` |
| `Lift-Cube-Yam` | `64` | `55.55` | **`27.65`** | **`2.01×`** | `12.71` | **`2.63`** | **`4.84×`** | `24,351` |
| `Lift-Cube-Yam` | `128` | `93.58` | **`27.69`** | **`3.38×`** | `23.31` | **`2.81`** | **`8.29×`** | `45,511` |
| `Lift-Cube-Yam` | `512` | `324.49` | **`39.57`** | **`8.20×`** | `75.27` | **`4.90`** | **`15.37×`** | **`104,543`** |
| `Unitree-Go1` | `16` | `41.83` | **`37.62`** | **`1.11×`** | `8.73` | **`3.17`** | **`2.76×`** | `5,051` |
| `Unitree-Go1` | `64` | `101.43` | **`41.97`** | **`2.42×`** | `24.87` | **`3.64`** | **`6.84×`** | `17,605` |
| `Unitree-Go1` | `256` | `441.31` | **`47.20`** | **`9.35×`** | `91.77` | **`4.77`** | **`19.23×`** | `53,645` |
| `Unitree-Go1` | `512` | `937.81` | **`56.63`** | **`16.56×`** | `272.89` | **`8.23`** | **`33.16×`** | **`62,219`** |
| `Unitree-G1` | `8` | `31.74` | `71.09` | `0.45×` | `5.46` | `8.38` | `0.65×` | `955` |
| `Unitree-G1` | `16` | `45.39` | `75.23` | `0.60×` | `7.53` | `8.88` | `0.85×` | `1,801` |
| `Unitree-G1` | `64` | `103.30` | **`82.98`** | **`1.25×`** | `17.56` | **`9.74`** | **`1.80×`** | `6,569` |
| `Unitree-G1` | `256` | `345.76` | **`117.00`** | **`2.96×`** | `53.98` | **`14.69`** | **`3.68×`** | **`17,428`** |

> [!NOTE]
> C MuJoCo's native `mujoco.rollout` (8 CPU threads, pure C++ physics loop without PyTorch RL managers/observations/rewards) achieves `0.78–3.07 ms` per substep at the largest batch sizes above, while requiring host↔GPU copies if paired with an MPS policy trainer. Keeping both `ManagerBasedRlEnv` and `RSL-RL` resident on `mps` avoids host roundtrips and delivers up to **`6.66×` faster end-to-end PPO iterations** below.

### 3.4 End-to-End `RSL-RL` PPO Training Iteration A/B (Rollout + GAE + Actor-Critic Backprop)

| Task | `num_envs × steps` | CPU PPO Iter (ms) | CPU Transitions/s | Metal (`mps`) PPO Iter (ms) | Metal Transitions/s | Metal PPO Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Mjlab-Cartpole-Swingup` | `1024 × 8` | `280.9` | `29,169` | `453.5` | `18,066` | `0.62×` |
| `Mjlab-Cartpole-Swingup` | `4096 × 8` | `693.3` | `47,262` | **`460.0`** | **`71,241`** | **`1.51×`** |
| `Mjlab-Lift-Cube-Yam` | `256 × 4` | `1,068.1` | `959` | **`480.0`** | **`2,134`** | **`2.23×`** |
| `Mjlab-Velocity-Flat-Unitree-Go1` | `256 × 4` | `3,913.0` | `262` | **`587.4`** | **`1,743`** | **`6.66×`** |
| `Mjlab-Velocity-Flat-Unitree-G1` | `256 × 4` | `1,308.1` | `783` | **`725.9`** | **`1,411`** | **`1.80×`** |

---

## 4. Remaining Considerations & Future Opportunities

1. **PyTorch MPS Manager Launch Overhead (`env.step()` vs. `4 × sim.step()`)**:
   - On `Unitree-Go1` (`B=64`), 4 physics substeps take `4 × 3.64 ms = 14.6 ms`, while PyTorch MPS tensor ops across `RewardManager`, `ObservationManager`, `CommandManager`, and `Scene.update()` account for the remaining `~27 ms`. Applying `torch.compile` or fusing reward/observation terms can further reduce non-physics RL overhead on MPS.
2. **Spatial Broadphase (SAP / BVH) for `~600`-Geom Procedural `Rough` Terrains**:
   - Procedural `Rough` terrain scenes generate tens of thousands of static candidate geom pairs (`nr ≈ 38,000`), tripping signed `int32` preflight guards before broadphase pruning. Replacing static all-pairs candidate lowering with dynamic spatial broadphase pair generation will unlock `Mjlab-Velocity-Rough-*` at large batch sizes.
3. **Per-World Batched Model Constants for Domain Randomization**:
   - Supporting per-world `[B, ...]` `geom_friction`, `body_ipos`, and `dof_armature` arrays inside `mujoco-mac-metal` kernels will allow heterogeneous `dr.*` startup/reset randomization across parallel environments.
