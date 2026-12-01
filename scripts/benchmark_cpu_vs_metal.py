"""A/B Accuracy and Latency Benchmark: CPU (mjwarp & C MuJoCo) vs Apple Metal in mjlab."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import mujoco
from mujoco import rollout as mj_rollout
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scene import Scene
from mjlab.sim import Simulation
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def _sync(device: str) -> None:
  if device.startswith("mps"):
    torch.mps.synchronize()


def _quat_geodesic_rad(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  q1 = q1 / np.clip(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-12, None)
  q2 = q2 / np.clip(np.linalg.norm(q2, axis=-1, keepdims=True), 1e-12, None)
  dot = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
  return 2.0 * np.arccos(dot)


def _strip_stochastic(cfg: Any) -> None:
  for grp in cfg.observations.values():
    grp.enable_corruption = False
  cfg.events = {}


def _sync_command_terms(env_src: ManagerBasedRlEnv, env_dst: ManagerBasedRlEnv) -> None:
  terms_src = getattr(env_src.command_manager, "_terms", {})
  terms_dst = getattr(env_dst.command_manager, "_terms", {})
  for name, term_s in terms_src.items():
    if name not in terms_dst:
      continue
    term_d = terms_dst[name]
    for attr, val in vars(term_s).items():
      if isinstance(val, torch.Tensor) and hasattr(term_d, attr):
        dst = getattr(term_d, attr)
        if isinstance(dst, torch.Tensor) and dst.shape == val.shape:
          dst.copy_(val.to(device=dst.device))


def _metal_model_diagnostics(sim_mps: Simulation) -> dict[str, Any]:
  m = sim_mps.mj_model
  backend = sim_mps._metal_backend
  assert backend is not None
  msim = backend.metal_sim
  cc = getattr(msim, "_coupled_constraints", None)
  return {
    "nq": int(m.nq),
    "nv": int(m.nv),
    "nu": int(m.nu),
    "nbody": int(m.nbody),
    "ngeom": int(m.ngeom),
    "nsensor": int(m.nsensor),
    "nsensordata": int(m.nsensordata),
    "integrator": mujoco.mjtIntegrator(int(m.opt.integrator)).name,
    "cone": mujoco.mjtCone(int(m.opt.cone)).name,
    "solver": mujoco.mjtSolver(int(m.opt.solver)).name,
    "metal_profile": backend.profile_name,
    "lowered_npairs": int(cc.descriptor.npairs) if cc is not None else 0,
    "lowered_nslots": int(cc.descriptor.ncontacts_max) if cc is not None else 0,
    "lowered_nr": int(cc.descriptor.nr) if cc is not None else 0,
    "jacobian_kind": str(cc.descriptor.jacobian_kind) if cc is not None else "none",
  }


def measure_single_substep_oracle_accuracy(
  task_id: str,
  num_envs: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
  """Compare 1 physics substep of CPU mjwarp and Apple Metal against C float64 MuJoCo."""
  cfg = load_env_cfg(task_id)
  cfg.scene.num_envs = num_envs
  _strip_stochastic(cfg)

  sc_cpu = Scene(cfg.scene, device="cpu")
  sim_cpu = Simulation(num_envs=num_envs, cfg=cfg.sim, spec=sc_cpu.spec, device="cpu")

  sc_mps = Scene(cfg.scene, device="mps")
  sim_mps = Simulation(num_envs=num_envs, cfg=cfg.sim, spec=sc_mps.spec, device="mps")

  diag = _metal_model_diagnostics(sim_mps)
  m = sim_cpu.mj_model
  rng = np.random.default_rng(2026)

  qpos_init = np.tile(sim_cpu.mj_data.qpos, (num_envs, 1)).astype(np.float32)
  qvel_init = (0.05 * rng.standard_normal((num_envs, m.nv))).astype(np.float32)
  ctrl_init = (0.2 * rng.standard_normal((num_envs, m.nu))).astype(np.float32)

  for jid in range(m.njnt):
    jt = int(m.jnt_type[jid])
    adr = int(m.jnt_qposadr[jid])
    if jt == int(mujoco.mjtJoint.mjJNT_FREE):
      qpos_init[:, adr : adr + 2] += (0.02 * rng.standard_normal((num_envs, 2))).astype(
        np.float32
      )
      q = qpos_init[:, adr + 3 : adr + 7]
      qpos_init[:, adr + 3 : adr + 7] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    elif jt == int(mujoco.mjtJoint.mjJNT_BALL):
      q = qpos_init[:, adr : adr + 4]
      qpos_init[:, adr : adr + 4] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    else:
      qpos_init[:, adr] += (0.02 * rng.standard_normal((num_envs,))).astype(np.float32)

  # 1. C MuJoCo 3.10.0 float64 reference per env.
  ref_qpos = np.zeros((num_envs, m.nq), dtype=np.float64)
  ref_qvel = np.zeros((num_envs, m.nv), dtype=np.float64)
  ref_qacc = np.zeros((num_envs, m.nv), dtype=np.float64)
  ref_sens = np.zeros((num_envs, m.nsensordata), dtype=np.float64)
  ref_xpos = np.zeros((num_envs, m.nbody, 3), dtype=np.float64)
  for i in range(num_envs):
    d = mujoco.MjData(m)
    d.qpos[:] = qpos_init[i].astype(np.float64)
    d.qvel[:] = qvel_init[i].astype(np.float64)
    if m.nu > 0:
      d.ctrl[:] = ctrl_init[i].astype(np.float64)
    mujoco.mj_step(m, d)
    ref_qpos[i] = d.qpos
    ref_qvel[i] = d.qvel
    ref_qacc[i] = d.qacc
    if m.nsensordata > 0:
      ref_sens[i] = d.sensordata
    mujoco.mj_forward(m, d)
    ref_xpos[i] = d.xpos

  # 2. CPU mjwarp step + forward.
  sim_cpu.data.qpos[:] = torch.from_numpy(qpos_init)
  sim_cpu.data.qvel[:] = torch.from_numpy(qvel_init)
  if m.nu > 0:
    sim_cpu.data.ctrl[:] = torch.from_numpy(ctrl_init)
  sim_cpu.step()
  cpu_sens = (
    sim_cpu.data.sensordata.detach().cpu().numpy().copy()
    if m.nsensordata > 0
    else np.zeros((num_envs, 0))
  )
  cpu_qpos = sim_cpu.data.qpos.detach().cpu().numpy().copy()
  cpu_qvel = sim_cpu.data.qvel.detach().cpu().numpy().copy()
  cpu_qacc = sim_cpu.data.qacc.detach().cpu().numpy().copy()
  sim_cpu.forward()
  cpu_xpos = sim_cpu.data.xpos.detach().cpu().numpy().copy()

  # 3. Apple Metal step + forward.
  sim_mps.data.qpos[:] = torch.from_numpy(qpos_init).to("mps")
  sim_mps.data.qvel[:] = torch.from_numpy(qvel_init).to("mps")
  if m.nu > 0:
    sim_mps.data.ctrl[:] = torch.from_numpy(ctrl_init).to("mps")
  sim_mps.step()
  mps_sens = (
    sim_mps.data.sensordata.detach().cpu().numpy().copy()
    if m.nsensordata > 0
    else np.zeros((num_envs, 0))
  )
  mps_qpos = sim_mps.data.qpos.detach().cpu().numpy().copy()
  mps_qvel = sim_mps.data.qvel.detach().cpu().numpy().copy()
  mps_qacc = sim_mps.data.qacc.detach().cpu().numpy().copy()
  sim_mps.forward()
  mps_xpos = sim_mps.data.xpos.detach().cpu().numpy().copy()

  def _err(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if a.size == 0:
      return {"max": 0.0, "mae": 0.0}
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"max": float(np.max(diff)), "mae": float(np.mean(diff))}

  return diag, {
    "metal_vs_c_mujoco_f64": {
      "qpos": _err(mps_qpos, ref_qpos),
      "qvel": _err(mps_qvel, ref_qvel),
      "qacc": _err(mps_qacc, ref_qacc),
      "xpos_m": _err(mps_xpos, ref_xpos),
      "sensordata": _err(mps_sens, ref_sens),
    },
    "cpu_mjwarp_vs_c_mujoco_f64": {
      "qpos": _err(cpu_qpos, ref_qpos),
      "qvel": _err(cpu_qvel, ref_qvel),
      "qacc": _err(cpu_qacc, ref_qacc),
      "xpos_m": _err(cpu_xpos, ref_xpos),
      "sensordata": _err(cpu_sens, ref_sens),
    },
    "metal_vs_cpu_mjwarp": {
      "qpos": _err(mps_qpos, cpu_qpos),
      "qvel": _err(mps_qvel, cpu_qvel),
      "qacc": _err(mps_qacc, cpu_qacc),
      "xpos_m": _err(mps_xpos, cpu_xpos),
      "sensordata": _err(mps_sens, cpu_sens),
    },
  }


def measure_multistep_env_accuracy(
  task_id: str,
  num_envs: int = 8,
  env_steps: int = 25,
) -> dict[str, Any]:
  """Compare closed-loop ManagerBasedRlEnv trajectories over env_steps."""
  cfg_cpu = load_env_cfg(task_id)
  cfg_cpu.scene.num_envs = num_envs
  cfg_cpu.seed = 42
  cfg_cpu.auto_reset = False
  _strip_stochastic(cfg_cpu)

  cfg_mps = load_env_cfg(task_id)
  cfg_mps.scene.num_envs = num_envs
  cfg_mps.seed = 42
  cfg_mps.auto_reset = False
  _strip_stochastic(cfg_mps)

  env_cpu = ManagerBasedRlEnv(cfg=cfg_cpu, device="cpu")
  env_mps = ManagerBasedRlEnv(cfg=cfg_mps, device="mps")

  try:
    env_cpu.reset(seed=42)
    env_mps.reset(seed=42)

    m = env_cpu.sim.mj_model
    gen = torch.Generator(device="cpu").manual_seed(99)
    qvel_pert = 0.05 * torch.randn((num_envs, m.nv), generator=gen)
    env_cpu.sim.data.qvel[:] = env_cpu.sim.data.qvel + qvel_pert
    env_mps.sim.data.qpos[:] = env_cpu.sim.data.qpos.to("mps")
    env_mps.sim.data.qvel[:] = env_cpu.sim.data.qvel.to("mps")
    if m.nmocap > 0:
      env_mps.sim.data.mocap_pos[:] = torch.as_tensor(
        env_cpu.sim._wp_data.mocap_pos.numpy(), dtype=torch.float32, device="mps"
      )
      env_mps.sim.data.mocap_quat[:] = torch.as_tensor(
        env_cpu.sim._wp_data.mocap_quat.numpy(), dtype=torch.float32, device="mps"
      )
    _sync_command_terms(env_cpu, env_mps)
    env_cpu.sim.forward()
    env_mps.sim.forward()
    env_cpu.sim.sense()
    env_mps.sim.sense()

    act_dim = env_cpu.single_action_space.shape[0]
    step_metrics: list[dict[str, float]] = []
    term_matches = 0
    total_env_checks = 0

    has_free_root = bool(
      m.njnt > 0 and int(m.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    )

    for s in range(env_steps):
      t_phase = 0.25 * (s + 1)
      idx = torch.arange(act_dim, dtype=torch.float32)
      env_phase = 0.15 * torch.arange(num_envs, dtype=torch.float32)[:, None]
      act_cpu = 0.25 * torch.sin(t_phase + 0.37 * idx[None, :] + env_phase)
      act_mps = act_cpu.to("mps")

      obs_cpu, rew_cpu, term_cpu, trunc_cpu, _ = env_cpu.step(act_cpu)
      obs_mps, rew_mps, term_mps, trunc_mps, _ = env_mps.step(act_mps)
      _sync("mps")

      qpos_c = env_cpu.sim.data.qpos.detach().cpu().numpy()
      qpos_m = env_mps.sim.data.qpos.detach().cpu().numpy()
      qvel_c = env_cpu.sim.data.qvel.detach().cpu().numpy()
      qvel_m = env_mps.sim.data.qvel.detach().cpu().numpy()
      xpos_c = env_cpu.sim.data.xpos.detach().cpu().numpy()
      xpos_m = env_mps.sim.data.xpos.detach().cpu().numpy()
      obs_c = obs_cpu["actor"].detach().cpu().numpy()
      obs_m = obs_mps["actor"].detach().cpu().numpy()
      rew_c = rew_cpu.detach().cpu().numpy()
      rew_m = rew_mps.detach().cpu().numpy()

      root_ang_rad = 0.0
      if has_free_root:
        root_ang_rad = float(np.max(_quat_geodesic_rad(qpos_c[:, 3:7], qpos_m[:, 3:7])))

      done_c = (term_cpu | trunc_cpu).cpu().numpy()
      done_m = (term_mps | trunc_mps).cpu().numpy()
      term_matches += int(np.sum(done_c == done_m))
      total_env_checks += num_envs

      step_metrics.append(
        {
          "step": s + 1,
          "physics_substeps": (s + 1) * cfg_cpu.decimation,
          "qpos_max": float(np.max(np.abs(qpos_c - qpos_m))),
          "qpos_mae": float(np.mean(np.abs(qpos_c - qpos_m))),
          "root_quat_rad_max": root_ang_rad,
          "qvel_max": float(np.max(np.abs(qvel_c - qvel_m))),
          "qvel_mae": float(np.mean(np.abs(qvel_c - qvel_m))),
          "xpos_m_max": float(np.max(np.abs(xpos_c - xpos_m))),
          "actor_obs_max": float(np.max(np.abs(obs_c - obs_m))),
          "actor_obs_mae": float(np.mean(np.abs(obs_c - obs_m))),
          "reward_max": float(np.max(np.abs(rew_c - rew_m))),
          "reward_mae": float(np.mean(np.abs(rew_c - rew_m))),
        }
      )

      if np.any(done_c | done_m):
        done_ids = np.where(done_c | done_m)[0]
        t_cpu_ids = torch.as_tensor(done_ids, dtype=torch.long, device="cpu")
        t_mps_ids = torch.as_tensor(done_ids, dtype=torch.long, device="mps")
        env_cpu.reset(env_ids=t_cpu_ids)
        env_mps.reset(env_ids=t_mps_ids)
        env_mps.sim.data.qpos[t_mps_ids] = env_cpu.sim.data.qpos[t_cpu_ids].to("mps")
        env_mps.sim.data.qvel[t_mps_ids] = env_cpu.sim.data.qvel[t_cpu_ids].to("mps")
        _sync_command_terms(env_cpu, env_mps)
        env_cpu.sim.forward()
        env_mps.sim.forward()
        env_cpu.sim.sense()
        env_mps.sim.sense()

    s1 = step_metrics[0]
    s5 = step_metrics[min(4, len(step_metrics) - 1)]
    s_end = step_metrics[-1]
    return {
      "num_envs": num_envs,
      "env_steps": env_steps,
      "decimation": cfg_cpu.decimation,
      "total_physics_substeps": env_steps * cfg_cpu.decimation,
      "step_1": s1,
      "step_5": s5,
      "final_step": s_end,
      "trajectory_mean_actor_obs_mae": float(
        np.mean([m["actor_obs_mae"] for m in step_metrics])
      ),
      "trajectory_mean_reward_mae": float(
        np.mean([m["reward_mae"] for m in step_metrics])
      ),
      "termination_agreement_rate": float(term_matches / max(total_env_checks, 1)),
    }
  finally:
    env_cpu.close()
    env_mps.close()


def measure_latency_point(
  task_id: str,
  device: str,
  num_envs: int,
  warmup_steps: int = 2,
  timed_env_steps: int = 8,
  timed_sim_substeps: int = 16,
) -> dict[str, Any]:
  """Measure cold init, pure sim.step() latency, and full ManagerBasedRlEnv.step() latency."""
  gc.collect()
  if device.startswith("mps"):
    torch.mps.empty_cache()

  cfg = load_env_cfg(task_id)
  cfg.scene.num_envs = num_envs
  cfg.seed = 42

  try:
    t0 = time.perf_counter()
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env.reset(seed=42)
    _sync(device)
    init_s = time.perf_counter() - t0
  except Exception as e:
    return {
      "status": "unsupported_or_overflow",
      "error_type": type(e).__name__,
      "error": str(e),
    }

  try:
    act_dim = env.single_action_space.shape[0]
    actions = 0.1 * torch.randn((num_envs, act_dim), dtype=torch.float32, device=device)

    for _ in range(warmup_steps):
      env.step(actions)
    _sync(device)

    t_env_0 = time.perf_counter()
    for _ in range(timed_env_steps):
      env.step(actions)
    _sync(device)
    env_elapsed = time.perf_counter() - t_env_0

    env_step_ms = 1000.0 * env_elapsed / timed_env_steps
    env_steps_per_s = (num_envs * timed_env_steps) / env_elapsed
    effective_phys_steps_per_s = (
      num_envs * timed_env_steps * cfg.decimation
    ) / env_elapsed

    env.reset(seed=42)
    for _ in range(warmup_steps):
      env.sim.step()
    _sync(device)

    t_sim_0 = time.perf_counter()
    for _ in range(timed_sim_substeps):
      env.sim.step()
    _sync(device)
    sim_elapsed = time.perf_counter() - t_sim_0

    sim_substep_ms = 1000.0 * sim_elapsed / timed_sim_substeps
    sim_world_steps_per_s = (num_envs * timed_sim_substeps) / sim_elapsed

    c_rollout_substep_ms = None
    c_rollout_world_steps_per_s = None
    if device == "cpu":
      m = env.sim.mj_model
      d_list = [mujoco.MjData(m) for _ in range(min(8, num_envs))]
      state_sz = mujoco.mj_stateSize(m, int(mujoco.mjtState.mjSTATE_FULLPHYSICS))
      init_state = np.zeros((num_envs, state_sz), dtype=np.float64)
      d0 = mujoco.MjData(m)
      s0 = np.zeros(state_sz, dtype=np.float64)
      mujoco.mj_getState(m, d0, s0, int(mujoco.mjtState.mjSTATE_FULLPHYSICS))
      init_state[:] = s0
      ctrl_seq = np.zeros((num_envs, timed_sim_substeps, m.nu), dtype=np.float64)
      mj_rollout.rollout(m, d_list, init_state, ctrl_seq[:, :1])
      t_c0 = time.perf_counter()
      mj_rollout.rollout(m, d_list, init_state, ctrl_seq)
      c_elapsed = time.perf_counter() - t_c0
      c_rollout_substep_ms = 1000.0 * c_elapsed / timed_sim_substeps
      c_rollout_world_steps_per_s = (num_envs * timed_sim_substeps) / c_elapsed

    return {
      "status": "ok",
      "num_envs": num_envs,
      "decimation": cfg.decimation,
      "init_and_compile_s": round(init_s, 4),
      "env_step_ms": round(env_step_ms, 3),
      "env_steps_per_s": round(env_steps_per_s, 1),
      "effective_physics_world_steps_per_s": round(effective_phys_steps_per_s, 1),
      "pure_sim_substep_ms": round(sim_substep_ms, 3),
      "pure_sim_world_steps_per_s": round(sim_world_steps_per_s, 1),
      "c_mujoco_8thread_rollout_substep_ms": (
        round(c_rollout_substep_ms, 3) if c_rollout_substep_ms is not None else None
      ),
      "c_mujoco_8thread_rollout_world_steps_per_s": (
        round(c_rollout_world_steps_per_s, 1)
        if c_rollout_world_steps_per_s is not None
        else None
      ),
    }
  finally:
    env.close()
    gc.collect()
    if device.startswith("mps"):
      torch.mps.empty_cache()


def measure_ppo_training_ab(
  task_id: str,
  num_envs: int,
  num_steps_per_env: int = 16,
  timed_iterations: int = 3,
) -> dict[str, Any]:
  """Measure end-to-end RSL-RL PPO training iteration latency (CPU vs Apple Metal MPS)."""
  out: dict[str, Any] = {
    "task_id": task_id,
    "num_envs": num_envs,
    "num_steps_per_env": num_steps_per_env,
  }
  for dev in ("cpu", "mps"):
    gc.collect()
    if dev == "mps":
      torch.mps.empty_cache()
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = 42
    rl_cfg = load_rl_cfg(task_id)
    rl_cfg.num_steps_per_env = num_steps_per_env
    rl_cfg.logger = "tensorboard"

    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
      runner = runner_cls(vec_env, asdict(rl_cfg), tmpdir, dev)
      # 1 warmup PPO iteration (rollout + GAE + minibatch SGD).
      runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
      _sync(dev)

      t0 = time.perf_counter()
      runner.learn(num_learning_iterations=timed_iterations, init_at_random_ep_len=False)
      _sync(dev)
      elapsed = time.perf_counter() - t0
      if getattr(runner, "writer", None) is not None and hasattr(runner.writer, "close"):
        runner.writer.close()

    vec_env.close()
    iter_s = elapsed / timed_iterations
    transitions_per_s = (num_envs * num_steps_per_env * timed_iterations) / elapsed
    out[dev] = {
      "ppo_iter_ms": round(1000.0 * iter_s, 2),
      "transitions_per_s": round(transitions_per_s, 1),
      "physics_world_steps_per_s": round(transitions_per_s * env_cfg.decimation, 1),
    }

  out["metal_speedup_vs_cpu"] = round(
    out["cpu"]["ppo_iter_ms"] / out["mps"]["ppo_iter_ms"], 3
  )
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("results/ab_cpu_vs_metal_report.json"),
  )
  parser.add_argument(
    "--only-ppo",
    action="store_true",
    help="Only run Part 3 (PPO training A/B) and merge into --output if present.",
  )
  args = parser.parse_args()

  chip = subprocess.check_output(
    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
  ).strip()
  mem_bytes = int(
    subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
  )

  # (task_id, accuracy_env_steps, batch_sweep, is_heavy_nr)
  task_specs: list[tuple[str, int, list[int], bool]] = [
    ("Mjlab-Cartpole-Swingup", 25, [16, 64, 256, 1024, 4096], False),
    ("Mjlab-Lift-Cube-Yam", 25, [16, 64, 128, 512], False),
    ("Mjlab-Velocity-Flat-Unitree-Go1", 20, [16, 64, 256, 512], False),
    ("Mjlab-Velocity-Flat-Unitree-G1", 15, [8, 16, 64, 256], False),
  ]

  report: dict[str, Any] = {
    "hardware": {
      "chip": chip,
      "memory_gb": round(mem_bytes / (1024**3), 1),
      "os": platform.platform(),
      "python": platform.python_version(),
      "mujoco": mujoco.__version__,
      "torch": torch.__version__,
      "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    },
    "model_diagnostics": {},
    "accuracy": {},
    "latency": {},
    "ppo_training_ab": [],
  }

  if args.only_ppo and args.output.exists():
    report = json.loads(args.output.read_text())
    report["ppo_training_ab"] = []

  def _save_report() -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))

  if not args.only_ppo:
    print("=== PART 1: A/B NUMERICAL ACCURACY (CPU vs APPLE METAL) ===", flush=True)
    for task_id, acc_steps, _, _ in task_specs:
      print(f"\n[Accuracy] {task_id} ({acc_steps} env steps) ...", flush=True)
      diag, substep_acc = measure_single_substep_oracle_accuracy(task_id, num_envs=8)
      rollout_acc = measure_multistep_env_accuracy(
        task_id, num_envs=8, env_steps=acc_steps
      )
      report["model_diagnostics"][task_id] = diag
      report["accuracy"][task_id] = {
        "single_substep_vs_oracle": substep_acc,
        "multistep_env_rollout": rollout_acc,
      }
      _save_report()
      print(
        f"  Model: nv={diag['nv']} nu={diag['nu']} npairs={diag['lowered_npairs']} "
        f"nr={diag['lowered_nr']} profile={diag['metal_profile']}",
        flush=True,
      )
      print(
        f"  1-substep qpos max err: Metal vs C-f64 = "
        f"{substep_acc['metal_vs_c_mujoco_f64']['qpos']['max']:.3e}, "
        f"mjwarp vs C-f64 = {substep_acc['cpu_mjwarp_vs_c_mujoco_f64']['qpos']['max']:.3e}",
        flush=True,
      )
      print(
        f"  {acc_steps}-env-step ({rollout_acc['total_physics_substeps']} substeps) "
        f"obs MAE = {rollout_acc['trajectory_mean_actor_obs_mae']:.3e}, "
        f"reward MAE = {rollout_acc['trajectory_mean_reward_mae']:.3e}, "
        f"term agree = {rollout_acc['termination_agreement_rate']*100:.1f}%",
        flush=True,
      )

    print("\n=== PART 2: A/B LATENCY & THROUGHPUT (CPU vs APPLE METAL) ===", flush=True)
    for task_id, _, batches, _ in task_specs:
      report["latency"][task_id] = []
      for b in batches:
        warmup = 4
        timed_env = 12 if b <= 128 else 6
        timed_sim = 24 if b <= 256 else 12
        print(f"\n[Latency] {task_id} | num_envs={b} ...", flush=True)
        cpu_res = measure_latency_point(
          task_id,
          "cpu",
          num_envs=b,
          warmup_steps=warmup,
          timed_env_steps=timed_env,
          timed_sim_substeps=timed_sim,
        )
        mps_res = measure_latency_point(
          task_id,
          "mps",
          num_envs=b,
          warmup_steps=warmup,
          timed_env_steps=timed_env,
          timed_sim_substeps=timed_sim,
        )
        speedup_env = None
        speedup_sim = None
        speedup_vs_c_rollout = None
        if cpu_res["status"] == "ok" and mps_res["status"] == "ok":
          speedup_env = round(cpu_res["env_step_ms"] / mps_res["env_step_ms"], 3)
          speedup_sim = round(
            cpu_res["pure_sim_substep_ms"] / mps_res["pure_sim_substep_ms"], 3
          )
          if cpu_res.get("c_mujoco_8thread_rollout_substep_ms"):
            speedup_vs_c_rollout = round(
              cpu_res["c_mujoco_8thread_rollout_substep_ms"]
              / mps_res["pure_sim_substep_ms"],
              3,
            )
          print(
            f"  Env step: CPU={cpu_res['env_step_ms']:.2f} ms vs "
            f"Metal={mps_res['env_step_ms']:.2f} ms ({speedup_env:.2f}x) | "
            f"Pure sim substep: CPU(mjwarp)={cpu_res['pure_sim_substep_ms']:.2f} ms, "
            f"CPU(C-8T)={cpu_res['c_mujoco_8thread_rollout_substep_ms']:.2f} ms vs "
            f"Metal={mps_res['pure_sim_substep_ms']:.2f} ms "
            f"({speedup_sim:.2f}x vs mjwarp, {speedup_vs_c_rollout:.2f}x vs C-8T)",
            flush=True,
          )
        else:
          print(f"  CPU={cpu_res['status']} | Metal={mps_res}", flush=True)

        report["latency"][task_id].append(
          {
            "num_envs": b,
            "cpu": cpu_res,
            "metal": mps_res,
            "metal_speedup_env_step_vs_cpu_mjwarp": speedup_env,
            "metal_speedup_sim_substep_vs_cpu_mjwarp": speedup_sim,
            "metal_speedup_sim_substep_vs_c_rollout_8t": speedup_vs_c_rollout,
          }
        )
        _save_report()

  print("\n=== PART 3: END-TO-END RSL-RL PPO TRAINING A/B ===", flush=True)
  for ppo_task, ppo_envs, ppo_steps, ppo_iters in [
    ("Mjlab-Cartpole-Swingup", 1024, 8, 3),
    ("Mjlab-Cartpole-Swingup", 4096, 8, 3),
    ("Mjlab-Lift-Cube-Yam", 256, 4, 2),
    ("Mjlab-Velocity-Flat-Unitree-Go1", 256, 4, 2),
    ("Mjlab-Velocity-Flat-Unitree-G1", 256, 4, 2),
  ]:
    print(f"\n[PPO A/B] {ppo_task} | num_envs={ppo_envs} ...", flush=True)
    ppo_res = measure_ppo_training_ab(
      ppo_task,
      num_envs=ppo_envs,
      num_steps_per_env=ppo_steps,
      timed_iterations=ppo_iters,
    )
    report["ppo_training_ab"].append(ppo_res)
    _save_report()
    print(
      f"  PPO iter: CPU={ppo_res['cpu']['ppo_iter_ms']:.1f} ms "
      f"({ppo_res['cpu']['transitions_per_s']:.0f} env-steps/s) vs "
      f"Metal={ppo_res['mps']['ppo_iter_ms']:.1f} ms "
      f"({ppo_res['mps']['transitions_per_s']:.0f} env-steps/s) -> "
      f"{ppo_res['metal_speedup_vs_cpu']:.2f}x speedup on Metal",
      flush=True,
    )

  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2))
  print(f"\nSaved full A/B benchmark report to {args.output}", flush=True)


if __name__ == "__main__":
  main()
