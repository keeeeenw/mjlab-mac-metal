"""Integration tests comparing mjlab CPU (mjwarp) vs Apple Metal (mujoco_metal)."""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.terrains import TerrainEntityCfg

pytestmark = pytest.mark.skipif(
  not torch.backends.mps.is_available(),
  reason="Apple Silicon MPS required for Metal backend tests",
)


@pytest.fixture(autouse=True)
def _strict_mps_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")


def _strip_stochastic_terms(cfg) -> None:
  for grp in cfg.observations.values():
    grp.enable_corruption = False
  cfg.events = {}


@pytest.mark.parametrize(
  "task_id",
  [
    "Mjlab-Cartpole-Swingup",
    "Mjlab-Lift-Cube-Yam",
    "Mjlab-Velocity-Flat-Unitree-Go1",
    "Mjlab-Velocity-Flat-Unitree-G1",
  ],
)
def test_env_cpu_vs_metal_parity(task_id: str) -> None:
  num_envs = 4
  cfg_cpu = load_env_cfg(task_id)
  cfg_cpu.scene.num_envs = num_envs
  cfg_cpu.seed = 123
  _strip_stochastic_terms(cfg_cpu)

  cfg_mps = load_env_cfg(task_id)
  cfg_mps.scene.num_envs = num_envs
  cfg_mps.seed = 123
  _strip_stochastic_terms(cfg_mps)

  env_cpu = ManagerBasedRlEnv(cfg=cfg_cpu, device="cpu")
  env_mps = ManagerBasedRlEnv(cfg=cfg_mps, device="mps")

  try:
    obs_cpu, _ = env_cpu.reset(seed=123)
    obs_mps, _ = env_mps.reset(seed=123)

    # Sync any randomized command buffers (e.g. twist / lift_height) from CPU to MPS
    # so both environments track identical commands.
    for name, term_cpu in env_cpu.command_manager._terms.items():
      term_mps = env_mps.command_manager._terms[name]
      for attr, val in vars(term_cpu).items():
        if isinstance(val, torch.Tensor) and hasattr(term_mps, attr):
          dst = getattr(term_mps, attr)
          if isinstance(dst, torch.Tensor) and dst.shape == val.shape:
            dst.copy_(val.to(device="mps"))

    # Copy exact initial qpos/qvel from CPU to MPS and refresh forward.
    env_mps.sim.data.qpos[:] = env_cpu.sim.data.qpos.to("mps")
    env_mps.sim.data.qvel[:] = env_cpu.sim.data.qvel.to("mps")
    if env_cpu.sim.mj_model.nmocap > 0:
      env_mps.sim.data.mocap_pos[:] = torch.as_tensor(
        env_cpu.sim._wp_data.mocap_pos.numpy(), dtype=torch.float32, device="mps"
      )
      env_mps.sim.data.mocap_quat[:] = torch.as_tensor(
        env_cpu.sim._wp_data.mocap_quat.numpy(), dtype=torch.float32, device="mps"
      )
    env_cpu.sim.forward()
    env_mps.sim.forward()

    act_dim = env_cpu.single_action_space.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(777)

    for step_idx in range(10):
      act_cpu = 0.25 * torch.randn((num_envs, act_dim), generator=gen)
      act_mps = act_cpu.to("mps")
      obs_cpu, rew_cpu, term_cpu_t, _, _ = env_cpu.step(act_cpu)
      obs_mps, rew_mps, term_mps_t, _, _ = env_mps.step(act_mps)

      assert obs_mps["actor"].device.type == "mps"
      assert torch.isfinite(obs_mps["actor"]).all()
      assert torch.isfinite(rew_mps).all()
      assert torch.equal(term_cpu_t, term_mps_t.cpu()), f"Termination mismatch at {step_idx}"

    qpos_err = (env_cpu.sim.data.qpos - env_mps.sim.data.qpos.cpu()).abs().max().item()
    rew_err = (rew_cpu - rew_mps.cpu()).abs().max().item()
    assert qpos_err < 5e-2, f"{task_id} qpos drift too large: {qpos_err}"
    assert rew_err < 5e-2, f"{task_id} reward drift too large: {rew_err}"
  finally:
    env_cpu.close()
    env_mps.close()


def test_raycast_sensor_cpu_vs_metal() -> None:
  cfg_go1 = load_env_cfg("Mjlab-Velocity-Flat-Unitree-Go1")
  ray_cfg = RayCastSensorCfg(
    name="trunk_rays",
    frame=ObjRef(type="body", name="trunk", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(0.6, 0.4), resolution=0.2),
    max_distance=3.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  scene_cfg = SceneCfg(
    num_envs=4,
    env_spacing=2.0,
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities=cfg_go1.scene.entities,
    sensors=(ray_cfg,),
  )

  sc_cpu = Scene(scene_cfg, device="cpu")
  sim_cpu = Simulation(num_envs=4, cfg=SimulationCfg(), spec=sc_cpu.spec, device="cpu")
  sc_cpu.initialize(sim_cpu.mj_model, sim_cpu.model, sim_cpu.data)
  assert sc_cpu.sensor_context is not None
  sim_cpu.set_sensor_context(sc_cpu.sensor_context)
  sim_cpu.forward()
  sim_cpu.sense()

  sc_mps = Scene(scene_cfg, device="mps")
  sim_mps = Simulation(num_envs=4, cfg=SimulationCfg(), spec=sc_mps.spec, device="mps")
  sc_mps.initialize(sim_mps.mj_model, sim_mps.model, sim_mps.data)
  assert sc_mps.sensor_context is not None
  sim_mps.set_sensor_context(sc_mps.sensor_context)
  sim_mps.forward()
  sim_mps.sense()

  d_cpu = sc_cpu["trunk_rays"].data.distances
  d_mps = sc_mps["trunk_rays"].data.distances.cpu()
  n_cpu = sc_cpu["trunk_rays"].data.normals_w
  n_mps = sc_mps["trunk_rays"].data.normals_w.cpu()

  assert torch.allclose(d_cpu, d_mps, atol=1e-5)
  assert torch.allclose(n_cpu, n_mps, atol=1e-5)


def test_inference_mode_stepping_on_metal() -> None:
  cfg = load_env_cfg("Mjlab-Cartpole-Swingup")
  cfg.scene.num_envs = 4
  with torch.inference_mode():
    env = ManagerBasedRlEnv(cfg=cfg, device="mps")
    try:
      obs, _ = env.reset(seed=7)
      assert obs["actor"].device.type == "mps"
      actions = torch.zeros((4, 1), dtype=torch.float32, device="mps")
      obs_next, rew, _, _, _ = env.step(actions)
      assert torch.isfinite(obs_next["actor"]).all()
      assert torch.isfinite(rew).all()
    finally:
      env.close()
