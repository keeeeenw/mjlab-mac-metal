"""Apple Silicon Metal simulation backend for mjlab powered by mujoco_metal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

if TYPE_CHECKING:
  from mjlab.sensor.raycast_sensor import RayCastSensor
  from mjlab.sim.sim import SimulationCfg


def _quat_to_mat(quat: torch.Tensor) -> torch.Tensor:
  """Convert unit quaternions (..., 4) in (w, x, y, z) order to (..., 3, 3)."""
  w, x, y, z = quat.unbind(dim=-1)
  xx, yy, zz = x * x, y * y, z * z
  xy, xz, yz = x * y, x * z, y * z
  wx, wy, wz = w * x, w * y, w * z
  r00 = 1.0 - 2.0 * (yy + zz)
  r01 = 2.0 * (xy - wz)
  r02 = 2.0 * (xz + wy)
  r10 = 2.0 * (xy + wz)
  r11 = 1.0 - 2.0 * (xx + zz)
  r12 = 2.0 * (yz - wx)
  r20 = 2.0 * (xz - wy)
  r21 = 2.0 * (yz + wx)
  r22 = 1.0 - 2.0 * (xx + yy)
  return torch.stack(
    [
      torch.stack([r00, r01, r02], dim=-1),
      torch.stack([r10, r11, r12], dim=-1),
      torch.stack([r20, r21, r22], dim=-1),
    ],
    dim=-2,
  )


def select_metal_profile(mj_model: mujoco.MjModel) -> str:
  """Select the matching mujoco_metal stepping profile for a compiled MjModel."""
  integrator = int(mj_model.opt.integrator)
  if integrator == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
    return "integrated_implicitfast_v1"
  if integrator == int(mujoco.mjtIntegrator.mjINT_IMPLICIT):
    return "integrated_implicit_v1"
  if integrator == int(mujoco.mjtIntegrator.mjINT_RK4):
    return "integrated_rk4_v1"
  if integrator == int(mujoco.mjtIntegrator.mjINT_EULER):
    return "integrated_scalable_v1"
  raise ValueError(f"Unsupported MuJoCo integrator enum {integrator} for Metal.")


class MetalTensorProxy:
  """Thin MPS tensor wrapper matching TorchArray with zero-sync dirty tracking."""

  def __init__(
    self,
    tensor: torch.Tensor,
    on_write: Callable[[], None] | None = None,
  ) -> None:
    self._tensor = tensor
    self._on_write = on_write

  @property
  def tensor(self) -> torch.Tensor:
    return self._tensor

  def __repr__(self) -> str:
    return repr(self._tensor)

  def __getitem__(self, idx: Any) -> Any:
    return self._tensor[idx]

  def __setitem__(self, idx: Any, value: Any) -> None:
    with torch.inference_mode(False), torch.no_grad():
      if isinstance(value, torch.Tensor) and value.is_inference():
        value = value.clone()
      if isinstance(idx, torch.Tensor) and idx.is_inference():
        idx = idx.clone()
      self._tensor[idx] = value
    if self._on_write is not None:
      self._on_write()

  def __getattr__(self, name: str) -> Any:
    attr = getattr(self._tensor, name)
    if name in ("copy_", "fill_", "zero_", "add_", "sub_", "mul_", "div_", "clamp_"):
      on_write = self._on_write

      def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with torch.inference_mode(False), torch.no_grad():
          clean_args = tuple(
            a.clone() if isinstance(a, torch.Tensor) and a.is_inference() else a
            for a in args
          )
          out = attr(*clean_args, **kwargs)
        if on_write is not None:
          on_write()
        return out

      return _wrapped
    return attr

  @classmethod
  def __torch_function__(
    cls,
    func: Any,
    types: Tuple[type, ...],
    args: Tuple[Any, ...] = (),
    kwargs: Optional[Dict[str, Any]] = None,
  ) -> Any:
    if kwargs is None:
      kwargs = {}
    if not any(issubclass(t, cls) for t in types):
      return NotImplemented

    def _unwrap(x: Any) -> Any:
      return x._tensor if isinstance(x, cls) else x

    unwrapped_args = tuple(_unwrap(arg) for arg in args)
    unwrapped_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
    return func(*unwrapped_args, **unwrapped_kwargs)

  def __add__(self, other: Any) -> Any:
    return self._tensor + other

  def __radd__(self, other: Any) -> Any:
    return other + self._tensor

  def __sub__(self, other: Any) -> Any:
    return self._tensor - other

  def __rsub__(self, other: Any) -> Any:
    return other - self._tensor

  def __mul__(self, other: Any) -> Any:
    return self._tensor * other

  def __rmul__(self, other: Any) -> Any:
    return other * self._tensor

  def __truediv__(self, other: Any) -> Any:
    return self._tensor / other

  def __rtruediv__(self, other: Any) -> Any:
    return other / self._tensor

  def __pow__(self, other: Any) -> Any:
    return self._tensor**other

  def __rpow__(self, other: Any) -> Any:
    return other**self._tensor

  def __neg__(self) -> Any:
    return -self._tensor

  def __pos__(self) -> Any:
    return +self._tensor

  def __abs__(self) -> Any:
    return abs(self._tensor)

  def __eq__(self, other: Any) -> Any:
    return self._tensor == other

  def __ne__(self, other: Any) -> Any:
    return self._tensor != other

  def __lt__(self, other: Any) -> Any:
    return self._tensor < other

  def __le__(self, other: Any) -> Any:
    return self._tensor <= other

  def __gt__(self, other: Any) -> Any:
    return self._tensor > other

  def __ge__(self, other: Any) -> Any:
    return self._tensor >= other


class MetalModelBridge:
  """Exposes MjModel fields on MPS with mjwarp-compatible per-world batching."""

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    num_envs: int,
    device: str,
  ) -> None:
    object.__setattr__(self, "_mj_model", mj_model)
    object.__setattr__(self, "_num_envs", num_envs)
    object.__setattr__(self, "_device", device)
    object.__setattr__(self, "_tensors", {})
    object.__setattr__(self, "_batched_fields", set())

    # Use CPU mjwarp.put_model once at init so field shapes and _is_batched
    # flags match WarpBridge 1-to-1 across all MuJoCo model arrays.
    with wp.ScopedDevice(wp.get_device("cpu")):
      wp_model = mjwarp.put_model(mj_model)

    tensors: dict[str, Any] = {}
    batched_fields: set[str] = set()
    for fname in wp_model.__dataclass_fields__:
      val = getattr(wp_model, fname)
      if isinstance(val, wp.array):
        try:
          if val.size == 0:
            t_cpu = torch.zeros(val.shape, dtype=wp.dtype_to_torch(val.dtype))
          else:
            t_cpu = wp.to_torch(val).clone()
        except Exception:
          np_arr = val.numpy()
          dtype = torch.float32 if np_arr.dtype.kind == "f" else torch.int32
          t_cpu = torch.as_tensor(np_arr, dtype=dtype).clone()
        t_mps = t_cpu.to(device=device)
        is_batched = bool(
          len(t_mps.shape) > 0
          and t_mps.shape[0] == 1
          and getattr(val, "_is_batched", False)
        )
        if is_batched:
          batched_fields.add(fname)
          if num_envs > 1:
            t_mps = t_mps.expand((num_envs,) + t_mps.shape[1:])
        tensors[fname] = t_mps
      else:
        tensors[fname] = val

    object.__setattr__(self, "_tensors", tensors)
    object.__setattr__(self, "_batched_fields", batched_fields)

  def expand_fields(self, fields: list[str]) -> None:
    """Materialize writable per-world storage on MPS for DR fields."""
    if self._num_envs <= 1:
      return
    for fname in fields:
      if fname not in self._tensors:
        if hasattr(self._mj_model, fname):
          arr = np.asarray(getattr(self._mj_model, fname))
          dtype = torch.float32 if arr.dtype.kind == "f" else torch.int32
          base = torch.as_tensor(arr, dtype=dtype, device=self._device).unsqueeze(0)
          self._tensors[fname] = base.repeat(
            (self._num_envs,) + (1,) * (base.ndim - 1)
          ).contiguous()
          self._batched_fields.add(fname)
        continue
      cur = self._tensors[fname]
      if isinstance(cur, torch.Tensor) and cur.ndim > 0:
        if cur.shape[0] == self._num_envs and cur.stride(0) == 0:
          repeats = (self._num_envs,) + (1,) * (cur.ndim - 1)
          self._tensors[fname] = cur[:1].repeat(repeats).contiguous()
        elif cur.shape[0] == 1:
          repeats = (self._num_envs,) + (1,) * (cur.ndim - 1)
          self._tensors[fname] = cur.repeat(repeats).contiguous()

  def clear_cache(self) -> None:
    pass

  def __getattr__(self, name: str) -> Any:
    tensors = object.__getattribute__(self, "_tensors")
    if name in tensors:
      return tensors[name]
    mj_model = object.__getattribute__(self, "_mj_model")
    if hasattr(mj_model, name):
      arr = np.asarray(getattr(mj_model, name))
      dtype = torch.float32 if arr.dtype.kind == "f" else torch.int32
      t = torch.as_tensor(arr, dtype=dtype, device=object.__getattribute__(self, "_device"))
      tensors[name] = t
      return t
    raise AttributeError(f"MetalModelBridge has no attribute {name!r}")

  def __setattr__(self, name: str, value: Any) -> None:
    raise AttributeError(
      f"Cannot set attribute '{name}' on MetalModelBridge. "
      f"Use in-place operations instead: model.{name}[:] = value"
    )


class MetalDataBridge:
  """Persistent MPS-resident data buffers synchronized with MetalSimulation."""

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    num_envs: int,
    device: str,
  ) -> None:
    B = int(num_envs)
    nq, nv, nu, na = (
      int(mj_model.nq),
      int(mj_model.nv),
      int(mj_model.nu),
      int(mj_model.na),
    )
    nbody, ngeom, nsite = (
      int(mj_model.nbody),
      int(mj_model.ngeom),
      int(mj_model.nsite),
    )
    nmocap = int(mj_model.nmocap)
    ntendon = int(mj_model.ntendon)
    nsensordata = int(mj_model.nsensordata)

    object.__setattr__(self, "nworld", B)
    object.__setattr__(self, "_device", device)
    object.__setattr__(self, "_dirty", set())

    def _tile_f32(arr: np.ndarray, tail_shape: tuple[int, ...]) -> torch.Tensor:
      if np.prod(tail_shape, initial=1) == 0:
        return torch.zeros((B, *tail_shape), dtype=torch.float32, device=device)
      base = torch.as_tensor(
        np.asarray(arr, dtype=np.float32).reshape(tail_shape),
        dtype=torch.float32,
        device=device,
      )
      return base.unsqueeze(0).repeat((B,) + (1,) * len(tail_shape)).contiguous()

    def _mark(field_name: str) -> Callable[[], None]:
      dirty = object.__getattribute__(self, "_dirty")

      def _cb() -> None:
        dirty.add(field_name)

      return _cb

    # Primary state and input buffers on MPS.
    raw_buffers: dict[str, torch.Tensor] = {
      "qpos": _tile_f32(mj_data.qpos, (nq,)),
      "qvel": _tile_f32(mj_data.qvel, (nv,)),
      "qacc": _tile_f32(mj_data.qacc, (nv,)),
      "qacc_warmstart": _tile_f32(mj_data.qacc_warmstart, (nv,)),
      "ctrl": _tile_f32(mj_data.ctrl, (nu,)),
      "act": _tile_f32(mj_data.act, (na,)),
      "qfrc_applied": _tile_f32(mj_data.qfrc_applied, (nv,)),
      "xfrc_applied": _tile_f32(mj_data.xfrc_applied, (nbody, 6)),
      "mocap_pos": _tile_f32(mj_data.mocap_pos, (nmocap, 3)),
      "mocap_quat": _tile_f32(mj_data.mocap_quat, (nmocap, 4)),
      "time": torch.full((B,), float(mj_data.time), dtype=torch.float32, device=device),
      # Derived kinematics, dynamics, force, tendon, and sensor buffers on MPS.
      "xpos": _tile_f32(mj_data.xpos, (nbody, 3)),
      "xquat": _tile_f32(mj_data.xquat, (nbody, 4)),
      "xmat": _tile_f32(mj_data.xmat, (nbody, 3, 3)),
      "xipos": _tile_f32(mj_data.xipos, (nbody, 3)),
      "geom_xpos": _tile_f32(mj_data.geom_xpos, (ngeom, 3)),
      "geom_xmat": _tile_f32(mj_data.geom_xmat, (ngeom, 3, 3)),
      "site_xpos": _tile_f32(mj_data.site_xpos, (nsite, 3)),
      "site_xmat": _tile_f32(mj_data.site_xmat, (nsite, 3, 3)),
      "subtree_com": _tile_f32(mj_data.subtree_com, (nbody, 3)),
      "cvel": _tile_f32(mj_data.cvel, (nbody, 6)),
      "sensordata": _tile_f32(mj_data.sensordata, (nsensordata,)),
      "actuator_force": _tile_f32(mj_data.actuator_force, (nu,)),
      "qfrc_actuator": _tile_f32(mj_data.qfrc_actuator, (nv,)),
      "qfrc_smooth": _tile_f32(mj_data.qfrc_smooth, (nv,)),
      "qfrc_passive": _tile_f32(mj_data.qfrc_passive, (nv,)),
      "qfrc_bias": _tile_f32(mj_data.qfrc_bias, (nv,)),
      "qfrc_constraint": _tile_f32(mj_data.qfrc_constraint, (nv,)),
      "ten_length": _tile_f32(mj_data.ten_length, (ntendon,)),
      "ten_velocity": _tile_f32(mj_data.ten_velocity, (ntendon,)),
    }
    object.__setattr__(self, "_raw", raw_buffers)

    tracked_inputs = {
      "qpos",
      "qvel",
      "qacc",
      "qacc_warmstart",
      "ctrl",
      "act",
      "qfrc_applied",
      "xfrc_applied",
      "mocap_pos",
      "mocap_quat",
      "time",
    }
    proxies: dict[str, MetalTensorProxy] = {}
    for k, buf in raw_buffers.items():
      proxies[k] = MetalTensorProxy(buf, on_write=_mark(k) if k in tracked_inputs else None)
    object.__setattr__(self, "_proxies", proxies)

  def __getattr__(self, name: str) -> Any:
    proxies = object.__getattribute__(self, "_proxies")
    if name in proxies:
      return proxies[name]
    raise AttributeError(f"MetalDataBridge has no attribute {name!r}")

  def __setattr__(self, name: str, value: Any) -> None:
    raise AttributeError(
      f"Cannot set attribute '{name}' on MetalDataBridge. "
      f"Use in-place operations instead: data.{name}[:] = value"
    )


class MetalSimulationBackend:
  """Native Apple Metal simulation runner wrapping mujoco_metal.MetalSimulation."""

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    num_envs: int,
    cfg: SimulationCfg,
    device: str = "mps",
    profile: str | None = None,
  ) -> None:
    from mujoco_metal import MetalSimulation
    from mujoco_metal.capacity import model_component_capacity_limits

    self.mj_model = mj_model
    self.mj_data = mj_data
    self.num_envs = int(num_envs)
    self.cfg = cfg
    self.device = device
    self.profile_name = profile or select_metal_profile(mj_model)
    self.limits = model_component_capacity_limits(mj_model, self.num_envs)

    with torch.inference_mode(False), torch.no_grad():
      self.metal_sim = MetalSimulation(
        mj_model,
        batch_size=self.num_envs,
        qpos=np.tile(mj_data.qpos, (self.num_envs, 1)),
        qvel=np.tile(mj_data.qvel, (self.num_envs, 1)),
        profile=self.profile_name,
        limits=self.limits,
      )
      self.model_bridge = MetalModelBridge(mj_model, self.num_envs, device)
      self.data_bridge = MetalDataBridge(mj_model, mj_data, self.num_envs, device)
      self._ray_program: Any = None

      # Run an initial forward pass so all derived MPS buffers (including sensordata)
      # are populated with native Metal values.
      self.forward()

  def _flush_dirty_inputs(self) -> dict[str, torch.Tensor]:
    """Push any host/policy MPS tensor edits into MetalSimulation without CPU sync."""
    dirty: set[str] = object.__getattribute__(self.data_bridge, "_dirty")
    if not dirty:
      return {}

    raw: dict[str, torch.Tensor] = object.__getattribute__(self.data_bridge, "_raw")
    msim = self.metal_sim
    state = msim._state
    state_mutated = False

    if "qpos" in dirty and self.mj_model.nq > 0:
      state._qpos.copy_(raw["qpos"])
      state_mutated = True
    if "qvel" in dirty and self.mj_model.nv > 0:
      state._qvel.copy_(raw["qvel"])
      state_mutated = True
    if "qacc" in dirty and self.mj_model.nv > 0:
      state._qacc.copy_(raw["qacc"])
    if "qacc_warmstart" in dirty and self.mj_model.nv > 0:
      state._qacc_warmstart.copy_(raw["qacc_warmstart"])
    if "act" in dirty and self.mj_model.na > 0 and getattr(state, "_act", None) is not None:
      state._act.copy_(raw["act"])
      state_mutated = True
    if "time" in dirty:
      state._time.copy_(raw["time"])
    if ("mocap_pos" in dirty or "mocap_quat" in dirty) and self.mj_model.nmocap > 0:
      if "mocap_pos" in dirty and getattr(state, "_mpos", None) is not None:
        state._mpos.copy_(raw["mocap_pos"])
      if "mocap_quat" in dirty and getattr(state, "_mquat", None) is not None:
        state._mquat.copy_(raw["mocap_quat"])
      if getattr(state, "_on_mocap_change", None) is not None:
        state._on_mocap_change(None)
      state_mutated = True

    step_kwargs: dict[str, torch.Tensor] = {}
    if "ctrl" in dirty and self.mj_model.nu > 0 and getattr(msim, "_control", None) is not None:
      c = raw["ctrl"]
      step_kwargs["ctrl"] = c.clone() if c.is_inference() else c
    if (
      "qfrc_applied" in dirty
      and self.mj_model.nv > 0
      and getattr(msim, "_applied_force", None) is not None
    ):
      qf = raw["qfrc_applied"]
      step_kwargs["qfrc_applied"] = qf.clone() if qf.is_inference() else qf
    if (
      "xfrc_applied" in dirty
      and self.mj_model.nbody > 0
      and getattr(msim, "_body_wrench", None) is not None
    ):
      xf = raw["xfrc_applied"]
      step_kwargs["xfrc_applied"] = xf.clone() if xf.is_inference() else xf

    if state_mutated:
      msim._invalidate_forward_stage_record()

    dirty.clear()
    return step_kwargs

  def _sync_poses_and_dynamics(
    self,
    poses: dict[str, torch.Tensor],
    root_com: torch.Tensor | None,
    cvel: torch.Tensor | None,
    qfrc_bias: torch.Tensor | None,
  ) -> None:
    raw: dict[str, torch.Tensor] = object.__getattribute__(self.data_bridge, "_raw")
    B = self.num_envs
    nb = int(self.mj_model.nbody)
    ng = int(self.mj_model.ngeom)
    ns = int(self.mj_model.nsite)
    nv = int(self.mj_model.nv)

    if nb > 0:
      bpos = poses["body_pos"][: B * nb * 3].view(B, nb, 3)
      bquat = poses["body_quat"][: B * nb * 4].view(B, nb, 4)
      ipos = poses["inertial_pos"][: B * nb * 3].view(B, nb, 3)
      raw["xpos"].copy_(bpos)
      raw["xquat"].copy_(bquat)
      raw["xmat"].copy_(_quat_to_mat(bquat))
      raw["xipos"].copy_(ipos)
      if root_com is not None:
        raw["subtree_com"].copy_(root_com[: B * nb * 3].view(B, nb, 3))
      if cvel is not None:
        raw["cvel"].copy_(cvel[: B * nb * 6].view(B, nb, 6))

    if ng > 0:
      gpos = poses["geom_pos"][: B * ng * 3].view(B, ng, 3)
      gxmat = poses["geom_xmat"][: B * ng * 9].view(B, ng, 3, 3)
      raw["geom_xpos"].copy_(gpos)
      raw["geom_xmat"].copy_(gxmat)

    if ns > 0:
      spos = poses["site_pos"][: B * ns * 3].view(B, ns, 3)
      squat = poses["site_quat"][: B * ns * 4].view(B, ns, 4)
      raw["site_xpos"].copy_(spos)
      raw["site_xmat"].copy_(_quat_to_mat(squat))

    if nv > 0 and qfrc_bias is not None:
      raw["qfrc_bias"].copy_(qfrc_bias[: B * nv].view(B, nv))

  def _sync_actuation_and_tendons(self) -> None:
    raw: dict[str, torch.Tensor] = object.__getattribute__(self.data_bridge, "_raw")
    msim = self.metal_sim
    B = self.num_envs
    nu = int(self.mj_model.nu)
    nv = int(self.mj_model.nv)
    nt = int(self.mj_model.ntendon)

    act = getattr(msim, "_actuators", None)
    if act is not None and hasattr(act, "_ws"):
      ws = act._ws
      if nu > 0 and "force" in ws:
        raw["actuator_force"].copy_(ws["force"][: B * nu].view(B, nu))
      if nv > 0 and "qfrc" in ws:
        raw["qfrc_actuator"].copy_(ws["qfrc"][: B * nv].view(B, nv))

    if nt > 0 and getattr(msim, "_tendons", None) is not None:
      ten_ws = getattr(msim._tendons, "_workspace", None)
      if isinstance(ten_ws, dict):
        if "length" in ten_ws:
          raw["ten_length"].copy_(ten_ws["length"][: B * nt].view(B, nt))
        if "velocity" in ten_ws:
          raw["ten_velocity"].copy_(ten_ws["velocity"][: B * nt].view(B, nt))

  def forward(self) -> None:
    """Compute full forward dynamics on Apple Metal and refresh MPS views."""
    with torch.inference_mode(False), torch.no_grad():
      step_kwargs = self._flush_dirty_inputs()
      msim = self.metal_sim
      if "ctrl" in step_kwargs:
        msim._prepare_control(step_kwargs["ctrl"])
      if "qfrc_applied" in step_kwargs:
        msim._prepare_force(step_kwargs["qfrc_applied"])
      if "xfrc_applied" in step_kwargs:
        msim._prepare_wrench(step_kwargs["xfrc_applied"])

      fwd = msim.forward_skip()
      raw: dict[str, torch.Tensor] = object.__getattribute__(self.data_bridge, "_raw")

      poses = fwd["position"]["poses"]
      dyn = fwd["velocity"]["dynamics"]
      self._sync_poses_and_dynamics(
        poses=poses,
        root_com=dyn.get("root_com"),
        cvel=dyn.get("cvel"),
        qfrc_bias=dyn.get("qfrc_bias"),
      )
      self._sync_actuation_and_tendons()

      nv = int(self.mj_model.nv)
      if nv > 0:
        if fwd["velocity"].get("qfrc_passive") is not None:
          raw["qfrc_passive"].copy_(fwd["velocity"]["qfrc_passive"])
        if fwd["actuation"].get("qfrc_actuator") is not None:
          raw["qfrc_actuator"].copy_(fwd["actuation"]["qfrc_actuator"])
        if fwd["acceleration"].get("qfrc_smooth") is not None:
          raw["qfrc_smooth"].copy_(fwd["acceleration"]["qfrc_smooth"])
        raw["qacc"].copy_(fwd["qacc"])
        if fwd.get("qfrc_constraint") is not None:
          raw["qfrc_constraint"].copy_(fwd["qfrc_constraint"])

      if int(self.mj_model.nsensordata) > 0 and getattr(msim, "_sensordata", None) is not None:
        raw["sensordata"].copy_(msim._sensordata)

  def step(self) -> None:
    """Advance physics by one substep on Apple Metal without CPU readbacks."""
    with torch.inference_mode(False), torch.no_grad():
      step_kwargs = self._flush_dirty_inputs()
      msim = self.metal_sim
      msim.step(steps=1, **step_kwargs)

      raw: dict[str, torch.Tensor] = object.__getattribute__(self.data_bridge, "_raw")
      state = msim._state

      if self.mj_model.nq > 0:
        raw["qpos"].copy_(state._qpos)
      if self.mj_model.nv > 0:
        raw["qvel"].copy_(state._qvel)
        raw["qacc"].copy_(state._qacc)
        raw["qacc_warmstart"].copy_(state._qacc_warmstart)
      if self.mj_model.na > 0 and getattr(state, "_act", None) is not None:
        raw["act"].copy_(state._act)
      raw["time"].copy_(state._time)

      # Refresh pre-integration poses/velocities/forces/sensors left by step(),
      # matching mjwarp.step()'s exact substep state semantics.
      fk_out = msim._smooth._fk._workspace["outputs"]
      sw = msim._smooth._workspace
      self._sync_poses_and_dynamics(
        poses=fk_out,
        root_com=sw.get("root_com"),
        cvel=sw.get("cvel"),
        qfrc_bias=sw.get("bias"),
      )
      self._sync_actuation_and_tendons()

      coupled = getattr(msim, "_last_coupled", None)
      if coupled is not None and "qfrc_constraint" in coupled and self.mj_model.nv > 0:
        raw["qfrc_constraint"].copy_(coupled["qfrc_constraint"])

      if int(self.mj_model.nsensordata) > 0 and getattr(msim, "_sensordata", None) is not None:
        raw["sensordata"].copy_(msim._sensordata)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    """Reset all or selected environments on Metal."""
    if env_ids is not None and env_ids.numel() == 0:
      return

    with torch.inference_mode(False), torch.no_grad():
      ids_np = None if env_ids is None else env_ids.detach().cpu().numpy()
      msim = self.metal_sim
      msim.reset(env_ids=ids_np)

      raw: dict[str, torch.Tensor] = object.__getattribute__(self.data_bridge, "_raw")
      dirty: set[str] = object.__getattribute__(self.data_bridge, "_dirty")
      state = msim._state

      idx: slice | torch.Tensor = slice(None) if env_ids is None else env_ids.clone()
      if self.mj_model.nq > 0:
        raw["qpos"][idx] = state._qpos[idx]
      if self.mj_model.nv > 0:
        raw["qvel"][idx] = state._qvel[idx]
        raw["qacc"][idx] = state._qacc[idx]
        raw["qacc_warmstart"][idx] = state._qacc_warmstart[idx]
        raw["qfrc_applied"][idx] = 0.0
      if self.mj_model.nu > 0:
        raw["ctrl"][idx] = 0.0
        raw["actuator_force"][idx] = 0.0
      if self.mj_model.na > 0 and getattr(state, "_act", None) is not None:
        raw["act"][idx] = state._act[idx]
      if self.mj_model.nbody > 0:
        raw["xfrc_applied"][idx] = 0.0
      if self.mj_model.nmocap > 0:
        if getattr(state, "_mpos", None) is not None:
          raw["mocap_pos"][idx] = state._mpos[idx]
        if getattr(state, "_mquat", None) is not None:
          raw["mocap_quat"][idx] = state._mquat[idx]
      if self.mj_model.nsensordata > 0:
        raw["sensordata"][idx] = 0.0
      raw["time"][idx] = state._time[idx]

      if env_ids is None:
        dirty.clear()

  def run_raycast_sensor(self, sensor: RayCastSensor) -> None:
    """Execute a RayCastSensor on Apple Metal via MetalRayQueries."""
    from mujoco_metal.ray_queries import MetalRayQueries

    with torch.inference_mode(False), torch.no_grad():
      if self._ray_program is None:
        self._ray_program = MetalRayQueries(
          self.mj_model,
          self.num_envs,
          memory_budget_bytes=self.limits.memory_budget_bytes,
        )

      B = self.num_envs
      ng = int(self.mj_model.ngeom)
      fk_out = self.metal_sim._smooth._fk._workspace["outputs"]
      poses = {
        "geom_pos": fk_out["geom_pos"][: B * ng * 3].view(B, ng, 3).contiguous(),
        "geom_quat": fk_out["geom_quat"][: B * ng * 4].view(B, ng, 4).contiguous(),
      }

      origins = sensor._cached_world_origins
      rays_vec = sensor._cached_world_rays
      assert origins is not None and rays_vec is not None
      origins = (origins.clone() if origins.is_inference() else origins).contiguous()
      rays_vec = (rays_vec.clone() if rays_vec.is_inference() else rays_vec).contiguous()

      if sensor.include_geom_groups is None:
        geomgroup = np.ones(6, dtype=np.int32)
      else:
        geomgroup = np.zeros(6, dtype=np.int32)
        for g in sensor.include_geom_groups:
          geomgroup[g] = 1

      # Group contiguous frame slices sharing body_exclude so multi-site sensors
      # (such as 4-foot TerrainHeightSensor) dispatch cleanly.
      n_per_frame = sensor.num_rays_per_frame
      dist_out = torch.empty(
        (B, sensor.num_rays), dtype=torch.float32, device=self.device
      )
      norm_out = torch.empty(
        (B, sensor.num_rays, 3), dtype=torch.float32, device=self.device
      )

      for f_idx, (_, _, body_id) in enumerate(sensor._frame_infos):
        s_idx = f_idx * n_per_frame
        e_idx = s_idx + n_per_frame
        exclude = int(body_id) if sensor.cfg.exclude_parent_body else -1
        res = self._ray_program.run_device(
          poses,
          origins[:, s_idx:e_idx].contiguous(),
          rays_vec[:, s_idx:e_idx].contiguous(),
          geomgroup=geomgroup,
          flg_static=True,
          bodyexclude=exclude,
        )
        dist_out[:, s_idx:e_idx] = res["distance"]
        norm_out[:, s_idx:e_idx] = res["normal"]

      sensor._mps_ray_dist = dist_out
      sensor._mps_ray_normal = norm_out
