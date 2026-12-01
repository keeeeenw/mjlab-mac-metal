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


_BRIDGE_SYNC_SHADER = """
#include <metal_stdlib>
using namespace metal;

inline void bridge_quat_to_mat9(device float* dst, uint off, float w, float x, float y, float z) {
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, xz = x * z, yz = y * z;
  float wx = w * x, wy = w * y, wz = w * z;
  dst[off + 0] = 1.0f - 2.0f * (yy + zz);
  dst[off + 1] = 2.0f * (xy - wz);
  dst[off + 2] = 2.0f * (xz + wy);
  dst[off + 3] = 2.0f * (xy + wz);
  dst[off + 4] = 1.0f - 2.0f * (xx + zz);
  dst[off + 5] = 2.0f * (yz - wx);
  dst[off + 6] = 2.0f * (xz - wy);
  dst[off + 7] = 2.0f * (yz + wx);
  dst[off + 8] = 1.0f - 2.0f * (xx + yy);
}

kernel void sync_mjlab_bridge(
    device float* arena [[buffer(0)]],
    constant int* meta [[buffer(1)]],
    device const float* state_qpos [[buffer(2)]],
    device const float* state_qvel [[buffer(3)]],
    device const float* state_qacc [[buffer(4)]],
    device const float* state_qacc_warm [[buffer(5)]],
    device const float* state_act [[buffer(6)]],
    device const float* state_time [[buffer(7)]],
    device const float* fk_pose [[buffer(8)]],
    device const float* sw_root_com [[buffer(9)]],
    device const float* sw_cvel [[buffer(10)]],
    device const float* sw_bias [[buffer(11)]],
    device const float* qfrc_constraint [[buffer(12)]],
    device const float* act_force [[buffer(13)]],
    device const float* qfrc_actuator [[buffer(14)]],
    device const float* sensordata [[buffer(15)]],
    device const float* ten_length [[buffer(16)]],
    device const float* ten_velocity [[buffer(17)]],
    constant int& mode_flags [[buffer(18)]],
    uint world [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  uint B = uint(meta[0]);
  if (world >= B) return;
  uint nq = uint(meta[1]);
  uint nv = uint(meta[2]);
  uint nu = uint(meta[3]);
  uint na = uint(meta[4]);
  uint nb = uint(meta[5]);
  uint ng = uint(meta[6]);
  uint ns = uint(meta[7]);
  uint nt = uint(meta[8]);
  uint nsens = uint(meta[9]);

  bool sync_state = (mode_flags & 1) != 0;
  bool has_act = (mode_flags & 2) != 0;
  bool has_qfrc_con = (mode_flags & 4) != 0;
  bool has_act_force = (mode_flags & 8) != 0;
  bool has_qfrc_act = (mode_flags & 16) != 0;
  bool has_sens = (mode_flags & 32) != 0;
  bool has_ten = (mode_flags & 64) != 0;

  // Arena base offsets: meta[10..39]
  uint off_qpos = uint(meta[10]);
  uint off_qvel = uint(meta[11]);
  uint off_qacc = uint(meta[12]);
  uint off_qwarm = uint(meta[13]);
  uint off_act = uint(meta[15]);
  uint off_time = uint(meta[20]);
  uint off_xpos = uint(meta[21]);
  uint off_xquat = uint(meta[22]);
  uint off_xmat = uint(meta[23]);
  uint off_xipos = uint(meta[24]);
  uint off_gxpos = uint(meta[25]);
  uint off_gxmat = uint(meta[26]);
  uint off_sxpos = uint(meta[27]);
  uint off_sxmat = uint(meta[28]);
  uint off_scom = uint(meta[29]);
  uint off_cvel = uint(meta[30]);
  uint off_sens = uint(meta[31]);
  uint off_aforce = uint(meta[32]);
  uint off_qact = uint(meta[33]);
  uint off_qbias = uint(meta[36]);
  uint off_qcon = uint(meta[37]);
  uint off_tlen = uint(meta[38]);
  uint off_tvel = uint(meta[39]);

  // FK arena base offsets: meta[40..46]
  uint fk_bpos = uint(meta[40]);
  uint fk_bquat = uint(meta[41]);
  uint fk_gpos = uint(meta[42]);
  uint fk_gxmat = uint(meta[43]);
  uint fk_spos = uint(meta[44]);
  uint fk_squat = uint(meta[45]);
  uint fk_ipos = uint(meta[46]);

  if (sync_state) {
    for (uint i = lane; i < nq; i += 32) arena[off_qpos + world * nq + i] = state_qpos[world * nq + i];
    for (uint i = lane; i < nv; i += 32) {
      uint idx = world * nv + i;
      arena[off_qvel + idx] = state_qvel[idx];
      arena[off_qacc + idx] = state_qacc[idx];
      arena[off_qwarm + idx] = state_qacc_warm[idx];
    }
    if (has_act) {
      for (uint i = lane; i < na; i += 32) arena[off_act + world * na + i] = state_act[world * na + i];
    }
    if (lane == 0) arena[off_time + world] = state_time[world];
  } else {
    for (uint i = lane; i < nv; i += 32) {
      uint idx = world * nv + i;
      arena[off_qacc + idx] = state_qacc[idx];
    }
  }

  for (uint b = lane; b < nb; b += 32) {
    uint b3 = (world * nb + b) * 3;
    uint b4 = (world * nb + b) * 4;
    uint b6 = (world * nb + b) * 6;
    uint b9 = (world * nb + b) * 9;
    arena[off_xpos + b3 + 0] = fk_pose[fk_bpos + b3 + 0];
    arena[off_xpos + b3 + 1] = fk_pose[fk_bpos + b3 + 1];
    arena[off_xpos + b3 + 2] = fk_pose[fk_bpos + b3 + 2];

    float qw = fk_pose[fk_bquat + b4 + 0];
    float qx = fk_pose[fk_bquat + b4 + 1];
    float qy = fk_pose[fk_bquat + b4 + 2];
    float qz = fk_pose[fk_bquat + b4 + 3];
    arena[off_xquat + b4 + 0] = qw;
    arena[off_xquat + b4 + 1] = qx;
    arena[off_xquat + b4 + 2] = qy;
    arena[off_xquat + b4 + 3] = qz;
    bridge_quat_to_mat9(arena, off_xmat + b9, qw, qx, qy, qz);

    arena[off_xipos + b3 + 0] = fk_pose[fk_ipos + b3 + 0];
    arena[off_xipos + b3 + 1] = fk_pose[fk_ipos + b3 + 1];
    arena[off_xipos + b3 + 2] = fk_pose[fk_ipos + b3 + 2];

    arena[off_scom + b3 + 0] = sw_root_com[b3 + 0];
    arena[off_scom + b3 + 1] = sw_root_com[b3 + 1];
    arena[off_scom + b3 + 2] = sw_root_com[b3 + 2];

    for (uint k = 0; k < 6; ++k) {
      arena[off_cvel + b6 + k] = sw_cvel[b6 + k];
    }
  }

  for (uint g = lane; g < ng; g += 32) {
    uint g3 = (world * ng + g) * 3;
    uint g9 = (world * ng + g) * 9;
    arena[off_gxpos + g3 + 0] = fk_pose[fk_gpos + g3 + 0];
    arena[off_gxpos + g3 + 1] = fk_pose[fk_gpos + g3 + 1];
    arena[off_gxpos + g3 + 2] = fk_pose[fk_gpos + g3 + 2];
    for (uint k = 0; k < 9; ++k) {
      arena[off_gxmat + g9 + k] = fk_pose[fk_gxmat + g9 + k];
    }
  }

  for (uint s = lane; s < ns; s += 32) {
    uint s3 = (world * ns + s) * 3;
    uint s4 = (world * ns + s) * 4;
    uint s9 = (world * ns + s) * 9;
    arena[off_sxpos + s3 + 0] = fk_pose[fk_spos + s3 + 0];
    arena[off_sxpos + s3 + 1] = fk_pose[fk_spos + s3 + 1];
    arena[off_sxpos + s3 + 2] = fk_pose[fk_spos + s3 + 2];
    float sqw = fk_pose[fk_squat + s4 + 0];
    float sqx = fk_pose[fk_squat + s4 + 1];
    float sqy = fk_pose[fk_squat + s4 + 2];
    float sqz = fk_pose[fk_squat + s4 + 3];
    bridge_quat_to_mat9(arena, off_sxmat + s9, sqw, sqx, sqy, sqz);
  }

  for (uint i = lane; i < nv; i += 32) {
    uint idx = world * nv + i;
    arena[off_qbias + idx] = sw_bias[idx];
    if (has_qfrc_con) arena[off_qcon + idx] = qfrc_constraint[idx];
    if (has_qfrc_act) arena[off_qact + idx] = qfrc_actuator[idx];
  }

  if (has_act_force) {
    for (uint i = lane; i < nu; i += 32) {
      uint idx = world * nu + i;
      arena[off_aforce + idx] = act_force[idx];
    }
  }

  if (has_sens) {
    for (uint i = lane; i < nsens; i += 32) {
      uint idx = world * nsens + i;
      arena[off_sens + idx] = sensordata[idx];
    }
  }

  if (has_ten) {
    for (uint i = lane; i < nt; i += 32) {
      uint idx = world * nt + i;
      arena[off_tlen + idx] = ten_length[idx];
      arena[off_tvel + idx] = ten_velocity[idx];
    }
  }
}
"""

_CACHED_BRIDGE_SYNC_LIB: Any = None


def _get_bridge_sync_kernel() -> Any:
  global _CACHED_BRIDGE_SYNC_LIB
  if _CACHED_BRIDGE_SYNC_LIB is None:
    _CACHED_BRIDGE_SYNC_LIB = torch.mps.compile_shader(_BRIDGE_SYNC_SHADER)
  return _CACHED_BRIDGE_SYNC_LIB.sync_mjlab_bridge


_BRIDGE_FIELD_ORDER: tuple[str, ...] = (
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
  "xpos",
  "xquat",
  "xmat",
  "xipos",
  "geom_xpos",
  "geom_xmat",
  "site_xpos",
  "site_xmat",
  "subtree_com",
  "cvel",
  "sensordata",
  "actuator_force",
  "qfrc_actuator",
  "qfrc_smooth",
  "qfrc_passive",
  "qfrc_bias",
  "qfrc_constraint",
  "ten_length",
  "ten_velocity",
)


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

    # Primary state and input buffers packed into a single contiguous MPS arena
    # so bridge synchronization completes in 1 single Metal kernel dispatch.
    field_specs: dict[str, tuple[np.ndarray, tuple[int, ...]]] = {
      "qpos": (mj_data.qpos, (nq,)),
      "qvel": (mj_data.qvel, (nv,)),
      "qacc": (mj_data.qacc, (nv,)),
      "qacc_warmstart": (mj_data.qacc_warmstart, (nv,)),
      "ctrl": (mj_data.ctrl, (nu,)),
      "act": (mj_data.act, (na,)),
      "qfrc_applied": (mj_data.qfrc_applied, (nv,)),
      "xfrc_applied": (mj_data.xfrc_applied, (nbody, 6)),
      "mocap_pos": (mj_data.mocap_pos, (nmocap, 3)),
      "mocap_quat": (mj_data.mocap_quat, (nmocap, 4)),
      "time": (np.asarray([float(mj_data.time)], dtype=np.float32), ()),
      "xpos": (mj_data.xpos, (nbody, 3)),
      "xquat": (mj_data.xquat, (nbody, 4)),
      "xmat": (mj_data.xmat, (nbody, 3, 3)),
      "xipos": (mj_data.xipos, (nbody, 3)),
      "geom_xpos": (mj_data.geom_xpos, (ngeom, 3)),
      "geom_xmat": (mj_data.geom_xmat, (ngeom, 3, 3)),
      "site_xpos": (mj_data.site_xpos, (nsite, 3)),
      "site_xmat": (mj_data.site_xmat, (nsite, 3, 3)),
      "subtree_com": (mj_data.subtree_com, (nbody, 3)),
      "cvel": (mj_data.cvel, (nbody, 6)),
      "sensordata": (mj_data.sensordata, (nsensordata,)),
      "actuator_force": (mj_data.actuator_force, (nu,)),
      "qfrc_actuator": (mj_data.qfrc_actuator, (nv,)),
      "qfrc_smooth": (mj_data.qfrc_smooth, (nv,)),
      "qfrc_passive": (mj_data.qfrc_passive, (nv,)),
      "qfrc_bias": (mj_data.qfrc_bias, (nv,)),
      "qfrc_constraint": (mj_data.qfrc_constraint, (nv,)),
      "ten_length": (mj_data.ten_length, (ntendon,)),
      "ten_velocity": (mj_data.ten_velocity, (ntendon,)),
    }
    offsets: dict[str, int] = {}
    cursor = 0
    for k in _BRIDGE_FIELD_ORDER:
      _, tail_shape = field_specs[k]
      elem_per_world = int(np.prod(tail_shape, initial=1))
      offsets[k] = cursor
      cursor += B * elem_per_world

    arena = torch.zeros(max(cursor, 1), dtype=torch.float32, device=device)
    raw_buffers: dict[str, torch.Tensor] = {}
    for k in _BRIDGE_FIELD_ORDER:
      arr, tail_shape = field_specs[k]
      elem_per_world = int(np.prod(tail_shape, initial=1))
      full_shape = (B, *tail_shape)
      if elem_per_world == 0:
        raw_buffers[k] = torch.zeros(full_shape, dtype=torch.float32, device=device)
      else:
        view = arena.narrow(0, offsets[k], B * elem_per_world).view(full_shape)
        base = torch.as_tensor(
          np.asarray(arr, dtype=np.float32).reshape(tail_shape),
          dtype=torch.float32,
          device=device,
        )
        view.copy_(base.unsqueeze(0).expand(full_shape))
        raw_buffers[k] = view

    object.__setattr__(self, "_arena", arena)
    object.__setattr__(self, "_offsets", offsets)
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
    self.limits = model_component_capacity_limits(
      mj_model, self.num_envs, fast_math=True
    )

    with torch.inference_mode(False), torch.no_grad():
      self.metal_sim = MetalSimulation(
        mj_model,
        batch_size=self.num_envs,
        qpos=np.tile(mj_data.qpos, (self.num_envs, 1)),
        qvel=np.tile(mj_data.qvel, (self.num_envs, 1)),
        profile=self.profile_name,
        limits=self.limits,
        fast_math=True,
      )
      self.model_bridge = MetalModelBridge(mj_model, self.num_envs, device)
      self.data_bridge = MetalDataBridge(mj_model, mj_data, self.num_envs, device)
      self._ray_program: Any = None
      self._ray_sensor_cache: dict[int, dict[str, torch.Tensor]] = {}
      self._bridge_sync_kernel = _get_bridge_sync_kernel()
      self._bridge_dummy = torch.zeros(1, dtype=torch.float32, device=device)
      self._bridge_meta = self._build_bridge_meta()
      self._bridge_step_flags = torch.zeros(1, dtype=torch.int32, device=device)
      self._bridge_fwd_flags = torch.zeros(1, dtype=torch.int32, device=device)

      # Run an initial forward pass so all derived MPS buffers (including sensordata)
      # are populated with native Metal values.
      self.forward()

  def _build_bridge_meta(self) -> torch.Tensor:
    from mujoco_metal.metal_kinematics import _fk_output_layout

    m = self.mj_model
    B = self.num_envs
    offsets: dict[str, int] = object.__getattribute__(self.data_bridge, "_offsets")
    fk_offsets, _ = _fk_output_layout(self.metal_sim._smooth.model, B)
    values = [
      B,
      int(m.nq),
      int(m.nv),
      int(m.nu),
      int(m.na),
      int(m.nbody),
      int(m.ngeom),
      int(m.nsite),
      int(m.ntendon),
      int(m.nsensordata),
    ]
    values.extend(offsets[k] for k in _BRIDGE_FIELD_ORDER)
    values.extend(
      [
        fk_offsets["body_pos"],
        fk_offsets["body_quat"],
        fk_offsets["geom_pos"],
        fk_offsets["geom_xmat"],
        fk_offsets["site_pos"],
        fk_offsets["site_quat"],
        fk_offsets["inertial_pos"],
      ]
    )
    return torch.tensor(values, dtype=torch.int32, device=self.device)

  def _dispatch_bridge_sync(
    self,
    *,
    sync_state: bool,
    qfrc_constraint_override: torch.Tensor | None = None,
  ) -> None:
    msim = self.metal_sim
    state = msim._state
    dummy = self._bridge_dummy
    arena: torch.Tensor = object.__getattribute__(self.data_bridge, "_arena")
    fk_pose = msim._smooth._fk._workspace["outputs"]["pose_output"]
    sw = msim._smooth._workspace

    has_act = int(self.mj_model.na) > 0 and getattr(state, "_act", None) is not None
    state_act = state._act if has_act else dummy

    qcon = qfrc_constraint_override
    if qcon is None:
      coupled = getattr(msim, "_last_coupled", None)
      if coupled is not None and "qfrc_constraint" in coupled:
        qcon = coupled["qfrc_constraint"]
    has_qcon = qcon is not None and int(self.mj_model.nv) > 0
    qcon_buf = qcon if has_qcon else dummy

    act_force_buf = dummy
    qfrc_act_buf = dummy
    has_aforce = False
    has_qact = False
    nu, nv = int(self.mj_model.nu), int(self.mj_model.nv)
    if getattr(msim, "_actuators", None) is not None:
      ws = msim._actuators._ws
      if nu > 0 and "force" in ws:
        act_force_buf = ws["force"]
        has_aforce = True
      if nv > 0 and "qfrc" in ws:
        qfrc_act_buf = ws["qfrc"]
        has_qact = True
    elif getattr(msim, "_transmissions", None) is not None:
      tr = msim._transmissions
      if nu > 0 and getattr(tr, "_last_force", None) is not None:
        act_force_buf = tr._last_force
        has_aforce = True
      if nv > 0 and getattr(tr, "_last_qfrc", None) is not None:
        qfrc_act_buf = tr._last_qfrc
        has_qact = True
    elif getattr(msim, "_motor", None) is not None:
      mo = msim._motor
      if nu > 0 and getattr(mo, "_last_force", None) is not None:
        act_force_buf = mo._last_force
        has_aforce = True
      if nv > 0 and getattr(mo, "_workspace", None) is not None:
        qfrc_act_buf = mo._workspace
        has_qact = True

    has_sens = int(self.mj_model.nsensordata) > 0 and getattr(msim, "_sensordata", None) is not None
    sens_buf = msim._sensordata if has_sens else dummy

    has_ten = False
    ten_len_buf = dummy
    ten_vel_buf = dummy
    if int(self.mj_model.ntendon) > 0 and getattr(msim, "_tendons", None) is not None:
      ten_ws = getattr(msim._tendons, "_workspace", None)
      if isinstance(ten_ws, dict) and "length" in ten_ws and "velocity" in ten_ws:
        ten_len_buf = ten_ws["length"]
        ten_vel_buf = ten_ws["velocity"]
        has_ten = True

    flags = (
      (1 if sync_state else 0)
      | (2 if has_act else 0)
      | (4 if has_qcon else 0)
      | (8 if has_aforce else 0)
      | (16 if has_qact else 0)
      | (32 if has_sens else 0)
      | (64 if has_ten else 0)
    )
    flag_buf = self._bridge_step_flags if sync_state else self._bridge_fwd_flags
    cache_attr = "_cached_step_flag_val" if sync_state else "_cached_fwd_flag_val"
    if getattr(self, cache_attr, None) != flags:
      flag_buf.fill_(flags)
      setattr(self, cache_attr, flags)

    B = self.num_envs
    self._bridge_sync_kernel(
      arena,
      self._bridge_meta,
      state._qpos if int(self.mj_model.nq) > 0 else dummy,
      state._qvel if nv > 0 else dummy,
      state._qacc if nv > 0 else dummy,
      state._qacc_warmstart if nv > 0 else dummy,
      state_act,
      state._time,
      fk_pose,
      sw["root_com"],
      sw["cvel"],
      sw["bias"],
      qcon_buf,
      act_force_buf,
      qfrc_act_buf,
      sens_buf,
      ten_len_buf,
      ten_vel_buf,
      flag_buf,
      threads=(B * 32,),
      group_size=(32,),
    )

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
      fwd = msim.forward_fast(**step_kwargs)
      raw: dict[str, torch.Tensor] = object.__getattribute__(self.data_bridge, "_raw")

      if "position" in fwd:
        # Fallback path if forward_fast delegated to forward_skip().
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
        return

      self._dispatch_bridge_sync(
        sync_state=False,
        qfrc_constraint_override=fwd.get("qfrc_constraint"),
      )
      nv = int(self.mj_model.nv)
      if nv > 0:
        if fwd.get("qfrc_passive") is not None:
          raw["qfrc_passive"].copy_(fwd["qfrc_passive"])
        if fwd.get("qfrc_actuator") is not None:
          raw["qfrc_actuator"].copy_(fwd["qfrc_actuator"])
        if fwd.get("qfrc_smooth") is not None:
          raw["qfrc_smooth"].copy_(fwd["qfrc_smooth"])

  def step(self) -> None:
    """Advance physics by one substep on Apple Metal without CPU readbacks."""
    with torch.inference_mode(False), torch.no_grad():
      step_kwargs = self._flush_dirty_inputs()
      self.metal_sim.step_fast(steps=1, **step_kwargs)
      self._dispatch_bridge_sync(sync_state=True)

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
    """Execute a RayCastSensor on Apple Metal in a single zero-alloc dispatch."""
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
      geom_pos = fk_out["geom_pos"][: B * ng * 3].view(B, ng, 3)
      geom_quat = fk_out["geom_quat"][: B * ng * 4].view(B, ng, 4)

      origins = sensor._cached_world_origins
      rays_vec = sensor._cached_world_rays
      assert origins is not None and rays_vec is not None
      if origins.is_inference() or not origins.is_contiguous():
        origins = origins.clone().contiguous()
      if rays_vec.is_inference() or not rays_vec.is_contiguous():
        rays_vec = rays_vec.clone().contiguous()

      sensor_key = id(sensor)
      scache = self._ray_sensor_cache.get(sensor_key)
      if scache is None:
        if sensor.include_geom_groups is None:
          geomgroup = np.ones(6, dtype=np.int32)
        else:
          geomgroup = np.zeros(6, dtype=np.int32)
          for g in sensor.include_geom_groups:
            geomgroup[g] = 1
        n_rays = int(sensor.num_rays)
        n_per_frame = int(sensor.num_rays_per_frame)
        excludes = np.full((max(n_rays, 1),), -1, dtype=np.int32)
        if sensor.cfg.exclude_parent_body:
          for f_idx, (_, _, body_id) in enumerate(sensor._frame_infos):
            s_idx = f_idx * n_per_frame
            e_idx = s_idx + n_per_frame
            excludes[s_idx:e_idx] = int(body_id)
        scache = {
          "groups": torch.as_tensor(geomgroup, dtype=torch.int32, device=self.device),
          "excludes": torch.as_tensor(excludes, dtype=torch.int32, device=self.device),
          "dist": torch.empty((B, n_rays), dtype=torch.float32, device=self.device),
          "norm": torch.empty((B, n_rays, 3), dtype=torch.float32, device=self.device),
        }
        self._ray_sensor_cache[sensor_key] = scache

      dist_out, norm_out = self._ray_program.run_fast_per_ray_device(
        geom_pos,
        geom_quat,
        origins,
        rays_vec,
        scache["excludes"],
        scache["groups"],
        flg_static=True,
        out_distance=scache["dist"],
        out_normal=scache["norm"],
      )
      sensor._mps_ray_dist = dist_out
      sensor._mps_ray_normal = norm_out
