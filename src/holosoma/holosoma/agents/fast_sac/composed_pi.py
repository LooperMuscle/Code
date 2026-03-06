from __future__ import annotations

import copy
import logging
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from holosoma.config_types.algo import ComposedPiConfig
from holosoma.agents.fast_sac import schedule as schedule_utils

logger = logging.getLogger(__name__)


def _build_mlp(
  input_dim: int,
  hidden_dims: list[int],
  output_dim: int,
  activation: str,
  use_layer_norm: bool,
  device: torch.device | str | None,
) -> nn.Sequential:
  layers: list[nn.Module] = []
  dims = [input_dim] + list(hidden_dims) + [output_dim]
  act_cls = getattr(nn, activation)
  for i in range(len(dims) - 1):
    layers.append(nn.Linear(dims[i], dims[i + 1], device=device))
    if i < len(dims) - 2:
      if use_layer_norm:
        layers.append(nn.LayerNorm(dims[i + 1], device=device))
      layers.append(act_cls())
  return nn.Sequential(*layers)


GATE_INPUT_MODE_IDS = {"full_obs": 0, "structured": 1, "phase_only": 2}
GATING_MODE_IDS = {"global": 0, "group2": 1}


@dataclass(frozen=True)
class GateObsLayout:
  num_feet: int
  phase_dim: int = 3
  error_dim: int = 4
  command_dim: int = 6
  fallback_dim: int = 1

  @property
  def contact_dim(self) -> int:
    return max(0, int(self.num_feet))

  def total_dim(self, *, include_fallback: bool = True) -> int:
    base = self.phase_dim + self.error_dim + self.contact_dim + self.command_dim
    return base + (self.fallback_dim if include_fallback else 0)

  def slices(self, *, include_fallback: bool = True) -> dict[str, slice]:
    idx = 0
    slices: dict[str, slice] = {}
    slices["phase"] = slice(idx, idx + self.phase_dim)
    idx += self.phase_dim
    slices["error"] = slice(idx, idx + self.error_dim)
    idx += self.error_dim
    slices["contact"] = slice(idx, idx + self.contact_dim)
    idx += self.contact_dim
    slices["command"] = slice(idx, idx + self.command_dim)
    idx += self.command_dim
    if include_fallback:
      slices["fallback"] = slice(idx, idx + self.fallback_dim)
    return slices


def _resolve_group2_joint_sets(
  group2_joint_sets: Sequence[Sequence[int]] | None,
  dof_names: Sequence[str] | None,
  lower_dof_names: Sequence[str] | None,
  upper_dof_names: Sequence[str] | None,
  num_actions: int,
) -> list[list[int]]:
  if group2_joint_sets:
    if len(group2_joint_sets) != 2:
      raise ValueError("group2_joint_sets must contain exactly 2 groups.")
    group0 = [int(idx) for idx in group2_joint_sets[0]]
    group1 = [int(idx) for idx in group2_joint_sets[1]]
    all_idx = group0 + group1
    if len(set(all_idx)) != len(all_idx):
      raise ValueError("group2_joint_sets contains duplicate indices.")
    if any(idx < 0 or idx >= num_actions for idx in all_idx):
      raise ValueError("group2_joint_sets contains out-of-range indices.")
    return [group0, group1]

  if dof_names and lower_dof_names and upper_dof_names:
    name_to_idx = {name: idx for idx, name in enumerate(dof_names)}
    group0 = [name_to_idx[name] for name in lower_dof_names if name in name_to_idx]
    group1 = [name_to_idx[name] for name in upper_dof_names if name in name_to_idx]
    leftover = [idx for idx in range(num_actions) if idx not in set(group0 + group1)]
    if leftover:
      group1.extend(leftover)
    if group0 and group1:
      return [group0, group1]
    logger.warning(
      "Falling back to action-index split for group2 gating (missing dof groups)."
    )

  split = num_actions // 2
  return [list(range(0, split)), list(range(split, num_actions))]


def _normalize_scale(
  scale: torch.Tensor,
  *,
  min_val: float,
  max_val: float,
  eps: float = 1e-6,
) -> torch.Tensor:
  scale = scale.clamp(min_val, max_val)
  mean = scale.mean(dim=-1, keepdim=True).clamp_min(eps)
  scale = scale / mean
  return scale.clamp(min_val, max_val)


def _build_semantic_scale_init(
  dof_names: Sequence[str] | None,
  num_primitives: int,
  config: ComposedPiConfig,
) -> torch.Tensor:
  if not dof_names:
    return torch.ones(num_primitives, 1)

  num_actions = len(dof_names)
  scale = torch.full(
    (num_primitives, num_actions),
    float(config.per_joint_scale_non_primary),
  )

  def _is(name: str, key: str) -> bool:
    return key in name

  # Keep the historical 4-expert behavior unchanged for backward compatibility.
  if num_primitives == 4:
    for j, raw_name in enumerate(dof_names):
      name = raw_name.lower()
      is_waist = _is(name, "waist") or _is(name, "torso")
      is_shoulder = _is(name, "shoulder")
      is_elbow = _is(name, "elbow")
      is_wrist = _is(name, "wrist")
      is_hip = _is(name, "hip")
      is_knee = _is(name, "knee")
      is_ankle = _is(name, "ankle")
      is_pitch = _is(name, "pitch")
      is_roll = _is(name, "roll")
      is_yaw = _is(name, "yaw")

      for p in range(num_primitives):
        val = float(config.per_joint_scale_non_primary)

        if p == 0:
          # stance/support: lateral + sagittal stability
          if is_waist:
            val = float(config.per_joint_scale_waist)
          elif (is_hip and is_roll) or (is_ankle and is_roll):
            val = float(config.per_joint_scale_primary)
          elif (is_hip and is_pitch) or is_knee or (is_ankle and is_pitch):
            val = float(config.per_joint_scale_primary)
          elif is_hip and is_yaw:
            val = float(config.per_joint_scale_secondary)
        elif p == 1:
          # swing/footplace: sagittal swing + yaw for foot placement
          if is_waist:
            val = float(config.per_joint_scale_waist)
          elif (is_hip and is_pitch) or is_knee or (is_ankle and is_pitch):
            val = float(config.per_joint_scale_primary)
          elif is_hip and is_yaw:
            val = float(config.per_joint_scale_secondary)
          elif (is_hip and is_roll) or (is_ankle and is_roll):
            val = float(config.per_joint_scale_secondary)
        elif p == 2:
          # upper expressive: shoulders/elbows/wrists
          if is_waist:
            val = float(config.per_joint_scale_waist)
          elif is_shoulder or is_elbow or is_wrist:
            val = float(config.per_joint_scale_primary)
          else:
            val = float(config.per_joint_scale_non_primary)
        else:
          # auxiliary compensation: mild emphasis on lateral leg control
          if is_waist:
            val = float(config.per_joint_scale_waist)
          elif (is_hip and is_roll) or (is_ankle and is_roll):
            val = float(config.per_joint_scale_secondary)
          elif is_hip and is_yaw:
            val = float(config.per_joint_scale_secondary)
          else:
            val = float(config.per_joint_scale_non_primary)

        scale[p, j] = val
    return scale

  # 3-expert semantic split: legs, trunk, arms.
  if num_primitives == 3:
    for j, raw_name in enumerate(dof_names):
      name = raw_name.lower()
      is_waist = _is(name, "waist") or _is(name, "torso")
      is_leg = any(k in name for k in ("hip", "knee", "ankle"))
      is_arm = any(k in name for k in ("shoulder", "elbow", "wrist"))

      if is_waist:
        major = "trunk"
      elif is_leg:
        major = "legs"
      elif is_arm:
        major = "arms"
      else:
        major = "trunk"

      roles = ["legs", "trunk", "arms"]
      for p, role in enumerate(roles):
        if is_waist:
          val = float(config.per_joint_scale_waist)
        elif role == major:
          val = float(config.per_joint_scale_primary)
        elif role == "trunk":
          # Keep trunk mildly involved for whole-body coordination.
          val = float(config.per_joint_scale_secondary)
        else:
          val = float(config.per_joint_scale_non_primary)
        scale[p, j] = val
    return scale

  # 5-expert semantic split: left_leg, right_leg, trunk, left_arm, right_arm.
  if num_primitives == 5:
    for j, raw_name in enumerate(dof_names):
      name = raw_name.lower()
      is_waist = _is(name, "waist") or _is(name, "torso")
      is_left = "left" in name
      is_right = "right" in name
      is_leg = any(k in name for k in ("hip", "knee", "ankle"))
      is_arm = any(k in name for k in ("shoulder", "elbow", "wrist"))

      if is_waist:
        major = "trunk"
      elif is_left and is_leg:
        major = "left_leg"
      elif is_right and is_leg:
        major = "right_leg"
      elif is_left and is_arm:
        major = "left_arm"
      elif is_right and is_arm:
        major = "right_arm"
      elif is_leg:
        major = "left_leg"
      elif is_arm:
        major = "left_arm"
      else:
        major = "trunk"

      roles = ["left_leg", "right_leg", "trunk", "left_arm", "right_arm"]
      for p, role in enumerate(roles):
        if is_waist:
          val = float(config.per_joint_scale_waist)
        elif role == major:
          val = float(config.per_joint_scale_primary)
        elif (
          role in ("left_leg", "right_leg") and major in ("left_leg", "right_leg")
        ) or (role in ("left_arm", "right_arm") and major in ("left_arm", "right_arm")):
          val = float(config.per_joint_scale_secondary)
        elif role == "trunk":
          val = float(config.per_joint_scale_secondary)
        else:
          val = float(config.per_joint_scale_non_primary)
        scale[p, j] = val
    return scale

  # Generic fallback for other expert counts: preserve stable behavior.
  for j, raw_name in enumerate(dof_names):
    name = raw_name.lower()
    for p in range(num_primitives):
      val = float(config.per_joint_scale_non_primary)
      if p == (j % num_primitives):
        val = float(config.per_joint_scale_primary)
      elif (p - 1) % num_primitives == (j % num_primitives) or (
        (p + 1) % num_primitives == (j % num_primitives)
      ):
        val = float(config.per_joint_scale_secondary)
      if "waist" in name or "torso" in name:
        val = max(val, float(config.per_joint_scale_waist))
      scale[p, j] = val

  return scale


def _scale_init_to_raw(scale_init: torch.Tensor, delta: float) -> torch.Tensor:
  if delta <= 0.0:
    return torch.zeros_like(scale_init)
  scaled = (scale_init - 1.0) / float(delta)
  scaled = scaled.clamp(-0.999, 0.999)
  return torch.atanh(scaled)


def _build_expert_joint_mask(
  *,
  dof_names: Sequence[str] | None,
  num_primitives: int,
  num_actions: int,
  device: torch.device | str | None,
) -> torch.Tensor:
  """Build hard expert-to-joint assignment mask with shape [K, A]."""
  groups: list[list[int]] = [[] for _ in range(num_primitives)]

  if num_primitives in (3, 4, 5) and dof_names and len(dof_names) == num_actions:
    roles_3 = ["legs", "trunk", "arms"]
    roles_4 = ["left_leg", "right_leg", "trunk", "arms"]
    roles_5 = ["left_leg", "right_leg", "trunk", "left_arm", "right_arm"]
    if num_primitives == 3:
      roles = roles_3
    elif num_primitives == 4:
      roles = roles_4
    else:
      roles = roles_5

    for j, raw_name in enumerate(dof_names):
      name = raw_name.lower()
      is_left = "left" in name
      is_right = "right" in name
      is_leg = any(k in name for k in ("hip", "knee", "ankle"))
      is_arm = any(k in name for k in ("shoulder", "elbow", "wrist"))
      if num_primitives == 3 and is_leg:
        major = "legs"
      elif is_left and is_leg:
        major = "left_leg"
      elif is_right and is_leg:
        major = "right_leg"
      elif any(k in name for k in ("waist", "torso")):
        major = "trunk"
      elif is_arm and num_primitives == 5 and is_left:
        major = "left_arm"
      elif is_arm and num_primitives == 5 and is_right:
        major = "right_arm"
      elif is_arm:
        major = "arms"
      else:
        major = "trunk"
      p = roles.index(major) if major in roles else roles.index("trunk")
      groups[p].append(j)

    if all(len(g) > 0 for g in groups):
      mask = torch.zeros(
        (num_primitives, num_actions), dtype=torch.float32, device=device
      )
      for p, idxs in enumerate(groups):
        mask[p, idxs] = 1.0
      return mask

  # Fallback: deterministic round-robin split by action index.
  groups = [[] for _ in range(num_primitives)]
  for j in range(num_actions):
    groups[j % num_primitives].append(j)
  mask = torch.zeros((num_primitives, num_actions), dtype=torch.float32, device=device)
  for p, idxs in enumerate(groups):
    if idxs:
      mask[p, idxs] = 1.0
  return mask


class PrimitiveMLP(nn.Module):
  def __init__(
    self,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    activation: str,
    use_layer_norm: bool,
    device: torch.device | str | None,
  ):
    super().__init__()
    act_cls = getattr(nn, activation)
    hidden_dims = [hidden_dim, hidden_dim // 2, max(1, hidden_dim // 4)]
    layers: list[nn.Module] = []
    in_dim = input_dim
    for h in hidden_dims:
      layers.append(nn.Linear(in_dim, h, device=device))
      if use_layer_norm:
        layers.append(nn.LayerNorm(h, device=device))
      layers.append(act_cls())
      in_dim = h
    layers.append(nn.Linear(in_dim, output_dim, device=device))
    self.net = nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)


@dataclass
class ComposedPiScheduleState:
  alpha: torch.Tensor
  tau: float
  beta: float
  gate_lb_weight: float
  allow_top_k: bool
  scale_ramp: float = 1.0
  scale_frozen: bool = False


class ComposedPiCore(nn.Module):
  def __init__(
    self,
    input_dim: int,
    config: ComposedPiConfig,
    device: torch.device | str | None = None,
    gate_input_dim: int | None = None,
  ):
    super().__init__()
    self.config = config
    self.num_primitives = config.num_primitives
    self.device = device
    if config.gate_input_mode not in GATE_INPUT_MODE_IDS:
      raise ValueError(f"Invalid gate_input_mode: {config.gate_input_mode}")
    if config.gating_mode not in GATING_MODE_IDS:
      raise ValueError(f"Invalid gating_mode: {config.gating_mode}")
    self.gate_input_mode = config.gate_input_mode
    self.gating_mode = config.gating_mode
    self.num_groups = 2 if self.gating_mode == "group2" else 1
    self._use_cortex = bool(self.config.advanced_enabled and self.config.enable_cortex)
    self.cortex: nn.Module | None = None
    self.adapter: nn.Module | None = None
    self.adapters: nn.ModuleList | None = None
    self.cortex_output_dim = config.cortex_output_dim
    if self._use_cortex:
      self.cortex = _build_mlp(
        input_dim=input_dim,
        hidden_dims=config.cortex_hidden_dims,
        output_dim=config.cortex_output_dim,
        activation=config.activation,
        use_layer_norm=config.use_layer_norm,
        device=device,
      )
      self.adapters = nn.ModuleList(
        [
          _build_mlp(
            input_dim=config.cortex_output_dim,
            hidden_dims=config.adapter_hidden_dims,
            output_dim=config.adapter_output_dim,
            activation=config.activation,
            use_layer_norm=config.use_layer_norm,
            device=device,
          )
          for _ in range(self.num_primitives)
        ]
      )
    else:
      self.adapter = _build_mlp(
        input_dim=input_dim,
        hidden_dims=config.adapter_hidden_dims,
        output_dim=config.adapter_output_dim,
        activation=config.activation,
        use_layer_norm=config.use_layer_norm,
        device=device,
      )
    primitive_out_dim = config.primitive_output_dim or max(
      1, config.primitive_hidden_dim // 4
    )
    self.primitive_out_dim = primitive_out_dim
    self.primitives = nn.ModuleList(
      [
        PrimitiveMLP(
          input_dim=config.adapter_output_dim,
          hidden_dim=config.primitive_hidden_dim,
          output_dim=primitive_out_dim,
          activation=config.activation,
          use_layer_norm=config.use_layer_norm,
          device=device,
        )
        for _ in range(self.num_primitives)
      ]
    )
    self._output_scale: nn.Parameter | None = None
    self._output_scale_min = 0.25
    self._output_scale_max = 4.0
    if self.config.enable_output_scale_align:
      self._output_scale = nn.Parameter(
        torch.ones(self.num_primitives, 1, device=device)
      )
    default_gate_dim = (
      config.cortex_output_dim if self._use_cortex else config.adapter_output_dim
    )
    self.gate_input_dim = gate_input_dim or default_gate_dim
    self.gate = _build_mlp(
      input_dim=self.gate_input_dim,
      hidden_dims=config.gate_hidden_dims,
      output_dim=self.num_primitives * self.num_groups,
      activation=config.activation,
      use_layer_norm=False,
      device=device,
    )
    self.cross_adapter = _build_mlp(
      input_dim=primitive_out_dim,
      hidden_dims=[],
      output_dim=primitive_out_dim,
      activation=config.activation,
      use_layer_norm=False,
      device=device,
    )
    self._schedule_state = ComposedPiScheduleState(
      alpha=torch.ones(self.num_primitives, device=device),
      tau=config.tau,
      beta=config.beta,
      gate_lb_weight=0.0,
      allow_top_k=False,
      scale_ramp=1.0,
      scale_frozen=False,
    )
    self._gate_frozen = False
    self._last_gate_weights: torch.Tensor | None = None
    self._last_group_gate_weights: torch.Tensor | None = None
    self._last_gate_input: torch.Tensor | None = None
    self._last_primitives: torch.Tensor | None = None
    self._prev_gate_weights: torch.Tensor | None = None
    self._prev_top1_idx: torch.Tensor | None = None
    self._switch_rate_window: deque[float] = deque(maxlen=100)
    self._gate_smooth_factor = 0.5
    self._last_metrics: dict[str, float] = {}

  def set_schedule(self, step: int, total_steps: int) -> None:
    if self.config.primitive_start_fractions:
      if len(self.config.primitive_start_fractions) != self.num_primitives:
        raise ValueError(
          "primitive_start_fractions must match num_primitives "
          f"({len(self.config.primitive_start_fractions)} vs {self.num_primitives})."
        )
      start_fractions = self.config.primitive_start_fractions
    else:
      start_fractions = [0.0] * self.num_primitives

    alpha_vals = []
    for _idx, frac in enumerate(start_fractions):
      adj_step, adj_total = schedule_utils.offset_step(step, total_steps, frac)
      if self.config.use_alpha_schedule:
        alpha_val = schedule_utils.alpha_schedule(adj_step, adj_total, is_base=False)
      else:
        alpha_val = self.config.alpha
      alpha_vals.append(alpha_val)

    tau = (
      schedule_utils.tau_schedule(step, total_steps)
      if self.config.use_tau_schedule
      else self.config.tau
    )
    beta = (
      schedule_utils.beta_schedule(step, total_steps)
      if self.config.use_beta_schedule
      else self.config.beta
    )
    if (
      self.config.advanced_enabled
      and self.config.use_gate_lb
      and self.config.gate_lb_coef > 0.0
    ):
      gate_lb_weight = float(self.config.gate_lb_constant)
    else:
      gate_lb_weight = schedule_utils.gate_lb_weight(step, total_steps)
    allow_top_k = schedule_utils.allow_top_k(step, total_steps)
    if self.config.advanced_enabled and self.config.gate_tau_min > 0.0:
      tau = max(tau, float(self.config.gate_tau_min))

    if total_steps <= 0:
      progress = 1.0
    else:
      progress = min(1.0, max(0.0, step / float(total_steps)))
    freeze_frac = min(1.0, max(0.0, float(self.config.per_joint_scale_freeze_fraction)))
    ramp_frac = min(1.0, max(0.0, float(self.config.per_joint_scale_ramp_fraction)))
    if self.config.advanced_enabled and self.config.enable_per_joint_scale:
      if progress < freeze_frac:
        scale_ramp = 0.0
      elif ramp_frac <= 0.0:
        scale_ramp = 1.0
      else:
        scale_ramp = min(1.0, (progress - freeze_frac) / ramp_frac)
      scale_frozen = scale_ramp <= 0.0
    else:
      scale_ramp = 1.0
      scale_frozen = False

    self._schedule_state = ComposedPiScheduleState(
      alpha=torch.tensor(alpha_vals, device=self.device),
      tau=tau,
      beta=beta,
      gate_lb_weight=gate_lb_weight,
      allow_top_k=allow_top_k,
      scale_ramp=scale_ramp,
      scale_frozen=scale_frozen,
    )

  def set_schedule_from_auto_stage(
    self,
    *,
    alpha: float,
    tau: float,
    beta: float,
    gate_lb_weight: float,
    allow_top_k: bool,
    per_joint_scale_active: bool,
    per_joint_scale_frozen: bool,
  ) -> None:
    """Set schedule state directly from AutoStageScheduler values.

    This bypasses the fraction-based schedule functions and uses
    the values provided by the auto-stage scheduler.
    """
    # For alpha, we use the same value for all primitives
    alpha_vals = [alpha] * self.num_primitives

    # Scale ramp logic based on per_joint_scale_active/frozen
    if self.config.advanced_enabled and self.config.enable_per_joint_scale:
      if per_joint_scale_frozen:
        scale_ramp = 0.0
        scale_frozen = True
      elif per_joint_scale_active:
        scale_ramp = 1.0
        scale_frozen = False
      else:
        scale_ramp = 0.0
        scale_frozen = True
    else:
      scale_ramp = 1.0
      scale_frozen = False

    self._schedule_state = ComposedPiScheduleState(
      alpha=torch.tensor(alpha_vals, device=self.device),
      tau=tau,
      beta=beta,
      gate_lb_weight=gate_lb_weight,
      allow_top_k=allow_top_k,
      scale_ramp=scale_ramp,
      scale_frozen=scale_frozen,
    )

  def _compute_gate_weights(self, gate_logits: torch.Tensor) -> torch.Tensor:
    if self._gate_frozen or self.config.fixed_uniform_gate or not self.config.use_gate:
      shape = (*gate_logits.shape[:-1], self.num_primitives)
      return torch.full(
        shape, 1.0 / float(self.num_primitives), device=gate_logits.device
      )

    tau = max(self._schedule_state.tau, 1e-6)
    weights = F.softmax(gate_logits / tau, dim=-1)

    if self.config.top_k > 0 and self._schedule_state.allow_top_k:
      top_k = min(self.config.top_k, self.num_primitives)
      _, top_idx = torch.topk(weights, k=top_k, dim=-1)
      mask = torch.zeros_like(weights).scatter_(-1, top_idx, 1.0)
      weights = weights * mask
      weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
    return weights

  def _apply_gate_temporal_smoothness(self, weights: torch.Tensor) -> torch.Tensor:
    if not self.config.enable_gate_temporal_smoothness:
      return weights
    if (
      self._prev_gate_weights is None or self._prev_gate_weights.shape != weights.shape
    ):
      return weights
    prev = self._prev_gate_weights.detach()
    return prev * self._gate_smooth_factor + weights * (1.0 - self._gate_smooth_factor)

  def _apply_weight_floor(self, weights: torch.Tensor) -> torch.Tensor:
    if not self.config.advanced_enabled:
      return weights
    eps = float(self.config.gate_softmax_floor_eps)
    if eps <= 0.0:
      return weights
    floor = eps / float(self.num_primitives)
    return weights * (1.0 - eps) + floor

  def _update_metrics(self, weights: torch.Tensor, cross_ratio: torch.Tensor) -> None:
    if torch.onnx.is_in_onnx_export():
      return
    if weights.dim() == 3:
      group_weights = weights.detach()
      weights_detached = group_weights.mean(dim=1)
    else:
      group_weights = None
      weights_detached = weights.detach()

    entropy = -(weights_detached * (weights_detached + 1e-8).log()).sum(dim=-1).mean()
    effective_k = (1.0 / (weights_detached.pow(2).sum(dim=-1) + 1e-8)).mean()
    primitive_means = weights_detached.mean(dim=0)

    if self._prev_gate_weights is None:
      gate_dw_l1 = torch.tensor(0.0, device=weights_detached.device)
    else:
      prev = self._prev_gate_weights
      prev_mean = prev.mean(dim=0) if prev.dim() > 1 else prev
      if prev_mean.dim() > 1:
        prev_mean = prev_mean.mean(dim=0)
      if prev_mean.device != primitive_means.device:
        prev_mean = prev_mean.to(primitive_means.device)
      gate_dw_l1 = (primitive_means - prev_mean).abs().mean()

    top1_idx = weights_detached.argmax(dim=-1)
    top1_counts = torch.bincount(top1_idx, minlength=self.num_primitives).float()
    top1_fracs = top1_counts / max(1, weights_detached.shape[0])
    if self._prev_top1_idx is None or self._prev_top1_idx.shape != top1_idx.shape:
      switch_rate = torch.tensor(0.0, device=weights_detached.device)
    else:
      switch_rate = (top1_idx != self._prev_top1_idx).float().mean()
    self._switch_rate_window.append(float(switch_rate.item()))
    switch_rate_avg = sum(self._switch_rate_window) / max(
      1, len(self._switch_rate_window)
    )
    self._prev_top1_idx = top1_idx.detach()

    self._last_metrics = {
      "gate_entropy_mean": entropy.item(),
      "gate_effective_k": effective_k.item(),
      "gate_entropy_global": entropy.item(),
      "gate_effective_k_global": effective_k.item(),
      "gate_dw_l1": gate_dw_l1.item(),
      "gate_switch_rate_top1": switch_rate_avg,
      "gate_input_mode_id": float(GATE_INPUT_MODE_IDS[self.gate_input_mode]),
      "gate_gating_mode_id": float(GATING_MODE_IDS[self.gating_mode]),
      "gate_frozen": float(self._gate_frozen),
      "cross_ratio": cross_ratio.mean().item(),
      "tau": float(self._schedule_state.tau),
      "beta": float(self._schedule_state.beta),
    }
    for i, val in enumerate(primitive_means):
      self._last_metrics[f"primitive_weight_mean_{i}"] = val.item()
    for i, val in enumerate(top1_fracs):
      self._last_metrics[f"top1_fraction_per_expert_{i}"] = float(val.item())
    for i, val in enumerate(self._schedule_state.alpha):
      self._last_metrics[f"alpha_p_{i}"] = float(val.item())

    if group_weights is not None:
      for g in range(group_weights.shape[1]):
        w_g = group_weights[:, g, :]
        entropy_g = -(w_g * (w_g + 1e-8).log()).sum(dim=-1).mean()
        effective_k_g = (1.0 / (w_g.pow(2).sum(dim=-1) + 1e-8)).mean()
        self._last_metrics[f"group_entropy_{g}"] = entropy_g.item()
        self._last_metrics[f"group_effective_k_{g}"] = effective_k_g.item()
        top1_g = w_g.argmax(dim=-1)
        top1_counts_g = torch.bincount(top1_g, minlength=self.num_primitives).float()
        top1_fracs_g = top1_counts_g / max(1, w_g.shape[0])
        for i, val in enumerate(top1_fracs_g):
          self._last_metrics[f"group_top1_fraction_{g}_{i}"] = float(val.item())

    self._prev_gate_weights = weights.detach()

  def _forward_impl(
    self, obs: torch.Tensor, gate_obs: torch.Tensor | None
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = obs.shape[0]
    if self._use_cortex:
      cortex_out = self.cortex(obs) if self.cortex is not None else obs
      adapter_outs = (
        [adapter(cortex_out) for adapter in self.adapters]
        if self.adapters is not None
        else []
      )
      gate_full_input = cortex_out
    else:
      adapter_out = self.adapter(obs) if self.adapter is not None else obs
      adapter_outs = [adapter_out for _ in range(self.num_primitives)]
      gate_full_input = adapter_out

    primitive_outs = [
      primitive(adapter_outs[i]) for i, primitive in enumerate(self.primitives)
    ]
    h = torch.stack(primitive_outs, dim=1)

    alpha = self._schedule_state.alpha.to(h.device).view(1, -1, 1)
    h = h * alpha
    if self._output_scale is not None:
      scale = self._output_scale.clamp(
        self._output_scale_min, self._output_scale_max
      ).view(1, -1, 1)
      h = h * scale

    if self.config.fixed_uniform_gate or not self.config.use_gate:
      gate_logits = torch.zeros(
        (batch_size, self.num_groups, self.num_primitives)
        if self.num_groups > 1
        else (batch_size, self.num_primitives),
        device=gate_full_input.device,
      )
      gate_input = None
    else:
      if self.gate_input_mode == "full_obs":
        gate_input = gate_full_input
      else:
        if gate_obs is None:
          raise ValueError(
            "gate_obs is required for structured or phase-only gate input."
          )
        gate_input = gate_obs
      gate_logits = self.gate(gate_input)

    if self.num_groups > 1 and gate_logits.dim() == 2:
      gate_logits = gate_logits.view(batch_size, self.num_groups, self.num_primitives)

    weights = self._compute_gate_weights(gate_logits)
    weights = self._apply_gate_temporal_smoothness(weights)
    weights = self._apply_weight_floor(weights)

    if weights.dim() == 3:
      global_weights = weights.mean(dim=1)
      self._last_group_gate_weights = weights.detach()
    else:
      global_weights = weights
      self._last_group_gate_weights = None

    self._last_gate_weights = global_weights.detach()
    self._last_gate_input = gate_input.detach() if gate_input is not None else None

    if self.config.use_cross:
      cross_context = torch.einsum("bk,bkh->bh", global_weights, h)
      cross = self.cross_adapter(cross_context).unsqueeze(1).expand_as(h)
      cross = cross * global_weights.unsqueeze(-1)
      h_cross = h + self._schedule_state.beta * cross
      delta = h_cross - h
      cross_ratio = delta.norm(dim=-1).mean(dim=-1) / (
        h.norm(dim=-1).mean(dim=-1) + 1e-8
      )
    else:
      h_cross = h
      cross_ratio = torch.zeros((h.shape[0],), device=h.device)

    self._last_primitives = h_cross.detach()
    self._update_metrics(weights, cross_ratio)
    return h_cross, weights, global_weights

  def forward(
    self, obs: torch.Tensor, gate_obs: torch.Tensor | None = None
  ) -> torch.Tensor:
    h_cross, _, global_weights = self._forward_impl(obs, gate_obs)
    combined = torch.sum(global_weights.unsqueeze(-1) * h_cross, dim=1)
    return combined

  def forward_with_primitives(
    self, obs: torch.Tensor, gate_obs: torch.Tensor | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    h_cross, weights, _ = self._forward_impl(obs, gate_obs)
    return h_cross, weights

  def get_gate_lb_term(self) -> tuple[torch.Tensor, dict[str, float]]:
    device = (
      self._last_gate_weights.device
      if self._last_gate_weights is not None
      else self.device
    )
    if not self.config.use_gate_lb or self.config.gate_lb_coef <= 0.0:
      return torch.tensor(0.0, device=device), {
        "gate_lb_weight": 0.0,
        "gate_lb_raw": 0.0,
      }
    if self._last_gate_weights is None:
      return torch.tensor(0.0, device=device), {
        "gate_lb_weight": 0.0,
        "gate_lb_raw": 0.0,
      }

    w_mean = self._last_gate_weights.mean(dim=0).clamp_min(1e-8)
    uniform = 1.0 / float(self.num_primitives)
    kl = (w_mean * (w_mean / uniform).log()).sum()
    weight = self._schedule_state.gate_lb_weight
    term = self.config.gate_lb_coef * weight * kl
    return term, {"gate_lb_weight": float(weight), "gate_lb_raw": kl.detach().item()}

  def get_last_primitives(self) -> torch.Tensor | None:
    return self._last_primitives

  def get_last_gate_input(self) -> torch.Tensor | None:
    return self._last_gate_input

  def get_last_gate_weights(self) -> torch.Tensor | None:
    return self._last_gate_weights

  def get_last_group_gate_weights(self) -> torch.Tensor | None:
    return self._last_group_gate_weights

  def set_gate_frozen(self, frozen: bool) -> None:
    self._gate_frozen = bool(frozen)

  def is_gate_frozen(self) -> bool:
    return bool(self._gate_frozen)

  def is_scale_frozen(self) -> bool:
    return bool(self._schedule_state.scale_frozen)

  def get_scale_ramp(self) -> float:
    return float(self._schedule_state.scale_ramp)

  def get_logging_metrics(self) -> dict[str, dict[str, float]]:
    if not self._last_metrics:
      return {}
    gate_metrics = {
      "gate_entropy_mean": self._last_metrics["gate_entropy_mean"],
      "gate_effective_k": self._last_metrics["gate_effective_k"],
      "gate_dw_l1": self._last_metrics["gate_dw_l1"],
      "entropy_global": self._last_metrics["gate_entropy_global"],
      "effective_k_global": self._last_metrics["gate_effective_k_global"],
      "switch_rate_top1": self._last_metrics["gate_switch_rate_top1"],
      "input_mode_id": self._last_metrics["gate_input_mode_id"],
      "gating_mode_id": self._last_metrics["gate_gating_mode_id"],
      "gate_frozen": self._last_metrics["gate_frozen"],
    }
    for key, val in self._last_metrics.items():
      if key.startswith("primitive_weight_mean_"):
        gate_metrics[key] = val
      if key.startswith("top1_fraction_per_expert_"):
        gate_metrics[key] = val
      if key.startswith("group_entropy_"):
        gate_metrics[key] = val
      if key.startswith("group_effective_k_"):
        gate_metrics[key] = val
      if key.startswith("group_top1_fraction_"):
        gate_metrics[key] = val

    schedule_metrics = {
      "tau": self._last_metrics["tau"],
      "beta": self._last_metrics["beta"],
    }
    for key, val in self._last_metrics.items():
      if key.startswith("alpha_p_"):
        schedule_metrics[key] = val

    cross_metrics = {"cross_ratio": self._last_metrics["cross_ratio"]}
    return {"Gate": gate_metrics, "Schedule": schedule_metrics, "Cross": cross_metrics}


class FastSACComposedPiActor(nn.Module):
  def __init__(
    self,
    obs_indices: dict[str, dict[str, int]],
    obs_keys: list[str],
    n_act: int,
    num_envs: int,
    hidden_dim: int,
    log_std_max: float,
    log_std_min: float,
    use_tanh: bool = True,
    use_layer_norm: bool = True,
    device: torch.device | str | None = None,
    action_scale: torch.Tensor | None = None,
    action_bias: torch.Tensor | None = None,
    encoder_obs_key: str | None = None,
    encoder_obs_shape: tuple[int, int, int] | None = None,
    composed_pi: ComposedPiConfig | None = None,
    dof_names: list[str] | None = None,
    lower_dof_names: list[str] | None = None,
    upper_dof_names: list[str] | None = None,
    num_feet: int | None = None,
  ):
    super().__init__()
    self.obs_indices = obs_indices
    self.obs_keys = obs_keys
    self.n_act = n_act
    self.num_actions = n_act
    self.log_std_max = log_std_max
    self.log_std_min = log_std_min
    self.use_tanh = use_tanh
    self.n_envs = num_envs
    self.device = device
    self.hidden_dim = hidden_dim
    self.use_layer_norm = use_layer_norm
    self.encoder_obs_key = encoder_obs_key
    self.encoder_obs_shape = encoder_obs_shape
    self.config = composed_pi or ComposedPiConfig()
    self._gate_obs_key = "gate_obs"
    self._expert_obs_key = "expert_obs"
    self._gate_obs_layout: GateObsLayout | None = None
    self._gate_obs_expected_dim: int | None = None
    self._gate_input_logged = False
    self._last_structured_metrics: dict[str, float] = {}
    self._last_contact_metrics: dict[str, float] = {}
    self._last_action: torch.Tensor | None = None
    self._last_action_mean: torch.Tensor | None = None
    self._last_expert_actions: torch.Tensor | None = None
    self._last_expert_contrib: torch.Tensor | None = None
    self._expert_actions_for_loss: torch.Tensor | None = None
    self._last_expert_loss: float | None = None
    self._last_expert_loss_weighted: float | None = None
    self._last_expert_diversity: float | None = None
    self._last_per_joint_scale: torch.Tensor | None = None
    self._per_joint_scale_raw: nn.Parameter | None = None
    self._per_joint_scale_frozen = False
    self._phase_reg_enabled = bool(
      self.config.advanced_enabled and getattr(self.config, "phase_reg_enable", False)
    )
    self._phase_reg_bins = max(1, int(getattr(self.config, "phase_reg_bins", 16)))
    self._phase_reg_ema_beta = float(getattr(self.config, "phase_reg_ema_beta", 0.1))
    self._last_phase_phi: torch.Tensor | None = None
    self._last_gate_weights_raw: torch.Tensor | None = None
    self._last_phase_reg_loss: float | None = None
    self._last_phase_reg_weight: float = 0.0
    self._per_joint_scale_enabled = bool(
      self.config.advanced_enabled and self.config.enable_per_joint_scale
    )
    self._expert_loss_enabled = bool(
      self.config.advanced_enabled and self.config.enable_expert_loss
    )
    self._expert_joint_mask_enabled = bool(
      self.config.advanced_enabled
      and getattr(self.config, "expert_joint_mask_enable", False)
    )
    self._expert_loss_weights: torch.Tensor | None = None
    # group2 indices registered below

    if self.config.gate_input_mode != "full_obs":
      if self._gate_obs_key not in self.obs_indices:
        raise ValueError(
          "gate_obs is required in obs_keys for structured or phase-only gating."
        )
      self.primitive_obs_keys = [
        key
        for key in self.obs_keys
        if key not in {self._gate_obs_key, self._expert_obs_key}
      ]
    else:
      self.primitive_obs_keys = [
        key for key in self.obs_keys if key != self._expert_obs_key
      ]

    gate_input_dim = None
    if self.config.gate_input_mode != "full_obs":
      layout = GateObsLayout(num_feet=num_feet or 0)
      self._gate_obs_layout = layout
      self._gate_obs_expected_dim = layout.total_dim(include_fallback=True)
      if self.config.gate_input_mode == "phase_only":
        gate_input_dim = layout.phase_dim
      else:
        gate_input_dim = layout.total_dim(include_fallback=False)

    n_obs = sum(
      self.obs_indices[obs_key]["size"] for obs_key in self.primitive_obs_keys
    )
    self.core = ComposedPiCore(
      input_dim=n_obs, config=self.config, device=device, gate_input_dim=gate_input_dim
    )

    if self._phase_reg_enabled:
      if hasattr(self, "_phase_reg_mean"):
        delattr(self, "_phase_reg_mean")
      if hasattr(self, "_phase_reg_counts"):
        delattr(self, "_phase_reg_counts")
      self.register_buffer(
        "_phase_reg_mean",
        torch.zeros(self._phase_reg_bins, self.config.num_primitives, device=device),
      )
      self.register_buffer(
        "_phase_reg_counts",
        torch.zeros(self._phase_reg_bins, device=device),
      )
    else:
      self._phase_reg_mean = None
      self._phase_reg_counts = None

    if self._per_joint_scale_enabled:
      fallback_uniform = False
      if self.config.per_joint_scale_init_mode == "uniform":
        scale_init = torch.ones(self.config.num_primitives, self.n_act)
      else:
        scale_init = _build_semantic_scale_init(
          dof_names, self.config.num_primitives, self.config
        )
        if scale_init.numel() == 1:
          scale_init = torch.ones(self.config.num_primitives, self.n_act)
          fallback_uniform = True
      if scale_init.shape != (self.config.num_primitives, self.n_act):
        raise ValueError(
          "per-joint scale init shape mismatch: "
          f"expected {(self.config.num_primitives, self.n_act)}, got {scale_init.shape}."
        )
      scale_init = _normalize_scale(
        scale_init,
        min_val=self.config.per_joint_scale_min,
        max_val=self.config.per_joint_scale_max,
      )
      raw_init = _scale_init_to_raw(scale_init, self.config.per_joint_scale_delta)
      self._per_joint_scale_raw = nn.Parameter(raw_init.to(device))
      logger.info(
        "ComposedPi per-joint scale initialized with mode=%s (advanced).",
        self.config.per_joint_scale_init_mode,
      )
      if fallback_uniform:
        logger.warning(
          "ComposedPi per-joint scale semantic init fallback to uniform (missing dof names)."
        )

    if self._expert_loss_enabled:
      loss_weights = _build_semantic_scale_init(
        dof_names, self.config.num_primitives, self.config
      )
      if loss_weights.numel() == 1:
        loss_weights = torch.ones(self.config.num_primitives, self.n_act)
      if loss_weights.shape != (self.config.num_primitives, self.n_act):
        logger.warning("Expert loss weight init fallback to uniform (shape mismatch).")
        loss_weights = torch.ones(self.config.num_primitives, self.n_act)
      loss_weights = _normalize_scale(
        loss_weights,
        min_val=self.config.per_joint_scale_min,
        max_val=self.config.per_joint_scale_max,
      )
      loss_weights = loss_weights / loss_weights.sum(dim=-1, keepdim=True).clamp_min(
        1e-6
      )
      if hasattr(self, "_expert_loss_weights"):
        delattr(self, "_expert_loss_weights")
      self.register_buffer("_expert_loss_weights", loss_weights.to(device))

    group_sets = _resolve_group2_joint_sets(
      self.config.group2_joint_sets, dof_names, lower_dof_names, upper_dof_names, n_act
    )
    self.register_buffer(
      "_group2_idx0", torch.tensor(group_sets[0], device=device, dtype=torch.long)
    )
    self.register_buffer(
      "_group2_idx1", torch.tensor(group_sets[1], device=device, dtype=torch.long)
    )
    group2_mask0 = torch.zeros(self.n_act, device=device, dtype=torch.float32)
    group2_mask0[self._group2_idx0] = 1.0
    group2_mask1 = torch.zeros(self.n_act, device=device, dtype=torch.float32)
    group2_mask1[self._group2_idx1] = 1.0
    self.register_buffer("_group2_mask0", group2_mask0)
    self.register_buffer("_group2_mask1", group2_mask1)
    if self._expert_joint_mask_enabled:
      if hasattr(self, "_expert_joint_mask"):
        delattr(self, "_expert_joint_mask")
      mask = _build_expert_joint_mask(
        dof_names=dof_names,
        num_primitives=self.config.num_primitives,
        num_actions=self.n_act,
        device=device,
      )
      self.register_buffer("_expert_joint_mask", mask)
      logger.info("ComposedPi hard expert-joint mask enabled.")
    else:
      self._expert_joint_mask = None

    if action_scale is not None:
      self.register_buffer("action_scale", action_scale.to(device))
    else:
      self.register_buffer("action_scale", torch.ones(n_act, device=device))

    if action_bias is not None:
      self.register_buffer("action_bias", action_bias.to(device))
    else:
      self.register_buffer("action_bias", torch.zeros(n_act, device=device))

    self._use_per_expert_heads = bool(
      self.config.advanced_enabled and self.config.enable_per_expert_heads
    )
    if self._use_per_expert_heads:
      self.mu_heads = nn.ModuleList(
        [
          nn.Linear(self.core.primitive_out_dim, self.n_act, device=self.device)
          for _ in range(self.config.num_primitives)
        ]
      )
      self.logstd_heads = nn.ModuleList(
        [
          nn.Linear(self.core.primitive_out_dim, self.n_act, device=self.device)
          for _ in range(self.config.num_primitives)
        ]
      )
      for head in self.mu_heads:
        nn.init.constant_(head.weight, 0.0)
        nn.init.constant_(head.bias, 0.0)
      for head in self.logstd_heads:
        nn.init.constant_(head.weight, 0.0)
        nn.init.constant_(head.bias, 0.0)
    else:
      self.fc_mu = nn.Sequential(
        nn.Linear(self.core.primitive_out_dim, self.n_act, device=self.device)
      )
      self.fc_logstd = nn.Linear(
        self.core.primitive_out_dim, self.n_act, device=self.device
      )
      nn.init.constant_(self.fc_mu[0].weight, 0.0)
      nn.init.constant_(self.fc_mu[0].bias, 0.0)
      nn.init.constant_(self.fc_logstd.weight, 0.0)
      nn.init.constant_(self.fc_logstd.bias, 0.0)

  def set_schedule(self, step: int, total_steps: int) -> None:
    self.core.set_schedule(step, total_steps)
    if self._per_joint_scale_enabled:
      self._per_joint_scale_frozen = self.core.is_scale_frozen()

  def set_schedule_from_auto_stage(
    self,
    *,
    alpha: float,
    tau: float,
    beta: float,
    gate_lb_weight: float,
    allow_top_k: bool,
    per_joint_scale_active: bool,
    per_joint_scale_frozen: bool,
  ) -> None:
    """Set schedule from AutoStageScheduler values."""
    self.core.set_schedule_from_auto_stage(
      alpha=alpha,
      tau=tau,
      beta=beta,
      gate_lb_weight=gate_lb_weight,
      allow_top_k=allow_top_k,
      per_joint_scale_active=per_joint_scale_active,
      per_joint_scale_frozen=per_joint_scale_frozen,
    )
    if self._per_joint_scale_enabled:
      self._per_joint_scale_frozen = self.core.is_scale_frozen()

  def process_obs(self, obs: torch.Tensor, obs_keys: Sequence[str]) -> torch.Tensor:
    return torch.cat(
      [
        obs[..., self.obs_indices[obs_key]["start"] : self.obs_indices[obs_key]["end"]]
        for obs_key in obs_keys
      ],
      -1,
    )

  def _build_gate_input_and_metrics(self, gate_obs: torch.Tensor) -> torch.Tensor:
    if self._gate_obs_layout is None or self._gate_obs_expected_dim is None:
      raise ValueError("gate_obs layout is not configured.")
    if not torch.onnx.is_in_onnx_export():
      if gate_obs.shape[-1] != self._gate_obs_expected_dim:
        raise ValueError(
          f"gate_obs dim mismatch: expected {self._gate_obs_expected_dim}, got {gate_obs.shape[-1]}"
        )
    slices = self._gate_obs_layout.slices(include_fallback=True)
    phase = gate_obs[..., slices["phase"]]
    error = gate_obs[..., slices["error"]]
    contact = gate_obs[..., slices["contact"]]
    command = gate_obs[..., slices["command"]]
    fallback = gate_obs[..., slices.get("fallback", slice(0, 0))]

    if not torch.onnx.is_in_onnx_export():
      phi = phase[..., 2] if phase.shape[-1] >= 3 else phase.mean(dim=-1)
      self._last_phase_phi = phi.detach()
      self._last_structured_metrics = {
        "phi_mean": float(phi.mean().item()),
        "phi_fallback_rate": float(fallback.mean().item())
        if fallback.numel() > 0
        else 0.0,
        "error_pos_mean": float(error[..., 0].mean().item())
        if error.shape[-1] > 0
        else 0.0,
        "error_orient_mean": float(error[..., 1].mean().item())
        if error.shape[-1] > 1
        else 0.0,
        "error_lin_vel_mean": float(error[..., 2].mean().item())
        if error.shape[-1] > 2
        else 0.0,
        "error_ang_vel_mean": float(error[..., 3].mean().item())
        if error.shape[-1] > 3
        else 0.0,
      }
      self._last_contact_metrics = {}
      for idx in range(contact.shape[-1]):
        self._last_contact_metrics[f"feet_contact_rate_{idx}"] = float(
          contact[..., idx].mean().item()
        )
    else:
      self._last_structured_metrics = {}
      self._last_contact_metrics = {}

    if self.config.gate_input_mode == "phase_only":
      gate_input = phase
    else:
      gate_input = torch.cat([phase, error, contact, command], dim=-1)

    if not torch.onnx.is_in_onnx_export() and not self._gate_input_logged:
      logger.info(
        "ComposedPi gate_obs dim: %s, gate_input dim: %s, gate_input_mode: %s",
        gate_obs.shape[-1],
        gate_input.shape[-1],
        self.config.gate_input_mode,
      )
      self._gate_input_logged = True

    return gate_input

  def _get_per_joint_scale(self) -> torch.Tensor | None:
    if not self._per_joint_scale_enabled or self._per_joint_scale_raw is None:
      self._last_per_joint_scale = None
      return None
    delta = float(self.config.per_joint_scale_delta)
    ramp = self.core.get_scale_ramp()
    if delta <= 0.0:
      scale = torch.ones_like(self._per_joint_scale_raw)
    else:
      scale = 1.0 + ramp * delta * torch.tanh(self._per_joint_scale_raw)
    scale = _normalize_scale(
      scale,
      min_val=self.config.per_joint_scale_min,
      max_val=self.config.per_joint_scale_max,
    )
    if self._per_joint_scale_frozen:
      scale = scale.detach()
    self._last_per_joint_scale = scale
    return scale

  def _compose_group_action(self, group_actions: torch.Tensor) -> torch.Tensor:
    if self._group2_idx0 is None or self._group2_idx1 is None:
      raise ValueError("group2 indices are not configured.")
    action = group_actions.new_zeros(group_actions.shape[0], self.n_act)
    action[:, self._group2_idx0] = group_actions[:, 0].index_select(
      1, self._group2_idx0
    )
    action[:, self._group2_idx1] = group_actions[:, 1].index_select(
      1, self._group2_idx1
    )
    return action

  def _build_joint_expert_weights(
    self, weights: torch.Tensor, mask: torch.Tensor | None
  ) -> torch.Tensor:
    """Convert gate weights to per-joint expert weights [B, K, A]."""
    if weights.dim() == 3:
      # ONNX-safe formulation: avoid in-place indexed broadcasts that can
      # produce invalid reshape patterns in some runtimes.
      mask0 = self._group2_mask0.to(device=weights.device, dtype=weights.dtype).view(
        1, 1, -1
      )
      mask1 = self._group2_mask1.to(device=weights.device, dtype=weights.dtype).view(
        1, 1, -1
      )
      joint_w = (
        weights[:, 0, :].unsqueeze(-1) * mask0 + weights[:, 1, :].unsqueeze(-1) * mask1
      )
    else:
      joint_w = weights.unsqueeze(-1).expand(-1, -1, self.n_act)

    if mask is not None:
      joint_w = joint_w * mask.unsqueeze(0).to(joint_w.dtype)

    return joint_w / joint_w.sum(dim=1, keepdim=True).clamp_min(1e-8)

  def _set_last_expert_contrib(
    self, expert_actions: torch.Tensor, weights: torch.Tensor
  ) -> None:
    # Contribution per expert: || w_k * a_k || (group2 uses group weights per joint set)
    if torch.onnx.is_in_onnx_export():
      self._last_expert_contrib = None
      return
    if expert_actions.numel() == 0:
      self._last_expert_contrib = None
      return
    if weights.dim() == 3:
      if self._group2_idx0 is None or self._group2_idx1 is None:
        self._last_expert_contrib = None
        return
      contrib = expert_actions.new_zeros(
        expert_actions.shape[0], expert_actions.shape[1]
      )
      for g, idx in enumerate([self._group2_idx0, self._group2_idx1]):
        if idx.numel() == 0:
          continue
        w_g = weights[:, g, :]
        expert_group = expert_actions.index_select(2, idx)
        contrib = contrib + (expert_group * w_g.unsqueeze(-1)).norm(dim=-1)
    else:
      contrib = (expert_actions * weights.unsqueeze(-1)).norm(dim=-1)
    denom = contrib.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    self._last_expert_contrib = (contrib / denom).detach()

  def _compute_expert_mu(self, h_cross: torch.Tensor) -> torch.Tensor:
    if self._use_per_expert_heads:
      outs = [head(h_cross[:, i, :]) for i, head in enumerate(self.mu_heads)]
      return torch.stack(outs, dim=1)
    return self.fc_mu(h_cross)

  def _compute_expert_mu_for_loss(self, h_cross: torch.Tensor) -> torch.Tensor:
    if self._use_per_expert_heads:
      outs = []
      for i, head in enumerate(self.mu_heads):
        outs.append(
          F.linear(h_cross[:, i, :], head.weight.detach(), head.bias.detach())
        )
      return torch.stack(outs, dim=1)
    linear = self.fc_mu[0]
    return F.linear(h_cross, linear.weight.detach(), linear.bias.detach())

  def _compute_expert_logstd(self, h_cross: torch.Tensor) -> torch.Tensor:
    if self._use_per_expert_heads:
      outs = [head(h_cross[:, i, :]) for i, head in enumerate(self.logstd_heads)]
      return torch.stack(outs, dim=1)
    return self.fc_logstd(h_cross)

  def forward(
    self, obs: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    primitive_obs = self.process_obs(obs, self.primitive_obs_keys)
    gate_input = None
    if self.config.gate_input_mode != "full_obs":
      gate_obs = self.process_obs(obs, [self._gate_obs_key])
      gate_input = self._build_gate_input_and_metrics(gate_obs)
    else:
      self._last_structured_metrics = {}
      self._last_contact_metrics = {}

    scale = self._get_per_joint_scale()
    use_primitives = (
      self.core.gating_mode == "group2"
      or scale is not None
      or self._use_per_expert_heads
      or self._expert_loss_enabled
      or self._expert_joint_mask_enabled
    )
    if use_primitives:
      h_cross, weights = self.core.forward_with_primitives(primitive_obs, gate_input)
      if weights is not None:
        if weights.dim() == 3:
          self._last_gate_weights_raw = weights.mean(dim=1)
        else:
          self._last_gate_weights_raw = weights
      expert_mu = self._compute_expert_mu(h_cross)
      expert_mu_for_loss = self._compute_expert_mu_for_loss(h_cross)
      if scale is not None:
        expert_mu = expert_mu * scale.unsqueeze(0)
        expert_mu_for_loss = expert_mu_for_loss * scale.unsqueeze(0)
      mask = self._expert_joint_mask if self._expert_joint_mask_enabled else None
      if mask is not None:
        expert_mu = expert_mu * mask.unsqueeze(0)
        expert_mu_for_loss = expert_mu_for_loss * mask.unsqueeze(0)
      self._set_last_expert_contrib(expert_mu, weights)
      joint_weights = self._build_joint_expert_weights(weights, mask)
      mean = torch.sum(joint_weights * expert_mu, dim=1)

      expert_logstd = self._compute_expert_logstd(h_cross)
      log_std = torch.sum(joint_weights * expert_logstd, dim=1)

      self._last_expert_actions = expert_mu.detach()
      self._expert_actions_for_loss = expert_mu_for_loss
    else:
      h = self.core(primitive_obs, gate_input)
      mean = self.fc_mu(h)
      log_std = self.fc_logstd(h)
      self._last_expert_actions = None
      self._last_expert_contrib = None
      self._expert_actions_for_loss = None
      self._last_gate_weights_raw = self.core.get_last_gate_weights()

    log_std = torch.tanh(log_std)
    log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
      log_std + 1.0
    )

    if self.use_tanh:
      tanh_mean = torch.tanh(mean)
      action = tanh_mean * self.action_scale + self.action_bias
    else:
      action = mean
    self._last_action = action.detach()
    self._last_action_mean = mean.detach()
    return action, mean, log_std

  def get_actions_and_log_probs(
    self, obs: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    _, mean, log_std = self(obs)
    std = log_std.exp()
    dist = torch.distributions.Normal(mean, std)
    raw_action = dist.rsample()

    if self.use_tanh:
      tanh_action = torch.tanh(raw_action)
      action = tanh_action * self.action_scale + self.action_bias
      log_prob = dist.log_prob(raw_action)
      log_prob -= torch.log(1 - tanh_action.pow(2) + 1e-6)
      log_prob -= torch.log(self.action_scale + 1e-6)
    else:
      action = raw_action
      log_prob = dist.log_prob(raw_action)

    log_prob = log_prob.sum(1)
    return action, log_prob

  @torch.no_grad()
  def explore(
    self,
    obs: torch.Tensor,
    dones: torch.Tensor | None = None,
    deterministic: bool = False,
  ) -> torch.Tensor:
    _, mean, log_std = self(obs)
    if deterministic:
      if self.use_tanh:
        tanh_mean = torch.tanh(mean)
        return tanh_mean * self.action_scale + self.action_bias
      return mean

    std = log_std.exp()
    dist = torch.distributions.Normal(mean, std)
    raw_action = dist.rsample()
    if self.use_tanh:
      tanh_action = torch.tanh(raw_action)
      return tanh_action * self.action_scale + self.action_bias
    return raw_action

  def get_gate_lb_term(self) -> tuple[torch.Tensor, dict[str, float]]:
    return self.core.get_gate_lb_term()

  def set_gate_frozen(self, frozen: bool) -> None:
    self.core.set_gate_frozen(frozen)

  @torch.no_grad()
  def get_diversity_reward(self) -> torch.Tensor | None:
    if self._last_expert_actions is None:
      return None
    expert_actions = self._last_expert_actions
    if expert_actions.shape[1] < 2:
      return expert_actions.new_zeros(expert_actions.shape[0])
    if self.use_tanh:
      expert_actions = torch.tanh(expert_actions)
      expert_actions = expert_actions * self.action_scale + self.action_bias
    normed = F.normalize(expert_actions, dim=-1, eps=1e-8)
    cos = torch.bmm(normed, normed.transpose(1, 2))
    num_primitives = expert_actions.shape[1]
    off_diag_sum = cos.sum(dim=(1, 2)) - cos.diagonal(dim1=1, dim2=2).sum(dim=1)
    mean_cos = off_diag_sum / float(num_primitives * (num_primitives - 1))
    return 0.5 * (1.0 - mean_cos).clamp(0.0, 1.0)

  def get_expert_loss_term(self, actor_obs: torch.Tensor) -> torch.Tensor:
    if not self._expert_loss_enabled or self._expert_actions_for_loss is None:
      return torch.tensor(0.0, device=actor_obs.device)
    if self._expert_obs_key not in self.obs_indices:
      return torch.tensor(0.0, device=actor_obs.device)
    if self._expert_loss_weights is None:
      return torch.tensor(0.0, device=actor_obs.device)
    target = self.process_obs(actor_obs, [self._expert_obs_key])
    if not torch.onnx.is_in_onnx_export() and target.shape[-1] != self.num_actions:
      raise ValueError(
        f"expert_obs dim mismatch: expected {self.num_actions}, got {target.shape[-1]}"
      )
    diff = self._expert_actions_for_loss - target.unsqueeze(1)
    weights = self._expert_loss_weights.unsqueeze(0)
    raw_loss = (weights * diff.pow(2)).sum(dim=-1).mean()
    coef = float(self.config.expert_loss_coef)
    self._last_expert_loss = float(raw_loss.detach().item())
    self._last_expert_loss_weighted = float((raw_loss * coef).detach().item())
    return raw_loss * coef

  def get_last_expert_diversity(self) -> float | None:
    return self._last_expert_diversity

  def get_last_expert_contrib(self) -> torch.Tensor | None:
    return self._last_expert_contrib

  def get_last_expert_actions(self) -> torch.Tensor | None:
    return self._last_expert_actions

  def get_last_per_joint_scale(self) -> torch.Tensor | None:
    return self._last_per_joint_scale

  def get_last_gate_weights(self) -> torch.Tensor | None:
    return self.core.get_last_gate_weights()

  def get_last_group_gate_weights(self) -> torch.Tensor | None:
    return self.core.get_last_group_gate_weights()

  def get_phase_reg_loss(self, weight: float) -> torch.Tensor:
    device = self.device
    self._last_phase_reg_weight = float(weight)
    if not self._phase_reg_enabled or weight <= 0.0:
      self._last_phase_reg_loss = 0.0
      return torch.tensor(0.0, device=device)
    if (
      self._last_gate_weights_raw is None
      or self._last_phase_phi is None
      or self._phase_reg_mean is None
      or self._phase_reg_counts is None
    ):
      self._last_phase_reg_loss = 0.0
      return torch.tensor(0.0, device=device)

    weights = self._last_gate_weights_raw
    if weights.dim() > 2:
      weights = weights.mean(dim=1)
    if weights.dim() != 2:
      self._last_phase_reg_loss = 0.0
      return torch.tensor(0.0, device=device)

    phi = self._last_phase_phi
    if phi.dim() > 1:
      phi = phi[..., 0]
    bins = int(self._phase_reg_bins)
    bin_idx = (phi * bins).long().clamp(0, bins - 1)

    mean = self._phase_reg_mean.index_select(0, bin_idx)
    counts = self._phase_reg_counts.index_select(0, bin_idx)
    valid = counts > 0
    if valid.any():
      diff = weights[valid] - mean[valid]
      loss = diff.pow(2).sum(dim=-1).mean()
      self._last_phase_reg_loss = float(loss.detach().item())
    else:
      loss = torch.tensor(0.0, device=weights.device)
      self._last_phase_reg_loss = 0.0

    with torch.no_grad():
      bin_counts = torch.zeros(bins, device=weights.device)
      bin_sums = torch.zeros(
        bins, weights.shape[-1], device=weights.device, dtype=weights.dtype
      )
      ones = torch.ones_like(bin_idx, dtype=bin_counts.dtype)
      bin_counts.scatter_add_(0, bin_idx, ones)
      bin_sums.scatter_add_(
        0,
        bin_idx.unsqueeze(1).expand(-1, weights.shape[-1]),
        weights.detach(),
      )
      mask = bin_counts > 0
      if mask.any():
        batch_mean = bin_sums[mask] / bin_counts[mask].unsqueeze(1)
        beta = float(self._phase_reg_ema_beta)
        self._phase_reg_mean[mask] = (1.0 - beta) * self._phase_reg_mean[
          mask
        ] + beta * batch_mean
        self._phase_reg_counts[mask] += bin_counts[mask]

    return loss * float(weight)

  def get_logging_metrics(self) -> dict[str, dict[str, float]]:
    metrics = self.core.get_logging_metrics()
    if "Gate" in metrics and self._last_phase_reg_loss is not None:
      metrics["Gate"]["phase_reg_loss"] = float(self._last_phase_reg_loss)
      metrics["Gate"]["phase_reg_weight"] = float(self._last_phase_reg_weight)
    if self._last_structured_metrics:
      metrics["Structured"] = dict(self._last_structured_metrics)
    if self._last_contact_metrics:
      metrics["Contact"] = dict(self._last_contact_metrics)

    expert_metrics, policy_metrics = self._compute_action_metrics()
    if self._last_expert_loss is not None:
      expert_metrics["expert_loss_raw"] = self._last_expert_loss
      if self._last_expert_loss_weighted is not None:
        expert_metrics["expert_loss_weighted"] = self._last_expert_loss_weighted
      expert_metrics["expert_loss_coef"] = float(self.config.expert_loss_coef)
    if expert_metrics:
      metrics["Expert"] = expert_metrics
    if policy_metrics:
      metrics["Policy"] = policy_metrics
    scale_metrics = self._compute_scale_metrics()
    if scale_metrics:
      metrics["Scale"] = scale_metrics
    return metrics

  def get_optimizer_param_groups(self, base_lr: float) -> list[dict[str, object]]:
    if not self.config.advanced_enabled:
      return [{"params": list(self.parameters()), "lr": base_lr}]

    gate_params = list(self.core.gate.parameters())
    scale_params: list[torch.Tensor] = []
    if self._per_joint_scale_enabled and self._per_joint_scale_raw is not None:
      scale_params = [self._per_joint_scale_raw]

    gate_ids = {id(p) for p in gate_params}
    scale_ids = {id(p) for p in scale_params}
    base_params = [
      p for p in self.parameters() if id(p) not in gate_ids and id(p) not in scale_ids
    ]

    groups: list[dict[str, object]] = []
    if base_params:
      groups.append({"params": base_params, "lr": base_lr, "lr_mult": 1.0})
    if gate_params:
      groups.append(
        {
          "params": gate_params,
          "lr": base_lr * self.config.gate_lr_mult,
          "lr_mult": self.config.gate_lr_mult,
        }
      )
    if scale_params:
      groups.append(
        {
          "params": scale_params,
          "lr": base_lr * self.config.scale_lr_mult,
          "lr_mult": self.config.scale_lr_mult,
        }
      )
    return groups

  def get_expert_trunk_params(self) -> list[nn.Parameter]:
    return list(self.core.primitives.parameters())

  def _compute_action_metrics(self) -> tuple[dict[str, float], dict[str, float]]:
    if torch.onnx.is_in_onnx_export():
      return {}, {}
    if self._last_action is None:
      return {}, {}
    h_cross = self.core.get_last_primitives()
    if h_cross is None:
      return {}, {}

    with torch.no_grad():
      self._last_expert_diversity = None
      if self._last_expert_actions is not None:
        expert_actions = self._last_expert_actions
      else:
        expert_actions = self._compute_expert_mu(h_cross)

      expert_metrics: dict[str, float] = {}
      policy_metrics: dict[str, float] = {}

      expert_norms = expert_actions.norm(dim=-1).mean(dim=0)
      for i, val in enumerate(expert_norms):
        expert_metrics[f"action_norm_p{i}"] = float(val.item())

      if expert_actions.shape[1] > 1:
        normed = F.normalize(expert_actions, dim=-1, eps=1e-8)
        cos = torch.einsum("bka,bla->bkl", normed, normed)
        mask = ~torch.eye(cos.shape[1], device=cos.device, dtype=torch.bool)
        cosine_mean = float(cos[:, mask].mean().item())
        expert_metrics["pairwise_cosine_mean"] = cosine_mean
        self._last_expert_diversity = cosine_mean

      if self._group2_idx0 is not None and self._group2_idx1 is not None:
        for g, idx in enumerate([self._group2_idx0, self._group2_idx1]):
          group_action = self._last_action.index_select(1, idx)
          policy_metrics[f"action_norm_group{g}"] = float(
            group_action.norm(dim=-1).mean().item()
          )
          policy_metrics[f"action_var_group{g}"] = float(
            group_action.var(dim=-1).mean().item()
          )

          expert_group = expert_actions.index_select(2, idx)
          group_norms = expert_group.norm(dim=-1).mean(dim=0)
          for p, val in enumerate(group_norms):
            expert_metrics[f"action_norm_group{g}_p{p}"] = float(val.item())
          if expert_group.shape[1] > 1:
            diff = expert_group.unsqueeze(2) - expert_group.unsqueeze(1)
            l2 = diff.norm(dim=-1)
            mask = ~torch.eye(l2.shape[1], device=l2.device, dtype=torch.bool)
            expert_metrics[f"disagreement_group{g}"] = float(l2[:, mask].mean().item())

      weights = self.core.get_last_gate_weights()
      group_weights = self.core.get_last_group_gate_weights()
      if weights is not None:
        if group_weights is None:
          contrib = expert_actions * weights.unsqueeze(-1)
        else:
          if self._group2_idx0 is None or self._group2_idx1 is None:
            contrib = None
          else:
            contrib = expert_actions.new_zeros(expert_actions.shape)
            for g, idx in enumerate([self._group2_idx0, self._group2_idx1]):
              w_g = group_weights[:, g, :].unsqueeze(-1).to(expert_actions.dtype)
              contrib[:, :, idx] = expert_actions[:, :, idx] * w_g
        if contrib is not None:
          contrib_norm = contrib.norm(dim=-1)
          denom = contrib_norm.sum(dim=1, keepdim=True).clamp_min(1e-8)
          contrib_frac = (contrib_norm / denom).mean(dim=0)
          for i, val in enumerate(contrib_frac):
            expert_metrics[f"contrib_fraction_p{i}"] = float(val.item())

    return expert_metrics, policy_metrics

  def _compute_scale_metrics(self) -> dict[str, float]:
    if torch.onnx.is_in_onnx_export():
      return {}
    if self._last_per_joint_scale is None:
      return {}
    scale = self._last_per_joint_scale
    metrics: dict[str, float] = {}
    for p in range(scale.shape[0]):
      metrics[f"s_std_p{p}"] = float(scale[p].std().item())
    if self._group2_idx0 is not None and self._group2_idx1 is not None:
      for g, idx in enumerate([self._group2_idx0, self._group2_idx1]):
        scale_group = scale.index_select(1, idx)
        means = scale_group.mean(dim=-1)
        for p, val in enumerate(means):
          metrics[f"s_mean_group{g}_p{p}"] = float(val.item())
    return metrics


class PPOComposedPiActor(nn.Module):
  def __init__(
    self,
    obs_dim_dict: dict[str, int],
    obs_keys: list[str],
    num_actions: int,
    init_noise_std: float,
    composed_pi: ComposedPiConfig,
    min_noise_std: float | None = None,
    min_mean_noise_std: float | None = None,
    device: torch.device | str | None = None,
    dof_names: list[str] | None = None,
    lower_dof_names: list[str] | None = None,
    upper_dof_names: list[str] | None = None,
    num_feet: int | None = None,
  ):
    super().__init__()
    self.device = device
    self.obs_keys = list(obs_keys)
    self.obs_indices: dict[str, dict[str, int]] = {}
    obs_dim = 0
    for key in self.obs_keys:
      obs_size = obs_dim_dict[key]
      self.obs_indices[key] = {
        "start": obs_dim,
        "end": obs_dim + obs_size,
        "size": obs_size,
      }
      obs_dim += obs_size

    self.config = composed_pi
    self._gate_obs_key = "gate_obs"
    self._expert_obs_key = "expert_obs"
    self._gate_obs_layout: GateObsLayout | None = None
    self._gate_obs_expected_dim: int | None = None
    self._gate_input_logged = False
    self._last_structured_metrics: dict[str, float] = {}
    self._last_contact_metrics: dict[str, float] = {}
    self._last_action: torch.Tensor | None = None
    self._last_action_mean: torch.Tensor | None = None
    self._last_expert_actions: torch.Tensor | None = None
    self._expert_actions_for_loss: torch.Tensor | None = None
    self._last_expert_loss: float | None = None
    self._last_expert_loss_weighted: float | None = None
    self._last_expert_diversity: float | None = None
    self._last_per_joint_scale: torch.Tensor | None = None
    self._per_joint_scale_raw: nn.Parameter | None = None
    self._per_joint_scale_frozen = False
    self._per_joint_scale_enabled = bool(
      self.config.advanced_enabled and self.config.enable_per_joint_scale
    )
    self._expert_loss_enabled = bool(
      self.config.advanced_enabled and self.config.enable_expert_loss
    )
    self._expert_joint_mask_enabled = bool(
      self.config.advanced_enabled
      and getattr(self.config, "expert_joint_mask_enable", False)
    )
    self._expert_loss_weights: torch.Tensor | None = None

    if self.config.gate_input_mode != "full_obs":
      if self._gate_obs_key not in self.obs_indices:
        raise ValueError(
          "gate_obs is required in obs_keys for structured or phase-only gating."
        )
      self.primitive_obs_keys = [
        key
        for key in self.obs_keys
        if key not in {self._gate_obs_key, self._expert_obs_key}
      ]
    else:
      self.primitive_obs_keys = [
        key for key in self.obs_keys if key != self._expert_obs_key
      ]

    gate_input_dim = None
    if self.config.gate_input_mode != "full_obs":
      layout = GateObsLayout(num_feet=num_feet or 0)
      self._gate_obs_layout = layout
      self._gate_obs_expected_dim = layout.total_dim(include_fallback=True)
      if self.config.gate_input_mode == "phase_only":
        gate_input_dim = layout.phase_dim
      else:
        gate_input_dim = layout.total_dim(include_fallback=False)

    input_dim = sum(self.obs_indices[key]["size"] for key in self.primitive_obs_keys)
    self.core = ComposedPiCore(
      input_dim=input_dim,
      config=composed_pi,
      device=device,
      gate_input_dim=gate_input_dim,
    )

    if self._per_joint_scale_enabled:
      fallback_uniform = False
      if self.config.per_joint_scale_init_mode == "uniform":
        scale_init = torch.ones(self.config.num_primitives, num_actions)
      else:
        scale_init = _build_semantic_scale_init(
          dof_names, self.config.num_primitives, self.config
        )
        if scale_init.numel() == 1:
          scale_init = torch.ones(self.config.num_primitives, num_actions)
          fallback_uniform = True
      if scale_init.shape != (self.config.num_primitives, num_actions):
        raise ValueError(
          "per-joint scale init shape mismatch: "
          f"expected {(self.config.num_primitives, num_actions)}, got {scale_init.shape}."
        )
      scale_init = _normalize_scale(
        scale_init,
        min_val=self.config.per_joint_scale_min,
        max_val=self.config.per_joint_scale_max,
      )
      raw_init = _scale_init_to_raw(scale_init, self.config.per_joint_scale_delta)
      self._per_joint_scale_raw = nn.Parameter(raw_init.to(device))
      logger.info(
        "ComposedPi per-joint scale initialized with mode=%s (advanced).",
        self.config.per_joint_scale_init_mode,
      )
      if fallback_uniform:
        logger.warning(
          "ComposedPi per-joint scale semantic init fallback to uniform (missing dof names)."
        )

    if self._expert_loss_enabled:
      loss_weights = _build_semantic_scale_init(
        dof_names, self.config.num_primitives, self.config
      )
      if loss_weights.numel() == 1:
        loss_weights = torch.ones(self.config.num_primitives, num_actions)
      if loss_weights.shape != (self.config.num_primitives, num_actions):
        logger.warning("Expert loss weight init fallback to uniform (shape mismatch).")
        loss_weights = torch.ones(self.config.num_primitives, num_actions)
      loss_weights = _normalize_scale(
        loss_weights,
        min_val=self.config.per_joint_scale_min,
        max_val=self.config.per_joint_scale_max,
      )
      loss_weights = loss_weights / loss_weights.sum(dim=-1, keepdim=True).clamp_min(
        1e-6
      )
      if hasattr(self, "_expert_loss_weights"):
        delattr(self, "_expert_loss_weights")
      self.register_buffer("_expert_loss_weights", loss_weights.to(device))

    self._use_per_expert_heads = bool(
      self.config.advanced_enabled and self.config.enable_per_expert_heads
    )
    if self._use_per_expert_heads:
      self.mu_heads = nn.ModuleList(
        [
          nn.Linear(self.core.primitive_out_dim, num_actions, device=device)
          for _ in range(self.config.num_primitives)
        ]
      )
    else:
      self.mu_head = nn.Linear(self.core.primitive_out_dim, num_actions, device=device)

    self.std = nn.Parameter(init_noise_std * torch.ones(num_actions, device=device))
    self.min_noise_std = min_noise_std
    self.min_mean_noise_std = min_mean_noise_std
    self.distribution = None
    self.num_actions = num_actions
    torch.distributions.Normal.set_default_validate_args(False)

    self._init_args = {
      "obs_dim_dict": copy.deepcopy(obs_dim_dict),
      "obs_keys": list(self.obs_keys),
      "num_actions": int(num_actions),
      "init_noise_std": float(init_noise_std),
      "composed_pi": copy.deepcopy(self.config),
      "min_noise_std": min_noise_std,
      "min_mean_noise_std": min_mean_noise_std,
      "device": device,
      "dof_names": list(dof_names) if dof_names is not None else None,
      "lower_dof_names": list(lower_dof_names) if lower_dof_names is not None else None,
      "upper_dof_names": list(upper_dof_names) if upper_dof_names is not None else None,
      "num_feet": num_feet,
    }

    group_sets = _resolve_group2_joint_sets(
      self.config.group2_joint_sets,
      dof_names,
      lower_dof_names,
      upper_dof_names,
      num_actions,
    )
    self.register_buffer(
      "_group2_idx0", torch.tensor(group_sets[0], device=device, dtype=torch.long)
    )
    self.register_buffer(
      "_group2_idx1", torch.tensor(group_sets[1], device=device, dtype=torch.long)
    )
    group2_mask0 = torch.zeros(self.num_actions, device=device, dtype=torch.float32)
    group2_mask0[self._group2_idx0] = 1.0
    group2_mask1 = torch.zeros(self.num_actions, device=device, dtype=torch.float32)
    group2_mask1[self._group2_idx1] = 1.0
    self.register_buffer("_group2_mask0", group2_mask0)
    self.register_buffer("_group2_mask1", group2_mask1)
    if self._expert_joint_mask_enabled:
      if hasattr(self, "_expert_joint_mask"):
        delattr(self, "_expert_joint_mask")
      mask = _build_expert_joint_mask(
        dof_names=dof_names,
        num_primitives=self.config.num_primitives,
        num_actions=self.num_actions,
        device=device,
      )
      self.register_buffer("_expert_joint_mask", mask)
      logger.info("ComposedPi hard expert-joint mask enabled.")
    else:
      self._expert_joint_mask = None

  def __deepcopy__(self, memo):
    cls = self.__class__
    args = copy.deepcopy(self._init_args, memo)
    new_obj = cls(**args)
    new_obj.load_state_dict(self.state_dict())
    return new_obj

  def set_schedule(self, step: int, total_steps: int) -> None:
    self.core.set_schedule(step, total_steps)
    if self._per_joint_scale_enabled:
      self._per_joint_scale_frozen = self.core.is_scale_frozen()

  def reset(self, dones: torch.Tensor | None = None) -> None:
    return None

  def process_obs(self, obs: torch.Tensor, obs_keys: Sequence[str]) -> torch.Tensor:
    return torch.cat(
      [
        obs[..., self.obs_indices[obs_key]["start"] : self.obs_indices[obs_key]["end"]]
        for obs_key in obs_keys
      ],
      -1,
    )

  def _build_gate_input_and_metrics(self, gate_obs: torch.Tensor) -> torch.Tensor:
    if self._gate_obs_layout is None or self._gate_obs_expected_dim is None:
      raise ValueError("gate_obs layout is not configured.")
    if not torch.onnx.is_in_onnx_export():
      if gate_obs.shape[-1] != self._gate_obs_expected_dim:
        raise ValueError(
          f"gate_obs dim mismatch: expected {self._gate_obs_expected_dim}, got {gate_obs.shape[-1]}"
        )
    slices = self._gate_obs_layout.slices(include_fallback=True)
    phase = gate_obs[..., slices["phase"]]
    error = gate_obs[..., slices["error"]]
    contact = gate_obs[..., slices["contact"]]
    command = gate_obs[..., slices["command"]]
    fallback = gate_obs[..., slices.get("fallback", slice(0, 0))]

    if not torch.onnx.is_in_onnx_export():
      phi = phase[..., 2] if phase.shape[-1] >= 3 else phase.mean(dim=-1)
      self._last_structured_metrics = {
        "phi_mean": float(phi.mean().item()),
        "phi_fallback_rate": float(fallback.mean().item())
        if fallback.numel() > 0
        else 0.0,
        "error_pos_mean": float(error[..., 0].mean().item())
        if error.shape[-1] > 0
        else 0.0,
        "error_orient_mean": float(error[..., 1].mean().item())
        if error.shape[-1] > 1
        else 0.0,
        "error_lin_vel_mean": float(error[..., 2].mean().item())
        if error.shape[-1] > 2
        else 0.0,
        "error_ang_vel_mean": float(error[..., 3].mean().item())
        if error.shape[-1] > 3
        else 0.0,
      }
      self._last_contact_metrics = {}
      for idx in range(contact.shape[-1]):
        self._last_contact_metrics[f"feet_contact_rate_{idx}"] = float(
          contact[..., idx].mean().item()
        )
    else:
      self._last_structured_metrics = {}
      self._last_contact_metrics = {}

    if self.config.gate_input_mode == "phase_only":
      gate_input = phase
    else:
      gate_input = torch.cat([phase, error, contact, command], dim=-1)

    if not torch.onnx.is_in_onnx_export() and not self._gate_input_logged:
      logger.info(
        "ComposedPi gate_obs dim: %s, gate_input dim: %s, gate_input_mode: %s",
        gate_obs.shape[-1],
        gate_input.shape[-1],
        self.config.gate_input_mode,
      )
      self._gate_input_logged = True

    return gate_input

  def _get_per_joint_scale(self) -> torch.Tensor | None:
    if not self._per_joint_scale_enabled or self._per_joint_scale_raw is None:
      self._last_per_joint_scale = None
      return None
    delta = float(self.config.per_joint_scale_delta)
    ramp = self.core.get_scale_ramp()
    if delta <= 0.0:
      scale = torch.ones_like(self._per_joint_scale_raw)
    else:
      scale = 1.0 + ramp * delta * torch.tanh(self._per_joint_scale_raw)
    scale = _normalize_scale(
      scale,
      min_val=self.config.per_joint_scale_min,
      max_val=self.config.per_joint_scale_max,
    )
    if self._per_joint_scale_frozen:
      scale = scale.detach()
    self._last_per_joint_scale = scale
    return scale

  def _compose_group_action(self, group_actions: torch.Tensor) -> torch.Tensor:
    if self._group2_idx0 is None or self._group2_idx1 is None:
      raise ValueError("group2 indices are not configured.")
    action = group_actions.new_zeros(group_actions.shape[0], self.num_actions)
    action[:, self._group2_idx0] = group_actions[:, 0].index_select(
      1, self._group2_idx0
    )
    action[:, self._group2_idx1] = group_actions[:, 1].index_select(
      1, self._group2_idx1
    )
    return action

  def _build_joint_expert_weights(
    self, weights: torch.Tensor, mask: torch.Tensor | None
  ) -> torch.Tensor:
    """Convert gate weights to per-joint expert weights [B, K, A]."""
    if weights.dim() == 3:
      mask0 = self._group2_mask0.to(device=weights.device, dtype=weights.dtype).view(
        1, 1, -1
      )
      mask1 = self._group2_mask1.to(device=weights.device, dtype=weights.dtype).view(
        1, 1, -1
      )
      joint_w = (
        weights[:, 0, :].unsqueeze(-1) * mask0 + weights[:, 1, :].unsqueeze(-1) * mask1
      )
    else:
      joint_w = weights.unsqueeze(-1).expand(-1, -1, self.num_actions)

    if mask is not None:
      joint_w = joint_w * mask.unsqueeze(0).to(joint_w.dtype)

    return joint_w / joint_w.sum(dim=1, keepdim=True).clamp_min(1e-8)

  def _compute_expert_mu(self, h_cross: torch.Tensor) -> torch.Tensor:
    if self._use_per_expert_heads:
      outs = [head(h_cross[:, i, :]) for i, head in enumerate(self.mu_heads)]
      return torch.stack(outs, dim=1)
    return self.mu_head(h_cross)

  def _compute_expert_mu_for_loss(self, h_cross: torch.Tensor) -> torch.Tensor:
    if self._use_per_expert_heads:
      outs = []
      for i, head in enumerate(self.mu_heads):
        outs.append(
          F.linear(h_cross[:, i, :], head.weight.detach(), head.bias.detach())
        )
      return torch.stack(outs, dim=1)
    return F.linear(h_cross, self.mu_head.weight.detach(), self.mu_head.bias.detach())

  @property
  def action_mean(self) -> torch.Tensor:
    return self.distribution.mean

  @property
  def action_std(self) -> torch.Tensor:
    return self.distribution.stddev

  @property
  def entropy(self) -> torch.Tensor:
    return self.distribution.entropy().sum(dim=-1)

  def update_distribution(self, actor_obs: torch.Tensor) -> None:
    device = self.std.device
    if actor_obs.device != device:
      actor_obs = actor_obs.to(device)
    primitive_obs = self.process_obs(actor_obs, self.primitive_obs_keys)
    gate_input = None
    if self.config.gate_input_mode != "full_obs":
      gate_obs = self.process_obs(actor_obs, [self._gate_obs_key])
      gate_input = self._build_gate_input_and_metrics(gate_obs)
    else:
      self._last_structured_metrics = {}
      self._last_contact_metrics = {}

    scale = self._get_per_joint_scale()
    use_primitives = (
      self.core.gating_mode == "group2"
      or scale is not None
      or self._use_per_expert_heads
      or self._expert_loss_enabled
      or self._expert_joint_mask_enabled
    )
    if use_primitives:
      h_cross, weights = self.core.forward_with_primitives(primitive_obs, gate_input)
      expert_mu = self._compute_expert_mu(h_cross)
      expert_mu_for_loss = self._compute_expert_mu_for_loss(h_cross)
      if scale is not None:
        expert_mu = expert_mu * scale.unsqueeze(0)
        expert_mu_for_loss = expert_mu_for_loss * scale.unsqueeze(0)
      mask = self._expert_joint_mask if self._expert_joint_mask_enabled else None
      if mask is not None:
        expert_mu = expert_mu * mask.unsqueeze(0)
        expert_mu_for_loss = expert_mu_for_loss * mask.unsqueeze(0)
      joint_weights = self._build_joint_expert_weights(weights, mask)
      mean = torch.sum(joint_weights * expert_mu, dim=1)
      self._last_expert_actions = expert_mu.detach()
      self._expert_actions_for_loss = expert_mu_for_loss
    else:
      mean = self.mu_head(self.core(primitive_obs, gate_input))
      self._last_expert_actions = None
      self._expert_actions_for_loss = None

    self._last_action_mean = mean.detach()
    self._last_action = mean.detach()
    if self.min_noise_std is not None:
      clamped_std = torch.clamp(self.std, min=self.min_noise_std)
      self.distribution = torch.distributions.Normal(mean, mean * 0.0 + clamped_std)
    elif self.min_mean_noise_std is not None:
      current_mean = self.std.mean()
      if current_mean < self.min_mean_noise_std:
        scale_up = self.min_mean_noise_std / (current_mean + 1e-6)
        clamped_std = self.std * scale_up
      else:
        clamped_std = self.std
      self.distribution = torch.distributions.Normal(mean, mean * 0.0 + clamped_std)
    else:
      self.distribution = torch.distributions.Normal(mean, mean * 0.0 + self.std)

  def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
    self.update_distribution(actor_obs)
    return self.distribution.mean

  def act(self, actor_obs: torch.Tensor) -> torch.Tensor:
    self.update_distribution(actor_obs)
    return self.distribution.sample()

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    return self.distribution.log_prob(actions).sum(dim=-1)

  def act_inference(self, actor_obs: torch.Tensor) -> torch.Tensor:
    self.update_distribution(actor_obs)
    return self.distribution.mean

  def to_cpu(self) -> None:
    self.core = self.core.to("cpu")
    self.std.to("cpu")

  def get_gate_lb_term(self) -> tuple[torch.Tensor, dict[str, float]]:
    return self.core.get_gate_lb_term()

  def get_expert_trunk_params(self) -> list[nn.Parameter]:
    return list(self.core.primitives.parameters())

  def get_expert_loss_term(self, actor_obs: torch.Tensor) -> torch.Tensor:
    if not self._expert_loss_enabled or self._expert_actions_for_loss is None:
      return torch.tensor(0.0, device=actor_obs.device)
    if self._expert_obs_key not in self.obs_indices:
      return torch.tensor(0.0, device=actor_obs.device)
    if self._expert_loss_weights is None:
      return torch.tensor(0.0, device=actor_obs.device)
    target = self.process_obs(actor_obs, [self._expert_obs_key])
    if not torch.onnx.is_in_onnx_export() and target.shape[-1] != self.num_actions:
      raise ValueError(
        f"expert_obs dim mismatch: expected {self.num_actions}, got {target.shape[-1]}"
      )
    diff = self._expert_actions_for_loss - target.unsqueeze(1)
    weights = self._expert_loss_weights.unsqueeze(0)
    raw_loss = (weights * diff.pow(2)).sum(dim=-1).mean()
    coef = float(self.config.expert_loss_coef)
    self._last_expert_loss = float(raw_loss.detach().item())
    self._last_expert_loss_weighted = float((raw_loss * coef).detach().item())
    return raw_loss * coef

  def get_logging_metrics(self) -> dict[str, dict[str, float]]:
    metrics = self.core.get_logging_metrics()
    if self._last_structured_metrics:
      metrics["Structured"] = dict(self._last_structured_metrics)
    if self._last_contact_metrics:
      metrics["Contact"] = dict(self._last_contact_metrics)

    expert_metrics, policy_metrics = self._compute_action_metrics()
    if self._last_expert_loss is not None:
      expert_metrics["expert_loss_raw"] = self._last_expert_loss
      if self._last_expert_loss_weighted is not None:
        expert_metrics["expert_loss_weighted"] = self._last_expert_loss_weighted
      expert_metrics["expert_loss_coef"] = float(self.config.expert_loss_coef)
    if expert_metrics:
      metrics["Expert"] = expert_metrics
    if policy_metrics:
      metrics["Policy"] = policy_metrics
    scale_metrics = self._compute_scale_metrics()
    if scale_metrics:
      metrics["Scale"] = scale_metrics
    return metrics

  def get_last_expert_diversity(self) -> float | None:
    return self._last_expert_diversity

  def _compute_action_metrics(self) -> tuple[dict[str, float], dict[str, float]]:
    if torch.onnx.is_in_onnx_export():
      return {}, {}
    if self._last_action is None:
      return {}, {}
    h_cross = self.core.get_last_primitives()
    if h_cross is None:
      return {}, {}

    with torch.no_grad():
      self._last_expert_diversity = None
      if self._last_expert_actions is not None:
        expert_actions = self._last_expert_actions
      else:
        expert_actions = self._compute_expert_mu(h_cross)

      expert_metrics: dict[str, float] = {}
      policy_metrics: dict[str, float] = {}

      expert_norms = expert_actions.norm(dim=-1).mean(dim=0)
      for i, val in enumerate(expert_norms):
        expert_metrics[f"action_norm_p{i}"] = float(val.item())

      if expert_actions.shape[1] > 1:
        normed = F.normalize(expert_actions, dim=-1, eps=1e-8)
        cos = torch.einsum("bka,bla->bkl", normed, normed)
        mask = ~torch.eye(cos.shape[1], device=cos.device, dtype=torch.bool)
        cosine_mean = float(cos[:, mask].mean().item())
        expert_metrics["pairwise_cosine_mean"] = cosine_mean
        self._last_expert_diversity = cosine_mean

      if self._group2_idx0 is not None and self._group2_idx1 is not None:
        for g, idx in enumerate([self._group2_idx0, self._group2_idx1]):
          group_action = self._last_action.index_select(1, idx)
          policy_metrics[f"action_norm_group{g}"] = float(
            group_action.norm(dim=-1).mean().item()
          )
          policy_metrics[f"action_var_group{g}"] = float(
            group_action.var(dim=-1).mean().item()
          )

          expert_group = expert_actions.index_select(2, idx)
          group_norms = expert_group.norm(dim=-1).mean(dim=0)
          for p, val in enumerate(group_norms):
            expert_metrics[f"action_norm_group{g}_p{p}"] = float(val.item())
          if expert_group.shape[1] > 1:
            diff = expert_group.unsqueeze(2) - expert_group.unsqueeze(1)
            l2 = diff.norm(dim=-1)
            mask = ~torch.eye(l2.shape[1], device=l2.device, dtype=torch.bool)
            expert_metrics[f"disagreement_group{g}"] = float(l2[:, mask].mean().item())

      weights = self.core.get_last_gate_weights()
      group_weights = self.core.get_last_group_gate_weights()
      if weights is not None:
        if group_weights is None:
          contrib = expert_actions * weights.unsqueeze(-1)
        else:
          if self._group2_idx0 is None or self._group2_idx1 is None:
            contrib = None
          else:
            contrib = expert_actions.new_zeros(expert_actions.shape)
            for g, idx in enumerate([self._group2_idx0, self._group2_idx1]):
              w_g = group_weights[:, g, :].unsqueeze(-1)
              contrib[:, :, idx] = expert_actions[:, :, idx] * w_g
        if contrib is not None:
          contrib_norm = contrib.norm(dim=-1)
          denom = contrib_norm.sum(dim=1, keepdim=True).clamp_min(1e-8)
          contrib_frac = (contrib_norm / denom).mean(dim=0)
          for i, val in enumerate(contrib_frac):
            expert_metrics[f"contrib_fraction_p{i}"] = float(val.item())

    return expert_metrics, policy_metrics

  def _compute_scale_metrics(self) -> dict[str, float]:
    if torch.onnx.is_in_onnx_export():
      return {}
    if self._last_per_joint_scale is None:
      return {}
    scale = self._last_per_joint_scale
    metrics: dict[str, float] = {}
    for p in range(scale.shape[0]):
      metrics[f"s_std_p{p}"] = float(scale[p].std().item())
    if self._group2_idx0 is not None and self._group2_idx1 is not None:
      for g, idx in enumerate([self._group2_idx0, self._group2_idx1]):
        scale_group = scale.index_select(1, idx)
        means = scale_group.mean(dim=-1)
        for p, val in enumerate(means):
          metrics[f"s_mean_group{g}_p{p}"] = float(val.item())
    return metrics
