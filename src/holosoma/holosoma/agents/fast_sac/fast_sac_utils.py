from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch import nn
from torch.amp import GradScaler

from holosoma.config_types.algo import FastSACConfig


class SimpleReplayBuffer(nn.Module):
  # Use a single expert bucket per expert (no error-type sub-buckets).
  _NUM_ERROR_TYPES = 1
  _EXPERT_SAMPLE_RATIO = 0.7

  def __init__(
    self,
    n_env: int,
    buffer_size: int,
    n_obs: int,
    n_act: int,
    n_critic_obs: int,
    n_steps: int = 1,
    gamma: float = 0.99,
    device=None,
    num_experts: int | None = None,
    expert_replay_max_age: int = 0,
    expert_replay_age_tau: float = 0.0,
    replay_recent_ratio: float = 0.0,
    replay_recent_steps: int = 0,
    expert_replay_use_td_error: bool = False,
    expert_replay_td_error_alpha: float = 1.0,
    expert_replay_td_error_eps: float = 1e-3,
    expert_deferred_enable: bool = False,
    expert_deferred_unlock_start_fraction: float = 0.3,
    expert_deferred_unlock_end_fraction: float = 0.5,
    expert_deferred_unlock_max_ratio: float = 0.5,
    expert_deferred_holdout_max_ratio: float = 0.0,
    expert_deferred_holdout_end_fraction: float = 0.25,
  ):
    """
    A simple replay buffer that stores transitions in a circular buffer.
    Supports n-step returns and asymmetric observations.
    """
    super().__init__()

    self.n_env = n_env
    self.buffer_size = buffer_size
    self.n_obs = n_obs
    self.n_act = n_act
    self.n_critic_obs = n_critic_obs
    self.gamma = gamma
    self.n_steps = n_steps
    self.device = device
    self.num_experts = int(num_experts) if num_experts is not None else 0
    self.expert_replay_max_age = int(expert_replay_max_age)
    self.expert_replay_age_tau = float(expert_replay_age_tau)
    self.replay_recent_ratio = float(replay_recent_ratio)
    self.replay_recent_steps = int(replay_recent_steps)
    self.expert_replay_use_td_error = bool(expert_replay_use_td_error)
    self.expert_replay_td_error_alpha = float(expert_replay_td_error_alpha)
    self.expert_replay_td_error_eps = float(expert_replay_td_error_eps)
    self.expert_deferred_enable = bool(expert_deferred_enable)
    self.expert_deferred_unlock_start_fraction = float(
      expert_deferred_unlock_start_fraction
    )
    self.expert_deferred_unlock_end_fraction = float(
      expert_deferred_unlock_end_fraction
    )
    self.expert_deferred_unlock_max_ratio = float(expert_deferred_unlock_max_ratio)
    self.expert_deferred_holdout_max_ratio = float(expert_deferred_holdout_max_ratio)
    self.expert_deferred_holdout_end_fraction = float(
      expert_deferred_holdout_end_fraction
    )
    self.training_progress = 0.0
    self.last_deferred_unlock_ratio = 0.0
    self.last_deferred_write_fraction = 0.0
    self.last_deferred_sample_fraction = 0.0
    self.last_deferred_holdout_ratio = 0.0
    self.last_deferred_holdout_applied_fraction = 0.0

    self.step_ids = torch.full(
      (n_env, buffer_size), -1, device=device, dtype=torch.long
    )

    self.observations = torch.zeros(
      (n_env, buffer_size, n_obs), device=device, dtype=torch.float
    )
    self.actions = torch.zeros(
      (n_env, buffer_size, n_act), device=device, dtype=torch.float
    )
    self.rewards = torch.zeros((n_env, buffer_size), device=device, dtype=torch.float)
    self.dones = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
    self.truncations = torch.zeros(
      (n_env, buffer_size), device=device, dtype=torch.long
    )
    self.next_observations = torch.zeros(
      (n_env, buffer_size, n_obs), device=device, dtype=torch.float
    )
    # Store full critic observations
    self.critic_observations = torch.zeros(
      (n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float
    )
    self.next_critic_observations = torch.zeros(
      (n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float
    )
    if self.num_experts > 0:
      self.expert_contrib = torch.zeros(
        (n_env, buffer_size, self.num_experts), device=device, dtype=torch.float
      )
      self.expert_bucket_size = max(1, buffer_size // 4)
      self.expert_bucket_slots = torch.full(
        (n_env, self.num_experts, self._NUM_ERROR_TYPES, self.expert_bucket_size),
        -1,
        device=device,
        dtype=torch.long,
      )
      self.expert_bucket_step_ids = torch.full(
        (n_env, self.num_experts, self._NUM_ERROR_TYPES, self.expert_bucket_size),
        -1,
        device=device,
        dtype=torch.long,
      )
      self.expert_bucket_priorities = torch.zeros(
        (n_env, self.num_experts, self._NUM_ERROR_TYPES, self.expert_bucket_size),
        device=device,
        dtype=torch.float,
      )
      self.expert_bucket_ptr = torch.zeros(
        (n_env, self.num_experts, self._NUM_ERROR_TYPES),
        device=device,
        dtype=torch.long,
      )
      self.expert_bucket_count = torch.zeros(
        (n_env, self.num_experts, self._NUM_ERROR_TYPES),
        device=device,
        dtype=torch.long,
      )
      if self.expert_deferred_enable:
        self.expert_bucket_deferred_slots = torch.full(
          (n_env, self.num_experts, self._NUM_ERROR_TYPES, self.expert_bucket_size),
          -1,
          device=device,
          dtype=torch.long,
        )
        self.expert_bucket_deferred_step_ids = torch.full(
          (n_env, self.num_experts, self._NUM_ERROR_TYPES, self.expert_bucket_size),
          -1,
          device=device,
          dtype=torch.long,
        )
        self.expert_bucket_deferred_priorities = torch.zeros(
          (n_env, self.num_experts, self._NUM_ERROR_TYPES, self.expert_bucket_size),
          device=device,
          dtype=torch.float,
        )
        self.expert_bucket_deferred_ptr = torch.zeros(
          (n_env, self.num_experts, self._NUM_ERROR_TYPES),
          device=device,
          dtype=torch.long,
        )
        self.expert_bucket_deferred_count = torch.zeros(
          (n_env, self.num_experts, self._NUM_ERROR_TYPES),
          device=device,
          dtype=torch.long,
        )
      else:
        self.expert_bucket_deferred_slots = None
        self.expert_bucket_deferred_step_ids = None
        self.expert_bucket_deferred_priorities = None
        self.expert_bucket_deferred_ptr = None
        self.expert_bucket_deferred_count = None
      self._error_ids_flat = torch.arange(
        self._NUM_ERROR_TYPES, device=device, dtype=torch.long
      ).repeat_interleave(self.expert_bucket_size)
    else:
      self.expert_contrib = None
    self.ptr = 0
    self.td_errors = torch.full(
      (n_env, buffer_size), 1.0, device=device, dtype=torch.float
    )
    self.expert_sampling_weights: torch.Tensor | None = None
    self.expert_error_weights: torch.Tensor | None = None

  def _sample_recent_indices(self, batch_size: int) -> torch.Tensor | None:
    if batch_size <= 0:
      return None
    if self.replay_recent_steps <= 0:
      return None
    valid_size = min(self.buffer_size, self.ptr)
    if valid_size <= 0:
      return None
    steps = min(self.replay_recent_steps, valid_size)
    if steps <= 0:
      return None
    start = self.ptr - steps
    if self.ptr <= self.buffer_size:
      slots = torch.arange(start, self.ptr, device=self.device, dtype=torch.long)
    else:
      slots = (
        torch.arange(start, self.ptr, device=self.device, dtype=torch.long)
        % self.buffer_size
      )
    if slots.numel() == 1:
      return slots.expand(self.n_env, batch_size)
    pick = torch.randint(0, slots.numel(), (self.n_env, batch_size), device=self.device)
    return slots[pick]

  def update_td_error(
    self, env_ids: torch.Tensor, indices: torch.Tensor, td_errors: torch.Tensor
  ) -> None:
    if env_ids.numel() == 0:
      return
    td = td_errors.detach()
    td = td.to(self.td_errors.device)
    td = td.clamp_min(self.expert_replay_td_error_eps)
    self.td_errors[env_ids, indices] = td

  def set_expert_sampling_weights(
    self,
    expert_weights: torch.Tensor | None,
    error_weights: torch.Tensor | None = None,
  ) -> None:
    if expert_weights is None:
      self.expert_sampling_weights = None
    else:
      weights = expert_weights.detach().to(self.device)
      self.expert_sampling_weights = weights
    if error_weights is None:
      self.expert_error_weights = None
    else:
      self.expert_error_weights = error_weights.detach().to(self.device)

  def set_training_progress(self, progress: float) -> None:
    self.training_progress = float(min(max(progress, 0.0), 1.0))

  def _get_deferred_unlock_ratio(self) -> float:
    if not self.expert_deferred_enable:
      return 0.0
    max_ratio = min(max(self.expert_deferred_unlock_max_ratio, 0.0), 1.0)
    if max_ratio <= 0.0:
      return 0.0
    start = min(max(self.expert_deferred_unlock_start_fraction, 0.0), 1.0)
    end = min(max(self.expert_deferred_unlock_end_fraction, 0.0), 1.0)
    if end <= start:
      return max_ratio if self.training_progress >= start else 0.0
    if self.training_progress <= start:
      return 0.0
    if self.training_progress >= end:
      return max_ratio
    frac = (self.training_progress - start) / (end - start)
    return max_ratio * frac

  def _get_deferred_holdout_ratio(self) -> float:
    if not self.expert_deferred_enable:
      return 0.0
    max_ratio = min(max(self.expert_deferred_holdout_max_ratio, 0.0), 1.0)
    if max_ratio <= 0.0:
      return 0.0
    end = min(max(self.expert_deferred_holdout_end_fraction, 0.0), 1.0)
    if end <= 0.0:
      return 0.0
    if self.training_progress >= end:
      return 0.0
    remain = 1.0 - (self.training_progress / end)
    return max_ratio * remain

  def _sample_expert_bucket_indices(
    self,
    batch_size: int,
    *,
    max_age_override: int | None = None,
    recent_fallback: bool = False,
    from_deferred: bool = False,
  ) -> torch.Tensor | None:
    if batch_size <= 0:
      return None
    if self.expert_contrib is None or self.num_experts <= 0:
      return None
    if from_deferred and self.expert_bucket_deferred_slots is None:
      return None
    valid_size = min(self.buffer_size, self.ptr)
    if valid_size <= 0:
      return None

    effective_max_age = self.expert_replay_max_age
    if max_age_override is not None and max_age_override > 0:
      effective_max_age = (
        min(effective_max_age, max_age_override)
        if effective_max_age > 0
        else max_age_override
      )

    indices = torch.empty(
      (self.n_env, batch_size), device=self.device, dtype=torch.long
    )

    if self.expert_sampling_weights is None:
      base = batch_size // self.num_experts
      remainder = batch_size % self.num_experts
      counts = torch.full(
        (self.n_env, self.num_experts),
        base,
        device=self.device,
        dtype=torch.long,
      )
      if remainder > 0:
        scores = torch.rand((self.n_env, self.num_experts), device=self.device)
        extra = torch.topk(scores, k=remainder, dim=1).indices
        counts.scatter_add_(1, extra, torch.ones_like(extra, dtype=torch.long))
    else:
      weights = self.expert_sampling_weights
      weights = weights.clamp_min(1e-8)
      weights = weights / weights.sum()
      samples = torch.multinomial(
        weights, num_samples=batch_size * self.n_env, replacement=True
      ).view(self.n_env, batch_size)
      counts = torch.zeros(
        (self.n_env, self.num_experts), device=self.device, dtype=torch.long
      )
      counts.scatter_add_(1, samples, torch.ones_like(samples, dtype=torch.long))

    start = torch.zeros((self.n_env,), device=self.device, dtype=torch.long)
    max_count = int(counts.max().item())
    if max_count <= 0:
      return None
    slot_range = torch.arange(max_count, device=self.device).view(1, -1)

    recent_fallback_indices = None
    if recent_fallback and max_age_override is not None and max_age_override > 0:
      recent_fallback_indices = self._sample_recent_indices(max_count)

    for k in range(self.num_experts):
      count_k = counts[:, k]
      if count_k.max().item() == 0:
        continue

      if from_deferred and self.expert_bucket_deferred_slots is not None:
        slots = self.expert_bucket_deferred_slots[:, k].reshape(
          self.n_env, self._NUM_ERROR_TYPES * self.expert_bucket_size
        )
        step_ids = self.expert_bucket_deferred_step_ids[:, k].reshape(
          self.n_env, self._NUM_ERROR_TYPES * self.expert_bucket_size
        )
        priorities = self.expert_bucket_deferred_priorities[:, k].reshape(
          self.n_env, self._NUM_ERROR_TYPES * self.expert_bucket_size
        )
      else:
        slots = self.expert_bucket_slots[:, k].reshape(
          self.n_env, self._NUM_ERROR_TYPES * self.expert_bucket_size
        )
        step_ids = self.expert_bucket_step_ids[:, k].reshape(
          self.n_env, self._NUM_ERROR_TYPES * self.expert_bucket_size
        )
        priorities = self.expert_bucket_priorities[:, k].reshape(
          self.n_env, self._NUM_ERROR_TYPES * self.expert_bucket_size
        )

      slot_valid = slots.clamp(0, self.buffer_size - 1)
      valid = step_ids >= 0
      current_ids = torch.gather(self.step_ids, 1, slot_valid)
      valid = valid & (current_ids == step_ids)

      age = None
      if effective_max_age > 0 or self.expert_replay_age_tau > 0.0:
        age = (self.ptr - step_ids).clamp_min(0).float()
        if effective_max_age > 0:
          valid = valid & (age <= effective_max_age)

      weights = priorities.clamp_min(0.0) * valid.float()
      if age is not None and self.expert_replay_age_tau > 0.0:
        weights = weights * torch.exp(-age / self.expert_replay_age_tau)
      if self.expert_replay_use_td_error:
        td = torch.gather(self.td_errors, 1, slot_valid)
        td = td.clamp_min(self.expert_replay_td_error_eps)
        if self.expert_replay_td_error_alpha != 1.0:
          td = td.pow(self.expert_replay_td_error_alpha)
        weights = weights * td
      if self.expert_error_weights is not None and self._error_ids_flat is not None:
        err_w = self.expert_error_weights[k][self._error_ids_flat].unsqueeze(0)
        weights = weights * err_w
      valid_counts = valid.sum(dim=1)
      usable = valid_counts > 0
      row_sums = weights.sum(dim=1)
      uniform_mask = (row_sums == 0) & usable
      if torch.any(uniform_mask):
        weights[uniform_mask] = valid[uniform_mask].float()
        row_sums = weights.sum(dim=1)
      if torch.any(~usable):
        weights[~usable] = 1.0
      row_sums = weights.sum(dim=1)
      probs = weights / (row_sums.unsqueeze(1) + 1e-8)
      sampled = torch.multinomial(probs, num_samples=max_count, replacement=True)
      sampled_slots = torch.gather(slots, 1, sampled)

      if recent_fallback_indices is not None:
        fallback = recent_fallback_indices
      else:
        fallback = torch.randint(
          0, valid_size, (self.n_env, max_count), device=self.device
        )
      sampled_slots = torch.where(usable.unsqueeze(1), sampled_slots, fallback)

      take_mask = slot_range < count_k.unsqueeze(1)
      env_ids = torch.arange(self.n_env, device=self.device).unsqueeze(1)
      env_ids = env_ids.expand(-1, max_count)
      pos = start.unsqueeze(1) + slot_range
      indices[env_ids[take_mask], pos[take_mask]] = sampled_slots[take_mask]
      start = start + count_k

    return indices

  def extend(
    self,
    tensor_dict: TensorDict,
  ):
    observations = tensor_dict["observations"]
    actions = tensor_dict["actions"]
    rewards = tensor_dict["next"]["rewards"]
    dones = tensor_dict["next"]["dones"]
    truncations = tensor_dict["next"]["truncations"]
    next_observations = tensor_dict["next"]["observations"]

    ptr = self.ptr % self.buffer_size
    step_id = self.ptr
    self.observations[:, ptr] = observations
    self.actions[:, ptr] = actions
    self.rewards[:, ptr] = rewards
    self.dones[:, ptr] = dones
    self.truncations[:, ptr] = truncations
    self.next_observations[:, ptr] = next_observations
    self.step_ids[:, ptr] = step_id
    self.td_errors[:, ptr] = 1.0
    critic_observations = tensor_dict["critic_observations"]
    next_critic_observations = tensor_dict["next"]["critic_observations"]
    # Store full critic observations
    self.critic_observations[:, ptr] = critic_observations
    self.next_critic_observations[:, ptr] = next_critic_observations
    if self.expert_contrib is not None:
      if "expert_contrib" in tensor_dict:
        self.expert_contrib[:, ptr] = tensor_dict["expert_contrib"]
      else:
        self.expert_contrib[:, ptr] = 0.0

      if (
        "expert_assign_multi" in tensor_dict and "expert_priority_multi" in tensor_dict
      ):
        deferred_multi = tensor_dict.get("expert_deferred_multi", None)
        self._extend_expert_buckets(
          ptr,
          step_id,
          tensor_dict["expert_assign_multi"],
          tensor_dict["expert_priority_multi"],
          deferred_mask=deferred_multi,
        )
      elif "expert_assign" in tensor_dict and "expert_priority" in tensor_dict:
        # Backward-compatible single expert assignment path.
        self._extend_expert_buckets(
          ptr,
          step_id,
          tensor_dict["expert_assign"],
          tensor_dict["expert_priority"],
          deferred_mask=tensor_dict.get("expert_deferred", None),
        )
    self.ptr += 1

  def _extend_expert_buckets(
    self,
    ptr: int,
    step_id: int,
    expert_assign: torch.Tensor,
    priority: torch.Tensor,
    deferred_mask: torch.Tensor | None = None,
  ) -> None:
    expert_assign = expert_assign.to(self.device).long()
    priority = priority.to(self.device).float()
    if expert_assign.ndim == 1:
      expert_assign = expert_assign.unsqueeze(1)
    if priority.ndim == 1:
      priority = priority.unsqueeze(1)
    if expert_assign.shape != priority.shape:
      raise ValueError(
        "expert_assign and expert_priority shape mismatch: "
        f"{expert_assign.shape} vs {priority.shape}"
      )
    if deferred_mask is not None:
      deferred_mask = deferred_mask.to(self.device).bool()
      if deferred_mask.ndim == 1:
        deferred_mask = deferred_mask.unsqueeze(1)
      if deferred_mask.shape != expert_assign.shape:
        raise ValueError(
          "expert_assign and expert_deferred shape mismatch: "
          f"{expert_assign.shape} vs {deferred_mask.shape}"
        )
    else:
      deferred_mask = torch.zeros_like(expert_assign, dtype=torch.bool)

    env_ids_full = torch.arange(self.n_env, device=self.device, dtype=torch.long)
    num_labels = expert_assign.shape[1]
    holdout_ratio = self._get_deferred_holdout_ratio()
    self.last_deferred_holdout_ratio = (
      float(holdout_ratio) if self.expert_deferred_enable else 0.0
    )
    total_candidates = 0
    total_deferred_written = 0
    total_deferred_candidates = 0
    total_deferred_held_out = 0
    for i in range(num_labels):
      assign_i = expert_assign[:, i]
      priority_i = priority[:, i]
      valid = (assign_i >= 0) & (assign_i < self.num_experts) & (priority_i > 0.0)
      if not torch.any(valid):
        continue

      env_ids = env_ids_full[valid]
      k = assign_i[valid]
      label_deferred = deferred_mask[:, i][valid] if deferred_mask is not None else None
      # Single error-type bucket by design.
      holdout_mask = torch.zeros_like(k, dtype=torch.bool)
      if (
        self.expert_deferred_enable
        and self.expert_bucket_deferred_slots is not None
        and label_deferred is not None
        and torch.any(label_deferred)
      ):
        deferred_count = int(label_deferred.sum().item())
        total_deferred_candidates += deferred_count
        env_ids_d = env_ids[label_deferred]
        k_d = k[label_deferred]
        t_d = torch.zeros_like(k_d)
        pos_d = self.expert_bucket_deferred_ptr[env_ids_d, k_d, t_d]
        self.expert_bucket_deferred_slots[env_ids_d, k_d, t_d, pos_d] = ptr
        self.expert_bucket_deferred_step_ids[env_ids_d, k_d, t_d, pos_d] = step_id
        self.expert_bucket_deferred_priorities[env_ids_d, k_d, t_d, pos_d] = priority_i[
          valid
        ][label_deferred]

        next_pos_d = (pos_d + 1) % self.expert_bucket_size
        self.expert_bucket_deferred_ptr[env_ids_d, k_d, t_d] = next_pos_d
        current_count_d = self.expert_bucket_deferred_count[env_ids_d, k_d, t_d]
        new_count_d = torch.clamp(current_count_d + 1, max=self.expert_bucket_size)
        self.expert_bucket_deferred_count[env_ids_d, k_d, t_d] = new_count_d
        total_deferred_written += deferred_count

        if holdout_ratio > 0.0:
          rand_keep = torch.rand(deferred_count, device=self.device) < holdout_ratio
          if torch.any(rand_keep):
            holdout_mask[label_deferred] = rand_keep
            total_deferred_held_out += int(rand_keep.sum().item())

      # Keep normal buckets fully identical to the baseline path.
      normal_mask = ~holdout_mask
      if torch.any(normal_mask):
        env_ids_n = env_ids[normal_mask]
        k_n = k[normal_mask]
        t_n = torch.zeros_like(k_n)
        pos_n = self.expert_bucket_ptr[env_ids_n, k_n, t_n]

        self.expert_bucket_slots[env_ids_n, k_n, t_n, pos_n] = ptr
        self.expert_bucket_step_ids[env_ids_n, k_n, t_n, pos_n] = step_id
        self.expert_bucket_priorities[env_ids_n, k_n, t_n, pos_n] = priority_i[valid][
          normal_mask
        ]

        next_pos_n = (pos_n + 1) % self.expert_bucket_size
        self.expert_bucket_ptr[env_ids_n, k_n, t_n] = next_pos_n

        current_count_n = self.expert_bucket_count[env_ids_n, k_n, t_n]
        new_count_n = torch.clamp(current_count_n + 1, max=self.expert_bucket_size)
        self.expert_bucket_count[env_ids_n, k_n, t_n] = new_count_n
      total_candidates += int(valid.sum().item())

    if self.expert_deferred_enable:
      if total_candidates > 0:
        self.last_deferred_write_fraction = float(total_deferred_written) / float(
          total_candidates
        )
      else:
        self.last_deferred_write_fraction = 0.0
      if total_deferred_candidates > 0:
        self.last_deferred_holdout_applied_fraction = float(
          total_deferred_held_out
        ) / float(total_deferred_candidates)
      else:
        self.last_deferred_holdout_applied_fraction = 0.0
    else:
      self.last_deferred_holdout_ratio = 0.0
      self.last_deferred_holdout_applied_fraction = 0.0

  @torch.no_grad()
  def sample_muscle(self, batch_size: int):
    # Expert-buffer sampling with recent mix sourced from expert buckets.
    if self.expert_contrib is None or self.num_experts <= 0:
      return self.sample(batch_size)
    if self.n_steps != 1:
      return self.sample(batch_size)

    valid_size = min(self.buffer_size, self.ptr)
    if valid_size <= 0:
      return self.sample(batch_size)

    recent_batch = int(batch_size * self.replay_recent_ratio)
    recent_batch = min(max(recent_batch, 0), batch_size)
    remaining = batch_size - recent_batch
    expert_batch = int(remaining * self._EXPERT_SAMPLE_RATIO)
    expert_batch = min(expert_batch, remaining)
    global_batch = remaining - expert_batch

    indices = torch.empty(
      (self.n_env, batch_size), device=self.device, dtype=torch.long
    )

    start_offset = 0
    if recent_batch > 0:
      recent_idx = self._sample_recent_indices(recent_batch)
      if recent_idx is not None:
        indices[:, :recent_batch] = recent_idx
        start_offset = recent_batch
      else:
        recent_batch = 0
        remaining = batch_size
        expert_batch = int(remaining * self._EXPERT_SAMPLE_RATIO)
        expert_batch = min(expert_batch, remaining)
        global_batch = remaining - expert_batch

    if global_batch > 0:
      indices[:, start_offset : start_offset + global_batch] = torch.randint(
        0, valid_size, (self.n_env, global_batch), device=self.device
      )
      start_offset += global_batch

    deferred_unlock_ratio = self._get_deferred_unlock_ratio()
    self.last_deferred_unlock_ratio = float(deferred_unlock_ratio)
    deferred_sample_fraction = 0.0

    if expert_batch > 0:
      deferred_target = 0
      if self.expert_deferred_enable and deferred_unlock_ratio > 0.0:
        deferred_target = int(expert_batch * deferred_unlock_ratio)
      deferred_target = min(max(deferred_target, 0), expert_batch)
      normal_target = expert_batch - deferred_target

      pieces = []
      if normal_target > 0:
        expert_idx_normal = self._sample_expert_bucket_indices(normal_target)
        if expert_idx_normal is None:
          expert_idx_normal = torch.randint(
            0, valid_size, (self.n_env, normal_target), device=self.device
          )
        pieces.append(expert_idx_normal)

      deferred_taken = 0
      if deferred_target > 0:
        expert_idx_deferred = self._sample_expert_bucket_indices(
          deferred_target,
          from_deferred=True,
        )
        if expert_idx_deferred is not None:
          pieces.append(expert_idx_deferred)
          deferred_taken = deferred_target
        else:
          # Fall back to normal expert buckets to keep the sampler stable.
          expert_idx_fallback = self._sample_expert_bucket_indices(deferred_target)
          if expert_idx_fallback is None:
            expert_idx_fallback = torch.randint(
              0, valid_size, (self.n_env, deferred_target), device=self.device
            )
          pieces.append(expert_idx_fallback)

      if pieces:
        expert_idx = torch.cat(pieces, dim=1)
      else:
        expert_idx = torch.randint(
          0, valid_size, (self.n_env, expert_batch), device=self.device
        )
      deferred_sample_fraction = (
        float(deferred_taken) / float(expert_batch) if expert_batch > 0 else 0.0
      )
      self.last_deferred_sample_fraction = deferred_sample_fraction
      indices[:, start_offset : start_offset + expert_batch] = expert_idx
      start_offset += expert_batch
    else:
      self.last_deferred_sample_fraction = 0.0

    perm = torch.rand((self.n_env, batch_size), device=self.device).argsort(dim=1)
    indices = torch.gather(indices, 1, perm)

    obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
    act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
    observations = torch.gather(self.observations, 1, obs_indices).reshape(
      self.n_env * batch_size, self.n_obs
    )
    next_observations = torch.gather(self.next_observations, 1, obs_indices).reshape(
      self.n_env * batch_size, self.n_obs
    )
    actions = torch.gather(self.actions, 1, act_indices).reshape(
      self.n_env * batch_size, self.n_act
    )

    rewards = torch.gather(self.rewards, 1, indices).reshape(self.n_env * batch_size)
    dones = torch.gather(self.dones, 1, indices).reshape(self.n_env * batch_size)
    truncations = torch.gather(self.truncations, 1, indices).reshape(
      self.n_env * batch_size
    )
    effective_n_steps = torch.ones_like(dones)

    critic_obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs)
    critic_observations = torch.gather(
      self.critic_observations, 1, critic_obs_indices
    ).reshape(self.n_env * batch_size, self.n_critic_obs)
    next_critic_observations = torch.gather(
      self.next_critic_observations, 1, critic_obs_indices
    ).reshape(self.n_env * batch_size, self.n_critic_obs)

    out = TensorDict(
      {
        "observations": observations,
        "actions": actions,
        "next": {
          "rewards": rewards,
          "dones": dones,
          "truncations": truncations,
          "observations": next_observations,
          "effective_n_steps": effective_n_steps,
        },
      },
      batch_size=self.n_env * batch_size,
    )
    out["critic_observations"] = critic_observations
    out["next"]["critic_observations"] = next_critic_observations
    if self.expert_contrib is not None:
      contrib_indices = indices.unsqueeze(-1).expand(-1, -1, self.num_experts)
      expert_contrib = torch.gather(self.expert_contrib, 1, contrib_indices).reshape(
        self.n_env * batch_size, self.num_experts
      )
      out["expert_contrib"] = expert_contrib
    env_ids = (
      torch.arange(self.n_env, device=self.device)
      .unsqueeze(1)
      .expand(-1, batch_size)
      .reshape(-1)
    )
    out["buffer_env_ids"] = env_ids
    out["buffer_indices"] = indices.reshape(-1)
    return out

  def _collect_expert_entries(
    self, env_id: int, expert_id: int
  ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    slots = self.expert_bucket_slots[env_id, expert_id].reshape(-1)
    step_ids = self.expert_bucket_step_ids[env_id, expert_id].reshape(-1)
    priorities = self.expert_bucket_priorities[env_id, expert_id].reshape(-1)
    valid = step_ids >= 0
    if not torch.any(valid):
      return None, None
    slot_valid = slots.clamp(0, self.buffer_size - 1)
    current_ids = self.step_ids[env_id, slot_valid]
    valid = valid & (current_ids == step_ids)
    if not torch.any(valid):
      return None, None
    return slot_valid[valid], priorities[valid]

  @torch.no_grad()
  def sample_quota(self, batch_size: int, *, alpha: float = 1.0, mix: float = 0.0):
    # Fall back to uniform sampling if not configured or unsupported.
    if self.expert_contrib is None or self.num_experts <= 0:
      return self.sample(batch_size)
    if self.n_steps != 1:
      return self.sample(batch_size)

    valid_size = min(self.buffer_size, self.ptr)
    if valid_size <= 0:
      return self.sample(batch_size)

    # Per-env sampling indices (vectorized over all envs — no Python loop over n_env)
    counts = [batch_size // self.num_experts] * self.num_experts
    for i in range(batch_size % self.num_experts):
      counts[i] += 1

    # weights_kne: [K, n_env, valid_size] — permute for easier per-expert slicing
    weights_kne = (
      self.expert_contrib[:, :valid_size, :]  # [n_env, valid_size, K]
      .permute(2, 0, 1)                        # [K, n_env, valid_size]
      .clamp_min(0.0)
    )
    if alpha != 1.0:
      weights_kne = weights_kne.pow(alpha)
    if mix > 0.0:
      uniform = torch.full_like(weights_kne, 1.0 / float(valid_size))
      weights_kne = (1.0 - mix) * weights_kne + mix * uniform

    # Replace zero-weight rows with uniform — fully on-device, no Python sync
    weight_sums = weights_kne.sum(dim=2, keepdim=True)  # [K, n_env, 1]
    uniform_fallback = torch.ones_like(weights_kne) / float(valid_size)
    weights_kne = torch.where(weight_sums <= 0, uniform_fallback, weights_kne)

    # Batched multinomial: one call per expert (num_experts iterations, not n_env)
    all_idx = []
    for k, count in enumerate(counts):
      if count <= 0:
        continue
      w_k = weights_kne[k]  # [n_env, valid_size]
      idx_k = torch.multinomial(w_k, num_samples=count, replacement=True)  # [n_env, count]
      all_idx.append(idx_k)

    indices = torch.cat(all_idx, dim=1)  # [n_env, batch_size]

    # Vectorized shuffle to avoid expert-ordered batches
    perm = torch.argsort(
      torch.rand(self.n_env, batch_size, device=self.device), dim=1
    )
    indices = torch.gather(indices, 1, perm)

    obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
    act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
    observations = torch.gather(self.observations, 1, obs_indices).reshape(
      self.n_env * batch_size, self.n_obs
    )
    next_observations = torch.gather(self.next_observations, 1, obs_indices).reshape(
      self.n_env * batch_size, self.n_obs
    )
    actions = torch.gather(self.actions, 1, act_indices).reshape(
      self.n_env * batch_size, self.n_act
    )

    rewards = torch.gather(self.rewards, 1, indices).reshape(self.n_env * batch_size)
    dones = torch.gather(self.dones, 1, indices).reshape(self.n_env * batch_size)
    truncations = torch.gather(self.truncations, 1, indices).reshape(
      self.n_env * batch_size
    )
    effective_n_steps = torch.ones_like(dones)

    critic_obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs)
    critic_observations = torch.gather(
      self.critic_observations, 1, critic_obs_indices
    ).reshape(self.n_env * batch_size, self.n_critic_obs)
    next_critic_observations = torch.gather(
      self.next_critic_observations, 1, critic_obs_indices
    ).reshape(self.n_env * batch_size, self.n_critic_obs)

    out = TensorDict(
      {
        "observations": observations,
        "actions": actions,
        "next": {
          "rewards": rewards,
          "dones": dones,
          "truncations": truncations,
          "observations": next_observations,
          "effective_n_steps": effective_n_steps,
        },
      },
      batch_size=self.n_env * batch_size,
    )
    out["critic_observations"] = critic_observations
    out["next"]["critic_observations"] = next_critic_observations
    if self.expert_contrib is not None:
      contrib_indices = indices.unsqueeze(-1).expand(-1, -1, self.num_experts)
      expert_contrib = torch.gather(self.expert_contrib, 1, contrib_indices).reshape(
        self.n_env * batch_size, self.num_experts
      )
      out["expert_contrib"] = expert_contrib
    env_ids = (
      torch.arange(self.n_env, device=self.device)
      .unsqueeze(1)
      .expand(-1, batch_size)
      .reshape(-1)
    )
    out["buffer_env_ids"] = env_ids
    out["buffer_indices"] = indices.reshape(-1)
    return out

  @torch.no_grad()
  def sample(self, batch_size: int):
    # we will sample n_env * batch_size transitions

    if self.n_steps == 1:
      valid_size = min(self.buffer_size, self.ptr)
      recent_batch = int(batch_size * self.replay_recent_ratio)
      recent_batch = min(max(recent_batch, 0), batch_size)
      uniform_batch = batch_size - recent_batch
      indices = torch.empty(
        (self.n_env, batch_size), device=self.device, dtype=torch.long
      )
      start_offset = 0
      if recent_batch > 0:
        recent_idx = self._sample_recent_indices(recent_batch)
        if recent_idx is not None:
          indices[:, :recent_batch] = recent_idx
          start_offset = recent_batch
        else:
          uniform_batch = batch_size
          recent_batch = 0
      if uniform_batch > 0:
        indices[:, start_offset : start_offset + uniform_batch] = torch.randint(
          0, valid_size, (self.n_env, uniform_batch), device=self.device
        )
      perm = torch.rand((self.n_env, batch_size), device=self.device).argsort(dim=1)
      indices = torch.gather(indices, 1, perm)
      obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
      act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
      observations = torch.gather(self.observations, 1, obs_indices).reshape(
        self.n_env * batch_size, self.n_obs
      )
      next_observations = torch.gather(self.next_observations, 1, obs_indices).reshape(
        self.n_env * batch_size, self.n_obs
      )
      actions = torch.gather(self.actions, 1, act_indices).reshape(
        self.n_env * batch_size, self.n_act
      )

      rewards = torch.gather(self.rewards, 1, indices).reshape(self.n_env * batch_size)
      dones = torch.gather(self.dones, 1, indices).reshape(self.n_env * batch_size)
      truncations = torch.gather(self.truncations, 1, indices).reshape(
        self.n_env * batch_size
      )
      effective_n_steps = torch.ones_like(dones)
      # Gather full critic observations
      critic_obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs)
      critic_observations = torch.gather(
        self.critic_observations, 1, critic_obs_indices
      ).reshape(self.n_env * batch_size, self.n_critic_obs)
      next_critic_observations = torch.gather(
        self.next_critic_observations, 1, critic_obs_indices
      ).reshape(self.n_env * batch_size, self.n_critic_obs)
    else:
      # Sample base indices
      if self.ptr >= self.buffer_size:
        # When the buffer is full, there is no protection against sampling across different episodes
        # We avoid this by temporarily setting self.pos - 1 to truncated = True if not done
        current_pos = self.ptr % self.buffer_size
        curr_truncations = self.truncations[:, current_pos - 1].clone()
        self.truncations[:, current_pos - 1] = torch.logical_not(
          self.dones[:, current_pos - 1]
        )
        indices = torch.randint(
          0,
          self.buffer_size,
          (self.n_env, batch_size),
          device=self.device,
        )
      else:
        # Buffer not full - ensure n-step sequence doesn't exceed valid data
        max_start_idx = max(1, self.ptr - self.n_steps + 1)
        indices = torch.randint(
          0,
          max_start_idx,
          (self.n_env, batch_size),
          device=self.device,
        )
      obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
      act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)

      # Get base transitions
      observations = torch.gather(self.observations, 1, obs_indices).reshape(
        self.n_env * batch_size, self.n_obs
      )
      actions = torch.gather(self.actions, 1, act_indices).reshape(
        self.n_env * batch_size, self.n_act
      )
      # Gather full critic observations
      critic_obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs)
      critic_observations = torch.gather(
        self.critic_observations, 1, critic_obs_indices
      ).reshape(self.n_env * batch_size, self.n_critic_obs)

      # Create sequential indices for each sample
      # This creates a [n_env, batch_size, n_step] tensor of indices
      seq_offsets = torch.arange(self.n_steps, device=self.device).view(1, 1, -1)
      all_indices = (indices.unsqueeze(-1) + seq_offsets) % self.buffer_size

      # Gather all rewards and terminal flags
      all_rewards = torch.gather(
        self.rewards.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
      )
      all_dones = torch.gather(
        self.dones.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
      )
      all_truncations = torch.gather(
        self.truncations.unsqueeze(-1).expand(-1, -1, self.n_steps),
        1,
        all_indices,
      )

      # Create masks for rewards *after* first done
      all_dones_shifted = torch.cat(
        [torch.zeros_like(all_dones[:, :, :1]), all_dones[:, :, :-1]], dim=2
      )
      done_masks = torch.cumprod(1.0 - all_dones_shifted, dim=2)
      effective_n_steps = done_masks.sum(2)

      # Create discount factors
      discounts = torch.pow(self.gamma, torch.arange(self.n_steps, device=self.device))

      # Apply masks and discounts to rewards
      masked_rewards = all_rewards * done_masks
      discounted_rewards = masked_rewards * discounts.view(1, 1, -1)

      # Sum rewards along the n_step dimension
      n_step_rewards = discounted_rewards.sum(dim=2)

      # Find index of first done or truncation or last step for each sequence
      first_done = torch.argmax((all_dones > 0).float(), dim=2)
      first_trunc = torch.argmax((all_truncations > 0).float(), dim=2)

      # Handle case where there are no dones or truncations
      no_dones = all_dones.sum(dim=2) == 0
      no_truncs = all_truncations.sum(dim=2) == 0

      # When no dones or truncs, use the last index
      first_done = torch.where(no_dones, self.n_steps - 1, first_done)
      first_trunc = torch.where(no_truncs, self.n_steps - 1, first_trunc)

      # Take the minimum (first) of done or truncation
      final_indices = torch.minimum(first_done, first_trunc)

      # Create indices to gather the final next observations
      final_next_obs_indices = torch.gather(
        all_indices, 2, final_indices.unsqueeze(-1)
      ).squeeze(-1)

      # Gather final values
      final_next_observations = self.next_observations.gather(
        1, final_next_obs_indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
      )
      final_dones = self.dones.gather(1, final_next_obs_indices)
      final_truncations = self.truncations.gather(1, final_next_obs_indices)

      # Gather final next critic observations directly
      final_next_critic_observations = self.next_critic_observations.gather(
        1,
        final_next_obs_indices.unsqueeze(-1).expand(-1, -1, self.n_critic_obs),
      )
      next_critic_observations = final_next_critic_observations.reshape(
        self.n_env * batch_size, self.n_critic_obs
      )

      # Reshape everything to batch dimension
      rewards = n_step_rewards.reshape(self.n_env * batch_size)
      dones = final_dones.reshape(self.n_env * batch_size)
      truncations = final_truncations.reshape(self.n_env * batch_size)
      effective_n_steps = effective_n_steps.reshape(self.n_env * batch_size)
      next_observations = final_next_observations.reshape(
        self.n_env * batch_size, self.n_obs
      )

    out = TensorDict(
      {
        "observations": observations,
        "actions": actions,
        "next": {
          "rewards": rewards,
          "dones": dones,
          "truncations": truncations,
          "observations": next_observations,
          "effective_n_steps": effective_n_steps,
        },
      },
      batch_size=self.n_env * batch_size,
    )
    out["critic_observations"] = critic_observations
    out["next"]["critic_observations"] = next_critic_observations
    if self.expert_contrib is not None:
      contrib_indices = indices.unsqueeze(-1).expand(-1, -1, self.num_experts)
      expert_contrib = torch.gather(self.expert_contrib, 1, contrib_indices).reshape(
        self.n_env * batch_size, self.num_experts
      )
      out["expert_contrib"] = expert_contrib
    env_ids = (
      torch.arange(self.n_env, device=self.device)
      .unsqueeze(1)
      .expand(-1, batch_size)
      .reshape(-1)
    )
    out["buffer_env_ids"] = env_ids
    out["buffer_indices"] = indices.reshape(-1)

    if self.n_steps > 1 and self.ptr >= self.buffer_size:
      # Roll back the truncation flags introduced for safe sampling
      self.truncations[:, current_pos - 1] = curr_truncations
    return out


class EmpiricalNormalization(nn.Module):
  """Normalize mean and variance of values based on empirical values."""

  def __init__(self, shape, device, eps=1e-2, until=None):
    """Initialize EmpiricalNormalization module.

    Args:
      shape (int or tuple of int): Shape of input values except batch axis.
      eps (float): Small value for stability.
      until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
      exceeds it.
    """
    super().__init__()
    self.eps = eps
    self.until = until
    self.device = device
    self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0).to(device))
    self.register_buffer("_var", torch.ones(shape).unsqueeze(0).to(device))
    self.register_buffer("_std", torch.ones(shape).unsqueeze(0).to(device))
    self.register_buffer("count", torch.tensor(0, dtype=torch.long).to(device))

  @property
  def mean(self):
    return self._mean.squeeze(0).clone()

  @property
  def std(self):
    return self._std.squeeze(0).clone()

  @torch.no_grad()
  def forward(
    self, x: torch.Tensor, center: bool = True, update: bool = True
  ) -> torch.Tensor:
    if not torch.onnx.is_in_onnx_export():
      if x.shape[1:] != self._mean.shape[1:]:
        raise ValueError(
          f"Expected input of shape (*,{self._mean.shape[1:]}), got {x.shape}"
        )

    if self.training and update:
      self.update(x)
    if center:
      return (x - self._mean) / (self._std + self.eps)
    return x / (self._std + self.eps)

  @torch.jit.unused
  def update(self, x):
    if self.until is not None and self.count >= self.until:
      return

    if dist.is_available() and dist.is_initialized():
      # Calculate global batch size arithmetically
      local_batch_size = x.shape[0]
      world_size = dist.get_world_size()
      global_batch_size = world_size * local_batch_size

      # Calculate the stats
      x_shifted = x - self._mean
      local_sum_shifted = torch.sum(x_shifted, dim=0, keepdim=True)
      local_sum_sq_shifted = torch.sum(x_shifted.pow(2), dim=0, keepdim=True)

      # Sync the stats across all processes
      stats_to_sync = torch.cat([local_sum_shifted, local_sum_sq_shifted], dim=0)
      dist.all_reduce(stats_to_sync, op=dist.ReduceOp.SUM)
      global_sum_shifted, global_sum_sq_shifted = stats_to_sync

      # Calculate the mean and variance of the global batch
      batch_mean_shifted = global_sum_shifted / global_batch_size
      batch_var = global_sum_sq_shifted / global_batch_size - batch_mean_shifted.pow(2)
      batch_mean = batch_mean_shifted + self._mean

    else:
      global_batch_size = x.shape[0]
      batch_mean = torch.mean(x, dim=0, keepdim=True)
      batch_var = torch.var(x, dim=0, keepdim=True, unbiased=False)

    new_count = self.count + global_batch_size

    # Update mean
    delta = batch_mean - self._mean
    self._mean.copy_(self._mean + delta * (global_batch_size / new_count))

    # Update variance
    delta2 = batch_mean - self._mean
    m_a = self._var * self.count
    m_b = batch_var * global_batch_size
    M2 = m_a + m_b + delta2.pow(2) * (self.count * global_batch_size / new_count)
    self._var.copy_(M2 / new_count)
    self._std.copy_(self._var.sqrt())
    self.count.copy_(new_count)

  @torch.jit.unused
  def inverse(self, y):
    return y * (self._std + self.eps) + self._mean


def cpu_state(sd):
  # detach & move to host without locking the compute stream
  return {k: v.detach().to("cpu", non_blocking=True) for k, v in sd.items()}


def save_params(
  global_step: int,
  actor: nn.Module,
  qnet: nn.Module,
  qnet_target: nn.Module,
  log_alpha: torch.Tensor,
  obs_normalizer: nn.Module,
  critic_obs_normalizer: nn.Module,
  actor_optimizer: torch.optim.Optimizer,
  q_optimizer: torch.optim.Optimizer,
  alpha_optimizer: torch.optim.Optimizer,
  scaler: GradScaler,
  args: FastSACConfig,
  save_path: str,
  save_fn=torch.save,
  metadata: dict[str, Any] | None = None,
  env_state: dict[str, torch.Tensor | float] | None = None,
):
  """Save model parameters and training configuration to disk."""
  os.makedirs(os.path.dirname(save_path), exist_ok=True)
  save_dict = {
    "actor_state_dict": cpu_state(actor.state_dict()),
    "qnet_state_dict": cpu_state(qnet.state_dict()),
    "qnet_target_state_dict": cpu_state(qnet_target.state_dict()),
    "log_alpha": log_alpha.detach().cpu(),
    "obs_normalizer_state": (
      cpu_state(obs_normalizer.state_dict())
      if hasattr(obs_normalizer, "state_dict")
      else None
    ),
    "critic_obs_normalizer_state": (
      cpu_state(critic_obs_normalizer.state_dict())
      if hasattr(critic_obs_normalizer, "state_dict")
      else None
    ),
    "actor_optimizer_state_dict": actor_optimizer.state_dict(),
    "q_optimizer_state_dict": q_optimizer.state_dict(),
    "alpha_optimizer_state_dict": alpha_optimizer.state_dict(),
    "grad_scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    "args": vars(args),  # Save all arguments
    "global_step": global_step,
  }
  if env_state:
    save_dict["env_state"] = env_state
  if metadata:
    save_dict.update(metadata)
  save_fn(save_dict, save_path)
  print(f"Saved parameters and configuration to {save_path}")
