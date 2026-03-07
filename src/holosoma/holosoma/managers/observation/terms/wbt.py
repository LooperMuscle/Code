"""Whole body tracking observation terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.utils.rotations import quat_error_magnitude, quat_rotate_inverse, quaternion_to_matrix, subtract_frame_transforms
from holosoma.utils.torch_utils import get_axis_params, to_torch

if TYPE_CHECKING:
    from holosoma.envs.wbt.wbt_manager import WholeBodyTrackingManager


#########################################################################################################
## terms same to managers/observation/terms/locomotion.py
#########################################################################################################
def _base_quat(env: WholeBodyTrackingManager) -> torch.Tensor:
    return env.base_quat


def gravity_vector(env: WholeBodyTrackingManager, up_axis_idx: int = 2) -> torch.Tensor:
    axis = to_torch(get_axis_params(-1.0, up_axis_idx), device=env.device)
    return axis.unsqueeze(0).expand(env.num_envs, -1)


def base_forward_vector(env: WholeBodyTrackingManager) -> torch.Tensor:
    axis = to_torch([1.0, 0.0, 0.0], device=env.device)
    return axis.unsqueeze(0).expand(env.num_envs, -1)


def get_base_lin_vel(env: WholeBodyTrackingManager) -> torch.Tensor:
    root_states = env.simulator.robot_root_states
    lin_vel_world = root_states[:, 7:10]
    return quat_rotate_inverse(_base_quat(env), lin_vel_world, w_last=True)


def get_base_ang_vel(env: WholeBodyTrackingManager) -> torch.Tensor:
    ang_vel_world = env.simulator.robot_root_states[:, 10:13]
    return quat_rotate_inverse(_base_quat(env), ang_vel_world, w_last=True)


def get_projected_gravity(env: WholeBodyTrackingManager) -> torch.Tensor:
    return quat_rotate_inverse(_base_quat(env), gravity_vector(env), w_last=True)


def base_lin_vel(env: WholeBodyTrackingManager) -> torch.Tensor:
    """Base linear velocity in base frame.

    Returns:
        Tensor of shape [num_envs, 3]

    Equivalent to:
        env._get_obs_base_lin_vel()
    """
    return get_base_lin_vel(env)


def base_ang_vel(env: WholeBodyTrackingManager) -> torch.Tensor:
    """Base angular velocity in base frame.

    Returns:
        Tensor of shape [num_envs, 3]

    Equivalent to:
        env._get_obs_base_ang_vel()
    """
    return get_base_ang_vel(env)


def projected_gravity(env: WholeBodyTrackingManager) -> torch.Tensor:
    """Gravity vector projected into base frame.

    Returns:
        Tensor of shape [num_envs, 3]

    Equivalent to:
        env._get_obs_projected_gravity()
    """
    return get_projected_gravity(env)


def dof_pos(env: WholeBodyTrackingManager) -> torch.Tensor:
    """Joint positions relative to default positions.

    Returns:
        Tensor of shape [num_envs, num_dof]

    Equivalent to:
        env._get_obs_dof_pos()
    """
    return env.simulator.dof_pos - env.default_dof_pos


def dof_vel(env: WholeBodyTrackingManager) -> torch.Tensor:
    """Joint velocities.

    Returns:
        Tensor of shape [num_envs, num_dof]

    Equivalent to:
        env._get_obs_dof_vel()
    """
    return env.simulator.dof_vel


def actions(env: WholeBodyTrackingManager) -> torch.Tensor:
    """Last actions taken by the policy.

    Returns:
        Tensor of shape [num_envs, num_actions]

    Equivalent to:
        env._get_obs_actions()
    """
    return env.action_manager.action


#########################################################################################################
## terms specific to Whole Body Tracking
#########################################################################################################


def _get_motion_command_and_assert_type(env: WholeBodyTrackingManager) -> MotionCommand:
    motion_command = env.command_manager.get_state("motion_command")
    assert motion_command is not None, "motion_command not found in command manager"
    assert isinstance(motion_command, MotionCommand), f"Expected MotionCommand, got {type(motion_command)}"
    return motion_command


def motion_command(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    return motion_command.command


def motion_ref_pos_b(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    pos, _ = subtract_frame_transforms(
        motion_command.robot_ref_pos_w,
        motion_command.robot_ref_quat_w,
        motion_command.ref_pos_w,
        motion_command.ref_quat_w,
    )
    return pos.view(env.num_envs, -1)


def motion_ref_ori_b(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    _, ori = subtract_frame_transforms(
        motion_command.robot_ref_pos_w,
        motion_command.robot_ref_quat_w,
        motion_command.ref_pos_w,
        motion_command.ref_quat_w,
    )
    mat = quaternion_to_matrix(ori, w_last=True)
    return mat[..., :2].reshape(mat.shape[0], -1)


def _compute_motion_phase(env: WholeBodyTrackingManager) -> tuple[torch.Tensor, torch.Tensor]:
    motion_command = _get_motion_command_and_assert_type(env)
    total = int(getattr(motion_command.motion, "time_step_total", 0))
    if total <= 1:
        max_len = max(1, int(env.max_episode_length))
        phi = env.episode_length_buf.float() / float(max_len)
        fallback = torch.ones_like(phi)
        return phi.clamp(0.0, 1.0), fallback
    phi = motion_command.time_steps.float() / float(max(1, total - 1))
    fallback = torch.zeros_like(phi)
    return phi.clamp(0.0, 1.0), fallback


def motion_phase_features(env: WholeBodyTrackingManager) -> torch.Tensor:
    phi, _ = _compute_motion_phase(env)
    sin_phi = torch.sin(2.0 * torch.pi * phi)
    cos_phi = torch.cos(2.0 * torch.pi * phi)
    return torch.stack([sin_phi, cos_phi, phi], dim=-1)


def motion_phase_fallback(env: WholeBodyTrackingManager) -> torch.Tensor:
    _, fallback = _compute_motion_phase(env)
    return fallback.unsqueeze(-1)


def motion_tracking_errors(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    metrics = getattr(motion_command, "metrics", {})
    if (
        "motion/error_ref_pos" in metrics
        and "motion/error_ref_rot" in metrics
        and "motion/error_ref_lin_vel" in metrics
        and "motion/error_ref_ang_vel" in metrics
    ):
        return torch.stack(
            [
                metrics["motion/error_ref_pos"],
                metrics["motion/error_ref_rot"],
                metrics["motion/error_ref_lin_vel"],
                metrics["motion/error_ref_ang_vel"],
            ],
            dim=-1,
        )
    error_ref_pos = torch.norm(motion_command.ref_pos_w - motion_command.robot_ref_pos_w, dim=-1)
    error_ref_rot = quat_error_magnitude(motion_command.ref_quat_w, motion_command.robot_ref_quat_w, w_last=True)
    error_ref_lin_vel = torch.norm(motion_command.ref_lin_vel_w - motion_command.robot_ref_lin_vel_w, dim=-1)
    error_ref_ang_vel = torch.norm(motion_command.ref_ang_vel_w - motion_command.robot_ref_ang_vel_w, dim=-1)
    return torch.stack([error_ref_pos, error_ref_rot, error_ref_lin_vel, error_ref_ang_vel], dim=-1)


def motion_joint_action_target(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    target_pos = motion_command.joint_pos
    default_pos = env.default_dof_pos
    scale = float(env.robot_config.control.action_scale)
    scale = max(scale, 1e-6)
    return (target_pos - default_pos) / scale


def _get_wbt_feet_indices(env: WholeBodyTrackingManager) -> torch.Tensor:
    cached = getattr(env, "_wbt_feet_body_indices", None)
    if cached is not None:
        return cached
    motion_command = _get_motion_command_and_assert_type(env)
    candidate_names = [
        name for name in motion_command.motion_cfg.body_names_to_track if "ankle_roll_link" in name.lower()
    ]
    if not candidate_names:
        candidate_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    indices = []
    for name in candidate_names:
        try:
            indices.append(int(env.simulator.find_rigid_body_indice(name)))
        except Exception:
            continue
    if not indices:
        indices = [0, 0]
    idx_tensor = torch.tensor(indices, dtype=torch.long, device=env.device)
    setattr(env, "_wbt_feet_body_indices", idx_tensor)
    return idx_tensor


def feet_contact_flags(env: WholeBodyTrackingManager, num_feet: int = 2) -> torch.Tensor:
    try:
        feet_indices = _get_wbt_feet_indices(env)
        contact = env.simulator.contact_forces[:, feet_indices, 2] > 1.0
        contact = contact.float()
    except Exception:
        contact = torch.zeros((env.num_envs, int(num_feet)), device=env.device)
    if contact.shape[1] < num_feet:
        pad = torch.zeros((env.num_envs, num_feet - contact.shape[1]), device=env.device)
        contact = torch.cat([contact, pad], dim=1)
    elif contact.shape[1] > num_feet:
        contact = contact[:, :num_feet]
    return contact


def motion_ref_vels(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    return torch.cat([motion_command.ref_lin_vel_w, motion_command.ref_ang_vel_w], dim=-1)


def robot_body_pos_b(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)

    num_bodies = len(motion_command.motion_cfg.body_names_to_track)
    pos_b, _ = subtract_frame_transforms(
        motion_command.robot_ref_pos_w[:, None, :].repeat(1, num_bodies, 1),
        motion_command.robot_ref_quat_w[:, None, :].repeat(1, num_bodies, 1),
        motion_command.robot_body_pos_w,
        motion_command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)

    num_bodies = len(motion_command.motion_cfg.body_names_to_track)
    _, ori_b = subtract_frame_transforms(
        motion_command.robot_ref_pos_w[:, None, :].repeat(1, num_bodies, 1),
        motion_command.robot_ref_quat_w[:, None, :].repeat(1, num_bodies, 1),
        motion_command.robot_body_pos_w,
        motion_command.robot_body_quat_w,
    )
    mat = quaternion_to_matrix(ori_b, w_last=True)
    return mat[..., :2].reshape(mat.shape[0], -1)


def obj_pos_b(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    pos, _ = subtract_frame_transforms(
        motion_command.robot_ref_pos_w,
        motion_command.robot_ref_quat_w,
        motion_command.simulator_object_pos_w,
        motion_command.simulator_object_quat_w,
    )
    return pos.view(env.num_envs, -1)


def obj_ori_b(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    _, ori = subtract_frame_transforms(
        motion_command.robot_ref_pos_w,
        motion_command.robot_ref_quat_w,
        motion_command.simulator_object_pos_w,
        motion_command.simulator_object_quat_w,
    )
    mat = quaternion_to_matrix(ori, w_last=True)
    return mat[..., :2].reshape(mat.shape[0], -1)


def obj_lin_vel_b(env: WholeBodyTrackingManager) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    unit_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.device).unsqueeze(0).repeat(env.num_envs, 1)
    vel_b, _ = subtract_frame_transforms(
        motion_command.robot_ref_pos_w.clone(),
        motion_command.robot_ref_quat_w.clone(),
        motion_command.simulator_object_lin_vel_w,
        unit_quat,
    )
    return vel_b.view(env.num_envs, -1)
