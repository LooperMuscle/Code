from dataclasses import replace

from holosoma.config_types.experiment import ExperimentConfig, NightlyConfig, TrainingConfig
from holosoma.config_values import (
    action,
    algo,
    command,
    curriculum,
    observation,
    randomization,
    reward,
    robot,
    simulator,
    termination,
    terrain,
)

g1_29dof_wbt = ExperimentConfig(
    training=TrainingConfig(
        project="WholeBodyTracking",
        name="g1_29dof_wbt_manager",
        num_envs=8192,
    ),
    env_class="holosoma.envs.wbt.wbt_manager.WholeBodyTrackingManager",
    algo=replace(
        algo.ppo,
        config=replace(
            algo.ppo.config,
            num_learning_iterations=40000,
            save_interval=4000,
            entropy_coef=0.005,
            init_noise_std=1.0,
            init_at_random_ep_len=False,
            use_symmetry=False,
            actor_optimizer=replace(algo.ppo.config.actor_optimizer, weight_decay=0.000),
            critic_optimizer=replace(algo.ppo.config.critic_optimizer, weight_decay=0.000),
        ),
    ),
    simulator=replace(
        simulator.isaacsim,
        config=replace(
            simulator.isaacsim.config,
            sim=replace(
                simulator.isaacsim.config.sim,
                max_episode_length_s=10.0,
            ),
        ),
    ),
    robot=replace(
        robot.g1_29dof,
        control=replace(robot.g1_29dof.control, action_scale=1.0),
        asset=replace(robot.g1_29dof.asset, enable_self_collisions=True),
        init_state=replace(robot.g1_29dof.init_state, pos=[0.0, 0.0, 0.76]),
    ),
    terrain=terrain.terrain_locomotion_plane,
    observation=observation.g1_29dof_wbt_observation,
    action=action.g1_29dof_joint_pos,
    termination=termination.g1_29dof_wbt_termination,
    randomization=randomization.g1_29dof_wbt_randomization,
    command=command.g1_29dof_wbt_command,
    curriculum=curriculum.g1_29dof_wbt_curriculum,
    reward=reward.g1_29dof_wbt_reward,
    nightly=NightlyConfig(
        iterations=8000,
        metrics={
            "Episode/rew_motion_global_ref_position_error_exp": [0.16, "inf"],
            "Episode/rew_motion_global_ref_orientation_error_exp": [0.20, "inf"],
            "Episode/rew_motion_relative_body_position_error_exp": [0.45, "inf"],
            "Episode/rew_motion_relative_body_orientation_error_exp": [0.30, "inf"],
            "Episode/rew_motion_global_body_lin_vel": [0.30, "inf"],
            "Episode/rew_motion_global_body_ang_vel": [0.02, "inf"],
        },
    ),
)

g1_29dof_wbt_fast_sac = ExperimentConfig(
    training=TrainingConfig(
        project="WholeBodyTracking",
        name="g1_29dof_wbt_fast_sac_manager",
        num_envs=8192,
    ),
    env_class="holosoma.envs.wbt.wbt_manager.WholeBodyTrackingManager",
    algo=replace(
        algo.fast_sac,
        config=replace(
            algo.fast_sac.config,
            num_learning_iterations=400000,
            v_max=20.0,
            v_min=-20.0,
            gamma=0.99,  # For motion tracking, high gamma + high num_steps is better
            num_steps=1,
            num_updates=4,
            num_atoms=501,
            policy_frequency=2,
            target_entropy_ratio=0.5,
            tau=0.05,
            use_symmetry=False,
        ),
    ),
    simulator=replace(
        simulator.isaacsim,
        config=replace(
            simulator.isaacsim.config,
            sim=replace(
                simulator.isaacsim.config.sim,
                max_episode_length_s=10.0,
            ),
        ),
    ),
    robot=replace(
        robot.g1_29dof,
        control=replace(robot.g1_29dof.control, action_scale=1.0),
        asset=replace(robot.g1_29dof.asset, enable_self_collisions=True),
        init_state=replace(robot.g1_29dof.init_state, pos=[0.0, 0.0, 0.76]),
    ),
    terrain=terrain.terrain_locomotion_plane,
    observation=observation.g1_29dof_wbt_observation,
    action=action.g1_29dof_joint_pos,
    termination=termination.g1_29dof_wbt_termination,
    randomization=randomization.g1_29dof_wbt_randomization,
    command=command.g1_29dof_wbt_command,
    curriculum=curriculum.g1_29dof_wbt_curriculum,
    reward=reward.g1_29dof_wbt_fast_sac_reward,
    nightly=NightlyConfig(
        iterations=200000,
        metrics={
            "Episode/rew_motion_global_ref_position_error_exp": [0.40, "inf"],
            "Episode/rew_motion_global_ref_orientation_error_exp": [0.25, "inf"],
            "Episode/rew_motion_relative_body_position_error_exp": [1.1, "inf"],
            "Episode/rew_motion_relative_body_orientation_error_exp": [0.35, "inf"],
            "Episode/rew_motion_global_body_lin_vel": [0.45, "inf"],
            "Episode/rew_motion_global_body_ang_vel": [0.15, "inf"],
        },
    ),
)

g1_29dof_wbt_w_object = replace(
    g1_29dof_wbt,
    command=command.g1_29dof_wbt_command_w_object,
    robot=replace(
        robot.g1_29dof_w_object,
        asset=replace(
            robot.g1_29dof_w_object.asset,
            enable_self_collisions=True,
        ),
        object=replace(
            robot.g1_29dof_w_object.object,
            object_urdf_path="holosoma/data/motions/g1_29dof/whole_body_tracking/objects_largebox.urdf",
        ),
        init_state=replace(robot.g1_29dof_w_object.init_state, pos=[0.0, 0.0, 0.76]),
    ),
    randomization=randomization.g1_29dof_wbt_randomization_w_object,
    observation=observation.g1_29dof_wbt_observation_w_object,
    reward=reward.g1_29dof_wbt_reward_w_object,
    simulator=replace(
        simulator.isaacsim,
        config=replace(simulator.isaacsim.config, scene=replace(simulator.isaacsim.config.scene, env_spacing=0.0)),
    ),
)

g1_29dof_wbt_fast_sac_w_object = replace(
    g1_29dof_wbt_fast_sac,
    command=command.g1_29dof_wbt_command_w_object,
    robot=replace(
        robot.g1_29dof_w_object,
        asset=replace(robot.g1_29dof_w_object.asset, enable_self_collisions=True),
        object=replace(
            robot.g1_29dof_w_object.object,
            object_urdf_path="holosoma/data/motions/g1_29dof/whole_body_tracking/objects_largebox.urdf",
        ),
        init_state=replace(robot.g1_29dof_w_object.init_state, pos=[0.0, 0.0, 0.76]),
    ),
    randomization=randomization.g1_29dof_wbt_randomization_w_object,
    observation=observation.g1_29dof_wbt_observation_w_object,
    reward=reward.g1_29dof_wbt_reward_w_object,
    simulator=replace(
        simulator.isaacsim,
        config=replace(simulator.isaacsim.config, scene=replace(simulator.isaacsim.config.scene, env_spacing=0.0)),
    ),
)

g1_29dof_wbt_fast_sac_ibx4wn0y = replace(
    g1_29dof_wbt_fast_sac,
    training=replace(
        g1_29dof_wbt_fast_sac.training,
        name="g1_29dof_wbt_fast_sac_ibx4wn0y_manager",
    ),
    algo=replace(
        algo.fast_sac,
        config=replace(
            algo.fast_sac.config,
            policy_type="composed_pi",
            num_learning_iterations=100000,
            # Keep FastSAC core hyper-params aligned with mjlab ibx4wn0y.
            gamma=0.97,
            tau=0.125,
            policy_frequency=4,
            num_updates=8,
            num_atoms=101,
            target_entropy_ratio=0.0,
            actor_obs_keys=["actor_obs", "gate_obs"],
            critic_obs_keys=["critic_obs"],
            # WBT observation terms do not provide a complete mirror map yet.
            use_symmetry=False,
            expert_replay_mode="quota_contrib",
            expert_replay_alpha=1.0,
            expert_replay_mix=0.0,
            replay_recent_ratio=0.0,
            replay_recent_steps=512,
            critic_use_expert_heads=True,
            critic_expert_weighted_loss=False,
            expert_replay_use_td_error=False,
            expert_deferred_enable=True,
            expert_deferred_body_ratio_threshold=0.2,
            expert_deferred_holdout_max_ratio=0.8,
            expert_deferred_holdout_end_fraction=0.4,
            expert_deferred_unlock_start_fraction=0.35,
            expert_deferred_unlock_end_fraction=0.6,
            expert_deferred_unlock_max_ratio=1.0,
            composed_pi=replace(
                algo.fast_sac.config.composed_pi,
                advanced_enabled=True,
                enable_per_joint_scale=True,
                enable_output_scale_align=True,
                gate_input_mode="structured",
                gating_mode="group2",
                gate_auto_stage_enable=False,
                use_gate_lb=True,
                gate_lb_coef=0.05,
                enable_expert_loss=False,
                enable_per_expert_heads=True,
            ),
        ),
    ),
    observation=observation.g1_29dof_wbt_observation_composed_pi,
)

g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align = replace(
    g1_29dof_wbt_fast_sac_ibx4wn0y,
    training=replace(
        g1_29dof_wbt_fast_sac_ibx4wn0y.training,
        name="g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align_manager",
    ),
    algo=replace(
        g1_29dof_wbt_fast_sac_ibx4wn0y.algo,
        config=replace(
            g1_29dof_wbt_fast_sac_ibx4wn0y.algo.config,
            actor_obs_keys=["actor_obs"],
            replay_recent_steps=0,
            critic_use_expert_heads=False,
            expert_deferred_enable=False,
            composed_pi=replace(
                g1_29dof_wbt_fast_sac_ibx4wn0y.algo.config.composed_pi,
                gate_input_mode="full_obs",
            ),
        ),
    ),
    observation=observation.g1_29dof_wbt_observation,
    # Keep command/randomization aligned with the stable WBT baseline by default.
    command=command.g1_29dof_wbt_command,
    randomization=randomization.g1_29dof_wbt_randomization,
)

g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align_w_phase_vels = replace(
    g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align,
    training=replace(
        g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align.training,
        name="g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align_w_phase_vels_manager",
    ),
    observation=observation.g1_29dof_wbt_observation_w_phase_vels,
)

__all__ = [
    "g1_29dof_wbt",
    "g1_29dof_wbt_fast_sac",
    "g1_29dof_wbt_fast_sac_ibx4wn0y",
    "g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align",
    "g1_29dof_wbt_fast_sac_ibx4wn0y_holosoma_align_w_phase_vels",
    "g1_29dof_wbt_fast_sac_w_object",
    "g1_29dof_wbt_w_object",
]

"""
Example 1: Robot only:
python src/holosoma/holosoma/train_agent.py \
    exp:g1-29dof-wbt

Example 2: Robot+Object:
python src/holosoma/holosoma/train_agent.py \
  exp:g1-29dof-wbt-w-object

Example 3: Robot+Terrain:
python src/holosoma/holosoma/train_agent.py \
  exp:g1-29dof-wbt \
  terrain:terrain-load-obj \
  --terrain.terrain-term.obj-file-path="holosoma/data/motions/g1_29dof/whole_body_tracking/terrain_slope.obj" \
  --command.setup_terms.motion_command.params.motion_config.motion_file\
="holosoma/data/motions/g1_29dof/whole_body_tracking/motion_crawl_slope.npz" \
  --simulator.config.scene.env_spacing=0.0
"""
