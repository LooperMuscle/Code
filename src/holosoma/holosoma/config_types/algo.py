from __future__ import annotations

from dataclasses import field
from typing import Any, List, Union

from pydantic.dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerConfig:
    """Configuration for optimizer settings."""

    _target_: str
    """Target optimizer class (e.g., torch.optim.AdamW)."""

    weight_decay: float = 0.001
    """Weight decay parameter for the optimizer."""


@dataclass(frozen=True)
class LayerConfig:
    """Configuration for neural network layer settings."""

    hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    """List of hidden layer dimensions."""

    activation: str = "ELU"
    """Activation function name."""

    dropout_prob: float = 0.0
    """Dropout probability."""

    use_layer_norm: bool = False
    """Whether to use layer normalization."""

    encoder_activation: str = "ELU"
    """Activation function name for encoder layers."""

    encoder_output_dim: int | None = None
    """Output dimension for encoder. Only used for encoder modules."""

    encoder_hidden_dims: List[int] | None = None
    """Hidden dimensions for encoder. Only used for encoder modules."""

    encoder_input_name: str = ""
    """Input name for encoder. Only used for encoder modules."""

    input_channels: int = 1
    """Number of input channels. Only used for CNN modules."""

    input_height: int = 1
    """Height of input feature maps. Only used for CNN modules."""

    input_width: int = 1
    """Width of input feature maps. Only used for CNN modules."""

    hidden_channels: tuple[int, ...] | None = None
    """Hidden channel dimensions. Only used for CNN modules."""

    kernel_size: int | tuple[int, ...] = 3
    """Kernel size for convolutions. Only used for CNN modules."""

    stride: int | tuple[int, ...] = 1
    """Stride for convolutions. Only used for CNN modules."""

    padding: str | int | tuple[str | int, ...] = "same"
    """Padding mode for convolutions. Only used for CNN modules."""

    module_input_name: tuple[str, ...] = ()
    """Input names for module. Only used for encoder modules."""


@dataclass(frozen=True)
class ModuleConfig:
    """Configuration for neural network modules."""

    type: str
    """Module type (e.g., MLP)."""

    input_dim: List[str] = field(default_factory=list)
    """Input dimension specification."""

    output_dim: List[str | int] = field(default_factory=list)
    """Output dimension specification."""

    layer_config: LayerConfig = field(default_factory=LayerConfig)
    """Layer configuration settings."""

    min_noise_std: float | None = None
    """Minimum noise standard deviation."""

    min_mean_noise_std: float | None = None
    """Minimum mean noise standard deviation."""


@dataclass(frozen=True)
class PPOModuleDictConfig:
    """Configuration for PPO module dictionary."""

    actor: ModuleConfig
    """Actor module configuration."""

    critic: ModuleConfig
    """Critic module configuration."""


@dataclass(frozen=True)
class PPOConfig:
    """Configuration for PPO algorithm."""

    module_dict: PPOModuleDictConfig
    """PPO module configurations (actor, critic)."""

    num_learning_epochs: int = 8
    """Number of learning epochs per update."""

    num_mini_batches: int = 4
    """Number of mini-batches per epoch."""

    clip_param: float = 0.2
    """PPO clipping parameter."""

    gamma: float = 0.99
    """Discount factor for future rewards."""

    lam: float = 0.95
    """GAE lambda parameter."""

    value_loss_coef: float = 1.0
    """Value loss coefficient."""

    entropy_coef: float = 0.01
    """Entropy coefficient for exploration."""

    actor_learning_rate: float = 1e-5
    """Learning rate for actor network."""

    actor_optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(_target_="torch.optim.AdamW"))
    """Actor optimizer configuration."""

    critic_learning_rate: float = 1e-5
    """Learning rate for critic network."""

    critic_optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(_target_="torch.optim.AdamW"))
    """Critic optimizer configuration."""

    max_grad_norm: float = 1.0
    """Maximum gradient norm for clipping."""

    schedule: str = "adaptive"
    """Learning rate schedule type."""

    desired_kl: float = 0.01
    """Desired KL divergence for adaptive learning rate."""

    use_symmetry: bool = False
    """Whether to use symmetry in training."""

    symmetry_actor_coef: float = 1.0
    """Symmetry coefficient for actor."""

    symmetry_critic_coef: float = 0.0
    """Symmetry coefficient for critic."""

    num_steps_per_env: int = 24
    """Number of steps per environment."""

    save_interval: int = 100
    """Interval for saving model checkpoints."""

    load_optimizer: bool = True
    """Whether to load optimizer state."""

    init_noise_std: float = 0.8
    """Initial noise standard deviation."""

    num_learning_iterations: int = 1000000
    """Total number of learning iterations."""

    init_at_random_ep_len: bool = True
    """Whether to initialize at random episode length."""

    eval_callbacks: Any = None
    """Evaluation callbacks configuration."""

    max_actor_learning_rate: float | None = None
    min_actor_learning_rate: float | None = None
    max_critic_learning_rate: float | None = None
    min_critic_learning_rate: float | None = None


@dataclass(frozen=True)
class ComposedPiConfig:
    """Configuration for composed-pi actor (primitives + gate + cross-connect)."""

    num_primitives: int = 4
    adapter_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    adapter_output_dim: int = 256
    enable_cortex: bool = False
    cortex_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    cortex_output_dim: int = 256
    primitive_hidden_dim: int = 512
    primitive_output_dim: int | None = None
    gate_hidden_dims: List[int] = field(default_factory=lambda: [128, 128])
    activation: str = "SiLU"
    use_layer_norm: bool = True
    use_gate: bool = True
    fixed_uniform_gate: bool = False
    top_k: int = 0
    use_cross: bool = False
    use_gate_lb: bool = True
    gate_lb_coef: float = 0.0
    use_tau_schedule: bool = True
    use_alpha_schedule: bool = True
    use_beta_schedule: bool = True
    tau: float = 1.0
    beta: float = 0.0
    alpha: float = 1.0
    primitive_start_fractions: List[float] = field(default_factory=list)
    gate_input_mode: str = "full_obs"
    gating_mode: str = "global"
    group2_joint_sets: List[List[int]] = field(default_factory=list)
    enable_gate_temporal_smoothness: bool = False
    enable_output_scale_align: bool = True
    advanced_enabled: bool = False
    enable_per_joint_scale: bool = False
    per_joint_scale_min: float = 0.3
    per_joint_scale_max: float = 1.7
    per_joint_scale_delta: float = 0.7
    per_joint_scale_freeze_fraction: float = 0.5
    per_joint_scale_ramp_fraction: float = 0.1
    per_joint_scale_init_mode: str = "semantic"
    per_joint_scale_primary: float = 1.2
    per_joint_scale_secondary: float = 1.05
    per_joint_scale_non_primary: float = 0.85
    per_joint_scale_waist: float = 0.95
    gate_tau_min: float = 1.2
    gate_softmax_floor_eps: float = 0.05
    gate_lb_constant: float = 1.0
    gate_lr_mult: float = 0.1
    scale_lr_mult: float = 0.05
    enable_per_expert_heads: bool = True
    expert_joint_mask_enable: bool = False
    enable_expert_loss: bool = True
    expert_loss_coef: float = 0.05
    expert_rl_grad_scale: float = 0.1
    diversity_reward_coef: float = 0.0
    diversity_reward_decay_fraction: float = 0.0
    diversity_reward_start_fraction: float = 0.0
    phase_reg_enable: bool = False
    phase_reg_weight_max: float = 0.05
    phase_reg_start_fraction: float = 0.0
    phase_reg_decay_fraction: float = 0.3
    phase_reg_end_fraction: float = 0.6
    phase_reg_bins: int = 16
    phase_reg_ema_beta: float = 0.1
    gate_auto_stage_enable: bool = True
    auto_stage_enable: bool = False
    gate_auto_min_fraction: float = 0.05
    gate_auto_reward_delta: float = 0.2
    gate_auto_patience: int = 3
    gate_auto_diversity_threshold: float = 0.85


@dataclass(frozen=True)
class FastSACConfig:
    policy_type: str = "mlp"
    num_learning_iterations: int = 25000
    critic_learning_rate: float = 3e-4
    actor_learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4
    buffer_size: int = 1024
    num_steps: int = 1
    expert_replay_mode: str = "uniform"
    expert_replay_alpha: float = 1.0
    expert_replay_mix: float = 0.0
    expert_replay_max_age: int = 0
    expert_replay_age_tau: float = 0.0
    replay_recent_ratio: float = 0.0
    replay_recent_steps: int = 0
    expert_replay_use_td_error: bool = False
    expert_replay_td_error_alpha: float = 1.0
    expert_replay_td_error_eps: float = 1e-3
    expert_assign_top_k: int = 2
    expert_assign_min_fraction: float = 0.2
    expert_deferred_enable: bool = False
    expert_deferred_body_ratio_threshold: float = 0.6
    expert_deferred_unlock_start_fraction: float = 0.3
    expert_deferred_unlock_end_fraction: float = 0.5
    expert_deferred_unlock_max_ratio: float = 0.5
    expert_deferred_holdout_max_ratio: float = 0.0
    expert_deferred_holdout_end_fraction: float = 0.25
    expert_resp_balance_enable: bool = False
    expert_resp_joint_weight: float = 0.5
    expert_resp_body_weight: float = 0.5
    expert_resp_norm_eps: float = 1e-6
    expert_resp_schedule_enable: bool = False
    expert_resp_schedule_end_fraction: float = 0.3
    expert_resp_joint_weight_start: float = 0.15
    expert_resp_body_weight_start: float = 0.85
    expert_difficulty_enable: bool = True
    expert_difficulty_ema_beta: float = 0.05
    expert_difficulty_weight_beta: float = 0.1
    expert_difficulty_target_improve: float = 0.01
    expert_difficulty_min_weight: float = 0.05
    expert_difficulty_eps: float = 1e-6
    gamma: float = 0.97
    tau: float = 0.125
    batch_size: int = 8192
    learning_starts: int = 10
    policy_frequency: int = 4
    num_updates: int = 8
    target_entropy_ratio: float = 0.0
    target_entropy_ratio_schedule: List[float] = field(default_factory=list)
    target_entropy_ratio_schedule_boundaries: List[float] = field(default_factory=list)
    num_atoms: int = 101
    v_min: float = -20.0
    v_max: float = 20.0
    critic_hidden_dim: int = 768
    actor_hidden_dim: int = 512
    critic_use_expert_heads: bool = False
    critic_expert_weighted_loss: bool = False
    use_symmetry: bool = False
    alpha_init: float = 0.001
    use_autotune: bool = True
    use_tanh: bool = True
    log_std_max: float = 0.0
    log_std_min: float = -5.0
    compile: bool = True
    obs_normalization: bool = True
    use_layer_norm: bool = True
    num_q_networks: int = 2
    max_grad_norm: float = 0.0
    amp: bool = True
    amp_dtype: str = "bf16"
    weight_decay: float = 0.001
    save_interval: int = 1000
    logging_interval: int = 100
    encoder_obs_key: str = "perception_obs"
    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    use_cnn_encoder: bool = False
    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])
    composed_pi: ComposedPiConfig = field(default_factory=ComposedPiConfig)


@dataclass(frozen=True)
class PPOAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: PPOConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class FastSACAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: FastSACConfig
    """Algorithm-specific configuration."""


AlgoInitConfig = Union[PPOConfig, FastSACConfig]

AlgoConfig = Union[PPOAlgoConfig, FastSACAlgoConfig]
