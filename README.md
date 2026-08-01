# LooperMuscle

**Fast and Stable Learning of Humanoid Whole-Body Tracking via Structured Mixture-of-Experts**

Boyi Liu<sup>1,2</sup>, Qijin Li<sup>1</sup>, Tianqi Yu<sup>1</sup>, Qinrui Yan<sup>1</sup>, and Xingxing Zuo<sup>3</sup>

<sup>1</sup> DeepMirror Inc., <sup>2</sup> HKUST, <sup>3</sup> MBZUAI

[[Project Page](https://loopermuscle.github.io)]

## Overview

LooperMuscle is a reinforcement learning framework for fast and stable humanoid whole-body tracking. It closes the speed-performance gap between FastSAC and PPO by combining:

- a structured mixture-of-experts actor with anti-collapse gating;
- an expert-aware distributional critic; and
- contribution-routed replay with deferred curriculum scheduling.

The resulting policy trains in about 45 minutes in simulation and transfers to a Unitree G1 for expressive whole-body motion tracking.

## Codebase

This repository is built on Holosoma and provides training, inference, deployment, and motion-retargeting tools for humanoid robots.

- [Training guide](src/holosoma/README.md)
- [Inference and deployment](src/holosoma_inference/README.md)
- [Motion retargeting](src/holosoma_retargeting/README.md)

## Quick Start

Choose the setup script for your workflow:

```bash
bash scripts/setup_isaacgym.sh   # Isaac Gym training
bash scripts/setup_isaacsim.sh   # Isaac Sim training
bash scripts/setup_mujoco.sh     # MJWarp / MuJoCo
bash scripts/setup_inference.sh  # Inference and deployment
```

See the guides above for training and deployment examples.

## Citation

The paper and BibTeX entry will be added after the public release. If you use this project, please cite **LooperMuscle**.

## License

This project is released under the [Apache-2.0 License](LICENSE).
