# LooperMuscle

**Fast and Stable Learning of Humanoid Whole-Body Tracking via Structured Mixture-of-Experts**

[[Project Page](https://loopermuscle.github.io)]

## Overview

This repository primarily provides the deployment stack for LooperMuscle, a reinforcement learning framework for fast and stable humanoid whole-body tracking. It includes inference, simulation evaluation, real-robot deployment, and motion-retargeting tools built on Holosoma.

LooperMuscle combines a structured mixture-of-experts actor, an expert-aware distributional critic, and contribution-routed replay with deferred curriculum scheduling.

## Deployment

The policy is deployed on a Unitree G1 through the Holosoma runtime stack. The deployable policy uses a 154-dimensional observation interface containing only onboard-estimable signals, including IMU measurements, joint encoder readings, and motion-reference features relative to the robot base. It outputs target positions for 29 joints at 50 Hz through ONNX inference.

- [Inference and deployment guide](src/holosoma_inference/README.md)
- [Motion-retargeting guide](src/holosoma_retargeting/README.md)

```bash
bash scripts/setup_inference.sh
```

## Training

The quantitative benchmark and algorithm evaluation in the paper are performed in MJLab on a 29-DoF Unitree G1 with 4,096 parallel environments. MJLab uses privileged simulator observations that are unavailable on real hardware.

For hardware deployment, the policy is retrained from scratch with the Holosoma deployable observation interface while retaining the same LooperMuscle architecture, components, and training recipe. The MJLab checkpoint is therefore not transferred directly to the robot.

- [Training guide](src/holosoma/README.md)

## Citation

The paper and BibTeX entry will be added after the public release.

## License

This project is released under the [Apache-2.0 License](LICENSE).
