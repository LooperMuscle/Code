#!/usr/bin/env bash
# ============================================================
# run_lafan1_sweep.sh
# Run training on all LAFAN1 motions for ComposedPi and/or
# FastSAC baseline and/or PPO baseline.
#
# Usage:
#   bash run_lafan1_sweep.sh              # run composed + fastsac baseline
#   MODE=composed bash run_lafan1_sweep.sh # composed_pi only
#   MODE=baseline bash run_lafan1_sweep.sh # baseline only
#   MODE=ppo bash run_lafan1_sweep.sh      # ppo baseline only
#   MODE=all bash run_lafan1_sweep.sh      # composed + fastsac + ppo
#   PARALLEL=2 bash run_lafan1_sweep.sh   # run up to 2 jobs in parallel
#   RESUME=1 bash run_lafan1_sweep.sh      # auto-skip completed jobs
#   RESUME=0 bash run_lafan1_sweep.sh      # force rerun everything
#   WANDB_CHECK_FINISHED=1 ...             # also skip jobs already finished on W&B
# ============================================================
set -euo pipefail

# ---- Config ------------------------------------------------
MOTION_DIR="${MOTION_DIR:-/home/logan/mjlab/data/motions/dual_export_20260225_121607/mjlab/lafan1_processed}"
NUM_ENVS="${NUM_ENVS:-4096}"
NUM_ITERS="${NUM_ITERS:-20000}"
PPO_ITERS="${PPO_ITERS:-${NUM_ITERS}}"
SEED="${SEED:-42}"
RUN_PREFIX="${RUN_PREFIX:-lafan1}"
MODE="${MODE:-both}"         # both | composed | baseline | ppo | all
PARALLEL="${PARALLEL:-1}"    # max concurrent jobs (1 = sequential)
WANDB_ENTITY="${WANDB_ENTITY:-bliubd-hkust}"
WANDB_PROJECT="${WANDB_PROJECT:-mjlab}"
RESUME="${RESUME:-1}"                        # 1=skip completed jobs
WANDB_CHECK_FINISHED="${WANDB_CHECK_FINISHED:-1}"  # 1=skip runs already finished on W&B
WANDB_RESUME_UNFINISHED="${WANDB_RESUME_UNFINISHED:-1}"  # 1=resume unfinished same-name runs by run_id
WANDB_PYTHON="${WANDB_PYTHON:-/home/logan/mjlab/.venv/bin/python}"
STATE_DIR="${STATE_DIR:-/home/logan/holosoma_official/.sweep_state/${RUN_PREFIX}_it${NUM_ITERS}_ppo${PPO_ITERS}_s${SEED}}"
# ------------------------------------------------------------

# Reversed from the original list: run easier locomotion-like motions first.
MOTIONS=(
  walk4_subject1
  walk3_subject5
  walk3_subject4
  walk3_subject3
  walk3_subject2
  walk3_subject1
  walk2_subject4
  walk2_subject3
  walk2_subject1
  walk1_subject5
  walk1_subject2
  walk1_subject1
  sprint1_subject4
  sprint1_subject2
  run2_subject4
  run2_subject1
  run1_subject5
  run1_subject2
  jumps1_subject5
  jumps1_subject2
  jumps1_subject1
  fightAndSports1_subject4
  fightAndSports1_subject1
  fight1_subject5
  fight1_subject3
  fight1_subject2
  fallAndGetUp3_subject1
  fallAndGetUp2_subject3
  fallAndGetUp2_subject2
  fallAndGetUp1_subject5
  fallAndGetUp1_subject4
  fallAndGetUp1_subject1
  dance2_subject5
  dance2_subject4
  dance2_subject3
  dance2_subject2
  dance2_subject1
  dance1_subject3
  dance1_subject2
  dance1_subject1
)

RUN_BASELINE=0
RUN_COMPOSED=0
RUN_PPO=0
case "${MODE}" in
  both)
    RUN_BASELINE=1
    RUN_COMPOSED=1
    ;;
  baseline)
    RUN_BASELINE=1
    ;;
  composed)
    RUN_COMPOSED=1
    ;;
  ppo)
    RUN_PPO=1
    ;;
  all)
    RUN_BASELINE=1
    RUN_COMPOSED=1
    RUN_PPO=1
    ;;
  *)
    echo "[ERROR] Invalid MODE=${MODE}. Use one of: both|baseline|composed|ppo|all"
    exit 1
    ;;
esac

DONE_DIR="${STATE_DIR}/done"
FAIL_DIR="${STATE_DIR}/failed"
LOG_DIR="${STATE_DIR}/logs"
mkdir -p "${DONE_DIR}" "${FAIL_DIR}" "${LOG_DIR}"

declare -A FINISHED_WANDB=()
declare -A RESUME_WANDB_ID=()

run_name_for() {
  local kind="$1"
  local motion_name="$2"
  case "${kind}" in
    composed)
      echo "${RUN_PREFIX}_composed_${motion_name}_it${NUM_ITERS}_s${SEED}"
      ;;
    baseline)
      echo "${RUN_PREFIX}_fastsac_mlp_${motion_name}_it${NUM_ITERS}_s${SEED}"
      ;;
    ppo)
      echo "${RUN_PREFIX}_ppo_${motion_name}_it${PPO_ITERS}_s${SEED}"
      ;;
    *)
      echo "[ERROR] unknown run kind: ${kind}" >&2
      return 1
      ;;
  esac
}

safe_name() {
  local raw="$1"
  echo "${raw//[^a-zA-Z0-9._-]/_}"
}

done_marker_for() {
  local run_name="$1"
  echo "${DONE_DIR}/$(safe_name "${run_name}").ok"
}

fail_marker_for() {
  local run_name="$1"
  echo "${FAIL_DIR}/$(safe_name "${run_name}").fail"
}

mark_run_done() {
  local run_name="$1"
  local marker
  marker="$(done_marker_for "${run_name}")"
  echo "$(date -Iseconds) ${run_name}" > "${marker}"
  rm -f "$(fail_marker_for "${run_name}")"
}

mark_run_failed() {
  local run_name="$1"
  local log_file="$2"
  local marker
  marker="$(fail_marker_for "${run_name}")"
  echo "$(date -Iseconds) ${run_name} ${log_file}" > "${marker}"
}

is_run_done() {
  local run_name="$1"
  local marker
  marker="$(done_marker_for "${run_name}")"
  if [[ -f "${marker}" ]]; then
    return 0
  fi
  if [[ -n "${FINISHED_WANDB[${run_name}]:-}" ]]; then
    return 0
  fi
  return 1
}

load_finished_runs_from_wandb() {
  if [[ "${RESUME}" != "1" || "${WANDB_CHECK_FINISHED}" != "1" ]]; then
    return
  fi
  if [[ ! -x "${WANDB_PYTHON}" ]]; then
    echo "[WARN] WANDB_PYTHON not executable: ${WANDB_PYTHON}. Skip W&B finished-run detection."
    return
  fi

  local names_file out_file
  names_file="$(mktemp)"
  out_file="$(mktemp)"

  for motion in "${MOTIONS[@]}"; do
    if [[ "${RUN_BASELINE}" -eq 1 ]]; then
      run_name_for baseline "${motion}" >> "${names_file}"
    fi
    if [[ "${RUN_COMPOSED}" -eq 1 ]]; then
      run_name_for composed "${motion}" >> "${names_file}"
    fi
    if [[ "${RUN_PPO}" -eq 1 ]]; then
      run_name_for ppo "${motion}" >> "${names_file}"
    fi
  done

  "${WANDB_PYTHON}" - "${WANDB_ENTITY}" "${WANDB_PROJECT}" "${names_file}" > "${out_file}" <<'PY'
import sys

entity, project, names_path = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    import wandb
except Exception as exc:
    print(f"__ERR__ wandb_import {exc}")
    sys.exit(0)

with open(names_path, "r", encoding="utf-8") as f:
    names = [line.strip() for line in f if line.strip()]
if not names:
    sys.exit(0)

api = wandb.Api()
best_by_name = {}

for i in range(0, len(names), 200):
    chunk = names[i : i + 200]
    filters = {"display_name": {"$in": chunk}}
    try:
        runs = api.runs(f"{entity}/{project}", filters=filters)
    except Exception:
        continue
    for run in runs:
        display_name = getattr(run, "display_name", None) or getattr(run, "name", None)
        if not display_name:
            continue
        created = getattr(run, "created_at", None) or getattr(run, "createdAt", None) or ""
        prev = best_by_name.get(display_name)
        if prev is None or created > prev["created"]:
            best_by_name[display_name] = {
                "created": created,
                "state": (getattr(run, "state", "") or "").lower(),
                "id": getattr(run, "id", "") or "",
            }

for name in sorted(best_by_name.keys()):
    rec = best_by_name[name]
    state = rec["state"]
    run_id = rec["id"]
    if state == "finished":
        print(f"FINISHED\t{name}")
    elif state in {"running", "crashed", "failed", "killed", "preempted", "interrupted"} and run_id:
        print(f"RESUME\t{name}\t{run_id}\t{state}")
PY

  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    if [[ "${line}" == __ERR__* ]]; then
      echo "[WARN] ${line}"
      continue
    fi
    IFS=$'\t' read -r kind run_name run_id run_state <<< "${line}"
    if [[ "${kind}" == "FINISHED" ]]; then
      FINISHED_WANDB["${run_name}"]=1
      mark_run_done "${run_name}"
    elif [[ "${kind}" == "RESUME" && "${WANDB_RESUME_UNFINISHED}" == "1" ]]; then
      RESUME_WANDB_ID["${run_name}"]="${run_id}"
    fi
  done < "${out_file}"

  rm -f "${names_file}" "${out_file}"
}

total=${#MOTIONS[@]}
echo "=== LAFAN1 sweep: ${total} motions, mode=${MODE}, parallel=${PARALLEL} ==="
echo "=== Motion dir: ${MOTION_DIR} ==="
echo "=== Resume: ${RESUME}, W&B finished check: ${WANDB_CHECK_FINISHED} ==="
echo "=== W&B unfinished-run resume: ${WANDB_RESUME_UNFINISHED} ==="
echo "=== State dir: ${STATE_DIR} ==="
echo ""
load_finished_runs_from_wandb
done_count="$(find "${DONE_DIR}" -maxdepth 1 -type f -name '*.ok' | wc -l | tr -d ' ')"
resume_count="${#RESUME_WANDB_ID[@]}"
echo "=== Pre-detected completed jobs: ${done_count} ==="
echo "=== Pre-detected resumable W&B runs: ${resume_count} ==="
echo ""

run_composed() {
  local motion_name="$1"
  local motion_file="${MOTION_DIR}/${motion_name}.npz"
  local run_name
  run_name="$(run_name_for composed "${motion_name}")"
  local log_file="${LOG_DIR}/$(safe_name "${run_name}").log"
  local wandb_resume_id="${RESUME_WANDB_ID[${run_name}]:-}"
  local -a wandb_env=("WANDB_ENTITY=${WANDB_ENTITY}" "WANDB_PROJECT=${WANDB_PROJECT}")

  if [[ "${RESUME}" == "1" ]] && is_run_done "${run_name}"; then
    echo "[composed] Skip (already done): ${motion_name} (${run_name})"
    return 0
  fi
  if [[ -n "${wandb_resume_id}" ]]; then
    echo "[composed] Resume W&B run: ${run_name} (id=${wandb_resume_id})"
    wandb_env+=("WANDB_RESUME=allow" "WANDB_RUN_ID=${wandb_resume_id}")
  fi

  echo "[composed] Starting: ${motion_name}"
  set +e
  env "${wandb_env[@]}" \
  uv run train \
    Mjlab-Tracking-Flat-Unitree-G1-ComposedPi-BaselineObs \
    --algorithm fast_sac \
    --env.commands.motion.motion-file "${motion_file}" \
    --env.scene.num-envs "${NUM_ENVS}" \
    --fast-sac.seed "${SEED}" \
    --fast-sac.run-name "${run_name}" \
    --fast-sac.algorithm.policy-type composed_pi \
    --fast-sac.algorithm.actor-obs-keys actor_obs \
    --fast-sac.algorithm.critic-obs-keys critic_obs \
    --fast-sac.algorithm.composed-pi.advanced-enabled True \
    --fast-sac.algorithm.composed-pi.enable-per-joint-scale True \
    --fast-sac.algorithm.composed-pi.enable-output-scale-align True \
    --fast-sac.algorithm.composed-pi.gate-input-mode full_obs \
    --fast-sac.algorithm.composed-pi.gating-mode group2 \
    --fast-sac.algorithm.composed-pi.gate-auto-stage-enable False \
    --fast-sac.algorithm.composed-pi.use-gate-lb True \
    --fast-sac.algorithm.composed-pi.gate-lb-coef 0.05 \
    --fast-sac.algorithm.composed-pi.enable-expert-loss False \
    --fast-sac.algorithm.composed-pi.use-alpha-schedule False \
    --fast-sac.algorithm.composed-pi.alpha 1.0 \
    --fast-sac.algorithm.expert-replay-mode quota_contrib \
    --fast-sac.algorithm.expert-replay-alpha 1.0 \
    --fast-sac.algorithm.expert-replay-mix 0.0 \
    --fast-sac.algorithm.replay-recent-ratio 0.0 \
    --fast-sac.algorithm.replay-recent-steps 512 \
    --fast-sac.algorithm.critic-use-expert-heads True \
    --fast-sac.algorithm.critic-expert-weighted-loss False \
    --fast-sac.algorithm.expert-replay-use-td-error False \
    --fast-sac.algorithm.expert-replay-adapt-enable False \
    --fast-sac.algorithm.expert-deferred-enable True \
    --fast-sac.algorithm.expert-deferred-body-ratio-threshold 0.2 \
    --fast-sac.algorithm.expert-deferred-holdout-max-ratio 0.8 \
    --fast-sac.algorithm.expert-deferred-holdout-end-fraction 0.4 \
    --fast-sac.algorithm.expert-deferred-unlock-start-fraction 0.35 \
    --fast-sac.algorithm.expert-deferred-unlock-end-fraction 0.6 \
    --fast-sac.algorithm.expert-deferred-unlock-max-ratio 1.0 \
    --fast-sac.algorithm.num-learning-iterations "${NUM_ITERS}" 2>&1 | tee -a "${log_file}"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ "${rc}" -ne 0 ]]; then
    mark_run_failed "${run_name}" "${log_file}"
    echo "[composed] FAILED: ${motion_name} (see ${log_file})"
    return "${rc}"
  fi
  mark_run_done "${run_name}"
  echo "[composed] Done: ${motion_name}"
}

run_baseline() {
  local motion_name="$1"
  local motion_file="${MOTION_DIR}/${motion_name}.npz"
  local run_name
  run_name="$(run_name_for baseline "${motion_name}")"
  local log_file="${LOG_DIR}/$(safe_name "${run_name}").log"
  local wandb_resume_id="${RESUME_WANDB_ID[${run_name}]:-}"
  local -a wandb_env=("WANDB_ENTITY=${WANDB_ENTITY}" "WANDB_PROJECT=${WANDB_PROJECT}")

  if [[ "${RESUME}" == "1" ]] && is_run_done "${run_name}"; then
    echo "[baseline] Skip (already done): ${motion_name} (${run_name})"
    return 0
  fi
  if [[ -n "${wandb_resume_id}" ]]; then
    echo "[baseline] Resume W&B run: ${run_name} (id=${wandb_resume_id})"
    wandb_env+=("WANDB_RESUME=allow" "WANDB_RUN_ID=${wandb_resume_id}")
  fi

  echo "[baseline] Starting: ${motion_name}"
  set +e
  env "${wandb_env[@]}" \
  uv run train \
    Mjlab-Tracking-Flat-Unitree-G1-ComposedPi-BaselineObs \
    --algorithm fast_sac \
    --env.commands.motion.motion-file "${motion_file}" \
    --env.scene.num-envs "${NUM_ENVS}" \
    --fast-sac.seed "${SEED}" \
    --fast-sac.run-name "${run_name}" \
    --fast-sac.algorithm.policy-type mlp \
    --fast-sac.algorithm.actor-obs-keys actor_obs \
    --fast-sac.algorithm.critic-obs-keys critic_obs \
    --fast-sac.algorithm.num-learning-iterations "${NUM_ITERS}" 2>&1 | tee -a "${log_file}"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ "${rc}" -ne 0 ]]; then
    mark_run_failed "${run_name}" "${log_file}"
    echo "[baseline] FAILED: ${motion_name} (see ${log_file})"
    return "${rc}"
  fi
  mark_run_done "${run_name}"
  echo "[baseline] Done: ${motion_name}"
}

run_ppo() {
  local motion_name="$1"
  local motion_file="${MOTION_DIR}/${motion_name}.npz"
  local run_name
  run_name="$(run_name_for ppo "${motion_name}")"
  local log_file="${LOG_DIR}/$(safe_name "${run_name}").log"
  local wandb_resume_id="${RESUME_WANDB_ID[${run_name}]:-}"
  local -a wandb_env=("WANDB_ENTITY=${WANDB_ENTITY}" "WANDB_PROJECT=${WANDB_PROJECT}")

  if [[ "${RESUME}" == "1" ]] && is_run_done "${run_name}"; then
    echo "[ppo] Skip (already done): ${motion_name} (${run_name})"
    return 0
  fi
  if [[ -n "${wandb_resume_id}" ]]; then
    echo "[ppo] Resume W&B run: ${run_name} (id=${wandb_resume_id})"
    wandb_env+=("WANDB_RESUME=allow" "WANDB_RUN_ID=${wandb_resume_id}")
  fi

  echo "[ppo] Starting: ${motion_name}"
  set +e
  env "${wandb_env[@]}" \
  uv run train \
    Mjlab-Tracking-Flat-Unitree-G1 \
    --algorithm ppo \
    --env.commands.motion.motion-file "${motion_file}" \
    --env.scene.num-envs "${NUM_ENVS}" \
    --agent.seed "${SEED}" \
    --agent.run-name "${run_name}" \
    --agent.max-iterations "${PPO_ITERS}" 2>&1 | tee -a "${log_file}"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ "${rc}" -ne 0 ]]; then
    mark_run_failed "${run_name}" "${log_file}"
    echo "[ppo] FAILED: ${motion_name} (see ${log_file})"
    return "${rc}"
  fi
  mark_run_done "${run_name}"
  echo "[ppo] Done: ${motion_name}"
}

export -f run_composed run_baseline run_ppo
export -f run_name_for safe_name done_marker_for fail_marker_for mark_run_done mark_run_failed is_run_done
export MOTION_DIR NUM_ENVS NUM_ITERS PPO_ITERS SEED RUN_PREFIX WANDB_ENTITY WANDB_PROJECT
export RESUME WANDB_CHECK_FINISHED WANDB_RESUME_UNFINISHED WANDB_PYTHON STATE_DIR DONE_DIR FAIL_DIR LOG_DIR
export RUN_BASELINE RUN_COMPOSED RUN_PPO

idx=0
for motion in "${MOTIONS[@]}"; do
  idx=$((idx + 1))
  echo "--- [${idx}/${total}] ${motion} ---"

  if [[ "${RUN_BASELINE}" -eq 1 ]]; then
    if [[ "$PARALLEL" -gt 1 ]]; then
      run_baseline "${motion}" &
    else
      run_baseline "${motion}"
    fi
  fi

  if [[ "${RUN_COMPOSED}" -eq 1 ]]; then
    if [[ "$PARALLEL" -gt 1 ]]; then
      run_composed "${motion}" &
    else
      run_composed "${motion}"
    fi
  fi

  if [[ "${RUN_PPO}" -eq 1 ]]; then
    if [[ "$PARALLEL" -gt 1 ]]; then
      run_ppo "${motion}" &
    else
      run_ppo "${motion}"
    fi
  fi

  # Throttle parallel jobs
  if [[ "$PARALLEL" -gt 1 ]]; then
    while [[ "$(jobs -r | wc -l)" -ge "$PARALLEL" ]]; do
      wait -n 2>/dev/null || sleep 2
    done
  fi
done

# Wait for any remaining background jobs
if [[ "$PARALLEL" -gt 1 ]]; then
  wait
fi

echo ""
echo "=== Sweep complete: ${total} motions, mode=${MODE} ==="
