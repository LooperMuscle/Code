from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhaseBounds:
  p1_end: float = 0.05
  p2_end: float = 0.20
  p3_end: float = 0.50
  p4_end: float = 0.75
  p5_end: float = 1.00


PHASE_BOUNDS = PhaseBounds()


def _clamp01(x: float) -> float:
  return max(0.0, min(1.0, x))


def _lerp(a: float, b: float, t: float) -> float:
  return a + (b - a) * _clamp01(t)


def _progress(step: int, total_steps: int) -> float:
  if total_steps <= 0:
    return 1.0
  return _clamp01(step / float(total_steps))


def phase_index(step: int, total_steps: int) -> int:
  """Return phase index in [1..5] based on progress."""
  p = _progress(step, total_steps)
  if p < PHASE_BOUNDS.p1_end:
    return 1
  if p < PHASE_BOUNDS.p2_end:
    return 2
  if p < PHASE_BOUNDS.p3_end:
    return 3
  if p < PHASE_BOUNDS.p4_end:
    return 4
  return 5


def alpha_schedule(step: int, total_steps: int, is_base: bool = False) -> float:
  """Alpha schedule for primitive outputs."""
  if is_base:
    return 1.0
  p = _progress(step, total_steps)
  if p < PHASE_BOUNDS.p1_end:
    return 0.0
  if p < PHASE_BOUNDS.p2_end:
    return _lerp(
      0.0, 0.3, (p - PHASE_BOUNDS.p1_end) / (PHASE_BOUNDS.p2_end - PHASE_BOUNDS.p1_end)
    )
  if p < PHASE_BOUNDS.p3_end:
    return _lerp(
      0.3, 0.7, (p - PHASE_BOUNDS.p2_end) / (PHASE_BOUNDS.p3_end - PHASE_BOUNDS.p2_end)
    )
  if p < PHASE_BOUNDS.p4_end:
    return _lerp(
      0.7, 1.0, (p - PHASE_BOUNDS.p3_end) / (PHASE_BOUNDS.p4_end - PHASE_BOUNDS.p3_end)
    )
  return 1.0


def tau_schedule(step: int, total_steps: int) -> float:
  """Tau schedule for gate temperature."""
  p = _progress(step, total_steps)
  if p < PHASE_BOUNDS.p1_end:
    return 2.0
  if p < PHASE_BOUNDS.p2_end:
    return _lerp(
      2.0, 1.5, (p - PHASE_BOUNDS.p1_end) / (PHASE_BOUNDS.p2_end - PHASE_BOUNDS.p1_end)
    )
  if p < PHASE_BOUNDS.p3_end:
    return _lerp(
      1.5, 1.0, (p - PHASE_BOUNDS.p2_end) / (PHASE_BOUNDS.p3_end - PHASE_BOUNDS.p2_end)
    )
  if p < PHASE_BOUNDS.p4_end:
    return _lerp(
      1.0, 0.8, (p - PHASE_BOUNDS.p3_end) / (PHASE_BOUNDS.p4_end - PHASE_BOUNDS.p3_end)
    )
  return 0.8


def beta_schedule(step: int, total_steps: int) -> float:
  """Beta schedule for cross-connect strength."""
  p = _progress(step, total_steps)
  if p < PHASE_BOUNDS.p3_end:
    return 0.0
  if p < PHASE_BOUNDS.p4_end:
    return _lerp(
      0.0, 0.1, (p - PHASE_BOUNDS.p3_end) / (PHASE_BOUNDS.p4_end - PHASE_BOUNDS.p3_end)
    )
  return _lerp(
    0.1, 0.2, (p - PHASE_BOUNDS.p4_end) / (PHASE_BOUNDS.p5_end - PHASE_BOUNDS.p4_end)
  )


def gate_lb_weight(step: int, total_steps: int) -> float:
  """Gate load-balance weight: on in P2-P4, decays in P5."""
  p = _progress(step, total_steps)
  if p < PHASE_BOUNDS.p1_end:
    return 0.0
  if p < PHASE_BOUNDS.p4_end:
    return 1.0
  return _lerp(
    1.0, 0.0, (p - PHASE_BOUNDS.p4_end) / (PHASE_BOUNDS.p5_end - PHASE_BOUNDS.p4_end)
  )


def allow_top_k(step: int, total_steps: int) -> bool:
  """Allow top-k gating only from Phase 4 onward."""
  return _progress(step, total_steps) >= PHASE_BOUNDS.p3_end


def offset_step(step: int, total_steps: int, start_fraction: float) -> tuple[int, int]:
  """Offset step/total by a start fraction for per-primitive ramps."""
  start_fraction = _clamp01(start_fraction)
  start_step = int(total_steps * start_fraction)
  if step <= start_step:
    return 0, max(1, total_steps - start_step)
  return step - start_step, max(1, total_steps - start_step)
