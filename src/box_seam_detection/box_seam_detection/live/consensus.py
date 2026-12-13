"""Multi-frame consensus of the live detection (pure decision logic, no I/O).

``live.orchestrator`` captures a burst of N frames of the static scene, runs the full per-frame
pipeline on each and publishes a result only when at least ``min_agree`` frames agree. This module
holds the two pure decisions, so they can be unit-tested without cameras or detectors:

* ``classify_reject``: is a frame's rejection a *measurement* reject (a fresh frame may differ:
  random one-frame failure) or a *veto* (the scene itself is wrong; any single veto fails the run).
  Anything not explicitly known as a measurement reject is a veto (fail closed).
* ``decide_burst``: after all N frames of a burst finished -> accept (the medoid frame's own staged
  snapshot is published, geometry is never averaged), take another burst, or reject.
"""

import itertools
import math
from dataclasses import dataclass, field
from typing import Optional

MEASUREMENT = "measurement"
VETO = "veto"

CORNER_NAMES = ("back_left", "back_right", "front_left", "front_right")
SEAM_NAMES = ("seam_start", "seam_end")

# detector reject stages whose cause is capture noise: a fresh frame of the same scene may pass.
# "seam" / "contract_edges" = the seam (or its corner naming) could not be measured in this frame; a
# frame that measured a different seam is caught by the agreement check, so a missed seam is no veto
# (as a veto, one random seam miss in N frames would reject the whole run: worse than one frame).
MEASUREMENT_STAGES = frozenset({"rectangle", "top_size", "seam", "contract_edges", "query_depth",
                                "base_link"})


# Record-stage check reasons (pipeline checks.reasons, listed after no_top_face / needs_review) that only say
# how well THIS frame measured the top (edges, planes, corners, depth cross-check, SAM3 candidate notes,
# seam evidence). A frame rejected with nothing but these is a measurement reject. Any other reason --
# physical (raised flap, wrong face, top not flat, depth top elsewhere, several tape strips) or unknown --
# makes it a veto (fail closed; advisor review 2026-12-01: an unknown companion reason must not pass).
MEASUREMENT_RECORD_REASONS = frozenset({
    "no_top_face", "needs_review", "visible_edge_depth", "no_independent_depth_check", "plane_trimmed_used",
    "plane_trimmed", "corner_flags", "outer_edge_used", "low_rgb_depth_iou", "low_plane_inlier_ratio",
    "high_plane_p95", "weak_edge_support", "low_mask_fill", "edge_too_short", "superset_first",
    "top_from_gap_shadow", "top_from_gap_declined", "depth_self_agreement", "depth_top_ambiguous_unresolved",
    "depth_fixed_floor_mismatch", "fixed_floor_hidden", "no_coarse_quad", "no_tape_candidate",
    "ambiguous_axis", "skewed_angles", "non_convex", "area_frac_out_of_range", "seam_estimator_failed",
    "seam_axis_from_geometry", "guided_plane_invalid_param",
})
MEASUREMENT_RECORD_PREFIXES = ("corner_", "r2_", "r3_", "seam_", "sam3_live:", "mask_source_")


def _reason_name(reason):
    """'outer_edge_used(right)' -> 'outer_edge_used'; 'sam3_live:...' keeps its prefix."""
    text = str(reason).strip()
    if text.startswith("sam3_live:"):
        return text
    return text.split("(", 1)[0].split(":", 1)[0].strip()


def _record_stage_class(reasons):
    """Stage "record" (detector.record_reject_reasons): no_top_face / needs_review / mask_source_* with only
    measurement-quality check reasons (MEASUREMENT_RECORD_REASONS / _PREFIXES) is a measurement reject;
    anything else (wrong_face_suspect, raised_flap, an unknown reason, ...) is a veto."""
    names = [_reason_name(r) for r in reasons]
    if not names:
        return VETO
    for name in names:
        if name in MEASUREMENT_RECORD_REASONS or name.startswith(MEASUREMENT_RECORD_PREFIXES):
            continue
        return VETO
    return MEASUREMENT


# Cut-permission codes that say "this frame could not confirm the seam" (a fresh frame may confirm it; the
# accepted frames must still agree on the seam ends). Live 2026-12-01: one of 3 frames blocked with
# generic_seam_unconfirmed vetoed a run whose other two frames passed and agreed. Codes about the box
# itself (height, curvature, several tape candidates, seam direction outside its range) stay vetoes.
SEAM_EVIDENCE_CUT_CODES = frozenset({"generic_seam_unconfirmed", "seam_coverage_low",
                                     "seam_axis_from_geometry_direction_unknown"})


def _cut_permission_class(cut_permission):
    """Measurement when the block has reasons and each is retryable=True or a seam-evidence code
    (SEAM_EVIDENCE_CUT_CODES, seam_status_*); else veto."""
    reasons = cut_permission.get("reasons") if isinstance(cut_permission, dict) else None
    if not isinstance(reasons, list) or not reasons:
        return VETO
    for reason in reasons:
        if not isinstance(reason, dict):
            return VETO
        code = str(reason.get("code") or "")
        if reason.get("retryable") is True or code in SEAM_EVIDENCE_CUT_CODES \
                or code.startswith("seam_status_"):
            continue
        return VETO
    return MEASUREMENT


def classify_reject(stage, reasons=(), retryable=False, cut_permission=None):
    """"measurement" | "veto" for one rejected frame (see the module docstring). Unknown -> veto."""
    stage = str(stage or "")
    if stage == "record":
        return _record_stage_class(reasons)
    if stage == "cut_permission":
        return _cut_permission_class(cut_permission)
    if stage in MEASUREMENT_STAGES:
        return MEASUREMENT
    return VETO


@dataclass
class FrameOutcome:
    index: int                      # global frame counter (capture order)
    burst: int
    frame: int                      # 1..N inside the burst
    capture_id: str = ""
    outcome: str = "pending"        # accepted | rejected
    klass: str = ""                 # "" (accepted) | measurement | veto
    stage: str = ""
    reasons: list = field(default_factory=list)
    retryable: bool = False
    status: str = "rejected"        # DetectResult status if this frame decides a rejection
    cut_permission: Optional[dict] = None
    snapshot: Optional[dict] = None     # accepted: the finished staged planner snapshot
    extra: dict = field(default_factory=dict)


def _xyz(snapshot, name):
    point = snapshot.get(name) if isinstance(snapshot, dict) else None
    try:
        vec = [float(point["x"]), float(point["y"]), float(point["z"])]
    except (KeyError, TypeError, ValueError):
        return None
    return vec if all(math.isfinite(c) for c in vec) else None


def pair_spread(first, second):
    """(max corner distance mm, max seam distance mm, sum of all six distances mm) between two planner
    snapshots, or None when a point is missing / not finite (never agrees)."""
    corners, seams = [], []
    for names, out in ((CORNER_NAMES, corners), (SEAM_NAMES, seams)):
        for name in names:
            a, b = _xyz(first, name), _xyz(second, name)
            if a is None or b is None:
                return None
            out.append(1000.0 * math.dist(a, b))
    return max(corners), max(seams), sum(corners) + sum(seams)


def _cut_key(frame):
    block = (frame.snapshot or {}).get("cut_permission") or frame.cut_permission
    if not isinstance(block, dict):
        return None
    return (block.get("status"), block.get("override"))


def _pair(first, second, corner_tol_mm, seam_tol_mm):
    """Spread triple when the two frames agree, else None."""
    spread = pair_spread(first.snapshot, second.snapshot)
    if spread is None:
        return None
    key = _cut_key(first)
    if key is None or key != _cut_key(second):
        return None
    if spread[0] > corner_tol_mm or spread[1] > seam_tol_mm:
        return None
    return spread


def frames_agree(first, second, corner_tol_mm, seam_tol_mm):
    return _pair(first, second, corner_tol_mm, seam_tol_mm) is not None


def largest_agreeing_set(frames, corner_tol_mm, seam_tol_mm):
    """Largest subset of ``frames`` whose members pairwise agree (brute force, N <= 5). Equal sizes:
    the tighter set (smaller sum of pair distances), then the earlier captures. [] for no frames."""
    frames = sorted(frames, key=lambda f: f.index)
    for size in range(len(frames), 0, -1):
        best, best_cost = None, None
        for subset in itertools.combinations(frames, size):
            cost = 0.0
            for first, second in itertools.combinations(subset, 2):
                spread = _pair(first, second, corner_tol_mm, seam_tol_mm)
                if spread is None:
                    cost = None
                    break
                cost += spread[2]
            if cost is None:
                continue
            if best is None or cost < best_cost:
                best, best_cost = list(subset), cost
        if best is not None:
            return best
    return []


def choose_medoid(subset):
    """Member with the smallest summed distance (corners + seam ends) to the others; tie -> earliest."""
    subset = sorted(subset, key=lambda f: f.index)
    best, best_cost = None, None
    for frame in subset:
        cost = 0.0
        for other in subset:
            if other is not frame:
                spread = pair_spread(frame.snapshot, other.snapshot)
                cost += spread[2] if spread is not None else math.inf
        if best is None or cost < best_cost:
            best, best_cost = frame, cost
    return best


def set_spreads(subset):
    """(max corner mm, max seam mm) over all pairs of ``subset`` (0, 0 for fewer than two)."""
    corner = seam = 0.0
    for first, second in itertools.combinations(subset, 2):
        spread = pair_spread(first.snapshot, second.snapshot)
        if spread is None:
            return math.inf, math.inf
        corner, seam = max(corner, spread[0]), max(seam, spread[1])
    return corner, seam


@dataclass
class BurstDecision:
    action: str                     # accept | veto | retry | reject
    accepted: int = 0
    frames: int = 0
    chosen: Optional[FrameOutcome] = None
    agreeing: list = field(default_factory=list)
    veto: Optional[FrameOutcome] = None
    max_corner_spread_mm: float = 0.0       # inside the agreeing set (accept) / over all accepted (else)
    max_seam_spread_mm: float = 0.0
    reasons: list = field(default_factory=list)


def _distinct_reasons(frames):
    seen = []
    for frame in frames:
        if frame.outcome != "rejected":
            continue
        for reason in frame.reasons:
            if reason not in seen:
                seen.append(reason)
    return seen


def decide_burst(frames, *, min_agree, corner_tol_mm, seam_tol_mm, bursts_used, max_bursts,
                 history=()):
    """Decision after all frames of one burst finished.

    ``frames``: the burst's FrameOutcome list (all finished). ``history``: frames of earlier bursts
    (only used for the reasons text of a final rejection).
    """
    frames = sorted(frames, key=lambda f: f.index)
    vetoes = [f for f in frames if f.outcome == "rejected" and f.klass != MEASUREMENT]
    accepted = [f for f in frames if f.outcome == "accepted"]
    decision = BurstDecision(action="reject", accepted=len(accepted), frames=len(frames))
    if vetoes:
        decision.action, decision.veto = "veto", vetoes[0]
        decision.reasons = list(vetoes[0].reasons)
        return decision
    agreeing = largest_agreeing_set(accepted, corner_tol_mm, seam_tol_mm)
    if len(agreeing) >= min_agree:
        decision.action = "accept"
        decision.agreeing = agreeing
        decision.chosen = choose_medoid(agreeing)
        decision.max_corner_spread_mm, decision.max_seam_spread_mm = set_spreads(agreeing)
        return decision
    decision.agreeing = agreeing
    decision.max_corner_spread_mm, decision.max_seam_spread_mm = set_spreads(accepted)
    if accepted and bursts_used < max_bursts:
        decision.action = "retry"
        return decision
    reasons = [f"consensus_not_reached({len(accepted)}/{len(frames)} accepted, "
               f"{len(agreeing)} agree)"]
    if len(accepted) >= 2 and len(agreeing) < min_agree:
        if math.isfinite(decision.max_corner_spread_mm) and math.isfinite(decision.max_seam_spread_mm):
            reasons.append(f"consensus_disagree(max corner {decision.max_corner_spread_mm:.1f} mm, "
                           f"max seam {decision.max_seam_spread_mm:.1f} mm)")
        else:
            reasons.append("consensus_disagree(points missing)")
        if len({_cut_key(f) for f in accepted}) > 1:
            reasons.append("consensus_cut_permission_differs")
    reasons.extend(r for r in _distinct_reasons([*history, *frames]) if r not in reasons)
    decision.action, decision.reasons = "reject", reasons
    return decision
