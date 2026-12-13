// schedule_mode "sequence": planning (4 jobs, delay search, segment-window validation) and the
// per-segment execution with the skew gate. See sequence_plan.hpp and coordinator.yaml.
#include <algorithm>
#include <cmath>
#include <future>
#include <iomanip>
#include <sstream>

#include "dual_cut_coordinator/coordinator.hpp"

namespace dual_cut
{
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

namespace
{
std::string esc(const std::string & in)
{
  std::string out;
  for (char c : in)
  {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if (static_cast<unsigned char>(c) < 0x20) out += ' ';
    else out += c;
  }
  return out;
}

std::string vecJson(const std::vector<double> & v)
{
  std::ostringstream o;
  o << std::setprecision(5) << "[";
  for (size_t i = 0; i < v.size(); ++i) o << (i ? "," : "") << v[i];
  o << "]";
  return o.str();
}

std::string segPeaksJson(const ShiftStats & st)
{
  std::ostringstream o;
  o << "[";
  for (size_t i = 0; i < st.seg_peaks.size(); ++i)
  {
    const auto & g = st.seg_peaks[i];
    o << (i ? "," : "") << "{\"name\":\"" << esc(g.name) << "\",\"kind\":\"" << toString(g.kind) << "\",\"vel_orig\":" << vecJson(g.vel_orig) << ",\"vel_new\":" << vecJson(g.vel_new)
      << ",\"acc_orig\":" << vecJson(g.acc_orig) << ",\"acc_new\":" << vecJson(g.acc_new) << "}";
  }
  o << "]";
  return o.str();
}

std::string segsJson(const ArmPlan & p)
{
  std::ostringstream o;
  o << std::setprecision(9) << "{\"pattern\":\"" << p.cut_pattern << "\",\"plan_seq\":" << p.plan_seq << ",\"duration_s\":" << p.duration()
    << ",\"cut_targets\":" << p.cut_targets.size() << ",\"segments\":[";
  for (size_t i = 0; i < p.segments.size(); ++i)
  {
    const auto & g = p.segments[i];
    o << (i ? "," : "") << "{\"kind\":\"" << toString(g.kind) << "\",\"name\":\"" << esc(g.stage_name) << "\",\"s\":"
      << g.trajectory.duration() << ",\"contact\":" << (g.tool_carton_contact_allowed ? "true" : "false") << "}";
  }
  o << "]}";
  return o.str();
}

std::string windowsJson(const ArmPhase & arm, double margin)
{
  std::ostringstream o;
  o << std::setprecision(6) << "[";
  const auto w = segmentWindows(arm, margin);
  for (size_t i = 0; i < w.size(); ++i)
    o << (i ? "," : "") << "{\"i\":" << w[i].index << ",\"name\":\"" << esc(w[i].name) << "\",\"start_s\":" << w[i].start_s
      << ",\"end_s\":" << w[i].end_s << ",\"window_lo_s\":" << w[i].lo_s << ",\"window_hi_s\":"
      << (std::isfinite(w[i].hi_s) ? w[i].hi_s : -1.0) << "}";
  o << "]";
  return o.str();
}

struct Cand
{
  std::string arm;
  double delay_s = 0.0;
  double makespan_s = 0.0;
  bool safe = false;
  size_t overlapping_pairs = 0;
  double effective_min_m = 0.0;
  std::string message;
};

std::string candJson(const Cand & c)
{
  std::ostringstream o;
  o << std::setprecision(6) << "{\"arm\":\"" << c.arm << "\",\"delay_s\":" << c.delay_s << ",\"makespan_s\":" << c.makespan_s
    << ",\"safe\":" << (c.safe ? "true" : "false") << ",\"overlapping_pairs\":" << c.overlapping_pairs << ",\"effective_min_m\":"
    << (std::isfinite(c.effective_min_m) ? c.effective_min_m : -1.0) << ",\"message\":\"" << esc(c.message) << "\"}";
  return o.str();
}
}  // namespace

// ---------------------------------------------------------------------------------------------
// planning
// ---------------------------------------------------------------------------------------------

CoordinatorNode::SeqOutcome CoordinatorNode::planSequence(const SeqInputs & in, std::string & summary)
{
  SeqOutcome out;
  const double timeout = pd("executor_call_timeout_s");
  const std::string return_home_on = "return_home_after_cut=true";

  // --- 0. side-probe correction parameters (both modes off = nothing below changes: no dwell, no extra work) ---
  SideProbeMode sp_mode[2] = {SideProbeMode::Off, SideProbeMode::Off};
  SideProbeFail sp_fail = SideProbeFail::Original;
  SideProbeParams sp_params;
  {
    const Status sc = sideProbeConfig(sp_mode[0], sp_mode[1], sp_fail, sp_params);
    if (!sc)
    {
      out.status = Status::Error("side probe parameters: " + sc.message);
      return out;
    }
  }
  const bool sp_any = sp_mode[0] != SideProbeMode::Off || sp_mode[1] != SideProbeMode::Off;
  SideProbeDwellInfo sp_info;

  // --- 1. plan the four jobs (left: face then top, or top then face when in.left_top_first; right: top remainder then face) ---
  auto planJob = [&](ArmIo & io, const char * label, const std::vector<std::string> & params,
                     const sensor_msgs::msg::JointState & from, ArmPlan & plan) -> Status
  {
    if (stop_latched_) return Status::Error("stop latched during planning");
    Status s = setExecutorParams(io, params);
    if (!s) return s;
    auto req = std::make_shared<dual_cut_msgs::srv::PlanFromState::Request>();
    req->start_state = from;
    std::string err;
    auto r1 = callService<dual_cut_msgs::srv::PlanFromState>(io.plan_from_state, req, timeout, err);
    if (!r1) return Status::Error(io.side + " job " + label + ": " + err);
    if (!(*r1)->success) return Status::Error(io.side + " job " + label + ": plan_h_cut_from_state failed: " + (*r1)->message);
    auto r2 = callService<dual_cut_msgs::srv::GetPlannedSolution>(
      io.get_plan, std::make_shared<dual_cut_msgs::srv::GetPlannedSolution::Request>(), 30.0, err);
    if (!r2) return Status::Error(io.side + " job " + label + ": " + err);
    if (!(*r2)->success) return Status::Error(io.side + " job " + label + ": get_planned_solution failed: " + (*r2)->message);
    if ((*r2)->plan_seq != (*r1)->plan_seq)
      return Status::Error(io.side + " job " + label + ": exported plan_seq " + std::to_string((*r2)->plan_seq) + " != planned " +
                           std::to_string((*r1)->plan_seq) + " (the executor plan changed underneath us)");
    s = fromResponse(io.side, **r2, plan);
    if (!s) return Status::Error(io.side + " job " + label + ": " + s.message);
    return Status::Ok();
  };
  auto after = [](const ArmPlan & p)
  {
    sensor_msgs::msg::JointState js;
    js.name = p.joint_names;
    js.position = p.end_q;
    return js;
  };

  ArmPlan lj1, lj2, rj1, rj2;   // lj1 / lj2: the left arm's first / second job in TIME (top or face, see in.left_top_first)
  double t_l1 = 0, t_l2 = 0, t_r1 = 0, t_r2 = 0;
  const std::string left_label1 = "1 (" + in.left_job1_label + ")", left_label2 = "2 (" + in.left_job2_label + ")";
  const auto t0 = Clock::now();
  auto lap = [&]() { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  auto fl = std::async(std::launch::async, [&]() -> Status
  {
    Status s = planJob(left_, left_label1.c_str(), in.left_job1, in.left_start, lj1);
    t_l1 = lap();
    // top first: the right arm's top remainder can be planned as soon as the left top is done (always called: the right may be waiting)
    if (in.left_top_first && in.left_after_top) in.left_after_top(s, lj1);
    if (s) s = planJob(left_, left_label2.c_str(), in.left_job2, after(lj1), lj2);
    t_l2 = lap();
    if (!in.left_top_first && in.left_after_top) in.left_after_top(s, lj2);   // always: the right arm may be waiting for it
    return s;
  });
  bool right_skipped = false;
  auto fr = std::async(std::launch::async, [&]() -> Status
  {
    std::vector<std::string> p1;
    bool skip = false;
    Status s = in.right_job1(p1, skip);
    right_skipped = skip;
    if (s && !skip) s = planJob(right_, "1 (right top)", p1, in.right_start, rj1);
    t_r1 = lap();
    // right top skipped: the right timeline is the face only, planned from the current state
    if (s) s = planJob(right_, "2 (right face)", in.right_job2, skip ? in.right_start : after(rj1), rj2);
    t_r2 = lap();
    return s;
  });
  const Status ls = fl.get();
  const Status rs = fr.get();
  const double plan_wall_s = lap();
  // Executors back to the normal state whatever happened (best effort): source snapshot on the right arm,
  // return_home_after_cut=true on both (the phases mode does not set it).
  // (Only after a failed planning: on success both second jobs already set these, and changing a planning
  // parameter after the plan clears the executor's plan and its detected_carton collision object.)
  if (!ls || !rs)
  {
    const Status a = setExecutorParams(right_, {in.src_param, return_home_on});
    const Status b = setExecutorParams(left_, {return_home_on});
    if (!a) RCLCPP_WARN(get_logger(), "sequence: could not restore the right executor: %s", a.message.c_str());
    if (!b) RCLCPP_WARN(get_logger(), "sequence: could not restore the left executor: %s", b.message.c_str());
  }

  std::ostringstream rep;
  rep << std::setprecision(9);
  rep << "{\"schedule_mode\":\"sequence\",\"left_order\":\"" << (in.left_top_first ? "top_first" : "face_first") << "\",\"executor_calls\":{\"wall_s\":" << plan_wall_s << ",\"left_job1_done_s\":" << t_l1
      << ",\"left_job2_done_s\":" << t_l2 << ",\"right_job1_done_s\":" << t_r1 << ",\"right_job2_done_s\":" << t_r2 << "}";
  rep << ",\"plan_retry\":" << (retry_json_.empty() ? std::string("null") : retry_json_);
  rep << ",\"plan_fallback\":" << (fallback_json_.empty() ? std::string("null") : fallback_json_);
  rep << ",\"detection\":" << (detection_json_.empty() ? std::string("null") : detection_json_);
  rep << ",\"right_top_skipped\":" << (right_skipped ? "true" : "false");
  rep << ",\"top_split\":{\"mode\":\"" << toString(in.tsp.mode) << "\",\"source_file\":\"" << esc(in.source_path)
      << "\",\"source_sha256\":\"" << in.source_sha << "\",\"seam_length_m\":" << in.seam_length_m;
  const std::string split = in.split_json ? in.split_json() : std::string();
  if (!split.empty()) rep << "," << split;
  if (in.tsp.mode == TopSplitMode::Fixed) rep << ",\"fixed_left_fraction\":" << in.tsp.fixed_left_fraction;
  rep << "}";
  bool seq_open = false;   // the "sequence" member of the report is an object that is still open
  auto finishReport = [&](bool ok, const std::string & msg)
  {
    if (seq_open) rep << "}";
    seq_open = false;
    rep << ",\"ok\":" << (ok ? "true" : "false") << ",\"message\":\"" << esc(msg) << "\"}";
    last_plan_report_ = rep.str();
    std_msgs::msg::String m;
    m.data = last_plan_report_;
    report_pub_->publish(m);
  };
  auto fail = [&](const Status & st)
  {
    finishReport(false, st.message);
    out.status = st;
    return out;
  };
  if (!ls) return fail(ls);
  if (!rs) return fail(rs);
  if (stop_latched_) return fail(Status::Error("stop latched during planning"));

  const ArmPlan & ltop = in.left_top_first ? lj1 : lj2;
  const ArmPlan & lface = in.left_top_first ? lj2 : lj1;

  // --- 2. gates on every exported plan (as in phases mode) ---
  double age = 0.0, age_max = 0.0;
  for (auto * item : {&lj1, &lj2, &rj1, &rj2})
  {
    if (right_skipped && item == &rj1) continue;
    Status s = gatePlan(item->side == "left" ? left_ : right_, *item, age);
    if (!s) return fail(s);
    age_max = std::max(age_max, age);
  }
  {
    const Status st = checkPermissionMatchesPlan(detection_, lj1.snapshot.snapshot_id, lj1.snapshot.acquisition_stamp_ns);
    if (!st) return fail(st);
  }
  rep << ",\"plans\":{\"left_job1_is\":\"" << (in.left_top_first ? "top" : "face") << "\",\"left\":{\"job1\":" << segsJson(lj1) << ",\"job2\":" << segsJson(lj2) << "},\"right\":{\"job1\":" << (right_skipped ? std::string("null") : segsJson(rj1))
      << ",\"job2\":" << segsJson(rj2) << "}}";
  rep << ",\"snapshot\":{\"id\":\"" << esc(lj1.snapshot.snapshot_id) << "\",\"capture\":\"" << esc(lj1.snapshot.capture_id)
      << "\",\"acquisition_stamp_ns\":" << lj1.snapshot.acquisition_stamp_ns << ",\"age_at_plan_end_s\":" << age_max << "}";

  // --- 3. top-seam coverage (fail closed): left job 2 and right job 1 ---
  std::string split_summary;
  {
    const Eigen::Isometry3d snap_to_world = ltop.snapshot_frame_mode == "planning_frame" ? urdfBaseToWorld(left_) : Eigen::Isometry3d::Identity();
    const Eigen::Vector3d w0 = snap_to_world * in.seam_a, w1 = snap_to_world * in.seam_b;
    auto topInterval = [&](const ArmPlan & p, ArmIo & io, const char * what, SeamInterval & iv) -> Status
    {
      size_t cuts = 0;
      for (const auto & seg : p.segments) cuts += seg.kind == SegmentKind::Cut;
      if (cuts != 1)
        return Status::Error(std::string("top split coverage: ") + what + " has " + std::to_string(cuts) + " CUT segments, expected exactly one (middle_only)");
      std::vector<CutLine> lines;
      Status st = cutLinesFromTargets(p.cut_targets, cuts, p.planning_frame, urdfBaseToWorld(io), lines);
      if (!st) return Status::Error(std::string("top split coverage: ") + what + ": " + st.message);
      return projectCutLineOnSeam(lines[0], w0, w1, iv);
    };
    SeamInterval li, ri;
    Status st = checkFixedLeftReach(in.tsp, ltop.middle_cut_fraction);   // fixed mode: the left top must be exactly the fixed fraction
    if (st) st = topInterval(ltop, left_, in.left_top_first ? "left top (job 1)" : "left top (job 2)", li);
    if (st && !right_skipped) st = topInterval(rj1, right_, "right top (job 1)", ri);
    if (!st) return fail(st);
    TopCoverage cov;
    if (right_skipped)
    {
      // the left top alone must cover the whole seam
      st = checkLeftOnlyCoverage(li, (w1 - w0).norm(), in.tsp.end_tolerance_m, &cov);
      rep << ",\"top_coverage\":{\"left_only\":true,\"seam_length_mm\":" << cov.seam_length_m * 1e3 << ",\"left_mm\":[" << cov.left.s0 * 1e3 << ","
          << cov.left.s1 * 1e3 << "],\"left_reach_fraction\":" << ltop.middle_cut_fraction << "},\"top_coverage_ok\":" << (st.ok ? "true" : "false");
      if (!st) return fail(st);
      std::ostringstream o;
      o << std::fixed << std::setprecision(1) << "top split " << toString(in.tsp.mode) << ": right top skipped (left reach "
        << 100.0 * ltop.middle_cut_fraction << " %), left " << cov.left.s0 * 1e3 << ".." << cov.left.s1 * 1e3 << " mm of the " << cov.seam_length_m * 1e3
        << " mm seam; ";
      split_summary = o.str();
    }
    else
    {
      st = checkTopCoverage(li, ri, (w1 - w0).norm(), in.tsp.end_tolerance_m, in.tsp.min_overlap_m, &cov, effectiveRightEndExtension(in.tsp));
      rep << ",\"top_coverage\":" << topCoverageJson(cov) << ",\"top_coverage_ok\":" << (st.ok ? "true" : "false");
      if (!st) return fail(st);
      split_summary = std::string("top split ") + toString(in.tsp.mode) + ": " + describeTopCoverage(cov) + "; ";
    }
  }

  // --- 4. scene and validator ---
  planning_scene::PlanningScenePtr scene;
  Status s = refreshScene(scene);
  if (!s) return fail(s);
  double carton_dc = 0.0, carton_dr = 0.0;
  s = addCartonFromArmScenes(scene, carton_dc, carton_dr);
  rep << ",\"carton\":{\"center_diff_m\":" << carton_dc << ",\"rotation_diff_rad\":" << carton_dr << "}";
  if (!s) return fail(s);
  std::unique_ptr<PhaseValidator> validator;
  s = makeValidator(scene, validator);
  if (!s) return fail(Status::Error("validator: " + s.message));

  // --- 5. arm timelines and cut lines ---
  const PlanTolerances tol;
  auto build = [&](const std::string & delayed_arm, double d, ArmPhase & L, ArmPhase & R) -> Status
  {
    double j1 = 0;
    Status st = joinJobs(lj1, lj2, tol, delayed_arm == "left" ? d : 0.0, L, &j1);
    if (!st) return Status::Error("left: " + st.message);
    st = right_skipped ? singleJob(rj2, tol, delayed_arm == "right" ? d : 0.0, R)
                       : joinJobs(rj1, rj2, tol, delayed_arm == "right" ? d : 0.0, R, &j1);
    if (!st) return Status::Error("right: " + st.message);
    if (sp_any)
    {
      // side-probe measure dwell just before the side-face ENTRY of each arm with a mode other than off: part of the timeline from the
      // start, so the delay search, the segment windows and every validation below include it
      st = addSideProbeDwells(L, R, sp_mode[0], sp_mode[1], sp_params.dwell_s, sp_params.shift_move_s, sp_fail, sp_info);
      if (!st) return st;
    }
    return Status::Ok();
  };
  ArmPhase L0, R0;
  s = build("", 0.0, L0, R0);
  if (!s) return fail(s);
  CutSag sag_left, sag_right;
  {
    const Eigen::Isometry3d snap_to_world = ltop.snapshot_frame_mode == "planning_frame" ? urdfBaseToWorld(left_) : Eigen::Isometry3d::Identity();
    s = topSagFor(left_, in.source_text, snap_to_world, sag_left);
    if (s) s = topSagFor(right_, in.source_text, snap_to_world, sag_right);
    if (!s) return fail(s);
    rep << ",\"top_sag_m\":{\"left\":" << sag_left.sag_m << ",\"right\":" << sag_right.sag_m << "}";
  }
  std::vector<CutLine> ll, rl;
  for (auto [arm, lines] : {std::pair<const ArmPhase *, std::vector<CutLine> *>{&L0, &ll}, std::pair<const ArmPhase *, std::vector<CutLine> *>{&R0, &rl}})
  {
    size_t cuts = 0;
    for (const auto & seg : arm->segments) cuts += seg.kind == SegmentKind::Cut;
    s = cutLinesFromTargets(arm->cut_targets, cuts, arm->planning_frame, urdfBaseToWorld(this->arm(arm->side)), *lines);
    if (!s) return fail(Status::Error("sequence " + arm->side + ": " + s.message));
    applyTopSag(*arm, *lines, arm->side == "left" ? sag_left : sag_right);
  }
  const double dur_l = L0.duration(), dur_r = R0.duration();
  const double est_phases = std::max(ltop.duration(), rj2.duration()) + std::max(lface.duration(), right_skipped ? 0.0 : rj1.duration());
  seq_open = true;
  rep << ",\"sequence\":{\"skew_margin_s\":" << in.margin_s << ",\"delay_step_s\":" << in.step_s << ",\"max_delay_s\":" << in.max_delay_s
      << ",\"duration_left_s\":" << dur_l << ",\"duration_right_s\":" << dur_r << ",\"phases_estimate_lower_bound_s\":" << est_phases;

  // --- 6. world / tip once (a hold changes neither), cross-arm by schedule search ---
  auto cache_ptr = std::make_shared<SegmentPairCache>();
  SegmentPairCache & cache = *cache_ptr;
  WindowCrossResult wc0;
  const auto t_val0 = Clock::now();
  PhaseValidation v0 = validator->validateSequence(L0, R0, ll, rl, in.margin_s, &cache, &wc0);
  const bool world_tip_ok = v0.world_left.safe() && v0.world_right.safe() && v0.tip_left.safe() && v0.tip_right.safe();
  std::vector<Cand> log;
  bool have_best = false;
  Cand best;
  auto record = [&](const std::string & arm, double d, const WindowCrossResult & wc, double makespan)
  {
    Cand c;
    c.arm = arm;
    c.delay_s = d;
    c.makespan_s = makespan;
    c.safe = wc.safe();
    c.overlapping_pairs = wc.overlapping_pairs;
    c.effective_min_m = wc.worst.effective_min_distance;
    c.message = wc.safe() ? "ok" : ("left '" + wc.worst_left + "' vs right '" + wc.worst_right + "': " + wc.worst.message);
    log.push_back(c);
    return c;
  };
  std::string no_schedule_reason;
  if (!world_tip_ok)
  {
    no_schedule_reason = "world / tip-on-line check of the sequence timelines failed (a delay cannot fix it): " + v0.message;
  }
  else
  {
    Cand c0 = record("", 0.0, wc0, std::max(dur_l, dur_r));
    if (c0.safe)
    {
      best = c0;
      have_best = true;
    }
    else
    {
      for (const char * arm : {"left", "right"})
      {
        for (int k = 1; k <= static_cast<int>(std::floor(in.max_delay_s / in.step_s + 1e-9)); ++k)
        {
          const double d = k * in.step_s;
          const double ms = std::max(dur_l + (std::string(arm) == "left" ? d : 0.0), dur_r + (std::string(arm) == "right" ? d : 0.0));
          if (have_best && ms >= best.makespan_s) break;   // cannot beat the best so far
          if (stop_latched_) return fail(Status::Error("stop latched during planning"));
          ArmPhase L, R;
          s = build(arm, d, L, R);
          if (!s) return fail(s);
          const WindowCrossResult wc = validator->crossWindows(L, R, in.margin_s, &cache);
          Cand c = record(arm, d, wc, ms);
          if (c.safe)
          {
            best = c;
            have_best = true;
            break;
          }
        }
      }
      if (!have_best)
        no_schedule_reason = "no delay of the left or right second job up to " + std::to_string(in.max_delay_s) +
                             " s gives a clear segment-window cross-arm check; delay 0: " + log.front().message;
    }
  }

  // --- 7. the chosen schedule, validated once more as it will run ---
  ArmPhase L, R;
  PhaseValidation vf;
  WindowCrossResult wcf;
  if (have_best)
  {
    s = build(best.arm, best.delay_s, L, R);
    if (!s) return fail(s);
    vf = validator->validateSequence(L, R, ll, rl, in.margin_s, &cache, &wcf);
    if (!vf.ok)
    {
      have_best = false;
      no_schedule_reason = "the chosen schedule failed its final validation: " + vf.message;
    }
  }
  const double val_s = std::chrono::duration<double>(Clock::now() - t_val0).count();
  rep << ",\"validation_s\":" << val_s << ",\"cache_pairs\":" << cache.pairs.size() << ",\"candidates\":[";
  for (size_t i = 0; i < log.size(); ++i) rep << (i ? "," : "") << candJson(log[i]);
  rep << "]";
  if (!have_best)
  {
    // no safe schedule: the caller (the plan fallback chain) tries the next order / the phases plan and says why
    std::ostringstream fj;
    fj << std::setprecision(9) << "{\"requested\":true,\"fallback_to_phases\":true,\"reason\":\"" << esc(no_schedule_reason)
       << "\",\"skew_margin_s\":" << in.margin_s << ",\"duration_left_s\":" << dur_l << ",\"duration_right_s\":" << dur_r
       << ",\"phases_estimate_lower_bound_s\":" << est_phases << ",\"candidates\":[";
    for (size_t i = 0; i < log.size(); ++i) fj << (i ? "," : "") << candJson(log[i]);
    fj << "]}";
    out.fallback = true;
    out.fallback_reason = no_schedule_reason;
    out.fallback_json = fj.str();
    rep << ",\"sequence_search\":" << out.fallback_json;
    return fail(Status::Error("sequence schedule not possible: " + no_schedule_reason));
  }

  const double ms = std::max(L.duration(), R.duration());
  rep << ",\"fallback_to_phases\":false,\"chosen\":{\"delayed_arm\":\"" << best.arm << "\",\"delay_s\":" << best.delay_s
      << ",\"makespan_s\":" << ms << ",\"min_cross_window_m\":" << vf.min_cross_distance_m << ",\"overlapping_pairs\":" << wcf.overlapping_pairs
      << ",\"worst_left\":\"" << esc(wcf.worst_left) << "\",\"worst_right\":\"" << esc(wcf.worst_right) << "\"}";
  rep << ",\"windows\":{\"left\":" << windowsJson(L, in.margin_s) << ",\"right\":" << windowsJson(R, in.margin_s) << "}";
  rep << ",\"window_pairs\":[";
  for (size_t i = 0; i < wcf.pairs.size(); ++i)
    rep << (i ? "," : "") << "{\"l\":" << wcf.pairs[i].left_index << ",\"r\":" << wcf.pairs[i].right_index << ",\"safe\":"
        << (wcf.pairs[i].safe ? "true" : "false") << ",\"eff_min_m\":" << wcf.pairs[i].effective_min_m << "}";
  rep << "]";
  rep << ",\"world_left_ok\":" << (vf.world_left.safe() ? "true" : "false") << ",\"world_right_ok\":" << (vf.world_right.safe() ? "true" : "false")
      << ",\"world_left_table_min_m\":" << (vf.world_left.table_measured ? vf.world_left.table_min_distance_m : -1.0)
      << ",\"world_left_table_min_link\":\"" << vf.world_left.table_min_link << "\""
      << ",\"world_right_table_min_m\":" << (vf.world_right.table_measured ? vf.world_right.table_min_distance_m : -1.0)
      << ",\"world_right_table_min_link\":\"" << vf.world_right.table_min_link << "\""
      << ",\"tip_left_ok\":" << (vf.tip_left.safe() ? "true" : "false") << ",\"tip_right_ok\":" << (vf.tip_right.safe() ? "true" : "false")
      << ",\"tip_left_max_dev_m\":" << vf.tip_left.max_deviation_m << ",\"tip_right_max_dev_m\":" << vf.tip_right.max_deviation_m;

  // --- 7b. the executors must hold exactly the plans of THIS attempt's last jobs (the coordinator executes its own copies;
  // a mismatch means a failed earlier attempt's plan is what an operator would see / re-export: fail closed) ---
  out.executor_seq_left = lj2.plan_seq;
  out.executor_seq_right = rj2.plan_seq;
  rep << ",\"executor_plans\":{\"left_plan_seq\":" << lj2.plan_seq << ",\"right_plan_seq\":" << rj2.plan_seq << "}";
  s = verifyExecutorPlans(lj2.plan_seq, rj2.plan_seq);
  if (!s) return fail(s);

  // --- 7c. side-probe correction: what the execution needs, fixed now (directions, executor depth limits, the plan's validator and pair cache),
  // plus a trial shift (1 mm toward) that measures the compute time and shows at plan time whether the machinery can work on this plan ---
  SideProbePlan spp;
  if (sp_any)
  {
    spp.params = sp_params;
    spp.on_fail = sp_fail;
    spp.margin_s = in.margin_s;
    spp.validator = std::move(validator);
    spp.cache = cache_ptr;
    spp.scene = scene;
    spp.carton_id = ps("carton_object_id");
    std::ostringstream sj;
    sj << std::setprecision(9) << ",\"side_probe\":{\"on_fail\":\"" << toString(sp_fail) << "\",\"dwell_s\":" << sp_params.dwell_s << ",\"settle_s\":" << sp_params.settle_s
       << ",\"min_frames\":" << sp_params.min_frames << ",\"max_sd_mm\":" << sp_params.max_sd_mm << ",\"max_dev_mm\":" << sp_params.max_dev_mm
       << ",\"target_below_edge_mm\":" << sp_params.target_below_edge_mm << ",\"toward_mm\":[" << sp_params.toward_min_mm << "," << sp_params.toward_max_mm
       << "],\"up_mm\":[" << sp_params.up_min_mm << "," << sp_params.up_max_mm << "],\"pose_tol_rad\":" << sp_params.pose_tol_rad << ",\"still_tol_rad\":" << sp_params.still_tol_rad
       << ",\"shift_move_s\":" << sp_params.shift_move_s << ",\"max_vel_rad_s\":" << sp_params.max_vel_rad_s << ",\"max_acc_rad_s2\":" << sp_params.max_acc_rad_s2 << ",\"reserve_s_param\":" << sp_params.reserve_s;
    const std::vector<CutLine> * arm_lines[2] = {&ll, &rl};
    ArmPhase * arm_tl[2] = {&L, &R};
    for (int i = 0; i < 2; ++i)
    {
      const char * side = i == 0 ? "left" : "right";
      ArmIo & io = i == 0 ? left_ : right_;
      SideProbeArmPlan & ap = spp.arm[i];
      ap.mode = sp_mode[i];
      sj << ",\"" << side << "\":{\"mode\":\"" << toString(sp_mode[i]) << "\"";
      if (sp_mode[i] == SideProbeMode::Off)
      {
        sj << "}";
        continue;
      }
      if (!sp_info.inserted[i])
      {
        ap.setup_note = sp_info.note[i];
        RCLCPP_WARN(get_logger(), "side probe (%s): no dwell inserted, the side stroke runs as planned: %s", side, ap.setup_note.c_str());
        sj << ",\"enabled\":false,\"note\":\"" << esc(ap.setup_note) << "\"}";
        continue;
      }
      ArmPhase & A = *arm_tl[i];
      const ArmPhase & O = *arm_tl[1 - i];
      ap.dwell_index = findSideProbeDwell(A);
      Status gs = findSideStrokeGroup(A, ap.dwell_index + 2, ap.group);   // dwell, shift in, ENTRY ...
      if (!gs || !ap.group.has_moves) return fail(Status::Error(std::string("side probe (") + side + "): " + (gs ? std::string("shift-move segments missing") : gs.message)));
      ap.enabled = true;
      ap.lines = *arm_lines[i];
      ap.tool_link = io.prefix + ps("tip_link_suffix");
      ap.snapshot_id = lj1.snapshot.snapshot_id;
      const auto windows = segmentWindows(A, in.margin_s);
      sj << ",\"enabled\":true,\"dwell_index\":" << ap.dwell_index << ",\"dwell_planned_start_s\":" << windows[ap.dwell_index].start_s
         << ",\"dwell_planned_end_s\":" << windows[ap.dwell_index].end_s << ",\"group\":[" << ap.group.entry << "," << ap.group.last << "],\"snapshot_id\":\""
         << esc(ap.snapshot_id) << "\"";
      // directions: toward = horizontal, into the carton (the carton centre side of the side cut line); up = planning-frame +z
      ap.up_world = urdfBaseToWorld(io).linear().col(2).normalized();
      Eigen::Vector3d centre = Eigen::Vector3d::Zero();
      const auto carton = scene->getWorld()->getObject(ps("carton_object_id"));
      std::string dir_err;
      if (!carton || carton->shape_poses_.empty()) dir_err = "no carton in the scene";
      else if (ap.group.first_cut_ordinal >= ap.lines.size()) dir_err = "no cut line for the side cut";
      else
      {
        centre = carton->shape_poses_[0].translation();
        const Status ds = sideFaceInward(ap.lines[ap.group.first_cut_ordinal], centre, ap.up_world, ap.toward_world);
        if (!ds) dir_err = ds.message;
      }
      if (!dir_err.empty())
      {
        ap.enabled = false;
        ap.setup_note = "cannot derive the toward direction: " + dir_err;
        if (sp_fail == SideProbeFail::Stop) return fail(Status::Error(std::string("side probe (") + side + "): " + ap.setup_note));
        RCLCPP_WARN(get_logger(), "side probe (%s): %s", side, ap.setup_note.c_str());
        sj << ",\"note\":\"" << esc(ap.setup_note) << "\"}";
        continue;
      }
      // executor depth parameters (fail closed: unreadable = no correction can be applied)
      double v_in = 0.0, v_extra = 0.0, v_off = 0.0, v_max = 0.0;
      const bool depth_ok = executorNumber(io, "left_cut_inward_m", v_in) && executorNumber(io, "left_varying_start_extra_inward_m", v_extra) &&
                            executorNumber(io, "left_cut_offset_toward_m", v_off) && executorNumber(io, "side_cut_max_total_inward_m", v_max);
      ap.depth.valid = depth_ok;
      if (depth_ok)
      {
        ap.depth.inward_m = v_in;
        ap.depth.start_extra_m = v_extra;
        ap.depth.offset_toward_m = v_off;
        ap.depth.max_total_m = v_max;
      }
      else ap.depth_note = "an executor depth parameter (left_cut_inward_m, left_varying_start_extra_inward_m, left_cut_offset_toward_m, side_cut_max_total_inward_m) is unreadable";
      sj << ",\"cut_line_world\":[[" << ap.lines[ap.group.first_cut_ordinal].start.x() << "," << ap.lines[ap.group.first_cut_ordinal].start.y() << ","
         << ap.lines[ap.group.first_cut_ordinal].start.z() << "],[" << ap.lines[ap.group.first_cut_ordinal].end.x() << "," << ap.lines[ap.group.first_cut_ordinal].end.y() << ","
         << ap.lines[ap.group.first_cut_ordinal].end.z() << "]],\"carton_center_world\":[" << centre.x() << "," << centre.y() << "," << centre.z() << "]";
      sj << ",\"toward_world\":[" << ap.toward_world.x() << "," << ap.toward_world.y() << "," << ap.toward_world.z() << "],\"up_world\":[" << ap.up_world.x() << ","
         << ap.up_world.y() << "," << ap.up_world.z() << "],\"depth\":{\"valid\":" << (depth_ok ? "true" : "false") << ",\"inward_mm\":" << v_in * 1e3
         << ",\"start_extra_mm\":" << v_extra * 1e3 << ",\"offset_toward_mm\":" << v_off * 1e3 << ",\"max_total_mm\":" << v_max * 1e3 << "}";
      // trial shift: compute time and feasibility on THIS plan (1 mm toward, nothing up); a failure is only reported here
      SideProbeEvalInput ein;
      ein.validator = spp.validator.get();
      ein.arm = A;
      ein.other = O;
      ein.group = ap.group;
      ein.toward_world = ap.toward_world;
      ein.up_world = ap.up_world;
      ein.tool_link = ap.tool_link;
      ein.arm_lines = ap.lines;
      ein.margin_s = in.margin_s;
      ein.max_vel_rad_s = sp_params.max_vel_rad_s;
      ein.max_acc_rad_s2 = sp_params.max_acc_rad_s2;
      ein.cache = cache_ptr.get();
      ein.scene = scene;
      ein.carton_id = ps("carton_object_id");
      const SideProbeEval trial = evaluateSideProbeShift(ein, 1.0, 0.0);
      ap.dry_run_ok = trial.ok;
      ap.dry_run_ms = trial.compute_ms;
      ap.dry_run_reason = trial.reason;
      // time kept before the dwell's planned end for compute + validate: 1.5 x the trial + 0.1 s, at least 0.25 s
      ap.reserve_s = sp_params.reserve_s > 0.0 ? sp_params.reserve_s : std::max(0.25, 1.5 * trial.compute_ms / 1e3 + 0.10 + kSideProbeGraceS);
      const double window_s = sp_params.dwell_s - sp_params.settle_s - ap.reserve_s;
      sj << ",\"trial\":{\"ok\":" << (trial.ok ? "true" : "false") << ",\"compute_ms\":" << trial.compute_ms << ",\"ik_ms\":" << trial.ik_ms
         << ",\"validate_ms\":" << trial.validate_ms << ",\"points\":" << trial.shift.points << ",\"peak_vel_orig\":" << vecJson(trial.shift.max_vel_orig)
         << ",\"peak_vel_new\":" << vecJson(trial.shift.max_vel_new) << ",\"peak_acc_orig\":" << vecJson(trial.shift.max_acc_orig) << ",\"peak_acc_new\":" << vecJson(trial.shift.max_acc_new) << ",\"segment_peaks\":" << segPeaksJson(trial.shift) << ",\"reason\":\"" << esc(trial.reason) << "\"}"
         << ",\"reserve_s\":" << ap.reserve_s << ",\"measure_window_s\":" << window_s << "}";
      if (!trial.ok) RCLCPP_WARN(get_logger(), "side probe (%s): the trial shift (1 mm toward) does not validate on this plan: %s", side, trial.reason.c_str());
      if (window_s < 0.5)
        RCLCPP_WARN(get_logger(), "side probe (%s): measure window only %.2f s (dwell %.2f - settle %.2f - reserve %.2f for compute/validate %.0f ms): raise side_probe_dwell_s", side,
                    window_s, sp_params.dwell_s, sp_params.settle_s, ap.reserve_s, trial.compute_ms);
    }
    sj << "}";
    rep << sj.str();
    spp.active = spp.arm[0].enabled || spp.arm[1].enabled;
  }

  // --- 8. retain and display ---
  PhaseSet set;
  set.a = Phase("A", L, R);
  set.b = Phase("B", ArmPhase{}, ArmPhase{});
  set.snapshot = lj1.snapshot;
  set.a.recordValidation(PhaseValidator::toRecord(vf), vf.ok);
  std::ostringstream sum;
  sum << std::fixed << std::setprecision(3) << split_summary << "SEQUENCE schedule: makespan " << ms << " s (left " << L.duration() << ", right "
      << R.duration() << "), delay " << (best.arm.empty() ? std::string("none") : best.arm + " job 2 by " + std::to_string(best.delay_s) + " s")
      << ", min cross (segment windows, margin " << in.margin_s << " s) " << vf.min_cross_distance_m << " m over " << wcf.overlapping_pairs
      << " segment pairs; phases-mode lower-bound estimate " << est_phases << " s";
  Retained dbg_check;   // debug_stop_at validation (outside the data lock: it runs the validator)
  debugValidate(*validator, set.a, true, in.margin_s, dbg_check);
  {
    std::lock_guard<std::mutex> lk(data_mutex_);
    retained_.valid = true;
    retained_.id = next_plan_id_++;
    retained_.set = set;
    retained_.sequence = true;
    retained_.sequence_margin_s = in.margin_s;
    retained_.variant = current_variant_;
    retained_.detection = detection_;
    retained_.executor_plan_seq_left = lj2.plan_seq;
    retained_.executor_plan_seq_right = rj2.plan_seq;
    retained_.measured_left = in.ql;
    retained_.measured_right = in.qr;
    retained_.snapshot_age_at_plan_s = age_max;
    retained_.side_probe = spp;
    retained_.summary = sum.str();
    retained_.debug_goals = dbg_check.debug_goals;
    retained_.debug_checked_mode = dbg_check.debug_checked_mode;
    retained_.debug_stop_ok = dbg_check.debug_stop_ok;
    retained_.debug_return_ok = dbg_check.debug_return_ok;
    retained_.debug_message = dbg_check.debug_message;
    phase_validated_ = true;
  }
  publishDisplay(set, in.ql, in.qr);
  summary = sum.str();
  finishReport(true, summary);
  out.status = Status::Ok();
  return out;
}

// ---------------------------------------------------------------------------------------------
// side-probe correction: parameters, executor parameters, probe messages
// ---------------------------------------------------------------------------------------------

Status CoordinatorNode::sideProbeConfig(SideProbeMode & left, SideProbeMode & right, SideProbeFail & on_fail, SideProbeParams & params) const
{
  Status s = sideProbeModeFromString(ps("side_probe_mode_left"), left);
  if (!s) return s;
  s = sideProbeModeFromString(ps("side_probe_mode_right"), right);
  if (!s) return s;
  s = sideProbeFailFromString(ps("side_probe_on_fail"), on_fail);
  if (!s) return s;
  params.dwell_s = pd("side_probe_dwell_s");
  params.settle_s = pd("side_probe_settle_s");
  params.shift_move_s = pd("side_probe_shift_move_s");
  params.min_frames = static_cast<int>(get_parameter("side_probe_min_frames").as_int());
  params.max_sd_mm = pd("side_probe_max_sd_mm");
  params.max_dev_mm = pd("side_probe_max_dev_mm");
  params.target_below_edge_mm = pd("side_probe_target_below_edge_mm");
  params.toward_min_mm = pd("side_probe_toward_mm_min");
  params.toward_max_mm = pd("side_probe_toward_mm_max");
  params.up_min_mm = pd("side_probe_up_mm_min");
  params.up_max_mm = pd("side_probe_up_mm_max");
  params.pose_tol_rad = pd("side_probe_pose_tol_rad");
  params.still_tol_rad = pd("side_probe_still_tol_rad");
  params.max_vel_rad_s = pd("side_probe_max_vel_rad_s");
  params.max_acc_rad_s2 = pd("side_probe_max_acc_rad_s2");
  params.reserve_s = pd("side_probe_reserve_s");
  // numbers matter only while a probe is requested (both off = nothing is read)
  if (left == SideProbeMode::Off && right == SideProbeMode::Off) return Status::Ok();
  return validateSideProbeParams(params);
}

bool CoordinatorNode::executorNumber(ArmIo & io, const std::string & name, double & out)
{
  auto req = std::make_shared<rcl_interfaces::srv::GetParameters::Request>();
  req->names = {name};
  std::string err;
  auto resp = callService<rcl_interfaces::srv::GetParameters>(io.get_params, req, 10.0, err);
  if (!resp || (*resp)->values.size() != 1) return false;
  const auto & v = (*resp)->values[0];
  if (v.type == rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE) out = v.double_value;
  else if (v.type == rcl_interfaces::msg::ParameterType::PARAMETER_INTEGER) out = static_cast<double>(v.integer_value);
  else return false;
  return std::isfinite(out);
}

namespace
{
double systemSeconds()
{
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
}  // namespace

void CoordinatorNode::onProbeMeasurement(size_t arm, const std_msgs::msg::String::SharedPtr msg)
{
  ProbeInbox & in = probe_inbox_[arm];
  {
    std::lock_guard<std::mutex> lk(in.m);
    if (!in.collecting) return;   // only while this arm stands in a measure dwell: nothing is parsed or kept otherwise
  }
  ProbeFrame f;
  const Status s = parseProbeFrame(msg->data, f);
  f.recv_s = systemSeconds();
  std::lock_guard<std::mutex> lk(in.m);
  if (!in.collecting) return;
  ++in.received;
  if (!s)
  {
    ++in.malformed;
    return;
  }
  in.frames.push_back(std::move(f));
  while (in.frames.size() > 500) in.frames.pop_front();
}

// ---------------------------------------------------------------------------------------------
// execution: one FollowJointTrajectory goal per segment at its planned start, skew gate
// ---------------------------------------------------------------------------------------------

bool CoordinatorNode::runSequence(const Retained & plan)
{
  const Phase & phase = plan.set.a;
  current_phase_ = "A";
  state_ = Status_::STATE_WAITING_BARRIER;
  publishStatus();
  Status s = waitBarriers(phase, 0.0);
  if (!s)
  {
    RCLCPP_ERROR(get_logger(), "sequence not started: %s", s.message.c_str());
    finishExecution(Status_::STATE_PLANNED);
    return false;
  }
  if (stop_latched_) { executing_ = false; publishStatus(); return false; }

  const double margin = plan.sequence_margin_s;
  const double lead = pd("sequence_dispatch_lead_s");
  struct Seg
  {
    size_t index;
    std::string name;
    bool hold;
    bool probe = false;                     // the side-probe measure dwell (stationary, not dispatched)
    bool shift_move = false;                // "side probe shift in" / "shift out": stationary (a hold) unless the correction replaced it
    bool replaced = false;                  // the side-probe correction replaced this segment
    double ps = 0, pe = 0;                  // planned start / end, seconds after t0
    ArmPhase one;                           // single-segment view for buildGoal
    double as = -1, ae = -1;                // actual start / end after t0
  };
  struct Run
  {
    ArmIo * io;
    bool left;
    std::vector<Seg> segs;
    size_t next = 0;
    bool active = false;
  } runs[2] = {{&left_, true, {}, 0, false}, {&right_, false, {}, 0, false}};
  for (Run & r : runs)
  {
    const ArmPhase & arm = r.left ? phase.left() : phase.right();
    double t = 0.0;
    for (size_t i = 0; i < arm.segments.size(); ++i)
    {
      Seg g;
      g.index = i;
      g.name = arm.segments[i].stage_name;
      g.hold = arm.segments[i].kind == SegmentKind::Dwell && g.name == kSequenceHoldName;
      g.probe = arm.segments[i].kind == SegmentKind::Dwell && g.name == kSideProbeDwellName;
      g.shift_move = arm.segments[i].kind == SegmentKind::Dwell && (g.name == kSideProbeShiftInName || g.name == kSideProbeShiftOutName);
      if (g.shift_move) g.hold = true;   // stationary and not dispatched, unless the correction replaces it with a move
      g.ps = t;
      t += arm.segments[i].trajectory.duration();
      g.pe = t;
      g.one.side = arm.side;
      g.one.joint_names = arm.joint_names;
      g.one.planning_frame = arm.planning_frame;
      g.one.segments = {arm.segments[i]};
      g.one.start_q = arm.segments[i].trajectory.points.front().positions;
      g.one.end_q = arm.segments[i].trajectory.points.back().positions;
      r.segs.push_back(std::move(g));
    }
  }
  const double total = std::max(runs[0].segs.empty() ? 0.0 : runs[0].segs.back().pe, runs[1].segs.empty() ? 0.0 : runs[1].segs.back().pe);

  // ---- side-probe correction state (idle and untouched unless the plan has a measure dwell) ----
  const SideProbePlan & spp = plan.side_probe;
  struct SpState
  {
    int stage = 0;                          // 0 not reached, 1 collecting, 2 computing, 3 resolved
    size_t dwell = 0;                       // segment index in runs[i].segs
    double t_arrive = -1, pe = 0, collect_until = 0, wall_arrive = 0, wall_freeze = 0;
    std::vector<double> dwell_q;            // spec order
    StillnessTracker still;                 // pose / still check of the measure window
    bool closed = false;                    // the measure window is closed (stamps after wall_close are not used); frames may still arrive for the grace time
    double wall_close = 0.0, grace_until = 0.0;
    bool frozen = false;
    size_t received = 0, malformed = 0, used = 0;
    std::map<std::string, int> rejects;
    WindowStats stats;
    bool have_stats = false;
    SideProbeCorrection corr;
    bool have_corr = false;
    std::future<SideProbeEval> fut;
    std::shared_ptr<std::atomic<bool>> cancel;
    double t_launch = -1, t_done = -1;
    bool ok = false, applied = false, finished_late = false;
    std::string reason;
    double compute_ms = 0.0, ik_ms = 0.0, validate_ms = 0.0;
    Eigen::Vector3d shift = Eigen::Vector3d::Zero();
    double max_pos_err_mm = 0.0, max_rot_err_deg = 0.0, max_dq_rad = 0.0;
    ShiftStats peaks;                       // velocity / acceleration peaks of the group, original vs shifted
  } sp[2];
  ArmPhase sp_cur[2];   // current timelines (replacements applied), for the other arm's validation
  if (spp.active)
  {
    sp_cur[0] = phase.left();
    sp_cur[1] = phase.right();
  }
  const char * const sp_side[2] = {"left", "right"};
  for (int i = 0; i < 2; ++i)
    if (spp.arm[i].enabled)
    {
      sp[i].dwell = spp.arm[i].dwell_index;
      sp[i].cancel = std::make_shared<std::atomic<bool>>(false);
    }
  for (auto & in : probe_inbox_)
  {
    std::lock_guard<std::mutex> lk(in.m);
    in.collecting = false;
    in.frames.clear();
    in.received = in.malformed = 0;
  }

  state_ = Status_::STATE_EXECUTING;
  resetExecStats();
  const double snapshot_age_at_start = snapshotAgeS();
  const double start_delay = pd("start_delay_s");
  const auto t_exec0 = Clock::now();
  const Clock::time_point t0 = t_exec0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(start_delay));
  const rclcpp::Time stamp0 = now() + rclcpp::Duration::from_seconds(start_delay);
  left_.goal.reset();
  right_.goal.reset();
  {
    std::lock_guard<std::mutex> lk(expected_mutex_);
    expected_left_ = Expected{};
    expected_right_ = Expected{};
  }
  auto since0 = [&]() { return std::chrono::duration<double>(Clock::now() - t0).count(); };

  bool ok = true;
  std::string why;
  double max_skew_end = 0.0, max_skew_start = 0.0;
  const double hard_deadline = total + margin + start_delay + 20.0;

  // The dwell of arm i has been resolved (corrected, measured only, or failed): tell the loop to stop everything (policy stop) or go on.
  auto spFail = [&](int i, const std::string & reason, double tn) -> bool
  {
    SpState & st = sp[i];
    st.ok = false;
    st.reason = reason;
    st.stage = 3;
    st.t_done = tn;
    std::lock_guard<std::mutex> lk(probe_inbox_[i].m);
    probe_inbox_[i].collecting = false;
    RCLCPP_ERROR(get_logger(), "SIDE PROBE %s FAILED (%s): %s", sp_side[i], spp.on_fail == SideProbeFail::Stop ? "policy stop: stopping both arms" : "policy original: the ORIGINAL validated segments run",
                 reason.c_str());
    return spp.on_fail == SideProbeFail::Stop;
  };
  // One step of the side-probe state machine of arm i while it stands in its measure dwell. Returns true when the loop must stop (policy stop).
  auto spStep = [&](int i, Run & r, double tn) -> bool
  {
    SpState & st = sp[i];
    const SideProbeArmPlan & ap = spp.arm[i];
    Seg & g = r.segs[r.next];
    if (st.stage == 0)
    {
      st.stage = 1;
      st.t_arrive = tn;
      st.pe = g.pe;
      st.wall_arrive = systemSeconds();
      st.collect_until = g.pe - ap.reserve_s;
      const ArmPhase & arm = i == 0 ? phase.left() : phase.right();
      const Status qs = spp.validator->orderedQ(r.io->spec, arm.joint_names, arm.segments[g.index].trajectory.points.front().positions, st.dwell_q);
      if (!qs) return spFail(i, "dwell pose: " + qs.message, tn);
      st.still = StillnessTracker(st.dwell_q, spp.params.pose_tol_rad, spp.params.still_tol_rad);
      if (tn >= g.pe) return spFail(i, "the arm reached the dwell after its planned end (no time to measure)", tn);
      {
        std::lock_guard<std::mutex> lk(probe_inbox_[i].m);
        probe_inbox_[i].frames.clear();
        probe_inbox_[i].received = probe_inbox_[i].malformed = 0;
        probe_inbox_[i].collecting = true;
      }
      RCLCPP_INFO(get_logger(), "side probe %s: at the dwell pose (t=%.2f s, planned end %.2f s), measuring until %.2f s (mode %s)", sp_side[i], tn, g.pe, st.collect_until,
                  toString(ap.mode));
    }
    if (st.stage == 1)
    {
      const double now_wall = systemSeconds();
      if (now_wall >= st.wall_arrive + spp.params.settle_s && !st.closed)
      {
        // the arm must stay within pose_tol of the planned dwell pose AND within still_tol of its own first in-window sample (the same joint source as
        // the barriers); a stale / missing joint state fails the window
        std::vector<double> q;
        double age = 0.0;
        if (!armQEff(*r.io, q, &age) || !(age <= 0.5)) q.clear();
        st.still.update(q);
      }
      if (!st.closed && tn >= st.collect_until)
      {
        // the measure window closes: frames STAMPED later are not used; frames stamped inside it that are still on their way (probe latency) are
        // accepted for a short grace time, which is part of the reserve
        st.closed = true;
        st.wall_close = systemSeconds();
        st.grace_until = tn + kSideProbeGraceS;
      }
      if (st.closed && !st.frozen && tn >= st.grace_until)
      {
        // freeze: take the frames, judge them, compute the correction
        st.frozen = true;
        st.wall_freeze = st.wall_close;
        std::vector<ProbeFrame> got;
        {
          std::lock_guard<std::mutex> lk(probe_inbox_[i].m);
          probe_inbox_[i].collecting = false;
          got.assign(probe_inbox_[i].frames.begin(), probe_inbox_[i].frames.end());
          st.received = probe_inbox_[i].received;
          st.malformed = probe_inbox_[i].malformed;
          probe_inbox_[i].frames.clear();
        }
        FrameFilter flt;
        flt.min_stamp_s = st.wall_arrive + spp.params.settle_s;
        flt.max_stamp_s = st.wall_freeze;
        flt.snapshot_id = ap.snapshot_id;
        std::vector<ProbeFrame> accepted;
        for (const auto & f : got)
        {
          const std::string why_not = rejectReason(f, flt);
          if (why_not.empty()) accepted.push_back(f);
          else ++st.rejects[why_not];
        }
        st.used = accepted.size();
        if (!st.still.ok()) return spFail(i, st.still.reason(), tn);
        Status ws = windowStatistics(accepted, spp.params, st.stats);
        st.have_stats = st.stats.n > 0;
        if (!ws)
        {
          std::string rej;
          for (const auto & kv : st.rejects) rej += (rej.empty() ? "" : ", ") + kv.first + " " + std::to_string(kv.second);
          return spFail(i, ws.message + " [frames received " + std::to_string(got.size()) + (rej.empty() ? "" : "; rejected: " + rej) + "]", tn);
        }
        const Status cs = computeSideProbeCorrection(st.stats, spp.params, ap.depth, st.corr);
        st.have_corr = std::isfinite(st.corr.toward_mm) && std::isfinite(st.corr.up_mm);   // set even when a cap refuses it (reported)
        if (!cs) return spFail(i, cs.message, tn);
        RCLCPP_INFO(get_logger(), "side probe %s: %zu frames, standoff %.2f mm (planned %.2f), below edge %.2f mm -> toward %.2f mm, up %.2f mm", sp_side[i], st.stats.n,
                    st.stats.standoff_median_mm, st.stats.planned_standoff_median_mm, st.stats.below_median_mm, st.corr.toward_mm, st.corr.up_mm);
      }
      if (st.frozen && st.stage == 1)
      {
        // launch the evaluation (IK + local validation) in a worker; one at a time (the second arm's check must see the first arm's result)
        // The other arm's evaluation must be fully CONSUMED (its result applied or dropped) before this one starts, so this arm never validates
        // against the other arm's pre-shift timeline: busy while its future is still valid. A result of an arm that has already resolved (it failed at
        // its planned end) is dropped here once it is ready.
        SpState & other = sp[1 - i];
        if (other.stage == 3 && other.fut.valid() && other.fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready) other.fut.get();
        const bool busy = other.fut.valid();
        if (!busy)
        {
          SideProbeEvalInput ein;
          ein.validator = spp.validator.get();
          ein.arm = sp_cur[i];
          ein.other = sp_cur[1 - i];
          ein.group = ap.group;
          ein.toward_world = ap.toward_world;
          ein.up_world = ap.up_world;
          ein.tool_link = ap.tool_link;
          ein.arm_lines = ap.lines;
          ein.margin_s = spp.margin_s;
          ein.max_vel_rad_s = spp.params.max_vel_rad_s;
          ein.max_acc_rad_s2 = spp.params.max_acc_rad_s2;
          ein.cache = spp.cache.get();
          ein.scene = spp.scene;
          ein.carton_id = spp.carton_id;
          ein.cancel = st.cancel.get();
          const double tw = st.corr.toward_mm, up = st.corr.up_mm;
          auto cancel_keep = st.cancel;
          st.fut = std::async(std::launch::async, [ein, tw, up, cancel_keep]() { return evaluateSideProbeShift(ein, tw, up); });
          st.t_launch = tn;
          st.stage = 2;
        }
      }
    }
    if (st.stage == 2 && st.fut.valid() && st.fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
    {
      SideProbeEval ev = st.fut.get();
      st.t_done = tn;
      st.compute_ms = ev.compute_ms;
      st.ik_ms = ev.ik_ms;
      st.validate_ms = ev.validate_ms;
      st.shift = ev.shift_world;
      st.max_pos_err_mm = ev.shift.max_pos_err_m * 1e3;
      st.max_rot_err_deg = ev.shift.max_rot_err_rad * 180.0 / M_PI;
      st.max_dq_rad = ev.shift.max_dq_rad;
      st.peaks = ev.shift;
      if (tn > g.pe)
      {
        st.finished_late = true;
        return spFail(i, "measure + compute + validate did not finish before the dwell's planned end (compute " + std::to_string(ev.compute_ms) + " ms)", tn);
      }
      if (!ev.ok) return spFail(i, "the shifted stroke does not validate: " + ev.reason, tn);
      st.ok = true;
      st.stage = 3;
      if (ap.mode == SideProbeMode::Apply)
      {
        // replace the group's segments (the dwell pose and the segment after the group are unchanged: continuity was checked)
        for (size_t k = ap.group.shift_in; k <= ap.group.shift_out; ++k)
        {
          Seg & seg = r.segs[k];
          seg.hold = false;   // a shift move is dispatched now
          seg.one.segments = {ev.new_arm.segments[k]};
          seg.one.start_q = ev.new_arm.segments[k].trajectory.points.front().positions;
          seg.one.end_q = ev.new_arm.segments[k].trajectory.points.back().positions;
          seg.replaced = true;
        }
        sp_cur[i] = std::move(ev.new_arm);
        st.applied = true;
        RCLCPP_WARN(get_logger(), "SIDE PROBE %s APPLIED: stroke shifted toward %.2f mm, up %.2f mm (compute %.0f ms)", sp_side[i], st.corr.toward_mm, st.corr.up_mm, ev.compute_ms);
      }
      else
        RCLCPP_WARN(get_logger(), "SIDE PROBE %s measure_only: toward %.2f mm, up %.2f mm validated (compute %.0f ms); the original stroke runs", sp_side[i], st.corr.toward_mm,
                    st.corr.up_mm, ev.compute_ms);
    }
    // the dwell's planned end: whatever is not finished now is a failure (the skew gate must never be what catches this)
    if (tn >= g.pe && st.stage != 3)
    {
      st.cancel->store(true);
      return spFail(i, std::string("measure + compute + validate did not finish before the dwell's planned end (stage ") + (st.stage == 1 ? (st.frozen ? "waiting for the other arm's evaluation" : "collecting") : "computing") + ")", tn);
    }
    return false;
  };

  while (true)
  {
    if (stop_latched_) { ok = false; why = "stop latched"; break; }
    const double tn = since0();
    bool all_done = true;
    for (Run & r : runs)
    {
      if (r.active)
      {
        int st;
        std::string txt;
        {
          std::lock_guard<std::mutex> lk(r.io->goal.m);
          st = r.io->goal.state;
          txt = r.io->goal.text;
        }
        Seg & g = r.segs[r.next];
        if (st == kSucceeded)
        {
          g.ae = tn;
          max_skew_end = std::max(max_skew_end, std::abs(tn - g.pe));
          {
            std::lock_guard<std::mutex> lk(expected_mutex_);
            (r.left ? expected_left_ : expected_right_).finished = true;
          }
          r.active = false;
          ++r.next;
        }
        else if (st >= kAborted || st == kRejected)
        {
          ok = false;
          why = r.io->side + " segment " + std::to_string(g.index) + " '" + g.name + "' goal " + txt;
          break;
        }
        else if (skewDecision(tn, g.ps, g.pe, margin, true, false) == SkewAction::Stop)
        {
          ok = false;
          why = "skew gate: " + r.io->side + " segment " + std::to_string(g.index) + " '" + g.name + "' not complete by planned end " +
                std::to_string(g.pe) + " s + margin " + std::to_string(margin) + " s (now " + std::to_string(tn) + " s)";
          break;
        }
      }
      // holds (inserted delays) are not dispatched: the arm stands still, the next segment waits for its planned start
      while (!r.active && r.next < r.segs.size() && r.segs[r.next].hold) ++r.next;
      // the side-probe measure dwell: not dispatched either; the arm stands still while it is measured and the correction is computed
      if (!r.active && r.next < r.segs.size() && r.segs[r.next].probe && spp.active && spp.arm[r.left ? 0 : 1].enabled)
      {
        const int i = r.left ? 0 : 1;
        if (spStep(i, r, tn))
        {
          ok = false;
          why = std::string("side probe (") + sp_side[i] + "): " + sp[i].reason;
          break;
        }
        // the dwell lasts until its planned end (the next segment's planned start), resolved or not
        if (sp[i].stage == 3 && tn >= r.segs[r.next].pe) ++r.next;
      }
      else if (!r.active && r.next < r.segs.size() && r.segs[r.next].probe)
      {
        // a dwell without side-probe state (cannot happen: the plan enables every arm it inserted one for); wait it out as a hold
        if (tn >= r.segs[r.next].pe) ++r.next;
      }
      if (!r.active && r.next < r.segs.size())
      {
        Seg & g = r.segs[r.next];
        // the first segments are sent right away with the common start stamp t0 (= now + start_delay_s)
        const double tn_eff = g.ps <= 1e-9 ? tn + start_delay : tn;
        const SkewAction act = skewDecision(tn_eff, g.ps, g.pe, margin, false, false);
        if (act == SkewAction::Stop)
        {
          ok = false;
          why = "skew gate: " + r.io->side + " segment " + std::to_string(g.index) + " '" + g.name + "' not started before planned end " +
                std::to_string(g.pe) + " s + margin (now " + std::to_string(tn) + " s)";
          break;
        }
        if (act == SkewAction::Dispatch && !g.probe && !g.hold)
        {
          Expected ex;
          FJT::Goal goal;
          s = buildGoal(g.one, ex, goal);
          if (!s) { ok = false; why = "cannot build goal: " + s.message; break; }
          // the first segment of both arms starts at the common stamp; later ones as soon as due (never in the past)
          const bool at_t0 = g.ps <= 1e-9;
          Clock::time_point start_steady;
          if (at_t0)
          {
            goal.trajectory.header.stamp = stamp0;
            start_steady = t0;
          }
          else
          {
            goal.trajectory.header.stamp = now() + rclcpp::Duration::from_seconds(lead);
            start_steady = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(lead));
          }
          ex.t_start = start_steady;
          ex.started = true;
          {
            std::lock_guard<std::mutex> lk(expected_mutex_);
            (r.left ? expected_left_ : expected_right_) = ex;
          }
          sendGoal(*r.io, goal);
          g.as = std::chrono::duration<double>(start_steady - t0).count();
          max_skew_start = std::max(max_skew_start, g.as - g.ps);
          r.active = true;
        }
      }
      if (r.active || r.next < r.segs.size()) all_done = false;
    }
    if (!ok) break;
    if (all_done) break;
    if (tn > hard_deadline) { ok = false; why = "sequence execution timeout"; break; }
    std::this_thread::sleep_for(10ms);
  }
  if (!ok && !stop_latched_) doStop(why);
  // nothing may keep running or collecting after the loop (a stop leaves a worker at most one validation step to finish)
  for (int i = 0; i < 2; ++i)
  {
    if (sp[i].cancel) sp[i].cancel->store(true);
    if (sp[i].fut.valid()) sp[i].fut.wait();
    std::lock_guard<std::mutex> lk(probe_inbox_[i].m);
    probe_inbox_[i].collecting = false;
    probe_inbox_[i].frames.clear();
  }

  const double wall = std::chrono::duration<double>(Clock::now() - t_exec0).count();
  {
    double min_d, max_t;
    size_t ticks;
    {
      std::lock_guard<std::mutex> lk(mon_mutex_);
      min_d = exec_min_distance_m_;
      max_t = exec_max_tracking_rad_;
      ticks = exec_monitor_ticks_;
    }
    std::ostringstream o;
    o << std::setprecision(6) << "{\"plan_variant\":\"" << plan.variant << "\",\"phase\":\"A\",\"schedule\":\"sequence\",\"completed\":" << (ok ? "true" : "false") << ",\"mode\":\"sequence\""
      << ",\"planned_duration_left_s\":" << phase.left().duration() << ",\"planned_duration_right_s\":" << phase.right().duration()
      << ",\"wall_s\":" << wall << ",\"skew_margin_s\":" << margin << ",\"max_start_skew_s\":" << max_skew_start
      << ",\"max_end_skew_s\":" << max_skew_end << ",\"snapshot_age_at_phase_start_s\":" << snapshot_age_at_start
      << ",\"snapshot_age_limit_s\":" << pd("external_snapshot_max_age_s") << ",\"monitor_ticks\":" << ticks
      << ",\"min_cross_distance_during_execution_m\":" << (std::isfinite(min_d) ? min_d : -1.0) << ",\"max_tracking_error_rad\":" << max_t
      << ",\"stop_latched\":" << (stop_latched_.load() ? "true" : "false") << ",\"stop_reason\":\"" << esc(stopReason()) << "\",\"segments\":[";
    bool firstj = true;
    for (Run & r : runs)
      for (const Seg & g : r.segs)
      {
        o << (firstj ? "" : ",") << "{\"arm\":\"" << (r.left ? "left" : "right") << "\",\"i\":" << g.index << ",\"name\":\"" << esc(g.name)
          << "\",\"hold\":" << (g.hold ? "true" : "false") << (g.probe ? ",\"probe\":true" : "") << (g.shift_move ? ",\"shift_move\":true" : "") << (g.replaced ? ",\"replaced\":true" : "")
          << ",\"planned_start_s\":" << g.ps << ",\"planned_end_s\":" << g.pe << ",\"actual_start_s\":" << g.as << ",\"actual_end_s\":" << g.ae << "}";
        firstj = false;
      }
    o << "]";
    if (spp.active)
    {
      o << ",\"side_probe\":{\"on_fail\":\"" << toString(spp.on_fail) << "\"";
      for (int i = 0; i < 2; ++i)
      {
        const SpState & st = sp[i];
        const SideProbeArmPlan & ap = spp.arm[i];
        o << ",\"" << sp_side[i] << "\":{\"mode\":\"" << toString(ap.mode) << "\"";
        if (!ap.enabled)
        {
          o << ",\"enabled\":false,\"note\":\"" << esc(ap.setup_note) << "\"}";
          continue;
        }
        o << ",\"enabled\":true,\"reached_dwell\":" << (st.stage > 0 ? "true" : "false") << ",\"ok\":" << (st.ok ? "true" : "false") << ",\"applied\":" << (st.applied ? "true" : "false")
          << ",\"reason\":\"" << esc(st.ok ? std::string() : (st.stage == 0 ? std::string("the arm never reached its measure dwell (execution ended first)") : st.reason)) << "\""
          << ",\"frames_received\":" << st.received << ",\"frames_malformed\":" << st.malformed << ",\"frames_used\":" << st.used << ",\"rejected\":{";
        bool fr = true;
        for (const auto & kv : st.rejects)
        {
          o << (fr ? "" : ",") << "\"" << kv.first << "\":" << kv.second;
          fr = false;
        }
        o << "}";
        if (st.have_stats)
          o << ",\"standoff_median_mm\":" << st.stats.standoff_median_mm << ",\"standoff_sd_mm\":" << st.stats.standoff_sd_mm << ",\"below_median_mm\":" << st.stats.below_median_mm
            << ",\"below_sd_mm\":" << st.stats.below_sd_mm << ",\"planned_standoff_mm\":" << st.stats.planned_standoff_median_mm << ",\"planned_sd_mm\":" << st.stats.planned_sd_mm
            << ",\"max_dev_mm\":" << st.stats.max_dev_mm << ",\"below_source\":\"" << st.stats.below_source << "\"";
        if (st.have_corr || st.ok)
          o << ",\"toward_mm\":" << st.corr.toward_mm << ",\"up_mm\":" << st.corr.up_mm << ",\"total_inward_mm\":" << st.corr.total_inward_mm
            << ",\"max_total_inward_mm\":" << st.corr.max_total_inward_mm;
        o << ",\"compute_ms\":" << st.compute_ms << ",\"ik_ms\":" << st.ik_ms << ",\"validate_ms\":" << st.validate_ms << ",\"trial_compute_ms\":" << ap.dry_run_ms
          << ",\"reserve_s\":" << ap.reserve_s << ",\"dwell_arrival_s\":" << st.t_arrive << ",\"dwell_planned_end_s\":" << st.pe << ",\"compute_launched_s\":" << st.t_launch
          << ",\"compute_done_s\":" << st.t_done << ",\"pose_dev_max_rad\":" << st.still.max_pose_dev() << ",\"still_dev_max_rad\":" << st.still.max_still_dev() << ",\"still_samples\":" << st.still.samples()
          << ",\"shift_world_mm\":[" << st.shift.x() * 1e3 << "," << st.shift.y() * 1e3 << "," << st.shift.z() * 1e3 << "],\"ik_max_pos_err_mm\":" << st.max_pos_err_mm
          << ",\"peak_vel_orig\":" << vecJson(st.peaks.max_vel_orig) << ",\"peak_vel_new\":" << vecJson(st.peaks.max_vel_new) << ",\"peak_acc_orig\":" << vecJson(st.peaks.max_acc_orig)
          << ",\"peak_acc_new\":" << vecJson(st.peaks.max_acc_new) << ",\"segment_peaks\":" << segPeaksJson(st.peaks) << ",\"ik_max_rot_err_deg\":" << st.max_rot_err_deg << ",\"max_joint_change_rad\":" << st.max_dq_rad << "}";
      }
      o << "}";
    }
    o << "}";
    publishExecReport(o.str());
  }
  if (stop_latched_)
  {
    executing_ = false;
    publishStatus();
    return false;
  }
  RCLCPP_INFO(get_logger(), "sequence complete (wall %.1f s, max end skew %.2f s)", wall, max_skew_end);
  current_phase_.clear();
  finishExecution(Status_::STATE_PLANNED);
  return true;
}

}  // namespace dual_cut
